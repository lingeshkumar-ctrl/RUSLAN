//! Safe, zero-copy GGUF v3 parser with checked arithmetic and strict bounds checks.
//!
//! Defends against malformed or adversarial model files by validating all counts,
//! lengths, nesting depth, alignment rules, duplicate identifiers, and non-overlapping
//! tensor byte ranges before slicing into tensor data. Metadata arrays are validated
//! in place and exposed as zero-allocation [`ArrayView`] slices.

use std::collections::HashSet;

use crate::InferError;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION_V3: u32 = 3;
pub const DEFAULT_ALIGNMENT: u32 = 32;
pub const MAX_DIMS: usize = 4;
pub const MAX_KEY_LEN: usize = 65_535;
pub const MAX_TENSOR_NAME_LEN: usize = 64;
pub const MAX_ARRAY_DEPTH: usize = 8;

/// 8B key len + >=1B non-empty key + 4B value type + >=1B value.
const MIN_KV_BYTES: usize = 14;
/// 8B name len + >=1B non-empty name + 4B n_dims + 8B first dim + 4B type + 8B offset.
const MIN_TENSOR_DESC_BYTES: usize = 33;

/// Known GGML tensor element / quantization codes (`enum ggml_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    BF16,
    Unknown(u32),
}

impl GgmlType {
    pub fn from_u32(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    /// Returns `(elements_per_block, bytes_per_block)` for supported types.
    ///
    /// Returns `None` for types whose block geometry is not yet implemented, so
    /// callers never guess byte sizes.
    pub const fn block_geometry(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            _ => None,
        }
    }
}

/// GGUF metadata value type tags (`enum gguf_metadata_value_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataValueType {
    Uint8,
    Int8,
    Uint16,
    Int16,
    Uint32,
    Int32,
    Float32,
    Bool,
    String,
    Array,
    Uint64,
    Int64,
    Float64,
}

impl MetadataValueType {
    pub fn from_u32(code: u32) -> Result<Self, InferError> {
        match code {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(InferError::InvalidFormat(format!(
                "unknown metadata value type: {other}"
            ))),
        }
    }

    const fn min_encoded_bytes(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::String => 8,
            Self::Array => 12,
        }
    }

    const fn fixed_byte_len(self) -> Option<usize> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// Zero-copy view over a GGUF metadata array backed directly by the input slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayView<'a> {
    pub elem_type: MetadataValueType,
    pub len: usize,
    raw: &'a [u8],
}

impl<'a> ArrayView<'a> {
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn iter_str(&self) -> Result<StrArrayIter<'a>, InferError> {
        if self.elem_type != MetadataValueType::String {
            return Err(InferError::InvalidFormat(
                "metadata array is not a string array".into(),
            ));
        }
        Ok(StrArrayIter {
            raw: self.raw,
            pos: 0,
            remaining: self.len,
        })
    }

    pub fn iter_i32(&self) -> Result<I32ArrayIter<'a>, InferError> {
        if self.elem_type != MetadataValueType::Int32 {
            return Err(InferError::InvalidFormat(
                "metadata array is not an int32 array".into(),
            ));
        }
        Ok(I32ArrayIter {
            chunks: self.raw.as_chunks::<4>().0.iter(),
        })
    }

    pub fn iter_f32(&self) -> Result<F32ArrayIter<'a>, InferError> {
        if self.elem_type != MetadataValueType::Float32 {
            return Err(InferError::InvalidFormat(
                "metadata array is not a float32 array".into(),
            ));
        }
        Ok(F32ArrayIter {
            chunks: self.raw.as_chunks::<4>().0.iter(),
        })
    }
}

pub struct StrArrayIter<'a> {
    raw: &'a [u8],
    pos: usize,
    remaining: usize,
}

impl<'a> Iterator for StrArrayIter<'a> {
    type Item = Result<&'a str, InferError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let Some(len_end) = self.pos.checked_add(8) else {
            return Some(Err(InferError::ArithmeticOverflow));
        };
        let Some(len_bytes) = self
            .raw
            .get(self.pos..len_end)
            .and_then(|s| <[u8; 8]>::try_from(s).ok())
        else {
            return Some(Err(InferError::InvalidFormat(
                "truncated string length in array".into(),
            )));
        };
        let Ok(len) = usize::try_from(u64::from_le_bytes(len_bytes)) else {
            return Some(Err(InferError::ArithmeticOverflow));
        };
        let Some(str_end) = len_end.checked_add(len) else {
            return Some(Err(InferError::ArithmeticOverflow));
        };
        let Some(bytes) = self.raw.get(len_end..str_end) else {
            return Some(Err(InferError::InvalidFormat(
                "truncated string bytes in array".into(),
            )));
        };
        self.pos = str_end;
        Some(
            core::str::from_utf8(bytes)
                .map_err(|_| InferError::InvalidFormat("invalid UTF-8 string in array".into())),
        )
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

pub struct I32ArrayIter<'a> {
    chunks: core::slice::Iter<'a, [u8; 4]>,
}

impl Iterator for I32ArrayIter<'_> {
    type Item = i32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.chunks.next().map(|&bytes| i32::from_le_bytes(bytes))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.chunks.len();
        (n, Some(n))
    }
}

pub struct F32ArrayIter<'a> {
    chunks: core::slice::Iter<'a, [u8; 4]>,
}

impl Iterator for F32ArrayIter<'_> {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.chunks
            .next()
            .map(|&bytes| f32::from_bits(u32::from_le_bytes(bytes)))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.chunks.len();
        (n, Some(n))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue<'a> {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(&'a str),
    Array(ArrayView<'a>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct MetadataKv<'a> {
    pub key: &'a str,
    pub value: MetadataValue<'a>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo<'a> {
    pub name: &'a str,
    n_dims: usize,
    dims: [u64; MAX_DIMS],
    pub ggml_type: GgmlType,
    /// Byte offset relative to `GgufFile::data_offset`.
    pub offset: u64,
}

impl<'a> TensorInfo<'a> {
    pub fn dims(&self) -> &[u64] {
        &self.dims[..self.n_dims]
    }

    pub fn element_count(&self) -> Result<u64, InferError> {
        self.dims()
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or(InferError::ArithmeticOverflow)
    }

    /// Returns `Ok(Some(bytes))` for types with known block geometry, or `Ok(None)`
    /// for unrecognized/unimplemented types.
    pub fn byte_len(&self) -> Result<Option<u64>, InferError> {
        let Some((block_elems, block_bytes)) = self.ggml_type.block_geometry() else {
            return Ok(None);
        };
        if block_elems > 1 && !self.dims()[0].is_multiple_of(block_elems) {
            return Err(InferError::InvalidFormat(format!(
                "tensor '{}' inner dimension ({}) is not divisible by block size ({block_elems})",
                self.name,
                self.dims()[0]
            )));
        }
        let total = self.element_count()?;
        let blocks = total / block_elems;
        let bytes = blocks
            .checked_mul(block_bytes)
            .ok_or(InferError::ArithmeticOverflow)?;
        Ok(Some(bytes))
    }
}

#[derive(Debug, Clone)]
pub struct GgufFile<'a> {
    pub header: GgufHeader,
    pub alignment: u32,
    pub metadata: Vec<MetadataKv<'a>>,
    pub tensors: Vec<TensorInfo<'a>>,
    /// Byte offset from the start of the file where `tensor_data` begins.
    pub data_offset: usize,
    tensor_data: &'a [u8],
}

impl<'a> GgufFile<'a> {
    /// Parses a GGUF v3 little-endian file from an in-memory or `mmap`'d slice.
    pub fn parse(data: &'a [u8]) -> Result<Self, InferError> {
        let mut r = Reader::new(data);

        // 1. Fixed 24-byte header.
        if r.take(4)? != GGUF_MAGIC {
            return Err(InferError::InvalidFormat("invalid GGUF magic".into()));
        }
        let version = r.read_u32()?;
        if version != GGUF_VERSION_V3 {
            return Err(InferError::InvalidFormat(format!(
                "unsupported GGUF version: {version} (expected {GGUF_VERSION_V3})"
            )));
        }
        let tensor_count = r.read_u64()?;
        let metadata_kv_count = r.read_u64()?;
        let header = GgufHeader {
            version,
            tensor_count,
            metadata_kv_count,
        };

        // 2. Metadata key-value pairs.
        let kv_cap =
            usize::try_from(metadata_kv_count).map_err(|_| InferError::ArithmeticOverflow)?;
        if kv_cap > r.remaining() / MIN_KV_BYTES {
            return Err(InferError::InvalidFormat(format!(
                "metadata_kv_count ({metadata_kv_count}) exceeds remaining bytes"
            )));
        }
        let mut metadata = Vec::new();
        metadata
            .try_reserve_exact(kv_cap)
            .map_err(|_| InferError::OutOfMemory)?;
        let mut seen_keys = HashSet::new();
        seen_keys
            .try_reserve(kv_cap)
            .map_err(|_| InferError::OutOfMemory)?;
        let mut custom_alignment: Option<u32> = None;

        for _ in 0..metadata_kv_count {
            let key = r.read_str()?;
            validate_key(key)?;
            if !seen_keys.insert(key) {
                return Err(InferError::InvalidFormat(format!(
                    "duplicate metadata key: '{key}'"
                )));
            }
            let value_type = MetadataValueType::from_u32(r.read_u32()?)?;
            let value = read_value(&mut r, value_type, 0)?;

            if key == "general.alignment" {
                match value {
                    MetadataValue::Uint32(a) if a >= 8 && a.is_multiple_of(8) => {
                        custom_alignment = Some(a);
                    }
                    _ => {
                        return Err(InferError::InvalidFormat(
                            "general.alignment must be a uint32 multiple of 8".into(),
                        ));
                    }
                }
            }

            metadata.push(MetadataKv { key, value });
        }

        let alignment = custom_alignment.unwrap_or(DEFAULT_ALIGNMENT);
        let align_usize = usize::try_from(alignment).map_err(|_| InferError::ArithmeticOverflow)?;

        // 3. Tensor descriptors.
        let tensor_cap =
            usize::try_from(tensor_count).map_err(|_| InferError::ArithmeticOverflow)?;
        if tensor_cap > r.remaining() / MIN_TENSOR_DESC_BYTES {
            return Err(InferError::InvalidFormat(format!(
                "tensor_count ({tensor_count}) exceeds remaining bytes"
            )));
        }
        let mut tensors = Vec::new();
        tensors
            .try_reserve_exact(tensor_cap)
            .map_err(|_| InferError::OutOfMemory)?;
        let mut seen_tensors = HashSet::new();
        seen_tensors
            .try_reserve(tensor_cap)
            .map_err(|_| InferError::OutOfMemory)?;

        for _ in 0..tensor_count {
            let name = r.read_str()?;
            if name.is_empty() || name.len() > MAX_TENSOR_NAME_LEN {
                return Err(InferError::InvalidFormat(format!(
                    "invalid tensor name length: {}",
                    name.len()
                )));
            }
            if !seen_tensors.insert(name) {
                return Err(InferError::InvalidFormat(format!(
                    "duplicate tensor name: '{name}'"
                )));
            }

            let n_dims =
                usize::try_from(r.read_u32()?).map_err(|_| InferError::ArithmeticOverflow)?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(InferError::InvalidFormat(format!(
                    "tensor '{name}' has invalid n_dimensions: {n_dims}"
                )));
            }

            let mut dims = [0u64; MAX_DIMS];
            for dim in dims.iter_mut().take(n_dims) {
                let d = r.read_u64()?;
                if d == 0 {
                    return Err(InferError::InvalidFormat(format!(
                        "tensor '{name}' has a zero-length dimension"
                    )));
                }
                *dim = d;
            }

            let ggml_type = GgmlType::from_u32(r.read_u32()?);
            let offset = r.read_u64()?;
            if !offset.is_multiple_of(u64::from(alignment)) {
                return Err(InferError::InvalidFormat(format!(
                    "tensor '{name}' offset ({offset}) is not aligned to {alignment}"
                )));
            }

            tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                ggml_type,
                offset,
            });
        }

        // 4. Alignment padding before tensor_data.
        let rem = r.pos % align_usize;
        let pad = if rem == 0 { 0 } else { align_usize - rem };
        if r.take(pad)?.iter().any(|&b| b != 0) {
            return Err(InferError::InvalidFormat(
                "non-zero bytes found in alignment padding".into(),
            ));
        }

        let data_offset = r.pos;
        let tensor_data = &data[data_offset..];

        // 5. Bounds-check every tensor and ensure known-size tensors do not overlap.
        let mut ranges = Vec::new();
        ranges
            .try_reserve_exact(tensors.len())
            .map_err(|_| InferError::OutOfMemory)?;

        for t in &tensors {
            let start = usize::try_from(t.offset).map_err(|_| InferError::ArithmeticOverflow)?;
            if start > tensor_data.len() {
                return Err(InferError::InvalidFormat(format!(
                    "tensor '{}' offset ({start}) exceeds tensor_data length ({})",
                    t.name,
                    tensor_data.len()
                )));
            }
            if let Some(len_u64) = t.byte_len()? {
                let len = usize::try_from(len_u64).map_err(|_| InferError::ArithmeticOverflow)?;
                let end = start
                    .checked_add(len)
                    .ok_or(InferError::ArithmeticOverflow)?;
                if end > tensor_data.len() {
                    return Err(InferError::InvalidFormat(format!(
                        "tensor '{}' range [{start}..{end}] exceeds tensor_data length ({})",
                        t.name,
                        tensor_data.len()
                    )));
                }
                ranges.push((start, end, t.name));
            }
        }

        ranges.sort_unstable_by_key(|&(start, _, _)| start);
        for window in ranges.windows(2) {
            let (_, prev_end, prev_name) = window[0];
            let (cur_start, _, cur_name) = window[1];
            if cur_start < prev_end {
                return Err(InferError::InvalidFormat(format!(
                    "tensors '{prev_name}' and '{cur_name}' overlap"
                )));
            }
        }

        Ok(Self {
            header,
            alignment,
            metadata,
            tensors,
            data_offset,
            tensor_data,
        })
    }

    pub fn get_metadata(&self, key: &str) -> Option<&MetadataValue<'a>> {
        self.metadata
            .iter()
            .find(|kv| kv.key == key)
            .map(|kv| &kv.value)
    }

    /// Returns the raw zero-copy byte slice for a tensor with known block geometry.
    pub fn tensor_bytes(&self, info: &TensorInfo<'_>) -> Result<Option<&'a [u8]>, InferError> {
        let Some(len_u64) = info.byte_len()? else {
            return Ok(None);
        };
        let start = usize::try_from(info.offset).map_err(|_| InferError::ArithmeticOverflow)?;
        let len = usize::try_from(len_u64).map_err(|_| InferError::ArithmeticOverflow)?;
        let end = start
            .checked_add(len)
            .ok_or(InferError::ArithmeticOverflow)?;
        let slice = self.tensor_data.get(start..end).ok_or_else(|| {
            InferError::InvalidFormat(format!("tensor '{}' slice out of bounds", info.name))
        })?;
        Ok(Some(slice))
    }
}

fn validate_key(key: &str) -> Result<(), InferError> {
    if key.is_empty() || key.len() > MAX_KEY_LEN || !key.is_ascii() {
        return Err(InferError::InvalidFormat(format!(
            "invalid metadata key (len={})",
            key.len()
        )));
    }
    Ok(())
}

fn read_value<'a>(
    r: &mut Reader<'a>,
    value_type: MetadataValueType,
    depth: usize,
) -> Result<MetadataValue<'a>, InferError> {
    match value_type {
        MetadataValueType::Uint8 => Ok(MetadataValue::Uint8(r.read_u8()?)),
        MetadataValueType::Int8 => Ok(MetadataValue::Int8(i8::from_le_bytes([r.read_u8()?]))),
        MetadataValueType::Uint16 => Ok(MetadataValue::Uint16(r.read_u16()?)),
        MetadataValueType::Int16 => Ok(MetadataValue::Int16(r.read_i16()?)),
        MetadataValueType::Uint32 => Ok(MetadataValue::Uint32(r.read_u32()?)),
        MetadataValueType::Int32 => Ok(MetadataValue::Int32(r.read_i32()?)),
        MetadataValueType::Float32 => Ok(MetadataValue::Float32(r.read_f32()?)),
        MetadataValueType::Bool => match r.read_u8()? {
            0 => Ok(MetadataValue::Bool(false)),
            1 => Ok(MetadataValue::Bool(true)),
            other => Err(InferError::InvalidFormat(format!(
                "invalid bool byte: {other}"
            ))),
        },
        MetadataValueType::String => Ok(MetadataValue::String(r.read_str()?)),
        MetadataValueType::Uint64 => Ok(MetadataValue::Uint64(r.read_u64()?)),
        MetadataValueType::Int64 => Ok(MetadataValue::Int64(r.read_i64()?)),
        MetadataValueType::Float64 => Ok(MetadataValue::Float64(r.read_f64()?)),
        MetadataValueType::Array => Ok(MetadataValue::Array(read_array_view(r, depth)?)),
    }
}

fn read_array_view<'a>(r: &mut Reader<'a>, depth: usize) -> Result<ArrayView<'a>, InferError> {
    if depth >= MAX_ARRAY_DEPTH {
        return Err(InferError::InvalidFormat(
            "metadata array nesting exceeds maximum depth".into(),
        ));
    }
    let elem_type = MetadataValueType::from_u32(r.read_u32()?)?;
    let count = r.read_u64()?;
    let len = usize::try_from(count).map_err(|_| InferError::ArithmeticOverflow)?;
    if len > r.remaining() / elem_type.min_encoded_bytes() {
        return Err(InferError::InvalidFormat(format!(
            "array length ({count}) exceeds remaining bytes"
        )));
    }

    let start = r.pos;
    if let Some(elem_bytes) = elem_type.fixed_byte_len() {
        let total_bytes = len
            .checked_mul(elem_bytes)
            .ok_or(InferError::ArithmeticOverflow)?;
        let raw = r.take(total_bytes)?;
        if elem_type == MetadataValueType::Bool && raw.iter().any(|&b| b > 1) {
            return Err(InferError::InvalidFormat(
                "invalid bool byte in array".into(),
            ));
        }
        return Ok(ArrayView {
            elem_type,
            len,
            raw,
        });
    }

    match elem_type {
        MetadataValueType::String => {
            for _ in 0..len {
                let _ = r.read_str()?;
            }
        }
        MetadataValueType::Array => {
            for _ in 0..len {
                let _ = read_array_view(r, depth + 1)?;
            }
        }
        _ => unreachable!("scalar types handled by fixed_byte_len"),
    }

    Ok(ArrayView {
        elem_type,
        len,
        raw: &r.data[start..r.pos],
    })
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], InferError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(InferError::ArithmeticOverflow)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| InferError::InvalidFormat("unexpected end of GGUF file".into()))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], InferError> {
        self.take(N)?
            .try_into()
            .map_err(|_| InferError::InvalidFormat("short read".into()))
    }

    fn read_u8(&mut self) -> Result<u8, InferError> {
        Ok(self.read_array::<1>()?[0])
    }

    fn read_u16(&mut self) -> Result<u16, InferError> {
        Ok(u16::from_le_bytes(self.read_array()?))
    }

    fn read_i16(&mut self) -> Result<i16, InferError> {
        Ok(i16::from_le_bytes(self.read_array()?))
    }

    fn read_u32(&mut self) -> Result<u32, InferError> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_i32(&mut self) -> Result<i32, InferError> {
        Ok(i32::from_le_bytes(self.read_array()?))
    }

    fn read_u64(&mut self) -> Result<u64, InferError> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn read_i64(&mut self) -> Result<i64, InferError> {
        Ok(i64::from_le_bytes(self.read_array()?))
    }

    fn read_f32(&mut self) -> Result<f32, InferError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, InferError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_str(&mut self) -> Result<&'a str, InferError> {
        let len = usize::try_from(self.read_u64()?).map_err(|_| InferError::ArithmeticOverflow)?;
        let bytes = self.take(len)?;
        core::str::from_utf8(bytes)
            .map_err(|_| InferError::InvalidFormat("invalid UTF-8 string".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_header(buf: &mut Vec<u8>, tensor_count: u64, metadata_kv_count: u64) {
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&metadata_kv_count.to_le_bytes());
    }

    fn pad_to(buf: &mut Vec<u8>, alignment: usize) {
        let rem = buf.len() % alignment;
        if rem != 0 {
            buf.resize(buf.len() + (alignment - rem), 0);
        }
    }

    fn build_minimal_gguf(alignment: u32, tensor_offset: u64, payload_len: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        push_header(&mut buf, 1, 2);

        // KV 1: general.architecture = "llama"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "llama");

        // KV 2: general.alignment = alignment
        push_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&alignment.to_le_bytes());

        // Tensor 0: "blk.0.attn_norm.weight", 1D [4], F32 (16 bytes)
        push_str(&mut buf, "blk.0.attn_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&tensor_offset.to_le_bytes());

        let align = if alignment >= 8 && alignment.is_multiple_of(8) {
            alignment as usize
        } else {
            DEFAULT_ALIGNMENT as usize
        };
        pad_to(&mut buf, align);
        buf.resize(buf.len() + payload_len, 0x3F);
        buf
    }

    #[test]
    fn parses_valid_minimal_gguf_v3() {
        let bytes = build_minimal_gguf(32, 0, 16);
        let gguf = GgufFile::parse(&bytes).expect("valid minimal GGUF");

        assert_eq!(gguf.header.version, 3);
        assert_eq!(gguf.header.tensor_count, 1);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(
            gguf.get_metadata("general.architecture"),
            Some(&MetadataValue::String("llama"))
        );
        // Header (24) + KVs (45 + 33) + TensorInfo (54) = 156 -> padded to 160.
        assert_eq!(gguf.data_offset, 160);
        assert_eq!(gguf.tensors[0].dims(), &[4]);
        assert_eq!(gguf.tensors[0].byte_len().unwrap(), Some(16));
        assert_eq!(
            gguf.tensor_bytes(&gguf.tensors[0]).unwrap().unwrap().len(),
            16
        );
    }

    #[test]
    fn parses_typed_array_views_and_rejects_invalid_bool_array() {
        let mut buf = Vec::new();
        push_header(&mut buf, 0, 3);

        push_str(&mut buf, "strs");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "hi");
        push_str(&mut buf, "ok");

        push_str(&mut buf, "ints");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&(-3i32).to_le_bytes());
        buf.extend_from_slice(&42i32.to_le_bytes());

        push_str(&mut buf, "floats");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&1.5f32.to_le_bytes());
        buf.extend_from_slice(&(-2.0f32).to_le_bytes());

        pad_to(&mut buf, DEFAULT_ALIGNMENT as usize);

        let gguf = GgufFile::parse(&buf).expect("valid array views");
        let Some(MetadataValue::Array(strs)) = gguf.get_metadata("strs") else {
            panic!("expected string array");
        };
        let parsed_strs: Vec<&str> = strs
            .iter_str()
            .expect("str iter")
            .collect::<Result<_, _>>()
            .expect("valid strs");
        assert_eq!(parsed_strs, vec!["hi", "ok"]);
        assert!(strs.iter_i32().is_err());

        let Some(MetadataValue::Array(ints)) = gguf.get_metadata("ints") else {
            panic!("expected i32 array");
        };
        assert_eq!(
            ints.iter_i32().expect("i32 iter").collect::<Vec<_>>(),
            vec![-3, 42]
        );

        let Some(MetadataValue::Array(floats)) = gguf.get_metadata("floats") else {
            panic!("expected f32 array");
        };
        assert_eq!(
            floats.iter_f32().expect("f32 iter").collect::<Vec<_>>(),
            vec![1.5, -2.0]
        );

        let mut bad_bool = Vec::new();
        push_header(&mut bad_bool, 0, 1);
        push_str(&mut bad_bool, "flags");
        bad_bool.extend_from_slice(&9u32.to_le_bytes());
        bad_bool.extend_from_slice(&7u32.to_le_bytes());
        bad_bool.extend_from_slice(&2u64.to_le_bytes());
        bad_bool.extend_from_slice(&[0u8, 2u8]);
        let err = GgufFile::parse(&bad_bool).expect_err("invalid bool in array must fail");
        assert!(
            matches!(&err, InferError::InvalidFormat(msg) if msg.contains("bool")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = build_minimal_gguf(32, 0, 16);
        bytes[0] = b'X';
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_misaligned_tensor_offset() {
        let bytes = build_minimal_gguf(32, 4, 20);
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_truncated_tensor_data() {
        let bytes = build_minimal_gguf(32, 0, 8);
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_invalid_alignment() {
        let bytes = build_minimal_gguf(12, 0, 16);
        assert!(matches!(
            GgufFile::parse(&bytes),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_forged_huge_array_count_without_oom() {
        let mut buf = Vec::new();
        push_header(&mut buf, 0, 1);
        push_str(&mut buf, "evil.arr");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&0u32.to_le_bytes()); // UINT8 elements
        buf.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            GgufFile::parse(&buf),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_invalid_bool_byte() {
        let mut buf = Vec::new();
        push_header(&mut buf, 0, 1);
        push_str(&mut buf, "general.flag");
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.push(2);
        assert!(matches!(
            GgufFile::parse(&buf),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_deeply_nested_arrays() {
        let mut buf = Vec::new();
        push_header(&mut buf, 0, 1);
        push_str(&mut buf, "evil.nested");
        buf.extend_from_slice(&9u32.to_le_bytes()); // outer ARRAY (depth 0)
        for _ in 0..MAX_ARRAY_DEPTH {
            buf.extend_from_slice(&9u32.to_le_bytes()); // elem_type = ARRAY
            buf.extend_from_slice(&1u64.to_le_bytes()); // count = 1
        }
        buf.extend_from_slice(&0u32.to_le_bytes()); // leaf elem_type = UINT8
        buf.extend_from_slice(&0u64.to_le_bytes()); // count = 0

        let err = GgufFile::parse(&buf).expect_err("deep nesting must fail");
        assert!(
            matches!(&err, InferError::InvalidFormat(msg) if msg.contains("nesting")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn rejects_duplicate_metadata_key() {
        let mut buf = Vec::new();
        push_header(&mut buf, 0, 2);
        for _ in 0..2 {
            push_str(&mut buf, "general.alignment");
            buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
            buf.extend_from_slice(&32u32.to_le_bytes());
        }

        let err = GgufFile::parse(&buf).expect_err("duplicate key must fail");
        assert!(
            matches!(&err, InferError::InvalidFormat(msg) if msg.contains("duplicate")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn rejects_overlapping_tensors() {
        let mut buf = Vec::new();
        push_header(&mut buf, 2, 0);
        for name in ["a", "b"] {
            push_str(&mut buf, name);
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&16u64.to_le_bytes()); // F32 [16] = 64 bytes
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&0u64.to_le_bytes()); // both at offset 0
        }
        pad_to(&mut buf, DEFAULT_ALIGNMENT as usize);
        buf.resize(buf.len() + 64, 0x3F);

        let err = GgufFile::parse(&buf).expect_err("overlapping tensors must fail");
        assert!(
            matches!(&err, InferError::InvalidFormat(msg) if msg.contains("overlap")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn rejects_unaligned_quantized_row_dim() {
        let mut buf = Vec::new();
        push_header(&mut buf, 1, 0);
        push_str(&mut buf, "q");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&33u64.to_le_bytes()); // inner dim not divisible by 32
        buf.extend_from_slice(&32u64.to_le_bytes()); // total 1056 IS divisible by 32
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0 (block_elems = 32, bytes = 18)
        buf.extend_from_slice(&0u64.to_le_bytes());
        pad_to(&mut buf, DEFAULT_ALIGNMENT as usize);
        buf.resize(buf.len() + (1056 / 32) * 18, 0);

        let err = GgufFile::parse(&buf).expect_err("unaligned Q4_0 row must fail");
        assert!(
            matches!(&err, InferError::InvalidFormat(msg) if msg.contains("block size")),
            "unexpected error: {err:?}"
        );
    }
}
