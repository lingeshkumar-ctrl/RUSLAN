//! Safe, zero-dependency scalar quantization, dequantization, and dot-product kernels.
//!
//! Serves as the numerical ground truth for `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0`
//! before layering in `AVX2`/`FMA` and `NEON` SIMD backends.

use crate::k_quants::{
    vec_dot_q4_k_f32, vec_dot_q4_k_f32_raw, vec_dot_q5_k_f32, vec_dot_q5_k_f32_raw,
    vec_dot_q6_k_f32, vec_dot_q6_k_f32_raw,
};
use infer_core::InferError;
use infer_core::gguf::GgmlType;

/// Number of weights per GGML `Q8_0` block.
pub const QK8_0: usize = 32;
/// Serialized byte length of one `Q8_0` block (`f16` scale + 32 `i8` values).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Number of weights per GGML `Q4_0` block.
pub const QK4_0: usize = 32;
/// Serialized byte length of one `Q4_0` block (`f16` scale + 16 packed nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Converts an IEEE-754 binary16 (`f16`) bit pattern to `f32`.
///
/// Preserves signed zero, subnormals, infinities, and NaN payloads.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x001F);
    let mant = u32::from(bits & 0x03FF);

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: shift left until the leading 1 lands at bit 10.
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        // Re-bias exponent from f16 bias (15) to f32 bias (127).
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

/// Converts an `f32` value to IEEE-754 binary16 (`f16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0x00FF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        // Quiet NaN while keeping payload non-zero.
        let q_mant = ((mant >> 13) | 0x0200) as u16;
        return sign | 0x7C00 | q_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }

    if unbiased >= -14 {
        let half_exp = ((unbiased + 15) as u32) << 10;
        let shifted = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (shifted & 1) == 1);
        let rounded = half_exp + shifted + u32::from(round_up);
        // Carrying out of the mantissa naturally increments the exponent (up to 0x7C00 Inf).
        return sign | (rounded as u16);
    }

    if unbiased >= -25 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-1 - unbiased) as u32; // Range: 14..=24.
        let half = 1u32 << (shift - 1);
        let shifted = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let round_up = rem > half || (rem == half && (shifted & 1) == 1);
        return sign | ((shifted + u32::from(round_up)) as u16);
    }

    sign
}

/// Converts a `bfloat16` bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Decodes little-endian `F32` bytes into `dst`.
pub fn dequantize_f32(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (chunks, rem) = src.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "F32 buffer length ({}) is not a multiple of 4",
            src.len()
        )));
    }
    if chunks.len() != dst.len() {
        return Err(InferError::InvalidFormat(format!(
            "F32 element count ({}) != dst length ({})",
            chunks.len(),
            dst.len()
        )));
    }
    for (bytes, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = f32::from_le_bytes(*bytes);
    }
    Ok(())
}

/// Decodes little-endian `F16` bytes into `dst`.
pub fn dequantize_f16(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (chunks, rem) = src.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "F16 buffer length ({}) is not a multiple of 2",
            src.len()
        )));
    }
    if chunks.len() != dst.len() {
        return Err(InferError::InvalidFormat(format!(
            "F16 element count ({}) != dst length ({})",
            chunks.len(),
            dst.len()
        )));
    }
    for (bytes, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = f16_to_f32(u16::from_le_bytes(*bytes));
    }
    Ok(())
}

/// Decodes little-endian `BF16` bytes into `dst`.
pub fn dequantize_bf16(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (chunks, rem) = src.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "BF16 buffer length ({}) is not a multiple of 2",
            src.len()
        )));
    }
    if chunks.len() != dst.len() {
        return Err(InferError::InvalidFormat(format!(
            "BF16 element count ({}) != dst length ({})",
            chunks.len(),
            dst.len()
        )));
    }
    for (bytes, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = bf16_to_f32(u16::from_le_bytes(*bytes));
    }
    Ok(())
}

/// Dequantizes GGML `Q8_0` blocks into `dst`.
pub fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<Q8_0_BLOCK_BYTES>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 buffer length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK8_0>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 dst length ({}) is not a multiple of {QK8_0}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (block, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for (&q, dst_val) in block[2..].iter().zip(out.iter_mut()) {
            *dst_val = f32::from(i8::from_le_bytes([q])) * d;
        }
    }
    Ok(())
}

/// Quantizes `f32` values into GGML `Q8_0` blocks.
pub fn quantize_q8_0(src: &[f32], dst: &mut [u8]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<QK8_0>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 src length ({}) is not a multiple of {QK8_0}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q8_0_BLOCK_BYTES>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 dst length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 src block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (vals, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let mut amax = 0.0f32;
        for &v in vals {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let [d_lo, d_hi] = f32_to_f16(d).to_le_bytes();
        out[0] = d_lo;
        out[1] = d_hi;
        for (&v, dst_q) in vals.iter().zip(&mut out[2..]) {
            let qi = (v * id).round().clamp(-127.0, 127.0) as i8;
            *dst_q = qi.to_le_bytes()[0];
        }
    }
    Ok(())
}

/// Dequantizes GGML `Q4_0` blocks into `dst` (split-half nibble packing).
pub fn dequantize_q4_0(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<Q4_0_BLOCK_BYTES>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 buffer length ({}) is not a multiple of {Q4_0_BLOCK_BYTES}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK4_0>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 dst length ({}) is not a multiple of {QK4_0}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (block, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let (out_lo, out_hi) = out.split_at_mut(16);
        for ((&packed, dst0), dst1) in block[2..]
            .iter()
            .zip(out_lo.iter_mut())
            .zip(out_hi.iter_mut())
        {
            let x0 = i32::from(packed & 0x0F) - 8;
            let x1 = i32::from(packed >> 4) - 8;
            *dst0 = (x0 as f32) * d;
            *dst1 = (x1 as f32) * d;
        }
    }
    Ok(())
}

/// Quantizes `f32` values into GGML `Q4_0` blocks (matching `ggml-quants.c`).
pub fn quantize_q4_0(src: &[f32], dst: &mut [u8]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<QK4_0>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 src length ({}) is not a multiple of {QK4_0}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<Q4_0_BLOCK_BYTES>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 dst length ({}) is not a multiple of {Q4_0_BLOCK_BYTES}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 src block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (vals, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in vals {
            let av = v.abs();
            if av > amax {
                amax = av;
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let [d_lo, d_hi] = f32_to_f16(d).to_le_bytes();
        out[0] = d_lo;
        out[1] = d_hi;

        let (lo_half, hi_half) = vals.split_at(16);
        for ((&v0, &v1), out_byte) in lo_half.iter().zip(hi_half.iter()).zip(&mut out[2..]) {
            let xi0 = (v0 * id + 8.5).clamp(0.0, 15.0) as u8;
            let xi1 = (v1 * id + 8.5).clamp(0.0, 15.0) as u8;
            *out_byte = xi0 | (xi1 << 4);
        }
    }
    Ok(())
}

/// Scalar `f32` · `f32` dot product.
pub fn vec_dot_f32(a: &[f32], b: &[f32]) -> Result<f32, InferError> {
    if a.len() != b.len() {
        return Err(InferError::InvalidFormat(format!(
            "dot product length mismatch: {} != {}",
            a.len(),
            b.len()
        )));
    }
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    Ok(sum)
}

/// Scalar dot product between little-endian `F16` bytes and `f32`.
pub fn vec_dot_f16_f32(a_f16: &[u8], b: &[f32]) -> Result<f32, InferError> {
    let (chunks, rem) = a_f16.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "F16 buffer length ({}) is not a multiple of 2",
            a_f16.len()
        )));
    }
    if chunks.len() != b.len() {
        return Err(InferError::InvalidFormat(format!(
            "F16/F32 dot length mismatch: {} != {}",
            chunks.len(),
            b.len()
        )));
    }
    let mut sum = 0.0f32;
    for (bytes, &y) in chunks.iter().zip(b.iter()) {
        sum += f16_to_f32(u16::from_le_bytes(*bytes)) * y;
    }
    Ok(sum)
}

/// Scalar dot product between little-endian `BF16` bytes and `f32`.
pub fn vec_dot_bf16_f32(a_bf16: &[u8], b: &[f32]) -> Result<f32, InferError> {
    let (chunks, rem) = a_bf16.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "BF16 buffer length ({}) is not a multiple of 2",
            a_bf16.len()
        )));
    }
    if chunks.len() != b.len() {
        return Err(InferError::InvalidFormat(format!(
            "BF16/F32 dot length mismatch: {} != {}",
            chunks.len(),
            b.len()
        )));
    }
    let mut sum = 0.0f32;
    for (bytes, &y) in chunks.iter().zip(b.iter()) {
        sum += bf16_to_f32(u16::from_le_bytes(*bytes)) * y;
    }
    Ok(sum)
}

/// Scalar dot product between little-endian `F32` bytes and `f32`.
pub fn vec_dot_f32_bytes(a_f32: &[u8], b: &[f32]) -> Result<f32, InferError> {
    let (chunks, rem) = a_f32.as_chunks::<4>();
    if !rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "F32 buffer length ({}) is not a multiple of 4",
            a_f32.len()
        )));
    }
    if chunks.len() != b.len() {
        return Err(InferError::InvalidFormat(format!(
            "F32 dot length mismatch: {} != {}",
            chunks.len(),
            b.len()
        )));
    }
    let mut sum = 0.0f32;
    for (bytes, &y) in chunks.iter().zip(b.iter()) {
        sum += f32::from_le_bytes(*bytes) * y;
    }
    Ok(sum)
}

/// Scalar dot product between `Q8_0` weight bytes and an `f32` vector.
pub fn vec_dot_q8_0_f32(q8_bytes: &[u8], x: &[f32]) -> Result<f32, InferError> {
    let (q8_blocks, q8_rem) = q8_bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
    if !q8_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 buffer length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            q8_bytes.len()
        )));
    }
    let (x_blocks, x_rem) = x.as_chunks::<QK8_0>();
    if !x_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 x length ({}) is not a multiple of {QK8_0}",
            x.len()
        )));
    }
    if q8_blocks.len() != x_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0/F32 block count mismatch: {} != {}",
            q8_blocks.len(),
            x_blocks.len()
        )));
    }

    let mut sumf = 0.0f32;
    for (block, xv) in q8_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let mut block_sum = 0.0f32;
        for (&q, &y) in block[2..].iter().zip(xv.iter()) {
            block_sum += f32::from(i8::from_le_bytes([q])) * y;
        }
        sumf += block_sum * d;
    }
    Ok(sumf)
}

/// Scalar GGML integer dot product between two `Q8_0` block slices.
pub fn vec_dot_q8_0_q8_0(a_q8: &[u8], b_q8: &[u8]) -> Result<f32, InferError> {
    let (a_blocks, a_rem) = a_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
    if !a_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 buffer a length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            a_q8.len()
        )));
    }
    let (b_blocks, b_rem) = b_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
    if !b_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 buffer b length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            b_q8.len()
        )));
    }
    if a_blocks.len() != b_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0/Q8_0 block count mismatch: {} != {}",
            a_blocks.len(),
            b_blocks.len()
        )));
    }

    let mut sumf = 0.0f32;
    for (ab, bb) in a_blocks.iter().zip(b_blocks.iter()) {
        let da = f16_to_f32(u16::from_le_bytes([ab[0], ab[1]]));
        let db = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
        let mut sumi = 0i32;
        for (&qa, &qb) in ab[2..].iter().zip(&bb[2..]) {
            sumi += i32::from(i8::from_le_bytes([qa])) * i32::from(i8::from_le_bytes([qb]));
        }
        sumf += (sumi as f32) * da * db;
    }
    Ok(sumf)
}

/// Scalar dot product between `Q4_0` weight bytes and an `f32` vector.
pub fn vec_dot_q4_0_f32(q4_bytes: &[u8], x: &[f32]) -> Result<f32, InferError> {
    let (q4_blocks, q4_rem) = q4_bytes.as_chunks::<Q4_0_BLOCK_BYTES>();
    if !q4_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 buffer length ({}) is not a multiple of {Q4_0_BLOCK_BYTES}",
            q4_bytes.len()
        )));
    }
    let (x_blocks, x_rem) = x.as_chunks::<QK4_0>();
    if !x_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 x length ({}) is not a multiple of {QK4_0}",
            x.len()
        )));
    }
    if q4_blocks.len() != x_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0/F32 block count mismatch: {} != {}",
            q4_blocks.len(),
            x_blocks.len()
        )));
    }

    let mut sumf = 0.0f32;
    for (block, xv) in q4_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let (x_lo, x_hi) = xv.split_at(16);
        let mut block_sum = 0.0f32;
        for ((&packed, &y0), &y1) in block[2..].iter().zip(x_lo.iter()).zip(x_hi.iter()) {
            let x0 = i32::from(packed & 0x0F) - 8;
            let x1 = i32::from(packed >> 4) - 8;
            block_sum += (x0 as f32) * y0 + (x1 as f32) * y1;
        }
        sumf += block_sum * d;
    }
    Ok(sumf)
}

/// Scalar GGML integer dot product between `Q4_0` weights and `Q8_0` activations.
pub fn vec_dot_q4_0_q8_0(q4_bytes: &[u8], q8_bytes: &[u8]) -> Result<f32, InferError> {
    let (q4_blocks, q4_rem) = q4_bytes.as_chunks::<Q4_0_BLOCK_BYTES>();
    if !q4_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0 buffer length ({}) is not a multiple of {Q4_0_BLOCK_BYTES}",
            q4_bytes.len()
        )));
    }
    let (q8_blocks, q8_rem) = q8_bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
    if !q8_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_0 buffer length ({}) is not a multiple of {Q8_0_BLOCK_BYTES}",
            q8_bytes.len()
        )));
    }
    if q4_blocks.len() != q8_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_0/Q8_0 block count mismatch: {} != {}",
            q4_blocks.len(),
            q8_blocks.len()
        )));
    }

    let mut sumf = 0.0f32;
    for (q4, q8) in q4_blocks.iter().zip(q8_blocks.iter()) {
        let d4 = f16_to_f32(u16::from_le_bytes([q4[0], q4[1]]));
        let d8 = f16_to_f32(u16::from_le_bytes([q8[0], q8[1]]));
        let q8_lo = &q8[2..18];
        let q8_hi = &q8[18..34];

        let mut sumi = 0i32;
        for ((&packed, &y0), &y1) in q4[2..].iter().zip(q8_lo.iter()).zip(q8_hi.iter()) {
            let x0 = i32::from(packed & 0x0F) - 8;
            let x1 = i32::from(packed >> 4) - 8;
            let yi0 = i32::from(i8::from_le_bytes([y0]));
            let yi1 = i32::from(i8::from_le_bytes([y1]));
            sumi += x0 * yi0 + x1 * yi1;
        }
        sumf += (sumi as f32) * d4 * d8;
    }
    Ok(sumf)
}

/// Computes `out = W * x` for a row-major quantized matrix of shape `[rows, cols]`.
///
/// Validates dimensions and exact byte sizing before looping over rows.
pub fn matvec_scalar(
    ggml_type: GgmlType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    if rows == 0 || cols == 0 {
        return Err(InferError::InvalidFormat(
            "matvec dimensions must be greater than 0".into(),
        ));
    }
    if x.len() != cols {
        return Err(InferError::InvalidFormat(format!(
            "matvec x length ({}) != cols ({cols})",
            x.len()
        )));
    }
    if out.len() != rows {
        return Err(InferError::InvalidFormat(format!(
            "matvec out length ({}) != rows ({rows})",
            out.len()
        )));
    }

    let (block_elems_u64, block_bytes_u64) = ggml_type.block_geometry().ok_or_else(|| {
        InferError::InvalidFormat(format!("unsupported matvec tensor type: {ggml_type:?}"))
    })?;
    let block_elems =
        usize::try_from(block_elems_u64).map_err(|_| InferError::ArithmeticOverflow)?;
    let block_bytes =
        usize::try_from(block_bytes_u64).map_err(|_| InferError::ArithmeticOverflow)?;

    if block_elems > 1 && !cols.is_multiple_of(block_elems) {
        return Err(InferError::InvalidFormat(format!(
            "matvec cols ({cols}) is not a multiple of block size ({block_elems}) for {ggml_type:?}"
        )));
    }
    let row_bytes = (cols / block_elems)
        .checked_mul(block_bytes)
        .ok_or(InferError::ArithmeticOverflow)?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or(InferError::ArithmeticOverflow)?;
    if weights.len() != total_bytes {
        return Err(InferError::InvalidFormat(format!(
            "matvec weight byte length ({}) != expected ({total_bytes})",
            weights.len()
        )));
    }

    let dot_fn: fn(&[u8], &[f32]) -> Result<f32, InferError> = match ggml_type {
        GgmlType::F32 => vec_dot_f32_bytes,
        GgmlType::F16 => vec_dot_f16_f32,
        GgmlType::BF16 => vec_dot_bf16_f32,
        GgmlType::Q8_0 => vec_dot_q8_0_f32,
        GgmlType::Q4_0 => vec_dot_q4_0_f32,
        GgmlType::Q4K => vec_dot_q4_k_f32,
        GgmlType::Q5K => vec_dot_q5_k_f32,
        GgmlType::Q6K => vec_dot_q6_k_f32,
        other => {
            return Err(InferError::InvalidFormat(format!(
                "matvec scalar kernel not yet implemented for {other:?}"
            )));
        }
    };

    for (row_idx, dst) in out.iter_mut().enumerate() {
        let start = row_idx * row_bytes;
        *dst = dot_fn(&weights[start..start + row_bytes], x)?;
    }
    Ok(())
}

/// Dispatches a pre-validated contiguous row range with `f32` activations.
pub fn matvec_f32_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) {
    if crate::simd::try_matvec_f32_rows(ggml_type, weights, start_row, row_bytes, x, out) {
        return;
    }
    let start = start_row * row_bytes;
    let slice = &weights[start..start + out.len() * row_bytes];
    match ggml_type {
        GgmlType::F32 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_f32_bytes_raw(row, x);
            }
        }
        GgmlType::F16 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_f16_f32(row, x).expect("validated F16 row");
            }
        }
        GgmlType::BF16 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_bf16_f32(row, x).expect("validated BF16 row");
            }
        }
        GgmlType::Q8_0 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q8_0_f32(row, x).expect("validated Q8_0 row");
            }
        }
        GgmlType::Q4_0 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q4_0_f32(row, x).expect("validated Q4_0 row");
            }
        }
        GgmlType::Q4K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q4_k_f32_raw(row, x);
            }
        }
        GgmlType::Q5K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q5_k_f32_raw(row, x);
            }
        }
        GgmlType::Q6K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q6_k_f32_raw(row, x);
            }
        }
        other => unreachable!("unsupported matvec_f32_rows type: {other:?}"),
    }
}

/// Dispatches a pre-validated contiguous row range for `Q8_0`/`Q4_0` with `Q8_0` activations.
pub fn matvec_q8_0_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8: &[u8],
    out: &mut [f32],
) {
    if crate::simd::try_matvec_q8_0_rows(ggml_type, weights, start_row, row_bytes, x_q8, out) {
        return;
    }
    let start = start_row * row_bytes;
    let slice = &weights[start..start + out.len() * row_bytes];
    match ggml_type {
        GgmlType::Q8_0 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q8_0_q8_0_raw(row, x_q8);
            }
        }
        GgmlType::Q4_0 => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q4_0_q8_0_raw(row, x_q8);
            }
        }
        other => unreachable!("unsupported matvec_q8_0_rows type: {other:?}"),
    }
}

#[inline]
fn vec_dot_f32_bytes_raw(a_f32: &[u8], b: &[f32]) -> f32 {
    let (a4, a_rem) = a_f32.as_chunks::<16>();
    let (b4, b_rem) = b.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (bytes, y) in a4.iter().zip(b4.iter()) {
        s0 += f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) * y[0];
        s1 += f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) * y[1];
        s2 += f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) * y[2];
        s3 += f32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) * y[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (bytes, &y) in a_rem.as_chunks::<4>().0.iter().zip(b_rem.iter()) {
        sum += f32::from_le_bytes(*bytes) * y;
    }
    sum
}

#[inline]
fn vec_dot_q8_0_q8_0_raw(a_q8: &[u8], b_q8: &[u8]) -> f32 {
    let (a_blocks, _) = a_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (b_blocks, _) = b_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
    let mut sumf = 0.0f32;
    for (ab, bb) in a_blocks.iter().zip(b_blocks.iter()) {
        let da = f16_to_f32(u16::from_le_bytes([ab[0], ab[1]]));
        let db = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
        let (a4, _) = ab[2..].as_chunks::<4>();
        let (b4, _) = bb[2..].as_chunks::<4>();
        let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
        for (qa, qb) in a4.iter().zip(b4.iter()) {
            s0 += i32::from(i8::from_le_bytes([qa[0]])) * i32::from(i8::from_le_bytes([qb[0]]));
            s1 += i32::from(i8::from_le_bytes([qa[1]])) * i32::from(i8::from_le_bytes([qb[1]]));
            s2 += i32::from(i8::from_le_bytes([qa[2]])) * i32::from(i8::from_le_bytes([qb[2]]));
            s3 += i32::from(i8::from_le_bytes([qa[3]])) * i32::from(i8::from_le_bytes([qb[3]]));
        }
        sumf += (((s0 + s1) + (s2 + s3)) as f32) * (da * db);
    }
    sumf
}

#[inline]
fn vec_dot_q4_0_q8_0_raw(q4_bytes: &[u8], q8_bytes: &[u8]) -> f32 {
    let (q4_blocks, _) = q4_bytes.as_chunks::<Q4_0_BLOCK_BYTES>();
    let (q8_blocks, _) = q8_bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
    let mut sumf = 0.0f32;
    for (q4, q8) in q4_blocks.iter().zip(q8_blocks.iter()) {
        let d4 = f16_to_f32(u16::from_le_bytes([q4[0], q4[1]]));
        let d8 = f16_to_f32(u16::from_le_bytes([q8[0], q8[1]]));
        let (q8_lo, q8_hi) = (&q8[2..18], &q8[18..34]);
        let (mut s_lo, mut s_hi) = (0i32, 0i32);
        for ((&packed, &y0), &y1) in q4[2..].iter().zip(q8_lo.iter()).zip(q8_hi.iter()) {
            s_lo += (i32::from(packed & 0x0F) - 8) * i32::from(i8::from_le_bytes([y0]));
            s_hi += (i32::from(packed >> 4) - 8) * i32::from(i8::from_le_bytes([y1]));
        }
        sumf += ((s_lo + s_hi) as f32) * (d4 * d8);
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn f16_special_values_and_subnormals_round_trip() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);

        // Smallest positive subnormal: 2^-24.
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f16_to_f32(0x0001), min_sub);
        assert_eq!(f32_to_f16(min_sub), 0x0001);
        // Exact tie halfway to smallest subnormal rounds to even (0).
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        // Strictly above halfway rounds up to 0x0001.
        assert_eq!(f32_to_f16(2.0f32.powi(-25) * 1.01), 0x0001);

        // Largest subnormal.
        let max_sub = 2.0f32.powi(-14) * (1023.0 / 1024.0);
        assert_eq!(f16_to_f32(0x03FF), max_sub);
        assert_eq!(f32_to_f16(max_sub), 0x03FF);

        // Normals, overflow, Inf, NaN.
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f32_to_f16(-3.5), 0xC300);
        assert_eq!(f16_to_f32(0x7BFF), 65_504.0);
        assert_eq!(f32_to_f16(65_520.0), 0x7C00); // exact tie rounds to even (Inf)
        assert_eq!(f32_to_f16(100_000.0), 0x7C00);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn bf16_converts_high_half_exactly() {
        let bits = 0x3F80u16; // 1.0 in bf16
        assert_eq!(bf16_to_f32(bits), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }

    #[test]
    fn q8_0_quantize_dequantize_and_dot_parity() {
        let mut w = [0.0f32; QK8_0];
        let mut x = [0.0f32; QK8_0];
        for (i, (wi, xi)) in w.iter_mut().zip(x.iter_mut()).enumerate() {
            *wi = ((i as f32) - 16.0) * 0.125;
            *xi = ((i as f32) * 0.25) - 3.5;
        }

        let mut qw = [0u8; Q8_0_BLOCK_BYTES];
        let mut qx = [0u8; Q8_0_BLOCK_BYTES];
        quantize_q8_0(&w, &mut qw).expect("quantize w");
        quantize_q8_0(&x, &mut qx).expect("quantize x");

        let mut deq_w = [0.0f32; QK8_0];
        let mut deq_x = [0.0f32; QK8_0];
        dequantize_q8_0(&qw, &mut deq_w).expect("dequantize w");
        dequantize_q8_0(&qx, &mut deq_x).expect("dequantize x");

        for (&orig, &rec) in w.iter().zip(deq_w.iter()) {
            assert!(approx_eq(orig, rec, 0.03), "orig={orig} rec={rec}");
        }

        let ref_f32 = vec_dot_f32(&deq_w, &x).expect("ref f32");
        let got_f32 = vec_dot_q8_0_f32(&qw, &x).expect("q8 f32");
        assert!(approx_eq(ref_f32, got_f32, 1e-4));

        let ref_q8 = vec_dot_f32(&deq_w, &deq_x).expect("ref q8");
        let got_q8 = vec_dot_q8_0_q8_0(&qw, &qx).expect("q8 q8");
        assert!(approx_eq(ref_q8, got_q8, 1e-3));

        // Zero block must not produce NaN.
        let zeros = [0.0f32; QK8_0];
        let mut qz = [0u8; Q8_0_BLOCK_BYTES];
        quantize_q8_0(&zeros, &mut qz).expect("quantize zeros");
        let mut out_z = [1.0f32; QK8_0];
        dequantize_q8_0(&qz, &mut out_z).expect("dequantize zeros");
        assert!(out_z.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q4_0_split_half_layout_and_dot_parity() {
        // Hand-build a Q4_0 block with scale d = 0.5:
        // byte j packs lo nibble (index j) and hi nibble (index j + 16).
        let mut raw = [0u8; Q4_0_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.5).to_le_bytes();
        raw[0] = d0;
        raw[1] = d1;
        // Byte 0: lo = 9 (+1 -> +0.5), hi = 6 (-2 -> -1.0)
        raw[2] = 9 | (6 << 4);
        // Byte 1: lo = 0 (-8 -> -4.0), hi = 15 (+7 -> +3.5)
        raw[3] = 15 << 4;
        for b in &mut raw[4..] {
            *b = 8 | (8 << 4); // zeros
        }

        let mut deq = [0.0f32; QK4_0];
        dequantize_q4_0(&raw, &mut deq).expect("dequantize manual Q4_0");
        assert_eq!(deq[0], 0.5);
        assert_eq!(deq[16], -1.0);
        assert_eq!(deq[1], -4.0);
        assert_eq!(deq[17], 3.5);
        assert_eq!(deq[2], 0.0);
        assert_eq!(deq[31], 0.0);

        // Quantize -> dequantize -> dot parity against Q8_0 activations.
        let mut x = [0.0f32; QK4_0];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((i as f32) - 15.5) * 0.2;
        }
        let mut qx = [0u8; Q8_0_BLOCK_BYTES];
        quantize_q8_0(&x, &mut qx).expect("quantize x");
        let mut deq_x = [0.0f32; QK8_0];
        dequantize_q8_0(&qx, &mut deq_x).expect("dequantize x");

        let ref_f32 = vec_dot_f32(&deq, &x).expect("ref f32");
        let got_f32 = vec_dot_q4_0_f32(&raw, &x).expect("q4 f32");
        assert!(approx_eq(ref_f32, got_f32, 1e-4));

        let ref_q8 = vec_dot_f32(&deq, &deq_x).expect("ref q8");
        let got_q8 = vec_dot_q4_0_q8_0(&raw, &qx).expect("q4 q8");
        assert!(approx_eq(ref_q8, got_q8, 1e-3));

        // Round-trip quantize_q4_0 preserves max magnitude and stays non-NaN on zeros.
        let mut w = [0.0f32; QK4_0];
        w[0] = 4.0;
        w[16] = -2.0;
        let mut qw = [0u8; Q4_0_BLOCK_BYTES];
        quantize_q4_0(&w, &mut qw).expect("quantize q4");
        let mut rec = [0.0f32; QK4_0];
        dequantize_q4_0(&qw, &mut rec).expect("dequantize q4");
        assert!(approx_eq(rec[0], 4.0, 1e-3));
        assert!(approx_eq(rec[16], -2.0, 1e-3));

        let zeros = [0.0f32; QK4_0];
        quantize_q4_0(&zeros, &mut qw).expect("quantize zero q4");
        dequantize_q4_0(&qw, &mut rec).expect("dequantize zero q4");
        assert!(rec.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn matvec_scalar_supports_all_phase2_types_and_rejects_bad_shapes() {
        let cols = 32usize;
        let rows = 2usize;
        let mut x = [0.0f32; 32];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = (i as f32) * 0.1;
        }
        let mut row0 = [0.0f32; 32];
        let mut row1 = [0.0f32; 32];
        row0.fill(1.0);
        row1.fill(-2.0);
        let expected0: f32 = x.iter().sum();
        let expected1: f32 = -2.0 * expected0;

        // F32
        let mut w_f32 = Vec::with_capacity(rows * cols * 4);
        for v in row0.iter().chain(row1.iter()) {
            w_f32.extend_from_slice(&v.to_le_bytes());
        }
        let mut out = [0.0f32; 2];
        matvec_scalar(GgmlType::F32, &w_f32, rows, cols, &x, &mut out).expect("f32 matvec");
        assert!(approx_eq(out[0], expected0, 1e-4));
        assert!(approx_eq(out[1], expected1, 1e-4));

        // F16
        let mut w_f16 = Vec::with_capacity(rows * cols * 2);
        for &v in row0.iter().chain(row1.iter()) {
            w_f16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        matvec_scalar(GgmlType::F16, &w_f16, rows, cols, &x, &mut out).expect("f16 matvec");
        assert!(approx_eq(out[0], expected0, 1e-4));
        assert!(approx_eq(out[1], expected1, 1e-4));

        // BF16
        let mut w_bf16 = Vec::with_capacity(rows * cols * 2);
        for &v in row0.iter().chain(row1.iter()) {
            let hi = (v.to_bits() >> 16) as u16;
            w_bf16.extend_from_slice(&hi.to_le_bytes());
        }
        matvec_scalar(GgmlType::BF16, &w_bf16, rows, cols, &x, &mut out).expect("bf16 matvec");
        assert!(approx_eq(out[0], expected0, 1e-4));
        assert!(approx_eq(out[1], expected1, 1e-4));

        // Q8_0
        let mut w_q8 = [0u8; 2 * Q8_0_BLOCK_BYTES];
        quantize_q8_0(&row0, &mut w_q8[..Q8_0_BLOCK_BYTES]).expect("q8 row0");
        quantize_q8_0(&row1, &mut w_q8[Q8_0_BLOCK_BYTES..]).expect("q8 row1");
        matvec_scalar(GgmlType::Q8_0, &w_q8, rows, cols, &x, &mut out).expect("q8 matvec");
        // f16 scale rounding introduces ~6.1e-5 relative error for 1/127.
        assert!(approx_eq(out[0], expected0, expected0.abs() * 5e-4));
        assert!(approx_eq(out[1], expected1, expected1.abs() * 5e-4));

        // Q4_0
        let mut w_q4 = [0u8; 2 * Q4_0_BLOCK_BYTES];
        quantize_q4_0(&row0, &mut w_q4[..Q4_0_BLOCK_BYTES]).expect("q4 row0");
        quantize_q4_0(&row1, &mut w_q4[Q4_0_BLOCK_BYTES..]).expect("q4 row1");
        matvec_scalar(GgmlType::Q4_0, &w_q4, rows, cols, &x, &mut out).expect("q4 matvec");
        assert!(approx_eq(out[0], expected0, 1e-3));
        assert!(approx_eq(out[1], expected1, 1e-3));

        // Error paths: bad length and unimplemented type.
        assert!(matches!(
            matvec_scalar(GgmlType::Q4_0, &w_q4[..10], rows, cols, &x, &mut out),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            matvec_scalar(GgmlType::Q4K, &[], rows, cols, &x, &mut out),
            Err(InferError::InvalidFormat(_))
        ));
    }
}
