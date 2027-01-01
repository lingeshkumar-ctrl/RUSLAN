//! Safe, zero-copy GGUF tokenizer supporting both GPT-2 byte-level BPE
//! (Llama 3/3.2, Qwen2/2.5) and SentencePiece score-based BPE (Llama 1/2, Mistral).

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

use crate::InferError;
use crate::gguf::{ArrayView, GgufFile, MetadataValue, MetadataValueType};

const SPIECE_SPACE: char = '\u{2581}'; // '▁'

/// Runtime-seeded `u128` widening-multiply hasher (zero external deps, safe Rust).
#[derive(Clone, Copy, Debug)]
struct FastBuildHasher {
    seed: u64,
}

impl FastBuildHasher {
    fn new() -> Self {
        Self {
            seed: RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64),
        }
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    fn build_hasher(&self) -> Self::Hasher {
        FastHasher { state: self.seed }
    }
}

struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    fn mix(a: u64, b: u64) -> u64 {
        let p = u128::from(a).wrapping_mul(u128::from(b));
        (p as u64) ^ ((p >> 64) as u64)
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const P1: u64 = 0xA076_1D64_78BD_642F;
        const P2: u64 = 0xE703_7ED1_A0B4_28DB;
        let mut s = self.state ^ (bytes.len() as u64);
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            s = Self::mix(s ^ u64::from_ne_bytes(*chunk), P1);
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
            s = Self::mix(s ^ u64::from(u32::from_ne_bytes(*chunk)), P2);
            bytes = rest;
        }
        for &b in bytes {
            s = Self::mix(s ^ u64::from(b), P1);
        }
        self.state = s;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        const P1: u64 = 0xA076_1D64_78BD_642F;
        self.state = Self::mix(self.state ^ i, P1);
    }
}

#[inline]
fn pack_pair(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

type TokenMap<'a> = HashMap<&'a str, u32, FastBuildHasher>;
/// Maps packed `(left_id, right_id)` to `(merge_rank, merged_id)`.
type MergeMap = HashMap<u64, (u32, u32), FastBuildHasher>;

/// Tokenizer algorithm declared by `tokenizer.ggml.model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModel {
    Llama,
    Gpt2,
}

impl TokenizerModel {
    pub fn parse(name: &str) -> Result<Self, InferError> {
        match name {
            "llama" => Ok(Self::Llama),
            "gpt2" => Ok(Self::Gpt2),
            other => Err(InferError::InvalidFormat(format!(
                "unsupported tokenizer.ggml.model: '{other}'"
            ))),
        }
    }
}

/// Token classification from `tokenizer.ggml.token_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
    Other(i32),
}

impl TokenType {
    pub const fn from_i32(code: i32) -> Self {
        match code {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            other => Self::Other(other),
        }
    }

    pub const fn is_hidden_on_decode(self) -> bool {
        matches!(self, Self::Control | Self::Unused)
    }
}

/// Zero-copy tokenizer borrowing token strings straight from [`GgufFile`].
#[derive(Debug)]
pub struct Tokenizer<'a> {
    pub model: TokenizerModel,
    tokens: Vec<&'a str>,
    token_types: Vec<TokenType>,
    scores: Vec<f32>,
    token_to_id: TokenMap<'a>,
    merges: MergeMap,
    byte_tokens: [Option<u32>; 256],
    gpt2_remapped_to_byte: [u8; 68],
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
}

impl<'a> Tokenizer<'a> {
    /// Builds a validated tokenizer directly from GGUF metadata arrays.
    pub fn from_gguf(gguf: &GgufFile<'a>) -> Result<Self, InferError> {
        let model_name = match gguf.get_metadata("tokenizer.ggml.model") {
            Some(MetadataValue::String(s)) => *s,
            Some(_) => {
                return Err(InferError::InvalidFormat(
                    "tokenizer.ggml.model must be a string".into(),
                ));
            }
            None => {
                return Err(InferError::InvalidFormat(
                    "missing metadata key: 'tokenizer.ggml.model'".into(),
                ));
            }
        };
        let model = TokenizerModel::parse(model_name)?;

        let token_arr = required_array(gguf, "tokenizer.ggml.tokens", MetadataValueType::String)?;
        if token_arr.is_empty() {
            return Err(InferError::InvalidFormat(
                "tokenizer.ggml.tokens array must not be empty".into(),
            ));
        }
        let vocab_len = token_arr.len;
        if vocab_len > (u32::MAX as usize) {
            return Err(InferError::ArithmeticOverflow);
        }

        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(vocab_len)
            .map_err(|_| InferError::OutOfMemory)?;
        let mut token_to_id = HashMap::with_hasher(FastBuildHasher::new());
        token_to_id
            .try_reserve(vocab_len)
            .map_err(|_| InferError::OutOfMemory)?;

        for (idx, item) in token_arr.iter_str()?.enumerate() {
            let s = item?;
            let id = u32::try_from(idx).map_err(|_| InferError::ArithmeticOverflow)?;
            tokens.push(s);
            // Keep the first ID if a community export repeats a token string.
            token_to_id.entry(s).or_insert(id);
        }

        let token_types = match gguf.get_metadata("tokenizer.ggml.token_type") {
            None => Vec::new(),
            Some(MetadataValue::Array(arr)) if arr.elem_type == MetadataValueType::Int32 => {
                if arr.len != vocab_len {
                    return Err(InferError::InvalidFormat(format!(
                        "tokenizer.ggml.token_type length ({}) != tokens length ({vocab_len})",
                        arr.len
                    )));
                }
                let mut out = Vec::new();
                out.try_reserve_exact(vocab_len)
                    .map_err(|_| InferError::OutOfMemory)?;
                out.extend(arr.iter_i32()?.map(TokenType::from_i32));
                out
            }
            Some(_) => {
                return Err(InferError::InvalidFormat(
                    "tokenizer.ggml.token_type must be an int32 array".into(),
                ));
            }
        };

        let scores = match gguf.get_metadata("tokenizer.ggml.scores") {
            None => Vec::new(),
            Some(MetadataValue::Array(arr)) if arr.elem_type == MetadataValueType::Float32 => {
                if arr.len != vocab_len {
                    return Err(InferError::InvalidFormat(format!(
                        "tokenizer.ggml.scores length ({}) != tokens length ({vocab_len})",
                        arr.len
                    )));
                }
                let mut out = Vec::new();
                out.try_reserve_exact(vocab_len)
                    .map_err(|_| InferError::OutOfMemory)?;
                out.extend(arr.iter_f32()?);
                out
            }
            Some(_) => {
                return Err(InferError::InvalidFormat(
                    "tokenizer.ggml.scores must be a float32 array".into(),
                ));
            }
        };

        let (gpt2_byte_to_char, gpt2_remapped_to_byte) = build_gpt2_byte_tables();
        let mut byte_tokens = [None; 256];
        match model {
            TokenizerModel::Gpt2 => {
                let mut utf8 = [0u8; 4];
                for b in 0..=u8::MAX {
                    let s = gpt2_byte_to_char[usize::from(b)].encode_utf8(&mut utf8);
                    byte_tokens[usize::from(b)] = token_to_id.get(s as &str).copied();
                }
            }
            TokenizerModel::Llama => {
                for (id, &tok) in tokens.iter().enumerate() {
                    if let Some(b) = parse_byte_token(tok) {
                        let tok_id =
                            u32::try_from(id).map_err(|_| InferError::ArithmeticOverflow)?;
                        byte_tokens[usize::from(b)] = Some(tok_id);
                    }
                }
            }
        }

        let merges = if model == TokenizerModel::Gpt2 {
            load_merges(gguf, &token_to_id)?
        } else {
            HashMap::with_hasher(FastBuildHasher::new())
        };

        let bos_token_id = optional_u32(gguf, "tokenizer.ggml.bos_token_id")?;
        let eos_token_id = optional_u32(gguf, "tokenizer.ggml.eos_token_id")?;
        validate_special_id("bos_token_id", bos_token_id, vocab_len)?;
        validate_special_id("eos_token_id", eos_token_id, vocab_len)?;

        let arch_is_qwen2 = matches!(
            gguf.get_metadata("general.architecture"),
            Some(MetadataValue::String("qwen2"))
        );
        let default_add_bos = model == TokenizerModel::Llama && !arch_is_qwen2;
        let add_bos_token =
            optional_bool(gguf, "tokenizer.ggml.add_bos_token")?.unwrap_or(default_add_bos);
        let add_space_prefix = optional_bool(gguf, "tokenizer.ggml.add_space_prefix")?
            .unwrap_or(model == TokenizerModel::Llama);

        Ok(Self {
            model,
            tokens,
            token_types,
            scores,
            token_to_id,
            merges,
            byte_tokens,
            gpt2_remapped_to_byte,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_space_prefix,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn merge_count(&self) -> usize {
        self.merges.len()
    }

    pub fn token_str(&self, id: u32) -> Option<&'a str> {
        self.tokens.get(id as usize).copied()
    }

    pub fn token_type(&self, id: u32) -> TokenType {
        self.token_types
            .get(id as usize)
            .copied()
            .unwrap_or(TokenType::Normal)
    }

    /// Encodes UTF-8 text into token IDs, optionally prepending BOS.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, InferError> {
        let mut out = Vec::new();
        self.encode_into(text, add_bos, &mut out)?;
        Ok(out)
    }

    /// Encodes UTF-8 text into a caller-provided reusable buffer.
    pub fn encode_into(
        &self,
        text: &str,
        add_bos: bool,
        out: &mut Vec<u32>,
    ) -> Result<(), InferError> {
        out.clear();
        if add_bos
            && self.add_bos_token
            && let Some(bos) = self.bos_token_id
        {
            out.push(bos);
        }
        if text.is_empty() {
            return Ok(());
        }

        match self.model {
            TokenizerModel::Gpt2 => self.encode_gpt2(text, out),
            TokenizerModel::Llama => self.encode_llama(text, out),
        }
    }

    /// Decodes token IDs back into UTF-8 text, skipping control and unused tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String, InferError> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            let piece = self.tokens.get(idx).ok_or_else(|| {
                InferError::InvalidFormat(format!(
                    "token id ({id}) out of range (vocab={})",
                    self.tokens.len()
                ))
            })?;
            let ty = self.token_type(id);
            if ty.is_hidden_on_decode() {
                continue;
            }

            match self.model {
                TokenizerModel::Gpt2 => {
                    if ty == TokenType::UserDefined {
                        bytes.extend_from_slice(piece.as_bytes());
                    } else {
                        for ch in piece.chars() {
                            if let Some(b) = self.gpt2_char_to_byte(ch) {
                                bytes.push(b);
                            } else {
                                let mut utf8 = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            }
                        }
                    }
                }
                TokenizerModel::Llama => {
                    if ty == TokenType::Byte {
                        if let Some(b) = parse_byte_token(piece) {
                            bytes.push(b);
                        } else {
                            bytes.extend_from_slice(piece.as_bytes());
                        }
                    } else if let Some(b) = parse_byte_token(piece) {
                        bytes.push(b);
                    } else {
                        for ch in piece.chars() {
                            if ch == SPIECE_SPACE {
                                bytes.push(b' ');
                            } else {
                                let mut utf8 = [0u8; 4];
                                bytes.extend_from_slice(ch.encode_utf8(&mut utf8).as_bytes());
                            }
                        }
                    }
                }
            }
        }

        if self.model == TokenizerModel::Llama
            && self.add_space_prefix
            && bytes.first() == Some(&b' ')
        {
            bytes.remove(0);
        }

        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn encode_gpt2(&self, text: &str, out: &mut Vec<u32>) -> Result<(), InferError> {
        let mut chunk_ids = Vec::with_capacity(32);
        let mut next_ids = Vec::with_capacity(32);

        for chunk in split_gpt2_chunks(text) {
            chunk_ids.clear();
            for &b in chunk.as_bytes() {
                let id = self.byte_tokens[usize::from(b)].ok_or_else(|| {
                    InferError::InvalidFormat(format!(
                        "missing GPT-2 byte token for byte 0x{b:02X}"
                    ))
                })?;
                chunk_ids.push(id);
            }

            while chunk_ids.len() >= 2 {
                let mut best: Option<(u32, u32, u32, u32)> = None;
                for pair in chunk_ids.windows(2) {
                    let (left, right) = (pair[0], pair[1]);
                    if let Some(&(rank, merged)) = self.merges.get(&pack_pair(left, right)) {
                        match best {
                            None => best = Some((rank, left, right, merged)),
                            Some((best_rank, _, _, _)) if rank < best_rank => {
                                best = Some((rank, left, right, merged));
                            }
                            _ => {}
                        }
                    }
                }

                let Some((_rank, best_left, best_right, merged_id)) = best else {
                    break;
                };

                next_ids.clear();
                let mut i = 0;
                while i < chunk_ids.len() {
                    if i + 1 < chunk_ids.len()
                        && chunk_ids[i] == best_left
                        && chunk_ids[i + 1] == best_right
                    {
                        next_ids.push(merged_id);
                        i += 2;
                    } else {
                        next_ids.push(chunk_ids[i]);
                        i += 1;
                    }
                }
                core::mem::swap(&mut chunk_ids, &mut next_ids);
            }

            out.extend_from_slice(&chunk_ids);
        }

        Ok(())
    }

    fn encode_llama(&self, text: &str, out: &mut Vec<u32>) -> Result<(), InferError> {
        let mut normalized = String::with_capacity(text.len() + 4);
        if self.add_space_prefix {
            normalized.push(SPIECE_SPACE);
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push(SPIECE_SPACE);
            } else {
                normalized.push(ch);
            }
        }

        let mut ids = Vec::with_capacity(normalized.len());
        let mut utf8 = [0u8; 4];
        for ch in normalized.chars() {
            let s = ch.encode_utf8(&mut utf8);
            if let Some(&id) = self.token_to_id.get(s as &str) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    let id = self.byte_tokens[usize::from(b)].ok_or_else(|| {
                        InferError::InvalidFormat(format!(
                            "missing SentencePiece byte fallback for 0x{b:02X}"
                        ))
                    })?;
                    ids.push(id);
                }
            }
        }

        let mut pair_buf = String::with_capacity(64);
        while ids.len() >= 2 {
            let mut best: Option<(f32, usize, u32)> = None;
            for (idx, pair) in ids.windows(2).enumerate() {
                pair_buf.clear();
                pair_buf.push_str(self.tokens[pair[0] as usize]);
                pair_buf.push_str(self.tokens[pair[1] as usize]);
                if let Some(&merged_id) = self.token_to_id.get(pair_buf.as_str()) {
                    let score = self.scores.get(merged_id as usize).copied().unwrap_or(0.0);
                    match best {
                        None => best = Some((score, idx, merged_id)),
                        Some((best_score, _, _)) if score > best_score => {
                            best = Some((score, idx, merged_id));
                        }
                        _ => {}
                    }
                }
            }

            let Some((_score, merge_idx, merged_id)) = best else {
                break;
            };
            ids[merge_idx] = merged_id;
            ids.remove(merge_idx + 1);
        }

        out.extend_from_slice(&ids);
        Ok(())
    }

    fn gpt2_char_to_byte(&self, ch: char) -> Option<u8> {
        let cp = ch as u32;
        if cp <= 255 {
            let b = cp as u8;
            if is_gpt2_direct_byte(b) {
                Some(b)
            } else {
                None
            }
        } else if (256..324).contains(&cp) {
            Some(self.gpt2_remapped_to_byte[(cp - 256) as usize])
        } else {
            None
        }
    }
}

const fn is_gpt2_direct_byte(b: u8) -> bool {
    matches!(b, 33..=126 | 161..=172 | 174..=255)
}

fn build_gpt2_byte_tables() -> ([char; 256], [u8; 68]) {
    let mut byte_to_char = ['\0'; 256];
    let mut remapped_to_byte = [0u8; 68];
    let mut next_cp = 256u32;
    let mut remap_idx = 0usize;

    for b in 0..=u8::MAX {
        if is_gpt2_direct_byte(b) {
            byte_to_char[usize::from(b)] = char::from(b);
        } else {
            byte_to_char[usize::from(b)] =
                char::from_u32(next_cp).expect("256..324 are valid Unicode scalar values");
            remapped_to_byte[remap_idx] = b;
            next_cp += 1;
            remap_idx += 1;
        }
    }
    debug_assert_eq!(remap_idx, 68);
    (byte_to_char, remapped_to_byte)
}

fn load_merges<'a>(
    gguf: &GgufFile<'a>,
    token_to_id: &TokenMap<'a>,
) -> Result<MergeMap, InferError> {
    let Some(meta) = gguf.get_metadata("tokenizer.ggml.merges") else {
        return Ok(HashMap::with_hasher(FastBuildHasher::new()));
    };
    let MetadataValue::Array(arr) = meta else {
        return Err(InferError::InvalidFormat(
            "tokenizer.ggml.merges must be a string array".into(),
        ));
    };
    if arr.elem_type != MetadataValueType::String {
        return Err(InferError::InvalidFormat(
            "tokenizer.ggml.merges must be a string array".into(),
        ));
    }

    let mut merges = HashMap::with_hasher(FastBuildHasher::new());
    merges
        .try_reserve(arr.len)
        .map_err(|_| InferError::OutOfMemory)?;
    let mut concat = String::with_capacity(64);

    for (rank_idx, item) in arr.iter_str()?.enumerate() {
        let entry = item?;
        let Some((left, right)) = entry.split_once(' ') else {
            return Err(InferError::InvalidFormat(format!(
                "invalid merge entry (missing separator space): '{entry}'"
            )));
        };
        let (Some(&left_id), Some(&right_id)) = (token_to_id.get(left), token_to_id.get(right))
        else {
            continue;
        };
        concat.clear();
        concat.push_str(left);
        concat.push_str(right);
        if let Some(&merged_id) = token_to_id.get(concat.as_str()) {
            let rank = u32::try_from(rank_idx).map_err(|_| InferError::ArithmeticOverflow)?;
            merges
                .entry(pack_pair(left_id, right_id))
                .or_insert((rank, merged_id));
        }
    }
    Ok(merges)
}

/// Zero-dependency GPT-2-style pre-tokenizer splitting along whitespace, letter,
/// digit, and punctuation boundaries while keeping a leading `' '` attached.
fn split_gpt2_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut chars = text.char_indices().peekable();

    while let Some(&(start, ch)) = chars.peek() {
        chars.next();
        if ch == ' ' {
            if let Some(&(_, next)) = chars.peek() {
                if !next.is_whitespace() {
                    chars.next();
                    consume_same_class(next, &mut chars);
                } else {
                    while let Some(&(_, w)) = chars.peek() {
                        if w == ' ' {
                            chars.next();
                        } else {
                            break;
                        }
                    }
                }
            }
        } else if ch.is_whitespace() {
            while let Some(&(_, w)) = chars.peek() {
                if w.is_whitespace() && w != ' ' {
                    chars.next();
                } else {
                    break;
                }
            }
        } else {
            consume_same_class(ch, &mut chars);
        }

        let end = chars.peek().map_or(text.len(), |&(idx, _)| idx);
        chunks.push(&text[start..end]);
    }
    chunks
}

fn consume_same_class(first: char, chars: &mut core::iter::Peekable<core::str::CharIndices<'_>>) {
    if first.is_alphabetic() {
        while let Some(&(_, c)) = chars.peek() {
            if c.is_alphabetic() {
                chars.next();
            } else {
                break;
            }
        }
    } else if first.is_numeric() {
        while let Some(&(_, c)) = chars.peek() {
            if c.is_numeric() {
                chars.next();
            } else {
                break;
            }
        }
    } else {
        while let Some(&(_, c)) = chars.peek() {
            if !c.is_whitespace() && !c.is_alphanumeric() {
                chars.next();
            } else {
                break;
            }
        }
    }
}

fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let hi = hex_digit(b[3])?;
        let lo = hex_digit(b[4])?;
        Some((hi << 4) | lo)
    } else {
        None
    }
}

const fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn required_array<'a>(
    gguf: &GgufFile<'a>,
    key: &str,
    expected_elem: MetadataValueType,
) -> Result<ArrayView<'a>, InferError> {
    match gguf.get_metadata(key) {
        Some(MetadataValue::Array(arr)) if arr.elem_type == expected_elem => Ok(*arr),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' has unexpected type"
        ))),
        None => Err(InferError::InvalidFormat(format!(
            "missing metadata key: '{key}'"
        ))),
    }
}

fn optional_u32(gguf: &GgufFile<'_>, key: &str) -> Result<Option<u32>, InferError> {
    match gguf.get_metadata(key) {
        None => Ok(None),
        Some(MetadataValue::Uint32(v)) => Ok(Some(*v)),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a uint32"
        ))),
    }
}

fn optional_bool(gguf: &GgufFile<'_>, key: &str) -> Result<Option<bool>, InferError> {
    match gguf.get_metadata(key) {
        None => Ok(None),
        Some(MetadataValue::Bool(v)) => Ok(Some(*v)),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a bool"
        ))),
    }
}

fn validate_special_id(name: &str, id: Option<u32>, vocab_len: usize) -> Result<(), InferError> {
    if let Some(id) = id
        && (id as usize) >= vocab_len
    {
        return Err(InferError::InvalidFormat(format!(
            "{name} ({id}) exceeds vocab size ({vocab_len})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3};

    enum Kv<'a> {
        U32(&'a str, u32),
        Bool(&'a str, bool),
        Str(&'a str, &'a str),
        StrArray(&'a str, Vec<String>),
        I32Array(&'a str, Vec<i32>),
        F32Array(&'a str, Vec<f32>),
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf(kvs: &[Kv<'_>]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for kv in kvs {
            match kv {
                Kv::U32(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                Kv::Bool(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                Kv::Str(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, v);
                }
                Kv::StrArray(k, items) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        push_str(&mut buf, s);
                    }
                }
                Kv::I32Array(k, items) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for v in items {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                Kv::F32Array(k, items) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for v in items {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }

        let align = DEFAULT_ALIGNMENT as usize;
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
        buf
    }

    #[test]
    fn gpt2_byte_table_is_bijective() {
        let (b2c, remapped) = build_gpt2_byte_tables();
        for b in 0..=u8::MAX {
            let ch = b2c[usize::from(b)];
            let cp = ch as u32;
            let round = if cp <= 255 {
                cp as u8
            } else {
                remapped[(cp - 256) as usize]
            };
            assert_eq!(round, b);
        }
        assert_eq!(b2c[usize::from(b' ')], '\u{0120}'); // 'Ġ'
    }

    #[test]
    fn gpt2_bpe_merges_and_round_trips_utf8() {
        let (b2c, _) = build_gpt2_byte_tables();
        let mut tokens: Vec<String> = b2c.iter().map(|c| c.to_string()).collect();
        let mut types = vec![1i32; tokens.len()];
        tokens.extend(["hi", "Ġh", "Ġhi", "<|bos|>", "<|eos|>"].map(str::to_owned));
        types.extend([1, 1, 1, 3, 3]);

        let bytes = build_gguf(&[
            Kv::Str("general.architecture", "qwen2"),
            Kv::Str("tokenizer.ggml.model", "gpt2"),
            Kv::StrArray("tokenizer.ggml.tokens", tokens),
            Kv::I32Array("tokenizer.ggml.token_type", types),
            Kv::StrArray(
                "tokenizer.ggml.merges",
                vec!["Ġ h".into(), "Ġh i".into(), "h i".into()],
            ),
            Kv::U32("tokenizer.ggml.bos_token_id", 259),
            Kv::U32("tokenizer.ggml.eos_token_id", 260),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("valid gpt2 tokenizer");

        assert!(!tok.add_bos_token);
        let ids = tok.encode("hi hi!", false).expect("encode");
        assert_eq!(ids, vec![256, 258, u32::from(b'!')]);
        assert_eq!(tok.decode(&ids).expect("decode"), "hi hi!");
        // Control tokens decode to nothing.
        assert_eq!(tok.decode(&[259, 256, 260]).expect("decode"), "hi");
    }

    #[test]
    fn llama_sentencepiece_scores_and_byte_fallback() {
        let tokens = vec![
            "<s>".into(),
            "</s>".into(),
            "<0xF0>".into(),
            "<0x9F>".into(),
            "<0x9A>".into(),
            "<0x80>".into(),
            "▁".into(),
            "h".into(),
            "i".into(),
            "▁h".into(),
            "▁hi".into(),
            "hi".into(),
        ];
        let types = vec![3, 3, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1];
        let scores = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, 1.0];

        let bytes = build_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::Str("tokenizer.ggml.model", "llama"),
            Kv::StrArray("tokenizer.ggml.tokens", tokens),
            Kv::I32Array("tokenizer.ggml.token_type", types),
            Kv::F32Array("tokenizer.ggml.scores", scores),
            Kv::U32("tokenizer.ggml.bos_token_id", 0),
            Kv::U32("tokenizer.ggml.eos_token_id", 1),
            Kv::Bool("tokenizer.ggml.add_bos_token", true),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("valid llama tokenizer");

        // "hi" -> "▁hi" with BOS=0 prepended.
        let ids = tok.encode("hi", true).expect("encode");
        assert_eq!(ids, vec![0, 10]);
        assert_eq!(tok.decode(&ids).expect("decode"), "hi");

        // Multi-byte emoji falls back cleanly to <0xXX> byte tokens.
        let emoji_ids = tok.encode("🚀", false).expect("encode emoji");
        assert_eq!(emoji_ids, vec![6, 2, 3, 4, 5]);
        assert_eq!(tok.decode(&emoji_ids).expect("decode emoji"), "🚀");
    }

    #[test]
    fn rejects_mismatched_token_type_len_and_oob_special_id() {
        let bad_len = build_gguf(&[
            Kv::Str("tokenizer.ggml.model", "gpt2"),
            Kv::StrArray("tokenizer.ggml.tokens", vec!["a".into(), "b".into()]),
            Kv::I32Array("tokenizer.ggml.token_type", vec![1]),
        ]);
        let gguf = GgufFile::parse(&bad_len).expect("valid gguf");
        assert!(matches!(
            Tokenizer::from_gguf(&gguf),
            Err(InferError::InvalidFormat(_))
        ));

        let bad_bos = build_gguf(&[
            Kv::Str("tokenizer.ggml.model", "gpt2"),
            Kv::StrArray("tokenizer.ggml.tokens", vec!["a".into()]),
            Kv::U32("tokenizer.ggml.bos_token_id", 5),
        ]);
        let gguf = GgufFile::parse(&bad_bos).expect("valid gguf");
        assert!(matches!(
            Tokenizer::from_gguf(&gguf),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn gpt2_chunk_splitter_keeps_leading_space() {
        assert_eq!(
            split_gpt2_chunks("Hello, world!  42"),
            vec!["Hello", ",", " world", "!", "  ", "42"]
        );
    }
}
