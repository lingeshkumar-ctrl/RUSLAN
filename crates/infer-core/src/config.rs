//! Validated model hyperparameters extracted from GGUF v3 metadata.
//!
//! Currently supports `llama` (including Llama 2/3/3.2 and Mistral-layout GGUFs)
//! and `qwen2` (including Qwen2/2.5 and Qwen-based distills).

use crate::InferError;
use crate::gguf::{GgufFile, MetadataValue, MetadataValueType};

/// Supported transformer model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
}

impl ModelArch {
    pub fn parse(name: &str) -> Result<Self, InferError> {
        match name {
            "llama" => Ok(Self::Llama),
            "qwen2" => Ok(Self::Qwen2),
            other => Err(InferError::InvalidFormat(format!(
                "unsupported model architecture: '{other}'"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
        }
    }

    const fn default_rms_norm_eps(self) -> f32 {
        match self {
            Self::Llama => 1e-5,
            Self::Qwen2 => 1e-6,
        }
    }

    const fn default_rope_freq_base(self) -> f32 {
        match self {
            Self::Llama => 10_000.0,
            Self::Qwen2 => 1_000_000.0,
        }
    }
}

/// Architecture hyperparameters required to size arenas, KV-caches, and kernels.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub name: Option<String>,
    pub context_length: u32,
    pub embedding_length: u32,
    pub block_count: u32,
    pub feed_forward_length: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub rope_dim: u32,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub vocab_size: u32,
}

impl ModelConfig {
    /// Extracts and validates transformer hyperparameters from a parsed [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, InferError> {
        let arch_name = required_str(gguf, "general.architecture")?;
        let arch = ModelArch::parse(arch_name)?;
        let prefix = arch.as_str();

        let name = optional_str(gguf, "general.name")?.map(str::to_owned);

        let context_length = required_positive_u32(gguf, &arch_key(prefix, "context_length"))?;
        let embedding_length = required_positive_u32(gguf, &arch_key(prefix, "embedding_length"))?;
        let block_count = required_positive_u32(gguf, &arch_key(prefix, "block_count"))?;
        let feed_forward_length =
            required_positive_u32(gguf, &arch_key(prefix, "feed_forward_length"))?;
        let head_count = required_positive_u32(gguf, &arch_key(prefix, "attention.head_count"))?;

        let head_count_kv =
            optional_positive_u32(gguf, &arch_key(prefix, "attention.head_count_kv"))?
                .unwrap_or(head_count);
        if head_count_kv > head_count || !head_count.is_multiple_of(head_count_kv) {
            return Err(InferError::InvalidFormat(format!(
                "invalid GQA head ratio: head_count ({head_count}) must be a multiple of head_count_kv ({head_count_kv})"
            )));
        }

        let head_dim_k = match optional_positive_u32(
            gguf,
            &arch_key(prefix, "attention.key_length"),
        )? {
            Some(d) => d,
            None => {
                if !embedding_length.is_multiple_of(head_count) {
                    return Err(InferError::InvalidFormat(format!(
                        "embedding_length ({embedding_length}) is not divisible by head_count ({head_count})"
                    )));
                }
                embedding_length / head_count
            }
        };
        let head_dim_v = optional_positive_u32(gguf, &arch_key(prefix, "attention.value_length"))?
            .unwrap_or(head_dim_k);

        let rope_dim = optional_positive_u32(gguf, &arch_key(prefix, "rope.dimension_count"))?
            .unwrap_or(head_dim_k);
        if rope_dim > head_dim_k || !rope_dim.is_multiple_of(2) {
            return Err(InferError::InvalidFormat(format!(
                "rope.dimension_count ({rope_dim}) must be even and <= head_dim_k ({head_dim_k})"
            )));
        }

        let rope_freq_base = optional_positive_f32(gguf, &arch_key(prefix, "rope.freq_base"))?
            .unwrap_or_else(|| arch.default_rope_freq_base());
        let rms_norm_eps =
            optional_positive_f32(gguf, &arch_key(prefix, "attention.layer_norm_rms_epsilon"))?
                .unwrap_or_else(|| arch.default_rms_norm_eps());

        let vocab_size = match optional_positive_u32(gguf, &arch_key(prefix, "vocab_size"))? {
            Some(v) => v,
            None => vocab_len_from_tokenizer(gguf)?,
        };

        Ok(Self {
            arch,
            name,
            context_length,
            embedding_length,
            block_count,
            feed_forward_length,
            head_count,
            head_count_kv,
            head_dim_k,
            head_dim_v,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            vocab_size,
        })
    }

    /// Number of query projection elements (`head_count * head_dim_k`).
    pub fn q_dim(&self) -> Result<usize, InferError> {
        checked_mul_usize(self.head_count, self.head_dim_k)
    }

    /// Number of key projection elements (`head_count_kv * head_dim_k`).
    pub fn k_dim(&self) -> Result<usize, InferError> {
        checked_mul_usize(self.head_count_kv, self.head_dim_k)
    }

    /// Number of value projection elements (`head_count_kv * head_dim_v`).
    pub fn v_dim(&self) -> Result<usize, InferError> {
        checked_mul_usize(self.head_count_kv, self.head_dim_v)
    }

    /// Number of query heads sharing each KV head (`1` for MHA, `> 1` for GQA).
    pub fn gqa_group_size(&self) -> Result<u32, InferError> {
        if self.head_count_kv == 0 || !self.head_count.is_multiple_of(self.head_count_kv) {
            return Err(InferError::InvalidFormat(format!(
                "invalid GQA head ratio: head_count ({}) / head_count_kv ({})",
                self.head_count, self.head_count_kv
            )));
        }
        Ok(self.head_count / self.head_count_kv)
    }

    /// Exact KV-cache size in bytes for `seq_len` cached tokens across all layers.
    ///
    /// Pass `elem_bytes = 2` for FP16 KV-cache or `4` for FP32.
    pub fn kv_cache_bytes(&self, seq_len: u32, elem_bytes: u64) -> Result<u64, InferError> {
        if seq_len == 0 || seq_len > self.context_length {
            return Err(InferError::InvalidFormat(format!(
                "seq_len ({seq_len}) must be in 1..={}",
                self.context_length
            )));
        }
        if elem_bytes == 0 {
            return Err(InferError::InvalidFormat(
                "elem_bytes must be greater than 0".into(),
            ));
        }

        let k_elems = u64::from(self.head_count_kv)
            .checked_mul(u64::from(self.head_dim_k))
            .ok_or(InferError::ArithmeticOverflow)?;
        let v_elems = u64::from(self.head_count_kv)
            .checked_mul(u64::from(self.head_dim_v))
            .ok_or(InferError::ArithmeticOverflow)?;
        let per_layer_per_token = k_elems
            .checked_add(v_elems)
            .ok_or(InferError::ArithmeticOverflow)?;
        per_layer_per_token
            .checked_mul(u64::from(self.block_count))
            .and_then(|v| v.checked_mul(u64::from(seq_len)))
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or(InferError::ArithmeticOverflow)
    }
}

fn arch_key(prefix: &str, suffix: &str) -> String {
    format!("{prefix}.{suffix}")
}

fn checked_mul_usize(a: u32, b: u32) -> Result<usize, InferError> {
    let prod = u64::from(a)
        .checked_mul(u64::from(b))
        .ok_or(InferError::ArithmeticOverflow)?;
    usize::try_from(prod).map_err(|_| InferError::ArithmeticOverflow)
}

fn required_str<'a>(gguf: &'a GgufFile<'_>, key: &str) -> Result<&'a str, InferError> {
    optional_str(gguf, key)?
        .ok_or_else(|| InferError::InvalidFormat(format!("missing metadata key: '{key}'")))
}

fn optional_str<'a>(gguf: &'a GgufFile<'_>, key: &str) -> Result<Option<&'a str>, InferError> {
    match gguf.get_metadata(key) {
        None => Ok(None),
        Some(MetadataValue::String(s)) => Ok(Some(*s)),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a string"
        ))),
    }
}

fn required_positive_u32(gguf: &GgufFile<'_>, key: &str) -> Result<u32, InferError> {
    optional_positive_u32(gguf, key)?
        .ok_or_else(|| InferError::InvalidFormat(format!("missing metadata key: '{key}'")))
}

fn optional_positive_u32(gguf: &GgufFile<'_>, key: &str) -> Result<Option<u32>, InferError> {
    match gguf.get_metadata(key) {
        None => Ok(None),
        Some(MetadataValue::Uint32(v)) if *v > 0 => Ok(Some(*v)),
        Some(MetadataValue::Uint32(_)) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be greater than 0"
        ))),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a uint32"
        ))),
    }
}

fn optional_positive_f32(gguf: &GgufFile<'_>, key: &str) -> Result<Option<f32>, InferError> {
    match gguf.get_metadata(key) {
        None => Ok(None),
        Some(MetadataValue::Float32(v)) if v.is_finite() && *v > 0.0 => Ok(Some(*v)),
        Some(MetadataValue::Float32(_)) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a finite float32 > 0"
        ))),
        Some(_) => Err(InferError::InvalidFormat(format!(
            "metadata key '{key}' must be a float32"
        ))),
    }
}

fn vocab_len_from_tokenizer(gguf: &GgufFile<'_>) -> Result<u32, InferError> {
    match gguf.get_metadata("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array {
            elem_type: MetadataValueType::String,
            items,
        }) => {
            if items.is_empty() {
                return Err(InferError::InvalidFormat(
                    "tokenizer.ggml.tokens array must not be empty".into(),
                ));
            }
            u32::try_from(items.len()).map_err(|_| InferError::ArithmeticOverflow)
        }
        Some(_) => Err(InferError::InvalidFormat(
            "tokenizer.ggml.tokens must be a string array".into(),
        )),
        None => Err(InferError::InvalidFormat(
            "missing vocab_size metadata and tokenizer.ggml.tokens array".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3};

    enum Kv<'a> {
        U32(&'a str, u32),
        F32(&'a str, f32),
        Str(&'a str, &'a str),
        StrArray(&'a str, &'a [&'a str]),
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_metadata_gguf(kvs: &[Kv<'_>]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for kv in kvs {
            match kv {
                Kv::U32(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                Kv::F32(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                Kv::Str(k, v) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, v);
                }
                Kv::StrArray(k, items) => {
                    push_str(&mut buf, k);
                    buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
                    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING elem
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in *items {
                        push_str(&mut buf, s);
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
    fn parses_llama_gqa_config_with_defaults() {
        let tokens = ["<s>", "</s>", "hi", "there"];
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 4096),
            Kv::U32("llama.embedding_length", 3072),
            Kv::U32("llama.block_count", 16),
            Kv::U32("llama.feed_forward_length", 8192),
            Kv::U32("llama.attention.head_count", 24),
            Kv::U32("llama.attention.head_count_kv", 8),
            Kv::StrArray("tokenizer.ggml.tokens", &tokens),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let cfg = ModelConfig::from_gguf(&gguf).expect("valid llama config");

        assert_eq!(cfg.arch, ModelArch::Llama);
        assert_eq!(cfg.name, None);
        assert_eq!(cfg.head_dim_k, 128);
        assert_eq!(cfg.head_dim_v, 128);
        assert_eq!(cfg.rope_dim, 128);
        assert_eq!(cfg.rope_freq_base, 10_000.0);
        assert_eq!(cfg.rms_norm_eps, 1e-5);
        assert_eq!(cfg.vocab_size, 4);
        assert_eq!(cfg.q_dim().unwrap(), 3072);
        assert_eq!(cfg.k_dim().unwrap(), 1024);
        assert_eq!(cfg.v_dim().unwrap(), 1024);
        assert_eq!(cfg.gqa_group_size().unwrap(), 3);
        // (1024 + 1024) * 16 layers * 512 tokens * 2 bytes (FP16) = 32 MiB.
        assert_eq!(cfg.kv_cache_bytes(512, 2).unwrap(), 33_554_432);
    }

    #[test]
    fn parses_qwen2_config_with_explicit_overrides() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "qwen2"),
            Kv::Str("general.name", "Qwen2.5-Test"),
            Kv::U32("qwen2.context_length", 32_768),
            Kv::U32("qwen2.embedding_length", 1536),
            Kv::U32("qwen2.block_count", 28),
            Kv::U32("qwen2.feed_forward_length", 8960),
            Kv::U32("qwen2.attention.head_count", 12),
            Kv::U32("qwen2.attention.head_count_kv", 2),
            Kv::U32("qwen2.attention.key_length", 128),
            Kv::U32("qwen2.attention.value_length", 128),
            Kv::U32("qwen2.rope.dimension_count", 64),
            Kv::F32("qwen2.rope.freq_base", 1_000_000.0),
            Kv::F32("qwen2.attention.layer_norm_rms_epsilon", 1e-6),
            Kv::U32("qwen2.vocab_size", 151_936),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let cfg = ModelConfig::from_gguf(&gguf).expect("valid qwen2 config");

        assert_eq!(cfg.arch, ModelArch::Qwen2);
        assert_eq!(cfg.name.as_deref(), Some("Qwen2.5-Test"));
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.rope_freq_base, 1_000_000.0);
        assert_eq!(cfg.rms_norm_eps, 1e-6);
        assert_eq!(cfg.vocab_size, 151_936);
        assert_eq!(cfg.q_dim().unwrap(), 1536);
        assert_eq!(cfg.k_dim().unwrap(), 256);
        assert_eq!(cfg.v_dim().unwrap(), 256);
        assert_eq!(cfg.gqa_group_size().unwrap(), 6);
    }

    #[test]
    fn defaults_head_count_kv_to_mha_when_omitted() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 4),
            Kv::U32("llama.vocab_size", 100),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let cfg = ModelConfig::from_gguf(&gguf).expect("valid mha config");

        assert_eq!(cfg.head_count_kv, 4);
        assert_eq!(cfg.gqa_group_size().unwrap(), 1);
    }

    #[test]
    fn rejects_unsupported_architecture() {
        let bytes = build_metadata_gguf(&[Kv::Str("general.architecture", "gpt2")]);
        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let err = ModelConfig::from_gguf(&gguf).expect_err("must reject gpt2");
        assert!(matches!(
            &err,
            InferError::InvalidFormat(msg) if msg.contains("architecture")
        ));
    }

    #[test]
    fn rejects_invalid_gqa_ratio() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 8),
            Kv::U32("llama.attention.head_count_kv", 3),
            Kv::U32("llama.vocab_size", 100),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let err = ModelConfig::from_gguf(&gguf).expect_err("must reject invalid GQA");
        assert!(matches!(
            &err,
            InferError::InvalidFormat(msg) if msg.contains("GQA")
        ));
    }

    #[test]
    fn rejects_non_divisible_embedding_length() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 100),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 8),
            Kv::U32("llama.vocab_size", 100),
        ]);

        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let err = ModelConfig::from_gguf(&gguf).expect_err("must reject bad embd/head ratio");
        assert!(matches!(
            &err,
            InferError::InvalidFormat(msg) if msg.contains("divisible")
        ));
    }

    #[test]
    fn rejects_odd_or_oversized_rope_dim() {
        for bad_rope in [13u32, 66u32] {
            let bytes = build_metadata_gguf(&[
                Kv::Str("general.architecture", "llama"),
                Kv::U32("llama.context_length", 512),
                Kv::U32("llama.embedding_length", 128),
                Kv::U32("llama.block_count", 2),
                Kv::U32("llama.feed_forward_length", 256),
                Kv::U32("llama.attention.head_count", 2),
                Kv::U32("llama.rope.dimension_count", bad_rope),
                Kv::U32("llama.vocab_size", 100),
            ]);
            let gguf = GgufFile::parse(&bytes).expect("valid gguf");
            let err = ModelConfig::from_gguf(&gguf).expect_err("must reject bad rope_dim");
            assert!(matches!(
                &err,
                InferError::InvalidFormat(msg) if msg.contains("rope.dimension_count")
            ));
        }
    }

    #[test]
    fn rejects_non_finite_or_zero_float_params() {
        let nan_eps = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 4),
            Kv::F32("llama.attention.layer_norm_rms_epsilon", f32::NAN),
            Kv::U32("llama.vocab_size", 100),
        ]);
        let gguf = GgufFile::parse(&nan_eps).expect("valid gguf");
        assert!(matches!(
            ModelConfig::from_gguf(&gguf),
            Err(InferError::InvalidFormat(_))
        ));

        let zero_rope = build_metadata_gguf(&[
            Kv::Str("general.architecture", "qwen2"),
            Kv::U32("qwen2.context_length", 512),
            Kv::U32("qwen2.embedding_length", 64),
            Kv::U32("qwen2.block_count", 2),
            Kv::U32("qwen2.feed_forward_length", 128),
            Kv::U32("qwen2.attention.head_count", 4),
            Kv::F32("qwen2.rope.freq_base", 0.0),
            Kv::U32("qwen2.vocab_size", 100),
        ]);
        let gguf = GgufFile::parse(&zero_rope).expect("valid gguf");
        assert!(matches!(
            ModelConfig::from_gguf(&gguf),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rejects_missing_vocab_source() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 4),
        ]);
        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let err = ModelConfig::from_gguf(&gguf).expect_err("must reject missing vocab");
        assert!(matches!(
            &err,
            InferError::InvalidFormat(msg) if msg.contains("vocab")
        ));
    }

    #[test]
    fn rejects_wrong_metadata_value_type() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::Str("llama.context_length", "512"),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 4),
            Kv::U32("llama.vocab_size", 100),
        ]);
        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        assert!(matches!(
            ModelConfig::from_gguf(&gguf),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn kv_cache_bytes_rejects_seq_len_over_context() {
        let bytes = build_metadata_gguf(&[
            Kv::Str("general.architecture", "llama"),
            Kv::U32("llama.context_length", 512),
            Kv::U32("llama.embedding_length", 64),
            Kv::U32("llama.block_count", 2),
            Kv::U32("llama.feed_forward_length", 128),
            Kv::U32("llama.attention.head_count", 4),
            Kv::U32("llama.vocab_size", 100),
        ]);
        let gguf = GgufFile::parse(&bytes).expect("valid gguf");
        let cfg = ModelConfig::from_gguf(&gguf).expect("valid config");
        assert!(matches!(
            cfg.kv_cache_bytes(513, 2),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            cfg.kv_cache_bytes(64, 0),
            Err(InferError::InvalidFormat(_))
        ));
    }
}
