//! Safe, pre-allocated KV-cache for single-token autoregressive decoding.
//!
//! Stores keys and values per layer in row-major `[token, kv_head, head_dim]` layout,
//! matching [`crate::ops::gqa_attention_token`] with zero per-token heap allocation.

use core::mem::size_of;

use infer_core::InferError;
use infer_core::config::ModelConfig;

/// Contiguous `f32` key/value cache covering all transformer layers.
#[derive(Debug)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    k_stride: usize,
    v_stride: usize,
    k_layer_elems: usize,
    v_layer_elems: usize,
    k_data: Vec<f32>,
    v_data: Vec<f32>,
}

impl KvCache {
    /// Allocates a zero-initialized KV-cache sized for `max_seq_len` tokens.
    pub fn new(config: &ModelConfig, max_seq_len: usize) -> Result<Self, InferError> {
        let num_layers =
            usize::try_from(config.block_count).map_err(|_| InferError::ArithmeticOverflow)?;
        let ctx_len =
            usize::try_from(config.context_length).map_err(|_| InferError::ArithmeticOverflow)?;
        if max_seq_len == 0 || max_seq_len > ctx_len {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache max_seq_len ({max_seq_len}) must be in 1..={ctx_len}"
            )));
        }

        let k_stride = config.k_dim()?;
        let v_stride = config.v_dim()?;
        let k_layer_elems = max_seq_len
            .checked_mul(k_stride)
            .ok_or(InferError::ArithmeticOverflow)?;
        let v_layer_elems = max_seq_len
            .checked_mul(v_stride)
            .ok_or(InferError::ArithmeticOverflow)?;
        let k_total = num_layers
            .checked_mul(k_layer_elems)
            .ok_or(InferError::ArithmeticOverflow)?;
        let v_total = num_layers
            .checked_mul(v_layer_elems)
            .ok_or(InferError::ArithmeticOverflow)?;

        let mut k_data = Vec::new();
        k_data
            .try_reserve_exact(k_total)
            .map_err(|_| InferError::OutOfMemory)?;
        k_data.resize(k_total, 0.0);

        let mut v_data = Vec::new();
        v_data
            .try_reserve_exact(v_total)
            .map_err(|_| InferError::OutOfMemory)?;
        v_data.resize(v_total, 0.0);

        Ok(Self {
            num_layers,
            max_seq_len,
            k_stride,
            v_stride,
            k_layer_elems,
            v_layer_elems,
            k_data,
            v_data,
        })
    }

    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub const fn k_stride(&self) -> usize {
        self.k_stride
    }

    pub const fn v_stride(&self) -> usize {
        self.v_stride
    }

    /// Total heap footprint of the K and V buffers in bytes.
    pub fn byte_len(&self) -> usize {
        (self.k_data.len() + self.v_data.len()) * size_of::<f32>()
    }

    /// Zeroes all cached keys and values so a new prompt can reuse the allocation.
    pub fn clear(&mut self) {
        self.k_data.fill(0.0);
        self.v_data.fill(0.0);
    }

    /// Writes one token's projected `k` and `v` vectors for `layer` at sequence index `pos`.
    pub fn store(
        &mut self,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), InferError> {
        if layer >= self.num_layers {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache layer ({layer}) >= num_layers ({})",
                self.num_layers
            )));
        }
        if pos >= self.max_seq_len {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache pos ({pos}) >= max_seq_len ({})",
                self.max_seq_len
            )));
        }
        if k.len() != self.k_stride {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache k length ({}) != k_stride ({})",
                k.len(),
                self.k_stride
            )));
        }
        if v.len() != self.v_stride {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache v length ({}) != v_stride ({})",
                v.len(),
                self.v_stride
            )));
        }

        let k_start = slot_offset(layer, pos, self.k_layer_elems, self.k_stride)?;
        let v_start = slot_offset(layer, pos, self.v_layer_elems, self.v_stride)?;
        self.k_data[k_start..k_start + self.k_stride].copy_from_slice(k);
        self.v_data[v_start..v_start + self.v_stride].copy_from_slice(v);
        Ok(())
    }

    /// Returns `(k_cache, v_cache)` covering tokens `0..kv_len` for `layer`.
    pub fn layer_slices(
        &self,
        layer: usize,
        kv_len: usize,
    ) -> Result<(&[f32], &[f32]), InferError> {
        if layer >= self.num_layers {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache layer ({layer}) >= num_layers ({})",
                self.num_layers
            )));
        }
        if kv_len == 0 || kv_len > self.max_seq_len {
            return Err(InferError::InvalidFormat(format!(
                "kv_cache kv_len ({kv_len}) must be in 1..={}",
                self.max_seq_len
            )));
        }

        let k_base = layer
            .checked_mul(self.k_layer_elems)
            .ok_or(InferError::ArithmeticOverflow)?;
        let v_base = layer
            .checked_mul(self.v_layer_elems)
            .ok_or(InferError::ArithmeticOverflow)?;
        let k_len = kv_len
            .checked_mul(self.k_stride)
            .ok_or(InferError::ArithmeticOverflow)?;
        let v_len = kv_len
            .checked_mul(self.v_stride)
            .ok_or(InferError::ArithmeticOverflow)?;
        Ok((
            &self.k_data[k_base..k_base + k_len],
            &self.v_data[v_base..v_base + v_len],
        ))
    }
}

fn slot_offset(
    layer: usize,
    pos: usize,
    layer_elems: usize,
    stride: usize,
) -> Result<usize, InferError> {
    let base = layer
        .checked_mul(layer_elems)
        .ok_or(InferError::ArithmeticOverflow)?;
    let rel = pos
        .checked_mul(stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    base.checked_add(rel).ok_or(InferError::ArithmeticOverflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use infer_core::config::ModelArch;

    fn test_config() -> ModelConfig {
        ModelConfig {
            arch: ModelArch::Llama,
            name: None,
            context_length: 8,
            embedding_length: 16,
            block_count: 2,
            feed_forward_length: 32,
            head_count: 4,
            head_count_kv: 2,
            head_dim_k: 4,
            head_dim_v: 2,
            rope_dim: 4,
            rope_freq_base: 10_000.0,
            rms_norm_eps: 1e-5,
            vocab_size: 16,
        }
    }

    #[test]
    fn stores_isolates_layers_and_clears() {
        let cfg = test_config();
        let mut cache = KvCache::new(&cfg, 4).expect("kv cache init");
        assert_eq!(cache.num_layers(), 2);
        assert_eq!(cache.max_seq_len(), 4);
        assert_eq!(cache.k_stride(), 8);
        assert_eq!(cache.v_stride(), 4);
        // 2 layers * 4 tokens * (8 + 4) floats * 4 bytes = 384 bytes.
        assert_eq!(cache.byte_len(), 384);

        let k0 = [1.0f32; 8];
        let v0 = [2.0f32; 4];
        let k1 = [3.0f32; 8];
        let v1 = [4.0f32; 4];

        cache.store(0, 0, &k0, &v0).expect("store l0 p0");
        cache.store(1, 0, &k1, &v1).expect("store l1 p0");
        cache.store(0, 1, &k1, &v1).expect("store l0 p1");

        let (lk0, lv0) = cache.layer_slices(0, 2).expect("slice l0");
        assert_eq!(&lk0[..8], &k0);
        assert_eq!(&lk0[8..16], &k1);
        assert_eq!(&lv0[..4], &v0);
        assert_eq!(&lv0[4..8], &v1);

        let (lk1, lv1) = cache.layer_slices(1, 1).expect("slice l1");
        assert_eq!(lk1, &k1);
        assert_eq!(lv1, &v1);

        cache.clear();
        let (zero_k, zero_v) = cache.layer_slices(0, 2).expect("cleared slice");
        assert!(zero_k.iter().all(|&x| x == 0.0));
        assert!(zero_v.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn rejects_invalid_bounds_and_lengths() {
        let cfg = test_config();
        assert!(matches!(
            KvCache::new(&cfg, 0),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            KvCache::new(&cfg, 9),
            Err(InferError::InvalidFormat(_))
        ));

        let mut cache = KvCache::new(&cfg, 4).expect("kv cache init");
        assert!(matches!(
            cache.store(2, 0, &[0.0; 8], &[0.0; 4]),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            cache.store(0, 4, &[0.0; 8], &[0.0; 4]),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            cache.store(0, 0, &[0.0; 7], &[0.0; 4]),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            cache.layer_slices(0, 0),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            cache.layer_slices(0, 5),
            Err(InferError::InvalidFormat(_))
        ));
    }
}
