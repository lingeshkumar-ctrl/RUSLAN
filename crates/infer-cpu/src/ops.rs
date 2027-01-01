//! Safe, zero-allocation scalar transformer operations for `infer-cpu`.
//!
//! Serves as the numerical reference for `RMSNorm`, `RoPE` (both adjacent `Normal`
//! and split-half `Neox` layouts), `SiLU`/`SwiGLU`, residual addition, `softmax`,
//! and single-token grouped-query causal attention (`GQA`).

use infer_core::InferError;
use infer_core::config::ModelArch;

use crate::quant::vec_dot_f32;

/// Rotary positional embedding pair layout used by a model family's GGUF weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Adjacent pairs `(2i, 2i + 1)` — `GGML_ROPE_TYPE_NORM` (`llama` / Mistral).
    Normal,
    /// Split-half pairs `(i, i + rope_dim / 2)` — `GGML_ROPE_TYPE_NEOX` (`qwen2`).
    Neox,
}

impl RopeStyle {
    pub const fn for_arch(arch: ModelArch) -> Self {
        match arch {
            ModelArch::Llama => Self::Normal,
            ModelArch::Qwen2 => Self::Neox,
        }
    }
}

/// Parameters controlling in-place RoPE rotation across packed heads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub pos: usize,
    pub freq_base: f32,
    pub style: RopeStyle,
}

/// Shape parameters for single-token grouped-query causal attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GqaParams {
    /// Number of valid cached tokens (`pos + 1`).
    pub kv_len: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
}

/// Computes `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), InferError> {
    if out.len() != x.len() {
        return Err(InferError::InvalidFormat(format!(
            "rmsnorm out length ({}) != x length ({})",
            out.len(),
            x.len()
        )));
    }
    let inv_rms = rms_inv(x, weight.len(), eps)?;
    for ((&xi, &wi), dst) in x.iter().zip(weight.iter()).zip(out.iter_mut()) {
        *dst = (xi * inv_rms) * wi;
    }
    Ok(())
}

/// In-place variant of [`rmsnorm`].
pub fn rmsnorm_in_place(x: &mut [f32], weight: &[f32], eps: f32) -> Result<(), InferError> {
    let inv_rms = rms_inv(x, weight.len(), eps)?;
    for (xi, &wi) in x.iter_mut().zip(weight.iter()) {
        *xi = (*xi * inv_rms) * wi;
    }
    Ok(())
}

fn rms_inv(x: &[f32], weight_len: usize, eps: f32) -> Result<f32, InferError> {
    if x.is_empty() {
        return Err(InferError::InvalidFormat(
            "rmsnorm input must not be empty".into(),
        ));
    }
    if x.len() != weight_len {
        return Err(InferError::InvalidFormat(format!(
            "rmsnorm weight length ({weight_len}) != x length ({})",
            x.len()
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(InferError::InvalidFormat(format!(
            "rmsnorm eps ({eps}) must be finite and > 0"
        )));
    }
    let sum_sq: f64 = x
        .iter()
        .map(|&v| {
            let d = f64::from(v);
            d * d
        })
        .sum();
    let mean_sq = sum_sq / (x.len() as f64);
    Ok((1.0 / (mean_sq + f64::from(eps)).sqrt()) as f32)
}

/// Applies rotary positional embeddings in place to packed `[n_heads, head_dim]` vectors.
///
/// Supports partial RoPE (`rope_dim < head_dim`), leaving trailing dimensions untouched.
pub fn rope_apply_in_place(x: &mut [f32], params: RopeParams) -> Result<(), InferError> {
    if params.n_heads == 0 || params.head_dim == 0 || params.rope_dim == 0 {
        return Err(InferError::InvalidFormat(
            "rope dimensions and head count must be greater than 0".into(),
        ));
    }
    if params.rope_dim > params.head_dim || !params.rope_dim.is_multiple_of(2) {
        return Err(InferError::InvalidFormat(format!(
            "rope_dim ({}) must be even and <= head_dim ({})",
            params.rope_dim, params.head_dim
        )));
    }
    if !params.freq_base.is_finite() || params.freq_base <= 0.0 {
        return Err(InferError::InvalidFormat(format!(
            "rope freq_base ({}) must be finite and > 0",
            params.freq_base
        )));
    }
    let expected = params
        .n_heads
        .checked_mul(params.head_dim)
        .ok_or(InferError::ArithmeticOverflow)?;
    if x.len() != expected {
        return Err(InferError::InvalidFormat(format!(
            "rope buffer length ({}) != n_heads * head_dim ({expected})",
            x.len()
        )));
    }

    if params.pos == 0 {
        return Ok(());
    }

    let pos_f64 = params.pos as f64;
    let base_f64 = f64::from(params.freq_base);
    let rope_dim_f64 = params.rope_dim as f64;

    for head in x.chunks_exact_mut(params.head_dim) {
        let active = &mut head[..params.rope_dim];
        match params.style {
            RopeStyle::Normal => {
                let (pairs, _) = active.as_chunks_mut::<2>();
                for (pair_idx, pair) in pairs.iter_mut().enumerate() {
                    let (cos_t, sin_t) = rope_cos_sin(pos_f64, base_f64, rope_dim_f64, pair_idx);
                    let x0 = pair[0];
                    let x1 = pair[1];
                    pair[0] = x0 * cos_t - x1 * sin_t;
                    pair[1] = x0 * sin_t + x1 * cos_t;
                }
            }
            RopeStyle::Neox => {
                let half = params.rope_dim / 2;
                let (lo, hi) = active.split_at_mut(half);
                for (pair_idx, (x0, x1)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
                    let (cos_t, sin_t) = rope_cos_sin(pos_f64, base_f64, rope_dim_f64, pair_idx);
                    let v0 = *x0;
                    let v1 = *x1;
                    *x0 = v0 * cos_t - v1 * sin_t;
                    *x1 = v0 * sin_t + v1 * cos_t;
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn rope_cos_sin(pos: f64, freq_base: f64, rope_dim: f64, pair_idx: usize) -> (f32, f32) {
    let exponent = -((2 * pair_idx) as f64) / rope_dim;
    let theta = pos * freq_base.powf(exponent);
    (theta.cos() as f32, theta.sin() as f32)
}

/// Scalar `SiLU` (swish) activation: `x / (1 + exp(-x))`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Computes `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), InferError> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(InferError::InvalidFormat(format!(
            "swiglu length mismatch: gate={}, up={}, out={}",
            gate.len(),
            up.len(),
            out.len()
        )));
    }
    for ((&g, &u), dst) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        *dst = silu(g) * u;
    }
    Ok(())
}

/// Elementwise residual addition: `dst[i] += src[i]`.
pub fn add_in_place(dst: &mut [f32], src: &[f32]) -> Result<(), InferError> {
    if dst.len() != src.len() {
        return Err(InferError::InvalidFormat(format!(
            "add_in_place length mismatch: dst={}, src={}",
            dst.len(),
            src.len()
        )));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
    Ok(())
}

/// Numerically stable in-place softmax over `logits`.
pub fn softmax_in_place(logits: &mut [f32]) -> Result<(), InferError> {
    if logits.is_empty() {
        return Err(InferError::InvalidFormat(
            "softmax input must not be empty".into(),
        ));
    }

    let mut max_val = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v.is_nan() {
            return Err(InferError::InvalidFormat(
                "softmax input contains NaN".into(),
            ));
        }
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return Err(InferError::InvalidFormat(
            "softmax input has no finite maximum".into(),
        ));
    }

    let mut sum = 0.0f64;
    for v in logits.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += f64::from(e);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(InferError::InvalidFormat(
            "softmax normalizer must be finite and > 0".into(),
        ));
    }

    let inv_sum = (1.0 / sum) as f32;
    for v in logits.iter_mut() {
        *v *= inv_sum;
    }
    Ok(())
}

/// Single-token grouped-query causal attention over row-major `[token, kv_head, dim]` caches.
///
/// Uses `scores_scratch[..params.kv_len]` for attention weights with zero heap allocation.
/// Only the first `params.kv_len` token rows of `k_cache` and `v_cache` are read.
pub fn gqa_attention_token(
    params: GqaParams,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    scores_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    if params.kv_len == 0
        || params.head_count == 0
        || params.head_count_kv == 0
        || params.head_dim_k == 0
        || params.head_dim_v == 0
    {
        return Err(InferError::InvalidFormat(
            "GQA attention parameters must be greater than 0".into(),
        ));
    }
    if params.head_count_kv > params.head_count
        || !params.head_count.is_multiple_of(params.head_count_kv)
    {
        return Err(InferError::InvalidFormat(format!(
            "invalid GQA head ratio: head_count ({}) / head_count_kv ({})",
            params.head_count, params.head_count_kv
        )));
    }

    let q_needed = params
        .head_count
        .checked_mul(params.head_dim_k)
        .ok_or(InferError::ArithmeticOverflow)?;
    let out_needed = params
        .head_count
        .checked_mul(params.head_dim_v)
        .ok_or(InferError::ArithmeticOverflow)?;
    let k_stride = params
        .head_count_kv
        .checked_mul(params.head_dim_k)
        .ok_or(InferError::ArithmeticOverflow)?;
    let v_stride = params
        .head_count_kv
        .checked_mul(params.head_dim_v)
        .ok_or(InferError::ArithmeticOverflow)?;
    let k_needed = params
        .kv_len
        .checked_mul(k_stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    let v_needed = params
        .kv_len
        .checked_mul(v_stride)
        .ok_or(InferError::ArithmeticOverflow)?;

    if q.len() != q_needed {
        return Err(InferError::InvalidFormat(format!(
            "GQA q length ({}) != expected ({q_needed})",
            q.len()
        )));
    }
    if out.len() != out_needed {
        return Err(InferError::InvalidFormat(format!(
            "GQA out length ({}) != expected ({out_needed})",
            out.len()
        )));
    }
    if k_cache.len() < k_needed {
        return Err(InferError::InvalidFormat(format!(
            "GQA k_cache length ({}) < required ({k_needed})",
            k_cache.len()
        )));
    }
    if v_cache.len() < v_needed {
        return Err(InferError::InvalidFormat(format!(
            "GQA v_cache length ({}) < required ({v_needed})",
            v_cache.len()
        )));
    }
    if scores_scratch.len() < params.kv_len {
        return Err(InferError::InvalidFormat(format!(
            "GQA scores_scratch length ({}) < kv_len ({})",
            scores_scratch.len(),
            params.kv_len
        )));
    }

    let group_size = params.head_count / params.head_count_kv;
    let scale = 1.0 / (params.head_dim_k as f32).sqrt();
    let scores = &mut scores_scratch[..params.kv_len];

    for (q_h, (q_head, out_head)) in q
        .chunks_exact(params.head_dim_k)
        .zip(out.chunks_exact_mut(params.head_dim_v))
        .enumerate()
    {
        let kv_h = q_h / group_size;
        let k_off = kv_h * params.head_dim_k;
        let v_off = kv_h * params.head_dim_v;

        for (t, score) in scores.iter_mut().enumerate() {
            let k_start = t * k_stride + k_off;
            let k_head = &k_cache[k_start..k_start + params.head_dim_k];
            *score = vec_dot_f32(q_head, k_head)? * scale;
        }

        softmax_in_place(scores)?;

        out_head.fill(0.0);
        for (t, &prob) in scores.iter().enumerate() {
            let v_start = t * v_stride + v_off;
            let v_head = &v_cache[v_start..v_start + params.head_dim_v];
            for (dst, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                *dst += prob * vv;
            }
        }
    }

    Ok(())
}

/// Precomputed RoPE inverse frequencies and per-position `(cos, sin)` tables.
///
/// Reuses one `cos`/`sin` pass across all transformer layers and attention heads.
#[derive(Debug, Clone)]
pub struct RopeCache {
    rope_dim: usize,
    inv_freq: Vec<f64>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    prepared_pos: usize,
}

impl RopeCache {
    pub fn new(rope_dim: usize, freq_base: f32) -> Result<Self, InferError> {
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
            return Err(InferError::InvalidFormat(format!(
                "rope_dim ({rope_dim}) must be even and > 0"
            )));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(InferError::InvalidFormat(format!(
                "rope freq_base ({freq_base}) must be finite and > 0"
            )));
        }
        let half = rope_dim / 2;
        let base_f64 = f64::from(freq_base);
        let rope_dim_f64 = rope_dim as f64;
        let inv_freq = (0..half)
            .map(|i| base_f64.powf(-((2 * i) as f64) / rope_dim_f64))
            .collect();
        Ok(Self {
            rope_dim,
            inv_freq,
            cos: vec![1.0; half],
            sin: vec![0.0; half],
            prepared_pos: 0,
        })
    }

    pub fn prepare(&mut self, pos: usize) {
        if self.prepared_pos == pos {
            return;
        }
        let pos_f64 = pos as f64;
        for ((&inv, c), s) in self
            .inv_freq
            .iter()
            .zip(self.cos.iter_mut())
            .zip(self.sin.iter_mut())
        {
            let theta = pos_f64 * inv;
            *c = theta.cos() as f32;
            *s = theta.sin() as f32;
        }
        self.prepared_pos = pos;
    }
}

/// Applies RoPE in place using precomputed `cos`/`sin` tables from [`RopeCache`].
pub fn rope_apply_cached(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    style: RopeStyle,
    cache: &RopeCache,
) -> Result<(), InferError> {
    if cache.rope_dim > head_dim {
        return Err(InferError::InvalidFormat(format!(
            "rope_dim ({}) > head_dim ({head_dim})",
            cache.rope_dim
        )));
    }
    let expected = n_heads
        .checked_mul(head_dim)
        .ok_or(InferError::ArithmeticOverflow)?;
    if x.len() != expected {
        return Err(InferError::InvalidFormat(format!(
            "rope buffer length ({}) != expected ({expected})",
            x.len()
        )));
    }
    if cache.prepared_pos == 0 {
        return Ok(());
    }

    for head in x.chunks_exact_mut(head_dim) {
        let active = &mut head[..cache.rope_dim];
        match style {
            RopeStyle::Normal => {
                let (pairs, _) = active.as_chunks_mut::<2>();
                for ((pair, &c), &s) in pairs.iter_mut().zip(&cache.cos).zip(&cache.sin) {
                    let (x0, x1) = (pair[0], pair[1]);
                    pair[0] = x0 * c - x1 * s;
                    pair[1] = x0 * s + x1 * c;
                }
            }
            RopeStyle::Neox => {
                let (lo, hi) = active.split_at_mut(cache.rope_dim / 2);
                for (((x0, x1), &c), &s) in lo
                    .iter_mut()
                    .zip(hi.iter_mut())
                    .zip(&cache.cos)
                    .zip(&cache.sin)
                {
                    let (v0, v1) = (*x0, *x1);
                    *x0 = v0 * c - v1 * s;
                    *x1 = v0 * s + v1 * c;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    fn l2_norm(xs: &[f32]) -> f32 {
        xs.iter().map(|&v| v * v).sum::<f32>().sqrt()
    }

    #[test]
    fn rmsnorm_matches_reference_and_handles_zeros() {
        let x = [3.0f32, 4.0];
        let w = [2.0f32, 0.5];
        let eps = 1e-5f32;
        let rms = (12.5f64 + f64::from(eps)).sqrt() as f32;

        let mut out = [0.0f32; 2];
        rmsnorm(&x, &w, eps, &mut out).expect("rmsnorm");
        assert!(approx_eq(out[0], (3.0 / rms) * 2.0, 1e-6));
        assert!(approx_eq(out[1], (4.0 / rms) * 0.5, 1e-6));

        let mut in_place = x;
        rmsnorm_in_place(&mut in_place, &w, eps).expect("rmsnorm_in_place");
        assert_eq!(in_place, out);

        let zeros = [0.0f32; 4];
        let ones = [1.0f32; 4];
        let mut z_out = [9.0f32; 4];
        rmsnorm(&zeros, &ones, eps, &mut z_out).expect("zero rmsnorm");
        assert!(z_out.iter().all(|&v| v == 0.0));

        assert!(matches!(
            rmsnorm(&x, &w, 0.0, &mut out),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn rope_normal_and_neox_preserve_norm_and_match_formulas() {
        assert_eq!(RopeStyle::for_arch(ModelArch::Llama), RopeStyle::Normal);
        assert_eq!(RopeStyle::for_arch(ModelArch::Qwen2), RopeStyle::Neox);

        let orig = [1.0f32, 2.0, 3.0, 4.0];
        let t0 = 1.0f64;
        let t1 = 10_000.0f64.powf(-0.5);
        let (c0, s0) = (t0.cos() as f32, t0.sin() as f32);
        let (c1, s1) = (t1.cos() as f32, t1.sin() as f32);

        // Normal (adjacent pairs).
        let mut v_norm = orig;
        rope_apply_in_place(
            &mut v_norm,
            RopeParams {
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                pos: 1,
                freq_base: 10_000.0,
                style: RopeStyle::Normal,
            },
        )
        .expect("rope normal");
        assert!(approx_eq(v_norm[0], orig[0] * c0 - orig[1] * s0, 1e-6));
        assert!(approx_eq(v_norm[1], orig[0] * s0 + orig[1] * c0, 1e-6));
        assert!(approx_eq(v_norm[2], orig[2] * c1 - orig[3] * s1, 1e-6));
        assert!(approx_eq(v_norm[3], orig[2] * s1 + orig[3] * c1, 1e-6));
        assert!(approx_eq(l2_norm(&v_norm), l2_norm(&orig), 1e-5));

        // NeoX (split-half pairs).
        let mut v_neox = orig;
        rope_apply_in_place(
            &mut v_neox,
            RopeParams {
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                pos: 1,
                freq_base: 10_000.0,
                style: RopeStyle::Neox,
            },
        )
        .expect("rope neox");
        assert!(approx_eq(v_neox[0], orig[0] * c0 - orig[2] * s0, 1e-6));
        assert!(approx_eq(v_neox[2], orig[0] * s0 + orig[2] * c0, 1e-6));
        assert!(approx_eq(v_neox[1], orig[1] * c1 - orig[3] * s1, 1e-6));
        assert!(approx_eq(v_neox[3], orig[1] * s1 + orig[3] * c1, 1e-6));
        assert!(approx_eq(l2_norm(&v_neox), l2_norm(&orig), 1e-5));

        // Partial RoPE leaves trailing dims untouched.
        let mut v_part = orig;
        rope_apply_in_place(
            &mut v_part,
            RopeParams {
                n_heads: 1,
                head_dim: 4,
                rope_dim: 2,
                pos: 5,
                freq_base: 10_000.0,
                style: RopeStyle::Normal,
            },
        )
        .expect("rope partial");
        assert_eq!(v_part[2], orig[2]);
        assert_eq!(v_part[3], orig[3]);

        // pos = 0 is a no-op, but invalid rope_dim still fails.
        let mut v_zero = orig;
        rope_apply_in_place(
            &mut v_zero,
            RopeParams {
                n_heads: 1,
                head_dim: 4,
                rope_dim: 4,
                pos: 0,
                freq_base: 10_000.0,
                style: RopeStyle::Normal,
            },
        )
        .expect("rope pos 0");
        assert_eq!(v_zero, orig);
        assert!(matches!(
            rope_apply_in_place(
                &mut v_zero,
                RopeParams {
                    n_heads: 1,
                    head_dim: 4,
                    rope_dim: 3,
                    pos: 0,
                    freq_base: 10_000.0,
                    style: RopeStyle::Normal,
                },
            ),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn swiglu_and_add_in_place_match_reference() {
        let gate = [0.0f32, 2.0, -2.0];
        let up = [5.0f32, 3.0, -4.0];
        let mut out = [0.0f32; 3];
        swiglu(&gate, &up, &mut out).expect("swiglu");

        assert!(approx_eq(out[0], 0.0, 1e-6));
        assert!(approx_eq(
            out[1],
            (2.0 / (1.0 + (-2.0f32).exp())) * 3.0,
            1e-6
        ));
        assert!(approx_eq(
            out[2],
            (-2.0 / (1.0 + 2.0f32.exp())) * -4.0,
            1e-6
        ));

        add_in_place(&mut out, &[1.0, -1.0, 2.0]).expect("add_in_place");
        assert!(approx_eq(out[0], 1.0, 1e-6));
    }

    #[test]
    fn softmax_is_shift_invariant_and_rejects_bad_inputs() {
        let mut a = [0.0f32, 1.0, 2.0];
        let mut b = [1000.0f32, 1001.0, 1002.0];
        softmax_in_place(&mut a).expect("softmax a");
        softmax_in_place(&mut b).expect("softmax b");

        let sum_a: f32 = a.iter().sum();
        assert!(approx_eq(sum_a, 1.0, 1e-6));
        for (&va, &vb) in a.iter().zip(b.iter()) {
            assert!(approx_eq(va, vb, 1e-6));
        }

        assert!(matches!(
            softmax_in_place(&mut []),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            softmax_in_place(&mut [1.0, f32::NAN]),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            softmax_in_place(&mut [f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn gqa_attention_token_maps_query_groups_and_uses_backing_cache() {
        let params = GqaParams {
            kv_len: 2,
            head_count: 4,
            head_count_kv: 2,
            head_dim_k: 4,
            head_dim_v: 2,
        };
        // Query heads 0,1 attend to kv head 0; query heads 2,3 attend to kv head 1.
        let q = [
            // q_h 0 -> strongly prefers token 0
            10.0, 0.0, 0.0,
            0.0, // q_h 1 -> equal keys at kv_h 0 if both match dim 2/3 -> average
            0.0, 0.0, 1.0, 1.0, // q_h 2 -> strongly prefers token 1 on kv_h 1
            0.0, 10.0, 0.0, 0.0, // q_h 3 -> neutral (0 vector) -> exact average of kv_h 1
            0.0, 0.0, 0.0, 0.0,
        ];
        // Include an extra 3rd unused row to verify oversized backing KV cache works.
        let k_cache = [
            // t=0: kv_h 0, kv_h 1
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // t=1: kv_h 0, kv_h 1
            0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // t=2 (unused)
            9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
        ];
        let v_cache = [
            // t=0: kv_h 0 = [1, 2], kv_h 1 = [10, 20]
            1.0, 2.0, 10.0, 20.0, // t=1: kv_h 0 = [5, 6], kv_h 1 = [30, 40]
            5.0, 6.0, 30.0, 40.0, // t=2 (unused)
            99.0, 99.0, 99.0, 99.0,
        ];
        let mut scratch = [0.0f32; 4];
        let mut out = [0.0f32; 8];

        gqa_attention_token(params, &q, &k_cache, &v_cache, &mut scratch, &mut out)
            .expect("gqa attention");

        // q_h 0: exp(5) / (exp(5) + 1) weight on token 0.
        let w0 = 5.0f32.exp() / (5.0f32.exp() + 1.0);
        let w1 = 1.0 - w0;
        assert!(approx_eq(out[0], w0 * 1.0 + w1 * 5.0, 1e-5));
        assert!(approx_eq(out[1], w0 * 2.0 + w1 * 6.0, 1e-5));

        // q_h 1: scores are both 0 -> exact average of [1, 2] and [5, 6] = [3, 4].
        assert!(approx_eq(out[2], 3.0, 1e-6));
        assert!(approx_eq(out[3], 4.0, 1e-6));

        // q_h 2: strongly prefers token 1 of kv_h 1 -> w0 on [30, 40], w1 on [10, 20].
        assert!(approx_eq(out[4], w1 * 10.0 + w0 * 30.0, 1e-5));
        assert!(approx_eq(out[5], w1 * 20.0 + w0 * 40.0, 1e-5));

        // q_h 3: zero query -> exact average of [10, 20] and [30, 40] = [20, 30].
        assert!(approx_eq(out[6], 20.0, 1e-6));
        assert!(approx_eq(out[7], 30.0, 1e-6));

        // Insufficient scratch buffer must fail cleanly.
        let mut tiny = [0.0f32; 1];
        assert!(matches!(
            gqa_attention_token(params, &q, &k_cache, &v_cache, &mut tiny, &mut out),
            Err(InferError::InvalidFormat(_))
        ));
    }
}
