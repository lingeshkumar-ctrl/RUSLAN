//! Core transformer tensor operations: RMSNorm, SwiGLU, Softmax, RoPE (Normal & NeoX),
//! and SIMD + multi-threaded Grouped-Query Attention (GQA) with stack-tiled online softmax.

use infer_core::InferError;
use infer_core::config::ModelArch;

use crate::pool::ThreadPool;
use crate::simd::{axpy_strided_f32, dot_f32, dot_strided_f32, scale_f32};

/// KV positions processed per stack-resident online-softmax tile (`64 × 4B = 256B` in L1).
const ATTN_KV_TILE: usize = 64;

/// Computes `dst[i] += rhs[i]` in place.
pub fn add_in_place(dst: &mut [f32], rhs: &[f32]) -> Result<(), InferError> {
    if dst.len() != rhs.len() {
        return Err(InferError::InvalidFormat(format!(
            "add_in_place length mismatch: {} != {}",
            dst.len(),
            rhs.len()
        )));
    }
    for (d, &r) in dst.iter_mut().zip(rhs.iter()) {
        *d += r;
    }
    Ok(())
}

/// Computes `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), InferError> {
    if x.is_empty() {
        return Err(InferError::InvalidFormat(
            "rmsnorm input must not be empty".into(),
        ));
    }
    if x.len() != weight.len() || x.len() != out.len() {
        return Err(InferError::InvalidFormat(format!(
            "rmsnorm length mismatch: x={}, weight={}, out={}",
            x.len(),
            weight.len(),
            out.len()
        )));
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(InferError::InvalidFormat(format!(
            "rmsnorm eps ({eps}) must be finite and >= 0"
        )));
    }

    let mean_sq = dot_f32(x, x) / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for ((&xi, &wi), dst) in x.iter().zip(weight.iter()).zip(out.iter_mut()) {
        *dst = xi * inv_rms * wi;
    }
    Ok(())
}

/// Computes `out[i] = silu(gate[i]) * up[i]` where `silu(x) = x / (1 + exp(-x))`.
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
        let silu = g / (1.0 + (-g).exp());
        *dst = silu * u;
    }
    Ok(())
}

/// Applies numerically stable softmax to `x` in place.
pub fn softmax_in_place(x: &mut [f32]) -> Result<(), InferError> {
    if x.is_empty() {
        return Err(InferError::InvalidFormat(
            "softmax input must not be empty".into(),
        ));
    }
    let mut max_val = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v.is_nan() {
            return Err(InferError::InvalidFormat(
                "softmax input contains NaN".into(),
            ));
        }
        if v > max_val {
            max_val = v;
        }
    }

    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_val).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        scale_f32(x, 1.0 / sum);
    }
    Ok(())
}

/// Rotary position embedding pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Interleaved adjacent pairs `(2i, 2i + 1)` (Llama).
    Normal,
    /// Split-half pairs `(i, i + rope_dim / 2)` (Qwen2, GPT-NeoX).
    Neox,
}

impl RopeStyle {
    /// Selects the RoPE layout used by `arch`.
    pub fn for_arch(arch: ModelArch) -> Self {
        match arch.as_str() {
            "qwen2" | "qwen2moe" | "phi3" | "gemma" | "gemma2" => Self::Neox,
            _ => Self::Normal,
        }
    }
}

/// Parameters for uncached in-place RoPE application.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub pos: usize,
    pub freq_base: f32,
    pub style: RopeStyle,
}

/// Precomputed per-position `cos`/`sin` table reused across all layers and heads.
#[derive(Debug, Clone)]
pub struct RopeCache {
    rope_dim: usize,
    inv_freq: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    cached_pos: usize,
}

impl RopeCache {
    /// Precomputes inverse frequencies and initializes trig tables for `pos = 0`.
    pub fn new(rope_dim: usize, freq_base: f32) -> Result<Self, InferError> {
        if rope_dim == 0 || !rope_dim.is_multiple_of(2) {
            return Err(InferError::InvalidFormat(format!(
                "rope_dim ({rope_dim}) must be a positive even integer"
            )));
        }
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(InferError::InvalidFormat(format!(
                "rope freq_base ({freq_base}) must be finite and > 0"
            )));
        }

        let half = rope_dim / 2;
        let mut inv_freq = Vec::new();
        inv_freq
            .try_reserve_exact(half)
            .map_err(|_| InferError::OutOfMemory)?;
        for i in 0..half {
            let exp = -((2 * i) as f32) / (rope_dim as f32);
            inv_freq.push(freq_base.powf(exp));
        }

        let mut cos = Vec::new();
        cos.try_reserve_exact(half)
            .map_err(|_| InferError::OutOfMemory)?;
        cos.resize(half, 1.0);

        let mut sin = Vec::new();
        sin.try_reserve_exact(half)
            .map_err(|_| InferError::OutOfMemory)?;
        sin.resize(half, 0.0);

        Ok(Self {
            rope_dim,
            inv_freq,
            cos,
            sin,
            cached_pos: 0,
        })
    }

    /// Updates the cached `cos`/`sin` vectors if `pos` changed since the last call.
    pub fn prepare(&mut self, pos: usize) {
        if pos == self.cached_pos {
            return;
        }
        let pos_f = pos as f32;
        for ((&freq, c), s) in self
            .inv_freq
            .iter()
            .zip(self.cos.iter_mut())
            .zip(self.sin.iter_mut())
        {
            let (sin_v, cos_v) = (pos_f * freq).sin_cos();
            *c = cos_v;
            *s = sin_v;
        }
        self.cached_pos = pos;
    }
}

/// Applies rotary embeddings in place to `x` (`[n_heads, head_dim]`) using `cache`.
pub fn rope_apply_cached(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    style: RopeStyle,
    cache: &RopeCache,
) -> Result<(), InferError> {
    if n_heads == 0 || head_dim == 0 {
        return Err(InferError::InvalidFormat(
            "RoPE n_heads and head_dim must be greater than 0".into(),
        ));
    }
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
            "RoPE slice length ({}) != n_heads * head_dim ({expected})",
            x.len()
        )));
    }

    match style {
        RopeStyle::Normal => {
            for head in x.chunks_exact_mut(head_dim) {
                let (pairs, _) = head[..cache.rope_dim].as_chunks_mut::<2>();
                for (pair, (&c, &s)) in pairs.iter_mut().zip(cache.cos.iter().zip(cache.sin.iter()))
                {
                    let x0 = pair[0];
                    let x1 = pair[1];
                    pair[0] = x0 * c - x1 * s;
                    pair[1] = x0 * s + x1 * c;
                }
            }
        }
        RopeStyle::Neox => {
            let half = cache.rope_dim / 2;
            for head in x.chunks_exact_mut(head_dim) {
                let (lo, hi) = head[..cache.rope_dim].split_at_mut(half);
                for ((x0, x1), (&c, &s)) in lo
                    .iter_mut()
                    .zip(hi.iter_mut())
                    .zip(cache.cos.iter().zip(cache.sin.iter()))
                {
                    let a = *x0;
                    let b = *x1;
                    *x0 = a * c - b * s;
                    *x1 = a * s + b * c;
                }
            }
        }
    }
    Ok(())
}

/// Applies rotary embeddings in place without an external [`RopeCache`].
pub fn rope_apply_in_place(x: &mut [f32], params: RopeParams) -> Result<(), InferError> {
    let mut cache = RopeCache::new(params.rope_dim, params.freq_base)?;
    cache.prepare(params.pos);
    rope_apply_cached(x, params.n_heads, params.head_dim, params.style, &cache)
}

/// Dimensions and sequence length for Grouped-Query Attention (GQA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GqaParams {
    pub kv_len: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
}

#[derive(Clone, Copy)]
struct ValidatedGqaDims {
    q_dim: usize,
    k_stride: usize,
    v_stride: usize,
    out_dim: usize,
    group_size: usize,
}

#[derive(Clone, Copy)]
struct GqaKernelSpec {
    kv_len: usize,
    k_stride: usize,
    v_stride: usize,
    scale: f32,
}

fn validate_gqa_dims(params: GqaParams) -> Result<ValidatedGqaDims, InferError> {
    if params.kv_len == 0
        || params.head_count == 0
        || params.head_count_kv == 0
        || params.head_dim_k == 0
        || params.head_dim_v == 0
    {
        return Err(InferError::InvalidFormat(
            "GQA dimensions and kv_len must be greater than 0".into(),
        ));
    }
    if !params.head_count.is_multiple_of(params.head_count_kv) {
        return Err(InferError::InvalidFormat(format!(
            "head_count ({}) must be a multiple of head_count_kv ({})",
            params.head_count, params.head_count_kv
        )));
    }
    let q_dim = params
        .head_count
        .checked_mul(params.head_dim_k)
        .ok_or(InferError::ArithmeticOverflow)?;
    let k_stride = params
        .head_count_kv
        .checked_mul(params.head_dim_k)
        .ok_or(InferError::ArithmeticOverflow)?;
    let v_stride = params
        .head_count_kv
        .checked_mul(params.head_dim_v)
        .ok_or(InferError::ArithmeticOverflow)?;
    let out_dim = params
        .head_count
        .checked_mul(params.head_dim_v)
        .ok_or(InferError::ArithmeticOverflow)?;
    let group_size = params.head_count / params.head_count_kv;

    Ok(ValidatedGqaDims {
        q_dim,
        k_stride,
        v_stride,
        out_dim,
        group_size,
    })
}

/// Computes single-head attention over `0..spec.kv_len` using stack-tiled online softmax
/// and `AVX2+FMA` strided kernels (`dot_strided_f32`, `axpy_strided_f32`, `scale_f32`).
fn gqa_attend_head(
    spec: GqaKernelSpec,
    q_head: &[f32],
    k_head_base: &[f32],
    v_head_base: &[f32],
    out_head: &mut [f32],
) {
    out_head.fill(0.0);
    let mut m_running = f32::NEG_INFINITY;
    let mut l_running = 0.0f32;
    let mut tile_scores = [0.0f32; ATTN_KV_TILE];

    let mut tile_start = 0usize;
    while tile_start < spec.kv_len {
        let tile_len = (spec.kv_len - tile_start).min(ATTN_KV_TILE);
        let scores = &mut tile_scores[..tile_len];

        dot_strided_f32(
            q_head,
            &k_head_base[tile_start * spec.k_stride..],
            spec.k_stride,
            spec.scale,
            scores,
        );

        let mut tile_max = f32::NEG_INFINITY;
        for &s in scores.iter() {
            if s > tile_max {
                tile_max = s;
            }
        }

        let m_new = m_running.max(tile_max);
        if tile_start > 0 && m_new > m_running {
            let corr = (m_running - m_new).exp();
            scale_f32(out_head, corr);
            l_running *= corr;
        }

        let mut tile_sum = 0.0f32;
        for s in scores.iter_mut() {
            let w = (*s - m_new).exp();
            *s = w;
            tile_sum += w;
        }

        axpy_strided_f32(
            out_head,
            scores,
            &v_head_base[tile_start * spec.v_stride..],
            spec.v_stride,
        );

        m_running = m_new;
        l_running += tile_sum;
        tile_start += tile_len;
    }

    if l_running > 0.0 {
        scale_f32(out_head, 1.0 / l_running);
    }
}

/// Single-threaded, SIMD-accelerated GQA for one query token (preserves legacy signature).
pub fn gqa_attention_token(
    params: GqaParams,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    scores_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<(), InferError> {
    let dims = validate_gqa_dims(params)?;
    let expected_k = params
        .kv_len
        .checked_mul(dims.k_stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    let expected_v = params
        .kv_len
        .checked_mul(dims.v_stride)
        .ok_or(InferError::ArithmeticOverflow)?;

    if q.len() != dims.q_dim {
        return Err(InferError::InvalidFormat(format!(
            "GQA q length ({}) != expected ({})",
            q.len(),
            dims.q_dim
        )));
    }
    if k_cache.len() != expected_k {
        return Err(InferError::InvalidFormat(format!(
            "GQA k_cache length ({}) != expected ({expected_k})",
            k_cache.len()
        )));
    }
    if v_cache.len() != expected_v {
        return Err(InferError::InvalidFormat(format!(
            "GQA v_cache length ({}) != expected ({expected_v})",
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
    if out.len() != dims.out_dim {
        return Err(InferError::InvalidFormat(format!(
            "GQA out length ({}) != expected ({})",
            out.len(),
            dims.out_dim
        )));
    }

    let spec = GqaKernelSpec {
        kv_len: params.kv_len,
        k_stride: dims.k_stride,
        v_stride: dims.v_stride,
        scale: 1.0 / (params.head_dim_k as f32).sqrt(),
    };

    for (h, out_head) in out.chunks_exact_mut(params.head_dim_v).enumerate() {
        let kv_h = h / dims.group_size;
        let q_head = &q[h * params.head_dim_k..(h + 1) * params.head_dim_k];
        let k_base = &k_cache[kv_h * params.head_dim_k..];
        let v_base = &v_cache[kv_h * params.head_dim_v..];
        gqa_attend_head(spec, q_head, k_base, v_base, out_head);
    }
    Ok(())
}

/// Multi-threaded, SIMD-accelerated single-token GQA using stack-tiled online softmax.
///
/// Splits the `head_count` query heads across `pool` with zero heap or scratch allocation.
pub fn gqa_attention_token_parallel(
    params: GqaParams,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    pool: &mut ThreadPool,
) -> Result<(), InferError> {
    let dims = validate_gqa_dims(params)?;
    let expected_k = params
        .kv_len
        .checked_mul(dims.k_stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    let expected_v = params
        .kv_len
        .checked_mul(dims.v_stride)
        .ok_or(InferError::ArithmeticOverflow)?;

    if q.len() != dims.q_dim {
        return Err(InferError::InvalidFormat(format!(
            "GQA q length ({}) != expected ({})",
            q.len(),
            dims.q_dim
        )));
    }
    if k_cache.len() != expected_k {
        return Err(InferError::InvalidFormat(format!(
            "GQA k_cache length ({}) != expected ({expected_k})",
            k_cache.len()
        )));
    }
    if v_cache.len() != expected_v {
        return Err(InferError::InvalidFormat(format!(
            "GQA v_cache length ({}) != expected ({expected_v})",
            v_cache.len()
        )));
    }
    if out.len() != dims.out_dim {
        return Err(InferError::InvalidFormat(format!(
            "GQA out length ({}) != expected ({})",
            out.len(),
            dims.out_dim
        )));
    }

    let spec = GqaKernelSpec {
        kv_len: params.kv_len,
        k_stride: dims.k_stride,
        v_stride: dims.v_stride,
        scale: 1.0 / (params.head_dim_k as f32).sqrt(),
    };
    let work_per_head = params
        .kv_len
        .saturating_mul(params.head_dim_k.saturating_add(params.head_dim_v));

    pool.parallel_for_fine(
        out,
        params.head_dim_v,
        work_per_head,
        |start_h, out_chunk| {
            for (local_h, out_head) in out_chunk.chunks_exact_mut(params.head_dim_v).enumerate() {
                let h = start_h + local_h;
                let kv_h = h / dims.group_size;
                let q_head = &q[h * params.head_dim_k..(h + 1) * params.head_dim_k];
                let k_base = &k_cache[kv_h * params.head_dim_k..];
                let v_base = &v_cache[kv_h * params.head_dim_v..];
                gqa_attend_head(spec, q_head, k_base, v_base, out_head);
            }
        },
    );
    Ok(())
}

/// Multi-threaded, SIMD-accelerated causal GQA for a prefill batch covering
/// sequence positions `start_pos..params.kv_len`.
///
/// Dispatches all `batch × head_count` causal `(token, head)` pairs across `pool`
/// using dynamic work-stealing so triangular causal workloads stay balanced.
pub fn gqa_attention_batch_parallel(
    params: GqaParams,
    start_pos: usize,
    q_batch: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out_batch: &mut [f32],
    pool: &mut ThreadPool,
) -> Result<(), InferError> {
    let dims = validate_gqa_dims(params)?;
    if start_pos >= params.kv_len {
        return Err(InferError::InvalidFormat(format!(
            "GQA batch start_pos ({start_pos}) >= kv_len ({})",
            params.kv_len
        )));
    }
    let batch = params.kv_len - start_pos;
    let expected_q = batch
        .checked_mul(dims.q_dim)
        .ok_or(InferError::ArithmeticOverflow)?;
    let expected_k = params
        .kv_len
        .checked_mul(dims.k_stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    let expected_v = params
        .kv_len
        .checked_mul(dims.v_stride)
        .ok_or(InferError::ArithmeticOverflow)?;
    let expected_out = batch
        .checked_mul(dims.out_dim)
        .ok_or(InferError::ArithmeticOverflow)?;

    if q_batch.len() != expected_q {
        return Err(InferError::InvalidFormat(format!(
            "GQA q_batch length ({}) != expected ({expected_q})",
            q_batch.len()
        )));
    }
    if k_cache.len() != expected_k {
        return Err(InferError::InvalidFormat(format!(
            "GQA k_cache length ({}) != expected ({expected_k})",
            k_cache.len()
        )));
    }
    if v_cache.len() != expected_v {
        return Err(InferError::InvalidFormat(format!(
            "GQA v_cache length ({}) != expected ({expected_v})",
            v_cache.len()
        )));
    }
    if out_batch.len() != expected_out {
        return Err(InferError::InvalidFormat(format!(
            "GQA out_batch length ({}) != expected ({expected_out})",
            out_batch.len()
        )));
    }

    let scale = 1.0 / (params.head_dim_k as f32).sqrt();
    let avg_kv = start_pos + batch.div_ceil(2);
    let work_per_item = avg_kv.saturating_mul(params.head_dim_k.saturating_add(params.head_dim_v));

    pool.parallel_for_fine(
        out_batch,
        params.head_dim_v,
        work_per_item,
        |start_item, out_chunk| {
            for (local_idx, out_head) in out_chunk.chunks_exact_mut(params.head_dim_v).enumerate() {
                let item = start_item + local_idx;
                let tok = item / params.head_count;
                let h = item % params.head_count;
                let kv_h = h / dims.group_size;
                let tok_kv_len = start_pos + tok + 1;

                let q_off = tok * dims.q_dim + h * params.head_dim_k;
                let q_head = &q_batch[q_off..q_off + params.head_dim_k];
                let k_base = &k_cache[kv_h * params.head_dim_k..];
                let v_base = &v_cache[kv_h * params.head_dim_v..];

                let spec = GqaKernelSpec {
                    kv_len: tok_kv_len,
                    k_stride: dims.k_stride,
                    v_stride: dims.v_stride,
                    scale,
                };
                gqa_attend_head(spec, q_head, k_base, v_base, out_head);
            }
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_swiglu_and_softmax_match_reference() {
        let x = [3.0f32, 4.0];
        let w = [2.0f32, 0.5];
        let mut out = [0.0f32; 2];
        rmsnorm(&x, &w, 0.0, &mut out).expect("rmsnorm");
        let inv = 1.0 / (12.5f32).sqrt();
        assert!((out[0] - 3.0 * inv * 2.0).abs() <= 1e-6);
        assert!((out[1] - 4.0 * inv * 0.5).abs() <= 1e-6);

        let gate = [0.0f32, 1.0];
        let up = [2.0f32, 3.0];
        swiglu(&gate, &up, &mut out).expect("swiglu");
        assert!(out[0].abs() <= 1e-6);
        let expected1 = (1.0 / (1.0 + (-1.0f32).exp())) * 3.0;
        assert!((out[1] - expected1).abs() <= 1e-6);

        let mut probs = [1000.0f32, 1001.0, 1000.0];
        softmax_in_place(&mut probs).expect("softmax");
        let total: f32 = probs.iter().sum();
        assert!((total - 1.0).abs() <= 1e-6);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn rope_cached_matches_in_place_for_normal_and_neox() {
        for style in [RopeStyle::Normal, RopeStyle::Neox] {
            let init = [1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -0.5];
            let mut a = init;
            let mut b = init;
            let mut cache = RopeCache::new(4, 10_000.0).expect("rope cache");
            cache.prepare(7);
            rope_apply_cached(&mut a, 2, 4, style, &cache).expect("cached rope");
            rope_apply_in_place(
                &mut b,
                RopeParams {
                    n_heads: 2,
                    head_dim: 4,
                    rope_dim: 4,
                    pos: 7,
                    freq_base: 10_000.0,
                    style,
                },
            )
            .expect("in-place rope");
            for (&va, &vb) in a.iter().zip(b.iter()) {
                assert!((va - vb).abs() <= 1e-6, "style={style:?} a={va} b={vb}");
            }
        }
    }

    #[test]
    fn tiled_online_softmax_and_parallel_gqa_match_exact_reference() {
        let head_count = 14usize;
        let head_count_kv = 2usize;
        let head_dim_k = 64usize;
        let head_dim_v = 64usize;
        let kv_len = 135usize; // Spans 3 tiles (64 + 64 + 7)
        let q_dim = head_count * head_dim_k;
        let k_stride = head_count_kv * head_dim_k;
        let v_stride = head_count_kv * head_dim_v;
        let out_dim = head_count * head_dim_v;

        let q: Vec<f32> = (0..q_dim)
            .map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.03)
            .collect();
        // Grow magnitude slightly with position so later tiles trigger running-max rescaling.
        let k_cache: Vec<f32> = (0..kv_len * k_stride)
            .map(|i| {
                let pos = i / k_stride;
                let base = (((i * 31) % 97) as f32 - 48.0) * 0.025;
                base * (1.0 + (pos as f32) * 0.008)
            })
            .collect();
        let v_cache: Vec<f32> = (0..kv_len * v_stride)
            .map(|i| (((i * 17) % 83) as f32 - 41.0) * 0.04)
            .collect();

        // Exact 3-pass scalar reference.
        let scale = 1.0 / (head_dim_k as f32).sqrt();
        let group_size = head_count / head_count_kv;
        let mut ref_out = vec![0.0f32; out_dim];
        for h in 0..head_count {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim_k..(h + 1) * head_dim_k];
            let mut probs = vec![0.0f32; kv_len];
            for (t, p) in probs.iter_mut().enumerate() {
                let kh = &k_cache
                    [t * k_stride + kv_h * head_dim_k..t * k_stride + (kv_h + 1) * head_dim_k];
                *p = qh.iter().zip(kh.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            }
            softmax_in_place(&mut probs).expect("ref softmax");
            let oh = &mut ref_out[h * head_dim_v..(h + 1) * head_dim_v];
            for (t, &w) in probs.iter().enumerate() {
                let vh = &v_cache
                    [t * v_stride + kv_h * head_dim_v..t * v_stride + (kv_h + 1) * head_dim_v];
                for (dst, &val) in oh.iter_mut().zip(vh.iter()) {
                    *dst += w * val;
                }
            }
        }

        let params = GqaParams {
            kv_len,
            head_count,
            head_count_kv,
            head_dim_k,
            head_dim_v,
        };
        let mut serial_out = vec![0.0f32; out_dim];
        let mut scratch = vec![0.0f32; kv_len];
        gqa_attention_token(
            params,
            &q,
            &k_cache,
            &v_cache,
            &mut scratch,
            &mut serial_out,
        )
        .expect("serial tiled gqa");

        let mut pool = ThreadPool::new(4);
        let mut par_out = vec![0.0f32; out_dim];
        gqa_attention_token_parallel(params, &q, &k_cache, &v_cache, &mut par_out, &mut pool)
            .expect("parallel tiled gqa");

        for ((&r, &s), &p) in ref_out.iter().zip(serial_out.iter()).zip(par_out.iter()) {
            assert!((r - s).abs() <= 1e-4, "serial mismatch: ref={r} got={s}");
            assert!(
                (s - p).abs() <= 1e-6,
                "parallel mismatch: serial={s} par={p}"
            );
        }

        // Verify batched causal GQA across tile boundary (start_pos=70, batch=19 -> kv_len=89).
        let start_pos = 70usize;
        let batch = 19usize;
        let batch_kv = start_pos + batch;
        let q_batch: Vec<f32> = (0..batch * q_dim)
            .map(|i| (((i * 29) % 73) as f32 - 36.0) * 0.03)
            .collect();
        let k_sub = &k_cache[..batch_kv * k_stride];
        let v_sub = &v_cache[..batch_kv * v_stride];

        let mut batch_out = vec![0.0f32; batch * out_dim];
        gqa_attention_batch_parallel(
            GqaParams {
                kv_len: batch_kv,
                head_count,
                head_count_kv,
                head_dim_k,
                head_dim_v,
            },
            start_pos,
            &q_batch,
            k_sub,
            v_sub,
            &mut batch_out,
            &mut pool,
        )
        .expect("batched parallel gqa");

        for tok in 0..batch {
            let tok_kv = start_pos + tok + 1;
            let mut single_out = vec![0.0f32; out_dim];
            gqa_attention_token(
                GqaParams {
                    kv_len: tok_kv,
                    head_count,
                    head_count_kv,
                    head_dim_k,
                    head_dim_v,
                },
                &q_batch[tok * q_dim..(tok + 1) * q_dim],
                &k_cache[..tok_kv * k_stride],
                &v_cache[..tok_kv * v_stride],
                &mut scratch,
                &mut single_out,
            )
            .expect("single token ref");
            for (&b, &s) in batch_out[tok * out_dim..(tok + 1) * out_dim]
                .iter()
                .zip(single_out.iter())
            {
                assert!(
                    (b - s).abs() <= 1e-6,
                    "batch causal mismatch tok={tok}: batch={b} single={s}"
                );
            }
        }
    }
}
