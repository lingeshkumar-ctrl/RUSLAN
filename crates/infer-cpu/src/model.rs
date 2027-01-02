//! Safe, zero-allocation forward pass, batched prefill, and sampler for `llama` and `qwen2` GGUFs.

use std::collections::HashMap;

use infer_core::InferError;
use infer_core::arena::{Arena, DEFAULT_F32_ALIGN};
use infer_core::config::ModelConfig;
use infer_core::gguf::{GgmlType, GgufFile, TensorInfo};

use crate::batch::{matmul_f32_rows, matmul_q8_0_rows, matmul_q8_k_rows};
use crate::k_quants::{
    Q8KBlock, QK_K, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k, matvec_q8_k_rows,
    quantize_q8_k,
};
use crate::kv_cache::KvCache;
use crate::ops::{
    GqaParams, RopeCache, RopeStyle, add_in_place, gqa_attention_batch_parallel,
    gqa_attention_token_parallel, rmsnorm, rope_apply_cached, softmax_in_place, swiglu,
};
use crate::pool::{ThreadPool, default_threads};
use crate::quant::{
    Q8_0_BLOCK_BYTES, QK8_0, dequantize_bf16, dequantize_f16, dequantize_f32, dequantize_q4_0,
    dequantize_q5_0, dequantize_q8_0, matvec_f32_rows, matvec_q8_0_rows, quantize_q8_0,
};

/// Maximum prompt tokens batched per prefill chunk (keeps scratch buffers inside L3 cache).
const PREFILL_CHUNK: usize = 32;

#[derive(Debug, Clone, Copy)]
struct MatrixView<'a> {
    ggml_type: GgmlType,
    data: &'a [u8],
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

#[derive(Debug)]
struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    wq: MatrixView<'a>,
    bq: Option<Vec<f32>>,
    wk: MatrixView<'a>,
    bk: Option<Vec<f32>>,
    wv: MatrixView<'a>,
    bv: Option<Vec<f32>>,
    wo: MatrixView<'a>,
    ffn_norm: Vec<f32>,
    w_gate: MatrixView<'a>,
    w_up: MatrixView<'a>,
    w_down: MatrixView<'a>,
}

#[derive(Debug, Clone, Copy)]
struct ModelDims {
    embd: usize,
    ff: usize,
    vocab_size: usize,
    head_count: usize,
    head_count_kv: usize,
    head_dim_k: usize,
    head_dim_v: usize,
    rope_dim: usize,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
    v_total: usize,
    rope_style: RopeStyle,
}

/// CPU transformer borrowing weight bytes directly from [`GgufFile`].
#[derive(Debug)]
pub struct CpuModel<'a> {
    config: ModelConfig,
    dims: ModelDims,
    token_embd: MatrixView<'a>,
    output: MatrixView<'a>,
    output_norm: Vec<f32>,
    layers: Vec<LayerWeights<'a>>,
    kv_cache: KvCache,
    arena: Arena<f32>,
    rope_cache: RopeCache,
    act_q8_0: Vec<u8>,
    act_q8_k: Vec<Q8KBlock>,
    pool: ThreadPool,
    logits: Vec<f32>,
}

impl<'a> CpuModel<'a> {
    /// Validates all required tensors and pre-allocates activation and KV-cache buffers.
    pub fn from_gguf(gguf: &GgufFile<'a>, max_seq_len: usize) -> Result<Self, InferError> {
        let config = ModelConfig::from_gguf(gguf)?;
        let dims = build_dims(&config)?;
        let kv_cache = KvCache::new(&config, max_seq_len)?;

        let mut tensor_map = HashMap::new();
        tensor_map
            .try_reserve(gguf.tensors.len())
            .map_err(|_| InferError::OutOfMemory)?;
        for info in &gguf.tensors {
            tensor_map.insert(info.name, info);
        }

        let token_embd = load_matrix(
            gguf,
            &tensor_map,
            "token_embd.weight",
            dims.vocab_size,
            dims.embd,
        )?;
        let output_norm = load_vector(gguf, &tensor_map, "output_norm.weight", dims.embd)?;
        let output = match tensor_map.get("output.weight") {
            Some(_) => load_matrix(
                gguf,
                &tensor_map,
                "output.weight",
                dims.vocab_size,
                dims.embd,
            )?,
            None => token_embd,
        };

        let n_layers =
            usize::try_from(config.block_count).map_err(|_| InferError::ArithmeticOverflow)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(n_layers)
            .map_err(|_| InferError::OutOfMemory)?;

        for l in 0..n_layers {
            let attn_norm = load_vector(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_norm.weight"),
                dims.embd,
            )?;
            let wq = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_q.weight"),
                dims.q_dim,
                dims.embd,
            )?;
            let bq = load_optional_vector(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_q.bias"),
                dims.q_dim,
            )?;
            let wk = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_k.weight"),
                dims.k_dim,
                dims.embd,
            )?;
            let bk = load_optional_vector(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_k.bias"),
                dims.k_dim,
            )?;
            let wv = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_v.weight"),
                dims.v_dim,
                dims.embd,
            )?;
            let bv = load_optional_vector(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_v.bias"),
                dims.v_dim,
            )?;
            let wo = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.attn_output.weight"),
                dims.embd,
                dims.v_total,
            )?;
            let ffn_norm = load_vector(
                gguf,
                &tensor_map,
                &format!("blk.{l}.ffn_norm.weight"),
                dims.embd,
            )?;
            let w_gate = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.ffn_gate.weight"),
                dims.ff,
                dims.embd,
            )?;
            let w_up = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.ffn_up.weight"),
                dims.ff,
                dims.embd,
            )?;
            let w_down = load_matrix(
                gguf,
                &tensor_map,
                &format!("blk.{l}.ffn_down.weight"),
                dims.embd,
                dims.ff,
            )?;

            layers.push(LayerWeights {
                attn_norm,
                wq,
                bq,
                wk,
                bk,
                wv,
                bv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let arena_elems = compute_arena_elems(&dims)?;
        let arena = Arena::new(arena_elems, DEFAULT_F32_ALIGN)?;

        let rope_cache = RopeCache::new(dims.rope_dim, config.rope_freq_base)?;
        let max_cols = dims.embd.max(dims.v_total).max(dims.ff);
        let q8_0_bytes = (max_cols / QK8_0) * Q8_0_BLOCK_BYTES;
        let q8_k_blocks = max_cols / QK_K;

        let act_q8_0 = alloc_zeroed(q8_0_bytes, 0u8)?;
        let act_q8_k = alloc_zeroed(q8_k_blocks, Q8KBlock::ZERO)?;
        let logits = alloc_zeroed(dims.vocab_size, 0.0f32)?;

        Ok(Self {
            config,
            dims,
            token_embd,
            output,
            output_norm,
            layers,
            kv_cache,
            arena,
            rope_cache,
            act_q8_0,
            act_q8_k,
            pool: ThreadPool::new(default_threads()),
            logits,
        })
    }

    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub const fn kv_cache(&self) -> &KvCache {
        &self.kv_cache
    }

    pub fn reset_cache(&mut self) {
        self.kv_cache.clear();
    }

    pub const fn num_threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn set_num_threads(&mut self, threads: usize) {
        let clamped = threads.max(1);
        if clamped != self.pool.num_threads() {
            self.pool = ThreadPool::new(clamped);
        }
    }

    /// Runs a single-token forward pass at sequence index `pos` and returns logits.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<&[f32], InferError> {
        let token_idx = usize::try_from(token_id).map_err(|_| InferError::ArithmeticOverflow)?;
        if token_idx >= self.dims.vocab_size {
            return Err(InferError::InvalidFormat(format!(
                "token_id ({token_id}) >= vocab_size ({})",
                self.dims.vocab_size
            )));
        }
        if pos >= self.kv_cache.max_seq_len() {
            return Err(InferError::InvalidFormat(format!(
                "pos ({pos}) >= max_seq_len ({})",
                self.kv_cache.max_seq_len()
            )));
        }

        let dims = self.dims;
        let eps = self.config.rms_norm_eps;
        let kv_len = pos + 1;
        self.rope_cache.prepare(pos);

        let mut frame = self.arena.frame();
        let x = frame.alloc(dims.embd)?;
        let x_norm = frame.alloc(dims.embd)?;
        let q = frame.alloc(dims.q_dim)?;
        let k = frame.alloc(dims.k_dim)?;
        let v = frame.alloc(dims.v_dim)?;
        let attn_out = frame.alloc(dims.v_total)?;
        let proj = frame.alloc(dims.embd)?;
        let ff_gate = frame.alloc(dims.ff)?;
        let ff_up = frame.alloc(dims.ff)?;
        let ff_act = frame.alloc(dims.ff)?;

        // 1. Lookup and dequantize the single input token embedding row.
        let emb_start = token_idx
            .checked_mul(self.token_embd.row_bytes)
            .ok_or(InferError::ArithmeticOverflow)?;
        let emb_end = emb_start
            .checked_add(self.token_embd.row_bytes)
            .ok_or(InferError::ArithmeticOverflow)?;
        let emb_row = self
            .token_embd
            .data
            .get(emb_start..emb_end)
            .ok_or_else(|| InferError::InvalidFormat("token embedding row out of bounds".into()))?;
        dequantize_tensor_into(self.token_embd.ggml_type, emb_row, x)?;

        let gqa_params = GqaParams {
            kv_len,
            head_count: dims.head_count,
            head_count_kv: dims.head_count_kv,
            head_dim_k: dims.head_dim_k,
            head_dim_v: dims.head_dim_v,
        };

        // 2. Transformer blocks.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rmsnorm(x, &layer.attn_norm, eps, x_norm)?;

            let qkv_in = prepare_input(
                x_norm,
                &[layer.wq.ggml_type, layer.wk.ggml_type, layer.wv.ggml_type],
                &mut self.act_q8_0,
                &mut self.act_q8_k,
            )?;
            matvec_prepared(layer.wq, &qkv_in, q, &mut self.pool);
            if let Some(bq) = layer.bq.as_deref() {
                add_in_place(q, bq)?;
            }
            matvec_prepared(layer.wk, &qkv_in, k, &mut self.pool);
            if let Some(bk) = layer.bk.as_deref() {
                add_in_place(k, bk)?;
            }
            matvec_prepared(layer.wv, &qkv_in, v, &mut self.pool);
            if let Some(bv) = layer.bv.as_deref() {
                add_in_place(v, bv)?;
            }

            rope_apply_cached(
                q,
                dims.head_count,
                dims.head_dim_k,
                dims.rope_style,
                &self.rope_cache,
            )?;
            rope_apply_cached(
                k,
                dims.head_count_kv,
                dims.head_dim_k,
                dims.rope_style,
                &self.rope_cache,
            )?;

            self.kv_cache.store(layer_idx, pos, k, v)?;
            let (k_cache, v_cache) = self.kv_cache.layer_slices(layer_idx, kv_len)?;
            gqa_attention_token_parallel(
                gqa_params,
                q,
                k_cache,
                v_cache,
                attn_out,
                &mut self.pool,
            )?;

            let o_in = prepare_input(
                attn_out,
                &[layer.wo.ggml_type],
                &mut self.act_q8_0,
                &mut self.act_q8_k,
            )?;
            matvec_prepared(layer.wo, &o_in, proj, &mut self.pool);
            add_in_place(x, proj)?;

            rmsnorm(x, &layer.ffn_norm, eps, x_norm)?;
            let ff_in = prepare_input(
                x_norm,
                &[layer.w_gate.ggml_type, layer.w_up.ggml_type],
                &mut self.act_q8_0,
                &mut self.act_q8_k,
            )?;
            matvec_prepared(layer.w_gate, &ff_in, ff_gate, &mut self.pool);
            matvec_prepared(layer.w_up, &ff_in, ff_up, &mut self.pool);
            swiglu(ff_gate, ff_up, ff_act)?;

            let down_in = prepare_input(
                ff_act,
                &[layer.w_down.ggml_type],
                &mut self.act_q8_0,
                &mut self.act_q8_k,
            )?;
            matvec_prepared(layer.w_down, &down_in, proj, &mut self.pool);
            add_in_place(x, proj)?;
        }

        // 3. Final normalization and LM-head logits projection.
        rmsnorm(x, &self.output_norm, eps, x_norm)?;
        let out_in = prepare_input(
            x_norm,
            &[self.output.ggml_type],
            &mut self.act_q8_0,
            &mut self.act_q8_k,
        )?;
        matvec_prepared(self.output, &out_in, &mut self.logits, &mut self.pool);
        Ok(&self.logits)
    }

    /// Runs batched prompt prefill for `tokens` starting at `start_pos`, returning
    /// logits for the final token only (skipping redundant LM-head passes).
    pub fn forward_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<&[f32], InferError> {
        if tokens.is_empty() {
            return Err(InferError::InvalidFormat(
                "forward_tokens requires at least one token".into(),
            ));
        }
        if tokens.len() == 1 {
            return self.forward_token(tokens[0], start_pos);
        }

        let end_pos = start_pos
            .checked_add(tokens.len())
            .ok_or(InferError::ArithmeticOverflow)?;
        if end_pos > self.kv_cache.max_seq_len() {
            return Err(InferError::InvalidFormat(format!(
                "prefill end_pos ({end_pos}) > max_seq_len ({})",
                self.kv_cache.max_seq_len()
            )));
        }
        for &tok in tokens {
            let idx = usize::try_from(tok).map_err(|_| InferError::ArithmeticOverflow)?;
            if idx >= self.dims.vocab_size {
                return Err(InferError::InvalidFormat(format!(
                    "token_id ({tok}) >= vocab_size ({})",
                    self.dims.vocab_size
                )));
            }
        }

        let dims = self.dims;
        let eps = self.config.rms_norm_eps;
        let max_batch = tokens.len().min(PREFILL_CHUNK);
        let max_cols = dims.embd.max(dims.v_total).max(dims.ff);
        let max_out_rows = dims
            .embd
            .max(dims.q_dim)
            .max(dims.k_dim)
            .max(dims.v_dim)
            .max(dims.ff);

        let mut x_batch = alloc_zeroed(max_batch * dims.embd, 0.0f32)?;
        let mut x_norm_batch = alloc_zeroed(max_batch * dims.embd, 0.0f32)?;
        let mut q_batch = alloc_zeroed(max_batch * dims.q_dim, 0.0f32)?;
        let mut k_batch = alloc_zeroed(max_batch * dims.k_dim, 0.0f32)?;
        let mut v_batch = alloc_zeroed(max_batch * dims.v_dim, 0.0f32)?;
        let mut attn_batch = alloc_zeroed(max_batch * dims.v_total, 0.0f32)?;
        let mut proj_batch = alloc_zeroed(max_batch * dims.embd, 0.0f32)?;
        let mut ff_gate_batch = alloc_zeroed(max_batch * dims.ff, 0.0f32)?;
        let mut ff_up_batch = alloc_zeroed(max_batch * dims.ff, 0.0f32)?;
        let mut ff_act_batch = alloc_zeroed(max_batch * dims.ff, 0.0f32)?;
        let mut tmp_rm = alloc_zeroed(max_out_rows * max_batch, 0.0f32)?;
        let mut q8_0_batch = alloc_zeroed(max_batch * (max_cols / QK8_0) * Q8_0_BLOCK_BYTES, 0u8)?;
        let mut q8_k_batch = alloc_zeroed(max_batch * (max_cols / QK_K), Q8KBlock::ZERO)?;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let batch = (tokens.len() - offset).min(PREFILL_CHUNK);
            let chunk_tokens = &tokens[offset..offset + batch];
            let chunk_start_pos = start_pos + offset;
            let batch_kv_len = chunk_start_pos + batch;

            let xb = &mut x_batch[..batch * dims.embd];
            let xnb = &mut x_norm_batch[..batch * dims.embd];
            let qb = &mut q_batch[..batch * dims.q_dim];
            let kb = &mut k_batch[..batch * dims.k_dim];
            let vb = &mut v_batch[..batch * dims.v_dim];
            let attnb = &mut attn_batch[..batch * dims.v_total];
            let projb = &mut proj_batch[..batch * dims.embd];
            let ffg = &mut ff_gate_batch[..batch * dims.ff];
            let ffu = &mut ff_up_batch[..batch * dims.ff];
            let ffa = &mut ff_act_batch[..batch * dims.ff];

            // 1. Dequantize token embeddings for the chunk.
            for (t, &tok) in chunk_tokens.iter().enumerate() {
                let token_idx = tok as usize;
                let emb_start = token_idx * self.token_embd.row_bytes;
                let emb_row =
                    &self.token_embd.data[emb_start..emb_start + self.token_embd.row_bytes];
                dequantize_tensor_into(
                    self.token_embd.ggml_type,
                    emb_row,
                    &mut xb[t * dims.embd..(t + 1) * dims.embd],
                )?;
            }

            let batch_gqa_params = GqaParams {
                kv_len: batch_kv_len,
                head_count: dims.head_count,
                head_count_kv: dims.head_count_kv,
                head_dim_k: dims.head_dim_k,
                head_dim_v: dims.head_dim_v,
            };

            // 2. Transformer blocks over the full token chunk.
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                for t in 0..batch {
                    rmsnorm(
                        &xb[t * dims.embd..(t + 1) * dims.embd],
                        &layer.attn_norm,
                        eps,
                        &mut xnb[t * dims.embd..(t + 1) * dims.embd],
                    )?;
                }

                let qkv_in = prepare_batch_input(
                    xnb,
                    dims.embd,
                    batch,
                    &[layer.wq.ggml_type, layer.wk.ggml_type, layer.wv.ggml_type],
                    &mut q8_0_batch,
                    &mut q8_k_batch,
                )?;
                matmul_prepared(layer.wq, &qkv_in, batch, &mut tmp_rm, qb, &mut self.pool);
                matmul_prepared(layer.wk, &qkv_in, batch, &mut tmp_rm, kb, &mut self.pool);
                matmul_prepared(layer.wv, &qkv_in, batch, &mut tmp_rm, vb, &mut self.pool);

                // Apply biases, RoPE, and populate KV cache for all tokens in the chunk first.
                for t in 0..batch {
                    let qt = &mut qb[t * dims.q_dim..(t + 1) * dims.q_dim];
                    let kt = &mut kb[t * dims.k_dim..(t + 1) * dims.k_dim];
                    let vt = &mut vb[t * dims.v_dim..(t + 1) * dims.v_dim];
                    if let Some(bq) = layer.bq.as_deref() {
                        add_in_place(qt, bq)?;
                    }
                    if let Some(bk) = layer.bk.as_deref() {
                        add_in_place(kt, bk)?;
                    }
                    if let Some(bv) = layer.bv.as_deref() {
                        add_in_place(vt, bv)?;
                    }

                    let pos = chunk_start_pos + t;
                    self.rope_cache.prepare(pos);
                    rope_apply_cached(
                        qt,
                        dims.head_count,
                        dims.head_dim_k,
                        dims.rope_style,
                        &self.rope_cache,
                    )?;
                    rope_apply_cached(
                        kt,
                        dims.head_count_kv,
                        dims.head_dim_k,
                        dims.rope_style,
                        &self.rope_cache,
                    )?;

                    self.kv_cache.store(layer_idx, pos, kt, vt)?;
                }

                // Dispatch all `batch × head_count` causal GQA heads in parallel across the pool.
                let (k_cache, v_cache) = self.kv_cache.layer_slices(layer_idx, batch_kv_len)?;
                gqa_attention_batch_parallel(
                    batch_gqa_params,
                    chunk_start_pos,
                    qb,
                    k_cache,
                    v_cache,
                    attnb,
                    &mut self.pool,
                )?;

                let o_in = prepare_batch_input(
                    attnb,
                    dims.v_total,
                    batch,
                    &[layer.wo.ggml_type],
                    &mut q8_0_batch,
                    &mut q8_k_batch,
                )?;
                matmul_prepared(layer.wo, &o_in, batch, &mut tmp_rm, projb, &mut self.pool);
                add_in_place(xb, projb)?;

                for t in 0..batch {
                    rmsnorm(
                        &xb[t * dims.embd..(t + 1) * dims.embd],
                        &layer.ffn_norm,
                        eps,
                        &mut xnb[t * dims.embd..(t + 1) * dims.embd],
                    )?;
                }

                let ff_in = prepare_batch_input(
                    xnb,
                    dims.embd,
                    batch,
                    &[layer.w_gate.ggml_type, layer.w_up.ggml_type],
                    &mut q8_0_batch,
                    &mut q8_k_batch,
                )?;
                matmul_prepared(
                    layer.w_gate,
                    &ff_in,
                    batch,
                    &mut tmp_rm,
                    ffg,
                    &mut self.pool,
                );
                matmul_prepared(layer.w_up, &ff_in, batch, &mut tmp_rm, ffu, &mut self.pool);
                swiglu(ffg, ffu, ffa)?;

                let down_in = prepare_batch_input(
                    ffa,
                    dims.ff,
                    batch,
                    &[layer.w_down.ggml_type],
                    &mut q8_0_batch,
                    &mut q8_k_batch,
                )?;
                matmul_prepared(
                    layer.w_down,
                    &down_in,
                    batch,
                    &mut tmp_rm,
                    projb,
                    &mut self.pool,
                );
                add_in_place(xb, projb)?;
            }

            offset += batch;

            // 3. Final norm + LM-head logits only for the last prompt token.
            if offset == tokens.len() {
                let last_x = &xb[(batch - 1) * dims.embd..batch * dims.embd];
                let mut frame = self.arena.frame();
                let x_norm = frame.alloc(dims.embd)?;
                rmsnorm(last_x, &self.output_norm, eps, x_norm)?;
                let out_in = prepare_input(
                    x_norm,
                    &[self.output.ggml_type],
                    &mut self.act_q8_0,
                    &mut self.act_q8_k,
                )?;
                matvec_prepared(self.output, &out_in, &mut self.logits, &mut self.pool);
            }
        }

        Ok(&self.logits)
    }
}

/// Sampling parameters supporting greedy (`temperature == 0.0`), `top_k`, and `top_p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    /// Maximum candidate tokens kept before nucleus filtering (`0` = disabled).
    pub top_k: usize,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

/// Minimal deterministic `SplitMix64` PRNG for reproducible sampling without external deps.
#[derive(Debug, Clone, Copy)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform float in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Selects the next token ID from `logits` using greedy argmax or `top_k`/`top_p` sampling.
pub fn sample_token(logits: &[f32], cfg: SamplerConfig, rng: &mut Rng) -> Result<u32, InferError> {
    if logits.is_empty() {
        return Err(InferError::InvalidFormat(
            "logits slice must not be empty".into(),
        ));
    }
    if !cfg.temperature.is_finite() || cfg.temperature < 0.0 {
        return Err(InferError::InvalidFormat(format!(
            "sampler temperature ({}) must be finite and >= 0",
            cfg.temperature
        )));
    }
    if !cfg.top_p.is_finite() || cfg.top_p <= 0.0 || cfg.top_p > 1.0 {
        return Err(InferError::InvalidFormat(format!(
            "sampler top_p ({}) must be in (0.0, 1.0]",
            cfg.top_p
        )));
    }

    if cfg.temperature == 0.0 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_nan() {
                return Err(InferError::InvalidFormat("logits contain NaN".into()));
            }
            if val > best_val {
                best_val = val;
                best_id = u32::try_from(idx).map_err(|_| InferError::ArithmeticOverflow)?;
            }
        }
        return Ok(best_id);
    }

    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(logits.len())
        .map_err(|_| InferError::OutOfMemory)?;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            return Err(InferError::InvalidFormat("logits contain NaN".into()));
        }
        let id = u32::try_from(idx).map_err(|_| InferError::ArithmeticOverflow)?;
        candidates.push((id, val));
    }

    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_k > 0 && cfg.top_k < candidates.len() {
        candidates.truncate(cfg.top_k);
    }

    let inv_temp = 1.0 / cfg.temperature;
    let mut probs = Vec::new();
    probs
        .try_reserve_exact(candidates.len())
        .map_err(|_| InferError::OutOfMemory)?;
    for &(_, logit) in &candidates {
        let scaled = logit * inv_temp;
        if scaled.is_nan() {
            return Err(InferError::InvalidFormat(
                "temperature scaling produced NaN".into(),
            ));
        }
        probs.push(scaled);
    }
    softmax_in_place(&mut probs)?;

    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &p in &probs {
        cum += p;
        keep += 1;
        if cum >= cfg.top_p {
            break;
        }
    }

    let kept_probs = &probs[..keep];
    let total: f32 = kept_probs.iter().sum();
    let threshold = rng.next_f32() * total;
    let mut running = 0.0f32;
    for (idx, &p) in kept_probs.iter().enumerate() {
        running += p;
        if running > threshold {
            return Ok(candidates[idx].0);
        }
    }
    Ok(candidates[keep - 1].0)
}

fn alloc_zeroed<T: Clone>(len: usize, fill: T) -> Result<Vec<T>, InferError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| InferError::OutOfMemory)?;
    buf.resize(len, fill);
    Ok(buf)
}

fn build_dims(config: &ModelConfig) -> Result<ModelDims, InferError> {
    let embd =
        usize::try_from(config.embedding_length).map_err(|_| InferError::ArithmeticOverflow)?;
    let ff =
        usize::try_from(config.feed_forward_length).map_err(|_| InferError::ArithmeticOverflow)?;
    let vocab_size =
        usize::try_from(config.vocab_size).map_err(|_| InferError::ArithmeticOverflow)?;
    let head_count =
        usize::try_from(config.head_count).map_err(|_| InferError::ArithmeticOverflow)?;
    let head_count_kv =
        usize::try_from(config.head_count_kv).map_err(|_| InferError::ArithmeticOverflow)?;
    let head_dim_k =
        usize::try_from(config.head_dim_k).map_err(|_| InferError::ArithmeticOverflow)?;
    let head_dim_v =
        usize::try_from(config.head_dim_v).map_err(|_| InferError::ArithmeticOverflow)?;
    let rope_dim = usize::try_from(config.rope_dim).map_err(|_| InferError::ArithmeticOverflow)?;
    let q_dim = config.q_dim()?;
    let k_dim = config.k_dim()?;
    let v_dim = config.v_dim()?;
    let v_total = head_count
        .checked_mul(head_dim_v)
        .ok_or(InferError::ArithmeticOverflow)?;

    Ok(ModelDims {
        embd,
        ff,
        vocab_size,
        head_count,
        head_count_kv,
        head_dim_k,
        head_dim_v,
        rope_dim,
        q_dim,
        k_dim,
        v_dim,
        v_total,
        rope_style: RopeStyle::for_arch(config.arch),
    })
}

fn compute_arena_elems(dims: &ModelDims) -> Result<usize, InferError> {
    let lengths = [
        dims.embd,
        dims.embd,
        dims.q_dim,
        dims.k_dim,
        dims.v_dim,
        dims.v_total,
        dims.embd,
        dims.ff,
        dims.ff,
        dims.ff,
    ];
    let mut total = 0usize;
    for len in lengths {
        let padded = align_up(len, DEFAULT_F32_ALIGN)?;
        total = total
            .checked_add(padded)
            .ok_or(InferError::ArithmeticOverflow)?;
    }
    Ok(total)
}

fn align_up(len: usize, align: usize) -> Result<usize, InferError> {
    let rem = len % align;
    if rem == 0 {
        Ok(len)
    } else {
        len.checked_add(align - rem)
            .ok_or(InferError::ArithmeticOverflow)
    }
}

fn load_matrix<'a>(
    gguf: &GgufFile<'a>,
    tensor_map: &HashMap<&'a str, &TensorInfo<'a>>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<MatrixView<'a>, InferError> {
    let info = tensor_map
        .get(name)
        .copied()
        .ok_or_else(|| InferError::InvalidFormat(format!("missing tensor: '{name}'")))?;
    let expected_cols = u64::try_from(cols).map_err(|_| InferError::ArithmeticOverflow)?;
    let expected_rows = u64::try_from(rows).map_err(|_| InferError::ArithmeticOverflow)?;
    let dims = info.dims();
    let trailing_ones = dims.len() >= 2 && dims[2..].iter().all(|&d| d == 1);
    if !trailing_ones || dims[0] != expected_cols || dims[1] != expected_rows {
        return Err(InferError::InvalidFormat(format!(
            "tensor '{name}' shape {:?} != expected [{expected_cols}, {expected_rows}]",
            dims
        )));
    }
    let row_bytes = row_byte_len(name, info.ggml_type, cols)?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .ok_or(InferError::ArithmeticOverflow)?;
    let data = gguf.tensor_bytes(info)?.ok_or_else(|| {
        InferError::InvalidFormat(format!(
            "unsupported tensor type for '{name}': {:?}",
            info.ggml_type
        ))
    })?;
    if data.len() != expected_bytes {
        return Err(InferError::InvalidFormat(format!(
            "tensor '{name}' byte length ({}) != expected ({expected_bytes})",
            data.len()
        )));
    }

    Ok(MatrixView {
        ggml_type: info.ggml_type,
        data,
        rows,
        cols,
        row_bytes,
    })
}

fn load_vector<'a>(
    gguf: &GgufFile<'a>,
    tensor_map: &HashMap<&'a str, &TensorInfo<'a>>,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, InferError> {
    let info = tensor_map
        .get(name)
        .copied()
        .ok_or_else(|| InferError::InvalidFormat(format!("missing tensor: '{name}'")))?;
    decode_vector_tensor(gguf, info, expected_len)
}

fn load_optional_vector<'a>(
    gguf: &GgufFile<'a>,
    tensor_map: &HashMap<&'a str, &TensorInfo<'a>>,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, InferError> {
    match tensor_map.get(name).copied() {
        Some(info) => Ok(Some(decode_vector_tensor(gguf, info, expected_len)?)),
        None => Ok(None),
    }
}

fn decode_vector_tensor(
    gguf: &GgufFile<'_>,
    info: &TensorInfo<'_>,
    expected_len: usize,
) -> Result<Vec<f32>, InferError> {
    let expected_u64 = u64::try_from(expected_len).map_err(|_| InferError::ArithmeticOverflow)?;
    let dims = info.dims();
    if dims.is_empty() || dims[0] != expected_u64 || !dims[1..].iter().all(|&d| d == 1) {
        return Err(InferError::InvalidFormat(format!(
            "tensor '{}' shape {:?} != expected [{expected_u64}]",
            info.name, dims
        )));
    }
    let _ = row_byte_len(info.name, info.ggml_type, expected_len)?;
    let raw = gguf.tensor_bytes(info)?.ok_or_else(|| {
        InferError::InvalidFormat(format!(
            "unsupported tensor type for '{}': {:?}",
            info.name, info.ggml_type
        ))
    })?;

    let mut out = alloc_zeroed(expected_len, 0.0f32)?;
    dequantize_tensor_into(info.ggml_type, raw, &mut out)?;
    Ok(out)
}

fn row_byte_len(name: &str, ggml_type: GgmlType, cols: usize) -> Result<usize, InferError> {
    if !matches!(
        ggml_type,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
    ) {
        return Err(InferError::InvalidFormat(format!(
            "unsupported tensor type for '{name}': {ggml_type:?} (supported: F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q4K, Q5K, Q6K)"
        )));
    }
    let (block_elems_u64, block_bytes_u64) = ggml_type.block_geometry().ok_or_else(|| {
        InferError::InvalidFormat(format!("unknown block geometry for {ggml_type:?}"))
    })?;
    let block_elems =
        usize::try_from(block_elems_u64).map_err(|_| InferError::ArithmeticOverflow)?;
    let block_bytes =
        usize::try_from(block_bytes_u64).map_err(|_| InferError::ArithmeticOverflow)?;
    if block_elems > 1 && !cols.is_multiple_of(block_elems) {
        return Err(InferError::InvalidFormat(format!(
            "tensor '{name}' row width ({cols}) is not divisible by block size ({block_elems})"
        )));
    }
    (cols / block_elems)
        .checked_mul(block_bytes)
        .ok_or(InferError::ArithmeticOverflow)
}

fn dequantize_tensor_into(
    ggml_type: GgmlType,
    src: &[u8],
    dst: &mut [f32],
) -> Result<(), InferError> {
    match ggml_type {
        GgmlType::F32 => dequantize_f32(src, dst),
        GgmlType::F16 => dequantize_f16(src, dst),
        GgmlType::BF16 => dequantize_bf16(src, dst),
        GgmlType::Q8_0 => dequantize_q8_0(src, dst),
        GgmlType::Q4_0 => dequantize_q4_0(src, dst),
        GgmlType::Q5_0 => dequantize_q5_0(src, dst),
        GgmlType::Q4K => dequantize_q4_k(src, dst),
        GgmlType::Q5K => dequantize_q5_k(src, dst),
        GgmlType::Q6K => dequantize_q6_k(src, dst),
        other => Err(InferError::InvalidFormat(format!(
            "dequantization not yet implemented for {other:?}"
        ))),
    }
}

struct PreparedInput<'b> {
    f32_buf: &'b [f32],
    q8_0: Option<&'b [u8]>,
    q8_k: Option<&'b [Q8KBlock]>,
}

fn prepare_input<'b>(
    x: &'b [f32],
    types: &[GgmlType],
    q8_0_buf: &'b mut [u8],
    q8_k_buf: &'b mut [Q8KBlock],
) -> Result<PreparedInput<'b>, InferError> {
    let needs_q8_0 = types
        .iter()
        .any(|t| matches!(t, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0));
    let needs_q8_k = types
        .iter()
        .any(|t| matches!(t, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K));

    let q8_0 = if needs_q8_0 && x.len().is_multiple_of(QK8_0) {
        let byte_len = (x.len() / QK8_0) * Q8_0_BLOCK_BYTES;
        let dst = &mut q8_0_buf[..byte_len];
        quantize_q8_0(x, dst)?;
        Some(&*dst)
    } else {
        None
    };

    let q8_k = if needs_q8_k && x.len().is_multiple_of(QK_K) {
        let block_len = x.len() / QK_K;
        let dst = &mut q8_k_buf[..block_len];
        quantize_q8_k(x, dst)?;
        Some(&*dst)
    } else {
        None
    };

    Ok(PreparedInput {
        f32_buf: x,
        q8_0,
        q8_k,
    })
}

fn matvec_prepared(
    view: MatrixView<'_>,
    input: &PreparedInput<'_>,
    out: &mut [f32],
    pool: &mut ThreadPool,
) {
    if matches!(
        view.ggml_type,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
    ) && let Some(q8_k) = input.q8_k
    {
        pool.parallel_for_chunks(out, view.cols, |start_row, out_chunk| {
            matvec_q8_k_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                q8_k,
                out_chunk,
            );
        });
    } else if matches!(
        view.ggml_type,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0
    ) && let Some(q8_0) = input.q8_0
    {
        pool.parallel_for_chunks(out, view.cols, |start_row, out_chunk| {
            matvec_q8_0_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                q8_0,
                out_chunk,
            );
        });
    } else {
        pool.parallel_for_chunks(out, view.cols, |start_row, out_chunk| {
            matvec_f32_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                input.f32_buf,
                out_chunk,
            );
        });
    }
}

struct PreparedBatchInput<'b> {
    f32_buf: &'b [f32],
    q8_0: Option<(&'b [u8], usize)>,
    q8_k: Option<(&'b [Q8KBlock], usize)>,
}

fn prepare_batch_input<'b>(
    x_batch: &'b [f32],
    cols: usize,
    batch: usize,
    types: &[GgmlType],
    q8_0_buf: &'b mut [u8],
    q8_k_buf: &'b mut [Q8KBlock],
) -> Result<PreparedBatchInput<'b>, InferError> {
    let needs_q8_0 = types
        .iter()
        .any(|t| matches!(t, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0));
    let needs_q8_k = types
        .iter()
        .any(|t| matches!(t, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K));

    let q8_0 = if needs_q8_0 && cols.is_multiple_of(QK8_0) {
        let bytes_per_tok = (cols / QK8_0) * Q8_0_BLOCK_BYTES;
        let dst = &mut q8_0_buf[..batch * bytes_per_tok];
        for t in 0..batch {
            quantize_q8_0(
                &x_batch[t * cols..(t + 1) * cols],
                &mut dst[t * bytes_per_tok..(t + 1) * bytes_per_tok],
            )?;
        }
        Some((&*dst, bytes_per_tok))
    } else {
        None
    };

    let q8_k = if needs_q8_k && cols.is_multiple_of(QK_K) {
        let blocks_per_tok = cols / QK_K;
        let dst = &mut q8_k_buf[..batch * blocks_per_tok];
        for t in 0..batch {
            quantize_q8_k(
                &x_batch[t * cols..(t + 1) * cols],
                &mut dst[t * blocks_per_tok..(t + 1) * blocks_per_tok],
            )?;
        }
        Some((&*dst, blocks_per_tok))
    } else {
        None
    };

    Ok(PreparedBatchInput {
        f32_buf: x_batch,
        q8_0,
        q8_k,
    })
}

fn matmul_prepared(
    view: MatrixView<'_>,
    input: &PreparedBatchInput<'_>,
    batch: usize,
    scratch_rm: &mut [f32],
    out_tok_major: &mut [f32],
    pool: &mut ThreadPool,
) {
    let tmp_rm = &mut scratch_rm[..view.rows * batch];
    if matches!(
        view.ggml_type,
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K
    ) && let Some((q8_k, blocks_per_tok)) = input.q8_k
    {
        pool.parallel_for_strided(tmp_rm, batch, view.cols, |start_row, out_chunk| {
            matmul_q8_k_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                q8_k,
                blocks_per_tok,
                batch,
                out_chunk,
            );
        });
    } else if matches!(
        view.ggml_type,
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0
    ) && let Some((q8_0, bytes_per_tok)) = input.q8_0
    {
        pool.parallel_for_strided(tmp_rm, batch, view.cols, |start_row, out_chunk| {
            matmul_q8_0_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                q8_0,
                bytes_per_tok,
                batch,
                out_chunk,
            );
        });
    } else {
        pool.parallel_for_strided(tmp_rm, batch, view.cols, |start_row, out_chunk| {
            matmul_f32_rows(
                view.ggml_type,
                view.data,
                start_row,
                view.row_bytes,
                input.f32_buf,
                view.cols,
                batch,
                out_chunk,
            );
        });
    }

    // Transpose `[rows, batch]` -> `[batch, rows]` (small, cache-resident).
    for (r, row_vals) in tmp_rm.chunks_exact(batch).enumerate() {
        for (t, &val) in row_vals.iter().enumerate() {
            out_tok_major[t * view.rows + r] = val;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{RopeParams, gqa_attention_token, rope_apply_in_place};
    use crate::quant::{Q4_0_BLOCK_BYTES, quantize_q4_0};
    use infer_core::gguf::{DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3};

    struct TinyGgufBuilder {
        kvs: Vec<u8>,
        kv_count: u64,
        descs: Vec<u8>,
        tensor_count: u64,
        payload: Vec<u8>,
    }

    impl TinyGgufBuilder {
        fn new() -> Self {
            Self {
                kvs: Vec::new(),
                kv_count: 0,
                descs: Vec::new(),
                tensor_count: 0,
                payload: Vec::new(),
            }
        }

        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        fn kv_str(&mut self, key: &str, val: &str) {
            Self::push_str(&mut self.kvs, key);
            self.kvs.extend_from_slice(&8u32.to_le_bytes());
            Self::push_str(&mut self.kvs, val);
            self.kv_count += 1;
        }

        fn kv_u32(&mut self, key: &str, val: u32) {
            Self::push_str(&mut self.kvs, key);
            self.kvs.extend_from_slice(&4u32.to_le_bytes());
            self.kvs.extend_from_slice(&val.to_le_bytes());
            self.kv_count += 1;
        }

        fn kv_f32(&mut self, key: &str, val: f32) {
            Self::push_str(&mut self.kvs, key);
            self.kvs.extend_from_slice(&6u32.to_le_bytes());
            self.kvs.extend_from_slice(&val.to_le_bytes());
            self.kv_count += 1;
        }

        fn tensor(&mut self, name: &str, dims: &[u64], type_code: u32, raw: &[u8]) {
            let align = DEFAULT_ALIGNMENT as usize;
            let rem = self.payload.len() % align;
            if rem != 0 {
                self.payload.resize(self.payload.len() + (align - rem), 0);
            }
            let offset = self.payload.len() as u64;
            self.payload.extend_from_slice(raw);

            Self::push_str(&mut self.descs, name);
            self.descs
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                self.descs.extend_from_slice(&d.to_le_bytes());
            }
            self.descs.extend_from_slice(&type_code.to_le_bytes());
            self.descs.extend_from_slice(&offset.to_le_bytes());
            self.tensor_count += 1;
        }

        fn finish(self) -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
            buf.extend_from_slice(&self.tensor_count.to_le_bytes());
            buf.extend_from_slice(&self.kv_count.to_le_bytes());
            buf.extend_from_slice(&self.kvs);
            buf.extend_from_slice(&self.descs);

            let align = DEFAULT_ALIGNMENT as usize;
            let rem = buf.len() % align;
            if rem != 0 {
                buf.resize(buf.len() + (align - rem), 0);
            }
            buf.extend_from_slice(&self.payload);
            buf
        }
    }

    fn deterministic_weights(len: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        (0..len).map(|_| (rng.next_f32() - 0.5) * 0.5).collect()
    }

    fn encode_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_q4_0_and_dequant(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let blocks = vals.len() / 32;
        let mut q = vec![0u8; blocks * Q4_0_BLOCK_BYTES];
        quantize_q4_0(vals, &mut q).expect("quantize q4");
        let mut deq = vec![0.0f32; vals.len()];
        dequantize_q4_0(&q, &mut deq).expect("dequantize q4");
        (q, deq)
    }

    fn encode_q8_0_and_dequant(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let blocks = vals.len() / 32;
        let mut q = vec![0u8; blocks * Q8_0_BLOCK_BYTES];
        quantize_q8_0(vals, &mut q).expect("quantize q8");
        let mut deq = vec![0.0f32; vals.len()];
        dequantize_q8_0(&q, &mut deq).expect("dequantize q8");
        (q, deq)
    }

    fn ref_matvec(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
        w.chunks_exact(cols)
            .map(|row| row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum())
            .collect()
    }

    #[derive(Clone)]
    struct RefLayer {
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        bq: Option<Vec<f32>>,
        wk: Vec<f32>,
        bk: Option<Vec<f32>>,
        wv: Vec<f32>,
        bv: Option<Vec<f32>>,
        wo: Vec<f32>,
        ffn_norm: Vec<f32>,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_step(
        cfg: &ModelConfig,
        embd_table: &[f32],
        output_w: &[f32],
        output_norm: &[f32],
        layer: &RefLayer,
        token: usize,
        pos: usize,
        k_hist: &mut Vec<f32>,
        v_hist: &mut Vec<f32>,
    ) -> Vec<f32> {
        let embd = cfg.embedding_length as usize;
        let q_dim = cfg.q_dim().unwrap();
        let style = RopeStyle::for_arch(cfg.arch);

        let mut x = embd_table[token * embd..(token + 1) * embd].to_vec();
        let mut xn = vec![0.0; embd];
        rmsnorm(&x, &layer.attn_norm, cfg.rms_norm_eps, &mut xn).unwrap();

        let mut q = ref_matvec(&layer.wq, embd, &xn);
        let mut k = ref_matvec(&layer.wk, embd, &xn);
        let mut v = ref_matvec(&layer.wv, embd, &xn);
        if let Some(bq) = &layer.bq {
            add_in_place(&mut q, bq).unwrap();
        }
        if let Some(bk) = &layer.bk {
            add_in_place(&mut k, bk).unwrap();
        }
        if let Some(bv) = &layer.bv {
            add_in_place(&mut v, bv).unwrap();
        }

        rope_apply_in_place(
            &mut q,
            RopeParams {
                n_heads: cfg.head_count as usize,
                head_dim: cfg.head_dim_k as usize,
                rope_dim: cfg.rope_dim as usize,
                pos,
                freq_base: cfg.rope_freq_base,
                style,
            },
        )
        .unwrap();
        rope_apply_in_place(
            &mut k,
            RopeParams {
                n_heads: cfg.head_count_kv as usize,
                head_dim: cfg.head_dim_k as usize,
                rope_dim: cfg.rope_dim as usize,
                pos,
                freq_base: cfg.rope_freq_base,
                style,
            },
        )
        .unwrap();

        k_hist.extend_from_slice(&k);
        v_hist.extend_from_slice(&v);

        let mut attn = vec![0.0; cfg.head_count as usize * cfg.head_dim_v as usize];
        let mut scratch = vec![0.0; pos + 1];
        gqa_attention_token(
            GqaParams {
                kv_len: pos + 1,
                head_count: cfg.head_count as usize,
                head_count_kv: cfg.head_count_kv as usize,
                head_dim_k: cfg.head_dim_k as usize,
                head_dim_v: cfg.head_dim_v as usize,
            },
            &q,
            k_hist,
            v_hist,
            &mut scratch,
            &mut attn,
        )
        .unwrap();
        let o = ref_matvec(&layer.wo, q_dim.min(attn.len()), &attn);
        add_in_place(&mut x, &o).unwrap();

        rmsnorm(&x, &layer.ffn_norm, cfg.rms_norm_eps, &mut xn).unwrap();
        let gate = ref_matvec(&layer.w_gate, embd, &xn);
        let up = ref_matvec(&layer.w_up, embd, &xn);
        let mut act = vec![0.0; gate.len()];
        swiglu(&gate, &up, &mut act).unwrap();
        let down = ref_matvec(&layer.w_down, act.len(), &act);
        add_in_place(&mut x, &down).unwrap();

        rmsnorm(&x, output_norm, cfg.rms_norm_eps, &mut xn).unwrap();
        ref_matvec(output_w, embd, &xn)
    }

    #[test]
    fn llama_q4_0_tied_output_matches_reference_and_batched_prefill() {
        let embd = 32usize;
        let ff = 32usize;
        let vocab = 6usize;
        let q_dim = 32usize;
        let kv_dim = 16usize;

        let (emb_q, emb_d) = encode_q4_0_and_dequant(&deterministic_weights(vocab * embd, 1));
        let (wq_q, wq_d) = encode_q4_0_and_dequant(&deterministic_weights(q_dim * embd, 2));
        let (wk_q, wk_d) = encode_q4_0_and_dequant(&deterministic_weights(kv_dim * embd, 3));
        let (wv_q, wv_d) = encode_q4_0_and_dequant(&deterministic_weights(kv_dim * embd, 4));
        let (wo_q, wo_d) = encode_q4_0_and_dequant(&deterministic_weights(embd * q_dim, 5));
        let (wg_q, wg_d) = encode_q4_0_and_dequant(&deterministic_weights(ff * embd, 6));
        let (wu_q, wu_d) = encode_q4_0_and_dequant(&deterministic_weights(ff * embd, 7));
        let (wd_q, wd_d) = encode_q4_0_and_dequant(&deterministic_weights(embd * ff, 8));
        let attn_norm = vec![1.0f32; embd];
        let ffn_norm = vec![0.9f32; embd];
        let out_norm = vec![1.1f32; embd];

        let mut b = TinyGgufBuilder::new();
        b.kv_str("general.architecture", "llama");
        b.kv_u32("llama.context_length", 8);
        b.kv_u32("llama.embedding_length", embd as u32);
        b.kv_u32("llama.block_count", 1);
        b.kv_u32("llama.feed_forward_length", ff as u32);
        b.kv_u32("llama.attention.head_count", 2);
        b.kv_u32("llama.attention.head_count_kv", 1);
        b.kv_u32("llama.vocab_size", vocab as u32);
        b.kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5);

        b.tensor("token_embd.weight", &[embd as u64, vocab as u64], 2, &emb_q);
        b.tensor(
            "output_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&out_norm),
        );
        b.tensor(
            "blk.0.attn_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&attn_norm),
        );
        b.tensor(
            "blk.0.attn_q.weight",
            &[embd as u64, q_dim as u64],
            2,
            &wq_q,
        );
        b.tensor(
            "blk.0.attn_k.weight",
            &[embd as u64, kv_dim as u64],
            2,
            &wk_q,
        );
        b.tensor(
            "blk.0.attn_v.weight",
            &[embd as u64, kv_dim as u64],
            2,
            &wv_q,
        );
        b.tensor(
            "blk.0.attn_output.weight",
            &[q_dim as u64, embd as u64],
            2,
            &wo_q,
        );
        b.tensor(
            "blk.0.ffn_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&ffn_norm),
        );
        b.tensor("blk.0.ffn_gate.weight", &[embd as u64, ff as u64], 2, &wg_q);
        b.tensor("blk.0.ffn_up.weight", &[embd as u64, ff as u64], 2, &wu_q);
        b.tensor("blk.0.ffn_down.weight", &[ff as u64, embd as u64], 2, &wd_q);

        let bytes = b.finish();
        let gguf = GgufFile::parse(&bytes).expect("valid tiny llama gguf");
        let mut model = CpuModel::from_gguf(&gguf, 6).expect("load llama model");
        let cfg = model.config().clone();
        let ref_layer = RefLayer {
            attn_norm,
            wq: wq_d,
            bq: None,
            wk: wk_d,
            bk: None,
            wv: wv_d,
            bv: None,
            wo: wo_d,
            ffn_norm,
            w_gate: wg_d,
            w_up: wu_d,
            w_down: wd_d,
        };

        let mut k_hist = Vec::new();
        let mut v_hist = Vec::new();

        let ref0 = ref_step(
            &cfg,
            &emb_d,
            &emb_d,
            &out_norm,
            &ref_layer,
            1,
            0,
            &mut k_hist,
            &mut v_hist,
        );
        let got0 = model.forward_token(1, 0).expect("forward pos 0").to_vec();
        for (&r, &g) in ref0.iter().zip(got0.iter()) {
            assert!((r - g).abs() <= 8e-2, "pos 0 mismatch: ref={r} got={g}");
        }

        let _ = model.forward_token(3, 1).expect("forward pos 1");
        let _ = model.forward_token(2, 2).expect("forward pos 2");
        let _ = model.forward_token(0, 3).expect("forward pos 3");
        let seq4 = model.forward_token(4, 4).expect("forward pos 4").to_vec();
        let seq5 = model.forward_token(5, 5).expect("forward pos 5").to_vec();

        // Batched prefill of 5 tokens + 1 decode token must match sequential exactly.
        model.reset_cache();
        let batch4 = model
            .forward_tokens(&[1, 3, 2, 0, 4], 0)
            .expect("batched prefill")
            .to_vec();
        let batch5 = model
            .forward_token(5, 5)
            .expect("decode after batch")
            .to_vec();
        for (&s, &ba) in seq4.iter().zip(batch4.iter()) {
            assert!(
                (s - ba).abs() <= 1e-4,
                "prefill mismatch: seq={s} batch={ba}"
            );
        }
        for (&s, &ba) in seq5.iter().zip(batch5.iter()) {
            assert!(
                (s - ba).abs() <= 1e-4,
                "post-prefill decode mismatch: seq={s} batch={ba}"
            );
        }
    }

    #[test]
    fn qwen2_q8_0_with_biases_and_explicit_output_matches_reference() {
        let embd = 32usize;
        let ff = 32usize;
        let vocab = 5usize;
        let q_dim = 32usize;
        let kv_dim = 16usize;

        let (emb_q, emb_d) = encode_q8_0_and_dequant(&deterministic_weights(vocab * embd, 11));
        let (out_q, out_d) = encode_q8_0_and_dequant(&deterministic_weights(vocab * embd, 12));
        let (wq_q, wq_d) = encode_q8_0_and_dequant(&deterministic_weights(q_dim * embd, 13));
        let (wk_q, wk_d) = encode_q8_0_and_dequant(&deterministic_weights(kv_dim * embd, 14));
        let (wv_q, wv_d) = encode_q8_0_and_dequant(&deterministic_weights(kv_dim * embd, 15));
        let (wo_q, wo_d) = encode_q8_0_and_dequant(&deterministic_weights(embd * q_dim, 16));
        let (wg_q, wg_d) = encode_q8_0_and_dequant(&deterministic_weights(ff * embd, 17));
        let (wu_q, wu_d) = encode_q8_0_and_dequant(&deterministic_weights(ff * embd, 18));
        let (wd_q, wd_d) = encode_q8_0_and_dequant(&deterministic_weights(embd * ff, 19));

        let bq = deterministic_weights(q_dim, 21);
        let bk = deterministic_weights(kv_dim, 22);
        let bv = deterministic_weights(kv_dim, 23);
        let attn_norm = vec![1.0f32; embd];
        let ffn_norm = vec![1.0f32; embd];
        let out_norm = vec![1.0f32; embd];

        let mut b = TinyGgufBuilder::new();
        b.kv_str("general.architecture", "qwen2");
        b.kv_u32("qwen2.context_length", 8);
        b.kv_u32("qwen2.embedding_length", embd as u32);
        b.kv_u32("qwen2.block_count", 1);
        b.kv_u32("qwen2.feed_forward_length", ff as u32);
        b.kv_u32("qwen2.attention.head_count", 2);
        b.kv_u32("qwen2.attention.head_count_kv", 1);
        b.kv_u32("qwen2.vocab_size", vocab as u32);
        b.kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6);

        b.tensor("token_embd.weight", &[embd as u64, vocab as u64], 8, &emb_q);
        b.tensor("output.weight", &[embd as u64, vocab as u64], 8, &out_q);
        b.tensor(
            "output_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&out_norm),
        );
        b.tensor(
            "blk.0.attn_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&attn_norm),
        );
        b.tensor(
            "blk.0.attn_q.weight",
            &[embd as u64, q_dim as u64],
            8,
            &wq_q,
        );
        b.tensor(
            "blk.0.attn_q.bias",
            &[q_dim as u64],
            0,
            &encode_f32_bytes(&bq),
        );
        b.tensor(
            "blk.0.attn_k.weight",
            &[embd as u64, kv_dim as u64],
            8,
            &wk_q,
        );
        b.tensor(
            "blk.0.attn_k.bias",
            &[kv_dim as u64],
            0,
            &encode_f32_bytes(&bk),
        );
        b.tensor(
            "blk.0.attn_v.weight",
            &[embd as u64, kv_dim as u64],
            8,
            &wv_q,
        );
        b.tensor(
            "blk.0.attn_v.bias",
            &[kv_dim as u64],
            0,
            &encode_f32_bytes(&bv),
        );
        b.tensor(
            "blk.0.attn_output.weight",
            &[q_dim as u64, embd as u64],
            8,
            &wo_q,
        );
        b.tensor(
            "blk.0.ffn_norm.weight",
            &[embd as u64],
            0,
            &encode_f32_bytes(&ffn_norm),
        );
        b.tensor("blk.0.ffn_gate.weight", &[embd as u64, ff as u64], 8, &wg_q);
        b.tensor("blk.0.ffn_up.weight", &[embd as u64, ff as u64], 8, &wu_q);
        b.tensor("blk.0.ffn_down.weight", &[ff as u64, embd as u64], 8, &wd_q);

        let bytes = b.finish();
        let gguf = GgufFile::parse(&bytes).expect("valid tiny qwen2 gguf");
        let mut model = CpuModel::from_gguf(&gguf, 4).expect("load qwen2 model");
        let cfg = model.config().clone();
        let ref_layer = RefLayer {
            attn_norm,
            wq: wq_d,
            bq: Some(bq),
            wk: wk_d,
            bk: Some(bk),
            wv: wv_d,
            bv: Some(bv),
            wo: wo_d,
            ffn_norm,
            w_gate: wg_d,
            w_up: wu_d,
            w_down: wd_d,
        };

        let mut k_hist = Vec::new();
        let mut v_hist = Vec::new();
        let _ = ref_step(
            &cfg,
            &emb_d,
            &out_d,
            &out_norm,
            &ref_layer,
            0,
            0,
            &mut k_hist,
            &mut v_hist,
        );
        let ref1 = ref_step(
            &cfg,
            &emb_d,
            &out_d,
            &out_norm,
            &ref_layer,
            4,
            1,
            &mut k_hist,
            &mut v_hist,
        );

        let got1 = model
            .forward_tokens(&[0, 4], 0)
            .expect("qwen2 batch prefill");
        for (&r, &g) in ref1.iter().zip(got1.iter()) {
            assert!(
                (r - g).abs() <= 8e-2,
                "qwen2 pos 1 mismatch: ref={r} got={g}"
            );
        }
    }

    #[test]
    fn sampler_handles_greedy_top_k_top_p_and_rejects_bad_inputs() {
        let mut rng = Rng::new(42);
        let logits = [0.2f32, 3.5, 3.5, -1.0];
        assert_eq!(
            sample_token(&logits, SamplerConfig::default(), &mut rng).unwrap(),
            1
        );

        let tok1 = sample_token(
            &[0.1, 0.2, 5.0, 0.3],
            SamplerConfig {
                temperature: 2.0,
                top_p: 1.0,
                top_k: 1,
            },
            &mut rng,
        )
        .unwrap();
        assert_eq!(tok1, 2);

        let dominant = [0.0f32, 20.0, 0.0, 0.0];
        for _ in 0..20 {
            let id = sample_token(
                &dominant,
                SamplerConfig {
                    temperature: 1.0,
                    top_p: 0.9,
                    top_k: 0,
                },
                &mut rng,
            )
            .unwrap();
            assert_eq!(id, 1);
        }

        let spread = [1.0f32, 1.1, 1.2, 1.3];
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 3,
        };
        let mut r1 = Rng::new(1234);
        let mut r2 = Rng::new(1234);
        let seq1: Vec<u32> = (0..10)
            .map(|_| sample_token(&spread, cfg, &mut r1).unwrap())
            .collect();
        let seq2: Vec<u32> = (0..10)
            .map(|_| sample_token(&spread, cfg, &mut r2).unwrap())
            .collect();
        assert_eq!(seq1, seq2);

        assert!(sample_token(&[], SamplerConfig::default(), &mut rng).is_err());
        assert!(sample_token(&[f32::NAN, 1.0], SamplerConfig::default(), &mut rng).is_err());
        assert!(
            sample_token(
                &[1.0],
                SamplerConfig {
                    temperature: -0.1,
                    top_p: 1.0,
                    top_k: 0,
                },
                &mut rng,
            )
            .is_err()
        );
        assert!(
            sample_token(
                &[1.0],
                SamplerConfig {
                    temperature: 1.0,
                    top_p: 0.0,
                    top_k: 0,
                },
                &mut rng,
            )
            .is_err()
        );
    }
}
