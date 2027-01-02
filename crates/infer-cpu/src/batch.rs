//! Batched quantized matrix multiplication for prompt prefill.
//!
//! Reads each weight row once and dots it against all `batch` prompt token
//! activations (register-tiling 4 tokens at a time under `AVX2+FMA`), cutting
//! weight DRAM traffic by up to `batch×`.

use infer_core::gguf::GgmlType;

use crate::k_quants::{Q8KBlock, matvec_q8_k_rows};
use crate::quant::{matvec_f32_rows, matvec_q8_0_rows};

/// Computes `out[row * batch + t]` for `[start_row..start_row + num_rows)` with `Q8_K` batches.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)]
pub fn matmul_q8_k_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8_k: &[Q8KBlock],
    x_blocks_per_tok: usize,
    batch: usize,
    out_row_major: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if batch >= 4
            && matches!(ggml_type, GgmlType::Q4K | GgmlType::Q6K)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime checks above verified AVX2 + FMA support.
            unsafe {
                x86::matmul_q8_k_avx2(
                    ggml_type,
                    weights,
                    start_row,
                    row_bytes,
                    x_q8_k,
                    x_blocks_per_tok,
                    batch,
                    out_row_major,
                );
            }
            return;
        }
    }

    let num_rows = out_row_major.len() / batch;
    let start = start_row * row_bytes;
    let slice = &weights[start..start + num_rows * row_bytes];
    for (row, dst_row) in slice
        .chunks_exact(row_bytes)
        .zip(out_row_major.chunks_exact_mut(batch))
    {
        for (t, dst) in dst_row.iter_mut().enumerate() {
            let xt = &x_q8_k[t * x_blocks_per_tok..(t + 1) * x_blocks_per_tok];
            matvec_q8_k_rows(ggml_type, row, 0, row_bytes, xt, core::slice::from_mut(dst));
        }
    }
}

/// Computes `out[row * batch + t]` for `[start_row..start_row + num_rows)` with `Q8_0` batches.
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_code)]
pub fn matmul_q8_0_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8: &[u8],
    x_bytes_per_tok: usize,
    batch: usize,
    out_row_major: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if batch >= 4
            && matches!(ggml_type, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime checks above verified AVX2 + FMA support.
            unsafe {
                x86::matmul_q8_0_avx2(
                    ggml_type,
                    weights,
                    start_row,
                    row_bytes,
                    x_q8,
                    x_bytes_per_tok,
                    batch,
                    out_row_major,
                );
            }
            return;
        }
    }

    let num_rows = out_row_major.len() / batch;
    let start = start_row * row_bytes;
    let slice = &weights[start..start + num_rows * row_bytes];
    for (row, dst_row) in slice
        .chunks_exact(row_bytes)
        .zip(out_row_major.chunks_exact_mut(batch))
    {
        for (t, dst) in dst_row.iter_mut().enumerate() {
            let xt = &x_q8[t * x_bytes_per_tok..(t + 1) * x_bytes_per_tok];
            matvec_q8_0_rows(ggml_type, row, 0, row_bytes, xt, core::slice::from_mut(dst));
        }
    }
}

/// Computes `out[row * batch + t]` for `[start_row..start_row + num_rows)` with `f32` batches.
#[allow(clippy::too_many_arguments)]
pub fn matmul_f32_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x: &[f32],
    cols: usize,
    batch: usize,
    out_row_major: &mut [f32],
) {
    let num_rows = out_row_major.len() / batch;
    let start = start_row * row_bytes;
    let slice = &weights[start..start + num_rows * row_bytes];
    for (row, dst_row) in slice
        .chunks_exact(row_bytes)
        .zip(out_row_major.chunks_exact_mut(batch))
    {
        for (t, dst) in dst_row.iter_mut().enumerate() {
            let xt = &x[t * cols..(t + 1) * cols];
            matvec_f32_rows(ggml_type, row, 0, row_bytes, xt, core::slice::from_mut(dst));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use core::arch::x86_64::{
        __m128i, __m256, __m256i, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_cvtss_f32,
        _mm_loadu_si128, _mm_movehdup_ps, _mm_movehl_ps, _mm_set1_epi8, _mm_set1_epi16,
        _mm_srli_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_castps256_ps128,
        _mm256_cmpeq_epi8, _mm256_cvtepi32_ps, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_or_si256,
        _mm256_set_m128i, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_setr_epi8, _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_epi8,
        _mm256_sign_epi8, _mm256_slli_epi16, _mm256_srli_epi16, _mm256_sub_epi8,
    };

    use infer_core::gguf::GgmlType;

    use crate::k_quants::{Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8KBlock, matvec_q8_k_rows};
    use crate::quant::{
        Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, f16_to_f32, matvec_q8_0_rows,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_f32(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let hi1 = _mm_movehl_ps(shuf, sum2);
        _mm_cvtss_f32(_mm_add_ss(sum2, hi1))
    }

    #[inline]
    fn decode_scales_mins_k4(s: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
        let sc = [
            s[0] & 0x3F,
            s[1] & 0x3F,
            s[2] & 0x3F,
            s[3] & 0x3F,
            (s[8] & 0x0F) | ((s[0] >> 6) << 4),
            (s[9] & 0x0F) | ((s[1] >> 6) << 4),
            (s[10] & 0x0F) | ((s[2] >> 6) << 4),
            (s[11] & 0x0F) | ((s[3] >> 6) << 4),
        ];
        let mn = [
            s[4] & 0x3F,
            s[5] & 0x3F,
            s[6] & 0x3F,
            s[7] & 0x3F,
            (s[8] >> 4) | ((s[4] >> 6) << 4),
            (s[9] >> 4) | ((s[5] >> 6) << 4),
            (s[10] >> 4) | ((s[6] >> 6) << 4),
            (s[11] >> 4) | ((s[7] >> 6) << 4),
        ];
        (sc, mn)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot4_q4_k_q8_k_avx2(q4k_bytes: &[u8], y_batch: [&[Q8KBlock]; 4]) -> [f32; 4] {
        let (q_blocks, _) = q4k_bytes.as_chunks::<Q4_K_BLOCK_BYTES>();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mut acc_f = [_mm256_setzero_ps(); 4];
        let mut sumf_min = [0.0f32; 4];

        for (blk_idx, block) in q_blocks.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales: &[u8; 12] = block[4..16].try_into().expect("12-byte scales");
            let (sc, mn) = decode_scales_mins_k4(scales);
            let (q_chunks, _) = block[16..144].as_chunks::<32>();

            let y0 = &y_batch[0][blk_idx];
            let y1 = &y_batch[1][blk_idx];
            let y2 = &y_batch[2][blk_idx];
            let y3 = &y_batch[3][blk_idx];
            let ys = [y0, y1, y2, y3];

            let mut sum_sc_v = [_mm256_setzero_si256(); 4];
            let mut sum_m = [0i32; 4];

            for (chunk_idx, q_chunk) in q_chunks.iter().enumerate() {
                let is = chunk_idx * 2;
                // SAFETY: `q_chunk` is exactly 32 bytes.
                let q_raw = unsafe { _mm256_loadu_si256(q_chunk.as_ptr().cast::<__m256i>()) };
                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);
                let sc0 = _mm256_set1_epi16(i16::from(sc[is]));
                let sc1 = _mm256_set1_epi16(i16::from(sc[is + 1]));
                let y_off = chunk_idx * 64;
                let bs_idx = chunk_idx * 4;

                for k in 0..4 {
                    let y = ys[k];
                    // SAFETY: `y.qs` is 256 bytes and `y_off + 64 <= 256`.
                    let (y_lo, y_hi) = unsafe {
                        (
                            _mm256_loadu_si256(y.qs[y_off..y_off + 32].as_ptr().cast::<__m256i>()),
                            _mm256_loadu_si256(
                                y.qs[y_off + 32..y_off + 64].as_ptr().cast::<__m256i>(),
                            ),
                        )
                    };
                    let d0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, y_lo), sc0);
                    let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, y_hi), sc1);
                    sum_sc_v[k] = _mm256_add_epi32(sum_sc_v[k], _mm256_add_epi32(d0, d1));

                    sum_m[k] += i32::from(mn[is])
                        * (i32::from(y.bsums[bs_idx]) + i32::from(y.bsums[bs_idx + 1]))
                        + i32::from(mn[is + 1])
                            * (i32::from(y.bsums[bs_idx + 2]) + i32::from(y.bsums[bs_idx + 3]));
                }
            }

            for k in 0..4 {
                let yd = ys[k].d;
                acc_f[k] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(sum_sc_v[k]),
                    _mm256_set1_ps(d * yd),
                    acc_f[k],
                );
                sumf_min[k] += (dmin * yd) * (sum_m[k] as f32);
            }
        }

        [
            hsum_f32(acc_f[0]) - sumf_min[0],
            hsum_f32(acc_f[1]) - sumf_min[1],
            hsum_f32(acc_f[2]) - sumf_min[2],
            hsum_f32(acc_f[3]) - sumf_min[3],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot4_q6_k_q8_k_avx2(q6k_bytes: &[u8], y_batch: [&[Q8KBlock]; 4]) -> [f32; 4] {
        let (q_blocks, _) = q6k_bytes.as_chunks::<Q6_K_BLOCK_BYTES>();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mask_30 = _mm256_set1_epi8(0x30);
        let mut acc_f = [_mm256_setzero_ps(); 4];
        let mut sumf_bias = [0.0f32; 4];

        for (blk_idx, block) in q_blocks.iter().enumerate() {
            let (ql_halves, _) = block[0..128].as_chunks::<64>();
            let (qh_halves, _) = block[128..192].as_chunks::<32>();
            let (sc_halves, _) = block[192..208].as_chunks::<8>();
            let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

            let ys = [
                &y_batch[0][blk_idx],
                &y_batch[1][blk_idx],
                &y_batch[2][blk_idx],
                &y_batch[3][blk_idx],
            ];

            let mut sumi_v = [_mm256_setzero_si256(); 4];
            let mut bsum_sc = [0i32; 4];

            for (half, ((ql, qh), sc)) in ql_halves
                .iter()
                .zip(qh_halves.iter())
                .zip(sc_halves.iter())
                .enumerate()
            {
                // SAFETY: `ql` is 64B and `qh` is 32B.
                let (ql0, ql1, qh_v) = unsafe {
                    (
                        _mm256_loadu_si256(ql[0..32].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(ql[32..64].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(qh.as_ptr().cast::<__m256i>()),
                    )
                };

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh_v, 4), mask_30),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh_v, 2), mask_30),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_and_si256(qh_v, mask_30),
                );
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh_v, 2), mask_30),
                );

                let s = |idx: usize| i16::from(i8::from_le_bytes([sc[idx]]));
                let sc01 = _mm256_set_m128i(_mm_set1_epi16(s(1)), _mm_set1_epi16(s(0)));
                let sc23 = _mm256_set_m128i(_mm_set1_epi16(s(3)), _mm_set1_epi16(s(2)));
                let sc45 = _mm256_set_m128i(_mm_set1_epi16(s(5)), _mm_set1_epi16(s(4)));
                let sc67 = _mm256_set_m128i(_mm_set1_epi16(s(7)), _mm_set1_epi16(s(6)));
                let yh_off = half * 128;
                let bs_base = half * 8;

                for k in 0..4 {
                    let y = ys[k];
                    let yh = &y.qs[yh_off..yh_off + 128];
                    // SAFETY: `yh` is 128 bytes (4 × 32B).
                    let (y0, y1, y2, y3) = unsafe {
                        (
                            _mm256_loadu_si256(yh[0..32].as_ptr().cast::<__m256i>()),
                            _mm256_loadu_si256(yh[32..64].as_ptr().cast::<__m256i>()),
                            _mm256_loadu_si256(yh[64..96].as_ptr().cast::<__m256i>()),
                            _mm256_loadu_si256(yh[96..128].as_ptr().cast::<__m256i>()),
                        )
                    };
                    let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y0), sc01);
                    let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y1), sc23);
                    let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y2), sc45);
                    let d4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y3), sc67);
                    sumi_v[k] = _mm256_add_epi32(
                        sumi_v[k],
                        _mm256_add_epi32(_mm256_add_epi32(d1, d2), _mm256_add_epi32(d3, d4)),
                    );

                    for j in 0..8 {
                        bsum_sc[k] += i32::from(s(j)) * i32::from(y.bsums[bs_base + j]);
                    }
                }
            }

            for k in 0..4 {
                let scale = d * ys[k].d;
                acc_f[k] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(sumi_v[k]),
                    _mm256_set1_ps(scale),
                    acc_f[k],
                );
                sumf_bias[k] += scale * ((32 * bsum_sc[k]) as f32);
            }
        }

        [
            hsum_f32(acc_f[0]) - sumf_bias[0],
            hsum_f32(acc_f[1]) - sumf_bias[1],
            hsum_f32(acc_f[2]) - sumf_bias[2],
            hsum_f32(acc_f[3]) - sumf_bias[3],
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot4_q8_0_q8_0_avx2(a_q8: &[u8], y_batch: [&[u8]; 4]) -> [f32; 4] {
        let (a_blocks, _) = a_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
        let b_blocks = [
            y_batch[0].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[1].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[2].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[3].as_chunks::<Q8_0_BLOCK_BYTES>().0,
        ];
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];

        for (i, ab) in a_blocks.iter().enumerate() {
            let da = f16_to_f32(u16::from_le_bytes([ab[0], ab[1]]));
            // SAFETY: `ab[2..34]` is 32 bytes.
            let vx = unsafe { _mm256_loadu_si256(ab[2..34].as_ptr().cast::<__m256i>()) };
            let ax = _mm256_sign_epi8(vx, vx);

            for k in 0..4 {
                let bb = &b_blocks[k][i];
                let db = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
                // SAFETY: `bb[2..34]` is 32 bytes.
                let vy = unsafe { _mm256_loadu_si256(bb[2..34].as_ptr().cast::<__m256i>()) };
                let sy = _mm256_sign_epi8(vy, vx);
                let q = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(da * db), acc[k]);
            }
        }

        [
            hsum_f32(acc[0]),
            hsum_f32(acc[1]),
            hsum_f32(acc[2]),
            hsum_f32(acc[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot4_q4_0_q8_0_avx2(q4_bytes: &[u8], y_batch: [&[u8]; 4]) -> [f32; 4] {
        let (q4_blocks, _) = q4_bytes.as_chunks::<Q4_0_BLOCK_BYTES>();
        let b_blocks = [
            y_batch[0].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[1].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[2].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[3].as_chunks::<Q8_0_BLOCK_BYTES>().0,
        ];
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); 4];

        for (i, q4) in q4_blocks.iter().enumerate() {
            let d4 = f16_to_f32(u16::from_le_bytes([q4[0], q4[1]]));
            // SAFETY: `q4[2..18]` is 16 bytes.
            let raw = unsafe { _mm_loadu_si128(q4[2..18].as_ptr().cast::<__m128i>()) };
            let q_lo = _mm_and_si128(raw, mask_0f);
            let q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let vx = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), eight);
            let ax = _mm256_sign_epi8(vx, vx);

            for k in 0..4 {
                let bb = &b_blocks[k][i];
                let d8 = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
                // SAFETY: `bb[2..34]` is 32 bytes.
                let vy = unsafe { _mm256_loadu_si256(bb[2..34].as_ptr().cast::<__m256i>()) };
                let sy = _mm256_sign_epi8(vy, vx);
                let q = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(d4 * d8), acc[k]);
            }
        }

        [
            hsum_f32(acc[0]),
            hsum_f32(acc[1]),
            hsum_f32(acc[2]),
            hsum_f32(acc[3]),
        ]
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot4_q5_0_q8_0_avx2(q5_bytes: &[u8], y_batch: [&[u8]; 4]) -> [f32; 4] {
        let (q5_blocks, _) = q5_bytes.as_chunks::<Q5_0_BLOCK_BYTES>();
        let b_blocks = [
            y_batch[0].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[1].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[2].as_chunks::<Q8_0_BLOCK_BYTES>().0,
            y_batch[3].as_chunks::<Q8_0_BLOCK_BYTES>().0,
        ];
        let mask_0f = _mm_set1_epi8(0x0F);
        let sixteen = _mm256_set1_epi8(16);
        let ones = _mm256_set1_epi16(1);
        let shuf_mask = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let mut acc = [_mm256_setzero_ps(); 4];

        for (i, q5) in q5_blocks.iter().enumerate() {
            let d5 = f16_to_f32(u16::from_le_bytes([q5[0], q5[1]]));
            let qh_u32 = u32::from_le_bytes([q5[2], q5[3], q5[4], q5[5]]);
            // SAFETY: `q5[6..22]` is 16 bytes.
            let raw = unsafe { _mm_loadu_si128(q5[6..22].as_ptr().cast::<__m128i>()) };
            let q_lo = _mm_and_si128(raw, mask_0f);
            let q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let q_nibbles = _mm256_set_m128i(q_hi, q_lo);

            let qh_bcast = _mm256_set1_epi32(qh_u32.cast_signed());
            let qh_bytes = _mm256_shuffle_epi8(qh_bcast, shuf_mask);
            let qh_eq = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask);
            let qh_bit4 = _mm256_and_si256(qh_eq, sixteen);

            let vx = _mm256_sub_epi8(_mm256_or_si256(q_nibbles, qh_bit4), sixteen);
            let ax = _mm256_sign_epi8(vx, vx);

            for k in 0..4 {
                let bb = &b_blocks[k][i];
                let d8 = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
                // SAFETY: `bb[2..34]` is 32 bytes.
                let vy = unsafe { _mm256_loadu_si256(bb[2..34].as_ptr().cast::<__m256i>()) };
                let sy = _mm256_sign_epi8(vy, vx);
                let q = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones);
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(d5 * d8), acc[k]);
            }
        }

        [
            hsum_f32(acc[0]),
            hsum_f32(acc[1]),
            hsum_f32(acc[2]),
            hsum_f32(acc[3]),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn matmul_q8_k_avx2(
        ggml_type: GgmlType,
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x_q8_k: &[Q8KBlock],
        x_blocks_per_tok: usize,
        batch: usize,
        out_row_major: &mut [f32],
    ) {
        let num_rows = out_row_major.len() / batch;
        let start = start_row * row_bytes;
        let slice = &weights[start..start + num_rows * row_bytes];
        let tok_slice = |t: usize| &x_q8_k[t * x_blocks_per_tok..(t + 1) * x_blocks_per_tok];

        for (row, dst_row) in slice
            .chunks_exact(row_bytes)
            .zip(out_row_major.chunks_exact_mut(batch))
        {
            let mut t = 0usize;
            while t + 4 <= batch {
                let yb = [
                    tok_slice(t),
                    tok_slice(t + 1),
                    tok_slice(t + 2),
                    tok_slice(t + 3),
                ];
                let vals = match ggml_type {
                    GgmlType::Q4K => vec_dot4_q4_k_q8_k_avx2(row, yb),
                    GgmlType::Q6K => vec_dot4_q6_k_q8_k_avx2(row, yb),
                    other => unreachable!("unsupported matmul_q8_k_avx2 type: {other:?}"),
                };
                dst_row[t..t + 4].copy_from_slice(&vals);
                t += 4;
            }
            while t < batch {
                matvec_q8_k_rows(
                    ggml_type,
                    row,
                    0,
                    row_bytes,
                    tok_slice(t),
                    &mut dst_row[t..t + 1],
                );
                t += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn matmul_q8_0_avx2(
        ggml_type: GgmlType,
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x_q8: &[u8],
        x_bytes_per_tok: usize,
        batch: usize,
        out_row_major: &mut [f32],
    ) {
        let num_rows = out_row_major.len() / batch;
        let start = start_row * row_bytes;
        let slice = &weights[start..start + num_rows * row_bytes];
        let tok_slice = |t: usize| &x_q8[t * x_bytes_per_tok..(t + 1) * x_bytes_per_tok];

        for (row, dst_row) in slice
            .chunks_exact(row_bytes)
            .zip(out_row_major.chunks_exact_mut(batch))
        {
            let mut t = 0usize;
            while t + 4 <= batch {
                let yb = [
                    tok_slice(t),
                    tok_slice(t + 1),
                    tok_slice(t + 2),
                    tok_slice(t + 3),
                ];
                let vals = match ggml_type {
                    GgmlType::Q8_0 => vec_dot4_q8_0_q8_0_avx2(row, yb),
                    GgmlType::Q4_0 => vec_dot4_q4_0_q8_0_avx2(row, yb),
                    GgmlType::Q5_0 => vec_dot4_q5_0_q8_0_avx2(row, yb),
                    other => unreachable!("unsupported matmul_q8_0_avx2 type: {other:?}"),
                };
                dst_row[t..t + 4].copy_from_slice(&vals);
                t += 4;
            }
            while t < batch {
                matvec_q8_0_rows(
                    ggml_type,
                    row,
                    0,
                    row_bytes,
                    tok_slice(t),
                    &mut dst_row[t..t + 1],
                );
                t += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::k_quants::{Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K, quantize_q8_k};
    use crate::quant::{
        Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK8_0, f32_to_f16, quantize_q4_0,
        quantize_q5_0, quantize_q8_0,
    };

    #[test]
    fn batch_k_quants_and_q8_0_match_single_token_matvec() {
        let batch = 5usize;
        let rows = 3usize;
        let cols_k = QK_K;

        let mut x_k = vec![0.0f32; batch * cols_k];
        for (i, v) in x_k.iter_mut().enumerate() {
            *v = (((i * 19) % 251) as f32 - 125.0) * 0.012;
        }
        let mut qx_k = vec![Q8KBlock::ZERO; batch];
        for t in 0..batch {
            quantize_q8_k(&x_k[t * cols_k..(t + 1) * cols_k], &mut qx_k[t..t + 1]).unwrap();
        }

        let mut w_q4k = vec![0u8; rows * Q4_K_BLOCK_BYTES];
        for (i, b) in w_q4k.iter_mut().enumerate() {
            *b = ((i * 41 + 9) & 0xFF) as u8;
        }
        for blk in w_q4k.as_chunks_mut::<Q4_K_BLOCK_BYTES>().0 {
            blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        }
        let mut out_rm = vec![0.0f32; rows * batch];
        matmul_q8_k_rows(
            GgmlType::Q4K,
            &w_q4k,
            0,
            Q4_K_BLOCK_BYTES,
            &qx_k,
            1,
            batch,
            &mut out_rm,
        );
        for t in 0..batch {
            let mut single = vec![0.0f32; rows];
            matvec_q8_k_rows(
                GgmlType::Q4K,
                &w_q4k,
                0,
                Q4_K_BLOCK_BYTES,
                &qx_k[t..t + 1],
                &mut single,
            );
            for r in 0..rows {
                assert!((out_rm[r * batch + t] - single[r]).abs() <= 1e-4);
            }
        }

        let mut w_q6k = vec![0u8; rows * Q6_K_BLOCK_BYTES];
        for (i, b) in w_q6k.iter_mut().enumerate() {
            *b = ((i * 31 + 5) & 0xFF) as u8;
        }
        for blk in w_q6k.as_chunks_mut::<Q6_K_BLOCK_BYTES>().0 {
            blk[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        }
        matmul_q8_k_rows(
            GgmlType::Q6K,
            &w_q6k,
            0,
            Q6_K_BLOCK_BYTES,
            &qx_k,
            1,
            batch,
            &mut out_rm,
        );
        for t in 0..batch {
            let mut single = vec![0.0f32; rows];
            matvec_q8_k_rows(
                GgmlType::Q6K,
                &w_q6k,
                0,
                Q6_K_BLOCK_BYTES,
                &qx_k[t..t + 1],
                &mut single,
            );
            for r in 0..rows {
                assert!((out_rm[r * batch + t] - single[r]).abs() <= 1e-4);
            }
        }

        // Q8_0 / Q4_0 / Q5_0 batch parity
        let cols_0 = 2 * QK8_0;
        let x_bytes = (cols_0 / QK8_0) * Q8_0_BLOCK_BYTES;
        let mut qx_0 = vec![0u8; batch * x_bytes];
        for t in 0..batch {
            let xt: Vec<f32> = (0..cols_0)
                .map(|i| (((i + t * 13) % 47) as f32 - 23.0) * 0.05)
                .collect();
            quantize_q8_0(&xt, &mut qx_0[t * x_bytes..(t + 1) * x_bytes]).unwrap();
        }
        let wf: Vec<f32> = (0..rows * cols_0)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.07)
            .collect();

        for (ty, blk_bytes) in [
            (GgmlType::Q8_0, Q8_0_BLOCK_BYTES),
            (GgmlType::Q4_0, Q4_0_BLOCK_BYTES),
            (GgmlType::Q5_0, Q5_0_BLOCK_BYTES),
        ] {
            let row_b = (cols_0 / QK8_0) * blk_bytes;
            let mut wq = vec![0u8; rows * row_b];
            match ty {
                GgmlType::Q8_0 => quantize_q8_0(&wf, &mut wq).unwrap(),
                GgmlType::Q4_0 => quantize_q4_0(&wf, &mut wq).unwrap(),
                GgmlType::Q5_0 => quantize_q5_0(&wf, &mut wq).unwrap(),
                _ => unreachable!(),
            }
            matmul_q8_0_rows(ty, &wq, 0, row_b, &qx_0, x_bytes, batch, &mut out_rm);
            for t in 0..batch {
                let mut single = vec![0.0f32; rows];
                matvec_q8_0_rows(
                    ty,
                    &wq,
                    0,
                    row_b,
                    &qx_0[t * x_bytes..(t + 1) * x_bytes],
                    &mut single,
                );
                for r in 0..rows {
                    assert!(
                        (out_rm[r * batch + t] - single[r]).abs() <= 1e-4,
                        "{ty:?} r={r} t={t}"
                    );
                }
            }
        }
    }
}
