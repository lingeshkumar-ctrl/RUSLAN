//! Runtime-dispatched SIMD kernels (`AVX2 + FMA + F16C` on x86_64) with clean scalar fallback.

use infer_core::gguf::GgmlType;

use crate::k_quants::Q8KBlock;

/// Returns the name of the active CPU SIMD backend detected at runtime.
pub fn active_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                return "avx2+fma+f16c";
            }
            return "avx2+fma";
        }
    }
    "scalar"
}

/// Computes `sum_i (a[i] * b[i])` using `AVX2+FMA` when available.
#[allow(unsafe_code)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f32 length mismatch: {} != {}",
        a.len(),
        b.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            return unsafe { x86::dot_f32_avx2(a, b) };
        }
    }
    crate::quant::vec_dot_f32_raw(a, b)
}

/// Computes `dst[i] += alpha * src[i]` using `AVX2+FMA` when available.
#[allow(unsafe_code)]
pub fn axpy_f32(dst: &mut [f32], alpha: f32, src: &[f32]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "axpy_f32 length mismatch: {} != {}",
        dst.len(),
        src.len()
    );
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            unsafe {
                x86::axpy_f32_avx2(dst, alpha, src);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

/// Scales `dst[i] *= alpha` in place using `AVX2` when available.
#[allow(unsafe_code)]
pub fn scale_f32(dst: &mut [f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: Runtime check above verified AVX2 support.
            unsafe {
                x86::scale_f32_avx2(dst, alpha);
            }
            return;
        }
    }
    for d in dst {
        *d *= alpha;
    }
}

/// Computes `out_scores[i] = dot(q, &keys[i * stride .. i * stride + q.len()]) * scale`
/// in a single SIMD dispatch.
#[allow(unsafe_code)]
pub fn dot_strided_f32(q: &[f32], keys: &[f32], stride: usize, scale: f32, out_scores: &mut [f32]) {
    if out_scores.is_empty() {
        return;
    }
    let dim = q.len();
    assert!(
        stride >= dim,
        "dot_strided_f32 stride ({stride}) < dim ({dim})"
    );
    let needed = (out_scores.len() - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(dim))
        .expect("dot_strided_f32 bounds overflow");
    assert!(
        keys.len() >= needed,
        "dot_strided_f32 keys length ({}) < required ({needed})",
        keys.len()
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            unsafe {
                x86::dot_strided_f32_avx2(q, keys, stride, scale, out_scores);
            }
            return;
        }
    }
    for (i, score) in out_scores.iter_mut().enumerate() {
        let base = i * stride;
        *score = crate::quant::vec_dot_f32_raw(q, &keys[base..base + dim]) * scale;
    }
}

/// Accumulates `dst[d] += sum_i (weights[i] * values[i * stride + d])` in a single
/// SIMD dispatch, keeping 64-element output chunks resident in YMM registers.
#[allow(unsafe_code)]
pub fn axpy_strided_f32(dst: &mut [f32], weights: &[f32], values: &[f32], stride: usize) {
    if weights.is_empty() || dst.is_empty() {
        return;
    }
    let dim = dst.len();
    assert!(
        stride >= dim,
        "axpy_strided_f32 stride ({stride}) < dim ({dim})"
    );
    let needed = (weights.len() - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(dim))
        .expect("axpy_strided_f32 bounds overflow");
    assert!(
        values.len() >= needed,
        "axpy_strided_f32 values length ({}) < required ({needed})",
        values.len()
    );

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            unsafe {
                x86::axpy_strided_f32_avx2(dst, weights, values, stride);
            }
            return;
        }
    }
    for (i, &w) in weights.iter().enumerate() {
        let base = i * stride;
        for (d, &v) in dst.iter_mut().zip(&values[base..base + dim]) {
            *d += w * v;
        }
    }
}

/// Attempts SIMD `Q4_K`/`Q5_K`/`Q6_K` × `Q8_K` matvec for `[start_row..start_row + out.len())`.
#[allow(unsafe_code)]
pub fn try_matvec_q8_k_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8_k: &[Q8KBlock],
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            unsafe {
                x86::matvec_q8_k_avx2(ggml_type, weights, start_row, row_bytes, x_q8_k, out);
            }
            return true;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (ggml_type, weights, start_row, row_bytes, x_q8_k, out);
    false
}

/// Attempts SIMD `Q8_0`/`Q4_0`/`Q5_0` × `Q8_0` matvec for `[start_row..start_row + out.len())`.
#[allow(unsafe_code)]
pub fn try_matvec_q8_0_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8: &[u8],
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Runtime check above verified AVX2 + FMA support.
            unsafe {
                x86::matvec_q8_0_avx2(ggml_type, weights, start_row, row_bytes, x_q8, out);
            }
            return true;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (ggml_type, weights, start_row, row_bytes, x_q8, out);
    false
}

/// Attempts SIMD `F32`/`BF16`/`F16` × `F32` matvec for `[start_row..start_row + out.len())`.
#[allow(unsafe_code)]
pub fn try_matvec_f32_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            match ggml_type {
                GgmlType::F32 | GgmlType::BF16 => {
                    // SAFETY: Runtime check above verified AVX2 + FMA support.
                    unsafe {
                        x86::matvec_f32_bf16_avx2(ggml_type, weights, start_row, row_bytes, x, out);
                    }
                    return true;
                }
                GgmlType::F16 if std::arch::is_x86_feature_detected!("f16c") => {
                    // SAFETY: Runtime checks above verified AVX2 + FMA + F16C support.
                    unsafe {
                        x86::matvec_f16_avx2_f16c(weights, start_row, row_bytes, x, out);
                    }
                    return true;
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (ggml_type, weights, start_row, row_bytes, x, out);
    false
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use core::arch::x86_64::{
        __m128i, __m256, __m256i, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_cvtss_f32,
        _mm_loadu_si128, _mm_movehdup_ps, _mm_movehl_ps, _mm_set1_epi8, _mm_set1_epi16,
        _mm_srli_epi16, _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_cmpeq_epi8, _mm256_cvtepi32_ps, _mm256_cvtepu16_epi32,
        _mm256_cvtph_ps, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mul_ps,
        _mm256_or_si256, _mm256_set_m128i, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32,
        _mm256_set1_ps, _mm256_setr_epi8, _mm256_setzero_ps, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_sign_epi8, _mm256_slli_epi16, _mm256_slli_epi32,
        _mm256_srli_epi16, _mm256_storeu_ps, _mm256_sub_epi8,
    };

    use infer_core::gguf::GgmlType;

    use crate::k_quants::{Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8KBlock};
    use crate::quant::{
        Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, bf16_to_f32, f16_to_f32,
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
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let (a16, a_rem16) = a.as_chunks::<16>();
        let (b16, b_rem16) = b.as_chunks::<16>();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        for (ac, bc) in a16.iter().zip(b16.iter()) {
            // SAFETY: `ac` and `bc` are 16-element `f32` arrays (`[0..8]` and `[8..16]`).
            unsafe {
                let va0 = _mm256_loadu_ps(ac.as_ptr());
                let vb0 = _mm256_loadu_ps(bc.as_ptr());
                acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
                let va1 = _mm256_loadu_ps(ac.as_ptr().add(8));
                let vb1 = _mm256_loadu_ps(bc.as_ptr().add(8));
                acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            }
        }

        let (a8, a_tail) = a_rem16.as_chunks::<8>();
        let (b8, b_tail) = b_rem16.as_chunks::<8>();
        for (ac, bc) in a8.iter().zip(b8.iter()) {
            // SAFETY: `ac` and `bc` are 8-element `f32` arrays.
            unsafe {
                let va = _mm256_loadu_ps(ac.as_ptr());
                let vb = _mm256_loadu_ps(bc.as_ptr());
                acc0 = _mm256_fmadd_ps(va, vb, acc0);
            }
        }

        let mut sum = hsum_f32(_mm256_add_ps(acc0, acc1));
        for (&x, &y) in a_tail.iter().zip(b_tail.iter()) {
            sum += x * y;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, src: &[f32]) {
        let va = _mm256_set1_ps(alpha);
        let (d8, d_tail) = dst.as_chunks_mut::<8>();
        let (s8, s_tail) = src.as_chunks::<8>();
        for (dc, sc) in d8.iter_mut().zip(s8.iter()) {
            // SAFETY: `dc` and `sc` are 8-element `f32` arrays.
            unsafe {
                let vd = _mm256_loadu_ps(dc.as_ptr());
                let vs = _mm256_loadu_ps(sc.as_ptr());
                _mm256_storeu_ps(dc.as_mut_ptr(), _mm256_fmadd_ps(va, vs, vd));
            }
        }
        for (d, &s) in d_tail.iter_mut().zip(s_tail.iter()) {
            *d += alpha * s;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn scale_f32_avx2(dst: &mut [f32], alpha: f32) {
        let va = _mm256_set1_ps(alpha);
        let (d8, d_tail) = dst.as_chunks_mut::<8>();
        for dc in d8 {
            // SAFETY: `dc` is an 8-element `f32` array.
            unsafe {
                let vd = _mm256_loadu_ps(dc.as_ptr());
                _mm256_storeu_ps(dc.as_mut_ptr(), _mm256_mul_ps(vd, va));
            }
        }
        for d in d_tail {
            *d *= alpha;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot_strided_f32_avx2(
        q: &[f32],
        keys: &[f32],
        stride: usize,
        scale: f32,
        out_scores: &mut [f32],
    ) {
        let dim = q.len();
        for (i, score) in out_scores.iter_mut().enumerate() {
            let base = i * stride;
            *score = dot_f32_avx2(q, &keys[base..base + dim]) * scale;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn axpy_strided_f32_avx2(
        dst: &mut [f32],
        weights: &[f32],
        values: &[f32],
        stride: usize,
    ) {
        let (d64_chunks, d_rem) = dst.as_chunks_mut::<64>();
        for (chunk_idx, dst64) in d64_chunks.iter_mut().enumerate() {
            let d_off = chunk_idx * 64;
            // SAFETY: `dst64` is a 64-element `f32` array (`8 × 8` lanes).
            let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5, mut a6, mut a7) = unsafe {
                let p = dst64.as_ptr();
                (
                    _mm256_loadu_ps(p),
                    _mm256_loadu_ps(p.add(8)),
                    _mm256_loadu_ps(p.add(16)),
                    _mm256_loadu_ps(p.add(24)),
                    _mm256_loadu_ps(p.add(32)),
                    _mm256_loadu_ps(p.add(40)),
                    _mm256_loadu_ps(p.add(48)),
                    _mm256_loadu_ps(p.add(56)),
                )
            };

            for (i, &w) in weights.iter().enumerate() {
                let base = i * stride + d_off;
                let v_slice = &values[base..base + 64];
                let vw = _mm256_set1_ps(w);
                // SAFETY: `v_slice` has length 64 (`8 × 8` lanes).
                unsafe {
                    let vp = v_slice.as_ptr();
                    a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp), a0);
                    a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(8)), a1);
                    a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(16)), a2);
                    a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(24)), a3);
                    a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(32)), a4);
                    a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(40)), a5);
                    a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(48)), a6);
                    a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vp.add(56)), a7);
                }
            }

            // SAFETY: `dst64` is a 64-element `f32` array (`8 × 8` lanes).
            unsafe {
                let p = dst64.as_mut_ptr();
                _mm256_storeu_ps(p, a0);
                _mm256_storeu_ps(p.add(8), a1);
                _mm256_storeu_ps(p.add(16), a2);
                _mm256_storeu_ps(p.add(24), a3);
                _mm256_storeu_ps(p.add(32), a4);
                _mm256_storeu_ps(p.add(40), a5);
                _mm256_storeu_ps(p.add(48), a6);
                _mm256_storeu_ps(p.add(56), a7);
            }
        }

        if !d_rem.is_empty() {
            let d_off = d64_chunks.len() * 64;
            let rem_len = d_rem.len();
            for (i, &w) in weights.iter().enumerate() {
                let base = i * stride + d_off;
                axpy_f32_avx2(d_rem, w, &values[base..base + rem_len]);
            }
        }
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
    fn vec_dot_q4_k_q8_k_avx2(q4k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
        let (q_blocks, _) = q4k_bytes.as_chunks::<Q4_K_BLOCK_BYTES>();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mut acc_f = _mm256_setzero_ps();
        let mut sumf_min = 0.0f32;

        for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales: &[u8; 12] = block[4..16].try_into().expect("12-byte scales");
            let (sc, mn) = decode_scales_mins_k4(scales);
            let (q_chunks, _) = block[16..144].as_chunks::<32>();
            let (y_chunks, _) = y.qs.as_chunks::<64>();

            let mut sum_sc_v = _mm256_setzero_si256();
            let mut sum_m = 0i32;

            for (chunk_idx, (q_chunk, y_chunk)) in q_chunks.iter().zip(y_chunks.iter()).enumerate()
            {
                let is = chunk_idx * 2;
                // SAFETY: `q_chunk` is 32 bytes and `y_chunk` is 64 bytes (`[..32]` and `[32..]`).
                let (q_raw, y_lo, y_hi) = unsafe {
                    (
                        _mm256_loadu_si256(q_chunk.as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(y_chunk[..32].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(y_chunk[32..].as_ptr().cast::<__m256i>()),
                    )
                };

                let q_lo = _mm256_and_si256(q_raw, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f);

                let p0 = _mm256_maddubs_epi16(q_lo, y_lo);
                let p1 = _mm256_maddubs_epi16(q_hi, y_hi);
                let d0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(i16::from(sc[is])));
                let d1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(i16::from(sc[is + 1])));
                sum_sc_v = _mm256_add_epi32(sum_sc_v, _mm256_add_epi32(d0, d1));

                let bs_idx = chunk_idx * 4;
                sum_m += i32::from(mn[is])
                    * (i32::from(y.bsums[bs_idx]) + i32::from(y.bsums[bs_idx + 1]))
                    + i32::from(mn[is + 1])
                        * (i32::from(y.bsums[bs_idx + 2]) + i32::from(y.bsums[bs_idx + 3]));
            }

            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sc_v), _mm256_set1_ps(d * y.d), acc_f);
            sumf_min += (dmin * y.d) * (sum_m as f32);
        }

        hsum_f32(acc_f) - sumf_min
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_q5_k_q8_k_avx2(q5k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
        let (q_blocks, _) = q5k_bytes.as_chunks::<Q5_K_BLOCK_BYTES>();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let bit4 = _mm256_set1_epi8(16);
        let mut acc_f = _mm256_setzero_ps();
        let mut sumf_min = 0.0f32;

        for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            let scales: &[u8; 12] = block[4..16].try_into().expect("12-byte scales");
            let (sc, mn) = decode_scales_mins_k4(scales);
            // SAFETY: `block[16..48]` is exactly 32 bytes.
            let qh_v = unsafe { _mm256_loadu_si256(block[16..48].as_ptr().cast::<__m256i>()) };
            let (q_chunks, _) = block[48..176].as_chunks::<32>();
            let (y_chunks, _) = y.qs.as_chunks::<64>();

            let mut sum_sc_v = _mm256_setzero_si256();
            let mut sum_m = 0i32;

            for (chunk_idx, (q_chunk, y_chunk)) in q_chunks.iter().zip(y_chunks.iter()).enumerate()
            {
                let is = chunk_idx * 2;
                let hm0 = _mm256_set1_epi8((1u8 << is).cast_signed());
                let hm1 = _mm256_set1_epi8((1u8 << (is + 1)).cast_signed());

                // SAFETY: `q_chunk` is 32 bytes and `y_chunk` is 64 bytes (`[..32]` and `[32..]`).
                let (q_raw, y_lo, y_hi) = unsafe {
                    (
                        _mm256_loadu_si256(q_chunk.as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(y_chunk[..32].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(y_chunk[32..].as_ptr().cast::<__m256i>()),
                    )
                };

                let h0 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, hm0), hm0), bit4);
                let h1 =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, hm1), hm1), bit4);

                let q_lo = _mm256_or_si256(_mm256_and_si256(q_raw, mask_0f), h0);
                let q_hi =
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q_raw, 4), mask_0f), h1);

                let p0 = _mm256_maddubs_epi16(q_lo, y_lo);
                let p1 = _mm256_maddubs_epi16(q_hi, y_hi);
                let d0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(i16::from(sc[is])));
                let d1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(i16::from(sc[is + 1])));
                sum_sc_v = _mm256_add_epi32(sum_sc_v, _mm256_add_epi32(d0, d1));

                let bs_idx = chunk_idx * 4;
                sum_m += i32::from(mn[is])
                    * (i32::from(y.bsums[bs_idx]) + i32::from(y.bsums[bs_idx + 1]))
                    + i32::from(mn[is + 1])
                        * (i32::from(y.bsums[bs_idx + 2]) + i32::from(y.bsums[bs_idx + 3]));
            }

            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_sc_v), _mm256_set1_ps(d * y.d), acc_f);
            sumf_min += (dmin * y.d) * (sum_m as f32);
        }

        hsum_f32(acc_f) - sumf_min
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_q6_k_q8_k_avx2(q6k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
        let (q_blocks, _) = q6k_bytes.as_chunks::<Q6_K_BLOCK_BYTES>();
        let mask_0f = _mm256_set1_epi8(0x0F);
        let mask_30 = _mm256_set1_epi8(0x30);
        let mut acc_f = _mm256_setzero_ps();
        let mut sumf_bias = 0.0f32;

        for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
            let (ql_halves, _) = block[0..128].as_chunks::<64>();
            let (qh_halves, _) = block[128..192].as_chunks::<32>();
            let (sc_halves, _) = block[192..208].as_chunks::<8>();
            let (y_halves, _) = y.qs.as_chunks::<128>();
            let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

            let mut sumi_v = _mm256_setzero_si256();
            let mut bsum_sc = 0i32;

            for (half, (((ql, qh), sc), yh)) in ql_halves
                .iter()
                .zip(qh_halves.iter())
                .zip(sc_halves.iter())
                .zip(y_halves.iter())
                .enumerate()
            {
                // SAFETY: `ql` is 64B, `qh` is 32B, and `yh` is 128B (4 × 32B).
                let (ql0, ql1, qh_v, y0, y1, y2, y3) = unsafe {
                    (
                        _mm256_loadu_si256(ql[0..32].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(ql[32..64].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(qh.as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(yh[0..32].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(yh[32..64].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(yh[64..96].as_ptr().cast::<__m256i>()),
                        _mm256_loadu_si256(yh[96..128].as_ptr().cast::<__m256i>()),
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

                let d1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y0), sc01);
                let d2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y1), sc23);
                let d3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y2), sc45);
                let d4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y3), sc67);

                sumi_v = _mm256_add_epi32(
                    sumi_v,
                    _mm256_add_epi32(_mm256_add_epi32(d1, d2), _mm256_add_epi32(d3, d4)),
                );

                let bs_base = half * 8;
                for k in 0..8 {
                    bsum_sc += i32::from(s(k)) * i32::from(y.bsums[bs_base + k]);
                }
            }

            let scale = d * y.d;
            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sumi_v), _mm256_set1_ps(scale), acc_f);
            sumf_bias += scale * ((32 * bsum_sc) as f32);
        }

        hsum_f32(acc_f) - sumf_bias
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_q8_0_q8_0_avx2(a_q8: &[u8], b_q8: &[u8]) -> f32 {
        let (a_blocks, _) = a_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
        let (b_blocks, _) = b_q8.as_chunks::<Q8_0_BLOCK_BYTES>();
        let ones = _mm256_set1_epi16(1);
        let mut acc_f = _mm256_setzero_ps();

        for (ab, bb) in a_blocks.iter().zip(b_blocks.iter()) {
            let da = f16_to_f32(u16::from_le_bytes([ab[0], ab[1]]));
            let db = f16_to_f32(u16::from_le_bytes([bb[0], bb[1]]));
            // SAFETY: Both `ab[2..34]` and `bb[2..34]` are exactly 32 bytes.
            let (vx, vy) = unsafe {
                (
                    _mm256_loadu_si256(ab[2..34].as_ptr().cast::<__m256i>()),
                    _mm256_loadu_si256(bb[2..34].as_ptr().cast::<__m256i>()),
                )
            };
            let ax = _mm256_sign_epi8(vx, vx);
            let sy = _mm256_sign_epi8(vy, vx);
            let p = _mm256_maddubs_epi16(ax, sy);
            let q = _mm256_madd_epi16(p, ones);
            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(da * db), acc_f);
        }

        hsum_f32(acc_f)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_q4_0_q8_0_avx2(q4_bytes: &[u8], q8_bytes: &[u8]) -> f32 {
        let (q4_blocks, _) = q4_bytes.as_chunks::<Q4_0_BLOCK_BYTES>();
        let (q8_blocks, _) = q8_bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
        let mask_0f = _mm_set1_epi8(0x0F);
        let eight = _mm256_set1_epi8(8);
        let ones = _mm256_set1_epi16(1);
        let mut acc_f = _mm256_setzero_ps();

        for (q4, q8) in q4_blocks.iter().zip(q8_blocks.iter()) {
            let d4 = f16_to_f32(u16::from_le_bytes([q4[0], q4[1]]));
            let d8 = f16_to_f32(u16::from_le_bytes([q8[0], q8[1]]));
            // SAFETY: `q4[2..18]` is 16 bytes and `q8[2..34]` is 32 bytes.
            let (raw, vy) = unsafe {
                (
                    _mm_loadu_si128(q4[2..18].as_ptr().cast::<__m128i>()),
                    _mm256_loadu_si256(q8[2..34].as_ptr().cast::<__m256i>()),
                )
            };
            let q_lo = _mm_and_si128(raw, mask_0f);
            let q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let vx = _mm256_sub_epi8(_mm256_set_m128i(q_hi, q_lo), eight);
            let ax = _mm256_sign_epi8(vx, vx);
            let sy = _mm256_sign_epi8(vy, vx);
            let p = _mm256_maddubs_epi16(ax, sy);
            let q = _mm256_madd_epi16(p, ones);
            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(d4 * d8), acc_f);
        }

        hsum_f32(acc_f)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_q5_0_q8_0_avx2(q5_bytes: &[u8], q8_bytes: &[u8]) -> f32 {
        let (q5_blocks, _) = q5_bytes.as_chunks::<Q5_0_BLOCK_BYTES>();
        let (q8_blocks, _) = q8_bytes.as_chunks::<Q8_0_BLOCK_BYTES>();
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
        let mut acc_f = _mm256_setzero_ps();

        for (q5, q8) in q5_blocks.iter().zip(q8_blocks.iter()) {
            let d5 = f16_to_f32(u16::from_le_bytes([q5[0], q5[1]]));
            let d8 = f16_to_f32(u16::from_le_bytes([q8[0], q8[1]]));
            let qh_u32 = u32::from_le_bytes([q5[2], q5[3], q5[4], q5[5]]);

            // SAFETY: `q5[6..22]` is 16 bytes and `q8[2..34]` is 32 bytes.
            let (raw, vy) = unsafe {
                (
                    _mm_loadu_si128(q5[6..22].as_ptr().cast::<__m128i>()),
                    _mm256_loadu_si256(q8[2..34].as_ptr().cast::<__m256i>()),
                )
            };

            let q_lo = _mm_and_si128(raw, mask_0f);
            let q_hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            let q_nibbles = _mm256_set_m128i(q_hi, q_lo);

            let qh_bcast = _mm256_set1_epi32(qh_u32.cast_signed());
            let qh_bytes = _mm256_shuffle_epi8(qh_bcast, shuf_mask);
            let qh_eq = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), bit_mask);
            let qh_bit4 = _mm256_and_si256(qh_eq, sixteen);

            let vx = _mm256_sub_epi8(_mm256_or_si256(q_nibbles, qh_bit4), sixteen);
            let ax = _mm256_sign_epi8(vx, vx);
            let sy = _mm256_sign_epi8(vy, vx);
            let p = _mm256_maddubs_epi16(ax, sy);
            let q = _mm256_madd_epi16(p, ones);
            acc_f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(d5 * d8), acc_f);
        }

        hsum_f32(acc_f)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_f32_bytes_avx2(a_f32: &[u8], b: &[f32]) -> f32 {
        let (a_chunks, a_rem) = a_f32.as_chunks::<32>();
        let (b_chunks, b_rem) = b.as_chunks::<8>();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut iter = a_chunks.iter().zip(b_chunks.iter());

        while let Some((a0, b0)) = iter.next() {
            // SAFETY: `a0` is 32 bytes (8 `f32`s) and `b0` is 8 `f32`s.
            let (va0, vb0) = unsafe {
                (
                    _mm256_loadu_ps(a0.as_ptr().cast::<f32>()),
                    _mm256_loadu_ps(b0.as_ptr()),
                )
            };
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            if let Some((a1, b1)) = iter.next() {
                // SAFETY: `a1` is 32 bytes and `b1` is 8 `f32`s.
                let (va1, vb1) = unsafe {
                    (
                        _mm256_loadu_ps(a1.as_ptr().cast::<f32>()),
                        _mm256_loadu_ps(b1.as_ptr()),
                    )
                };
                acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
            }
        }

        let mut sum = hsum_f32(acc0) + hsum_f32(acc1);
        for (bytes, &y) in a_rem.as_chunks::<4>().0.iter().zip(b_rem.iter()) {
            sum += f32::from_le_bytes(*bytes) * y;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn vec_dot_bf16_f32_avx2(a_bf16: &[u8], b: &[f32]) -> f32 {
        let (a_chunks, a_rem) = a_bf16.as_chunks::<16>();
        let (b_chunks, b_rem) = b.as_chunks::<8>();
        let mut acc = _mm256_setzero_ps();

        for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
            // SAFETY: `ac` is 16 bytes (8 `u16`s) and `bc` is 8 `f32`s.
            let (raw, vb) = unsafe {
                (
                    _mm_loadu_si128(ac.as_ptr().cast::<__m128i>()),
                    _mm256_loadu_ps(bc.as_ptr()),
                )
            };
            let va = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        let mut sum = hsum_f32(acc);
        for (bytes, &y) in a_rem.as_chunks::<2>().0.iter().zip(b_rem.iter()) {
            sum += bf16_to_f32(u16::from_le_bytes(*bytes)) * y;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn vec_dot_f16_f32_avx2_f16c(a_f16: &[u8], b: &[f32]) -> f32 {
        let (a_chunks, a_rem) = a_f16.as_chunks::<16>();
        let (b_chunks, b_rem) = b.as_chunks::<8>();
        let mut acc = _mm256_setzero_ps();

        for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
            // SAFETY: `ac` is 16 bytes (8 `f16`s) and `bc` is 8 `f32`s.
            let (raw, vb) = unsafe {
                (
                    _mm_loadu_si128(ac.as_ptr().cast::<__m128i>()),
                    _mm256_loadu_ps(bc.as_ptr()),
                )
            };
            let va = _mm256_cvtph_ps(raw);
            acc = _mm256_fmadd_ps(va, vb, acc);
        }

        let mut sum = hsum_f32(acc);
        for (bytes, &y) in a_rem.as_chunks::<2>().0.iter().zip(b_rem.iter()) {
            sum += f16_to_f32(u16::from_le_bytes(*bytes)) * y;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn matvec_q8_k_avx2(
        ggml_type: GgmlType,
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x_q8_k: &[Q8KBlock],
        out: &mut [f32],
    ) {
        let start = start_row * row_bytes;
        let slice = &weights[start..start + out.len() * row_bytes];
        match ggml_type {
            GgmlType::Q4K => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q4_k_q8_k_avx2(row, x_q8_k);
                }
            }
            GgmlType::Q5K => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q5_k_q8_k_avx2(row, x_q8_k);
                }
            }
            GgmlType::Q6K => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q6_k_q8_k_avx2(row, x_q8_k);
                }
            }
            other => unreachable!("unsupported matvec_q8_k_avx2 type: {other:?}"),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn matvec_q8_0_avx2(
        ggml_type: GgmlType,
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x_q8: &[u8],
        out: &mut [f32],
    ) {
        let start = start_row * row_bytes;
        let slice = &weights[start..start + out.len() * row_bytes];
        match ggml_type {
            GgmlType::Q8_0 => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q8_0_q8_0_avx2(row, x_q8);
                }
            }
            GgmlType::Q4_0 => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q4_0_q8_0_avx2(row, x_q8);
                }
            }
            GgmlType::Q5_0 => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_q5_0_q8_0_avx2(row, x_q8);
                }
            }
            other => unreachable!("unsupported matvec_q8_0_avx2 type: {other:?}"),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn matvec_f32_bf16_avx2(
        ggml_type: GgmlType,
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let start = start_row * row_bytes;
        let slice = &weights[start..start + out.len() * row_bytes];
        match ggml_type {
            GgmlType::F32 => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_f32_bytes_avx2(row, x);
                }
            }
            GgmlType::BF16 => {
                for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                    *dst = vec_dot_bf16_f32_avx2(row, x);
                }
            }
            other => unreachable!("unsupported matvec_f32_bf16_avx2 type: {other:?}"),
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn matvec_f16_avx2_f16c(
        weights: &[u8],
        start_row: usize,
        row_bytes: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let start = start_row * row_bytes;
        let slice = &weights[start..start + out.len() * row_bytes];
        for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
            *dst = vec_dot_f16_f32_avx2_f16c(row, x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::k_quants::{
        Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K, quantize_q8_k,
        vec_dot_q4_k_q8_k_raw, vec_dot_q5_k_q8_k_raw, vec_dot_q6_k_q8_k_raw,
    };
    use crate::quant::{
        Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK8_0, f32_to_f16, quantize_q4_0,
        quantize_q5_0, quantize_q8_0, vec_dot_bf16_f32, vec_dot_f16_f32, vec_dot_f32_bytes,
        vec_dot_f32_raw, vec_dot_q4_0_q8_0, vec_dot_q5_0_q8_0, vec_dot_q8_0_q8_0,
    };

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn simd_f32_vector_primitives_and_strided_ops_match_scalar() {
        for dim in [13usize, 64, 75, 128] {
            let a: Vec<f32> = (0..dim).map(|i| ((i as f32) - 20.0) * 0.037).collect();
            let b: Vec<f32> = (0..dim).map(|i| ((i as f32) - 31.0) * 0.029).collect();

            let got_dot = dot_f32(&a, &b);
            let ref_dot = vec_dot_f32_raw(&a, &b);
            assert!(
                approx_eq(got_dot, ref_dot, 1e-4),
                "dot dim={dim}: got={got_dot} ref={ref_dot}"
            );

            let mut got_axpy = a.clone();
            let mut ref_axpy = a.clone();
            axpy_f32(&mut got_axpy, -0.35, &b);
            for (d, &s) in ref_axpy.iter_mut().zip(b.iter()) {
                *d += -0.35 * s;
            }
            for (&g, &r) in got_axpy.iter().zip(ref_axpy.iter()) {
                assert!(approx_eq(g, r, 1e-5), "axpy dim={dim}: got={g} ref={r}");
            }

            let mut got_scale = a.clone();
            let mut ref_scale = a.clone();
            scale_f32(&mut got_scale, 0.42);
            for d in &mut ref_scale {
                *d *= 0.42;
            }
            for (&g, &r) in got_scale.iter().zip(ref_scale.iter()) {
                assert!(approx_eq(g, r, 1e-5), "scale dim={dim}: got={g} ref={r}");
            }

            // Strided KV tile tests (simulates 2 KV heads with non-zero head offset).
            let seq = 17usize;
            let stride = dim * 2;
            let kv: Vec<f32> = (0..seq * stride)
                .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.015)
                .collect();
            let kv_head1 = &kv[dim..];
            let scale = 1.0 / (dim as f32).sqrt();

            let mut scores = vec![0.0f32; seq];
            dot_strided_f32(&a, kv_head1, stride, scale, &mut scores);
            for (t, &got_s) in scores.iter().enumerate() {
                let ref_s = vec_dot_f32_raw(&a, &kv_head1[t * stride..t * stride + dim]) * scale;
                assert!(
                    approx_eq(got_s, ref_s, 1e-4),
                    "dot_strided dim={dim} t={t}: got={got_s} ref={ref_s}"
                );
            }

            let weights: Vec<f32> = (0..seq).map(|t| 0.02 + (t as f32) * 0.01).collect();
            let mut got_out = vec![0.25f32; dim];
            let mut ref_out = vec![0.25f32; dim];
            axpy_strided_f32(&mut got_out, &weights, kv_head1, stride);
            for (t, &w) in weights.iter().enumerate() {
                for (d, &v) in ref_out
                    .iter_mut()
                    .zip(&kv_head1[t * stride..t * stride + dim])
                {
                    *d += w * v;
                }
            }
            for (&g, &r) in got_out.iter().zip(ref_out.iter()) {
                assert!(
                    approx_eq(g, r, 1e-4),
                    "axpy_strided dim={dim}: got={g} ref={r}"
                );
            }
        }
    }

    #[test]
    fn simd_k_quants_match_scalar_reference() {
        let cols = 2 * QK_K;
        let mut x = vec![0.0f32; cols];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((i as f32) - 250.0) * 0.013;
        }
        let mut qx = vec![Q8KBlock::ZERO; cols / QK_K];
        quantize_q8_k(&x, &mut qx).expect("quantize q8_k");

        let mut q4k = vec![0u8; 2 * Q4_K_BLOCK_BYTES];
        for (i, b) in q4k.iter_mut().enumerate() {
            *b = ((i * 37 + 11) & 0xFF) as u8;
        }
        for blk in q4k.as_chunks_mut::<Q4_K_BLOCK_BYTES>().0 {
            blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        }
        let mut out_q4k = [0.0f32; 1];
        if try_matvec_q8_k_rows(GgmlType::Q4K, &q4k, 0, q4k.len(), &qx, &mut out_q4k) {
            let ref_val = vec_dot_q4_k_q8_k_raw(&q4k, &qx);
            assert!(
                approx_eq(out_q4k[0], ref_val, 1e-2),
                "q4k simd={} ref={ref_val}",
                out_q4k[0]
            );
        }

        let mut q5k = vec![0u8; 2 * Q5_K_BLOCK_BYTES];
        for (i, b) in q5k.iter_mut().enumerate() {
            *b = ((i * 53 + 7) & 0xFF) as u8;
        }
        for blk in q5k.as_chunks_mut::<Q5_K_BLOCK_BYTES>().0 {
            blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
        }
        let mut out_q5k = [0.0f32; 1];
        if try_matvec_q8_k_rows(GgmlType::Q5K, &q5k, 0, q5k.len(), &qx, &mut out_q5k) {
            let ref_val = vec_dot_q5_k_q8_k_raw(&q5k, &qx);
            assert!(
                approx_eq(out_q5k[0], ref_val, 1e-2),
                "q5k simd={} ref={ref_val}",
                out_q5k[0]
            );
        }

        let mut q6k = vec![0u8; 2 * Q6_K_BLOCK_BYTES];
        for (i, b) in q6k.iter_mut().enumerate() {
            *b = ((i * 29 + 3) & 0xFF) as u8;
        }
        for blk in q6k.as_chunks_mut::<Q6_K_BLOCK_BYTES>().0 {
            blk[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        }
        let mut out_q6k = [0.0f32; 1];
        if try_matvec_q8_k_rows(GgmlType::Q6K, &q6k, 0, q6k.len(), &qx, &mut out_q6k) {
            let ref_val = vec_dot_q6_k_q8_k_raw(&q6k, &qx);
            assert!(
                approx_eq(out_q6k[0], ref_val, 1e-2),
                "q6k simd={} ref={ref_val}",
                out_q6k[0]
            );
        }
    }

    #[test]
    fn simd_q8_0_q4_0_q5_0_and_float_rows_match_scalar_reference() {
        let cols = 96usize;
        let w: Vec<f32> = (0..cols).map(|i| ((i as f32) - 48.0) * 0.05).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 30.0) * 0.04).collect();

        let mut qx = vec![0u8; (cols / QK8_0) * Q8_0_BLOCK_BYTES];
        quantize_q8_0(&x, &mut qx).expect("quantize x");

        let mut w_q8 = vec![0u8; (cols / QK8_0) * Q8_0_BLOCK_BYTES];
        quantize_q8_0(&w, &mut w_q8).expect("quantize w_q8");
        let mut out = [0.0f32; 1];
        if try_matvec_q8_0_rows(GgmlType::Q8_0, &w_q8, 0, w_q8.len(), &qx, &mut out) {
            let ref_val = vec_dot_q8_0_q8_0(&w_q8, &qx).unwrap();
            assert!(
                approx_eq(out[0], ref_val, 1e-3),
                "q8 simd={} ref={ref_val}",
                out[0]
            );
        }

        let mut w_q4 = vec![0u8; (cols / QK8_0) * Q4_0_BLOCK_BYTES];
        quantize_q4_0(&w, &mut w_q4).expect("quantize w_q4");
        if try_matvec_q8_0_rows(GgmlType::Q4_0, &w_q4, 0, w_q4.len(), &qx, &mut out) {
            let ref_val = vec_dot_q4_0_q8_0(&w_q4, &qx).unwrap();
            assert!(
                approx_eq(out[0], ref_val, 1e-3),
                "q4 simd={} ref={ref_val}",
                out[0]
            );
        }

        let mut w_q5 = vec![0u8; (cols / QK8_0) * Q5_0_BLOCK_BYTES];
        quantize_q5_0(&w, &mut w_q5).expect("quantize w_q5");
        if try_matvec_q8_0_rows(GgmlType::Q5_0, &w_q5, 0, w_q5.len(), &qx, &mut out) {
            let ref_val = vec_dot_q5_0_q8_0(&w_q5, &qx).unwrap();
            assert!(
                approx_eq(out[0], ref_val, 1e-3),
                "q5 simd={} ref={ref_val}",
                out[0]
            );
        }

        let wf = &w[..37];
        let xf = &x[..37];
        let w_f32: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
        if try_matvec_f32_rows(GgmlType::F32, &w_f32, 0, w_f32.len(), xf, &mut out) {
            let ref_val = vec_dot_f32_bytes(&w_f32, xf).unwrap();
            assert!(approx_eq(out[0], ref_val, 1e-4));
        }

        let w_f16: Vec<u8> = wf
            .iter()
            .flat_map(|&v| f32_to_f16(v).to_le_bytes())
            .collect();
        if try_matvec_f32_rows(GgmlType::F16, &w_f16, 0, w_f16.len(), xf, &mut out) {
            let ref_val = vec_dot_f16_f32(&w_f16, xf).unwrap();
            assert!(approx_eq(out[0], ref_val, 1e-4));
        }

        let w_bf16: Vec<u8> = wf
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        if try_matvec_f32_rows(GgmlType::BF16, &w_bf16, 0, w_bf16.len(), xf, &mut out) {
            let ref_val = vec_dot_bf16_f32(&w_bf16, xf).unwrap();
            assert!(approx_eq(out[0], ref_val, 1e-4));
        }
    }
}
