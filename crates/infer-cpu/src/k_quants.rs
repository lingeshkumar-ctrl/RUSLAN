//! Safe, zero-dependency GGML K-quant kernels (`Q4_K`, `Q5_K`, `Q6_K`) plus `Q8_K` integer dots.

use infer_core::InferError;
use infer_core::gguf::GgmlType;

use crate::quant::f16_to_f32;

/// Elements per GGML K-quant super-block (`QK_K`).
pub const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;

/// Serialized byte length of one `Q4_K` super-block (`f16 d`, `f16 dmin`, 12B scales, 128B qs).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Serialized byte length of one `Q5_K` super-block (`f16 d`, `f16 dmin`, 12B scales, 32B qh, 128B qs).
pub const Q5_K_BLOCK_BYTES: usize = 176;
/// Serialized byte length of one `Q6_K` super-block (128B ql, 64B qh, 16B i8 scales, `f16 d`).
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Quantized 256-element activation super-block for integer K-quant dot products.
#[derive(Debug, Clone, Copy)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; QK_K],
    /// Sums of each contiguous 16-element slice (`qs[j*16..(j+1)*16]`).
    pub bsums: [i16; 16],
}

impl Q8KBlock {
    pub const ZERO: Self = Self {
        d: 0.0,
        qs: [0; QK_K],
        bsums: [0; 16],
    };
}

/// Quantizes `f32` activations into `Q8KBlock` super-blocks.
pub fn quantize_q8_k(src: &[f32], dst: &mut [Q8KBlock]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<QK_K>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_K src length ({}) is not a multiple of {QK_K}",
            src.len()
        )));
    }
    if src_blocks.len() != dst.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q8_K src block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst.len()
        )));
    }

    for (vals, out) in src_blocks.iter().zip(dst.iter_mut()) {
        let (v4, _) = vals.as_chunks::<4>();
        let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for v in v4 {
            m0 = m0.max(v[0].abs());
            m1 = m1.max(v[1].abs());
            m2 = m2.max(v[2].abs());
            m3 = m3.max(v[3].abs());
        }
        let amax = m0.max(m1).max(m2.max(m3));
        if amax == 0.0 {
            *out = Q8KBlock::ZERO;
            continue;
        }
        out.d = amax / 127.0;
        let id = 127.0 / amax;
        for ((v_grp, q_grp), bsum) in vals
            .as_chunks::<16>()
            .0
            .iter()
            .zip(out.qs.as_chunks_mut::<16>().0.iter_mut())
            .zip(out.bsums.iter_mut())
        {
            let mut sum = 0i16;
            for (&v, q_dst) in v_grp.iter().zip(q_grp.iter_mut()) {
                let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                *q_dst = q;
                sum += i16::from(q);
            }
            *bsum = sum;
        }
    }
    Ok(())
}

/// Branchlessly unpacks all 8 `(scale, min)` 6-bit pairs for `Q4_K`/`Q5_K`.
#[inline]
fn decode_all_scales_mins_k4(s: &[u8; K_SCALE_SIZE]) -> ([u8; 8], [u8; 8]) {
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

/// Dequantizes GGML `Q4_K` super-blocks into `dst`.
pub fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<Q4_K_BLOCK_BYTES>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K buffer length ({}) is not a multiple of {Q4_K_BLOCK_BYTES}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK_K>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K dst length ({}) is not a multiple of {QK_K}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (block, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qs = &block[16..144];

        for (chunk_idx, (q_chunk, out_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<64>().0.iter_mut())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let d0 = d * f32::from(sc[is]);
            let min0 = dmin * f32::from(mn[is]);
            let d1 = d * f32::from(sc[is + 1]);
            let min1 = dmin * f32::from(mn[is + 1]);
            let (out_lo, out_hi) = out_chunk.split_at_mut(32);
            for ((&qb, dst0), dst1) in q_chunk.iter().zip(out_lo.iter_mut()).zip(out_hi.iter_mut())
            {
                *dst0 = d0 * f32::from(qb & 0x0F) - min0;
                *dst1 = d1 * f32::from(qb >> 4) - min1;
            }
        }
    }
    Ok(())
}

/// Fast pre-validated `Q4_K` · `f32` dot product.
#[inline]
pub fn vec_dot_q4_k_f32_raw(q4k_bytes: &[u8], x: &[f32]) -> f32 {
    let (q_blocks, _) = q4k_bytes.as_chunks::<Q4_K_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<QK_K>();
    let mut sumf = 0.0f32;
    for (block, xv) in q_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qs = &block[16..144];

        for (chunk_idx, (q_chunk, x_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(xv.as_chunks::<64>().0.iter())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (x_lo, x_hi) = x_chunk.split_at(32);
            let (mut qy0, mut y0_sum, mut qy1, mut y1_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for ((&qb, &y0), &y1) in q_chunk.iter().zip(x_lo.iter()).zip(x_hi.iter()) {
                qy0 += f32::from(qb & 0x0F) * y0;
                y0_sum += y0;
                qy1 += f32::from(qb >> 4) * y1;
                y1_sum += y1;
            }
            sumf += (d * f32::from(sc[is]) * qy0 - dmin * f32::from(mn[is]) * y0_sum)
                + (d * f32::from(sc[is + 1]) * qy1 - dmin * f32::from(mn[is + 1]) * y1_sum);
        }
    }
    sumf
}

/// Scalar dot product between `Q4_K` weight bytes and an `f32` vector.
pub fn vec_dot_q4_k_f32(q4k_bytes: &[u8], x: &[f32]) -> Result<f32, InferError> {
    let (q_blocks, q_rem) = q4k_bytes.as_chunks::<Q4_K_BLOCK_BYTES>();
    if !q_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K buffer length ({}) is not a multiple of {Q4_K_BLOCK_BYTES}",
            q4k_bytes.len()
        )));
    }
    let (x_blocks, x_rem) = x.as_chunks::<QK_K>();
    if !x_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K x length ({}) is not a multiple of {QK_K}",
            x.len()
        )));
    }
    if q_blocks.len() != x_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q4_K/F32 block count mismatch: {} != {}",
            q_blocks.len(),
            x_blocks.len()
        )));
    }
    Ok(vec_dot_q4_k_f32_raw(q4k_bytes, x))
}

/// Fast pre-validated integer dot product between `Q4_K` weights and `Q8_K` activations.
#[inline]
pub fn vec_dot_q4_k_q8_k_raw(q4k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
    let (q_blocks, _) = q4k_bytes.as_chunks::<Q4_K_BLOCK_BYTES>();
    let mut sumf = 0.0f32;
    for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qs = &block[16..144];

        let mut sum_sc = 0i32;
        let mut sum_m = 0i32;
        for (chunk_idx, ((q_chunk, y_chunk), bs)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(y.qs.as_chunks::<64>().0.iter())
            .zip(y.bsums.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (y_lo, y_hi) = y_chunk.split_at(32);
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for ((&qb, &yl), &yh) in q_chunk.iter().zip(y_lo.iter()).zip(y_hi.iter()) {
                dot0 += i32::from(qb & 0x0F) * i32::from(yl);
                dot1 += i32::from(qb >> 4) * i32::from(yh);
            }
            sum_sc += i32::from(sc[is]) * dot0 + i32::from(sc[is + 1]) * dot1;
            sum_m += i32::from(mn[is]) * (i32::from(bs[0]) + i32::from(bs[1]))
                + i32::from(mn[is + 1]) * (i32::from(bs[2]) + i32::from(bs[3]));
        }
        sumf += y.d * (d * (sum_sc as f32) - dmin * (sum_m as f32));
    }
    sumf
}

/// Dequantizes GGML `Q5_K` super-blocks into `dst`.
pub fn dequantize_q5_k(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<Q5_K_BLOCK_BYTES>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K buffer length ({}) is not a multiple of {Q5_K_BLOCK_BYTES}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK_K>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K dst length ({}) is not a multiple of {QK_K}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (block, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qh = &block[16..48];
        let qs = &block[48..176];

        for (chunk_idx, (ql, out_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<64>().0.iter_mut())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let d0 = d * f32::from(sc[is]);
            let min0 = dmin * f32::from(mn[is]);
            let d1 = d * f32::from(sc[is + 1]);
            let min1 = dmin * f32::from(mn[is + 1]);
            let (out_lo, out_hi) = out_chunk.split_at_mut(32);
            for (((&qb, &hb), dst0), dst1) in ql
                .iter()
                .zip(qh.iter())
                .zip(out_lo.iter_mut())
                .zip(out_hi.iter_mut())
            {
                let q0 = (qb & 0x0F) | (((hb >> is) & 1) << 4);
                let q1 = (qb >> 4) | (((hb >> (is + 1)) & 1) << 4);
                *dst0 = d0 * f32::from(q0) - min0;
                *dst1 = d1 * f32::from(q1) - min1;
            }
        }
    }
    Ok(())
}

/// Fast pre-validated `Q5_K` · `f32` dot product.
#[inline]
pub fn vec_dot_q5_k_f32_raw(q5k_bytes: &[u8], x: &[f32]) -> f32 {
    let (q_blocks, _) = q5k_bytes.as_chunks::<Q5_K_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<QK_K>();
    let mut sumf = 0.0f32;
    for (block, xv) in q_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qh = &block[16..48];
        let qs = &block[48..176];

        for (chunk_idx, (ql, x_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(xv.as_chunks::<64>().0.iter())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (x_lo, x_hi) = x_chunk.split_at(32);
            let (mut qy0, mut y0_sum, mut qy1, mut y1_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (((&qb, &hb), &y0), &y1) in
                ql.iter().zip(qh.iter()).zip(x_lo.iter()).zip(x_hi.iter())
            {
                let q0 = (qb & 0x0F) | (((hb >> is) & 1) << 4);
                let q1 = (qb >> 4) | (((hb >> (is + 1)) & 1) << 4);
                qy0 += f32::from(q0) * y0;
                y0_sum += y0;
                qy1 += f32::from(q1) * y1;
                y1_sum += y1;
            }
            sumf += (d * f32::from(sc[is]) * qy0 - dmin * f32::from(mn[is]) * y0_sum)
                + (d * f32::from(sc[is + 1]) * qy1 - dmin * f32::from(mn[is + 1]) * y1_sum);
        }
    }
    sumf
}

/// Scalar dot product between `Q5_K` weight bytes and an `f32` vector.
pub fn vec_dot_q5_k_f32(q5k_bytes: &[u8], x: &[f32]) -> Result<f32, InferError> {
    let (q_blocks, q_rem) = q5k_bytes.as_chunks::<Q5_K_BLOCK_BYTES>();
    if !q_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K buffer length ({}) is not a multiple of {Q5_K_BLOCK_BYTES}",
            q5k_bytes.len()
        )));
    }
    let (x_blocks, x_rem) = x.as_chunks::<QK_K>();
    if !x_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K x length ({}) is not a multiple of {QK_K}",
            x.len()
        )));
    }
    if q_blocks.len() != x_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q5_K/F32 block count mismatch: {} != {}",
            q_blocks.len(),
            x_blocks.len()
        )));
    }
    Ok(vec_dot_q5_k_f32_raw(q5k_bytes, x))
}

/// Fast pre-validated integer dot product between `Q5_K` weights and `Q8_K` activations.
#[inline]
pub fn vec_dot_q5_k_q8_k_raw(q5k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
    let (q_blocks, _) = q5k_bytes.as_chunks::<Q5_K_BLOCK_BYTES>();
    let mut sumf = 0.0f32;
    for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16].try_into().expect("12-byte scales");
        let (sc, mn) = decode_all_scales_mins_k4(scales);
        let qh = &block[16..48];
        let qs = &block[48..176];

        let mut sum_sc = 0i32;
        let mut sum_m = 0i32;
        for (chunk_idx, ((ql, y_chunk), bs)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(y.qs.as_chunks::<64>().0.iter())
            .zip(y.bsums.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (y_lo, y_hi) = y_chunk.split_at(32);
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for (((&qb, &hb), &yl), &yh) in
                ql.iter().zip(qh.iter()).zip(y_lo.iter()).zip(y_hi.iter())
            {
                let q0 = (qb & 0x0F) | (((hb >> is) & 1) << 4);
                let q1 = (qb >> 4) | (((hb >> (is + 1)) & 1) << 4);
                dot0 += i32::from(q0) * i32::from(yl);
                dot1 += i32::from(q1) * i32::from(yh);
            }
            sum_sc += i32::from(sc[is]) * dot0 + i32::from(sc[is + 1]) * dot1;
            sum_m += i32::from(mn[is]) * (i32::from(bs[0]) + i32::from(bs[1]))
                + i32::from(mn[is + 1]) * (i32::from(bs[2]) + i32::from(bs[3]));
        }
        sumf += y.d * (d * (sum_sc as f32) - dmin * (sum_m as f32));
    }
    sumf
}

/// Dequantizes GGML `Q6_K` super-blocks into `dst`.
pub fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) -> Result<(), InferError> {
    let (src_blocks, src_rem) = src.as_chunks::<Q6_K_BLOCK_BYTES>();
    if !src_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K buffer length ({}) is not a multiple of {Q6_K_BLOCK_BYTES}",
            src.len()
        )));
    }
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK_K>();
    if !dst_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K dst length ({}) is not a multiple of {QK_K}",
            dst.len()
        )));
    }
    if src_blocks.len() != dst_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K block count ({}) != dst block count ({})",
            src_blocks.len(),
            dst_blocks.len()
        )));
    }

    for (block, out) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        for (((ql, qh), sc), y_half) in ql_all
            .as_chunks::<64>()
            .0
            .iter()
            .zip(qh_all.as_chunks::<32>().0.iter())
            .zip(sc_all.as_chunks::<8>().0.iter())
            .zip(out.as_chunks_mut::<128>().0.iter_mut())
        {
            let (y0, rest) = y_half.split_at_mut(32);
            let (y1, rest) = rest.split_at_mut(32);
            let (y2, y3) = rest.split_at_mut(32);

            for is in 0..2 {
                let off = is * 16;
                let d0 = d * f32::from(i8::from_le_bytes([sc[is]]));
                let d2 = d * f32::from(i8::from_le_bytes([sc[is + 2]]));
                let d4 = d * f32::from(i8::from_le_bytes([sc[is + 4]]));
                let d6 = d * f32::from(i8::from_le_bytes([sc[is + 6]]));

                for ((((((&q_low, &q_high), &h), o0), o1), o2), o3) in ql[off..off + 16]
                    .iter()
                    .zip(&ql[32 + off..48 + off])
                    .zip(&qh[off..off + 16])
                    .zip(&mut y0[off..off + 16])
                    .zip(&mut y1[off..off + 16])
                    .zip(&mut y2[off..off + 16])
                    .zip(&mut y3[off..off + 16])
                {
                    let q1 = i16::from((q_low & 0x0F) | ((h & 0x03) << 4)) - 32;
                    let q2 = i16::from((q_high & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
                    let q3 = i16::from((q_low >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                    let q4 = i16::from((q_high >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                    *o0 = d0 * f32::from(q1);
                    *o1 = d2 * f32::from(q2);
                    *o2 = d4 * f32::from(q3);
                    *o3 = d6 * f32::from(q4);
                }
            }
        }
    }
    Ok(())
}

/// Fast pre-validated `Q6_K` · `f32` dot product.
#[inline]
pub fn vec_dot_q6_k_f32_raw(q6k_bytes: &[u8], x: &[f32]) -> f32 {
    let (q_blocks, _) = q6k_bytes.as_chunks::<Q6_K_BLOCK_BYTES>();
    let (x_blocks, _) = x.as_chunks::<QK_K>();
    let mut sumf = 0.0f32;
    for (block, xv) in q_blocks.iter().zip(x_blocks.iter()) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));

        for (((ql, qh), sc), x_half) in ql_all
            .as_chunks::<64>()
            .0
            .iter()
            .zip(qh_all.as_chunks::<32>().0.iter())
            .zip(sc_all.as_chunks::<8>().0.iter())
            .zip(xv.as_chunks::<128>().0.iter())
        {
            let (x0, x1, x2, x3) = (
                &x_half[0..32],
                &x_half[32..64],
                &x_half[64..96],
                &x_half[96..128],
            );
            for is in 0..2 {
                let off = is * 16;
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for ((((((&q_low, &q_high), &h), &v0), &v1), &v2), &v3) in ql[off..off + 16]
                    .iter()
                    .zip(&ql[32 + off..48 + off])
                    .zip(&qh[off..off + 16])
                    .zip(&x0[off..off + 16])
                    .zip(&x1[off..off + 16])
                    .zip(&x2[off..off + 16])
                    .zip(&x3[off..off + 16])
                {
                    let q1 = i16::from((q_low & 0x0F) | ((h & 0x03) << 4)) - 32;
                    let q2 = i16::from((q_high & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
                    let q3 = i16::from((q_low >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                    let q4 = i16::from((q_high >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                    s0 += f32::from(q1) * v0;
                    s1 += f32::from(q2) * v1;
                    s2 += f32::from(q3) * v2;
                    s3 += f32::from(q4) * v3;
                }
                sumf += d
                    * (f32::from(i8::from_le_bytes([sc[is]])) * s0
                        + f32::from(i8::from_le_bytes([sc[is + 2]])) * s1
                        + f32::from(i8::from_le_bytes([sc[is + 4]])) * s2
                        + f32::from(i8::from_le_bytes([sc[is + 6]])) * s3);
            }
        }
    }
    sumf
}

/// Scalar dot product between `Q6_K` weight bytes and an `f32` vector.
pub fn vec_dot_q6_k_f32(q6k_bytes: &[u8], x: &[f32]) -> Result<f32, InferError> {
    let (q_blocks, q_rem) = q6k_bytes.as_chunks::<Q6_K_BLOCK_BYTES>();
    if !q_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K buffer length ({}) is not a multiple of {Q6_K_BLOCK_BYTES}",
            q6k_bytes.len()
        )));
    }
    let (x_blocks, x_rem) = x.as_chunks::<QK_K>();
    if !x_rem.is_empty() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K x length ({}) is not a multiple of {QK_K}",
            x.len()
        )));
    }
    if q_blocks.len() != x_blocks.len() {
        return Err(InferError::InvalidFormat(format!(
            "Q6_K/F32 block count mismatch: {} != {}",
            q_blocks.len(),
            x_blocks.len()
        )));
    }
    Ok(vec_dot_q6_k_f32_raw(q6k_bytes, x))
}

/// Fast pre-validated integer dot product between `Q6_K` weights and `Q8_K` activations.
#[inline]
pub fn vec_dot_q6_k_q8_k_raw(q6k_bytes: &[u8], y_blocks: &[Q8KBlock]) -> f32 {
    let (q_blocks, _) = q6k_bytes.as_chunks::<Q6_K_BLOCK_BYTES>();
    let mut sumf = 0.0f32;
    for (block, y) in q_blocks.iter().zip(y_blocks.iter()) {
        let ql_all = &block[0..128];
        let qh_all = &block[128..192];
        let sc_all = &block[192..208];
        let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
        let mut sumi = 0i32;

        for (((ql, qh), sc), y_half) in ql_all
            .as_chunks::<64>()
            .0
            .iter()
            .zip(qh_all.as_chunks::<32>().0.iter())
            .zip(sc_all.as_chunks::<8>().0.iter())
            .zip(y.qs.as_chunks::<128>().0.iter())
        {
            let (y0, y1, y2, y3) = (
                &y_half[0..32],
                &y_half[32..64],
                &y_half[64..96],
                &y_half[96..128],
            );
            for is in 0..2 {
                let off = is * 16;
                let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
                for ((((((&q_low, &q_high), &h), &v0), &v1), &v2), &v3) in ql[off..off + 16]
                    .iter()
                    .zip(&ql[32 + off..48 + off])
                    .zip(&qh[off..off + 16])
                    .zip(&y0[off..off + 16])
                    .zip(&y1[off..off + 16])
                    .zip(&y2[off..off + 16])
                    .zip(&y3[off..off + 16])
                {
                    let q1 = i32::from((q_low & 0x0F) | ((h & 0x03) << 4)) - 32;
                    let q2 = i32::from((q_high & 0x0F) | (((h >> 2) & 0x03) << 4)) - 32;
                    let q3 = i32::from((q_low >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                    let q4 = i32::from((q_high >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                    s0 += q1 * i32::from(v0);
                    s1 += q2 * i32::from(v1);
                    s2 += q3 * i32::from(v2);
                    s3 += q4 * i32::from(v3);
                }
                sumi += i32::from(i8::from_le_bytes([sc[is]])) * s0
                    + i32::from(i8::from_le_bytes([sc[is + 2]])) * s1
                    + i32::from(i8::from_le_bytes([sc[is + 4]])) * s2
                    + i32::from(i8::from_le_bytes([sc[is + 6]])) * s3;
            }
        }
        sumf += (d * y.d) * (sumi as f32);
    }
    sumf
}

/// Dispatches a pre-validated contiguous row range for `Q4_K`/`Q5_K`/`Q6_K` with `Q8_K` activations.
pub fn matvec_q8_k_rows(
    ggml_type: GgmlType,
    weights: &[u8],
    start_row: usize,
    row_bytes: usize,
    x_q8_k: &[Q8KBlock],
    out: &mut [f32],
) {
    if crate::simd::try_matvec_q8_k_rows(ggml_type, weights, start_row, row_bytes, x_q8_k, out) {
        return;
    }
    let start = start_row * row_bytes;
    let slice = &weights[start..start + out.len() * row_bytes];
    match ggml_type {
        GgmlType::Q4K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q4_k_q8_k_raw(row, x_q8_k);
            }
        }
        GgmlType::Q5K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q5_k_q8_k_raw(row, x_q8_k);
            }
        }
        GgmlType::Q6K => {
            for (row, dst) in slice.chunks_exact(row_bytes).zip(out.iter_mut()) {
                *dst = vec_dot_q6_k_q8_k_raw(row, x_q8_k);
            }
        }
        other => unreachable!("unsupported matvec_q8_k_rows type: {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f32_to_f16, matvec_scalar, vec_dot_f32};

    fn test_activations() -> [f32; QK_K] {
        let mut x = [0.0f32; QK_K];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((i as f32) - 128.0) * 0.015;
        }
        x
    }

    fn dequant_q8_k_block(b: &Q8KBlock) -> [f32; QK_K] {
        let mut out = [0.0f32; QK_K];
        for (&q, dst) in b.qs.iter().zip(out.iter_mut()) {
            *dst = f32::from(q) * b.d;
        }
        out
    }

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn q4_k_decodes_and_matches_f32_and_q8_k_dots() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.5).to_le_bytes();
        let [m0, m1] = f32_to_f16(0.25).to_le_bytes();
        block[0..4].copy_from_slice(&[d0, d1, m0, m1]);
        block[4] = 1 | (0b10 << 6);
        block[8] = 2 | (0b01 << 6);
        block[5] = 3 | (0b11 << 6);
        block[9] = 4 | (0b10 << 6);
        block[12] = 5 | (6 << 4);
        block[13] = 7 | (8 << 4);
        block[16] = 10 | (3 << 4);
        block[16 + 64] = 4 | (2 << 4);

        let mut deq = [0.0f32; QK_K];
        dequantize_q4_k(&block, &mut deq).expect("dequantize q4_k");
        assert_eq!(deq[0], 4.5);
        assert_eq!(deq[32], 3.5);
        assert_eq!(deq[128], 68.5);
        assert_eq!(deq[160], 45.0);

        let x = test_activations();
        let ref_dot = vec_dot_f32(&deq, &x).expect("ref dot");
        assert!(approx_eq(
            ref_dot,
            vec_dot_q4_k_f32(&block, &x).unwrap(),
            1e-3
        ));

        let mut qx = [Q8KBlock::ZERO; 1];
        quantize_q8_k(&x, &mut qx).expect("quantize q8_k");
        let deq_x = dequant_q8_k_block(&qx[0]);
        let ref_q8k = vec_dot_f32(&deq, &deq_x).unwrap();
        assert!(approx_eq(ref_q8k, vec_dot_q4_k_q8_k_raw(&block, &qx), 1e-3));

        let mut mat = [0u8; 2 * Q4_K_BLOCK_BYTES];
        mat[..Q4_K_BLOCK_BYTES].copy_from_slice(&block);
        mat[Q4_K_BLOCK_BYTES..].copy_from_slice(&block);
        let mut out = [0.0f32; 2];
        matvec_scalar(GgmlType::Q4K, &mat, 2, QK_K, &x, &mut out).expect("matvec q4_k");
        assert!(approx_eq(out[0], ref_dot, 1e-3));
    }

    #[test]
    fn q5_k_decodes_and_matches_f32_and_q8_k_dots() {
        let mut block = [0u8; Q5_K_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.5).to_le_bytes();
        let [m0, m1] = f32_to_f16(0.25).to_le_bytes();
        block[0..4].copy_from_slice(&[d0, d1, m0, m1]);
        block[4..8].fill(2);
        block[8] = 1;
        block[12..16].fill(2);
        block[16] = 0b1010_0101;
        block[48] = 1 | (3 << 4);
        block[48 + 32] = 2 | (4 << 4);
        block[48 + 64] = 5 | (6 << 4);
        block[48 + 96] = 7 | (8 << 4);

        let mut deq = [0.0f32; QK_K];
        dequantize_q5_k(&block, &mut deq).expect("dequantize q5_k");
        assert_eq!(deq[0], 16.75);
        assert_eq!(deq[64], 18.0);
        assert_eq!(deq[160], 22.0);
        assert_eq!(deq[224], 24.0);

        let x = test_activations();
        assert!(approx_eq(
            vec_dot_f32(&deq, &x).unwrap(),
            vec_dot_q5_k_f32(&block, &x).unwrap(),
            1e-3
        ));

        let mut qx = [Q8KBlock::ZERO; 1];
        quantize_q8_k(&x, &mut qx).expect("quantize q8_k");
        let ref_q8k = vec_dot_f32(&deq, &dequant_q8_k_block(&qx[0])).unwrap();
        assert!(approx_eq(ref_q8k, vec_dot_q5_k_q8_k_raw(&block, &qx), 1e-3));
    }

    #[test]
    fn q6_k_decodes_and_matches_f32_and_q8_k_dots() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.25).to_le_bytes();
        block[208..210].copy_from_slice(&[d0, d1]);
        let scales: [i8; 16] = [2, -2, 3, 0, -1, 0, 4, 0, -3, 0, 1, 0, 2, 0, -4, 0];
        for (dst, &s) in block[192..208].iter_mut().zip(scales.iter()) {
            *dst = s.to_le_bytes()[0];
        }
        block[0] = 5 | (1 << 4);
        block[32] = 2 | (15 << 4);
        block[128] = 0b11_10_01_00;
        block[16] = 1;
        block[128 + 16] = 0b00_00_00_10;
        block[64] = 4;
        block[128 + 32] = 0b00_00_00_11;

        let mut deq = [0.0f32; QK_K];
        dequantize_q6_k(&block, &mut deq).expect("dequantize q6_k");
        assert_eq!(deq[0], -13.5);
        assert_eq!(deq[96], 31.0);
        assert_eq!(deq[128], -15.0);
        assert_eq!(deq[224], 32.0);

        let x = test_activations();
        assert!(approx_eq(
            vec_dot_f32(&deq, &x).unwrap(),
            vec_dot_q6_k_f32(&block, &x).unwrap(),
            1e-3
        ));

        let mut qx = [Q8KBlock::ZERO; 1];
        quantize_q8_k(&x, &mut qx).expect("quantize q8_k");
        let ref_q8k = vec_dot_f32(&deq, &dequant_q8_k_block(&qx[0])).unwrap();
        assert!(approx_eq(ref_q8k, vec_dot_q6_k_q8_k_raw(&block, &qx), 1e-3));
    }

    #[test]
    fn rejects_bad_k_quant_lengths() {
        let mut out = [0.0f32; QK_K];
        assert!(dequantize_q4_k(&[0u8; 10], &mut out).is_err());
        assert!(dequantize_q5_k(&[0u8; 10], &mut out).is_err());
        assert!(dequantize_q6_k(&[0u8; 10], &mut out).is_err());
        assert!(vec_dot_q4_k_f32(&[0u8; Q4_K_BLOCK_BYTES], &[0.0f32; 32]).is_err());
        assert!(quantize_q8_k(&[0.0f32; 32], &mut [Q8KBlock::ZERO; 1]).is_err());
    }
}
