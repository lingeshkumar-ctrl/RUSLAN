//! Safe, zero-dependency scalar GGML K-quant kernels (`Q4_K`, `Q5_K`, `Q6_K`).
//!
//! Covers the 256-element super-block layouts used by `Q4_K_S`, `Q4_K_M`,
//! `Q5_K_S`, `Q5_K_M`, and `Q6_K` GGUF models as the numerical reference before SIMD.

use infer_core::InferError;

use crate::quant::f16_to_f32;

/// Elements per GGML K-quant super-block (`QK_K`).
pub const QK_K: usize = 256;
/// Packed 6-bit scale/min byte count shared by `Q4_K` and `Q5_K`.
const K_SCALE_SIZE: usize = 12;

/// Serialized byte length of one `Q4_K` super-block (`f16 d`, `f16 dmin`, 12B scales, 128B qs).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Serialized byte length of one `Q5_K` super-block (`f16 d`, `f16 dmin`, 12B scales, 32B qh, 128B qs).
pub const Q5_K_BLOCK_BYTES: usize = 176;
/// Serialized byte length of one `Q6_K` super-block (128B ql, 64B qh, 16B i8 scales, `f16 d`).
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Extracts the 6-bit quantized `(scale, min)` pair for `sub_block` (`0..8`) in `Q4_K`/`Q5_K`.
#[inline]
fn decode_scale_min_k4(sub_block: usize, scales: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if sub_block < 4 {
        (scales[sub_block] & 0x3F, scales[sub_block + 4] & 0x3F)
    } else {
        let sc = (scales[sub_block + 4] & 0x0F) | ((scales[sub_block - 4] >> 6) << 4);
        let mn = (scales[sub_block + 4] >> 4) | ((scales[sub_block] >> 6) << 4);
        (sc, mn)
    }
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
        let scales: &[u8; K_SCALE_SIZE] = block[4..16]
            .try_into()
            .expect("Q4_K scales slice is 12 bytes");
        let qs = &block[16..144];

        for (chunk_idx, (q_chunk, out_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<64>().0.iter_mut())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (sc0, m0) = decode_scale_min_k4(is, scales);
            let (sc1, m1) = decode_scale_min_k4(is + 1, scales);
            let d0 = d * f32::from(sc0);
            let min0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);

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

    let mut sumf = 0.0f32;
    for (block, xv) in q_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16]
            .try_into()
            .expect("Q4_K scales slice is 12 bytes");
        let qs = &block[16..144];

        for (chunk_idx, (q_chunk, x_chunk)) in qs
            .as_chunks::<32>()
            .0
            .iter()
            .zip(xv.as_chunks::<64>().0.iter())
            .enumerate()
        {
            let is = chunk_idx * 2;
            let (sc0, m0) = decode_scale_min_k4(is, scales);
            let (sc1, m1) = decode_scale_min_k4(is + 1, scales);
            let d0 = d * f32::from(sc0);
            let min0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);

            let (x_lo, x_hi) = x_chunk.split_at(32);
            let mut qy0 = 0.0f32;
            let mut y0_sum = 0.0f32;
            let mut qy1 = 0.0f32;
            let mut y1_sum = 0.0f32;
            for ((&qb, &y0), &y1) in q_chunk.iter().zip(x_lo.iter()).zip(x_hi.iter()) {
                qy0 += f32::from(qb & 0x0F) * y0;
                y0_sum += y0;
                qy1 += f32::from(qb >> 4) * y1;
                y1_sum += y1;
            }
            sumf += (d0 * qy0 - min0 * y0_sum) + (d1 * qy1 - min1 * y1_sum);
        }
    }
    Ok(sumf)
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
        let scales: &[u8; K_SCALE_SIZE] = block[4..16]
            .try_into()
            .expect("Q5_K scales slice is 12 bytes");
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
            let (sc0, m0) = decode_scale_min_k4(is, scales);
            let (sc1, m1) = decode_scale_min_k4(is + 1, scales);
            let d0 = d * f32::from(sc0);
            let min0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let u1 = 1u8 << is;
            let u2 = 2u8 << is;

            let (out_lo, out_hi) = out_chunk.split_at_mut(32);
            for (((&qb, &hb), dst0), dst1) in ql
                .iter()
                .zip(qh.iter())
                .zip(out_lo.iter_mut())
                .zip(out_hi.iter_mut())
            {
                let q0 = (qb & 0x0F) + if (hb & u1) != 0 { 16 } else { 0 };
                let q1 = (qb >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
                *dst0 = d0 * f32::from(q0) - min0;
                *dst1 = d1 * f32::from(q1) - min1;
            }
        }
    }
    Ok(())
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

    let mut sumf = 0.0f32;
    for (block, xv) in q_blocks.iter().zip(x_blocks.iter()) {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let scales: &[u8; K_SCALE_SIZE] = block[4..16]
            .try_into()
            .expect("Q5_K scales slice is 12 bytes");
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
            let (sc0, m0) = decode_scale_min_k4(is, scales);
            let (sc1, m1) = decode_scale_min_k4(is + 1, scales);
            let d0 = d * f32::from(sc0);
            let min0 = dmin * f32::from(m0);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let u1 = 1u8 << is;
            let u2 = 2u8 << is;

            let (x_lo, x_hi) = x_chunk.split_at(32);
            let mut qy0 = 0.0f32;
            let mut y0_sum = 0.0f32;
            let mut qy1 = 0.0f32;
            let mut y1_sum = 0.0f32;
            for (((&qb, &hb), &y0), &y1) in
                ql.iter().zip(qh.iter()).zip(x_lo.iter()).zip(x_hi.iter())
            {
                let q0 = (qb & 0x0F) + if (hb & u1) != 0 { 16 } else { 0 };
                let q1 = (qb >> 4) + if (hb & u2) != 0 { 16 } else { 0 };
                qy0 += f32::from(q0) * y0;
                y0_sum += y0;
                qy1 += f32::from(q1) * y1;
                y1_sum += y1;
            }
            sumf += (d0 * qy0 - min0 * y0_sum) + (d1 * qy1 - min1 * y1_sum);
        }
    }
    Ok(sumf)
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

                let ql_l = &ql[off..off + 16];
                let ql_h = &ql[32 + off..48 + off];
                let qh_s = &qh[off..off + 16];

                for ((((((&q_low, &q_high), &h), o0), o1), o2), o3) in ql_l
                    .iter()
                    .zip(ql_h.iter())
                    .zip(qh_s.iter())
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
            let x0 = &x_half[0..32];
            let x1 = &x_half[32..64];
            let x2 = &x_half[64..96];
            let x3 = &x_half[96..128];

            for is in 0..2 {
                let off = is * 16;
                let d0 = d * f32::from(i8::from_le_bytes([sc[is]]));
                let d2 = d * f32::from(i8::from_le_bytes([sc[is + 2]]));
                let d4 = d * f32::from(i8::from_le_bytes([sc[is + 4]]));
                let d6 = d * f32::from(i8::from_le_bytes([sc[is + 6]]));

                let ql_l = &ql[off..off + 16];
                let ql_h = &ql[32 + off..48 + off];
                let qh_s = &qh[off..off + 16];

                let mut s0 = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s3 = 0.0f32;
                for ((((((&q_low, &q_high), &h), &v0), &v1), &v2), &v3) in ql_l
                    .iter()
                    .zip(ql_h.iter())
                    .zip(qh_s.iter())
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
                sumf += d0 * s0 + d2 * s1 + d4 * s2 + d6 * s3;
            }
        }
    }
    Ok(sumf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f32_to_f16, matvec_scalar, vec_dot_f32};
    use infer_core::gguf::GgmlType;

    fn test_activations() -> [f32; QK_K] {
        let mut x = [0.0f32; QK_K];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((i as f32) - 128.0) * 0.015;
        }
        x
    }

    fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn q4_k_decodes_low_and_high_scales_and_matches_dot() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.5).to_le_bytes();
        let [m0, m1] = f32_to_f16(0.25).to_le_bytes();
        block[0] = d0;
        block[1] = d1;
        block[2] = m0;
        block[3] = m1;

        // Sub-block 0: sc=1, m=2; top 2 bits feed sub-block 4 (sc += 32, m += 16).
        block[4] = 1 | (0b10 << 6);
        block[8] = 2 | (0b01 << 6);
        // Sub-block 1: sc=3, m=4; top 2 bits feed sub-block 5 (sc += 48, m += 32).
        block[5] = 3 | (0b11 << 6);
        block[9] = 4 | (0b10 << 6);
        // Sub-block 4 low nibbles: sc = 32 | 5 = 37, m = 16 | 6 = 22.
        block[12] = 5 | (6 << 4);
        // Sub-block 5 low nibbles: sc = 48 | 7 = 55, m = 32 | 8 = 40.
        block[13] = 7 | (8 << 4);

        // Chunk 0 byte 0 -> elem 0 (q=10) and elem 32 (q=3).
        block[16] = 10 | (3 << 4);
        // Chunk 2 byte 0 -> elem 128 (q=4) and elem 160 (q=2).
        block[16 + 64] = 4 | (2 << 4);

        let mut deq = [0.0f32; QK_K];
        dequantize_q4_k(&block, &mut deq).expect("dequantize q4_k");
        assert_eq!(deq[0], 0.5 * 1.0 * 10.0 - 0.25 * 2.0); // 4.5
        assert_eq!(deq[32], 0.5 * 3.0 * 3.0 - 0.25 * 4.0); // 3.5
        assert_eq!(deq[128], 0.5 * 37.0 * 4.0 - 0.25 * 22.0); // 68.5
        assert_eq!(deq[160], 0.5 * 55.0 * 2.0 - 0.25 * 40.0); // 45.0
        assert_eq!(deq[1], -0.5); // q=0, min=0.5

        let x = test_activations();
        let ref_dot = vec_dot_f32(&deq, &x).expect("ref dot");
        let got_dot = vec_dot_q4_k_f32(&block, &x).expect("q4_k dot");
        assert!(
            approx_eq(ref_dot, got_dot, 1e-3),
            "ref={ref_dot} got={got_dot}"
        );

        // matvec_scalar integration with 2 rows.
        let mut mat = [0u8; 2 * Q4_K_BLOCK_BYTES];
        mat[..Q4_K_BLOCK_BYTES].copy_from_slice(&block);
        mat[Q4_K_BLOCK_BYTES..].copy_from_slice(&block);
        let mut out = [0.0f32; 2];
        matvec_scalar(GgmlType::Q4K, &mat, 2, QK_K, &x, &mut out).expect("matvec q4_k");
        assert!(approx_eq(out[0], ref_dot, 1e-3));
        assert!(approx_eq(out[1], ref_dot, 1e-3));
    }

    #[test]
    fn q5_k_decodes_high_bits_across_all_four_chunks_and_matches_dot() {
        let mut block = [0u8; Q5_K_BLOCK_BYTES];
        let [d0, d1] = f32_to_f16(0.5).to_le_bytes();
        let [m0, m1] = f32_to_f16(0.25).to_le_bytes();
        block[0] = d0;
        block[1] = d1;
        block[2] = m0;
        block[3] = m1;

        // All 8 sub-blocks get scale=2 (d_eff = 1.0); sub-block 0 gets m=1 (min_eff = 0.25).
        block[4..8].fill(2);
        block[8] = 1;
        block[12..16].fill(2);

        // Bits set: 0 (chunk 0 lo), 2 (chunk 1 lo), 5 (chunk 2 hi), 7 (chunk 3 hi).
        block[16] = 0b1010_0101;
        block[48] = 1 | (3 << 4);
        block[48 + 32] = 2 | (4 << 4);
        block[48 + 64] = 5 | (6 << 4);
        block[48 + 96] = 7 | (8 << 4);

        let mut deq = [0.0f32; QK_K];
        dequantize_q5_k(&block, &mut deq).expect("dequantize q5_k");
        assert_eq!(deq[0], 16.75); // (1 + 16) * 1.0 - 0.25
        assert_eq!(deq[32], 3.0);
        assert_eq!(deq[64], 18.0); // 2 + 16
        assert_eq!(deq[96], 4.0);
        assert_eq!(deq[128], 5.0);
        assert_eq!(deq[160], 22.0); // 6 + 16
        assert_eq!(deq[192], 7.0);
        assert_eq!(deq[224], 24.0); // 8 + 16

        let x = test_activations();
        let ref_dot = vec_dot_f32(&deq, &x).expect("ref dot");
        let got_dot = vec_dot_q5_k_f32(&block, &x).expect("q5_k dot");
        assert!(
            approx_eq(ref_dot, got_dot, 1e-3),
            "ref={ref_dot} got={got_dot}"
        );
    }

    #[test]
    fn q6_k_decodes_both_halves_and_negative_scales_and_matches_dot() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        // d = 0.25 lives at the end of the Q6_K block (offset 208..210).
        let [d0, d1] = f32_to_f16(0.25).to_le_bytes();
        block[208] = d0;
        block[209] = d1;

        let scales: [i8; 16] = [2, -2, 3, 0, -1, 0, 4, 0, -3, 0, 1, 0, 2, 0, -4, 0];
        for (dst, &s) in block[192..208].iter_mut().zip(scales.iter()) {
            *dst = s.to_le_bytes()[0];
        }

        // Half 0, l = 0 (is = 0).
        block[0] = 5 | (1 << 4);
        block[32] = 2 | (15 << 4);
        block[128] = 0b11_10_01_00;
        // Half 0, l = 16 (is = 1).
        block[16] = 1;
        block[128 + 16] = 0b00_00_00_10;
        // Half 1, l = 0 (is = 0, global offset 128).
        block[64] = 4;
        block[128 + 32] = 0b00_00_00_11;

        let mut deq = [0.0f32; QK_K];
        dequantize_q6_k(&block, &mut deq).expect("dequantize q6_k");
        assert_eq!(deq[0], -13.5); // 0.25 * 2 * (5 - 32)
        assert_eq!(deq[32], -10.5); // 0.25 * 3 * (18 - 32)
        assert_eq!(deq[64], -0.25); // 0.25 * -1 * (33 - 32)
        assert_eq!(deq[96], 31.0); // 0.25 * 4 * (63 - 32)
        assert_eq!(deq[16], -0.5); // 0.25 * -2 * (33 - 32)
        assert_eq!(deq[128], -15.0); // 0.25 * -3 * (52 - 32)
        assert_eq!(deq[160], -8.0); // 0.25 * 1 * (0 - 32)
        assert_eq!(deq[192], -16.0); // 0.25 * 2 * (0 - 32)
        assert_eq!(deq[224], 32.0); // 0.25 * -4 * (0 - 32)

        let x = test_activations();
        let ref_dot = vec_dot_f32(&deq, &x).expect("ref dot");
        let got_dot = vec_dot_q6_k_f32(&block, &x).expect("q6_k dot");
        assert!(
            approx_eq(ref_dot, got_dot, 1e-3),
            "ref={ref_dot} got={got_dot}"
        );
    }

    #[test]
    fn rejects_bad_k_quant_lengths() {
        let mut out = [0.0f32; QK_K];
        assert!(matches!(
            dequantize_q4_k(&[0u8; 10], &mut out),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            dequantize_q5_k(&[0u8; 10], &mut out),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            dequantize_q6_k(&[0u8; 10], &mut out),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            vec_dot_q4_k_f32(&[0u8; Q4_K_BLOCK_BYTES], &[0.0f32; 32]),
            Err(InferError::InvalidFormat(_))
        ));
    }
}
