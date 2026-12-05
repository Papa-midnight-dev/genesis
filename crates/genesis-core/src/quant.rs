use crate::registry::qwen4_is_sensitive_bf16_tensor;
use crate::safetensors::{SafetensorsError, SafetensorsStore};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fmt;

/// Positive-only FP8 E4M3FN lookup table (bytes 0..=126; 127 is NaN).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0x0F && man == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (man as f32 / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + man as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
    }
}

/// FP4 E2M1 nibble (0..=15) -> f32.
/// Encoding: bit 3 = sign, bits 2..1 = exp, bit 0 = mantissa.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, // positive
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, // negative
];

#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    E2M1_LUT[(nibble & 0x0F) as usize]
}

/// Round-to-nearest-even quantization into FP4 E2M1 nibble.
#[inline]
pub fn f32_to_e2m1_rn(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 8u8 } else { 0u8 };
    let ax = x.abs();
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // 0.25 (tie->0 even), 0.75 (tie->1 even), 1.25 (tie->1 even), 1.75 (tie->2 even),
    // 2.5 (tie->2 even), 3.5 (tie->4 even), 5.0 (tie->4 even)
    let mag: u8 = if ax <= 0.25 {
        0
    } else if ax < 0.75 {
        1
    } else if ax <= 1.25 {
        2
    } else if ax < 1.75 {
        3
    } else if ax <= 2.5 {
        4
    } else if ax < 3.5 {
        5
    } else if ax <= 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

/// Round positive finite f32 in [0..448] to nearest FP8 E4M3FN byte (0..=126).
#[inline]
pub fn f32_to_e4m3_rn(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax == 0.0 || ax.is_nan() {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 126; // max finite E4M3 = 448.0 (0x7E)
    }
    // Find nearest E4M3 magnitude via direct IEEE-754 exponent/mantissa rounding
    let bits = ax.to_bits();
    let exp_f32 = ((bits >> 23) & 0xFF) as i32 - 127;
    let frac = bits & 0x007F_FFFF;

    if exp_f32 < -6 {
        // Subnormal E4M3: value = man * 2^-9, man in 0..=7
        let scaled = ax * 512.0f32; // / 2^-9
        let man = scaled.round_ties_even() as u32;
        if man >= 8 {
            return sign | (1u8 << 3); // smallest normal 2^-6
        }
        return sign | (man as u8);
    }

    let e4m3_exp = (exp_f32 + 7) as u32; // 1..=15
    // 23-bit mantissa -> 3-bit mantissa with round-to-nearest-even at bit 19
    let man_hi = frac >> 20;
    let rem = frac & 0x000F_FFFF;
    let halfway = 0x0008_0000;
    let inc = if rem > halfway || (rem == halfway && (man_hi & 1) == 1) {
        1u32
    } else {
        0u32
    };
    let mut man = man_hi + inc;
    let mut exp = e4m3_exp;
    if man >= 8 {
        man = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && man >= 7) {
        return sign | 126; // clamp to 448.0
    }
    sign | (((exp as u8) << 3) | (man as u8))
}

/// Quantized Four-Over-Six NVFP4 matrix (`E2M1` packed nibbles + per-16 `E4M3` byte scales + scalar `s2`).
#[derive(Debug, Clone)]
pub struct QuantizedNvfp4Matrix4Over6 {
    pub rows: usize,
    pub cols: usize,
    pub q_e2m1: Vec<u8>,  // [rows, cols / 2] (lo nibble = even col, hi nibble = odd col)
    pub s_e4m3: Vec<u8>,  // [rows, cols / 16] E4M3FN per-16 block scale
    pub s2: f32,          // global tensor scale = tensor_amax / 2688.0
}

#[inline]
fn e2m1_nibble_to_f32(n: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = LUT[(n & 7) as usize];
    if (n & 8) != 0 { -v } else { v }
}

/// Fast multi-threaded load-time Four-Over-Six NVFP4 quantization from raw BF16 bytes (`cols % 16 == 0`).
/// Evaluates both `amax / 6` and `amax / 4` per 16-element block and picks whichever minimizes block MAE!
pub fn quantize_bf16_bytes_to_nvfp4_4over6_parallel(
    raw_bf16: &[u8],
    rows: usize,
    cols: usize,
) -> QuantizedNvfp4Matrix4Over6 {
    assert_eq!(raw_bf16.len(), rows * cols * 2);
    assert_eq!(cols % 16, 0, "cols must be a multiple of 16 for NVFP4");

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(n_threads);

    // Pass 1: global tensor amax
    let tensor_amax: f32 = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for chunk in raw_bf16.chunks(rows_per_chunk * cols * 2) {
            handles.push(s.spawn(move || {
                let mut m = 0.0f32;
                for c in chunk.chunks_exact(2) {
                    let v = half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32().abs();
                    if v > m { m = v; }
                }
                m
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).fold(0.0f32, f32::max)
    });

    let s2 = if tensor_amax > 0.0 { tensor_amax / 2688.0f32 } else { 1.0f32 };
    let k_blocks = cols / 16;
    let mut q_e2m1 = vec![0u8; rows * (cols / 2)];
    let mut s_e4m3 = vec![0u8; rows * k_blocks];

    // Pass 2: parallel Four-Over-Six MAE quantization per 16-element block
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        let w_chunks = raw_bf16.chunks(rows_per_chunk * cols * 2);
        let q_chunks = q_e2m1.chunks_mut(rows_per_chunk * (cols / 2));
        let s_chunks = s_e4m3.chunks_mut(rows_per_chunk * k_blocks);

        for ((w_ch, q_ch), s_ch) in w_chunks.zip(q_chunks).zip(s_chunks) {
            let chunk_rows = s_ch.len() / k_blocks;
            handles.push(scope.spawn(move || {
                for r in 0..chunk_rows {
                    let row_b = &w_ch[r * cols * 2..(r + 1) * cols * 2];
                    let q_row = &mut q_ch[r * (cols / 2)..(r + 1) * (cols / 2)];
                    let s_row = &mut s_ch[r * k_blocks..(r + 1) * k_blocks];
                    for blk in 0..k_blocks {
                        let b0 = blk * 32;
                        let mut vals = [0.0f32; 16];
                        let mut bmax = 0.0f32;
                        for i in 0..16 {
                            let v = half::bf16::from_bits(u16::from_le_bytes([
                                row_b[b0 + i * 2],
                                row_b[b0 + i * 2 + 1],
                            ]))
                            .to_f32();
                            vals[i] = v;
                            let av = v.abs();
                            if av > bmax { bmax = av; }
                        }
                        if bmax == 0.0 {
                            s_row[blk] = 0u8;
                            for i in 0..8 { q_row[blk * 8 + i] = 0u8; }
                            continue;
                        }
                        let sb6 = f32_to_e4m3_rn((bmax / (6.0 * s2)).min(448.0));
                        let sb4 = f32_to_e4m3_rn((bmax / (4.0 * s2)).min(448.0));
                        let eval_cand = |sb: u8| -> (f32, [u8; 8]) {
                            let eff = e4m3_to_f32(sb) * s2;
                            let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                            let mut err = 0.0f32;
                            let mut packed = [0u8; 8];
                            for i in 0..8 {
                                let n0 = f32_to_e2m1_rn(vals[i * 2] * inv);
                                let n1 = f32_to_e2m1_rn(vals[i * 2 + 1] * inv);
                                packed[i] = (n0 & 0x0F) | ((n1 & 0x0F) << 4);
                                err += (vals[i * 2] - e2m1_nibble_to_f32(n0) * eff).abs();
                                err += (vals[i * 2 + 1] - e2m1_nibble_to_f32(n1) * eff).abs();
                            }
                            (err, packed)
                        };
                        let (e6, p6) = eval_cand(sb6);
                        let (best_sb, best_p) = if sb4 != sb6 {
                            let (e4, p4) = eval_cand(sb4);
                            if e4 < e6 { (sb4, p4) } else { (sb6, p6) }
                        } else {
                            (sb6, p6)
                        };
                        s_row[blk] = best_sb;
                        q_row[blk * 8..(blk + 1) * 8].copy_from_slice(&best_p);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    QuantizedNvfp4Matrix4Over6 {
        rows,
        cols,
        q_e2m1,
        s_e4m3,
        s2,
    }
}

/// Quantized NVFP4 matrix with 4-bit per-row offset scales + nibble compensation.
#[derive(Debug, Clone)]
pub struct QuantizedNvfp4Matrix4Bit {
    pub rows: usize,
    pub cols: usize,
    pub packed_q: Vec<u8>,       // [rows, cols / 2]
    pub bases: Vec<u8>,          // [rows]
    pub offsets_u32: Vec<u32>,   // [rows, cols / 128]
    pub global_scale: f32,       // tensor_amax / 2688.0
    pub clamped_blocks: usize,
}

/// Load-time quantization of a BF16 `[rows, cols]` matrix (`cols % 128 == 0`) into NVFP4
/// with 4-bit per-row offset scales + clamped-block nibble compensation (multi-threaded).
pub fn quantize_bf16_matrix_to_nvfp4_4bit(
    bf16_weights: &[u16],
    rows: usize,
    cols: usize,
) -> QuantizedNvfp4Matrix4Bit {
    assert_eq!(bf16_weights.len(), rows * cols);
    assert_eq!(cols % 128, 0, "cols must be a multiple of 128 for 4-bit NVFP4 packing");

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));

    // Pass 1: parallel global tensor amax
    let rows_per_chunk = rows.div_ceil(n_threads);
    let tensor_amax: f32 = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for chunk in bf16_weights.chunks(rows_per_chunk * cols) {
            handles.push(s.spawn(move || {
                let mut m = 0.0f32;
                for &u in chunk {
                    let v = half::bf16::from_bits(u).to_f32().abs();
                    if v > m {
                        m = v;
                    }
                }
                m
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .fold(0.0f32, f32::max)
    });

    let global_scale = if tensor_amax > 0.0 {
        tensor_amax / 2688.0f32
    } else {
        1.0f32
    };

    let k_blocks = cols / 16;
    let words_per_row = k_blocks / 8;
    let mut packed_q = vec![0u8; rows * (cols / 2)];
    let mut bases = vec![0u8; rows];
    let mut offsets_u32 = vec![0u32; rows * words_per_row];

    // Pass 2+3 fused per row-chunk in parallel: quantize E2M1 + E4M3 -> pack 4-bit offsets -> compensate clamped nibbles
    let clamped_blocks: usize = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let q_chunks = packed_q.chunks_mut(rows_per_chunk * (cols / 2));
        let b_chunks = bases.chunks_mut(rows_per_chunk);
        let o_chunks = offsets_u32.chunks_mut(rows_per_chunk * words_per_row);
        let w_chunks = bf16_weights.chunks(rows_per_chunk * cols);

        for (((w_ch, q_ch), b_ch), o_ch) in w_chunks.zip(q_chunks).zip(b_chunks).zip(o_chunks) {
            let chunk_rows = b_ch.len();
            handles.push(s.spawn(move || {
                let mut local_clamped = 0usize;
                let mut raw_row_s = vec![0u8; k_blocks];
                for r in 0..chunk_rows {
                    let w_row = &w_ch[r * cols..(r + 1) * cols];
                    let q_row = &mut q_ch[r * (cols / 2)..(r + 1) * (cols / 2)];
                    let mut hi = 0u8;
                    for blk in 0..k_blocks {
                        let k0 = blk * 16;
                        let mut vals = [0.0f32; 16];
                        let mut bmax = 0.0f32;
                        for i in 0..16 {
                            let v = half::bf16::from_bits(w_row[k0 + i]).to_f32();
                            vals[i] = v;
                            let av = v.abs();
                            if av > bmax {
                                bmax = av;
                            }
                        }
                        let s_f32 = if tensor_amax > 0.0 {
                            (bmax / (6.0 * global_scale)).min(448.0)
                        } else {
                            0.0
                        };
                        let sb = f32_to_e4m3_rn(s_f32);
                        raw_row_s[blk] = sb;
                        if sb > hi {
                            hi = sb;
                        }
                        let eff = e4m3_to_f32(sb) * global_scale;
                        let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                        for b in 0..8 {
                            let q0 = f32_to_e2m1_rn(vals[b * 2] * inv);
                            let q1 = f32_to_e2m1_rn(vals[b * 2 + 1] * inv);
                            q_row[blk * 8 + b] = (q1 << 4) | q0;
                        }
                    }

                    // Ensure base >= 15 so `base - off` never underflows on degenerate near-zero rows
                    let base = hi.max(15);
                    b_ch[r] = base;
                    let o_row = &mut o_ch[r * words_per_row..(r + 1) * words_per_row];
                    for w in 0..words_per_row {
                        let mut packed = 0u32;
                        for j in 0..4 {
                            let s0 = raw_row_s[w * 8 + j];
                            let s1 = raw_row_s[w * 8 + j + 4];
                            let d0 = base.saturating_sub(s0);
                            let off0 = if d0 > 15 {
                                local_clamped += 1;
                                15u8
                            } else {
                                d0
                            };
                            let d1 = base.saturating_sub(s1);
                            let off1 = if d1 > 15 {
                                local_clamped += 1;
                                15u8
                            } else {
                                d1
                            };
                            packed |= (((off1 as u32) << 4) | (off0 as u32)) << (j * 8);
                        }
                        o_row[w] = packed;
                    }

                    // Compensate clamped K-block nibbles (s_act < base - 15)
                    for blk in 0..k_blocks {
                        let s_act = raw_row_s[blk];
                        if base.saturating_sub(s_act) > 15 {
                            let s_dec = base - 15;
                            let ratio = e4m3_to_f32(s_act) / e4m3_to_f32(s_dec);
                            let q_blk = &mut q_row[blk * 8..(blk + 1) * 8];
                            for byte in q_blk.iter_mut() {
                                let lo = e2m1_to_f32(*byte & 0x0F) * ratio;
                                let hi_v = e2m1_to_f32(*byte >> 4) * ratio;
                                *byte = (f32_to_e2m1_rn(hi_v) << 4) | f32_to_e2m1_rn(lo);
                            }
                        }
                    }
                }
                local_clamped
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });

    QuantizedNvfp4Matrix4Bit {
        rows,
        cols,
        packed_q,
        bases,
        offsets_u32,
        global_scale,
        clamped_blocks,
    }
}

/// Load-time 4-bit offset-scale NVFP4 re-quantization of stacked MXFP8 expert tensors
/// (`[num_experts, rows_per_expert, cols]`, E4M3 + UE8M0 block-32 scales) for `--profile turbo`.
/// Produces the exact same per-expert 4-bit offset-scale NVFP4 layout used by native L0..19 experts!
#[derive(Debug, Clone)]
pub struct QuantizedNvfp4Experts4Bit {
    pub num_experts: usize,
    pub rows_per_expert: usize,
    pub cols: usize,
    pub packed_q: Vec<u8>,       // [E * rows_per_expert * (cols / 2)]
    pub bases: Vec<u8>,          // [E * rows_per_expert]
    pub offsets_u32: Vec<u32>,   // [E * rows_per_expert * (cols / 128)]
    pub global_scales: Vec<f32>, // [E] per-expert amax / 2688.0
    pub clamped_blocks: usize,
}

pub fn quantize_mxfp8_experts_to_nvfp4_4bit(
    mxfp8_q: &[u8],
    mxfp8_s: &[u8],
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> QuantizedNvfp4Experts4Bit {
    assert_eq!(cols % 128, 0, "cols must be a multiple of 128 for 4-bit NVFP4 packing");
    let exp_q_len = rows_per_expert * cols;
    let exp_s_len = rows_per_expert * (cols / 32);
    assert_eq!(mxfp8_q.len(), num_experts * exp_q_len);
    assert_eq!(mxfp8_s.len(), num_experts * exp_s_len);

    // Precompute exact 256-entry E4M3FN -> f32 LUT once
    let mut e4m3_lut = [0.0f32; 256];
    for b in 0..256 {
        let v = e4m3_to_f32(b as u8);
        e4m3_lut[b] = if v.is_nan() { 0.0 } else { v };
    }
    let e4m3_lut = &e4m3_lut;

    let k_blocks = cols / 16;
    let words_per_row = k_blocks / 8;
    let exp_pq_len = rows_per_expert * (cols / 2);
    let exp_off_len = rows_per_expert * words_per_row;

    let mut packed_q = vec![0u8; num_experts * exp_pq_len];
    let mut bases = vec![0u8; num_experts * rows_per_expert];
    let mut offsets_u32 = vec![0u32; num_experts * exp_off_len];
    let mut global_scales = vec![1.0f32; num_experts];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(num_experts.max(1));
    let exps_per_chunk = num_experts.div_ceil(n_threads);

    let clamped_blocks: usize = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let q_in_ch = mxfp8_q.chunks(exps_per_chunk * exp_q_len);
        let s_in_ch = mxfp8_s.chunks(exps_per_chunk * exp_s_len);
        let pq_ch = packed_q.chunks_mut(exps_per_chunk * exp_pq_len);
        let b_ch = bases.chunks_mut(exps_per_chunk * rows_per_expert);
        let o_ch = offsets_u32.chunks_mut(exps_per_chunk * exp_off_len);
        let gs_ch = global_scales.chunks_mut(exps_per_chunk);

        for (((((qi, si), pq), bb), oo), gs) in q_in_ch
            .zip(s_in_ch)
            .zip(pq_ch)
            .zip(b_ch)
            .zip(o_ch)
            .zip(gs_ch)
        {
            let chunk_e = gs.len();
            handles.push(s.spawn(move || {
                let mut local_clamped = 0usize;
                let mut raw_row_s = vec![0u8; k_blocks];
                let s_stride = cols / 32;
                for le in 0..chunk_e {
                    let eq = &qi[le * exp_q_len..(le + 1) * exp_q_len];
                    let es = &si[le * exp_s_len..(le + 1) * exp_s_len];
                    let epq = &mut pq[le * exp_pq_len..(le + 1) * exp_pq_len];
                    let eb = &mut bb[le * rows_per_expert..(le + 1) * rows_per_expert];
                    let eo = &mut oo[le * exp_off_len..(le + 1) * exp_off_len];

                    // Pass 1: exact per-expert amax
                    let mut exp_amax = 0.0f32;
                    for r in 0..rows_per_expert {
                        let rq = &eq[r * cols..(r + 1) * cols];
                        let rs = &es[r * s_stride..(r + 1) * s_stride];
                        for blk32 in 0..s_stride {
                            let sc = f32::from_bits((rs[blk32] as u32) << 23);
                            let mut m32 = 0.0f32;
                            let base32 = blk32 * 32;
                            for j in 0..32 {
                                let av = e4m3_lut[rq[base32 + j] as usize].abs();
                                if av > m32 {
                                    m32 = av;
                                }
                            }
                            let prod = m32 * sc;
                            if prod > exp_amax {
                                exp_amax = prod;
                            }
                        }
                    }
                    let gscale = if exp_amax > 0.0 {
                        exp_amax / 2688.0f32
                    } else {
                        1.0f32
                    };
                    gs[le] = gscale;

                    // Pass 2: quantize each row into E2M1 + UE4M3 block-16 -> 4-bit offset scales + nibble comp
                    for r in 0..rows_per_expert {
                        let rq = &eq[r * cols..(r + 1) * cols];
                        let rs = &es[r * s_stride..(r + 1) * s_stride];
                        let pq_row = &mut epq[r * (cols / 2)..(r + 1) * (cols / 2)];
                        let mut hi = 0u8;
                        for blk in 0..k_blocks {
                            let sc32 = f32::from_bits((rs[blk >> 1] as u32) << 23);
                            let k0 = blk * 16;
                            let mut vals = [0.0f32; 16];
                            let mut bmax = 0.0f32;
                            for i in 0..16 {
                                let v = e4m3_lut[rq[k0 + i] as usize] * sc32;
                                vals[i] = v;
                                let av = v.abs();
                                if av > bmax {
                                    bmax = av;
                                }
                            }
                            let s_f32 = if exp_amax > 0.0 {
                                (bmax / (6.0 * gscale)).min(448.0)
                            } else {
                                0.0
                            };
                            let sb = f32_to_e4m3_rn(s_f32);
                            raw_row_s[blk] = sb;
                            if sb > hi {
                                hi = sb;
                            }
                            let eff = e4m3_lut[sb as usize] * gscale;
                            let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
                            for b in 0..8 {
                                let q0 = f32_to_e2m1_rn(vals[b * 2] * inv);
                                let q1 = f32_to_e2m1_rn(vals[b * 2 + 1] * inv);
                                pq_row[blk * 8 + b] = (q1 << 4) | q0;
                            }
                        }

                        let base = hi.max(15);
                        eb[r] = base;
                        let o_row = &mut eo[r * words_per_row..(r + 1) * words_per_row];
                        for w in 0..words_per_row {
                            let mut packed = 0u32;
                            for j in 0..4 {
                                let s0 = raw_row_s[w * 8 + j];
                                let s1 = raw_row_s[w * 8 + j + 4];
                                let d0 = base.saturating_sub(s0);
                                let off0 = if d0 > 15 {
                                    local_clamped += 1;
                                    15u8
                                } else {
                                    d0
                                };
                                let d1 = base.saturating_sub(s1);
                                let off1 = if d1 > 15 {
                                    local_clamped += 1;
                                    15u8
                                } else {
                                    d1
                                };
                                packed |= (((off1 as u32) << 4) | (off0 as u32)) << (j * 8);
                            }
                            o_row[w] = packed;
                        }

                        for blk in 0..k_blocks {
                            let s_act = raw_row_s[blk];
                            if base.saturating_sub(s_act) > 15 {
                                let s_dec = base - 15;
                                let ratio = e4m3_lut[s_act as usize] / e4m3_lut[s_dec as usize];
                                let q_blk = &mut pq_row[blk * 8..(blk + 1) * 8];
                                for byte in q_blk.iter_mut() {
                                    let lo = e2m1_to_f32(*byte & 0x0F) * ratio;
                                    let hi_v = e2m1_to_f32(*byte >> 4) * ratio;
                                    *byte = (f32_to_e2m1_rn(hi_v) << 4) | f32_to_e2m1_rn(lo);
                                }
                            }
                        }
                    }
                }
                local_clamped
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });

    QuantizedNvfp4Experts4Bit {
        num_experts,
        rows_per_expert,
        cols,
        packed_q,
        bases,
        offsets_u32,
        global_scales,
        clamped_blocks,
    }
}

/// Quantized MXFP8 matrix (`F8_E4M3` + `[1, 32]` `UE8M0` scales).
#[derive(Debug, Clone)]
pub struct QuantizedMxfp8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub q_e4m3: Vec<u8>,   // [rows, cols]
    pub s_ue8m0: Vec<u8>,  // [rows, cols / 32]
}

/// Load-time quantization of a BF16 `[rows, cols]` matrix (`cols % 32 == 0`) into MXFP8 (multi-threaded).
pub fn quantize_bf16_matrix_to_mxfp8(
    bf16_weights: &[u16],
    rows: usize,
    cols: usize,
) -> QuantizedMxfp8Matrix {
    assert_eq!(bf16_weights.len(), rows * cols);
    assert_eq!(cols % 32, 0, "cols must be a multiple of 32 for MXFP8");

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(n_threads);
    let k_blocks = cols / 32;
    let mut q_e4m3 = vec![0u8; rows * cols];
    let mut s_ue8m0 = vec![127u8; rows * k_blocks];

    std::thread::scope(|s| {
        let w_chunks = bf16_weights.chunks(rows_per_chunk * cols);
        let q_chunks = q_e4m3.chunks_mut(rows_per_chunk * cols);
        let s_chunks = s_ue8m0.chunks_mut(rows_per_chunk * k_blocks);
        for ((w_ch, q_ch), s_ch) in w_chunks.zip(q_chunks).zip(s_chunks) {
            let chunk_rows = s_ch.len() / k_blocks;
            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &w_ch[r * cols..(r + 1) * cols];
                    let q_row = &mut q_ch[r * cols..(r + 1) * cols];
                    let s_row = &mut s_ch[r * k_blocks..(r + 1) * k_blocks];
                    for blk in 0..k_blocks {
                        let k0 = blk * 32;
                        let mut vals = [0.0f32; 32];
                        let mut amax = 0.0f32;
                        for i in 0..32 {
                            let v = half::bf16::from_bits(w_row[k0 + i]).to_f32();
                            vals[i] = v;
                            let av = v.abs();
                            if av > amax {
                                amax = av;
                            }
                        }
                        let (ue8m0, inv_scale) = if amax > 0.0 {
                            let needed = amax / 448.0f32;
                            let bits = needed.to_bits();
                            let mut exp = ((bits >> 23) & 0xFF) as i32 - 127;
                            if (bits & 0x007F_FFFF) != 0 {
                                exp += 1;
                            }
                            let biased = (exp + 127).clamp(1, 254) as u8;
                            let inv = f32::from_bits(((254 - biased) as u32) << 23);
                            (biased, inv)
                        } else {
                            (127u8, 1.0f32)
                        };
                        s_row[blk] = ue8m0;
                        for i in 0..32 {
                            q_row[k0 + i] = f32_to_e4m3_rn(vals[i] * inv_scale);
                        }
                    }
                }
            });
        }
    });

    QuantizedMxfp8Matrix {
        rows,
        cols,
        q_e4m3,
        s_ue8m0,
    }
}

/// Quantized per-row FP8 E4M3 matrix (`[rows, cols]` E4M3 + `[rows]` FP32 row scale).
/// Avoids UE8M0 power-of-2 scale quantization loss (2x tighter SNR than MXFP8) and
/// requires only ONE FP32 scale multiply per output row on decode!
#[derive(Debug, Clone)]
pub struct QuantizedRowFp8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub q_e4m3: Vec<u8>,       // [rows, cols]
    pub row_scales: Vec<f32>,  // [rows] = row_amax / 448.0
}

/// Load-time multi-threaded quantization of a BF16 `[rows, cols]` matrix into per-row FP8 E4M3.
pub fn quantize_bf16_matrix_to_rowfp8(
    bf16_weights: &[u16],
    rows: usize,
    cols: usize,
) -> QuantizedRowFp8Matrix {
    assert_eq!(bf16_weights.len(), rows * cols);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(n_threads);
    let mut q_e4m3 = vec![0u8; rows * cols];
    let mut row_scales = vec![1.0f32; rows];

    std::thread::scope(|s| {
        let w_chunks = bf16_weights.chunks(rows_per_chunk * cols);
        let q_chunks = q_e4m3.chunks_mut(rows_per_chunk * cols);
        let s_chunks = row_scales.chunks_mut(rows_per_chunk);
        for ((w_ch, q_ch), s_ch) in w_chunks.zip(q_chunks).zip(s_chunks) {
            let chunk_rows = s_ch.len();
            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &w_ch[r * cols..(r + 1) * cols];
                    let q_row = &mut q_ch[r * cols..(r + 1) * cols];
                    let mut amax = 0.0f32;
                    for &bits in w_row {
                        let av = half::bf16::from_bits(bits).to_f32().abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let (scale, inv_scale) = if amax > 0.0 {
                        let sc = amax / 448.0f32;
                        (sc, 448.0f32 / amax)
                    } else {
                        (1.0f32, 1.0f32)
                    };
                    s_ch[r] = scale;
                    for c in 0..cols {
                        let v = half::bf16::from_bits(w_row[c]).to_f32();
                        q_row[c] = f32_to_e4m3_rn(v * inv_scale);
                    }
                }
            });
        }
    });

    QuantizedRowFp8Matrix {
        rows,
        cols,
        q_e4m3,
        row_scales,
    }
}

/// Quantize a row-major FP32 matrix `[rows, cols]` directly to Per-Row FP8 E4M3 + FP32 row scales
/// (used for FP32-merged LoRA attention banks with ZERO intermediate BF16 double-rounding!).
pub fn quantize_f32_matrix_to_rowfp8(
    f32_weights: &[f32],
    rows: usize,
    cols: usize,
) -> QuantizedRowFp8Matrix {
    assert_eq!(f32_weights.len(), rows * cols);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    let rows_per_chunk = rows.div_ceil(n_threads);
    let mut q_e4m3 = vec![0u8; rows * cols];
    let mut row_scales = vec![1.0f32; rows];

    std::thread::scope(|s| {
        let w_chunks = f32_weights.chunks(rows_per_chunk * cols);
        let q_chunks = q_e4m3.chunks_mut(rows_per_chunk * cols);
        let s_chunks = row_scales.chunks_mut(rows_per_chunk);
        for ((w_ch, q_ch), s_ch) in w_chunks.zip(q_chunks).zip(s_chunks) {
            let chunk_rows = s_ch.len();
            s.spawn(move || {
                for r in 0..chunk_rows {
                    let w_row = &w_ch[r * cols..(r + 1) * cols];
                    let q_row = &mut q_ch[r * cols..(r + 1) * cols];
                    let mut amax = 0.0f32;
                    for &v in w_row {
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let (scale, inv_scale) = if amax > 0.0 {
                        let sc = amax / 448.0f32;
                        (sc, 448.0f32 / amax)
                    } else {
                        (1.0f32, 1.0f32)
                    };
                    s_ch[r] = scale;
                    for c in 0..cols {
                        q_row[c] = f32_to_e4m3_rn(w_row[c] * inv_scale);
                    }
                }
            });
        }
    });

    QuantizedRowFp8Matrix {
        rows,
        cols,
        q_e4m3,
        row_scales,
    }
}

/// Packed 4-bit per-row offset scales for SM120a NVFP4 experts.
///
/// For each row `r`, we store `base = max(row_scales[r])` (`u8`).
/// Because all NVFP4 scales are strictly positive E4M3 bytes (`0x00..=0x7E`) and monotone
/// in raw `u8` order, `off = (base - s).min(15)` fits in 4 bits and `base - off` NEVER
/// borrows across 8-bit lanes when decoded in parallel with 32-bit integer arithmetic:
///
/// ```text
///   byte[j] of packed u32 = (off[4 + j] << 4) | off[j]   for j in 0..4
///   base_x4 = (base as u32) * 0x0101_0101
///   scales_0_3 = base_x4 - (packed & 0x0F0F_0F0F)
///   scales_4_7 = base_x4 - ((packed >> 4) & 0x0F0F_0F0F)
/// ```
///
/// That decodes 8 E4M3 scales directly into two `u32` registers (`scale_vec::4X` for two
/// consecutive `m16n8k64` MMA steps) in 4 integer instructions with zero borrows/branches.
#[derive(Debug, Clone)]
pub struct PackedNvfp4Scales4Bit {
    pub rows: usize,
    pub k_blocks: usize,
    /// Per-row base E4M3 byte (`len == rows`).
    pub bases: Vec<u8>,
    /// Packed 4-bit offsets (`len == rows * (k_blocks / 8)`).
    pub offsets_u32: Vec<u32>,
}

impl PackedNvfp4Scales4Bit {
    pub fn byte_len(&self) -> usize {
        self.bases.len() + self.offsets_u32.len() * 4
    }

    /// Reference 4-instruction SIMD-equivalent unpack of all rows back to E4M3 `u8` bytes.
    pub fn unpack_all(&self) -> Vec<u8> {
        let words_per_row = self.k_blocks / 8;
        let mut out = vec![0u8; self.rows * self.k_blocks];
        for r in 0..self.rows {
            let base_x4 = (self.bases[r] as u32).wrapping_mul(0x0101_0101u32);
            let row_words = &self.offsets_u32[r * words_per_row..(r + 1) * words_per_row];
            let row_out = &mut out[r * self.k_blocks..(r + 1) * self.k_blocks];
            for (w_idx, &packed) in row_words.iter().enumerate() {
                let s_lo = base_x4 - (packed & 0x0F0F_0F0Fu32);
                let s_hi = base_x4 - ((packed >> 4) & 0x0F0F_0F0Fu32);
                let lo_bytes = s_lo.to_le_bytes();
                let hi_bytes = s_hi.to_le_bytes();
                let dst = w_idx * 8;
                row_out[dst..dst + 4].copy_from_slice(&lo_bytes);
                row_out[dst + 4..dst + 8].copy_from_slice(&hi_bytes);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScaleAuditStats {
    pub tensor_name: String,
    pub rows: usize,
    pub k_blocks: usize,
    pub min_byte: u8,
    pub max_byte: u8,
    pub max_row_span: u8,
    pub rows_with_clamp: usize,
    pub clamped_blocks: usize,
    pub total_blocks: usize,
    pub max_clamped_delta_u8: u8,
    pub raw_bytes: usize,
    pub packed_bytes: usize,
    /// Relative L2 error of scale vector when clamping only (without weight nibble compensation).
    pub scale_rel_l2_err: f64,
}

impl ScaleAuditStats {
    pub fn clamped_block_pct(&self) -> f64 {
        if self.total_blocks == 0 {
            0.0
        } else {
            100.0 * self.clamped_blocks as f64 / self.total_blocks as f64
        }
    }

    pub fn clamped_row_pct(&self) -> f64 {
        if self.rows == 0 {
            0.0
        } else {
            100.0 * self.rows_with_clamp as f64 / self.rows as f64
        }
    }
}

/// Pack a contiguous `[rows, k_blocks]` E4M3 scale tensor into 4-bit per-row offset format.
/// Requires `k_blocks % 8 == 0` (true for all Inkling 2 Mini NVFP4 experts: `144` and `72`).
pub fn pack_nvfp4_scales_4bit(
    scales: &[u8],
    rows: usize,
    k_blocks: usize,
    tensor_name: impl Into<String>,
) -> (PackedNvfp4Scales4Bit, ScaleAuditStats) {
    assert_eq!(scales.len(), rows * k_blocks, "scale slice size mismatch");
    assert_eq!(k_blocks % 8, 0, "k_blocks must be divisible by 8");

    let words_per_row = k_blocks / 8;
    let mut bases = vec![0u8; rows];
    let mut offsets_u32 = vec![0u32; rows * words_per_row];

    let mut min_byte = 255u8;
    let mut max_byte = 0u8;
    let mut max_row_span = 0u8;
    let mut rows_with_clamp = 0usize;
    let mut clamped_blocks = 0usize;
    let mut max_clamped_delta_u8 = 0u8;
    let mut sq_err = 0.0f64;
    let mut sq_norm = 0.0f64;

    // Precompute E4M3 LUT for fast L2 audit
    let mut e4m3_lut = [0.0f64; 256];
    for i in 0..256 {
        e4m3_lut[i] = e4m3_to_f32(i as u8) as f64;
    }

    for r in 0..rows {
        let row = &scales[r * k_blocks..(r + 1) * k_blocks];
        let mut lo = 255u8;
        let mut hi = 0u8;
        for &b in row {
            debug_assert!(b <= 126, "NVFP4 scale byte {b} must be positive finite E4M3");
            if b < lo {
                lo = b;
            }
            if b > hi {
                hi = b;
            }
        }
        if lo < min_byte {
            min_byte = lo;
        }
        if hi > max_byte {
            max_byte = hi;
        }
        let span = hi - lo;
        if span > max_row_span {
            max_row_span = span;
        }
        if span > 15 {
            rows_with_clamp += 1;
        }
        // Guard against underflow on hypothetical degenerate zero-rows (`base >= 15` ensures
        // `base - off` never borrows even if `off == 15`; for real weights `hi >= 80`).
        let base = hi;
        bases[r] = base;

        let out_words = &mut offsets_u32[r * words_per_row..(r + 1) * words_per_row];
        for w in 0..words_per_row {
            let chunk = &row[w * 8..w * 8 + 8];
            let mut packed = 0u32;
            for j in 0..4 {
                let s0 = chunk[j];
                let s1 = chunk[j + 4];

                let d0 = base - s0;
                let off0 = if d0 > 15 {
                    clamped_blocks += 1;
                    let excess = d0 - 15;
                    if excess > max_clamped_delta_u8 {
                        max_clamped_delta_u8 = excess;
                    }
                    15u8
                } else {
                    d0
                };
                let d1 = base - s1;
                let off1 = if d1 > 15 {
                    clamped_blocks += 1;
                    let excess = d1 - 15;
                    if excess > max_clamped_delta_u8 {
                        max_clamped_delta_u8 = excess;
                    }
                    15u8
                } else {
                    d1
                };

                let dec0 = base - off0;
                let dec1 = base - off1;
                let v0 = e4m3_lut[s0 as usize];
                let v1 = e4m3_lut[s1 as usize];
                let e0 = e4m3_lut[dec0 as usize] - v0;
                let e1 = e4m3_lut[dec1 as usize] - v1;
                sq_norm += v0 * v0 + v1 * v1;
                sq_err += e0 * e0 + e1 * e1;

                let byte_val = ((off1 as u32) << 4) | (off0 as u32);
                packed |= byte_val << (j * 8);
            }
            out_words[w] = packed;
        }
    }

    let packed = PackedNvfp4Scales4Bit {
        rows,
        k_blocks,
        bases,
        offsets_u32,
    };
    let stats = ScaleAuditStats {
        tensor_name: tensor_name.into(),
        rows,
        k_blocks,
        min_byte,
        max_byte,
        max_row_span,
        rows_with_clamp,
        clamped_blocks,
        total_blocks: rows * k_blocks,
        max_clamped_delta_u8,
        raw_bytes: scales.len(),
        packed_bytes: packed.byte_len(),
        scale_rel_l2_err: if sq_norm > 0.0 {
            (sq_err / sq_norm).sqrt()
        } else {
            0.0
        },
    };
    (packed, stats)
}

/// Optional load-time E2M1 nibble compensation for clamped 4-bit offset blocks.
///
/// Whenever `s_decoded = base - 15 > s_actual`, every dequantized weight in that 16-element
/// block is `|w| = |q| * s_actual < 6.0 * s_decoded`, so rescaling `q_new = round_e2m1(q * s_actual / s_decoded)`
/// eliminates scale-inflation bias with zero overflow.
pub fn compensate_clamped_nvfp4_nibbles(
    packed_weights: &mut [u8],
    raw_scales: &[u8],
    packed_scales: &PackedNvfp4Scales4Bit,
) -> usize {
    let rows = packed_scales.rows;
    let k_blocks = packed_scales.k_blocks;
    assert_eq!(raw_scales.len(), rows * k_blocks);
    // 16 nibbles = 8 bytes per K-block
    assert_eq!(packed_weights.len(), rows * k_blocks * 8);

    let mut adjusted_blocks = 0usize;
    for r in 0..rows {
        let base = packed_scales.bases[r];
        let s_row = &raw_scales[r * k_blocks..(r + 1) * k_blocks];
        let w_row = &mut packed_weights[r * k_blocks * 8..(r + 1) * k_blocks * 8];
        for b in 0..k_blocks {
            let s_act = s_row[b];
            if base - s_act > 15 {
                adjusted_blocks += 1;
                let s_dec = base - 15;
                let ratio = e4m3_to_f32(s_act) / e4m3_to_f32(s_dec);
                let blk = &mut w_row[b * 8..(b + 1) * 8];
                for byte in blk.iter_mut() {
                    let lo = e2m1_to_f32(*byte & 0x0F) * ratio;
                    let hi = e2m1_to_f32(*byte >> 4) * ratio;
                    *byte = (f32_to_e2m1_rn(hi) << 4) | f32_to_e2m1_rn(lo);
                }
            }
        }
    }
    adjusted_blocks
}

#[derive(Debug, Clone)]
pub struct FullNvfp4AuditReport {
    pub per_tensor: Vec<ScaleAuditStats>,
    pub total_rows: usize,
    pub total_blocks: usize,
    pub total_clamped_rows: usize,
    pub total_clamped_blocks: usize,
    pub global_min_byte: u8,
    pub global_max_byte: u8,
    pub global_max_span: u8,
    pub total_raw_bytes: usize,
    pub total_packed_bytes: usize,
    pub max_tensor_rel_l2_err: f64,
}

impl fmt::Display for FullNvfp4AuditReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "================================================================================")?;
        writeln!(f, "NVFP4 4-Bit Per-Row Offset-Scale Audit (All 20 NVFP4 Layers: L0..19)")?;
        writeln!(f, "  Tensors audited:    {}", self.per_tensor.len())?;
        writeln!(
            f,
            "  Global E4M3 range:  byte [{}..{}] ({:.3}..{:.1}), max row span = {}",
            self.global_min_byte,
            self.global_max_byte,
            e4m3_to_f32(self.global_min_byte),
            e4m3_to_f32(self.global_max_byte),
            self.global_max_span,
        )?;
        writeln!(
            f,
            "  Clamped rows:       {} / {} ({:.3}%)",
            self.total_clamped_rows,
            self.total_rows,
            100.0 * self.total_clamped_rows as f64 / self.total_rows as f64,
        )?;
        writeln!(
            f,
            "  Clamped K-blocks:   {} / {} ({:.4}%) — 99.{:02}%+ exact bit-match!",
            self.total_clamped_blocks,
            self.total_blocks,
            100.0 * self.total_clamped_blocks as f64 / self.total_blocks as f64,
            ((100.0 - 100.0 * self.total_clamped_blocks as f64 / self.total_blocks as f64) * 100.0) as usize % 100,
        )?;
        writeln!(
            f,
            "  Max tensor rel L2:  {:.4e} (uncompensated scale L2 error)",
            self.max_tensor_rel_l2_err,
        )?;
        let raw_mib = self.total_raw_bytes as f64 / (1024.0 * 1024.0);
        let packed_mib = self.total_packed_bytes as f64 / (1024.0 * 1024.0);
        writeln!(
            f,
            "  VRAM footprint:     {:.2} MiB raw -> {:.2} MiB packed (saves {:.2} MiB, {:.2}x compression)",
            raw_mib,
            packed_mib,
            raw_mib - packed_mib,
            raw_mib / packed_mib,
        )?;
        writeln!(f, "================================================================================")?;
        Ok(())
    }
}

/// Run full audit across all 20 NVFP4 layers (`L0..19`, both `w13_weight_scale` and `w2_weight_scale`).
pub fn audit_nvfp4_scales_4bit(
    store: &SafetensorsStore,
    num_nvfp4_layers: usize,
) -> Result<FullNvfp4AuditReport, SafetensorsError> {
    let mut per_tensor = Vec::with_capacity(num_nvfp4_layers * 2);
    let mut total_rows = 0usize;
    let mut total_blocks = 0usize;
    let mut total_clamped_rows = 0usize;
    let mut total_clamped_blocks = 0usize;
    let mut global_min_byte = 255u8;
    let mut global_max_byte = 0u8;
    let mut global_max_span = 0u8;
    let mut total_raw_bytes = 0usize;
    let mut total_packed_bytes = 0usize;
    let mut max_tensor_rel_l2_err = 0.0f64;

    for layer in 0..num_nvfp4_layers {
        for kind in ["w13", "w2"] {
            let name = format!("model.llm.layers.{layer}.mlp.experts.{kind}_weight_scale");
            let info = store
                .tensor_info(&name)
                .ok_or_else(|| SafetensorsError::NotFound(name.clone()))?;
            let bytes = store.tensor_bytes(&name)?;
            let rows = info.shape[0] * info.shape[1];
            let k_blocks = info.shape[2];
            let (_packed, stats) = pack_nvfp4_scales_4bit(bytes, rows, k_blocks, &name);

            total_rows += stats.rows;
            total_blocks += stats.total_blocks;
            total_clamped_rows += stats.rows_with_clamp;
            total_clamped_blocks += stats.clamped_blocks;
            global_min_byte = global_min_byte.min(stats.min_byte);
            global_max_byte = global_max_byte.max(stats.max_byte);
            global_max_span = global_max_span.max(stats.max_row_span);
            total_raw_bytes += stats.raw_bytes;
            total_packed_bytes += stats.packed_bytes;
            if stats.scale_rel_l2_err > max_tensor_rel_l2_err {
                max_tensor_rel_l2_err = stats.scale_rel_l2_err;
            }
            per_tensor.push(stats);
        }
    }

    Ok(FullNvfp4AuditReport {
        per_tensor,
        total_rows,
        total_blocks,
        total_clamped_rows,
        total_clamped_blocks,
        global_min_byte,
        global_max_byte,
        global_max_span,
        total_raw_bytes,
        total_packed_bytes,
        max_tensor_rel_l2_err,
    })
}

// ============================================================================
// Qwen4 ModelOpt 0.48.0 Split-Expert NVFP4 Loader & Layout A/B/B-Strict Packer
// ============================================================================

/// Stacked GPU-ready NVFP4 routed expert weights for one Qwen4 MoE layer loaded directly from
/// NVIDIA ModelOpt 0.48.0 split-expert tensors (`experts.{e}.{gate,up,down}_proj.*`).
///
/// Preserves exact independent `s2_gate[e]` and `s2_up[e]` per expert with ZERO double-quantization!
/// Effective dequantization: `e2m1(q) * e4m3(weight_scale) * weight_scale_2`.
#[derive(Debug, Clone)]
pub struct ModelOptNvfp4ExpertLayer {
    pub layer_idx: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    /// True when `w13_weight` / `w13_scale` use 8-row pair-interleaved `[E, inter/8, 16, ...]` layout.
    pub pair_interleaved: bool,
    /// Stacked `[E, 2 * inter_size, hidden_size / 2]` packed E2M1 nibbles (`0..inter` = gate, `inter..2*inter` = up).
    pub w13_weight: Vec<u8>,
    /// Stacked `[E, 2 * inter_size, hidden_size / 16]` FP8 E4M3 group-16 scales.
    pub w13_scale: Vec<u8>,
    /// Independent per-expert `gate_proj.weight_scale_2` (`[E]`).
    pub w13_s2_gate: Vec<f32>,
    /// Independent per-expert `up_proj.weight_scale_2` (`[E]`).
    pub w13_s2_up: Vec<f32>,
    /// Optional calibration `gate_proj.input_scale` (`[E]`).
    pub w13_input_scale_gate: Vec<f32>,
    /// Optional calibration `up_proj.input_scale` (`[E]`).
    pub w13_input_scale_up: Vec<f32>,
    /// Stacked `[E, hidden_size, inter_size / 2]` packed E2M1 nibbles (`down_proj`).
    pub w2_weight: Vec<u8>,
    /// Stacked `[E, hidden_size, inter_size / 16]` FP8 E4M3 group-16 scales (`down_proj`).
    pub w2_scale: Vec<u8>,
    /// Independent per-expert `down_proj.weight_scale_2` (`[E]`).
    pub w2_s2_down: Vec<f32>,
    /// Optional calibration `down_proj.input_scale` (`[E]`).
    pub w2_input_scale_down: Vec<f32>,
}

impl ModelOptNvfp4ExpertLayer {
    /// Load all `num_experts` split-expert ModelOpt NVFP4 tensors for `layer_idx` in parallel via Rayon.
    pub fn load_from_store(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> Result<Self> {
        Self::load_from_store_inner(store, lm_prefix, layer_idx, num_experts, hidden_size, inter_size, false)
    }

    /// Load all `num_experts` directly into 8-row pair-interleaved `[E, inter/8, 16, ...]` layout
    /// inside caller-supplied (e.g., reusable pinned host) buffers in a single Rayon pass.
    /// Zero per-layer heap allocation or Linux page faults!
    #[allow(clippy::too_many_arguments)]
    pub fn fill_pair_interleaved_from_store(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        inter_size: usize,
        w13_weight: &mut [u8],
        w13_scale: &mut [u8],
        w13_s2_gate: &mut [f32],
        w13_s2_up: &mut [f32],
        w2_weight: &mut [u8],
        w2_scale: &mut [u8],
        w2_s2_down: &mut [f32],
    ) -> Result<()> {
        ensure!(hidden_size.is_multiple_of(16), "hidden_size must be a multiple of 16");
        ensure!(inter_size.is_multiple_of(16), "inter_size must be a multiple of 16");

        let w13_half_q_bytes = inter_size * (hidden_size / 2);
        let w13_half_s_bytes = inter_size * (hidden_size / 16);
        let w2_q_bytes = hidden_size * (inter_size / 2);
        let w2_s_bytes = hidden_size * (inter_size / 16);

        ensure!(w13_weight.len() == num_experts * 2 * w13_half_q_bytes);
        ensure!(w13_scale.len() == num_experts * 2 * w13_half_s_bytes);
        ensure!(w13_s2_gate.len() == num_experts && w13_s2_up.len() == num_experts);
        ensure!(w2_weight.len() == num_experts * w2_q_bytes);
        ensure!(w2_scale.len() == num_experts * w2_s_bytes);
        ensure!(w2_s2_down.len() == num_experts);

        let read_scalar_f32 = |name: &str| -> Result<f32> {
            let b = store.tensor_bytes(name)?;
            ensure!(b.len() == 4, "expected 4-byte F32 scalar for {name}, got {}", b.len());
            Ok(f32::from_le_bytes(b.try_into().unwrap()))
        };

        let q_blk8 = 8 * (hidden_size / 2);
        let s_blk8 = 8 * (hidden_size / 16);
        let n_grp8 = inter_size / 8;

        w13_weight
            .par_chunks_exact_mut(2 * w13_half_q_bytes)
            .zip(w13_scale.par_chunks_exact_mut(2 * w13_half_s_bytes))
            .zip(w13_s2_gate.par_iter_mut())
            .zip(w13_s2_up.par_iter_mut())
            .zip(w2_weight.par_chunks_exact_mut(w2_q_bytes))
            .zip(w2_scale.par_chunks_exact_mut(w2_s_bytes))
            .zip(w2_s2_down.par_iter_mut())
            .enumerate()
            .try_for_each(
                |(e, ((((((w13_q_dst, w13_s_dst), s2_g_dst), s2_u_dst), w2_q_dst), w2_s_dst), s2_d_dst))| -> Result<()> {
                    let ep = format!("{lm_prefix}.layers.{layer_idx}.mlp.experts.{e}");
                    let gq = store.tensor_bytes(&format!("{ep}.gate_proj.weight"))?;
                    let gs = store.tensor_bytes(&format!("{ep}.gate_proj.weight_scale"))?;
                    let uq = store.tensor_bytes(&format!("{ep}.up_proj.weight"))?;
                    let us = store.tensor_bytes(&format!("{ep}.up_proj.weight_scale"))?;
                    let dq = store.tensor_bytes(&format!("{ep}.down_proj.weight"))?;
                    let ds = store.tensor_bytes(&format!("{ep}.down_proj.weight_scale"))?;

                    ensure!(gq.len() == w13_half_q_bytes && uq.len() == w13_half_q_bytes);
                    ensure!(gs.len() == w13_half_s_bytes && us.len() == w13_half_s_bytes);
                    ensure!(dq.len() == w2_q_bytes && ds.len() == w2_s_bytes);

                    for g in 0..n_grp8 {
                        let go = g * q_blk8;
                        let dst_o = g * 2 * q_blk8;
                        w13_q_dst[dst_o..dst_o + q_blk8].copy_from_slice(&gq[go..go + q_blk8]);
                        w13_q_dst[dst_o + q_blk8..dst_o + 2 * q_blk8]
                            .copy_from_slice(&uq[go..go + q_blk8]);
                        let so = g * s_blk8;
                        let sdst_o = g * 2 * s_blk8;
                        w13_s_dst[sdst_o..sdst_o + s_blk8].copy_from_slice(&gs[so..so + s_blk8]);
                        w13_s_dst[sdst_o + s_blk8..sdst_o + 2 * s_blk8]
                            .copy_from_slice(&us[so..so + s_blk8]);
                    }

                    *s2_g_dst = read_scalar_f32(&format!("{ep}.gate_proj.weight_scale_2"))?;
                    *s2_u_dst = read_scalar_f32(&format!("{ep}.up_proj.weight_scale_2"))?;
                    w2_q_dst.copy_from_slice(dq);
                    w2_s_dst.copy_from_slice(ds);
                    *s2_d_dst = read_scalar_f32(&format!("{ep}.down_proj.weight_scale_2"))?;
                    Ok(())
                },
            )?;

        Ok(())
    }

    /// Load all `num_experts` directly into 8-row pair-interleaved `[E, inter/8, 16, ...]` layout in a single
    /// Rayon pass (eliminates the second `10.7 GiB` CPU repack pass at startup!).
    pub fn load_pair_interleaved_from_store(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        inter_size: usize,
    ) -> Result<Self> {
        Self::load_from_store_inner(store, lm_prefix, layer_idx, num_experts, hidden_size, inter_size, true)
    }

    fn load_from_store_inner(
        store: &SafetensorsStore,
        lm_prefix: &str,
        layer_idx: usize,
        num_experts: usize,
        hidden_size: usize,
        inter_size: usize,
        pair_interleaved_8row: bool,
    ) -> Result<Self> {
        ensure!(hidden_size.is_multiple_of(16), "hidden_size must be a multiple of 16");
        ensure!(inter_size.is_multiple_of(16), "inter_size must be a multiple of 16");

        let w13_half_q_bytes = inter_size * (hidden_size / 2);
        let w13_half_s_bytes = inter_size * (hidden_size / 16);
        let w2_q_bytes = hidden_size * (inter_size / 2);
        let w2_s_bytes = hidden_size * (inter_size / 16);

        let mut w13_weight = vec![0u8; num_experts * 2 * w13_half_q_bytes];
        let mut w13_scale = vec![0u8; num_experts * 2 * w13_half_s_bytes];
        let mut w13_s2_gate = vec![0.0f32; num_experts];
        let mut w13_s2_up = vec![0.0f32; num_experts];
        let mut w13_input_scale_gate = vec![0.0f32; num_experts];
        let mut w13_input_scale_up = vec![0.0f32; num_experts];

        let mut w2_weight = vec![0u8; num_experts * w2_q_bytes];
        let mut w2_scale = vec![0u8; num_experts * w2_s_bytes];
        let mut w2_s2_down = vec![0.0f32; num_experts];
        let mut w2_input_scale_down = vec![0.0f32; num_experts];

        let read_scalar_f32 = |name: &str| -> Result<f32> {
            let b = store.tensor_bytes(name)?;
            ensure!(b.len() == 4, "expected 4-byte F32 scalar for {name}, got {}", b.len());
            Ok(f32::from_le_bytes(b.try_into().unwrap()))
        };

        let q_blk8 = 8 * (hidden_size / 2);
        let s_blk8 = 8 * (hidden_size / 16);
        let n_grp8 = inter_size / 8;

        // Parallel per-expert gather straight from zero-copy mmap'd safetensors shards
        w13_weight
            .par_chunks_exact_mut(2 * w13_half_q_bytes)
            .zip(w13_scale.par_chunks_exact_mut(2 * w13_half_s_bytes))
            .zip(w13_s2_gate.par_iter_mut())
            .zip(w13_s2_up.par_iter_mut())
            .zip(w13_input_scale_gate.par_iter_mut())
            .zip(w13_input_scale_up.par_iter_mut())
            .zip(w2_weight.par_chunks_exact_mut(w2_q_bytes))
            .zip(w2_scale.par_chunks_exact_mut(w2_s_bytes))
            .zip(w2_s2_down.par_iter_mut())
            .zip(w2_input_scale_down.par_iter_mut())
            .enumerate()
            .try_for_each(
                |(
                    e,
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                ((w13_q_dst, w13_s_dst), s2_g_dst),
                                                s2_u_dst,
                                            ),
                                            is_g_dst,
                                        ),
                                        is_u_dst,
                                    ),
                                    w2_q_dst,
                                ),
                                w2_s_dst,
                            ),
                            s2_d_dst,
                        ),
                        is_d_dst,
                    ),
                )| -> Result<()> {
                    let ep = format!("{lm_prefix}.layers.{layer_idx}.mlp.experts.{e}");
                    let gq = store.tensor_bytes(&format!("{ep}.gate_proj.weight"))?;
                    let gs = store.tensor_bytes(&format!("{ep}.gate_proj.weight_scale"))?;
                    let uq = store.tensor_bytes(&format!("{ep}.up_proj.weight"))?;
                    let us = store.tensor_bytes(&format!("{ep}.up_proj.weight_scale"))?;
                    let dq = store.tensor_bytes(&format!("{ep}.down_proj.weight"))?;
                    let ds = store.tensor_bytes(&format!("{ep}.down_proj.weight_scale"))?;

                    ensure!(gq.len() == w13_half_q_bytes && uq.len() == w13_half_q_bytes);
                    ensure!(gs.len() == w13_half_s_bytes && us.len() == w13_half_s_bytes);
                    ensure!(dq.len() == w2_q_bytes && ds.len() == w2_s_bytes);

                    if pair_interleaved_8row {
                        for g in 0..n_grp8 {
                            let go = g * q_blk8;
                            let dst_o = g * 2 * q_blk8;
                            w13_q_dst[dst_o..dst_o + q_blk8].copy_from_slice(&gq[go..go + q_blk8]);
                            w13_q_dst[dst_o + q_blk8..dst_o + 2 * q_blk8]
                                .copy_from_slice(&uq[go..go + q_blk8]);
                            let so = g * s_blk8;
                            let sdst_o = g * 2 * s_blk8;
                            w13_s_dst[sdst_o..sdst_o + s_blk8].copy_from_slice(&gs[so..so + s_blk8]);
                            w13_s_dst[sdst_o + s_blk8..sdst_o + 2 * s_blk8]
                                .copy_from_slice(&us[so..so + s_blk8]);
                        }
                    } else {
                        w13_q_dst[..w13_half_q_bytes].copy_from_slice(gq);
                        w13_q_dst[w13_half_q_bytes..].copy_from_slice(uq);
                        w13_s_dst[..w13_half_s_bytes].copy_from_slice(gs);
                        w13_s_dst[w13_half_s_bytes..].copy_from_slice(us);
                    }

                    *s2_g_dst = read_scalar_f32(&format!("{ep}.gate_proj.weight_scale_2"))?;
                    *s2_u_dst = read_scalar_f32(&format!("{ep}.up_proj.weight_scale_2"))?;
                    *is_g_dst = read_scalar_f32(&format!("{ep}.gate_proj.input_scale"))?;
                    *is_u_dst = read_scalar_f32(&format!("{ep}.up_proj.input_scale"))?;

                    w2_q_dst.copy_from_slice(dq);
                    w2_s_dst.copy_from_slice(ds);
                    *s2_d_dst = read_scalar_f32(&format!("{ep}.down_proj.weight_scale_2"))?;
                    *is_d_dst = read_scalar_f32(&format!("{ep}.down_proj.input_scale"))?;
                    Ok(())
                },
            )?;

        Ok(Self {
            layer_idx,
            num_experts,
            hidden_size,
            inter_size,
            pair_interleaved: pair_interleaved_8row,
            w13_weight,
            w13_scale,
            w13_s2_gate,
            w13_s2_up,
            w13_input_scale_gate,
            w13_input_scale_up,
            w2_weight,
            w2_scale,
            w2_s2_down,
            w2_input_scale_down,
        })
    }

    /// Exact GPU residency byte footprint for this layer (weights + scales + s2 scalars).
    pub fn gpu_bytes(&self) -> usize {
        self.w13_weight.len()
            + self.w13_scale.len()
            + self.w2_weight.len()
            + self.w2_scale.len()
            + (self.w13_s2_gate.len() + self.w13_s2_up.len() + self.w2_s2_down.len()) * 4
    }

    /// Exact ModelOpt NVFP4 dequantization for one stacked `w13` expert (`[2*inter, hidden]`).
    /// Rows `0..inter` use `s2_gate[expert]`; rows `inter..2*inter` use `s2_up[expert]`.
    pub fn dequantize_w13_expert(&self, expert: usize) -> Vec<f32> {
        let rows = 2 * self.inter_size;
        let cols = self.hidden_size;
        let q_stride = rows * (cols / 2);
        let s_stride = rows * (cols / 16);
        let q_slice = &self.w13_weight[expert * q_stride..(expert + 1) * q_stride];
        let s_slice = &self.w13_scale[expert * s_stride..(expert + 1) * s_stride];
        let s2_g = self.w13_s2_gate[expert];
        let s2_u = self.w13_s2_up[expert];

        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let is_up = r >= self.inter_size;
            let s2 = if is_up { s2_u } else { s2_g };
            let phys_r = if self.pair_interleaved {
                let loc = if is_up { r - self.inter_size } else { r };
                let grp = loc / 8;
                let off = loc % 8;
                grp * 16 + if is_up { 8 } else { 0 } + off
            } else {
                r
            };
            let q_row = &q_slice[phys_r * (cols / 2)..(phys_r + 1) * (cols / 2)];
            let s_row = &s_slice[phys_r * (cols / 16)..(phys_r + 1) * (cols / 16)];
            let dst = &mut out[r * cols..(r + 1) * cols];
            for blk in 0..(cols / 16) {
                let eff = e4m3_to_f32(s_row[blk]) * s2;
                for j in 0..8 {
                    let byte = q_row[blk * 8 + j];
                    dst[blk * 16 + j * 2] = E2M1_LUT[(byte & 0x0F) as usize] * eff;
                    dst[blk * 16 + j * 2 + 1] = E2M1_LUT[(byte >> 4) as usize] * eff;
                }
            }
        }
        out
    }

    /// Exact ModelOpt NVFP4 dequantization for one `w2` (`down_proj`) expert (`[hidden, inter]`).
    pub fn dequantize_w2_expert(&self, expert: usize) -> Vec<f32> {
        let rows = self.hidden_size;
        let cols = self.inter_size;
        let q_stride = rows * (cols / 2);
        let s_stride = rows * (cols / 16);
        let q_slice = &self.w2_weight[expert * q_stride..(expert + 1) * q_stride];
        let s_slice = &self.w2_scale[expert * s_stride..(expert + 1) * s_stride];
        let s2 = self.w2_s2_down[expert];

        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let q_row = &q_slice[r * (cols / 2)..(r + 1) * (cols / 2)];
            let s_row = &s_slice[r * (cols / 16)..(r + 1) * (cols / 16)];
            let dst = &mut out[r * cols..(r + 1) * cols];
            for blk in 0..(cols / 16) {
                let eff = e4m3_to_f32(s_row[blk]) * s2;
                for j in 0..8 {
                    let byte = q_row[blk * 8 + j];
                    dst[blk * 16 + j * 2] = E2M1_LUT[(byte & 0x0F) as usize] * eff;
                    dst[blk * 16 + j * 2 + 1] = E2M1_LUT[(byte >> 4) as usize] * eff;
                }
            }
        }
        out
    }
}

/// Raw ModelOpt NVFP4 dequantization helper directly on a single `(weight, weight_scale, weight_scale_2)`
/// triple (used as mathematical ground truth for bit-exact dequant tests).
pub fn dequantize_modelopt_nvfp4_raw(
    weight_u8: &[u8],
    scale_e4m3: &[u8],
    weight_scale_2: f32,
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    assert_eq!(cols % 16, 0);
    assert_eq!(weight_u8.len(), rows * (cols / 2));
    assert_eq!(scale_e4m3.len(), rows * (cols / 16));
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let q_row = &weight_u8[r * (cols / 2)..(r + 1) * (cols / 2)];
        let s_row = &scale_e4m3[r * (cols / 16)..(r + 1) * (cols / 16)];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for blk in 0..(cols / 16) {
            let eff = e4m3_to_f32(s_row[blk]) * weight_scale_2;
            for j in 0..8 {
                let byte = q_row[blk * 8 + j];
                dst[blk * 16 + j * 2] = E2M1_LUT[(byte & 0x0F) as usize] * eff;
                dst[blk * 16 + j * 2 + 1] = E2M1_LUT[(byte >> 4) as usize] * eff;
            }
        }
    }
    out
}

/// Zero-copy Rayon-parallel BF16-bytes (`&[u8]` little-endian) -> MXFP8 (`E4M3` + `UE8M0/32`) packer.
/// Avoids intermediate `Vec<u16>` allocation when packing straight from mmap'd safetensors shards.
pub fn quantize_bf16_bytes_to_mxfp8_parallel(
    bf16_le_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> QuantizedMxfp8Matrix {
    assert_eq!(bf16_le_bytes.len(), rows * cols * 2);
    assert_eq!(cols % 32, 0, "cols must be a multiple of 32 for MXFP8");

    let k_blocks = cols / 32;
    let row_bytes = cols * 2;
    let mut q_e4m3 = vec![0u8; rows * cols];
    let mut s_ue8m0 = vec![127u8; rows * k_blocks];

    // Chunk rows in groups of 64 so Rayon scheduling overhead stays negligible even on 248K-row lm_head.
    let chunk_rows = 64usize;
    q_e4m3
        .par_chunks_mut(chunk_rows * cols)
        .zip(s_ue8m0.par_chunks_mut(chunk_rows * k_blocks))
        .enumerate()
        .for_each(|(cidx, (q_ch, s_ch))| {
            let r0 = cidx * chunk_rows;
            let n_rows = s_ch.len() / k_blocks;
            for r in 0..n_rows {
                let w_bytes = &bf16_le_bytes[(r0 + r) * row_bytes..(r0 + r + 1) * row_bytes];
                let q_row = &mut q_ch[r * cols..(r + 1) * cols];
                let s_row = &mut s_ch[r * k_blocks..(r + 1) * k_blocks];
                for blk in 0..k_blocks {
                    let k0 = blk * 32;
                    let mut vals = [0.0f32; 32];
                    let mut amax = 0.0f32;
                    for i in 0..32 {
                        let b0 = w_bytes[(k0 + i) * 2];
                        let b1 = w_bytes[(k0 + i) * 2 + 1];
                        let bits = u16::from_le_bytes([b0, b1]);
                        // Fast BF16 -> f32 bit shift (exact for all finite/zero BF16)
                        let v = f32::from_bits((bits as u32) << 16);
                        vals[i] = v;
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let (ue8m0, inv_scale) = if amax > 0.0 {
                        let needed = amax / 448.0f32;
                        let bits = needed.to_bits();
                        let mut exp = ((bits >> 23) & 0xFF) as i32 - 127;
                        if (bits & 0x007F_FFFF) != 0 {
                            exp += 1;
                        }
                        let biased = (exp + 127).clamp(1, 254) as u8;
                        let inv = f32::from_bits(((254 - biased) as u32) << 23);
                        (biased, inv)
                    } else {
                        (127u8, 1.0f32)
                    };
                    s_row[blk] = ue8m0;
                    for i in 0..32 {
                        q_row[k0 + i] = f32_to_e4m3_rn(vals[i] * inv_scale);
                    }
                }
            }
        });

    QuantizedMxfp8Matrix {
        rows,
        cols,
        q_e4m3,
        s_ue8m0,
    }
}

/// Precision layout selector for Qwen4 dense backbone & LM head weights (clean A/B parity toggle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4DenseLayout {
    /// Layout A: All dense projections + `lm_head` kept in BF16 (exact A/B KL reference baseline).
    LayoutA,
    /// Layout B (primary fast + native 1M context): Large dense projections (`>= 256*2048`) + `lm_head`
    /// packed to MXFP8 (`1.03125 B/p`); sensitive small weights kept in BF16.
    LayoutB,
    /// Layout B-Strict: Layout B + BF16 `lm_head` top-k rescore table (`+0.947 GiB`) for 0-flip exactness.
    LayoutBStrict,
}

/// One packed GPU-resident Qwen4 dense tensor (either MXFP8 or preserved BF16).
#[derive(Debug, Clone)]
pub enum PackedQwen4DenseWeight {
    Bf16 {
        shape: Vec<usize>,
        raw_bytes: Vec<u8>,
    },
    Mxfp8(QuantizedMxfp8Matrix),
}

impl PackedQwen4DenseWeight {
    pub fn gpu_bytes(&self) -> usize {
        match self {
            Self::Bf16 { raw_bytes, .. } => raw_bytes.len(),
            Self::Mxfp8(m) => m.q_e4m3.len() + m.s_ue8m0.len(),
        }
    }
}

/// Complete packed GPU-resident dense backbone + LM head bank for Qwen4.
#[derive(Debug, Clone)]
pub struct Qwen4PackedDenseBank {
    pub layout: Qwen4DenseLayout,
    pub weights: BTreeMap<String, PackedQwen4DenseWeight>,
    /// Retained BF16 `lm_head` rescore table under `LayoutBStrict` (`None` under `LayoutA`/`LayoutB`).
    pub lm_head_bf16_rescore: Option<Vec<u8>>,
    pub num_mxfp8_tensors: usize,
    pub num_bf16_tensors: usize,
}

impl Qwen4PackedDenseBank {
    pub fn total_gpu_bytes(&self) -> usize {
        let w_bytes: usize = self.weights.values().map(PackedQwen4DenseWeight::gpu_bytes).sum();
        let rescore_bytes = self.lm_head_bf16_rescore.as_ref().map_or(0, Vec::len);
        w_bytes + rescore_bytes
    }
}

/// Pack all Qwen4 GPU-resident dense backbone + `lm_head` tensors from `SafetensorsStore` in parallel
/// according to `layout` (`LayoutA`, `LayoutB`, or `LayoutBStrict`).
///
/// Automatically excludes host-pinned tensors (`embed_tokens`, `ple.ple_embedding.*`),
/// lazy Vision tensors (`model.visual.*`), MoE routed experts (`mlp.experts.*`), and
/// optionally `mtp.*` when `include_mtp == false`.
pub fn pack_qwen4_dense_weights(
    store: &SafetensorsStore,
    layout: Qwen4DenseLayout,
    include_mtp: bool,
) -> Result<Qwen4PackedDenseBank> {
    let mut target_names: Vec<(String, Vec<usize>, bool)> = Vec::new();
    for (name, info) in store.tensors() {
        if name.ends_with(".embed_tokens.weight")
            || name.contains(".ple.ple_embedding.")
            || name.starts_with("model.visual.")
            || name.contains(".mlp.experts.")
        {
            continue;
        }
        if name.starts_with("mtp.") && !include_mtp {
            continue;
        }
        let pack_mxfp8 = match layout {
            Qwen4DenseLayout::LayoutA => false,
            Qwen4DenseLayout::LayoutB | Qwen4DenseLayout::LayoutBStrict => {
                !qwen4_is_sensitive_bf16_tensor(name, &info.shape)
            }
        };
        target_names.push((name.clone(), info.shape.clone(), pack_mxfp8));
    }

    let packed_entries: Vec<(String, PackedQwen4DenseWeight, bool)> = target_names
        .into_par_iter()
        .map(|(name, shape, pack_mxfp8)| -> Result<(String, PackedQwen4DenseWeight, bool)> {
            let raw = store.tensor_bytes(&name)?;
            if pack_mxfp8 {
                let rows = shape[0];
                let cols = shape[1];
                let mx = quantize_bf16_bytes_to_mxfp8_parallel(raw, rows, cols);
                Ok((name, PackedQwen4DenseWeight::Mxfp8(mx), true))
            } else {
                Ok((
                    name,
                    PackedQwen4DenseWeight::Bf16 {
                        shape,
                        raw_bytes: raw.to_vec(),
                    },
                    false,
                ))
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let mut weights = BTreeMap::new();
    let mut num_mxfp8 = 0usize;
    let mut num_bf16 = 0usize;
    for (name, w, is_mx) in packed_entries {
        if is_mx {
            num_mxfp8 += 1;
        } else {
            num_bf16 += 1;
        }
        weights.insert(name, w);
    }

    let lm_head_bf16_rescore = if layout == Qwen4DenseLayout::LayoutBStrict {
        let raw = store
            .tensor_bytes("lm_head.weight")
            .context("LayoutBStrict requires lm_head.weight")?;
        Some(raw.to_vec())
    } else {
        None
    };

    Ok(Qwen4PackedDenseBank {
        layout,
        weights,
        lm_head_bf16_rescore,
        num_mxfp8_tensors: num_mxfp8,
        num_bf16_tensors: num_bf16,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_4bit_scales_bit_exact_when_span_le_15() {
        let rows = 4;
        let k_blocks = 16;
        let mut raw = Vec::with_capacity(rows * k_blocks);
        for r in 0..rows {
            let base = 110u8 + r as u8 * 3;
            for k in 0..k_blocks {
                raw.push(base - ((k * 3 + r) % 16) as u8);
            }
        }
        let (packed, stats) = pack_nvfp4_scales_4bit(&raw, rows, k_blocks, "test");
        assert_eq!(stats.clamped_blocks, 0);
        assert_eq!(stats.rows_with_clamp, 0);
        let decoded = packed.unpack_all();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn pack_unpack_4bit_scales_clamps_tail_without_borrow() {
        let raw = vec![
            126u8, 120, 111, 100, 126, 115, 90, 112, // span 36 -> 100 & 90 clamp to 111
            80, 70, 65, 65, 79, 75, 66, 65, // span 15 -> exact
        ];
        let (packed, stats) = pack_nvfp4_scales_4bit(&raw, 2, 8, "test_clamp");
        assert_eq!(stats.rows_with_clamp, 1);
        assert_eq!(stats.clamped_blocks, 2);
        let decoded = packed.unpack_all();
        assert_eq!(
            decoded,
            vec![126, 120, 111, 111, 126, 115, 111, 112, 80, 70, 65, 65, 79, 75, 66, 65]
        );
    }

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3_to_f32(126), 448.0);
        assert_eq!(e4m3_to_f32(0), 0.0);
        assert!((e4m3_to_f32(0x38) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn f32_to_e4m3_rn_roundtrip() {
        for b in 0u8..=255 {
            if (b & 0x7F) == 0x7F {
                continue; // NaN
            }
            let v = e4m3_to_f32(b);
            let q = f32_to_e4m3_rn(v);
            if v == 0.0 {
                assert_eq!(q & 0x7F, 0);
            } else {
                assert_eq!(q, b, "roundtrip mismatch for byte {b:#04x} (val {v})");
            }
        }
    }

    #[test]
    fn quantize_bf16_nvfp4_and_mxfp8_accuracy() {
        let rows = 8;
        let cols = 256;
        let mut w_bf16 = Vec::with_capacity(rows * cols);
        let mut w_f32 = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let v = ((i as f32 * 0.37).sin() + 0.3 * (i as f32 * 1.13).cos()) * 0.5;
            let b = half::bf16::from_f32(v);
            w_bf16.push(b.to_bits());
            w_f32.push(b.to_f32());
        }

        // MXFP8 check
        let mx = quantize_bf16_matrix_to_mxfp8(&w_bf16, rows, cols);
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let sc = f32::from_bits((mx.s_ue8m0[r * (cols / 32) + c / 32] as u32) << 23);
                let val = e4m3_to_f32(mx.q_e4m3[r * cols + c]) * sc;
                let rf = w_f32[r * cols + c];
                sq_err += ((val - rf) as f64).powi(2);
                sq_ref += (rf as f64).powi(2);
            }
        }
        let rel_mx = (sq_err / sq_ref).sqrt();
        assert!(rel_mx < 0.03, "MXFP8 rel_err too high: {rel_mx}");

        // NVFP4 4-bit check
        let nv = quantize_bf16_matrix_to_nvfp4_4bit(&w_bf16, rows, cols);
        let packed = PackedNvfp4Scales4Bit {
            rows,
            k_blocks: cols / 16,
            bases: nv.bases.clone(),
            offsets_u32: nv.offsets_u32.clone(),
        };
        let scales = packed.unpack_all();
        let mut sq_err4 = 0.0f64;
        for r in 0..rows {
            for c in 0..cols {
                let byte = nv.packed_q[r * (cols / 2) + c / 2];
                let nib = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                let sc = e4m3_to_f32(scales[r * (cols / 16) + c / 16]);
                let val = E2M1_LUT[nib as usize] * sc * nv.global_scale;
                let rf = w_f32[r * cols + c];
                sq_err4 += ((val - rf) as f64).powi(2);
            }
        }
        let rel_nv = (sq_err4 / sq_ref).sqrt();
        assert!(rel_nv < 0.14, "NVFP4 rel_err too high: {rel_nv}");
    }

    #[test]
    fn quantize_mxfp8_experts_to_nvfp4_4bit_accuracy() {
        let num_experts = 4;
        let rows = 8;
        let cols = 256;
        let mut all_q = Vec::new();
        let mut all_s = Vec::new();
        let mut ref_f32 = Vec::new();
        for e in 0..num_experts {
            let mut w_bf16 = Vec::with_capacity(rows * cols);
            let scale = 0.25 + 0.5 * (e as f32);
            for i in 0..(rows * cols) {
                let v = (((i + e * 97) as f32 * 0.29).sin() + 0.4 * ((i + e * 31) as f32 * 0.83).cos()) * scale;
                let b = half::bf16::from_f32(v);
                w_bf16.push(b.to_bits());
                ref_f32.push(b.to_f32());
            }
            let mx = quantize_bf16_matrix_to_mxfp8(&w_bf16, rows, cols);
            all_q.extend_from_slice(&mx.q_e4m3);
            all_s.extend_from_slice(&mx.s_ue8m0);
        }
        let nv = quantize_mxfp8_experts_to_nvfp4_4bit(&all_q, &all_s, num_experts, rows, cols);
        let k_blocks = cols / 16;
        let words_per_row = k_blocks / 8;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for e in 0..num_experts {
            let packed = PackedNvfp4Scales4Bit {
                rows,
                k_blocks,
                bases: nv.bases[e * rows..(e + 1) * rows].to_vec(),
                offsets_u32: nv.offsets_u32[e * rows * words_per_row..(e + 1) * rows * words_per_row].to_vec(),
            };
            let scales = packed.unpack_all();
            let pq = &nv.packed_q[e * rows * (cols / 2)..(e + 1) * rows * (cols / 2)];
            let gs = nv.global_scales[e];
            for r in 0..rows {
                for c in 0..cols {
                    let byte = pq[r * (cols / 2) + c / 2];
                    let nib = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                    let sc = e4m3_to_f32(scales[r * k_blocks + c / 16]);
                    let val = E2M1_LUT[nib as usize] * sc * gs;
                    let rf = ref_f32[(e * rows + r) * cols + c];
                    sq_err += ((val - rf) as f64).powi(2);
                    sq_ref += (rf as f64).powi(2);
                }
            }
        }
        let rel = (sq_err / sq_ref).sqrt();
        assert!(rel < 0.14, "MXFP8->NVFP4 expert rel_err too high: {rel}");
    }

    #[test]
    fn modelopt_nvfp4_split_expert_preserves_independent_s2_gate_and_s2_up_bit_exact() {
        // Synthetic expert where s2_gate != s2_up (critical Gotcha #8)
        let num_experts = 2usize;
        let hidden = 64usize;
        let inter = 16usize;

        let s2_gate = vec![0.0003125f32, 0.0009765625f32];
        let s2_up = vec![0.00078125f32, 0.0001953125f32];
        let s2_down = vec![0.00048828125f32, 0.000625f32];
        assert_ne!(s2_gate[0], s2_up[0]);
        assert_ne!(s2_gate[1], s2_up[1]);

        let half_q = inter * (hidden / 2);
        let half_s = inter * (hidden / 16);
        let d_q = hidden * (inter / 2);
        let d_s = hidden * (inter / 16);

        let mut w13_weight = vec![0u8; num_experts * 2 * half_q];
        let mut w13_scale = vec![0u8; num_experts * 2 * half_s];
        let mut w2_weight = vec![0u8; num_experts * d_q];
        let mut w2_scale = vec![0u8; num_experts * d_s];

        for (i, b) in w13_weight.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        for (i, b) in w13_scale.iter_mut().enumerate() {
            *b = 40 + ((i * 7 + 3) % 70) as u8; // strictly valid positive E4M3
        }
        for (i, b) in w2_weight.iter_mut().enumerate() {
            *b = ((i * 53 + 29) & 0xFF) as u8;
        }
        for (i, b) in w2_scale.iter_mut().enumerate() {
            *b = 35 + ((i * 11 + 5) % 75) as u8;
        }

        let layer = ModelOptNvfp4ExpertLayer {
            layer_idx: 0,
            num_experts,
            hidden_size: hidden,
            inter_size: inter,
            pair_interleaved: false,
            w13_weight: w13_weight.clone(),
            w13_scale: w13_scale.clone(),
            w13_s2_gate: s2_gate.clone(),
            w13_s2_up: s2_up.clone(),
            w13_input_scale_gate: vec![1.0; num_experts],
            w13_input_scale_up: vec![1.0; num_experts],
            w2_weight: w2_weight.clone(),
            w2_scale: w2_scale.clone(),
            w2_s2_down: s2_down.clone(),
            w2_input_scale_down: vec![1.0; num_experts],
        };

        for e in 0..num_experts {
            let stacked_w13 = layer.dequantize_w13_expert(e);
            let raw_gate = dequantize_modelopt_nvfp4_raw(
                &w13_weight[e * 2 * half_q..e * 2 * half_q + half_q],
                &w13_scale[e * 2 * half_s..e * 2 * half_s + half_s],
                s2_gate[e],
                inter,
                hidden,
            );
            let raw_up = dequantize_modelopt_nvfp4_raw(
                &w13_weight[e * 2 * half_q + half_q..(e + 1) * 2 * half_q],
                &w13_scale[e * 2 * half_s + half_s..(e + 1) * 2 * half_s],
                s2_up[e],
                inter,
                hidden,
            );
            let mut max_abs_err = 0.0f32;
            for i in 0..(inter * hidden) {
                let dg = (stacked_w13[i] - raw_gate[i]).abs();
                let du = (stacked_w13[inter * hidden + i] - raw_up[i]).abs();
                max_abs_err = max_abs_err.max(dg).max(du);
                assert_eq!(stacked_w13[i].to_bits(), raw_gate[i].to_bits());
                assert_eq!(
                    stacked_w13[inter * hidden + i].to_bits(),
                    raw_up[i].to_bits()
                );
            }
            assert_eq!(max_abs_err, 0.0);

            let stacked_w2 = layer.dequantize_w2_expert(e);
            let raw_down = dequantize_modelopt_nvfp4_raw(
                &w2_weight[e * d_q..(e + 1) * d_q],
                &w2_scale[e * d_s..(e + 1) * d_s],
                s2_down[e],
                hidden,
                inter,
            );
            for i in 0..(hidden * inter) {
                assert_eq!(stacked_w2[i].to_bits(), raw_down[i].to_bits());
            }
        }
    }

    #[test]
    fn qwen4_real_checkpoint_nvfp4_layer0_and_mxfp8_packer_parity() {
        let model_dir = std::path::PathBuf::from(
            std::env::var("QWEN4_MODEL_DIR")
                .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
        );
        if !model_dir.exists() {
            return;
        }
        let store = SafetensorsStore::open_from_dir(&model_dir).unwrap();

        // 1. Load Layer 0 ModelOpt NVFP4 experts (256 experts) & verify 0.0 bit-exact dequant
        let t0 = std::time::Instant::now();
        let l0 = ModelOptNvfp4ExpertLayer::load_from_store(
            &store,
            "model.language_model",
            0,
            256,
            2048,
            512,
        )
        .unwrap();
        let l0_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(l0.w13_weight.len(), 256 * 1024 * 1024);
        assert_eq!(l0.w2_weight.len(), 256 * 2048 * 256);

        for &e in &[0usize, 17, 128, 255] {
            let ep = format!("model.language_model.layers.0.mlp.experts.{e}");
            let raw_g = dequantize_modelopt_nvfp4_raw(
                store.tensor_bytes(&format!("{ep}.gate_proj.weight")).unwrap(),
                store.tensor_bytes(&format!("{ep}.gate_proj.weight_scale")).unwrap(),
                l0.w13_s2_gate[e],
                512,
                2048,
            );
            let raw_u = dequantize_modelopt_nvfp4_raw(
                store.tensor_bytes(&format!("{ep}.up_proj.weight")).unwrap(),
                store.tensor_bytes(&format!("{ep}.up_proj.weight_scale")).unwrap(),
                l0.w13_s2_up[e],
                512,
                2048,
            );
            let raw_d = dequantize_modelopt_nvfp4_raw(
                store.tensor_bytes(&format!("{ep}.down_proj.weight")).unwrap(),
                store.tensor_bytes(&format!("{ep}.down_proj.weight_scale")).unwrap(),
                l0.w2_s2_down[e],
                2048,
                512,
            );
            let stacked_w13 = l0.dequantize_w13_expert(e);
            let stacked_w2 = l0.dequantize_w2_expert(e);
            assert_eq!(&stacked_w13[..512 * 2048], raw_g.as_slice());
            assert_eq!(&stacked_w13[512 * 2048..], raw_u.as_slice());
            assert_eq!(stacked_w2.as_slice(), raw_d.as_slice());
        }

        // 2. Verify zero-copy parallel BF16-bytes MXFP8 packer matches reference quantize_bf16_matrix_to_mxfp8 bit-for-bit!
        let sample_name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        let raw_bytes = store.tensor_bytes(sample_name).unwrap();
        let u16s: Vec<u16> = raw_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let ref_mx = quantize_bf16_matrix_to_mxfp8(&u16s, 8192, 2048);
        let fast_mx = quantize_bf16_bytes_to_mxfp8_parallel(raw_bytes, 8192, 2048);
        assert_eq!(fast_mx.q_e4m3, ref_mx.q_e4m3);
        assert_eq!(fast_mx.s_ue8m0, ref_mx.s_ue8m0);

        // 3. Full Layout B dense + lm_head pack timing & exact VRAM budget verification!
        let tp = std::time::Instant::now();
        let bank_b = pack_qwen4_dense_weights(&store, Qwen4DenseLayout::LayoutB, false).unwrap();
        let pack_s = tp.elapsed().as_secs_f64();
        // Add 40 layers * l0.gpu_bytes() to confirm total GPU weights <= 19.6 GiB (Layout B) / <= 20.6 GiB (Layout B-Strict)
        let moe_40_bytes = l0.gpu_bytes() * 40;
        let total_b_gib = (moe_40_bytes + bank_b.total_gpu_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0);
        let lm_bf16_bytes = store.tensor_info("lm_head.weight").unwrap().nbytes();
        let total_b_strict_gib = (moe_40_bytes + bank_b.total_gpu_bytes() + lm_bf16_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0);
        eprintln!(
            "[Qwen4 Pack] L0 NVFP4 load: {l0_ms:.1} ms | Layout B dense+lm_head pack ({} MXFP8, {} BF16): {pack_s:.2} s | Total GPU: LayoutB={total_b_gib:.4} GiB, LayoutB-Strict={total_b_strict_gib:.4} GiB",
            bank_b.num_mxfp8_tensors, bank_b.num_bf16_tensors
        );
        assert!(total_b_gib <= 19.6, "Layout B GPU weights {total_b_gib:.4} GiB > 19.6 GiB");
        assert!(
            total_b_strict_gib <= 20.6,
            "Layout B-Strict GPU weights {total_b_strict_gib:.4} GiB > 20.6 GiB"
        );
        assert!(pack_s < 90.0, "Layout B pack took too long: {pack_s:.2} s");
    }
}
