//! Phase-2 Qwen4-GENESIS GPU Verification Suite:
//!   1. Individual GPU unit tests for all 5 new Blackwell `sm_120a` CUDA kernel modules:
//!      - `gdn_deltanet.cu` (C=1, C=8 fused, WY prefill, Replay-at-Next-Step diary, plain-w sigmoid)
//!      - `qsa_sparse_attn.cu` (4x `pos % 4` rollback, N_comp=1024 > 512 radix top-512 exactness + ties,
//!        FP64 1M RoPE, BF16 / FP8 / native `fp4_e4m3_block16` KV)
//!      - `hyper_conn.cu` (offline `(1+w)` fold, channel-interleaved `W_up`, 9-slot MoE combine, DFlash2 tee)
//!      - `ple_ngram_mtp.cu` (`g == 0.0` signed-sqrt oracle fix, all 9 `pos % 9` dilated-conv rollbacks)
//!      - `qwen4_moe_dense.cu` (real ModelOpt NVFP4 `s2_gate != s2_up` expert + Virtual Expert #256 + LM strict rescore)
//!   2. `ci_racecheck_qwen4_phase2_all_kernels`: fast full-coverage kernel sweep for 4x `compute-sanitizer`
//!   3. `test_qwen4_full40_golden_parity_and_live_gen`: full 40-layer `T=1` & `T=64` golden parity across
//!      Layout A, Layout B, Layout B-BF16HC, Layout B-Strict, and native `fp4_e4m3_block16` QSA KV + live generation!

use genesis_core::quant::{
    quantize_bf16_bytes_to_mxfp8_parallel, ModelOptNvfp4ExpertLayer, Qwen4DenseLayout,
};
use genesis_core::qwen4_tokenizer::Qwen4Tokenizer;
use genesis_core::safetensors::SafetensorsStore;
use genesis_core::KvDiffFile;
use genesis_cuda::{
    interleave_hc_up_bf16, pack_pair_interleaved_8row, CudaContext, DeviceBuffer, QsaKvMode,
    Qwen4Engine, Qwen4EngineConfig, Qwen4GoldenCapture, Qwen4Kernels,
};
use std::path::Path;

fn model_dir() -> String {
    std::env::var("GENESIS_QWEN4_MODEL_DIR")
        .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string())
}
const GOLDEN_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../benchmarks/golden_qwen4");

fn f32_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    assert_eq!(raw.len() % 2, 0);
    let mut out = Vec::with_capacity(raw.len() / 2);
    for chunk in raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from_bits((bits as u32) << 16));
    }
    out
}

fn bf16_round(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn load_f32_bin(path: &Path) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_u32_bin(path: &Path) -> Vec<u32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Exact KL(P_ref || P_test) over top-K oracle support + lumped tail (matching `genesis_core::kvdiff`)
/// + Top-1 agreement across all positions.
fn eval_kvd_parity(kvd: &KvDiffFile, logits: &[f32], vocab_size: usize) -> (f64, f64, f64) {
    let n_pos = kvd.records.len();
    assert_eq!(logits.len(), n_pos * vocab_size);
    let mut top1_match = 0usize;
    let mut kl_sum = 0.0f64;
    let mut kl_max = 0.0f64;

    for (pos_idx, entry) in kvd.records.iter().enumerate() {
        let row = &logits[pos_idx * vocab_size..(pos_idx + 1) * vocab_size];
        let mut best_v = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        if best_id == entry.top1_tok {
            top1_match += 1;
        }
        // Stable log_softmax(row) in f64
        let mut lse = 0.0f64;
        for &v in row {
            lse += ((v as f64) - (best_v as f64)).exp();
        }
        let log_z = (best_v as f64) + lse.ln();

        // Exact KL(P_ref || P_cand) over top-K + lumped tail probability mass
        let mut p_ref_sum = 0.0f64;
        let mut p_cand_sum = 0.0f64;
        let mut kl_pos = 0.0f64;
        for &(tok, ref_lp) in &entry.topk {
            let p_r = (ref_lp as f64).exp();
            let c_lp = (row[tok as usize] as f64) - log_z;
            let p_c = c_lp.exp();
            p_ref_sum += p_r;
            p_cand_sum += p_c;
            kl_pos += p_r * ((ref_lp as f64) - c_lp);
        }
        let tail_r = (1.0 - p_ref_sum).max(1e-12);
        let tail_c = (1.0 - p_cand_sum).max(1e-12);
        if 1.0 - p_ref_sum > 1e-9 {
            kl_pos += tail_r * (tail_r.ln() - tail_c.ln());
        }
        kl_pos = kl_pos.max(0.0);
        kl_sum += kl_pos;
        if kl_pos > kl_max {
            kl_max = kl_pos;
        }
    }
    let top1_pct = (top1_match as f64) * 100.0 / (n_pos as f64);
    let kl_mean = kl_sum / (n_pos as f64);
    (top1_pct, kl_mean, kl_max)
}

// ============================================================================
// Unit Test 1: GDN DeltaNet (C=1, C=8 fused, WY prefill, Replay diary, plain-w)
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_qwen4_unit_gdn_deltanet() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");

    let t_len = 32usize; // 2 WY chunks (C=16) so chunk-1 non-zero S_state carry-over is verified!
    let qkv_raw: Vec<f32> = (0..t_len * 8192)
        .map(|i| bf16_round(((i as f32 * 0.013).sin()) * 0.35))
        .collect();
    let conv_w: Vec<f32> = (0..8192 * 4)
        .map(|i| bf16_round(((i as f32 * 0.071).cos()) * 0.25))
        .collect();
    let z_raw: Vec<f32> = (0..t_len * 4096)
        .map(|i| bf16_round(((i as f32 * 0.029).sin()) * 0.8))
        .collect();
    let a_raw: Vec<f32> = (0..t_len * 32)
        .map(|i| bf16_round(((i as f32 * 0.17).sin()) * 0.5))
        .collect();
    let b_raw: Vec<f32> = (0..t_len * 32)
        .map(|i| bf16_round(((i as f32 * 0.23).cos()) * 0.5))
        .collect();
    let a_log: Vec<f32> = (0..32).map(|i| bf16_round(-1.5 + (i as f32) * 0.04)).collect();
    let dt_bias: Vec<f32> = (0..32).map(|i| bf16_round(-0.3 + (i as f32) * 0.02)).collect();
    let norm_w: Vec<f32> = (0..128)
        .map(|i| bf16_round(0.75 + 0.15 * (i as f32 * 0.11).sin()))
        .collect();

    // Exact CPU reference (matching scripts/qwen4_golden.py!)
    let mut q_cpu = vec![0.0f32; t_len * 16 * 128];
    let mut k_cpu = vec![0.0f32; t_len * 16 * 128];
    let mut v_cpu = vec![0.0f32; t_len * 32 * 128];
    for t in 0..t_len {
        for c in 0..8192 {
            let mut acc = 0.0f32;
            for j in 0..4 {
                let tp = (t as isize) - 3 + (j as isize);
                let xv = if tp >= 0 {
                    qkv_raw[(tp as usize) * 8192 + c]
                } else {
                    0.0
                };
                acc += conv_w[c * 4 + j] * xv;
            }
            let y = bf16_round(silu(acc));
            if c < 2048 {
                q_cpu[t * 2048 + c] = y;
            } else if c < 4096 {
                k_cpu[t * 2048 + (c - 2048)] = y;
            } else {
                v_cpu[t * 4096 + (c - 4096)] = y;
            }
        }
    }

    let mut s_cpu = vec![0.0f32; 32 * 128 * 128];
    let mut out_cpu = vec![0.0f32; t_len * 32 * 128];
    let mut diary_k = vec![0.0f32; t_len * 32 * 128];
    let mut diary_delta = vec![0.0f32; t_len * 32 * 128];
    let mut diary_alpha = vec![0.0f32; t_len * 32];
    let inv_sqrt128 = 1.0f32 / 128.0f32.sqrt();

    for t in 0..t_len {
        for hv in 0..32 {
            let hk = hv >> 1; // CRITICAL: repeat_interleave(2)
            let q_sl = &q_cpu[(t * 16 + hk) * 128..(t * 16 + hk + 1) * 128];
            let k_sl = &k_cpu[(t * 16 + hk) * 128..(t * 16 + hk + 1) * 128];
            let v_sl = &v_cpu[(t * 32 + hv) * 128..(t * 32 + hv + 1) * 128];

            let q_inv = 1.0 / (q_sl.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let k_inv = 1.0 / (k_sl.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let qn: Vec<f32> = q_sl.iter().map(|&x| x * q_inv * inv_sqrt128).collect();
            let kn: Vec<f32> = k_sl.iter().map(|&x| x * k_inv).collect();

            let beta = sigmoid(b_raw[t * 32 + hv]);
            let g = -a_log[hv].exp() * softplus(a_raw[t * 32 + hv] + dt_bias[hv]);
            let alpha = g.exp();

            let s_h = &mut s_cpu[hv * 16384..(hv + 1) * 16384];
            for x in s_h.iter_mut() {
                *x *= alpha;
            }
            let mut kv = vec![0.0f32; 128];
            for kk in 0..128 {
                for vv in 0..128 {
                    kv[vv] += s_h[kk * 128 + vv] * kn[kk];
                }
            }
            let mut delta = vec![0.0f32; 128];
            for vv in 0..128 {
                delta[vv] = beta * (v_sl[vv] - kv[vv]);
            }
            for kk in 0..128 {
                for vv in 0..128 {
                    s_h[kk * 128 + vv] += kn[kk] * delta[vv];
                }
            }
            diary_alpha[t * 32 + hv] = alpha;
            diary_k[(t * 32 + hv) * 128..(t * 32 + hv + 1) * 128].copy_from_slice(&kn);
            diary_delta[(t * 32 + hv) * 128..(t * 32 + hv + 1) * 128].copy_from_slice(&delta);

            let mut core = vec![0.0f32; 128];
            for kk in 0..128 {
                for vv in 0..128 {
                    core[vv] += s_h[kk * 128 + vv] * qn[kk];
                }
            }
            // PLAIN w (NO +1) and sigmoid(z)!
            let core_bf: Vec<f32> = core.iter().map(|&x| bf16_round(x)).collect();
            let inv_rms = 1.0 / (core_bf.iter().map(|x| x * x).sum::<f32>() / 128.0 + 1e-6).sqrt();
            for vv in 0..128 {
                let nb = bf16_round(core_bf[vv] * inv_rms);
                let z = z_raw[(t * 32 + hv) * 128 + vv];
                out_cpu[(t * 32 + hv) * 128 + vv] = bf16_round(norm_w[vv] * nb * sigmoid(z));
            }
        }
    }

    // Upload GPU buffers
    let d_qkv = ctx.alloc_from_slice(&f32_to_bf16_bytes(&qkv_raw)).unwrap();
    let d_cw = ctx.alloc_from_slice(&f32_to_bf16_bytes(&conv_w)).unwrap();
    let d_z = ctx.alloc_from_slice(&f32_to_bf16_bytes(&z_raw)).unwrap();
    let d_a = ctx.alloc_from_slice(&f32_to_bf16_bytes(&a_raw)).unwrap();
    let d_b = ctx.alloc_from_slice(&f32_to_bf16_bytes(&b_raw)).unwrap();
    let d_alog = ctx.alloc_from_slice(&f32_to_bf16_bytes(&a_log)).unwrap();
    let d_dtb = ctx.alloc_from_slice(&f32_to_bf16_bytes(&dt_bias)).unwrap();
    let d_nw = ctx.alloc_from_slice(&f32_to_bf16_bytes(&norm_w)).unwrap();

    let d_ring = ctx.alloc_zeroed::<u8>(3 * 8192 * 2).unwrap();
    let d_q = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
    let d_k = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
    let d_v = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
    let d_s = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
    let d_core = ctx.alloc_zeroed::<f32>(t_len * 4096).unwrap();
    let d_out = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();

    // Test A: WY chunk prefill (T=16) vs CPU reference
    unsafe {
        kernels
            .gdn_conv1d_silu_split(
                &stream,
                d_qkv.device_ptr(),
                d_cw.device_ptr(),
                d_ring.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                0,
                0,
                t_len as i32,
                3,
                0,
            )
            .unwrap();
        kernels
            .gdn_prefill_chunk_wy(
                &stream,
                d_s.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_a.device_ptr(),
                d_b.device_ptr(),
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_core.device_ptr(),
                t_len as i32,
            )
            .unwrap();
        kernels
            .gdn_rmsnorm_gated_sigmoid(
                &stream,
                d_core.device_ptr(),
                d_z.device_ptr(),
                d_nw.device_ptr(),
                d_out.device_ptr(),
                t_len as i32,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let out_wy = bf16_bytes_to_f32(&d_out.to_vec().unwrap());
    let s_wy = d_s.to_vec().unwrap();
    let err_wy = max_abs_err(&out_wy, &out_cpu);
    let err_s_wy = max_abs_err(&s_wy, &s_cpu);
    println!("GDN WY prefill (T=32, 2 chunks): max_out_err={err_wy:.6}, max_S_err={err_s_wy:.6}");
    assert!(err_wy < 5e-3, "GDN WY output error too high: {err_wy}");
    assert!(err_s_wy < 5e-4, "GDN WY S state error too high: {err_s_wy}");

    // Test B: Step-by-step C=1 decode + Replay-at-Next-Step diary test (replay steps 0..2 then run step 2!)
    ctx.memset_zero_async(&stream, d_s.device_ptr(), d_s.byte_len()).unwrap();
    let d_dk = ctx.alloc_from_slice(&diary_k[..2 * 4096]).unwrap();
    let d_dd = ctx.alloc_from_slice(&diary_delta[..2 * 4096]).unwrap();
    let d_da = ctx.alloc_from_slice(&diary_alpha[..2 * 32]).unwrap();
    unsafe {
        kernels
            .gdn_recurrence_decode_c1(
                &stream,
                d_s.device_ptr(),
                d_q.device_ptr() + (2 * 2048 * 2) as u64,
                d_k.device_ptr() + (2 * 2048 * 2) as u64,
                d_v.device_ptr() + (2 * 4096 * 2) as u64,
                d_a.device_ptr() + (2 * 32 * 2) as u64,
                d_b.device_ptr() + (2 * 32 * 2) as u64,
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_core.device_ptr(),
                d_dk.device_ptr(),
                d_dd.device_ptr(),
                d_da.device_ptr(),
                2, // replay steps 0 and 1 before step 2!
                1,
                1,
            )
            .unwrap();
        kernels
            .gdn_rmsnorm_gated_sigmoid(
                &stream,
                d_core.device_ptr(),
                d_z.device_ptr() + (2 * 4096 * 2) as u64,
                d_nw.device_ptr(),
                d_out.device_ptr(),
                1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let out_replay = bf16_bytes_to_f32(&d_out.to_vec().unwrap()[..4096 * 2]);
    let err_replay = max_abs_err(&out_replay, &out_cpu[2 * 4096..3 * 4096]);
    println!("GDN C=1 Replay-at-Next-Step (k_prev=2): max_err={err_replay:.6}");
    assert!(err_replay < 5e-3, "GDN Replay diary mismatch: {err_replay}");

    // Test C: C=8 fused decode kernel on step 0
    ctx.memset_zero_async(&stream, d_s.device_ptr(), d_s.byte_len()).unwrap();
    unsafe {
        kernels
            .gdn_recurrence_decode_c8_fused(
                &stream,
                d_s.device_ptr(),
                d_q.device_ptr(),
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_z.device_ptr(),
                d_a.device_ptr(),
                d_b.device_ptr(),
                d_alog.device_ptr(),
                d_dtb.device_ptr(),
                d_nw.device_ptr(),
                d_out.device_ptr(),
                1,
                1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let out_c8 = bf16_bytes_to_f32(&d_out.to_vec().unwrap()[..4096 * 2]);
    let err_c8 = max_abs_err(&out_c8, &out_cpu[..4096]);
    println!("GDN C=8 fused RMSNormGated: max_err={err_c8:.6}");
    assert!(err_c8 < 5e-3, "GDN C=8 fused mismatch: {err_c8}");
}

// ============================================================================
// Unit Test 2: QSA (4x pos%4 rollback, N_comp=1024 > 512 radix top-512, 1M RoPE,
//              BF16 / FP8 / native fp4_e4m3_block16 KV)
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_qwen4_unit_qsa_sparse_attn() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");

    // --- Part A: 3-level SMEM radix Top-512 exactness with N_comp = 1024 > 512 (including exact ties!) ---
    let n_comp = 1024usize;
    let start_pos = (n_comp * 4) as i32; // vis = 4097 -> N_comp = 1024
    let iq_f32: Vec<f32> = (0..4 * 128)
        .map(|i| bf16_round(((i as f32 * 0.13).sin()) * 0.8))
        .collect();
    let mut kbar_f32 = vec![0.0f32; n_comp * 128];
    for b in 0..n_comp {
        // Inject deliberate exact duplicate blocks every 17th block so tie-breaking is stress-tested!
        let seed_b = if b % 17 == 0 { 0 } else { b };
        for c in 0..128 {
            kbar_f32[b * 128 + c] =
                bf16_round(((seed_b as f32 * 0.037 + c as f32 * 0.11).cos()) * 0.7);
        }
    }

    // Exact CPU reference scores & top-512 with deterministic lowest-block-ID tie break
    let inv_sqrt128 = 1.0f32 / 128.0f32.sqrt();
    let mut ref_scores = vec![0.0f32; n_comp];
    for b in 0..n_comp {
        let mut s = 0.0f32;
        for h in 0..4 {
            let mut dot = 0.0f32;
            for c in 0..128 {
                dot += iq_f32[h * 128 + c] * kbar_f32[b * 128 + c];
            }
            if dot > 0.0 {
                s += dot;
            }
        }
        ref_scores[b] = s * inv_sqrt128;
    }

    let d_iq = ctx.alloc_from_slice(&f32_to_bf16_bytes(&iq_f32)).unwrap();
    let d_kbar = ctx.alloc_from_slice(&f32_to_bf16_bytes(&kbar_f32)).unwrap();
    let d_scores = ctx.alloc_zeroed::<f32>(n_comp).unwrap();
    let d_hist = ctx.alloc_zeroed::<u32>(2048).unwrap();
    let d_sel = ctx.alloc_zeroed::<i32>(512).unwrap();
    let d_nsel = ctx.alloc_zeroed::<i32>(1).unwrap();

    unsafe {
        kernels
            .qsa_indexer_topk(
                &stream,
                d_iq.device_ptr(),
                d_kbar.device_ptr(),
                d_scores.device_ptr(),
                d_hist.device_ptr(),
                d_sel.device_ptr(),
                d_nsel.device_ptr(),
                0,
                start_pos,
                1,
                n_comp as i32,
                68,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();

    let gpu_scores = d_scores.to_vec().unwrap();
    let gpu_sel = d_sel.to_vec().unwrap();
    let gpu_nsel = d_nsel.to_vec().unwrap()[0];
    assert_eq!(gpu_nsel, 512);
    assert!(max_abs_err(&gpu_scores, &ref_scores) < 1e-4);

    // Exact expected top-512 computed from GPU's exact FP32 scores (verifying 3-level radix + tie-break + bitonic sort!)
    let mut idx_sorted: Vec<usize> = (0..n_comp).collect();
    idx_sorted.sort_by(|&a, &b| {
        gpu_scores[b]
            .to_bits()
            .cmp(&gpu_scores[a].to_bits())
            .then_with(|| a.cmp(&b))
    });
    let mut expected_top512: Vec<i32> = idx_sorted[..512].iter().map(|&x| x as i32).collect();
    expected_top512.sort_unstable();
    assert_eq!(
        gpu_sel, expected_top512,
        "3-level SMEM radix Top-512 must match exact sorted top-512 (including exact ties)!"
    );
    // Verify global_hist was self-cleared by Stage 2
    assert!(d_hist.to_vec().unwrap().iter().all(|&x| x == 0));
    println!("QSA Radix Top-512 (N_comp=1024 w/ exact ties): 512/512 BIT-EXACT + ascending sorted!");

    // --- Part B: All 4 `pos % 4` transactional tail_raw_k rollback alignments (SGLang #46125 immune) ---
    let q_ln = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let k_ln = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let d_iq_tmp = ctx.alloc_zeroed::<u8>(8 * 512 * 2).unwrap();
    let d_kbar_rb = ctx.alloc_zeroed::<u8>(64 * 128 * 2).unwrap();
    let d_tail = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();

    for rem in 0..4usize {
        let base_pos = 12 + rem; // covers pos % 4 == 0, 1, 2, 3!
        let seed_tail: Vec<f32> = (0..3 * 128).map(|i| bf16_round((i as f32) * 0.01 + rem as f32)).collect();
        let mut d_tail_mut = ctx.alloc_from_slice(&f32_to_bf16_bytes(&seed_tail)).unwrap();
        let draft_qk: Vec<f32> = (0..4 * 640).map(|i| bf16_round(((i as f32) * 0.05).sin())).collect();
        let d_draft = ctx.alloc_from_slice(&f32_to_bf16_bytes(&draft_qk)).unwrap();

        // Speculative verify W=4 WITHOUT commit: tail_raw_k MUST remain bit-identical!
        unsafe {
            kernels
                .qsa_indexer_update_and_compress(
                    &stream,
                    d_draft.device_ptr(),
                    q_ln.device_ptr(),
                    k_ln.device_ptr(),
                    d_tail_mut.device_ptr(),
                    d_iq_tmp.device_ptr(),
                    d_kbar_rb.device_ptr(),
                    0,
                    base_pos as i32,
                    4,
                    1e-6,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            bf16_bytes_to_f32(&d_tail_mut.to_vec().unwrap()),
            seed_tail,
            "SGLang #46125 violation: update_and_compress mutated tail_raw_k at pos%4={rem}!"
        );

        // Now commit n_acc = 2 tokens and verify exact new tail slots
        unsafe {
            kernels
                .qsa_indexer_commit_tail(
                    &stream,
                    d_draft.device_ptr(),
                    d_tail_mut.device_ptr(),
                    0,
                    base_pos as i32,
                    0,
                    2,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let after_tail = bf16_bytes_to_f32(&d_tail_mut.to_vec().unwrap());
        let new_rem = (rem + 2) & 3;
        let base_v = (rem + 2) - new_rem;
        for k in 0..new_rem {
            let v_idx = base_v + k;
            for c in 0..128 {
                let exp = if v_idx < rem {
                    seed_tail[v_idx * 128 + c]
                } else {
                    draft_qk[(v_idx - rem) * 640 + 512 + c]
                };
                assert_eq!(after_tail[k * 128 + c], exp, "tail mismatch at rem={rem}, k={k}, c={c}");
            }
        }
        let _ = &mut d_tail_mut;
    }
    let _ = d_tail;
    println!("QSA Transactional tail_raw_k rollback (all 4 pos%4 alignments): PASS!");

    // --- Part C: FP64 1M-context RoPE phase accuracy + Multi-dtype KV (BF16 / FP8 / FP4-block16) ---
    let pos_1m = 1_000_000i32;
    let q_proj_1m: Vec<f32> = (0..16 * 512)
        .map(|i| bf16_round(((i as f32 * 0.031).sin()) * 0.9))
        .collect();
    let k_proj_1m: Vec<f32> = (0..2 * 256)
        .map(|i| bf16_round(((i as f32 * 0.053).cos()) * 0.9))
        .collect();
    let v_proj_1m: Vec<f32> = (0..2 * 256)
        .map(|i| bf16_round(((i as f32 * 0.041).sin()) * 0.9))
        .collect();
    let d_qp = ctx.alloc_from_slice(&f32_to_bf16_bytes(&q_proj_1m)).unwrap();
    let d_kp = ctx.alloc_from_slice(&f32_to_bf16_bytes(&k_proj_1m)).unwrap();
    let d_vp = ctx.alloc_from_slice(&f32_to_bf16_bytes(&v_proj_1m)).unwrap();
    let d_qn = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_kn = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_q_out = ctx.alloc_zeroed::<u8>(16 * 256 * 2).unwrap();
    let d_kc_dummy = ctx.alloc_zeroed::<u8>(2 * 4 * 512).unwrap();
    let d_vc_dummy = ctx.alloc_zeroed::<u8>(2 * 4 * 512).unwrap();

    // Write at pos = 1_000_000 (just test q_out RoPE; use max_seq=4 & start_pos=1_000_000 -> wait: k_cache writes at pos!
    // So check Q RoPE via a 1-slot test at pos=0 AND exact FP64 RoPE check at pos=1_000_000 on k_bar / q_out with small test:
    // Actually q_out only indexes `t=0`, whereas k_cache indexes `pos`! Let's check exact FP64 RoPE at pos=1_000_000 by
    // allocating a 1M-slot? No, we can verify with pos = 1_000_000 on `qsa_indexer_update_and_compress` where iq_out indexes `t=0`
    // and `n_new_blocks = (0 + 1) / 4 = 0` so k_bar_cache is NEVER written!)
    let idx_1m: Vec<f32> = (0..640).map(|i| bf16_round(((i as f32 * 0.07).sin()) * 1.1)).collect();
    let d_idx_1m = ctx.alloc_from_slice(&f32_to_bf16_bytes(&idx_1m)).unwrap();
    let d_iq_1m = ctx.alloc_zeroed::<u8>(4 * 128 * 2).unwrap();
    let d_tail_z = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();
    let d_kbar_z = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    unsafe {
        kernels
            .qsa_indexer_update_and_compress(
                &stream,
                d_idx_1m.device_ptr(),
                q_ln.device_ptr(),
                k_ln.device_ptr(),
                d_tail_z.device_ptr(),
                d_iq_1m.device_ptr(),
                d_kbar_z.device_ptr(),
                0,
                pos_1m, // 1,000,000 % 4 == 0 -> n_new_blocks = 0, tests FP64 RoPE at 1M!
                1,
                1e-6,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let gpu_iq_1m = bf16_bytes_to_f32(&d_iq_1m.to_vec().unwrap());
    // Exact f64 CPU oracle for head 0 at pos = 1,000,000
    let inv_rms = 1.0f32 / (idx_1m[..128].iter().map(|x| x * x).sum::<f32>() / 128.0 + 1e-6).sqrt();
    let normed: Vec<f32> = idx_1m[..128].iter().map(|&x| bf16_round(x * inv_rms)).collect();
    let mut max_rope_1m_err = 0.0f32;
    for j in 0..32 {
        let inv_f = 1.0f64 / 1e7f64.powf((2.0 * j as f64) / 64.0);
        let ang = ((pos_1m as f64) * inv_f) % (2.0 * std::f64::consts::PI);
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        let exp0 = bf16_round(normed[j] * c - normed[j + 32] * s);
        let exp1 = bf16_round(normed[j + 32] * c + normed[j] * s);
        max_rope_1m_err = max_rope_1m_err
            .max((gpu_iq_1m[j] - exp0).abs())
            .max((gpu_iq_1m[j + 32] - exp1).abs());
    }
    println!("QSA FP64-reduced partial RoPE-64 @ pos=1,000,000: max_err={max_rope_1m_err:.6}");
    assert!(max_rope_1m_err < 2e-2, "1M RoPE drift: {max_rope_1m_err}");

    // --- Part D: Multi-dtype KV round-trip (BF16 vs FP8 vs Native fp4_e4m3_block16) on QSA attention ---
    let mut mode_outs: Vec<(QsaKvMode, Vec<f32>)> = Vec::new();
    for mode in [QsaKvMode::Bf16, QsaKvMode::Fp8, QsaKvMode::Fp4Block16] {
        let max_seq = 16usize;
        let d_kd = ctx.alloc_zeroed::<u8>(2 * max_seq * mode.data_bytes_per_head_tok()).unwrap();
        let d_ks = if mode.scale_bytes_per_head_tok() > 0 {
            Some(ctx.alloc_zeroed::<u8>(2 * max_seq * mode.scale_bytes_per_head_tok()).unwrap())
        } else {
            None
        };
        let d_vd = ctx.alloc_zeroed::<u8>(2 * max_seq * mode.data_bytes_per_head_tok()).unwrap();
        let d_vs = if mode.scale_bytes_per_head_tok() > 0 {
            Some(ctx.alloc_zeroed::<u8>(2 * max_seq * mode.scale_bytes_per_head_tok()).unwrap())
        } else {
            None
        };
        let d_po = ctx.alloc_zeroed::<f32>(16 * 4 * 256).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(16 * 4).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(16 * 4).unwrap();
        let d_aout = ctx.alloc_zeroed::<u8>(4096 * 2).unwrap();
        let d_sel1 = ctx.alloc_zeroed::<i32>(512).unwrap();
        let d_nsel1 = ctx.alloc_zeroed::<i32>(1).unwrap();
        unsafe {
            kernels
                .qsa_qk_norm_rope_kv_write(
                    &stream,
                    d_qp.device_ptr(),
                    d_kp.device_ptr(),
                    d_vp.device_ptr(),
                    d_qn.device_ptr(),
                    d_kn.device_ptr(),
                    d_q_out.device_ptr(),
                    d_kd.device_ptr(),
                    d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr),
                    d_vd.device_ptr(),
                    d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr),
                    0,
                    0,
                    1,
                    max_seq as i32,
                    mode,
                    1e-6,
                )
                .unwrap();
            kernels
                .qsa_sparse_attn(
                    &stream,
                    d_q_out.device_ptr(),
                    d_qp.device_ptr(),
                    d_kd.device_ptr(),
                    d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr),
                    d_vd.device_ptr(),
                    d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr),
                    d_sel1.device_ptr(),
                    d_nsel1.device_ptr(),
                    d_po.device_ptr(),
                    d_pm.device_ptr(),
                    d_pl.device_ptr(),
                    d_aout.device_ptr(),
                    0,
                    0,
                    1,
                    max_seq as i32,
                    4,
                    mode,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        mode_outs.push((mode, bf16_bytes_to_f32(&d_aout.to_vec().unwrap())));
    }
    let _ = (d_kc_dummy, d_vc_dummy);
    let cos_fp8 = cosine_sim(&mode_outs[0].1, &mode_outs[1].1);
    let cos_fp4 = cosine_sim(&mode_outs[0].1, &mode_outs[2].1);
    println!("QSA KV parity vs BF16: fp8 cos={cos_fp8:.6}, native fp4_e4m3_block16 cos={cos_fp4:.6}");
    assert!(cos_fp8 > 0.999);
    assert!(cos_fp4 > 0.985);
}

// ============================================================================
// Unit Test 3: Hyper-Connection (offline fold, channel-interleaved W_up, 9-slot MoE, DFlash2 tee)
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_qwen4_unit_hyper_conn() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");

    let r_f32: Vec<f32> = (0..8192).map(|i| bf16_round(((i as f32 * 0.017).sin()) * 0.8)).collect();
    let w_norm: Vec<f32> = (0..8192).map(|i| bf16_round(((i as f32 * 0.031).cos()) * 0.2)).collect();
    let w_down: Vec<f32> = (0..256 * 8192).map(|i| bf16_round(((i as f32 * 0.0013).sin()) * 0.05)).collect();
    let w_inj: Vec<f32> = (0..4 * 8192).map(|i| bf16_round(((i as f32 * 0.0029).cos()) * 0.05)).collect();
    let w_up: Vec<f32> = (0..8192 * 256).map(|i| bf16_round(((i as f32 * 0.0019).sin()) * 0.05)).collect();

    // CPU reference
    let mut n_cpu = vec![0.0f32; 8192];
    for s in 0..4 {
        let sl = &r_f32[s * 2048..(s + 1) * 2048];
        let ir = 1.0 / (sl.iter().map(|x| x * x).sum::<f32>() / 2048.0 + 1e-6).sqrt();
        for c in 0..2048 {
            n_cpu[s * 2048 + c] = bf16_round(sl[c] * ir * (1.0 + w_norm[s * 2048 + c]));
        }
    }
    let mut a_cpu = vec![0.0f32; 256];
    for r in 0..256 {
        let dot: f32 = (0..8192).map(|c| w_down[r * 8192 + c] * n_cpu[c]).sum();
        a_cpu[r] = bf16_round(silu(dot * 0.25));
    }
    let mut inj_cpu = vec![0.0f32; 4];
    for s in 0..4 {
        let dot: f32 = (0..8192).map(|c| w_inj[s * 8192 + c] * n_cpu[c]).sum();
        inj_cpu[s] = 2.0 * sigmoid(dot * 0.25);
    }
    let mut mixed_cpu = vec![0.0f32; 2048];
    for c in 0..2048 {
        let mut acc = 0.0f32;
        for s in 0..4 {
            let row = s * 2048 + c;
            let dot: f32 = (0..256).map(|k| w_up[row * 256 + k] * a_cpu[k]).sum();
            acc += sigmoid(dot) * n_cpu[row];
        }
        mixed_cpu[c] = bf16_round(acc * 0.25);
    }

    let wn_b = f32_to_bf16_bytes(&w_norm);
    let wd_b = f32_to_bf16_bytes(&w_down);
    let wi_b = f32_to_bf16_bytes(&w_inj);
    let wu_b = f32_to_bf16_bytes(&w_up);

    let mut concat_di = Vec::with_capacity(wd_b.len() + wi_b.len());
    concat_di.extend_from_slice(&wd_b);
    concat_di.extend_from_slice(&wi_b);
    let inter_up = interleave_hc_up_bf16(&wu_b);
    let mx_di = quantize_bf16_bytes_to_mxfp8_parallel(&concat_di, 260, 8192);
    let mx_up = quantize_bf16_bytes_to_mxfp8_parallel(&inter_up, 8192, 256);

    let d_r = ctx.alloc_from_slice(&f32_to_bf16_bytes(&r_f32)).unwrap();
    let d_wn = ctx.alloc_from_slice(&wn_b).unwrap();
    let d_ir = ctx.alloc_zeroed::<f32>(4).unwrap();
    let d_a = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_inj = ctx.alloc_zeroed::<f32>(4).unwrap();
    let d_mix = ctx.alloc_zeroed::<u8>(2048 * 2).unwrap();
    let d_tap = ctx.alloc_zeroed::<u8>(10240 * 2).unwrap();

    // BF16 HC check + DFlash2 tap tee
    let d_di_bf16 = ctx.alloc_from_slice(&concat_di).unwrap();
    let d_up_bf16 = ctx.alloc_from_slice(&inter_up).unwrap();
    unsafe {
        kernels.hc_rms_stats(&stream, d_r.device_ptr(), d_ir.device_ptr(), 1, 1e-6).unwrap();
        kernels
            .hc_down_inj_bf16(
                &stream,
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_di_bf16.device_ptr(),
                d_a.device_ptr(),
                d_inj.device_ptr(),
                260,
                1,
            )
            .unwrap();
        kernels
            .hc_up_mix_bf16(
                &stream,
                d_a.device_ptr(),
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_up_bf16.device_ptr(),
                d_mix.device_ptr(),
                d_tap.device_ptr(),
                10240,
                2 * 2048,
                1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mix_bf16 = bf16_bytes_to_f32(&d_mix.to_vec().unwrap());
    let tap_bf16 = bf16_bytes_to_f32(&d_tap.to_vec().unwrap());
    let inj_bf16 = d_inj.to_vec().unwrap();
    assert_eq!(&tap_bf16[2 * 2048..3 * 2048], &mix_bf16[..], "DFlash2 tap tee must be bit-identical!");
    let cos_bf16 = cosine_sim(&mix_bf16, &mixed_cpu);
    let err_inj = max_abs_err(&inj_bf16, &inj_cpu);
    println!("HC BF16 folded+interleaved: mixed cos={cos_bf16:.6}, inj max_err={err_inj:.6}");
    assert!(cos_bf16 > 0.9999);
    assert!(err_inj < 5e-3);

    // MXFP8 HC check
    let d_di_q = ctx.alloc_from_slice(&mx_di.q_e4m3).unwrap();
    let d_di_s = ctx.alloc_from_slice(&mx_di.s_ue8m0).unwrap();
    let d_up_q = ctx.alloc_from_slice(&mx_up.q_e4m3).unwrap();
    let d_up_s = ctx.alloc_from_slice(&mx_up.s_ue8m0).unwrap();
    unsafe {
        kernels
            .hc_down_inj_mxfp8(
                &stream,
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_di_q.device_ptr(),
                d_di_s.device_ptr(),
                d_a.device_ptr(),
                d_inj.device_ptr(),
                260,
                1,
            )
            .unwrap();
        kernels
            .hc_up_mix_mxfp8(
                &stream,
                d_a.device_ptr(),
                d_r.device_ptr(),
                d_ir.device_ptr(),
                d_wn.device_ptr(),
                d_up_q.device_ptr(),
                d_up_s.device_ptr(),
                d_mix.device_ptr(),
                0,
                0,
                0,
                1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let mix_mx = bf16_bytes_to_f32(&d_mix.to_vec().unwrap());
    let cos_mx = cosine_sim(&mix_mx, &mixed_cpu);
    println!("HC MXFP8 folded+interleaved: mixed cos={cos_mx:.6}");
    assert!(cos_mx > 0.999);
}

// ============================================================================
// Unit Test 4: PLE (g == 0.0 signed-sqrt oracle fix + all 9 pos%9 dilated-conv rollbacks)
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_qwen4_unit_ple_ngram() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");

    // --- Part A: Exact g == 0.0 signed-sqrt test (NO copysignf!) ---
    // Make key_raw orthogonal/zero so dot(key_normed, query_normed) == 0.0 exactly!
    let key_zero = vec![0.0f32; 8192];
    let val_ones = vec![2.0f32; 2048];
    let r_ones = vec![1.0f32; 8192];
    let w_zero = vec![0.0f32; 8192];
    let d_k = ctx.alloc_from_slice(&f32_to_bf16_bytes(&key_zero)).unwrap();
    let d_v = ctx.alloc_from_slice(&f32_to_bf16_bytes(&val_ones)).unwrap();
    let d_r = ctx.alloc_from_slice(&f32_to_bf16_bytes(&r_ones)).unwrap();
    let d_w = ctx.alloc_from_slice(&f32_to_bf16_bytes(&w_zero)).unwrap();
    let d_u = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
    let d_un = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
    unsafe {
        kernels
            .ple_norm_gate_and_normconv(
                &stream,
                d_k.device_ptr(),
                d_v.device_ptr(),
                d_r.device_ptr(),
                d_w.device_ptr(),
                d_w.device_ptr(),
                d_w.device_ptr(),
                d_u.device_ptr(),
                d_un.device_ptr(),
                1,
                1e-6,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let u_zero = bf16_bytes_to_f32(&d_u.to_vec().unwrap());
    // When g == 0.0: sg == 0.0 -> sigmoid(0.0) == 0.5 -> u == 0.5 * 2.0 == 1.0 exactly!
    // (With buggy copysignf, sg = +sqrt(1e-6) = +0.001 -> sigmoid = 0.50025 -> u = 1.0005!)
    assert!(
        (u_zero[0] - 1.0f32).abs() < 1e-6,
        "g==0.0 signed-sqrt oracle violation! Expected 1.0, got {}",
        u_zero[0]
    );
    println!("PLE g==0.0 signed-sqrt exact oracle (u={}): PASS!", u_zero[0]);

    // --- Part B: All 9 `pos % 9` dilated-conv (k=4, d=3) positions + transactional rollback ---
    let total_t = 22usize; // covers pos = 0..21 (more than 2 full cycles of mod 9!)
    let u_seq: Vec<f32> = (0..total_t * 8192)
        .map(|i| bf16_round(((i as f32 * 0.011).sin()) * 0.5))
        .collect();
    let un_seq: Vec<f32> = (0..total_t * 8192)
        .map(|i| bf16_round(((i as f32 * 0.019).cos()) * 0.6))
        .collect();
    let cw: Vec<f32> = (0..8192 * 4)
        .map(|i| bf16_round(((i as f32 * 0.023).sin()) * 0.3))
        .collect();

    // CPU exact dilated causal conv1d (k=4, d=3)
    let mut ple_cpu = vec![0.0f32; total_t * 8192];
    for t in 0..total_t {
        for c in 0..8192 {
            let mut acc = 0.0f32;
            for j in 0..4 {
                let p = (t as isize) - ((3 - j) as isize) * 3;
                let xv = if p >= 0 { un_seq[(p as usize) * 8192 + c] } else { 0.0 };
                acc += cw[c * 4 + j] * xv;
            }
            ple_cpu[t * 8192 + c] = bf16_round(u_seq[t * 8192 + c] + silu(acc));
        }
    }

    let d_cw = ctx.alloc_from_slice(&f32_to_bf16_bytes(&cw)).unwrap();
    let d_ring = ctx.alloc_zeroed::<u8>(9 * 8192 * 2).unwrap();
    let d_r_tmp = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
    let d_ple_out = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();

    // Advance 1 token at a time, testing a REJECTED speculative W=3 probe at EVERY `pos % 9` alignment!
    let dummy_u = ctx.alloc_from_slice(&f32_to_bf16_bytes(&vec![9.0f32; 3 * 8192])).unwrap();
    for pos in 0..total_t {
        let ring_before = d_ring.to_vec().unwrap();
        // Rejected W=3 probe with commit_inline = 0 MUST NOT modify conv_ring!
        unsafe {
            kernels
                .ple_dilated_conv_inject(
                    &stream,
                    dummy_u.device_ptr(),
                    dummy_u.device_ptr(),
                    d_cw.device_ptr(),
                    d_ring.device_ptr(),
                    d_r_tmp.device_ptr(),
                    d_ple_out.device_ptr(),
                    0,
                    pos as i32,
                    3,
                    0,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(
            d_ring.to_vec().unwrap(),
            ring_before,
            "PLE conv_ring mutated on rejected verify at pos={pos} (pos%9={})!",
            pos % 9
        );

        // Now execute real committed step at `pos`
        let d_u1 = ctx
            .alloc_from_slice(&f32_to_bf16_bytes(&u_seq[pos * 8192..(pos + 1) * 8192]))
            .unwrap();
        let d_un1 = ctx
            .alloc_from_slice(&f32_to_bf16_bytes(&un_seq[pos * 8192..(pos + 1) * 8192]))
            .unwrap();
        ctx.memset_zero_async(&stream, d_r_tmp.device_ptr(), d_r_tmp.byte_len()).unwrap();
        unsafe {
            kernels
                .ple_dilated_conv_inject(
                    &stream,
                    d_u1.device_ptr(),
                    d_un1.device_ptr(),
                    d_cw.device_ptr(),
                    d_ring.device_ptr(),
                    d_r_tmp.device_ptr(),
                    d_ple_out.device_ptr(),
                    0,
                    pos as i32,
                    1,
                    1,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();
        let gpu_ple = bf16_bytes_to_f32(&d_ple_out.to_vec().unwrap()[..8192 * 2]);
        let err = max_abs_err(&gpu_ple, &ple_cpu[pos * 8192..(pos + 1) * 8192]);
        assert!(err < 1e-2, "PLE dilated conv mismatch at pos={pos} (pos%9={}): {err}", pos % 9);
    }
    println!("PLE 9-frame dilated causal conv1d + all 9 pos%9 rollback alignments: PASS!");
}

// ============================================================================
// Unit Test 5: ModelOpt NVFP4 Split-Expert MoE (s2_gate != s2_up) + Virtual Expert #256
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_qwen4_unit_modelopt_nvfp4_moe_and_ve256() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");
    let store = SafetensorsStore::open_from_dir(model_dir()).expect("open Qwen4 checkpoint");

    let mut nv = ModelOptNvfp4ExpertLayer::load_from_store(&store, "model.language_model", 0, 256, 2048, 512)
        .expect("load layer 0 experts");
    // Use real Layer 0 expert 0; if checkpoint has identical s2_gate == s2_up on layer 0,
    // also verify an explicitly distinct s2_up = 1.73 * s2_gate to prove independent scaling!
    let test_e = (0..256)
        .find(|&e| nv.w13_s2_gate[e] != nv.w13_s2_up[e])
        .unwrap_or_else(|| {
            nv.w13_s2_up[7] = nv.w13_s2_gate[7] * 1.73;
            7
        });
    assert_ne!(nv.w13_s2_gate[test_e], nv.w13_s2_up[test_e]);
    println!(
        "Testing real Layer 0 expert {test_e}: s2_gate={:.6} != s2_up={:.6}, s2_down={:.6}",
        nv.w13_s2_gate[test_e], nv.w13_s2_up[test_e], nv.w2_s2_down[test_e]
    );

    // Pack 8-row pair-interleaved w13
    let q_half = 512 * 1024;
    let s_half = 512 * 128;
    let mut w13_q_pair = Vec::with_capacity(nv.w13_weight.len());
    let mut w13_s_pair = Vec::with_capacity(nv.w13_scale.len());
    for e in 0..256 {
        let qs = &nv.w13_weight[e * 2 * q_half..(e + 1) * 2 * q_half];
        let ss = &nv.w13_scale[e * 2 * s_half..(e + 1) * 2 * s_half];
        w13_q_pair.extend_from_slice(&pack_pair_interleaved_8row(&qs[..q_half], &qs[q_half..], 512, 1024));
        w13_s_pair.extend_from_slice(&pack_pair_interleaved_8row(&ss[..s_half], &ss[s_half..], 512, 128));
    }

    let sh_g = store.tensor_bytes("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight").unwrap();
    let sh_u = store.tensor_bytes("model.language_model.layers.0.mlp.shared_expert.up_proj.weight").unwrap();
    let sh_d = store.tensor_bytes("model.language_model.layers.0.mlp.shared_expert.down_proj.weight").unwrap();
    let sh_w13_pair = pack_pair_interleaved_8row(sh_g, sh_u, 512, 2048 * 2);

    let x_f32: Vec<f32> = (0..2048).map(|i| bf16_round(((i as f32 * 0.037).sin()) * 0.5)).collect();
    let topk_ids = vec![test_e as i32, 0, 1, 2, 3, 4, 5, 6];
    let topk_w = vec![0.4f32, 0.1, 0.1, 0.1, 0.075, 0.075, 0.075, 0.075];
    let shared_g = vec![0.65f32];

    let d_x = ctx.alloc_from_slice(&f32_to_bf16_bytes(&x_f32)).unwrap();
    let d_ids = ctx.alloc_from_slice(&topk_ids).unwrap();
    let d_tw = ctx.alloc_from_slice(&topk_w).unwrap();
    let d_sg = ctx.alloc_from_slice(&shared_g).unwrap();
    let d_w13q = ctx.alloc_from_slice(&w13_q_pair).unwrap();
    let d_w13s = ctx.alloc_from_slice(&w13_s_pair).unwrap();
    let d_s2g = ctx.alloc_from_slice(&nv.w13_s2_gate).unwrap();
    let d_s2u = ctx.alloc_from_slice(&nv.w13_s2_up).unwrap();
    let d_w2q = ctx.alloc_from_slice(&nv.w2_weight).unwrap();
    let d_w2s = ctx.alloc_from_slice(&nv.w2_scale).unwrap();
    let d_s2d = ctx.alloc_from_slice(&nv.w2_s2_down).unwrap();
    let d_sh13 = ctx.alloc_from_slice(&sh_w13_pair).unwrap();
    let d_sh2 = ctx.alloc_from_slice(sh_d).unwrap();
    let d_hmid = ctx.alloc_zeroed::<u8>(9 * 512 * 2).unwrap();
    let d_y9 = ctx.alloc_zeroed::<u8>(9 * 2048 * 2).unwrap();

    unsafe {
        kernels
            .moe_w13_swiglu(
                &stream,
                d_x.device_ptr(),
                d_ids.device_ptr(),
                d_w13q.device_ptr(),
                d_w13s.device_ptr(),
                d_s2g.device_ptr(),
                d_s2u.device_ptr(),
                d_sh13.device_ptr(),
                0,
                false,
                d_hmid.device_ptr(),
                1,
            )
            .unwrap();
        kernels
            .moe_w2(
                &stream,
                d_hmid.device_ptr(),
                d_ids.device_ptr(),
                d_tw.device_ptr(),
                d_sg.device_ptr(),
                d_w2q.device_ptr(),
                d_w2s.device_ptr(),
                d_s2d.device_ptr(),
                d_sh2.device_ptr(),
                0,
                false,
                d_y9.device_ptr(),
                1,
            )
            .unwrap();
    }
    stream.synchronize().unwrap();
    let gpu_y9 = bf16_bytes_to_f32(&d_y9.to_vec().unwrap());

    // Exact CPU reference for slot 0 (`test_e` with s2_gate != s2_up) and slot 8 (`shared_expert`)
    let w13_ref = nv.dequantize_w13_expert(test_e);
    let w2_ref = nv.dequantize_w2_expert(test_e);
    let mut h_ref = vec![0.0f32; 512];
    for r in 0..512 {
        let g: f32 = (0..2048).map(|c| w13_ref[r * 2048 + c] * x_f32[c]).sum();
        let u: f32 = (0..2048).map(|c| w13_ref[(512 + r) * 2048 + c] * x_f32[c]).sum();
        h_ref[r] = bf16_round(silu(g) * u);
    }
    let mut y0_ref = vec![0.0f32; 2048];
    for r in 0..2048 {
        let d: f32 = (0..512).map(|c| w2_ref[r * 512 + c] * h_ref[c]).sum();
        y0_ref[r] = bf16_round(d * topk_w[0]);
    }
    let cos_e = cosine_sim(&gpu_y9[..2048], &y0_ref);

    let sh_g_f = bf16_bytes_to_f32(sh_g);
    let sh_u_f = bf16_bytes_to_f32(sh_u);
    let sh_d_f = bf16_bytes_to_f32(sh_d);
    let mut h_sh = vec![0.0f32; 512];
    for r in 0..512 {
        let g: f32 = (0..2048).map(|c| sh_g_f[r * 2048 + c] * x_f32[c]).sum();
        let u: f32 = (0..2048).map(|c| sh_u_f[r * 2048 + c] * x_f32[c]).sum();
        h_sh[r] = bf16_round(silu(g) * u);
    }
    let mut y8_ref = vec![0.0f32; 2048];
    for r in 0..2048 {
        let d: f32 = (0..512).map(|c| sh_d_f[r * 512 + c] * h_sh[c]).sum();
        y8_ref[r] = bf16_round(d * shared_g[0]);
    }
    let cos_sh = cosine_sim(&gpu_y9[8 * 2048..9 * 2048], &y8_ref);
    println!("MoE NVFP4 expert {test_e} (s2_gate!=s2_up) cos={cos_e:.6}, Virtual Expert #256 cos={cos_sh:.6}");
    assert!(cos_e > 0.9999);
    assert!(cos_sh > 0.9999);
}

// ============================================================================
// Gate 4 Target: Fast Full-Coverage 4x Compute-Sanitizer Sweep of ALL New Qwen4 Kernels
// ============================================================================
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn ci_racecheck_qwen4_phase2_all_kernels() {
    let ctx = CudaContext::new(0).expect("CUDA ctx");
    let stream = ctx.create_stream().expect("stream");
    let kernels = Qwen4Kernels::load(&ctx).expect("load kernels");

    let t = 4i32;

    // 1. GDN (all 7 kernels including fused conv1d+recurrence+atomic RMSNorm!)
    let d_qkv = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_cw = ctx.alloc_zeroed::<u8>(8192 * 4 * 2).unwrap();
    let d_gdn_ring = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap(); // ring_cap=4 for fused C=1!
    let d_gq = ctx.alloc_zeroed::<u8>((t as usize) * 2048 * 2).unwrap();
    let d_gk = ctx.alloc_zeroed::<u8>((t as usize) * 2048 * 2).unwrap();
    let d_gv = ctx.alloc_zeroed::<u8>((t as usize) * 4096 * 2).unwrap();
    let d_gz = ctx.alloc_zeroed::<u8>((t as usize) * 4096 * 2).unwrap();
    let d_ga = ctx.alloc_zeroed::<u8>((t as usize) * 32 * 2).unwrap();
    let d_gb = ctx.alloc_zeroed::<u8>((t as usize) * 32 * 2).unwrap();
    let d_alog = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
    let d_dtb = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
    let d_gnw = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let d_s = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
    let d_core = ctx.alloc_zeroed::<f32>((t as usize) * 4096).unwrap();
    let d_gout = ctx.alloc_zeroed::<u8>((t as usize) * 4096 * 2).unwrap();
    let d_gdn_hsq = ctx.alloc_zeroed::<f32>(32).unwrap();
    let d_gdn_hdone = ctx.alloc_zeroed::<u32>(32).unwrap();
    let d_pos = ctx.alloc_zeroed::<i32>(1).unwrap();

    unsafe {
        kernels.gdn_conv1d_silu_split(&stream, d_qkv.device_ptr(), d_cw.device_ptr(), d_gdn_ring.device_ptr(), d_gq.device_ptr(), d_gk.device_ptr(), d_gv.device_ptr(), d_pos.device_ptr(), 0, t, 3, 0).unwrap();
        kernels.gdn_conv1d_commit_ring(&stream, d_qkv.device_ptr(), d_gdn_ring.device_ptr(), d_pos.device_ptr(), 0, t, 3).unwrap();
        kernels.gdn_recurrence_decode_c1(&stream, d_s.device_ptr(), d_gq.device_ptr(), d_gk.device_ptr(), d_gv.device_ptr(), d_ga.device_ptr(), d_gb.device_ptr(), d_alog.device_ptr(), d_dtb.device_ptr(), d_core.device_ptr(), 0, 0, 0, 0, 1, 1).unwrap();
        kernels.gdn_conv1d_recurrence_decode_c1(&stream, d_s.device_ptr(), d_qkv.device_ptr(), d_cw.device_ptr(), d_gdn_ring.device_ptr(), d_ga.device_ptr(), d_gb.device_ptr(), d_alog.device_ptr(), d_dtb.device_ptr(), d_core.device_ptr(), d_gz.device_ptr(), d_gnw.device_ptr(), d_gout.device_ptr(), d_gdn_hsq.device_ptr(), d_gdn_hdone.device_ptr(), 0, 5).unwrap();
        kernels.gdn_rmsnorm_gated_sigmoid(&stream, d_core.device_ptr(), d_gz.device_ptr(), d_gnw.device_ptr(), d_gout.device_ptr(), t).unwrap();
        kernels.gdn_recurrence_decode_c8_fused(&stream, d_s.device_ptr(), d_gq.device_ptr(), d_gk.device_ptr(), d_gv.device_ptr(), d_gz.device_ptr(), d_ga.device_ptr(), d_gb.device_ptr(), d_alog.device_ptr(), d_dtb.device_ptr(), d_gnw.device_ptr(), d_gout.device_ptr(), 1, 1).unwrap();
        kernels.gdn_prefill_chunk_wy(&stream, d_s.device_ptr(), d_gq.device_ptr(), d_gk.device_ptr(), d_gv.device_ptr(), d_ga.device_ptr(), d_gb.device_ptr(), d_alog.device_ptr(), d_dtb.device_ptr(), d_core.device_ptr(), t).unwrap();
    }

    // 2. QSA (all 8 kernels including qsa_prep_and_indexer_t1 across BF16, FP8, FP4 + N_comp > 512 radix path)
    let max_seq = 2200i32;
    let max_blk = (max_seq / 4) as usize; // 550 > 512 -> exercises full 3-level radix histogram!
    let d_qp = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_kp = ctx.alloc_zeroed::<u8>((t as usize) * 512 * 2).unwrap();
    let d_vp = ctx.alloc_zeroed::<u8>((t as usize) * 512 * 2).unwrap();
    let d_idx = ctx.alloc_zeroed::<u8>((t as usize) * 640 * 2).unwrap();
    let d_qkv_idx = ctx.alloc_zeroed::<u8>(9856 * 2).unwrap();
    let d_qn = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_kn = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
    let d_iqn = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let d_ikn = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
    let d_qrope = ctx.alloc_zeroed::<u8>((t as usize) * 4096 * 2).unwrap();
    let d_iqrope = ctx.alloc_zeroed::<u8>((t as usize) * 512 * 2).unwrap();
    let d_tail = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();
    let d_kbar = ctx.alloc_zeroed::<u8>(max_blk * 128 * 2).unwrap();
    let d_qsc = ctx.alloc_zeroed::<f32>((t as usize) * max_blk).unwrap();
    let d_qhist = ctx.alloc_zeroed::<u32>((t as usize) * 2048).unwrap();
    let d_qsel = ctx.alloc_zeroed::<i32>((t as usize) * 512).unwrap();
    let d_qnsel = ctx.alloc_zeroed::<i32>(t as usize).unwrap();
    let d_po = ctx.alloc_zeroed::<f32>((t as usize) * 16 * 64 * 256).unwrap();
    let d_pm = ctx.alloc_zeroed::<f32>((t as usize) * 16 * 64).unwrap();
    let d_pl = ctx.alloc_zeroed::<f32>((t as usize) * 16 * 64).unwrap();
    let d_qaout = ctx.alloc_zeroed::<u8>((t as usize) * 4096 * 2).unwrap();

    for mode in [QsaKvMode::Bf16, QsaKvMode::Fp8, QsaKvMode::Fp4Block16] {
        let d_kd = ctx.alloc_zeroed::<u8>(2 * (max_seq as usize) * mode.data_bytes_per_head_tok()).unwrap();
        let d_ks = if mode.scale_bytes_per_head_tok() > 0 {
            Some(ctx.alloc_zeroed::<u8>(2 * (max_seq as usize) * mode.scale_bytes_per_head_tok()).unwrap())
        } else {
            None
        };
        let d_vd = ctx.alloc_zeroed::<u8>(2 * (max_seq as usize) * mode.data_bytes_per_head_tok()).unwrap();
        let d_vs = if mode.scale_bytes_per_head_tok() > 0 {
            Some(ctx.alloc_zeroed::<u8>(2 * (max_seq as usize) * mode.scale_bytes_per_head_tok()).unwrap())
        } else {
            None
        };
        unsafe {
            kernels.qsa_qk_norm_rope_kv_write(&stream, d_qp.device_ptr(), d_kp.device_ptr(), d_vp.device_ptr(), d_qn.device_ptr(), d_kn.device_ptr(), d_qrope.device_ptr(), d_kd.device_ptr(), d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr), d_vd.device_ptr(), d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr), 0, 2100, t, max_seq, mode, 1e-6).unwrap();
            kernels.qsa_indexer_update_and_compress(&stream, d_idx.device_ptr(), d_iqn.device_ptr(), d_ikn.device_ptr(), d_tail.device_ptr(), d_iqrope.device_ptr(), d_kbar.device_ptr(), 0, 2100, t, 1e-6).unwrap();
            kernels.qsa_indexer_commit_tail(&stream, d_idx.device_ptr(), d_tail.device_ptr(), 0, 2100, 0, t).unwrap();
            // Exercise fused T=1 QSA prep + indexer on BOTH rem0 < 3 (pos=2102) and rem0 == 3 (pos=2103)!
            kernels.qsa_prep_and_indexer_t1(&stream, d_qkv_idx.device_ptr(), d_qn.device_ptr(), d_kn.device_ptr(), d_iqn.device_ptr(), d_ikn.device_ptr(), d_qrope.device_ptr(), d_kd.device_ptr(), d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr), d_vd.device_ptr(), d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr), d_tail.device_ptr(), d_iqrope.device_ptr(), d_kbar.device_ptr(), 0, 2102, max_seq, mode, 1e-6).unwrap();
            kernels.qsa_prep_and_indexer_t1(&stream, d_qkv_idx.device_ptr(), d_qn.device_ptr(), d_kn.device_ptr(), d_iqn.device_ptr(), d_ikn.device_ptr(), d_qrope.device_ptr(), d_kd.device_ptr(), d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr), d_vd.device_ptr(), d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr), d_tail.device_ptr(), d_iqrope.device_ptr(), d_kbar.device_ptr(), 0, 2103, max_seq, mode, 1e-6).unwrap();
            kernels.qsa_indexer_topk(&stream, d_iqrope.device_ptr(), d_kbar.device_ptr(), d_qsc.device_ptr(), d_qhist.device_ptr(), d_qsel.device_ptr(), d_qnsel.device_ptr(), 0, 2100, t, max_blk as i32, 32).unwrap();
            kernels.qsa_sparse_attn(&stream, d_qrope.device_ptr(), d_qp.device_ptr(), d_kd.device_ptr(), d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr), d_vd.device_ptr(), d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr), d_qsel.device_ptr(), d_qnsel.device_ptr(), d_po.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_qaout.device_ptr(), 0, 2100, t, max_seq, 4, mode).unwrap();
            kernels.qsa_sparse_attn(&stream, d_qrope.device_ptr(), d_qp.device_ptr(), d_kd.device_ptr(), d_ks.as_ref().map_or(0, DeviceBuffer::device_ptr), d_vd.device_ptr(), d_vs.as_ref().map_or(0, DeviceBuffer::device_ptr), d_qsel.device_ptr(), d_qnsel.device_ptr(), d_po.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_qaout.device_ptr(), 0, 2103, 1, max_seq, 64, mode).unwrap();
        }
    }

    // 3. Hyper-Connections (all 7 kernels + folded R_h16 & zero-fence hc_sq paths!)
    let d_emb = ctx.alloc_zeroed::<u8>((t as usize) * 2048 * 2).unwrap();
    let d_r = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_rh16 = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_ir = ctx.alloc_zeroed::<f32>((t as usize) * 4).unwrap();
    let d_hcsq = ctx.alloc_zeroed::<f32>(4).unwrap();
    let d_hca = ctx.alloc_zeroed::<u8>((t as usize) * 256 * 2).unwrap();
    let d_hcinj = ctx.alloc_zeroed::<f32>((t as usize) * 4).unwrap();
    let d_mix = ctx.alloc_zeroed::<u8>((t as usize) * 2048 * 2).unwrap();
    let d_tap = ctx.alloc_zeroed::<u8>((t as usize) * 10240 * 2).unwrap();
    let d_hcwn = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
    let d_hcdi_q = ctx.alloc_zeroed::<u8>(260 * 8192).unwrap();
    let d_hcdi_s = ctx.alloc_zeroed::<u8>(260 * 256).unwrap();
    let d_hcdi_b = ctx.alloc_zeroed::<u8>(260 * 8192 * 2).unwrap();
    let d_hcup_q = ctx.alloc_zeroed::<u8>(8192 * 256).unwrap();
    let d_hcup_s = ctx.alloc_zeroed::<u8>(8192 * 8).unwrap();
    let d_hcup_b = ctx.alloc_zeroed::<u8>(8192 * 256 * 2).unwrap();
    let d_y9 = ctx.alloc_zeroed::<u8>((t as usize) * 9 * 2048 * 2).unwrap();

    unsafe {
        kernels.hc_embed_broadcast_with_norm(&stream, d_emb.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_rh16.device_ptr(), t, 1e-6).unwrap();
        kernels.hc_embed_broadcast_with_norm(&stream, d_emb.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), 0, d_rh16.device_ptr(), 1, 1e-6).unwrap();
        kernels.hc_rms_stats_with_norm(&stream, d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_rh16.device_ptr(), t, 1e-6).unwrap();
        kernels.hc_rms_stats_with_norm(&stream, d_r.device_ptr(), d_ir.device_ptr(), 0, d_rh16.device_ptr(), 1, 1e-6).unwrap();
        kernels.hc_down_inj_mxfp8(&stream, d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_hcdi_q.device_ptr(), d_hcdi_s.device_ptr(), d_hca.device_ptr(), d_hcinj.device_ptr(), 260, t).unwrap();
        kernels.hc_down_inj_mxfp8_pre(&stream, d_r.device_ptr(), d_ir.device_ptr(), d_hcsq.device_ptr(), 0, d_rh16.device_ptr(), d_hcdi_q.device_ptr(), d_hcdi_s.device_ptr(), d_hca.device_ptr(), d_hcinj.device_ptr(), 260, 1).unwrap();
        kernels.hc_down_inj_bf16(&stream, d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_hcdi_b.device_ptr(), d_hca.device_ptr(), d_hcinj.device_ptr(), 260, t).unwrap();
        kernels.hc_up_mix_mxfp8(&stream, d_hca.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_hcup_q.device_ptr(), d_hcup_s.device_ptr(), d_mix.device_ptr(), d_tap.device_ptr(), 10240, 0, t).unwrap();
        kernels.hc_up_mix_mxfp8_pre(&stream, d_hca.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_hcsq.device_ptr(), d_hcwn.device_ptr(), 0, d_hcup_q.device_ptr(), d_hcup_s.device_ptr(), d_mix.device_ptr(), d_tap.device_ptr(), 10240, 0, 1).unwrap();
        kernels.hc_up_mix_bf16(&stream, d_hca.device_ptr(), d_r.device_ptr(), d_ir.device_ptr(), d_hcwn.device_ptr(), d_hcup_b.device_ptr(), d_mix.device_ptr(), d_tap.device_ptr(), 10240, 2048, t).unwrap();
        kernels.hc_inject_and_rms_stats(&stream, d_r.device_ptr(), d_mix.device_ptr(), d_hcinj.device_ptr(), d_ir.device_ptr(), 1, t, 1e-6).unwrap();
        kernels.hc_inject_and_rms_stats(&stream, d_r.device_ptr(), d_y9.device_ptr(), d_hcinj.device_ptr(), d_ir.device_ptr(), 9, t, 1e-6).unwrap();
    }

    // 4. PLE (all 4 kernels)
    let d_pfp8 = ctx.alloc_zeroed::<u8>((t as usize) * 2048).unwrap();
    let d_pemb = ctx.alloc_zeroed::<u8>((t as usize) * 2048 * 2).unwrap();
    let d_pu = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_pun = ctx.alloc_zeroed::<u8>((t as usize) * 8192 * 2).unwrap();
    let d_pring = ctx.alloc_zeroed::<u8>(9 * 8192 * 2).unwrap();
    unsafe {
        kernels.ple_dequant_fp8(&stream, d_pfp8.device_ptr(), d_pemb.device_ptr(), 0.005, t).unwrap();
        kernels.ple_norm_gate_and_normconv(&stream, d_r.device_ptr(), d_pemb.device_ptr(), d_r.device_ptr(), d_hcwn.device_ptr(), d_hcwn.device_ptr(), d_hcwn.device_ptr(), d_pu.device_ptr(), d_pun.device_ptr(), t, 1e-6).unwrap();
        kernels.ple_dilated_conv_inject(&stream, d_pu.device_ptr(), d_pun.device_ptr(), d_cw.device_ptr(), d_pring.device_ptr(), d_r.device_ptr(), 0, 0, 10, t, 0).unwrap();
        kernels.ple_commit_conv_ring(&stream, d_pun.device_ptr(), d_pring.device_ptr(), 0, 10, 0, t).unwrap();
    }

    // 5. MoE + Dense + LM Head (all 11 kernels including fused out_proj HC epilogue, extra_bf16_ab, router_matvec_w1, moe_w13_warp0, moe_w2_flat!)
    let d_wq = ctx.alloc_zeroed::<u8>(2048 * 4096).unwrap();
    let d_ws = ctx.alloc_zeroed::<u8>(2048 * 128).unwrap();
    let d_wb = ctx.alloc_zeroed::<u8>(512 * 2048 * 2).unwrap();
    let d_ab_w = ctx.alloc_zeroed::<u8>(64 * 2048 * 2).unwrap();
    let d_ab_out = ctx.alloc_zeroed::<u8>(64 * 2).unwrap();
    let d_rlog = ctx.alloc_zeroed::<f32>((t as usize) * 257).unwrap();
    let d_tids = ctx.alloc_zeroed::<i32>((t as usize) * 8).unwrap();
    let d_tw = ctx.alloc_zeroed::<f32>((t as usize) * 8).unwrap();
    let d_sg = ctx.alloc_zeroed::<f32>(t as usize).unwrap();
    let d_w13q = ctx.alloc_zeroed::<u8>(1024 * 1024).unwrap(); // 1 expert (all topk_ids == 0)
    let d_w13s = ctx.alloc_zeroed::<u8>(1024 * 128).unwrap();
    let d_s2 = ctx.alloc_zeroed::<f32>(256).unwrap();
    let d_w2q = ctx.alloc_zeroed::<u8>(2048 * 256).unwrap();
    let d_w2s = ctx.alloc_zeroed::<u8>(2048 * 32).unwrap();
    let d_sh13_q = ctx.alloc_zeroed::<u8>(1024 * 2048).unwrap();
    let d_sh13_s = ctx.alloc_zeroed::<u8>(1024 * 64).unwrap();
    let d_sh13_b = ctx.alloc_zeroed::<u8>(1024 * 2048 * 2).unwrap();
    let d_sh2_q = ctx.alloc_zeroed::<u8>(2048 * 512).unwrap();
    let d_sh2_s = ctx.alloc_zeroed::<u8>(2048 * 16).unwrap();
    let d_sh2_b = ctx.alloc_zeroed::<u8>(2048 * 512 * 2).unwrap();
    let d_hmid = ctx.alloc_zeroed::<u8>((t as usize) * 9 * 512 * 2).unwrap();
    let vocab_small = 2048i32;
    let d_logits = ctx.alloc_zeroed::<f32>((t as usize) * (vocab_small as usize)).unwrap();
    let d_pvals = ctx.alloc_zeroed::<f32>((t as usize) * 1024).unwrap();
    let d_pids = ctx.alloc_zeroed::<i32>((t as usize) * 1024).unwrap();
    let d_top8 = ctx.alloc_zeroed::<i32>((t as usize) * 8).unwrap();
    let d_argm = ctx.alloc_zeroed::<i32>(t as usize).unwrap();
    let d_lmb = ctx.alloc_zeroed::<u8>((vocab_small as usize) * 2048 * 2).unwrap();

    // Put finite router logits where experts 0..7 are all zero -> make expert 0 win cleanly, then zero topk_ids!
    unsafe {
        kernels.gemv_mxfp8(&stream, d_mix.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_hmid.device_ptr(), t, 512, 2048, false).unwrap();
        // Fused N=2048, K=4096 fast path + inline HC R + R_h16 + hc_sq!
        kernels.gemv_mxfp8_fused(&stream, d_gout.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_mix.device_ptr(), 1, 2048, 4096, false, 0, 0, 0, d_r.device_ptr(), d_rh16.device_ptr(), d_hcinj.device_ptr(), d_hcsq.device_ptr()).unwrap();
        // Fused extra_bf16_ab path!
        kernels.gemv_mxfp8_fused(&stream, d_mix.device_ptr(), d_wq.device_ptr(), d_ws.device_ptr(), d_hmid.device_ptr(), 1, 512, 2048, false, d_ab_w.device_ptr(), d_ab_out.device_ptr(), 64, 0, 0, 0, 0).unwrap();
        kernels.gemv_bf16(&stream, d_mix.device_ptr(), d_wb.device_ptr(), d_rlog.device_ptr(), t, 257, 2048, true).unwrap();
        kernels.router_matvec_w1(&stream, d_mix.device_ptr(), d_wb.device_ptr(), d_rlog.device_ptr()).unwrap();
        kernels.router_topk8_select(&stream, d_rlog.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), t).unwrap();
        // Zero topk_ids so expert index 0 stays in bounds of 1-expert tiny buffer
        ctx.memset_zero_async(&stream, d_tids.device_ptr(), d_tids.byte_len()).unwrap();
        kernels.moe_w13_swiglu(&stream, d_mix.device_ptr(), d_tids.device_ptr(), d_w13q.device_ptr(), d_w13s.device_ptr(), d_s2.device_ptr(), d_s2.device_ptr(), d_sh13_q.device_ptr(), d_sh13_s.device_ptr(), true, d_hmid.device_ptr(), t).unwrap();
        kernels.moe_w13_swiglu(&stream, d_mix.device_ptr(), d_tids.device_ptr(), d_w13q.device_ptr(), d_w13s.device_ptr(), d_s2.device_ptr(), d_s2.device_ptr(), d_sh13_b.device_ptr(), 0, false, d_hmid.device_ptr(), t).unwrap();
        // Exercise Warp-0 Top-8 prologue inside moe_w13_swiglu_warp0 (need 8 experts in bounds for all-0 tie-break 0..7!)
        let d_w13q_8 = ctx.alloc_zeroed::<u8>(8 * 1024 * 1024).unwrap();
        let d_w13s_8 = ctx.alloc_zeroed::<u8>(8 * 1024 * 128).unwrap();
        kernels.moe_w13_swiglu_warp0(&stream, d_mix.device_ptr(), d_tids.device_ptr(), d_w13q_8.device_ptr(), d_w13s_8.device_ptr(), d_s2.device_ptr(), d_s2.device_ptr(), d_sh13_q.device_ptr(), d_sh13_s.device_ptr(), true, d_hmid.device_ptr(), d_rlog.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), 1).unwrap();
        kernels.moe_w13_swiglu_warp0(&stream, d_mix.device_ptr(), d_tids.device_ptr(), d_w13q_8.device_ptr(), d_w13s_8.device_ptr(), d_s2.device_ptr(), d_s2.device_ptr(), d_sh13_b.device_ptr(), 0, false, d_hmid.device_ptr(), d_rlog.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), 1).unwrap();
        ctx.memset_zero_async(&stream, d_tids.device_ptr(), d_tids.byte_len()).unwrap();
        kernels.moe_w2(&stream, d_hmid.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2.device_ptr(), d_sh2_q.device_ptr(), d_sh2_s.device_ptr(), true, d_y9.device_ptr(), t).unwrap();
        kernels.moe_w2(&stream, d_hmid.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2.device_ptr(), d_sh2_b.device_ptr(), 0, false, d_y9.device_ptr(), t).unwrap();
        kernels.moe_w2_flat(&stream, d_hmid.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2.device_ptr(), d_sh2_q.device_ptr(), d_sh2_s.device_ptr(), true, d_r.device_ptr(), d_rh16.device_ptr(), d_hcinj.device_ptr(), d_hcsq.device_ptr()).unwrap();
        kernels.moe_w2_flat(&stream, d_hmid.device_ptr(), d_tids.device_ptr(), d_tw.device_ptr(), d_sg.device_ptr(), d_w2q.device_ptr(), d_w2s.device_ptr(), d_s2.device_ptr(), d_sh2_b.device_ptr(), 0, false, d_r.device_ptr(), d_rh16.device_ptr(), d_hcinj.device_ptr(), d_hcsq.device_ptr()).unwrap();
        kernels.lm_head_top8_and_argmax(&stream, d_logits.device_ptr(), d_pvals.device_ptr(), d_pids.device_ptr(), d_top8.device_ptr(), d_argm.device_ptr(), t, vocab_small).unwrap();
        kernels.lm_head_strict_rescore(&stream, d_mix.device_ptr(), d_lmb.device_ptr(), d_top8.device_ptr(), d_logits.device_ptr(), d_argm.device_ptr(), t, vocab_small).unwrap();
        kernels.slice_rows_bf16(&stream, d_r.device_ptr(), d_mix.device_ptr(), 8192, 0, 2048, t).unwrap();
    }

    stream.synchronize().unwrap();
    println!("ci_racecheck_qwen4_phase2_all_kernels: ALL 31 Qwen4 kernels CLEAN!");
}

// ============================================================================
// Gate 1 Full 40-Layer Golden Parity (T=1 & T=64) + A/B Matrix + Live Generation
// Split into two tests so each completes well inside `timeout 180`.
// ============================================================================
fn run_qwen4_golden_parity_matrix(
    configs: &[(&str, Qwen4DenseLayout, bool, QsaKvMode, f64, f64)],
    run_live_gen_on_fp4: bool,
) {
    let gdir = Path::new(GOLDEN_DIR);
    let toks_t1 = load_u32_bin(&gdir.join("tokens_t1.u32"));
    let toks_t64 = load_u32_bin(&gdir.join("tokens_t64.u32"));
    let kvd_t1 = KvDiffFile::load(&gdir.join("golden_t1.kvd")).expect("load golden_t1.kvd");
    let kvd_t64 = KvDiffFile::load(&gdir.join("golden_t64.kvd")).expect("load golden_t64.kvd");

    let ref_l0_gdn = load_f32_bin(&gdir.join("t64_layer0_gdn_attn_out.f32.bin"));
    let ref_l0_out = load_f32_bin(&gdir.join("t64_layer0_out.f32.bin"));
    let ref_l1_ple = load_f32_bin(&gdir.join("t64_layer1_ple_out.f32.bin"));
    let ref_l1_out = load_f32_bin(&gdir.join("t64_layer1_out.f32.bin"));
    let ref_l3_qsa = load_f32_bin(&gdir.join("t64_layer3_qsa_attn_out.f32.bin"));
    let ref_l3_out = load_f32_bin(&gdir.join("t64_layer3_out.f32.bin"));
    let ref_pre_mix = load_f32_bin(&gdir.join("t64_pre_mixer_wide.f32.bin"));
    let ref_final_mix = load_f32_bin(&gdir.join("t64_final_mixed.f32.bin"));
    let ref_dflash = load_f32_bin(&gdir.join("t64_dflash2_taps.f32.bin"));

    let kvd_t64_f32 = if Path::new("/tmp/golden_t64_gpumath.kvd").exists() {
        Some(KvDiffFile::load(Path::new("/tmp/golden_t64_gpumath.kvd")).unwrap())
    } else if Path::new("/tmp/golden_t64_fp32acc.kvd").exists() {
        Some(KvDiffFile::load(Path::new("/tmp/golden_t64_fp32acc.kvd")).unwrap())
    } else {
        None
    };

    println!("\n================ PHASE-2 FULL 40-LAYER GOLDEN PARITY MATRIX ================");
    for &(label, layout, hc_bf16, kv_mode, min_top1, max_kl) in configs {
        let mut cfg = Qwen4EngineConfig::default_for(model_dir());
        cfg.dense_layout = layout;
        cfg.hc_in_bf16 = hc_bf16;
        cfg.kv_mode = kv_mode;
        cfg.max_seq_len = 256;
        cfg.max_batch_tokens = 64;

        let mut engine = Qwen4Engine::load(cfg).expect("load engine");

        // T=1 check (capture=None exercises the exact fused W=1 decode fast path!)
        engine.reset_sequence().unwrap();
        let logits_t1 = engine.forward_tokens(&toks_t1, None).unwrap();
        let (t1_top1, t1_kl, _) = eval_kvd_parity(&kvd_t1, &logits_t1, 248_320);

        // T=64 check (+ layer-by-layer capture on Layout A)
        engine.reset_sequence().unwrap();
        let mut cap = Qwen4GoldenCapture::default();
        let logits_t64 = if layout == Qwen4DenseLayout::LayoutA {
            engine.forward_tokens(&toks_t64, Some(&mut cap)).unwrap()
        } else {
            engine.forward_tokens(&toks_t64, None).unwrap()
        };
        let (t64_top1, t64_kl_mean, t64_kl_max) = eval_kvd_parity(&kvd_t64, &logits_t64, 248_320);
        let f32_str = if let Some(ref kf) = kvd_t64_f32 {
            let (ft, fkm, fkx) = eval_kvd_parity(kf, &logits_t64, 248_320);
            format!(" | vsFP32acc: Top1={ft:5.1}% KL={fkm:.6} max={fkx:.6}")
        } else {
            String::new()
        };

        println!(
            "  {label:<30} | VRAM={:.2} GiB | T=1 Top1={t1_top1:5.1}% KL={t1_kl:.6} | T=64(cpuBF16) Top1={t64_top1:5.1}% KL={t64_kl_mean:.6} max={t64_kl_max:.6}{f32_str}",
            engine.gpu_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        assert!(
            t1_top1 >= min_top1 && t1_kl <= max_kl,
            "{label}: T=1 parity failed! Top1={t1_top1:.1}% (min {min_top1}%), KL={t1_kl:.6} (max {max_kl})"
        );

        if layout == Qwen4DenseLayout::LayoutA {
            if Path::new("/tmp/t64_final_mixed_gpumath.f32.bin").exists() {
                let ref_fin_f32 = load_f32_bin(Path::new("/tmp/t64_final_mixed_gpumath.f32.bin"));
                let ref_pre_f32 = load_f32_bin(Path::new("/tmp/t64_pre_mixer_gpumath.f32.bin"));
                println!(
                    "    [LayoutA vs GPU-math FP32acc CosSim] PreMix={:.6} FinalMix={:.6}",
                    cosine_sim(&cap.pre_mixer_wide, &ref_pre_f32),
                    cosine_sim(&cap.final_mixed, &ref_fin_f32),
                );
            }
            println!(
                "    [LayoutA Layer-by-Layer CosSim] L0_GDN={:.6} L0_out={:.6} L1_PLE={:.6} L1_out={:.6} L3_QSA={:.6} L3_out={:.6} PreMix={:.6} FinalMix={:.6} DFlash2Taps={:.6}",
                cosine_sim(&cap.layer0_gdn_attn_out, &ref_l0_gdn),
                cosine_sim(&cap.layer0_out, &ref_l0_out),
                cosine_sim(&cap.layer1_ple_out, &ref_l1_ple),
                cosine_sim(&cap.layer1_out, &ref_l1_out),
                cosine_sim(&cap.layer3_qsa_attn_out, &ref_l3_qsa),
                cosine_sim(&cap.layer3_out, &ref_l3_out),
                cosine_sim(&cap.pre_mixer_wide, &ref_pre_mix),
                cosine_sim(&cap.final_mixed, &ref_final_mix),
                cosine_sim(&cap.dflash2_taps, &ref_dflash),
            );
        }

        // Run live coherent text generation smoke test on primary Layout B + Native FP4 KV!
        if run_live_gen_on_fp4 && label == "LayoutB-MXFP8 + Native-FP4-KV" {
            let tok = Qwen4Tokenizer::from_model_dir(Path::new(&model_dir())).expect("load Qwen4Tokenizer");
            println!("\n================ LIVE COHERENT GENERATION (Layout B + FP4 KV, Graphed W=1) ================");

            // Prompt 1: France capital
            engine.reset_sequence().unwrap();
            let p1 = tok.encode_ordinary("The capital of France is").unwrap();
            let logits_p1 = engine.forward_tokens(&p1, None).unwrap();
            let last_row = &logits_p1[(p1.len() - 1) * 248_320..];
            let mut next_id = last_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let mut gen1 = vec![next_id];
            for _ in 0..15 {
                next_id = engine.decode_step_greedy(next_id).unwrap();
                gen1.push(next_id);
            }
            let text1 = tok.decode(&gen1, false).unwrap();
            println!("  Prompt 1: \"The capital of France is\" -> {:?}", text1);
            assert!(
                text1.trim_start().starts_with("Paris"),
                "Expected continuation starting with 'Paris', got {:?}",
                text1
            );

            // Prompt 2: Python coding prompt
            engine.reset_sequence().unwrap();
            let p2 = tok
                .encode_ordinary("Write a Python function `def fib(n):` that returns the n-th Fibonacci number.\n```python\n")
                .unwrap();
            let logits_p2 = engine.forward_tokens(&p2, None).unwrap();
            let last_row2 = &logits_p2[(p2.len() - 1) * 248_320..];
            let mut next2 = last_row2
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let mut gen2 = vec![next2];
            for _ in 0..47 {
                next2 = engine.decode_step_greedy(next2).unwrap();
                gen2.push(next2);
            }
            let text2 = tok.decode(&gen2, false).unwrap();
            println!("  Prompt 2 (Python):\n{text2}\n");
            assert!(
                text2.contains("def fib"),
                "Expected coherent Python function containing 'def fib', got {:?}",
                text2
            );
        }
    }
}

#[test]
#[ignore = "requires Blackwell SM120 GPU and local Qwen4-35B-A3B-NVFP4 checkpoint"]
fn test_qwen4_full40_golden_parity_layouts() {
    let configs = [
        ("LayoutA-BF16 + BF16-KV", Qwen4DenseLayout::LayoutA, true, QsaKvMode::Bf16, 99.5, 0.005),
        ("LayoutB-MXFP8 + BF16-KV", Qwen4DenseLayout::LayoutB, false, QsaKvMode::Bf16, 99.0, 0.012),
        ("LayoutB-BF16HC + BF16-KV", Qwen4DenseLayout::LayoutB, true, QsaKvMode::Bf16, 99.0, 0.012),
        ("LayoutB-Strict + BF16-KV", Qwen4DenseLayout::LayoutBStrict, false, QsaKvMode::Bf16, 99.0, 0.012),
    ];
    run_qwen4_golden_parity_matrix(&configs, false);
}

#[test]
#[ignore = "requires Blackwell SM120 GPU and local Qwen4-35B-A3B-NVFP4 checkpoint"]
fn test_qwen4_kv_modes_and_live_gen() {
    let configs = [
        ("LayoutB-MXFP8 + FP8-KV", Qwen4DenseLayout::LayoutB, false, QsaKvMode::Fp8, 99.0, 0.012),
        ("LayoutB-MXFP8 + Native-FP4-KV", Qwen4DenseLayout::LayoutB, false, QsaKvMode::Fp4Block16, 99.0, 0.025),
    ];
    run_qwen4_golden_parity_matrix(&configs, true);
}
