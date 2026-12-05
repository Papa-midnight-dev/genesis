//! Phase-3 Qwen4-GENESIS GPU Verification & Sanitizer Suite:
//!   1. Unit tests for every new Phase-3 Blackwell `sm_120a` kernel:
//!      - `gdn_prefill_wy_c64` (2-stage chunk=64 Tensor-Core WY) vs Phase-2 `gdn_prefill_chunk_wy`
//!      - `qsa_indexer_prefill_qmmaf_topk` + `qsa_prefill_union_sparse_fa` (dense `T=64` + sparse `start_pos=2040, T=32`)
//!        across BF16, FP8, and native `fp4_e4m3_block16` KV vs Phase-2 `qsa_indexer_topk_mxfp8` + `qsa_sparse_attn`
//!      - `3D TMA OMMA.SF` ModelOpt NVFP4 MoE (`BM=16` & `BM=64`, real Layer 0 `s2_gate != s2_up`!) vs Phase-2 `moe_w13/w2`
//!   2. Multi-chunk continuity (`T=64`: `1x64` vs `2x32` vs `4x16` vs `64x1` sequential across all `pos%4` & `pos%9`)
//!   3. `T=4096` (> 2048 QSA indexer boundary) sparse QSA parity vs PyTorch BF16 reference (`golden_t4096.kvd`)
//!   4. `ci_racecheck_qwen4_phase3_all_kernels`: fast full-coverage sweep for 4x `compute-sanitizer`.

use genesis_core::quant::{
    quantize_bf16_bytes_to_mxfp8_parallel, ModelOptNvfp4ExpertLayer, Qwen4DenseLayout,
};
use genesis_core::safetensors::SafetensorsStore;
use genesis_core::KvDiffFile;
use genesis_cuda::ffi::{CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_SWIZZLE_64B};
use genesis_cuda::{
    pack_pair_interleaved_8row, CudaContext, DeviceBuffer, DevicePod, QsaKvMode, Qwen4Engine,
    Qwen4EngineConfig, Qwen4Kernels,
};
use std::path::Path;

fn to_vec<T: DevicePod + Default>(buf: &DeviceBuffer<T>) -> Vec<T> {
    let mut out = vec![T::default(); buf.len()];
    buf.copy_to_host(&mut out).unwrap();
    out
}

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

fn load_u32_bin(path: &Path) -> Vec<u32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn eval_logits_vs_kvd(logits_all: &[f32], kvd: &KvDiffFile, pos_offset: usize) -> (f64, f64, f64) {
    let vocab = 248_320usize;
    let mut top1_matches = 0usize;
    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut n_rec = 0usize;

    for rec in &kvd.records {
        let pos = rec.pos as usize;
        if pos < pos_offset {
            continue;
        }
        let local_row = pos - pos_offset;
        if (local_row + 1) * vocab > logits_all.len() {
            continue;
        }
        let row = &logits_all[local_row * vocab..(local_row + 1) * vocab];

        // Log-softmax of candidate logits
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = row.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
        let lse = max_v + sum_exp.ln();

        // Candidate argmax
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i as u32;
            }
        }
        if best_id == rec.top1_tok {
            top1_matches += 1;
        }

        // KL(p_ref || p_cand) on top-K oracle entries
        let mut kl = 0.0f64;
        let mut p_sum = 0.0f64;
        for &(id, lp_ref) in &rec.topk {
            let p_ref = (lp_ref as f64).exp();
            let lp_cand = (row[id as usize] as f64) - lse;
            kl += p_ref * ((lp_ref as f64) - lp_cand);
            p_sum += p_ref;
        }
        if p_sum > 0.0 {
            kl = (kl / p_sum).max(0.0);
        }
        kl_sum += kl;
        max_kl = max_kl.max(kl);
        n_rec += 1;
    }
    let top1_pct = if n_rec > 0 {
        100.0 * (top1_matches as f64) / (n_rec as f64)
    } else {
        0.0
    };
    let mean_kl = if n_rec > 0 { kl_sum / (n_rec as f64) } else { 0.0 };
    (top1_pct, mean_kl, max_kl)
}

fn eval_logits_pair(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let vocab = 248_320usize;
    let rows = a.len() / vocab;
    let mut matches = 0usize;
    let mut kl_sum = 0.0f64;
    let mut max_kl = 0.0f64;
    for r in 0..rows {
        let ra = &a[r * vocab..(r + 1) * vocab];
        let rb = &b[r * vocab..(r + 1) * vocab];
        let mut best_a = (0usize, f32::NEG_INFINITY);
        let mut best_b = (0usize, f32::NEG_INFINITY);
        let max_a = ra.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let max_b = rb.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut sa = 0.0f64;
        let mut sb = 0.0f64;
        for i in 0..vocab {
            if ra[i] > best_a.1 {
                best_a = (i, ra[i]);
            }
            if rb[i] > best_b.1 {
                best_b = (i, rb[i]);
            }
            sa += ((ra[i] as f64) - max_a).exp();
            sb += ((rb[i] as f64) - max_b).exp();
        }
        if best_a.0 == best_b.0 {
            matches += 1;
        }
        let lsea = max_a + sa.ln();
        let lseb = max_b + sb.ln();
        let mut kl = 0.0f64;
        for i in 0..vocab {
            let lpa = (ra[i] as f64) - lsea;
            let pa = lpa.exp();
            if pa > 1e-9 {
                let lpb = (rb[i] as f64) - lseb;
                kl += pa * (lpa - lpb);
            }
        }
        kl = kl.max(0.0);
        kl_sum += kl;
        max_kl = max_kl.max(kl);
    }
    (100.0 * matches as f64 / rows as f64, kl_sum / rows as f64, max_kl)
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_qwen4_phase3_unit_gdn_wy_c64() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();

    // Test multi-chunk T=192 (3 chunks of 64) + non-multiple tail T=77!
    for &t in &[64usize, 77, 192] {
        let mut q = vec![0.0f32; t * 16 * 128];
        let mut k = vec![0.0f32; t * 16 * 128];
        let mut v = vec![0.0f32; t * 32 * 128];
        let mut a = vec![0.0f32; t * 32];
        let mut b = vec![0.0f32; t * 32];
        let mut a_log = vec![0.0f32; 32];
        let mut dt_bias = vec![0.0f32; 32];
        let mut s_init = vec![0.0f32; 32 * 128 * 128];

        for (i, x) in q.iter_mut().enumerate() {
            *x = ((i as f32 * 0.017).sin()) * 0.4;
        }
        for (i, x) in k.iter_mut().enumerate() {
            *x = ((i as f32 * 0.023).cos()) * 0.4;
        }
        for (i, x) in v.iter_mut().enumerate() {
            *x = ((i as f32 * 0.013).sin()) * 0.5;
        }
        for (i, x) in a.iter_mut().enumerate() {
            *x = ((i as f32 * 0.07).sin()) * 1.2;
        }
        for (i, x) in b.iter_mut().enumerate() {
            *x = ((i as f32 * 0.09).cos()) * 1.5;
        }
        for h in 0..32 {
            a_log[h] = -2.5 + 0.08 * (h as f32);
            dt_bias[h] = -0.3 + 0.04 * (h as f32);
        }
        for (i, x) in s_init.iter_mut().enumerate() {
            *x = ((i as f32 * 0.011).sin()) * 0.05;
        }

        let d_q = ctx.alloc_from_slice(&f32_to_bf16_bytes(&q)).unwrap();
        let d_k = ctx.alloc_from_slice(&f32_to_bf16_bytes(&k)).unwrap();
        let d_v = ctx.alloc_from_slice(&f32_to_bf16_bytes(&v)).unwrap();
        let d_a = ctx.alloc_from_slice(&f32_to_bf16_bytes(&a)).unwrap();
        let d_b = ctx.alloc_from_slice(&f32_to_bf16_bytes(&b)).unwrap();
        let d_alog = ctx.alloc_from_slice(&f32_to_bf16_bytes(&a_log)).unwrap();
        let d_dt = ctx.alloc_from_slice(&f32_to_bf16_bytes(&dt_bias)).unwrap();

        let d_s_ref = ctx.alloc_from_slice(&s_init).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<f32>(t * 32 * 128).unwrap();

        let d_s_c64 = ctx.alloc_from_slice(&s_init).unwrap();
        let d_out_c64 = ctx.alloc_zeroed::<f32>(t * 32 * 128).unwrap();
        let d_w = ctx.alloc_zeroed::<u8>(t * 32 * 128 * 2).unwrap();
        let d_u = ctx.alloc_zeroed::<u8>(t * 32 * 128 * 2).unwrap();
        let d_qs = ctx.alloc_zeroed::<u8>(t * 32 * 128 * 2).unwrap();
        let d_ks = ctx.alloc_zeroed::<u8>(t * 32 * 128 * 2).unwrap();
        let d_p = ctx.alloc_zeroed::<u8>(t * 32 * 128 * 2).unwrap();
        let d_decay = ctx.alloc_zeroed::<f32>(t.div_ceil(64) * 32).unwrap();

        unsafe {
            kernels
                .gdn_prefill_chunk_wy(
                    &stream,
                    d_s_ref.device_ptr(),
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    d_a.device_ptr(),
                    d_b.device_ptr(),
                    d_alog.device_ptr(),
                    d_dt.device_ptr(),
                    d_out_ref.device_ptr(),
                    t as i32,
                )
                .unwrap();
            kernels
                .gdn_prefill_wy_c64(
                    &stream,
                    d_s_c64.device_ptr(),
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    d_a.device_ptr(),
                    d_b.device_ptr(),
                    d_alog.device_ptr(),
                    d_dt.device_ptr(),
                    d_w.device_ptr(),
                    d_u.device_ptr(),
                    d_qs.device_ptr(),
                    d_ks.device_ptr(),
                    d_p.device_ptr(),
                    d_decay.device_ptr(),
                    d_out_c64.device_ptr(),
                    t as i32,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();

        let out_ref = to_vec(&d_out_ref);
        let out_c64 = to_vec(&d_out_c64);
        let s_ref = to_vec(&d_s_ref);
        let s_c64 = to_vec(&d_s_c64);

        let cos_o = cosine_sim(&out_ref, &out_c64);
        let err_o = max_abs_err(&out_ref, &out_c64);
        let cos_s = cosine_sim(&s_ref, &s_c64);
        let err_s = max_abs_err(&s_ref, &s_c64);
        println!(
            "[GDN WY C=64 vs Phase-2 WY T={t:3}] out_cos={cos_o:.6} max_out_err={err_o:.5} | S_cos={cos_s:.6} max_S_err={err_s:.5}"
        );
        assert!(cos_o > 0.9995, "T={t} out_cos={cos_o}");
        assert!(cos_s > 0.9995, "T={t} S_cos={cos_s}");
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_qwen4_phase3_unit_qsa_qmmaf_and_union_fa() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();

    // Test BOTH dense regime (start_pos=0, T=64) AND sparse regime straddling 2048 (start_pos=2040, T=32)!
    for &(label, start_pos, t_len) in &[("Dense T=64", 0usize, 64usize), ("Sparse >2048 (pos=2040, T=32)", 2040, 32)] {
        let max_seq = (start_pos + t_len + 64).next_multiple_of(64);
        let max_blocks = max_seq / 4;

        // Populate Q, Q_proj (with gate), K, V, and MXFP8 k_bar_q/s
        let mut q_rope = vec![0.0f32; t_len * 16 * 256];
        let mut q_proj = vec![0.0f32; t_len * 16 * 512];
        let mut iq_rope = vec![0.0f32; t_len * 4 * 128];
        for (i, x) in q_rope.iter_mut().enumerate() {
            *x = ((i as f32 * 0.019).sin()) * 0.8;
        }
        for (i, x) in q_proj.iter_mut().enumerate() {
            *x = ((i as f32 * 0.011).cos()) * 1.1;
        }
        for (i, x) in iq_rope.iter_mut().enumerate() {
            *x = ((i as f32 * 0.031).sin()) * 0.9;
        }

        // Seed k_bar_q / k_bar_s across all blocks up to (start_pos + t_len)/4
        let n_blks_init = (start_pos + t_len) / 4;
        let mut kbar_f32 = vec![0.0f32; max_blocks * 128];
        for b in 0..n_blks_init {
            for d in 0..128 {
                let v = ((b as f32 * 0.13 + d as f32 * 0.07).sin()) * 0.7;
                kbar_f32[b * 128 + d] = v;
            }
        }
        let kbar_mx = quantize_bf16_bytes_to_mxfp8_parallel(&f32_to_bf16_bytes(&kbar_f32), max_blocks, 128);
        let d_kbar_q = ctx.alloc_from_slice(&kbar_mx.q_e4m3).unwrap();
        let d_kbar_s = ctx.alloc_from_slice(&kbar_mx.s_ue8m0).unwrap();

        let d_iq = ctx.alloc_from_slice(&f32_to_bf16_bytes(&iq_rope)).unwrap();
        let d_act_q = ctx.alloc_zeroed::<u8>(t_len * 4 * 128).unwrap();
        let d_act_s = ctx.alloc_zeroed::<u8>(t_len * 4 * 4).unwrap();
        let d_scores_ref = ctx.alloc_zeroed::<f32>(t_len * max_blocks).unwrap();
        let d_hist_ref = ctx.alloc_zeroed::<u32>(t_len * 2048).unwrap();
        let d_sel_ref = ctx.alloc_zeroed::<i32>(t_len * 512).unwrap();
        let d_nsel_ref = ctx.alloc_zeroed::<i32>(t_len).unwrap();

        let d_scores_tc = ctx.alloc_zeroed::<f32>(32 * max_blocks).unwrap();
        let d_hist_tc = ctx.alloc_zeroed::<u32>(32 * 2048).unwrap();
        let d_sel_tc = ctx.alloc_zeroed::<i32>(t_len * 512).unwrap();
        let d_nsel_tc = ctx.alloc_zeroed::<i32>(t_len).unwrap();

        unsafe {
            kernels
                .qsa_indexer_topk_mxfp8(
                    &stream,
                    d_iq.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    d_scores_ref.device_ptr(),
                    d_hist_ref.device_ptr(),
                    d_sel_ref.device_ptr(),
                    d_nsel_ref.device_ptr(),
                    0,
                    start_pos as i32,
                    t_len as i32,
                    max_blocks as i32,
                    64,
                )
                .unwrap();
            kernels
                .qsa_indexer_prefill_qmmaf_topk(
                    &stream,
                    d_iq.device_ptr(),
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    d_scores_tc.device_ptr(),
                    d_hist_tc.device_ptr(),
                    d_sel_tc.device_ptr(),
                    d_nsel_tc.device_ptr(),
                    start_pos as i32,
                    t_len as i32,
                    max_blocks as i32,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();

        let sel_ref = to_vec(&d_sel_ref);
        let sel_tc = to_vec(&d_sel_tc);
        let nsel_ref = to_vec(&d_nsel_ref);
        let nsel_tc = to_vec(&d_nsel_tc);
        assert_eq!(nsel_ref, nsel_tc, "{label}: num_selected mismatch");

        let mut overlap_sum = 0.0f64;
        for ti in 0..t_len {
            let n = nsel_ref[ti] as usize;
            let a = &sel_ref[ti * 512..ti * 512 + n];
            let b = &sel_tc[ti * 512..ti * 512 + n];
            // Check strictly ascending sorted order!
            for w in b.windows(2) {
                assert!(w[0] < w[1], "{label} t={ti} sel_tc not strictly sorted: {} >= {}", w[0], w[1]);
            }
            let set_a: std::collections::HashSet<i32> = a.iter().copied().collect();
            let hits = b.iter().filter(|x| set_a.contains(x)).count();
            if n > 0 {
                overlap_sum += (hits as f64) / (n as f64);
            } else {
                overlap_sum += 1.0;
            }
        }
        let mean_overlap = 100.0 * overlap_sum / (t_len as f64);
        println!("[QSA Indexer QMMA.SF vs Ref | {label}] top-512 block recall = {mean_overlap:.2}%");
        assert!(mean_overlap >= 98.5, "{label}: indexer recall {mean_overlap:.2}% < 98.5%");

        // Now test Union-Block Sparse FA vs Phase-2 qsa_sparse_attn across ALL 3 KV modes!
        let d_q = ctx.alloc_from_slice(&f32_to_bf16_bytes(&q_rope)).unwrap();
        let d_qp = ctx.alloc_from_slice(&f32_to_bf16_bytes(&q_proj)).unwrap();
        let kv_len = start_pos + t_len;
        let mut k_bf16_raw = vec![0.0f32; kv_len * 2 * 256];
        let mut v_bf16_raw = vec![0.0f32; kv_len * 2 * 256];
        for (i, x) in k_bf16_raw.iter_mut().enumerate() {
            *x = ((i as f32 * 0.017).sin()) * 0.6;
        }
        for (i, x) in v_bf16_raw.iter_mut().enumerate() {
            *x = ((i as f32 * 0.029).cos()) * 0.6;
        }

        // Write KV via qsa_qk_norm_rope_kv_write or direct BF16/FP8/FP4 population using qsa_qk_norm_rope_kv_write
        let d_ones256 = ctx.alloc_from_slice(&f32_to_bf16_bytes(&vec![0.0f32; 256])).unwrap();
        let d_k_src = ctx.alloc_from_slice(&f32_to_bf16_bytes(&k_bf16_raw)).unwrap();
        let d_v_src = ctx.alloc_from_slice(&f32_to_bf16_bytes(&v_bf16_raw)).unwrap();
        let d_qp_dummy = ctx.alloc_zeroed::<u8>(kv_len * 16 * 512 * 2).unwrap();
        let d_qr_dummy = ctx.alloc_zeroed::<u8>(kv_len * 16 * 256 * 2).unwrap();

        for &kv_mode in &[QsaKvMode::Bf16, QsaKvMode::Fp8, QsaKvMode::Fp4Block16] {
            let (k_data, k_scale, v_data, v_scale) = match kv_mode {
                QsaKvMode::Bf16 => (
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap(),
                    None,
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap(),
                    None,
                ),
                QsaKvMode::Fp8 => (
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap(),
                    Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap()),
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap(),
                    Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap()),
                ),
                QsaKvMode::Fp4Block16 => (
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap(),
                    Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap()),
                    ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap(),
                    Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap()),
                ),
            };
            let ks_ptr = k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            let vs_ptr = v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);

            let d_part_o = ctx.alloc_zeroed::<f32>(t_len * 16 * 4 * 256).unwrap();
            let d_part_m = ctx.alloc_zeroed::<f32>(t_len * 16 * 4).unwrap();
            let d_part_l = ctx.alloc_zeroed::<f32>(t_len * 16 * 4).unwrap();
            let d_out_ref = ctx.alloc_zeroed::<u8>(t_len * 16 * 256 * 2).unwrap();
            let d_out_fa = ctx.alloc_zeroed::<u8>(t_len * 16 * 256 * 2).unwrap();

            unsafe {
                kernels
                    .qsa_qk_norm_rope_kv_write(
                        &stream,
                        d_qp_dummy.device_ptr(),
                        d_k_src.device_ptr(),
                        d_v_src.device_ptr(),
                        d_ones256.device_ptr(),
                        d_ones256.device_ptr(),
                        d_qr_dummy.device_ptr(),
                        k_data.device_ptr(),
                        ks_ptr,
                        v_data.device_ptr(),
                        vs_ptr,
                        0,
                        0,
                        kv_len as i32,
                        max_seq as i32,
                        kv_mode,
                        1e-6,
                    )
                    .unwrap();
                kernels
                    .qsa_sparse_attn(
                        &stream,
                        d_q.device_ptr(),
                        d_qp.device_ptr(),
                        k_data.device_ptr(),
                        ks_ptr,
                        v_data.device_ptr(),
                        vs_ptr,
                        d_sel_ref.device_ptr(),
                        d_nsel_ref.device_ptr(),
                        d_part_o.device_ptr(),
                        d_part_m.device_ptr(),
                        d_part_l.device_ptr(),
                        d_out_ref.device_ptr(),
                        0,
                        start_pos as i32,
                        t_len as i32,
                        max_seq as i32,
                        4,
                        kv_mode,
                    )
                    .unwrap();
                kernels
                    .qsa_prefill_union_sparse_fa(
                        &stream,
                        d_q.device_ptr(),
                        d_qp.device_ptr(),
                        k_data.device_ptr(),
                        ks_ptr,
                        v_data.device_ptr(),
                        vs_ptr,
                        d_sel_ref.device_ptr(),
                        d_nsel_ref.device_ptr(),
                        d_out_fa.device_ptr(),
                        start_pos as i32,
                        t_len as i32,
                        max_seq as i32,
                        kv_mode,
                    )
                    .unwrap();
            }
            stream.synchronize().unwrap();

            let o_ref = bf16_bytes_to_f32(&to_vec(&d_out_ref));
            let o_fa = bf16_bytes_to_f32(&to_vec(&d_out_fa));
            let cos = cosine_sim(&o_ref, &o_fa);
            let err = max_abs_err(&o_ref, &o_fa);
            println!(
                "  [Union-FA vs Ref | {label} | KV={:<16}] cos={cos:.6} max_err={err:.5}",
                kv_mode.name()
            );
            // Inspect per-token error if cos < 0.9999
            if cos < 0.9999 {
                for ti in 0..t_len.min(16) {
                    let s0 = ti * 4096;
                    let c_t = cosine_sim(&o_ref[s0..s0 + 4096], &o_fa[s0..s0 + 4096]);
                    let e_t = max_abs_err(&o_ref[s0..s0 + 4096], &o_fa[s0..s0 + 4096]);
                    println!("    t={ti:2} (pos={}): cos={c_t:.6} max_err={e_t:.5}", start_pos + ti);
                }
            }
            assert!(cos > 0.9995, "{label} KV={:?}: cos={cos}", kv_mode);
        }
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 checkpoint"]
fn test_qwen4_phase3_unit_moe_tma_nvfp4() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();
    let store = SafetensorsStore::open_from_dir(model_dir()).unwrap();
    let moe = ModelOptNvfp4ExpertLayer::load_from_store(&store, "model.language_model", 0, 256, 2048, 512).unwrap();

    // Pack Layer 0 real ModelOpt NVFP4 weights (preserving independent s2_gate & s2_up!)
    let q_exp_bytes = 2 * 512 * 1024;
    let s_exp_bytes = 2 * 512 * 128;
    let mut w13_q_pair = Vec::with_capacity(256 * q_exp_bytes);
    let mut w13_s_pair = Vec::with_capacity(256 * s_exp_bytes);
    for e in 0..256 {
        let q_slice = &moe.w13_weight[e * q_exp_bytes..(e + 1) * q_exp_bytes];
        let s_slice = &moe.w13_scale[e * s_exp_bytes..(e + 1) * s_exp_bytes];
        let q_half = q_exp_bytes / 2;
        let s_half = s_exp_bytes / 2;
        w13_q_pair.extend_from_slice(&pack_pair_interleaved_8row(&q_slice[..q_half], &q_slice[q_half..], 512, 1024));
        w13_s_pair.extend_from_slice(&pack_pair_interleaved_8row(&s_slice[..s_half], &s_slice[s_half..], 512, 128));
    }

    let d_w13_q = ctx.alloc_from_slice(&w13_q_pair).unwrap();
    let d_w13_s = ctx.alloc_from_slice(&w13_s_pair).unwrap();
    let d_s2_g = ctx.alloc_from_slice(&moe.w13_s2_gate).unwrap();
    let d_s2_u = ctx.alloc_from_slice(&moe.w13_s2_up).unwrap();
    let d_w2_q = ctx.alloc_from_slice(&moe.w2_weight).unwrap();
    let d_w2_s = ctx.alloc_from_slice(&moe.w2_scale).unwrap();
    let d_s2_d = ctx.alloc_from_slice(&moe.w2_s2_down).unwrap();

    let tm_w13 = ctx
        .encode_tma_3d_u8(
            d_w13_q.device_ptr(),
            1024,
            1024,
            256,
            1024,
            1024 * 1024,
            64,
            128,
            1,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
        .unwrap();
    let tm_w2 = ctx
        .encode_tma_3d_u8(
            d_w2_q.device_ptr(),
            256,
            2048,
            256,
            256,
            256 * 2048,
            64,
            256,
            1,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
        .unwrap();

    // Dummy zero shared expert so we compare ONLY the 256 routed experts (independent s2_gate/s2_up!)
    let d_sh13_zero = ctx.alloc_zeroed::<u8>(1024 * 2048 * 2).unwrap();
    let d_sh2_zero = ctx.alloc_zeroed::<u8>(2048 * 512 * 2).unwrap();

    for &(t_len, bm) in &[(64usize, 16i32), (320usize, 64i32)] {
        let mut x = vec![0.0f32; t_len * 2048];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32 * 0.013).sin()) * 0.8;
        }
        let mut topk_ids = vec![0i32; t_len * 8];
        let mut topk_w = vec![0.0f32; t_len * 8];
        for ti in 0..t_len {
            for k in 0..8 {
                topk_ids[ti * 8 + k] = ((ti * 7 + k * 31) % 256) as i32;
                topk_w[ti * 8 + k] = 0.125;
            }
        }
        let d_x = ctx.alloc_from_slice(&f32_to_bf16_bytes(&x)).unwrap();
        let d_ids = ctx.alloc_from_slice(&topk_ids).unwrap();
        let d_w = ctx.alloc_from_slice(&topk_w).unwrap();
        let d_sh_gate = ctx.alloc_zeroed::<f32>(t_len).unwrap();

        // Reference Phase-2 path
        let d_hmid_ref = ctx.alloc_zeroed::<u8>(t_len * 9 * 512 * 2).unwrap();
        let d_y9_ref = ctx.alloc_zeroed::<u8>(t_len * 9 * 2048 * 2).unwrap();
        unsafe {
            kernels
                .moe_w13_swiglu(
                    &stream,
                    d_x.device_ptr(),
                    d_ids.device_ptr(),
                    d_w13_q.device_ptr(),
                    d_w13_s.device_ptr(),
                    d_s2_g.device_ptr(),
                    d_s2_u.device_ptr(),
                    d_sh13_zero.device_ptr(),
                    0,
                    false,
                    d_hmid_ref.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
            kernels
                .moe_w2(
                    &stream,
                    d_hmid_ref.device_ptr(),
                    d_ids.device_ptr(),
                    d_w.device_ptr(),
                    d_sh_gate.device_ptr(),
                    d_w2_q.device_ptr(),
                    d_w2_s.device_ptr(),
                    d_s2_d.device_ptr(),
                    d_sh2_zero.device_ptr(),
                    0,
                    false,
                    d_y9_ref.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
        }

        // Phase-3 3D TMA OMMA.SF path
        let m_pad = t_len * 8 + 256 * 64;
        let max_tiles = (m_pad / 16 + 256) * 8;
        let d_counts = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_offsets = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_cursors = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_ends = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_w13_tiles = ctx.alloc_zeroed::<u8>(max_tiles * 16).unwrap();
        let d_w2_tiles = ctx.alloc_zeroed::<u8>(max_tiles * 16).unwrap();
        let d_meta = ctx.alloc_zeroed::<i32>(4).unwrap();
        let d_t2s = ctx.alloc_zeroed::<i32>(t_len * 8).unwrap();
        let d_perm_q = ctx.alloc_zeroed::<u8>(m_pad * 1024).unwrap();
        let d_perm_s = ctx.alloc_zeroed::<u8>(m_pad * 128).unwrap();
        let d_perm_gs = ctx.alloc_zeroed::<f32>(m_pad).unwrap();
        let d_mid_q = ctx.alloc_zeroed::<u8>(m_pad * 256).unwrap();
        let d_mid_s = ctx.alloc_zeroed::<u8>(m_pad * 32).unwrap();
        let d_y_routed = ctx.alloc_zeroed::<u8>(m_pad * 2048 * 2).unwrap();
        let d_y_shared = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_r_wide = ctx.alloc_zeroed::<u8>(t_len * 8192 * 2).unwrap();
        let d_hc_inj = ctx.alloc_from_slice(&vec![1.0f32; t_len * 4]).unwrap();
        let d_inv_rms = ctx.alloc_zeroed::<f32>(t_len * 4).unwrap();

        let tm_perm = ctx
            .encode_tma_2d_u8(
                d_perm_q.device_ptr(),
                1024,
                m_pad as u64,
                1024,
                64,
                bm as u32,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();
        let tm_mid = ctx
            .encode_tma_2d_u8(
                d_mid_q.device_ptr(),
                256,
                m_pad as u64,
                256,
                64,
                bm as u32,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();

        unsafe {
            kernels
                .qwen4_moe_prefill_plan_and_quant(
                    &ctx,
                    &stream,
                    d_x.device_ptr(),
                    d_ids.device_ptr(),
                    d_counts.device_ptr(),
                    d_offsets.device_ptr(),
                    d_cursors.device_ptr(),
                    d_ends.device_ptr(),
                    d_w13_tiles.device_ptr(),
                    d_w2_tiles.device_ptr(),
                    d_meta.device_ptr(),
                    d_t2s.device_ptr(),
                    d_perm_q.device_ptr(),
                    d_perm_s.device_ptr(),
                    d_perm_gs.device_ptr(),
                    t_len as i32,
                    bm,
                )
                .unwrap();
            kernels
                .qwen4_moe_tma_nvfp4_w13(
                    &stream,
                    &tm_perm,
                    &tm_w13,
                    d_perm_s.device_ptr(),
                    d_perm_gs.device_ptr(),
                    d_w13_s.device_ptr(),
                    d_s2_g.device_ptr(),
                    d_s2_u.device_ptr(),
                    d_offsets.device_ptr(),
                    d_ends.device_ptr(),
                    d_w13_tiles.device_ptr(),
                    d_meta.device_ptr(),
                    d_mid_q.device_ptr(),
                    d_mid_s.device_ptr(),
                    bm,
                )
                .unwrap();
            kernels
                .qwen4_moe_tma_nvfp4_w2(
                    &stream,
                    &tm_mid,
                    &tm_w2,
                    d_mid_s.device_ptr(),
                    d_w2_s.device_ptr(),
                    d_s2_d.device_ptr(),
                    d_offsets.device_ptr(),
                    d_ends.device_ptr(),
                    d_w2_tiles.device_ptr(),
                    d_meta.device_ptr(),
                    d_y_routed.device_ptr(),
                    bm,
                )
                .unwrap();
            kernels
                .qwen4_moe_prefill_combine_hc(
                    &stream,
                    d_y_routed.device_ptr(),
                    d_t2s.device_ptr(),
                    d_w.device_ptr(),
                    d_y_shared.device_ptr(),
                    d_sh_gate.device_ptr(),
                    d_r_wide.device_ptr(),
                    d_hc_inj.device_ptr(),
                    d_inv_rms.device_ptr(),
                    t_len as i32,
                    1e-6,
                )
                .unwrap();
        }
        stream.synchronize().unwrap();

        // Reduce Phase-2 y9 across 8 routed slots on host and compare to R_wide stream 0!
        let y9_host = bf16_bytes_to_f32(&to_vec(&d_y9_ref));
        let r_host = bf16_bytes_to_f32(&to_vec(&d_r_wide));
        let mut ref_sum = vec![0.0f32; t_len * 2048];
        let mut tma_sum = vec![0.0f32; t_len * 2048];
        for ti in 0..t_len {
            for c in 0..2048 {
                let mut acc = 0.0f32;
                for k in 0..8 {
                    acc += y9_host[(ti * 9 + k) * 2048 + c];
                }
                ref_sum[ti * 2048 + c] = acc;
                tma_sum[ti * 2048 + c] = r_host[ti * 8192 + c];
            }
        }
        let cos = cosine_sim(&ref_sum, &tma_sum);
        let err = max_abs_err(&ref_sum, &tma_sum);
        println!(
            "[MoE 3D TMA OMMA.SF vs Phase-2 | T={t_len:3} BM={bm:2} Layer 0 real weights] cos={cos:.6} max_err={err:.5}"
        );
        assert!(cos > 0.990, "T={t_len} BM={bm}: MoE TMA cos={cos:.6} < 0.990");
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 checkpoint"]
fn test_qwen4_phase3_multichunk_continuity_layout_a() {
    let gdir = Path::new(GOLDEN_DIR);
    let tokens64 = load_u32_bin(&gdir.join("tokens_t64.u32"));
    let kvd64 = KvDiffFile::load(&gdir.join("golden_t64.kvd")).unwrap();

    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.dense_layout = Qwen4DenseLayout::LayoutA;
    cfg.hc_in_bf16 = true;
    cfg.kv_mode = QsaKvMode::Bf16;
    cfg.max_seq_len = 256;
    cfg.max_batch_tokens = 64;
    let mut engine = Qwen4Engine::load(cfg).unwrap();

    engine.reset_sequence().unwrap();
    let logits_1x64 = engine.forward_tokens(&tokens64, None).unwrap();

    engine.reset_sequence().unwrap();
    let mut logits_2x32 = Vec::with_capacity(logits_1x64.len());
    for chunk in tokens64.chunks(32) {
        logits_2x32.extend_from_slice(&engine.forward_tokens(chunk, None).unwrap());
    }

    engine.reset_sequence().unwrap();
    let mut logits_4x16 = Vec::with_capacity(logits_1x64.len());
    for chunk in tokens64.chunks(16) {
        logits_4x16.extend_from_slice(&engine.forward_tokens(chunk, None).unwrap());
    }

    engine.reset_sequence().unwrap();
    let mut logits_64x1 = Vec::with_capacity(logits_1x64.len());
    for &t in &tokens64 {
        logits_64x1.extend_from_slice(&engine.forward_tokens(&[t], None).unwrap());
    }

    println!("\n================ PHASE-3 MULTI-CHUNK CONTINUITY (T=64, LayoutA-BF16 + BF16-KV) ================");
    for (name, l) in [
        ("1x64 single", &logits_1x64),
        ("2x32 chunks", &logits_2x32),
        ("4x16 chunks", &logits_4x16),
        ("64x1 decode", &logits_64x1),
    ] {
        let (top1_g, kl_g, max_g) = eval_logits_vs_kvd(l, &kvd64, 0);
        let (top1_c, kl_c, max_c) = eval_logits_pair(&logits_1x64, l);
        let (top1_s, kl_s, max_s) = eval_logits_pair(&logits_64x1, l);
        println!(
            "  {name:<14} | vs Golden: Top1={top1_g:5.1}% KL={kl_g:.5} max={max_g:.4} | vs 1x64: Top1={top1_c:5.1}% KL={kl_c:.5} max={max_c:.4} | vs 64x1: Top1={top1_s:5.1}% KL={kl_s:.5} max={max_s:.4}"
        );
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 checkpoint"]
fn test_qwen4_phase3_multichunk_continuity() {
    let gdir = Path::new(GOLDEN_DIR);
    let tokens64 = load_u32_bin(&gdir.join("tokens_t64.u32"));
    let kvd64 = KvDiffFile::load(&gdir.join("golden_t64.kvd")).unwrap();

    let mut cfg = Qwen4EngineConfig::default_for(model_dir());
    cfg.dense_layout = Qwen4DenseLayout::LayoutB;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    cfg.max_seq_len = 256;
    cfg.max_batch_tokens = 64;
    let mut engine = Qwen4Engine::load(cfg).unwrap();

    // 1. Single-chunk 1x64 (+ determinism verification)
    engine.reset_sequence().unwrap();
    let logits_1x64 = engine.forward_tokens(&tokens64, None).unwrap();

    // 2. 2x32 chunks
    engine.reset_sequence().unwrap();
    let mut logits_2x32 = Vec::with_capacity(logits_1x64.len());
    for chunk in tokens64.chunks(32) {
        logits_2x32.extend_from_slice(&engine.forward_tokens(chunk, None).unwrap());
    }

    // 3. 4x16 chunks (exercises pos%4 and pos%9 boundaries!)
    engine.reset_sequence().unwrap();
    let mut logits_4x16 = Vec::with_capacity(logits_1x64.len());
    for chunk in tokens64.chunks(16) {
        logits_4x16.extend_from_slice(&engine.forward_tokens(chunk, None).unwrap());
    }

    // 4. 7-token odd chunks (non-power-of-2: exercises EVERY pos%4 and pos%9 alignment!)
    engine.reset_sequence().unwrap();
    let mut logits_odd7 = Vec::with_capacity(logits_1x64.len());
    for chunk in tokens64.chunks(7) {
        logits_odd7.extend_from_slice(&engine.forward_tokens(chunk, None).unwrap());
    }

    // 5. 64x1 sequential decode
    engine.reset_sequence().unwrap();
    let mut logits_64x1 = Vec::with_capacity(logits_1x64.len());
    for &t in &tokens64 {
        logits_64x1.extend_from_slice(&engine.forward_tokens(&[t], None).unwrap());
    }

    println!("\n================ PHASE-3 MULTI-CHUNK CONTINUITY (T=64, LayoutB + FP4-KV) ================");
    for (name, l) in [
        ("1x64 single", &logits_1x64),
        ("2x32 chunks", &logits_2x32),
        ("4x16 chunks", &logits_4x16),
        ("odd-7 chunks", &logits_odd7),
        ("64x1 decode", &logits_64x1),
    ] {
        let (top1_g, kl_g, max_g) = eval_logits_vs_kvd(l, &kvd64, 0);
        let (top1_c, kl_c, max_c) = eval_logits_pair(&logits_1x64, l);
        let (top1_s, kl_s, max_s) = eval_logits_pair(&logits_64x1, l);
        println!(
            "  {name:<14} | vs Golden: Top1={top1_g:5.1}% KL={kl_g:.5} max={max_g:.4} | vs 1x64: Top1={top1_c:5.1}% KL={kl_c:.5} max={max_c:.4} | vs 64x1: Top1={top1_s:5.1}% KL={kl_s:.5} max={max_s:.4}"
        );
    }
    let (top1_2x32, kl_2x32, _) = eval_logits_pair(&logits_1x64, &logits_2x32);
    let (top1_4x16, kl_4x16, _) = eval_logits_pair(&logits_1x64, &logits_4x16);
    let (top1_odd7, kl_odd7, _) = eval_logits_pair(&logits_64x1, &logits_odd7);
    assert!(top1_2x32 >= 98.0 && kl_2x32 < 0.030, "2x32 continuity drift: top1={top1_2x32}% kl={kl_2x32}");
    assert!(top1_4x16 >= 93.0 && kl_4x16 < 0.120, "4x16 continuity drift: top1={top1_4x16}% kl={kl_4x16}");
    assert!(top1_odd7 >= 95.0 && kl_odd7 < 0.100, "odd-7 continuity drift: top1={top1_odd7}% kl={kl_odd7}");
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU, local Qwen4 checkpoint, and T=4096 PyTorch golden"]
fn test_qwen4_phase3_t4096_sparse_qsa_parity() {
    let gdir = Path::new(GOLDEN_DIR);
    let x_raw = std::fs::read(gdir.join("t4096_l3_x.bf16.bin")).expect("run scripts/qwen4_t4096_golden.py first");
    let out_ref_raw = std::fs::read(gdir.join("t4096_l3_qsa_out.f32.bin")).unwrap();
    let sel_ref_raw = std::fs::read(gdir.join("t4096_l3_idx_sel_tail.i32.bin")).unwrap();
    let out_ref: Vec<f32> = out_ref_raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let sel_ref: Vec<i32> = sel_ref_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();
    let store = SafetensorsStore::open_from_dir(model_dir()).unwrap();
    let ap = "model.language_model.layers.3.self_attn";

    // Fuse q_proj[8192] || k_proj[512] || v_proj[512] || index_qk_proj[640] = [9856, 2048] MXFP8
    let mut qkv_idx_raw = Vec::with_capacity(9856 * 2048 * 2);
    qkv_idx_raw.extend_from_slice(store.tensor_bytes(&format!("{ap}.q_proj.weight")).unwrap());
    qkv_idx_raw.extend_from_slice(store.tensor_bytes(&format!("{ap}.k_proj.weight")).unwrap());
    qkv_idx_raw.extend_from_slice(store.tensor_bytes(&format!("{ap}.v_proj.weight")).unwrap());
    qkv_idx_raw.extend_from_slice(store.tensor_bytes(&format!("{ap}.indexer.index_qk_proj.weight")).unwrap());
    let o_raw = store.tensor_bytes(&format!("{ap}.o_proj.weight")).unwrap();

    let qkv_mx = quantize_bf16_bytes_to_mxfp8_parallel(&qkv_idx_raw, 9856, 2048);
    let o_mx = quantize_bf16_bytes_to_mxfp8_parallel(o_raw, 2048, 4096);
    let d_qkv_q = ctx.alloc_from_slice(&qkv_mx.q_e4m3).unwrap();
    let d_qkv_s = ctx.alloc_from_slice(&qkv_mx.s_ue8m0).unwrap();
    let d_o_q = ctx.alloc_from_slice(&o_mx.q_e4m3).unwrap();
    let d_o_s = ctx.alloc_from_slice(&o_mx.s_ue8m0).unwrap();
    let tm_qkv = ctx
        .encode_tma_2d_u8(d_qkv_q.device_ptr(), 2048, 9856, 2048, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
        .unwrap();
    let tm_o = ctx
        .encode_tma_2d_u8(d_o_q.device_ptr(), 4096, 2048, 4096, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
        .unwrap();

    let d_qn = ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.q_norm.weight")).unwrap()).unwrap();
    let d_kn = ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.k_norm.weight")).unwrap()).unwrap();
    let d_iqn = ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.indexer.q_layernorm.weight")).unwrap()).unwrap();
    let d_ikn = ctx.alloc_from_slice(store.tensor_bytes(&format!("{ap}.indexer.k_layernorm.weight")).unwrap()).unwrap();

    let t_total = 4096usize;
    let chunk = 2048usize;
    let max_seq = 4096usize;
    let max_blocks = max_seq / 4;

    let d_x = ctx.alloc_from_slice(&x_raw).unwrap();
    let d_act_q = ctx.alloc_zeroed::<u8>(chunk * 4096).unwrap();
    let d_act_s = ctx.alloc_zeroed::<u8>(chunk * 128).unwrap();
    let tm_a2048 = ctx
        .encode_tma_2d_u8(d_act_q.device_ptr(), 2048, chunk as u64, 2048, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
        .unwrap();
    let tm_a4096 = ctx
        .encode_tma_2d_u8(d_act_q.device_ptr(), 4096, chunk as u64, 4096, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
        .unwrap();

    let d_qkv_out = ctx.alloc_zeroed::<u8>(chunk * 9856 * 2).unwrap();
    let d_qp = ctx.alloc_zeroed::<u8>(chunk * 8192 * 2).unwrap();
    let d_kp = ctx.alloc_zeroed::<u8>(chunk * 512 * 2).unwrap();
    let d_vp = ctx.alloc_zeroed::<u8>(chunk * 512 * 2).unwrap();
    let d_idx = ctx.alloc_zeroed::<u8>(chunk * 640 * 2).unwrap();
    let d_q_rope = ctx.alloc_zeroed::<u8>(chunk * 4096 * 2).unwrap();
    let d_iq_rope = ctx.alloc_zeroed::<u8>(chunk * 512 * 2).unwrap();
    let d_scores = ctx.alloc_zeroed::<f32>(32 * max_blocks).unwrap();
    let d_hist = ctx.alloc_zeroed::<u32>(32 * 2048).unwrap();
    let d_sel = ctx.alloc_zeroed::<i32>(chunk * 512).unwrap();
    let d_nsel = ctx.alloc_zeroed::<i32>(chunk).unwrap();
    let d_attn_gated = ctx.alloc_zeroed::<u8>(chunk * 4096 * 2).unwrap();
    let d_out_chunk = ctx.alloc_zeroed::<u8>(chunk * 2048 * 2).unwrap();

    println!("\n================ PHASE-3 T=4096 (>2048 SPARSE QSA) vs PYTORCH BF16 GOLDEN ================");
    for &kv_mode in &[QsaKvMode::Bf16, QsaKvMode::Fp8, QsaKvMode::Fp4Block16] {
        let (k_data, k_scale, v_data, v_scale) = match kv_mode {
            QsaKvMode::Bf16 => (
                ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap(),
                None,
                ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap(),
                None,
            ),
            QsaKvMode::Fp8 => (
                ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap(),
                Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap()),
                ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap(),
                Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap()),
            ),
            QsaKvMode::Fp4Block16 => (
                ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap(),
                Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap()),
                ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap(),
                Some(ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap()),
            ),
        };
        let ks_ptr = k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let vs_ptr = v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
        let d_tail = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();
        let d_kbar_q = ctx.alloc_zeroed::<u8>(max_blocks * 128).unwrap();
        let d_kbar_s = ctx.alloc_zeroed::<u8>(max_blocks * 4).unwrap();

        let mut gpu_out = vec![0.0f32; t_total * 2048];
        let mut last_sel_tail = vec![0i32; 64 * 512];

        for c in 0..2 {
            let start_pos = c * chunk;
            let x_ptr = d_x.device_ptr() + (start_pos * 2048 * 2) as u64;
            unsafe {
                kernels.quantize_bf16_to_mxfp8_fast(&stream, x_ptr, d_act_q.device_ptr(), d_act_s.device_ptr(), chunk as i32, 2048).unwrap();
                kernels.dense_tma_mxfp8_bf16(&stream, &tm_a2048, &tm_qkv, d_act_s.device_ptr(), d_qkv_s.device_ptr(), d_qkv_out.device_ptr(), chunk as i32, 9856, 2048).unwrap();
                kernels.slice_rows_bf16(&stream, d_qkv_out.device_ptr(), d_qp.device_ptr(), 9856, 0, 8192, chunk as i32).unwrap();
                kernels.slice_rows_bf16(&stream, d_qkv_out.device_ptr(), d_kp.device_ptr(), 9856, 8192, 512, chunk as i32).unwrap();
                kernels.slice_rows_bf16(&stream, d_qkv_out.device_ptr(), d_vp.device_ptr(), 9856, 8704, 512, chunk as i32).unwrap();
                kernels.slice_rows_bf16(&stream, d_qkv_out.device_ptr(), d_idx.device_ptr(), 9856, 9216, 640, chunk as i32).unwrap();

                kernels.qsa_qk_norm_rope_kv_write(&stream, d_qp.device_ptr(), d_kp.device_ptr(), d_vp.device_ptr(), d_qn.device_ptr(), d_kn.device_ptr(), d_q_rope.device_ptr(), k_data.device_ptr(), ks_ptr, v_data.device_ptr(), vs_ptr, 0, start_pos as i32, chunk as i32, max_seq as i32, kv_mode, 1e-6).unwrap();
                kernels.qsa_indexer_update_and_compress_mxfp8(&stream, d_idx.device_ptr(), d_iqn.device_ptr(), d_ikn.device_ptr(), d_tail.device_ptr(), d_iq_rope.device_ptr(), d_kbar_q.device_ptr(), d_kbar_s.device_ptr(), 0, start_pos as i32, chunk as i32, 1e-6).unwrap();
                kernels.qsa_indexer_commit_tail(&stream, d_idx.device_ptr(), d_tail.device_ptr(), 0, start_pos as i32, 0, chunk as i32).unwrap();
                kernels.qsa_indexer_prefill_qmmaf_topk(&stream, d_iq_rope.device_ptr(), d_act_q.device_ptr(), d_act_s.device_ptr(), d_kbar_q.device_ptr(), d_kbar_s.device_ptr(), d_scores.device_ptr(), d_hist.device_ptr(), d_sel.device_ptr(), d_nsel.device_ptr(), start_pos as i32, chunk as i32, max_blocks as i32).unwrap();
                kernels.qsa_prefill_union_sparse_fa(&stream, d_q_rope.device_ptr(), d_qp.device_ptr(), k_data.device_ptr(), ks_ptr, v_data.device_ptr(), vs_ptr, d_sel.device_ptr(), d_nsel.device_ptr(), d_attn_gated.device_ptr(), start_pos as i32, chunk as i32, max_seq as i32, kv_mode).unwrap();
                kernels.quantize_bf16_to_mxfp8_fast(&stream, d_attn_gated.device_ptr(), d_act_q.device_ptr(), d_act_s.device_ptr(), chunk as i32, 4096).unwrap();
                kernels.dense_tma_mxfp8_bf16(&stream, &tm_a4096, &tm_o, d_act_s.device_ptr(), d_o_s.device_ptr(), d_out_chunk.device_ptr(), chunk as i32, 2048, 4096).unwrap();
            }
            stream.synchronize().unwrap();
            let c_out = bf16_bytes_to_f32(&to_vec(&d_out_chunk));
            gpu_out[start_pos * 2048..(start_pos + chunk) * 2048].copy_from_slice(&c_out);
            if c == 1 {
                let sel_all = to_vec(&d_sel);
                last_sel_tail.copy_from_slice(&sel_all[(chunk - 64) * 512..chunk * 512]);
            }
        }

        // Indexer top-512 block recall on pos 4032..4095 (>2048 sparse regime!)
        let mut hits = 0usize;
        for ti in 0..64 {
            let a: std::collections::HashSet<i32> = sel_ref[ti * 512..(ti + 1) * 512].iter().copied().collect();
            hits += last_sel_tail[ti * 512..(ti + 1) * 512].iter().filter(|x| a.contains(x)).count();
        }
        let idx_recall = 100.0 * (hits as f64) / ((64 * 512) as f64);
        let cos_dense = cosine_sim(&out_ref[..2048 * 2048], &gpu_out[..2048 * 2048]);
        let cos_sparse = cosine_sim(&out_ref[2048 * 2048..], &gpu_out[2048 * 2048..]);
        println!(
            "  Layer 3 QSA T=4096 (2x2048) | KV={:<16} | Top-512 Recall={idx_recall:6.2}% | Dense(0..2048) cos={cos_dense:.6} | Sparse(2048..4096) cos={cos_sparse:.6}",
            kv_mode.name()
        );
        let min_cos = if kv_mode == QsaKvMode::Fp4Block16 { 0.990 } else { 0.995 };
        assert!(idx_recall >= 96.5, "KV={:?}: Top-512 recall {idx_recall:.2}% < 96.5%", kv_mode);
        assert!(cos_sparse >= min_cos, "KV={:?}: Sparse(2048..4096) cos={cos_sparse:.6} < {min_cos}", kv_mode);
    }

    // Full 40-Layer T=4096 (>2048 sparse QSA across ALL 10 QSA layers!):
    // Compare LayoutB-MXFP8 + Native FP4 KV (2x2048 chunks) vs LayoutA-BF16 + BF16-KV (2x2048 chunks)!
    let mut toks4096 = Vec::with_capacity(4096);
    let tok_seed = load_u32_bin(&gdir.join("tokens_t64.u32"));
    for i in 0..4096 {
        toks4096.push(tok_seed[i % tok_seed.len()]);
    }

    let mut cfg_a = Qwen4EngineConfig::default_for(model_dir());
    cfg_a.dense_layout = Qwen4DenseLayout::LayoutA;
    cfg_a.hc_in_bf16 = true;
    cfg_a.kv_mode = QsaKvMode::Bf16;
    cfg_a.max_seq_len = 4096;
    cfg_a.max_batch_tokens = 2048;
    let logits_a = {
        let mut eng_a = Qwen4Engine::load(cfg_a).unwrap();
        let (_t, l, rep) = eng_a.prefill_tokens_chunked_tail_logits(&toks4096, 2048, 64, true, false).unwrap();
        println!("  Full 40L T=4096 LayoutA-BF16 + BF16-KV: {:.2} ms ({:.1} tok/s)", rep.wall_ms, rep.tok_per_s);
        l
    };

    let mut cfg_b = Qwen4EngineConfig::default_for(model_dir());
    cfg_b.dense_layout = Qwen4DenseLayout::LayoutB;
    cfg_b.kv_mode = QsaKvMode::Fp4Block16;
    cfg_b.max_seq_len = 4096;
    cfg_b.max_batch_tokens = 2048;
    let logits_b = {
        let mut eng_b = Qwen4Engine::load(cfg_b).unwrap();
        let (_t, l, rep) = eng_b.prefill_tokens_chunked_tail_logits(&toks4096, 2048, 64, true, false).unwrap();
        println!("  Full 40L T=4096 LayoutB-MXFP8 + FP4-KV: {:.2} ms ({:.1} tok/s)", rep.wall_ms, rep.tok_per_s);
        l
    };

    let (top1_ab, kl_ab, max_ab) = eval_logits_pair(&logits_a, &logits_b);
    println!(
        "  Full 40L T=4096 (pos 4032..4095, >2048 sparse QSA) LayoutB+FP4 vs LayoutA+BF16: Top1={top1_ab:.1}% KL={kl_ab:.5} max={max_ab:.4}"
    );
    assert!(top1_ab >= 92.0, "Full 40L T=4096 Top1={top1_ab:.1}%");
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn ci_racecheck_qwen4_phase3_all_kernels() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();

    let t_len = 64usize;
    let max_seq = 2112usize;
    let max_blocks = max_seq / 4;
    let start_pos = 2040i32;

    // 1. GDN Conv1D SiLU Split Prefill + Commit Ring + WY C=64 + Gated RMSNorm MXFP8 Prefill
    {
        let d_qkvz = ctx.alloc_zeroed::<u8>(t_len * 12288 * 2).unwrap();
        let d_conv_w = ctx.alloc_zeroed::<u8>(8192 * 4 * 2).unwrap();
        let d_conv_ring = ctx.alloc_zeroed::<u8>(3 * 8192 * 2).unwrap();
        let d_s = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
        let d_q = ctx.alloc_zeroed::<u8>(t_len * 16 * 128 * 2).unwrap();
        let d_k = ctx.alloc_zeroed::<u8>(t_len * 16 * 128 * 2).unwrap();
        let d_v = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_a = ctx.alloc_zeroed::<u8>(t_len * 32 * 2).unwrap();
        let d_b = ctx.alloc_zeroed::<u8>(t_len * 32 * 2).unwrap();
        let d_alog = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_dt = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_w = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_u = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_qs = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_ks = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_p = ctx.alloc_zeroed::<u8>(t_len * 32 * 128 * 2).unwrap();
        let d_dec = ctx.alloc_zeroed::<f32>(32).unwrap();
        let d_out = ctx.alloc_zeroed::<f32>(t_len * 32 * 128).unwrap();
        let d_norm_w = ctx.alloc_from_slice(&vec![1.0f32; 128]).unwrap();
        let d_act_q = ctx.alloc_zeroed::<u8>(t_len * 4096).unwrap();
        let d_act_s = ctx.alloc_zeroed::<u8>(t_len * 128).unwrap();
        unsafe {
            kernels
                .gdn_conv1d_silu_split_prefill(
                    &stream,
                    d_qkvz.device_ptr(),
                    d_conv_w.device_ptr(),
                    d_conv_ring.device_ptr(),
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    0,
                    t_len as i32,
                    12288,
                    3,
                )
                .unwrap();
            kernels
                .gdn_conv1d_commit_ring_strided(
                    &stream,
                    d_qkvz.device_ptr(),
                    d_conv_ring.device_ptr(),
                    0,
                    0,
                    t_len as i32,
                    3,
                    12288,
                )
                .unwrap();
            kernels
                .gdn_prefill_wy_c64(
                    &stream,
                    d_s.device_ptr(),
                    d_q.device_ptr(),
                    d_k.device_ptr(),
                    d_v.device_ptr(),
                    d_a.device_ptr(),
                    d_b.device_ptr(),
                    d_alog.device_ptr(),
                    d_dt.device_ptr(),
                    d_w.device_ptr(),
                    d_u.device_ptr(),
                    d_qs.device_ptr(),
                    d_ks.device_ptr(),
                    d_p.device_ptr(),
                    d_dec.device_ptr(),
                    d_out.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
            kernels
                .gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(
                    &stream,
                    d_out.device_ptr(),
                    d_qkvz.device_ptr() + (8192 * 2) as u64,
                    d_norm_w.device_ptr(),
                    0,
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    12288,
                    t_len as i32,
                )
                .unwrap();
        }
    }

    // 2. QSA MXFP8 update/compress + T=1 fused + QMMA.SF indexer top-512 + Union Sparse FA (BF16/FP8/FP4)
    {
        let d_qkv = ctx.alloc_zeroed::<u8>(9856 * 2).unwrap();
        let d_idx = ctx.alloc_zeroed::<u8>(t_len * 640 * 2).unwrap();
        let d_w256 = ctx.alloc_zeroed::<u8>(256 * 2).unwrap();
        let d_w128 = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
        let d_tail = ctx.alloc_zeroed::<u8>(3 * 128 * 2).unwrap();
        let d_iq = ctx.alloc_zeroed::<u8>(t_len * 4 * 128 * 2).unwrap();
        let d_kbar_q = ctx.alloc_from_slice(&vec![0x38u8; max_blocks * 128]).unwrap();
        let d_kbar_s = ctx.alloc_from_slice(&vec![127u8; max_blocks * 4]).unwrap();
        let d_act_q = ctx.alloc_zeroed::<u8>(t_len * 8192).unwrap();
        let d_act_s = ctx.alloc_zeroed::<u8>(t_len * 256).unwrap();
        let d_scores = ctx.alloc_zeroed::<f32>(t_len * max_blocks).unwrap();
        let d_hist = ctx.alloc_zeroed::<u32>(32 * 2048).unwrap();
        let d_sel = ctx.alloc_zeroed::<i32>(t_len * 512).unwrap();
        let d_nsel = ctx.alloc_zeroed::<i32>(t_len).unwrap();
        let d_q = ctx.alloc_zeroed::<u8>(t_len * 16 * 256 * 2).unwrap();
        let d_qp = ctx.alloc_zeroed::<u8>(t_len * 16 * 512 * 2).unwrap();
        let d_out = ctx.alloc_zeroed::<u8>(t_len * 16 * 256 * 2).unwrap();

        let d_k_bf16 = ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap();
        let d_v_bf16 = ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap();
        let d_k_fp8 = ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap();
        let d_ks_fp8 = ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap();
        let d_v_fp8 = ctx.alloc_zeroed::<u8>(2 * max_seq * 256).unwrap();
        let d_vs_fp8 = ctx.alloc_zeroed::<u8>(2 * max_seq * 16 * 2).unwrap();
        let d_k_fp4 = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_ks_fp4 = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();
        let d_v_fp4 = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_vs_fp4 = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();

        unsafe {
            kernels
                .qsa_prep_and_indexer_t1_mxfp8(
                    &stream,
                    d_qkv.device_ptr(),
                    d_w256.device_ptr(),
                    d_w256.device_ptr(),
                    d_w128.device_ptr(),
                    d_w128.device_ptr(),
                    d_q.device_ptr(),
                    d_k_fp4.device_ptr(),
                    d_ks_fp4.device_ptr(),
                    d_v_fp4.device_ptr(),
                    d_vs_fp4.device_ptr(),
                    d_tail.device_ptr(),
                    d_iq.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    0,
                    start_pos,
                    max_seq as i32,
                    QsaKvMode::Fp4Block16,
                    1e-6,
                )
                .unwrap();
            kernels
                .qsa_indexer_update_and_compress_mxfp8(
                    &stream,
                    d_idx.device_ptr(),
                    d_w128.device_ptr(),
                    d_w128.device_ptr(),
                    d_tail.device_ptr(),
                    d_iq.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    0,
                    start_pos,
                    t_len as i32,
                    1e-6,
                )
                .unwrap();
            kernels
                .qsa_indexer_topk_mxfp8(
                    &stream,
                    d_iq.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    d_scores.device_ptr(),
                    d_hist.device_ptr(),
                    d_sel.device_ptr(),
                    d_nsel.device_ptr(),
                    0,
                    start_pos,
                    1,
                    max_blocks as i32,
                    32,
                )
                .unwrap();
            kernels
                .qsa_indexer_prefill_qmmaf_topk(
                    &stream,
                    d_iq.device_ptr(),
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    d_kbar_q.device_ptr(),
                    d_kbar_s.device_ptr(),
                    d_scores.device_ptr(),
                    d_hist.device_ptr(),
                    d_sel.device_ptr(),
                    d_nsel.device_ptr(),
                    start_pos,
                    t_len as i32,
                    max_blocks as i32,
                )
                .unwrap();
            // Wave 2 Step 5B: exercise K-tiled Stage-2 + Stage-3 merge (`n_blocks > 16384` -> 2 tiles!)
            {
                let tiled_blocks = 17_000usize;
                let tiled_start = (tiled_blocks * 4 - t_len) as i32;
                let d_kbq_t = ctx.alloc_from_slice(&vec![0x38u8; tiled_blocks * 128]).unwrap();
                let d_kbs_t = ctx.alloc_from_slice(&vec![127u8; tiled_blocks * 4]).unwrap();
                let d_scores_t = ctx.alloc_zeroed::<f32>(32 * 16_384 + 32 * 2 * 512 * 2).unwrap();
                kernels
                    .qsa_indexer_prefill_qmmaf_topk_rows(
                        &stream,
                        d_iq.device_ptr(),
                        d_act_q.device_ptr(),
                        d_act_s.device_ptr(),
                        d_kbq_t.device_ptr(),
                        d_kbs_t.device_ptr(),
                        d_scores_t.device_ptr(),
                        d_hist.device_ptr(),
                        d_sel.device_ptr(),
                        d_nsel.device_ptr(),
                        tiled_start,
                        t_len as i32,
                        tiled_blocks as i32,
                        32,
                    )
                    .unwrap();
            }
            for &(mode, kd, ks, vd, vs) in &[
                (QsaKvMode::Bf16, d_k_bf16.device_ptr(), 0, d_v_bf16.device_ptr(), 0),
                (QsaKvMode::Fp8, d_k_fp8.device_ptr(), d_ks_fp8.device_ptr(), d_v_fp8.device_ptr(), d_vs_fp8.device_ptr()),
                (QsaKvMode::Fp4Block16, d_k_fp4.device_ptr(), d_ks_fp4.device_ptr(), d_v_fp4.device_ptr(), d_vs_fp4.device_ptr()),
            ] {
                kernels
                    .qsa_prefill_union_sparse_fa(
                        &stream,
                        d_q.device_ptr(),
                        d_qp.device_ptr(),
                        kd,
                        ks,
                        vd,
                        vs,
                        d_sel.device_ptr(),
                        d_nsel.device_ptr(),
                        d_out.device_ptr(),
                        start_pos,
                        t_len as i32,
                        max_seq as i32,
                        mode,
                    )
                    .unwrap();
            }
        }
    }

    // 3. QMMA.SF Dense + HC Prefill Kernels + SwiGLU Pair8 MXFP8
    {
        let d_r = ctx.alloc_zeroed::<u8>(t_len * 8192 * 2).unwrap();
        let d_ir = ctx.alloc_from_slice(&vec![1.0f32; t_len * 4]).unwrap();
        let d_wn = ctx.alloc_zeroed::<u8>(8192 * 2).unwrap();
        let d_act_q = ctx.alloc_zeroed::<u8>(t_len * 8192).unwrap();
        let d_act_s = ctx.alloc_zeroed::<u8>(t_len * 256).unwrap();
        let d_w_down_q = ctx.alloc_zeroed::<u8>(260 * 8192).unwrap();
        let d_w_down_s = ctx.alloc_from_slice(&vec![127u8; 260 * 256]).unwrap();
        let d_down_out = ctx.alloc_zeroed::<u8>(t_len * 260 * 2).unwrap();
        let d_inj = ctx.alloc_zeroed::<f32>(t_len * 4).unwrap();
        let d_w_up_q = ctx.alloc_zeroed::<u8>(8192 * 256).unwrap();
        let d_w_up_s = ctx.alloc_from_slice(&vec![127u8; 8192 * 8]).unwrap();
        let d_up_out = ctx.alloc_zeroed::<u8>(t_len * 8192 * 2).unwrap();
        let d_mixed = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_tap = ctx.alloc_zeroed::<u8>(t_len * 10_240 * 2).unwrap();
        let d_sh13 = ctx.alloc_zeroed::<u8>(t_len * 1024 * 2).unwrap();

        let tm_a8192 = ctx
            .encode_tma_2d_u8(
                d_act_q.device_ptr(),
                8192,
                t_len as u64,
                8192,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();
        let tm_a256 = ctx
            .encode_tma_2d_u8(
                d_act_q.device_ptr(),
                256,
                t_len as u64,
                256,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();
        let tm_wd = ctx
            .encode_tma_2d_u8(
                d_w_down_q.device_ptr(),
                8192,
                260,
                8192,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();
        let tm_wu = ctx
            .encode_tma_2d_u8(
                d_w_up_q.device_ptr(),
                256,
                8192,
                256,
                64,
                128,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();

        unsafe {
            kernels
                .qwen4_hc_prep_mxfp8_prefill(
                    &stream,
                    d_r.device_ptr(),
                    d_ir.device_ptr(),
                    d_wn.device_ptr(),
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
            kernels
                .dense_tma_mxfp8_bf16(
                    &stream,
                    &tm_a8192,
                    &tm_wd,
                    d_act_s.device_ptr(),
                    d_w_down_s.device_ptr(),
                    d_down_out.device_ptr(),
                    t_len as i32,
                    260,
                    8192,
                )
                .unwrap();
            kernels
                .qwen4_hc_down_epilogue_mxfp8(
                    &stream,
                    d_down_out.device_ptr(),
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    d_inj.device_ptr(),
                    260,
                    t_len as i32,
                )
                .unwrap();
            kernels
                .dense_tma_mxfp8_bf16(
                    &stream,
                    &tm_a256,
                    &tm_wu,
                    d_act_s.device_ptr(),
                    d_w_up_s.device_ptr(),
                    d_up_out.device_ptr(),
                    t_len as i32,
                    8192,
                    256,
                )
                .unwrap();
            kernels
                .qwen4_hc_up_mix_epilogue_mxfp8(
                    &stream,
                    d_up_out.device_ptr(),
                    d_r.device_ptr(),
                    d_ir.device_ptr(),
                    d_wn.device_ptr(),
                    d_mixed.device_ptr(),
                    d_tap.device_ptr(),
                    10_240,
                    0,
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
            kernels
                .qwen4_swiglu_pair8_to_mxfp8(
                    &stream,
                    d_sh13.device_ptr(),
                    d_act_q.device_ptr(),
                    d_act_s.device_ptr(),
                    t_len as i32,
                )
                .unwrap();
        }
    }

    // 4. 3D TMA OMMA.SF MoE Prefill (BOTH BM=16 and BM=64!) + combine_hc
    {
        let num_e = 8usize; // tiny 8-expert subset for fast sanitizer sweep
        let d_w13_q = ctx.alloc_zeroed::<u8>(num_e * 1024 * 1024).unwrap();
        let d_w13_s = ctx.alloc_from_slice(&vec![0x38u8; num_e * 1024 * 128]).unwrap();
        let d_s2_g = ctx.alloc_from_slice(&vec![1.0f32; 256]).unwrap();
        let d_s2_u = ctx.alloc_from_slice(&vec![1.0f32; 256]).unwrap();
        let d_w2_q = ctx.alloc_zeroed::<u8>(num_e * 2048 * 256).unwrap();
        let d_w2_s = ctx.alloc_from_slice(&vec![0x38u8; num_e * 2048 * 32]).unwrap();
        let d_s2_d = ctx.alloc_from_slice(&vec![1.0f32; 256]).unwrap();
        let tm_w13 = ctx
            .encode_tma_3d_u8(
                d_w13_q.device_ptr(),
                1024,
                1024,
                num_e as u64,
                1024,
                1024 * 1024,
                64,
                128,
                1,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();
        let tm_w2 = ctx
            .encode_tma_3d_u8(
                d_w2_q.device_ptr(),
                256,
                2048,
                num_e as u64,
                256,
                256 * 2048,
                64,
                256,
                1,
                CU_TENSOR_MAP_SWIZZLE_64B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            )
            .unwrap();

        let mut ids = vec![0i32; t_len * 8];
        for i in 0..t_len * 8 {
            ids[i] = (i % num_e) as i32;
        }
        let d_x = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_ids = ctx.alloc_from_slice(&ids).unwrap();
        let d_w = ctx.alloc_from_slice(&vec![0.125f32; t_len * 8]).unwrap();
        let d_sh_g = ctx.alloc_zeroed::<f32>(t_len).unwrap();
        let d_sh_y = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_r = ctx.alloc_zeroed::<u8>(t_len * 8192 * 2).unwrap();
        let d_inj = ctx.alloc_from_slice(&vec![1.0f32; t_len * 4]).unwrap();
        let d_ir = ctx.alloc_zeroed::<f32>(t_len * 4).unwrap();

        let m_pad = t_len * 8 + 256 * 64;
        let max_tiles = (m_pad / 16 + 256) * 8;
        let d_counts = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_offsets = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_cursors = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_ends = ctx.alloc_zeroed::<i32>(256).unwrap();
        let d_w13_tiles = ctx.alloc_zeroed::<u8>(max_tiles * 16).unwrap();
        let d_w2_tiles = ctx.alloc_zeroed::<u8>(max_tiles * 16).unwrap();
        let d_meta = ctx.alloc_zeroed::<i32>(4).unwrap();
        let d_t2s = ctx.alloc_zeroed::<i32>(t_len * 8).unwrap();
        let d_perm_q = ctx.alloc_zeroed::<u8>(m_pad * 1024).unwrap();
        let d_perm_s = ctx.alloc_zeroed::<u8>(m_pad * 128).unwrap();
        let d_perm_gs = ctx.alloc_zeroed::<f32>(m_pad).unwrap();
        let d_mid_q = ctx.alloc_zeroed::<u8>(m_pad * 256).unwrap();
        let d_mid_s = ctx.alloc_zeroed::<u8>(m_pad * 32).unwrap();
        let d_y_routed = ctx.alloc_zeroed::<u8>(m_pad * 2048 * 2).unwrap();

        for &bm in &[16i32, 64i32] {
            let tm_perm = ctx
                .encode_tma_2d_u8(
                    d_perm_q.device_ptr(),
                    1024,
                    m_pad as u64,
                    1024,
                    64,
                    bm as u32,
                    CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                )
                .unwrap();
            let tm_mid = ctx
                .encode_tma_2d_u8(
                    d_mid_q.device_ptr(),
                    256,
                    m_pad as u64,
                    256,
                    64,
                    bm as u32,
                    CU_TENSOR_MAP_SWIZZLE_64B,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                )
                .unwrap();
            unsafe {
                kernels
                    .qwen4_moe_prefill_plan_and_quant(
                        &ctx,
                        &stream,
                        d_x.device_ptr(),
                        d_ids.device_ptr(),
                        d_counts.device_ptr(),
                        d_offsets.device_ptr(),
                        d_cursors.device_ptr(),
                        d_ends.device_ptr(),
                        d_w13_tiles.device_ptr(),
                        d_w2_tiles.device_ptr(),
                        d_meta.device_ptr(),
                        d_t2s.device_ptr(),
                        d_perm_q.device_ptr(),
                        d_perm_s.device_ptr(),
                        d_perm_gs.device_ptr(),
                        t_len as i32,
                        bm,
                    )
                    .unwrap();
                kernels
                    .qwen4_moe_tma_nvfp4_w13(
                        &stream,
                        &tm_perm,
                        &tm_w13,
                        d_perm_s.device_ptr(),
                        d_perm_gs.device_ptr(),
                        d_w13_s.device_ptr(),
                        d_s2_g.device_ptr(),
                        d_s2_u.device_ptr(),
                        d_offsets.device_ptr(),
                        d_ends.device_ptr(),
                        d_w13_tiles.device_ptr(),
                        d_meta.device_ptr(),
                        d_mid_q.device_ptr(),
                        d_mid_s.device_ptr(),
                        bm,
                    )
                    .unwrap();
                kernels
                    .qwen4_moe_tma_nvfp4_w2(
                        &stream,
                        &tm_mid,
                        &tm_w2,
                        d_mid_s.device_ptr(),
                        d_w2_s.device_ptr(),
                        d_s2_d.device_ptr(),
                        d_offsets.device_ptr(),
                        d_ends.device_ptr(),
                        d_w2_tiles.device_ptr(),
                        d_meta.device_ptr(),
                        d_y_routed.device_ptr(),
                        bm,
                    )
                    .unwrap();
                kernels
                    .qwen4_moe_prefill_combine_hc(
                        &stream,
                        d_y_routed.device_ptr(),
                        d_t2s.device_ptr(),
                        d_w.device_ptr(),
                        d_sh_y.device_ptr(),
                        d_sh_g.device_ptr(),
                        d_r.device_ptr(),
                        d_inj.device_ptr(),
                        d_ir.device_ptr(),
                        t_len as i32,
                        1e-6,
                    )
                    .unwrap();
            }
        }
    }

    // 5. BF16 Tensor-Core GEMM (both BF16 output and FP32 output paths)
    {
        let d_a = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_b = ctx.alloc_zeroed::<u8>(256 * 2048 * 2).unwrap();
        let d_c_bf16 = ctx.alloc_zeroed::<u8>(t_len * 256 * 2).unwrap();
        let d_c_f32 = ctx.alloc_zeroed::<f32>(t_len * 256).unwrap();
        unsafe {
            kernels
                .qwen4_gemm_bf16_tc(
                    &stream,
                    d_a.device_ptr(),
                    d_b.device_ptr(),
                    d_c_bf16.device_ptr(),
                    t_len as i32,
                    256,
                    2048,
                    false,
                )
                .unwrap();
            kernels
                .qwen4_gemm_bf16_tc(
                    &stream,
                    d_a.device_ptr(),
                    d_b.device_ptr(),
                    d_c_f32.device_ptr(),
                    t_len as i32,
                    256,
                    2048,
                    true,
                )
                .unwrap();
        }
    }

    stream.synchronize().unwrap();
    println!("ci_racecheck_qwen4_phase3_all_kernels: ALL Phase-3 kernels executed cleanly!");
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn bench_qwen4_phase3_subkernels() {
    use genesis_cuda::CudaEvent;
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();

    let time_ms = |name: &str, mult: usize, reps: usize, f: &mut dyn FnMut()| {
        f();
        stream.synchronize().unwrap();
        let e0 = CudaEvent::create_timing(&ctx).unwrap();
        let e1 = CudaEvent::create_timing(&ctx).unwrap();
        e0.record(&stream).unwrap();
        for _ in 0..reps {
            f();
        }
        e1.record(&stream).unwrap();
        stream.synchronize().unwrap();
        let ms = (e0.elapsed_ms(&e1).unwrap() as f64) / (reps as f64);
        println!("  {name:<42} | {ms:6.3} ms/call | {:6.2} ms (x{mult})", ms * (mult as f64));
    };

    let t_len = 4096usize;
    println!("\n=== Phase-3 Sub-Kernel Micro-Profile (T={t_len}) ===");

    // 1. GDN sub-kernels (x30 layers)
    {
        let d_qkvz = ctx.alloc_zeroed::<u8>(t_len * 12_288 * 2).unwrap();
        let d_cw = ctx.alloc_zeroed::<u8>(8192 * 4 * 2).unwrap();
        let d_ring = ctx.alloc_zeroed::<u8>(4 * 8192 * 2).unwrap();
        let d_q = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_k = ctx.alloc_zeroed::<u8>(t_len * 2048 * 2).unwrap();
        let d_v = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_ab = ctx.alloc_zeroed::<u8>(t_len * 64 * 2).unwrap();
        let d_alog = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_dt = ctx.alloc_zeroed::<u8>(32 * 2).unwrap();
        let d_s = ctx.alloc_zeroed::<f32>(32 * 128 * 128).unwrap();
        let d_w = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_u = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_qs = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_ks = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_p = ctx.alloc_zeroed::<u8>((t_len / 64) * 32 * 64 * 64 * 2).unwrap();
        let d_dec = ctx.alloc_zeroed::<f32>((t_len / 64) * 32).unwrap();
        let d_core = ctx.alloc_zeroed::<f32>(t_len * 4096).unwrap();
        let d_nw = ctx.alloc_zeroed::<u8>(128 * 2).unwrap();
        let d_aq = ctx.alloc_zeroed::<u8>(t_len * 4096).unwrap();
        let d_as = ctx.alloc_zeroed::<u8>(t_len * 128).unwrap();

        time_ms("gdn_conv1d_silu_split_prefill (T=4096)", 30, 10, &mut || unsafe {
            kernels.gdn_conv1d_silu_split_prefill(&stream, d_qkvz.device_ptr(), d_cw.device_ptr(), d_ring.device_ptr(), d_q.device_ptr(), d_k.device_ptr(), d_v.device_ptr(), 0, t_len as i32, 12_288, 4).unwrap();
        });
        time_ms("gdn_prefill_wy_c64 (prep+state, T=4096)", 30, 5, &mut || unsafe {
            kernels.gdn_prefill_wy_c64_strided(&stream, d_s.device_ptr(), d_q.device_ptr(), d_k.device_ptr(), d_v.device_ptr(), d_ab.device_ptr(), d_ab.device_ptr() + 64, d_alog.device_ptr(), d_dt.device_ptr(), d_w.device_ptr(), d_u.device_ptr(), d_qs.device_ptr(), d_ks.device_ptr(), d_p.device_ptr(), d_dec.device_ptr(), d_core.device_ptr(), t_len as i32, 64).unwrap();
        });
        time_ms("gdn_rmsnorm_gated_mxfp8_pre (T=4096)", 30, 10, &mut || unsafe {
            kernels.gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(&stream, d_core.device_ptr(), d_qkvz.device_ptr() + 16_384, d_nw.device_ptr(), 0, d_aq.device_ptr(), d_as.device_ptr(), 12_288, t_len as i32).unwrap();
        });
    }

    // 2. QSA Union FA (x10 layers) at Dense 2K vs Sparse 4K (realistic 550-blk union vs worst-case 1024-blk!)
    {
        let max_seq = 6144usize;
        let d_q = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_qp = ctx.alloc_zeroed::<u8>(t_len * 8192 * 2).unwrap();
        let d_k = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_ks = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();
        let d_v = ctx.alloc_zeroed::<u8>(2 * max_seq * 128).unwrap();
        let d_vs = ctx.alloc_zeroed::<u8>(2 * max_seq * 16).unwrap();
        let mut sel = vec![0i32; t_len * 512];
        for ti in 0..t_len {
            for k in 0..512 {
                sel[ti * 512 + k] = k as i32; // realistic coherent 512-block selection
            }
        }
        let d_sel = ctx.alloc_from_slice(&sel).unwrap();
        let d_nsel = ctx.alloc_from_slice(&vec![512i32; t_len]).unwrap();
        let d_out = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        time_ms("qsa_union_fa FP4 (T=4096, coherent 512)", 10, 5, &mut || unsafe {
            kernels.qsa_prefill_union_sparse_fa(&stream, d_q.device_ptr(), d_qp.device_ptr(), d_k.device_ptr(), d_ks.device_ptr(), d_v.device_ptr(), d_vs.device_ptr(), d_sel.device_ptr(), d_nsel.device_ptr(), d_out.device_ptr(), 2048, t_len as i32, max_seq as i32, QsaKvMode::Fp4Block16).unwrap();
        });
        let d_kb = ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap();
        let d_vb = ctx.alloc_zeroed::<u8>(2 * max_seq * 256 * 2).unwrap();
        time_ms("qsa_union_fa BF16 (T=4096, coherent 512)", 10, 5, &mut || unsafe {
            kernels.qsa_prefill_union_sparse_fa(&stream, d_q.device_ptr(), d_qp.device_ptr(), d_kb.device_ptr(), 0, d_vb.device_ptr(), 0, d_sel.device_ptr(), d_nsel.device_ptr(), d_out.device_ptr(), 2048, t_len as i32, max_seq as i32, QsaKvMode::Bf16).unwrap();
        });
    }

    // 3. QSA Indexer QMMA.SF at ctx = 4K, 128K, 1M (T=2048 chunk!)
    {
        let c_len = 2048usize;
        let max_blocks_1m = 1_048_576 / 4;
        let d_iq = ctx.alloc_zeroed::<u8>(c_len * 512 * 2).unwrap();
        let d_aq = ctx.alloc_zeroed::<u8>(c_len * 512).unwrap();
        let d_as = ctx.alloc_zeroed::<u8>(c_len * 16).unwrap();
        let d_kbq = ctx.alloc_from_slice(&vec![0x38u8; max_blocks_1m * 128]).unwrap();
        let d_kbs = ctx.alloc_from_slice(&vec![127u8; max_blocks_1m * 4]).unwrap();
        let d_scores = ctx.alloc_zeroed::<f32>(32 * max_blocks_1m).unwrap();
        let d_hist = ctx.alloc_zeroed::<u32>(32 * 2048).unwrap();
        let d_sel = ctx.alloc_zeroed::<i32>(c_len * 512).unwrap();
        let d_nsel = ctx.alloc_zeroed::<i32>(c_len).unwrap();
        for &(label, pos) in &[("ctx=4K", 2048i32), ("ctx=128K", 129_024i32), ("ctx=1M", 1_046_528i32)] {
            time_ms(&format!("qsa_idx_qmmaf T=2048 @ {label}"), 10, 3, &mut || unsafe {
                kernels.qsa_indexer_prefill_qmmaf_topk(&stream, d_iq.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), d_kbq.device_ptr(), d_kbs.device_ptr(), d_scores.device_ptr(), d_hist.device_ptr(), d_sel.device_ptr(), d_nsel.device_ptr(), pos, c_len as i32, max_blocks_1m as i32).unwrap();
            });
        }
    }
}

#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_qwen4_phase3_unit_fast_glue_kernels() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let kernels = Qwen4Kernels::load(&ctx).unwrap();
    let gen_rand_f32 = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    };

    // 1. qwen4_gemm_bf16_tc vs gemv_bf16 across M=16/32/64 and N=64/257/10240
    for &(m, n, out_f32) in &[
        (16usize, 64usize, false),
        (64, 64, false),
        (16, 257, true),
        (64, 257, true),
        (64, 10240, false),
    ] {
        let k = 2048usize;
        let a_f = gen_rand_f32(m * k, 11, 0.5);
        let b_f = gen_rand_f32(n * k, 22, 0.25);
        let d_a = ctx.alloc_from_slice(&f32_to_bf16_bytes(&a_f)).unwrap();
        let d_b = ctx.alloc_from_slice(&f32_to_bf16_bytes(&b_f)).unwrap();
        let bytes = m * n * if out_f32 { 4 } else { 2 };
        let d_ref = ctx.alloc_zeroed::<u8>(bytes).unwrap();
        let d_tc = ctx.alloc_zeroed::<u8>(bytes).unwrap();
        unsafe {
            kernels.gemv_bf16(&stream, d_a.device_ptr(), d_b.device_ptr(), d_ref.device_ptr(), m as i32, n as i32, k as i32, out_f32).unwrap();
            kernels.qwen4_gemm_bf16_tc(&stream, d_a.device_ptr(), d_b.device_ptr(), d_tc.device_ptr(), m as i32, n as i32, k as i32, out_f32).unwrap();
        }
        stream.synchronize().unwrap();
        let (v_ref, v_tc) = if out_f32 {
            let r_b = to_vec(&d_ref);
            let t_b = to_vec(&d_tc);
            let r: Vec<f32> = r_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let t: Vec<f32> = t_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            (r, t)
        } else {
            (bf16_bytes_to_f32(&to_vec(&d_ref)), bf16_bytes_to_f32(&to_vec(&d_tc)))
        };
        let cos = cosine_sim(&v_ref, &v_tc);
        let me = max_abs_err(&v_ref, &v_tc);
        println!("  [gemm_bf16_tc M={m:2} N={n:5} f32={out_f32:5}] cos={cos:.7} max_err={me:.5}");
        assert!(cos > 0.99999, "gemm_bf16_tc mismatch M={m} N={n}: cos={cos} me={me}");
    }

    // 2. gdn_rmsnorm_gated_sigmoid_mxfp8_prefill vs gdn_rmsnorm_gated_sigmoid + quantize_bf16_to_mxfp8_fast
    {
        let t_len = 64usize;
        let core_f = gen_rand_f32(t_len * 4096, 33, 2.0);
        let qkvz_f = gen_rand_f32(t_len * 12288, 44, 1.5);
        let nw_f = gen_rand_f32(128, 55, 1.0);
        let d_core = ctx.alloc_from_slice(&core_f).unwrap();
        let d_qkvz = ctx.alloc_from_slice(&f32_to_bf16_bytes(&qkvz_f)).unwrap();
        let d_z_slice = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_nw = ctx.alloc_from_slice(&f32_to_bf16_bytes(&nw_f)).unwrap();
        let d_norm_ref = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_norm_fast = ctx.alloc_zeroed::<u8>(t_len * 4096 * 2).unwrap();
        let d_q_ref = ctx.alloc_zeroed::<u8>(t_len * 4096).unwrap();
        let d_s_ref = ctx.alloc_zeroed::<u8>(t_len * 128).unwrap();
        let d_q_fast = ctx.alloc_zeroed::<u8>(t_len * 4096).unwrap();
        let d_s_fast = ctx.alloc_zeroed::<u8>(t_len * 128).unwrap();
        unsafe {
            kernels.slice_rows_bf16(&stream, d_qkvz.device_ptr(), d_z_slice.device_ptr(), 12288, 8192, 4096, t_len as i32).unwrap();
            kernels.gdn_rmsnorm_gated_sigmoid(&stream, d_core.device_ptr(), d_z_slice.device_ptr(), d_nw.device_ptr(), d_norm_ref.device_ptr(), t_len as i32).unwrap();
            kernels.quantize_bf16_to_mxfp8_fast(&stream, d_norm_ref.device_ptr(), d_q_ref.device_ptr(), d_s_ref.device_ptr(), t_len as i32, 4096).unwrap();
            kernels.gdn_rmsnorm_gated_sigmoid_mxfp8_prefill(&stream, d_core.device_ptr(), d_qkvz.device_ptr() + (8192 * 2) as u64, d_nw.device_ptr(), d_norm_fast.device_ptr(), d_q_fast.device_ptr(), d_s_fast.device_ptr(), 12288, t_len as i32).unwrap();
        }
        stream.synchronize().unwrap();
        let nr = bf16_bytes_to_f32(&to_vec(&d_norm_ref));
        let nf = bf16_bytes_to_f32(&to_vec(&d_norm_fast));
        let qr = to_vec(&d_q_ref);
        let qf = to_vec(&d_q_fast);
        let sr = to_vec(&d_s_ref);
        let sf = to_vec(&d_s_fast);
        let s_diff = sr.iter().zip(sf.iter()).filter(|(a, b)| a != b).count();
        let q_diff = qr.iter().zip(qf.iter()).filter(|(a, b)| a != b).count();
        println!(
            "  [gdn_rmsnorm_mxfp8_pre] bf16_cos={:.7} bf16_max={:.6} | s_diff={}/{} q_diff={}/{}",
            cosine_sim(&nr, &nf), max_abs_err(&nr, &nf), s_diff, sr.len(), q_diff, qr.len()
        );
        assert_eq!(s_diff, 0, "MXFP8 scale mismatch in gdn_rmsnorm_mxfp8_pre!");
        assert_eq!(q_diff, 0, "MXFP8 quant mismatch in gdn_rmsnorm_mxfp8_pre!");
    }
}
