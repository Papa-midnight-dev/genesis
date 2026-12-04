use genesis_cuda::ffi::CUevent;
use genesis_cuda::{
    AttentionKernels, CudaContext, CudaStream, FlashAttnPrecision, FlashAttnPrefillKernels,
};
use half::bf16;

fn lcg_next(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state
}

fn rand_f32(state: &mut u64, scale: f32) -> f32 {
    let u = ((lcg_next(state) >> 33) as f32) / ((1u64 << 31) as f32);
    (u * 2.0 - 1.0) * scale
}

fn cosine_and_rel_l2(a: &[f32], b: &[f32]) -> (f64, f64, f32) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
        let d = xd - yd;
        diff2 += d * d;
        max_abs = max_abs.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    let rel_l2 = if nb > 0.0 { (diff2 / nb).sqrt() } else { 0.0 };
    (cos, rel_l2, max_abs)
}

fn measure_ms<F: FnMut()>(
    ctx: &CudaContext,
    stream: &CudaStream,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    stream.synchronize().unwrap();
    let api = ctx.driver_api();
    let mut ev_start: CUevent = std::ptr::null_mut();
    let mut ev_end: CUevent = std::ptr::null_mut();
    unsafe {
        api.check("cuEventCreate", (api.cuEventCreate)(&mut ev_start, 0)).unwrap();
        api.check("cuEventCreate", (api.cuEventCreate)(&mut ev_end, 0)).unwrap();
        api.check("cuEventRecord", (api.cuEventRecord)(ev_start, stream.raw())).unwrap();
    }
    for _ in 0..iters {
        f();
    }
    let mut ms = 0.0f32;
    unsafe {
        api.check("cuEventRecord", (api.cuEventRecord)(ev_end, stream.raw())).unwrap();
        stream.synchronize().unwrap();
        api.check("cuEventElapsedTime", (api.cuEventElapsedTime)(&mut ms, ev_start, ev_end)).unwrap();
        let _ = (api.cuEventDestroy_v2)(ev_start);
        let _ = (api.cuEventDestroy_v2)(ev_end);
    }
    ms as f64 / iters as f64
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_tma_swizzle_128b_bit_exact() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let fa_k = FlashAttnPrefillKernels::load(&ctx).expect("load FlashAttnPrefillKernels");

    let mut rng = 0x1122334455667788u64;
    let host_k: Vec<u8> = (0..8 * 64 * 128).map(|_| (lcg_next(&mut rng) >> 56) as u8).collect();
    let d_k = ctx.alloc_from_slice(&host_k).unwrap();
    let d_out = ctx.alloc_zeroed::<u32>(16 * 32).unwrap();

    let tmap = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_k.device_ptr(), 1).unwrap();
    fa_k.probe_128b(&stream, tmap, d_out.device_ptr()).unwrap();
    stream.synchronize().unwrap();

    let got = d_out.to_vec().unwrap();
    for r in 0..16 {
        for c in 0..32 {
            let off = r * 128 + c * 4;
            let exp = u32::from_le_bytes(host_k[off..off + 4].try_into().unwrap());
            assert_eq!(got[r * 32 + c], exp, "SWIZZLE_128B mismatch at r={r} c={c}");
        }
    }
    println!("[PASS] Hardware TMA 4D SWIZZLE_128B + ldmatrix.x4: 100% bit-exact (0 mismatches)");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_flash_attn_prefill_parity_global_and_swa() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let attn_ref_k = AttentionKernels::load(&ctx).unwrap();
    let fa_k = FlashAttnPrefillKernels::load(&ctx).unwrap();

    // T = 1536 crosses rel_extent=1024 (testing interior skip + near-range bias + diagonal causal + SWA window!)
    const T: usize = 1536;
    const HQ: usize = 24;
    const HKV: usize = 8;
    const D: usize = 128;
    const REL: usize = 1024;
    const PAGES: usize = T / 64;
    const RING_CAP: usize = 4096;
    const RING_PAGES: usize = RING_CAP / 64;

    let mut rng = 0xABCDEF0123456789u64;
    let q_bf16: Vec<u16> = (0..T * HQ * D).map(|_| bf16::from_f32(rand_f32(&mut rng, 1.8)).to_bits()).collect();
    let k_bf16: Vec<u16> = (0..T * HKV * D).map(|_| bf16::from_f32(rand_f32(&mut rng, 1.8)).to_bits()).collect();
    // V is RMS-normalized (exact Inkling 2 Mini V-RMSNorm no-gamma property: RMS(v) == 1.0!)
    let mut v_bf16 = vec![0u16; T * HKV * D];
    for t in 0..T {
        for h in 0..HKV {
            let mut raw = [0.0f32; D];
            let mut ss = 0.0f32;
            for d in 0..D {
                raw[d] = rand_f32(&mut rng, 1.0);
                ss += raw[d] * raw[d];
            }
            let inv_rms = 1.0f32 / (ss / D as f32 + 1e-6).sqrt();
            for d in 0..D {
                v_bf16[(t * HKV + h) * D + d] = bf16::from_f32(raw[d] * inv_rms).to_bits();
            }
        }
    }
    let r_bf16: Vec<u16> = (0..T * HQ * 16).map(|_| bf16::from_f32(rand_f32(&mut rng, 0.4)).to_bits()).collect();
    let rel_proj_t: Vec<u16> = (0..REL * 16).map(|_| bf16::from_f32(rand_f32(&mut rng, 0.3)).to_bits()).collect();
    let sinks: Vec<f32> = (0..T * HQ).map(|_| rand_f32(&mut rng, 2.0)).collect();
    let pos_ids: Vec<i32> = (0..T as i32).collect();
    // Non-trivial shuffled page table to verify paged indirection!
    let page_table: Vec<i32> = (0..PAGES as i32).rev().collect();

    let d_q = ctx.alloc_from_slice(&q_bf16).unwrap();
    let d_k = ctx.alloc_from_slice(&k_bf16).unwrap();
    let d_v = ctx.alloc_from_slice(&v_bf16).unwrap();
    let d_r = ctx.alloc_from_slice(&r_bf16).unwrap();
    let d_rel = ctx.alloc_from_slice(&rel_proj_t).unwrap();
    let d_sinks = ctx.alloc_from_slice(&sinks).unwrap();
    let d_pos = ctx.alloc_from_slice(&pos_ids).unwrap();
    let d_pt = ctx.alloc_from_slice(&page_table).unwrap();

    // --- 1. Phase 1 Global Reference ---
    let d_kp_ref = ctx.alloc_zeroed::<u8>(PAGES * HKV * 64 * D).unwrap();
    let d_ks_ref = ctx.alloc_zeroed::<f32>(PAGES * HKV * 64).unwrap();
    let d_vp_ref = ctx.alloc_zeroed::<u8>(PAGES * HKV * 64 * D).unwrap();
    let d_vs_ref = ctx.alloc_zeroed::<f32>(PAGES * HKV * 64).unwrap();
    let d_out_gref = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();

    attn_ref_k.append_global_fp8_paged(
        &stream, d_k.device_ptr(), d_v.device_ptr(),
        d_kp_ref.device_ptr(), d_ks_ref.device_ptr(), d_vp_ref.device_ptr(), d_vs_ref.device_ptr(),
        d_pt.device_ptr(), 0, T, HKV,
    ).unwrap();
    attn_ref_k.attn_global_fp8_paged(
        &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_kp_ref.device_ptr(), d_ks_ref.device_ptr(), d_vp_ref.device_ptr(), d_vs_ref.device_ptr(),
        d_pt.device_ptr(), d_pos.device_ptr(), d_out_gref.device_ptr(),
        T, HQ, HKV, REL,
    ).unwrap();

    // --- 2. Phase 3B Global FlashAttention (MXFP8, FP8-QK+FP16-PV, F16-F32) ---
    let d_kp_fa = ctx.alloc_zeroed::<u8>(PAGES * HKV * 64 * D).unwrap();
    let d_ks_fa = ctx.alloc_zeroed::<f32>(PAGES * HKV * 64).unwrap();
    let d_vp_col = ctx.alloc_zeroed::<u8>(PAGES * HKV * D * 64).unwrap();
    let d_out_mxfp8 = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_mxfp8_f16rel = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_hyb = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_f16 = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let rel_bf_host = d_rel.to_vec().unwrap();
    let rel_f16_host: Vec<u16> = rel_bf_host
        .iter()
        .map(|&b| half::f16::from_f32(bf16::from_bits(b).to_f32()).to_bits())
        .collect();
    let d_rel_f16 = ctx.alloc_from_slice(&rel_f16_host).unwrap();
    let d_out_sh = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_apa = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();

    fa_k.append_global_fp8_colv(
        &stream, d_k.device_ptr(), d_v.device_ptr(),
        d_kp_fa.device_ptr(), d_ks_fa.device_ptr(), d_vp_col.device_ptr(),
        d_pt.device_ptr(), 0, T, HKV,
    ).unwrap();
    let tm_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kp_fa.device_ptr(), PAGES).unwrap();
    let tm_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vp_col.device_ptr(), PAGES).unwrap();

    fa_k.flash_attn_global(
        &stream, FlashAttnPrecision::Mxfp8, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_mxfp8.device_ptr(),
        T, REL,
    ).unwrap();
    fa_k.flash_attn_global_f16rel(
        &stream, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_mxfp8_f16rel.device_ptr(),
        T, REL,
    ).unwrap();
    fa_k.flash_attn_global_f16rel_shifted(
        &stream, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_sh.device_ptr(),
        T, REL, false,
    ).unwrap();
    fa_k.flash_attn_global_f16rel_shifted(
        &stream, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_apa.device_ptr(),
        T, REL, true,
    ).unwrap();
    fa_k.flash_attn_global(
        &stream, FlashAttnPrecision::Fp8QkF16Pv, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_hyb.device_ptr(),
        T, REL,
    ).unwrap();
    fa_k.flash_attn_global(
        &stream, FlashAttnPrecision::F16F32, tm_k, tm_v,
        d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_ks_fa.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out_f16.device_ptr(),
        T, REL,
    ).unwrap();

    // --- 3. SWA-1024 Parity (Phase 1 Ref vs Phase 3B MXFP8 & Hybrid) ---
    let d_kr_ref = ctx.alloc_zeroed::<u8>(HKV * RING_CAP * D).unwrap();
    let d_krs_ref = ctx.alloc_zeroed::<f32>(HKV * RING_CAP).unwrap();
    let d_vr_ref = ctx.alloc_zeroed::<u8>(HKV * RING_CAP * D).unwrap();
    let d_vrs_ref = ctx.alloc_zeroed::<f32>(HKV * RING_CAP).unwrap();
    let d_out_sref = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();

    attn_ref_k.append_swa_ring_fp8(
        &stream, d_k.device_ptr(), d_v.device_ptr(),
        d_kr_ref.device_ptr(), d_krs_ref.device_ptr(), d_vr_ref.device_ptr(), d_vrs_ref.device_ptr(),
        0, T, HKV, RING_CAP,
    ).unwrap();
    attn_ref_k.attn_swa_fp8_ring(
        &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_kr_ref.device_ptr(), d_krs_ref.device_ptr(), d_vr_ref.device_ptr(), d_vrs_ref.device_ptr(),
        d_pos.device_ptr(), d_out_sref.device_ptr(),
        T, HQ, HKV, REL, RING_CAP, REL,
    ).unwrap();

    let d_kr_fa = ctx.alloc_zeroed::<u8>(RING_PAGES * HKV * 64 * D).unwrap();
    let d_krs_fa = ctx.alloc_zeroed::<f32>(RING_PAGES * HKV * 64).unwrap();
    let d_vr_col = ctx.alloc_zeroed::<u8>(RING_PAGES * HKV * D * 64).unwrap();
    let d_out_swa_mxfp8 = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_swa_mxfp8_f16rel = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();
    let d_out_swa_hyb = ctx.alloc_zeroed::<u16>(T * HQ * D).unwrap();

    fa_k.append_swa_ring_fp8_colv(
        &stream, d_k.device_ptr(), d_v.device_ptr(),
        d_kr_fa.device_ptr(), d_krs_fa.device_ptr(), d_vr_col.device_ptr(),
        0, T, HKV, RING_PAGES,
    ).unwrap();
    let tm_sk = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kr_fa.device_ptr(), RING_PAGES).unwrap();
    let tm_sv = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vr_col.device_ptr(), RING_PAGES).unwrap();
    fa_k.flash_attn_swa(
        &stream, FlashAttnPrecision::Mxfp8, tm_sk, tm_sv,
        d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_krs_fa.device_ptr(), d_pos.device_ptr(), d_out_swa_mxfp8.device_ptr(),
        T, REL, RING_PAGES, REL,
    ).unwrap();
    fa_k.flash_attn_swa_f16rel(
        &stream, tm_sk, tm_sv,
        d_q.device_ptr(), d_r.device_ptr(), d_rel_f16.device_ptr(), d_sinks.device_ptr(),
        d_krs_fa.device_ptr(), d_pos.device_ptr(), d_out_swa_mxfp8_f16rel.device_ptr(),
        T, REL, RING_PAGES, REL,
    ).unwrap();
    fa_k.flash_attn_swa(
        &stream, FlashAttnPrecision::Fp8QkF16Pv, tm_sk, tm_sv,
        d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
        d_krs_fa.device_ptr(), d_pos.device_ptr(), d_out_swa_hyb.device_ptr(),
        T, REL, RING_PAGES, REL,
    ).unwrap();

    stream.synchronize().unwrap();

    let to_f32 = |v: Vec<u16>| -> Vec<f32> { v.into_iter().map(|b| bf16::from_bits(b).to_f32()).collect() };
    let gref = to_f32(d_out_gref.to_vec().unwrap());
    let gmxfp8 = to_f32(d_out_mxfp8.to_vec().unwrap());
    let gmxfp8_f16 = to_f32(d_out_mxfp8_f16rel.to_vec().unwrap());
    let gsh = to_f32(d_out_sh.to_vec().unwrap());
    let gapa = to_f32(d_out_apa.to_vec().unwrap());
    let ghyb = to_f32(d_out_hyb.to_vec().unwrap());
    let gf16 = to_f32(d_out_f16.to_vec().unwrap());
    let sref = to_f32(d_out_sref.to_vec().unwrap());
    let smxfp8 = to_f32(d_out_swa_mxfp8.to_vec().unwrap());
    let smxfp8_f16 = to_f32(d_out_swa_mxfp8_f16rel.to_vec().unwrap());
    let shyb = to_f32(d_out_swa_hyb.to_vec().unwrap());

    let (c_gm, r_gm, m_gm) = cosine_and_rel_l2(&gmxfp8, &gref);
    let (c_gmf, r_gmf, m_gmf) = cosine_and_rel_l2(&gmxfp8_f16, &gref);
    let (c_gsh, r_gsh, m_gsh) = cosine_and_rel_l2(&gsh, &gref);
    let (c_gapa, r_gapa, m_gapa) = cosine_and_rel_l2(&gapa, &gref);
    let (c_gh, r_gh, m_gh) = cosine_and_rel_l2(&ghyb, &gref);
    let (c_gf, r_gf, m_gf) = cosine_and_rel_l2(&gf16, &gref);
    let (c_sm, r_sm, m_sm) = cosine_and_rel_l2(&smxfp8, &sref);
    let (c_smf, r_smf, m_smf) = cosine_and_rel_l2(&smxfp8_f16, &sref);
    let (c_sh, r_sh, m_sh) = cosine_and_rel_l2(&shyb, &sref);

    println!("[GLOBAL T=1536] MXFP8      vs Ref: cos={c_gm:.6} relL2={r_gm:.5} maxAbs={m_gm:.5}");
    println!("[GLOBAL T=1536] MXFP8-F16R vs Ref: cos={c_gmf:.6} relL2={r_gmf:.5} maxAbs={m_gmf:.5}");
    println!("[GLOBAL T=1536] MXFP8-SHFT vs Ref: cos={c_gsh:.6} relL2={r_gsh:.5} maxAbs={m_gsh:.5}");
    println!("[GLOBAL T=1536] MXFP8-APA  vs Ref: cos={c_gapa:.6} relL2={r_gapa:.5} maxAbs={m_gapa:.5}");
    println!("[GLOBAL T=1536] FP8QK+F16V vs Ref: cos={c_gh:.6} relL2={r_gh:.5} maxAbs={m_gh:.5}");
    println!("[GLOBAL T=1536] F16-F32    vs Ref: cos={c_gf:.6} relL2={r_gf:.5} maxAbs={m_gf:.5}");
    println!("[SWA-1K T=1536] MXFP8      vs Ref: cos={c_sm:.6} relL2={r_sm:.5} maxAbs={m_sm:.5}");
    println!("[SWA-1K T=1536] MXFP8-F16R vs Ref: cos={c_smf:.6} relL2={r_smf:.5} maxAbs={m_smf:.5}");
    println!("[SWA-1K T=1536] FP8QK+F16V vs Ref: cos={c_sh:.6} relL2={r_sh:.5} maxAbs={m_sh:.5}");

    assert!(c_gm > 0.998, "Global MXFP8 cosine too low: {c_gm}");
    assert!(c_gmf > 0.998, "Global MXFP8-F16R cosine too low: {c_gmf}");
    assert!(c_gh > 0.999, "Global Hybrid cosine too low: {c_gh}");
    assert!(c_gf > 0.999, "Global F16 cosine too low: {c_gf}");
    assert!(c_sm > 0.998, "SWA MXFP8 cosine too low: {c_sm}");
    assert!(c_smf > 0.998, "SWA MXFP8-F16R cosine too low: {c_smf}");
    assert!(c_sh > 0.999, "SWA Hybrid cosine too low: {c_sh}");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn bench_phase3b_flash_attn_shootout_450w() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let fa_k = FlashAttnPrefillKernels::load(&ctx).unwrap();

    const HQ: usize = 24;
    const HKV: usize = 8;
    const D: usize = 128;
    const REL: usize = 1024;
    const MAX_KV: usize = 131_072; // 128K!
    const MAX_PAGES: usize = MAX_KV / 64; // 2048 pages
    const MAX_Q: usize = 8192;

    let d_q = ctx.alloc_zeroed::<u16>(MAX_Q * HQ * D).unwrap();
    let d_r = ctx.alloc_zeroed::<u16>(MAX_Q * HQ * 16).unwrap();
    let d_rel = ctx.alloc_zeroed::<u16>(REL * 16).unwrap();
    let d_sinks = ctx.alloc_zeroed::<f32>(MAX_Q * HQ).unwrap();
    let d_out = ctx.alloc_zeroed::<u16>(MAX_Q * HQ * D).unwrap();

    let d_kp = ctx.alloc_zeroed::<u8>(MAX_PAGES * HKV * 64 * D).unwrap();
    let d_ks = ctx.alloc_from_slice(&vec![0.02f32; MAX_PAGES * HKV * 64]).unwrap();
    let d_vp = ctx.alloc_zeroed::<u8>(MAX_PAGES * HKV * D * 64).unwrap();
    let page_table: Vec<i32> = (0..MAX_PAGES as i32).collect();
    let d_pt = ctx.alloc_from_slice(&page_table).unwrap();

    let tm_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kp.device_ptr(), MAX_PAGES).unwrap();
    let tm_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vp.device_ptr(), MAX_PAGES).unwrap();

    println!("\n=== PHASE 3B RTX 5090 (450 W) HYBRID FLASHATTENTION SHOOTOUT (GQA 3:1, H_q=24, H_kv=8, d=128) ===");
    println!("| Scenario | MXFP8 (967 TF/s) | FP8-QK + F16-PV | F16-F32 (242 TF/s) | Speedup (MXFP8 vs F16) |");
    println!("|---|---:|---:|---:|---:|");

    // Global scenarios: (label, q_len, start_pos) -> causal chunk [start_pos .. start_pos + q_len)
    let scenarios = [
        ("Global 4K cold (0..4K)", 4096usize, 0usize),
        ("Global 8K cold (0..8K)", 8192usize, 0usize),
        ("Global 8K @ 32K (24K..32K)", 8192usize, 24576usize),
        ("Global 8K @ 128K (120K..128K)", 8192usize, 122880usize),
    ];

    for &(label, q_len, start_pos) in &scenarios {
        let pos: Vec<i32> = (start_pos as i32..(start_pos + q_len) as i32).collect();
        let d_pos = ctx.alloc_from_slice(&pos).unwrap();
        // Exact causal attention FLOPs = 4 * HQ * D * sum_{i=0..q_len-1} (start_pos + i + 1)
        let avg_kv = start_pos as f64 + (q_len as f64 + 1.0) * 0.5;
        let flops = 4.0 * HQ as f64 * D as f64 * q_len as f64 * avg_kv;

        let ms_mx = measure_ms(&ctx, &stream, 2, 10, || {
            fa_k.flash_attn_global(
                &stream, FlashAttnPrecision::Mxfp8, tm_k, tm_v,
                d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out.device_ptr(),
                q_len, REL,
            ).unwrap();
        });
        let ms_hyb = measure_ms(&ctx, &stream, 2, 10, || {
            fa_k.flash_attn_global(
                &stream, FlashAttnPrecision::Fp8QkF16Pv, tm_k, tm_v,
                d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out.device_ptr(),
                q_len, REL,
            ).unwrap();
        });
        let ms_f16 = measure_ms(&ctx, &stream, 2, 8, || {
            fa_k.flash_attn_global(
                &stream, FlashAttnPrecision::F16F32, tm_k, tm_v,
                d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
                d_ks.device_ptr(), d_pt.device_ptr(), d_pos.device_ptr(), d_out.device_ptr(),
                q_len, REL,
            ).unwrap();
        });

        println!(
            "| {label} | {ms_mx:.3} ms ({:.1} TF/s) | {ms_hyb:.3} ms ({:.1} TF/s) | {ms_f16:.3} ms ({:.1} TF/s) | {:.2}x |",
            flops / (ms_mx * 1e9),
            flops / (ms_hyb * 1e9),
            flops / (ms_f16 * 1e9),
            ms_f16 / ms_mx
        );
    }

    // SWA-1024 benchmark at 8K chunk
    let pos_swa: Vec<i32> = (8192i32..16384i32).collect();
    let d_pos_swa = ctx.alloc_from_slice(&pos_swa).unwrap();
    let tm_sk = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kp.device_ptr(), 64).unwrap();
    let tm_sv = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vp.device_ptr(), 64).unwrap();
    let ms_swa_mx = measure_ms(&ctx, &stream, 3, 15, || {
        fa_k.flash_attn_swa(
            &stream, FlashAttnPrecision::Mxfp8, tm_sk, tm_sv,
            d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_ks.device_ptr(), d_pos_swa.device_ptr(), d_out.device_ptr(),
            8192, REL, 64, REL,
        ).unwrap();
    });
    let ms_swa_hyb = measure_ms(&ctx, &stream, 3, 15, || {
        fa_k.flash_attn_swa(
            &stream, FlashAttnPrecision::Fp8QkF16Pv, tm_sk, tm_sv,
            d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_ks.device_ptr(), d_pos_swa.device_ptr(), d_out.device_ptr(),
            8192, REL, 64, REL,
        ).unwrap();
    });
    println!(
        "| SWA-1024 8K chunk (40 visits) | {ms_swa_mx:.3} ms (40v={:.1} ms) | {ms_swa_hyb:.3} ms (40v={:.1} ms) | — | — |",
        ms_swa_mx * 40.0,
        ms_swa_hyb * 40.0
    );
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_wave7b3_fused_kv_and_shifted_parity() {
    use genesis_cuda::{ElementwiseKernels, SConv4Kernels};
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.create_stream().unwrap();
    let fa_k = FlashAttnPrefillKernels::load(&ctx).unwrap();
    let sconv_k = SConv4Kernels::load(&ctx).unwrap();
    let elem_k = ElementwiseKernels::load(&ctx).unwrap();

    const HKV: usize = 8;
    const D: usize = 128;
    const CH: usize = HKV * D;
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 33) as i32 as f32) / (i32::MAX as f32)) * scale
    };

    // Cover cold start aligned, continuation aligned, unaligned partial first+last pages + SWA ring wrap,
    // and unaligned cross-boundary ring wrap — all pre-filled with non-zero sentinels and asserting 0 diffs!
    let cases: &[(&str, usize, usize, usize)] = &[
        ("cold_aligned", 0, 512, 16),
        ("cont_aligned", 512, 512, 16),
        ("unaligned_wrap_1025", 1025, 100, 16),
        ("unaligned_cross_wrap_1000", 1000, 100, 16),
    ];

    for &(label, start_pos, t, swa_ring_pages) in cases {
        let global_pages = (start_pos + t).div_ceil(64).max(1);
        let mut mk_bf16 = |n: usize, s: f32| -> Vec<u16> {
            (0..n).map(|_| bf16::from_f32(next_f(s)).to_bits()).collect()
        };
        let k_raw = ctx.alloc_from_slice(&mk_bf16(t * CH, 5.0)).unwrap();
        let v_raw = ctx.alloc_from_slice(&mk_bf16(t * CH, 5.0)).unwrap();
        let k_hist = ctx.alloc_from_slice(&mk_bf16(3 * CH, 5.0)).unwrap();
        let v_hist = ctx.alloc_from_slice(&mk_bf16(3 * CH, 5.0)).unwrap();
        let k_sw_dyn = ctx.alloc_from_slice(&mk_bf16(4 * CH, 1.0)).unwrap();
        let v_sw_dyn = ctx.alloc_from_slice(&mk_bf16(4 * CH, 1.0)).unwrap();
        let k_sw_sta = ctx.alloc_from_slice(&mk_bf16(CH * 4, 1.0)).unwrap();
        let v_sw_sta = ctx.alloc_from_slice(&mk_bf16(CH * 4, 1.0)).unwrap();
        let dyn_k_h: Vec<f32> = (0..t * 32).map(|_| next_f(0.5)).collect();
        let dyn_v_h: Vec<f32> = (0..t * 32).map(|_| next_f(0.5)).collect();
        let dyn_k = ctx.alloc_from_slice(&dyn_k_h).unwrap();
        let dyn_v = ctx.alloc_from_slice(&dyn_v_h).unwrap();
        let mut anc_h = Vec::with_capacity(t * 3);
        for ti in 0..t {
            for lag in 1..=3 {
                anc_h.push(if ti >= lag {
                    (ti - lag) as i32
                } else if start_pos == 0 {
                    -1
                } else {
                    -((lag - ti) as i32) - 1
                });
            }
        }
        let anc = ctx.alloc_from_slice(&anc_h).unwrap();
        let pt_h: Vec<i32> = (0..global_pages as i32).collect();
        let pt = ctx.alloc_from_slice(&pt_h).unwrap();

        // Pre-fill pages with non-zero sentinels so we verify untouched prefix preservation AND tail zeroing!
        let k_sent_g = vec![0x5Au8; global_pages * HKV * 64 * D];
        let ks_sent_g = vec![1.25f32; global_pages * HKV * 64];
        let v_sent_g = vec![0xA5u8; global_pages * HKV * D * 64];

        let k_conv = ctx.alloc_zeroed::<u16>(t * CH).unwrap();
        let v_conv = ctx.alloc_zeroed::<u16>(t * CH).unwrap();
        let kp_ref = ctx.alloc_from_slice(&k_sent_g).unwrap();
        let ks_ref = ctx.alloc_from_slice(&ks_sent_g).unwrap();
        let vp_ref = ctx.alloc_from_slice(&v_sent_g).unwrap();
        let kp_fus = ctx.alloc_from_slice(&k_sent_g).unwrap();
        let ks_fus = ctx.alloc_from_slice(&ks_sent_g).unwrap();
        let vp_fus = ctx.alloc_from_slice(&v_sent_g).unwrap();

        sconv_k.launch_dynamic(&stream, k_raw.device_ptr(), k_hist.device_ptr(), k_sw_dyn.device_ptr(), dyn_k.device_ptr(), anc.device_ptr(), k_conv.device_ptr(), t, CH, HKV, D).unwrap();
        elem_k.l2_clip_bf16(&stream, k_conv.device_ptr(), t, HKV, D, 22.6274).unwrap();
        sconv_k.launch_dynamic(&stream, v_raw.device_ptr(), v_hist.device_ptr(), v_sw_dyn.device_ptr(), dyn_v.device_ptr(), anc.device_ptr(), v_conv.device_ptr(), t, CH, HKV, D).unwrap();
        elem_k.v_rmsnorm_no_gamma(&stream, v_conv.device_ptr(), t, HKV, D, 1e-6).unwrap();
        fa_k.append_global_fp8_colv(&stream, k_conv.device_ptr(), v_conv.device_ptr(), kp_ref.device_ptr(), ks_ref.device_ptr(), vp_ref.device_ptr(), pt.device_ptr(), start_pos, t, HKV).unwrap();

        fa_k.sconv_clip_append_global_fp8_colv(
            &stream, k_raw.device_ptr(), k_hist.device_ptr(), k_sw_dyn.device_ptr(), dyn_k.device_ptr(),
            v_raw.device_ptr(), v_hist.device_ptr(), v_sw_dyn.device_ptr(), dyn_v.device_ptr(),
            anc.device_ptr(), kp_fus.device_ptr(), ks_fus.device_ptr(), vp_fus.device_ptr(),
            pt.device_ptr(), start_pos, t, HKV, 22.6274, 1e-6,
        ).unwrap();
        stream.synchronize().unwrap();

        let kpr = kp_ref.to_vec().unwrap(); let kpf = kp_fus.to_vec().unwrap();
        let ksr = ks_ref.to_vec().unwrap(); let ksf = ks_fus.to_vec().unwrap();
        let vpr = vp_ref.to_vec().unwrap(); let vpf = vp_fus.to_vec().unwrap();
        let k_diff = kpr.iter().zip(&kpf).filter(|(a, b)| a != b).count();
        let ks_diff = ksr.iter().zip(&ksf).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let v_diff = vpr.iter().zip(&vpf).filter(|(a, b)| a != b).count();
        println!("[GLOBAL FUSED KV {label} start={start_pos} T={t}] k_diffs={k_diff} ks_diffs={ks_diff} v_diffs={v_diff}");
        assert_eq!(k_diff, 0, "{label}: global K byte mismatch: {k_diff}");
        assert_eq!(ks_diff, 0, "{label}: global K scale bit mismatch: {ks_diff}");
        assert_eq!(v_diff, 0, "{label}: global V byte mismatch: {v_diff}");

        // SWA comparison (with ring wrap on start_pos >= 1000 for 16-page ring = 1024 slots!)
        let k_sent_s = vec![0x5Au8; swa_ring_pages * HKV * 64 * D];
        let ks_sent_s = vec![1.25f32; swa_ring_pages * HKV * 64];
        let v_sent_s = vec![0xA5u8; swa_ring_pages * HKV * D * 64];
        let kr_ref = ctx.alloc_from_slice(&k_sent_s).unwrap();
        let krs_ref = ctx.alloc_from_slice(&ks_sent_s).unwrap();
        let vr_ref = ctx.alloc_from_slice(&v_sent_s).unwrap();
        let kr_fus = ctx.alloc_from_slice(&k_sent_s).unwrap();
        let krs_fus = ctx.alloc_from_slice(&ks_sent_s).unwrap();
        let vr_fus = ctx.alloc_from_slice(&v_sent_s).unwrap();

        sconv_k.launch_static(&stream, k_raw.device_ptr(), k_hist.device_ptr(), k_sw_sta.device_ptr(), anc.device_ptr(), k_conv.device_ptr(), t, CH).unwrap();
        elem_k.l2_clip_bf16(&stream, k_conv.device_ptr(), t, HKV, D, 22.6274).unwrap();
        sconv_k.launch_static(&stream, v_raw.device_ptr(), v_hist.device_ptr(), v_sw_sta.device_ptr(), anc.device_ptr(), v_conv.device_ptr(), t, CH).unwrap();
        elem_k.v_rmsnorm_no_gamma(&stream, v_conv.device_ptr(), t, HKV, D, 1e-6).unwrap();
        fa_k.append_swa_ring_fp8_colv(&stream, k_conv.device_ptr(), v_conv.device_ptr(), kr_ref.device_ptr(), krs_ref.device_ptr(), vr_ref.device_ptr(), start_pos, t, HKV, swa_ring_pages).unwrap();

        fa_k.sconv_clip_append_swa_fp8_colv(
            &stream, k_raw.device_ptr(), k_hist.device_ptr(), k_sw_sta.device_ptr(),
            v_raw.device_ptr(), v_hist.device_ptr(), v_sw_sta.device_ptr(),
            anc.device_ptr(), kr_fus.device_ptr(), krs_fus.device_ptr(), vr_fus.device_ptr(),
            start_pos, t, HKV, swa_ring_pages, 22.6274, 1e-6,
        ).unwrap();
        stream.synchronize().unwrap();

        let krr = kr_ref.to_vec().unwrap(); let krf = kr_fus.to_vec().unwrap();
        let krsr = krs_ref.to_vec().unwrap(); let krsf = krs_fus.to_vec().unwrap();
        let vrr = vr_ref.to_vec().unwrap(); let vrf = vr_fus.to_vec().unwrap();
        let sk_diff = krr.iter().zip(&krf).filter(|(a, b)| a != b).count();
        let sks_diff = krsr.iter().zip(&krsf).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let sv_diff = vrr.iter().zip(&vrf).filter(|(a, b)| a != b).count();
        println!("[SWA FUSED KV    {label} start={start_pos} T={t}] k_diffs={sk_diff} ks_diffs={sks_diff} v_diffs={sv_diff}");
        assert_eq!(sk_diff, 0, "{label}: swa K byte mismatch: {sk_diff}");
        assert_eq!(sks_diff, 0, "{label}: swa K scale bit mismatch: {sks_diff}");
        assert_eq!(sv_diff, 0, "{label}: swa V byte mismatch: {sv_diff}");
    }
}
