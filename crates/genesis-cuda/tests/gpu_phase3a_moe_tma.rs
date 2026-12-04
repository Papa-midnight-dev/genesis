use genesis_core::quant::{e4m3_to_f32, pack_nvfp4_scales_4bit};
use genesis_cuda::ffi::{
    CUevent, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_SWIZZLE_32B,
    CU_TENSOR_MAP_SWIZZLE_64B,
};
use genesis_cuda::{
    build_expert_group_plan, CudaContext, CudaStream, DenseGemmKernels, MoeKernels,
    MoePrefillTmaKernels, TileDesc,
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

fn e2m1_decode_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0xF) as usize]
}

fn softcapped_swiglu_f64(gate: f64, up: f64) -> f64 {
    let g_cap = 4.0 * (gate * 0.25).tanh();
    let sig = 1.0 / (1.0 + (-gate).exp());
    let u_cap = 25.0 * (up * 0.04).tanh();
    g_cap * sig * u_cap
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
fn test_tma_swizzle_32b_and_64b_bit_exact() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let tma_k = MoePrefillTmaKernels::load(&ctx).expect("load MoePrefillTmaKernels");

    let mut host_32 = vec![0u8; 128 * 32];
    let mut host_64 = vec![0u8; 128 * 64];
    let mut rng = 0xDEADBEEFCAFEBABEu64;
    for b in &mut host_32 {
        *b = (lcg_next(&mut rng) >> 56) as u8;
    }
    for b in &mut host_64 {
        *b = (lcg_next(&mut rng) >> 56) as u8;
    }

    let d_in32 = ctx.alloc_from_slice(&host_32).unwrap();
    let d_in64 = ctx.alloc_from_slice(&host_64).unwrap();
    let d_out32 = ctx.alloc_zeroed::<u32>(16 * 8).unwrap();
    let d_out64 = ctx.alloc_zeroed::<u32>(16 * 16).unwrap();

    let tmap_32 = ctx
        .encode_tma_2d_u8(
            d_in32.device_ptr(),
            32,
            128,
            32,
            32,
            128,
            CU_TENSOR_MAP_SWIZZLE_32B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
        .expect("encode 32B tmap");
    let tmap_64 = ctx
        .encode_tma_2d_u8(
            d_in64.device_ptr(),
            64,
            128,
            64,
            64,
            128,
            CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        )
        .expect("encode 64B tmap");

    tma_k
        .tma_swizzle_probe(&stream, tmap_32, tmap_64, d_out32.device_ptr(), d_out64.device_ptr())
        .expect("probe launch");
    stream.synchronize().unwrap();

    let got32 = d_out32.to_vec().unwrap();
    let got64 = d_out64.to_vec().unwrap();

    for r in 0..16 {
        for c in 0..8 {
            let off = r * 32 + c * 4;
            let exp = u32::from_le_bytes(host_32[off..off + 4].try_into().unwrap());
            assert_eq!(got32[r * 8 + c], exp, "SWIZZLE_32B mismatch at r={r} c={c}");
        }
        for c in 0..16 {
            let off = r * 64 + c * 4;
            let exp = u32::from_le_bytes(host_64[off..off + 4].try_into().unwrap());
            assert_eq!(got64[r * 16 + c], exp, "SWIZZLE_64B mismatch at r={r} c={c}");
        }
    }
    println!("[PASS] Hardware TMA SWIZZLE_32B & SWIZZLE_64B + ldmatrix.x4: 100% bit-exact");
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_moe_tma_nvfp4_and_mxfp8_parity_vs_fp64_and_phase1() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let moe_k = MoeKernels::load(&ctx).unwrap();
    let dense_k = DenseGemmKernels::load(&ctx).unwrap();
    let tma_k = MoePrefillTmaKernels::load(&ctx).unwrap();

    const E: usize = 128;
    const H: usize = 2304;
    const INTER: usize = 1152;
    const T: usize = 512;

    let mut rng = 0x123456789ABCDEF0u64;

    let x_bf16: Vec<u16> = (0..T * H)
        .map(|_| bf16::from_f32(rand_f32(&mut rng, 1.0)).to_bits())
        .collect();

    let mut topk_idx = vec![0i32; T * 8];
    let mut topk_w = vec![0.0f32; T * 8];
    for t in 0..T {
        let mut used = [false; E];
        let mut sum = 0.0f32;
        for s in 0..8 {
            let mut e = if (lcg_next(&mut rng) & 3) == 0 {
                (lcg_next(&mut rng) as usize) % 16
            } else {
                (lcg_next(&mut rng) as usize) % E
            };
            while used[e] {
                e = (e + 1) % E;
            }
            used[e] = true;
            topk_idx[t * 8 + s] = e as i32;
            let w = 0.1 + ((lcg_next(&mut rng) >> 40) as f32) / ((1u64 << 24) as f32);
            topk_w[t * 8 + s] = w;
            sum += w;
        }
        for s in 0..8 {
            topk_w[t * 8 + s] = topk_w[t * 8 + s] * (8.0 / sum);
        }
    }

    // Realistic NVFP4 scales in [84..95] (span <= 11 <= 15) + realistic global_scale ~0.002
    let w13_q: Vec<u8> = (0..E * (2 * INTER) * (H / 2))
        .map(|_| (lcg_next(&mut rng) >> 56) as u8)
        .collect();
    let w13_s_raw: Vec<u8> = (0..E * (2 * INTER) * (H / 16))
        .map(|_| 84u8 + ((lcg_next(&mut rng) >> 56) as u8 % 12))
        .collect();
    let (w13_packed, _) = pack_nvfp4_scales_4bit(&w13_s_raw, E * 2 * INTER, H / 16, "w13");
    let w13_gs: Vec<f32> = (0..E).map(|_| 0.001 + rand_f32(&mut rng, 0.0002).abs()).collect();

    let w2_q: Vec<u8> = (0..E * H * (INTER / 2))
        .map(|_| (lcg_next(&mut rng) >> 56) as u8)
        .collect();
    let w2_s_raw: Vec<u8> = (0..E * H * (INTER / 16))
        .map(|_| 84u8 + ((lcg_next(&mut rng) >> 56) as u8 % 12))
        .collect();
    let (w2_packed, _) = pack_nvfp4_scales_4bit(&w2_s_raw, E * H, INTER / 16, "w2");
    let w2_gs: Vec<f32> = (0..E).map(|_| 0.001 + rand_f32(&mut rng, 0.0002).abs()).collect();

    // FP64 CPU reference for tokens 0..4 (exact dequantized weights + exact FP64 SoftcappedSwiGLU!)
    const CPU_TOKS: usize = 4;
    let mut cpu_ref = vec![0.0f32; CPU_TOKS * H];
    for t in 0..CPU_TOKS {
        let mut acc_out = vec![0.0f64; H];
        for slot in 0..8 {
            let e = topk_idx[t * 8 + slot] as usize;
            let rw = topk_w[t * 8 + slot] as f64;
            let mut mid = vec![0.0f64; INTER];
            for j in 0..INTER {
                let mut dot_g = 0.0f64;
                let mut dot_u = 0.0f64;
                let row_g = e * (2 * INTER) + 2 * j;
                let row_u = row_g + 1;
                for blk in 0..(H / 16) {
                    let sg = e4m3_to_f32(w13_s_raw[row_g * (H / 16) + blk]) as f64;
                    let su = e4m3_to_f32(w13_s_raw[row_u * (H / 16) + blk]) as f64;
                    let mut dg = 0.0f64;
                    let mut du = 0.0f64;
                    for b in 0..8 {
                        let x0 = bf16::from_bits(x_bf16[t * H + blk * 16 + b * 2]).to_f32() as f64;
                        let x1 = bf16::from_bits(x_bf16[t * H + blk * 16 + b * 2 + 1]).to_f32() as f64;
                        let bg = w13_q[row_g * (H / 2) + blk * 8 + b];
                        let bu = w13_q[row_u * (H / 2) + blk * 8 + b];
                        dg += x0 * e2m1_decode_f64(bg & 0xF) + x1 * e2m1_decode_f64(bg >> 4);
                        du += x0 * e2m1_decode_f64(bu & 0xF) + x1 * e2m1_decode_f64(bu >> 4);
                    }
                    dot_g += dg * sg;
                    dot_u += du * su;
                }
                let gs = w13_gs[e] as f64;
                mid[j] = softcapped_swiglu_f64(dot_g * gs, dot_u * gs);
            }
            let gs2 = w2_gs[e] as f64;
            for c in 0..H {
                let row = e * H + c;
                let mut dot = 0.0f64;
                for blk in 0..(INTER / 16) {
                    let s = e4m3_to_f32(w2_s_raw[row * (INTER / 16) + blk]) as f64;
                    let mut d = 0.0f64;
                    for b in 0..8 {
                        let m0 = mid[blk * 16 + b * 2];
                        let m1 = mid[blk * 16 + b * 2 + 1];
                        let bw = w2_q[row * (INTER / 2) + blk * 8 + b];
                        d += m0 * e2m1_decode_f64(bw & 0xF) + m1 * e2m1_decode_f64(bw >> 4);
                    }
                    dot += d * s;
                }
                acc_out[c] += dot * gs2 * rw;
            }
        }
        for c in 0..H {
            cpu_ref[t * H + c] = acc_out[c] as f32;
        }
    }

    let d_x = ctx.alloc_from_slice(&x_bf16).unwrap();
    let d_topk_idx = ctx.alloc_from_slice(&topk_idx).unwrap();
    let d_topk_w = ctx.alloc_from_slice(&topk_w).unwrap();
    let d_w13_q = ctx.alloc_from_slice(&w13_q).unwrap();
    let d_w13_b = ctx.alloc_from_slice(&w13_packed.bases).unwrap();
    let d_w13_o = ctx.alloc_from_slice(&w13_packed.offsets_u32).unwrap();
    let d_w13_gs = ctx.alloc_from_slice(&w13_gs).unwrap();
    let d_w2_q = ctx.alloc_from_slice(&w2_q).unwrap();
    let d_w2_b = ctx.alloc_from_slice(&w2_packed.bases).unwrap();
    let d_w2_o = ctx.alloc_from_slice(&w2_packed.offsets_u32).unwrap();
    let d_w2_gs = ctx.alloc_from_slice(&w2_gs).unwrap();

    // Phase 1 Reference NVFP4 Grouped MoE
    let plan = build_expert_group_plan(&topk_idx, T, E);
    let m_total = T * 8;
    let d_offs_ref = ctx.alloc_from_slice(&plan.expert_offsets).unwrap();
    let d_st_ref = ctx.alloc_from_slice(&plan.sorted_tok_ids).unwrap();
    let d_ts_ref = ctx.alloc_from_slice(&plan.tok_to_sorted).unwrap();
    let d_gath = ctx.alloc::<u16>(m_total * H).unwrap();
    let d_aq = ctx.alloc::<u8>(m_total * H).unwrap();
    let d_as = ctx.alloc::<u8>(m_total * (H / 16)).unwrap();
    let d_ags = ctx.alloc::<f32>(m_total).unwrap();
    let d_grp_f32 = ctx.alloc::<f32>(m_total * 2 * INTER).unwrap();
    let d_mid_bf16 = ctx.alloc::<u16>(m_total * INTER).unwrap();
    let d_out_ref = ctx.alloc::<u16>(T * H).unwrap();

    moe_k.gather_bf16(&stream, d_x.device_ptr(), d_st_ref.device_ptr(), d_gath.device_ptr(), m_total, H).unwrap();
    moe_k.quantize_bf16_to_nvfp4(&stream, d_gath.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), d_ags.device_ptr(), m_total, H).unwrap();
    moe_k.grouped_nvfp4_4bit_mma(&stream, d_aq.device_ptr(), d_as.device_ptr(), d_ags.device_ptr(), d_w13_q.device_ptr(), d_w13_b.device_ptr(), d_w13_o.device_ptr(), d_w13_gs.device_ptr(), d_offs_ref.device_ptr(), d_grp_f32.device_ptr(), E, 2 * INTER, H).unwrap();
    moe_k.swiglu_interleaved_f32_to_bf16(&stream, d_grp_f32.device_ptr(), d_mid_bf16.device_ptr(), m_total, INTER).unwrap();
    moe_k.quantize_bf16_to_nvfp4(&stream, d_mid_bf16.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), d_ags.device_ptr(), m_total, INTER).unwrap();
    moe_k.grouped_nvfp4_4bit_mma(&stream, d_aq.device_ptr(), d_as.device_ptr(), d_ags.device_ptr(), d_w2_q.device_ptr(), d_w2_b.device_ptr(), d_w2_o.device_ptr(), d_w2_gs.device_ptr(), d_offs_ref.device_ptr(), d_grp_f32.device_ptr(), E, H, INTER).unwrap();
    moe_k.scatter_accum_f32_to_bf16(&stream, d_grp_f32.device_ptr(), d_ts_ref.device_ptr(), d_topk_w.device_ptr(), d_out_ref.device_ptr(), T, H).unwrap();
    stream.synchronize().unwrap();
    let ref_f32: Vec<f32> = d_out_ref.to_vec().unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();

    // Phase 3A TMA Pipeline
    let m_cap = T * 8 + E * 16 + 128;
    let d_xq = ctx.alloc::<u8>(T * (H / 2)).unwrap();
    let d_xs = ctx.alloc::<u8>(T * (H / 16)).unwrap();
    let d_xgs = ctx.alloc::<f32>(T).unwrap();
    let d_perm_q = ctx.alloc_zeroed::<u8>(m_cap * (H / 2)).unwrap();
    let d_perm_s = ctx.alloc_zeroed::<u8>(m_cap * (H / 16)).unwrap();
    let d_perm_gs = ctx.alloc_zeroed::<f32>(m_cap).unwrap();
    let d_mid_q = ctx.alloc_zeroed::<u8>(m_cap * (INTER / 2)).unwrap();
    let d_mid_s = ctx.alloc_zeroed::<u8>(m_cap * (INTER / 16)).unwrap();
    let d_w2_out = ctx.alloc::<u16>(m_cap * H).unwrap();
    let d_accum = ctx.alloc::<f32>(T * H).unwrap();
    let d_out_full = ctx.alloc::<u16>(T * H).unwrap();
    let d_out_sub = ctx.alloc::<u16>(T * H).unwrap();

    let d_cnt = ctx.alloc::<i32>(E).unwrap();
    let d_off = ctx.alloc::<i32>(E + 1).unwrap();
    let d_cur = ctx.alloc::<i32>(E).unwrap();
    let d_end = ctx.alloc::<i32>(E).unwrap();
    let d_w13_tiles = ctx.alloc::<TileDesc>((m_cap / 128 + E) * 18).unwrap();
    let d_w2_tiles = ctx.alloc::<TileDesc>((m_cap / 128 + E) * 18).unwrap();
    let d_meta = ctx.alloc::<i32>(4).unwrap();
    let d_st = ctx.alloc::<i32>(m_cap).unwrap();
    let d_ts = ctx.alloc::<i32>(T * 8).unwrap();

    tma_k.quantize_bf16_to_nvfp4_fast(&stream, d_x.device_ptr(), d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(), T, H).unwrap();

    let tm_a13 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, d_perm_q.device_ptr(), m_cap, H / 2).unwrap();
    let tm_b13 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, d_w13_q.device_ptr(), E, 2 * INTER, H / 2, true).unwrap();
    let tm_a2 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, d_mid_q.device_ptr(), m_cap, INTER / 2).unwrap();
    let tm_b2 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, d_w2_q.device_ptr(), E, H, INTER / 2, false).unwrap();

    for &(batches, out_ptr) in &[(1usize, d_out_full.device_ptr()), (4usize, d_out_sub.device_ptr())] {
        let num_e = E / batches;
        for b in 0..batches {
            let eb = b * num_e;
            tma_k.count_and_build_lpt_plan(
                &ctx, &stream, d_topk_idx.device_ptr(),
                d_cnt.device_ptr(), d_off.device_ptr(), d_cur.device_ptr(), d_end.device_ptr(),
                d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                d_st.device_ptr(), d_ts.device_ptr(),
                T, eb, num_e, 128, (2 * INTER) / 128, H / 256,
            ).unwrap();
            tma_k.permute_nvfp4(
                &stream, d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(),
                d_ts.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), d_perm_gs.device_ptr(),
                T, H / 2, H / 16,
            ).unwrap();
            tma_k.launch_nvfp4_w13_swiglu(
                &stream, tm_a13, tm_b13,
                d_perm_s.device_ptr(), d_perm_gs.device_ptr(),
                d_w13_b.device_ptr(), d_w13_o.device_ptr(), d_w13_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(),
                d_mid_q.device_ptr(), d_mid_s.device_ptr(), eb, 2 * INTER, H,
            ).unwrap();
            tma_k.launch_nvfp4_w2(
                &stream, tm_a2, tm_b2,
                d_mid_s.device_ptr(),
                d_w2_b.device_ptr(), d_w2_o.device_ptr(), d_w2_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                d_w2_out.device_ptr(), eb, H, INTER,
            ).unwrap();
            let mode = if batches == 1 { 0 } else if b == 0 { 1 } else if b + 1 == batches { 3 } else { 2 };
            tma_k.scatter_bf16(
                &stream, d_w2_out.device_ptr(), d_ts.device_ptr(), d_topk_w.device_ptr(),
                out_ptr, d_accum.device_ptr(), T, H, mode,
            ).unwrap();
        }
    }
    stream.synchronize().unwrap();

    let out_full: Vec<f32> = d_out_full.to_vec().unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
    let out_sub: Vec<f32> = d_out_sub.to_vec().unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();

    let (cos_sub, rel_sub, _) = cosine_and_rel_l2(&out_full, &out_sub);
    let (cos_p1, rel_p1, _) = cosine_and_rel_l2(&out_full, &ref_f32);
    let (cos_cpu, rel_cpu, _) = cosine_and_rel_l2(&out_full[..CPU_TOKS * H], &cpu_ref);
    let (cos_p1_cpu, rel_p1_cpu, _) = cosine_and_rel_l2(&ref_f32[..CPU_TOKS * H], &cpu_ref);
    println!("[NVFP4 PARITY] 4x32-Subtiled vs Full-128: cos={cos_sub:.7} relL2={rel_sub:.6}");
    println!("[NVFP4 PARITY] TMA vs Phase1-Ref:         cos={cos_p1:.6} relL2={rel_p1:.5}");
    println!("[NVFP4 PARITY] TMA vs FP64-CPU (4 toks):  cos={cos_cpu:.6} relL2={rel_cpu:.5} (Phase1 vs FP64-CPU: cos={cos_p1_cpu:.6} relL2={rel_p1_cpu:.5})");
    assert!(cos_sub >= 0.999999 && rel_sub <= 1e-4);
    assert!(cos_p1 > 0.995);
    assert!(cos_cpu > 0.985 && (cos_cpu - cos_p1_cpu).abs() < 0.002);

    // MXFP8 (L20..23) Parity vs Phase 1 MXFP8 Grouped MMA
    let mw13_q: Vec<u8> = (0..E * (2 * INTER) * H).map(|_| ((lcg_next(&mut rng) >> 56) as u8) & 0x7Fu8).collect();
    let mw13_s: Vec<u8> = (0..E * (2 * INTER) * (H / 32)).map(|_| 118u8 + ((lcg_next(&mut rng) >> 56) as u8 % 6)).collect();
    let mw2_q: Vec<u8> = (0..E * H * INTER).map(|_| ((lcg_next(&mut rng) >> 56) as u8) & 0x7Fu8).collect();
    let mw2_s: Vec<u8> = (0..E * H * (INTER / 32)).map(|_| 118u8 + ((lcg_next(&mut rng) >> 56) as u8 % 6)).collect();

    let d_mw13_q = ctx.alloc_from_slice(&mw13_q).unwrap();
    let d_mw13_s = ctx.alloc_from_slice(&mw13_s).unwrap();
    let d_mw2_q = ctx.alloc_from_slice(&mw2_q).unwrap();
    let d_mw2_s = ctx.alloc_from_slice(&mw2_s).unwrap();

    let d_out_mref = ctx.alloc::<u16>(T * H).unwrap();
    dense_k.quantize_bf16_to_mxfp8(&stream, d_gath.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), m_total, H).unwrap();
    moe_k.grouped_mxfp8_mma(&stream, d_aq.device_ptr(), d_as.device_ptr(), d_mw13_q.device_ptr(), d_mw13_s.device_ptr(), d_offs_ref.device_ptr(), d_grp_f32.device_ptr(), E, 2 * INTER, H).unwrap();
    moe_k.swiglu_interleaved_f32_to_bf16(&stream, d_grp_f32.device_ptr(), d_mid_bf16.device_ptr(), m_total, INTER).unwrap();
    dense_k.quantize_bf16_to_mxfp8(&stream, d_mid_bf16.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), m_total, INTER).unwrap();
    moe_k.grouped_mxfp8_mma(&stream, d_aq.device_ptr(), d_as.device_ptr(), d_mw2_q.device_ptr(), d_mw2_s.device_ptr(), d_offs_ref.device_ptr(), d_grp_f32.device_ptr(), E, H, INTER).unwrap();
    moe_k.scatter_accum_f32_to_bf16(&stream, d_grp_f32.device_ptr(), d_ts_ref.device_ptr(), d_topk_w.device_ptr(), d_out_mref.device_ptr(), T, H).unwrap();

    let d_mxq = ctx.alloc::<u8>(T * H).unwrap();
    let d_mxs = ctx.alloc::<u8>(T * (H / 32)).unwrap();
    let d_mperm_q = ctx.alloc_zeroed::<u8>(m_cap * H).unwrap();
    let d_mperm_s = ctx.alloc_zeroed::<u8>(m_cap * (H / 32)).unwrap();
    let d_mmid_q = ctx.alloc_zeroed::<u8>(m_cap * INTER).unwrap();
    let d_mmid_s = ctx.alloc_zeroed::<u8>(m_cap * (INTER / 32)).unwrap();
    let d_out_mtma = ctx.alloc::<u16>(T * H).unwrap();

    let tm_ma13 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, d_mperm_q.device_ptr(), m_cap, H).unwrap();
    let tm_mb13 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, d_mw13_q.device_ptr(), E, 2 * INTER, H).unwrap();
    let tm_ma2 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, d_mmid_q.device_ptr(), m_cap, INTER).unwrap();
    let tm_mb2 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, d_mw2_q.device_ptr(), E, H, INTER).unwrap();

    dense_k.quantize_bf16_to_mxfp8(&stream, d_x.device_ptr(), d_mxq.device_ptr(), d_mxs.device_ptr(), T, H).unwrap();
    tma_k.count_and_build_lpt_plan(
        &ctx, &stream, d_topk_idx.device_ptr(),
        d_cnt.device_ptr(), d_off.device_ptr(), d_cur.device_ptr(), d_end.device_ptr(),
        d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
        d_st.device_ptr(), d_ts.device_ptr(),
        T, 0, E, 128, (2 * INTER) / 128, H / 128,
    ).unwrap();
    tma_k.permute_mxfp8(&stream, d_mxq.device_ptr(), d_mxs.device_ptr(), d_ts.device_ptr(), d_mperm_q.device_ptr(), d_mperm_s.device_ptr(), T, H, H / 32).unwrap();
    tma_k.launch_mxfp8_w13_swiglu(
        &stream, tm_ma13, tm_mb13, d_mperm_s.device_ptr(), d_mw13_s.device_ptr(),
        d_off.device_ptr(), d_end.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(),
        d_mmid_q.device_ptr(), d_mmid_s.device_ptr(), 0, 2 * INTER, H,
    ).unwrap();
    tma_k.launch_mxfp8_w2(
        &stream, tm_ma2, tm_mb2, d_mmid_s.device_ptr(), d_mw2_s.device_ptr(),
        d_off.device_ptr(), d_end.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
        d_w2_out.device_ptr(), 0, H, INTER,
    ).unwrap();
    tma_k.scatter_bf16(&stream, d_w2_out.device_ptr(), d_ts.device_ptr(), d_topk_w.device_ptr(), d_out_mtma.device_ptr(), d_accum.device_ptr(), T, H, 0).unwrap();
    stream.synchronize().unwrap();

    let mref_f32: Vec<f32> = d_out_mref.to_vec().unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
    let mtma_f32: Vec<f32> = d_out_mtma.to_vec().unwrap().into_iter().map(|b| bf16::from_bits(b).to_f32()).collect();
    let (cos_m, rel_m, max_m) = cosine_and_rel_l2(&mtma_f32, &mref_f32);
    println!("[MXFP8 PARITY] TMA vs Phase1-Ref: cos={cos_m:.7} relL2={rel_m:.6} maxAbs={max_m:.6}");
    assert!(cos_m > 0.9999);
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn bench_phase3a_winner_450w() {
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.create_stream().expect("CUDA stream");
    let dense_k = DenseGemmKernels::load(&ctx).unwrap();
    let tma_k = MoePrefillTmaKernels::load(&ctx).unwrap();

    const E: usize = 128;
    const H: usize = 2304;
    const INTER: usize = 1152;
    const MAX_T: usize = 12288;

    let mut rng = 0xCAFEBABE12345678u64;
    let d_x = ctx.alloc_zeroed::<u16>(MAX_T * H).unwrap();
    let d_w13_q = ctx.alloc_zeroed::<u8>(E * (2 * INTER) * (H / 2)).unwrap();
    let d_w13_b = ctx.alloc_from_slice(&vec![96u8; E * 2 * INTER]).unwrap();
    let d_w13_o = ctx.alloc_zeroed::<u32>(E * (2 * INTER) * (H / 128)).unwrap();
    let d_w13_gs = ctx.alloc_from_slice(&vec![0.002f32; E]).unwrap();
    let d_w2_q = ctx.alloc_zeroed::<u8>(E * H * (INTER / 2)).unwrap();
    let d_w2_b = ctx.alloc_from_slice(&vec![96u8; E * H]).unwrap();
    let d_w2_o = ctx.alloc_zeroed::<u32>(E * H * (INTER / 128)).unwrap();
    let d_w2_gs = ctx.alloc_from_slice(&vec![0.002f32; E]).unwrap();

    let d_mw13_q = ctx.alloc_zeroed::<u8>(E * (2 * INTER) * H).unwrap();
    let d_mw13_s = ctx.alloc_from_slice(&vec![120u8; E * (2 * INTER) * (H / 32)]).unwrap();
    let d_mw2_q = ctx.alloc_zeroed::<u8>(E * H * INTER).unwrap();
    let d_mw2_s = ctx.alloc_from_slice(&vec![120u8; E * H * (INTER / 32)]).unwrap();

    let m_cap = MAX_T * 8 + E * 16 + 128;
    let d_xq = ctx.alloc::<u8>(MAX_T * (H / 2)).unwrap();
    let d_xs = ctx.alloc::<u8>(MAX_T * (H / 16)).unwrap();
    let d_xgs = ctx.alloc_from_slice(&vec![0.01f32; MAX_T]).unwrap();
    let d_perm_q = ctx.alloc_zeroed::<u8>(m_cap * (H / 2)).unwrap();
    let d_perm_s = ctx.alloc_zeroed::<u8>(m_cap * (H / 16)).unwrap();
    let d_perm_gs = ctx.alloc_from_slice(&vec![0.01f32; m_cap]).unwrap();
    let d_mid_q = ctx.alloc_zeroed::<u8>(m_cap * (INTER / 2)).unwrap();
    let d_mid_s = ctx.alloc_zeroed::<u8>(m_cap * (INTER / 16)).unwrap();
    let d_w2_out = ctx.alloc::<u16>(m_cap * H).unwrap();
    let d_accum = ctx.alloc::<f32>(MAX_T * H).unwrap();
    let d_out = ctx.alloc::<u16>(MAX_T * H).unwrap();

    let d_cnt = ctx.alloc::<i32>(E).unwrap();
    let d_off = ctx.alloc::<i32>(E + 1).unwrap();
    let d_cur = ctx.alloc::<i32>(E).unwrap();
    let d_end = ctx.alloc::<i32>(E).unwrap();
    let d_w13_tiles = ctx.alloc::<TileDesc>((m_cap / 128 + E) * 18).unwrap();
    let d_w2_tiles = ctx.alloc::<TileDesc>((m_cap / 128 + E) * 18).unwrap();
    let d_meta = ctx.alloc::<i32>(4).unwrap();
    let d_st = ctx.alloc::<i32>(m_cap).unwrap();
    let d_ts = ctx.alloc::<i32>(MAX_T * 8).unwrap();

    let m_cap_mx = 8192 * 8 + E * 16 + 128;
    let d_mxq = ctx.alloc::<u8>(8192 * H).unwrap();
    let d_mxs = ctx.alloc::<u8>(8192 * (H / 32)).unwrap();
    let d_mperm_q = ctx.alloc_zeroed::<u8>(m_cap_mx * H).unwrap();
    let d_mperm_s = ctx.alloc_zeroed::<u8>(m_cap_mx * (H / 32)).unwrap();
    let d_mmid_q = ctx.alloc_zeroed::<u8>(m_cap_mx * INTER).unwrap();
    let d_mmid_s = ctx.alloc_zeroed::<u8>(m_cap_mx * (INTER / 32)).unwrap();

    let tm_a13 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, d_perm_q.device_ptr(), m_cap, H / 2).unwrap();
    let tm_b13 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, d_w13_q.device_ptr(), E, 2 * INTER, H / 2, true).unwrap();
    let tm_a2 = MoePrefillTmaKernels::encode_a_tmap_nvfp4(&ctx, d_mid_q.device_ptr(), m_cap, INTER / 2).unwrap();
    let tm_b2 = MoePrefillTmaKernels::encode_b_tmap_nvfp4(&ctx, d_w2_q.device_ptr(), E, H, INTER / 2, false).unwrap();

    println!("\n=== PHASE 3A WINNER BENCHMARK (1 CTA/SM Deep Pipe, 0 Spills, RTX 5090 @ 450 W) ===");
    for &t in &[1024usize, 4096, 8192, 12288] {
        let mut topk_idx = vec![0i32; t * 8];
        let mut topk_w = vec![1.0f32; t * 8];
        for tok in 0..t {
            let mut used = [false; E];
            for s in 0..8 {
                let mut e = (lcg_next(&mut rng) as usize) % E;
                while used[e] {
                    e = (e + 1) % E;
                }
                used[e] = true;
                topk_idx[tok * 8 + s] = e as i32;
                topk_w[tok * 8 + s] = 1.0;
            }
        }
        let d_ti = ctx.alloc_from_slice(&topk_idx).unwrap();
        let d_tw = ctx.alloc_from_slice(&topk_w).unwrap();
        let flops_w13 = 2.0 * (t * 8) as f64 * (2 * INTER) as f64 * H as f64;
        let flops_w2 = 2.0 * (t * 8) as f64 * H as f64 * INTER as f64;

        tma_k.count_and_build_lpt_plan(
            &ctx, &stream, d_ti.device_ptr(),
            d_cnt.device_ptr(), d_off.device_ptr(), d_cur.device_ptr(), d_end.device_ptr(),
            d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
            d_st.device_ptr(), d_ts.device_ptr(),
            t, 0, E, 128, (2 * INTER) / 128, H / 256,
        ).unwrap();
        stream.synchronize().unwrap();
        let w13_ms = measure_ms(&ctx, &stream, 5, 25, || {
            tma_k.launch_nvfp4_w13_swiglu(
                &stream, tm_a13, tm_b13,
                d_perm_s.device_ptr(), d_perm_gs.device_ptr(),
                d_w13_b.device_ptr(), d_w13_o.device_ptr(), d_w13_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(),
                d_mid_q.device_ptr(), d_mid_s.device_ptr(), 0, 2 * INTER, H,
            ).unwrap();
        });
        let w2_ms = measure_ms(&ctx, &stream, 5, 25, || {
            tma_k.launch_nvfp4_w2(
                &stream, tm_a2, tm_b2,
                d_mid_s.device_ptr(),
                d_w2_b.device_ptr(), d_w2_o.device_ptr(), d_w2_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                d_w2_out.device_ptr(), 0, H, INTER,
            ).unwrap();
        });
        let full_ms = measure_ms(&ctx, &stream, 3, 15, || {
            tma_k.quantize_bf16_to_nvfp4_fast(&stream, d_x.device_ptr(), d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(), t, H).unwrap();
            tma_k.count_and_build_lpt_plan(
                &ctx, &stream, d_ti.device_ptr(),
                d_cnt.device_ptr(), d_off.device_ptr(), d_cur.device_ptr(), d_end.device_ptr(),
                d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                d_st.device_ptr(), d_ts.device_ptr(),
                t, 0, E, 128, (2 * INTER) / 128, H / 256,
            ).unwrap();
            tma_k.permute_nvfp4(
                &stream, d_xq.device_ptr(), d_xs.device_ptr(), d_xgs.device_ptr(),
                d_ts.device_ptr(), d_perm_q.device_ptr(), d_perm_s.device_ptr(), d_perm_gs.device_ptr(),
                t, H / 2, H / 16,
            ).unwrap();
            tma_k.launch_nvfp4_w13_swiglu(
                &stream, tm_a13, tm_b13,
                d_perm_s.device_ptr(), d_perm_gs.device_ptr(),
                d_w13_b.device_ptr(), d_w13_o.device_ptr(), d_w13_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(),
                d_mid_q.device_ptr(), d_mid_s.device_ptr(), 0, 2 * INTER, H,
            ).unwrap();
            tma_k.launch_nvfp4_w2(
                &stream, tm_a2, tm_b2,
                d_mid_s.device_ptr(),
                d_w2_b.device_ptr(), d_w2_o.device_ptr(), d_w2_gs.device_ptr(),
                d_off.device_ptr(), d_end.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                d_w2_out.device_ptr(), 0, H, INTER,
            ).unwrap();
            tma_k.scatter_bf16(
                &stream, d_w2_out.device_ptr(), d_ts.device_ptr(), d_tw.device_ptr(),
                d_out.device_ptr(), d_accum.device_ptr(), t, H, 0,
            ).unwrap();
        });
        println!(
            "  T={t:5} NVFP4: w13={w13_ms:.3}ms ({:.1} TF/s) | w2={w2_ms:.3}ms ({:.1} TF/s) | full={full_ms:.3}ms (44v={:.1}ms)",
            flops_w13 / (w13_ms * 1e9),
            flops_w2 / (w2_ms * 1e9),
            full_ms * 44.0
        );

        if t == 8192 {
            let tm_ma13 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, d_mperm_q.device_ptr(), m_cap_mx, H).unwrap();
            let tm_mb13 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, d_mw13_q.device_ptr(), E, 2 * INTER, H).unwrap();
            let tm_ma2 = MoePrefillTmaKernels::encode_a_tmap_mxfp8(&ctx, d_mmid_q.device_ptr(), m_cap_mx, INTER).unwrap();
            let tm_mb2 = MoePrefillTmaKernels::encode_b_tmap_mxfp8(&ctx, d_mw2_q.device_ptr(), E, H, INTER).unwrap();
            let full_mx = measure_ms(&ctx, &stream, 3, 15, || {
                dense_k.quantize_bf16_to_mxfp8(&stream, d_x.device_ptr(), d_mxq.device_ptr(), d_mxs.device_ptr(), t, H).unwrap();
                tma_k.count_and_build_lpt_plan(
                    &ctx, &stream, d_ti.device_ptr(),
                    d_cnt.device_ptr(), d_off.device_ptr(), d_cur.device_ptr(), d_end.device_ptr(),
                    d_w13_tiles.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                    d_st.device_ptr(), d_ts.device_ptr(),
                    t, 0, E, 128, (2 * INTER) / 128, H / 128,
                ).unwrap();
                tma_k.permute_mxfp8(&stream, d_mxq.device_ptr(), d_mxs.device_ptr(), d_ts.device_ptr(), d_mperm_q.device_ptr(), d_mperm_s.device_ptr(), t, H, H / 32).unwrap();
                tma_k.launch_mxfp8_w13_swiglu(
                    &stream, tm_ma13, tm_mb13, d_mperm_s.device_ptr(), d_mw13_s.device_ptr(),
                    d_off.device_ptr(), d_end.device_ptr(), d_w13_tiles.device_ptr(), d_meta.device_ptr(),
                    d_mmid_q.device_ptr(), d_mmid_s.device_ptr(), 0, 2 * INTER, H,
                ).unwrap();
                tma_k.launch_mxfp8_w2(
                    &stream, tm_ma2, tm_mb2, d_mmid_s.device_ptr(), d_mw2_s.device_ptr(),
                    d_off.device_ptr(), d_end.device_ptr(), d_w2_tiles.device_ptr(), d_meta.device_ptr(),
                    d_w2_out.device_ptr(), 0, H, INTER,
                ).unwrap();
                tma_k.scatter_bf16(&stream, d_w2_out.device_ptr(), d_ts.device_ptr(), d_tw.device_ptr(), d_out.device_ptr(), d_accum.device_ptr(), t, H, 0).unwrap();
            });
            println!("  T= 8192 MXFP8: full={full_mx:.3}ms (4v={:.1}ms)", full_mx * 4.0);
        }
    }
}
