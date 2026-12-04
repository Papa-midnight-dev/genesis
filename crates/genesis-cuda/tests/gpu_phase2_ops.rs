use genesis_core::{
    e4m3_to_f32, quantize_bf16_matrix_to_mxfp8, quantize_bf16_matrix_to_nvfp4_4bit,
    PackedNvfp4Scales4Bit,
};
use genesis_cuda::{
    build_expert_group_plan, hybrid_attn_cpu_ref, AttentionKernels, CudaContext, DecodeFastKernels,
    GuardedStepGraph, MoeKernels, StepControlBlock, TokenSlotDesc,
};
use half::bf16;
use std::time::Instant;

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn det_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            bf16::from_f32(u * scale).to_bits()
        })
        .collect()
}

fn rel_l2_f32(got: &[f32], rf: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &r) in got.iter().zip(rf.iter()) {
        let d = (g - r) as f64;
        num += d * d;
        den += (r as f64) * (r as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_bf16(got: &[u16], rf: &[u16]) -> f64 {
    let g: Vec<f32> = got.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    let r: Vec<f32> = rf.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
    rel_l2_f32(&g, &r)
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn verify_and_bench_phase2_dense_and_lm_head() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let fast = DecodeFastKernels::load(&ctx).expect("load decode_fast");

    // 1. NVFP4 4-bit GEMV accuracy + bandwidth on real LM-head dims [N=200058, K=2304]
    {
        let n_small = 1024usize;
        let k = 2304usize;
        let m = 12usize;
        let x_bf = det_bf16(m * k, 11, 0.5);
        let w_bf = det_bf16(n_small * k, 22, 0.25);
        let q = quantize_bf16_matrix_to_nvfp4_4bit(&w_bf, n_small, k);
        let packed = PackedNvfp4Scales4Bit {
            rows: n_small,
            k_blocks: k / 16,
            bases: q.bases.clone(),
            offsets_u32: q.offsets_u32.clone(),
        };
        let scales_u8 = packed.unpack_all();

        let mut ref_out = vec![0.0f32; m * n_small];
        for r in 0..n_small {
            let mut w_row = vec![0.0f64; k];
            for c in 0..k {
                let byte = q.packed_q[r * (k / 2) + c / 2];
                let nib = if (c & 1) == 0 { byte & 0xF } else { (byte >> 4) & 0xF };
                let sc = e4m3_to_f32(scales_u8[r * (k / 16) + c / 16]) as f64;
                w_row[c] = E2M1_LUT[nib as usize] as f64 * sc * q.global_scale as f64;
            }
            for t in 0..m {
                let mut acc = 0.0f64;
                for c in 0..k {
                    acc += bf16::from_bits(x_bf[t * k + c]).to_f32() as f64 * w_row[c];
                }
                let y = acc as f32;
                ref_out[t * n_small + r] = 30.0 * (y / 30.0).tanh();
            }
        }

        let dx = ctx.alloc_from_slice(&x_bf).unwrap();
        let dwp = ctx.alloc_from_slice(&q.packed_q).unwrap();
        let dwb = ctx.alloc_from_slice(&q.bases).unwrap();
        let dwo = ctx.alloc_from_slice(&q.offsets_u32).unwrap();
        let dout = ctx.alloc_zeroed::<f32>(m * n_small).unwrap();

        fast.gemv_nvfp4_4bit_f32(
            &stream, dx.device_ptr(), dwp.device_ptr(), dwb.device_ptr(), dwo.device_ptr(),
            q.global_scale, 30.0, dout.device_ptr(), 1, n_small, k,
        ).unwrap();
        stream.synchronize().unwrap();
        let mut got_all = vec![0.0f32; m * n_small];
        dout.copy_to_host(&mut got_all).unwrap();
        let err1 = rel_l2_f32(&got_all[..n_small], &ref_out[..n_small]);
        assert!(err1 < 1e-3, "NVFP4 GEMV M=1 rel_l2={err1}");

        fast.gemv_nvfp4_4bit_f32(
            &stream, dx.device_ptr(), dwp.device_ptr(), dwb.device_ptr(), dwo.device_ptr(),
            q.global_scale, 30.0, dout.device_ptr(), m, n_small, k,
        ).unwrap();
        stream.synchronize().unwrap();
        dout.copy_to_host(&mut got_all).unwrap();
        let err12 = rel_l2_f32(&got_all, &ref_out);
        assert!(err12 < 1e-3, "NVFP4 GEMV M=12 rel_l2={err12}");
        println!("[OK] gemv_nvfp4_4bit_fast_f32: M=1 rel_l2={err1:.3e}, M=12 rel_l2={err12:.3e}");

        // Bandwidth benchmark on full LM head [200058 x 2304] (245.1 MB)
        let n_lm = 200_058usize;
        let wp_big = ctx.alloc_zeroed::<u8>(n_lm * (k / 2)).unwrap();
        let wb_big = ctx.alloc_zeroed::<u8>(n_lm).unwrap();
        let wo_big = ctx.alloc_zeroed::<u32>(n_lm * (k / 128)).unwrap();
        let out_big = ctx.alloc_zeroed::<f32>(16 * n_lm).unwrap();
        let x16 = ctx.alloc_zeroed::<u16>(16 * k).unwrap();
        let bytes_w = (n_lm * (k / 2) + n_lm + n_lm * (k / 128) * 4) as f64;

        for &w in &[1usize, 8, 16] {
            for _ in 0..10 {
                fast.gemv_nvfp4_4bit_f32(
                    &stream, x16.device_ptr(), wp_big.device_ptr(), wb_big.device_ptr(), wo_big.device_ptr(),
                    1.0, 30.0, out_big.device_ptr(), w, n_lm, k,
                ).unwrap();
            }
            stream.synchronize().unwrap();
            let iters = 60;
            let t0 = Instant::now();
            for _ in 0..iters {
                fast.gemv_nvfp4_4bit_f32(
                    &stream, x16.device_ptr(), wp_big.device_ptr(), wb_big.device_ptr(), wo_big.device_ptr(),
                    1.0, 30.0, out_big.device_ptr(), w, n_lm, k,
                ).unwrap();
            }
            stream.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let total_bytes = bytes_w * (w.div_ceil(8) as f64) + (w * n_lm * 4) as f64;
            let gbps = total_bytes / (us * 1e3);
            println!("[BENCH] LM-Head NVFP4 [200058x2304] W={w:2}: {us:6.1} us  ({gbps:6.1} GB/s)");
        }
    }

    // 2. MXFP8 GEMV (K=2304 and K=3072 wo_ud)
    {
        for &(n, k, m) in &[(3072usize, 2304usize, 12usize), (2304, 3072, 12)] {
            let x_bf = det_bf16(m * k, 33 + k as u64, 0.5);
            let w_bf = det_bf16(n * k, 44 + n as u64, 0.25);
            let q = quantize_bf16_matrix_to_mxfp8(&w_bf, n, k);

            let mut ref_out = vec![0.0f32; m * n];
            let k_blk = k / 32;
            for r in 0..n {
                let mut w_row = vec![0.0f64; k];
                for c in 0..k {
                    let sc = f32::from_bits((q.s_ue8m0[r * k_blk + c / 32] as u32) << 23) as f64;
                    w_row[c] = e4m3_to_f32(q.q_e4m3[r * k + c]) as f64 * sc;
                }
                for t in 0..m {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += bf16::from_bits(x_bf[t * k + c]).to_f32() as f64 * w_row[c];
                    }
                    ref_out[t * n + r] = acc as f32;
                }
            }

            let dx = ctx.alloc_from_slice(&x_bf).unwrap();
            let dwq = ctx.alloc_from_slice(&q.q_e4m3).unwrap();
            let dws = ctx.alloc_from_slice(&q.s_ue8m0).unwrap();
            let dout = ctx.alloc_zeroed::<f32>(m * n).unwrap();

            fast.gemv_mxfp8_f32(&stream, dx.device_ptr(), dwq.device_ptr(), dws.device_ptr(), dout.device_ptr(), 1, n, k).unwrap();
            stream.synchronize().unwrap();
            let mut got = vec![0.0f32; m * n];
            dout.copy_to_host(&mut got).unwrap();
            let e1 = rel_l2_f32(&got[..n], &ref_out[..n]);
            assert!(e1 < 1e-3, "MXFP8 GEMV M=1 K={k} rel_l2={e1}");

            fast.gemv_mxfp8_f32(&stream, dx.device_ptr(), dwq.device_ptr(), dws.device_ptr(), dout.device_ptr(), m, n, k).unwrap();
            stream.synchronize().unwrap();
            dout.copy_to_host(&mut got).unwrap();
            let em = rel_l2_f32(&got, &ref_out);
            assert!(em < 1e-3, "MXFP8 GEMV M={m} K={k} rel_l2={em}");
            println!("[OK] gemv_mxfp8_fast [{n}x{k}]: M=1 rel_l2={e1:.3e}, M={m} rel_l2={em:.3e}");
        }
    }
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn verify_and_bench_phase2_moe_decode() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let moe = MoeKernels::load(&ctx).expect("moe");
    let fast = DecodeFastKernels::load(&ctx).expect("decode_fast");

    let n_exp = 128usize;
    let h = 2304usize;
    let inter = 1152usize;

    // 1. Test GPU route grouper vs CPU build_expert_group_plan for W=1, 8, 16
    for &w in &[1usize, 8, 16] {
        let mut topk = vec![0i32; w * 8];
        for t in 0..w {
            for s in 0..8 {
                topk[t * 8 + s] = ((t * 7 + s * 13) % n_exp) as i32;
            }
        }
        let cpu_plan = build_expert_group_plan(&topk, w, n_exp);

        let d_topk = ctx.alloc_from_slice(&topk).unwrap();
        let d_ue = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_eo = ctx.alloc_zeroed::<i32>(129).unwrap();
        let d_st = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_ss = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_t2s = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();

        fast.gpu_group_routes_small_w(
            &stream, d_topk.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(),
            d_st.device_ptr(), d_ss.device_ptr(), d_t2s.device_ptr(), d_nu.device_ptr(), w,
        ).unwrap();
        stream.synchronize().unwrap();

        let mut nu = [0i32; 1];
        d_nu.copy_to_host(&mut nu).unwrap();
        let num_u = nu[0] as usize;
        let expected_active: Vec<i32> = (0..n_exp)
            .filter(|&e| cpu_plan.expert_offsets[e + 1] > cpu_plan.expert_offsets[e])
            .map(|e| e as i32)
            .collect();
        assert_eq!(num_u, expected_active.len());

        let mut ue = vec![0i32; 128];
        let mut eo = vec![0i32; 129];
        let mut st = vec![0i32; 128];
        let mut ss = vec![0i32; 128];
        let mut t2s = vec![0i32; 128];
        d_ue.copy_to_host(&mut ue).unwrap();
        d_eo.copy_to_host(&mut eo).unwrap();
        d_st.copy_to_host(&mut st).unwrap();
        d_ss.copy_to_host(&mut ss).unwrap();
        d_t2s.copy_to_host(&mut t2s).unwrap();

        for u in 0..num_u {
            assert_eq!(ue[u], expected_active[u]);
            assert_eq!(eo[u], cpu_plan.expert_offsets[expected_active[u] as usize]);
        }
        assert_eq!(eo[num_u], (w * 8) as i32);
        assert_eq!(&st[..w * 8], &cpu_plan.sorted_tok_ids[..]);
        assert_eq!(&t2s[..w * 8], &cpu_plan.tok_to_sorted[..]);
        for idx in 0..(w * 8) {
            let tok = st[idx] as usize;
            let slot = ss[idx] as usize;
            assert_eq!(t2s[tok * 8 + slot], idx as i32);
        }
        println!("[OK] gpu_group_routes_small_w W={w:2}: |union E|={num_u} bit-exact vs CPU");
    }

    // 2. Verify NVFP4 union w13 + decode1/union w2 vs Phase 1 MoeKernels
    let mut seed = 12345u64;
    let mut rand_bytes = |n: usize| -> Vec<u8> {
        (0..n).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 56) as u8
        }).collect()
    };
    {
        let e_test = 16usize;
        let sub_w13 = rand_bytes(e_test * (2 * inter) * (h / 2));
        let sub_w2 = rand_bytes(e_test * h * (inter / 2));
        let dw13_q = ctx.alloc_from_slice(&sub_w13).unwrap();
        let dw13_b = ctx.alloc_from_slice(&vec![0x38u8; e_test * 2 * inter]).unwrap();
        let dw13_o = ctx.alloc_zeroed::<u32>(e_test * (2 * inter) * (h / 128)).unwrap();
        let dw13_g = ctx.alloc_from_slice(&vec![0.1f32; e_test]).unwrap();
        let dw2_q = ctx.alloc_from_slice(&sub_w2).unwrap();
        let dw2_b = ctx.alloc_from_slice(&vec![0x38u8; e_test * h]).unwrap();
        let dw2_o = ctx.alloc_zeroed::<u32>(e_test * h * (inter / 128)).unwrap();
        let dw2_g = ctx.alloc_from_slice(&vec![0.1f32; e_test]).unwrap();

        let w = 8usize;
        let x_bf = det_bf16(w * h, 777, 0.5);
        let mut topk = vec![0i32; w * 8];
        let mut topw = vec![0.125f32; w * 8];
        for t in 0..w {
            for s in 0..8 {
                topk[t * 8 + s] = ((t * 3 + s * 2) % e_test) as i32;
                topw[t * 8 + s] = 0.08 + 0.02 * s as f32;
            }
        }
        let dx = ctx.alloc_from_slice(&x_bf).unwrap();
        let d_topk = ctx.alloc_from_slice(&topk).unwrap();
        let d_topw = ctx.alloc_from_slice(&topw).unwrap();
        let d_mid_ref = ctx.alloc_zeroed::<u16>(w * 8 * inter).unwrap();
        let d_mid_fast = ctx.alloc_zeroed::<u16>(w * 8 * inter).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<u16>(w * h).unwrap();
        let d_out_fast = ctx.alloc_zeroed::<u16>(w * h).unwrap();

        let d_ue = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_eo = ctx.alloc_zeroed::<i32>(129).unwrap();
        let d_st = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_ss = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_t2s = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();
        let d_sw2 = ctx.alloc_zeroed::<f32>(w * 8 * h).unwrap();

        moe.decode_nvfp4_4bit_w13_swiglu(&stream, dx.device_ptr(), d_topk.device_ptr(), dw13_q.device_ptr(), dw13_b.device_ptr(), dw13_o.device_ptr(), dw13_g.device_ptr(), d_mid_ref.device_ptr(), w, h, inter).unwrap();
        moe.decode_nvfp4_4bit_w2_accum(&stream, d_mid_ref.device_ptr(), d_topk.device_ptr(), d_topw.device_ptr(), dw2_q.device_ptr(), dw2_b.device_ptr(), dw2_o.device_ptr(), dw2_g.device_ptr(), d_out_ref.device_ptr(), w, h, inter).unwrap();

        fast.gpu_group_routes_small_w(&stream, d_topk.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_t2s.device_ptr(), d_nu.device_ptr(), w).unwrap();
        fast.union_nvfp4_4bit_w13_swiglu(&stream, dx.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), dw13_q.device_ptr(), dw13_b.device_ptr(), dw13_o.device_ptr(), dw13_g.device_ptr(), d_mid_fast.device_ptr(), w, h, inter).unwrap();
        // Test w2 on identical d_mid_ref to separate w2 precision from w13 BF16 ULP noise
        fast.union_nvfp4_4bit_w2_fast(&stream, d_mid_ref.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), dw2_q.device_ptr(), dw2_b.device_ptr(), dw2_o.device_ptr(), dw2_g.device_ptr(), d_sw2.device_ptr(), w, h, inter).unwrap();
        moe.scatter_accum_f32_to_bf16(&stream, d_sw2.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out_fast.device_ptr(), w, h).unwrap();
        stream.synchronize().unwrap();

        let mut mr = vec![0u16; w * 8 * inter];
        let mut mf = vec![0u16; w * 8 * inter];
        let mut or_ = vec![0u16; w * h];
        let mut of = vec![0u16; w * h];
        d_mid_ref.copy_to_host(&mut mr).unwrap();
        d_mid_fast.copy_to_host(&mut mf).unwrap();
        d_out_ref.copy_to_host(&mut or_).unwrap();
        d_out_fast.copy_to_host(&mut of).unwrap();
        let e_mid = rel_l2_bf16(&mf, &mr);
        let e_out = rel_l2_bf16(&of, &or_);
        assert!(e_mid < 2e-3, "NVFP4 union w13 rel_l2={e_mid}");
        assert!(e_out < 3e-3, "NVFP4 union w2 rel_l2={e_out}");

        let d_out1 = ctx.alloc_zeroed::<u16>(h).unwrap();
        fast.decode1_nvfp4_4bit_w2_fast(&stream, d_mid_ref.device_ptr(), d_topk.device_ptr(), d_topw.device_ptr(), dw2_q.device_ptr(), dw2_b.device_ptr(), dw2_o.device_ptr(), dw2_g.device_ptr(), d_out1.device_ptr(), h, inter).unwrap();
        stream.synchronize().unwrap();
        let mut o1 = vec![0u16; h];
        d_out1.copy_to_host(&mut o1).unwrap();
        let e_dec1 = rel_l2_bf16(&o1, &or_[..h]);
        assert!(e_dec1 < 3e-3, "NVFP4 decode1 w2 rel_l2={e_dec1}");
        println!("[OK] NVFP4 fast MoE: union_w13={e_mid:.3e}, union_w2={e_out:.3e}, decode1_w2={e_dec1:.3e}");
    }

    // 3. Benchmark 128-expert NVFP4 MoE bandwidth at W=1, 8, 16
    {
        let w13_q = ctx.alloc_zeroed::<u8>(n_exp * (2 * inter) * (h / 2)).unwrap();
        let w13_b = ctx.alloc_from_slice(&vec![0x38u8; n_exp * 2 * inter]).unwrap();
        let w13_o = ctx.alloc_zeroed::<u32>(n_exp * (2 * inter) * (h / 128)).unwrap();
        let w13_g = ctx.alloc_from_slice(&vec![0.125f32; n_exp]).unwrap();
        let w2_q = ctx.alloc_zeroed::<u8>(n_exp * h * (inter / 2)).unwrap();
        let w2_b = ctx.alloc_from_slice(&vec![0x38u8; n_exp * h]).unwrap();
        let w2_o = ctx.alloc_zeroed::<u32>(n_exp * h * (inter / 128)).unwrap();
        let w2_g = ctx.alloc_from_slice(&vec![0.125f32; n_exp]).unwrap();

        let dx = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
        let d_mid = ctx.alloc_zeroed::<u16>(16 * 8 * inter).unwrap();
        let d_out = ctx.alloc_zeroed::<u16>(16 * h).unwrap();
        let d_sw2 = ctx.alloc_zeroed::<f32>(16 * 8 * h).unwrap();
        let d_ue = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_eo = ctx.alloc_zeroed::<i32>(129).unwrap();
        let d_st = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_ss = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_t2s = ctx.alloc_zeroed::<i32>(128).unwrap();
        let d_nu = ctx.alloc_zeroed::<i32>(1).unwrap();

        for &w in &[1usize, 8, 16] {
            let mut topk = vec![0i32; w * 8];
            let topw = vec![0.125f32; w * 8];
            for t in 0..w {
                for s in 0..8 {
                    topk[t * 8 + s] = ((t * 5 + s * 15) % n_exp) as i32;
                }
            }
            let d_topk = ctx.alloc_from_slice(&topk).unwrap();
            let d_topw = ctx.alloc_from_slice(&topw).unwrap();
            fast.gpu_group_routes_small_w(&stream, d_topk.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_t2s.device_ptr(), d_nu.device_ptr(), w).unwrap();
            stream.synchronize().unwrap();
            let mut nu = [0i32; 1];
            d_nu.copy_to_host(&mut nu).unwrap();
            let uniq = nu[0] as usize;

            for _ in 0..10 {
                fast.union_nvfp4_4bit_w13_swiglu(&stream, dx.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), w13_q.device_ptr(), w13_b.device_ptr(), w13_o.device_ptr(), w13_g.device_ptr(), d_mid.device_ptr(), w, h, inter).unwrap();
                if w == 1 {
                    fast.decode1_nvfp4_4bit_w2_fast(&stream, d_mid.device_ptr(), d_topk.device_ptr(), d_topw.device_ptr(), w2_q.device_ptr(), w2_b.device_ptr(), w2_o.device_ptr(), w2_g.device_ptr(), d_out.device_ptr(), h, inter).unwrap();
                } else {
                    fast.union_nvfp4_4bit_w2_fast(&stream, d_mid.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), w2_q.device_ptr(), w2_b.device_ptr(), w2_o.device_ptr(), w2_g.device_ptr(), d_sw2.device_ptr(), w, h, inter).unwrap();
                    moe.scatter_accum_f32_to_bf16(&stream, d_sw2.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out.device_ptr(), w, h).unwrap();
                }
            }
            stream.synchronize().unwrap();

            let iters = 100;
            let t0 = Instant::now();
            for _ in 0..iters {
                fast.union_nvfp4_4bit_w13_swiglu(&stream, dx.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), w13_q.device_ptr(), w13_b.device_ptr(), w13_o.device_ptr(), w13_g.device_ptr(), d_mid.device_ptr(), w, h, inter).unwrap();
                if w == 1 {
                    fast.decode1_nvfp4_4bit_w2_fast(&stream, d_mid.device_ptr(), d_topk.device_ptr(), d_topw.device_ptr(), w2_q.device_ptr(), w2_b.device_ptr(), w2_o.device_ptr(), w2_g.device_ptr(), d_out.device_ptr(), h, inter).unwrap();
                } else {
                    fast.union_nvfp4_4bit_w2_fast(&stream, d_mid.device_ptr(), d_ue.device_ptr(), d_eo.device_ptr(), d_st.device_ptr(), d_ss.device_ptr(), d_nu.device_ptr(), w2_q.device_ptr(), w2_b.device_ptr(), w2_o.device_ptr(), w2_g.device_ptr(), d_sw2.device_ptr(), w, h, inter).unwrap();
                    moe.scatter_accum_f32_to_bf16(&stream, d_sw2.device_ptr(), d_t2s.device_ptr(), d_topw.device_ptr(), d_out.device_ptr(), w, h).unwrap();
                }
            }
            stream.synchronize().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes_per_exp = ((2 * inter) * (h / 2 + 1 + (h / 128) * 4) + h * (inter / 2 + 1 + (inter / 128) * 4)) as f64;
            let gbps = (uniq as f64 * bytes_per_exp) / (us * 1e3);
            println!("[BENCH] NVFP4 MoE W={w:2} (|union E|={uniq:2}): {us:6.1} us  ({gbps:6.1} GB/s)");
        }
    }
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn verify_and_bench_phase2_splitk_attn_and_if_graph() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let attn = AttentionKernels::load(&ctx).expect("attn");
    let fast = DecodeFastKernels::load(&ctx).expect("decode_fast");

    // 1. Verify Split-K FlashDecoding (global ctx=160 vs CPU ref + ctx=32K speedup!)
    {
        let seq_len = 160usize;
        let q_heads = 24usize;
        let kv_heads = 8usize;
        let hd = 128usize;
        let d_rel = 16usize;

        let q_all = det_bf16(seq_len * q_heads * hd, 101, 0.5);
        let k_all = det_bf16(seq_len * kv_heads * hd, 102, 0.5);
        let v_all = det_bf16(seq_len * kv_heads * hd, 103, 0.5);
        let r_all = det_bf16(seq_len * q_heads * d_rel, 104, 0.3);
        let rel_b = det_bf16(1024 * d_rel, 105, 0.2);
        let sinks: Vec<f32> = (0..seq_len * q_heads).map(|i| ((i % 7) as f32) * 0.1 - 0.3).collect();

        let q_pos_all: Vec<i32> = (0..seq_len as i32).collect();
        let ref_all = hybrid_attn_cpu_ref(
            &q_all, &k_all, &v_all, &r_all, &rel_b, &sinks,
            &q_pos_all, q_heads, kv_heads, 0, 1024,
        );
        let ref_last = &ref_all[(seq_len - 1) * q_heads * hd..];

        let num_pages = 8usize;
        let page_table: Vec<i32> = (0..num_pages as i32).collect();
        let d_pt = ctx.alloc_from_slice(&page_table).unwrap();
        let d_kp = ctx.alloc_zeroed::<u8>(num_pages * 64 * kv_heads * hd).unwrap();
        let d_ks = ctx.alloc_zeroed::<f32>(num_pages * 64 * kv_heads).unwrap();
        let d_vp = ctx.alloc_zeroed::<u8>(num_pages * 64 * kv_heads * hd).unwrap();
        let d_vs = ctx.alloc_zeroed::<f32>(num_pages * 64 * kv_heads).unwrap();
        let d_rel_b = ctx.alloc_from_slice(&rel_b).unwrap();

        let d_k = ctx.alloc_from_slice(&k_all).unwrap();
        let d_v = ctx.alloc_from_slice(&v_all).unwrap();
        attn.append_global_fp8_paged(
            &stream, d_k.device_ptr(), d_v.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
            d_pt.device_ptr(), 0, seq_len - 1, kv_heads,
        ).unwrap();

        let ctrl_init = StepControlBlock {
            active: 1,
            seq_len: (seq_len - 1) as i32,
            batch_w: 1,
            eos_token_id: 200006,
            last_token_id: 0,
            steps_done: 0,
            max_steps: 10,
            ring_cap: 1024,
            cond_handle: 0,
        };
        let d_ctrl = ctx.alloc_from_slice(&[ctrl_init]).unwrap();
        let d_qpos = ctx.alloc_from_slice(&[(seq_len - 1) as i32]).unwrap();
        let d_klast = ctx.alloc_from_slice(&k_all[(seq_len - 1) * kv_heads * hd..]).unwrap();
        let d_vlast = ctx.alloc_from_slice(&v_all[(seq_len - 1) * kv_heads * hd..]).unwrap();
        let d_qlast = ctx.alloc_from_slice(&q_all[(seq_len - 1) * q_heads * hd..]).unwrap();
        let d_rlast = ctx.alloc_from_slice(&r_all[(seq_len - 1) * q_heads * d_rel..]).unwrap();
        let d_slast = ctx.alloc_from_slice(&sinks[(seq_len - 1) * q_heads..]).unwrap();

        fast.kv_append_global_ctrl(
            &stream, d_klast.device_ptr(), d_vlast.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(),
            d_pt.device_ptr(), d_ctrl.device_ptr(), 1, kv_heads,
        ).unwrap();

        let num_splits = 8usize;
        let d_po = ctx.alloc_zeroed::<f32>(num_splits * q_heads * hd).unwrap();
        let d_pm = ctx.alloc_zeroed::<f32>(num_splits * q_heads).unwrap();
        let d_pl = ctx.alloc_zeroed::<f32>(num_splits * q_heads).unwrap();
        let d_out = ctx.alloc_zeroed::<u16>(q_heads * hd).unwrap();

        fast.flash_decode_splitk_global(
            &stream, d_qlast.device_ptr(), d_rlast.device_ptr(), d_rel_b.device_ptr(), d_slast.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp.device_ptr(), d_vs.device_ptr(), d_pt.device_ptr(),
            d_qpos.device_ptr(), d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            0, d_out.device_ptr(), 1, q_heads, kv_heads, num_splits, 1024, 0.0,
        ).unwrap();
        stream.synchronize().unwrap();

        let mut got = vec![0u16; q_heads * hd];
        d_out.copy_to_host(&mut got).unwrap();
        let err = rel_l2_bf16(&got, ref_last);
        assert!(err < 0.035, "Split-K global FP8 rel_l2={err}");
        println!("[OK] flash_decode_splitk_global (ctx={seq_len}, S={num_splits}): rel_l2={err:.5} vs BF16 CPU ref");

        // Benchmark Split-K vs Phase 1 single-block at ctx=32768!
        let ctx32k = 32768usize;
        let pages32k = ctx32k / 64;
        let pt32k: Vec<i32> = (0..pages32k as i32).collect();
        let d_pt32 = ctx.alloc_from_slice(&pt32k).unwrap();
        let d_kp32 = ctx.alloc_zeroed::<u8>(pages32k * 64 * kv_heads * hd).unwrap();
        let d_ks32 = ctx.alloc_from_slice(&vec![1.0f32; pages32k * 64 * kv_heads]).unwrap();
        let d_vp32 = ctx.alloc_zeroed::<u8>(pages32k * 64 * kv_heads * hd).unwrap();
        let d_vs32 = ctx.alloc_from_slice(&vec![1.0f32; pages32k * 64 * kv_heads]).unwrap();
        let d_qpos32 = ctx.alloc_from_slice(&[(ctx32k - 1) as i32]).unwrap();
        let splits32 = 32usize;
        let d_po32 = ctx.alloc_zeroed::<f32>(splits32 * q_heads * hd).unwrap();
        let d_pm32 = ctx.alloc_zeroed::<f32>(splits32 * q_heads).unwrap();
        let d_pl32 = ctx.alloc_zeroed::<f32>(splits32 * q_heads).unwrap();

        for _ in 0..10 {
            attn.attn_global_fp8_paged(&stream, d_qlast.device_ptr(), d_rlast.device_ptr(), d_rel_b.device_ptr(), d_slast.device_ptr(), d_kp32.device_ptr(), d_ks32.device_ptr(), d_vp32.device_ptr(), d_vs32.device_ptr(), d_pt32.device_ptr(), d_qpos32.device_ptr(), d_out.device_ptr(), 1, q_heads, kv_heads, 1024).unwrap();
        }
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..50 {
            attn.attn_global_fp8_paged(&stream, d_qlast.device_ptr(), d_rlast.device_ptr(), d_rel_b.device_ptr(), d_slast.device_ptr(), d_kp32.device_ptr(), d_ks32.device_ptr(), d_vp32.device_ptr(), d_vs32.device_ptr(), d_pt32.device_ptr(), d_qpos32.device_ptr(), d_out.device_ptr(), 1, q_heads, kv_heads, 1024).unwrap();
        }
        stream.synchronize().unwrap();
        let us_p1 = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

        for _ in 0..10 {
            fast.flash_decode_splitk_global(&stream, d_qlast.device_ptr(), d_rlast.device_ptr(), d_rel_b.device_ptr(), d_slast.device_ptr(), d_kp32.device_ptr(), d_ks32.device_ptr(), d_vp32.device_ptr(), d_vs32.device_ptr(), d_pt32.device_ptr(), d_qpos32.device_ptr(), d_pm32.device_ptr(), d_pl32.device_ptr(), d_po32.device_ptr(), 0, d_out.device_ptr(), 1, q_heads, kv_heads, splits32, 1024, 0.0).unwrap();
        }
        stream.synchronize().unwrap();
        let t1 = Instant::now();
        for _ in 0..50 {
            fast.flash_decode_splitk_global(&stream, d_qlast.device_ptr(), d_rlast.device_ptr(), d_rel_b.device_ptr(), d_slast.device_ptr(), d_kp32.device_ptr(), d_ks32.device_ptr(), d_vp32.device_ptr(), d_vs32.device_ptr(), d_pt32.device_ptr(), d_qpos32.device_ptr(), d_pm32.device_ptr(), d_pl32.device_ptr(), d_po32.device_ptr(), 0, d_out.device_ptr(), 1, q_heads, kv_heads, splits32, 1024, 0.0).unwrap();
        }
        stream.synchronize().unwrap();
        let us_sk = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
        let bytes_kv32 = (ctx32k * kv_heads * hd * 2) as f64;
        println!(
            "[BENCH] Global FP8 Attn @ ctx=32K (1 visit): Phase1={us_p1:.1} us vs SplitK(S=32)={us_sk:.1} us ({:.2}x faster, {:.1} GB/s)",
            us_p1 / us_sk,
            bytes_kv32 / (us_sk * 1e3)
        );
    }

    // 2. Verify CUDA 12.4+ Conditional IF Guarded Step Graph!
    {
        let vocab = 200_058usize;
        let mut logits = vec![-1.0f32; vocab];
        logits[4242] = 10.0;
        let d_logits = ctx.alloc_from_slice(&logits).unwrap();
        let d_pv = ctx.alloc_zeroed::<f32>(128).unwrap();
        let d_pi = ctx.alloc_zeroed::<u32>(128).unwrap();
        let ctrl0 = StepControlBlock {
            active: 1,
            seq_len: 10,
            batch_w: 1,
            eos_token_id: 200006,
            last_token_id: 0,
            steps_done: 0,
            max_steps: 3, // STOP after 3 steps!
            ring_cap: 1024,
            cond_handle: 0,
        };
        let d_ctrl = ctx.alloc_from_slice(&[ctrl0]).unwrap();
        let d_slots = ctx.alloc_from_slice(&[TokenSlotDesc::default()]).unwrap();

        let graph = GuardedStepGraph::capture_if_guarded(
            &ctx,
            &stream,
            |s, h| fast.step_guard_eval(s, d_ctrl.device_ptr(), h),
            |s, _h| {
                fast.argmax_and_advance(
                    s,
                    d_logits.device_ptr(),
                    d_pv.device_ptr(),
                    d_pi.device_ptr(),
                    d_ctrl.device_ptr(),
                    d_slots.device_ptr(),
                    vocab,
                    1,
                )
            },
        )
        .expect("capture_if_guarded");

        assert!(graph.is_guarded());

        for _ in 0..6 {
            graph.launch(&stream).expect("graph launch");
        }
        stream.synchronize().expect("sync");

        let mut out_ctrl = [StepControlBlock::default()];
        d_ctrl.copy_to_host(&mut out_ctrl).unwrap();
        assert_eq!(out_ctrl[0].steps_done, 3, "IF guard failed to stop at max_steps=3: {:?}", out_ctrl[0]);
        assert_eq!(out_ctrl[0].seq_len, 13);
        assert_eq!(out_ctrl[0].last_token_id, 4242);
        assert_eq!(out_ctrl[0].active, 0);
        println!(
            "[OK] CUDA 12.4+ Conditional IF GuardedStepGraph: 6 pre-enqueued launches cleanly halted at steps_done={} (seq_len={}, tok={}, active={})",
            out_ctrl[0].steps_done, out_ctrl[0].seq_len, out_ctrl[0].last_token_id, out_ctrl[0].active
        );
    }
}
