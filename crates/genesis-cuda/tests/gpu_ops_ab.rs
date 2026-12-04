use genesis_cuda::{
    block_attn_res_cpu_ref, build_linear_ancestors, matmul_bf16_cpu_ref, message_gate_cpu_ref,
    sconv4_dynamic_cpu_ref, sconv4_static_cpu_ref, CudaContext, DenseGemmKernels, LoopOpsKernels,
    SConv4Kernels,
};
use half::bf16;
use std::time::Instant;

fn rng_bf16(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        v.push(bf16::from_f32(u * scale).to_bits());
    }
    v
}

fn rng_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        v.push(u * scale);
    }
    v
}

fn max_bf16_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (bf16::from_bits(x).to_f32() - bf16::from_bits(y).to_f32()).abs())
        .fold(0.0f32, f32::max)
}

fn max_f32_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Run on an SM120a GPU via:
/// `cargo test -p genesis-cuda --test gpu_ops_ab -- --ignored --nocapture`
#[test]
#[ignore]
fn verify_operator_groups_a_and_b_sm120a() {
    let ctx = CudaContext::new(0).expect("CUDA init failed");
    let stream = ctx.create_stream().expect("stream failed");
    println!("{}", ctx.device_info().unwrap());

    // 1. Ancestor-indexed sconv4 (static + dynamic, including branching tree ancestors!)
    {
        let sconv = SConv4Kernels::load(&ctx).expect("load sconv4");
        let num_tokens = 12usize;
        let ch = 2304usize;
        let x = rng_bf16(num_tokens * ch, 101, 1.5);
        let hist = rng_bf16(3 * ch, 202, 1.5);
        let w = rng_bf16(ch * 4, 303, 0.8);
        // Non-linear branching tree ancestor table!
        let mut anc = build_linear_ancestors(num_tokens, 3);
        // Make node 8 branch from node 2 (so lags are 2, 1, 0)
        anc[8 * 3] = 2;
        anc[8 * 3 + 1] = 1;
        anc[8 * 3 + 2] = 0;

        let ref_out = sconv4_static_cpu_ref(&x, &hist, &w, &anc, num_tokens, ch);
        let dx = ctx.alloc_from_slice(&x).unwrap();
        let dh = ctx.alloc_from_slice(&hist).unwrap();
        let dw = ctx.alloc_from_slice(&w).unwrap();
        let da = ctx.alloc_from_slice(&anc).unwrap();
        let dout = ctx.alloc::<u16>(num_tokens * ch).unwrap();

        sconv
            .launch_static(
                &stream,
                dx.device_ptr(),
                dh.device_ptr(),
                dw.device_ptr(),
                da.device_ptr(),
                dout.device_ptr(),
                num_tokens,
                ch,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let got = dout.to_vec().unwrap();
        let err = max_bf16_diff(&got, &ref_out);
        println!("sconv4_static [12x2304 tree]: max_abs_err={err:.3e}");
        assert!(err <= 2e-2, "sconv4_static err too high: {err}");

        // Dynamic sconv4 (global KV: 8 heads x 128 = 1024)
        let kv_ch = 1024usize;
        let xk = rng_bf16(num_tokens * kv_ch, 404, 1.5);
        let hk = rng_bf16(3 * kv_ch, 505, 1.5);
        let sw = rng_bf16(4 * kv_ch, 606, 1.0);
        let dw_dyn = rng_f32(num_tokens * 32, 707, 0.5);
        let ref_dyn = sconv4_dynamic_cpu_ref(&xk, &hk, &sw, &dw_dyn, &anc, num_tokens, kv_ch, 8, 128);

        let dxk = ctx.alloc_from_slice(&xk).unwrap();
        let dhk = ctx.alloc_from_slice(&hk).unwrap();
        let dsw = ctx.alloc_from_slice(&sw).unwrap();
        let ddw = ctx.alloc_from_slice(&dw_dyn).unwrap();
        let doutk = ctx.alloc::<u16>(num_tokens * kv_ch).unwrap();
        sconv
            .launch_dynamic(
                &stream,
                dxk.device_ptr(),
                dhk.device_ptr(),
                dsw.device_ptr(),
                ddw.device_ptr(),
                da.device_ptr(),
                doutk.device_ptr(),
                num_tokens,
                kv_ch,
                8,
                128,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let gotk = doutk.to_vec().unwrap();
        let err_dyn = max_bf16_diff(&gotk, &ref_dyn);
        println!("sconv4_dynamic [12x1024 tree]: max_abs_err={err_dyn:.3e}");
        assert!(err_dyn <= 2e-2, "sconv4_dynamic err too high: {err_dyn}");
    }

    // 2. Block AttnRes (num_blocks=3, num_queries=3 global QKV & num_queries=4 cross-pass) + MessageGate
    {
        let lops = LoopOpsKernels::load(&ctx).expect("load loop_ops");
        let t = 8usize;
        let h = 2304usize;
        let nb = 3usize;
        let nq = 4usize;
        let bs = rng_f32(nb * t * h, 808, 1.2);
        let ps = rng_f32(t * h, 909, 1.2);
        let q = rng_f32(nq * h, 1010, 0.6);
        let ref_ar = block_attn_res_cpu_ref(&bs, &ps, &q, t, h, nb, nq, 1e-6);

        let dbs = ctx.alloc_from_slice(&bs).unwrap();
        let dps = ctx.alloc_from_slice(&ps).unwrap();
        let dq = ctx.alloc_from_slice(&q).unwrap();
        let dout = ctx.alloc::<f32>(nq * t * h).unwrap();

        lops.launch_block_attn_res(
            &stream,
            dbs.device_ptr(),
            dps.device_ptr(),
            dq.device_ptr(),
            dout.device_ptr(),
            t,
            h,
            nb,
            nq,
            1e-6,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_ar = dout.to_vec().unwrap();
        let err_ar = max_f32_diff(&got_ar, &ref_ar);
        println!("block_attn_res [T=8, B=3, Q=4, H=2304]: max_abs_err={err_ar:.3e}");
        assert!(err_ar <= 1e-4, "block_attn_res err too high: {err_ar}");

        // MessageGate (rank=64, H=2304)
        let rank = 64usize;
        let h_in = rng_f32(t * h, 1111, 1.0);
        let m_in = rng_f32(t * h, 1212, 1.0);
        let down_w = rng_bf16(rank * 2 * h, 1313, 0.05);
        let forget_w = rng_bf16(h * rank, 1414, 0.1);
        let gain_w = rng_bf16(h * rank, 1515, 0.1);
        let ref_mg = message_gate_cpu_ref(&h_in, &m_in, &down_w, &forget_w, &gain_w, t, h, rank, 1e-6);

        let dh = ctx.alloc_from_slice(&h_in).unwrap();
        let dm = ctx.alloc_from_slice(&m_in).unwrap();
        let ddw = ctx.alloc_from_slice(&down_w).unwrap();
        let dfw = ctx.alloc_from_slice(&forget_w).unwrap();
        let dgw = ctx.alloc_from_slice(&gain_w).unwrap();
        let dz = ctx.alloc::<f32>(t * rank).unwrap();
        let dmg_out = ctx.alloc::<f32>(t * h).unwrap();

        lops.launch_message_gate(
            &stream,
            dh.device_ptr(),
            dm.device_ptr(),
            ddw.device_ptr(),
            dfw.device_ptr(),
            dgw.device_ptr(),
            dz.device_ptr(),
            dmg_out.device_ptr(),
            t,
            h,
            rank,
            1e-6,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got_mg = dmg_out.to_vec().unwrap();
        let err_mg = max_f32_diff(&got_mg, &ref_mg);
        println!("message_gate [T=8, H=2304, R=64]: max_abs_err={err_mg:.3e}");
        assert!(err_mg <= 2e-4, "message_gate err too high: {err_mg}");
    }

    // 3. Dense BF16 GEMV (M=1), BF16 Tensor Core GEMM (M=73, N=3072, K=2304), and SM120a MXFP8 GEMM
    {
        let dense = DenseGemmKernels::load(&ctx).expect("load dense_gemm");
        // GEMV M=1, N=3072, K=2304
        let x1 = rng_bf16(2304, 2001, 0.5);
        let w = rng_bf16(3072 * 2304, 2002, 0.05);
        let ref1 = matmul_bf16_cpu_ref(&x1, &w, 1, 3072, 2304);
        let dx1 = ctx.alloc_from_slice(&x1).unwrap();
        let dw = ctx.alloc_from_slice(&w).unwrap();
        let dy1 = ctx.alloc::<f32>(3072).unwrap();
        dense
            .matmul_bf16_to_f32(&stream, dx1.device_ptr(), dw.device_ptr(), dy1.device_ptr(), 1, 3072, 2304)
            .unwrap();
        stream.synchronize().unwrap();
        let got1 = dy1.to_vec().unwrap();
        let err1 = max_f32_diff(&got1, &ref1);
        println!("gemv_bf16 [1x3072x2304]: max_abs_err={err1:.3e}");
        assert!(err1 <= 2e-4, "gemv_bf16 err too high: {err1}");

        // Tensor Core BF16 GEMM (odd M=73, N=195, K=2304 to verify boundary masking!)
        let (m, n, k) = (73usize, 195usize, 2304usize);
        let xm = rng_bf16(m * k, 2003, 0.5);
        let wm = rng_bf16(n * k, 2004, 0.05);
        let refm = matmul_bf16_cpu_ref(&xm, &wm, m, n, k);
        let dxm = ctx.alloc_from_slice(&xm).unwrap();
        let dwm = ctx.alloc_from_slice(&wm).unwrap();
        let dym = ctx.alloc::<f32>(m * n).unwrap();
        dense
            .matmul_bf16_to_f32(&stream, dxm.device_ptr(), dwm.device_ptr(), dym.device_ptr(), m, n, k)
            .unwrap();
        stream.synchronize().unwrap();
        let gotm = dym.to_vec().unwrap();
        let errm = max_f32_diff(&gotm, &refm);
        println!("gemm_bf16_tc [73x195x2304]: max_abs_err={errm:.3e}");
        assert!(errm <= 2e-3, "gemm_bf16_tc err too high: {errm}");

        // SM120a MXFP8 block-scaled GEMM (M=128, N=256, K=2304)
        let (mm, nn, kk) = (128usize, 256usize, 2304usize);
        let xa = rng_bf16(mm * kk, 3001, 0.5);
        let wb = rng_bf16(nn * kk, 3002, 0.1);
        let ref_mx = matmul_bf16_cpu_ref(&xa, &wb, mm, nn, kk);
        let dxa = ctx.alloc_from_slice(&xa).unwrap();
        let dwb = ctx.alloc_from_slice(&wb).unwrap();
        let daq = ctx.alloc::<u8>(mm * kk).unwrap();
        let das = ctx.alloc::<u8>(mm * (kk / 32)).unwrap();
        let dbq = ctx.alloc::<u8>(nn * kk).unwrap();
        let dbs = ctx.alloc::<u8>(nn * (kk / 32)).unwrap();
        let dcm = ctx.alloc::<f32>(mm * nn).unwrap();

        dense.quantize_bf16_to_mxfp8(&stream, dxa.device_ptr(), daq.device_ptr(), das.device_ptr(), mm, kk).unwrap();
        dense.quantize_bf16_to_mxfp8(&stream, dwb.device_ptr(), dbq.device_ptr(), dbs.device_ptr(), nn, kk).unwrap();
        dense
            .gemm_mxfp8_to_f32(
                &stream,
                daq.device_ptr(),
                das.device_ptr(),
                dbq.device_ptr(),
                dbs.device_ptr(),
                dcm.device_ptr(),
                mm,
                nn,
                kk,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let got_mx = dcm.to_vec().unwrap();
        // Relative L2 error between MXFP8 MMA and pure BF16 reference (FP8 E4M3 has 3-bit mantissa -> ~1-3% rel L2)
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&g, &r) in got_mx.iter().zip(ref_mx.iter()) {
            sq_err += ((g - r) as f64).powi(2);
            sq_ref += (r as f64).powi(2);
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        println!("gemm_mxfp8_sm120 [128x256x2304]: rel_L2_vs_bf16={rel_l2:.4}");
        assert!(rel_l2 < 0.05, "MXFP8 MMA rel_L2 too high (scale layout bug?): {rel_l2}");

        // Quick throughput measurement on [2048 x 3072 x 2304] BF16 TC GEMM & MXFP8 GEMM
        let (pm, pn, pk) = (2048usize, 3072usize, 2304usize);
        let dpa = ctx.alloc::<u16>(pm * pk).unwrap();
        let dpb = ctx.alloc::<u16>(pn * pk).unwrap();
        let dpc = ctx.alloc::<u16>(pm * pn).unwrap();
        for _ in 0..5 {
            dense.matmul_bf16(&stream, dpa.device_ptr(), dpb.device_ptr(), dpc.device_ptr(), pm, pn, pk).unwrap();
        }
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..20 {
            dense.matmul_bf16(&stream, dpa.device_ptr(), dpb.device_ptr(), dpc.device_ptr(), pm, pn, pk).unwrap();
        }
        stream.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        let tflops = (2.0 * pm as f64 * pn as f64 * pk as f64) / (ms * 1e-3) / 1e12;
        println!("gemm_bf16_tc [2048x3072x2304]: {ms:.3} ms ({tflops:.1} TFLOP/s)");
    }
}
