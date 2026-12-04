use genesis_core::quantize_bf16_matrix_to_rowfp8;
use genesis_cuda::{
    build_linear_ancestors, message_gate_cpu_ref, CudaContext, DenseGemmKernels,
    DensePrefillTmaKernels, ElementwiseKernels, LoopOpsKernels, MoeKernels, SConv4Kernels,
};
use half::bf16;

fn lcg_f32(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32;
    (u - 0.5) * 2.0
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn phase3c_verify_dense_tma_and_fast_prefill_ops() {
    let ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = ctx.create_stream().expect("stream");
    let dtma = DensePrefillTmaKernels::load(&ctx).expect("load DensePrefillTmaKernels");
    let dk = DenseGemmKernels::load(&ctx).expect("load DenseGemmKernels");
    let lk = LoopOpsKernels::load(&ctx).expect("load LoopOpsKernels");
    let mk = MoeKernels::load(&ctx).expect("load MoeKernels");

    let mut seed = 0x3C00_1234_5678u64;

    // 1. Verify quantize_bf16_to_mxfp8_fast vs reference quantize_bf16_to_mxfp8 (bit-exact!)
    {
        let m = 256usize;
        let k = 2304usize;
        let x_bf: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 3.0).to_bits()).collect();
        let d_x = ctx.alloc_from_slice(&x_bf).unwrap();
        let d_q_ref = ctx.alloc_zeroed::<u8>(m * k).unwrap();
        let d_s_ref = ctx.alloc_zeroed::<u8>(m * (k / 32)).unwrap();
        let d_q_fast = ctx.alloc_zeroed::<u8>(m * k).unwrap();
        let d_s_fast = ctx.alloc_zeroed::<u8>(m * (k / 32)).unwrap();

        dk.quantize_bf16_to_mxfp8(&stream, d_x.device_ptr(), d_q_ref.device_ptr(), d_s_ref.device_ptr(), m, k).unwrap();
        dtma.quantize_bf16_to_mxfp8_fast(&stream, d_x.device_ptr(), d_q_fast.device_ptr(), d_s_fast.device_ptr(), m, k).unwrap();
        stream.synchronize().unwrap();

        let q_ref = d_q_ref.to_vec().unwrap();
        let s_ref = d_s_ref.to_vec().unwrap();
        let q_fast = d_q_fast.to_vec().unwrap();
        let s_fast = d_s_fast.to_vec().unwrap();
        assert_eq!(s_ref, s_fast, "MXFP8 UE8M0 scales mismatch!");
        assert_eq!(q_ref, q_fast, "MXFP8 E4M3 quantized bytes mismatch!");
        println!("[PASS] quantize_bf16_to_mxfp8_fast: 100% bit-exact vs reference ({} elements)", m * k);
    }

    // 2. Verify dense_tma_rowfp8_bf16 vs CPU FP64 (M=64, 300; N=384, 3072; K=2304, 3072)
    for &(m, n, k) in &[(64usize, 384usize, 2304usize), (300, 3072, 2304), (192, 2304, 3072)] {
        let x_bf: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5).to_bits()).collect();
        let w_bf: Vec<u16> = (0..n * k).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.25).to_bits()).collect();
        let wq = quantize_bf16_matrix_to_rowfp8(&w_bf, n, k);

        let d_x = ctx.alloc_from_slice(&x_bf).unwrap();
        let m_cap = m.div_ceil(128) * 128;
        let d_aq = ctx.alloc_zeroed::<u8>(m_cap * k).unwrap();
        let d_as = ctx.alloc_zeroed::<u8>(m_cap * (k / 32)).unwrap();
        let d_bq = ctx.alloc_from_slice(&wq.q_e4m3).unwrap();
        let d_bs = ctx.alloc_from_slice(&wq.row_scales).unwrap();
        let d_out = ctx.alloc_zeroed::<u16>(m * n).unwrap();

        let tmap_a = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, d_aq.device_ptr(), m_cap, k).unwrap();
        let tmap_b = DensePrefillTmaKernels::encode_matrix_tmap_u8(&ctx, d_bq.device_ptr(), n, k).unwrap();

        dtma.quantize_bf16_to_mxfp8_fast(&stream, d_x.device_ptr(), d_aq.device_ptr(), d_as.device_ptr(), m, k).unwrap();
        dtma.dense_tma_rowfp8_bf16(
            &stream, tmap_a, tmap_b, d_as.device_ptr(), d_bs.device_ptr(), d_out.device_ptr(), m, n, k,
        ).unwrap();
        stream.synchronize().unwrap();

        let out_gpu = d_out.to_vec().unwrap();
        // Check rows spanning all 4 warps and multiple M-tiles (0..m.min(160))
        let mut dot_num = 0.0f64;
        let mut norm_r = 0.0f64;
        let mut norm_g = 0.0f64;
        let mut max_abs = 0.0f64;
        for r in (0..m).step_by((m / 32).max(1)) {
            for c in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += bf16::from_bits(x_bf[r * k + kk]).to_f32() as f64
                        * bf16::from_bits(w_bf[c * k + kk]).to_f32() as f64;
                }
                let gv = bf16::from_bits(out_gpu[r * n + c]).to_f32() as f64;
                dot_num += acc * gv;
                norm_r += acc * acc;
                norm_g += gv * gv;
                max_abs = max_abs.max((acc - gv).abs());
            }
        }
        let cos = dot_num / (norm_r.sqrt() * norm_g.sqrt());
        let rel_l2 = ((norm_r + norm_g - 2.0 * dot_num).max(0.0).sqrt()) / norm_r.sqrt();
        println!("[PASS] dense_tma_rowfp8 ({m}x{n}x{k}): cos={cos:.6}, relL2={rel_l2:.5}, maxAbs={max_abs:.4}");
        assert!(cos > 0.998, "dense_tma_rowfp8 cos too low: {cos}");
    }

    // 3. Verify router_select_topk8_from_logits vs moe_router_topk8
    {
        let t = 128usize;
        let h = 2304usize;
        let x_bf: Vec<u16> = (0..t * h).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.5).to_bits()).collect();
        let rw_bf: Vec<u16> = (0..128 * h).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.1).to_bits()).collect();
        let rb: Vec<f32> = (0..128).map(|_| lcg_f32(&mut seed) * 0.2).collect();

        let d_x = ctx.alloc_from_slice(&x_bf).unwrap();
        let d_rw = ctx.alloc_from_slice(&rw_bf).unwrap();
        let d_rb = ctx.alloc_from_slice(&rb).unwrap();
        let d_lg = ctx.alloc_zeroed::<f32>(t * 128).unwrap();
        let d_idx_ref = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
        let d_w_ref = ctx.alloc_zeroed::<f32>(t * 8).unwrap();
        let d_idx_fast = ctx.alloc_zeroed::<i32>(t * 8).unwrap();
        let d_w_fast = ctx.alloc_zeroed::<f32>(t * 8).unwrap();

        mk.router_topk8(&stream, d_x.device_ptr(), d_rw.device_ptr(), d_rb.device_ptr(), d_idx_ref.device_ptr(), d_w_ref.device_ptr(), t, h, 8.0).unwrap();
        dk.matmul_bf16_to_f32(&stream, d_x.device_ptr(), d_rw.device_ptr(), d_lg.device_ptr(), t, 128, h).unwrap();
        dtma.router_select_topk8_from_logits(&stream, d_lg.device_ptr(), d_rb.device_ptr(), d_idx_fast.device_ptr(), d_w_fast.device_ptr(), t, 8.0).unwrap();
        stream.synchronize().unwrap();

        assert_eq!(d_idx_ref.to_vec().unwrap(), d_idx_fast.to_vec().unwrap(), "router topk_idx mismatch!");
        let wr = d_w_ref.to_vec().unwrap();
        let wf = d_w_fast.to_vec().unwrap();
        let max_dw = wr.iter().zip(&wf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[PASS] router_select_topk8_from_logits: 100% topk_idx match, max_dw={max_dw:.2e}");
        assert!(max_dw < 1e-4);
    }

    // 4. Verify split-down + stacked strided accum + message_gate_apply_tiled64 + 1-pass pre-sum RMSNorm!
    {
        let t = 130usize; // non-multiple of 64!
        let h = 2304usize;
        let rank = 64usize;
        let num_tiles_n = h.div_ceil(128);
        let h_in: Vec<f32> = (0..t * h).map(|_| lcg_f32(&mut seed)).collect();
        let msg_in: Vec<f32> = (0..t * h).map(|_| lcg_f32(&mut seed)).collect();
        let down_bf: Vec<u16> = (0..rank * 2 * h).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.05).to_bits()).collect();
        let mut down_h = Vec::with_capacity(rank * h);
        let mut down_m = Vec::with_capacity(rank * h);
        for r in 0..rank {
            down_h.extend_from_slice(&down_bf[r * 2 * h..r * 2 * h + h]);
            down_m.extend_from_slice(&down_bf[r * 2 * h + h..(r + 1) * 2 * h]);
        }
        let forget_bf: Vec<u16> = (0..h * rank).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.1).to_bits()).collect();
        let gain_bf: Vec<u16> = (0..h * rank).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.1).to_bits()).collect();
        let nw_bf: Vec<u16> = (0..h).map(|_| bf16::from_f32(0.8 + lcg_f32(&mut seed) * 0.2).to_bits()).collect();

        let d_h = ctx.alloc_from_slice(&h_in).unwrap();
        let d_m = ctx.alloc_from_slice(&msg_in).unwrap();
        let d_down = ctx.alloc_from_slice(&down_bf).unwrap();
        let d_dh = ctx.alloc_from_slice(&down_h).unwrap();
        let d_dm = ctx.alloc_from_slice(&down_m).unwrap();
        let d_f = ctx.alloc_from_slice(&forget_bf).unwrap();
        let d_g = ctx.alloc_from_slice(&gain_bf).unwrap();
        let d_nw = ctx.alloc_from_slice(&nw_bf).unwrap();
        let d_norm = ctx.alloc_zeroed::<u16>(t * h).unwrap();
        let d_z_ref = ctx.alloc_zeroed::<f32>(t * rank).unwrap();
        let d_z_qkv = ctx.alloc_zeroed::<f32>(t * 3 * rank).unwrap();
        let d_row_sq = ctx.alloc_zeroed::<f32>(t * num_tiles_n).unwrap();
        let d_out_fast = ctx.alloc_zeroed::<f32>(t * h).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<f32>(t * h).unwrap();
        let d_rms_ref = ctx.alloc_zeroed::<u16>(t * h).unwrap();
        let d_rms_fast = ctx.alloc_zeroed::<u16>(t * h).unwrap();

        lk.launch_message_gate(&stream, d_h.device_ptr(), d_m.device_ptr(), d_down.device_ptr(), d_f.device_ptr(), d_g.device_ptr(), d_z_ref.device_ptr(), d_out_ref.device_ptr(), t, h, rank, 1e-6).unwrap();
        lk.launch_rmsnorm_f32_to_bf16(&stream, d_out_ref.device_ptr(), d_nw.device_ptr(), d_rms_ref.device_ptr(), t, h, 1e-6).unwrap();

        // Exercise strided col_off=64 inside ld_c=192 just like SWA core layers!
        lk.launch_rmsnorm_f32_to_bf16_unweighted(&stream, d_h.device_ptr(), d_norm.device_ptr(), t, h, 1e-6).unwrap();
        dk.matmul_bf16_to_f32_accum_strided(&stream, d_norm.device_ptr(), d_dh.device_ptr(), d_z_qkv.device_ptr(), t, rank, h, 3 * rank, rank).unwrap();
        lk.launch_rmsnorm_f32_to_bf16_unweighted(&stream, d_m.device_ptr(), d_norm.device_ptr(), t, h, 1e-6).unwrap();
        dk.matmul_bf16_to_f32_accum_strided(&stream, d_norm.device_ptr(), d_dm.device_ptr(), d_z_qkv.device_ptr(), t, rank, h, 3 * rank, rank).unwrap();
        dtma.message_gate_apply_tiled64(&stream, d_h.device_ptr(), d_m.device_ptr(), d_z_qkv.device_ptr(), 3 * rank, rank, d_f.device_ptr(), d_g.device_ptr(), d_out_fast.device_ptr(), d_row_sq.device_ptr(), t, h).unwrap();
        lk.launch_rmsnorm_f32_to_bf16_presum(&stream, d_out_fast.device_ptr(), d_row_sq.device_ptr(), d_nw.device_ptr(), d_rms_fast.device_ptr(), t, h, num_tiles_n, 1e-6).unwrap();
        stream.synchronize().unwrap();

        let o_ref = d_out_ref.to_vec().unwrap();
        let o_fast = d_out_fast.to_vec().unwrap();
        let max_err = o_ref.iter().zip(&o_fast).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cpu_ref = message_gate_cpu_ref(&h_in[..h], &msg_in[..h], &down_bf, &forget_bf, &gain_bf, 1, h, rank, 1e-6);
        let max_cpu = cpu_ref.iter().zip(&o_fast[..h]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rr = d_rms_ref.to_vec().unwrap();
        let rf = d_rms_fast.to_vec().unwrap();
        let max_rms = rr.iter().zip(&rf).map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs()).fold(0.0f32, f32::max);
        println!("[PASS] split-down + message_gate_tiled64 + presum_rmsnorm (T={t}): max_vs_gpu={max_err:.2e}, max_vs_cpu={max_cpu:.2e}, max_rms={max_rms:.2e}");
        assert!(max_err < 1.5e-2 && max_cpu < 1.5e-2 && max_rms < 2e-2);
    }

    // 5. Verify gated_attn_mul_quantize_mxfp8 vs unfused (bit-exact!)
    let ek = ElementwiseKernels::load(&ctx).expect("load ElementwiseKernels");
    let sk = SConv4Kernels::load(&ctx).expect("load SConv4Kernels");
    {
        let m = 130usize;
        let k = 3072usize;
        let a_bf: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 2.0).to_bits()).collect();
        let g_bf: Vec<u16> = (0..m * k).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 2.0).to_bits()).collect();
        let d_a = ctx.alloc_from_slice(&a_bf).unwrap();
        let d_g = ctx.alloc_from_slice(&g_bf).unwrap();
        let d_mul = ctx.alloc_zeroed::<u16>(m * k).unwrap();
        let d_q_ref = ctx.alloc_zeroed::<u8>(m * k).unwrap();
        let d_s_ref = ctx.alloc_zeroed::<u8>(m * (k / 32)).unwrap();
        let d_q_fus = ctx.alloc_zeroed::<u8>(m * k).unwrap();
        let d_s_fus = ctx.alloc_zeroed::<u8>(m * (k / 32)).unwrap();

        ek.gated_attn_mul_bf16(&stream, d_a.device_ptr(), d_g.device_ptr(), d_mul.device_ptr(), m * k).unwrap();
        dtma.quantize_bf16_to_mxfp8_fast(&stream, d_mul.device_ptr(), d_q_ref.device_ptr(), d_s_ref.device_ptr(), m, k).unwrap();
        dtma.gated_attn_mul_quantize_mxfp8(&stream, d_a.device_ptr(), d_g.device_ptr(), d_q_fus.device_ptr(), d_s_fus.device_ptr(), m, k).unwrap();
        stream.synchronize().unwrap();

        assert_eq!(d_s_ref.to_vec().unwrap(), d_s_fus.to_vec().unwrap(), "gated_mul_quant scales mismatch!");
        assert_eq!(d_q_ref.to_vec().unwrap(), d_q_fus.to_vec().unwrap(), "gated_mul_quant q mismatch!");
        println!("[PASS] gated_attn_mul_quantize_mxfp8: 100% bit-exact vs unfused");
    }

    // 6. Verify block_attn_res_rmsnorm_bf16 vs unfused block_attn_res + rmsnorm_f32_to_bf16!
    {
        let t = 130usize;
        let h = 2304usize;
        let nb = 3usize;
        let bs: Vec<f32> = (0..nb * t * h).map(|_| lcg_f32(&mut seed)).collect();
        let ps: Vec<f32> = (0..t * h).map(|_| lcg_f32(&mut seed)).collect();
        let q: Vec<f32> = (0..h).map(|_| lcg_f32(&mut seed)).collect();
        let nw: Vec<u16> = (0..h).map(|_| bf16::from_f32(0.5 + lcg_f32(&mut seed) * 0.2).to_bits()).collect();
        let d_bs = ctx.alloc_from_slice(&bs).unwrap();
        let d_ps = ctx.alloc_from_slice(&ps).unwrap();
        let d_q = ctx.alloc_from_slice(&q).unwrap();
        let d_nw = ctx.alloc_from_slice(&nw).unwrap();
        let d_mid = ctx.alloc_zeroed::<f32>(t * h).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<u16>(t * h).unwrap();
        let d_out_fus = ctx.alloc_zeroed::<u16>(t * h).unwrap();

        lk.launch_block_attn_res(&stream, d_bs.device_ptr(), d_ps.device_ptr(), d_q.device_ptr(), d_mid.device_ptr(), t, h, nb, 1, 1e-6).unwrap();
        lk.launch_rmsnorm_f32_to_bf16(&stream, d_mid.device_ptr(), d_nw.device_ptr(), d_out_ref.device_ptr(), t, h, 1e-6).unwrap();
        lk.launch_block_attn_res_rmsnorm_bf16(&stream, d_bs.device_ptr(), d_ps.device_ptr(), d_q.device_ptr(), d_nw.device_ptr(), d_out_fus.device_ptr(), t, h, nb, 1e-6).unwrap();
        stream.synchronize().unwrap();

        let r = d_out_ref.to_vec().unwrap();
        let f = d_out_fus.to_vec().unwrap();
        let max_err = r.iter().zip(&f).map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs()).fold(0.0f32, f32::max);
        println!("[PASS] block_attn_res_rmsnorm_bf16: max_err={max_err:.2e}");
        assert!(max_err < 5e-3, "block_attn_res_rmsnorm mismatch: {max_err}");
    }

    // 7. Verify sconv4_static_resid_f32_vec8 vs unfused sconv4_static + add_f32_bf16 / bf16_to_f32 (bit-exact!)
    {
        let t = 130usize;
        let h = 2304usize;
        let x: Vec<u16> = (0..t * h).map(|_| bf16::from_f32(lcg_f32(&mut seed)).to_bits()).collect();
        let hist: Vec<u16> = (0..3 * h).map(|_| bf16::from_f32(lcg_f32(&mut seed)).to_bits()).collect();
        let w: Vec<u16> = (0..h * 4).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 0.3).to_bits()).collect();
        let res: Vec<f32> = (0..t * h).map(|_| lcg_f32(&mut seed)).collect();
        let anc = build_linear_ancestors(t, 3);
        let d_x = ctx.alloc_from_slice(&x).unwrap();
        let d_hist = ctx.alloc_from_slice(&hist).unwrap();
        let d_w = ctx.alloc_from_slice(&w).unwrap();
        let d_res = ctx.alloc_from_slice(&res).unwrap();
        let d_anc = ctx.alloc_from_slice(&anc).unwrap();
        let d_sc = ctx.alloc_zeroed::<u16>(t * h).unwrap();
        let d_out_ref = ctx.alloc_zeroed::<f32>(t * h).unwrap();
        let d_out_fus = ctx.alloc_zeroed::<f32>(t * h).unwrap();

        sk.launch_static(&stream, d_x.device_ptr(), d_hist.device_ptr(), d_w.device_ptr(), d_anc.device_ptr(), d_sc.device_ptr(), t, h).unwrap();
        ek.add_f32_bf16(&stream, d_res.device_ptr(), d_sc.device_ptr(), d_out_ref.device_ptr(), t * h).unwrap();
        sk.launch_static_resid_f32(&stream, d_x.device_ptr(), d_hist.device_ptr(), d_w.device_ptr(), d_anc.device_ptr(), d_res.device_ptr(), d_out_fus.device_ptr(), t, h).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(d_out_ref.to_vec().unwrap(), d_out_fus.to_vec().unwrap(), "sconv4_static_resid_f32 (add) mismatch!");

        ek.bf16_to_f32(&stream, d_sc.device_ptr(), d_out_ref.device_ptr(), t * h).unwrap();
        sk.launch_static_resid_f32(&stream, d_x.device_ptr(), d_hist.device_ptr(), d_w.device_ptr(), d_anc.device_ptr(), 0, d_out_fus.device_ptr(), t, h).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(d_out_ref.to_vec().unwrap(), d_out_fus.to_vec().unwrap(), "sconv4_static_resid_f32 (boundary) mismatch!");
        println!("[PASS] sconv4_static_resid_f32_vec8: 100% bit-exact (add + boundary)");
    }

    // 8. Verify fast scaled_l2_clip_logscale (Q D=128 & R D=16) vs CPU FP32 reference!
    {
        let t = 64usize;
        let pos: Vec<i32> = (8160..8160 + t as i32).collect();
        let d_pos = ctx.alloc_from_slice(&pos).unwrap();
        let cpu_scaled_clip = |x: &[u16], s: &[u16], nh: usize, hd: usize, th: f32| -> Vec<f32> {
            let mut out = vec![0.0f32; x.len()];
            for tok in 0..t {
                let tau = 1.0f32 + 0.1f32 * ((pos[tok] as f32 + 1.0f32) / 8192.0f32).max(1.0f32).ln();
                for h in 0..nh {
                    let base = (tok * nh + h) * hd;
                    let mut sq = 0.0f32;
                    let mut v = vec![0.0f32; hd];
                    for d in 0..hd {
                        v[d] = bf16::from_bits(x[base + d]).to_f32() * bf16::from_bits(s[h * hd + d]).to_f32();
                        sq += v[d] * v[d];
                    }
                    let cf = (th / (sq.sqrt() + 1e-6f32)).min(1.0f32);
                    for d in 0..hd {
                        let y = bf16::from_f32(v[d] * cf).to_f32() * tau;
                        out[base + d] = bf16::from_f32(y).to_f32();
                    }
                }
            }
            out
        };
        // Q (D=128)
        let q: Vec<u16> = (0..t * 24 * 128).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 5.0).to_bits()).collect();
        let qs: Vec<u16> = (0..24 * 128).map(|_| bf16::from_f32(0.8 + lcg_f32(&mut seed) * 0.3).to_bits()).collect();
        let q_ref = cpu_scaled_clip(&q, &qs, 24, 128, 22.6274);
        let d_q_fast = ctx.alloc_from_slice(&q).unwrap();
        let d_qs = ctx.alloc_from_slice(&qs).unwrap();
        ek.scaled_l2_clip_logscale(&stream, d_q_fast.device_ptr(), d_qs.device_ptr(), d_pos.device_ptr(), t, 24, 128, 22.6274, true, 0.1, 8192.0).unwrap();
        stream.synchronize().unwrap();
        let qf = d_q_fast.to_vec().unwrap();
        let max_q = qf.iter().zip(&q_ref).map(|(&a, &b)| (bf16::from_bits(a).to_f32() - b).abs()).fold(0.0f32, f32::max);
        println!("[PASS] scaled_l2_clip Q (D=128): max_err={max_q:.3e}");

        // R (D=16)
        let r: Vec<u16> = (0..t * 24 * 16).map(|_| bf16::from_f32(lcg_f32(&mut seed) * 5.0).to_bits()).collect();
        let rs: Vec<u16> = (0..24 * 16).map(|_| bf16::from_f32(0.8 + lcg_f32(&mut seed) * 0.3).to_bits()).collect();
        let r_ref = cpu_scaled_clip(&r, &rs, 24, 16, 8.0);
        let d_r_fast = ctx.alloc_from_slice(&r).unwrap();
        let d_rs = ctx.alloc_from_slice(&rs).unwrap();
        ek.scaled_l2_clip_logscale(&stream, d_r_fast.device_ptr(), d_rs.device_ptr(), d_pos.device_ptr(), t, 24, 16, 8.0, true, 0.1, 8192.0).unwrap();
        stream.synchronize().unwrap();
        let rf = d_r_fast.to_vec().unwrap();
        let max_r = rf.iter().zip(&r_ref).map(|(&a, &b)| (bf16::from_bits(a).to_f32() - b).abs()).fold(0.0f32, f32::max);
        println!("[PASS] scaled_l2_clip R (D=16):  max_err={max_r:.3e}");
        assert!(max_q < 1e-2 && max_r < 1e-2);
    }
}
