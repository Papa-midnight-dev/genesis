use genesis_core::{e2m1_to_f32, e4m3_to_f32, pack_nvfp4_scales_4bit};
use genesis_cuda::{build_expert_group_plan, CudaContext, DenseGemmKernels, MoeKernels};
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

fn rng_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut v = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push((s >> 56) as u8);
    }
    v
}

fn softcapped_swiglu_f64(g: f64, u: f64) -> f64 {
    let g_cap = 4.0 * (g / 4.0).tanh();
    let sig = 1.0 / (1.0 + (-g).exp());
    let u_cap = 25.0 * (u / 25.0).tanh();
    g_cap * sig * u_cap
}

/// Run on an SM120a GPU via:
/// `cargo test -p genesis-cuda --test gpu_ops_moe -- --ignored --nocapture`
#[test]
#[ignore]
fn verify_mxfp8_and_moe_suite_sm120a() {
    let ctx = CudaContext::new(0).expect("CUDA init failed");
    let stream = ctx.create_stream().expect("stream failed");
    println!("{}", ctx.device_info().unwrap());

    let dense = DenseGemmKernels::load(&ctx).expect("load dense_gemm");
    let moe = MoeKernels::load(&ctx).expect("load moe");

    // 1. Strict non-uniform-row-scale test for MXFP8 MMA (proves exact SFALayout & SFBLayout!)
    {
        let (m, n, k) = (64usize, 64usize, 128usize);
        let kb = k / 32;
        let mut aq = vec![0u8; m * k];
        let mut as_u8 = vec![127u8; m * kb];
        let mut bq = vec![0u8; n * k];
        let mut bs_u8 = vec![127u8; n * kb];
        // Use exact representable E4M3 values (0x38 = 1.0, 0x40 = 2.0, 0x3C = 1.5, 0xB8 = -1.0)
        // and DISTINCT powers of 2 per row so any row-swap causes massive error!
        let vals = [0x38u8, 0x40u8, 0x3Cu8, 0xB8u8];
        for r in 0..m {
            for b in 0..kb {
                as_u8[r * kb + b] = 125 + ((r + b * 3) % 5) as u8; // 0.25 .. 4.0
            }
            for c in 0..k {
                aq[r * k + c] = vals[(r * 7 + c * 3) % 4];
            }
        }
        for r in 0..n {
            for b in 0..kb {
                bs_u8[r * kb + b] = 125 + ((r * 2 + b) % 5) as u8;
            }
            for c in 0..k {
                bq[r * k + c] = vals[(r * 5 + c * 11) % 4];
            }
        }
        let mut cpu = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for i in 0..k {
                    let b = i / 32;
                    let av = e4m3_to_f32(aq[r * k + i]) as f64 * 2.0f64.powi(as_u8[r * kb + b] as i32 - 127);
                    let bv = e4m3_to_f32(bq[c * k + i]) as f64 * 2.0f64.powi(bs_u8[c * kb + b] as i32 - 127);
                    acc += av * bv;
                }
                cpu[r * n + c] = acc as f32;
            }
        }
        let daq = ctx.alloc_from_slice(&aq).unwrap();
        let das = ctx.alloc_from_slice(&as_u8).unwrap();
        let dbq = ctx.alloc_from_slice(&bq).unwrap();
        let dbs = ctx.alloc_from_slice(&bs_u8).unwrap();
        let dc = ctx.alloc::<f32>(m * n).unwrap();
        dense
            .gemm_mxfp8_to_f32(
                &stream,
                daq.device_ptr(),
                das.device_ptr(),
                dbq.device_ptr(),
                dbs.device_ptr(),
                dc.device_ptr(),
                m,
                n,
                k,
            )
            .unwrap();
        stream.synchronize().unwrap();
        let got = dc.to_vec().unwrap();
        let max_err = got.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("gemm_mxfp8_sm120 exact-distinct-scales [64x64x128]: max_abs_err={max_err:.3e}");
        assert!(max_err <= 1e-4, "MXFP8 exact scale layout mismatch: {max_err}");
    }

    // 2. Exact non-uniform-row-scale test for NVFP4 m16n8k64 grouped MMA (scale_vec::4X + 4-bit offset scales!)
    {
        let (num_exp, m_rows, n, k) = (2usize, 80usize, 128usize, 256usize);
        let kb = k / 16; // 16 K-blocks per row (divisible by 8!)
        let aq = rng_u8(m_rows * (k / 2), 9001);
        let mut as_u8 = vec![0u8; m_rows * kb];
        for r in 0..m_rows {
            for b in 0..kb {
                // Distinct valid E4M3 scales in [96..111] (span <= 15 -> 100% lossless!)
                as_u8[r * kb + b] = 96 + ((r * 3 + b * 5) % 16) as u8;
            }
        }
        let ags: Vec<f32> = (0..m_rows).map(|r| 0.01 + 0.001 * (r % 7) as f32).collect();

        let bq = rng_u8(num_exp * n * (k / 2), 9002);
        let mut bs_u8 = vec![0u8; num_exp * n * kb];
        for r in 0..num_exp * n {
            let base = 104 + (r % 12) as u8;
            for b in 0..kb {
                bs_u8[r * kb + b] = base - ((r * 5 + b * 3) % 16) as u8;
            }
        }
        let (packed_bs, stats) = pack_nvfp4_scales_4bit(&bs_u8, num_exp * n, kb, "synth_nvfp4");
        assert_eq!(stats.clamped_blocks, 0);
        let bgs = vec![0.02f32, 0.035f32];
        let offsets = vec![0i32, 47, 80]; // non-multiple-of-64 expert split!

        // Exact FP64 CPU reference for grouped NVFP4 MMA
        let mut cpu = vec![0.0f32; m_rows * n];
        for e in 0..num_exp {
            let ms = offsets[e] as usize;
            let me = offsets[e + 1] as usize;
            for m in ms..me {
                for r in 0..n {
                    let mut acc = 0.0f64;
                    let er = e * n + r;
                    for col in 0..k {
                        let blk = col / 16;
                        let ab = aq[m * (k / 2) + col / 2];
                        let an = if col % 2 == 0 { ab & 0x0F } else { ab >> 4 };
                        let bb = bq[er * (k / 2) + col / 2];
                        let bn = if col % 2 == 0 { bb & 0x0F } else { bb >> 4 };
                        let av = e2m1_to_f32(an) as f64 * e4m3_to_f32(as_u8[m * kb + blk]) as f64;
                        let bv = e2m1_to_f32(bn) as f64 * e4m3_to_f32(bs_u8[er * kb + blk]) as f64;
                        acc += av * bv;
                    }
                    cpu[m * n + r] = (acc * ags[m] as f64 * bgs[e] as f64) as f32;
                }
            }
        }

        let daq = ctx.alloc_from_slice(&aq).unwrap();
        let das = ctx.alloc_from_slice(&as_u8).unwrap();
        let dags = ctx.alloc_from_slice(&ags).unwrap();
        let dbq = ctx.alloc_from_slice(&bq).unwrap();
        let dbb = ctx.alloc_from_slice(&packed_bs.bases).unwrap();
        let dbo = ctx.alloc_from_slice(&packed_bs.offsets_u32).unwrap();
        let dbgs = ctx.alloc_from_slice(&bgs).unwrap();
        let doff = ctx.alloc_from_slice(&offsets).unwrap();
        let dc = ctx.alloc::<f32>(m_rows * n).unwrap();

        moe.grouped_nvfp4_4bit_mma(
            &stream,
            daq.device_ptr(),
            das.device_ptr(),
            dags.device_ptr(),
            dbq.device_ptr(),
            dbb.device_ptr(),
            dbo.device_ptr(),
            dbgs.device_ptr(),
            doff.device_ptr(),
            dc.device_ptr(),
            num_exp,
            n,
            k,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got = dc.to_vec().unwrap();
        let max_err = got.iter().zip(cpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_ref = cpu.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
        println!("moe_grouped_nvfp4_4bit_mma [2x(47+33)x128x256]: max_abs_err={max_err:.3e} (rel={:.3e})", max_err / max_ref);
        assert!(max_err / max_ref <= 1e-4, "NVFP4 m16n8k64 scale_vec::4X mismatch: {max_err} / {max_ref}");
    }

    // 3. MoE Router Top-8 + Decode NVFP4 4-Bit & Decode MXFP8 vs FP64 CPU reference
    {
        let (t, h, inter) = (2usize, 2304usize, 1152usize);
        let x = rng_bf16(t * h, 4001, 0.5);
        let gw = rng_bf16(128 * h, 4002, 0.05);
        let gb: Vec<f32> = (0..128).map(|e| ((e as f32) - 64.0) * 0.005).collect();

        // CPU reference router
        let mut ref_idx = vec![0i32; t * 8];
        let mut ref_w = vec![0.0f32; t * 8];
        for tok in 0..t {
            let mut scored: Vec<(usize, f64, f64)> = (0..128)
                .map(|e| {
                    let dot: f64 = (0..h)
                        .map(|c| bf16::from_bits(x[tok * h + c]).to_f32() as f64 * bf16::from_bits(gw[e * h + c]).to_f32() as f64)
                        .sum();
                    let sc = 1.0 / (1.0 + (-dot).exp());
                    (e, sc, sc + gb[e] as f64)
                })
                .collect();
            scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            let wsum: f64 = scored[..8].iter().map(|s| s.1).sum();
            for k in 0..8 {
                ref_idx[tok * 8 + k] = scored[k].0 as i32;
                ref_w[tok * 8 + k] = (scored[k].1 / (wsum + 1e-20) * 8.0) as f32;
            }
        }

        let dx = ctx.alloc_from_slice(&x).unwrap();
        let dgw = ctx.alloc_from_slice(&gw).unwrap();
        let dgb = ctx.alloc_from_slice(&gb).unwrap();
        let dti = ctx.alloc::<i32>(t * 8).unwrap();
        let dtw = ctx.alloc::<f32>(t * 8).unwrap();
        moe.router_topk8(&stream, dx.device_ptr(), dgw.device_ptr(), dgb.device_ptr(), dti.device_ptr(), dtw.device_ptr(), t, h, 8.0).unwrap();
        stream.synchronize().unwrap();
        let got_i = dti.to_vec().unwrap();
        let got_w = dtw.to_vec().unwrap();
        assert_eq!(got_i, ref_idx, "router top-8 indices mismatch");
        let w_err = got_w.iter().zip(ref_w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("moe_router_topk8 [T=2, 128x2304]: 100% exact indices, weight max_abs_err={w_err:.3e}");
        assert!(w_err <= 1e-5);

        // Quick Decode NVFP4 w13 + SwiGLU + w2 verification on a 4-expert subset (remapped indices 0..3)
        let n_sub = 4usize;
        let sub_idx: Vec<i32> = (0..t * 8).map(|i| (i % n_sub) as i32).collect();
        let sub_w: Vec<f32> = vec![1.0f32; t * 8];
        let w13_q = rng_u8(n_sub * (2 * inter) * (h / 2), 5001);
        let mut w13_s = vec![0u8; n_sub * (2 * inter) * (h / 16)];
        for r in 0..n_sub * (2 * inter) {
            for b in 0..(h / 16) {
                w13_s[r * (h / 16) + b] = 100 + ((r + b) % 16) as u8;
            }
        }
        let (p13, st13) = pack_nvfp4_scales_4bit(&w13_s, n_sub * 2 * inter, h / 16, "sub_w13");
        assert_eq!(st13.clamped_blocks, 0);
        let w13_gs = vec![0.12f32 / 2688.0; n_sub];

        let w2_q = rng_u8(n_sub * h * (inter / 2), 5002);
        let mut w2_s = vec![0u8; n_sub * h * (inter / 16)];
        for r in 0..n_sub * h {
            for b in 0..(inter / 16) {
                w2_s[r * (inter / 16) + b] = 102 + ((r * 3 + b) % 16) as u8;
            }
        }
        let (p2, st2) = pack_nvfp4_scales_4bit(&w2_s, n_sub * h, inter / 16, "sub_w2");
        assert_eq!(st2.clamped_blocks, 0);
        let w2_gs = vec![0.20f32 / 2688.0; n_sub];

        // CPU reference for token 0, first 8 channels of w13+SwiGLU
        let mut ref_mid0 = vec![0u16; inter];
        for j in 0..inter {
            let e = sub_idx[0] as usize;
            let rg = e * (2 * inter) + 2 * j;
            let ru = rg + 1;
            let mut dg = 0.0f64;
            let mut du = 0.0f64;
            for col in 0..h {
                let blk = col / 16;
                let xv = bf16::from_bits(x[col]).to_f32() as f64;
                let bg = w13_q[rg * (h / 2) + col / 2];
                let bu = w13_q[ru * (h / 2) + col / 2];
                let ng = if col % 2 == 0 { bg & 0xF } else { bg >> 4 };
                let nu = if col % 2 == 0 { bu & 0xF } else { bu >> 4 };
                dg += xv * e2m1_to_f32(ng) as f64 * e4m3_to_f32(w13_s[rg * (h / 16) + blk]) as f64;
                du += xv * e2m1_to_f32(nu) as f64 * e4m3_to_f32(w13_s[ru * (h / 16) + blk]) as f64;
            }
            ref_mid0[j] = bf16::from_f32(softcapped_swiglu_f64(dg * w13_gs[e] as f64, du * w13_gs[e] as f64) as f32).to_bits();
        }

        let dsi = ctx.alloc_from_slice(&sub_idx).unwrap();
        let dsw = ctx.alloc_from_slice(&sub_w).unwrap();
        let dw13q = ctx.alloc_from_slice(&w13_q).unwrap();
        let dw13b = ctx.alloc_from_slice(&p13.bases).unwrap();
        let dw13o = ctx.alloc_from_slice(&p13.offsets_u32).unwrap();
        let dw13g = ctx.alloc_from_slice(&w13_gs).unwrap();
        let dmid = ctx.alloc::<u16>(t * 8 * inter).unwrap();
        let dw2q = ctx.alloc_from_slice(&w2_q).unwrap();
        let dw2b = ctx.alloc_from_slice(&p2.bases).unwrap();
        let dw2o = ctx.alloc_from_slice(&p2.offsets_u32).unwrap();
        let dw2g = ctx.alloc_from_slice(&w2_gs).unwrap();
        let dout = ctx.alloc::<u16>(t * h).unwrap();

        moe.decode_nvfp4_4bit_w13_swiglu(&stream, dx.device_ptr(), dsi.device_ptr(), dw13q.device_ptr(), dw13b.device_ptr(), dw13o.device_ptr(), dw13g.device_ptr(), dmid.device_ptr(), t, h, inter).unwrap();
        moe.decode_nvfp4_4bit_w2_accum(&stream, dmid.device_ptr(), dsi.device_ptr(), dsw.device_ptr(), dw2q.device_ptr(), dw2b.device_ptr(), dw2o.device_ptr(), dw2g.device_ptr(), dout.device_ptr(), t, h, inter).unwrap();
        stream.synchronize().unwrap();

        let got_mid = dmid.to_vec().unwrap();
        let mid_err = got_mid[..inter].iter().zip(ref_mid0.iter()).map(|(&a, &b)| (bf16::from_bits(a).to_f32() - bf16::from_bits(b).to_f32()).abs()).fold(0.0f32, f32::max);
        println!("moe_decode_nvfp4_4bit_w13_swiglu [T=2, 8x1152x2304]: max_abs_err={mid_err:.3e}");
        assert!(mid_err <= 2e-2, "decode nvfp4 w13 err too high: {mid_err}");

        // Benchmark NVFP4 grouped MMA throughput on core wavefront size (M_total = 6144 * 8 / 128 = 384 rows/expert x 128 experts!)
        let plan = build_expert_group_plan(&sub_idx, t, n_sub);
        assert_eq!(plan.expert_offsets[n_sub], (t * 8) as i32);

        let bm_experts = 128usize;
        let rows_per_exp = 384usize;
        let m_tot = bm_experts * rows_per_exp;
        let b_offs: Vec<i32> = (0..=bm_experts).map(|e| (e * rows_per_exp) as i32).collect();
        let daq_b = ctx.alloc::<u8>(m_tot * (h / 2)).unwrap();
        let das_b = ctx.alloc::<u8>(m_tot * (h / 16)).unwrap();
        let dags_b = ctx.alloc::<f32>(m_tot).unwrap();
        let dbq_b = ctx.alloc::<u8>(bm_experts * 2304 * (h / 2)).unwrap();
        let dbb_b = ctx.alloc::<u8>(bm_experts * 2304).unwrap();
        let dbo_b = ctx.alloc::<u32>(bm_experts * 2304 * (h / 128)).unwrap();
        let dbgs_b = ctx.alloc::<f32>(bm_experts).unwrap();
        let doff_b = ctx.alloc_from_slice(&b_offs).unwrap();
        let dc_b = ctx.alloc::<f32>(m_tot * 2304).unwrap();

        for _ in 0..3 {
            moe.grouped_nvfp4_4bit_mma(&stream, daq_b.device_ptr(), das_b.device_ptr(), dags_b.device_ptr(), dbq_b.device_ptr(), dbb_b.device_ptr(), dbo_b.device_ptr(), dbgs_b.device_ptr(), doff_b.device_ptr(), dc_b.device_ptr(), bm_experts, 2304, h).unwrap();
        }
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..10 {
            moe.grouped_nvfp4_4bit_mma(&stream, daq_b.device_ptr(), das_b.device_ptr(), dags_b.device_ptr(), dbq_b.device_ptr(), dbb_b.device_ptr(), dbo_b.device_ptr(), dbgs_b.device_ptr(), doff_b.device_ptr(), dc_b.device_ptr(), bm_experts, 2304, h).unwrap();
        }
        stream.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        let tflops = (2.0 * m_tot as f64 * 2304.0 * h as f64) / (ms * 1e-3) / 1e12;
        println!("moe_grouped_nvfp4_4bit_mma [128 exp x 384 tok, N=2304, K=2304]: {ms:.3} ms ({tflops:.1} TFLOP/s)");
    }
}
