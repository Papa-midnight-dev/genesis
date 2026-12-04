use genesis_cuda::{hybrid_attn_cpu_ref, AttentionKernels, CudaContext};
use half::bf16;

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

/// Run on an SM120a GPU via:
/// `cargo test -p genesis-cuda --test gpu_ops_attn -- --ignored --nocapture`
#[test]
#[ignore]
fn verify_hybrid_attention_global_paged_and_swa_ring_sm120a() {
    let ctx = CudaContext::new(0).expect("CUDA init failed");
    let stream = ctx.create_stream().expect("stream failed");
    let attn = AttentionKernels::load(&ctx).expect("load attention");

    let nqh = 24usize;
    let nkvh = 8usize;
    let rel_extent = 1024usize;
    let total_kv = 1100usize; // crosses both 64-token page boundaries AND 1024 SWA boundary!
    let q_len = 16usize;
    let q_start = total_kv - q_len;
    let q_pos_ids: Vec<i32> = (q_start..total_kv).map(|p| p as i32).collect();

    let q = rng_bf16(q_len * nqh * 128, 7001, 1.0);
    let k = rng_bf16(total_kv * nkvh * 128, 7002, 1.0);
    let v = rng_bf16(total_kv * nkvh * 128, 7003, 1.0);
    let r = rng_bf16(q_len * nqh * 16, 7004, 0.5);
    let rel_proj_t = rng_bf16(rel_extent * 16, 7005, 0.3);
    let sinks = rng_f32(q_len * nqh, 7006, 2.0);

    let dq = ctx.alloc_from_slice(&q).unwrap();
    let dk = ctx.alloc_from_slice(&k).unwrap();
    let dv = ctx.alloc_from_slice(&v).unwrap();
    let dr = ctx.alloc_from_slice(&r).unwrap();
    let drp = ctx.alloc_from_slice(&rel_proj_t).unwrap();
    let dsk = ctx.alloc_from_slice(&sinks).unwrap();
    let dqpos = ctx.alloc_from_slice(&q_pos_ids).unwrap();

    // 1. Global 64-token Paged FP8 Attention (scrambled page table!)
    {
        let num_pages = total_kv.div_ceil(64); // 18 pages
        // Scrambled physical page mapping to prove page_table indirection works!
        let page_table: Vec<i32> = (0..num_pages).map(|i| ((i * 7 + 3) % num_pages) as i32).collect();
        let dpt = ctx.alloc_from_slice(&page_table).unwrap();
        let dkp = ctx.alloc::<u8>(num_pages * nkvh * 64 * 128).unwrap();
        let dks = ctx.alloc::<f32>(num_pages * nkvh * 64).unwrap();
        let dvp = ctx.alloc::<u8>(num_pages * nkvh * 64 * 128).unwrap();
        let dvs = ctx.alloc::<f32>(num_pages * nkvh * 64).unwrap();
        let dout = ctx.alloc::<u16>(q_len * nqh * 128).unwrap();

        attn.append_global_fp8_paged(
            &stream,
            dk.device_ptr(),
            dv.device_ptr(),
            dkp.device_ptr(),
            dks.device_ptr(),
            dvp.device_ptr(),
            dvs.device_ptr(),
            dpt.device_ptr(),
            0,
            total_kv,
            nkvh,
        )
        .unwrap();
        attn.attn_global_fp8_paged(
            &stream,
            dq.device_ptr(),
            dr.device_ptr(),
            drp.device_ptr(),
            dsk.device_ptr(),
            dkp.device_ptr(),
            dks.device_ptr(),
            dvp.device_ptr(),
            dvs.device_ptr(),
            dpt.device_ptr(),
            dqpos.device_ptr(),
            dout.device_ptr(),
            q_len,
            nqh,
            nkvh,
            rel_extent,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got = dout.to_vec().unwrap();
        let cpu = hybrid_attn_cpu_ref(&q, &k, &v, &r, &rel_proj_t, &sinks, &q_pos_ids, nqh, nkvh, 0, rel_extent);

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&g, &c) in got.iter().zip(cpu.iter()) {
            let gf = bf16::from_bits(g).to_f32() as f64;
            let cf = bf16::from_bits(c).to_f32() as f64;
            sq_err += (gf - cf).powi(2);
            sq_ref += cf.powi(2);
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        println!("hybrid_attn_global_fp8_paged [kv=1100, q=16, 18 scrambled pages]: rel_L2_vs_bf16={rel_l2:.5}");
        assert!(rel_l2 < 0.04, "global fp8 paged attn rel_L2 too high: {rel_l2}");
    }

    // 2. SWA-1024 Ring FP8 Attention (ring_cap=2048, wrapping past 1024!)
    {
        let ring_cap = 2048usize;
        let dkr = ctx.alloc::<u8>(nkvh * ring_cap * 128).unwrap();
        let dks = ctx.alloc::<f32>(nkvh * ring_cap).unwrap();
        let dvr = ctx.alloc::<u8>(nkvh * ring_cap * 128).unwrap();
        let dvs = ctx.alloc::<f32>(nkvh * ring_cap).unwrap();
        let dout = ctx.alloc::<u16>(q_len * nqh * 128).unwrap();

        attn.append_swa_ring_fp8(
            &stream,
            dk.device_ptr(),
            dv.device_ptr(),
            dkr.device_ptr(),
            dks.device_ptr(),
            dvr.device_ptr(),
            dvs.device_ptr(),
            0,
            total_kv,
            nkvh,
            ring_cap,
        )
        .unwrap();
        attn.attn_swa_fp8_ring(
            &stream,
            dq.device_ptr(),
            dr.device_ptr(),
            drp.device_ptr(),
            dsk.device_ptr(),
            dkr.device_ptr(),
            dks.device_ptr(),
            dvr.device_ptr(),
            dvs.device_ptr(),
            dqpos.device_ptr(),
            dout.device_ptr(),
            q_len,
            nqh,
            nkvh,
            1024,
            ring_cap,
            rel_extent,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let got = dout.to_vec().unwrap();
        let cpu = hybrid_attn_cpu_ref(&q, &k, &v, &r, &rel_proj_t, &sinks, &q_pos_ids, nqh, nkvh, 1024, rel_extent);

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&g, &c) in got.iter().zip(cpu.iter()) {
            let gf = bf16::from_bits(g).to_f32() as f64;
            let cf = bf16::from_bits(c).to_f32() as f64;
            sq_err += (gf - cf).powi(2);
            sq_ref += cf.powi(2);
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        println!("hybrid_attn_swa_fp8_ring [kv=1100, window=1024, ring_cap=2048]: rel_L2_vs_bf16={rel_l2:.5}");
        assert!(rel_l2 < 0.04, "swa fp8 ring attn rel_L2 too high: {rel_l2}");
    }
}
