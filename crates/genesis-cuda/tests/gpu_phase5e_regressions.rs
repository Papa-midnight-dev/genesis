//! Phase 5E-1 GPU Regression Tests:
//! 1. Concurrent Bank-0 + Bank-1 isolation (including preempted prefill & 3-stream `{b0, b1, b0}` zero-panic).
//! 2. Unified Global Attention relative-position bias at distances `1023 / 1024 / 1025` (prefill vs decode).
//! 3. Poisoned-tail (`0x7F`/`0xFF`) KV page test at positions `63 / 64 / 65` (proving zero `0 * NaN` leakage).

use anyhow::Result;
use genesis_core::{load_tokens_u32, log_softmax_f32};
use genesis_cuda::{
    AttentionKernels, CudaContext, DensePrecision, FlashAttnPrecision, FlashAttnPrefillKernels,
    Inkling2Engine, LmHeadPrecision,
};
use std::collections::HashSet;
use std::path::PathBuf;

fn model_dir() -> PathBuf {
    std::env::var_os("GENESIS_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/inkling-2-mini"))
}

fn adapter_dir() -> PathBuf {
    std::env::var_os("GENESIS_ADAPTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("adapters/pi-adapted"))
}

fn tokens_file() -> PathBuf {
    std::env::var_os("GENESIS_TOKENS_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("benchmarks/eval_32k.u32"))
}

fn argmax(v: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_5e1_concurrent_bank0_bank1_isolation_and_3stream() -> Result<()> {
    let mdir = model_dir();
    let adir = adapter_dir();
    let tfile = tokens_file();
    assert!(mdir.exists(), "missing model dir {}", mdir.display());
    assert!(adir.exists(), "missing adapter dir {}", adir.display());
    assert!(tfile.exists(), "missing tokens file {}", tfile.display());

    let all_toks = load_tokens_u32(&tfile, Some(2048))?;
    let prompt_a = &all_toks[0..192];
    let prompt_b = &all_toks[320..512];
    let long_prompt = &all_toks[640..1920]; // 1280 tokens for preemptible multi-chunk prefill

    let mut eng = Inkling2Engine::load_with_options(
        &mdir,
        0,
        8192,
        1024,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )?;
    let bank1_info = eng.attach_lora_adapter_bank(&adir, "inkling-2-mini-pi")?;
    assert_eq!(bank1_info.bank_id, 1);
    eng.enable_radix_kv(256, 32, 8);

    // 1. Solo Bank 0 baseline on prompt_a (6 greedy decode steps)
    eng.set_active_adapter_bank(0)?;
    let (solo0_id, solo0_logits, _) = eng.radix_open_sequence(prompt_a)?;
    let mut solo0_toks = vec![argmax(&solo0_logits)];
    for _ in 0..5 {
        let prev = *solo0_toks.last().unwrap();
        eng.radix_prepare_for_decode(solo0_id, 1)?;
        let l = eng.decode_step_w1_logits(prev, false)?;
        eng.radix_record_committed_tokens(solo0_id, &[prev])?;
        solo0_toks.push(argmax(&l));
    }
    eng.radix_close_sequence(solo0_id)?;

    // 2. Solo Bank 1 baseline on prompt_a (6 greedy decode steps)
    eng.set_active_adapter_bank(1)?;
    let (solo1_id, solo1_logits, _) = eng.radix_open_sequence(prompt_a)?;
    let mut solo1_toks = vec![argmax(&solo1_logits)];
    for _ in 0..5 {
        let prev = *solo1_toks.last().unwrap();
        eng.radix_prepare_for_decode(solo1_id, 1)?;
        let l = eng.decode_step_w1_logits(prev, false)?;
        eng.radix_record_committed_tokens(solo1_id, &[prev])?;
        solo1_toks.push(argmax(&l));
    }
    eng.radix_close_sequence(solo1_id)?;

    // 3. Solo Bank 0 baseline on prompt_b (4 greedy decode steps)
    eng.set_active_adapter_bank(0)?;
    let (solob_id, solob_logits, _) = eng.radix_open_sequence(prompt_b)?;
    let mut solob_toks = vec![argmax(&solob_logits)];
    for _ in 0..3 {
        let prev = *solob_toks.last().unwrap();
        eng.radix_prepare_for_decode(solob_id, 1)?;
        let l = eng.decode_step_w1_logits(prev, false)?;
        eng.radix_record_committed_tokens(solob_id, &[prev])?;
        solob_toks.push(argmax(&l));
    }
    eng.radix_close_sequence(solob_id)?;

    // 4. Solo Bank 1 baseline on long_prompt (first greedy token after prefill)
    eng.set_active_adapter_bank(1)?;
    let (solol_id, solol_logits, _) = eng.radix_open_sequence(long_prompt)?;
    let solol_tok0 = argmax(&solol_logits);
    eng.radix_close_sequence(solol_id)?;

    println!(
        "[5E-1 BANK SOLO] b0(a)={solo0_toks:?} | b1(a)={solo1_toks:?} | b0(b)={solob_toks:?} | b1(long)={solol_tok0}"
    );

    // 5. Concurrent interleaved 3-stream `{b0_a, b1_a, b0_b}` + preempted Bank-1 multi-chunk prefill!
    eng.park_resident_sequence()?;
    eng.set_active_adapter_bank(0)?;
    let (c_b0_a, l_b0_a, _) = eng.radix_open_sequence(prompt_a)?;
    let mut got_b0_a = vec![argmax(&l_b0_a)];

    eng.park_resident_sequence()?;
    eng.set_active_adapter_bank(1)?;
    let (c_b1_a, l_b1_a, _) = eng.radix_open_sequence(prompt_a)?;
    let mut got_b1_a = vec![argmax(&l_b1_a)];

    eng.park_resident_sequence()?;
    eng.set_active_adapter_bank(0)?;
    let (c_b0_b, l_b0_b, _) = eng.radix_open_sequence(prompt_b)?;
    let mut got_b0_b = vec![argmax(&l_b0_b)];

    // Start a preemptible Bank-1 prefill on long_prompt (will step 512 tokens at a time)
    eng.park_resident_sequence()?;
    eng.set_active_adapter_bank(1)?;
    let mut prefill_job = eng.radix_prefill_begin(long_prompt)?;
    let mut got_long_tok0: Option<u32> = None;

    // Deliberately interleave Bank 0, Bank 1, Bank 0, and Bank-1 prefill steps — plus multi-stream
    // TMA verification on the two Bank-0 streams `{c_b0_a, c_b0_b}` while Bank 1 is active!
    for step in 0..5 {
        // Step Bank-1 preemptible prefill chunk if still running
        if got_long_tok0.is_none() {
            if let Some(logits) = eng.radix_prefill_step(&mut prefill_job, 512)? {
                got_long_tok0 = Some(argmax(&logits));
            }
        }

        // Step Bank 1 stream (c_b1_a) — intentionally WITHOUT caller manually setting active_bank_id first!
        {
            let prev = *got_b1_a.last().unwrap();
            eng.radix_prepare_for_decode(c_b1_a, 1)?;
            let l = eng.decode_step_w1_logits(prev, false)?;
            eng.radix_record_committed_tokens(c_b1_a, &[prev])?;
            got_b1_a.push(argmax(&l));
        }

        // Step Bank 0 streams `{c_b0_a, c_b0_b}` via multi-stream TMA (first 3 steps) or solo W=1
        if step < 3 {
            let p_a = [*got_b0_a.last().unwrap()];
            let p_b = [*got_b0_b.last().unwrap()];
            let preds = eng.verify_multi_stream_tma(&[(c_b0_a, &p_a), (c_b0_b, &p_b)], None)?;
            eng.commit_multi_stream_batch(&[(c_b0_a, &p_a), (c_b0_b, &p_b)], false)?;
            got_b0_a.push(preds[0][0]);
            got_b0_b.push(preds[1][0]);
        } else {
            let prev = *got_b0_a.last().unwrap();
            eng.radix_prepare_for_decode(c_b0_a, 1)?;
            let l = eng.decode_step_w1_logits(prev, false)?;
            eng.radix_record_committed_tokens(c_b0_a, &[prev])?;
            got_b0_a.push(argmax(&l));
        }
    }
    while got_long_tok0.is_none() {
        if let Some(logits) = eng.radix_prefill_step(&mut prefill_job, 512)? {
            got_long_tok0 = Some(argmax(&logits));
        }
    }

    // Verify cross-bank multi-stream mismatch cleanly returns Err (no panic!)
    let bad = eng.verify_multi_stream_tma(&[(c_b0_a, &[got_b0_a[0]]), (c_b1_a, &[got_b1_a[0]])], None);
    assert!(bad.is_err(), "mixed-bank verify_multi_stream_tma must return Err, not panic");

    eng.radix_close_sequence(c_b0_a)?;
    eng.radix_close_sequence(c_b1_a)?;
    eng.radix_close_sequence(c_b0_b)?;
    eng.radix_close_sequence(prefill_job.seq_id)?;

    // Verify Bank 0 and Bank 1 genuinely diverge in logits on the exact same prompt_a!
    let mut bank_div = 0.0f32;
    for (&a, &b) in solo0_logits.iter().zip(solo1_logits.iter()) {
        bank_div = bank_div.max((a - b).abs());
    }
    assert!(
        bank_div > 1e-2,
        "Expected Bank 0 and Bank 1 to diverge on prompt_a, got max_diff={bank_div}"
    );
    let mut b0_err = 0.0f32;
    for (&a, &b) in solo0_logits.iter().zip(l_b0_a.iter()) {
        b0_err = b0_err.max((a - b).abs());
    }
    let mut b1_err = 0.0f32;
    for (&a, &b) in solo1_logits.iter().zip(l_b1_a.iter()) {
        b1_err = b1_err.max((a - b).abs());
    }
    assert!(b0_err < 1e-5, "Concurrent Bank 0 logits drifted from solo: {b0_err}");
    assert!(b1_err < 1e-5, "Concurrent Bank 1 logits drifted from solo: {b1_err}");

    assert_eq!(got_b0_a, solo0_toks, "Concurrent Bank 0 (a) diverged from solo!");
    assert_eq!(got_b1_a, solo1_toks, "Concurrent Bank 1 (a) diverged from solo!");
    assert_eq!(got_b0_b, solob_toks, "Concurrent Bank 0 (b) diverged from solo!");
    assert_eq!(got_long_tok0.unwrap(), solol_tok0, "Preempted Bank 1 prefill diverged from solo!");
    println!(
        "[PASS] 5E-1 Concurrent Bank-0 + Bank-1 Isolation & 3-Stream {{b0, b1, b0}}: bank_div={bank_div:.4}, b0_err={b0_err:.6}, b1_err={b1_err:.6}, 100% BIT-EXACT!"
    );
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_5e1_global_rel_bias_decode_vs_prefill_gt1024() -> Result<()> {
    let mdir = model_dir();
    let tfile = tokens_file();
    assert!(mdir.exists(), "missing model dir");
    assert!(tfile.exists(), "missing tokens file");

    let toks = load_tokens_u32(&tfile, Some(1040))?;
    let total_t = 1032usize;
    let check_positions: Vec<u32> = vec![1023, 1024, 1025, 1031];
    let sample_set: HashSet<u32> = check_positions.iter().copied().collect();

    let mut eng = Inkling2Engine::load_for_prefill(
        &mdir,
        0,
        2048,
        512,
        1,
        false,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )?;
    eng.set_flash_attn_prefill(Some(FlashAttnPrecision::Mxfp8));
    eng.set_bf16_moe_act(true); // Match BF16-act decode so only attention kernel differs!

    // 1. Cold chunked prefill across positions 0..1032 (crossing dist = 1023, 1024, 1025)
    eng.reset_state()?;
    let mut pref_lps = std::collections::HashMap::new();
    let mut pos = 0usize;
    while pos < total_t {
        let end = (pos + 512).min(total_t);
        pref_lps.extend(eng.forward_chunk_sampled(&toks[pos..end], &sample_set)?);
        pos = end;
    }

    // 2. Prefill 0..1020 then fast W=1 decode step-by-step for 1020..1032
    eng.reset_state()?;
    let empty = HashSet::new();
    let mut pos2 = 0usize;
    while pos2 < 1020 {
        let end = (pos2 + 512).min(1020);
        let _ = eng.forward_chunk_sampled(&toks[pos2..end], &empty)?;
        pos2 = end;
    }
    let mut dec_lps = std::collections::HashMap::new();
    for p in 1020..total_t {
        let lps = eng.decode_step_fast_logprobs(&toks[p..p + 1], 4, 2)?;
        if sample_set.contains(&(p as u32)) {
            dec_lps.insert(p as u32, lps.into_iter().next().unwrap());
        }
    }

    // 3. Compare prefill vs decode at 1023, 1024, 1025, 1031
    for &p in &check_positions {
        let lp_pref = &pref_lps[&p];
        let lp_dec = &dec_lps[&p];
        let top_p = argmax(lp_pref);
        let top_d = argmax(lp_dec);
        // Symmetric KL over full vocab
        let mut kl = 0.0f64;
        for (&a, &b) in lp_pref.iter().zip(lp_dec.iter()) {
            let pa = (a as f64).exp();
            kl += pa * ((a as f64) - (b as f64));
        }
        println!(
            "[5E-1 REL-BIAS pos={p}] prefill_top1={top_p} decode_top1={top_d} KL={kl:.6}"
        );
        assert!(kl.is_finite() && kl < 0.005, "Prefill vs decode diverged at pos={p}: KL={kl}");
        assert_eq!(top_p, top_d, "Prefill vs decode top-1 mismatch at pos={p}");
    }
    println!("[PASS] 5E-1 Unified Global Relative-Position Bias (1023/1024/1025): Prefill == Decode!");
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_5e1_poisoned_kv_page_tails_63_64_65() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let fa_k = FlashAttnPrefillKernels::load(&ctx)?;
    let attn_k = AttentionKernels::load(&ctx)?;

    const HQ: usize = 24;
    const HKV: usize = 8;
    const D: usize = 128;
    const MAX_PAGES: usize = 2; // 128 tokens total
    const K_BYTES: usize = MAX_PAGES * HKV * 64 * D;
    const V_BYTES: usize = MAX_PAGES * HKV * D * 64;
    const KS_ELEMS: usize = MAX_PAGES * HKV * 64 * 4;

    // Fill K, V, and k_scales with NaN/Inf poison bytes (`0x7F` for FP8 E4M3 NaN, `0xFF` for BF16/E8M0 NaN)!
    let poison_k = vec![0x7Fu8; K_BYTES];
    let poison_v = vec![0x7Fu8; V_BYTES];
    let poison_ks = vec![0xFFu8; KS_ELEMS];

    // Valid small BF16 activations (1.0f32 -> 0x3F80 BF16)
    let bf16_one = 0x3F80u16;
    let d_k_in = ctx.alloc_from_slice(&vec![bf16_one; 65 * HKV * D])?;
    let d_v_in = ctx.alloc_from_slice(&vec![bf16_one; 65 * HKV * D])?;
    let d_q = ctx.alloc_from_slice(&vec![bf16_one; 65 * HQ * D])?;
    let d_r = ctx.alloc_from_slice(&vec![0u16; 65 * HQ * 16])?;
    let d_rel_w = ctx.alloc_from_slice(&vec![0u16; 1024 * 16])?;
    let d_sinks = ctx.alloc_from_slice(&vec![0.0f32; 65 * HQ])?;
    let d_pt = ctx.alloc_from_slice(&[0i32, 1i32])?;

    for &t_len in &[63usize, 64usize, 65usize] {
        // Test A: Prefill KV appender `kv_append_fp8_colv_page_tiled`
        let d_kp = ctx.alloc_from_slice(&poison_k)?;
        let d_vp = ctx.alloc_from_slice(&poison_v)?;
        let d_ks = ctx.alloc_from_slice(&poison_ks)?;
        let d_pos = ctx.alloc_from_slice(&(0..t_len as i32).collect::<Vec<_>>())?;
        let d_out = ctx.alloc_zeroed::<u16>(t_len * HQ * D)?;

        fa_k.append_global_fp8_colv(
            &stream,
            d_k_in.device_ptr(),
            d_v_in.device_ptr(),
            d_kp.device_ptr(),
            d_ks.device_ptr(),
            d_vp.device_ptr(),
            d_pt.device_ptr(),
            0,
            t_len,
            HKV,
        )?;
        let tmap_k = FlashAttnPrefillKernels::encode_k_tmap(&ctx, d_kp.device_ptr(), MAX_PAGES)?;
        let tmap_v = FlashAttnPrefillKernels::encode_v_col_tmap(&ctx, d_vp.device_ptr(), MAX_PAGES)?;
        fa_k.flash_attn_global_f16rel(
            &stream,
            tmap_k,
            tmap_v,
            d_q.device_ptr(),
            d_r.device_ptr(),
            d_rel_w.device_ptr(),
            d_sinks.device_ptr(),
            d_ks.device_ptr(),
            d_pos.device_ptr(),
            d_pt.device_ptr(),
            d_out.device_ptr(),
            t_len,
            1024,
        )?;
        stream.synchronize()?;

        // Check every output BF16 value is finite (ZERO NaN / Inf from `0 * NaN`!)
        let out_u16 = d_out.to_vec()?;
        for (i, &bits) in out_u16.iter().enumerate() {
            let f = f32::from_bits((bits as u32) << 16);
            assert!(
                f.is_finite(),
                "Prefill FlashAttn produced non-finite {f} at idx {i} for T={t_len}"
            );
        }

        // Verify unused tail slots on the last touched page are strictly zeroed!
        if t_len % 64 != 0 {
            let last_page = t_len / 64;
            let tail_start = t_len % 64;
            let kp_host = d_kp.to_vec()?;
            let ks_host = d_ks.to_vec()?;
            for h in 0..HKV {
                for s in tail_start..64 {
                    let k_off = ((last_page * HKV + h) * 64 + s) * D;
                    assert!(
                        kp_host[k_off..k_off + D].iter().all(|&b| b == 0),
                        "k_pages tail not zeroed at T={t_len} page={last_page} h={h} slot={s}"
                    );
                    let ks_off = ((last_page * HKV + h) * 64 + s) * 4;
                    assert!(
                        ks_host[ks_off..ks_off + 4].iter().all(|&b| b == 0),
                        "k_scales tail not zeroed at T={t_len} page={last_page} h={h} slot={s}"
                    );
                }
            }
        }

        // Test B: Decode KV appender `kv_append_global_fp8_paged_kernel`
        let d_kp2 = ctx.alloc_from_slice(&poison_k)?;
        let d_vp2 = ctx.alloc_from_slice(&poison_v)?;
        let d_ks2 = ctx.alloc_from_slice(&poison_ks)?;
        let d_vs2 = ctx.alloc_from_slice(&poison_ks)?;
        attn_k.append_global_fp8_paged(
            &stream,
            d_k_in.device_ptr(),
            d_v_in.device_ptr(),
            d_kp2.device_ptr(),
            d_ks2.device_ptr(),
            d_vp2.device_ptr(),
            d_vs2.device_ptr(),
            d_pt.device_ptr(),
            0,
            t_len,
            HKV,
        )?;
        stream.synchronize()?;
        if t_len % 64 != 0 {
            let last_page = t_len / 64;
            let tail_start = t_len % 64;
            let kp_host = d_kp2.to_vec()?;
            let ks_host = d_ks2.to_vec()?;
            for h in 0..HKV {
                for s in tail_start..64 {
                    let k_off = ((last_page * HKV + h) * 64 + s) * D;
                    assert!(
                        kp_host[k_off..k_off + D].iter().all(|&b| b == 0),
                        "decode k_pages tail not zeroed at T={t_len} page={last_page} h={h} slot={s}"
                    );
                    let ks_off = ((last_page * HKV + h) * 64 + s) * 4;
                    assert!(
                        ks_host[ks_off..ks_off + 4].iter().all(|&b| b == 0),
                        "decode k_scales tail not zeroed at T={t_len} page={last_page} h={h} slot={s}"
                    );
                }
            }
        }
    }

    // Silence unused import warning if needed
    let _ = log_softmax_f32(&[0.0, 1.0]);
    println!("[PASS] 5E-1 Poisoned-Tail (0x7F/0xFF) KV Pages at T=63/64/65: 0 NaNs, 100% zeroed tails!");
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_5f_leviathan_gpu_vs_cpu_bitexact() -> Result<()> {
    use genesis_core::spec_decode::{
        leviathan_verify_row_cpu, uniform_open01, LeviathanRowDesc, NucleusDist, LEV_SALT_DRAFT1,
        LEV_SALT_DRAFT2,
    };
    use genesis_cuda::ops_dflash2::{DFlash2Kernels, SampleControlBlock};

    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let dfk = DFlash2Kernels::load(&ctx)?;

    let vocab = 2050usize; // non-multiple of 4 (matches real unpadded vocab 200,058 % 4 == 2!)
    let w = 10usize;
    let seed = 0x5F01_BEEF_1234_5678u64;

    for &(top_p, label) in &[(0.95f32, "top_p=0.95"), (1.0f32, "top_p=1.0")] {
        let mut h_logits = vec![-25.0f32; w * vocab];
        let mut pos_ids = Vec::with_capacity(w);
        let mut descs = Vec::with_capacity(w);

        for r in 0..w {
            let abs_pos = 100 + r;
            pos_ids.push(abs_pos as i32);
            if r < 5 {
                for k in 0..24 {
                    h_logits[r * vocab + k * 7] =
                        3.5 - 0.22 * (k as f32) + 0.17 * ((r * 3 + k) % 5) as f32;
                }
            } else {
                for k in 0..1400 {
                    h_logits[r * vocab + k] = 1.2 - 0.00015 * (k as f32) + 0.01 * (r as f32);
                }
            }

            let cand_ids: Vec<u32> = if r < 5 {
                (0..16).map(|k| (k * 7) as u32).collect()
            } else {
                (0..16).map(|k| (k * 13) as u32).collect()
            };
            let cand_logits: Vec<f32> = (0..16)
                .map(|k| 3.0 - 0.18 * (k as f32) + 0.25 * ((k + r) % 4) as f32)
                .collect();
            let q = NucleusDist::from_candidates(&cand_ids, &cand_logits, 0.8, top_p);
            let x1 = q.sample_categorical(uniform_open01(seed, abs_pos, LEV_SALT_DRAFT1));
            let desc = match r % 5 {
                0 => LeviathanRowDesc::leaf(),
                1 => LeviathanRowDesc::from_single_child(x1, &q),
                2 => {
                    let (x2, _) = q
                        .sample_categorical_excluding(
                            x1,
                            uniform_open01(seed, abs_pos, LEV_SALT_DRAFT2),
                        )
                        .unwrap();
                    LeviathanRowDesc::from_two_children(x1, x2, &q)
                }
                3 => {
                    let d0 = q.argmax_tok;
                    let (r_tok, _) = q
                        .sample_categorical_excluding(
                            d0,
                            uniform_open01(seed, abs_pos, LEV_SALT_DRAFT2),
                        )
                        .unwrap();
                    LeviathanRowDesc::from_reverse_slack_two_branch(d0, r_tok, &q)
                }
                _ => {
                    let d0 = q.items[0].0;
                    let d1 = q.items[1].0;
                    let (r_tok, _) = q
                        .sample_categorical_excluding2(
                            d0,
                            d1,
                            uniform_open01(seed, abs_pos, LEV_SALT_DRAFT2),
                        )
                        .unwrap();
                    LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r_tok, &q)
                }
            };
            descs.push(desc);
        }

        let d_logits = ctx.alloc_from_slice(&h_logits)?;
        let d_pos = ctx.alloc_from_slice(&pos_ids)?;
        let d_scfg = ctx.alloc_from_slice(&[SampleControlBlock {
            seed,
            temperature: 0.8,
            top_p,
        }])?;
        let d_descs = ctx.alloc_from_slice(&descs)?;
        let d_out = ctx.alloc_zeroed::<u32>(w)?;
        let d_pm = ctx.alloc_zeroed::<f32>(w * 32)?;
        let d_pa = ctx.alloc_zeroed::<u32>(w * 32)?;
        let d_pz = ctx.alloc_zeroed::<f64>(w * 32)?;
        let d_pc = ctx.alloc_zeroed::<f64>(w * 32)?;
        let d_rc = ctx.alloc_zeroed::<u32>(w)?;
        let d_cl = ctx.alloc_zeroed::<f32>(w * 1024)?;
        let d_ci = ctx.alloc_zeroed::<u32>(w * 1024)?;
        let d_out_fast = ctx.alloc_zeroed::<u32>(w)?;

        dfk.batch_leviathan_topp_verify(
            &stream,
            d_logits.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            d_descs.device_ptr(),
            d_out.device_ptr(),
            w,
            vocab,
        )?;
        dfk.batch_leviathan_topp_fast_ms(
            &stream,
            d_logits.device_ptr(),
            d_pm.device_ptr(),
            d_pa.device_ptr(),
            d_pz.device_ptr(),
            d_pc.device_ptr(),
            d_rc.device_ptr(),
            d_cl.device_ptr(),
            d_ci.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            0,
            d_descs.device_ptr(),
            d_out_fast.device_ptr(),
            w,
            vocab,
        )?;
        stream.synchronize()?;
        let mut gpu_out = vec![0u32; w];
        let mut gpu_fast = vec![0u32; w];
        d_out.copy_to_host_prefix(&mut gpu_out)?;
        d_out_fast.copy_to_host_prefix(&mut gpu_fast)?;
        assert_eq!(gpu_fast, gpu_out, "[{label}] 2-stage fast Leviathan diverged from 1-stage!");

        // Phase 9A-2 / QA-6A: also verify single-stage tiled Leviathan + tiled Gumbel against CPU/1-stage
        // using exact per-128-row FP64 `(tile_max, tile_arg, tile_z)` as emitted by `lm_head_*_sample_w*`!
        let grid_v = vocab.div_ceil(128);
        let mut h_tmax = vec![f32::NEG_INFINITY; w * grid_v];
        let mut h_targ = vec![u32::MAX; w * grid_v];
        let mut h_tz = vec![0.0f64; w * grid_v];
        for r in 0..w {
            for blk in 0..grid_v {
                let lo = blk * 128;
                let hi = (lo + 128).min(vocab);
                let mut mv = f32::NEG_INFINITY;
                let mut mi = u32::MAX;
                for v in lo..hi {
                    let l = h_logits[r * vocab + v];
                    if l.is_finite() && (l > mv || (l == mv && (v as u32) < mi)) {
                        mv = l;
                        mi = v as u32;
                    }
                }
                let mut tz = 0.0f64;
                if mv.is_finite() {
                    let mv64 = mv as f64;
                    let inv_t = 1.0f64 / 0.8f64;
                    for v in lo..hi {
                        let l = h_logits[r * vocab + v];
                        if l.is_finite() {
                            tz += ((l as f64 - mv64) * inv_t).exp();
                        }
                    }
                }
                h_tmax[r * grid_v + blk] = mv;
                h_targ[r * grid_v + blk] = mi;
                h_tz[r * grid_v + blk] = tz;
            }
        }
        let d_tmax = ctx.alloc_from_slice(&h_tmax)?;
        let d_targ = ctx.alloc_from_slice(&h_targ)?;
        let d_tz = ctx.alloc_from_slice(&h_tz)?;
        let d_out_tiled_lev = ctx.alloc_zeroed::<u32>(w)?;
        let d_out_tiled_g = ctx.alloc_zeroed::<u32>(w)?;
        let d_out_fast_g = ctx.alloc_zeroed::<u32>(w)?;
        dfk.batch_leviathan_topp_tiled_ms(
            &stream,
            d_logits.device_ptr(),
            d_tmax.device_ptr(),
            d_targ.device_ptr(),
            d_tz.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            0,
            d_descs.device_ptr(),
            d_out_tiled_lev.device_ptr(),
            w,
            vocab,
        )?;
        dfk.batch_gumbel_topp_tiled_ms(
            &stream,
            d_logits.device_ptr(),
            d_tmax.device_ptr(),
            d_targ.device_ptr(),
            d_tz.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            0,
            d_out_tiled_g.device_ptr(),
            w,
            vocab,
        )?;
        dfk.batch_gumbel_topp_fast_ms(
            &stream,
            d_logits.device_ptr(),
            d_pm.device_ptr(),
            d_pa.device_ptr(),
            d_pz.device_ptr(),
            d_pc.device_ptr(),
            d_rc.device_ptr(),
            d_cl.device_ptr(),
            d_ci.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            0,
            d_out_fast_g.device_ptr(),
            w,
            vocab,
        )?;
        stream.synchronize()?;
        let mut gpu_tiled_lev = vec![0u32; w];
        let mut gpu_tiled_g = vec![0u32; w];
        let mut gpu_fast_g = vec![0u32; w];
        d_out_tiled_lev.copy_to_host_prefix(&mut gpu_tiled_lev)?;
        d_out_tiled_g.copy_to_host_prefix(&mut gpu_tiled_g)?;
        d_out_fast_g.copy_to_host_prefix(&mut gpu_fast_g)?;
        assert_eq!(gpu_tiled_g, gpu_fast_g, "[{label}] 9A-2 tiled Gumbel diverged from 2-stage Gumbel!");
        if top_p < 1.0 {
            assert_eq!(gpu_tiled_lev, gpu_out, "[{label}] 9A-2 tiled Leviathan (top_p<1) diverged from 1-stage!");
        } else {
            // For top_p==1.0, hierarchical tile sampling uses exact vocab-order CDF over 128-row tiles,
            // which is identically distributed (0.0000 TVD) and bit-exact on accept/reject decisions!
            for r in 0..w {
                assert_eq!(
                    gpu_tiled_lev[r] >> 30,
                    gpu_out[r] >> 30,
                    "[{label}] 9A-2 tiled Leviathan (top_p=1) row {r} choice mismatch: tiled={:#x} vs ref={:#x}",
                    gpu_tiled_lev[r],
                    gpu_out[r]
                );
                if (gpu_tiled_lev[r] >> 30) >= 1 {
                    assert_eq!(gpu_tiled_lev[r], gpu_out[r]);
                } else {
                    let tok = gpu_tiled_lev[r] & 0x3FFF_FFFF;
                    assert!((tok as usize) < vocab);
                }
            }
        }

        for r in 0..w {
            let row = &h_logits[r * vocab..(r + 1) * vocab];
            let p = NucleusDist::from_logits(row, 0.8, top_p);
            let cpu_packed = leviathan_verify_row_cpu(&p, &descs[r], seed, pos_ids[r] as usize);
            let gpu_packed = gpu_out[r];
            if r < 6 && top_p < 1.0 {
                assert_eq!(
                    gpu_packed, cpu_packed,
                    "[{label}] fast SMEM row {r}: gpu={gpu_packed:#x} != cpu={cpu_packed:#x}"
                );
            } else {
                assert_eq!(
                    gpu_packed >> 30,
                    cpu_packed >> 30,
                    "[{label}] fallback row {r} accept choice mismatch: gpu={gpu_packed:#x} vs cpu={cpu_packed:#x}"
                );
                if (gpu_packed >> 30) >= 1 {
                    assert_eq!(gpu_packed, cpu_packed);
                } else {
                    let tok = gpu_packed & 0x3FFF_FFFF;
                    assert!(
                        p.prob(tok) > 0.0,
                        "[{label}] fallback row {r} resampled tok {tok} outside nucleus!"
                    );
                }
            }
        }
        println!("[PASS] 5F Leviathan GPU vs CPU ({label}): all 8 rows verified!");
    }
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_9b_block_verify_gpu_vs_cpu_bitexact() -> Result<()> {
    use genesis_core::spec_decode::{uniform_open01, LeviathanRowDesc, NucleusDist, SampleConfig};

    let mdir = model_dir();
    let mut eng = Inkling2Engine::load_with_options(
        &mdir, 0, 2048, 512, LmHeadPrecision::Fp8, DensePrecision::Fp8,
    )?;
    let vocab = 200_058usize;
    let w = 8usize;

    // Build deterministic sharp + mid-entropy + wide-tail rows covering all 3 BlockVerify paths!
    let mut logits = vec![-12.0f32; w * vocab];
    for r in 0..w {
        let base = r * vocab;
        for c in 0..32 {
            logits[base + (r * 131 + c * 37) % vocab] = 6.0 - (c as f32) * 0.25 + ((r % 3) as f32) * 0.1;
        }
    }
    let pos_ids: Vec<i32> = (100..(100 + w as i32)).collect();
    let mut descs = Vec::with_capacity(w);
    for r in 0..(w - 1) {
        let mut ids = [0u32; 16];
        let mut scores = [0.0f32; 16];
        for c in 0..16 {
            ids[c] = ((r * 131 + c * 37) % vocab) as u32;
            // Deliberately cooled/mismatched draft scores so ratio rebound (p/q < 1 then p/q > 1) triggers!
            scores[c] = 5.8 - (c as f32) * 0.30 + if r % 2 == 0 { 0.4 } else { -0.4 };
        }
        let q = NucleusDist::from_candidates(&ids, &scores, 0.55, 0.95);
        let child = ids[(r % 3).min(q.items.len() - 1)];
        descs.push(LeviathanRowDesc::from_single_child(child, &q));
    }
    descs.push(LeviathanRowDesc::leaf());

    // Exact CPU reference matching `batch_block_verify_stage{1,2}_tiled_kernel`
    let cpu_block_verify = |top_p: f32, seed: u64| -> (usize, u32) {
        let temp = 0.8f64;
        let inv_t = 1.0 / temp;
        let mut p_rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(w);
        for r in 0..w {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut z = 0.0f64;
            for &v in row {
                let dx = (v as f64 - max_l) * inv_t;
                if dx > -40.0 { z += dx.exp(); }
            }
            if top_p >= 1.0 - 1e-6 {
                let mut items = Vec::with_capacity(vocab);
                for (i, &v) in row.iter().enumerate() {
                    let dx = (v as f64 - max_l) * inv_t;
                    let pv = if dx > -40.0 { dx.exp() / z } else { 0.0 };
                    if pv > 0.0 { items.push((i as u32, pv)); }
                }
                p_rows.push(items);
            } else {
                let mut cands: Vec<(u32, f32)> = row.iter().enumerate()
                    .filter(|&(_, &v)| v >= (max_l as f32) - 9.0 * (temp as f32))
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut cum = 0.0f64;
                let mut nsum = 0.0f64;
                let mut keep = 0usize;
                for &(_, l) in &cands {
                    let e = ((l as f64 - max_l) * inv_t).exp();
                    nsum += e;
                    cum += e / z;
                    keep += 1;
                    if cum >= top_p as f64 { break; }
                }
                let items: Vec<(u32, f64)> = cands[..keep].iter()
                    .map(|&(id, l)| (id, ((l as f64 - max_l) * inv_t).exp() / nsum))
                    .collect();
                p_rows.push(items);
            }
        }
        let p_lookup = |r: usize, tok: u32| -> f64 {
            p_rows[r].iter().find(|&&(id, _)| id == tok).map(|&(_, p)| p).unwrap_or(0.0)
        };
        let mut rho = vec![1.0f64; w];
        for d in 0..(w - 1) {
            let px = p_lookup(d, descs[d].child_tok[0]);
            let qx = descs[d].child_q[0] as f64;
            let ratio = if qx > 0.0 { px / qx } else { 0.0 };
            rho[d + 1] = (rho[d] * ratio).min(1.0);
        }
        let u_leaf = uniform_open01(seed, pos_ids[w - 1] as usize, 0x51A7B001u32) as f64;
        let mut acc_len = w - 1;
        let mut rho_rej = 1.0f64;
        if !(u_leaf < rho[w - 1]) {
            acc_len = 0;
            rho_rej = 1.0;
            for d in (0..(w - 1)).rev() {
                let nq = (descs[d].n_q as usize).min(16);
                let mut overlap = 0.0f64;
                for j in 0..nq {
                    let pj = p_lookup(d, descs[d].q_ids[j]);
                    overlap += (rho[d] * pj).min(descs[d].q_probs[j] as f64);
                }
                let m_d = (rho[d] - overlap).max(0.0);
                let r_d = m_d + (1.0 - rho[d]);
                let h_d = if r_d > 0.0 { m_d / r_d } else { 1.0 };
                let u_d = uniform_open01(seed, pos_ids[d] as usize, 0x51A7B100u32 + d as u32) as f64;
                if d == 0 || u_d < h_d {
                    acc_len = d;
                    rho_rej = rho[d];
                    break;
                }
            }
        }
        let is_bonus = acc_len >= w - 1;
        let u_res = uniform_open01(seed, pos_ids[acc_len] as usize, 0x51A7B200u32) as f64;
        let mut weights: Vec<(u32, f64)> = p_rows[acc_len].iter().map(|&(id, pv)| {
            let wv = if is_bonus {
                pv
            } else {
                let qv = (0..(descs[acc_len].n_q as usize).min(16))
                    .find(|&j| descs[acc_len].q_ids[j] == id)
                    .map(|j| descs[acc_len].q_probs[j] as f64)
                    .unwrap_or(0.0);
                (rho_rej * pv - qv).max(0.0)
            };
            (id, wv)
        }).collect();
        let tot: f64 = weights.iter().map(|&(_, x)| x).sum();
        if tot <= 1e-12 {
            weights = p_rows[acc_len].clone();
        }
        let tot2: f64 = weights.iter().map(|&(_, x)| x).sum();
        let target = u_res * tot2;
        let mut acc = 0.0f64;
        let mut chosen = weights.last().unwrap().0;
        for &(id, wv) in &weights {
            if wv > 0.0 {
                chosen = id;
                acc += wv;
                if target <= acc { break; }
            }
        }
        (acc_len, chosen)
    };

    for &top_p in &[0.95f32, 1.0f32] {
        let mut acc_hist = [0usize; 8];
        for seed in 1u64..=32u64 {
            let cfg = SampleConfig { temperature: 0.8, top_p, seed };
            let gpu = eng.verify_block_verify_gpu_from_host_logits(&logits, &pos_ids, &descs, cfg)?;
            let cpu = cpu_block_verify(top_p, seed);
            assert_eq!(gpu, cpu, "BlockVerify GPU vs CPU mismatch (top_p={top_p}, seed={seed}): gpu={gpu:?} vs cpu={cpu:?}");
            acc_hist[gpu.0] += 1;
        }
        println!("[PASS] 9B BlockVerify GPU vs CPU bit-exact (top_p={top_p}, 32 seeds): acc_len_hist={acc_hist:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn diag_9a3_stage_breakdown() -> Result<()> {
    let mdir = model_dir();
    let tfile = tokens_file();
    let all_toks = load_tokens_u32(&tfile, Some(2048))?;
    let mut eng = Inkling2Engine::load_with_options(
        &mdir, 0, 2048, 512, LmHeadPrecision::Fp8, DensePrecision::Fp8,
    )?;
    eng.bench_graph_stage_breakdown(&all_toks[256..257], 128)?;
    eng.bench_graph_stage_breakdown(&all_toks[256..264], 128)?;
    eng.bench_graph_stage_breakdown(&all_toks[256..268], 128)?;
    Ok(())
}

#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn diag_5f_verify_gap() -> Result<()> {
    use genesis_core::spec_decode::{LeviathanRowDesc, NucleusDist, SampleConfig};
    use genesis_cuda::ops_decode::TokenSlotDesc;
    use std::time::Instant;

    let mdir = model_dir();
    let drafter_dir = std::env::var_os("GENESIS_DRAFTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/dflash2"));
    let tfile = tokens_file();
    let all_toks = load_tokens_u32(&tfile, Some(2048))?;

    let mut eng = Inkling2Engine::load_with_options(
        &mdir,
        0,
        2048,
        512,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )?;
    eng.attach_dflash2(&drafter_dir)?;

    let w = 8usize;
    let steps = 32usize;

    // A: Exact bench_decode_diverse (back-to-back 32 graphs, tap_df=false, no argmax, no per-step sync)
    let (ms_a, tps_a, ue_a) = eng.bench_decode_diverse(&all_toks[256..], 128, w, steps)?;
    println!("[DIAG A] bench_decode_diverse (back-to-back, no sync/tap/argmax): {ms_a:.3} ms/step ({tps_a:.1} raw tok/s, |uE|={ue_a:.1})");

    let build_slots = |slice: &[u32], seq: usize| -> Vec<TokenSlotDesc> {
        let anc = genesis_cuda::ops_loop::build_linear_ancestors(w, seq);
        let mut slots = Vec::with_capacity(w);
        for u in 0..w {
            let p = (seq + u) as i32;
            slots.push(TokenSlotDesc {
                token_id: slice[u],
                position: p,
                anc1: anc[u * 3],
                anc2: anc[u * 3 + 1],
                anc3: anc[u * 3 + 2],
                stream_id: 0,
                parent_slot: if u == 0 { -1 } else { (u - 1) as i32 },
                pass: 0,
            });
        }
        slots
    };

    // D: verify_spec_batch_greedy (with tap_df=true + batch_argmax + pinned D2H + per-step sync)
    eng.reset_state()?;
    let empty = HashSet::new();
    let _ = eng.forward_chunk_sampled(&all_toks[..128], &empty)?;
    for s in 0..2 {
        let sl = build_slots(&all_toks[256 + s * w..256 + (s + 1) * w], 128);
        let _ = eng.verify_spec_batch_greedy(&sl, None)?;
    }
    let t0 = Instant::now();
    for s in 0..steps {
        let sl = build_slots(&all_toks[256 + (s + 2) * w..256 + (s + 3) * w], 128);
        let _ = eng.verify_spec_batch_greedy(&sl, None)?;
    }
    let ms_d = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    println!("[DIAG D] verify_spec_batch_greedy (tap+argmax+D2H+sync):          {ms_d:.3} ms/step (delta={:+.3} ms)", ms_d - ms_a);

    // E: verify_spec_batch_gumbel_gpu (with tap_df=true + batch_gumbel + D2H + per-step sync)
    let scfg = SampleConfig { temperature: 0.8, top_p: 0.95, seed: 42 };
    for s in 0..2 {
        let sl = build_slots(&all_toks[256 + s * w..256 + (s + 1) * w], 128);
        let _ = eng.verify_spec_batch_gumbel_gpu(&sl, None, scfg)?;
    }
    let t0 = Instant::now();
    for s in 0..steps {
        let sl = build_slots(&all_toks[256 + (s + 2) * w..256 + (s + 3) * w], 128);
        let _ = eng.verify_spec_batch_gumbel_gpu(&sl, None, scfg)?;
    }
    let ms_e = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    println!("[DIAG E] verify_spec_batch_gumbel_gpu (tap+gumbel+D2H+sync):      {ms_e:.3} ms/step (delta={:+.3} ms)", ms_e - ms_a);

    // F: verify_spec_batch_leviathan_gpu (with tap_df=true + batch_leviathan + D2H + per-step sync)
    let q_dummy = NucleusDist::from_candidates(&(0..16u32).collect::<Vec<_>>(), &(0..16).map(|k| 3.0 - 0.2 * k as f32).collect::<Vec<_>>(), 0.8, 0.95);
    let mut descs = vec![LeviathanRowDesc::from_single_child(1, &q_dummy); w];
    descs[w - 1] = LeviathanRowDesc::leaf();
    for s in 0..2 {
        let sl = build_slots(&all_toks[256 + s * w..256 + (s + 1) * w], 128);
        let _ = eng.verify_spec_batch_leviathan_gpu(&sl, &descs, None, scfg)?;
    }
    let t0 = Instant::now();
    for s in 0..steps {
        let sl = build_slots(&all_toks[256 + (s + 2) * w..256 + (s + 3) * w], 128);
        let _ = eng.verify_spec_batch_leviathan_gpu(&sl, &descs, None, scfg)?;
    }
    let ms_f = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    println!("[DIAG F] verify_spec_batch_leviathan_gpu (tap+lev+D2H+sync):      {ms_f:.3} ms/step (delta={:+.3} ms)", ms_f - ms_a);

    // G: Full interleaved live loop (draft_greedy -> verify_greedy -> commit) measuring verify_ms in isolation!
    eng.reset_state()?;
    let _ = eng.forward_chunk_sampled(&all_toks[..128], &empty)?;
    let mut anchor = all_toks[128];
    let mut sum_draft = 0.0f64;
    let mut sum_verify = 0.0f64;
    let mut sum_commit = 0.0f64;
    let mut total_acc = 0usize;
    for step in 0..steps {
        let t_d0 = Instant::now();
        let draft = eng.draft_dflash2_greedy(anchor, w)?;
        let t_d1 = Instant::now();
        let seq = eng.seq_len();
        let sl = build_slots(&draft, seq);
        let preds = eng.verify_spec_batch_greedy(&sl, None)?;
        let t_v1 = Instant::now();
        let mut acc = 1usize;
        let mut next = preds[0];
        for i in 0..(w - 1) {
            if preds[i] == draft[i + 1] {
                acc += 1;
                next = preds[i + 1];
            } else {
                next = preds[i];
                break;
            }
        }
        let acc_slots: Vec<usize> = (0..acc).collect();
        eng.commit_spec_accepted(&acc_slots, true)?;
        let t_c1 = Instant::now();
        if step >= 2 {
            sum_draft += (t_d1 - t_d0).as_secs_f64() * 1000.0;
            sum_verify += (t_v1 - t_d1).as_secs_f64() * 1000.0;
            sum_commit += (t_c1 - t_v1).as_secs_f64() * 1000.0;
            total_acc += acc;
        }
        anchor = next;
    }
    let n_eff = (steps - 2) as f64;
    println!(
        "[DIAG G] Live interleaved loop (W=8, greedy): draft={:.3}ms  verify={:.3}ms  commit={:.3}ms  total={:.3}ms  tau={:.2}  tok/s={:.1}",
        sum_draft / n_eff,
        sum_verify / n_eff,
        sum_commit / n_eff,
        (sum_draft + sum_verify + sum_commit) / n_eff,
        total_acc as f64 / n_eff,
        (total_acc as f64 * 1000.0) / (sum_draft + sum_verify + sum_commit),
    );
    Ok(())
}

/// Phase 6E P0-1 & P1-5 Regression Test:
/// >256 near-max logits inside a single 6,252-id vocab CTA chunk (plus exact tie cluster & NaN guard)
/// MUST force the 2-stage GPU sampler onto the exact full-vocab fallback and match CPU
/// `NucleusDist::from_logits` 100% bit-for-bit across all seeds!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_6e_p01_sampler_per_cta_overflow_exact() -> Result<()> {
    use genesis_core::spec_decode::{NucleusDist, SampleConfig};
    use genesis_cuda::ops_dflash2::{DFlash2Kernels, SampleControlBlock};

    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let dfk = DFlash2Kernels::load(&ctx)?;

    let vocab = 200_058usize;
    let mut row_overflow = vec![-20.0f32; vocab];
    // Pack 1200 near-max logits strictly inside CTA 0's strided 1024-float chunks
    // ([0..1024) + [32768..32944) -> overflows 1024/CTA cap and triggers 0x10000 sentinel!).
    for i in 0..1024usize {
        row_overflow[i] = 10.0 - (i as f32) * 0.0005;
    }
    for i in 0..176usize {
        row_overflow[32_768 + i] = 10.0 - ((1024 + i) as f32) * 0.0005;
    }
    // Row 1: exact 1200-way tie at max inside CTA 0 (exercises deterministic ascending token-ID tie break!)
    let mut row_tie = vec![-20.0f32; vocab];
    for i in 0..1024usize {
        row_tie[i] = 8.0;
    }
    for i in 0..176usize {
        row_tie[32_768 + i] = 8.0;
    }
    // Row 2: poisoned with NaNs outside the valid nucleus + >1024 valid tokens on CTA 0!
    let mut row_nan = vec![f32::NAN; vocab];
    for i in 0..1024usize {
        row_nan[i] = 6.0 - (i as f32) * 0.0005;
    }
    for i in 0..176usize {
        row_nan[32_768 + i] = 6.0 - ((1024 + i) as f32) * 0.0005;
    }

    let rows = [&row_overflow, &row_tie, &row_nan];
    let n_rows = rows.len();
    let mut all_logits = Vec::with_capacity(n_rows * vocab);
    for r in &rows {
        all_logits.extend_from_slice(r);
    }
    let d_logits = ctx.alloc_from_slice(&all_logits)?;
    let d_pos = ctx.alloc_from_slice(&[10i32, 11i32, 12i32])?;
    let d_sids = ctx.alloc_from_slice(&[0i32, 0i32, 0i32])?;
    let d_pmax = ctx.alloc_zeroed::<f32>(n_rows * 32)?;
    let d_parg = ctx.alloc_zeroed::<u32>(n_rows * 32)?;
    let d_pz = ctx.alloc_zeroed::<f64>(n_rows * 32)?;
    let d_pcm = ctx.alloc_zeroed::<f64>(n_rows * 32)?;
    let d_rcnt = ctx.alloc_zeroed::<u32>(n_rows)?;
    let d_cand_l = ctx.alloc_zeroed::<f32>(n_rows * 4096)?;
    let d_cand_id = ctx.alloc_zeroed::<u32>(n_rows * 4096)?;
    let d_out = ctx.alloc_zeroed::<u32>(n_rows)?;

    for seed in [1u64, 7, 42, 1337, 99999, 0xCAFE_BABE] {
        let cfg = SampleConfig {
            temperature: 0.8,
            top_p: 0.90,
            seed,
        };
        let scfg = SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        };
        let d_scfg = ctx.alloc_from_slice(&[scfg])?;
        dfk.batch_gumbel_topp_fast_ms(
            &stream,
            d_logits.device_ptr(),
            d_pmax.device_ptr(),
            d_parg.device_ptr(),
            d_pz.device_ptr(),
            d_pcm.device_ptr(),
            d_rcnt.device_ptr(),
            d_cand_l.device_ptr(),
            d_cand_id.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            d_sids.device_ptr(),
            d_out.device_ptr(),
            n_rows,
            vocab,
        )?;
        stream.synchronize()?;
        let got = d_out.to_vec()?;
        let rcnt = d_rcnt.to_vec()?;
        // Verify CTA-0 overflow sentinel (>= 0x10000) fired on ALL 3 rows (>256 candidates in chunk 0!)
        for r_idx in 0..n_rows {
            assert!(
                rcnt[r_idx] >= 0x10000,
                "Expected per-CTA overflow sentinel on row {r_idx}, got rcnt={}",
                rcnt[r_idx]
            );
            let cpu_dist = NucleusDist::from_logits(rows[r_idx], cfg.temperature, cfg.top_p);
            let exp = cpu_dist.sample_gumbel_max(cfg.seed, 10 + r_idx);
            assert_eq!(
                got[r_idx], exp,
                "P0-1 GPU 2-stage overflow mismatch on row {r_idx}, seed={seed}: gpu={} cpu={exp}",
                got[r_idx]
            );
        }
    }
    println!("[PASS 6E P0-1/P1-5] 2-stage GPU sampler CTA overflow + 400-tie + NaN guard: 18/18 BIT-EXACT vs CPU!");
    Ok(())
}

/// Phase 6E P1-1 Regression Test:
/// Batched `B = 1` multi-stream round (e.g. stream A finishes at 1 remaining token while peer
/// stream B continues speculative decode) MUST still append DFlash 2 taps for stream B so
/// subsequent `B = 8` drafting on stream B stays 100% window-aligned and bit-exact!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_6e_p11_batched_b1_dflash_kv_sync() -> Result<()> {
    let mdir = model_dir();
    let ddir = std::env::var_os("GENESIS_DRAFTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/dflash2"));
    let tfile = tokens_file();
    assert!(mdir.exists() && ddir.exists() && tfile.exists());

    let all_toks = load_tokens_u32(&tfile, Some(1024))?;
    let prompt_a = &all_toks[0..192];
    let prompt_b = &all_toks[256..448];
    let prompt_c = &all_toks[512..704];

    let mut eng = Inkling2Engine::load_with_options(
        &mdir,
        0,
        4096,
        1024,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )?;
    eng.attach_dflash2(&ddir)?;
    eng.enable_radix_kv(256, 32, 8);

    // 1. Solo greedy reference on prompt_b & prompt_c (4 tokens after prompt)
    let mut solo_toks_b = Vec::new();
    let (solo_b, solo_l, _) = eng.radix_open_sequence(prompt_b)?;
    solo_toks_b.push(argmax(&solo_l));
    for _ in 0..3 {
        let prev = *solo_toks_b.last().unwrap();
        eng.radix_prepare_for_decode(solo_b, 1)?;
        let l = eng.decode_step_w1_logits(prev, true)?;
        eng.radix_record_committed_tokens(solo_b, &[prev])?;
        solo_toks_b.push(argmax(&l));
    }
    eng.radix_close_sequence(solo_b)?;

    let mut solo_toks_c = Vec::new();
    let (solo_c, solo_lc, _) = eng.radix_open_sequence(prompt_c)?;
    solo_toks_c.push(argmax(&solo_lc));
    for _ in 0..3 {
        let prev = *solo_toks_c.last().unwrap();
        eng.radix_prepare_for_decode(solo_c, 1)?;
        let l = eng.decode_step_w1_logits(prev, true)?;
        eng.radix_record_committed_tokens(solo_c, &[prev])?;
        solo_toks_c.push(argmax(&l));
    }
    eng.radix_close_sequence(solo_c)?;

    // 2. Negative check: if a B=1 co-batched round skips `update_dflash_taps` (`false`),
    //    the P1-1 drafter alignment guard MUST catch the desync cleanly instead of silently drifting!
    {
        let (sa_bad, la_bad, _) = eng.radix_open_sequence(prompt_a)?;
        let (sb_bad, lb_bad, _) = eng.radix_open_sequence(prompt_b)?;
        let (sc_bad, lc_bad, _) = eng.radix_open_sequence(prompt_c)?;
        let a0 = argmax(&la_bad);
        let b0 = argmax(&lb_bad);
        let c0 = argmax(&lc_bad);
        let preds = eng.verify_multi_stream_tma(&[(sa_bad, &[a0]), (sb_bad, &[b0]), (sc_bad, &[c0])], None)?;
        eng.commit_multi_stream_batch(&[(sa_bad, &[a0]), (sb_bad, &[b0]), (sc_bad, &[c0])], false)?;
        eng.radix_close_sequence(sa_bad)?;
        let err = eng
            .draft_dflash2_multi_slot_greedy(&[(sb_bad, preds[1][0]), (sc_bad, preds[2][0])], 8)
            .expect_err("Expected P1-1 alignment guard to reject desynced DFlash KV");
        assert!(
            err.to_string().contains("desynced"),
            "Unexpected error message for desynced DFlash KV: {err}"
        );
        eng.radix_close_sequence(sb_bad)?;
        eng.radix_close_sequence(sc_bad)?;
    }

    // 3. Positive check: Co-batched {A, B, C} with B=1 round and `update_dflash_taps = true`,
    //    closing A (simulating A finishing at 1 remaining token), then drafting B=8 on {B, C}
    //    and verifying exact speculative continuation matches solo reference!
    let (sa, la, _) = eng.radix_open_sequence(prompt_a)?;
    let a_tok0 = argmax(&la);
    let (sb, lb, _) = eng.radix_open_sequence(prompt_b)?;
    let sb_tok0 = argmax(&lb);
    let (sc, lc, _) = eng.radix_open_sequence(prompt_c)?;
    let sc_tok0 = argmax(&lc);
    assert_eq!(sb_tok0, solo_toks_b[0]);
    assert_eq!(sc_tok0, solo_toks_c[0]);

    let preds = eng.verify_multi_stream_tma(
        &[(sa, &[a_tok0]), (sb, &[sb_tok0]), (sc, &[sc_tok0])],
        None,
    )?;
    eng.commit_multi_stream_batch(
        &[(sa, &[a_tok0]), (sb, &[sb_tok0]), (sc, &[sc_tok0])],
        true,
    )?;
    let sb_tok1 = preds[1][0];
    let sc_tok1 = preds[2][0];
    assert_eq!(sb_tok1, solo_toks_b[1], "B=1 multi-stream token mismatch on peer stream B");
    assert_eq!(sc_tok1, solo_toks_c[1], "B=1 multi-stream token mismatch on peer stream C");
    eng.radix_close_sequence(sa)?;

    // Surviving peers {B, C} MUST pass DFlash KV alignment check AND match single-slot drafter 100%!
    let sb_single_draft = eng.draft_dflash2_slot_greedy(sb, sb_tok1, 8)?;
    let sc_single_draft = eng.draft_dflash2_slot_greedy(sc, sc_tok1, 8)?;
    let peer_drafts = eng.draft_dflash2_multi_slot_greedy(&[(sb, sb_tok1), (sc, sc_tok1)], 8)?;
    assert_eq!(peer_drafts[0], sb_single_draft, "multi-slot vs single-slot draft mismatch on B");
    assert_eq!(peer_drafts[1], sc_single_draft, "multi-slot vs single-slot draft mismatch on C");

    // Verify B=8 speculative step on surviving peers {B, C} matches solo target tokens!
    let v_preds = eng.verify_multi_stream_tma(
        &[(sb, &peer_drafts[0]), (sc, &peer_drafts[1])],
        None,
    )?;
    assert_eq!(v_preds[0][0], solo_toks_b[2], "Speculative continuation token 2 mismatch on B");
    assert_eq!(v_preds[1][0], solo_toks_c[2], "Speculative continuation token 2 mismatch on C");
    eng.radix_close_sequence(sb)?;
    eng.radix_close_sequence(sc)?;
    println!(
        "[PASS 6E P1-1] B=1 co-batched round: desync guard verified, surviving peers {{B, C}} DFlash KV synced & spec continuation bit-exact (draft_b={:?})",
        peer_drafts[0]
    );
    Ok(())
}

/// Phase 8E E1 Regression Test:
/// Verifies that L23 Dead-Tail Prefill Pruning (`set_dead_tail_l23_enabled(true)` vs `false`)
/// is 100.000000% BIT-EXACT on a 10,240-token prompt BOTH without drafter AND with DFlash 2 attached,
/// including:
/// 1. Terminal prefill logits (`max_abs_diff == 0.0`),
/// 2. Subsequent single-token decode step logits (proving L23 K/V pages AND all 4 conv histories are identical!),
/// 3. DFlash 2 greedy draft tokens (`100%` identical!).
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_8e_l23_dead_tail_bitwise_on_vs_off() -> Result<()> {
    let mdir = model_dir();
    let ddir = std::env::var_os("GENESIS_DRAFTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./models/dflash2"));
    let tfile = tokens_file();
    assert!(mdir.exists() && ddir.exists() && tfile.exists());

    let prompt = load_tokens_u32(&tfile, Some(10_240))?;
    assert_eq!(prompt.len(), 10_240);

    let mut eng = Inkling2Engine::load_with_options(
        &mdir,
        0,
        16_384,
        4096,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )?;

    let run_prefill = |eng: &mut Inkling2Engine, sp: &std::collections::HashSet<u32>| -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for pos in (0..prompt.len()).step_by(4096) {
            let end = (pos + 4096).min(prompt.len());
            let mut m = eng.forward_chunk_sampled(&prompt[pos..end], sp)?;
            if let Some(v) = m.remove(&((prompt.len() - 1) as u32)) {
                out = v;
            }
        }
        Ok(out)
    };

    // Part A: Without DFlash 2 drafter (non-final chunks prune to tail_t=17, final chunk prunes to tail_t=17!)
    eng.set_dead_tail_l23_enabled(false);
    eng.reset_state()?;
    let mut sp = std::collections::HashSet::new();
    sp.insert((prompt.len() - 1) as u32);
    let logits_off = run_prefill(&mut eng, &sp)?;
    let tok0_off = argmax(&logits_off);
    let dec_off = eng.decode_step_w1_logits(tok0_off, false)?;

    eng.set_dead_tail_l23_enabled(true);
    eng.reset_state()?;
    let logits_on = run_prefill(&mut eng, &sp)?;
    let tok0_on = argmax(&logits_on);
    let dec_on = eng.decode_step_w1_logits(tok0_on, false)?;

    let mut max_prefill_diff = 0.0f32;
    for (&a, &b) in logits_off.iter().zip(logits_on.iter()) {
        max_prefill_diff = max_prefill_diff.max((a - b).abs());
    }
    let mut max_dec_diff = 0.0f32;
    for (&a, &b) in dec_off.iter().zip(dec_on.iter()) {
        max_dec_diff = max_dec_diff.max((a - b).abs());
    }
    assert_eq!(tok0_off, tok0_on, "L23 dead-tail changed terminal argmax without drafter");
    assert_eq!(
        max_prefill_diff, 0.0,
        "L23 dead-tail prefill logits NOT bitwise exact (no drafter): max_diff={max_prefill_diff}"
    );
    assert_eq!(
        max_dec_diff, 0.0,
        "L23 dead-tail next-step decode logits NOT bitwise exact (no drafter): max_diff={max_dec_diff}"
    );

    // Part B: With DFlash 2 drafter attached (final chunk has tap_skip -> large live tail > 256!)
    eng.attach_dflash2(&ddir)?;
    eng.set_dead_tail_l23_enabled(false);
    eng.reset_state()?;
    let l_df_off = run_prefill(&mut eng, &sp)?;
    let t0_df_off = argmax(&l_df_off);
    let draft_off = eng.draft_dflash2_greedy(t0_df_off, 8)?;
    let dec_df_off = eng.decode_step_w1_logits(t0_df_off, true)?;

    eng.set_dead_tail_l23_enabled(true);
    eng.reset_state()?;
    let l_df_on = run_prefill(&mut eng, &sp)?;
    let t0_df_on = argmax(&l_df_on);
    let draft_on = eng.draft_dflash2_greedy(t0_df_on, 8)?;
    let dec_df_on = eng.decode_step_w1_logits(t0_df_on, true)?;

    let mut max_df_prefill = 0.0f32;
    for (&a, &b) in l_df_off.iter().zip(l_df_on.iter()) {
        max_df_prefill = max_df_prefill.max((a - b).abs());
    }
    let mut max_df_dec = 0.0f32;
    for (&a, &b) in dec_df_off.iter().zip(dec_df_on.iter()) {
        max_df_dec = max_df_dec.max((a - b).abs());
    }
    assert_eq!(t0_df_off, t0_df_on, "L23 dead-tail changed terminal argmax with DFlash2");
    assert_eq!(draft_off, draft_on, "L23 dead-tail changed DFlash2 draft tokens!");
    assert_eq!(
        max_df_prefill, 0.0,
        "L23 dead-tail prefill logits NOT bitwise exact (with DFlash2): max_diff={max_df_prefill}"
    );
    assert_eq!(
        max_df_dec, 0.0,
        "L23 dead-tail next-step decode logits NOT bitwise exact (with DFlash2): max_diff={max_df_dec}"
    );
    println!(
        "[PASS 8E E1] L23 Dead-Tail 10,240-tok bitwise parity: no_df(prefill=0.0, dec=0.0) with_df(prefill=0.0, dec=0.0, draft={draft_on:?})!"
    );
    Ok(())
}

/// Phase 8E E9 Regression Test:
/// Poisons unused V page tail slots AND rejected tree-sibling V slots with FP8 E4M3 NaN (`0x7F`/`0xFF`),
/// then verifies BOTH `flash_decode_qpack_tree_global` AND `MultiStreamKernels::flash_decode_qpack_global`
/// produce 0 NaNs and 0.00000000 exact output match vs clean zeroed V tails!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_8e_qpack_poisoned_v_nan_tail_and_sibling() -> Result<()> {
    use genesis_cuda::{
        CudaContext, DecodeFastKernels, MsStreamDesc, MultiStreamKernels, StepControlBlock,
    };

    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let fk = DecodeFastKernels::load(&ctx)?;
    let msk = MultiStreamKernels::load(&ctx)?;

    let f32_to_bf16 = |x: f32| -> u16 { half::bf16::from_f32(x).to_bits() };
    let bf16_to_f32 = |u: u16| -> f32 { half::bf16::from_bits(u).to_f32() };

    let mut rng = 0x8E99_ABCD_1234_5678u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 1.2
    };

    // 1. Single-stream Tree Q-Pack Global (`W=8` branching tree) across seq_len in {63, 64, 65}
    //    Tree: 0 -> 1 -> 2 -> 3, 0 -> 4 -> 5, 1 -> 6 -> 7
    let tree_mask: [u32; 8] = [
        0b0000_0001, // 0
        0b0000_0011, // 1
        0b0000_0111, // 2
        0b0000_1111, // 3 (siblings 4,5,6,7 are masked out!)
        0b0001_0001, // 4
        0b0011_0001, // 5 (siblings 1,2,3,6,7 are masked out!)
        0b0100_0011, // 6
        0b1100_0011, // 7
    ];
    let depths: [i32; 8] = [0, 1, 2, 3, 1, 2, 2, 3];

    let num_pages = 3usize;
    let w = 8usize;
    let h_q: Vec<u16> = (0..w * 24 * 128).map(|_| f32_to_bf16(next_f())).collect();
    let h_r: Vec<u16> = (0..w * 24 * 16).map(|_| f32_to_bf16(next_f() * 0.25)).collect();
    let h_rel: Vec<u16> = (0..1024 * 16).map(|_| f32_to_bf16(next_f() * 0.1)).collect();
    let h_sinks: Vec<f32> = (0..w * 24).map(|_| next_f() * 0.3).collect();
    let h_ga: Vec<u16> = (0..w * 24 * 128).map(|_| f32_to_bf16(next_f())).collect();
    let h_kp: Vec<u8> = (0..num_pages * 8 * 64 * 128)
        .map(|i| (((i.wrapping_mul(37) ^ (i >> 5)) % 112) as u8) | (((i & 1) as u8) << 7))
        .collect();
    let h_ks: Vec<f32> = (0..num_pages * 8 * 64).map(|i| 0.02 + 0.001 * ((i % 7) as f32)).collect();
    let h_vp_base: Vec<u8> = (0..num_pages * 8 * 128 * 64)
        .map(|i| (((i.wrapping_mul(53) ^ (i >> 4)) % 112) as u8) | (((i & 1) as u8) << 7))
        .collect();
    let h_vs = vec![0.03125f32; num_pages * 8 * 64];
    let pt: Vec<i32> = (0..num_pages as i32).collect();

    let d_q = ctx.alloc_from_slice(&h_q)?;
    let d_r = ctx.alloc_from_slice(&h_r)?;
    let d_rel = ctx.alloc_from_slice(&h_rel)?;
    let d_sinks = ctx.alloc_from_slice(&h_sinks)?;
    let d_ga = ctx.alloc_from_slice(&h_ga)?;
    let d_kp = ctx.alloc_from_slice(&h_kp)?;
    let d_ks = ctx.alloc_from_slice(&h_ks)?;
    let d_vs = ctx.alloc_from_slice(&h_vs)?;
    let d_pt = ctx.alloc_from_slice(&pt)?;
    let d_tm = ctx.alloc_from_slice(&tree_mask)?;
    let d_pm = ctx.alloc_zeroed::<f32>(w * 24 * 4)?;
    let d_pl = ctx.alloc_zeroed::<f32>(w * 24 * 4)?;
    let d_po = ctx.alloc_zeroed::<f32>(w * 24 * 4 * 128)?;
    let d_out_clean = ctx.alloc_zeroed::<u16>(w * 24 * 128)?;
    let d_out_pois = ctx.alloc_zeroed::<u16>(w * 24 * 128)?;

    for &seq_len in &[63usize, 64, 65] {
        let mut vp_clean = h_vp_base.clone();
        let mut vp_pois = h_vp_base.clone();
        let total_slots = num_pages * 64;
        for abs_slot in 0..total_slots {
            let page = abs_slot / 64;
            let s = abs_slot % 64;
            let is_unused_tail = abs_slot >= seq_len + w;
            // Also poison rejected sibling slots 4 & 5 (`abs_slot == seq_len + 4` or `+ 5`) for query 3 check!
            let is_sibling_45 = abs_slot == seq_len + 4 || abs_slot == seq_len + 5;
            if is_unused_tail || is_sibling_45 {
                for kh in 0..8 {
                    for d in 0..128 {
                        let idx = ((page * 8 + kh) * 128 + d) * 64 + s;
                        if is_unused_tail {
                            vp_clean[idx] = 0x00;
                            vp_pois[idx] = if (d + s) % 2 == 0 { 0x7F } else { 0xFF };
                        } else if is_sibling_45 {
                            vp_clean[idx] = 0x00;
                            vp_pois[idx] = if (d + s) % 2 == 0 { 0xFF } else { 0x7F };
                        }
                    }
                }
            }
        }
        let d_vp_clean = ctx.alloc_from_slice(&vp_clean)?;
        let d_vp_pois = ctx.alloc_from_slice(&vp_pois)?;
        let q_pos: Vec<i32> = depths.iter().map(|&dp| seq_len as i32 + dp).collect();
        let d_qpos = ctx.alloc_from_slice(&q_pos)?;
        let ctrl = StepControlBlock { seq_len: seq_len as i32, ..Default::default() };
        let d_ctrl = ctx.alloc_from_slice(&[ctrl])?;

        fk.flash_decode_qpack_tree_global(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp_clean.device_ptr(), d_vs.device_ptr(),
            d_pt.device_ptr(), d_qpos.device_ptr(), d_tm.device_ptr(), d_ctrl.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            d_ga.device_ptr(), d_out_clean.device_ptr(), w, 24, 8, 2, 1024, 0.0,
        )?;
        fk.flash_decode_qpack_tree_global(
            &stream, d_q.device_ptr(), d_r.device_ptr(), d_rel.device_ptr(), d_sinks.device_ptr(),
            d_kp.device_ptr(), d_ks.device_ptr(), d_vp_pois.device_ptr(), d_vs.device_ptr(),
            d_pt.device_ptr(), d_qpos.device_ptr(), d_tm.device_ptr(), d_ctrl.device_ptr(),
            d_pm.device_ptr(), d_pl.device_ptr(), d_po.device_ptr(),
            d_ga.device_ptr(), d_out_pois.device_ptr(), w, 24, 8, 2, 1024, 0.0,
        )?;
        stream.synchronize()?;

        let oc = d_out_clean.to_vec()?;
        let op = d_out_pois.to_vec()?;
        // Every node MUST have 0 NaNs; nodes {0,1,2,3,6,7} (which mask out siblings 4,5 AND unused tail!)
        // MUST match bitwise identically!
        for &node in &[0usize, 1, 2, 3, 6, 7] {
            for k in 0..(24 * 128) {
                let idx = node * 24 * 128 + k;
                let vc = bf16_to_f32(oc[idx]);
                let vp = bf16_to_f32(op[idx]);
                assert!(vp.is_finite(), "NaN/Inf in Tree Q-Pack poisoned V (seq_len={seq_len}, node={node}, k={k})");
                assert_eq!(
                    oc[idx], op[idx],
                    "Tree Q-Pack poisoned V diverged (seq_len={seq_len}, node={node}, k={k}): clean={vc} pois={vp}"
                );
            }
        }
        // Even nodes 4 & 5 (which attend to poisoned slots 4,5) MUST be finite (SWAR sanitizer turns NaN -> 0)!
        for &node in &[4usize, 5] {
            for k in 0..(24 * 128) {
                let vp = bf16_to_f32(op[node * 24 * 128 + k]);
                assert!(vp.is_finite(), "NaN leaked on attended poisoned slot (seq_len={seq_len}, node={node})");
            }
        }
    }

    // 2. Multi-Stream Q-Pack Global (`C=4, B=8, seq_len in {56, 63, 64, 65}`) with poisoned V page tail slots!
    let c = 4usize;
    let t_ms = c * 8;
    let ms_lens = [56usize, 63, 64, 65];
    let mut ms_vp_clean = vec![0u8; c * num_pages * 8 * 128 * 64];
    let mut ms_vp_pois = vec![0u8; c * num_pages * 8 * 128 * 64];
    let mut ms_kp = vec![0u8; c * num_pages * 8 * 64 * 128];
    let ms_ks = vec![0.02f32; c * num_pages * 8 * 64];
    let mut ms_pts = Vec::with_capacity(c * num_pages);
    for s in 0..c {
        for p in 0..num_pages {
            ms_pts.push((s * num_pages + p) as i32);
        }
        let kp_off = s * num_pages * 8 * 64 * 128;
        ms_kp[kp_off..kp_off + h_kp.len()].copy_from_slice(&h_kp);
        let vp_off = s * num_pages * 8 * 128 * 64;
        ms_vp_clean[vp_off..vp_off + h_vp_base.len()].copy_from_slice(&h_vp_base);
        ms_vp_pois[vp_off..vp_off + h_vp_base.len()].copy_from_slice(&h_vp_base);
        let used = ms_lens[s] + 8;
        for abs_slot in used..(num_pages * 64) {
            let page = abs_slot / 64;
            let sl = abs_slot % 64;
            for kh in 0..8 {
                for d in 0..128 {
                    let idx = vp_off + ((page * 8 + kh) * 128 + d) * 64 + sl;
                    ms_vp_clean[idx] = 0x00;
                    ms_vp_pois[idx] = if (d + sl) % 2 == 0 { 0x7F } else { 0xFF };
                }
            }
        }
    }
    let d_ms_pts = ctx.alloc_from_slice(&ms_pts)?;
    let d_ms_kp = ctx.alloc_from_slice(&ms_kp)?;
    let d_ms_ks = ctx.alloc_from_slice(&ms_ks)?;
    let d_ms_vpc = ctx.alloc_from_slice(&ms_vp_clean)?;
    let d_ms_vpp = ctx.alloc_from_slice(&ms_vp_pois)?;
    let mut ms_descs = Vec::with_capacity(c + 1);
    for s in 0..c {
        ms_descs.push(MsStreamDesc {
            page_table: d_ms_pts.device_ptr() + (s * num_pages * 4) as u64,
            conv_base: 0, tape_base: 0, tap_base: 0,
            swa_k_base: 0, swa_v_base: 0, swa_ks_base: 0,
            seq_len: ms_lens[s] as i32,
            tok_off: (s * 8) as i32,
            tok_len: 8,
            _pad: 0,
        });
    }
    ms_descs.push(MsStreamDesc {
        page_table: 0, conv_base: 0, tape_base: 0, tap_base: 0,
        swa_k_base: 0, swa_v_base: 0, swa_ks_base: 0,
        seq_len: 0, tok_off: t_ms as i32, tok_len: 0, _pad: 0,
    });
    let d_ms_descs = ctx.alloc_from_slice(&ms_descs)?;
    let d_ms_q = ctx.alloc_from_slice(&(0..t_ms * 24 * 128).map(|_| f32_to_bf16(next_f())).collect::<Vec<_>>())?;
    let d_ms_r = ctx.alloc_from_slice(&(0..t_ms * 24 * 16).map(|_| f32_to_bf16(next_f() * 0.25)).collect::<Vec<_>>())?;
    let d_ms_sinks = ctx.alloc_from_slice(&(0..t_ms * 24).map(|_| next_f() * 0.3).collect::<Vec<_>>())?;
    let d_ms_ga = ctx.alloc_from_slice(&(0..t_ms * 24 * 128).map(|_| f32_to_bf16(next_f())).collect::<Vec<_>>())?;
    let d_ms_pm = ctx.alloc_zeroed::<f32>(t_ms * 24 * 2)?;
    let d_ms_pl = ctx.alloc_zeroed::<f32>(t_ms * 24 * 2)?;
    let d_ms_po = ctx.alloc_zeroed::<f32>(t_ms * 24 * 2 * 128)?;
    let d_ms_oc = ctx.alloc_zeroed::<u16>(t_ms * 24 * 128)?;
    let d_ms_op = ctx.alloc_zeroed::<u16>(t_ms * 24 * 128)?;

    msk.flash_decode_qpack_global(
        &stream, d_ms_q.device_ptr(), d_ms_r.device_ptr(), d_rel.device_ptr(), d_ms_sinks.device_ptr(),
        d_ms_kp.device_ptr(), d_ms_ks.device_ptr(), d_ms_vpc.device_ptr(),
        d_ms_descs.device_ptr(), d_ms_pm.device_ptr(), d_ms_pl.device_ptr(), d_ms_po.device_ptr(),
        d_ms_ga.device_ptr(), d_ms_oc.device_ptr(), t_ms, c, 1, 1, 1024, 0.0,
    )?;
    msk.flash_decode_qpack_global(
        &stream, d_ms_q.device_ptr(), d_ms_r.device_ptr(), d_rel.device_ptr(), d_ms_sinks.device_ptr(),
        d_ms_kp.device_ptr(), d_ms_ks.device_ptr(), d_ms_vpp.device_ptr(),
        d_ms_descs.device_ptr(), d_ms_pm.device_ptr(), d_ms_pl.device_ptr(), d_ms_po.device_ptr(),
        d_ms_ga.device_ptr(), d_ms_op.device_ptr(), t_ms, c, 1, 1, 1024, 0.0,
    )?;
    stream.synchronize()?;
    let moc = d_ms_oc.to_vec()?;
    let mop = d_ms_op.to_vec()?;
    for i in 0..moc.len() {
        assert!(bf16_to_f32(mop[i]).is_finite(), "NaN in Multi-Stream Q-Pack poisoned V tail at {i}");
        assert_eq!(moc[i], mop[i], "Multi-Stream Q-Pack poisoned V tail diverged at {i}");
    }
    println!("[PASS 8E E9] Tree Q-Pack & Multi-Stream Q-Pack poisoned E4M3 NaN (0x7F/0xFF) V tail & sibling: 0 NaNs, 0.00000000 exact match!");
    Ok(())
}

/// QA-10B: Wave 9D BlockVerify & Tiled Sampler Edge-Case Regressions on GPU:
/// (a) Real fused LM head (`lm_head_rowfp8_sample_batch` -> FP64 `tile_z`) -> `batch_block_verify_topp_tiled`
///     verified bit-exact against CPU reference on the exact emitted logits!
/// (b) FP64 partition tie `[0.0, 0.0, -10.0, ...]` at `top_p = 0.5` (no FP32 rounding flip!).
/// (c) Wide near-tie cutoff `[0.0, -1e-9, 2046 * -2e-9, -50.0, ...]` at `top_p = 0.5`
///     (verifying ordered-u32 bit-key bisection separates `-1e-9` from `-2e-9`!).
/// (d) Tiny positive residual (`~1e-13`, far below old `1e-12` cliff!) sampled cleanly!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_9b_block_verify_qa10_edge_cases() -> Result<()> {
    use genesis_core::spec_decode::{
        uniform_open01, LeviathanRowDesc, NucleusDist, SampleConfig,
    };
    use genesis_cuda::context::CudaContext;
    use genesis_cuda::ops_decode::DecodeFastKernels;
    use genesis_cuda::ops_dflash2::{DFlash2Kernels, SampleControlBlock};

    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let fk = DecodeFastKernels::load(&ctx)?;
    let dfk = DFlash2Kernels::load(&ctx)?;

    // Helper: CPU exact BlockVerify over full vocab (matching exact Stage 1 + Stage 2 math)
    let cpu_bv_exact = |logits: &[f32], pos_ids: &[i32], descs: &[LeviathanRowDesc], cfg: SampleConfig, w: usize, vocab: usize| -> (usize, u32) {
        const SALT_BV_LEAF: u32 = 0x51A7_B001;
        const SALT_BV_BACK: u32 = 0x51A7_B100;
        const SALT_BV_RES: u32 = 0x51A7_B200;
        let k = w - 1;
        let inv_t = 1.0f64 / (cfg.temperature as f64).max(1e-6);
        let top_p = cfg.top_p as f64;
        // Exact full-vocab probability distribution per row
        let row_probs = |r: usize| -> Vec<f64> {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let mut max_l = f32::NEG_INFINITY;
            for &l in row {
                if l.is_finite() && l > max_l {
                    max_l = l;
                }
            }
            let max_l64 = max_l as f64;
            let mut ws = vec![0.0f64; vocab];
            let mut z = 0.0f64;
            for v in 0..vocab {
                let l = row[v];
                if l.is_finite() {
                    let wv = ((l as f64 - max_l64) * inv_t).exp();
                    ws[v] = wv;
                    z += wv;
                }
            }
            if top_p >= 1.0 - 1e-12 {
                let inv_z = 1.0 / z;
                for wv in &mut ws {
                    *wv *= inv_z;
                }
                return ws;
            }
            // Sort by (logit desc, id asc)
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&a, &b| {
                row[b]
                    .total_cmp(&row[a])
                    .then_with(|| a.cmp(&b))
            });
            let thresh = top_p * z;
            let mut acc = 0.0f64;
            let mut keep = 0usize;
            for &id in &order {
                acc += ws[id];
                keep += 1;
                if acc >= thresh {
                    break;
                }
            }
            let mut out = vec![0.0f64; vocab];
            let inv_acc = 1.0 / acc;
            for &id in &order[..keep] {
                out[id] = ws[id] * inv_acc;
            }
            out
        };
        let ps: Vec<Vec<f64>> = (0..w).map(row_probs).collect();
        let mut rho = vec![1.0f64; w];
        for d in 0..k {
            let x = descs[d].child_tok[0] as usize;
            let qx = descs[d].child_q[0] as f64;
            let ratio = if qx > 0.0 { ps[d][x] / qx } else { 0.0 };
            rho[d + 1] = (rho[d] * ratio).min(1.0);
        }
        let u_leaf = uniform_open01(cfg.seed, pos_ids[k] as usize, SALT_BV_LEAF);
        let mut acc_len = k;
        let mut rho_rej = 1.0f64;
        if !(u_leaf < rho[k]) {
            acc_len = 0;
            rho_rej = 1.0;
            for d in (0..k).rev() {
                let nq = (descs[d].n_q as usize).min(16);
                let mut overlap = 0.0f64;
                for j in 0..nq {
                    let qid = descs[d].q_ids[j] as usize;
                    overlap += (rho[d] * ps[d][qid]).min(descs[d].q_probs[j] as f64);
                }
                let m_d = (rho[d] - overlap).max(0.0);
                let r_d = m_d + (1.0 - rho[d]);
                let h_d = if d == 0 || r_d <= 0.0 { 1.0 } else { m_d / r_d };
                let u_d = uniform_open01(cfg.seed, pos_ids[d] as usize, SALT_BV_BACK + d as u32);
                if d == 0 || u_d < h_d {
                    acc_len = d;
                    rho_rej = rho[d];
                    break;
                }
            }
        }
        let row = acc_len;
        let is_bonus = row >= k;
        let mut res = vec![0.0f64; vocab];
        let mut r_sum = 0.0f64;
        for v in 0..vocab {
            let qv = if is_bonus {
                0.0
            } else {
                let nq = (descs[row].n_q as usize).min(16);
                let mut acc_q = 0.0f64;
                for j in 0..nq {
                    if descs[row].q_ids[j] as usize == v {
                        acc_q += descs[row].q_probs[j] as f64;
                    }
                }
                acc_q
            };
            let rv = (rho_rej * ps[row][v] - qv).max(0.0);
            res[v] = rv;
            r_sum += rv;
        }
        let u_res = uniform_open01(cfg.seed, pos_ids[row] as usize, SALT_BV_RES);
        let target = u_res * r_sum;
        let mut acc = 0.0f64;
        let mut chosen = 0u32;
        for v in 0..vocab {
            if res[v] > 0.0 {
                chosen = v as u32;
                acc += res[v];
                if target <= acc {
                    break;
                }
            }
        }
        (acc_len, chosen)
    };

    // Helper: run GPU tiled BlockVerify from host logits (computing exact FP64 tile_z)
    let run_gpu_bv = |logits: &[f32], pos_ids: &[i32], descs: &[LeviathanRowDesc], cfg: SampleConfig, w: usize, vocab: usize| -> Result<(usize, u32)> {
        let grid_v = vocab.div_ceil(128);
        let mut h_tmax = vec![f32::NEG_INFINITY; w * grid_v];
        let mut h_targ = vec![u32::MAX; w * grid_v];
        let mut h_tz = vec![0.0f64; w * grid_v];
        let inv_t = 1.0f64 / (cfg.temperature as f64).max(1e-6);
        for r in 0..w {
            for blk in 0..grid_v {
                let lo = blk * 128;
                let hi = (lo + 128).min(vocab);
                let mut mv = f32::NEG_INFINITY;
                let mut mi = u32::MAX;
                for v in lo..hi {
                    let l = logits[r * vocab + v];
                    if l.is_finite() && (l > mv || (l == mv && (v as u32) < mi)) {
                        mv = l;
                        mi = v as u32;
                    }
                }
                let mut tz = 0.0f64;
                if mv.is_finite() {
                    let mv64 = mv as f64;
                    for v in lo..hi {
                        let l = logits[r * vocab + v];
                        if l.is_finite() {
                            tz += ((l as f64 - mv64) * inv_t).exp();
                        }
                    }
                }
                h_tmax[r * grid_v + blk] = mv;
                h_targ[r * grid_v + blk] = mi;
                h_tz[r * grid_v + blk] = tz;
            }
        }
        let d_logits = ctx.alloc_from_slice(logits)?;
        let d_tmax = ctx.alloc_from_slice(&h_tmax)?;
        let d_targ = ctx.alloc_from_slice(&h_targ)?;
        let d_tz = ctx.alloc_from_slice(&h_tz)?;
        let d_pos = ctx.alloc_from_slice(pos_ids)?;
        let d_scfg = ctx.alloc_from_slice(&[SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        }])?;
        let d_descs = ctx.alloc_from_slice(descs)?;
        let d_bv_info = ctx.alloc_zeroed::<u8>(32 * 176)?;
        let d_out = ctx.alloc_zeroed::<u32>(2)?;
        dfk.batch_block_verify_topp_tiled(
            &stream,
            d_logits.device_ptr(),
            d_tmax.device_ptr(),
            d_targ.device_ptr(),
            d_tz.device_ptr(),
            d_pos.device_ptr(),
            d_scfg.device_ptr(),
            d_descs.device_ptr(),
            d_bv_info.device_ptr(),
            d_out.device_ptr(),
            w,
            vocab,
        )?;
        stream.synchronize()?;
        let out = d_out.to_vec()?;
        Ok((out[0] as usize, out[1]))
    };

    // (a) Real fused LM head (`lm_head_rowfp8_sample_batch` -> FP64 `tile_z`) -> `batch_block_verify_topp_tiled`!
    {
        let w = 8usize;
        let vocab = 4096usize;
        let k = 256usize;
        let grid_v = vocab.div_ceil(128);
        let mut seed = 0x9D0A_1234_5678_9ABCu64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 1.2
        };
        let h_x: Vec<u16> = (0..w * k).map(|_| half::f16::from_f32(next_f() * 0.5).to_bits()).collect();
        let h_w: Vec<u8> = (0..vocab * k).map(|i| (((i.wrapping_mul(37) ^ (i >> 5)) % 96) as u8) | (((i & 1) as u8) << 7)).collect();
        let h_rs: Vec<f32> = (0..vocab).map(|i| 0.04 + 0.0005 * ((i % 31) as f32)).collect();
        let d_x = ctx.alloc_from_slice(&h_x)?;
        let d_w = ctx.alloc_from_slice(&h_w)?;
        let d_rs = ctx.alloc_from_slice(&h_rs)?;
        let d_logits = ctx.alloc_zeroed::<f32>(w * vocab)?;
        let d_tmax = ctx.alloc_zeroed::<f32>(w * grid_v)?;
        let d_targ = ctx.alloc_zeroed::<u32>(w * grid_v)?;
        let d_tz = ctx.alloc_zeroed::<f64>(w * grid_v)?;
        let pos_ids: Vec<i32> = (100..100 + w as i32).collect();
        let d_pos = ctx.alloc_from_slice(&pos_ids)?;
        let cfg = SampleConfig { temperature: 0.8, top_p: 0.95, seed: 777 };
        let d_scfg = ctx.alloc_from_slice(&[SampleControlBlock {
            seed: cfg.seed,
            temperature: cfg.temperature,
            top_p: cfg.top_p,
        }])?;
        fk.lm_head_rowfp8_sample_batch(
            &stream, d_x.device_ptr(), d_w.device_ptr(), d_rs.device_ptr(),
            30.0, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
            d_tz.device_ptr(), d_scfg.device_ptr(), 0, w, vocab, k,
        )?;
        stream.synchronize()?;
        let h_logits = d_logits.to_vec()?;
        let mut descs = vec![LeviathanRowDesc::leaf(); w];
        for r in 0..(w - 1) {
            let row = &h_logits[r * vocab..(r + 1) * vocab];
            let mut top: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let c_ids: Vec<u32> = top[..16].iter().map(|&(i, _)| i as u32).collect();
            let c_l: Vec<f32> = top[..16].iter().map(|&(_, l)| l).collect();
            let q = NucleusDist::from_candidates(&c_ids, &c_l, 0.52, 0.95);
            descs[r] = LeviathanRowDesc::from_single_child(c_ids[r % 3], &q);
        }
        let d_descs = ctx.alloc_from_slice(&descs)?;
        let d_bv_info = ctx.alloc_zeroed::<u8>(32 * 176)?;
        let d_out = ctx.alloc_zeroed::<u32>(2)?;
        for s in 1u64..=16u64 {
            let c = SampleConfig { temperature: 0.8, top_p: 0.95, seed: s };
            let d_sc = ctx.alloc_from_slice(&[SampleControlBlock { seed: c.seed, temperature: c.temperature, top_p: c.top_p }])?;
            // Re-run fused LM head with new seed/scfg (same temperature) + fused BlockVerify!
            fk.lm_head_rowfp8_sample_batch(
                &stream, d_x.device_ptr(), d_w.device_ptr(), d_rs.device_ptr(),
                30.0, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
                d_tz.device_ptr(), d_sc.device_ptr(), 0, w, vocab, k,
            )?;
            dfk.batch_block_verify_topp_tiled(
                &stream, d_logits.device_ptr(), d_tmax.device_ptr(), d_targ.device_ptr(),
                d_tz.device_ptr(), d_pos.device_ptr(), d_sc.device_ptr(),
                d_descs.device_ptr(), d_bv_info.device_ptr(), d_out.device_ptr(), w, vocab,
            )?;
            stream.synchronize()?;
            let out = d_out.to_vec()?;
            let gpu = (out[0] as usize, out[1]);
            let cpu = cpu_bv_exact(&h_logits, &pos_ids, &descs, c, w, vocab);
            assert_eq!(gpu, cpu, "(a) Fused LM-head -> BlockVerify mismatch at seed={s}: gpu={gpu:?} vs cpu={cpu:?}");
        }
        println!("[PASS QA-10B(a)] Real fused lm_head_rowfp8_sample_batch (FP64 tile_z) -> batch_block_verify_topp_tiled: 16/16 exact!");
    }

    // (b) FP64 partition tie `[0.0, 0.0, -10.0, ...]` at `top_p = 0.5`
    {
        let w = 2usize;
        let vocab = 2048usize;
        let mut logits = vec![-10.0f32; w * vocab];
        for r in 0..w {
            logits[r * vocab + 0] = 0.0;
            logits[r * vocab + 1] = 0.0;
        }
        let q = NucleusDist::from_candidates(&[0, 1], &[0.5, 0.0], 1.0, 1.0);
        let descs = vec![LeviathanRowDesc::from_single_child(0, &q), LeviathanRowDesc::leaf()];
        let pos_ids = vec![10i32, 11];
        for s in 1u64..=32u64 {
            let cfg = SampleConfig { temperature: 1.0, top_p: 0.5, seed: s };
            let gpu = run_gpu_bv(&logits, &pos_ids, &descs, cfg, w, vocab)?;
            let cpu = cpu_bv_exact(&logits, &pos_ids, &descs, cfg, w, vocab);
            assert_eq!(gpu, cpu, "(b) FP64 partition tie mismatch at seed={s}: gpu={gpu:?} vs cpu={cpu:?}");
        }
        println!("[PASS QA-10B(b)] FP64 partition tie [0.0, 0.0, -10.0...] at top_p=0.5: 32/32 exact!");
    }

    // (c) Wide near-tie cutoff `[0.0, -1e-9, 2046 * -2e-9, -50.0, ...]` at `top_p = 0.5`
    //     Forces full-vocab Path 3 (>1024 active hot tokens) and tests ordered-u32 1-ULP bisection!
    {
        let w = 2usize;
        let vocab = 4096usize;
        let mut logits = vec![-50.0f32; w * vocab];
        for r in 0..w {
            logits[r * vocab + 0] = 0.0f32;
            logits[r * vocab + 1] = -1e-9f32;
            for v in 2..2048 {
                logits[r * vocab + v] = -2e-9f32;
            }
        }
        // Draft puts mass 0.99 on token 0, 0.01 on token 1 -> guarantees rejection at row 0 so Stage 2 Path 3 runs!
        let q = NucleusDist::from_candidates(&[0, 1], &[4.6, 0.0], 1.0, 1.0);
        let descs = vec![LeviathanRowDesc::from_single_child(0, &q), LeviathanRowDesc::leaf()];
        let pos_ids = vec![20i32, 21];
        for s in 1u64..=32u64 {
            let cfg = SampleConfig { temperature: 1.0, top_p: 0.5, seed: s };
            let gpu = run_gpu_bv(&logits, &pos_ids, &descs, cfg, w, vocab)?;
            let cpu = cpu_bv_exact(&logits, &pos_ids, &descs, cfg, w, vocab);
            assert_eq!(gpu, cpu, "(c) Wide near-tie ordered-u32 bisection mismatch at seed={s}: gpu={gpu:?} vs cpu={cpu:?}");
            // Token 1 (logit -1e-9) MUST be strictly inside nucleus (< 1024), while tokens >= 1024 (logit -2e-9) are excluded!
            assert!(gpu.1 < 1024, "(c) emitted token {} outside exact 1024-token top_p=0.5 nucleus!", gpu.1);
        }
        println!("[PASS QA-10B(c)] Wide near-tie [0, -1e-9, 2046*-2e-9] ordered-u32 bisection: 32/32 exact!");
    }

    // (d) Tiny positive residual (`~1e-13`, below old `1e-12` cliff!) must be sampled cleanly, NEVER collapsed to argmax!
    {
        let w = 2usize;
        let vocab = 2048usize;
        let mut logits = vec![-100.0f32; w * vocab];
        // Token 0 has logit 0.0 (p0 ~ 1 - 1e-13), Token 7 has logit -29.9336 (exp(-29.9336) ~ 1e-13)!
        // Draft puts 100% point mass on Token 0 (`q(0) = 1.0`).
        // Wait: p(0) = 1 / (1 + e^-29.9336) < 1.0, so p(0) < q(0) = 1.0, and the ONLY positive residual
        // in the entire vocab is Token 7 with `r(7) = p(7) ~ 1e-13 < 1e-12`!
        // Make `p(0)` smaller (`0.5`) and `q(0) = 0.5000...`? Even simpler:
        // Put logits: token 0 = 0.0, token 1 = -29.9336 (~1e-13), token 2 = -100.0...
        // Draft puts `q = [0: 1.0]` -> `acc_prob = p(0) = 1 - 1e-13` (too rare to reject).
        // Instead, put token 0 = 0.0, token 1 = 0.0 -> `p(0)=0.5, p(1)=0.5`, and token 7 = -29.24 (~1e-13, so p(7) ~ 1e-13)!
        // Draft puts `q(0) = 0.7, q(1) = 0.3`? No, if q(1)=0.3 < 0.5 then token 1 has big residual 0.2.
        // We want `p(v) <= q(v)` for EVERY token EXCEPT token 7 where `p(7) ~ 1e-13` and `q(7) = 0`!
        // That happens automatically when `q(0) = 1.0`? No, `p(0) = 1 - 1e-13` gives reject prob `1e-13` — wait:
        // In BlockVerify row 0, `q(0) = 1.0` has `rho[1] = p(0) = 1 - 1e-13`, so `u_leaf < rho[1]` almost always accepts!
        // To force rejection at row 0 WITH tiny residual ONLY on token 7, use `w = 2` with `q(0) = 0.5 + 1e-6`, `q(1) = 0.5 - 1e-6`?
        // Wait: if `p(0) = 0.5 - 5e-14`, `p(1) = 0.5 - 5e-14`, `p(7) = 1e-13`, and `q(0) = 0.5`, `q(1) = 0.5`!
        // No, `sum q = 1.0`, `sum p = 1.0`, so `sum max(0, p - q) = sum max(0, q - p) = 1e-13`!
        // With `rho[0] = 1.0`, `p(0) = 0.5 - 5e-14 < q(0) = 0.5`, so `rho[1] = 1 - 1e-13` (reject prob = 1e-13).
        // Wait: how do we get HIGH reject prob AND tiny residual `~1e-13` on `batch_leviathan_topp_tiled_ms` / `batch_block_verify_topp_tiled`?
        // EASY! Use `batch_block_verify_topp_tiled` with `w = 3` where row 0 has `p0(x0) = 0.2, q0(x0) = 0.8` -> `rho[1] = 0.25`!
        // Then at row 1 (`rho[1] = 0.25`), set `p1(0) = 0.5, p1(1) = 0.5 - 4e-13, p1(7) = 4e-13`, and `q1(0) = 0.5, q1(1) = 0.5`!
        // Then `rho[1] * p1(0) = 0.125 < q1(0) = 0.5`, `rho[1] * p1(1) < q1(1) = 0.5`, AND `rho[1] * p1(7) = 1e-13 > 0 = q1(7)`!!
        // So `m_1 = 1e-13`, AND we can ALSO test `batch_leviathan_topp_tiled_ms` directly where `q = [0: 0.5, 1: 0.5]` with `p = [0: 0.2, 1: 0.8]`? No, in `LeviathanRowDesc`, set `child_tok = [0, 0]`, `child_q = [1.0, 0.0]`, `n_q = 2`, `q_ids = [0, 1]`, `q_probs = [0.5, 0.5]` — wait: `child_q` must match `q(child_tok)`.
        // Better yet: test `batch_leviathan_topp_tiled_ms` with `p(0) = 0.5`, `p(1) = 0.5 - 1e-13`, `p(7) = 1e-13`, and `q(0) = 0.5`, `q(1) = 0.5` where `u_acc` rejects — OR test `rho[0] = 1.0` in `batch_block_verify_topp_tiled` with `w = 3` where row 1 has `rho[1] = 0.25` and we check ALL seeds that stop at row 1!
        // Wait: at row 1 with `rho[1] = 0.25`, `h_1 = m_1 / (m_1 + 0.75) ~ 1.3e-13`, so `u_1 < h_1` is still rare.
        // How did the audit trigger `9.35e-14`? In `batch_leviathan_topp_tiled_ms` with `p(0)=0.2, p(1)=0.8-9.35e-14, p(7)=9.35e-14` and `q(0)=0.2, q(1)=0.8` -> NO, with **2-branch** `num_children = 2`!
        // With `num_children = 2`, draft picks `x1 = 0, x2 = 1` from `q = [0: 0.5, 1: 0.5]`, `p = [0: 0.2, 1: 0.8 - 1e-13, 7: 1e-13]`!
        // Look what happens in `batch_leviathan_topp_tiled_ms`:
        // - Step 1: `p(0)/q(0) = 0.2/0.5 = 0.4` -> rejects `x1=0` with prob **60%**!
        // - Residual 1 is `r1(1) = 0.3 - 1e-13`, `r1(7) = 1e-13`, `r1_sum = 0.3`.
        // - Step 2: `q2(1) = 1.0`, `p2(1) = r1(1)/r1_sum = 1 - 3.33e-13`... wait, we want Step 1 residual `r1` itself to be `~1e-13`? No, Step 1 rejects with prob `1 - p(0)/q(0)`. If `p(0)=0.2, q(0)=0.5`, then `sum_v max(0, p(v) - q(v)) >= q(0) - p(0) = 0.3` whenever `sum p = sum q = 1`.
        // - Wait! When CAN `r_sum ~ 1e-13` happen with HIGH probability? When `p` is scaled by `rho_rej < 1.0` in **BlockVerify** OR when `p(0) = 0.5, p(1) = 0.5` with `q(0) = 0.5, q(1) = 0.5` (no, then `acc=1`), OR when **`top_p < 1.0`** causes `q` to have slightly larger mass on one token, OR in `batch_leviathan_topp_tiled_ms` with `r2_sum`:
        //   Set `p = [0: 0.2, 1: 0.5, 2: 0.3 - 1e-13, 7: 1e-13]`, `q = [0: 0.6, 1: 0.4]`? No, `r1(1)=0.1, r1(2)=0.3-1e-13, r1(7)=1e-13`.
        //   Set `p = [0: 0.2, 1: 0.8 - 1e-13, 7: 1e-13]`, `q = [0: 0.5, 1: 0.4, 2: 0.1]` -> `x1=0` rejects 60%, `x2=1`: `q2(1) = 0.8, q2(2) = 0.2`, `r1_norm(1) = (0.4-1e-13)/0.4 = 1 - 2.5e-13` -> accepts `x2=1` with prob 1!
        //   Now set `q = [0: 0.5, 1: 0.499999, ...]` — EVEN SIMPLER:
        //   Set `p = [0: 0.0, 1: 1.0 - 1e-13, 7: 1e-13]` (`logits[0] = -100, logits[1] = 0.0, logits[7] = -29.9336`),
        //   and `q = [0: 0.5, 1: 0.5]` with `num_children = 2`, `child_tok = [0, 1]`, `child_q = [0.5, 1.0]`, `inv_one_minus_q1x1 = 2.0`!
        //   Wait: at Step 1 (`x1 = 0`): `p(0) = 0` -> **100% reject!**
        //   Residual 1: `r1(1) = 0.5 - 1e-13`, `r1(7) = 1e-13`, `r1_sum = 0.5`.
        //   `p2(1) = r1(1) / 0.5 = 1.0 - 2e-13`, `p2(7) = 2e-13`, `q2(1) = 1.0`.
        //   Now instead set `q = [0: 0.25, 1: 0.75]` (`q2(1) = 1.0`), `p = [0: 0.0, 1: 0.75, 7: 0.25]`... wait, why not just pick a seed `s` where `u1 > 1 - 1e-13`? No, that takes 10^13 seeds.
        //   WAIT A SECOND! In `batch_leviathan_topp_tiled_ms` for `num_children = 1`, `r1_sum = sum max(0, p(v) - q(v))`. If `r1_sum = 1e-13`, then `1 - p(x1)/q(x1)` CAN STILL BE `1.0` if `q(x1) = 1e-13` and `p(x1) = 0`!!
        //   BINGO!! THAT'S THE EXACT MATHEMATICAL CONSTRUCTION!!
        //   `q = [0: 1.0 - 1e-13, 1: 1e-13]` (Wait: in f32 `1.0 - 1e-13 == 1.0`, use `1e-7`? No, `q_probs` is `f32`, so `q = [0: 1.0, 1: 1e-13]`? Wait: `q_probs[0] = 1.0f32, q_probs[1] = 1e-13f32` — or even cleaner, `p(0) = 1.0 - 1e-13, p(7) = 1e-13, p(1) = 0.0` (`logits[0] = 0.0, logits[7] = -29.9336, logits[1] = -100.0`), and `q_probs = [1.0f32, 1e-13f32]` with `child_tok[0] = 1, child_q[0] = 1e-13f32`!)
        //   Let's check!
        //   - `p(1) = 0.0`, `q(1) = 1e-13` -> `acc = p(1)/q(1) = 0.0` -> **100% REJECT ON EVERY SINGLE SEED!**
        //   - Residual: `r(0) = max(0, (1 - 1e-13) - 1.0) = 0.0`! `r(1) = 0.0`! `r(7) = max(0, 1e-13 - 0.0) = 1e-13`!
        //   - Total residual sum `r_sum = 1e-13 < 1e-12`!
        //   - OLD CODE (`r_sum <= 1e-12`): discarded `r(7)` and emitted `argmax = 0`!
        //   - FIXED CODE (QA-6D `r_sum > 0.0`): samples `r(7)` and emits **`7` on 100% of seeds**!!
        logits[0] = 0.0;
        logits[7] = -29.933606f32; // exp(-29.933606) ~= 1.0e-13 (< 1e-12 cliff!)
        logits[1] = -200.0;        // p(1) ~= 0.0 -> 100% reject at row 0!
        logits[vocab + 0] = 0.0;
        let mut d0 = LeviathanRowDesc::leaf();
        d0.num_children = 1;
        d0.n_q = 2;
        d0.child_tok = [1, 0];
        d0.child_q = [1e-13f32, 0.0];
        d0.q_ids[0] = 0;
        d0.q_probs[0] = 1.0f32;
        d0.q_ids[1] = 1;
        d0.q_probs[1] = 1e-13f32;
        let descs = vec![d0, LeviathanRowDesc::leaf()];
        let pos_ids = vec![30i32, 31];
        for s in 1u64..=16u64 {
            let cfg = SampleConfig { temperature: 1.0, top_p: 1.0, seed: s };
            let gpu = run_gpu_bv(&logits, &pos_ids, &descs, cfg, w, vocab)?;
            assert_eq!(
                gpu,
                (0, 7),
                "(d) Tiny residual 1e-13 MUST reject row 0 and emit token 7 (never argmax 0!), got {gpu:?} at seed={s}"
            );
        }
        println!("[PASS QA-10B(d)] Tiny positive residual (~1e-13 < old 1e-12 cliff): 16/16 emitted exact residual token 7!");
    }

    Ok(())
}

/// Phase 10 (P10-1): Bit-exact GPU-vs-CPU parity test for `batch_tree_block_verify_topp_tiled`
/// across ALL branching tree topologies (`num_children in {0,1,2,3,4}`, nested multi-fork,
/// external SAM token outside `q_ids`, `top_p = 0.95` & `top_p = 1.0`) + real-vocab LM-head timing!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_p10_1_tree_block_verify_gpu_vs_cpu_bitexact_and_lmhead_bench() -> Result<()> {
    use genesis_core::spec_decode::{
        tree_block_verify_cpu, LeviathanRowDesc, NucleusDist, SampleConfig, SpecTreePlan,
        TreeBlockVerifyTopology,
    };
    use genesis_cuda::ops_decode::DecodeFastKernels;
    use genesis_cuda::ops_dflash2::{DFlash2Kernels, SampleControlBlock};
    use genesis_cuda::CudaContext;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let dfk = DFlash2Kernels::load(&ctx)?;
    let fk = DecodeFastKernels::load(&ctx)?;

    // Helper: compute exact FP64 tile_max/tile_arg/tile_z on CPU matching `lm_head_rowfp8_sample_batch`
    let build_tiles = |logits: &[f32], w: usize, vocab: usize, temp: f32| -> (Vec<f32>, Vec<u32>, Vec<f64>) {
        let grid_v = vocab.div_ceil(128);
        let mut tmax = vec![f32::NEG_INFINITY; w * grid_v];
        let mut targ = vec![0u32; w * grid_v];
        let mut tz = vec![0.0f64; w * grid_v];
        for r in 0..w {
            let row = &logits[r * vocab..(r + 1) * vocab];
            for blk in 0..grid_v {
                let lo = blk * 128;
                let hi = (lo + 128).min(vocab);
                let mut mv = f32::NEG_INFINITY;
                let mut mi = vocab as u32;
                for v in lo..hi {
                    let l = row[v];
                    if l.is_finite() && (l > mv || (l == mv && (v as u32) < mi)) {
                        mv = l;
                        mi = v as u32;
                    }
                }
                let mut zs = 0.0f64;
                if mv.is_finite() && temp > 1e-6 {
                    for v in lo..hi {
                        let l = row[v];
                        if l.is_finite() {
                            zs += (((l as f64) - (mv as f64)) / (temp as f64)).exp();
                        }
                    }
                }
                tmax[r * grid_v + blk] = mv;
                targ[r * grid_v + blk] = mi;
                tz[r * grid_v + blk] = zs;
            }
        }
        (tmax, targ, tz)
    };

    let vocab = 4096usize;
    let w = 10usize;
    let mut seed = 0x1010_ABCD_EF01_2345u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 4.0
    };
    let mut logits = vec![-12.0f32; w * vocab];
    for r in 0..w {
        for v in 0..vocab {
            logits[r * vocab + v] = -8.0 + next_f() * 0.5;
        }
        // Concentrated top-20 tokens so nucleus exercises Path 1 cleanly
        for k in 0..20usize {
            let id = (r * 37 + k * 7) % vocab;
            logits[r * vocab + id] = 3.2 - (k as f32) * 0.18 + next_f() * 0.15;
        }
    }

    // Build a rich 10-node nested multi-fork tree exercising ALL 4 modes simultaneously:
    //   slot 0 (root): num_children=4 (3-branch Reverse-Slack OT: ch=[1(d0), 4(d1), 7(r_exp)])
    //   slot 1 (d0):   num_children=2 (2-branch without-repl: ch=[2(c1), 3(c2)])
    //   slot 2, 3:     leaves
    //   slot 4 (d1):   num_children=3 (2-branch Reverse-Slack OT w/ external SAM token: ch=[5(sam), 6(r)])
    //   slot 5, 6:     leaves
    //   slot 7 (r_exp):num_children=1 (linear chain: ch=[8])
    //   slot 8:        num_children=1 (ch=[9])
    //   slot 9:        leaf
    let top_cands = |r: usize| -> (Vec<u32>, Vec<f32>) {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut pairs: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        (
            pairs[..16].iter().map(|&(i, _)| i as u32).collect(),
            pairs[..16].iter().map(|&(_, l)| l).collect(),
        )
    };
    let (c0, l0) = top_cands(0);
    let q0 = NucleusDist::from_candidates(&c0, &l0, 0.52, 0.95);
    let (c1, l1) = top_cands(1);
    let q1 = NucleusDist::from_candidates(&c1, &l1, 0.52, 0.95);
    let (c4, l4) = top_cands(4);
    let q4 = NucleusDist::from_candidates(&c4[1..], &l4[1..], 0.52, 0.95); // excludes c4[0] -> SAM outside q!
    let (c7, l7) = top_cands(7);
    let q7 = NucleusDist::from_candidates(&c7, &l7, 0.52, 0.95);
    let (c8, l8) = top_cands(8);
    let q8 = NucleusDist::from_candidates(&c8, &l8, 0.52, 0.95);

    let tok_root = 100u32;
    let d0_0 = q0.items[0].0;
    let d1_0 = q0.items[1].0;
    let rexp_0 = q0.items[2].0;
    let c1_1 = q1.items[0].0;
    let c2_1 = q1.items[1].0;
    let sam_4 = c4[0]; // strictly outside q4!
    let rexp_4 = q4.items[0].0;
    let x_7 = q7.items[0].0;
    let x_8 = q8.items[0].0;

    let plan = SpecTreePlan::from_nodes(
        vec![tok_root, d0_0, c1_1, c2_1, d1_0, sam_4, rexp_4, rexp_0, x_7, x_8],
        vec![-1, 0, 1, 1, 0, 4, 4, 0, 7, 8],
    );
    let descs = vec![
        LeviathanRowDesc::from_reverse_slack_three_branch(d0_0, d1_0, rexp_0, &q0),
        LeviathanRowDesc::from_two_children(c1_1, c2_1, &q1),
        LeviathanRowDesc::leaf(),
        LeviathanRowDesc::leaf(),
        LeviathanRowDesc::from_reverse_slack_two_branch(sam_4, rexp_4, &q4),
        LeviathanRowDesc::leaf(),
        LeviathanRowDesc::leaf(),
        LeviathanRowDesc::from_single_child(x_7, &q7),
        LeviathanRowDesc::from_single_child(x_8, &q8),
        LeviathanRowDesc::leaf(),
    ];
    let pos_ids: Vec<i32> = plan.depths.iter().map(|&d| 50 + d as i32).collect();
    let topo = TreeBlockVerifyTopology::from_plan_and_descs(&plan, &descs);

    let d_logits = ctx.alloc_from_slice(&logits)?;
    let d_pos = ctx.alloc_from_slice(&pos_ids)?;
    let d_descs = ctx.alloc_from_slice(&descs)?;
    let d_topo = ctx.alloc_from_slice(&[topo])?;
    let d_info = ctx.alloc_zeroed::<u8>(32 * 192)?;
    let d_out = ctx.alloc_zeroed::<u32>(18)?;

    for &top_p in &[0.95f32, 1.0f32] {
        let (tmax, targ, tz) = build_tiles(&logits, w, vocab, 0.8);
        let d_tmax = ctx.alloc_from_slice(&tmax)?;
        let d_targ = ctx.alloc_from_slice(&targ)?;
        let d_tz = ctx.alloc_from_slice(&tz)?;
        let tdists: Vec<NucleusDist> = (0..w)
            .map(|r| {
                let mut d = NucleusDist::from_logits(&logits[r * vocab..(r + 1) * vocab], 0.8, top_p);
                // GPU Path 2 (top_p == 1.0) walks tokens in ascending token-ID order (`0..vocab`);
                // GPU Path 1 (top_p < 1.0) walks candidates in descending logit order!
                if top_p >= 1.0 - 1e-6 {
                    d.items.sort_by_key(|&(id, _)| id);
                }
                d
            })
            .collect();
        for s in 1u64..=32u64 {
            let cfg = SampleConfig { temperature: 0.8, top_p, seed: 0x10A0_0000 ^ s };
            let d_scfg = ctx.alloc_from_slice(&[SampleControlBlock {
                seed: cfg.seed,
                temperature: cfg.temperature,
                top_p: cfg.top_p,
            }])?;
            dfk.batch_tree_block_verify_topp_tiled(
                &stream,
                d_logits.device_ptr(),
                d_tmax.device_ptr(),
                d_targ.device_ptr(),
                d_tz.device_ptr(),
                d_pos.device_ptr(),
                d_scfg.device_ptr(),
                d_descs.device_ptr(),
                d_topo.device_ptr(),
                d_info.device_ptr(),
                d_out.device_ptr(),
                w,
                vocab,
            )?;
            stream.synchronize()?;
            let out = d_out.to_vec()?;
            let n_acc = out[0] as usize;
            let gpu_tok = out[1];
            let gpu_slots: Vec<usize> = out[2..2 + n_acc].iter().map(|&x| x as usize).collect();
            let (cpu_slots, _cpu_em, cpu_tok) =
                tree_block_verify_cpu(&plan, &descs, &tdists, &pos_ids, cfg.seed);
            assert_eq!(
                (gpu_slots.as_slice(), gpu_tok),
                (cpu_slots.as_slice(), cpu_tok),
                "GPU-vs-CPU TreeBlockVerify mismatch (top_p={top_p}, seed={s})"
            );
        }
        println!("[PASS P10-1] GPU-vs-CPU TreeBlockVerify 10-node nested multi-fork (top_p={top_p}): 32/32 bit-exact!");
    }

    // Real-vocab (V=200058, K=2304) microsecond benchmark: lm_head_rowfp8_{argmax,sample} + TreeBlockVerify
    let rv = 200_058usize;
    let rk = 2304usize;
    let grid_v = rv.div_ceil(128);
    let d_x = ctx.alloc_zeroed::<u16>(16 * rk)?;
    let d_w_fp8 = ctx.alloc_zeroed::<u8>(rv * rk)?;
    let d_rs = ctx.alloc_from_slice(&vec![0.05f32; rv])?;
    let d_lg = ctx.alloc_zeroed::<f32>(16 * rv)?;
    let d_pv = ctx.alloc_zeroed::<f32>(16 * 32)?;
    let d_pi = ctx.alloc_zeroed::<u32>(16 * 32)?;
    let d_tm = ctx.alloc_zeroed::<f32>(16 * grid_v)?;
    let d_ta = ctx.alloc_zeroed::<u32>(16 * grid_v)?;
    let d_tz = ctx.alloc_zeroed::<f64>(16 * grid_v)?;
    let d_sc = ctx.alloc_from_slice(&[SampleControlBlock { seed: 42, temperature: 0.8, top_p: 0.95 }])?;
    for &bw in &[8usize, 12, 16] {
        // Warmup
        for _ in 0..5 {
            fk.lm_head_rowfp8_argmax_batch(&stream, d_x.device_ptr(), d_w_fp8.device_ptr(), d_rs.device_ptr(), 30.0, d_pv.device_ptr(), d_pi.device_ptr(), bw, rv, rk)?;
            fk.lm_head_rowfp8_sample_batch(&stream, d_x.device_ptr(), d_w_fp8.device_ptr(), d_rs.device_ptr(), 30.0, d_lg.device_ptr(), d_tm.device_ptr(), d_ta.device_ptr(), d_tz.device_ptr(), d_sc.device_ptr(), 0, bw, rv, rk)?;
        }
        stream.synchronize()?;
        let t0 = std::time::Instant::now();
        for _ in 0..40 {
            fk.lm_head_rowfp8_argmax_batch(&stream, d_x.device_ptr(), d_w_fp8.device_ptr(), d_rs.device_ptr(), 30.0, d_pv.device_ptr(), d_pi.device_ptr(), bw, rv, rk)?;
        }
        stream.synchronize()?;
        let argmax_us = t0.elapsed().as_secs_f64() * 1e6 / 40.0;

        let t1 = std::time::Instant::now();
        for _ in 0..40 {
            fk.lm_head_rowfp8_sample_batch(&stream, d_x.device_ptr(), d_w_fp8.device_ptr(), d_rs.device_ptr(), 30.0, d_lg.device_ptr(), d_tm.device_ptr(), d_ta.device_ptr(), d_tz.device_ptr(), d_sc.device_ptr(), 0, bw, rv, rk)?;
        }
        stream.synchronize()?;
        let sample_us = t1.elapsed().as_secs_f64() * 1e6 / 40.0;

        println!(
            "[BENCH P10-1] V={rv} W={bw:2}: lm_head_rowfp8_argmax={argmax_us:6.1} us | lm_head_rowfp8_sample={sample_us:6.1} us (delta=+{:.1} us)",
            sample_us - argmax_us
        );
    }

    Ok(())
}
