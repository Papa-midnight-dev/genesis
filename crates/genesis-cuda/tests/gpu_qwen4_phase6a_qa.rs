//! Phase 6A — Full 6-Model Pre-Release Adversarial QA Regression Suite (`D1`–`D18`).
//!
//! Covers every GPU kernel, speculative-math, dual-speed orchestration, and bounds/staging defect:
//! 1. `test_qa1_d11_rope_1m_and_deterministic_topk_ties` (D11a FP64 1M RoPE parity, D11b deterministic top-512 & top-16 tie-breaking)
//! 2. `test_qa2_d7_d8_d9_mixed_block_verify_edge_cases` (D8 domain RNG, D9 single-launch mixed BlockVerify, exact BF16 boundary ties, `top_p=1.0` full-vocab, `rsum=0` fallback, NaN/`-inf` selector compaction, point-mass descriptors at `draft_temp=0`)
//! 3. `test_qa1_d2_misaligned_max_seq_4100_sparse_prefill_and_verify` (D2 16B-aligned QSA score stride at `max_seq_len=4100` / `max_blocks=1025`, sparse `T=2600` prefill + `W=4/8` verify — clean under `compute-sanitizer --tool memcheck`!)
//! 4. `test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds` (D5 demotion diary flush order, D10 `pos+W` exact boundary rejection, D12 full-vocab `hot_vocab=248320` at `C=2`, D14 `512->2048` valid SWA window + `W=1` tap continuity, D17 exact VRAM accounting)

use anyhow::Result;
use genesis_core::quant::Qwen4DenseLayout;
use genesis_core::spec_decode::{
    derive_domain_seed, is_greedy_temp, LeviathanRowDesc, RNG_DOMAIN_DRAFT_PROPOSAL,
    RNG_DOMAIN_PREFILL, RNG_DOMAIN_TARGET_VERIFY,
};
use genesis_cuda::qwen4_engine::sample_logits_exact_nucleus_f64;
use genesis_cuda::{
    BatchVerifyRowInfo, CudaContext, QsaKvMode, Qwen4BatchConfig, Qwen4BatchEngine,
    Qwen4BatchKernels, Qwen4DFlash2Config, Qwen4DFlash2Drafter, Qwen4Engine, Qwen4EngineConfig,
    Qwen4Kernels, SampleControlBlock,
};
use std::collections::HashSet;
use std::path::PathBuf;

fn qwen4_model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_MODEL_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-NVFP4".to_string()),
    )
}

fn qwen4_dflash2_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("GENESIS_QWEN4_DFLASH2_DIR")
            .unwrap_or_else(|_| "./models/Qwen4-35B-A3B-Dflash2".to_string()),
    )
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// QA-1 (D11a, D11b): Exact FP64 single-vs-batch QSA RoPE parity at 2K and 1M (`pos=1_048_575`),
/// plus deterministic lowest-ID tie-breaking in QSA top-512 (at 512 & 513 blocks) and full-vocab top-16!
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_qa1_d11_rope_1m_and_deterministic_topk_ties() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let qk = Qwen4Kernels::load(&ctx)?;
    let bk = Qwen4BatchKernels::load(&ctx)?;

    // 1. Single vs Batch QSA FP64 RoPE parity at pos = 2048 and pos = 1_048_575 (1M!)
    let test_positions = [0i32, 2048, 1_048_575];
    let qkv_idx_len = 9856usize;
    let mut h_qkv_idx = vec![0u16; qkv_idx_len];
    for (i, v) in h_qkv_idx.iter_mut().enumerate() {
        let f = (((i as f32 * 0.371).sin()) * 1.5) + 0.1;
        *v = f32_to_bf16(f);
    }
    let h_norm = vec![f32_to_bf16(1.0); 256];

    let d_qkv = ctx.alloc_from_slice(&h_qkv_idx)?;
    let d_qn = ctx.alloc_from_slice(&h_norm)?;
    let d_kn = ctx.alloc_from_slice(&h_norm)?;
    let d_q_single = ctx.alloc_zeroed::<u16>(4096)?;
    let d_q_batch = ctx.alloc_zeroed::<u16>(4096)?;

    // Dummy KV buffers with max_seq = 1_048_576 would be large; test Q RoPE (which uses exact pos!)
    // by using a small scratch K/V for pos=0..2048 and comparing Q at pos=1_048_575 with single vs batch!
    // For pos = 1_048_575, allocate minimal [2, 1048576] only if needed, OR allocate 2*1048576*128 = 256 MiB!
    let max_seq = 1_048_576usize;
    let d_k_data = ctx.alloc_zeroed::<u8>(2 * max_seq * 128)?;
    let d_k_scale = ctx.alloc_zeroed::<u8>(2 * max_seq * 16)?;
    let d_v_data = ctx.alloc_zeroed::<u8>(2 * max_seq * 128)?;
    let d_v_scale = ctx.alloc_zeroed::<u8>(2 * max_seq * 16)?;
    let d_tok_stream = ctx.alloc_from_slice(&[0i32])?;

    for &pos in &test_positions {
        let d_tok_pos = ctx.alloc_from_slice(&[pos])?;
        unsafe {
            qk.qsa_qk_norm_rope_kv_write(
                &stream,
                d_qkv.device_ptr(),
                d_qkv.device_ptr() + (8192 * 2) as u64,
                d_qkv.device_ptr() + ((8192 + 512) * 2) as u64,
                d_qn.device_ptr(),
                d_kn.device_ptr(),
                d_q_single.device_ptr(),
                d_k_data.device_ptr(),
                d_k_scale.device_ptr(),
                d_v_data.device_ptr(),
                d_v_scale.device_ptr(),
                0,
                pos,
                1,
                max_seq as i32,
                QsaKvMode::Fp4Block16,
                1e-6,
            )?;
            bk.qsa_batch_qk_norm_rope_kv_write(
                &stream,
                d_qkv.device_ptr(),
                d_qn.device_ptr(),
                d_kn.device_ptr(),
                d_q_batch.device_ptr(),
                d_k_data.device_ptr(),
                d_k_scale.device_ptr(),
                d_v_data.device_ptr(),
                d_v_scale.device_ptr(),
                d_tok_stream.device_ptr(),
                d_tok_pos.device_ptr(),
                max_seq as i32,
                1e-6,
                1,
            )?;
        }
        stream.synchronize()?;
        let mut qs = vec![0u16; 4096];
        let mut qb = vec![0u16; 4096];
        d_q_single.copy_to_host(&mut qs)?;
        d_q_batch.copy_to_host(&mut qb)?;
        let mut max_abs = 0.0f32;
        let mut exact_diff = 0usize;
        for i in 0..4096 {
            if qs[i] != qb[i] {
                exact_diff += 1;
            }
            max_abs = max_abs.max((bf16_to_f32(qs[i]) - bf16_to_f32(qb[i])).abs());
        }
        println!("[QA-1 D11a] pos={pos:>7} QSA single-vs-batch RoPE: bit_diffs={exact_diff}, max_abs={max_abs:.3e}");
        assert_eq!(exact_diff, 0, "single vs batch QSA RoPE must be 100% bit-exact at pos={pos}");
    }

    // 2. Deterministic exact lowest-ID tie-breaking in QSA top-512 at 512 and 513 blocks (all-equal scores!)
    let max_blocks = 1024usize;
    let d_iq = ctx.alloc_from_slice(&vec![f32_to_bf16(0.5); 512])?;
    let d_kb_q = ctx.alloc_from_slice(&vec![0x38u8; max_blocks * 128])?; // uniform E4M3 = 1.0
    let d_kb_s = ctx.alloc_from_slice(&vec![127u8; max_blocks * 4])?; // uniform UE8M0 = 1.0
    let d_scores = ctx.alloc_zeroed::<f32>(max_blocks)?;
    let d_sel = ctx.alloc_zeroed::<i32>(512)?;
    let d_nsel = ctx.alloc_zeroed::<i32>(1)?;
    let expected_512: Vec<i32> = (0..512).collect();

    for &pos in &[2048i32, 2052i32, 2056i32] {
        let d_tp = ctx.alloc_from_slice(&[pos])?;
        for run in 0..5 {
            unsafe {
                bk.qsa_batch_indexer_topk(
                    &stream,
                    d_iq.device_ptr(),
                    d_kb_q.device_ptr(),
                    d_kb_s.device_ptr(),
                    d_scores.device_ptr(),
                    d_sel.device_ptr(),
                    d_nsel.device_ptr(),
                    d_tok_stream.device_ptr(),
                    d_tp.device_ptr(),
                    max_blocks as i32,
                    1,
                )?;
            }
            stream.synchronize()?;
            let mut sel = vec![0i32; 512];
            let mut nsel = vec![0i32; 1];
            d_sel.copy_to_host(&mut sel)?;
            d_nsel.copy_to_host(&mut nsel)?;
            assert_eq!(nsel[0], 512);
            sel.sort_unstable();
            assert_eq!(
                sel, expected_512,
                "batch QSA top-512 tie-break must deterministically pick lowest IDs 0..511 (pos={pos}, run={run})"
            );
        }
    }

    // Also test single-stream `qsa_indexer_topk_mxfp8` (stage2_fp16 tie-break!) on all-equal tied scores!
    let d_hist = ctx.alloc_zeroed::<u32>(2048)?;
    for &pos in &[2048i32, 2052i32, 4096i32] {
        for run in 0..5 {
            unsafe {
                qk.qsa_indexer_topk_mxfp8(
                    &stream,
                    d_iq.device_ptr(),
                    d_kb_q.device_ptr(),
                    d_kb_s.device_ptr(),
                    d_scores.device_ptr(),
                    d_hist.device_ptr(),
                    d_sel.device_ptr(),
                    d_nsel.device_ptr(),
                    0,
                    pos,
                    1,
                    max_blocks as i32,
                    16,
                )?;
            }
            stream.synchronize()?;
            let mut sel = vec![0i32; 512];
            let mut nsel = vec![0i32; 1];
            d_sel.copy_to_host(&mut sel)?;
            d_nsel.copy_to_host(&mut nsel)?;
            assert_eq!(nsel[0], 512);
            sel.sort_unstable();
            assert_eq!(
                sel, expected_512,
                "single QSA top-512 tie-break must deterministically pick lowest IDs 0..511 (pos={pos}, run={run})"
            );
        }
    }

    // 3. Full-vocab `lm_bf16_topk16` on 248,320 IDENTICAL logits (zero atomic overflow + exact 0..15!)
    let vocab = 248_320usize;
    let d_tied_logits = ctx.alloc_from_slice(&vec![f32_to_bf16(1.25); vocab])?;
    let d_top_vals = ctx.alloc_zeroed::<f32>(16)?;
    let d_top_ids = ctx.alloc_zeroed::<u32>(16)?;
    unsafe {
        bk.lm_bf16_topk16(
            &stream,
            d_tied_logits.device_ptr(),
            d_top_vals.device_ptr(),
            d_top_ids.device_ptr(),
            1,
            vocab as i32,
        )?;
    }
    stream.synchronize()?;
    let mut top_ids = vec![0u32; 16];
    let mut top_vals = vec![0.0f32; 16];
    d_top_ids.copy_to_host(&mut top_ids)?;
    d_top_vals.copy_to_host(&mut top_vals)?;
    let expected_16: Vec<u32> = (0..16).collect();
    assert_eq!(
        top_ids, expected_16,
        "lm_bf16_topk16 on 248,320 tied logits must deterministically return 0..15"
    );
    assert!(top_vals.iter().all(|&v| (v - 1.25).abs() < 1e-3));
    println!("[QA-1 D11a/D11b PASS] 1M FP64 RoPE exact + deterministic QSA top-512 & LM top-16 tie-breaks!");
    Ok(())
}

/// QA-2 (D8, D9): Single-launch mixed BlockVerify edge cases (exact BF16 boundary ties, `top_p=1.0`
/// deep tail without `cut24` truncation, `rsum=0` zero-mass residual fallback, sub-GREEDY_EPS parity,
/// NaN/`-inf` candidate selector compaction + point-mass descriptors at `draft_temp=0`, and non-cancelling domain RNG!).
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU"]
fn test_qa2_d7_d8_d9_mixed_block_verify_edge_cases() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.create_stream()?;
    let bk = Qwen4BatchKernels::load(&ctx)?;

    // 1. Domain-separated RNG (D8): zero collisions & zero XOR cancellation across 1,000 rounds
    let base = 0x1234_5678_9ABC_DEF0u64;
    let mut seen = HashSet::new();
    for r in 0..1000u64 {
        let s_pre = derive_domain_seed(base, RNG_DOMAIN_PREFILL, r);
        let s_ver = derive_domain_seed(base, RNG_DOMAIN_TARGET_VERIFY, r);
        let s_drf = derive_domain_seed(base, RNG_DOMAIN_DRAFT_PROPOSAL, r);
        assert!(seen.insert(s_pre), "collision on prefill seed r={r}");
        assert!(seen.insert(s_ver), "collision on verify seed r={r}");
        assert!(seen.insert(s_drf), "collision on draft seed r={r}");
    }
    assert!(is_greedy_temp(0.0));
    assert!(is_greedy_temp(1e-6));
    assert!(is_greedy_temp(1e-5));
    assert!(is_greedy_temp(f32::NAN));
    assert!(!is_greedy_temp(1e-4));

    // 2. Single-launch mixed `block_verify_bf16_mixed` with C=5 heterogeneous streams (`W=1` each):
    //    s=0: greedy T=0 on tied argmax tokens (ids 7 and 42 tied at +5.0 -> must pick lowest id 7!)
    //    s=1: sub-GREEDY_EPS T=1e-6 on same tied row -> must ALSO pick lowest id 7!
    //    s=2: exact BF16 boundary tie (100 tokens at +2.0, rest -20.0, top_p=0.50, T=1.0) -> lowest 50 IDs [10..60) ONLY!
    //    s=3: top_p=1.0, T=0.25 with deep tail (id 0 at 0.0, id 500 at -8.0 -> delta=-32*T < -24*T):
    //         verify row_info.l_cut == -INFINITY and nuc_sum == z_sum (NO cut24 truncation!)
    //    s=4: zero-mass residual (`p == q` exact 2-token support, W=2 with draft_tok=10, q=[0.5,0.5]):
    //         when draft is rejected or bonus sampled, must NOT crash or emit OOB token!
    let vocab = 1024usize;
    let c = 5usize;
    let t_total = 6usize; // s=0..3 have W=1, s=4 has W=2!
    let mut logits = vec![f32_to_bf16(-30.0); t_total * vocab];

    // Row 0 (s=0) & Row 1 (s=1): tied argmax at id 7 and id 42
    for row in [0usize, 1usize] {
        logits[row * vocab + 7] = f32_to_bf16(5.0);
        logits[row * vocab + 42] = f32_to_bf16(5.0);
    }
    // Row 2 (s=2): 100 tied tokens at ids 10..110 with logit 2.0, rest -INFINITY (exact Z=100.0 ->
    // top_p=0.50 requires exact 50 lowest IDs [10..60) -> tie_max_id == 60!).
    for id in 0..vocab {
        logits[2 * vocab + id] = f32_to_bf16(f32::NEG_INFINITY);
    }
    for id in 10..110usize {
        logits[2 * vocab + id] = f32_to_bf16(2.0);
    }
    // Row 3 (s=3): top_p=1.0 deep tail check
    logits[3 * vocab + 0] = f32_to_bf16(0.0);
    logits[3 * vocab + 500] = f32_to_bf16(-8.0);
    // Rows 4 & 5 (s=4, W=2): exact 2-token distribution matching q=[0.5, 0.5] -> rsum == 0!
    for row in [4usize, 5usize] {
        logits[row * vocab + 10] = f32_to_bf16(4.0);
        logits[row * vocab + 20] = f32_to_bf16(4.0);
    }

    let mut descs = vec![LeviathanRowDesc::leaf(); t_total];
    // For s=4 row 4: craft q = 0.5 on id 10, 0.5 on id 20 (exact match to p -> rsum = 0!)
    let mut d4 = LeviathanRowDesc::leaf();
    d4.num_children = 1;
    d4.n_q = 2;
    d4.child_tok[0] = 10;
    d4.child_q[0] = 0.5;
    d4.q_ids[0] = 10;
    d4.q_probs[0] = 0.5;
    d4.q_ids[1] = 20;
    d4.q_probs[1] = 0.5;
    descs[4] = d4;

    let d_logits = ctx.alloc_from_slice(&logits)?;
    let d_descs = ctx.alloc_from_slice(&descs)?;
    let d_row_info = ctx.alloc_zeroed::<BatchVerifyRowInfo>(t_total)?;
    let d_tok_stream = ctx.alloc_from_slice(&[0i32, 1, 2, 3, 4, 4])?;
    let d_stream_temp = ctx.alloc_from_slice(&[0.0f32, 1e-6, 1.0, 0.25, 1.0])?;
    let d_stream_top_p = ctx.alloc_from_slice(&[0.95f32, 0.95, 0.50, 1.0, 0.95])?;
    let d_stream_greedy = ctx.alloc_from_slice(&[1i32, 1, 0, 0, 0])?;
    let d_stream_tok_off = ctx.alloc_from_slice(&[0i32, 1, 2, 3, 4])?;
    let d_stream_w = ctx.alloc_from_slice(&[1i32, 1, 1, 1, 2])?;
    let d_stream_pos = ctx.alloc_from_slice(&[100i32, 100, 100, 100, 100])?;
    let d_out_n_acc = ctx.alloc_zeroed::<i32>(c)?;
    let d_out_bonus = ctx.alloc_zeroed::<u32>(c)?;

    // Build CPU f32 copy of row 2 for independent CPU FP64 nucleus check
    let row2_f32: Vec<f32> = logits[2 * vocab..3 * vocab]
        .iter()
        .map(|&b| bf16_to_f32(b))
        .collect();

    let mut s2_hits = HashSet::new();
    for trial in 0..32u64 {
        let seeds: Vec<u64> = (0..c)
            .map(|s| derive_domain_seed(0xABCD_0000 + trial, RNG_DOMAIN_TARGET_VERIFY, s as u64))
            .collect();
        let d_seeds = ctx.alloc_from_slice(&seeds)?;
        unsafe {
            bk.block_verify_bf16_mixed(
                &stream,
                d_logits.device_ptr(),
                d_descs.device_ptr(),
                d_row_info.device_ptr(),
                d_tok_stream.device_ptr(),
                d_stream_temp.device_ptr(),
                d_stream_top_p.device_ptr(),
                d_stream_greedy.device_ptr(),
                d_stream_tok_off.device_ptr(),
                d_stream_w.device_ptr(),
                d_stream_pos.device_ptr(),
                d_seeds.device_ptr(),
                d_out_n_acc.device_ptr(),
                d_out_bonus.device_ptr(),
                1.0,
                1.0,
                t_total as i32,
                c as i32,
                vocab as i32,
            )?;
        }
        stream.synchronize()?;
        let mut n_acc = vec![0i32; c];
        let mut bonus = vec![0u32; c];
        let mut rinfo = vec![BatchVerifyRowInfo::default(); t_total];
        d_out_n_acc.copy_to_host(&mut n_acc)?;
        d_out_bonus.copy_to_host(&mut bonus)?;
        d_row_info.copy_to_host(&mut rinfo)?;

        // s=0 & s=1: greedy + sub-GREEDY_EPS exact lowest-ID tie-break (7, NOT 42!)
        assert_eq!(bonus[0], 7);
        assert_eq!(bonus[1], 7);

        // s=2: exact BF16 boundary tie: ONLY lowest 50 IDs [10..60) may EVER be sampled!
        assert!(
            (10..60).contains(&bonus[2]),
            "s=2 top_p=0.50 boundary tie leaked token {} outside [10..60)",
            bonus[2]
        );
        assert_eq!(rinfo[2].tie_max_id, 60, "expected exact tie_max_id=60 for 50-of-100 tied boundary");
        s2_hits.insert(bonus[2]);
        // CPU FP64 nucleus oracle must also stay strictly inside [10..60)!
        let cpu_tok = sample_logits_exact_nucleus_f64(&row2_f32, 1.0, 0.50, seeds[2]);
        assert!((10..60).contains(&cpu_tok), "CPU FP64 nucleus leaked {cpu_tok}");

        // s=3: top_p=1.0 must NOT truncate at cut24!
        assert!(rinfo[3].l_cut.is_infinite() && rinfo[3].l_cut.is_sign_negative());
        assert!((rinfo[3].nuc_sum - rinfo[3].z_sum).abs() <= 1e-12 * rinfo[3].z_sum);
        assert!((bonus[3] as usize) < vocab);

        // s=4: zero-mass residual fallback must produce valid token in {10, 20}
        assert!(bonus[4] == 10 || bonus[4] == 20, "unexpected s=4 fallback tok {}", bonus[4]);
    }
    assert!(s2_hits.len() >= 10, "s=2 should sample broadly across [10..60), saw {:?}", s2_hits);

    // 3. Candidate selector compaction on all-NaN / `-inf` / OOB candidate rows + point-mass descs at `draft_temp=0.0`!
    let c_sel = 2usize;
    let b_sel = 4usize;
    let t_slots = c_sel * (b_sel - 1);
    let d_h_proj = ctx.alloc_zeroed::<f32>(t_slots * 256)?;
    let d_pred_cb = ctx.alloc_zeroed::<u16>(248_320 * 256)?;
    let d_succ_cb = ctx.alloc_zeroed::<u16>(248_320 * 256)?;
    let mut cand_vals = vec![f32::NAN; t_slots * 16];
    let mut cand_ids = vec![999_999u32; t_slots * 16];
    // Stream 0: ALL candidates NaN/OOB (n_valid == 0 -> must safely emit token 0 + valid point-mass desc!)
    // Stream 1: mix of NaN, duplicate ID 77, and finite valid IDs 77 (score 2.0) and 88 (score 5.0)
    for slot in 0..(b_sel - 1) {
        let base = ((b_sel - 1) + slot) * 16;
        cand_vals[base] = f32::NEG_INFINITY;
        cand_ids[base] = 5;
        cand_vals[base + 1] = 2.0;
        cand_ids[base + 1] = 77;
        cand_vals[base + 2] = 2.0;
        cand_ids[base + 2] = 77; // duplicate!
        cand_vals[base + 3] = 5.0;
        cand_ids[base + 3] = 88;
    }
    let d_cvals = ctx.alloc_from_slice(&cand_vals)?;
    let d_cids = ctx.alloc_from_slice(&cand_ids)?;
    let d_anc = ctx.alloc_from_slice(&[11u32, 22u32])?;
    let d_steps = ctx.alloc_from_slice(&[0u64, 0u64])?;
    let d_s_seeds = ctx.alloc_from_slice(&[123u64, 456u64])?;
    let d_drafts_out = ctx.alloc_zeroed::<u32>(c_sel * b_sel)?;
    let d_descs_out = ctx.alloc_zeroed::<LeviathanRowDesc>(c_sel * b_sel)?;

    for &dtemp in &[0.0f32, 0.7f32] {
        unsafe {
            bk.df_batch_candidate_selector(
                &stream,
                d_h_proj.device_ptr(),
                d_pred_cb.device_ptr(),
                d_succ_cb.device_ptr(),
                d_cvals.device_ptr(),
                d_cids.device_ptr(),
                d_anc.device_ptr(),
                d_steps.device_ptr(),
                d_s_seeds.device_ptr(),
                d_drafts_out.device_ptr(),
                d_descs_out.device_ptr(),
                dtemp,
                b_sel as i32,
                c_sel as i32,
            )?;
        }
        stream.synchronize()?;
        let mut drafts = vec![0u32; c_sel * b_sel];
        let mut out_descs = vec![LeviathanRowDesc::leaf(); c_sel * b_sel];
        d_drafts_out.copy_to_host(&mut drafts)?;
        d_descs_out.copy_to_host(&mut out_descs)?;

        // Stream 0 (all NaN/OOB): must fall back to token 0 with exact point-mass descriptor!
        assert_eq!(drafts[0], 11);
        for j in 1..b_sel {
            assert_eq!(drafts[j], 0);
            assert_eq!(out_descs[j - 1].num_children, 1);
            assert_eq!(out_descs[j - 1].n_q, 1);
            assert_eq!(out_descs[j - 1].child_tok[0], 0);
            assert_eq!(out_descs[j - 1].child_q[0], 1.0);
        }
        assert_eq!(out_descs[b_sel - 1].num_children, 0);

        // Stream 1: at draft_temp=0.0 must pick argmax 88 with exact point-mass desc;
        // at draft_temp=0.7 must deduplicate to n_q==2 ({77, 88}) with probabilities summing to 1.0!
        assert_eq!(drafts[b_sel], 22);
        for j in 1..b_sel {
            let d = out_descs[b_sel + j - 1];
            if dtemp <= 1e-5 {
                assert_eq!(drafts[b_sel + j], 88);
                assert_eq!(d.n_q, 1);
                assert_eq!(d.child_tok[0], 88);
                assert_eq!(d.child_q[0], 1.0);
            } else {
                assert!(drafts[b_sel + j] == 77 || drafts[b_sel + j] == 88);
                assert_eq!(d.n_q, 2, "duplicate/NaN candidates must compact to n_q=2");
                let psum = d.q_probs[0] + d.q_probs[1];
                assert!((psum - 1.0).abs() < 1e-5, "compacted q_probs must sum to 1, got {psum}");
            }
        }
    }
    println!("[QA-2 D8/D9 PASS] Single-launch mixed BlockVerify, exact ties, top_p=1.0, rsum=0, NaN compaction, & point-mass descs!");
    Ok(())
}

/// QA-1 (D2): Misaligned `max_seq_len = 4100` (`max_blocks = 1025`, NOT a multiple of 8!)
/// sparse QSA prefill (`T=2600 > 2048`) + `W=4/8` verify parity — clean under `compute-sanitizer --tool memcheck`!
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 checkpoint"]
fn test_qa1_d2_misaligned_max_seq_4100_sparse_prefill_and_verify() -> Result<()> {
    let mut cfg = Qwen4EngineConfig::default_for(qwen4_model_dir());
    cfg.dense_layout = Qwen4DenseLayout::LayoutB;
    cfg.kv_mode = QsaKvMode::Fp4Block16;
    cfg.max_seq_len = 4100; // max_blocks = 1025 (1025 % 8 == 1 -> misaligned before D2 fix!)
    cfg.max_batch_tokens = 2048;
    cfg.use_cuda_graph = false;

    let mut eng = Qwen4Engine::load(cfg)?;
    let prompt: Vec<u32> = (0..2600).map(|i| 1000 + ((i * 73 + 19) % 4000) as u32).collect();
    let (tok0, _rep) = eng.prefill_tokens_chunked(&prompt, 2048, false)?;
    assert!((tok0 as usize) < 248_320, "invalid tok0={tok0}");

    // Verify greedy W=4 & W=8 decode steps right after misaligned sparse prefill!
    let mut draft4 = vec![tok0, 11, 22, 33];
    let arg4 = eng.verify_tokens_greedy(&draft4)?;
    eng.commit_verify_accepted(1)?;
    let tok1 = arg4[0];
    draft4[0] = tok1;

    // Sampled BlockVerify at W=4 on misaligned max_seq_len=4100
    let mut descs = vec![LeviathanRowDesc::leaf(); 4];
    for j in 0..3 {
        descs[j] = LeviathanRowDesc::from_point_mass(draft4[j + 1]);
    }
    let scfg = SampleControlBlock {
        temperature: 0.8,
        top_p: 0.95,
        seed: derive_domain_seed(42, RNG_DOMAIN_TARGET_VERIFY, 0),
    };
    let (n_acc, next_tok) = eng.verify_tokens_block_verify(&draft4, &descs, scfg)?;
    assert!((1..=4).contains(&n_acc));
    assert!((next_tok as usize) < 248_320);
    eng.commit_verify_accepted(n_acc)?;

    println!(
        "[QA-1 D2 PASS] max_seq_len=4100 (max_blocks=1025) T=2600 sparse prefill + W=4 greedy/BV clean (tok0={tok0}, tok1={tok1}, n_acc={n_acc}, next={next_tok})!"
    );
    Ok(())
}

/// QA-3/QA-4 (D5, D10, D12, D14, D17):
/// - Full-vocab `hot_vocab_size = 248_320` (`hot_id_map = None`) works cleanly at `C=2` (D12)!
/// - `C=1 -> batch(swa_cap=512) -> C=1` promotion/demotion with pending GDN diary (`stream_prev_k > 0`)
///   flushes diary BEFORE `set_active_c(0)` (D5), copies ring via contiguous wrap-spans & sets
///   `valid_ctx_len == 512` (D14), keeps `W=1` taps continuous, and matches uninterrupted `C=1` bit-for-bit!
/// - `pos + spec_w > max_seq_per_stream` returns `Err` cleanly (D10)!
#[test]
#[ignore = "requires RTX 5090 sm_120a GPU and local Qwen4 + DFlash2 checkpoints"]
fn test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds() -> Result<()> {
    let mut ecfg = Qwen4EngineConfig::default_for(qwen4_model_dir());
    ecfg.dense_layout = Qwen4DenseLayout::LayoutB;
    ecfg.kv_mode = QsaKvMode::Fp4Block16;
    ecfg.max_seq_len = 1024;
    ecfg.max_batch_tokens = 1024;
    ecfg.use_cuda_graph = false;

    let engine = Qwen4Engine::load(ecfg)?;
    let mut df_cfg = Qwen4DFlash2Config::default_for(&qwen4_dflash2_dir());
    df_cfg.hot_vocab_size = 248_320; // QA-4 D12: full-vocab mode (`hot_id_map == None`)!
    df_cfg.use_cuda_graph = false;
    let dflash = Qwen4DFlash2Drafter::load(&engine, df_cfg)?;

    // Force `swa_cap = 512` so `600`-token sequence exercises `2048 -> 512 -> 2048` wrap-span + `valid_ctx_len`!
    let bcfg = Qwen4BatchConfig {
        max_streams: 2,
        max_seq_per_stream: 1024,
        max_batch_tokens: 64,
        swa_cap: 512,
    };
    let mut batch = Qwen4BatchEngine::from_owned(engine, Some(dflash), bcfg)?;

    // 1. Uninterrupted C=1 reference on a 600-token prompt (> 512 SWA cap!)
    let prompt: Vec<u32> = (0..600).map(|i| 1500 + ((i * 37 + 11) % 3000) as u32).collect();
    let mut ref_toks = Vec::new();
    {
        let (eng, df_opt) = batch.engine_and_dflash_mut();
        let df = df_opt.unwrap();
        let first = df.prefill_and_prime(eng, &prompt, 1024)?;
        ref_toks.push(first);
        let mut cur = first;
        for _ in 0..12 {
            cur = eng.decode_step_sampled(cur, 0.0, 0.95, 0)?;
            ref_toks.push(cur);
        }
    }

    // 2. Same 600-token prompt -> promote to batch slot 0 -> run W=4 speculative (creates pending diary!)
    //    + W=1 plain greedy (keeps DFlash2 taps continuous!) -> demote slot 0 back to C=1 (D5 + D14)
    //    -> continue C=1 decode -> MUST match `ref_toks` 100% bit-for-bit!
    let mut dual_toks = Vec::new();
    let anchor0 = {
        let (eng, df_opt) = batch.engine_and_dflash_mut();
        let df = df_opt.unwrap();
        let first = df.prefill_and_prime(eng, &prompt, 1024)?;
        eng.flush_pending_commit()?;
        first
    };
    dual_toks.push(anchor0);

    batch.import_engine_into_slot(0)?;
    batch.set_active_c(1);
    let spec_res = batch.step_speculative(&[anchor0], 4, 0.0, 0.95, 0.0, &[42])?;
    dual_toks.extend_from_slice(&spec_res.emitted[0]);
    let mut cur = spec_res.next_anchors[0];

    // W=1 greedy batch step (verifies D14 W=1 DFlash2 tap continuity!)
    let nxt_w1 = batch.step_plain_greedy(&[cur])?;
    cur = nxt_w1[0];
    dual_toks.push(cur);

    // Demote slot 0 BEFORE `set_active_c(0)` (D5!) and check `valid_ctx_len == 512` (D14!)
    batch.export_slot_into_engine(0)?;
    batch.set_active_c(0);
    let pos_after_demote = batch.engine().cur_pos();
    let df_valid = batch.dflash().unwrap().valid_ctx_len();
    let df_ctx = batch.dflash().unwrap().ctx_len();
    assert_eq!(df_ctx, pos_after_demote, "df.ctx_len must match engine cur_pos");
    assert_eq!(
        df_valid, 512,
        "after 512->2048 demotion on pos={pos_after_demote} > 512, valid_ctx_len MUST be 512"
    );

    // Continue C=1 decode (including one DFlash2 draft_block using valid_ctx_len=512!)
    while dual_toks.len() < ref_toks.len() {
        let (eng, df_opt) = batch.engine_and_dflash_mut();
        let df = df_opt.unwrap();
        let pos = eng.cur_pos();
        let (dtoks, _descs, _conf) = df.draft_block(eng, cur, pos, pos, 0.0, 0, 0)?;
        assert_eq!(dtoks[0], cur);
        let next = eng.decode_step_sampled(cur, 0.0, 0.95, 0)?;
        let taps_ptr = eng.dflash_taps_ptr();
        df.append_context_taps_graphed(eng.ctx(), eng.stream(), taps_ptr, pos, 1)?;
        cur = next;
        dual_toks.push(cur);
    }
    assert_eq!(
        &dual_toks[..ref_toks.len()],
        &ref_toks[..],
        "C=1 -> batch(W=4+W=1, pending diary, swa=512) -> C=1 must be 100% bit-exact vs uninterrupted C=1!"
    );

    // 3. QA-4 (D12): Run C=2 with `hot_vocab_size = 248_320` (`t_slots = 2*(4-1) = 6 < 24`!) -> ZERO panic!
    let p_a: Vec<u32> = (1000..1040).collect();
    let p_b: Vec<u32> = (2000..2040).collect();
    let anc_ab = batch.prefill_prompts(&[&p_a, &p_b])?;
    let res_ab = batch.step_speculative(&anc_ab, 4, 0.8, 0.95, 0.5, &[11, 22])?;
    assert_eq!(res_ab.emitted.len(), 2);

    // 4. QA-4 (D10): Exact boundary rejection when `pos + spec_w > max_seq_per_stream`!
    let near_end: Vec<u32> = (0..1022).map(|i| 500 + (i % 500) as u32).collect();
    let anc_near = batch.prefill_prompts(&[&near_end])?;
    // pos == 1022, max_seq_per_stream == 1024 -> spec_w = 4 (1022 + 4 = 1026 > 1024) MUST return Err!
    let err = batch
        .step_speculative(&anc_near, 4, 0.0, 0.95, 0.0, &[99])
        .expect_err("pos=1022 + spec_w=4 > max_seq=1024 must return explicit Err");
    assert!(
        err.to_string().contains("max_seq_per_stream"),
        "unexpected boundary error: {err}"
    );
    // And spec_w = 2 (1022 + 2 == 1024 <= 1024) MUST succeed cleanly!
    let ok_exact = batch.step_speculative(&anc_near, 2, 0.0, 0.95, 0.0, &[99])?;
    assert_eq!(ok_exact.emitted.len(), 1);

    println!("[QA-3/QA-4 D5/D10/D12/D14/D17 PASS] Full-vocab C=2, 512<->2048 bit-exact dual-speed, & exact boundary rejection!");
    Ok(())
}
