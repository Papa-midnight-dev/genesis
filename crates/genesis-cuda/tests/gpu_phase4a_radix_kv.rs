use genesis_core::load_tokens_u32;
use genesis_cuda::{
    build_linear_ancestors, DFlash2Options, DensePrecision, Inkling2Engine, LmHeadPrecision,
    TokenSlotDesc,
};
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn model_dir() -> String { env_or("GENESIS_MODEL_DIR", "./models/inkling-2-mini") }
fn dflash_dir() -> String { env_or("GENESIS_DRAFTER_DIR", "./models/dflash2") }
fn adapter_dir() -> String { env_or("GENESIS_ADAPTER_DIR", "./adapters/pi-adapted") }
fn tokens_path() -> String { env_or("GENESIS_TOKENS_FILE", "./benchmarks/eval_32k.u32") }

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

/// Exact cold baseline mirroring `radix_open_sequence`'s chunk/W=1 boundary:
/// `prefill_prefix_no_logits(0..full_end)` -> `prefill_prefix_no_logits(full_end..total-1)` -> `decode_step_w1_logits(total-1)`.
fn cold_radix_ref_logits(eng: &mut Inkling2Engine, p: &[u32]) -> Vec<f32> {
    eng.reset_state().unwrap();
    let total = p.len();
    let full_end = if total % 64 == 0 {
        total.saturating_sub(64)
    } else {
        (total / 64) * 64
    };
    if full_end > 0 {
        eng.prefill_prefix_no_logits(&p[..full_end]).unwrap();
    }
    if total - 1 > full_end {
        eng.prefill_prefix_no_logits(&p[full_end..total - 1]).unwrap();
    }
    eng.decode_step_w1_logits(p[total - 1], true).unwrap()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

fn make_linear_slots(tokens: &[u32], seq_len: usize) -> Vec<TokenSlotDesc> {
    let w = tokens.len();
    let anc = build_linear_ancestors(w, seq_len);
    (0..w)
        .map(|u| TokenSlotDesc {
            token_id: tokens[u],
            position: (seq_len + u) as i32,
            anc1: anc[u * 3],
            anc2: anc[u * 3 + 1],
            anc3: anc[u * 3 + 2],
            stream_id: 0,
            parent_slot: if u == 0 { -1 } else { (u - 1) as i32 },
            pass: 0,
        })
        .collect()
}

/// Helper: run `n_gen` tokens of standalone cold DFlash 2 greedy decode (ground truth reference).
fn run_standalone_greedy(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    n_gen: usize,
) -> Vec<u32> {
    let l0 = cold_radix_ref_logits(eng, prompt);
    let mut next_tok = argmax(&l0);
    let mut gen = vec![next_tok];
    while gen.len() < n_gen {
        let draft = eng.draft_dflash2_greedy(next_tok, 8).unwrap();
        let slots = make_linear_slots(&draft, eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
        let mut acc = 1usize;
        let mut bonus = preds[0];
        for i in 0..7 {
            if preds[i] == draft[i + 1] {
                acc += 1;
                if i + 1 == 7 {
                    bonus = preds[7];
                }
            } else {
                bonus = preds[i];
                break;
            }
        }
        let acc_slots: Vec<usize> = (0..acc).collect();
        eng.commit_spec_accepted(&acc_slots, true).unwrap();
        for &tok in &draft[1..acc] {
            if gen.len() < n_gen {
                gen.push(tok);
            }
        }
        if gen.len() < n_gen {
            gen.push(bonus);
        }
        next_tok = bonus;
    }
    gen
}

#[test]
#[ignore]
fn gpu_phase4a_radix_bitexact_isolation_spill_and_multislot() {
    let all_toks = load_tokens_u32(tokens_path(), Some(8192)).expect("load eval_32k.u32");

    // =========================================================================
    // PART 1: Bit-Exact Prefix Hits (>1024 SWA!), Bank 0 vs Bank 1 Isolation,
    //         & C=4 Concurrent Multi-Sequence CoW Slot Interleaving!
    // =========================================================================
    {
        let mut eng = Inkling2Engine::load_with_options(
            model_dir(),
            0,
            8192, // 128 Global-8 GPU pages
            2048,
            LmHeadPrecision::Fp8,
            DensePrecision::Fp8,
        )
        .expect("load Inkling2Engine");
        eng.attach_lora_adapter_bank(adapter_dir(), "inkling-2-mini-pi")
            .expect("attach Bank 1");
        eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
        eng.set_dflash_tap_mode(4);
        eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

        // 1A. Capture cold reference logits BEFORE enabling Radix KV (Bank 0 & Bank 1, T=1200 > 1024 SWA!)
        let p_1100 = &all_toks[0..1100]; // non-64-aligned: 17 full pages (1088) + 12 tail (Leaf-Tail @ 1099!)
        let mut p_1200 = all_toks[0..1088].to_vec();
        p_1200.extend_from_slice(&all_toks[5000..5112]); // diverges at 1088 -> hits exact 1088 Frontier!
        let mut p_1264_b1 = all_toks[0..1152].to_vec();
        p_1264_b1.extend_from_slice(&all_toks[6000..6112]); // diverges at 1152 -> hits exact 1152 Bank 1 Frontier!

        eng.set_active_adapter_bank(0).unwrap();
        let cold_b0_1100 = cold_radix_ref_logits(&mut eng, p_1100);
        // For p_1200 (1088 + 64 + 48): match exact Radix promotion boundary (1088 -> 1152 -> 1199 -> W=1)!
        eng.reset_state().unwrap();
        eng.prefill_prefix_no_logits(&p_1200[..1088]).unwrap();
        eng.prefill_prefix_no_logits(&p_1200[1088..1152]).unwrap();
        eng.prefill_prefix_no_logits(&p_1200[1152..1199]).unwrap();
        let cold_b0_1200 = eng.decode_step_w1_logits(p_1200[1199], true).unwrap();

        eng.set_active_adapter_bank(1).unwrap();
        eng.reset_state().unwrap();
        eng.prefill_prefix_no_logits(&p_1264_b1[..1152]).unwrap();
        eng.prefill_prefix_no_logits(&p_1264_b1[1152..1216]).unwrap();
        eng.prefill_prefix_no_logits(&p_1264_b1[1216..1263]).unwrap();
        let cold_b1_1264 = eng.decode_step_w1_logits(p_1264_b1[1263], true).unwrap();

        // Capture standalone single-stream ground-truth completions for 4 concurrent prompts!
        let pr0 = &all_toks[128..520];   // 392 tok (shares 384-tok prefix with pr1 on Bank 0)
        let mut pr1 = all_toks[128..512].to_vec();
        pr1.extend_from_slice(&all_toks[2000..2020]); // 404 tok (same 384-tok prefix, different suffix!)
        let pr2 = &all_toks[3000..3350]; // 350 tok (distinct prompt on Bank 0)
        let pr3 = pr0;                   // IDENTICAL to pr0, but on Bank 1 (`pi-adapted`)!

        let n_gen = 24usize;
        eng.set_active_adapter_bank(0).unwrap();
        let ref_gen0 = run_standalone_greedy(&mut eng, pr0, n_gen);
        let ref_gen1 = run_standalone_greedy(&mut eng, &pr1, n_gen);
        let ref_gen2 = run_standalone_greedy(&mut eng, pr2, n_gen);
        eng.set_active_adapter_bank(1).unwrap();
        let ref_gen3 = run_standalone_greedy(&mut eng, pr3, n_gen);

        // Enable Tiered Global-8 FP8 Radix KV!
        eng.enable_radix_kv(64, 32, 8);

        // 1B. Turn 1 (Bank 0, 1,100 tok -> checkpoints Frontier @ 1,088 + Leaf-Tail @ 1,099!)
        eng.set_active_adapter_bank(0).unwrap();
        let (s1, _, st1) = eng.radix_open_sequence(p_1100).unwrap();
        assert_eq!(st1.prefix_hit_tokens, 0);
        eng.radix_close_sequence(s1).unwrap();

        // 1B-a. Exact warm follow-up on p_1100 -> MUST hit Sub-Page Leaf-Tail @ 1,099/1,100 (0.00000000 bit-exact!)
        let (s1w, warm_b0_1100, st1w) = eng.radix_open_sequence(p_1100).unwrap();
        let diff_leaf = max_abs_diff(&cold_b0_1100, &warm_b0_1100);
        println!(
            "[4A-1a SUB-PAGE LEAF-TAIL HIT (T=1100 > SWA-1024)] hit={}/{} tok | restore={:.2} ms, tail_w1={:.2} ms | max_abs_diff={diff_leaf:.8}",
            st1w.prefix_hit_tokens, st1w.prompt_tokens, st1w.restore_ms, st1w.prefill_ms,
        );
        assert_eq!(st1w.prefix_hit_tokens, 1099, "Must hit exact 1099-token Sub-Page Leaf-Tail!");
        assert_eq!(diff_leaf, 0.0, "Warm Leaf-Tail hit MUST be 0.00000000 bit-exact vs cold prefill!");
        eng.radix_close_sequence(s1w).unwrap();

        // 1B-b. Turn 2 diverging at 1,088 -> MUST hit exact 1,088-token Frontier (0.00000000 bit-exact!)
        let (s2, warm_b0_1200, st2) = eng.radix_open_sequence(&p_1200).unwrap();
        let diff_b0 = max_abs_diff(&cold_b0_1200, &warm_b0_1200);
        println!(
            "[4A-1b BIT-EXACT WARM FRONTIER HIT (T=1200 > SWA-1024)] hit={}/{} tok | restore={:.2} ms, suffix_prefill={:.2} ms | max_abs_diff={diff_b0:.8}",
            st2.prefix_hit_tokens, st2.prompt_tokens, st2.restore_ms, st2.prefill_ms,
        );
        assert_eq!(st2.prefix_hit_tokens, 1088, "Must hit exact 1088-token frontier!");
        assert_eq!(diff_b0, 0.0, "Warm Radix prefix hit MUST be 0.00000000 bit-exact vs cold prefill!");
        let b0_pt = eng.radix_slot_page_table(s2).unwrap();

        // 1C. Bank 1 (`pi-adapted`) with IDENTICAL tokens while Bank 0 is live: MUST NOT share ANY page!
        eng.set_active_adapter_bank(1).unwrap();
        let (sb1_a, _, stb1_a) = eng.radix_open_sequence(&all_toks[0..1200]).unwrap();
        assert_eq!(stb1_a.prefix_hit_tokens, 0, "Bank 1 MUST NEVER hit Bank 0's Radix KV namespace!");
        let b1_pt = eng.radix_slot_page_table(sb1_a).unwrap();
        for &p in &b1_pt {
            assert!(!b0_pt.contains(&p), "Bank 1 collided with Bank 0 phys page {p}!");
        }
        eng.radix_close_sequence(sb1_a).unwrap();
        eng.radix_close_sequence(s2).unwrap();

        // Bank 1 Turn 2 extending to 1,264 tokens (diverging past 1,152 -> hits exact 1,152 Frontier!)
        let (sb1_b, warm_b1_1264, stb1_b) = eng.radix_open_sequence(&p_1264_b1).unwrap();
        let diff_b1 = max_abs_diff(&cold_b1_1264, &warm_b1_1264);
        println!(
            "[4A-2 BANK 0/1 ISOLATION & BANK 1 WARM HIT (T=1264)] hit={}/{} tok | restore={:.2} ms, suffix={:.2} ms | max_abs_diff={diff_b1:.8}",
            stb1_b.prefix_hit_tokens, stb1_b.prompt_tokens, stb1_b.restore_ms, stb1_b.prefill_ms,
        );
        assert_eq!(stb1_b.prefix_hit_tokens, 1152);
        assert_eq!(diff_b1, 0.0, "Bank 1 warm Radix hit MUST be 0.00000000 bit-exact vs Bank 1 cold prefill!");
        eng.radix_close_sequence(sb1_b).unwrap();

        // 1D. C=4 Concurrent Active CoW Slot Pool (Bank 0 + Bank 1 interleaved round-robin DFlash 2 decode!)
        eng.set_active_adapter_bank(0).unwrap();
        let (c0, l0, _) = eng.radix_open_sequence(pr0).unwrap();
        let (c1, l1, st_c1) = eng.radix_open_sequence(&pr1).unwrap();
        let (c2, l2, _) = eng.radix_open_sequence(pr2).unwrap();
        eng.set_active_adapter_bank(1).unwrap();
        let (c3, l3, st_c3) = eng.radix_open_sequence(pr3).unwrap();

        let pt0 = eng.radix_slot_page_table(c0).unwrap();
        let pt1 = eng.radix_slot_page_table(c1).unwrap();
        let pt3 = eng.radix_slot_page_table(c3).unwrap();
        assert_eq!(st_c1.prefix_hit_tokens, 384, "S1 must share 384-tok Bank 0 prefix with S0!");
        assert_eq!(&pt0[..6], &pt1[..6], "S0 and S1 must share physical pages 0..6!");
        assert_ne!(pt0[6], pt1[6], "S0 and S1 must have private CoW tail pages!");
        assert_eq!(st_c3.prefix_hit_tokens, 0, "S3 (Bank 1) must NOT share S0 (Bank 0) prefix!");
        for &p in &pt3 {
            assert!(!pt0.contains(&p), "S3 (Bank 1) phys page {p} overlapped Bank 0 S0!");
        }

        let ids = [c0, c1, c2, c3];
        let mut cur_toks = [argmax(&l0), argmax(&l1), argmax(&l2), argmax(&l3)];
        let mut gens = [
            vec![cur_toks[0]],
            vec![cur_toks[1]],
            vec![cur_toks[2]],
            vec![cur_toks[3]],
        ];

        let t_sw = Instant::now();
        let mut switches = 0usize;
        while gens.iter().any(|g| g.len() < n_gen) {
            for idx in 0..4 {
                if gens[idx].len() >= n_gen {
                    continue;
                }
                eng.radix_prepare_for_decode(ids[idx], 8).unwrap();
                switches += 1;
                let draft = eng.draft_dflash2_greedy(cur_toks[idx], 8).unwrap();
                let slots = make_linear_slots(&draft, eng.seq_len());
                let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
                let mut acc = 1usize;
                let mut bonus = preds[0];
                for i in 0..7 {
                    if preds[i] == draft[i + 1] {
                        acc += 1;
                        if i + 1 == 7 {
                            bonus = preds[7];
                        }
                    } else {
                        bonus = preds[i];
                        break;
                    }
                }
                let acc_slots: Vec<usize> = (0..acc).collect();
                eng.commit_spec_accepted(&acc_slots, true).unwrap();
                eng.radix_record_committed_tokens(ids[idx], &draft[..acc]).unwrap();
                for &tok in &draft[1..acc] {
                    if gens[idx].len() < n_gen {
                        gens[idx].push(tok);
                    }
                }
                if gens[idx].len() < n_gen {
                    gens[idx].push(bonus);
                }
                cur_toks[idx] = bonus;
            }
        }
        println!(
            "[4A-3 C=4 CONCURRENT CoW + BANK 0/1 INTERLEAVED] 4x{n_gen} toks ({switches} slot switches) in {:.1} ms",
            t_sw.elapsed().as_secs_f64() * 1000.0
        );
        assert_eq!(gens[0], ref_gen0, "C=4 Slot 0 (Bank 0) diverged from standalone ref!");
        assert_eq!(gens[1], ref_gen1, "C=4 Slot 1 (Bank 0 shared prefix) diverged from standalone ref!");
        assert_eq!(gens[2], ref_gen2, "C=4 Slot 2 (Bank 0 distinct) diverged from standalone ref!");
        assert_eq!(gens[3], ref_gen3, "C=4 Slot 3 (Bank 1 isolated) diverged from standalone ref!");
        println!("  [PASS] All 4 concurrent CoW streams (Bank 0 + Bank 1) matched standalone ground truth 24/24 = 100% BIT-EXACT!");

        for id in ids {
            eng.radix_close_sequence(id).unwrap();
        }
    }

    // =========================================================================
    // PART 2: GPU LRU Eviction -> Lossless Host-DDR5 Spillover -> Reload Parity!
    // =========================================================================
    {
        let mut eng = Inkling2Engine::load_with_options(
            model_dir(),
            0,
            1280, // Tiny 20-page GPU pool to force Host DDR5 spillover!
            1024,
            LmHeadPrecision::Fp8,
            DensePrecision::Fp8,
        )
        .expect("load tiny-pool engine");
        let p_a = &all_toks[0..648];   // 10 full pages (640) + 8 tail -> pure prefill frontier @ 640!
        let mut p_a_ext = all_toks[0..640].to_vec();
        p_a_ext.extend_from_slice(&all_toks[5000..5032]); // 10 pages + 32 diverging suffix
        let p_b = &all_toks[2048..3136]; // 17 pages -> forces >= 5 pages of p_a to spill to Host DDR5!

        let cold_a_ext = cold_radix_ref_logits(&mut eng, &p_a_ext);

        eng.enable_radix_kv(32, 16, 4);
        let (sa, _, _) = eng.radix_open_sequence(p_a).unwrap();
        eng.radix_close_sequence(sa).unwrap();

        let (sb, _, _) = eng.radix_open_sequence(p_b).unwrap();
        let st_mid = eng.radix_stats().unwrap();
        assert!(st_mid.host_spilled_pages >= 5, "Expected >= 5 pages spilled to DDR5, got {:?}", st_mid);
        eng.radix_close_sequence(sb).unwrap();

        let (sa2, warm_a_ext, st_a2) = eng.radix_open_sequence(&p_a_ext).unwrap();
        let diff_spill = max_abs_diff(&cold_a_ext, &warm_a_ext);
        println!(
            "[4A-4 HOST-DDR5 SPILLOVER & RELOAD] hit={}/{} tok | reloaded={} pages from DDR5 | restore={:.2} ms | max_abs_diff={diff_spill:.8}",
            st_a2.prefix_hit_tokens, st_a2.prompt_tokens, st_a2.host_spill_reloads, st_a2.restore_ms,
        );
        assert_eq!(st_a2.prefix_hit_tokens, 640);
        assert!(st_a2.host_spill_reloads >= 5);
        assert_eq!(diff_spill, 0.0, "Host-DDR5 reloaded Global-8 pages MUST be 0.00000000 bit-exact!");
        eng.radix_close_sequence(sa2).unwrap();
    }

    // =========================================================================
    // PART 3: Strict-Parity ~600K Context Capacity Proof on 32 GiB RTX 5090!
    // =========================================================================
    {
        let mut eng = Inkling2Engine::load_with_all_options(
            model_dir(),
            0,
            576_000, // 9,000 Global-8 FP8 pages = 576,000 tokens strict-parity FP8 KV!
            2048,
            LmHeadPrecision::Fp8,
            DensePrecision::Fp8,
            genesis_cuda::ExpertPrecision::Native,
            true, // zero-copy host_embed frees 883 MiB GDDR7 so 576K+Bank1+DFlash2 fits comfortably even with desktop VRAM!
        )
        .expect("load 576K FP8 KV engine");
        eng.attach_lora_adapter_bank(adapter_dir(), "inkling-2-mini-pi")
            .expect("attach Bank 1");
        eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
        eng.enable_radix_kv(2048, 32, 4);
        let (eng_gib, dev_used, dev_tot) = eng.vram_stats().unwrap();
        println!(
            "[4A-5 STRICT-PARITY 576K FP8 KV + BANK 1 + DFLASH 2] pages={} ({} tok) | Engine VRAM={eng_gib:.2} GiB (Device {dev_used:.2}/{dev_tot:.2} GiB, headroom={:.2} GiB)",
            eng.max_global_kv_pages(),
            eng.max_global_kv_pages() * 64,
            dev_tot - dev_used,
        );
        // Quick sanity prefill on the 576K pool to confirm 4D TMA descriptor handles 9,000 pages cleanly!
        let (s, logits, _) = eng.radix_open_sequence(&all_toks[..128]).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        eng.radix_close_sequence(s).unwrap();
    }
}

/// Phase 6E P1-3 Regression Test:
/// Exact page-aligned (`1152 = 18 * 64`) prompt repeated identically through the fast single-pass
/// prefill path MUST preserve the `total - 64` (`1088`) frontier + `total - 1` (`1151`) Leaf-Tail
/// so the identical repeat hits `1151/1152` warm tokens and matches cold output bit-for-bit!
#[test]
#[ignore = "requires Blackwell SM120 GPU"]
fn test_6e_p13_page_aligned_1152_repeat_leaf_tail() {
    let all_toks = load_tokens_u32(tokens_path(), Some(2048)).expect("load tokens");
    let prompt_1152 = &all_toks[0..1152]; // exact 18 * 64 page-aligned prompt!

    let mut eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        4096,
        2048,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load engine");
    eng.enable_radix_kv(64, 16, 4);

    let greedy_cfg = genesis_core::spec_decode::SampleConfig {
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
    };

    // Turn 1: Cold single-pass fast prefill on exact page-aligned 1152-token prompt
    let mut job1 = eng.radix_prefill_begin(prompt_1152).unwrap();
    assert_eq!(job1.matched_tokens, 0);
    let tok1 = eng
        .radix_prefill_step_fast_token(&mut job1, 2048, greedy_cfg)
        .unwrap()
        .expect("single-pass 1152 prompt should finish in 1 step");
    eng.finalize_pending_prefill_checkpoints().unwrap();
    eng.radix_close_sequence(job1.seq_id).unwrap();

    // Turn 2: Identical 1152-token repeat MUST hit Leaf-Tail at 1151/1152!
    let mut job2 = eng.radix_prefill_begin(prompt_1152).unwrap();
    assert_eq!(
        job2.matched_tokens, 1151,
        "Page-aligned 1152-token repeat must hit Leaf-Tail at 1151/1152, got {}",
        job2.matched_tokens
    );
    let tok2 = eng
        .radix_prefill_step_fast_token(&mut job2, 2048, greedy_cfg)
        .unwrap()
        .expect("1-token Leaf-Tail warm repeat must finish in 1 step");
    assert_eq!(tok2, tok1, "Leaf-Tail warm repeat first token must match cold token");
    eng.finalize_pending_prefill_checkpoints().unwrap();
    eng.radix_close_sequence(job2.seq_id).unwrap();

    // Also confirm 0.00000000 full-logits parity via `radix_open_sequence` on the cached 1152 prompt!
    let (s3, warm_logits, st3) = eng.radix_open_sequence(prompt_1152).unwrap();
    assert_eq!(st3.prefix_hit_tokens, 1151);
    eng.radix_close_sequence(s3).unwrap();
    let cold_logits = cold_radix_ref_logits(&mut eng, prompt_1152);
    let diff = max_abs_diff(&cold_logits, &warm_logits);
    println!(
        "[PASS 6E P1-3] 1152-tok page-aligned repeat: hit={}/1152 tok1={tok1} tok2={tok2} logits_diff={diff:.8}",
        st3.prefix_hit_tokens
    );
    assert_eq!(diff, 0.0, "Page-aligned 1152-tok Leaf-Tail repeat must be 0.00000000 bit-exact!");
}
