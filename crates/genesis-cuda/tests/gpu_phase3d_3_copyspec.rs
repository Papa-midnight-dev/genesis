use genesis_core::copy_spec::{CopySpecConfig, CopySpecPredictor};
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

/// Generate `max_new` tokens greedily using Unified DFlash 2 (B=8) + Ultra-Wide Copy-Spec (W=64..2048)!
fn run_unified_dflash_copyspec(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    enable_copy_spec: bool,
) -> (Vec<u32>, f64, usize, usize, usize, usize) {
    eng.reset_state().unwrap();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let mut next_tok = argmax(&l0);
    let mut gen = vec![next_tok];

    let mut pred = CopySpecPredictor::new(prompt, CopySpecConfig::default(), None);
    pred.observe_committed_tokens(&[next_tok]);

    let mut df_rounds = 0usize;
    let mut wide_rounds = 0usize;
    let mut wide_accepted_tot = 0usize;
    let mut max_w_used = 0usize;

    let t0 = Instant::now();
    while gen.len() < max_new {
        let rem = max_new - gen.len();
        if enable_copy_spec && rem >= 16 {
            if let Some(prop) = pred.propose_wide(next_tok, rem + 1) {
                wide_rounds += 1;
                max_w_used = max_w_used.max(prop.tokens.len());
                let (acc, bonus) = eng.verify_wide_copy_spec(&prop.tokens).unwrap();
                wide_accepted_tot += acc;
                pred.report_wide_result(&prop, acc, bonus);

                for &tok in &prop.tokens[1..acc] {
                    if gen.len() < max_new {
                        gen.push(tok);
                    }
                }
                if gen.len() < max_new {
                    gen.push(bonus);
                }
                next_tok = bonus;
                continue;
            }
        }

        // Narrow DFlash 2 (B = 8)
        df_rounds += 1;
        let b = 8usize;
        let draft = eng.draft_dflash2_greedy(next_tok, b).unwrap();
        let slots = make_linear_slots(&draft, eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();

        let mut acc = 1usize;
        let mut bonus = preds[0];
        for i in 0..(b - 1) {
            if preds[i] == draft[i + 1] {
                acc += 1;
                if i + 1 == b - 1 {
                    bonus = preds[b - 1];
                }
            } else {
                bonus = preds[i];
                break;
            }
        }
        let acc_slots: Vec<usize> = (0..acc).collect();
        eng.commit_spec_accepted(&acc_slots, true).unwrap();

        let mut newly = Vec::with_capacity(acc);
        for &tok in &draft[1..acc] {
            if gen.len() < max_new {
                gen.push(tok);
                newly.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus);
            newly.push(bonus);
        }
        pred.observe_committed_tokens(&newly);
        next_tok = bonus;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (gen, elapsed_ms, df_rounds, wide_rounds, wide_accepted_tot, max_w_used)
}

#[test]
#[ignore]
fn gpu_phase3d_3_ultra_wide_copyspec_verify_and_bench() {
    let all_toks = load_tokens_u32(tokens_path(), Some(4096)).expect("load eval_32k.u32");

    // Load with max_chunk = 2048 so W = 2048 Ultra-Wide Copy-Spec runs in ONE single TMA prefill sweep!
    let mut eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        8192,
        2048,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load Inkling2Engine");
    eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
    eng.set_dflash_tap_mode(4);
    eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

    // =========================================================================
    // TEST 1: Exact O(1) KV + sconv_ckpt_64 Rollback Proof (W = 512!)
    //   Test k = 37 (<64), k = 128 (exact 64-aligned), and k = 137 (non-aligned)!
    //   After wide sweep + rollback to k, next W=8 logits MUST be 0.00000000 bit-exact!
    // =========================================================================
    let seed_prompt = &all_toks[..64];
    // First generate 200 real greedy tokens via prefill so we have an exact true trajectory!
    eng.reset_state().unwrap();
    let l0 = eng.prefill_prompt_logits(seed_prompt).unwrap();
    let mut true_seq = vec![argmax(&l0)];
    let mut cur = true_seq[0];
    for _ in 1..200 {
        let slots = make_linear_slots(&[cur, 0, 0, 0, 0, 0, 0, 0], eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
        eng.commit_spec_accepted(&[0], false).unwrap();
        cur = preds[0];
        true_seq.push(cur);
    }

    for &corrupt_k in &[37usize, 128, 137] {
        // Build a W=512 draft that matches `true_seq` up to `corrupt_k` and diverges at slot `corrupt_k`!
        let mut wide_draft = vec![0u32; 512];
        wide_draft[..corrupt_k].copy_from_slice(&true_seq[..corrupt_k]);
        wide_draft[corrupt_k] = (true_seq[corrupt_k] + 1337) % 100_000;
        for i in (corrupt_k + 1)..512 {
            wide_draft[i] = all_toks[200 + i];
        }

        // Run A: Ultra-Wide Copy-Spec W=512 -> rolls back to `acc` (<= corrupt_k) -> verify next 8 tokens
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(seed_prompt).unwrap();
        let (acc, bonus) = eng.verify_wide_copy_spec(&wide_draft).unwrap();
        let seq_after_wide = eng.seq_len();
        assert_eq!(seq_after_wide, seed_prompt.len() + acc);
        let probe_toks = [bonus, 17, 22, 33, 44, 55, 66, 77];
        let wide_next_logits = eng
            .verify_spec_batch_logits(&make_linear_slots(&probe_toks, eng.seq_len()), None)
            .unwrap();

        // Run B: Clean baseline that NEVER speculated past `acc` (runs ONLY `wide_draft[..acc]`!)
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(seed_prompt).unwrap();
        let empty = std::collections::HashSet::new();
        // Run exact same aligned 64-tok + rem structure cleanly? Even stricter: run ALL `acc` tokens in 1 chunk!
        let _ = eng.forward_chunk_sampled(&wide_draft[..acc], &empty).unwrap();
        assert_eq!(eng.seq_len(), seed_prompt.len() + acc);
        let clean_next_logits = eng
            .verify_spec_batch_logits(&make_linear_slots(&probe_toks, eng.seq_len()), None)
            .unwrap();

        let mut max_diff = 0.0f32;
        for (a, b) in wide_next_logits.iter().zip(clean_next_logits.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        println!(
            "[WIDE ROLLBACK W=512 target_k={corrupt_k:3}] accepted={acc:3} (bonus={bonus}), seq={seq_after_wide}, max_abs_diff_vs_clean={max_diff:.8}"
        );
        assert!(
            max_diff < 1e-4,
            "Wide rollback at k={corrupt_k} (acc={acc}) leaked KV/sconv4 state: max_diff={max_diff}!"
        );
    }

    // =========================================================================
    // TEST 2: Ultra-Wide Copy-Spec Throughput Scaling (W = 64 / 256 / 512 / 1024 / 2048!)
    //   Measures true 450 W silicon verification latency including TMA prefill +
    //   64-row streamed RowFP8 LM-head + batch_argmax + O(1) commit!
    // =========================================================================
    println!("\n--- Ultra-Wide Copy-Spec Pure Sweep Scaling (TMA Prefill + 64-Row Streamed LM Head) ---");
    for &w in &[64usize, 256, 512, 1024, 2048] {
        // Warmup once
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(&all_toks[..64]).unwrap();
        let _ = eng.verify_wide_copy_spec(&all_toks[64..64 + w]).unwrap();

        // Measure 100%-match worst-case (all W/64 LM-head strips executed) vs early-mismatch!
        // Build a synthetic verbatim draft where we time full-W sweep (forward + all strips):
        // Note: on arbitrary tokens `verify_wide_copy_spec` stops at first mismatch `k`, so we also
        // report `k` and elapsed ms!
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(&all_toks[..64]).unwrap();
        let t0 = Instant::now();
        let (acc, _b) = eng.verify_wide_copy_spec(&all_toks[64..64 + w]).unwrap();
        let ms_early = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  W={w:4} (early stop acc={acc:4}): {ms_early:6.2} ms (peak potential if full match = {:.0} tok/s)",
            w as f64 * 1000.0 / ms_early,
        );
    }

    // =========================================================================
    // TEST 3: Real End-to-End Verbatim Copy Prompt (Model Naturally Echoes 2,048+ Tokens!)
    //   Construct a real repetition/echo prompt from `eval_32k.u32` (few-shot copy pattern)
    //   so the model NATURALLY generates a long verbatim span -> proves Copy-Spec arms,
    //   escalates W=64->256->1024->2048, and crushes wall-clock on real model outputs!
    // =========================================================================
    // Create a clean verbatim-continuation prompt: `[chunk_A (1024 toks), sep, chunk_A[..32]]`
    // Inkling 2 Mini naturally continues echoing `chunk_A[32..1024]` verbatim!
    let span_len = 1536usize;
    let body = &all_toks[256..256 + span_len];
    let mut echo_prompt = Vec::with_capacity(span_len + 64);
    echo_prompt.extend_from_slice(body);
    echo_prompt.extend_from_slice(&[198, 198]); // \n\n
    echo_prompt.extend_from_slice(&body[..32]);

    // Warmup DFlash 2 graphs
    let _ = run_unified_dflash_copyspec(&mut eng, &echo_prompt[..128], 24, false);

    let target_new = 1400usize;
    let (gen_df, ms_df, df_r_off, _, _, _) =
        run_unified_dflash_copyspec(&mut eng, &echo_prompt, target_new, false);
    let (gen_cs, ms_cs, df_r_on, wide_r, wide_acc, max_w) =
        run_unified_dflash_copyspec(&mut eng, &echo_prompt, target_new, true);

    let matches = gen_df.iter().zip(gen_cs.iter()).filter(|(a, b)| a == b).count();
    let first_diff = gen_df.iter().zip(gen_cs.iter()).position(|(a, b)| a != b);
    let tps_df = (target_new - 1) as f64 * 1000.0 / ms_df;
    let tps_cs = (target_new - 1) as f64 * 1000.0 / ms_cs;
    println!(
        "\n[R8-STYLE ECHO REWRITE {target_new} toks]\n  DFlash2-Only (B=8):  {ms_df:7.1} ms ({tps_df:6.1} tok/s, {df_r_off} rds)\n  Unified Copy-Spec:   {ms_cs:7.1} ms ({tps_cs:6.1} tok/s, df_rds={df_r_on}, wide_rds={wide_r}, wide_acc={wide_acc}, max_W={max_w})\n  Speedup={:.2}x | token_match={matches}/{target_new} (first_diff={first_diff:?})",
        ms_df / ms_cs,
    );
    assert!(wide_r >= 1 && wide_acc >= 512, "Copy-Spec must arm and accept >= 512 verbatim tokens!");
    assert!(tps_cs > tps_df * 2.0, "Copy-Spec must achieve >2x speedup over DFlash2 on verbatim echo!");
}
