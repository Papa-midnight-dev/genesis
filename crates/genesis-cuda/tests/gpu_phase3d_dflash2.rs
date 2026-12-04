use genesis_core::{evaluate_parity_against_oracle, load_tokens_u32, KvDiffFile};
use genesis_cuda::{
    build_linear_ancestors, DFlash2Options, DensePrecision, Inkling2Engine, LmHeadPrecision,
    TokenSlotDesc,
};
use std::collections::HashMap;
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn model_dir() -> String { env_or("GENESIS_MODEL_DIR", "./models/inkling-2-mini") }
fn dflash_dir() -> String { env_or("GENESIS_DRAFTER_DIR", "./models/dflash2") }
fn tokens_path() -> String { env_or("GENESIS_TOKENS_FILE", "./benchmarks/eval_32k.u32") }
fn oracle_t64() -> String {
    format!("{}/bf16_t64.kvd", env_or("GENESIS_ORACLE_DIR", "./benchmarks/oracle"))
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

/// Run ultra-fast CUDA-Graphed greedy DFlash 2 speculative generation (32B DtoH per round!).
fn run_greedy_dflash2_fast(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new_tokens: usize,
    block_size: usize,
) -> (Vec<u32>, f64, f64, f64, f64, usize) {
    eng.reset_state().unwrap();
    let first_logits = eng.prefill_prompt_logits(prompt).unwrap();
    let mut next_tok = argmax(&first_logits);
    let mut generated = vec![next_tok];

    // Warm up graphs on round 0 (don't count graph capture in steady-state timers? We track total AND steady!)
    let mut draft_ms = 0.0;
    let mut verify_ms = 0.0;
    let mut commit_ms = 0.0;
    let mut rounds = 0usize;

    while generated.len() < max_new_tokens {
        rounds += 1;
        let td = Instant::now();
        let draft_toks = eng.draft_dflash2_greedy(next_tok, block_size).unwrap();
        draft_ms += td.elapsed().as_secs_f64() * 1000.0;

        let tv = Instant::now();
        let slots = make_linear_slots(&draft_toks, eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
        verify_ms += tv.elapsed().as_secs_f64() * 1000.0;

        let mut accepted = 1usize;
        let mut bonus_tok = preds[0];
        for i in 0..(block_size - 1) {
            if preds[i] == draft_toks[i + 1] {
                accepted += 1;
                if i + 1 == block_size - 1 {
                    bonus_tok = preds[block_size - 1];
                }
            } else {
                bonus_tok = preds[i];
                break;
            }
        }

        let tc = Instant::now();
        let acc_slots: Vec<usize> = (0..accepted).collect();
        eng.commit_spec_accepted(&acc_slots, true).unwrap();
        commit_ms += tc.elapsed().as_secs_f64() * 1000.0;

        for i in 1..accepted {
            if generated.len() < max_new_tokens {
                generated.push(draft_toks[i]);
            }
        }
        if generated.len() < max_new_tokens {
            generated.push(bonus_tok);
        }
        next_tok = bonus_tok;
    }

    let tau = (generated.len().saturating_sub(1)) as f64 / rounds.max(1) as f64;
    (generated, tau, draft_ms, verify_ms, commit_ms, rounds)
}

#[test]
#[ignore]
fn gpu_phase3d_1_unified_kv_and_dflash2_verify() {
    let all_toks = load_tokens_u32(tokens_path(), Some(4096)).expect("load eval_32k.u32");
    let oracle_t64 = KvDiffFile::load(oracle_t64()).expect("load bf16_t64.kvdiff");

    let mut eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        4096,
        1024,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load Inkling2Engine");

    // 1. Unified colv KV Seamlessness Test: Prefill 32 tokens with TMA prefill -> Decode 32 tokens with W=1 & W=8!
    eng.reset_state().unwrap();
    let mut cand_map: HashMap<u32, Vec<f32>> = HashMap::new();
    let sample_first: std::collections::HashSet<u32> = (0..32u32).collect();
    let pre = eng.forward_chunk_sampled(&all_toks[..32], &sample_first).unwrap();
    cand_map.extend(pre);
    // Continue seamlessly with 4x W=8 fast decode steps (positions 32..64)!
    for chunk in 0..4 {
        let off = 32 + chunk * 8;
        let lps = eng.decode_step_fast_logprobs(&all_toks[off..off + 8], 1, 1).unwrap();
        for (i, lp) in lps.into_iter().enumerate() {
            cand_map.insert((off + i) as u32, lp);
        }
    }
    let m = evaluate_parity_against_oracle(&oracle_t64, &all_toks[..64], &cand_map);
    println!(
        "[TEST 1] Unified colv Prefill(32)->FastDecodeW8(32): top-1={}/{} ({:.2}%), mean_KL={:.6}, max_KL={:.6}",
        m.top1_matches, m.positions_compared, m.top1_pct(), m.mean_kl, m.max_kl
    );
    assert!(m.top1_pct() >= 95.0 && m.mean_kl <= 0.012, "Unified colv prefill->decode failed parity: {m:?}");

    // 2. Diverse-Token W=8 / W=12 / W=16 Decode Benchmark (ctx=128)
    for &w in &[8usize, 12, 16] {
        let (ms, tok_s, mean_ue) = eng.bench_decode_diverse(&all_toks[256..], 128, w, 32).unwrap();
        println!(
            "[TEST 2] Diverse-Token Decode ctx=128 W={w:2}: {ms:.3} ms/step ({tok_s:.1} raw tok/s, mean |union E|={mean_ue:.1})"
        );
    }

    // 3. Attach Native SM120a DFlash 2 Drafter & Probe Alignment Variants on Real Prompt
    eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
    let prompt = &all_toks[..256];

    // Baseline greedy W=1 spec-OFF (64 generated tokens)
    eng.reset_state().unwrap();
    let first_logits = eng.prefill_prompt_logits(prompt).unwrap();
    let mut baseline = vec![argmax(&first_logits)];
    let mut cur_tok = baseline[0];
    let t_base = Instant::now();
    for _ in 1..64 {
        let logits = eng.decode_step_w1_logits(cur_tok, false).unwrap();
        cur_tok = argmax(&logits);
        baseline.push(cur_tok);
    }
    let base_ms = t_base.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[TEST 3A] Baseline W=1 Spec-OFF (64 toks): {:.1} ms ({:.1} tok/s), first 12 toks={:?}",
        base_ms,
        63.0 * 1000.0 / base_ms,
        &baseline[..12]
    );

    // Baseline greedy W=8 spec-OFF (accept 1 token/step via verify_spec_batch_logits with dummy suffix)
    // Proves exact same FP16 TC arithmetic -> DFlash 2 spec-ON MUST be 100% bit-identical to this!
    eng.reset_state().unwrap();
    let first_logits_w8 = eng.prefill_prompt_logits(prompt).unwrap();
    let mut baseline_w8 = vec![argmax(&first_logits_w8)];
    let mut cur_w8 = baseline_w8[0];
    let vocab = eng.unpadded_vocab_size();
    for _ in 1..64 {
        let dummy = [cur_w8, 0, 0, 0, 0, 0, 0, 0];
        let slots = make_linear_slots(&dummy, eng.seq_len());
        let l = eng.verify_spec_batch_logits(&slots, None).unwrap();
        eng.commit_spec_accepted(&[0], false).unwrap();
        cur_w8 = argmax(&l[0..vocab]);
        baseline_w8.push(cur_w8);
    }
    let w1_vs_w8_diff = baseline.iter().zip(baseline_w8.iter()).position(|(a, b)| a != b);
    println!("[TEST 3B] W=1 vs W=8-batch-1tok diff pos={w1_vs_w8_diff:?}");

    // 4. Steady-State CUDA-Graphed DFlash 2 Greedy Verification on Rust Code (256 toks) + Profile!
    let code_prompt: [u32; 26] = [
        3711, 149878, 154603, 179358, 150131, 149882, 151077, 154767, 151306, 149894, 149878,
        158099, 163460, 149879, 149900, 68341, 150473, 11, 150735, 150819, 152408, 13, 68014,
        68790, 4802, 198,
    ];
    eng.set_dflash_tap_mode(4);
    eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

    // Baseline greedy W=8 spec-OFF (128 tokens)
    eng.reset_state().unwrap();
    let code_l0 = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let mut code_base = vec![argmax(&code_l0)];
    let mut cur_c = code_base[0];
    for _ in 1..128 {
        let dummy = [cur_c, 0, 0, 0, 0, 0, 0, 0];
        let slots = make_linear_slots(&dummy, eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
        eng.commit_spec_accepted(&[0], false).unwrap();
        cur_c = preds[0];
        code_base.push(cur_c);
    }

    // Warmup run (captures DFlash 2 & Verify CUDA Graphs!)
    let _ = run_greedy_dflash2_fast(&mut eng, &code_prompt, 32, 8);

    // Timed steady-state runs for B=8, B=12, B=16!
    for &b in &[8usize, 12, 16] {
        // Warmup graph for this B
        let _ = run_greedy_dflash2_fast(&mut eng, &code_prompt, 32, b);
        let (gen, tau, d_ms, v_ms, c_ms, rounds) = run_greedy_dflash2_fast(&mut eng, &code_prompt, 128, b);
        let exact = gen == code_base;
        let diff = gen.iter().zip(code_base.iter()).position(|(a, b)| a != b);
        let tot_ms = d_ms + v_ms + c_ms;
        println!(
            "[DFLASH2 GRAPHED B={b:2}] 128 toks: tau={tau:.2} ({rounds} rds), draft={:.3}ms/blk, verify={:.3}ms/blk, commit={:.3}ms/blk, eff={:.1} tok/s | bit_exact={exact} (diff={diff:?})",
            d_ms / rounds as f64,
            v_ms / rounds as f64,
            c_ms / rounds as f64,
            127.0 * 1000.0 / tot_ms,
        );
        assert!(exact, "DFlash 2 B={b} MUST be 100% bit-exact with spec-OFF!");
    }

    // Profile diverse-token W=8 decode kernels to see exact per-kernel ms!
    println!("\n--- Diverse-Token W=8 Decode Per-Kernel Profile (ctx=128) ---");
    eng.profile_decode_batch(&all_toks[256..264], 128, 1, 1).unwrap();
}
