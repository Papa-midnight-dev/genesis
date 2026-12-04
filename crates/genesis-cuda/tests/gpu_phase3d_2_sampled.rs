use genesis_core::spec_decode::{
    uniform_open01, NucleusDist, SampleConfig, SampledDiagStats, SpecTreePlan,
};
use genesis_cuda::{
    DensePrecision, DFlash2Options, Inkling2Engine, LmHeadPrecision, TokenSlotDesc,
};
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn model_dir() -> String { env_or("GENESIS_MODEL_DIR", "./models/inkling-2-mini") }
fn dflash_dir() -> String { env_or("GENESIS_DRAFTER_DIR", "./models/dflash2") }

fn slots_from_tree(plan: &SpecTreePlan, base_pos: usize) -> Vec<TokenSlotDesc> {
    plan.tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let mut anc = [-1i32; 3];
            let mut cur = i as i32;
            let mut hist_off = 0usize;
            for a in &mut anc {
                if cur >= 0 && plan.parent_slots[cur as usize] >= 0 {
                    cur = plan.parent_slots[cur as usize];
                    *a = cur;
                } else {
                    cur = -1;
                    hist_off += 1;
                    *a = if hist_off <= base_pos {
                        -1 - (hist_off as i32)
                    } else {
                        -1
                    };
                }
            }
            TokenSlotDesc {
                token_id: tok,
                position: (base_pos + plan.depths[i]) as i32,
                anc1: anc[0],
                anc2: anc[1],
                anc3: anc[2],
                stream_id: 0,
                parent_slot: plan.parent_slots[i],
                pass: 0,
            }
        })
        .collect()
}

/// Run Spec-OFF baseline under exact Gumbel-Max CRN (same FP16-TC `W=8` kernel as spec-ON,
/// accepting 1 token/step -> proves 100% bit-exact sampled equivalence Spec-ON == Spec-OFF!).
fn run_spec_off_gumbel(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    cfg: SampleConfig,
) -> (Vec<u32>, f64) {
    eng.reset_state().unwrap();
    let vocab = eng.unpadded_vocab_size();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let p0 = NucleusDist::from_logits(&l0, cfg.temperature, cfg.top_p);
    let mut cur = p0.sample_gumbel_max(cfg.seed, prompt.len() - 1);
    let mut gen = vec![cur];

    let t0 = Instant::now();
    for _ in 1..max_new {
        let pos = eng.seq_len();
        let plan = SpecTreePlan::linear(&[cur, 0, 0, 0, 0, 0, 0, 0]);
        let slots = slots_from_tree(&plan, pos);
        let logits = eng.verify_spec_batch_logits(&slots, None).unwrap();
        eng.commit_spec_accepted(&[0], false).unwrap();
        let p = NucleusDist::from_logits(&logits[..vocab], cfg.temperature, cfg.top_p);
        cur = p.sample_gumbel_max(cfg.seed, pos);
        gen.push(cur);
    }
    (gen, t0.elapsed().as_secs_f64() * 1000.0)
}

/// Run Leviathan/Chen rejection sampling with DFlash 2 conditioned proposal + 4-Counter Diagnostic!
#[allow(clippy::too_many_arguments)]
fn run_rejection_sampling_diag(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    block_size: usize,
    target_cfg: SampleConfig,
    draft_t_start: f32,
    draft_t_end: f32,
    draft_top_p: f32,
) -> (Vec<u32>, f64, f64, SampledDiagStats) {
    eng.reset_state().unwrap();
    let vocab = eng.unpadded_vocab_size();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let p0 = NucleusDist::from_logits(&l0, target_cfg.temperature, target_cfg.top_p);
    let mut cur = p0.sample_gumbel_max(target_cfg.seed, prompt.len() - 1);
    let mut prev_was_modal = cur == p0.argmax_tok;
    let mut gen = vec![cur];
    let mut diag = SampledDiagStats::default();
    let mut rounds = 0usize;
    let mut step_ctr = 0usize;

    let t_start = Instant::now();
    while gen.len() < max_new {
        rounds += 1;
        let base_pos = eng.seq_len();
        let draft_out = eng.draft_dflash2_block(cur, block_size).unwrap();

        // Sample conditioned chain `d_1..d_{B-1}` using exact DFlash 2 selector `score_candidates_given_prev`!
        let mut chain = vec![cur];
        let mut q_dists = Vec::with_capacity(block_size - 1);
        let mut prev_tok = cur;
        for i in 0..(block_size - 1) {
            let frac = if block_size > 2 {
                i as f32 / (block_size - 2) as f32
            } else {
                0.0
            };
            let td = draft_t_start + (draft_t_end - draft_t_start) * frac;
            let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, prev_tok);
            let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, td, draft_top_p);
            step_ctr += 1;
            let u = uniform_open01(target_cfg.seed ^ 0xA5A5, base_pos + i, step_ctr as u32);
            let d_tok = q.sample_categorical(u);
            chain.push(d_tok);
            q_dists.push(q);
            prev_tok = d_tok;
        }

        let plan = SpecTreePlan::linear(&chain);
        let slots = slots_from_tree(&plan, base_pos);
        let logits = eng.verify_spec_batch_logits(&slots, None).unwrap();

        let mut accepted = 1usize;
        let mut bonus_tok = 0u32;
        let mut next_modal = true;
        let mut cur_prev_modal = prev_was_modal;

        for i in 0..(block_size - 1) {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let p = NucleusDist::from_logits(row, target_cfg.temperature, target_cfg.top_p);
            let d_tok = chain[i + 1];
            let q = &q_dists[i];
            let pt = p.prob(d_tok);
            let qd = q.prob(d_tok);
            let ratio = if qd > 0.0 { (pt / qd).min(1.0) as f64 } else { 0.0 };
            step_ctr += 1;
            let u_acc = uniform_open01(target_cfg.seed ^ 0x5A5A, base_pos + i, step_ctr as u32);
            let acc = u_acc <= ratio;
            diag.record_step(i, cur_prev_modal, d_tok, &p, q, row[d_tok as usize], acc);

            if acc {
                accepted += 1;
                cur_prev_modal = d_tok == p.argmax_tok;
                if i + 1 == block_size - 1 {
                    let last_row = &logits[(block_size - 1) * vocab..block_size * vocab];
                    let p_last = NucleusDist::from_logits(last_row, target_cfg.temperature, target_cfg.top_p);
                    step_ctr += 1;
                    let u_b = uniform_open01(target_cfg.seed ^ 0x1357, base_pos + block_size - 1, step_ctr as u32);
                    bonus_tok = p_last.sample_categorical(u_b);
                    next_modal = bonus_tok == p_last.argmax_tok;
                }
            } else {
                step_ctr += 1;
                let u_res = uniform_open01(target_cfg.seed ^ 0x2468, base_pos + i, step_ctr as u32);
                bonus_tok = p.sample_residual(q, u_res);
                next_modal = bonus_tok == p.argmax_tok;
                break;
            }
        }

        let acc_slots: Vec<usize> = (0..accepted).collect();
        eng.commit_spec_accepted(&acc_slots, true).unwrap();
        for &tok in &chain[1..accepted] {
            if gen.len() < max_new {
                gen.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus_tok);
        }
        cur = bonus_tok;
        prev_was_modal = next_modal;
    }
    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let tau = (gen.len() - 1) as f64 / rounds.max(1) as f64;
    let tok_s = (gen.len() - 1) as f64 * 1000.0 / elapsed_ms;
    (gen, tau, tok_s, diag)
}

/// Run Exact Gumbel-Max CRN Speculative Decoding (Linear `B=8/12` OR Entropy-Triggered 2-Branch Tree `W<=16`)!
/// Proves 100% BIT-EXACT equivalence (`Spec-ON == Spec-OFF`) for the exact same PRNG seed!
#[allow(clippy::too_many_arguments)]
fn run_gumbel_crn_spec(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    block_size: usize,
    target_cfg: SampleConfig,
    draft_t: f32,
    draft_top_p: f32,
    tree_entropy_thresh: Option<f32>, // None = linear, Some(H) = 2-branch tree inside W=16!
) -> (Vec<u32>, f64, f64, usize, usize, SampledDiagStats) {
    eng.reset_state().unwrap();
    let vocab = eng.unpadded_vocab_size();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let p0 = NucleusDist::from_logits(&l0, target_cfg.temperature, target_cfg.top_p);
    let mut cur = p0.sample_gumbel_max(target_cfg.seed, prompt.len() - 1);
    let mut prev_was_modal = cur == p0.argmax_tok;
    let mut gen = vec![cur];
    let mut diag = SampledDiagStats::default();
    let mut rounds = 0usize;
    let mut tree_rounds = 0usize;
    let mut alt_branch_wins = 0usize;

    let t_start = Instant::now();
    while gen.len() < max_new {
        rounds += 1;
        let base_pos = eng.seq_len();
        let draft_out = eng.draft_dflash2_block(cur, block_size).unwrap();

        // Trace primary chain under EXACT SAME Gumbel-Max CRN key `(seed, base_pos + i)`!
        let mut primary = vec![cur];
        let mut q_primary = Vec::with_capacity(block_size - 1);
        let mut split_info: Option<(usize, u32)> = None; // (split_parent_slot, alt_first_tok)
        let mut prev_tok = cur;

        for i in 0..(block_size - 1) {
            let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, prev_tok);
            let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, draft_t, draft_top_p);
            let (top1, top2_opt) = q.sample_gumbel_top2(target_cfg.seed, base_pos + i);
            if split_info.is_none() {
                if let Some(h_thr) = tree_entropy_thresh {
                    if q.raw_entropy > h_thr {
                        if let Some(alt_tok) = top2_opt {
                            if alt_tok != top1 {
                                split_info = Some((i, alt_tok));
                            }
                        }
                    }
                }
            }
            primary.push(top1);
            q_primary.push(q);
            prev_tok = top1;
        }

        // Optional zero-extra-forward-pass 2nd branch using `score_candidates_given_prev` (< 5 us on CPU!)
        let plan = if let Some((split_parent, alt_first)) = split_info {
            let max_alt = (16usize.saturating_sub(block_size)).min(block_size - 1 - split_parent);
            if max_alt >= 1 {
                tree_rounds += 1;
                let mut alt_chain = Vec::with_capacity(max_alt);
                alt_chain.push(alt_first);
                let mut aprev = alt_first;
                for j in 1..max_alt {
                    let i = split_parent + j;
                    let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, aprev);
                    let q_alt = NucleusDist::from_candidates(
                        &draft_out.cand_ids[i],
                        &scores,
                        draft_t,
                        draft_top_p,
                    );
                    let tok_alt = q_alt.sample_gumbel_max(target_cfg.seed, base_pos + i);
                    alt_chain.push(tok_alt);
                    aprev = tok_alt;
                }
                SpecTreePlan::two_branch(&primary, split_parent, &alt_chain)
            } else {
                SpecTreePlan::linear(&primary)
            }
        } else {
            SpecTreePlan::linear(&primary)
        };

        let slots = slots_from_tree(&plan, base_pos);
        let mask_opt = if plan.is_linear() { None } else { Some(plan.tree_mask.as_slice()) };
        let logits = eng.verify_spec_batch_logits(&slots, mask_opt).unwrap();

        // Walk tree under exact Gumbel-Max CRN + record 4-counter diagnostic along primary path!
        let (acc_slots, emitted, bonus_tok) =
            plan.verify_gumbel_max(&logits, vocab, base_pos, target_cfg);
        if acc_slots.iter().any(|&s| s >= block_size) {
            alt_branch_wins += 1;
        }

        // Record primary-path diagnostics
        let mut cur_prev_modal = prev_was_modal;
        for i in 0..(block_size - 1) {
            let row = &logits[i * vocab..(i + 1) * vocab];
            let p = NucleusDist::from_logits(row, target_cfg.temperature, target_cfg.top_p);
            let x_star = p.sample_gumbel_max(target_cfg.seed, base_pos + i);
            let d_tok = primary[i + 1];
            let acc = d_tok == x_star;
            diag.record_step(i, cur_prev_modal, d_tok, &p, &q_primary[i], row[d_tok as usize], acc);
            cur_prev_modal = x_star == p.argmax_tok;
            if !acc {
                break;
            }
        }

        eng.commit_spec_accepted(&acc_slots, true).unwrap();
        for &tok in &emitted {
            if gen.len() < max_new {
                gen.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus_tok);
        }
        cur = bonus_tok;
        prev_was_modal = cur_prev_modal;
    }

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let tau = (gen.len() - 1) as f64 / rounds.max(1) as f64;
    let tok_s = (gen.len() - 1) as f64 * 1000.0 / elapsed_ms;
    (gen, tau, tok_s, tree_rounds, alt_branch_wins, diag)
}

/// Phase 3F-3: Full CUDA-Graphed GPU-Side Gumbel-Max CRN Speculative Decoding (Linear OR 2-Branch Tree)!
/// Zero 6.4–12.8 MB logits DtoH copy, zero CPU NucleusDist sort!
#[allow(clippy::too_many_arguments)]
fn run_gumbel_crn_spec_gpu(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    block_size: usize,
    target_cfg: SampleConfig,
    draft_t: f32,
    draft_top_p: f32,
    tree_entropy_thresh: Option<f32>,
) -> (Vec<u32>, f64, f64, usize, usize) {
    eng.reset_state().unwrap();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let mut cur = eng
        .sample_gumbel_gpu_from_host_logits(&l0, &[(prompt.len() - 1) as i32], target_cfg)
        .unwrap()[0];
    let mut gen = vec![cur];
    let mut rounds = 0usize;
    let mut tree_rounds = 0usize;
    let mut alt_branch_wins = 0usize;

    let t_start = Instant::now();
    while gen.len() < max_new {
        rounds += 1;
        let base_pos = eng.seq_len();
        let draft_out = eng.draft_dflash2_block(cur, block_size).unwrap();

        let mut primary = vec![cur];
        let mut split_info: Option<(usize, u32)> = None;
        let mut prev_tok = cur;
        for i in 0..(block_size - 1) {
            let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, prev_tok);
            let q = NucleusDist::from_candidates(&draft_out.cand_ids[i], &scores, draft_t, draft_top_p);
            let (top1, top2_opt) = q.sample_gumbel_top2(target_cfg.seed, base_pos + i);
            if split_info.is_none() {
                if let Some(h_thr) = tree_entropy_thresh {
                    if q.raw_entropy > h_thr {
                        if let Some(alt_tok) = top2_opt {
                            if alt_tok != top1 {
                                split_info = Some((i, alt_tok));
                            }
                        }
                    }
                }
            }
            primary.push(top1);
            prev_tok = top1;
        }

        let plan = if let Some((split_parent, alt_first)) = split_info {
            let max_alt = (16usize.saturating_sub(block_size)).min(block_size - 1 - split_parent);
            if max_alt >= 1 {
                tree_rounds += 1;
                let mut alt_chain = Vec::with_capacity(max_alt);
                alt_chain.push(alt_first);
                let mut aprev = alt_first;
                for j in 1..max_alt {
                    let i = split_parent + j;
                    let scores = eng.dflash2().unwrap().score_candidates_given_prev(&draft_out, i, aprev);
                    let q_alt = NucleusDist::from_candidates(
                        &draft_out.cand_ids[i],
                        &scores,
                        draft_t,
                        draft_top_p,
                    );
                    let tok_alt = q_alt.sample_gumbel_max(target_cfg.seed, base_pos + i);
                    alt_chain.push(tok_alt);
                    aprev = tok_alt;
                }
                SpecTreePlan::two_branch(&primary, split_parent, &alt_chain)
            } else {
                SpecTreePlan::linear(&primary)
            }
        } else {
            SpecTreePlan::linear(&primary)
        };

        let slots = slots_from_tree(&plan, base_pos);
        let mask_opt = if plan.is_linear() { None } else { Some(plan.tree_mask.as_slice()) };
        let winners = eng.verify_spec_batch_gumbel_gpu(&slots, mask_opt, target_cfg).unwrap();
        let (acc_slots, emitted, bonus_tok) = plan.verify_gumbel_from_winners(&winners);
        if acc_slots.iter().any(|&s| s >= block_size) {
            alt_branch_wins += 1;
        }

        eng.commit_spec_accepted(&acc_slots, true).unwrap();
        for &tok in &emitted {
            if gen.len() < max_new {
                gen.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus_tok);
        }
        cur = bonus_tok;
    }

    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let tau = (gen.len() - 1) as f64 / rounds.max(1) as f64;
    let tok_s = (gen.len() - 1) as f64 * 1000.0 / elapsed_ms;
    (gen, tau, tok_s, tree_rounds, alt_branch_wins)
}

#[test]
#[ignore]
fn gpu_phase3d_2_sampled_diag_and_crn_tree() {
    let mut eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        4096,
        1024,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load Inkling2Engine");
    eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
    eng.set_dflash_tap_mode(4);
    eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

    let code_prompt: [u32; 26] = [
        3711, 149878, 154603, 179358, 150131, 149882, 151077, 154767, 151306, 149894, 149878,
        158099, 163460, 149879, 149900, 68341, 150473, 11, 150735, 150819, 152408, 13, 68014,
        68790, 4802, 198,
    ];
    let vocab = eng.unpadded_vocab_size();

    // =========================================================================
    // TEST A: KV / sconv4 Prefix-Invariance & Partial-Rejection Rollback Proof!
    // =========================================================================
    // 1. Bisect determinism + prefix invariance (W=4 -> W=8 -> W=16)!
    let dummy16 = [17u32, 4, 33, 22, 68020, 146012, 55, 146010, 198, 220, 33, 44, 55, 66, 77, 88];
    let cmp_slots = |label: &str, n_rows: usize, ref_l: &[f32], cand: &[f32]| -> (usize, f32, f32, f64) {
        let mut max_diff = 0.0f32;
        let mut sum_diff = 0.0f64;
        let mut top1_ok = 0usize;
        let mut max_kl = 0.0f64;
        for r in 0..n_rows {
            let a = &ref_l[r * vocab..(r + 1) * vocab];
            let b = &cand[r * vocab..(r + 1) * vocab];
            let mut ai = 0; let mut av = f32::NEG_INFINITY;
            let mut bi = 0; let mut bv = f32::NEG_INFINITY;
            for i in 0..vocab {
                let d = (a[i] - b[i]).abs();
                max_diff = max_diff.max(d);
                sum_diff += d as f64;
                if a[i] > av { av = a[i]; ai = i; }
                if b[i] > bv { bv = b[i]; bi = i; }
            }
            if ai == bi { top1_ok += 1; }
            let la = genesis_core::log_softmax_f32(a);
            let lb = genesis_core::log_softmax_f32(b);
            let kl: f64 = la.iter().zip(lb.iter()).map(|(&x, &y)| (x as f64).exp() * (x as f64 - y as f64)).sum();
            max_kl = max_kl.max(kl);
        }
        let mean_diff = (sum_diff / (n_rows * vocab) as f64) as f32;
        println!("[PREFIX-INVARIANCE] {label}: top1={top1_ok}/{n_rows}, mean_diff={mean_diff:.6}, max_diff={max_diff:.6}, max_KL={max_kl:.8}");
        (top1_ok, mean_diff, max_diff, max_kl)
    };
    eng.reset_state().unwrap();
    let pf_a = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let w4_a = eng.verify_spec_batch_logits(&slots_from_tree(&SpecTreePlan::linear(&dummy16[..4]), eng.seq_len()), None).unwrap();
    let w4_b = eng.verify_spec_batch_logits(&slots_from_tree(&SpecTreePlan::linear(&dummy16[..4]), eng.seq_len()), None).unwrap();
    let w8_same = eng.verify_spec_batch_logits(&slots_from_tree(&SpecTreePlan::linear(&dummy16[..8]), eng.seq_len()), None).unwrap();
    let w16_same = eng.verify_spec_batch_logits(&slots_from_tree(&SpecTreePlan::linear(&dummy16[..16]), eng.seq_len()), None).unwrap();
    eng.reset_state().unwrap();
    let pf_b = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let _ = cmp_slots("Prefill(26) repeat", 1, &pf_a, &pf_b);
    let _ = cmp_slots("W=4 same-state repeat", 4, &w4_a, &w4_b);
    let _ = cmp_slots("W=4 vs W= 8 same-state", 4, &w4_a, &w8_same);
    let _ = cmp_slots("W=4 vs W=16 same-state", 4, &w4_a, &w16_same);

    // 2. Partial rejection rollback invariance: verify W=8, accept 3, drop 5, then verify next 8
    //    MUST be 100% bit-identical to verifying ONLY 3, committing 3, then verifying next 8!
    eng.reset_state().unwrap();
    let _ = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let p_clean = SpecTreePlan::linear(&dummy16[..3]);
    let _ = eng.verify_spec_batch_logits(&slots_from_tree(&p_clean, eng.seq_len()), None).unwrap();
    eng.commit_spec_accepted(&[0, 1, 2], false).unwrap();
    let p_next = SpecTreePlan::linear(&dummy16[8..16]);
    let clean_next = eng.verify_spec_batch_logits(&slots_from_tree(&p_next, eng.seq_len()), None).unwrap();

    eng.reset_state().unwrap();
    let _ = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let p_spec = SpecTreePlan::linear(&dummy16[..8]);
    let _ = eng.verify_spec_batch_logits(&slots_from_tree(&p_spec, eng.seq_len()), None).unwrap();
    eng.commit_spec_accepted(&[0, 1, 2], false).unwrap(); // reject slots 3..7!
    let dirty_next = eng.verify_spec_batch_logits(&slots_from_tree(&p_next, eng.seq_len()), None).unwrap();
    let mut rollback_max_diff = 0.0f32;
    for (a, b) in clean_next.iter().zip(dirty_next.iter()) {
        rollback_max_diff = rollback_max_diff.max((a - b).abs());
    }
    println!("[PARTIAL-REJECT INVARIANCE] clean(3) vs spec(8)->accept(3): max_abs_diff={rollback_max_diff:.8}");
    assert!(rollback_max_diff == 0.0, "Partial-rejection rollback leaked state: {rollback_max_diff}!");

    // =========================================================================
    // TEST B: 4-Counter Sampled Diagnostic (T = 0.8, top_p = 0.95, 192 tokens)
    // =========================================================================
    let cfg = SampleConfig {
        temperature: 0.8,
        top_p: 0.95,
        seed: 0x2026_1201_CAFE_BEEF,
    };
    let n_gen = 192usize;

    // Warm up graphs before timing
    let _ = run_gumbel_crn_spec(&mut eng, &code_prompt, 32, 8, cfg, 0.8, 0.95, None);
    let _ = run_gumbel_crn_spec(&mut eng, &code_prompt, 32, 8, cfg, 0.8, 0.99, Some(0.5));

    // Ground-truth Spec-OFF Gumbel-Max CRN sequence (192 tokens @ T=0.8, top_p=0.95)
    let (base_toks, base_ms) = run_spec_off_gumbel(&mut eng, &code_prompt, n_gen, cfg);
    println!(
        "\n[SAMPLED BASELINE T=0.8 top_p=0.95] Spec-OFF (192 toks): {base_ms:.1} ms ({:.1} tok/s), first 10={:?}",
        (n_gen - 1) as f64 * 1000.0 / base_ms,
        &base_toks[..10],
    );

    // 1. Standard Rejection Sampling (T_d=0.8, top_p_d=0.95)
    let (_, tau_rs, tps_rs, diag_rs) =
        run_rejection_sampling_diag(&mut eng, &code_prompt, n_gen, 8, cfg, 0.8, 0.8, 0.95);
    println!("[1. RejSample T_d=0.80 p_d=0.95 B=8] tau={tau_rs:.2}, eff={tps_rs:.1} tok/s");
    println!("    {}", diag_rs.format_summary("RS-0.80-0.95"));

    // 2. Smooth Draft Proposal Sweep (top_p_d=0.99, T_d in {0.80, 0.70, anneal 0.80->0.60})
    for &(label, ts, te, pd) in &[
        ("RS-0.80-0.99", 0.80f32, 0.80f32, 0.99f32),
        ("RS-0.70-0.99", 0.70, 0.70, 0.99),
        ("RS-anneal-8->6", 0.80, 0.60, 0.99),
    ] {
        let (_, tau, tps, diag) =
            run_rejection_sampling_diag(&mut eng, &code_prompt, n_gen, 8, cfg, ts, te, pd);
        println!("[2. {label:14} B=8] tau={tau:.2}, eff={tps:.1} tok/s");
        println!("    {}", diag.format_summary(label));
    }

    // 3. Exact Gumbel-Max CRN Linear (B=8, T_d=0.80/0.99 & T_d=0.70/0.99) — MUST BE 100% BIT-EXACT!
    for &(label, b, td, pd) in &[
        ("CRN-Lin-B8-T0.80-p0.95", 8usize, 0.80f32, 0.95f32),
        ("CRN-Lin-B8-T0.80-p0.99", 8, 0.80, 0.99),
        ("CRN-Lin-B8-T0.70-p0.99", 8, 0.70, 0.99),
        ("CRN-Lin-B12-T0.80-p0.99", 12, 0.80, 0.99),
    ] {
        let (gen, tau, tps, _, _, diag) =
            run_gumbel_crn_spec(&mut eng, &code_prompt, n_gen, b, cfg, td, pd, None);
        let diff = gen.iter().zip(base_toks.iter()).position(|(a, b)| a != b);
        println!(
            "[3. {label:23}] tau={tau:.2}, eff={tps:.1} tok/s | bit_exact={} (diff={diff:?})",
            diff.is_none()
        );
        println!("    {}", diag.format_summary(label));
        assert_eq!(diff, None, "Gumbel-Max CRN {label} MUST be 100% bit-exact with Spec-OFF!");
    }

    // 4. Entropy-Triggered 2-Branch Token Tree inside W=16 (H_thr in {0.4, 0.6, 0.8}) — MUST BE 100% BIT-EXACT!
    for &h_thr in &[0.4f32, 0.6, 0.8] {
        let label = format!("CRN-Tree2-W16-H>{h_thr:.1}");
        let (gen, tau, tps, trds, awins, _diag) =
            run_gumbel_crn_spec(&mut eng, &code_prompt, n_gen, 8, cfg, 0.80, 0.99, Some(h_thr));
        let diff = gen.iter().zip(base_toks.iter()).position(|(a, b)| a != b);
        println!(
            "[4. {label:23}] tau={tau:.2}, eff={tps:.1} tok/s | tree_rds={trds}, alt_wins={awins} | bit_exact={} (diff={diff:?})",
            diff.is_none()
        );
        assert_eq!(diff, None, "Gumbel-Max CRN Tree {label} MUST be 100% bit-exact with Spec-OFF!");
    }

    // 5. Phase 3F-3: GPU-Side Gumbel-Max CRN inside CUDA Graphs (Linear & 2-Branch Tree) — MUST BE 100% BIT-EXACT!
    let _ = run_gumbel_crn_spec_gpu(&mut eng, &code_prompt, 32, 8, cfg, 0.80, 0.99, None);
    let _ = run_gumbel_crn_spec_gpu(&mut eng, &code_prompt, 32, 8, cfg, 0.80, 0.99, Some(0.6));
    let _ = run_gumbel_crn_spec_gpu(&mut eng, &code_prompt, 32, 12, cfg, 0.80, 0.99, None);
    for &(label, b, h_opt) in &[
        ("GPU-CRN-Lin-B8", 8usize, None),
        ("GPU-CRN-Lin-B12", 12, None),
        ("GPU-CRN-Tree2-H>0.4", 8, Some(0.4f32)),
        ("GPU-CRN-Tree2-H>0.6", 8, Some(0.6)),
        ("GPU-CRN-Tree2-H>0.8", 8, Some(0.8)),
    ] {
        let (gen, tau, tps, trds, awins) =
            run_gumbel_crn_spec_gpu(&mut eng, &code_prompt, n_gen, b, cfg, 0.80, 0.99, h_opt);
        let diff = gen.iter().zip(base_toks.iter()).position(|(a, b)| a != b);
        println!(
            "[5. {label:23}] tau={tau:.2}, eff={tps:.1} tok/s | tree_rds={trds}, alt_wins={awins} | bit_exact_vs_CPU_SpecOFF={} (diff={diff:?})",
            diff.is_none()
        );
        assert_eq!(diff, None, "GPU Gumbel-Max CRN {label} MUST be 100% bit-exact with CPU Spec-OFF!");
    }
}
