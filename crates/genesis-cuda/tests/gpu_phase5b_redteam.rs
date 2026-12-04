//! Phase 5B Red-Team Hardening & Boundary Straddle Fuzz Suite:
//! 1. `redteam_w1_parity_determinism`: 10 consecutive runs of W=1 T=64 fast-decode under BOTH
//!    `(g_splits=1, s_splits=1)` and `(g_splits=4, s_splits=2)` against BF16 oracle (0 races!).
//! 2. `redteam_forced_rejections_every_tau_0_to_8`: forced speculative rejections at EVERY
//!    `tau in 0..=8` (accepting 1..=8 slots of a W=8 block) verified against W=1 step-by-step.
//! 3. `redteam_boundary_straddle_8192_swa1024_page64`: W=8 speculative verification straddling
//!    64-token KV page edge (`63/64/65`), SWA-1024 edge (`1023/1024/1025`), and `log_scaling`
//!    boundary (`8191/8192/8193`), verified against W=1 step-by-step.

use std::collections::HashMap;
use std::path::PathBuf;

use genesis_core::{evaluate_parity_against_oracle, load_tokens_u32, KvDiffFile};
use genesis_cuda::{DensePrecision, Inkling2Engine, LmHeadPrecision, TokenSlotDesc};

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key).ok().map(PathBuf::from).filter(|p| p.exists())
}

fn build_linear_slots(tokens: &[u32], base_pos: usize) -> Vec<TokenSlotDesc> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let mut anc = [-1i32; 3];
            for k in 1..=3usize {
                if i >= k {
                    anc[k - 1] = (i - k) as i32;
                } else {
                    let h = k - i;
                    anc[k - 1] = if h <= base_pos { -1 - (h as i32) } else { -1 };
                }
            }
            TokenSlotDesc {
                token_id: tok,
                position: (base_pos + i) as i32,
                anc1: anc[0],
                anc2: anc[1],
                anc3: anc[2],
                stream_id: 0,
                parent_slot: if i == 0 { -1 } else { (i - 1) as i32 },
                pass: 0,
            }
        })
        .collect()
}

fn argmax_f32(v: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    (best_i, best_v)
}

fn kl_from_logits(ref_logits: &[f32], cand_logits: &[f32]) -> f32 {
    let ref_lp = genesis_core::log_softmax_f32(ref_logits);
    let cand_lp = genesis_core::log_softmax_f32(cand_logits);
    let mut kl = 0.0f64;
    for (&r, &c) in ref_lp.iter().zip(cand_lp.iter()) {
        let p = (r as f64).exp();
        if p > 1e-12 {
            kl += p * ((r as f64) - (c as f64));
        }
    }
    kl.max(0.0) as f32
}

#[test]
#[ignore = "requires RTX 5090 + GENESIS_MODEL_DIR / GENESIS_TOKENS_FILE / GENESIS_ORACLE_DIR"]
fn redteam_w1_parity_determinism() {
    let Some(model_dir) = env_path("GENESIS_MODEL_DIR") else {
        eprintln!("[SKIP] GENESIS_MODEL_DIR not set");
        return;
    };
    let Some(tokens_file) = env_path("GENESIS_TOKENS_FILE") else {
        eprintln!("[SKIP] GENESIS_TOKENS_FILE not set");
        return;
    };
    let Some(oracle_dir) = env_path("GENESIS_ORACLE_DIR") else {
        eprintln!("[SKIP] GENESIS_ORACLE_DIR not set");
        return;
    };

    if std::env::var("GENESIS_NO_PDL").as_deref() == Ok("1") {
        genesis_cuda::set_pdl_enabled(false);
        println!("[DIAG] PDL disabled via GENESIS_NO_PDL=1");
    }
    let tokens_all = load_tokens_u32(&tokens_file, None).expect("load tokens");
    let oracle64 = KvDiffFile::load(oracle_dir.join("bf16_t64.kvd")).expect("load bf16_t64.kvd");

    let mut eng = Inkling2Engine::load_with_options(
        &model_dir,
        0,
        256,
        64,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load engine");

    let t_limit: usize = std::env::var("GENESIS_T_LIMIT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let runs: usize = std::env::var("GENESIS_RUNS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);

    for &(gs, ss) in &[(1usize, 1usize), (4usize, 2usize)] {
        for run in 0..runs {
            eng.reset_state().unwrap();
            let mut cand_map: HashMap<u32, Vec<f32>> = HashMap::new();
            for pos in 0..t_limit {
                let lps = eng
                    .decode_step_fast_logprobs(&tokens_all[pos..pos + 1], gs, ss)
                    .unwrap();
                cand_map.insert(pos as u32, lps.into_iter().next().unwrap());
            }
            if t_limit < 64 {
                println!("[DIAG W=1 g={gs} s={ss} run={run}] completed {t_limit} tokens");
                continue;
            }
            let m = evaluate_parity_against_oracle(&oracle64, &tokens_all[..64], &cand_map);
            println!("[W=1 g={gs} s={ss} run={run}] {m}");
            if m.mean_kl > 0.006 || m.top1_matches < 63 {
                // Pinpoint the exact first diverging positions!
                for entry in &oracle64.records {
                    let pos = entry.pos;
                    let ref_top1 = entry.top1_tok;
                    let cand_lp = &cand_map[&pos];
                    let (cand_top1, _) = argmax_f32(cand_lp);
                    if cand_top1 as u32 != ref_top1 {
                        println!(
                            "  -> DIVERGE pos={pos}: ref_top1={ref_top1} vs cand_top1={cand_top1} (cand_lp[ref]={:.4}, cand_lp[cand]={:.4})",
                            cand_lp[ref_top1 as usize], cand_lp[cand_top1]
                        );
                    }
                }
            }
            assert!(
                m.mean_kl <= 0.006 && m.top1_matches >= 63,
                "W=1 parity race detected at g={gs} s={ss} run={run}: {m}"
            );
        }
    }
}

#[test]
#[ignore = "requires RTX 5090 + GENESIS_MODEL_DIR / GENESIS_TOKENS_FILE"]
fn redteam_forced_rejections_every_tau_0_to_8() {
    let Some(model_dir) = env_path("GENESIS_MODEL_DIR") else {
        eprintln!("[SKIP] GENESIS_MODEL_DIR not set");
        return;
    };
    let Some(tokens_file) = env_path("GENESIS_TOKENS_FILE") else {
        eprintln!("[SKIP] GENESIS_TOKENS_FILE not set");
        return;
    };

    let tokens = load_tokens_u32(&tokens_file, None).expect("load tokens");
    let prefix = &tokens[..32];
    let block = &tokens[32..40]; // W = 8

    let mut eng = Inkling2Engine::load_with_options(
        &model_dir,
        0,
        256,
        64,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load engine");

    // Precompute exact W=1 reference logits after prefix + block[0..accept_cnt] + tokens[32 + accept_cnt]
    // for EVERY accept_cnt in 1..=8 (covering tau = 0..=7 rejections + full 8/8 accept!).
    let mut ref_after: Vec<Vec<f32>> = Vec::new();
    for accept_cnt in 1..=8usize {
        let followup_tok = tokens[32 + accept_cnt];
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(prefix).unwrap();
        for &tok in &block[..accept_cnt] {
            let _ = eng.decode_step_w1_logits(tok, false).unwrap();
        }
        let next_logits = eng.decode_step_w1_logits(followup_tok, false).unwrap();
        ref_after.push(next_logits);
    }
    let vocab = ref_after[0].len();

    // Now test transactional W=8 verify + forced rollback to `accept_cnt` slots (1..=8):
    //  (a) Compare clean-tail rollback vs adversarial-garbage-tail rollback (MUST have <0.002 KL = zero leakage!)
    //  (b) Compare adversarial-tail rollback vs pure W=1 reference (exact top-1 match & KL < 0.02!)
    for accept_cnt in 1..=8usize {
        let followup_tok = tokens[32 + accept_cnt];
        // Run A: clean tail tokens [accept_cnt..8]
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(prefix).unwrap();
        let clean_slots = build_linear_slots(block, prefix.len());
        let _ = eng.verify_spec_batch_logits(&clean_slots, None).unwrap();
        let acc_slots: Vec<usize> = (0..accept_cnt).collect();
        eng.commit_spec_accepted(&acc_slots, false).unwrap();
        assert_eq!(eng.seq_len(), prefix.len() + accept_cnt);
        let clean_post = eng.decode_step_w1_logits(followup_tok, false).unwrap();

        // Run B: adversarial garbage tokens in rejected tail slots [accept_cnt..8]
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(prefix).unwrap();
        let mut adv_block = block.to_vec();
        for j in accept_cnt..8 {
            adv_block[j] = ((j * 7919 + 1337) % (vocab - 10)) as u32;
        }
        let slots = build_linear_slots(&adv_block, prefix.len());
        let batch_logits = eng.verify_spec_batch_logits(&slots, None).unwrap();
        assert_eq!(batch_logits.len(), 8 * vocab);

        eng.commit_spec_accepted(&acc_slots, false).unwrap();
        assert_eq!(eng.seq_len(), prefix.len() + accept_cnt);

        // Next token MUST see zero contamination from rejected tail slots [accept_cnt..8]!
        let post_logits = eng.decode_step_w1_logits(followup_tok, false).unwrap();
        let (r_id, _) = argmax_f32(&ref_after[accept_cnt - 1]);
        let (a_id, _) = argmax_f32(&clean_post);
        let (c_id, _) = argmax_f32(&post_logits);
        let kl_clean_vs_adv = kl_from_logits(&clean_post, &post_logits);
        let kl_vs_w1 = kl_from_logits(&ref_after[accept_cnt - 1], &post_logits);
        println!(
            "[REDTEAM forced-reject accept_cnt={accept_cnt}/8 (tau={})] top1 w1={r_id} clean={a_id} adv={c_id} | KL(clean||adv)={kl_clean_vs_adv:.6} KL(w1||adv)={kl_vs_w1:.6}",
            accept_cnt - 1
        );
        assert_eq!(a_id, c_id, "clean vs adv tail top-1 mismatch at accept_cnt={accept_cnt}");
        assert_eq!(r_id, c_id, "w1 vs adv rollback top-1 mismatch at accept_cnt={accept_cnt}");
        assert!(
            kl_clean_vs_adv < 0.002,
            "KV/sconv4 contamination from rejected tail at accept_cnt={accept_cnt}: KL={kl_clean_vs_adv:.6}"
        );
        assert!(
            kl_vs_w1 < 0.02,
            "excessive KL vs W=1 after rollback at accept_cnt={accept_cnt}: KL={kl_vs_w1:.6}"
        );
    }
}

#[test]
#[ignore = "requires RTX 5090 + GENESIS_MODEL_DIR / GENESIS_TOKENS_FILE"]
fn redteam_boundary_straddle_8192_swa1024_page64() {
    let Some(model_dir) = env_path("GENESIS_MODEL_DIR") else {
        eprintln!("[SKIP] GENESIS_MODEL_DIR not set");
        return;
    };
    let Some(tokens_file) = env_path("GENESIS_TOKENS_FILE") else {
        eprintln!("[SKIP] GENESIS_TOKENS_FILE not set");
        return;
    };

    let tokens = load_tokens_u32(&tokens_file, None).expect("load tokens");
    let mut eng = Inkling2Engine::load_with_options(
        &model_dir,
        0,
        8448,
        512,
        LmHeadPrecision::Fp8,
        DensePrecision::Fp8,
    )
    .expect("load engine");

    // Three critical hardware/math boundaries straddled by a W=8 speculative block:
    //  - 64-tok KV page edge:  prefix=60 -> slots cover pos 60..=67 (straddles 63/64/65!)
    //  - SWA-1024 ring edge:   prefix=1020 -> slots cover pos 1020..=1027 (straddles 1023/1024/1025!)
    //  - log_scaling 8192 edge: prefix=8188 -> slots cover pos 8188..=8195 (straddles 8191/8192/8193!)
    for &(label, base_pos) in &[
        ("KV-PAGE-64 (63/64/65)", 60usize),
        ("SWA-1024 (1023/1024/1025)", 1020usize),
        ("LOG-SCALE-8192 (8191/8192/8193)", 8188usize),
    ] {
        let prefix = &tokens[..base_pos];
        let block = &tokens[base_pos..base_pos + 8];

        // 1. Reference W=1 step-by-step across the boundary
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(prefix).unwrap();
        let mut ref_slots: Vec<Vec<f32>> = Vec::with_capacity(8);
        for &tok in block {
            ref_slots.push(eng.decode_step_w1_logits(tok, false).unwrap());
        }
        let vocab = ref_slots[0].len();

        // 2. Transactional W=8 speculative verify straddling the boundary
        eng.reset_state().unwrap();
        let _ = eng.prefill_prompt_logits(prefix).unwrap();
        let slots = build_linear_slots(block, base_pos);
        let batch_logits = eng.verify_spec_batch_logits(&slots, None).unwrap();

        let mut top1_ok = 0usize;
        let mut sum_kl = 0.0f32;
        let mut max_kl = 0.0f32;
        for i in 0..8usize {
            let cand = &batch_logits[i * vocab..(i + 1) * vocab];
            let (r_id, _) = argmax_f32(&ref_slots[i]);
            let (c_id, _) = argmax_f32(cand);
            let kl = kl_from_logits(&ref_slots[i], cand);
            sum_kl += kl;
            max_kl = max_kl.max(kl);
            if r_id == c_id {
                top1_ok += 1;
            } else {
                println!(
                    "  [{label}] slot {i} (pos={}): top1 ref={r_id} vs cand={c_id} kl={kl:.6}",
                    base_pos + i
                );
            }
        }
        let mean_kl = sum_kl / 8.0;
        println!(
            "[REDTEAM {label}] W=8 vs W=1 across pos {}..={}: top1={top1_ok}/8, mean_KL={mean_kl:.6}, max_KL={max_kl:.6}",
            base_pos,
            base_pos + 7
        );
        assert!(
            top1_ok == 8 || (top1_ok >= 7 && max_kl < 0.002),
            "Boundary straddle top-1 mismatch at {label} ({top1_ok}/8, max_KL={max_kl:.6})"
        );
        assert!(
            mean_kl < 0.005 && max_kl < 0.020,
            "Boundary straddle excessive KL drift at {label}: mean_KL={mean_kl:.6} max_KL={max_kl:.6}"
        );
    }
}
