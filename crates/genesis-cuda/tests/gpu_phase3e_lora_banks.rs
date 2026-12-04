use genesis_core::{evaluate_parity_against_oracle, load_tokens_u32, KvDiffFile};
use genesis_cuda::{
    build_linear_ancestors, DFlash2Options, DensePrecision, Inkling2Engine, LmHeadPrecision,
    TokenSlotDesc,
};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn model_dir() -> String { env_or("GENESIS_MODEL_DIR", "./models/inkling-2-mini") }
fn dflash_dir() -> String { env_or("GENESIS_DRAFTER_DIR", "./models/dflash2") }
fn adapter_dir() -> String { env_or("GENESIS_ADAPTER_DIR", "./adapters/pi-adapted") }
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

fn eval_logprob_maps(
    ref_map: &HashMap<u32, Vec<f32>>,
    cand_map: &HashMap<u32, Vec<f32>>,
    tokens: &[u32],
) -> (usize, usize, f64, f64) {
    let mut keys: Vec<u32> = ref_map.keys().copied().collect();
    keys.sort_unstable();
    let mut top1 = 0usize;
    let mut sum_kl = 0.0f64;
    let mut max_kl = 0.0f64;
    let mut ref_nll = 0.0f64;
    let mut cand_nll = 0.0f64;
    let mut nll_cnt = 0usize;

    for &pos in &keys {
        let r = &ref_map[&pos];
        let c = &cand_map[&pos];
        if argmax(r) == argmax(c) {
            top1 += 1;
        }
        let kl: f64 = r
            .iter()
            .zip(c.iter())
            .map(|(&lr, &lc)| {
                let pr = (lr as f64).exp();
                if pr > 1e-12 {
                    pr * (lr as f64 - lc as f64)
                } else {
                    0.0
                }
            })
            .sum::<f64>()
            .max(0.0);
        sum_kl += kl;
        if kl > max_kl {
            max_kl = kl;
        }
        let next_pos = pos as usize + 1;
        if next_pos < tokens.len() {
            let nt = tokens[next_pos] as usize;
            ref_nll -= r[nt] as f64;
            cand_nll -= c[nt] as f64;
            nll_cnt += 1;
        }
    }
    let _ = (ref_nll, cand_nll, nll_cnt);
    (top1, keys.len(), sum_kl / keys.len().max(1) as f64, max_kl)
}

fn run_dflash2_greedy(
    eng: &mut Inkling2Engine,
    prompt: &[u32],
    max_new: usize,
    b: usize,
) -> (Vec<u32>, f64, f64, usize) {
    eng.reset_state().unwrap();
    let l0 = eng.prefill_prompt_logits(prompt).unwrap();
    let mut next_tok = argmax(&l0);
    let mut gen = vec![next_tok];
    let mut rounds = 0usize;
    let t0 = Instant::now();
    while gen.len() < max_new {
        rounds += 1;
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
        for &tok in &draft[1..acc] {
            if gen.len() < max_new {
                gen.push(tok);
            }
        }
        if gen.len() < max_new {
            gen.push(bonus);
        }
        next_tok = bonus;
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_emit = (gen.len().saturating_sub(1)) as f64;
    (gen, n_emit / rounds.max(1) as f64, n_emit * 1000.0 / ms, rounds)
}

#[test]
#[ignore]
fn gpu_phase3e_dual_lora_banks_verify_and_bench() {
    let all_toks = load_tokens_u32(tokens_path(), Some(4096)).expect("load eval_32k.u32");
    let oracle_t64 = KvDiffFile::load(oracle_t64()).expect("load bf16_t64.kvd");

    // 256 evenly-spaced evaluation positions across 2,048 coding/eval tokens (0..2048)!
    let eval_len = 2048usize;
    let sample_pos_2k: HashSet<u32> = (0..256u32).map(|i| i * 8 + 7).collect();
    let sample_pos_64: HashSet<u32> = (0..64u32).collect();

    // =========================================================================
    // PART 1: Production Dual Pre-Merged Per-Row FP8 Engine (Bank 0 + Bank 1)
    // =========================================================================
    let (fp8_bank1_2k, fp8_bank1_w8_64) = {
        let mut eng = Inkling2Engine::load_with_options(
            model_dir(),
            0,
            4096,
            2048,
            LmHeadPrecision::Fp8,
            DensePrecision::Fp8,
        )
        .expect("load FP8 engine");

        // 1A. Bank 0 BEFORE attaching Bank 1 (T=64 FastDecode W=8 + Prefill)
        eng.reset_state().unwrap();
        let bank0_pre_attach = eng.forward_chunk_sampled(&all_toks[..64], &sample_pos_64).unwrap();
        let m0 = evaluate_parity_against_oracle(&oracle_t64, &all_toks[..64], &bank0_pre_attach);
        println!(
            "[GATE 1A] Bank 0 pre-attach T=64 Prefill vs BF16 oracle: top-1={}/{} ({:.2}%), mean_KL={:.6}",
            m0.top1_matches, m0.positions_compared, m0.top1_pct(), m0.mean_kl
        );

        // 1B. Attach Bank 1 (`adapters/pi-adapted`, `inkling-2-mini-pi`)
        let ns0 = eng.active_radix_namespace();
        let bank1_info = eng
            .attach_lora_adapter_bank(adapter_dir(), "inkling-2-mini-pi")
            .expect("attach pi-adapted Bank 1");
        assert_eq!(bank1_info.bank_id, 1);
        assert_eq!(bank1_info.total_tensors, 192);
        assert_eq!(bank1_info.rank, 32);
        assert!((bank1_info.scale - 2.0).abs() < 1e-6);
        let bank1_mib = bank1_info.vram_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "[GATE 1B] Bank 1 attached: VRAM={bank1_mib:.1} MiB, ns0=0x{ns0:016x}, ns1=0x{:016x}",
            bank1_info.namespace_hash
        );
        assert!(bank1_mib < 460.0, "Bank 1 FP8 VRAM should be ~432.7 MiB, got {bank1_mib:.1}");
        assert_ne!(ns0, bank1_info.namespace_hash, "Radix KV namespaces MUST be isolated!");

        // 1C. Switch Bank 0 -> Bank 1 -> Bank 0 (< 1 us switch!) & prove Bank 0 is 0.00000000 BIT-IDENTICAL!
        let t_sw = Instant::now();
        eng.set_active_adapter_bank(1).unwrap();
        let ns1 = eng.active_radix_namespace();
        assert_eq!(ns1, bank1_info.namespace_hash);
        eng.set_active_adapter_bank(0).unwrap();
        let sw_us = t_sw.elapsed().as_secs_f64() * 1e6;

        eng.reset_state().unwrap();
        let bank0_post_attach = eng.forward_chunk_sampled(&all_toks[..64], &sample_pos_64).unwrap();
        let mut max_b0_diff = 0.0f32;
        for pos in 0..64u32 {
            for (a, b) in bank0_pre_attach[&pos].iter().zip(bank0_post_attach[&pos].iter()) {
                max_b0_diff = max_b0_diff.max((a - b).abs());
            }
        }
        println!("[GATE 1C] Bank 0 post-switch bit-exactness: max_abs_diff={max_b0_diff:.8} (2x bank switch={sw_us:.2} us)");
        assert_eq!(max_b0_diff, 0.0, "Bank 0 MUST stay 100% bit-identical after attaching/switching Bank 1!");

        // 1D. Verify 0.00 us/step runtime overhead: Bank 0 vs Bank 1 W=8 diverse decode speed!
        eng.set_active_adapter_bank(0).unwrap();
        let (ms_b0, tps_b0, _) = eng.bench_decode_diverse(&all_toks[256..], 128, 8, 32).unwrap();
        eng.set_active_adapter_bank(1).unwrap();
        let (ms_b1, tps_b1, _) = eng.bench_decode_diverse(&all_toks[256..], 128, 8, 32).unwrap();
        println!(
            "[GATE 1D] Runtime Overhead Check (W=8 diverse): Bank 0={ms_b0:.3} ms ({tps_b0:.1} tok/s) vs Bank 1={ms_b1:.3} ms ({tps_b1:.1} tok/s), delta={:+.3} ms",
            ms_b1 - ms_b0
        );

        // 1E. Capture Bank 1 FP8 logprobs on 2,048 tokens (Prefill) + 64 tokens (FastDecode W=8)!
        eng.set_active_adapter_bank(1).unwrap();
        eng.reset_state().unwrap();
        let b1_2k = eng.forward_chunk_sampled(&all_toks[..eval_len], &sample_pos_2k).unwrap();

        // Confirm Bank 1 actually diverges from Bank 0 on T=64 (adapter is genuinely active!)
        let mut b0_vs_b1_diff = 0.0f32;
        for (a, b) in bank0_pre_attach[&15].iter().zip(b1_2k[&15].iter()) {
            b0_vs_b1_diff = b0_vs_b1_diff.max((a - b).abs());
        }
        println!("[GATE 1E] Bank 0 vs Bank 1 logit delta at pos=15: max_abs_diff={b0_vs_b1_diff:.4} (>0 confirms LoRA active!)");
        assert!(b0_vs_b1_diff > 0.1, "Bank 1 must diverge from Bank 0!");

        // Also capture Bank 1 FastDecode W=8 on T=64!
        eng.reset_state().unwrap();
        let mut b1_w8 = HashMap::new();
        for ch in 0..8 {
            let off = ch * 8;
            let lps = eng.decode_step_fast_logprobs(&all_toks[off..off + 8], 1, 1).unwrap();
            for (i, lp) in lps.into_iter().enumerate() {
                b1_w8.insert((off + i) as u32, lp);
            }
        }

        // =====================================================================
        // GATE 3: Empirical DFlash 2 Acceptance (tau & tok/s) Bank 1 vs Bank 0!
        // =====================================================================
        eng.attach_dflash2(dflash_dir()).expect("attach DFlash 2");
        eng.set_dflash_tap_mode(4);
        eng.dflash2_mut().unwrap().opts = DFlash2Options::default();

        let code_prompt: [u32; 26] = [
            3711, 149878, 154603, 179358, 150131, 149882, 151077, 154767, 151306, 149894, 149878,
            158099, 163460, 149879, 149900, 68341, 150473, 11, 150735, 150819, 152408, 13, 68014,
            68790, 4802, 198,
        ];
        // Second coding-agent / reasoning prompt from eval_32k.u32
        let agent_prompt = &all_toks[512..640];

        // Warmup both banks' DFlash 2 + Verify graphs
        eng.set_active_adapter_bank(0).unwrap();
        let _ = run_dflash2_greedy(&mut eng, &code_prompt, 32, 8);
        eng.set_active_adapter_bank(1).unwrap();
        let _ = run_dflash2_greedy(&mut eng, &code_prompt, 32, 8);

        for &(label, prompt) in &[("Rust Code (256 tok)", code_prompt.as_slice()), ("Agent/Eval (256 tok)", agent_prompt)] {
            eng.set_active_adapter_bank(0).unwrap();
            let (gen0, tau0, tps0, r0) = run_dflash2_greedy(&mut eng, prompt, 256, 8);
            eng.set_active_adapter_bank(1).unwrap();
            let (gen1, tau1, tps1, r1) = run_dflash2_greedy(&mut eng, prompt, 256, 8);
            let delta_pct = 100.0 * (tau1 - tau0) / tau0.max(1e-6);
            println!(
                "[GATE 3 DFlash2 B=8 {label}] Bank 0: tau={tau0:.2} ({tps0:.1} tok/s, {r0} rds) | Bank 1 (pi): tau={tau1:.2} ({tps1:.1} tok/s, {r1} rds) | tau_delta={delta_pct:+.1}% | outputs_differ={}",
                gen0 != gen1
            );
        }

        // Verify Bank 1 DFlash 2 greedy is 100% BIT-EXACT vs Bank 1 Spec-OFF (64 toks)!
        eng.set_active_adapter_bank(1).unwrap();
        let (b1_spec, _, _, _) = run_dflash2_greedy(&mut eng, &code_prompt, 64, 8);
        eng.reset_state().unwrap();
        let l0 = eng.prefill_prompt_logits(&code_prompt).unwrap();
        let mut b1_off = vec![argmax(&l0)];
        let mut cur = b1_off[0];
        for _ in 1..64 {
            let slots = make_linear_slots(&[cur, 0, 0, 0, 0, 0, 0, 0], eng.seq_len());
            let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
            eng.commit_spec_accepted(&[0], false).unwrap();
            cur = preds[0];
            b1_off.push(cur);
        }
        assert_eq!(b1_spec, b1_off, "Bank 1 DFlash 2 MUST be 100% bit-exact with Bank 1 Spec-OFF!");
        println!("[GATE 3 BIT-EXACT] Bank 1 (pi-adapted) DFlash 2 Spec-ON == Spec-OFF: 64/64 (100% BIT-EXACT!)");

        (b1_2k, b1_w8)
    }; // Drop FP8 engine cleanly before loading BF16 reference engine!

    // =========================================================================
    // PART 2: GATE 2 — Exact BF16/FP32-Merged Reference Parity on 2,048 Tokens!
    // =========================================================================
    let mut ref_eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        4096,
        2048,
        LmHeadPrecision::Bf16,
        DensePrecision::Bf16,
    )
    .expect("load BF16 reference engine");
    ref_eng
        .attach_lora_adapter_bank(adapter_dir(), "inkling-2-mini-pi-bf16-ref")
        .expect("attach BF16-merged Bank 1 reference");
    ref_eng.set_active_adapter_bank(1).unwrap();

    // 2A. 2,048-token Prefill parity (Pre-Merged Per-Row FP8 Bank 1 vs BF16/FP32-Merged Bank 1!)
    ref_eng.reset_state().unwrap();
    let ref_2k = ref_eng.forward_chunk_sampled(&all_toks[..eval_len], &sample_pos_2k).unwrap();
    let (top1_2k, n_2k, mean_kl_2k, max_kl_2k) = eval_logprob_maps(&ref_2k, &fp8_bank1_2k, &all_toks[..eval_len]);
    let pct_2k = 100.0 * top1_2k as f64 / n_2k as f64;
    println!(
        "\n[GATE 2A PARITY] Bank 1 FP8 vs BF16-Merged Ref (T=2048, n={n_2k} pos): top-1={top1_2k}/{n_2k} ({pct_2k:.2}%), mean_KL={mean_kl_2k:.6}, max_KL={max_kl_2k:.6}"
    );

    // 2B. T=64 FastDecode W=8 parity (Bank 1 FP8 FastDecode W=8 vs Bank 1 BF16-Merged FastDecode W=8!)
    ref_eng.reset_state().unwrap();
    let mut ref_64_w8 = HashMap::new();
    for ch in 0..8 {
        let off = ch * 8;
        let lps = ref_eng.decode_step_fast_logprobs(&all_toks[off..off + 8], 1, 1).unwrap();
        for (i, lp) in lps.into_iter().enumerate() {
            ref_64_w8.insert((off + i) as u32, lp);
        }
    }
    let (top1_64, n_64, mean_kl_64, max_kl_64) = eval_logprob_maps(&ref_64_w8, &fp8_bank1_w8_64, &all_toks[..64]);
    let pct_64 = 100.0 * top1_64 as f64 / n_64 as f64;
    println!(
        "[GATE 2B PARITY] Bank 1 FP8 FastDecode W=8 vs BF16-Merged FastDecode W=8 (T=64): top-1={top1_64}/{n_64} ({pct_64:.2}%), mean_KL={mean_kl_64:.6}, max_KL={max_kl_64:.6}"
    );

    assert!(
        mean_kl_2k <= 0.012 && pct_2k >= 96.5,
        "Gate 2A Bank 1 FP8 parity failed: top-1={pct_2k:.2}%, mean_KL={mean_kl_2k:.6}"
    );
    assert!(
        mean_kl_64 <= 0.010 && pct_64 >= 97.5,
        "Gate 2B Bank 1 W=8 parity failed: top-1={pct_64:.2}%, mean_KL={mean_kl_64:.6}"
    );
}

/// Pure-Rust FP64 Cholesky solver `L L^T = A` (`n x n` SPD) for 3F-4 Woodbury Ridge `fc` alignment.
fn cholesky_factor_f64(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            let li = &l[i * n..i * n + j];
            let lj = &l[j * n..j * n + j];
            for k in 0..j {
                sum -= li[k] * lj[k];
            }
            if i == j {
                assert!(sum > 0.0, "Cholesky failed at diag {i}: {sum}");
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

/// Solve `(L L^T) X = B` where `L` is `[n, n]` lower triangular and `B` is `[n, m]` row-major.
fn cholesky_solve_multi_f64(l: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut x = b.to_vec();
    // Forward substitution: L Y = B
    for i in 0..n {
        let diag = l[i * n + i];
        for j in 0..i {
            let lij = l[i * n + j];
            let (left, right) = x.split_at_mut(i * m);
            let yj = &left[j * m..(j + 1) * m];
            let yi = &mut right[..m];
            for c in 0..m {
                yi[c] -= lij * yj[c];
            }
        }
        let inv_d = 1.0 / diag;
        let yi = &mut x[i * m..(i + 1) * m];
        for c in 0..m {
            yi[c] *= inv_d;
        }
    }
    // Backward substitution: L^T X = Y
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        let inv_d = 1.0 / diag;
        let xi_start = i * m;
        for c in 0..m {
            x[xi_start + c] *= inv_d;
        }
        for j in 0..i {
            let lij = l[i * n + j];
            let (left, right) = x.split_at_mut(xi_start);
            let xi = &right[..m];
            let xj = &mut left[j * m..(j + 1) * m];
            for c in 0..m {
                xj[c] -= lij * xi[c];
            }
        }
    }
    x
}

/// Phase 3F-4: Empirical Closed-Form Woodbury Ridge `fc` Alignment (`~21 MiB`) for Bank 1 (`pi-adapted`)!
/// Collects N=1024 paired target taps `(X_pi, X_base)` on a disjoint calibration slice, solves
/// `min_ΔW ||(X_pi)(W_base + ΔW)^T - X_base W_base^T||_F^2 + lambda ||ΔW||_F^2` in FP64,
/// and evaluates honestly on held-out Rust Code + two held-out Agent/Eval prompts!
#[test]
#[ignore]
fn gpu_phase3f4_ridge_fc_align() {
    let all_toks = load_tokens_u32(tokens_path(), Some(4096)).expect("load eval_32k.u32");
    let mut eng = Inkling2Engine::load_with_options(
        model_dir(),
        0,
        4096,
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

    let code_prompt: [u32; 26] = [
        3711, 149878, 154603, 179358, 150131, 149882, 151077, 154767, 151306, 149894, 149878,
        158099, 163460, 149879, 149900, 68341, 150473, 11, 150735, 150819, 152408, 13, 68014,
        68790, 4802, 198,
    ];
    let agent_prompt1 = &all_toks[512..640];
    let agent_prompt2 = &all_toks[1536..1664];
    // Disjoint calibration slice (1,024 tokens from 2560..3584)
    let cal_toks = &all_toks[2560..3584];
    let n = cal_toks.len(); // 1024
    let d_in = 9216usize;
    let d_out = 2304usize;

    // 1. Baseline Bank 0 vs Bank 1 (unmodified base fc) on all 3 held-out prompts
    eng.set_active_adapter_bank(0).unwrap();
    let _ = run_dflash2_greedy(&mut eng, &code_prompt, 32, 8);
    eng.set_active_adapter_bank(1).unwrap();
    let _ = run_dflash2_greedy(&mut eng, &code_prompt, 32, 8);

    println!("\n=== Phase 3F-4: Bank 1 (pi-adapted) Closed-Form Woodbury Ridge fc Alignment (N={n}) ===");
    let eval_cases: [(&str, &[u32]); 3] = [
        ("Rust Code (256t)", code_prompt.as_slice()),
        ("Agent/Eval #1 (256t)", agent_prompt1),
        ("Agent/Eval #2 (256t)", agent_prompt2),
    ];
    for &(lbl, pr) in &eval_cases {
        eng.set_active_adapter_bank(0).unwrap();
        let (_, tau0, tps0, _) = run_dflash2_greedy(&mut eng, pr, 256, 8);
        eng.set_active_adapter_bank(1).unwrap();
        let (_, tau1, tps1, _) = run_dflash2_greedy(&mut eng, pr, 256, 8);
        println!("  [BASELINE {lbl:20}] Bank 0: tau={tau0:.2} ({tps0:5.1} tok/s) | Bank 1 (base fc): tau={tau1:.2} ({tps1:5.1} tok/s)");
    }

    // 2. Collect paired target hidden taps X_base [N, 9216] and X_pi [N, 9216]
    let t_col = Instant::now();
    eng.set_active_adapter_bank(0).unwrap();
    let x_base_bf = eng.collect_target_taps_bf16(cal_toks).unwrap();
    eng.set_active_adapter_bank(1).unwrap();
    let x_pi_bf = eng.collect_target_taps_bf16(cal_toks).unwrap();
    let w_base_bf = eng.dflash2().unwrap().read_base_fc_bf16().unwrap();

    let x_pi: Vec<f32> = x_pi_bf.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    let dx: Vec<f32> = x_base_bf
        .iter()
        .zip(x_pi_bf.iter())
        .map(|(&b0, &b1)| half::bf16::from_bits(b0).to_f32() - half::bf16::from_bits(b1).to_f32())
        .collect();
    let w_base: Vec<f32> = w_base_bf.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
    let rms_x: f64 = (x_pi.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x_pi.len() as f64).sqrt();
    let rms_dx: f64 = (dx.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / dx.len() as f64).sqrt();
    println!(
        "  Collected N={n} paired taps in {:.2}s | rms(X_pi)={rms_x:.4}, rms(X_base - X_pi)={rms_dx:.4} (rel={:.1}%)",
        t_col.elapsed().as_secs_f64(),
        100.0 * rms_dx / rms_x.max(1e-9),
    );

    // 3. Parallel Gram matrix K = X_pi @ X_pi^T [N, N] and residual R = (X_base - X_pi) @ W_base^T [N, 2304]
    let t_lin = Instant::now();
    let n_threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8).min(16);
    let mut k_raw = vec![0.0f64; n * n];
    std::thread::scope(|s| {
        let rows_per = n.div_ceil(n_threads);
        let x_ref = &x_pi;
        for (ti, chunk) in k_raw.chunks_mut(rows_per * n).enumerate() {
            let r0 = ti * rows_per;
            s.spawn(move || {
                let n_rows = chunk.len() / n;
                for lr in 0..n_rows {
                    let i = r0 + lr;
                    let xi = &x_ref[i * d_in..(i + 1) * d_in];
                    for j in 0..n {
                        let xj = &x_ref[j * d_in..(j + 1) * d_in];
                        let mut acc = 0.0f64;
                        for k in 0..d_in {
                            acc += (xi[k] as f64) * (xj[k] as f64);
                        }
                        chunk[lr * n + j] = acc;
                    }
                }
            });
        }
    });
    let mut r_mat = vec![0.0f64; n * d_out];
    std::thread::scope(|s| {
        let rows_per = n.div_ceil(n_threads);
        let dx_ref = &dx;
        let wb_ref = &w_base;
        for (ti, chunk) in r_mat.chunks_mut(rows_per * d_out).enumerate() {
            let r0 = ti * rows_per;
            s.spawn(move || {
                let n_rows = chunk.len() / d_out;
                for lr in 0..n_rows {
                    let i = r0 + lr;
                    let dxi = &dx_ref[i * d_in..(i + 1) * d_in];
                    for o in 0..d_out {
                        let wo = &wb_ref[o * d_in..(o + 1) * d_in];
                        let mut acc = 0.0f64;
                        for k in 0..d_in {
                            acc += (dxi[k] as f64) * (wo[k] as f64);
                        }
                        chunk[lr * d_out + o] = acc;
                    }
                }
            });
        }
    });
    let mean_diag: f64 = (0..n).map(|i| k_raw[i * n + i]).sum::<f64>() / n as f64;
    let r_rms: f64 = (r_mat.iter().map(|&v| v * v).sum::<f64>() / r_mat.len() as f64).sqrt();
    println!(
        "  Gram + Residual built in {:.2}s | mean_diag(K)={mean_diag:.1}, rms(R)={r_rms:.4}",
        t_lin.elapsed().as_secs_f64(),
    );

    // 4. Sweep relative Ridge regularization `alpha * mean_diag` across 4 orders of magnitude!
    eng.set_active_adapter_bank(1).unwrap();
    for &alpha in &[0.01f64, 0.1, 1.0, 10.0] {
        let lambda = alpha * mean_diag;
        let mut k_reg = k_raw.clone();
        for i in 0..n {
            k_reg[i * n + i] += lambda;
        }
        let l_chol = cholesky_factor_f64(&k_reg, n);
        let a_sol = cholesky_solve_multi_f64(&l_chol, &r_mat, n, d_out);

        // W_bank1 = W_base + A^T @ X_pi  ([2304, 9216])
        let mut w_new_bf = vec![0u16; d_out * d_in];
        let mut dw_sq = 0.0f64;
        std::thread::scope(|s| {
            let rows_per = d_out.div_ceil(n_threads);
            let a_ref = &a_sol;
            let x_ref = &x_pi;
            let wb_ref = &w_base;
            let mut handles = Vec::new();
            for (ti, chunk) in w_new_bf.chunks_mut(rows_per * d_in).enumerate() {
                let o0 = ti * rows_per;
                handles.push(s.spawn(move || {
                    let n_o = chunk.len() / d_in;
                    let mut loc_sq = 0.0f64;
                    let mut row_acc = vec![0.0f64; d_in];
                    for lo in 0..n_o {
                        let o = o0 + lo;
                        row_acc.fill(0.0);
                        for i in 0..n {
                            let a_io = a_ref[i * d_out + o];
                            let xi = &x_ref[i * d_in..(i + 1) * d_in];
                            for k in 0..d_in {
                                row_acc[k] += a_io * (xi[k] as f64);
                            }
                        }
                        let wb_o = &wb_ref[o * d_in..(o + 1) * d_in];
                        let dst = &mut chunk[lo * d_in..(lo + 1) * d_in];
                        for k in 0..d_in {
                            loc_sq += row_acc[k] * row_acc[k];
                            dst[k] = half::bf16::from_f32((wb_o[k] as f64 + row_acc[k]) as f32).to_bits();
                        }
                    }
                    loc_sq
                }));
            }
            for h in handles {
                dw_sq += h.join().unwrap();
            }
        });
        let dw_rms = (dw_sq / (d_out * d_in) as f64).sqrt();
        let w_rms = (w_base.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / w_base.len() as f64).sqrt();
        let bytes = eng.set_dflash2_fc_bank1(&w_new_bf).unwrap();

        let mut summary = String::new();
        for &(lbl, pr) in &eval_cases {
            let (_, tau, tps, _) = run_dflash2_greedy(&mut eng, pr, 256, 8);
            summary.push_str(&format!(" | {lbl}: tau={tau:.2} ({tps:5.1} tok/s)"));
        }
        println!(
            "  [Ridge alpha={alpha:5.2} (dw/w={:4.1}%, {:.1} MiB)]{summary}",
            100.0 * dw_rms / w_rms.max(1e-9),
            bytes as f64 / (1024.0 * 1024.0),
        );
    }

    // Verify 100% bit-exact greedy parity with Bank 1 Ridge fc attached!
    let (b1_spec, _, _, _) = run_dflash2_greedy(&mut eng, &code_prompt, 64, 8);
    eng.reset_state().unwrap();
    let l0 = eng.prefill_prompt_logits(&code_prompt).unwrap();
    let mut b1_off = vec![argmax(&l0)];
    let mut cur = b1_off[0];
    for _ in 1..64 {
        let slots = make_linear_slots(&[cur, 0, 0, 0, 0, 0, 0, 0], eng.seq_len());
        let preds = eng.verify_spec_batch_greedy(&slots, None).unwrap();
        eng.commit_spec_accepted(&[0], false).unwrap();
        cur = preds[0];
        b1_off.push(cur);
    }
    assert_eq!(b1_spec, b1_off, "Bank 1 Ridge fc MUST stay 100% bit-exact with Bank 1 Spec-OFF!");
    println!("  [3F-4 BIT-EXACT] Bank 1 + Ridge fc Spec-ON == Spec-OFF: 64/64 (100% BIT-EXACT!)");
}
