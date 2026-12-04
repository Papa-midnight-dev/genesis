//! Clean-Sheet Speculative Sampling, Gumbel-Max CRN, 4-Counter Diagnostic, and 2-Branch Tree IR.
//!
//! Implements Phase 3D-2 per `ARCHITECTURE-DECISIONS-v2.md` Section 4.1:
//! 1. Exact sparse nucleus (`temperature`, `top_p`) distribution extraction over `V = 200,058`.
//! 2. Exact Gumbel-Max Common Random Numbers (CRN) keyed by `(seed, abs_pos, token_id)` —
//!    100% mathematically lossless (`x ~ p_target`) AND bit-exact `Spec-ON == Spec-OFF`!
//! 3. Standard Leviathan/Chen rejection sampling (`u < p/q` + residual `(p - q)_+`) with
//!    smooth draft proposal support (`top_p_draft`, position-annealed `T_draft(i)`).
//! 4. 4-Counter Sampled Diagnostic (`E[p(x̂)]`, `E[q(x̂)]`, `E[min(1, p/q)]`, `E[1-TV]`,
//!    `E[H(p)]`, per-position `α_i`, modal vs non-modal predecessor `α_i`, nucleus-cliff rate).
//! 5. Entropy-triggered 2-branch token tree builder inside `W <= 16` (`parent_slot` + `u32` mask).

/// Unified greedy temperature threshold across HTTP, scheduler, `Qwen4Engine`, and `Qwen4BatchEngine` (QA-2 D9).
pub const GREEDY_EPS: f32 = 1e-5;

/// Returns `true` iff `temperature` should execute exact deterministic greedy decoding.
#[inline]
pub fn is_greedy_temp(temperature: f32) -> bool {
    !temperature.is_finite() || temperature <= GREEDY_EPS
}

/// Independent RNG domain separation constants preventing prefill/verify/draft collisions and XOR self-cancellation (QA-2 D8).
pub const RNG_DOMAIN_PREFILL: u64 = 0x51E4_A001_7F4A_7C15;
pub const RNG_DOMAIN_TARGET_VERIFY: u64 = 0x51E4_B002_BF58_476D;
pub const RNG_DOMAIN_DRAFT_PROPOSAL: u64 = 0x51E4_C003_94D0_49BB;

/// Derive a domain-separated, round-monotonic 64-bit RNG seed using SplitMix64 (applied ONCE per round!).
#[inline]
pub fn derive_domain_seed(base_seed: u64, domain: u64, round_ctr: u64) -> u64 {
    splitmix64(base_seed ^ domain ^ round_ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Deterministic SplitMix64 mixing function (zero state mutation, pure hash).
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic open-interval uniform `u in (0, 1)` from `(seed, abs_pos, tok_id)`.
#[inline]
pub fn uniform_open01(seed: u64, abs_pos: usize, tok_id: u32) -> f64 {
    let k = seed
        ^ (abs_pos as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (tok_id as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    let h = splitmix64(k);
    // 52-bit midpoint in [2^-53, 1 - 2^-53]: exact in IEEE-754 f64, strictly in (0, 1) (never rounds to 1.0!).
    let mant = (h >> 12) as f64;
    (mant + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

/// Deterministic standard Gumbel(0, 1) variate `G = -ln(-ln(u))` keyed ONLY by `(seed, abs_pos, tok_id)`.
#[inline]
pub fn gumbel_noise(seed: u64, abs_pos: usize, tok_id: u32) -> f64 {
    let u = uniform_open01(seed, abs_pos, tok_id);
    -(-u.ln()).ln()
}

/// Sampling configuration for target & draft proposals.
#[derive(Debug, Clone, Copy)]
pub struct SampleConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SampleConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_p: 0.95,
            seed: 0x1234_5678_9ABC_DEF0,
        }
    }
}

/// Exact nucleus-filtered discrete probability distribution `p(token)` over active support.
#[derive(Debug, Clone)]
pub struct NucleusDist {
    /// Sorted descending by probability: `(token_id, prob_in_nucleus)` summing to 1.0.
    pub items: Vec<(u32, f32)>,
    /// Exact modal token (`argmax logits`).
    pub argmax_tok: u32,
    /// Exact Shannon entropy `H(p_raw)` in nats over the unfiltered softmax distribution.
    pub raw_entropy: f32,
    /// Raw softmax probability cutoff (smallest `p_raw` included in nucleus).
    pub raw_sum_in_nucleus: f32,
    /// Temperature used.
    pub temperature: f32,
    /// Maximum raw logit (for exact `p_raw(v)` lookup of any arbitrary token `v`).
    pub max_logit: f32,
    /// Exact partition sum `Z = sum_v exp((l_v - max_l) / T)`.
    pub z_sum: f64,
}

impl NucleusDist {
    /// Build an exact nucleus-filtered distribution from full vocabulary logits (`V ~ 200,058`).
    /// Uses an exact 2-pass adaptive filter (`p_raw >= 1e-6`, falling back to full sort only if needed),
    /// matching full-vocabulary sort to FP32 precision in `< 150 us`.
    pub fn from_logits(logits: &[f32], temperature: f32, top_p: f32) -> Self {
        let v_len = logits.len();
        assert!(v_len > 0);
        if temperature <= 1e-6 {
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                if l.is_finite() && l > best_v {
                    best_v = l;
                    best_i = i as u32;
                }
            }
            return Self {
                items: vec![(best_i, 1.0)],
                argmax_tok: best_i,
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature: 0.0,
                max_logit: if best_v.is_finite() { best_v } else { 0.0 },
                z_sum: 1.0,
            };
        }

        let inv_t = 1.0 / (temperature as f64);
        let mut max_l = f32::NEG_INFINITY;
        let mut argmax_tok = 0u32;
        for (i, &l) in logits.iter().enumerate() {
            if l.is_finite() && l > max_l {
                max_l = l;
                argmax_tok = i as u32;
            }
        }
        if !max_l.is_finite() {
            return Self {
                items: vec![(0, 1.0)],
                argmax_tok: 0,
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature,
                max_logit: 0.0,
                z_sum: 1.0,
            };
        }

        let max_l64 = max_l as f64;
        let mut z_sum = 0.0f64;
        let mut weighted_x = 0.0f64; // sum exp(x) * x for exact H(p_raw) = ln(Z) - E[x]
        // Collect candidates above a tight threshold relative to max_l (exp(-18) ~ 1.5e-8)
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(256);
        let l_thresh = max_l - 18.0 * temperature;

        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            let x = (l as f64 - max_l64) * inv_t;
            if x > -40.0 {
                let e = x.exp();
                z_sum += e;
                weighted_x += e * x;
                if l >= l_thresh {
                    cands.push((i as u32, e as f32));
                }
            }
        }
        if !(z_sum > 0.0) || !z_sum.is_finite() || cands.is_empty() {
            return Self {
                items: vec![(argmax_tok, 1.0)],
                argmax_tok,
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature,
                max_logit: max_l,
                z_sum: 1.0,
            };
        }

        let raw_entropy = (z_sum.ln() - weighted_x / z_sum).max(0.0) as f32;
        let inv_z = 1.0 / z_sum;

        // Check if `cands` covers `top_p`; if not (ultra-flat distribution), gather all finite tokens!
        let cand_mass: f64 = cands.iter().map(|&(_, e)| e as f64 * inv_z).sum();
        if cand_mass < (top_p as f64) && cands.len() < v_len {
            cands.clear();
            cands.reserve(v_len);
            for (i, &l) in logits.iter().enumerate() {
                if !l.is_finite() {
                    continue;
                }
                let x = (l as f64 - max_l64) * inv_t;
                cands.push((i as u32, x.exp() as f32));
            }
        }

        // Sort descending by unnormalized weight (deterministic tie-break by smaller token id)
        cands.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });

        let mut cum = 0.0f64;
        let mut keep = 0usize;
        let top_p64 = (top_p as f64).clamp(1e-7, 1.0);
        for &(_, e) in &cands {
            let p = (e as f64) * inv_z;
            cum += p;
            keep += 1;
            if cum >= top_p64 {
                break;
            }
        }
        keep = keep.max(1).min(cands.len());

        let mut items = Vec::with_capacity(keep);
        let norm = if cum > 0.0 { 1.0 / cum } else { 1.0 };
        for &(tok, e) in &cands[..keep] {
            let p = ((e as f64) * inv_z * norm) as f32;
            items.push((tok, p));
        }

        Self {
            items,
            argmax_tok,
            raw_entropy,
            raw_sum_in_nucleus: cum as f32,
            temperature,
            max_logit: max_l,
            z_sum,
        }
    }

    /// Build a sparse nucleus distribution over a candidate subset (e.g., DFlash 2's 16 candidates).
    pub fn from_candidates(
        cand_ids: &[u32],
        cand_logits: &[f32],
        temperature: f32,
        top_p: f32,
    ) -> Self {
        assert_eq!(cand_ids.len(), cand_logits.len());
        assert!(!cand_ids.is_empty());
        if temperature <= 1e-6 {
            let mut best_idx = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &l) in cand_logits.iter().enumerate() {
                if l.is_finite() && l > best_v {
                    best_v = l;
                    best_idx = i;
                }
            }
            return Self {
                items: vec![(cand_ids[best_idx], 1.0)],
                argmax_tok: cand_ids[best_idx],
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature: 0.0,
                max_logit: if best_v.is_finite() { best_v } else { 0.0 },
                z_sum: 1.0,
            };
        }

        let inv_t = 1.0 / (temperature as f64);
        let mut max_l = f32::NEG_INFINITY;
        let mut argmax_tok = cand_ids[0];
        for (&id, &l) in cand_ids.iter().zip(cand_logits.iter()) {
            if l.is_finite() && l > max_l {
                max_l = l;
                argmax_tok = id;
            }
        }
        if !max_l.is_finite() {
            return Self {
                items: vec![(cand_ids[0], 1.0)],
                argmax_tok: cand_ids[0],
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature,
                max_logit: 0.0,
                z_sum: 1.0,
            };
        }
        let max_l64 = max_l as f64;
        let mut z_sum = 0.0f64;
        let mut weighted_x = 0.0f64;
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(cand_ids.len());
        for (&id, &l) in cand_ids.iter().zip(cand_logits.iter()) {
            if !l.is_finite() {
                continue;
            }
            let x = (l as f64 - max_l64) * inv_t;
            let e = x.exp();
            z_sum += e;
            weighted_x += e * x;
            cands.push((id, e as f32));
        }
        if !(z_sum > 0.0) || !z_sum.is_finite() || cands.is_empty() {
            return Self {
                items: vec![(argmax_tok, 1.0)],
                argmax_tok,
                raw_entropy: 0.0,
                raw_sum_in_nucleus: 1.0,
                temperature,
                max_logit: max_l,
                z_sum: 1.0,
            };
        }
        let raw_entropy = (z_sum.ln() - weighted_x / z_sum).max(0.0) as f32;
        let inv_z = 1.0 / z_sum;

        cands.sort_unstable_by(|a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        let top_p64 = (top_p as f64).clamp(1e-7, 1.0);
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, e) in &cands {
            cum += (e as f64) * inv_z;
            keep += 1;
            if cum >= top_p64 {
                break;
            }
        }
        keep = keep.max(1).min(cands.len());
        let norm = if cum > 0.0 { 1.0 / cum } else { 1.0 };
        let items = cands[..keep]
            .iter()
            .map(|&(id, e)| (id, ((e as f64) * inv_z * norm) as f32))
            .collect();

        Self {
            items,
            argmax_tok,
            raw_entropy,
            raw_sum_in_nucleus: cum as f32,
            temperature,
            max_logit: max_l,
            z_sum,
        }
    }

    /// Probability of `tok` inside the nucleus (0.0 if outside nucleus).
    #[inline]
    pub fn prob(&self, tok: u32) -> f32 {
        for &(id, p) in &self.items {
            if id == tok {
                return p;
            }
        }
        0.0
    }

    /// Raw (pre-nucleus) softmax probability of `tok` given its raw logit `logit`.
    #[inline]
    pub fn raw_prob_from_logit(&self, logit: f32) -> f32 {
        if self.temperature <= 1e-6 {
            return if (logit - self.max_logit).abs() < 1e-12 { 1.0 } else { 0.0 };
        }
        let x = ((logit - self.max_logit) as f64) / (self.temperature as f64);
        (x.exp() / self.z_sum) as f32
    }

    /// Exact Gumbel-max sample `argmax_{v in supp} (log p(v) + G(seed, abs_pos, v))`.
    /// 100% lossless (`P(X = v) == p(v)` exact!) AND deterministic for `(seed, abs_pos)`.
    pub fn sample_gumbel_max(&self, seed: u64, abs_pos: usize) -> u32 {
        let mut best_tok = self.items[0].0;
        let mut best_score = f64::NEG_INFINITY;
        for &(tok, p) in &self.items {
            if p <= 0.0 {
                continue;
            }
            let score = (p as f64).ln() + gumbel_noise(seed, abs_pos, tok);
            if score > best_score {
                best_score = score;
                best_tok = tok;
            }
        }
        best_tok
    }

    /// Top-2 Gumbel-max winners `(first_tok, second_tok_opt)` for zero-extra-forward-pass 2-branch trees!
    pub fn sample_gumbel_top2(&self, seed: u64, abs_pos: usize) -> (u32, Option<u32>) {
        let mut best1_tok = self.items[0].0;
        let mut best1_sc = f64::NEG_INFINITY;
        let mut best2_tok: Option<u32> = None;
        let mut best2_sc = f64::NEG_INFINITY;
        for &(tok, p) in &self.items {
            if p <= 0.0 {
                continue;
            }
            let sc = (p as f64).ln() + gumbel_noise(seed, abs_pos, tok);
            if sc > best1_sc {
                if best1_sc > f64::NEG_INFINITY {
                    best2_sc = best1_sc;
                    best2_tok = Some(best1_tok);
                }
                best1_sc = sc;
                best1_tok = tok;
            } else if sc > best2_sc {
                best2_sc = sc;
                best2_tok = Some(tok);
            }
        }
        (best1_tok, best2_tok)
    }

    /// Standard inverse-CDF sample from uniform `u in (0, 1)`.
    /// When `self.items.len() <= 16` (draft distributions serialized into `LeviathanRowDesc`),
    /// uses the exact `f32`-normalized probability vector emitted by `from_single_child`!
    pub fn sample_categorical(&self, u: f64) -> u32 {
        let n = self.items.len();
        if n == 0 {
            return self.argmax_tok;
        }
        let mut sum = 0.0f64;
        for &( _, pr) in &self.items {
            sum += pr.max(0.0) as f64;
        }
        if !(sum > 0.0) {
            return self.items[0].0;
        }
        if n <= 16 {
            let inv_s = 1.0 / sum;
            let mut norm_probs = [0.0f32; 16];
            let mut norm_sum = 0.0f64;
            for i in 0..n {
                let p = ((self.items[i].1.max(0.0) as f64) * inv_s) as f32;
                norm_probs[i] = p;
                norm_sum += p as f64;
            }
            let target = u * norm_sum;
            let mut acc = 0.0f64;
            let mut last_pos = self.items[0].0;
            for i in 0..n {
                let p = norm_probs[i] as f64;
                if p > 0.0 {
                    last_pos = self.items[i].0;
                    acc += p;
                    if target <= acc {
                        return last_pos;
                    }
                }
            }
            return last_pos;
        }
        let target = u * sum;
        let mut acc = 0.0f64;
        let mut last_pos = self.items[0].0;
        for &(tok, pr) in &self.items {
            let p = pr.max(0.0) as f64;
            if p > 0.0 {
                last_pos = tok;
                acc += p;
                if target <= acc {
                    return last_pos;
                }
            }
        }
        last_pos
    }

    /// Sample from `self` conditioned on `tok != exclude_tok` (sampling without replacement
    /// for 2-branch exact Leviathan tree verification). Returns `None` if remaining mass <= 1e-6.
    pub fn sample_categorical_excluding(&self, exclude_tok: u32, u: f64) -> Option<(u32, f32)> {
        let mut rem_sum = 0.0f64;
        for &(tok, p) in &self.items {
            if tok != exclude_tok && p > 0.0 {
                rem_sum += p as f64;
            }
        }
        if rem_sum <= 1e-6 {
            return None;
        }
        let target = u * rem_sum;
        let mut acc = 0.0f64;
        let mut last_valid: Option<(u32, f32)> = None;
        for &(tok, p) in &self.items {
            if tok != exclude_tok && p > 0.0 {
                let p_cond = (p as f64 / rem_sum) as f32;
                last_valid = Some((tok, p_cond));
                acc += p as f64;
                if target <= acc {
                    return Some((tok, p_cond));
                }
            }
        }
        last_valid
    }

    /// Sample from `self` conditioned on `tok != excl0 && tok != excl1` (3-branch Reverse-Slack
    /// Simplex OT explorer draw on `V \ {d0, d1}`). Returns `None` if remaining mass <= 1e-6.
    pub fn sample_categorical_excluding2(
        &self,
        excl0: u32,
        excl1: u32,
        u: f64,
    ) -> Option<(u32, f32)> {
        let mut rem_sum = 0.0f64;
        for &(tok, p) in &self.items {
            if tok != excl0 && tok != excl1 && p > 0.0 {
                rem_sum += p as f64;
            }
        }
        if rem_sum <= 1e-6 {
            return None;
        }
        let target = u * rem_sum;
        let mut acc = 0.0f64;
        let mut last_valid: Option<(u32, f32)> = None;
        for &(tok, p) in &self.items {
            if tok != excl0 && tok != excl1 && p > 0.0 {
                let p_cond = (p as f64 / rem_sum) as f32;
                last_valid = Some((tok, p_cond));
                acc += p as f64;
                if target <= acc {
                    return Some((tok, p_cond));
                }
            }
        }
        last_valid
    }

    /// Sample from normalized residual distribution `(p_target - q_draft)_+` (exact Leviathan/Chen fixup!).
    pub fn sample_residual(&self, q: &NucleusDist, u: f64) -> u32 {
        let mut sum_pos = 0.0f64;
        for &(tok, pt) in &self.items {
            let diff = (pt - q.prob(tok)).max(0.0) as f64;
            sum_pos += diff;
        }
        if sum_pos <= 1e-12 {
            return self.sample_categorical(u);
        }
        let target = u * sum_pos;
        let mut acc = 0.0f64;
        for &(tok, pt) in &self.items {
            let diff = (pt - q.prob(tok)).max(0.0) as f64;
            if diff > 0.0 {
                acc += diff;
                if target <= acc {
                    return tok;
                }
            }
        }
        self.argmax_tok
    }

    /// Exact `1 - TV(p, q) = sum_v min(p(v), q(v))` (theoretical maximum lossless coupling acceptance!).
    pub fn overlap_one_minus_tv(&self, q: &NucleusDist) -> f32 {
        let mut overlap = 0.0f32;
        for &(tok, pt) in &self.items {
            let qv = q.prob(tok);
            if qv > 0.0 {
                overlap += pt.min(qv);
            }
        }
        overlap
    }
}

/// 4-Counter Sampled Speculative Diagnostic Accumulator (`ARCHITECTURE-DECISIONS-v2.md` §4.1).
#[derive(Debug, Clone)]
pub struct SampledDiagStats {
    pub total_proposed: usize,
    pub total_accepted: usize,
    pub sum_p_target_draft: f64,
    pub sum_q_draft_draft: f64,
    pub sum_min_ratio: f64,
    pub sum_one_minus_tv: f64,
    pub sum_entropy_p: f64,
    pub sum_entropy_q: f64,
    pub nucleus_cliff_rejects: usize,
    pub total_rejects: usize,
    // Per draft position (0..15)
    pub pos_proposed: [usize; 16],
    pub pos_accepted: [usize; 16],
    // Modal vs non-modal predecessor conditioning
    pub modal_prev_proposed: usize,
    pub modal_prev_accepted: usize,
    pub nonmodal_prev_proposed: usize,
    pub nonmodal_prev_accepted: usize,
}

impl Default for SampledDiagStats {
    fn default() -> Self {
        Self {
            total_proposed: 0,
            total_accepted: 0,
            sum_p_target_draft: 0.0,
            sum_q_draft_draft: 0.0,
            sum_min_ratio: 0.0,
            sum_one_minus_tv: 0.0,
            sum_entropy_p: 0.0,
            sum_entropy_q: 0.0,
            nucleus_cliff_rejects: 0,
            total_rejects: 0,
            pos_proposed: [0; 16],
            pos_accepted: [0; 16],
            modal_prev_proposed: 0,
            modal_prev_accepted: 0,
            nonmodal_prev_proposed: 0,
            nonmodal_prev_accepted: 0,
        }
    }
}

impl SampledDiagStats {
    #[allow(clippy::too_many_arguments)]
    pub fn record_step(
        &mut self,
        draft_pos: usize,
        prev_was_modal: bool,
        draft_tok: u32,
        p_target: &NucleusDist,
        q_draft: &NucleusDist,
        raw_target_logit_of_draft: f32,
        accepted: bool,
    ) {
        self.total_proposed += 1;
        if accepted {
            self.total_accepted += 1;
        } else {
            self.total_rejects += 1;
        }
        let pt = p_target.prob(draft_tok);
        let qd = q_draft.prob(draft_tok);
        let ratio = if qd > 0.0 { (pt / qd).min(1.0) } else { 0.0 };
        self.sum_p_target_draft += pt as f64;
        self.sum_q_draft_draft += qd as f64;
        self.sum_min_ratio += ratio as f64;
        self.sum_one_minus_tv += p_target.overlap_one_minus_tv(q_draft) as f64;
        self.sum_entropy_p += p_target.raw_entropy as f64;
        self.sum_entropy_q += q_draft.raw_entropy as f64;

        // Nucleus-cliff rejection: target gave non-trivial raw probability, draft kept it in nucleus,
        // but target's top_p cliff truncated it to 0!
        let p_raw = p_target.raw_prob_from_logit(raw_target_logit_of_draft);
        if !accepted && p_raw > 1e-4 && qd > 0.0 && pt == 0.0 {
            self.nucleus_cliff_rejects += 1;
        }

        if draft_pos < 16 {
            self.pos_proposed[draft_pos] += 1;
            if accepted {
                self.pos_accepted[draft_pos] += 1;
            }
        }
        if prev_was_modal {
            self.modal_prev_proposed += 1;
            if accepted {
                self.modal_prev_accepted += 1;
            }
        } else {
            self.nonmodal_prev_proposed += 1;
            if accepted {
                self.nonmodal_prev_accepted += 1;
            }
        }
    }

    pub fn format_summary(&self, label: &str) -> String {
        let n = self.total_proposed.max(1) as f64;
        let alpha = self.total_accepted as f64 / n;
        let m_a = self.modal_prev_accepted as f64 / self.modal_prev_proposed.max(1) as f64;
        let nm_a = self.nonmodal_prev_accepted as f64 / self.nonmodal_prev_proposed.max(1) as f64;
        let cliff_pct = 100.0 * self.nucleus_cliff_rejects as f64 / self.total_rejects.max(1) as f64;
        let mut pos_str = String::new();
        for i in 0..16 {
            if self.pos_proposed[i] > 0 {
                let pa = self.pos_accepted[i] as f64 / self.pos_proposed[i] as f64;
                pos_str.push_str(&format!("a{}={:.2} ", i + 1, pa));
            }
        }
        format!(
            "[{label}] alpha={alpha:.3} | E[p(x)]={:.3} E[q(x)]={:.3} E[min(1,p/q)]={:.3} E[1-TV]={:.3} E[H(p)]={:.3} E[H(q)]={:.3} | modal_prev={m_a:.3} ({}/{}) nonmodal_prev={nm_a:.3} ({}/{}) | cliff_rej={}/{} ({cliff_pct:.1}%) | {pos_str}",
            self.sum_p_target_draft / n,
            self.sum_q_draft_draft / n,
            self.sum_min_ratio / n,
            self.sum_one_minus_tv / n,
            self.sum_entropy_p / n,
            self.sum_entropy_q / n,
            self.modal_prev_accepted, self.modal_prev_proposed,
            self.nonmodal_prev_accepted, self.nonmodal_prev_proposed,
            self.nucleus_cliff_rejects, self.total_rejects,
        )
    }
}

/// Tree node descriptor for a <= 16-node speculative verification batch.
#[derive(Debug, Clone)]
pub struct SpecTreePlan {
    pub tokens: Vec<u32>,
    /// Parent slot index in `0..W` (`-1` for root slot 0).
    pub parent_slots: Vec<i32>,
    /// Depth from root (`0` for anchor slot 0, `1..` for drafted children).
    pub depths: Vec<usize>,
    /// 16-bit ancestor bitmask per slot `s`: bit `j` set iff `j` is an ancestor of `s` (or `j == s`).
    pub tree_mask: Vec<u32>,
    /// Children slot indices for each node `0..W`.
    pub children: Vec<Vec<usize>>,
}

impl SpecTreePlan {
    /// Build a linear chain tree (`0 -> 1 -> ... -> W-1`) — exact special case of tree IR.
    pub fn linear(tokens: &[u32]) -> Self {
        let w = tokens.len();
        assert!((1..=16).contains(&w));
        let mut parent_slots = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        let mut tree_mask = Vec::with_capacity(w);
        let mut children = vec![Vec::new(); w];
        for i in 0..w {
            parent_slots.push(if i == 0 { -1 } else { (i - 1) as i32 });
            depths.push(i);
            tree_mask.push(((1u32 << (i + 1)) - 1) as u32);
            if i + 1 < w {
                children[i].push(i + 1);
            }
        }
        Self {
            tokens: tokens.to_vec(),
            parent_slots,
            depths,
            tree_mask,
            children,
        }
    }

    /// Build a 2-branch tree inside `W <= 16` nodes:
    /// - Primary chain `primary_chain` (`len = B <= 8`, slot `0` = anchor, slots `1..B` = primary draft)
    /// - Secondary branch starting from `split_parent_slot` (in `0..B-1`, predicting position `split_parent_slot + 1`)
    ///   with tokens `alt_branch` (`len <= 16 - B`).
    pub fn two_branch(
        primary_chain: &[u32],
        split_parent_slot: usize,
        alt_branch: &[u32],
    ) -> Self {
        let b = primary_chain.len();
        assert!((2..=16).contains(&b));
        assert!(split_parent_slot < b);
        let alt_len = alt_branch.len().min(16 - b);
        let w = b + alt_len;

        let mut tokens = Vec::with_capacity(w);
        let mut parent_slots = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        let mut tree_mask = Vec::with_capacity(w);
        let mut children = vec![Vec::new(); w];

        // Primary chain: slots 0..b
        for i in 0..b {
            tokens.push(primary_chain[i]);
            parent_slots.push(if i == 0 { -1 } else { (i - 1) as i32 });
            depths.push(i);
            tree_mask.push((1u32 << (i + 1)) - 1);
            if i + 1 < b {
                children[i].push(i + 1);
            }
        }

        // Secondary branch: slots b..b+alt_len branching off `split_parent_slot`
        let mut cur_parent = split_parent_slot;
        for (j, &tok) in alt_branch[..alt_len].iter().enumerate() {
            let slot = b + j;
            tokens.push(tok);
            parent_slots.push(cur_parent as i32);
            depths.push(depths[cur_parent] + 1);
            let m = tree_mask[cur_parent] | (1u32 << slot);
            tree_mask.push(m);
            children[cur_parent].push(slot);
            cur_parent = slot;
        }

        Self {
            tokens,
            parent_slots,
            depths,
            tree_mask,
            children,
        }
    }

    /// Build a general `<= 16`-node speculative tree from `(tokens, parent_slots)` where
    /// slot `0` is root (`parent_slots[0] == -1`) and every `i > 0` has `0 <= parent_slots[i] < i`.
    pub fn from_nodes(tokens: Vec<u32>, parent_slots: Vec<i32>) -> Self {
        let w = tokens.len();
        assert!((1..=16).contains(&w));
        assert_eq!(parent_slots.len(), w);
        assert_eq!(parent_slots[0], -1);
        let mut depths = vec![0usize; w];
        let mut tree_mask = vec![0u32; w];
        let mut children = vec![Vec::new(); w];
        tree_mask[0] = 1u32;
        for i in 1..w {
            let p = parent_slots[i];
            assert!(p >= 0 && (p as usize) < i, "invalid parent {p} for slot {i}");
            let pu = p as usize;
            depths[i] = depths[pu] + 1;
            tree_mask[i] = tree_mask[pu] | (1u32 << i);
            children[pu].push(i);
        }
        Self {
            tokens,
            parent_slots,
            depths,
            tree_mask,
            children,
        }
    }

    /// True if every slot's parent is `slot - 1` (linear chain).
    pub fn is_linear(&self) -> bool {
        self.parent_slots
            .iter()
            .enumerate()
            .all(|(i, &p)| (i == 0 && p == -1) || (i > 0 && p == (i - 1) as i32))
    }

    /// Walk the tree under exact Gumbel-Max CRN given pre-sampled GPU/CPU target winners `[W]`
    /// (one `target_tok` per tree slot `0..W` computed with `abs_pos = base_pos + self.depths[slot]`).
    /// Returns `(accepted_slots, accepted_emitted_tokens, bonus_token)` in `< 0.5 us`!
    pub fn verify_gumbel_from_winners(&self, winners: &[u32]) -> (Vec<usize>, Vec<u32>, u32) {
        assert!(winners.len() >= self.tokens.len());
        let mut accepted_slots = vec![0usize];
        let mut emitted = Vec::new();
        let mut cur_slot = 0usize;

        loop {
            let target_tok = winners[cur_slot];
            let mut matched_child = None;
            for &ch in &self.children[cur_slot] {
                if self.tokens[ch] == target_tok {
                    matched_child = Some(ch);
                    break;
                }
            }
            if let Some(ch) = matched_child {
                accepted_slots.push(ch);
                emitted.push(target_tok);
                cur_slot = ch;
            } else {
                return (accepted_slots, emitted, target_tok);
            }
        }
    }

    /// Walk the tree under exact Gumbel-Max CRN given target logits `[W, vocab]` and `base_pos`.
    /// Returns `(accepted_slots, accepted_emitted_tokens, bonus_token)` where `accepted_slots`
    /// starts at slot `0` and contains every verified slot whose token matched `X_pos`!
    pub fn verify_gumbel_max(
        &self,
        logits_flat: &[f32],
        vocab: usize,
        base_pos: usize,
        cfg: SampleConfig,
    ) -> (Vec<usize>, Vec<u32>, u32) {
        let mut accepted_slots = vec![0usize];
        let mut emitted = Vec::new();
        let mut cur_slot = 0usize;

        loop {
            let pos_next = base_pos + self.depths[cur_slot];
            let row = &logits_flat[cur_slot * vocab..(cur_slot + 1) * vocab];
            let p = NucleusDist::from_logits(row, cfg.temperature, cfg.top_p);
            let target_tok = p.sample_gumbel_max(cfg.seed, pos_next);

            // Check if ANY child of `cur_slot` proposed `target_tok`!
            let mut matched_child = None;
            for &ch in &self.children[cur_slot] {
                if self.tokens[ch] == target_tok {
                    matched_child = Some(ch);
                    break;
                }
            }
            if let Some(ch) = matched_child {
                accepted_slots.push(ch);
                emitted.push(target_tok);
                cur_slot = ch;
            } else {
                // Mismatch (or leaf reached): emit exact `target_tok` as the bonus token!
                return (accepted_slots, emitted, target_tok);
            }
        }
    }

    /// Walk the tree under exact GPU/CPU Leviathan optimal-coupling rejection sampling
    /// given packed row results `[W]`: `(choice << 30) | tok` where `choice == 1` accepts
    /// `children[cur_slot][0]`, `choice == 2` accepts `children[cur_slot][1]`, and `choice == 0`
    /// stops and emits `tok` as the exact residual/bonus token!
    pub fn verify_leviathan_from_packed(&self, packed: &[u32]) -> (Vec<usize>, Vec<u32>, u32) {
        assert!(packed.len() >= self.tokens.len());
        let mut accepted_slots = vec![0usize];
        let mut emitted = Vec::new();
        let mut cur_slot = 0usize;

        loop {
            let p = packed[cur_slot];
            let choice = p >> 30;
            let tok = p & 0x3FFF_FFFF;
            match choice {
                1 if !self.children[cur_slot].is_empty() => {
                    let ch = self.children[cur_slot][0];
                    accepted_slots.push(ch);
                    emitted.push(self.tokens[ch]);
                    cur_slot = ch;
                }
                2 if self.children[cur_slot].len() >= 2 => {
                    let ch = self.children[cur_slot][1];
                    accepted_slots.push(ch);
                    emitted.push(self.tokens[ch]);
                    cur_slot = ch;
                }
                3 if self.children[cur_slot].len() >= 3 => {
                    let ch = self.children[cur_slot][2];
                    accepted_slots.push(ch);
                    emitted.push(self.tokens[ch]);
                    cur_slot = ch;
                }
                _ => return (accepted_slots, emitted, tok),
            }
        }
    }
}

/// Deterministic SplitMix64 salts shared identically between CPU and GPU Leviathan rejection sampling.
pub const LEV_SALT_DRAFT1: u32 = 0x51A7_1001;
pub const LEV_SALT_DRAFT2: u32 = 0x51A7_1002;
pub const LEV_SALT_DRAFT_ALT: u32 = 0x51A7_1003;
pub const LEV_SALT_ACC1: u32 = 0x51A7_2001;
pub const LEV_SALT_ACC2: u32 = 0x51A7_2002;
pub const LEV_SALT_RES: u32 = 0x51A7_3001;

/// Deterministic SplitMix64 salts shared identically between CPU and GPU BlockVerify & TreeBlockVerify.
/// Branch 0 / linear steps align bit-for-bit with `BlockVerify` (`SALT_BV_*`) for exact paired CRN!
pub const BV_SALT_LEAF: u32 = 0x51A7_B001;
pub const BV_SALT_BACK: u32 = 0x51A7_B100;
pub const BV_SALT_RES: u32 = 0x51A7_B200;
pub const TBV_SALT_LEAF: u32 = 0x51A7_C001;
pub const TBV_SALT_BACK: u32 = 0x51A7_C100;
pub const TBV_SALT_RES: u32 = 0x51A7_C200;

/// Compact per-node child-slot topology uploaded to GPU for Recursive TreeBlockVerify (`W <= 16`).
/// `num_active` is the number of real (non-padding) children in `plan.children[slot]` corresponding
/// to `descs[slot].num_children` (`0 => 0`, `1 => 1`, `2 | 3 => 2`, `4 => 3`).
/// `child_slots[0..num_active]` stores those child slot indices in `plan.children[slot]` order!
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TreeBlockVerifyTopology {
    pub num_active: [u8; 16],
    pub child_slots: [[u8; 3]; 16],
}

impl TreeBlockVerifyTopology {
    /// Build GPU-ready tree topology from a `SpecTreePlan` and matching `LeviathanRowDesc` slice.
    pub fn from_plan_and_descs(plan: &SpecTreePlan, descs: &[LeviathanRowDesc]) -> Self {
        let w = plan.tokens.len().min(16);
        assert_eq!(descs.len(), plan.tokens.len());
        let mut topo = Self::default();
        for u in 0..w {
            let expected_ch = match descs[u].num_children {
                0 => 0usize,
                1 => 1usize,
                2 | 3 => 2usize,
                4 => 3usize,
                other => panic!("unsupported LeviathanRowDesc::num_children={other} at slot {u}"),
            };
            assert!(
                plan.children[u].len() >= expected_ch,
                "TreeBlockVerifyTopology: slot {u} has {} children in plan but desc expects {expected_ch}",
                plan.children[u].len()
            );
            topo.num_active[u] = expected_ch as u8;
            for k in 0..expected_ch {
                let ch = plan.children[u][k];
                assert!(ch < w && ch > u, "invalid child slot {ch} of {u} (w={w})");
                topo.child_slots[u][k] = ch as u8;
            }
        }
        topo
    }
}

/// Exact residual weighting mode at the winning stopping node of `TreeBlockVerify`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeResidualMode {
    /// Unmodified target distribution `p_u(v)` (bonus leaf).
    PureTarget = 0,
    /// `max(0, rho * p_u(v) - q_1(v))` (after Branch 0 of `num_children in {1, 2, 3, 4}`).
    AfterQ1 = 1,
    /// `max(0, max(0, rho * p_u(v) - q_1(v)) / z0 - q_2(v))` (`num_children == 2` without-replacement).
    AfterQ2WithoutRepl = 2,
    /// `1[v != d0] * max(0, rho * p_u(v) - q_tilde(v))` (after Reverse-Slack Explorer + `d0`).
    AfterRevSlackD0 = 3,
    /// `1[v not in {d0, d1}] * max(0, rho * p_u(v) - q_tilde(v))` (after Reverse-Slack Explorer + `d0` + `d1`).
    AfterRevSlackD0D1 = 4,
}

/// Exact CPU reference of Recursive Without-Replacement `TreeBlockVerify` (`arXiv:2505.12398` +
/// `arXiv:2403.10444`), bit-for-bit aligned with GPU `batch_tree_block_verify_stage{1,2}_tiled_kernel`!
///
/// Supports arbitrary rooted trees (`W <= 16`) with mixed node types:
/// - `num_children == 0`: leaf/bonus
/// - `num_children == 1`: standard stochastic or point-mass linear edge
/// - `num_children == 2`: 2-branch without-replacement (`c1 ~ q`, `c2 ~ q(. | != c1)`)
/// - `num_children == 3`: 2-branch Reverse-Slack Simplex OT (`explorer` first, deterministic `d0` second)
/// - `num_children == 4`: 3-branch Reverse-Slack Simplex OT (`explorer` first, `d0` second, `d1` third)
///
/// Returns `(accepted_slots, emitted_tokens, next_token)` with exact `0.0000` TVD!
pub fn tree_block_verify_cpu(
    plan: &SpecTreePlan,
    descs: &[LeviathanRowDesc],
    target_dists: &[NucleusDist],
    pos_ids: &[i32],
    seed: u64,
) -> (Vec<usize>, Vec<u32>, u32) {
    let w = plan.tokens.len();
    assert!((1..=16).contains(&w));
    assert_eq!(descs.len(), w);
    assert_eq!(target_dists.len(), w);
    assert_eq!(pos_ids.len(), w);

    let topo = TreeBlockVerifyTopology::from_plan_and_descs(plan, descs);

    // Helper: verification order for node `u`: returns up to 3 `(branch_kind, child_slot)` entries.
    // `branch_kind`: 0 = Q1/QTilde, 1 = Q2WithoutRepl, 2 = DetD0, 3 = DetD1.
    let node_branches = |u: usize| -> (usize, [(u8, usize); 3]) {
        let nc = descs[u].num_children;
        let ch = topo.child_slots[u];
        match nc {
            0 => (0, [(0, 0); 3]),
            1 => (1, [(0, ch[0] as usize), (0, 0), (0, 0)]),
            2 => (2, [(0, ch[0] as usize), (1, ch[1] as usize), (0, 0)]),
            3 => (2, [(0, ch[1] as usize), (2, ch[0] as usize), (0, 0)]),
            4 => (3, [(0, ch[2] as usize), (2, ch[0] as usize), (3, ch[1] as usize)]),
            _ => unreachable!(),
        }
    };

    // Helper: evaluate current normalized target probability `p_tilde(tok)` at `root_u`.
    let eval_root_p = |u: usize, mode: TreeResidualMode, rho_f: f64, z_cur: f64, tok: u32| -> f64 {
        let p_raw = target_dists[u].prob(tok) as f64;
        match mode {
            TreeResidualMode::PureTarget => p_raw,
            TreeResidualMode::AfterQ1 => {
                if z_cur <= 0.0 {
                    0.0
                } else {
                    (rho_f * p_raw - descs[u].q1_prob(tok)).max(0.0) / z_cur
                }
            }
            TreeResidualMode::AfterRevSlackD0 => {
                if z_cur <= 0.0 || tok == descs[u].child_tok[0] {
                    0.0
                } else {
                    (rho_f * p_raw - descs[u].q1_prob(tok)).max(0.0) / z_cur
                }
            }
            TreeResidualMode::AfterQ2WithoutRepl | TreeResidualMode::AfterRevSlackD0D1 => 0.0,
        }
    };

    let mut accepted_slots = vec![0usize];
    let mut emitted = Vec::new();
    let mut cur_root = 0usize;
    let mut cur_branch_idx = 0usize;
    let mut cur_mode = TreeResidualMode::PureTarget;
    let mut cur_rho_fork = 1.0f64;
    let mut cur_z0 = 1.0f64; // Z_0 after Q1 at cur_root
    let mut cur_z_norm = 1.0f64; // current normalization sum of `cur_mode` at cur_root

    let win_row: usize;
    let win_mode: TreeResidualMode;
    let win_rho: f64;
    let win_z0: f64;

    loop {
        let (m_root, brs_root) = node_branches(cur_root);
        if cur_branch_idx >= m_root {
            win_row = cur_root;
            win_mode = cur_mode;
            win_rho = cur_rho_fork;
            win_z0 = cur_z0;
            break;
        }

        // Build primary chain starting from `cur_root` taking `brs_root[cur_branch_idx]` first,
        // then taking branch 0 at every subsequent internal node until a leaf!
        let mut chain_nodes = [0usize; 16];
        let mut chain_kinds = [0u8; 16]; // branch_kind for edge `chain_nodes[d] -> chain_nodes[d+1]`
        let mut chain_bidx = [0u8; 16];  // branch_idx at `chain_nodes[d]`
        chain_nodes[0] = cur_root;
        chain_kinds[0] = brs_root[cur_branch_idx].0;
        chain_bidx[0] = cur_branch_idx as u8;
        let mut chain_len = 1usize; // number of edges = L
        let mut nxt = brs_root[cur_branch_idx].1;
        chain_nodes[1] = nxt;
        while chain_len < 15 {
            let (m_n, brs_n) = node_branches(nxt);
            if m_n == 0 {
                break;
            }
            chain_kinds[chain_len] = brs_n[0].0;
            chain_bidx[chain_len] = 0;
            nxt = brs_n[0].1;
            chain_len += 1;
            chain_nodes[chain_len] = nxt;
        }

        // Forward cumulative ratios `rho[0..=chain_len]` along this chain
        let mut rho = [0.0f64; 17];
        rho[0] = 1.0;
        for d in 0..chain_len {
            let u = chain_nodes[d];
            let child_tok = plan.tokens[chain_nodes[d + 1]];
            let p_x = if d == 0 {
                eval_root_p(u, cur_mode, cur_rho_fork, cur_z_norm, child_tok)
            } else {
                target_dists[u].prob(child_tok) as f64
            };
            let q_x = match chain_kinds[d] {
                0 => {
                    if descs[u].num_children == 3 || descs[u].num_children == 4 {
                        descs[u].child_q[1] as f64
                    } else {
                        descs[u].child_q[0] as f64
                    }
                }
                1 => descs[u].child_q[1] as f64,
                2 | 3 => 1.0, // deterministic point mass delta_{d0} / delta_{d1}
                _ => 0.0,
            };
            let ratio = if q_x > 0.0 { p_x / q_x } else { 0.0 };
            rho[d + 1] = (rho[d] * ratio).min(1.0);
        }

        // Leaf accept check (Branch 0 aligns bit-for-bit with BlockVerify SALT_BV_LEAF!)
        let leaf_node = chain_nodes[chain_len];
        let leaf_salt = if cur_branch_idx == 0 {
            BV_SALT_LEAF
        } else {
            TBV_SALT_LEAF ^ ((leaf_node as u32) << 8) ^ (cur_branch_idx as u32)
        };
        let u_leaf = uniform_open01(seed, pos_ids[leaf_node] as usize, leaf_salt);
        if u_leaf < rho[chain_len] {
            for d in 1..=chain_len {
                let s = chain_nodes[d];
                accepted_slots.push(s);
                emitted.push(plan.tokens[s]);
            }
            win_row = leaf_node;
            win_mode = TreeResidualMode::PureTarget;
            win_rho = 1.0;
            win_z0 = 1.0;
            break;
        }

        // Backward scan `d = chain_len - 1` down to `0`
        let mut stop_d = 0usize;
        let mut stop_m = 0.0f64;
        for d in (0..chain_len).rev() {
            let u = chain_nodes[d];
            let desc = &descs[u];
            let nq = (desc.n_q as usize).min(16);
            let overlap: f64 = match chain_kinds[d] {
                0 => {
                    // Q1 or QTilde (supported on `q_ids[0..nq]`)
                    let mut ov = 0.0f64;
                    for j in 0..nq {
                        let p_j = if d == 0 {
                            eval_root_p(u, cur_mode, cur_rho_fork, cur_z_norm, desc.q_ids[j])
                        } else {
                            target_dists[u].prob(desc.q_ids[j]) as f64
                        };
                        ov += (rho[d] * p_j).min(desc.q_probs[j] as f64);
                    }
                    ov
                }
                1 => {
                    // Q2 without replacement (`v != child_tok[0]`) — only occurs at `d == 0`!
                    let x1 = desc.child_tok[0];
                    let inv_rem = desc.inv_one_minus_q1x1 as f64;
                    let mut ov = 0.0f64;
                    for j in 0..nq {
                        let id = desc.q_ids[j];
                        if id == x1 {
                            continue;
                        }
                        let p_j = eval_root_p(u, cur_mode, cur_rho_fork, cur_z_norm, id);
                        let q2_j = (desc.q_probs[j] as f64) * inv_rem;
                        ov += (rho[d] * p_j).min(q2_j);
                    }
                    ov
                }
                2 => {
                    // Deterministic `d0 = child_tok[0]` (`q = delta_{d0}`)
                    let d0 = desc.child_tok[0];
                    let p_d0 = if d == 0 {
                        eval_root_p(u, cur_mode, cur_rho_fork, cur_z_norm, d0)
                    } else {
                        target_dists[u].prob(d0) as f64
                    };
                    (rho[d] * p_d0).min(1.0)
                }
                3 => {
                    // Deterministic `d1 = child_tok2` (`q = delta_{d1}`)
                    let d1 = desc.child_tok2;
                    let p_d1 = if d == 0 {
                        eval_root_p(u, cur_mode, cur_rho_fork, cur_z_norm, d1)
                    } else {
                        target_dists[u].prob(d1) as f64
                    };
                    (rho[d] * p_d1).min(1.0)
                }
                _ => 0.0,
            };
            let m_d = (rho[d] - overlap).max(0.0);
            let r_d = m_d + (1.0 - rho[d]);
            let h_d = if d == 0 || r_d <= 0.0 { 1.0 } else { m_d / r_d };
            let back_salt = if chain_bidx[d] == 0 {
                BV_SALT_BACK.wrapping_add(u as u32)
            } else {
                TBV_SALT_BACK ^ ((u as u32) << 8) ^ (chain_bidx[d] as u32)
            };
            let u_d = uniform_open01(seed, pos_ids[u] as usize, back_salt);
            if d == 0 || u_d < h_d {
                stop_d = d;
                stop_m = m_d;
                break;
            }
        }

        // Advance accepted prefix along `chain_nodes[1..=stop_d]`
        for d in 1..=stop_d {
            let s = chain_nodes[d];
            accepted_slots.push(s);
            emitted.push(plan.tokens[s]);
        }

        let stop_node = chain_nodes[stop_d];
        let stop_kind = chain_kinds[stop_d];
        let stop_bidx = chain_bidx[stop_d] as usize;
        let (m_stop, _) = node_branches(stop_node);

        // Compute the new residual state at `stop_node` after rejecting branch `stop_bidx`
        let (next_mode, next_rho_fork, next_z0, next_z_norm) = if stop_d > 0 {
            // Stopped at a deeper node after testing its branch 0 (always kind 0 = Q1/QTilde!)
            debug_assert_eq!(stop_kind, 0);
            (TreeResidualMode::AfterQ1, rho[stop_d], stop_m, stop_m)
        } else {
            // Stopped at `cur_root` after testing `cur_branch_idx`
            match stop_kind {
                0 => {
                    // Tested Q1 / QTilde at `cur_root` (always first branch `cur_branch_idx == 0`)
                    (TreeResidualMode::AfterQ1, 1.0, stop_m, stop_m)
                }
                1 => {
                    // Tested Q2WithoutRepl at `cur_root` (2nd and final branch of `num_children == 2`)
                    (TreeResidualMode::AfterQ2WithoutRepl, cur_rho_fork, cur_z0, stop_m)
                }
                2 => {
                    // Tested DetD0 after QTilde at `cur_root`
                    let p_d0 = target_dists[stop_node].prob(descs[stop_node].child_tok[0]) as f64;
                    let z_rem = (cur_z0 - cur_rho_fork * p_d0).max(0.0);
                    (TreeResidualMode::AfterRevSlackD0, cur_rho_fork, cur_z0, z_rem)
                }
                3 => {
                    // Tested DetD1 after QTilde + DetD0 at `cur_root` (final branch of `num_children == 4`)
                    let p_d0 = target_dists[stop_node].prob(descs[stop_node].child_tok[0]) as f64;
                    let p_d1 = target_dists[stop_node].prob(descs[stop_node].child_tok2) as f64;
                    let z_rem = (cur_z0 - cur_rho_fork * p_d0 - cur_rho_fork * p_d1).max(0.0);
                    (TreeResidualMode::AfterRevSlackD0D1, cur_rho_fork, cur_z0, z_rem)
                }
                _ => unreachable!(),
            }
        };

        if stop_bidx + 1 < m_stop && next_z_norm > 0.0 {
            // Recurse iteratively to next sibling branch at `stop_node`!
            cur_root = stop_node;
            cur_branch_idx = stop_bidx + 1;
            cur_mode = next_mode;
            cur_rho_fork = next_rho_fork;
            cur_z0 = next_z0;
            cur_z_norm = next_z_norm;
        } else {
            win_row = stop_node;
            win_mode = next_mode;
            win_rho = next_rho_fork;
            win_z0 = next_z0;
            break;
        }
    }

    // Sample the single winning row `win_row` with exact residual weighting `win_mode`!
    let p_win = &target_dists[win_row];
    let d_win = &descs[win_row];
    let res_salt = if matches!(win_mode, TreeResidualMode::PureTarget | TreeResidualMode::AfterQ1) {
        BV_SALT_RES
    } else {
        TBV_SALT_RES ^ ((win_row as u32) << 8) ^ (win_mode as u32)
    };
    let u_res = uniform_open01(seed, pos_ids[win_row] as usize, res_salt);
    let eval_w = |tok: u32, pt: f64| -> f64 {
        match win_mode {
            TreeResidualMode::PureTarget => pt,
            TreeResidualMode::AfterQ1 => (win_rho * pt - d_win.q1_prob(tok)).max(0.0),
            TreeResidualMode::AfterQ2WithoutRepl => {
                if win_z0 <= 0.0 {
                    0.0
                } else {
                    let p1 = (win_rho * pt - d_win.q1_prob(tok)).max(0.0) / win_z0;
                    let q2 = if tok == d_win.child_tok[0] {
                        0.0
                    } else {
                        d_win.q1_prob(tok) * (d_win.inv_one_minus_q1x1 as f64)
                    };
                    (p1 - q2).max(0.0)
                }
            }
            TreeResidualMode::AfterRevSlackD0 => {
                if tok == d_win.child_tok[0] {
                    0.0
                } else {
                    (win_rho * pt - d_win.q1_prob(tok)).max(0.0)
                }
            }
            TreeResidualMode::AfterRevSlackD0D1 => {
                if tok == d_win.child_tok[0] || tok == d_win.child_tok2 {
                    0.0
                } else {
                    (win_rho * pt - d_win.q1_prob(tok)).max(0.0)
                }
            }
        }
    };

    let mut r_sum = 0.0f64;
    for &(tok, pt) in &p_win.items {
        r_sum += eval_w(tok, pt as f64);
    }
    let next_tok = if r_sum > 0.0 && r_sum.is_finite() {
        let target = u_res * r_sum;
        let mut acc = 0.0f64;
        let mut chosen = p_win.argmax_tok;
        for &(tok, pt) in &p_win.items {
            let wv = eval_w(tok, pt as f64);
            if wv > 0.0 {
                chosen = tok;
                acc += wv;
                if target <= acc {
                    break;
                }
            }
        }
        chosen
    } else {
        p_win.sample_categorical(u_res)
    };

    (accepted_slots, emitted, next_tok)
}

/// Derive an independent per-round seed for Leviathan rejection sampling so draft/verify uniforms
/// are NEVER reused across rejected rounds at the same `abs_pos` (guarantees joint multi-token unbiasedness!).
#[inline]
pub fn leviathan_round_seed(req_seed: u64, round_id: u64) -> u64 {
    splitmix64(
        req_seed
            ^ round_id
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(0xBF58_476D_1CE4_E5B9),
    )
}

/// Per-row descriptor (`160 bytes`, `#[repr(C)]`) uploaded to GPU for single-pass exact
/// Optimal-Coupling Leviathan Rejection Sampling + 2-Branch SpecInfer Tree Verification.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LeviathanRowDesc {
    /// `0` = leaf/bonus slot (draw exact sample from `p_target`),
    /// `1` = linear draft child `child_tok[0]`,
    /// `2` = 2-branch split (`child_tok[0]` primary, `child_tok[1]` secondary without replacement).
    pub num_children: u32,
    /// Number of active entries in `q_ids[0..n_q]` / `q_probs[0..n_q]` (`0..=16`).
    pub n_q: u32,
    /// Drafted child tokens `[x1, x2]`.
    pub child_tok: [u32; 2],
    /// Draft probabilities `[q_1(x1), q_2(x2)]` where `q_2(v) = q_1(v)/(1 - q_1(x1))` for `v != x1`.
    pub child_q: [f32; 2],
    /// `1.0 / (1.0 - q_1(x1))` when `num_children == 2`, else `0.0`.
    pub inv_one_minus_q1x1: f32,
    /// Third child token (`d1`, deterministic core #2) when `num_children == 4` (3-branch Reverse-Slack OT), else 0.
    pub child_tok2: u32,
    /// Support token IDs of `q_1` (at most 16 from DFlash 2 CandidateSelector).
    pub q_ids: [u32; 16],
    /// Exact normalized probabilities of `q_1` summing to `1.0`.
    pub q_probs: [f32; 16],
}

impl Default for LeviathanRowDesc {
    fn default() -> Self {
        Self::leaf()
    }
}

impl LeviathanRowDesc {
    pub const fn leaf() -> Self {
        Self {
            num_children: 0,
            n_q: 0,
            child_tok: [0, 0],
            child_q: [0.0, 0.0],
            inv_one_minus_q1x1: 0.0,
            child_tok2: 0,
            q_ids: [0; 16],
            q_probs: [0.0; 16],
        }
    }

    /// Exact point-mass proposal `q = delta_{x1}` (`q(x1) = 1.0`, `q(v != x1) = 0.0`).
    /// Under Leviathan rejection sampling, accepts `x1` with exact probability `p(x1)` and on
    /// rejection (`1 - p(x1)`) samples `v != x1` with exact probability `p(v) / (1 - p(x1))`,
    /// preserving the exact target marginal `p(v)` at EVERY temperature `T >= 0`!
    pub const fn from_point_mass(x1: u32) -> Self {
        let mut d = Self::leaf();
        d.num_children = 1;
        d.n_q = 1;
        d.child_tok[0] = x1;
        d.child_q[0] = 1.0;
        d.q_ids[0] = x1;
        d.q_probs[0] = 1.0;
        d
    }

    /// Build a 1-child (linear) Leviathan descriptor from sparse draft distribution `q1` (`<= 16` items).
    /// Guaranteed to serialize the exact normalized probability vector sampled by `sample_categorical`.
    pub fn from_single_child(x1: u32, q1: &NucleusDist) -> Self {
        let mut d = Self::leaf();
        let n = q1.items.len().min(16);
        let mut sum = 0.0f64;
        for i in 0..n {
            sum += q1.items[i].1.max(0.0) as f64;
        }
        let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut q1_x1 = 0.0f32;
        let mut written = 0usize;
        for i in 0..n {
            let (id, pr) = q1.items[i];
            let p_norm = ((pr.max(0.0) as f64) * inv_s) as f32;
            // Deduplicate defensively in case a caller passed duplicate token IDs
            if let Some(pos) = (0..written).find(|&j| d.q_ids[j] == id) {
                d.q_probs[pos] += p_norm;
                if id == x1 {
                    q1_x1 = d.q_probs[pos];
                }
            } else {
                d.q_ids[written] = id;
                d.q_probs[written] = p_norm;
                if id == x1 {
                    q1_x1 = p_norm;
                }
                written += 1;
            }
        }
        d.n_q = written as u32;
        d.num_children = 1;
        d.child_tok[0] = x1;
        d.child_q[0] = q1_x1;
        d
    }

    /// Build a 2-child (2-branch split) Leviathan descriptor where `x2` was sampled without
    /// replacement from `q_2(v) = q_1(v) / (1 - q_1(x1))` for `v != x1`.
    /// Degrades cleanly to 1-child if `x2 == x1` or `1 - q_1(x1) <= 1e-6`.
    pub fn from_two_children(x1: u32, x2: u32, q1: &NucleusDist) -> Self {
        let mut d = Self::from_single_child(x1, q1);
        let rem = 1.0f64 - d.child_q[0] as f64;
        if x2 == x1 || rem <= 1e-6 {
            return d;
        }
        let mut q1_x2 = 0.0f32;
        for i in 0..(d.n_q as usize) {
            if d.q_ids[i] == x2 {
                q1_x2 = d.q_probs[i];
                break;
            }
        }
        if q1_x2 <= 0.0 {
            return d;
        }
        let inv_rem = (1.0 / rem) as f32;
        d.num_children = 2;
        d.child_tok[1] = x2;
        d.child_q[1] = (q1_x2 as f64 / rem) as f32;
        d.inv_one_minus_q1x1 = inv_rem;
        d
    }

    /// Build a Reverse-Slack Simplex Optimal-Transport 2-Branch descriptor (`num_children == 3`)!
    ///
    /// - `d0` (`child_tok[0]`) MUST be chosen deterministically from `q1` (or deterministic SAM)
    ///   BEFORE any random draw at this node.
    /// - `explorer_r` (`child_tok[1]`) is drawn from the renormalized complement distribution
    ///   `q_tilde(v) = q1(v) / (1 - q1(d0))` for `v != d0` (stored directly in `q_ids`/`q_probs`).
    /// - Verifier tests `explorer_r` FIRST w.p. `min(1, p(r) / q_tilde(r))`; on rejection (exact
    ///   probability `Sigma = p(d0) + sum_{v != d0} max(0, p(v) - q_tilde(v))`), accepts `d0`
    ///   w.p. `p(d0) / Sigma`, else samples bonus from `max(0, p(v) - q_tilde(v))` (`v != d0`).
    /// - Exact marginal `P(out = v) == p(v)` for all `v`, with strictly higher acceptance than
    ///   standard 2-branch SpecInfer (`p(d0) + sum_{v != d0} min(p(v), q_tilde(v))`)!
    /// - Degrades cleanly to `from_point_mass(d0)` if `explorer_r == d0` or complement mass <= 1e-6
    ///   (preserving exact distribution because `d0` is deterministic before any draw!).
    pub fn from_reverse_slack_two_branch(d0: u32, explorer_r: u32, q1: &NucleusDist) -> Self {
        debug_assert!(q1.items.len() <= 16, "LeviathanRowDesc supports at most 16 q1 items");
        if explorer_r == d0 {
            return Self::from_point_mass(d0);
        }
        let n = q1.items.len().min(16);
        let mut comp_sum = 0.0f64;
        for i in 0..n {
            let (id, pr) = q1.items[i];
            if id != d0 {
                comp_sum += pr.max(0.0) as f64;
            }
        }
        if comp_sum <= 1e-6 {
            return Self::from_point_mass(d0);
        }
        let inv_comp = 1.0 / comp_sum;
        let mut d = Self::leaf();
        let mut out_n = 0usize;
        let mut qt_r = 0.0f32;
        for i in 0..n {
            let (id, pr) = q1.items[i];
            if id == d0 {
                continue;
            }
            let qt = ((pr.max(0.0) as f64) * inv_comp) as f32;
            if qt > 0.0 {
                d.q_ids[out_n] = id;
                d.q_probs[out_n] = qt;
                if id == explorer_r {
                    qt_r = qt;
                }
                out_n += 1;
            }
        }
        if qt_r <= 0.0 || out_n == 0 {
            return Self::from_point_mass(d0);
        }
        d.n_q = out_n as u32;
        d.num_children = 3;
        d.child_tok[0] = d0;
        d.child_tok[1] = explorer_r;
        d.child_q[0] = 0.0;
        d.child_q[1] = qt_r;
        d.inv_one_minus_q1x1 = inv_comp as f32;
        d
    }

    /// Build a 3-Branch Reverse-Slack Simplex Optimal-Transport descriptor (`num_children == 4`)!
    ///
    /// - `d0` (`child_tok[0]`, choice=1) and `d1` (`child_tok2`, choice=2) MUST be distinct and chosen
    ///   deterministically BEFORE any random draw at this node (e.g., Top-2 of `q1`, or SAM + Top-1!).
    /// - `explorer_r` (`child_tok[1]`, choice=3) is drawn from `q_tilde(v) = q1(v) / (1 - q1(d0) - q1(d1))`
    ///   on `V \ {d0, d1}` (stored directly in `q_ids`/`q_probs`).
    /// - Verifier tests `explorer_r` FIRST w.p. `min(1, p(r) / q_tilde(r))`; on rejection (exact
    ///   probability `Sigma = p(d0) + p(d1) + sum_{v not in {d0,d1}} max(0, p(v) - q_tilde(v))`),
    ///   accepts `d0` w.p. `p(d0)/Sigma`, `d1` w.p. `p(d1)/Sigma`, else samples bonus from residual!
    /// - Total acceptance = `p(d0) + p(d1) + sum_{v not in {d0,d1}} min(p(v), q_tilde(v))` (`0.0000` KL!).
    pub fn from_reverse_slack_three_branch(
        d0: u32,
        d1: u32,
        explorer_r: u32,
        q1: &NucleusDist,
    ) -> Self {
        debug_assert!(q1.items.len() <= 16, "LeviathanRowDesc supports at most 16 q1 items");
        if d1 == d0 || explorer_r == d0 || explorer_r == d1 {
            return Self::from_point_mass(d0);
        }
        let n = q1.items.len().min(16);
        let mut comp_sum = 0.0f64;
        for i in 0..n {
            let (id, pr) = q1.items[i];
            if id != d0 && id != d1 {
                comp_sum += pr.max(0.0) as f64;
            }
        }
        if comp_sum <= 1e-6 {
            return Self::from_point_mass(d0);
        }
        let inv_comp = 1.0 / comp_sum;
        let mut d = Self::leaf();
        let mut out_n = 0usize;
        let mut qt_r = 0.0f32;
        for i in 0..n {
            let (id, pr) = q1.items[i];
            if id == d0 || id == d1 {
                continue;
            }
            let qt = ((pr.max(0.0) as f64) * inv_comp) as f32;
            if qt > 0.0 {
                d.q_ids[out_n] = id;
                d.q_probs[out_n] = qt;
                if id == explorer_r {
                    qt_r = qt;
                }
                out_n += 1;
            }
        }
        if qt_r <= 0.0 || out_n == 0 {
            return Self::from_point_mass(d0);
        }
        d.n_q = out_n as u32;
        d.num_children = 4;
        d.child_tok[0] = d0;
        d.child_tok[1] = explorer_r;
        d.child_tok2 = d1;
        d.child_q[0] = 0.0;
        d.child_q[1] = qt_r;
        d.inv_one_minus_q1x1 = inv_comp as f32;
        d
    }

    #[inline]
    pub fn q1_prob(&self, tok: u32) -> f64 {
        for i in 0..(self.n_q as usize) {
            if self.q_ids[i] == tok {
                return self.q_probs[i] as f64;
            }
        }
        0.0
    }
}

/// CPU reference implementation of single-row Exact Leviathan Optimal-Coupling Rejection Sampling
/// (0, 1, or 2 children), returning packed `(choice << 30) | tok` bit-for-bit aligned with GPU
/// `batch_leviathan_topp_verify_kernel`.
pub fn leviathan_verify_row_cpu(
    p: &NucleusDist,
    desc: &LeviathanRowDesc,
    seed: u64,
    abs_pos: usize,
) -> u32 {
    if p.temperature <= 1e-6 {
        let tok = p.argmax_tok;
        if desc.num_children == 4 {
            if tok == desc.child_tok[0] {
                return (1u32 << 30) | tok;
            }
            if tok == desc.child_tok2 {
                return (2u32 << 30) | tok;
            }
            if tok == desc.child_tok[1] {
                return (3u32 << 30) | tok;
            }
            return tok;
        }
        if desc.num_children >= 1 && tok == desc.child_tok[0] {
            return (1u32 << 30) | tok;
        }
        if desc.num_children >= 2 && tok == desc.child_tok[1] {
            return (2u32 << 30) | tok;
        }
        return tok;
    }

    let u_res = uniform_open01(seed, abs_pos, LEV_SALT_RES);
    if desc.num_children == 0 {
        return p.sample_categorical(u_res);
    }

    let x1 = desc.child_tok[0];
    if desc.num_children == 3 || desc.num_children == 4 {
        let is_three = desc.num_children == 4;
        let x2 = desc.child_tok[1]; // explorer_r
        let x3 = desc.child_tok2;   // d1 (used only when is_three)
        let qt_r = desc.child_q[1] as f64;
        let p_x2 = p.prob(x2) as f64;
        let u1 = uniform_open01(seed, abs_pos, LEV_SALT_ACC1);
        if qt_r > 0.0 && u1 * qt_r <= p_x2 {
            let ch = if is_three { 3u32 } else { 2u32 };
            return (ch << 30) | x2;
        }
        let p_x1 = p.prob(x1) as f64;
        let p_x3 = if is_three { p.prob(x3) as f64 } else { 0.0 };
        let mut r_sum = 0.0f64;
        for &(tok, pt) in &p.items {
            if tok != x1 && (!is_three || tok != x3) {
                r_sum += (pt as f64 - desc.q1_prob(tok)).max(0.0);
            }
        }
        let sigma = p_x1 + p_x3 + r_sum;
        if sigma > 0.0 && sigma.is_finite() {
            let u2 = uniform_open01(seed, abs_pos, LEV_SALT_ACC2);
            let t = u2 * sigma;
            if t <= p_x1 {
                return (1u32 << 30) | x1;
            }
            if is_three && t <= p_x1 + p_x3 {
                return (2u32 << 30) | x3;
            }
            if r_sum > 0.0 && r_sum.is_finite() {
                let target = u_res * r_sum;
                let mut acc = 0.0f64;
                for &(tok, pt) in &p.items {
                    if tok == x1 || (is_three && tok == x3) {
                        continue;
                    }
                    let diff = (pt as f64 - desc.q1_prob(tok)).max(0.0);
                    if diff > 0.0 {
                        acc += diff;
                        if target <= acc {
                            return tok;
                        }
                    }
                }
                return p.argmax_tok;
            }
        }
        return if p_x1 > 0.0 {
            (1u32 << 30) | x1
        } else if is_three && p_x3 > 0.0 {
            (2u32 << 30) | x3
        } else {
            p.argmax_tok
        };
    }

    let q1_x1 = desc.child_q[0] as f64;
    let p_x1 = p.prob(x1) as f64;
    let u1 = uniform_open01(seed, abs_pos, LEV_SALT_ACC1);
    if q1_x1 > 0.0 && u1 * q1_x1 <= p_x1 {
        return (1u32 << 30) | x1;
    }

    // Exact residual 1: r1(v) = max(0, p(v) - q1(v))
    let mut r1_sum = 0.0f64;
    for &(tok, pt) in &p.items {
        let diff = (pt as f64 - desc.q1_prob(tok)).max(0.0);
        r1_sum += diff;
    }
    if r1_sum <= 1e-12 {
        return p.sample_categorical(u_res);
    }

    if desc.num_children >= 2 && desc.inv_one_minus_q1x1 > 0.0 && desc.child_q[1] > 0.0 {
        let x2 = desc.child_tok[1];
        let p1_x2 = (p.prob(x2) as f64 - desc.q1_prob(x2)).max(0.0) / r1_sum;
        let q2_x2 = desc.child_q[1] as f64;
        let u2 = uniform_open01(seed, abs_pos, LEV_SALT_ACC2);
        if u2 * q2_x2 <= p1_x2 {
            return (2u32 << 30) | x2;
        }
        // Exact residual 2: r2(v) = max(0, p^(1)(v) - q2(v))
        let inv_rem = desc.inv_one_minus_q1x1 as f64;
        let mut r2_sum = 0.0f64;
        for &(tok, pt) in &p.items {
            let p1_v = (pt as f64 - desc.q1_prob(tok)).max(0.0) / r1_sum;
            let q2_v = if tok == x1 { 0.0 } else { desc.q1_prob(tok) * inv_rem };
            r2_sum += (p1_v - q2_v).max(0.0);
        }
        if r2_sum > 1e-12 {
            let target = u_res * r2_sum;
            let mut acc = 0.0f64;
            for &(tok, pt) in &p.items {
                let p1_v = (pt as f64 - desc.q1_prob(tok)).max(0.0) / r1_sum;
                let q2_v = if tok == x1 { 0.0 } else { desc.q1_prob(tok) * inv_rem };
                let diff = (p1_v - q2_v).max(0.0);
                if diff > 0.0 {
                    acc += diff;
                    if target <= acc {
                        return tok;
                    }
                }
            }
            return p.argmax_tok;
        }
    }

    // Sample from exact residual 1
    let target = u_res * r1_sum;
    let mut acc = 0.0f64;
    for &(tok, pt) in &p.items {
        let diff = (pt as f64 - desc.q1_prob(tok)).max(0.0);
        if diff > 0.0 {
            acc += diff;
            if target <= acc {
                return tok;
            }
        }
    }
    p.argmax_tok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_leviathan_1branch_and_2branch_exact_distribution_and_beats_gumbel() {
        // Asymmetric 6-token target p vs mismatched 6-token draft q (TV ~ 0.30).
        let p_logits = vec![1.6f32, 1.35, 1.15, 0.9, 0.55, 0.1];
        let q_logits = vec![0.6f32, 1.75, 1.50, 0.4, 1.10, -0.4];
        let p = NucleusDist::from_logits(&p_logits, 0.8, 1.0);
        let q = NucleusDist::from_logits(&q_logits, 0.8, 1.0);
        let one_minus_tv = p.overlap_one_minus_tv(&q) as f64;

        let n = 200_000usize;
        let seed = 0x5EED_5F01_u64;
        let mut counts_1b = [0usize; 6];
        let mut counts_2b = [0usize; 6];
        let mut acc_gumbel = 0usize;
        let mut acc_1b = 0usize;
        let mut acc_2b = 0usize;

        for pos in 0..n {
            // Gumbel-Max CRN acceptance baseline
            let g_p = p.sample_gumbel_max(seed, pos);
            let g_q = q.sample_gumbel_max(seed, pos);
            if g_p == g_q {
                acc_gumbel += 1;
            }

            // Sample x1 ~ q, x2 ~ q(. | != x1)
            let x1 = q.sample_categorical(uniform_open01(seed, pos, LEV_SALT_DRAFT1));
            let d1 = LeviathanRowDesc::from_single_child(x1, &q);
            let r1 = leviathan_verify_row_cpu(&p, &d1, seed, pos);
            if (r1 >> 30) == 1 {
                acc_1b += 1;
            }
            counts_1b[(r1 & 0x3FFF_FFFF) as usize] += 1;

            let d2 = if let Some((x2, _)) =
                q.sample_categorical_excluding(x1, uniform_open01(seed, pos, LEV_SALT_DRAFT2))
            {
                LeviathanRowDesc::from_two_children(x1, x2, &q)
            } else {
                d1
            };
            let r2 = leviathan_verify_row_cpu(&p, &d2, seed, pos);
            if (r2 >> 30) >= 1 {
                acc_2b += 1;
            }
            counts_2b[(r2 & 0x3FFF_FFFF) as usize] += 1;
        }

        // 1. Exact distribution verification via Chi-Squared & max L_inf TV error
        let mut chi2_1b = 0.0f64;
        let mut chi2_2b = 0.0f64;
        for &(tok, exp_p) in &p.items {
            let exp_cnt = (exp_p as f64) * (n as f64);
            let c1 = counts_1b[tok as usize] as f64;
            let c2 = counts_2b[tok as usize] as f64;
            chi2_1b += (c1 - exp_cnt).powi(2) / exp_cnt;
            chi2_2b += (c2 - exp_cnt).powi(2) / exp_cnt;
            assert!(
                (c1 / n as f64 - exp_p as f64).abs() < 0.003,
                "1-branch tok={tok}: emp={:.5} vs exp={:.5}",
                c1 / n as f64,
                exp_p
            );
            assert!(
                (c2 / n as f64 - exp_p as f64).abs() < 0.003,
                "2-branch tok={tok}: emp={:.5} vs exp={:.5}",
                c2 / n as f64,
                exp_p
            );
        }
        // df = 5 -> critical value at p=0.001 is 20.515
        assert!(chi2_1b < 20.5, "1-branch chi2 too large: {chi2_1b:.2}");
        assert!(chi2_2b < 20.5, "2-branch chi2 too large: {chi2_2b:.2}");

        // 2. Acceptance ordering: alpha_2branch > alpha_1branch == (1 - TV) > alpha_gumbel!
        let a_gum = acc_gumbel as f64 / n as f64;
        let a_1b = acc_1b as f64 / n as f64;
        let a_2b = acc_2b as f64 / n as f64;
        assert!(
            (a_1b - one_minus_tv).abs() < 0.004,
            "1-branch alpha={a_1b:.4} must equal 1-TV={one_minus_tv:.4}"
        );
        assert!(
            a_1b > a_gum + 0.01,
            "Leviathan 1-branch ({a_1b:.4}) must strictly beat Gumbel-Max CRN ({a_gum:.4})"
        );
        assert!(
            a_2b > a_1b + 0.05,
            "Leviathan 2-branch ({a_2b:.4}) must strictly beat 1-branch ({a_1b:.4})"
        );
        eprintln!(
            "Leviathan MC (N={n}): chi2_1b={chi2_1b:.2} chi2_2b={chi2_2b:.2} | gumbel={a_gum:.4} 1-branch={a_1b:.4} (1-TV={one_minus_tv:.4}) 2-branch={a_2b:.4}"
        );
    }

    #[test]
    fn test_gumbel_max_crn_is_lossless_and_deterministic() {
        let logits = vec![2.0f32, 1.5, 1.0, 0.2, -3.0, -5.0];
        let p = NucleusDist::from_logits(&logits, 0.8, 0.95);
        // Verify probabilities sum to 1.0
        let s: f32 = p.items.iter().map(|&(_, pr)| pr).sum();
        assert!((s - 1.0).abs() < 1e-5, "sum={s}");

        // Empirical frequency over 20,000 positions must match exact `p` within 3-sigma!
        let mut counts = [0usize; 6];
        let n = 20_000usize;
        for pos in 0..n {
            let tok = p.sample_gumbel_max(0xCAFE_BABE, pos) as usize;
            counts[tok] += 1;
        }
        for &(tok, expected_p) in &p.items {
            let emp = counts[tok as usize] as f64 / n as f64;
            assert!(
                (emp - expected_p as f64).abs() < 0.015,
                "tok={tok}: emp={emp:.4} vs expected={expected_p:.4}"
            );
        }
    }

    #[test]
    fn test_two_branch_tree_mask_and_verify() {
        // Primary chain: 0(tok=10) -> 1(tok=20) -> 2(tok=30) -> 3(tok=40)
        // Alt branch off slot 1: 4(tok=99) -> 5(tok=88)
        let plan = SpecTreePlan::two_branch(&[10, 20, 30, 40], 1, &[99, 88]);
        assert_eq!(plan.tokens, vec![10, 20, 30, 40, 99, 88]);
        assert_eq!(plan.parent_slots, vec![-1, 0, 1, 2, 1, 4]);
        assert_eq!(plan.depths, vec![0, 1, 2, 3, 2, 3]);
        assert_eq!(plan.tree_mask[4], (1 << 0) | (1 << 1) | (1 << 4));
        assert_eq!(plan.tree_mask[5], (1 << 0) | (1 << 1) | (1 << 4) | (1 << 5));
        assert!(!plan.is_linear());

        // Craft greedy logits so slot 0 predicts 20, slot 1 predicts 99 (alt branch!),
        // slot 4 predicts 88, slot 5 predicts 77 (bonus).
        let vocab = 128;
        let mut logits = vec![-10.0f32; 6 * vocab];
        logits[0 * vocab + 20] = 10.0;
        logits[1 * vocab + 99] = 10.0;
        logits[4 * vocab + 88] = 10.0;
        logits[5 * vocab + 77] = 10.0;
        let (acc_slots, emitted, bonus) = plan.verify_gumbel_max(
            &logits,
            vocab,
            100,
            SampleConfig { temperature: 0.0, top_p: 1.0, seed: 42 },
        );
        assert_eq!(acc_slots, vec![0, 1, 4, 5]);
        assert_eq!(emitted, vec![20, 99, 88]);
        assert_eq!(bonus, 77);
    }

    #[test]
    fn test_multi_split_binary_tree_and_calibrated_temp_exact() {
        // Multi-split binary tree:
        //   0(tok=10) -> 1(tok=20) -> 2(tok=30) -> 3(tok=40)
        //     ├── 4(tok=50) -> 5(tok=60)  (2nd child off slot 0)
        //     └── (slot 1 has 2nd child 6(tok=70) -> 7(tok=80))
        let plan = SpecTreePlan::from_nodes(
            vec![10, 20, 30, 40, 50, 60, 70, 80],
            vec![-1, 0, 1, 2, 0, 4, 1, 6],
        );
        assert_eq!(plan.depths, vec![0, 1, 2, 3, 1, 2, 2, 3]);
        assert_eq!(plan.children[0], vec![1, 4]);
        assert_eq!(plan.children[1], vec![2, 6]);
        assert_eq!(plan.tree_mask[5], (1 << 0) | (1 << 4) | (1 << 5));
        assert_eq!(plan.tree_mask[7], (1 << 0) | (1 << 1) | (1 << 6) | (1 << 7));
        assert!(!plan.is_linear());

        // Verify Leviathan walk accepts slot 1 (choice=1), then slot 6 (choice=2), then slot 7 (choice=1), then bonus 99!
        let packed = vec![
            (1u32 << 30) | 20, // slot 0 -> child 0 = slot 1
            (2u32 << 30) | 70, // slot 1 -> child 1 = slot 6
            (0u32 << 30) | 1,  // slot 2 (unused)
            (0u32 << 30) | 1,  // slot 3 (unused)
            (0u32 << 30) | 1,  // slot 4 (unused)
            (0u32 << 30) | 1,  // slot 5 (unused)
            (1u32 << 30) | 80, // slot 6 -> child 0 = slot 7
            (0u32 << 30) | 99, // slot 7 -> bonus 99
        ];
        let (acc_slots, emitted, bonus) = plan.verify_leviathan_from_packed(&packed);
        assert_eq!(acc_slots, vec![0, 1, 6, 7]);
        assert_eq!(emitted, vec![20, 70, 80]);
        assert_eq!(bonus, 99);

        // Verify calibrated T_draft = 1.20 * T_target preserves EXACT target distribution p (0 bias!)
        let logits_p = vec![2.2f32, 1.8, 1.3, 0.7, 0.1, -0.5, -1.2, -2.0];
        let logits_q = vec![2.5f32, 1.5, 1.1, 0.9, 0.2, -0.3, -1.0, -1.8];
        let cids: Vec<u32> = (0..logits_q.len() as u32).collect();
        let p = NucleusDist::from_logits(&logits_p, 0.8, 0.95);
        let q_cal = NucleusDist::from_candidates(&cids, &logits_q, 0.8 * 1.20, 0.95);

        let n = 80_000usize;
        let mut counts = vec![0usize; logits_p.len()];
        for pos in 0..n {
            let x1 = q_cal.sample_categorical(uniform_open01(0x7A01, pos, LEV_SALT_DRAFT1));
            let desc = if q_cal.items.len() >= 2 && (1.0 - q_cal.prob(x1)) >= 0.15 {
                let (x2, _) = q_cal
                    .sample_categorical_excluding(x1, uniform_open01(0x7A01, pos, LEV_SALT_DRAFT2))
                    .unwrap();
                LeviathanRowDesc::from_two_children(x1, x2, &q_cal)
            } else {
                LeviathanRowDesc::from_single_child(x1, &q_cal)
            };
            let packed_row = leviathan_verify_row_cpu(&p, &desc, 0x7A01, pos);
            let tok = (packed_row & 0x3FFF_FFFF) as usize;
            counts[tok] += 1;
        }
        for &(tok, expected_p) in &p.items {
            let emp = counts[tok as usize] as f64 / n as f64;
            assert!(
                (emp - expected_p as f64).abs() < 0.008,
                "calibrated T_draft biased tok={tok}: emp={emp:.4} vs expected={expected_p:.4}"
            );
        }
    }

    #[test]
    fn test_reverse_slack_simplex_ot_1m_exact_and_beats_specinfer() {
        // Case 1: Classic analytic counterexample p=(0.5, 0.4, 0.1), q=(0.6, 0.2, 0.2).
        // Standard 2-branch SpecInfer accepts w.p. 0.875; Reverse-Slack Simplex OT accepts w.p. 1.000!
        let p3 = NucleusDist::from_candidates(&[0, 1, 2], &[0.5f32.ln(), 0.4f32.ln(), 0.1f32.ln()], 1.0, 1.0);
        let q3 = NucleusDist::from_candidates(&[0, 1, 2], &[0.6f32.ln(), 0.2f32.ln(), 0.2f32.ln()], 1.0, 1.0);
        let d0 = q3.argmax_tok; // deterministic argmax = 0
        assert_eq!(d0, 0);

        let n = 1_000_000usize;
        let seed = 0x8D01_A11Eu64;
        let mut cnt_rs = [0usize; 3];
        let mut acc_rs = 0usize;
        let mut acc_si = 0usize;

        for pos in 0..n {
            // Reverse-Slack Simplex OT
            let (r, _) = q3
                .sample_categorical_excluding(d0, uniform_open01(seed, pos, LEV_SALT_DRAFT2))
                .unwrap();
            let desc_rs = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r, &q3);
            assert_eq!(desc_rs.num_children, 3);
            let out_rs = leviathan_verify_row_cpu(&p3, &desc_rs, seed, pos);
            let ch_rs = out_rs >> 30;
            let tok_rs = (out_rs & 0x3FFF_FFFF) as usize;
            cnt_rs[tok_rs] += 1;
            if ch_rs >= 1 {
                acc_rs += 1;
            }

            // Standard 2-branch SpecInfer baseline on first 100k draws
            if pos < 100_000 {
                let x1 = q3.sample_categorical(uniform_open01(seed, pos, LEV_SALT_DRAFT1));
                let (x2, _) = q3
                    .sample_categorical_excluding(x1, uniform_open01(seed, pos, LEV_SALT_DRAFT2))
                    .unwrap();
                let desc_si = LeviathanRowDesc::from_two_children(x1, x2, &q3);
                let out_si = leviathan_verify_row_cpu(&p3, &desc_si, seed, pos);
                if (out_si >> 30) >= 1 {
                    acc_si += 1;
                }
            }
        }
        let expected3 = [0.5f64, 0.4, 0.1];
        let mut tv3 = 0.0f64;
        for k in 0..3 {
            let emp = cnt_rs[k] as f64 / n as f64;
            tv3 += 0.5 * (emp - expected3[k]).abs();
        }
        let rate_rs = acc_rs as f64 / n as f64;
        let rate_si = acc_si as f64 / 100_000.0;
        assert!(tv3 < 2e-3, "Reverse-Slack Case 1 TV={tv3:.5} >= 2e-3");
        assert!(
            rate_rs > 0.9999 && rate_si < 0.885,
            "Expected Reverse-Slack (~1.000) >> SpecInfer (~0.875), got rs={rate_rs:.5} si={rate_si:.5}"
        );

        // Case 2: Mismatched 6-token p vs q AND Case 3: external deterministic SAM token outside q support!
        let p6 = NucleusDist::from_logits(&[1.6f32, 1.35, 1.15, 0.9, 0.55, 0.1], 0.8, 1.0);
        let q6 = NucleusDist::from_logits(&[0.6f32, 1.75, 1.50, 0.4, 1.10, -0.4], 0.8, 1.0);
        let q6_sub = NucleusDist::from_candidates(&[1, 2, 3, 4], &[1.75f32, 1.50, 0.4, 1.10], 0.8, 1.0);
        let n2 = 200_000usize;
        let mut cnt6 = [0usize; 6];
        let mut cnt_sam = [0usize; 6];
        let mut acc6_rs = 0usize;
        let mut acc6_si = 0usize;

        for pos in 0..n2 {
            // Case 2: d0 = q6.argmax_tok
            let d0_6 = q6.argmax_tok;
            let (r6, _) = q6
                .sample_categorical_excluding(d0_6, uniform_open01(seed ^ 1, pos, LEV_SALT_DRAFT2))
                .unwrap();
            let desc6 = LeviathanRowDesc::from_reverse_slack_two_branch(d0_6, r6, &q6);
            let out6 = leviathan_verify_row_cpu(&p6, &desc6, seed ^ 1, pos);
            cnt6[(out6 & 0x3FFF_FFFF) as usize] += 1;
            if (out6 >> 30) >= 1 {
                acc6_rs += 1;
            }

            let x1 = q6.sample_categorical(uniform_open01(seed ^ 1, pos, LEV_SALT_DRAFT1));
            let (x2, _) = q6
                .sample_categorical_excluding(x1, uniform_open01(seed ^ 1, pos, LEV_SALT_DRAFT2))
                .unwrap();
            let desc6_si = LeviathanRowDesc::from_two_children(x1, x2, &q6);
            let out6_si = leviathan_verify_row_cpu(&p6, &desc6_si, seed ^ 1, pos);
            if (out6_si >> 30) >= 1 {
                acc6_si += 1;
            }

            // Case 3: external deterministic SAM token d0=0 NOT in q6_sub!
            let (r_sam, _) = q6_sub
                .sample_categorical_excluding(0, uniform_open01(seed ^ 2, pos, LEV_SALT_DRAFT2))
                .unwrap();
            let desc_sam = LeviathanRowDesc::from_reverse_slack_two_branch(0, r_sam, &q6_sub);
            let out_sam = leviathan_verify_row_cpu(&p6, &desc_sam, seed ^ 2, pos);
            cnt_sam[(out_sam & 0x3FFF_FFFF) as usize] += 1;
        }

        let mut tv6 = 0.0f64;
        let mut tv_sam = 0.0f64;
        for &(tok, ep) in &p6.items {
            let e6 = cnt6[tok as usize] as f64 / n2 as f64;
            let es = cnt_sam[tok as usize] as f64 / n2 as f64;
            tv6 += 0.5 * (e6 - ep as f64).abs();
            tv_sam += 0.5 * (es - ep as f64).abs();
        }
        assert!(tv6 < 4e-3, "Reverse-Slack Case 2 TV={tv6:.5} >= 4e-3");
        assert!(tv_sam < 4e-3, "Reverse-Slack SAM-outside-q TV={tv_sam:.5} >= 4e-3");
        assert!(
            acc6_rs > acc6_si,
            "Reverse-Slack ({acc6_rs}) should beat SpecInfer ({acc6_si}) on 6-token mismatch"
        );
    }

    #[test]
    fn test_reverse_slack_three_branch_1m_exact_and_beats_two_branch() {
        let p6 = NucleusDist::from_logits(&[1.6f32, 1.45, 1.20, 0.95, 0.65, 0.2], 0.8, 1.0);
        let q6 = NucleusDist::from_logits(&[0.7f32, 1.75, 1.55, 0.50, 1.10, -0.3], 0.8, 1.0);
        let d0 = q6.items[0].0;
        let d1 = q6.items[1].0;
        assert_ne!(d0, d1);

        let n = 1_000_000usize;
        let seed = 0x8D04_3B01u64;
        let mut cnt3 = [0usize; 6];
        let mut acc3 = 0usize;
        let mut acc2 = 0usize;

        for pos in 0..n {
            let (r3, _) = q6
                .sample_categorical_excluding2(d0, d1, uniform_open01(seed, pos, LEV_SALT_DRAFT2))
                .unwrap();
            let desc3 = LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r3, &q6);
            assert_eq!(desc3.num_children, 4);
            let out3 = leviathan_verify_row_cpu(&p6, &desc3, seed, pos);
            cnt3[(out3 & 0x3FFF_FFFF) as usize] += 1;
            if (out3 >> 30) >= 1 {
                acc3 += 1;
            }
            if pos < 100_000 {
                let (r2, _) = q6
                    .sample_categorical_excluding(d0, uniform_open01(seed, pos, LEV_SALT_DRAFT2))
                    .unwrap();
                let desc2 = LeviathanRowDesc::from_reverse_slack_two_branch(d0, r2, &q6);
                let out2 = leviathan_verify_row_cpu(&p6, &desc2, seed, pos);
                if (out2 >> 30) >= 1 {
                    acc2 += 1;
                }
            }
        }
        let mut tv3 = 0.0f64;
        for &(tok, ep) in &p6.items {
            let emp = cnt3[tok as usize] as f64 / n as f64;
            tv3 += 0.5 * (emp - ep as f64).abs();
        }
        let rate3 = acc3 as f64 / n as f64;
        let rate2 = acc2 as f64 / 100_000.0;
        assert!(tv3 < 2e-3, "3-branch Reverse-Slack TV={tv3:.5} >= 2e-3");
        assert!(
            rate3 > rate2 + 0.03,
            "3-branch Reverse-Slack ({rate3:.4}) should strictly beat 2-branch ({rate2:.4})"
        );
    }

    #[test]
    fn test_8e_eps_2_neg20_three_token_exact_and_degenerate_fallback() {
        // 1. Degenerate Reverse-Slack constructors MUST fall back to exact point-mass (`child_q[0] == 1.0`),
        //    NEVER `from_single_child` on deterministic `d0` (which would inflate P(d0) when q(d0) < 1)!
        let q_deg = NucleusDist::from_candidates(&[10, 20], &[0.6f32.ln(), 0.4f32.ln()], 1.0, 1.0);
        let d2_eq = LeviathanRowDesc::from_reverse_slack_two_branch(10, 10, &q_deg);
        assert_eq!(d2_eq.num_children, 1);
        assert_eq!(d2_eq.child_tok[0], 10);
        assert_eq!(d2_eq.child_q[0], 1.0);
        assert_eq!(d2_eq.n_q, 1);

        let d3_eq = LeviathanRowDesc::from_reverse_slack_three_branch(10, 20, 20, &q_deg);
        assert_eq!(d3_eq.num_children, 1);
        assert_eq!(d3_eq.child_tok[0], 10);
        assert_eq!(d3_eq.child_q[0], 1.0);

        // Verify point-mass fallback is 100% unbiased on p = [0.2, 0.8] even though q(10) = 0.6!
        let p_deg = NucleusDist::from_candidates(&[10, 20], &[0.2f32.ln(), 0.8f32.ln()], 1.0, 1.0);
        let n_deg = 40_000usize;
        let mut cnt10 = 0usize;
        for pos in 0..n_deg {
            let out = leviathan_verify_row_cpu(&p_deg, &d2_eq, 0x8E01_1111, pos) & 0x3FFF_FFFF;
            if out == 10 {
                cnt10 += 1;
            }
        }
        let emp10 = cnt10 as f64 / n_deg as f64;
        assert!((emp10 - 0.2).abs() < 0.01, "Degenerate fallback biased: emp10={emp10:.5} vs 0.2");

        // 2. Tiny-tail residual precision test: eps = 2^-20, p = [1 - 2*eps, eps, eps],
        //    q = [0.5, 0.5, 0.0] (token 2 outside q support; explorer r=1 has q_tilde(1)=1.0).
        //    When explorer r=1 is rejected (w.p. 1 - eps), remaining sigma = p(0) + r_sum
        //    with r_sum = p(2) = eps ~ 9.537e-7. Also test near-zero sigma = eps (when p=[0, 1-eps, eps],
        //    d0=0, r=1, q_tilde(1)=1.0 => p(0)=0, r_sum=p(2)=eps): residual cutoff `> 0.0` MUST sample
        //    token 2 w.p. 1.0 on rejection (not collapse to argmax token 1)!
        let eps = 2.0f32.powi(-20);
        let p_tiny = NucleusDist {
            items: vec![(0, 0.0), (1, 1.0 - eps), (2, eps)],
            argmax_tok: 1,
            raw_entropy: 0.0,
            raw_sum_in_nucleus: 1.0,
            temperature: 1.0,
            max_logit: 0.0,
            z_sum: 1.0,
        };
        let q_tiny = NucleusDist {
            items: vec![(0, 0.5), (1, 0.5)],
            argmax_tok: 0,
            raw_entropy: 0.693,
            raw_sum_in_nucleus: 1.0,
            temperature: 1.0,
            max_logit: 0.0,
            z_sum: 1.0,
        };
        let desc_tiny = LeviathanRowDesc::from_reverse_slack_two_branch(0, 1, &q_tiny);
        assert_eq!(desc_tiny.num_children, 3);
        // Check extreme tiny residual: p = [0, 1 - 1e-16_f32_equiv -> use 2^-30] where f64 residual is 1e-16 < 1e-15!
        // In f32 NucleusDist, 2^-20 has exact representation; check rejection explicitly via deterministic u1 > 1 - eps.
        let mut rej_cnt = 0usize;
        let mut rej_tok2 = 0usize;
        for pos in 0..4_000_000usize {
            let u1 = uniform_open01(0x8E02_2222, pos, LEV_SALT_ACC1);
            if u1 > (1.0 - eps as f64) {
                rej_cnt += 1;
                let out = leviathan_verify_row_cpu(&p_tiny, &desc_tiny, 0x8E02_2222, pos);
                if (out & 0x3FFF_FFFF) == 2 {
                    rej_tok2 += 1;
                }
            }
        }
        assert!(rej_cnt > 0, "expected at least one rejection in 4M draws for eps=2^-20");
        assert_eq!(
            rej_tok2, rej_cnt,
            "every rejection on p=[0, 1-2^-20, 2^-20] must emit tok=2, got {rej_tok2}/{rej_cnt}"
        );

        // 3. Also verify sub-1e-15 positive f32 residual (`1e-20`) never collapses to argmax_tok!
        let eps_sub = 1e-20f32;
        let p_sub = NucleusDist {
            items: vec![(0, 0.0), (1, 0.5), (2, eps_sub)],
            argmax_tok: 1,
            raw_entropy: 0.0,
            raw_sum_in_nucleus: 1.0,
            temperature: 1.0,
            max_logit: 0.0,
            z_sum: 1.0,
        };
        let mut sub_rej = 0usize;
        let mut sub_tok2 = 0usize;
        for pos in 0..2000usize {
            let out = leviathan_verify_row_cpu(&p_sub, &desc_tiny, 0x8E03_3333, pos);
            if (out >> 30) == 0 {
                sub_rej += 1;
                if (out & 0x3FFF_FFFF) == 2 {
                    sub_tok2 += 1;
                }
            }
        }
        assert!(sub_rej > 800, "expected ~1000 rejections, got {sub_rej}");
        assert_eq!(
            sub_tok2, sub_rej,
            "sub-1e-15 residual (1e-20) must emit tok=2 on every rejection, got {sub_tok2}/{sub_rej}"
        );
    }

    /// QA-10A: Independent exact-enumeration TVD proof (`V = 6, gamma = 3`, zero Monte Carlo noise!)
    /// 1. Enumerates ALL `6^3 = 216` draft chains and verifies exact BlockVerify (Sun et al. 2024)
    ///    reproduces the exact 4-token joint target distribution `P(y0, y1, y2, y3)` over all `6^4 = 1296`
    ///    outcomes with `TVD < 1e-12` for BOTH `top_p = 1.0` and `top_p = 0.8` (including `T_d = 0.65*T`!).
    /// 2. Proves QA-1: conditioning BlockVerify vs Leviathan on a post-draw plan property (`is_linear`
    ///    after stochastic branching) breaks lossless exactness (`TVD > 1e-3`), whereas deciding the
    ///    verifier strictly BEFORE drawing any draft tokens preserves `TVD < 1e-12` in BOTH modes!
    #[test]
    fn qa10_exact_enumeration_block_verify_and_predraw_tvd() {
        const V: usize = 6;
        const GAMMA: usize = 3; // 3 draft tokens + 1 bonus = 4 emitted tokens

        // Deterministic history-dependent logits for target `p` and intentionally mismatched draft `q`
        // (chosen so `p(x0) < q(x0)` and `p(x1) > q(x1)` occur frequently, exercising BlockVerify rescue!).
        let target_dist = |step: usize, h: &[usize], top_p: f32| -> [f64; V] {
            let mut logits = [0.0f32; V];
            let mut hash = (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
            for &tok in h {
                hash = splitmix64(hash ^ ((tok as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
            }
            for v in 0..V {
                let r = splitmix64(hash ^ (v as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                logits[v] = ((u - 0.5) * 3.0) as f32;
            }
            let d = NucleusDist::from_logits(&logits, 0.8, top_p);
            let mut p = [0.0f64; V];
            let mut s = 0.0f64;
            for &(id, pr) in &d.items {
                p[id as usize] += pr as f64;
                s += pr as f64;
            }
            for pr in &mut p {
                *pr /= s;
            }
            p
        };

        let draft_dist = |step: usize, h: &[usize], top_p: f32| -> [f64; V] {
            let mut logits = [0.0f32; V];
            let mut hash = (step as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0xCAFE_BABE;
            for &tok in h {
                hash = splitmix64(hash ^ ((tok as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            }
            for v in 0..V {
                let r = splitmix64(hash ^ (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                // Strong bias on v == step % V to force frequent p < q dips AND p > q rescues!
                let bias = if v == (step % V) { 1.1 } else { 0.0 };
                logits[v] = ((u - 0.5) * 2.6 + bias) as f32;
            }
            // Cooled draft temperature T_d = 0.65 * 0.8 = 0.52 (matching Phase 9B!)
            let d = NucleusDist::from_logits(&logits, 0.52, top_p);
            // Round-trip through `LeviathanRowDesc::from_single_child` to verify exact descriptor normalization!
            let desc = LeviathanRowDesc::from_single_child(d.argmax_tok, &d);
            let mut q = [0.0f64; V];
            let mut s = 0.0f64;
            for j in 0..(desc.n_q as usize) {
                q[desc.q_ids[j] as usize] += desc.q_probs[j] as f64;
                s += desc.q_probs[j] as f64;
            }
            assert!((s - 1.0).abs() < 1e-6, "descriptor q sum={s} must be normalized");
            for pr in &mut q {
                *pr /= s;
            }
            q
        };

        // Helper: add probability mass `w` to the exact target completion of prefix `pref` up to length 4.
        let add_completed = |joint: &mut [f64], pref: &[usize], w: f64, top_p: f32| {
            if w <= 0.0 {
                return;
            }
            match pref.len() {
                4 => {
                    let idx = ((pref[0] * V + pref[1]) * V + pref[2]) * V + pref[3];
                    joint[idx] += w;
                }
                3 => {
                    let p3 = target_dist(3, pref, top_p);
                    for y3 in 0..V {
                        let idx = ((pref[0] * V + pref[1]) * V + pref[2]) * V + y3;
                        joint[idx] += w * p3[y3];
                    }
                }
                2 => {
                    let p2 = target_dist(2, pref, top_p);
                    for y2 in 0..V {
                        let p3 = target_dist(3, &[pref[0], pref[1], y2], top_p);
                        for y3 in 0..V {
                            let idx = ((pref[0] * V + pref[1]) * V + y2) * V + y3;
                            joint[idx] += w * p2[y2] * p3[y3];
                        }
                    }
                }
                1 => {
                    let p1 = target_dist(1, pref, top_p);
                    for y1 in 0..V {
                        let p2 = target_dist(2, &[pref[0], y1], top_p);
                        for y2 in 0..V {
                            let p3 = target_dist(3, &[pref[0], y1, y2], top_p);
                            for y3 in 0..V {
                                let idx = ((pref[0] * V + y1) * V + y2) * V + y3;
                                joint[idx] += w * p1[y1] * p2[y2] * p3[y3];
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        };

        // Part 1: Exact BlockVerify over ALL 6^3 = 216 chains for both top_p = 1.0 and top_p = 0.8
        for &top_p in &[1.0f32, 0.8f32] {
            let mut exact_joint = vec![0.0f64; V * V * V * V];
            let p0 = target_dist(0, &[], top_p);
            for y0 in 0..V {
                let p1 = target_dist(1, &[y0], top_p);
                for y1 in 0..V {
                    let p2 = target_dist(2, &[y0, y1], top_p);
                    for y2 in 0..V {
                        let p3 = target_dist(3, &[y0, y1, y2], top_p);
                        for y3 in 0..V {
                            exact_joint[((y0 * V + y1) * V + y2) * V + y3] =
                                p0[y0] * p1[y1] * p2[y2] * p3[y3];
                        }
                    }
                }
            }

            let mut bv_joint = vec![0.0f64; V * V * V * V];
            let q0 = draft_dist(0, &[], top_p);
            let mut rescue_mass = 0.0f64;
            for x0 in 0..V {
                if q0[x0] == 0.0 {
                    continue;
                }
                let p1 = target_dist(1, &[x0], top_p);
                let q1 = draft_dist(1, &[x0], top_p);
                for x1 in 0..V {
                    if q1[x1] == 0.0 {
                        continue;
                    }
                    let p2 = target_dist(2, &[x0, x1], top_p);
                    let q2 = draft_dist(2, &[x0, x1], top_p);
                    for x2 in 0..V {
                        if q2[x2] == 0.0 {
                            continue;
                        }
                        let q_chain = q0[x0] * q1[x1] * q2[x2];
                        let p_rows = [p0, p1, p2];
                        let q_rows = [q0, q1, q2];
                        let xs = [x0, x1, x2];

                        // Exact GPU Stage 2 Step A forward rho[0..=GAMMA]
                        let mut rho = [0.0f64; GAMMA + 1];
                        rho[0] = 1.0;
                        for d in 0..GAMMA {
                            let ratio = if q_rows[d][xs[d]] > 0.0 {
                                p_rows[d][xs[d]] / q_rows[d][xs[d]]
                            } else {
                                0.0
                            };
                            rho[d + 1] = (rho[d] * ratio).min(1.0);
                        }
                        if p0[x0] < q0[x0] && rho[GAMMA] > p0[x0] / q0[x0] {
                            rescue_mass += q_chain * (rho[GAMMA] - p0[x0] / q0[x0]);
                        }

                        // Leaf accept (acc_len = GAMMA = 3): emit [x0, x1, x2] + bonus y3 ~ p3
                        add_completed(&mut bv_joint, &[x0, x1, x2], q_chain * rho[GAMMA], top_p);

                        // Leaf reject (prob 1 - rho[GAMMA]): exact backward pass d = GAMMA-1 ..= 0
                        let mut rem_rej_prob = q_chain * (1.0 - rho[GAMMA]);
                        for d in (0..GAMMA).rev() {
                            let mut overlap = 0.0f64;
                            for v in 0..V {
                                overlap += (rho[d] * p_rows[d][v]).min(q_rows[d][v]);
                            }
                            let m_d = (rho[d] - overlap).max(0.0);
                            let r_d = m_d + (1.0 - rho[d]);
                            let h_d = if d == 0 || r_d <= 0.0 { 1.0 } else { m_d / r_d };
                            let stop_prob = rem_rej_prob * h_d;
                            rem_rej_prob *= 1.0 - h_d;

                            if stop_prob > 0.0 && m_d > 0.0 {
                                for v in 0..V {
                                    let rv = (rho[d] * p_rows[d][v] - q_rows[d][v]).max(0.0);
                                    if rv > 0.0 {
                                        let mut pref = xs[..d].to_vec();
                                        pref.push(v);
                                        add_completed(
                                            &mut bv_joint,
                                            &pref,
                                            stop_prob * (rv / m_d),
                                            top_p,
                                        );
                                    }
                                }
                            }
                        }
                        assert!(
                            rem_rej_prob.abs() < 1e-14,
                            "unallocated rejection mass {rem_rej_prob}"
                        );
                    }
                }
            }

            let tvd: f64 = 0.5
                * exact_joint
                    .iter()
                    .zip(bv_joint.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>();
            assert!(
                rescue_mass > 1e-3,
                "test should actually exercise BlockVerify suffix rescue (top_p={top_p}, rescue={rescue_mass})"
            );
            assert!(
                tvd < 1e-12,
                "BlockVerify exact-enumeration TVD={tvd:.3e} >= 1e-12 (top_p={top_p})!"
            );
        }

        // Part 2: Prove QA-1 (post-draw switching between Leviathan & BlockVerify violates TVD,
        // whereas pre-draw selection preserves TVD < 1e-12!)
        // Consider a 2-step chain (x0, x1) where a tree policy branches at step 2 ONLY when x1 == 0
        // (creating a non-linear tree when x1 == 0, and a linear chain when x1 != 0).
        // Under BlockVerify, individual `(x0, x1)` pairs have `P_BV(accept x0 | x0, x1) != rho1(x0)`
        // (only the expectation over ALL `x1 ~ q1` equals `rho1(x0)`!).
        // Switching post-draw (`is_linear` -> BlockVerify for `x1 != 0`, Leviathan for `x1 == 0`)
        // breaks that exact expectation identity and strictly biases `P(y0)` (TVD > 1e-3),
        // whereas deciding BlockVerify vs Leviathan BEFORE drawing `(x0, x1)` preserves TVD < 1e-12!
        let top_p = 1.0f32;
        let p0 = target_dist(0, &[], top_p);
        let q0 = draft_dist(0, &[], top_p);
        let branch_x1 = 0usize;
        let eval_marginal_y0 = |post_draw_switch: bool, pre_draw_block_verify: bool| -> [f64; V] {
            let mut marg = [0.0f64; V];
            for x0 in 0..V {
                if q0[x0] == 0.0 {
                    continue;
                }
                let p1 = target_dist(1, &[x0], top_p);
                let q1 = draft_dist(1, &[x0], top_p);
                let mut r0_sum = 0.0f64;
                for v in 0..V {
                    r0_sum += (p0[v] - q0[v]).max(0.0);
                }
                for x1 in 0..V {
                    if q1[x1] == 0.0 {
                        continue;
                    }
                    let qc = q0[x0] * q1[x1];
                    // BUGGY post-draw rule: run Leviathan if drawn `x1` triggered step-2 branching,
                    // else run BlockVerify on the drawn linear chain!
                    // FIXED pre-draw rule (QA-1): use the same verifier for ALL drawn `(x0, x1)`!
                    let run_bv = if post_draw_switch {
                        x1 != branch_x1
                    } else {
                        pre_draw_block_verify
                    };
                    if !run_bv {
                        // Exact Leviathan at step 0
                        let acc0 = (p0[x0] / q0[x0]).min(1.0);
                        marg[x0] += qc * acc0;
                        let rej0 = qc * (1.0 - acc0);
                        if rej0 > 0.0 && r0_sum > 0.0 {
                            for v in 0..V {
                                marg[v] += rej0 * ((p0[v] - q0[v]).max(0.0) / r0_sum);
                            }
                        }
                    } else {
                        // Exact 2-step BlockVerify
                        let rho1 = (p0[x0] / q0[x0]).min(1.0);
                        let rho2 = (rho1 * (p1[x1] / q1[x1])).min(1.0);
                        // Leaf accept keeps x0
                        marg[x0] += qc * rho2;
                        let rej_leaf = qc * (1.0 - rho2);
                        // Backward d = 1
                        let mut ov1 = 0.0f64;
                        for v in 0..V {
                            ov1 += (rho1 * p1[v]).min(q1[v]);
                        }
                        let m1 = (rho1 - ov1).max(0.0);
                        let r1 = m1 + (1.0 - rho1);
                        let h1 = if r1 > 0.0 { m1 / r1 } else { 1.0 };
                        // Stop at d = 1: still accepted x0!
                        marg[x0] += rej_leaf * h1;
                        // Stop at d = 0: emit from row 0 residual
                        let stop0 = rej_leaf * (1.0 - h1);
                        if stop0 > 0.0 && r0_sum > 0.0 {
                            for v in 0..V {
                                marg[v] += stop0 * ((p0[v] - q0[v]).max(0.0) / r0_sum);
                            }
                        }
                    }
                }
            }
            marg
        };

        let tvd_y0 = |m: [f64; V]| -> f64 {
            0.5 * m.iter().zip(p0.iter()).map(|(a, b)| (a - b).abs()).sum::<f64>()
        };
        let tvd_pre_bv = tvd_y0(eval_marginal_y0(false, true));
        let tvd_pre_lev = tvd_y0(eval_marginal_y0(false, false));
        let tvd_post_bug = tvd_y0(eval_marginal_y0(true, false));
        assert!(
            tvd_pre_bv < 1e-12,
            "pre-draw BlockVerify must have 0 TVD, got {tvd_pre_bv:.3e}"
        );
        assert!(
            tvd_pre_lev < 1e-12,
            "pre-draw Leviathan must have 0 TVD, got {tvd_pre_lev:.3e}"
        );
        assert!(
            tvd_post_bug > 1e-3,
            "post-draw switching must exhibit nonzero TVD distortion (QA-1 proof), got {tvd_post_bug:.3e}"
        );
    }

    /// P10-1 Exact-Enumeration TVD Proof (`< 1e-12` TVD, zero Monte Carlo noise!) for Recursive
    /// Without-Replacement & Reverse-Slack `TreeBlockVerify` (`arXiv:2505.12398` + `arXiv:2403.10444`):
    /// Proves exact 3-token joint distribution `P(y0, y1, y2)` matches target `M_b` to `< 1e-12` TVD
    /// across ALL 4 branching architectures:
    ///   (1) 2-branch without-replacement (`num_children == 2`) with depth-2 rebound on BOTH branches
    ///   (2) 2-branch Reverse-Slack Simplex OT (`num_children == 3`) with depth-2 rebound on BOTH branches
    ///   (3) 3-branch Reverse-Slack Simplex OT (`num_children == 4`) with depth-2 rebound on ALL 3 branches
    ///   (4) Nested multi-fork tree (fork at root AND fork at depth-1 with `rho_1 < 1.0`)
    ///   (5) External deterministic SAM graft (`d0` outside `q` support!)
    /// Tested for BOTH `top_p = 1.0` & `top_p = 0.8`, AND BOTH `T = 0.8` & `T = 1.0`!
    #[test]
    fn p10_1_exact_enumeration_tree_block_verify_tvd_under_1e12() {
        const V: usize = 5;

        let target_dist = |step: usize, h: &[usize], temp: f32, top_p: f32| -> [f64; V] {
            let mut logits = [0.0f32; V];
            let mut hash = (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA101_0001;
            for &tok in h {
                hash = splitmix64(hash ^ ((tok as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)));
            }
            for v in 0..V {
                let r = splitmix64(hash ^ (v as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                logits[v] = ((u - 0.5) * 2.8) as f32;
            }
            let d = NucleusDist::from_logits(&logits, temp, top_p);
            let mut p = [0.0f64; V];
            let mut s = 0.0f64;
            for &(id, pr) in &d.items {
                p[id as usize] += pr as f64;
                s += pr as f64;
            }
            for pr in &mut p {
                *pr /= s;
            }
            p
        };

        let draft_dist = |step: usize, h: &[usize], temp: f32, top_p: f32| -> [f64; V] {
            let mut logits = [0.0f32; V];
            let mut hash = (step as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0xB202_0002;
            for &tok in h {
                hash = splitmix64(hash ^ ((tok as u64 + 3).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            }
            for v in 0..V {
                let r = splitmix64(hash ^ (v as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                let u = ((r >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let bias = if v == (step % V) { 0.9 } else { 0.0 };
                logits[v] = ((u - 0.5) * 2.4 + bias) as f32;
            }
            // Cooled draft temperature T_d = 0.65 * T
            let d = NucleusDist::from_logits(&logits, temp * 0.65, top_p);
            let mut q = [0.0f64; V];
            let mut s = 0.0f64;
            for &(id, pr) in &d.items {
                q[id as usize] += pr as f64;
                s += pr as f64;
            }
            for pr in &mut q {
                *pr /= s;
            }
            q
        };

        // Add probability mass `w` to the exact target completion of prefix `pref` up to length 3 (`y0, y1, y2`).
        let add_completed3 = |joint: &mut [f64], pref: &[usize], w: f64, temp: f32, top_p: f32| {
            if w <= 0.0 {
                return;
            }
            match pref.len() {
                3 => {
                    joint[(pref[0] * V + pref[1]) * V + pref[2]] += w;
                }
                2 => {
                    let p2 = target_dist(2, pref, temp, top_p);
                    for y2 in 0..V {
                        joint[(pref[0] * V + pref[1]) * V + y2] += w * p2[y2];
                    }
                }
                1 => {
                    let p1 = target_dist(1, pref, temp, top_p);
                    for y1 in 0..V {
                        let p2 = target_dist(2, &[pref[0], y1], temp, top_p);
                        for y2 in 0..V {
                            joint[(pref[0] * V + y1) * V + y2] += w * p1[y1] * p2[y2];
                        }
                    }
                }
                _ => unreachable!(),
            }
        };

        // Exact analytic 2-step BlockVerify over chain `(x0, x1)` against `(p_first, p_second)` and `(q_first, q_second)`.
        // Adds all emitted outcomes (accepted `>= 1` tokens) to `joint` and returns `(stop_at_0_prob, residual_at_0)`!
        let run_2step_bv = |joint: &mut [f64],
                            w_in: f64,
                            x0: usize,
                            x1: usize,
                            p0: &[f64; V],
                            q0: &[f64; V],
                            p1: &[f64; V],
                            q1: &[f64; V],
                            temp: f32,
                            top_p: f32|
         -> (f64, [f64; V]) {
            let rho1 = if q0[x0] > 0.0 { (p0[x0] / q0[x0]).min(1.0) } else { 0.0 };
            let rho2 = if q1[x1] > 0.0 {
                (rho1 * (p1[x1] / q1[x1])).min(1.0)
            } else {
                0.0
            };
            // Leaf accept: [x0, x1] + bonus y2 ~ p2(. | x0, x1)
            add_completed3(joint, &[x0, x1], w_in * rho2, temp, top_p);
            let rem = w_in * (1.0 - rho2);
            // Backward d = 1
            let mut ov1 = 0.0f64;
            for v in 0..V {
                ov1 += (rho1 * p1[v]).min(q1[v]);
            }
            let m1 = (rho1 - ov1).max(0.0);
            let r1 = m1 + (1.0 - rho1);
            let h1 = if r1 > 0.0 { m1 / r1 } else { 1.0 };
            let stop1 = rem * h1;
            let stop0 = rem * (1.0 - h1);
            if stop1 > 0.0 && m1 > 0.0 {
                for v in 0..V {
                    let rv = (rho1 * p1[v] - q1[v]).max(0.0);
                    if rv > 0.0 {
                        add_completed3(joint, &[x0, v], stop1 * (rv / m1), temp, top_p);
                    }
                }
            }
            // Exact normalized residual at d = 0
            let mut m0 = 0.0f64;
            let mut res0 = [0.0f64; V];
            for v in 0..V {
                res0[v] = (p0[v] - q0[v]).max(0.0);
                m0 += res0[v];
            }
            if m0 > 0.0 {
                for rv in &mut res0 {
                    *rv /= m0;
                }
            }
            (stop0, res0)
        };

        for &(temp, top_p) in &[(0.8f32, 1.0f32), (0.8, 0.8), (1.0, 1.0), (1.0, 0.85)] {
            let p0 = target_dist(0, &[], temp, top_p);
            let q0 = draft_dist(0, &[], temp, top_p);

            let mut exact_joint = vec![0.0f64; V * V * V];
            for y0 in 0..V {
                let p1 = target_dist(1, &[y0], temp, top_p);
                for y1 in 0..V {
                    let p2 = target_dist(2, &[y0, y1], temp, top_p);
                    for y2 in 0..V {
                        exact_joint[(y0 * V + y1) * V + y2] = p0[y0] * p1[y1] * p2[y2];
                    }
                }
            }

            // --- Case (1): 2-Branch Without-Replacement TreeBlockVerify (depth 2 on BOTH branches) ---
            {
                let mut joint = vec![0.0f64; V * V * V];
                for c1 in 0..V {
                    if q0[c1] == 0.0 {
                        continue;
                    }
                    let p1_a = target_dist(1, &[c1], temp, top_p);
                    let q1_a = draft_dist(1, &[c1], temp, top_p);
                    let rem_q = 1.0 - q0[c1];
                    let mut q_excl = [0.0f64; V];
                    if rem_q > 1e-12 {
                        for v in 0..V {
                            if v != c1 {
                                q_excl[v] = q0[v] / rem_q;
                            }
                        }
                    }
                    for a1 in 0..V {
                        if q1_a[a1] == 0.0 {
                            continue;
                        }
                        let w_a = q0[c1] * q1_a[a1];
                        let (stop0, res0) = run_2step_bv(
                            &mut joint, w_a, c1, a1, &p0, &q0, &p1_a, &q1_a, temp, top_p,
                        );
                        if stop0 <= 0.0 {
                            continue;
                        }
                        if rem_q <= 1e-12 {
                            for v in 0..V {
                                add_completed3(&mut joint, &[v], stop0 * res0[v], temp, top_p);
                            }
                        } else {
                            for c2 in 0..V {
                                if q_excl[c2] == 0.0 {
                                    continue;
                                }
                                let p1_b = target_dist(1, &[c2], temp, top_p);
                                let q1_b = draft_dist(1, &[c2], temp, top_p);
                                for b1 in 0..V {
                                    if q1_b[b1] == 0.0 {
                                        continue;
                                    }
                                    let w_b = stop0 * q_excl[c2] * q1_b[b1];
                                    let (stop_b, res_b) = run_2step_bv(
                                        &mut joint, w_b, c2, b1, &res0, &q_excl, &p1_b, &q1_b,
                                        temp, top_p,
                                    );
                                    for v in 0..V {
                                        add_completed3(
                                            &mut joint,
                                            &[v],
                                            stop_b * res_b[v],
                                            temp,
                                            top_p,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                let tvd: f64 = 0.5
                    * exact_joint
                        .iter()
                        .zip(joint.iter())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>();
                assert!(
                    tvd < 1e-12,
                    "2-branch without-repl TreeBlockVerify TVD={tvd:.3e} >= 1e-12 (T={temp}, p={top_p})"
                );
            }

            // --- Case (2): 2-Branch Reverse-Slack Simplex OT TreeBlockVerify (Explorer first, det d0 second) ---
            // --- AND Case (5): External deterministic SAM token d0_sam outside q_sub support! ---
            for &external_sam in &[false, true] {
                let d0 = if external_sam {
                    // Pick token with smallest q0 and zero it out in q_sub to test SAM outside q support!
                    (0..V)
                        .min_by(|&a, &b| q0[a].total_cmp(&q0[b]))
                        .unwrap()
                } else {
                    (0..V)
                        .max_by(|&a, &b| q0[a].total_cmp(&q0[b]))
                        .unwrap()
                };
                let mut q_tilde = [0.0f64; V];
                let mut s_qt = 0.0f64;
                for v in 0..V {
                    if v != d0 {
                        q_tilde[v] = q0[v];
                        s_qt += q0[v];
                    }
                }
                if s_qt <= 1e-12 {
                    continue;
                }
                for v in 0..V {
                    q_tilde[v] /= s_qt;
                }
                let mut delta_d0 = [0.0f64; V];
                delta_d0[d0] = 1.0;

                let mut joint = vec![0.0f64; V * V * V];
                let p1_d0 = target_dist(1, &[d0], temp, top_p);
                let q1_d0 = draft_dist(1, &[d0], temp, top_p);
                for r in 0..V {
                    if q_tilde[r] == 0.0 {
                        continue;
                    }
                    let p1_r = target_dist(1, &[r], temp, top_p);
                    let q1_r = draft_dist(1, &[r], temp, top_p);
                    for r1 in 0..V {
                        if q1_r[r1] == 0.0 {
                            continue;
                        }
                        let w_r = q_tilde[r] * q1_r[r1];
                        let (stop0, res0) = run_2step_bv(
                            &mut joint, w_r, r, r1, &p0, &q_tilde, &p1_r, &q1_r, temp, top_p,
                        );
                        if stop0 <= 0.0 {
                            continue;
                        }
                        for d_next in 0..V {
                            if q1_d0[d_next] == 0.0 {
                                continue;
                            }
                            let w_d = stop0 * q1_d0[d_next];
                            let (stop_d, res_d) = run_2step_bv(
                                &mut joint, w_d, d0, d_next, &res0, &delta_d0, &p1_d0, &q1_d0,
                                temp, top_p,
                            );
                            for v in 0..V {
                                add_completed3(&mut joint, &[v], stop_d * res_d[v], temp, top_p);
                            }
                        }
                    }
                }
                let tvd: f64 = 0.5
                    * exact_joint
                        .iter()
                        .zip(joint.iter())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>();
                assert!(
                    tvd < 1e-12,
                    "2-branch Reverse-Slack (sam={external_sam}) TreeBlockVerify TVD={tvd:.3e} >= 1e-12 (T={temp}, p={top_p})"
                );
            }

            // --- Case (3): 3-Branch Reverse-Slack Simplex OT TreeBlockVerify (Explorer, d0, d1 — all depth 2!) ---
            {
                let mut order: Vec<usize> = (0..V).collect();
                order.sort_by(|&a, &b| q0[b].total_cmp(&q0[a]));
                let d0 = order[0];
                let d1 = order[1];
                let mut q_tilde = [0.0f64; V];
                let mut s_qt = 0.0f64;
                for v in 0..V {
                    if v != d0 && v != d1 {
                        q_tilde[v] = q0[v];
                        s_qt += q0[v];
                    }
                }
                if s_qt > 1e-12 {
                    for v in 0..V {
                        q_tilde[v] /= s_qt;
                    }
                    let mut delta_d0 = [0.0f64; V];
                    delta_d0[d0] = 1.0;
                    let mut delta_d1 = [0.0f64; V];
                    delta_d1[d1] = 1.0;
                    let p1_d0 = target_dist(1, &[d0], temp, top_p);
                    let q1_d0 = draft_dist(1, &[d0], temp, top_p);
                    let p1_d1 = target_dist(1, &[d1], temp, top_p);
                    let q1_d1 = draft_dist(1, &[d1], temp, top_p);

                    let mut joint = vec![0.0f64; V * V * V];
                    for r in 0..V {
                        if q_tilde[r] == 0.0 {
                            continue;
                        }
                        let p1_r = target_dist(1, &[r], temp, top_p);
                        let q1_r = draft_dist(1, &[r], temp, top_p);
                        for r1 in 0..V {
                            if q1_r[r1] == 0.0 {
                                continue;
                            }
                            let (stop0, res0) = run_2step_bv(
                                &mut joint,
                                q_tilde[r] * q1_r[r1],
                                r,
                                r1,
                                &p0,
                                &q_tilde,
                                &p1_r,
                                &q1_r,
                                temp,
                                top_p,
                            );
                            if stop0 <= 0.0 {
                                continue;
                            }
                            for dn0 in 0..V {
                                if q1_d0[dn0] == 0.0 {
                                    continue;
                                }
                                let (stop1, res1) = run_2step_bv(
                                    &mut joint,
                                    stop0 * q1_d0[dn0],
                                    d0,
                                    dn0,
                                    &res0,
                                    &delta_d0,
                                    &p1_d0,
                                    &q1_d0,
                                    temp,
                                    top_p,
                                );
                                if stop1 <= 0.0 {
                                    continue;
                                }
                                for dn1 in 0..V {
                                    if q1_d1[dn1] == 0.0 {
                                        continue;
                                    }
                                    let (stop2, res2) = run_2step_bv(
                                        &mut joint,
                                        stop1 * q1_d1[dn1],
                                        d1,
                                        dn1,
                                        &res1,
                                        &delta_d1,
                                        &p1_d1,
                                        &q1_d1,
                                        temp,
                                        top_p,
                                    );
                                    for v in 0..V {
                                        add_completed3(
                                            &mut joint,
                                            &[v],
                                            stop2 * res2[v],
                                            temp,
                                            top_p,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let tvd: f64 = 0.5
                        * exact_joint
                            .iter()
                            .zip(joint.iter())
                            .map(|(a, b)| (a - b).abs())
                            .sum::<f64>();
                    assert!(
                        tvd < 1e-12,
                        "3-branch Reverse-Slack TreeBlockVerify TVD={tvd:.3e} >= 1e-12 (T={temp}, p={top_p})"
                    );
                }
            }

            // --- Case (4): Nested Multi-Fork Tree (2-branch without-repl at depth 0 AND 2-branch at depth 1!) ---
            // Verifies `rho[1] < 1.0` exact residual propagation into a deeper fork!
            {
                let mut joint = vec![0.0f64; V * V * V];
                for c1 in 0..V {
                    if q0[c1] == 0.0 {
                        continue;
                    }
                    let p1_a = target_dist(1, &[c1], temp, top_p);
                    let q1_a = draft_dist(1, &[c1], temp, top_p);
                    let rho1 = (p0[c1] / q0[c1]).min(1.0);
                    let mut ov1 = 0.0f64;
                    for v in 0..V {
                        ov1 += (rho1 * p1_a[v]).min(q1_a[v]);
                    }
                    let m1 = (rho1 - ov1).max(0.0);
                    let mut r1_norm = [0.0f64; V];
                    if m1 > 0.0 {
                        for v in 0..V {
                            r1_norm[v] = (rho1 * p1_a[v] - q1_a[v]).max(0.0) / m1;
                        }
                    }
                    let mut m0 = 0.0f64;
                    let mut res0 = [0.0f64; V];
                    for v in 0..V {
                        res0[v] = (p0[v] - q0[v]).max(0.0);
                        m0 += res0[v];
                    }
                    if m0 > 0.0 {
                        for rv in &mut res0 {
                            *rv /= m0;
                        }
                    }
                    let rem_q0 = 1.0 - q0[c1];
                    let mut q0_excl = [0.0f64; V];
                    if rem_q0 > 1e-12 {
                        for v in 0..V {
                            if v != c1 {
                                q0_excl[v] = q0[v] / rem_q0;
                            }
                        }
                    }

                    for a1 in 0..V {
                        if q1_a[a1] == 0.0 {
                            continue;
                        }
                        let w_a = q0[c1] * q1_a[a1];
                        let rho2 = (rho1 * (p1_a[a1] / q1_a[a1])).min(1.0);
                        add_completed3(&mut joint, &[c1, a1], w_a * rho2, temp, top_p);
                        let rem = w_a * (1.0 - rho2);
                        let r1_den = m1 + (1.0 - rho1);
                        let h1 = if r1_den > 0.0 { m1 / r1_den } else { 1.0 };
                        let stop1 = rem * h1;
                        let stop0 = rem * (1.0 - h1);

                        // If stopped at depth-1 fork `c1`: recurse into 2nd child `a2 ~ q1_a(. | != a1)` against `r1_norm`!
                        if stop1 > 0.0 {
                            let rem_q1 = 1.0 - q1_a[a1];
                            if rem_q1 <= 1e-12 || m1 <= 0.0 {
                                for v in 0..V {
                                    add_completed3(&mut joint, &[c1, v], stop1 * r1_norm[v], temp, top_p);
                                }
                            } else {
                                for a2 in 0..V {
                                    if a2 == a1 || q1_a[a2] == 0.0 {
                                        continue;
                                    }
                                    let q1_ex = q1_a[a2] / rem_q1;
                                    let acc_a2 = (r1_norm[a2] / q1_ex).min(1.0);
                                    let w_a2 = stop1 * q1_ex;
                                    add_completed3(&mut joint, &[c1, a2], w_a2 * acc_a2, temp, top_p);
                                    let rej_a2 = w_a2 * (1.0 - acc_a2);
                                    if rej_a2 > 0.0 {
                                        let mut z_ex = 0.0f64;
                                        let mut r_ex = [0.0f64; V];
                                        for v in 0..V {
                                            let q2v = if v == a1 { 0.0 } else { q1_a[v] / rem_q1 };
                                            r_ex[v] = (r1_norm[v] - q2v).max(0.0);
                                            z_ex += r_ex[v];
                                        }
                                        if z_ex > 0.0 {
                                            for v in 0..V {
                                                add_completed3(
                                                    &mut joint,
                                                    &[c1, v],
                                                    rej_a2 * (r_ex[v] / z_ex),
                                                    temp,
                                                    top_p,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // If stopped at depth-0 fork: recurse into 2nd child `c2 ~ q0(. | != c1)`!
                        if stop0 > 0.0 {
                            if rem_q0 <= 1e-12 {
                                for v in 0..V {
                                    add_completed3(&mut joint, &[v], stop0 * res0[v], temp, top_p);
                                }
                            } else {
                                for c2 in 0..V {
                                    if q0_excl[c2] == 0.0 {
                                        continue;
                                    }
                                    let p1_b = target_dist(1, &[c2], temp, top_p);
                                    let q1_b = draft_dist(1, &[c2], temp, top_p);
                                    for b1 in 0..V {
                                        if q1_b[b1] == 0.0 {
                                            continue;
                                        }
                                        let (stop_b, res_b) = run_2step_bv(
                                            &mut joint,
                                            stop0 * q0_excl[c2] * q1_b[b1],
                                            c2,
                                            b1,
                                            &res0,
                                            &q0_excl,
                                            &p1_b,
                                            &q1_b,
                                            temp,
                                            top_p,
                                        );
                                        for v in 0..V {
                                            add_completed3(
                                                &mut joint,
                                                &[v],
                                                stop_b * res_b[v],
                                                temp,
                                                top_p,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let tvd: f64 = 0.5
                    * exact_joint
                        .iter()
                        .zip(joint.iter())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>();
                assert!(
                    tvd < 1e-12,
                    "Nested multi-fork TreeBlockVerify TVD={tvd:.3e} >= 1e-12 (T={temp}, p={top_p})"
                );
            }
        }
    }

    /// Direct Monte Carlo verification of `tree_block_verify_cpu` across ALL 4 node types
    /// (including nested multi-fork with `rho < 1`, Reverse-Slack 2-branch & 3-branch, and SAM outside `q`)!
    #[test]
    fn p10_1_tree_block_verify_cpu_unbiased_mc_and_rebound_beats_token_tree() {
        const V: usize = 6;
        let p0 = NucleusDist::from_logits(&[1.6f32, 1.45, 1.15, 0.90, 0.55, 0.1], 0.8, 0.95);
        let q0 = NucleusDist::from_logits(&[0.9f32, 1.75, 1.45, 0.50, 1.05, -0.3], 0.52, 0.95);
        // Step-1 target & draft intentionally have strong ratio rebound `p1 / q1 > 1` on most tokens!
        let p1_by_tok: Vec<NucleusDist> = (0..V)
            .map(|t| {
                let mut l = [0.2f32; V];
                l[(t + 1) % V] = 2.6;
                l[(t + 2) % V] = 1.4;
                l[(t + 3) % V] = 0.8;
                NucleusDist::from_logits(&l, 0.8, 0.95)
            })
            .collect();
        let q1_by_tok: Vec<NucleusDist> = (0..V)
            .map(|t| {
                let mut l = [0.6f32; V];
                l[(t + 1) % V] = 1.4;
                l[(t + 2) % V] = 1.5;
                l[(t + 3) % V] = 1.1;
                NucleusDist::from_logits(&l, 0.52, 0.95)
            })
            .collect();
        let p2_dummy = NucleusDist::from_logits(&[2.0f32, 1.0, 0.5, 0.0, -0.5, -1.0], 0.8, 0.95);

        let n = 150_000usize;
        let d0 = q0.items[0].0;
        let d1 = q0.items[1].0;

        // Test 3-branch Reverse-Slack TreeBlockVerify (depth 2 on all 3 branches -> 7 nodes!)
        let mut counts_y0 = [0usize; V];
        let mut sum_tau_tbv = 0usize;
        let mut sum_tau_tok = 0usize;
        for round in 0..n {
            let rseed = leviathan_round_seed(0x9101_0001, round as u64);
            let (r_exp, _) = q0
                .sample_categorical_excluding2(d0, d1, uniform_open01(rseed, 0, LEV_SALT_DRAFT2))
                .unwrap();
            let root_desc = LeviathanRowDesc::from_reverse_slack_three_branch(d0, d1, r_exp, &q0);
            let b0_t1 = q1_by_tok[d0 as usize]
                .sample_categorical(uniform_open01(rseed, 1, LEV_SALT_DRAFT_ALT));
            let b1_t1 = q1_by_tok[d1 as usize]
                .sample_categorical(uniform_open01(rseed, 2, LEV_SALT_DRAFT_ALT));
            let b2_t1 = q1_by_tok[r_exp as usize]
                .sample_categorical(uniform_open01(rseed, 3, LEV_SALT_DRAFT_ALT));

            // Slots: 0=anchor, 1=d0, 2=b0_t1, 3=d1, 4=b1_t1, 5=r_exp, 6=b2_t1
            let plan = SpecTreePlan::from_nodes(
                vec![0, d0, b0_t1, d1, b1_t1, r_exp, b2_t1],
                vec![-1, 0, 1, 0, 3, 0, 5],
            );
            let descs = vec![
                root_desc,
                LeviathanRowDesc::from_single_child(b0_t1, &q1_by_tok[d0 as usize]),
                LeviathanRowDesc::leaf(),
                LeviathanRowDesc::from_single_child(b1_t1, &q1_by_tok[d1 as usize]),
                LeviathanRowDesc::leaf(),
                LeviathanRowDesc::from_single_child(b2_t1, &q1_by_tok[r_exp as usize]),
                LeviathanRowDesc::leaf(),
            ];
            let tdists = vec![
                p0.clone(),
                p1_by_tok[d0 as usize].clone(),
                p2_dummy.clone(),
                p1_by_tok[d1 as usize].clone(),
                p2_dummy.clone(),
                p1_by_tok[r_exp as usize].clone(),
                p2_dummy.clone(),
            ];
            let pos_ids = [10i32, 11, 12, 11, 12, 11, 12];
            let (_acc_slots, emitted, bonus) =
                tree_block_verify_cpu(&plan, &descs, &tdists, &pos_ids, rseed);
            let y0 = if emitted.is_empty() { bonus } else { emitted[0] };
            counts_y0[y0 as usize] += 1;
            sum_tau_tbv += emitted.len() + 1;

            // Compare against TokenVerify on the exact same tree!
            let packed: Vec<u32> = (0..7)
                .map(|s| leviathan_verify_row_cpu(&tdists[s], &descs[s], rseed, pos_ids[s] as usize))
                .collect();
            let (_as2, em2, _b2) = plan.verify_leviathan_from_packed(&packed);
            sum_tau_tok += em2.len() + 1;
        }

        let mut tv = 0.0f64;
        for &(tok, ep) in &p0.items {
            let emp = counts_y0[tok as usize] as f64 / n as f64;
            tv += 0.5 * (emp - ep as f64).abs();
        }
        let tau_tbv = sum_tau_tbv as f64 / n as f64;
        let tau_tok = sum_tau_tok as f64 / n as f64;
        assert!(tv < 4e-3, "tree_block_verify_cpu 3-branch Reverse-Slack TV={tv:.5} >= 4e-3");
        assert!(
            tau_tbv > tau_tok + 0.02,
            "TreeBlockVerify ({tau_tbv:.4}) must strictly beat TokenVerify tree ({tau_tok:.4}) via ratio rebound!"
        );
    }
}
