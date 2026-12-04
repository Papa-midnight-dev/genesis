use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use thiserror::Error;

const MAGIC: &[u8; 8] = b"KVDIFF01";

#[derive(Debug, Error)]
pub enum KvDiffError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid KVDIFF01 magic header")]
    InvalidMagic,
    #[error("unexpected EOF reading KVDIFF01 record {0}")]
    Truncated(usize),
}

#[derive(Debug, Clone)]
pub struct KvDiffRecord {
    pub pos: u32,
    pub top1_tok: u32,
    pub next_tok_logp: f32,
    pub topk: Vec<(u32, f32)>,
}

#[derive(Debug, Clone)]
pub struct KvDiffFile {
    pub top_k: usize,
    pub records: Vec<KvDiffRecord>,
}

impl KvDiffFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, KvDiffError> {
        let mut f = File::open(path)?;
        let mut hdr = [0u8; 16];
        f.read_exact(&mut hdr)?;
        if &hdr[0..8] != MAGIC {
            return Err(KvDiffError::InvalidMagic);
        }
        let n_sampled = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        let top_k = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;

        let rec_bytes = 12 + top_k * 8;
        let mut raw = vec![0u8; n_sampled * rec_bytes];
        f.read_exact(&mut raw)
            .map_err(|_| KvDiffError::Truncated(n_sampled))?;

        let mut records = Vec::with_capacity(n_sampled);
        for i in 0..n_sampled {
            let base = i * rec_bytes;
            let pos = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let top1_tok = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let next_tok_logp = f32::from_le_bytes(raw[base + 8..base + 12].try_into().unwrap());
            let mut topk = Vec::with_capacity(top_k);
            for j in 0..top_k {
                let off = base + 12 + j * 8;
                let tok = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                let lp = f32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
                topk.push((tok, lp));
            }
            records.push(KvDiffRecord {
                pos,
                top1_tok,
                next_tok_logp,
                topk,
            });
        }
        Ok(Self { top_k, records })
    }
}

/// Read little-endian `u32` token stream (e.g., `eval_32k.u32`).
pub fn load_tokens_u32(path: impl AsRef<Path>, limit: Option<usize>) -> io::Result<Vec<u32>> {
    let raw = std::fs::read(path)?;
    let total = raw.len() / 4;
    let count = limit.map_or(total, |n| n.min(total));
    let mut toks = Vec::with_capacity(count);
    for i in 0..count {
        toks.push(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()));
    }
    Ok(toks)
}

#[derive(Debug, Clone, Default)]
pub struct ParityMetrics {
    pub positions_compared: usize,
    pub top1_matches: usize,
    pub non_finite_count: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub mean_abs_top1_logp_diff: f64,
    pub mean_nll_ref: f64,
    pub mean_nll_cand: f64,
}

impl ParityMetrics {
    pub fn top1_pct(&self) -> f64 {
        if self.positions_compared == 0 {
            0.0
        } else {
            100.0 * self.top1_matches as f64 / self.positions_compared as f64
        }
    }

    /// Strict parity gate: requires exact coverage of all expected positions (> 0),
    /// zero NaN/Inf logits/KLs, finite `mean_kl <= max_mean_kl`, and `top1_pct >= min_top1_pct`.
    pub fn is_valid_and_within(
        &self,
        expected_positions: usize,
        max_mean_kl: f64,
        min_top1_pct: f64,
    ) -> bool {
        self.positions_compared > 0
            && self.positions_compared == expected_positions
            && self.non_finite_count == 0
            && self.mean_kl.is_finite()
            && self.max_kl.is_finite()
            && self.mean_kl <= max_mean_kl
            && self.top1_pct() >= min_top1_pct
    }
}

impl fmt::Display for ParityMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Parity (n={}): top-1={}/{} ({:.2}%), mean_KL={:.6}, max_KL={:.6}, mean_|dlogp_top1|={:.5}, NLL_ref={:.4} vs NLL_cand={:.4}",
            self.positions_compared,
            self.top1_matches,
            self.positions_compared,
            self.top1_pct(),
            self.mean_kl,
            self.max_kl,
            self.mean_abs_top1_logp_diff,
            self.mean_nll_ref,
            self.mean_nll_cand,
        )
    }
}

/// Compute `log_softmax` over a slice of f32 logits (in FP64 for numerical stability).
pub fn log_softmax_f32(logits: &[f32]) -> Vec<f32> {
    let max_v = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| (x as f64 - max_v).exp()).sum();
    let lse = max_v + sum_exp.ln();
    logits.iter().map(|&x| (x as f64 - lse) as f32).collect()
}

/// Compare candidate log-probabilities at sampled positions against a `KVDIFF01` oracle file.
/// `cand_logprobs_by_pos` maps `pos -> log_softmax(logits[pos])` (full vocab slice).
pub fn evaluate_parity_against_oracle(
    oracle: &KvDiffFile,
    tokens: &[u32],
    cand_logprobs_by_pos: &HashMap<u32, Vec<f32>>,
) -> ParityMetrics {
    let mut m = ParityMetrics::default();
    let mut sum_kl = 0.0f64;
    let mut sum_top1_diff = 0.0f64;
    let mut sum_nll_ref = 0.0f64;
    let mut sum_nll_cand = 0.0f64;

    let verbose = std::env::var_os("GENESIS_PARITY_VERBOSE").is_some();
    let mut worst: Vec<(f64, u32, u32, u32)> = Vec::new();
    for rec in &oracle.records {
        let Some(cand_lp) = cand_logprobs_by_pos.get(&rec.pos) else {
            continue;
        };
        m.positions_compared += 1;

        // Guard against NaN/Inf logits before argmax/KL (note: `f64::NAN.max(0.0) == 0.0` in Rust!)
        if cand_lp.iter().any(|v| !v.is_finite()) {
            m.non_finite_count += 1;
            sum_kl = f64::NAN;
            m.max_kl = f64::NAN;
            continue;
        }

        // Candidate argmax
        let mut best_tok = 0u32;
        let mut best_lp = f32::NEG_INFINITY;
        for (idx, &lp) in cand_lp.iter().enumerate() {
            if lp > best_lp {
                best_lp = lp;
                best_tok = idx as u32;
            }
        }
        if best_tok == rec.top1_tok {
            m.top1_matches += 1;
        }

        // Top-1 logp diff on reference's top-1 token
        let ref_top1_lp = rec.topk[0].1 as f64;
        let cand_ref_top1_lp = cand_lp[rec.top1_tok as usize] as f64;
        sum_top1_diff += (ref_top1_lp - cand_ref_top1_lp).abs();

        // KL(P_ref || P_cand) over top-K + lumped tail probability mass
        let mut p_ref_sum = 0.0f64;
        let mut p_cand_sum = 0.0f64;
        let mut kl = 0.0f64;
        for &(tok, r_lp) in &rec.topk {
            let p_r = (r_lp as f64).exp();
            let c_lp = cand_lp[tok as usize] as f64;
            let p_c = c_lp.exp();
            p_ref_sum += p_r;
            p_cand_sum += p_c;
            kl += p_r * ((r_lp as f64) - c_lp);
        }
        let tail_r = (1.0 - p_ref_sum).max(1e-12);
        let tail_c = (1.0 - p_cand_sum).max(1e-12);
        if 1.0 - p_ref_sum > 1e-9 {
            kl += tail_r * (tail_r.ln() - tail_c.ln());
        }
        if !kl.is_finite() {
            m.non_finite_count += 1;
            sum_kl = f64::NAN;
            m.max_kl = f64::NAN;
            continue;
        }
        let kl = if kl < 0.0 { 0.0 } else { kl };
        if verbose {
            worst.push((kl, rec.pos, rec.top1_tok, best_tok));
        }
        sum_kl += kl;
        if m.max_kl.is_finite() && kl > m.max_kl {
            m.max_kl = kl;
        }

        // Next-token NLL
        let next_pos = rec.pos as usize + 1;
        if next_pos < tokens.len() {
            let next_tok = tokens[next_pos] as usize;
            sum_nll_ref += -(rec.next_tok_logp as f64);
            sum_nll_cand += -(cand_lp[next_tok] as f64);
        }
    }

    if m.positions_compared > 0 {
        let denom = m.positions_compared as f64;
        m.mean_kl = if m.non_finite_count > 0 {
            f64::NAN
        } else {
            sum_kl / denom
        };
        m.mean_abs_top1_logp_diff = sum_top1_diff / denom;
        m.mean_nll_ref = sum_nll_ref / denom;
        m.mean_nll_cand = sum_nll_cand / denom;
    } else {
        m.mean_kl = f64::NAN;
        m.max_kl = f64::NAN;
    }
    if verbose && !worst.is_empty() {
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        eprintln!("  [PARITY_VERBOSE] top-10 worst KL (n={}):", worst.len());
        for (kl, pos, rtok, ctok) in worst.iter().take(10) {
            eprintln!("    pos={pos:5} KL={kl:.6} ref_top1={rtok} cand_top1={ctok}{}", if rtok != ctok { " [MISMATCH]" } else { "" });
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parity_gate_rejects_nan_and_zero_positions() {
        let oracle = KvDiffFile {
            top_k: 2,
            records: vec![KvDiffRecord {
                pos: 0,
                top1_tok: 0,
                next_tok_logp: -0.1,
                topk: vec![(0, -0.1), (1, -2.3)],
            }],
        };
        // 1. Missing all positions -> must NOT pass!
        let empty = HashMap::new();
        let m0 = evaluate_parity_against_oracle(&oracle, &[0, 1], &empty);
        assert_eq!(m0.positions_compared, 0);
        assert!(!m0.mean_kl.is_finite());
        assert!(!m0.is_valid_and_within(1, 0.012, 95.0));

        // 2. NaN candidate logits -> must NOT silently clamp to KL=0.0!
        let mut nan_map = HashMap::new();
        nan_map.insert(0u32, vec![f32::NAN, -2.3]);
        let m_nan = evaluate_parity_against_oracle(&oracle, &[0, 1], &nan_map);
        assert_eq!(m_nan.non_finite_count, 1);
        assert!(!m_nan.mean_kl.is_finite());
        assert!(!m_nan.is_valid_and_within(1, 0.012, 0.0));
    }
    #[test]
    fn load_captured_oracle_bf16_t64() {
        let p = std::env::var_os("GENESIS_ORACLE_DIR")
            .map(|d| std::path::PathBuf::from(d).join("bf16_t64.kvd"))
            .unwrap_or_else(|| std::path::PathBuf::from("benchmarks/oracle/bf16_t64.kvd"));
        if !p.exists() {
            return;
        }
        let kvd = KvDiffFile::load(&p).unwrap();
        assert_eq!(kvd.top_k, 256);
        assert_eq!(kvd.records.len(), 64);
        assert_eq!(kvd.records[0].pos, 0);
        assert_eq!(kvd.records[0].top1_tok, kvd.records[0].topk[0].0);
    }
}
