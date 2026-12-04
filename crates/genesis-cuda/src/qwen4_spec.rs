//! Clean-Sheet Qwen4 Speculative Accelerators:
//!   1. `Qwen4CopySpecRunner` (`R8` Ultra-Wide Copy-Spec, `W=16` early-exit chunked verify up to
//!      `W_total=64+` for BOTH `T=0` greedy and `T>0` lossless `0.0000`-TVD `BlockVerify`, with
//!      optional fallback `Qwen4DFlash2Drafter` when unarmed!).
//!   2. `Qwen4MtpDrafter` (Optional standalone `--drafter mtp` fallback — loads the 31 `mtp.*`
//!      tensors ONLY when explicitly selected, `0 B` VRAM under `--drafter dflash2`!).

use crate::context::{CudaContext, DeviceBuffer};
use crate::ops_dflash2::SampleControlBlock;
use crate::ops_qwen4::{
    fold_hc_down_inj_bf16, interleave_hc_up_bf16, pack_pair_interleaved_8row, GpuLinearWeight,
    QsaKvMode,
};
use crate::qwen4_dflash2::{Qwen4DFlash2Drafter, Qwen4SpecGenReport};
use crate::qwen4_engine::Qwen4Engine;
use anyhow::{ensure, Context, Result};
use genesis_core::copy_spec::{CopySpecConfig, CopySpecPredictor, TokenByteMap};
use genesis_core::quant::{
    f32_to_e2m1_rn, f32_to_e4m3_rn, quantize_bf16_bytes_to_mxfp8_parallel,
};
use genesis_core::safetensors::SafetensorsStore;
use genesis_core::spec_decode::LeviathanRowDesc;
use std::time::Instant;

const HIDDEN_SIZE: usize = 2048;
const HC_DIM: usize = 8192;
const INTER_SIZE: usize = 512;
const NUM_EXPERTS: usize = 256;
const VOCAB_SIZE: usize = 248_320;
const RMS_EPS: f32 = 1e-6;
const EOS_ID: u32 = 248_044;
const IM_END_ID: u32 = 248_046;

// ============================================================================
// 1. R8 Ultra-Wide Copy-Spec Runner (T=0 & T>0 Lossless 0.0000 TVD!)
// ============================================================================

/// Configuration for `Qwen4CopySpecRunner`.
#[derive(Debug, Clone)]
pub struct Qwen4CopySpecConfig {
    pub copy_cfg: CopySpecConfig,
    /// Chunk width per graphed target verify call (`<= 16`, default `16`).
    pub verify_chunk_w: usize,
    /// Maximum total lookahead tokens per armed proposal (`<= 64` or `128`, verified in chunks of `verify_chunk_w`).
    pub max_proposal_w: usize,
}

impl Default for Qwen4CopySpecConfig {
    fn default() -> Self {
        let mut copy_cfg = CopySpecConfig::default();
        copy_cfg.max_width = 64;
        copy_cfg.initial_width = 32;
        Self {
            copy_cfg,
            verify_chunk_w: 16,
            max_proposal_w: 64,
        }
    }
}

/// Telemetry extending `Qwen4SpecGenReport` with `R8` Copy-Spec diagnostics.
#[derive(Debug, Clone)]
pub struct Qwen4CopySpecReport {
    pub gen: Qwen4SpecGenReport,
    pub copy_spec_rounds: usize,
    pub copy_spec_accepted: usize,
    pub fallback_rounds: usize,
    pub cet_entries: usize,
}

/// Runs `R8` Ultra-Wide Copy-Spec over `Qwen4Engine` (with optional `Qwen4DFlash2Drafter` fallback
/// whenever Copy-Spec is not yet armed!).
///
/// Works for BOTH:
/// - `scfg == None` or `temperature == 0.0`: 100% bit-exact greedy parity (`W=1 == R8`)!
/// - `scfg == Some(c)` with `temperature > 0.0`: exact `0.0000`-TVD lossless `BlockVerify` using
///   `LeviathanRowDesc::from_point_mass` across `W=16` early-exit chunks!
pub fn generate_copy_spec(
    engine: &mut Qwen4Engine,
    mut dflash2: Option<&mut Qwen4DFlash2Drafter>,
    prompt: &[u32],
    max_new_tokens: usize,
    scfg: Option<SampleControlBlock>,
    byte_map: Option<TokenByteMap>,
    cfg: Qwen4CopySpecConfig,
    stop_eos: bool,
) -> Result<Qwen4CopySpecReport> {
    ensure!(!prompt.is_empty(), "prompt cannot be empty");
    ensure!(max_new_tokens >= 1, "max_new_tokens must be >= 1");

    let chunk_w = cfg.verify_chunk_w.clamp(2, 16);
    let max_prop_w = cfg.max_proposal_w.clamp(chunk_w, 256);
    let sampled = scfg.map_or(false, |c| c.temperature > 1e-6);

    // 1. Prefill prompt (& prime DFlash2 if supplied!)
    let first_tok = if let Some(ref mut df) = dflash2 {
        df.prefill_and_prime(engine, prompt, 2048)?
    } else {
        engine.reset_sequence()?;
        let (tok, _rep) = engine.prefill_tokens_chunked(prompt, 2048, false)?;
        tok
    };

    let mut predictor = CopySpecPredictor::new(prompt, cfg.copy_cfg.clone(), byte_map);
    predictor.observe_committed_tokens(&[first_tok]);

    let mut out_tokens = Vec::with_capacity(max_new_tokens);
    out_tokens.push(first_tok);
    let mut cur_tok = first_tok;

    let t_wall = Instant::now();
    let mut verify_ms = 0.0f64;
    let mut draft_ms = 0.0f64;
    let mut commit_ms = 0.0f64;
    let mut total_rounds = 0usize;
    let mut copy_spec_rounds = 0usize;
    let mut copy_spec_accepted = 0usize;
    let mut fallback_rounds = 0usize;
    let mut total_accepted_in_rounds = 0usize;

    while out_tokens.len() < max_new_tokens {
        if stop_eos && (cur_tok == EOS_ID || cur_tok == IM_END_ID) {
            break;
        }
        let remaining = max_new_tokens - out_tokens.len();
        let max_rem_seq = engine.config().max_seq_len.saturating_sub(engine.cur_pos());
        if max_rem_seq < 2 {
            break;
        }

        // Check if R8 Copy-Spec is armed and has a proposal!
        let td0 = Instant::now();
        let prop_opt = predictor.propose_wide(cur_tok, remaining.min(max_prop_w).min(max_rem_seq - 1));
        draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

        if let Some(prop) = prop_opt {
            if prop.tokens.len() > 1 {
                copy_spec_rounds += 1;
                let proposed = &prop.tokens[1..];
                let mut offset = 0usize;
                let mut total_acc_drafts = 0usize;
                let mut final_next_tok = cur_tok;
                let mut step_anchor = cur_tok;
                let mut rejected_or_done = false;

                // Early-exit W=16 chunked verify (up to proposed.len() = 32..64+ tokens!)
                while offset < proposed.len() && !rejected_or_done {
                    let rem_prop = proposed.len() - offset;
                    let rem_seq = engine.config().max_seq_len.saturating_sub(engine.cur_pos());
                    if rem_seq < 2 {
                        break;
                    }
                    let drafts_this = rem_prop.min(chunk_w - 1).min(rem_seq - 1);
                    if drafts_this == 0 {
                        break;
                    }
                    let w_this = drafts_this + 1;
                    let mut block = Vec::with_capacity(w_this);
                    block.push(step_anchor);
                    block.extend_from_slice(&proposed[offset..offset + drafts_this]);

                    let ctx_pos = engine.cur_pos();
                    let tv0 = Instant::now();
                    let (n_acc, next_tok) = if sampled {
                        let mut descs = vec![LeviathanRowDesc::leaf(); w_this];
                        for j in 0..drafts_this {
                            descs[j] = LeviathanRowDesc::from_point_mass(block[j + 1]);
                        }
                        engine.verify_tokens_block_verify(&block, &descs, scfg.unwrap())?
                    } else {
                        let target_argmax = engine.verify_tokens_greedy(&block)?;
                        let mut acc = 1usize;
                        let mut nxt = target_argmax[0];
                        for j in 0..drafts_this {
                            if target_argmax[j] == block[j + 1] {
                                acc += 1;
                                nxt = target_argmax[j + 1];
                            } else {
                                nxt = target_argmax[j];
                                break;
                            }
                        }
                        (acc, nxt)
                    };
                    verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

                    let tc0 = Instant::now();
                    if let Some(ref mut df) = dflash2 {
                        let taps_ptr = engine.dflash_taps_ptr();
                        df.append_context_taps(engine.stream(), taps_ptr, ctx_pos, n_acc)?;
                    }
                    engine.commit_verify_accepted(n_acc)?;
                    commit_ms += tc0.elapsed().as_secs_f64() * 1000.0;

                    total_rounds += 1;
                    total_accepted_in_rounds += n_acc;
                    let acc_drafts_this = n_acc - 1;
                    total_acc_drafts += acc_drafts_this;
                    final_next_tok = next_tok;

                    // Emit accepted draft tokens (`block[1..n_acc]`)
                    let mut stopped = false;
                    for &dt in &block[1..n_acc] {
                        if out_tokens.len() < max_new_tokens {
                            out_tokens.push(dt);
                            if stop_eos && (dt == EOS_ID || dt == IM_END_ID) {
                                stopped = true;
                                break;
                            }
                        }
                    }

                    if stopped || out_tokens.len() >= max_new_tokens {
                        break;
                    }

                    if n_acc < w_this {
                        // Early exit on first rejection! Emit corrected `next_tok`!
                        out_tokens.push(next_tok);
                        rejected_or_done = true;
                    } else {
                        // All `drafts_this` accepted! Check if bonus `next_tok` matches `proposed[offset + drafts_this]`!
                        offset += drafts_this;
                        if offset < proposed.len() && next_tok == proposed[offset] {
                            // Bonus token ALREADY matches next proposed token! Keep chaining!
                            out_tokens.push(next_tok);
                            total_acc_drafts += 1;
                            offset += 1;
                            step_anchor = next_tok;
                            if stop_eos && (next_tok == EOS_ID || next_tok == IM_END_ID) {
                                rejected_or_done = true;
                            }
                        } else {
                            // Either reached end of proposal or bonus diverged from next proposed token!
                            out_tokens.push(next_tok);
                            rejected_or_done = true;
                        }
                    }
                }

                copy_spec_accepted += total_acc_drafts + 1;
                predictor.report_wide_result(
                    &prop,
                    (total_acc_drafts + 1).min(prop.tokens.len()),
                    final_next_tok,
                );
                cur_tok = *out_tokens.last().unwrap();
                continue;
            }
        }

        // Unarmed fallback: use DFlash 2 if provided, else plain W=1!
        fallback_rounds += 1;
        if let Some(ref mut df) = dflash2 {
            let ctx_pos = engine.cur_pos();
            let draft_temp = if sampled {
                (scfg.unwrap().temperature * 0.60).max(0.05)
            } else {
                0.0
            };
            let draft_seed = scfg.map_or(0u64, |c| c.seed ^ 0xD1F4_5420_0000_0001u64);

            let td1 = Instant::now();
            let (draft_toks, mut descs, _) = df.draft_block(
                engine, cur_tok, ctx_pos, ctx_pos, draft_temp, draft_seed, total_rounds,
            )?;
            draft_ms += td1.elapsed().as_secs_f64() * 1000.0;

            let w = 8usize.min(max_rem_seq);
            descs[w - 1] = LeviathanRowDesc::leaf();

            let tv1 = Instant::now();
            let (n_acc, next_tok) = if sampled {
                engine.verify_tokens_block_verify(&draft_toks[..w], &descs[..w], scfg.unwrap())?
            } else {
                let target_argmax = engine.verify_tokens_greedy(&draft_toks[..w])?;
                let mut acc = 1usize;
                let mut nxt = target_argmax[0];
                for j in 0..(w - 1) {
                    if target_argmax[j] == draft_toks[j + 1] {
                        acc += 1;
                        nxt = target_argmax[j + 1];
                    } else {
                        nxt = target_argmax[j];
                        break;
                    }
                }
                (acc, nxt)
            };
            verify_ms += tv1.elapsed().as_secs_f64() * 1000.0;

            let tc1 = Instant::now();
            let taps_ptr = engine.dflash_taps_ptr();
            df.append_context_taps(engine.stream(), taps_ptr, ctx_pos, n_acc)?;
            engine.commit_verify_accepted(n_acc)?;
            commit_ms += tc1.elapsed().as_secs_f64() * 1000.0;

            total_rounds += 1;
            total_accepted_in_rounds += n_acc;

            let mut newly_committed = Vec::with_capacity(n_acc);
            let mut stopped = false;
            for &dt in &draft_toks[1..n_acc] {
                if out_tokens.len() < max_new_tokens {
                    out_tokens.push(dt);
                    newly_committed.push(dt);
                    if stop_eos && (dt == EOS_ID || dt == IM_END_ID) {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped && out_tokens.len() < max_new_tokens {
                out_tokens.push(next_tok);
                newly_committed.push(next_tok);
            }
            predictor.observe_committed_tokens(&newly_committed);
            cur_tok = next_tok;
            if stopped {
                break;
            }
        } else {
            // Plain W=1 fallback when no DFlash 2 drafter is attached
            let tv1 = Instant::now();
            let next_tok = if sampled {
                // Single-token exact verify via W=2 dummy or logits? For W=1 sampled fallback,
                // run verify_tokens_logits(&[cur_tok]) + exact CPU Gumbel-TopP (matching GPU)!
                let logits = engine.verify_tokens_logits(&[cur_tok], scfg.unwrap().temperature)?;
                engine.commit_verify_accepted(1)?;
                sample_topp_cpu_exact(&logits, scfg.unwrap(), engine.cur_pos() - 1)
            } else {
                engine.decode_step_greedy(cur_tok)?
            };
            verify_ms += tv1.elapsed().as_secs_f64() * 1000.0;
            total_rounds += 1;
            total_accepted_in_rounds += 1;
            out_tokens.push(next_tok);
            predictor.observe_committed_tokens(&[next_tok]);
            cur_tok = next_tok;
        }
    }

    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let gen_in_rounds = out_tokens.len().saturating_sub(1);
    let mean_al = if total_rounds > 0 {
        total_accepted_in_rounds as f64 / total_rounds as f64
    } else {
        1.0
    };
    let tok_per_s = if wall_ms > 0.0 {
        gen_in_rounds as f64 / (wall_ms / 1000.0)
    } else {
        0.0
    };
    Ok(Qwen4CopySpecReport {
        gen: Qwen4SpecGenReport {
            tokens: out_tokens,
            rounds: total_rounds,
            mean_al,
            wall_ms,
            verify_ms,
            draft_ms,
            commit_ms,
            tok_per_s,
        },
        copy_spec_rounds,
        copy_spec_accepted,
        fallback_rounds,
        cet_entries: predictor.active_cet_count(),
    })
}

/// Bit-exact CPU fallback Gumbel-TopP sampler matching `dflash2.cu` for single-token `W=1` fallback.
fn sample_topp_cpu_exact(logits: &[f32], scfg: SampleControlBlock, pos: usize) -> u32 {
    let inv_t = 1.0f64 / (scfg.temperature as f64);
    let mut max_l = f32::NEG_INFINITY;
    let mut argmax = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_l {
            max_l = v;
            argmax = i as u32;
        }
    }
    if scfg.temperature <= 1e-6 || !max_l.is_finite() {
        return argmax;
    }
    let mut probs: Vec<(u32, f64)> = Vec::with_capacity(logits.len());
    let mut z = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let e = ((v as f64 - max_l as f64) * inv_t).exp();
        z += e;
        if e > 1e-12 {
            probs.push((i as u32, e));
        }
    }
    if scfg.top_p < 1.0 {
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let cutoff = (scfg.top_p as f64) * z;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, e) in &probs {
            cum += e;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        probs.truncate(keep);
        z = cum;
    }
    // Deterministic SplitMix64 uniform draw
    let mut s = scfg.seed ^ ((pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    s ^= s >> 31;
    let u = ((s >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut cdf = 0.0f64;
    for &(id, e) in &probs {
        cdf += e / z;
        if u <= cdf {
            return id;
        }
    }
    probs.last().map_or(argmax, |&(id, _)| id)
}

// ============================================================================
// 2. Optional Standalone Qwen4 MTP Layer 0 Drafter (--drafter mtp ONLY!)
// ============================================================================

struct MtpHcWeights {
    w_norm: DeviceBuffer<u8>,
    w_down_inj: GpuLinearWeight,
    w_up_inter: GpuLinearWeight,
    has_inject: bool,
    w_down_folded: bool,
}

/// Optional standalone Qwen4 native MTP Layer 0 drafter.
/// NEVER loaded unless `--drafter mtp` is explicitly requested (`0 B` VRAM under `--drafter dflash2`!).
pub struct Qwen4MtpDrafter {
    // Pre-FC norms & projections
    w_pne: DeviceBuffer<u8>,  // [2048] BF16 Gemma (1+w)
    w_pnh: DeviceBuffer<u8>,  // [8192] BF16 Gemma (1+w) UNGROUPED!
    fc_emb: GpuLinearWeight,  // [2048, 2048]
    fc_hid: GpuLinearWeight,  // [2048, 2048]

    // mtp.layers.0 (standard Qwen4 QSA + MoE + 2 HC sites) + final mixer
    attn_hc: MtpHcWeights,
    qkv_idx_proj: GpuLinearWeight, // [9856, 2048]
    q_norm: DeviceBuffer<u8>,      // [256] BF16
    k_norm: DeviceBuffer<u8>,      // [256] BF16
    idx_q_ln: DeviceBuffer<u8>,    // [128] BF16
    idx_k_ln: DeviceBuffer<u8>,    // [128] BF16
    o_proj: GpuLinearWeight,       // [2048, 4096]
    mlp_hc: MtpHcWeights,
    router_w: DeviceBuffer<u8>,    // [257, 2048] BF16
    w13_q_pair: DeviceBuffer<u8>,  // [256, 64, 16, 1024] E2M1 pair-interleaved
    w13_s_pair: DeviceBuffer<u8>,  // [256, 64, 16, 128]  E4M3
    s2_gate: DeviceBuffer<f32>,    // [256] (1.0)
    s2_up: DeviceBuffer<f32>,      // [256] (1.0)
    w2_q: DeviceBuffer<u8>,        // [256, 2048, 256] E2M1
    w2_s: DeviceBuffer<u8>,        // [256, 2048, 32]  E4M3
    s2_down: DeviceBuffer<f32>,    // [256] (1.0)
    shared_w13_pair: GpuLinearWeight,
    shared_w2: GpuLinearWeight,
    final_mixer: MtpHcWeights,

    // MTP QSA KV cache (bounded to max_mtp_seq, e.g. 4096 or 16384!)
    max_seq: usize,
    kv_mode: QsaKvMode,
    k_data: DeviceBuffer<u8>,
    k_scale: Option<DeviceBuffer<u8>>,
    v_data: DeviceBuffer<u8>,
    v_scale: Option<DeviceBuffer<u8>>,
    tail_raw_k: DeviceBuffer<u8>,
    k_bar_q: DeviceBuffer<u8>,
    k_bar_s: DeviceBuffer<u8>,
    cur_pos: usize,

    // Compact scratch (`T <= 64`)
    d_next_emb: DeviceBuffer<u8>,   // [64, 2048]
    d_emb_norm: DeviceBuffer<u8>,   // [64, 2048]
    d_h_norm: DeviceBuffer<u8>,     // [64, 8192]
    d_e_proj: DeviceBuffer<u8>,     // [64, 2048]
    d_h_proj: DeviceBuffer<u8>,     // [64, 8192]
    d_r_mtp: DeviceBuffer<u8>,      // [64, 8192]
    d_inv_rms: DeviceBuffer<f32>,   // [64, 4]
    d_hc_a: DeviceBuffer<u8>,       // [64, 256]
    d_hc_inj: DeviceBuffer<f32>,    // [64, 4]
    d_mixed: DeviceBuffer<u8>,      // [64, 2048]
    d_qkv_idx: DeviceBuffer<u8>,    // [64, 9856]
    d_q_proj: DeviceBuffer<u8>,     // [64, 8192]
    d_k_proj: DeviceBuffer<u8>,     // [64, 512]
    d_v_proj: DeviceBuffer<u8>,     // [64, 512]
    d_idx_qk: DeviceBuffer<u8>,     // [64, 640]
    d_q_rope: DeviceBuffer<u8>,     // [64, 4096]
    d_iq_rope: DeviceBuffer<u8>,    // [64, 512]
    d_scores: DeviceBuffer<f32>,    // [64, max_blocks]
    d_sel_blocks: DeviceBuffer<i32>,// [64, 512]
    d_num_sel: DeviceBuffer<i32>,   // [64]
    d_part_o: DeviceBuffer<f32>,    // [64 * 16 * 4 * 256]
    d_part_m: DeviceBuffer<f32>,    // [64 * 16 * 4]
    d_part_l: DeviceBuffer<f32>,    // [64 * 16 * 4]
    d_attn_gated: DeviceBuffer<u8>, // [64, 4096]
    d_attn_out: DeviceBuffer<u8>,   // [64, 2048]
    d_router_logits: DeviceBuffer<f32>, // [64, 257]
    d_topk_ids: DeviceBuffer<i32>,  // [64, 8]
    d_topk_w: DeviceBuffer<f32>,    // [64, 8]
    d_shared_gate: DeviceBuffer<f32>, // [64]
    d_moe_h_mid: DeviceBuffer<u8>,  // [64, 9, 512]
    d_moe_y9: DeviceBuffer<u8>,     // [64, 9, 2048]
    d_lm_tile_max: DeviceBuffer<f32>, // [16 * 1940]
    d_lm_tile_arg: DeviceBuffer<u32>, // [16 * 1940]
    d_argmax: DeviceBuffer<i32>,    // [64]
    vram_bytes: usize,
}

fn concat_slices(slices: &[&[u8]]) -> Vec<u8> {
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    out
}

fn upload_linear_mxfp8(ctx: &CudaContext, raw_bf16: &[u8], rows: usize, cols: usize) -> Result<GpuLinearWeight> {
    let mx = quantize_bf16_bytes_to_mxfp8_parallel(raw_bf16, rows, cols);
    let q = ctx.alloc_from_slice(&mx.q_e4m3)?;
    let s = ctx.alloc_from_slice(&mx.s_ue8m0)?;
    Ok(GpuLinearWeight::Mxfp8 {
        q,
        s,
        tmap: None,
        rows: rows as i32,
        cols: cols as i32,
    })
}

fn load_mtp_hc(ctx: &CudaContext, store: &SafetensorsStore, prefix: &str, has_inject: bool) -> Result<MtpHcWeights> {
    let w_norm_raw = store.tensor_bytes(&format!("{prefix}.hc_norm.weight"))?;
    let w_down_raw = store.tensor_bytes(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let w_up_raw = store.tensor_bytes(&format!("{prefix}.input_mix_weight_up.weight"))?;
    let w_inj_raw = if has_inject {
        Some(store.tensor_bytes(&format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };
    let di_rows = if has_inject { 260 } else { 256 };
    let folded_di = fold_hc_down_inj_bf16(w_norm_raw, w_down_raw, w_inj_raw);
    let inter_up = interleave_hc_up_bf16(w_up_raw);
    Ok(MtpHcWeights {
        w_norm: ctx.alloc_from_slice(w_norm_raw)?,
        w_down_inj: upload_linear_mxfp8(ctx, &folded_di, di_rows, HC_DIM)?,
        w_up_inter: upload_linear_mxfp8(ctx, &inter_up, HC_DIM, 256)?,
        has_inject,
        w_down_folded: true,
    })
}

/// Quantize a BF16 tensor `[E, rows, cols]` (`cols % 16 == 0`) to per-16 NVFP4 (`E2M1` + `E4M3` scale, `s2 = 1.0`).
fn quantize_bf16_experts_to_nvfp4(raw_bf16: &[u8], num_experts: usize, rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let row_bytes_in = cols * 2;
    let row_q_bytes = cols / 2;
    let row_s_bytes = cols / 16;
    let total_rows = num_experts * rows;
    let mut out_q = vec![0u8; total_rows * row_q_bytes];
    let mut out_s = vec![0u8; total_rows * row_s_bytes];

    out_q
        .chunks_mut(row_q_bytes)
        .zip(out_s.chunks_mut(row_s_bytes))
        .enumerate()
        .for_each(|(r, (q_row, s_row))| {
            let src = &raw_bf16[r * row_bytes_in..(r + 1) * row_bytes_in];
            for g in 0..row_s_bytes {
                let mut vals = [0.0f32; 16];
                let mut amax = 0.0f32;
                for i in 0..16 {
                    let off = (g * 16 + i) * 2;
                    let b = u16::from_le_bytes([src[off], src[off + 1]]);
                    let v = f32::from_bits((b as u32) << 16);
                    vals[i] = v;
                    amax = amax.max(v.abs());
                }
                let raw_sc = (amax / 6.0f32).clamp(1e-7, 448.0);
                let sc_byte = f32_to_e4m3_rn(raw_sc);
                let sc_f32 = genesis_core::quant::e4m3_to_f32(sc_byte).max(1e-7);
                let inv_sc = 1.0f32 / sc_f32;
                s_row[g] = sc_byte;
                for p in 0..8 {
                    let n0 = f32_to_e2m1_rn(vals[p * 2] * inv_sc) & 0x0F;
                    let n1 = f32_to_e2m1_rn(vals[p * 2 + 1] * inv_sc) & 0x0F;
                    q_row[g * 8 + p] = n0 | (n1 << 4);
                }
            }
        });
    (out_q, out_s)
}

impl Qwen4MtpDrafter {
    /// Load the 31 `mtp.*` tensors from `engine.config().model_dir` into `engine`'s CUDA context!
    pub fn load(engine: &Qwen4Engine, max_seq: usize) -> Result<Self> {
        let t0 = Instant::now();
        let ctx = engine.ctx();
        ctx.make_current()?;
        let max_seq = max_seq.max(64).div_ceil(4) * 4;
        let max_blocks = max_seq / 4;
        let kv_mode = engine.config().kv_mode;

        let store = SafetensorsStore::open_from_dir(&engine.config().model_dir).with_context(|| {
            format!(
                "open checkpoint for MTP at {}",
                engine.config().model_dir.display()
            )
        })?;

        let w_pne = ctx.alloc_from_slice(store.tensor_bytes("mtp.pre_fc_norm_embedding.weight")?)?;
        let w_pnh = ctx.alloc_from_slice(store.tensor_bytes("mtp.pre_fc_norm_hidden.weight")?)?;
        let fc_emb = upload_linear_mxfp8(ctx, store.tensor_bytes("mtp.fc_embedding.weight")?, HIDDEN_SIZE, HIDDEN_SIZE)?;
        let fc_hid = upload_linear_mxfp8(ctx, store.tensor_bytes("mtp.fc_hidden.weight")?, HIDDEN_SIZE, HIDDEN_SIZE)?;

        let mp = "mtp.layers.0";
        let attn_hc = load_mtp_hc(ctx, &store, &format!("{mp}.attn_hyper_connection"), true)?;
        let mlp_hc = load_mtp_hc(ctx, &store, &format!("{mp}.mlp_hyper_connection"), true)?;
        let final_mixer = load_mtp_hc(ctx, &store, "mtp.hyper_connection_mixer", false)?;

        let qkv_idx_raw = concat_slices(&[
            store.tensor_bytes(&format!("{mp}.self_attn.q_proj.weight"))?,
            store.tensor_bytes(&format!("{mp}.self_attn.k_proj.weight"))?,
            store.tensor_bytes(&format!("{mp}.self_attn.v_proj.weight"))?,
            store.tensor_bytes(&format!("{mp}.self_attn.indexer.index_qk_proj.weight"))?,
        ]);
        let qkv_idx_proj = upload_linear_mxfp8(ctx, &qkv_idx_raw, 9856, HIDDEN_SIZE)?;
        let q_norm = ctx.alloc_from_slice(store.tensor_bytes(&format!("{mp}.self_attn.q_norm.weight"))?)?;
        let k_norm = ctx.alloc_from_slice(store.tensor_bytes(&format!("{mp}.self_attn.k_norm.weight"))?)?;
        let idx_q_ln = ctx.alloc_from_slice(store.tensor_bytes(&format!("{mp}.self_attn.indexer.q_layernorm.weight"))?)?;
        let idx_k_ln = ctx.alloc_from_slice(store.tensor_bytes(&format!("{mp}.self_attn.indexer.k_layernorm.weight"))?)?;
        let o_proj = upload_linear_mxfp8(ctx, store.tensor_bytes(&format!("{mp}.self_attn.o_proj.weight"))?, HIDDEN_SIZE, 4096)?;

        let router_raw = concat_slices(&[
            store.tensor_bytes(&format!("{mp}.mlp.gate.weight"))?,
            store.tensor_bytes(&format!("{mp}.mlp.shared_expert_gate.weight"))?,
        ]);
        let router_w = ctx.alloc_from_slice(&router_raw)?;

        // Pack MTP BF16 experts -> per-16 NVFP4 pair-interleaved (~0.42 GiB total!)
        let gu_bf16 = store.tensor_bytes(&format!("{mp}.mlp.experts.gate_up_proj"))?;
        let dn_bf16 = store.tensor_bytes(&format!("{mp}.mlp.experts.down_proj"))?;
        let (gu_q_raw, gu_s_raw) = quantize_bf16_experts_to_nvfp4(gu_bf16, NUM_EXPERTS, 2 * INTER_SIZE, HIDDEN_SIZE);
        let (dn_q_raw, dn_s_raw) = quantize_bf16_experts_to_nvfp4(dn_bf16, NUM_EXPERTS, HIDDEN_SIZE, INTER_SIZE);

        let exp_q_bytes = INTER_SIZE * (HIDDEN_SIZE / 2);
        let exp_s_bytes = INTER_SIZE * (HIDDEN_SIZE / 16);
        let mut w13_q_pair_host = vec![0u8; NUM_EXPERTS * 2 * exp_q_bytes];
        let mut w13_s_pair_host = vec![0u8; NUM_EXPERTS * 2 * exp_s_bytes];
        for e in 0..NUM_EXPERTS {
            let base_q = e * 2 * exp_q_bytes;
            let base_s = e * 2 * exp_s_bytes;
            let gq = &gu_q_raw[base_q..base_q + exp_q_bytes];
            let uq = &gu_q_raw[base_q + exp_q_bytes..base_q + 2 * exp_q_bytes];
            let gs = &gu_s_raw[base_s..base_s + exp_s_bytes];
            let us = &gu_s_raw[base_s + exp_s_bytes..base_s + 2 * exp_s_bytes];
            let pq = pack_pair_interleaved_8row(gq, uq, INTER_SIZE, HIDDEN_SIZE / 2);
            let ps = pack_pair_interleaved_8row(gs, us, INTER_SIZE, HIDDEN_SIZE / 16);
            w13_q_pair_host[base_q..base_q + 2 * exp_q_bytes].copy_from_slice(&pq);
            w13_s_pair_host[base_s..base_s + 2 * exp_s_bytes].copy_from_slice(&ps);
        }
        let w13_q_pair = ctx.alloc_from_slice(&w13_q_pair_host)?;
        let w13_s_pair = ctx.alloc_from_slice(&w13_s_pair_host)?;
        let w2_q = ctx.alloc_from_slice(&dn_q_raw)?;
        let w2_s = ctx.alloc_from_slice(&dn_s_raw)?;
        let ones = vec![1.0f32; NUM_EXPERTS];
        let s2_gate = ctx.alloc_from_slice(&ones)?;
        let s2_up = ctx.alloc_from_slice(&ones)?;
        let s2_down = ctx.alloc_from_slice(&ones)?;

        let sh_gate = store.tensor_bytes(&format!("{mp}.mlp.shared_expert.gate_proj.weight"))?;
        let sh_up = store.tensor_bytes(&format!("{mp}.mlp.shared_expert.up_proj.weight"))?;
        let sh_down = store.tensor_bytes(&format!("{mp}.mlp.shared_expert.down_proj.weight"))?;
        let sh_w13_pair_bf16 = pack_pair_interleaved_8row(sh_gate, sh_up, INTER_SIZE, HIDDEN_SIZE * 2);
        let shared_w13_pair = upload_linear_mxfp8(ctx, &sh_w13_pair_bf16, 2 * INTER_SIZE, HIDDEN_SIZE)?;
        let shared_w2 = upload_linear_mxfp8(ctx, sh_down, HIDDEN_SIZE, INTER_SIZE)?;

        let kv_data_b = 2 * max_seq * kv_mode.data_bytes_per_head_tok();
        let kv_scale_b = 2 * max_seq * kv_mode.scale_bytes_per_head_tok();
        let k_data = ctx.alloc_zeroed::<u8>(kv_data_b)?;
        let v_data = ctx.alloc_zeroed::<u8>(kv_data_b)?;
        let k_scale = if kv_scale_b > 0 { Some(ctx.alloc_zeroed::<u8>(kv_scale_b)?) } else { None };
        let v_scale = if kv_scale_b > 0 { Some(ctx.alloc_zeroed::<u8>(kv_scale_b)?) } else { None };
        let tail_raw_k = ctx.alloc_zeroed::<u8>(3 * 128 * 2)?;
        let k_bar_q = ctx.alloc_zeroed::<u8>(max_blocks * 128)?;
        let k_bar_s = ctx.alloc_zeroed::<u8>(max_blocks * 4)?;

        let vram_bytes = w13_q_pair.byte_len()
            + w13_s_pair.byte_len()
            + w2_q.byte_len()
            + w2_s.byte_len()
            + qkv_idx_proj.byte_len()
            + o_proj.byte_len()
            + shared_w13_pair.byte_len()
            + shared_w2.byte_len()
            + fc_emb.byte_len()
            + fc_hid.byte_len()
            + k_data.byte_len()
            + v_data.byte_len();

        tracing::info!(
            "Qwen4MtpDrafter loaded in {:.2}s: vram={:.3} GiB (max_seq={})",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_seq
        );

        Ok(Self {
            w_pne,
            w_pnh,
            fc_emb,
            fc_hid,
            attn_hc,
            qkv_idx_proj,
            q_norm,
            k_norm,
            idx_q_ln,
            idx_k_ln,
            o_proj,
            mlp_hc,
            router_w,
            w13_q_pair,
            w13_s_pair,
            s2_gate,
            s2_up,
            w2_q,
            w2_s,
            s2_down,
            shared_w13_pair,
            shared_w2,
            final_mixer,
            max_seq,
            kv_mode,
            k_data,
            k_scale,
            v_data,
            v_scale,
            tail_raw_k,
            k_bar_q,
            k_bar_s,
            cur_pos: 0,
            d_next_emb: ctx.alloc_zeroed::<u8>(64 * HIDDEN_SIZE * 2)?,
            d_emb_norm: ctx.alloc_zeroed::<u8>(64 * HIDDEN_SIZE * 2)?,
            d_h_norm: ctx.alloc_zeroed::<u8>(64 * HC_DIM * 2)?,
            d_e_proj: ctx.alloc_zeroed::<u8>(64 * HIDDEN_SIZE * 2)?,
            d_h_proj: ctx.alloc_zeroed::<u8>(64 * HC_DIM * 2)?,
            d_r_mtp: ctx.alloc_zeroed::<u8>(64 * HC_DIM * 2)?,
            d_inv_rms: ctx.alloc_zeroed::<f32>(64 * 4)?,
            d_hc_a: ctx.alloc_zeroed::<u8>(64 * 256 * 2)?,
            d_hc_inj: ctx.alloc_zeroed::<f32>(64 * 4)?,
            d_mixed: ctx.alloc_zeroed::<u8>(64 * HIDDEN_SIZE * 2)?,
            d_qkv_idx: ctx.alloc_zeroed::<u8>(64 * 9856 * 2)?,
            d_q_proj: ctx.alloc_zeroed::<u8>(64 * HC_DIM * 2)?,
            d_k_proj: ctx.alloc_zeroed::<u8>(64 * 512 * 2)?,
            d_v_proj: ctx.alloc_zeroed::<u8>(64 * 512 * 2)?,
            d_idx_qk: ctx.alloc_zeroed::<u8>(64 * 640 * 2)?,
            d_q_rope: ctx.alloc_zeroed::<u8>(64 * 4096 * 2)?,
            d_iq_rope: ctx.alloc_zeroed::<u8>(64 * 512 * 2)?,
            d_scores: ctx.alloc_zeroed::<f32>(64 * max_blocks.max(1))?,
            d_sel_blocks: ctx.alloc_zeroed::<i32>(64 * 512)?,
            d_num_sel: ctx.alloc_zeroed::<i32>(64)?,
            d_part_o: ctx.alloc_zeroed::<f32>(64 * 16 * 4 * 256)?,
            d_part_m: ctx.alloc_zeroed::<f32>(64 * 16 * 4)?,
            d_part_l: ctx.alloc_zeroed::<f32>(64 * 16 * 4)?,
            d_attn_gated: ctx.alloc_zeroed::<u8>(64 * 4096 * 2)?,
            d_attn_out: ctx.alloc_zeroed::<u8>(64 * HIDDEN_SIZE * 2)?,
            d_router_logits: ctx.alloc_zeroed::<f32>(64 * 257)?,
            d_topk_ids: ctx.alloc_zeroed::<i32>(64 * 8)?,
            d_topk_w: ctx.alloc_zeroed::<f32>(64 * 8)?,
            d_shared_gate: ctx.alloc_zeroed::<f32>(64)?,
            d_moe_h_mid: ctx.alloc_zeroed::<u8>(64 * 9 * INTER_SIZE * 2)?,
            d_moe_y9: ctx.alloc_zeroed::<u8>(64 * 9 * HIDDEN_SIZE * 2)?,
            d_lm_tile_max: ctx.alloc_zeroed::<f32>(16 * ((VOCAB_SIZE + 127) / 128))?,
            d_lm_tile_arg: ctx.alloc_zeroed::<u32>(16 * ((VOCAB_SIZE + 127) / 128))?,
            d_argmax: ctx.alloc_zeroed::<i32>(64)?,
            vram_bytes,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    pub fn reset(&mut self, engine: &Qwen4Engine) -> Result<()> {
        let ctx = engine.ctx();
        let stream = engine.stream();
        ctx.make_current()?;
        ctx.memset_zero_async(stream, self.tail_raw_k.device_ptr(), self.tail_raw_k.byte_len())?;
        ctx.memset_zero_async(stream, self.k_bar_q.device_ptr(), self.k_bar_q.byte_len())?;
        ctx.memset_zero_async(stream, self.k_bar_s.device_ptr(), self.k_bar_s.byte_len())?;
        stream.synchronize()?;
        self.cur_pos = 0;
        Ok(())
    }

    /// Run MTP Layer 0 forward on `t_len` (`1..=64`) tokens given `r_39_ptr [t_len, 8192]` BF16
    /// and `next_tokens [t_len]`, returning the greedy predicted next token IDs `[t_len]` AND
    /// advancing MTP QSA KV cache by `commit_len` (`<= t_len`).
    pub fn step_mtp_tokens(
        &mut self,
        engine: &Qwen4Engine,
        r_39_ptr: u64,
        next_tokens: &[u32],
        commit_len: usize,
    ) -> Result<Vec<u32>> {
        let t_len = next_tokens.len();
        ensure!((1..=64).contains(&t_len), "MTP step t_len={t_len} out of 1..=64");
        ensure!(self.cur_pos + t_len <= self.max_seq, "MTP KV exceeded max_seq={}", self.max_seq);

        let ctx = engine.ctx();
        let stream = engine.stream();
        let kernels = engine.kernels();
        ctx.make_current()?;

        let mut emb_bytes = vec![0u8; t_len * HIDDEN_SIZE * 2];
        engine.host_embed().gather_bf16_bytes(next_tokens, &mut emb_bytes)?;
        self.d_next_emb.copy_from_host_prefix(&emb_bytes)?;

        let t_i32 = t_len as i32;
        let start_pos = self.cur_pos as i32;
        let max_blocks = (self.max_seq / 4) as i32;
        let max_seq = self.max_seq as i32;
        let splits = if t_len == 1 { 64 } else { 4 };

        unsafe {
            // 1. Pre-FC Gemma (1+w) norms (embedding over 2048, hidden UNGROUPED over 8192!)
            kernels.mtp_pre_fc_norm(
                stream,
                self.d_next_emb.device_ptr(),
                r_39_ptr,
                self.w_pne.device_ptr(),
                self.w_pnh.device_ptr(),
                self.d_emb_norm.device_ptr(),
                self.d_h_norm.device_ptr(),
                t_i32,
                RMS_EPS,
            )?;
            self.fc_emb.gemv(kernels, stream, self.d_emb_norm.device_ptr(), self.d_e_proj.device_ptr(), t_i32, false)?;
            self.fc_hid.gemv(kernels, stream, self.d_h_norm.device_ptr(), self.d_h_proj.device_ptr(), t_i32 * 4, false)?;
            kernels.mtp_fuse_and_rms_stats(
                stream,
                self.d_e_proj.device_ptr(),
                self.d_h_proj.device_ptr(),
                self.d_r_mtp.device_ptr(),
                self.d_inv_rms.device_ptr(),
                t_i32,
                RMS_EPS,
            )?;

            // Helper closure for HC site
            let run_hc = |site: &MtpHcWeights| -> Result<()> {
                let inj_ptr = if site.has_inject { self.d_hc_inj.device_ptr() } else { 0 };
                let out_rows = site.w_down_inj.rows();
                if let (
                    GpuLinearWeight::Mxfp8 { q: q_di, s: s_di, .. },
                    GpuLinearWeight::Mxfp8 { q: q_up, s: s_up, .. },
                ) = (&site.w_down_inj, &site.w_up_inter)
                {
                    let wn_opt = if site.w_down_folded { 0 } else { site.w_norm.device_ptr() };
                    kernels.hc_down_inj_mxfp8(
                        stream,
                        self.d_r_mtp.device_ptr(),
                        self.d_inv_rms.device_ptr(),
                        wn_opt,
                        q_di.device_ptr(),
                        s_di.device_ptr(),
                        self.d_hc_a.device_ptr(),
                        inj_ptr,
                        out_rows as u32,
                        t_i32,
                    )?;
                    kernels.hc_up_mix_mxfp8(
                        stream,
                        self.d_hc_a.device_ptr(),
                        self.d_r_mtp.device_ptr(),
                        self.d_inv_rms.device_ptr(),
                        site.w_norm.device_ptr(),
                        q_up.device_ptr(),
                        s_up.device_ptr(),
                        self.d_mixed.device_ptr(),
                        0,
                        0,
                        0,
                        t_i32,
                    )?;
                }
                Ok(())
            };

            // 2. MTP Attn HC + QSA
            run_hc(&self.attn_hc)?;
            self.qkv_idx_proj.gemv(kernels, stream, self.d_mixed.device_ptr(), self.d_qkv_idx.device_ptr(), t_i32, false)?;
            let (qp, kp, vp, idxp) = if t_len == 1 {
                let b = self.d_qkv_idx.device_ptr();
                (b, b + 8192 * 2, b + (8192 + 512) * 2, b + (8192 + 1024) * 2)
            } else {
                kernels.slice_rows_bf16(stream, self.d_qkv_idx.device_ptr(), self.d_q_proj.device_ptr(), 9856, 0, 8192, t_i32)?;
                kernels.slice_rows_bf16(stream, self.d_qkv_idx.device_ptr(), self.d_k_proj.device_ptr(), 9856, 8192, 512, t_i32)?;
                kernels.slice_rows_bf16(stream, self.d_qkv_idx.device_ptr(), self.d_v_proj.device_ptr(), 9856, 8704, 512, t_i32)?;
                kernels.slice_rows_bf16(stream, self.d_qkv_idx.device_ptr(), self.d_idx_qk.device_ptr(), 9856, 9216, 640, t_i32)?;
                (self.d_q_proj.device_ptr(), self.d_k_proj.device_ptr(), self.d_v_proj.device_ptr(), self.d_idx_qk.device_ptr())
            };
            let ks = self.k_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            let vs = self.v_scale.as_ref().map_or(0, DeviceBuffer::device_ptr);
            kernels.qsa_qk_norm_rope_kv_write(
                stream, qp, kp, vp, self.q_norm.device_ptr(), self.k_norm.device_ptr(),
                self.d_q_rope.device_ptr(), self.k_data.device_ptr(), ks, self.v_data.device_ptr(), vs,
                0, start_pos, t_i32, max_seq, self.kv_mode, RMS_EPS,
            )?;
            kernels.qsa_indexer_update_and_compress_mxfp8(
                stream, idxp, self.idx_q_ln.device_ptr(), self.idx_k_ln.device_ptr(),
                self.tail_raw_k.device_ptr(), self.d_iq_rope.device_ptr(),
                self.k_bar_q.device_ptr(), self.k_bar_s.device_ptr(),
                0, start_pos, t_i32, RMS_EPS,
            )?;
            if commit_len > 0 {
                kernels.qsa_indexer_commit_tail(
                    stream, idxp, self.tail_raw_k.device_ptr(), 0, start_pos, 0, commit_len as i32,
                )?;
            }
            kernels.qsa_indexer_topk_mxfp8_fast_stage1(
                stream, self.d_iq_rope.device_ptr(), self.k_bar_q.device_ptr(), self.k_bar_s.device_ptr(),
                self.d_scores.device_ptr(), 0, start_pos, t_i32, max_blocks,
            )?;
            kernels.qsa_indexer_topk_fp16_fast_stage2(
                stream, self.d_scores.device_ptr(), self.d_sel_blocks.device_ptr(), self.d_num_sel.device_ptr(),
                0, start_pos, t_i32, max_blocks,
            )?;
            kernels.qsa_sparse_attn(
                stream, self.d_q_rope.device_ptr(), qp, self.k_data.device_ptr(), ks,
                self.v_data.device_ptr(), vs, self.d_sel_blocks.device_ptr(), self.d_num_sel.device_ptr(),
                self.d_part_o.device_ptr(), self.d_part_m.device_ptr(), self.d_part_l.device_ptr(),
                self.d_attn_gated.device_ptr(), 0, start_pos, t_i32, max_seq, splits, self.kv_mode,
            )?;
            self.o_proj.gemv(kernels, stream, self.d_attn_gated.device_ptr(), self.d_attn_out.device_ptr(), t_i32, false)?;
            kernels.hc_inject_and_rms_stats(
                stream, self.d_r_mtp.device_ptr(), self.d_attn_out.device_ptr(),
                self.d_hc_inj.device_ptr(), self.d_inv_rms.device_ptr(), 1, t_i32, RMS_EPS,
            )?;

            // 3. MTP MLP HC + NVFP4 MoE
            run_hc(&self.mlp_hc)?;
            kernels.gemv_bf16(
                stream, self.d_mixed.device_ptr(), self.router_w.device_ptr(),
                self.d_router_logits.device_ptr(), t_i32, 257, HIDDEN_SIZE as i32, true,
            )?;
            kernels.router_topk8_select(
                stream, self.d_router_logits.device_ptr(), self.d_topk_ids.device_ptr(),
                self.d_topk_w.device_ptr(), self.d_shared_gate.device_ptr(), t_i32,
            )?;
            let (sh13_d, sh13_s, sh_mx) = match &self.shared_w13_pair {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
            };
            let (sh2_d, sh2_s, _) = match &self.shared_w2 {
                GpuLinearWeight::Mxfp8 { q, s, .. } => (q.device_ptr(), s.device_ptr(), true),
                GpuLinearWeight::Bf16 { w, .. } => (w.device_ptr(), 0, false),
            };
            kernels.moe_w13_swiglu(
                stream, self.d_mixed.device_ptr(), self.d_topk_ids.device_ptr(),
                self.w13_q_pair.device_ptr(), self.w13_s_pair.device_ptr(),
                self.s2_gate.device_ptr(), self.s2_up.device_ptr(),
                sh13_d, sh13_s, sh_mx, self.d_moe_h_mid.device_ptr(), t_i32,
            )?;
            kernels.moe_w2(
                stream, self.d_moe_h_mid.device_ptr(), self.d_topk_ids.device_ptr(),
                self.d_topk_w.device_ptr(), self.d_shared_gate.device_ptr(),
                self.w2_q.device_ptr(), self.w2_s.device_ptr(), self.s2_down.device_ptr(),
                sh2_d, sh2_s, sh_mx, self.d_moe_y9.device_ptr(), t_i32,
            )?;
            kernels.hc_inject_and_rms_stats(
                stream, self.d_r_mtp.device_ptr(), self.d_moe_y9.device_ptr(),
                self.d_hc_inj.device_ptr(), self.d_inv_rms.device_ptr(), 9, t_i32, RMS_EPS,
            )?;

            // 4. Final MTP Mixer + target MXFP8 LM Head
            run_hc(&self.final_mixer)?;
            let (lm_q, lm_s) = engine
                .lm_head_mxfp8_ptrs()
                .context("Qwen4MtpDrafter requires Layout B MXFP8 target lm_head")?;
            let grid_v = ((VOCAB_SIZE + 127) / 128) as i32;
            let mut argmax_all = vec![0u32; t_len];
            // Process in chunks of <= 16 rows
            let mut off = 0usize;
            while off < t_len {
                let n = (t_len - off).min(16);
                let x_ptr = self.d_mixed.device_ptr() + (off * HIDDEN_SIZE * 2) as u64;
                kernels.lm_head_mxfp8_w_stats(
                    stream, x_ptr, lm_q, lm_s, 0,
                    self.d_lm_tile_max.device_ptr(), self.d_lm_tile_arg.device_ptr(),
                    0, 0, 0.0, n as i32, VOCAB_SIZE as i32, false,
                )?;
                kernels.lm_head_tile_argmax_reduce(
                    stream, self.d_lm_tile_max.device_ptr(), self.d_lm_tile_arg.device_ptr(),
                    self.d_argmax.device_ptr(), n as i32, grid_v,
                )?;
                stream.synchronize()?;
                let mut tmp = vec![0i32; n];
                self.d_argmax.copy_to_host_prefix(&mut tmp)?;
                for i in 0..n {
                    argmax_all[off + i] = tmp[i] as u32;
                }
                off += n;
            }
            self.cur_pos += commit_len;
            Ok(argmax_all)
        }
    }

    /// Expose MTP's `d_r_mtp` and `d_mixed` pointers for golden verification against `golden_mtp_t64.kvd`.
    pub fn read_last_mixed_bf16(&self, t_len: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; t_len * HIDDEN_SIZE * 2];
        self.d_mixed.copy_to_host_prefix(&mut buf)?;
        Ok(buf)
    }

    /// Generate `max_new_tokens` using standalone `--drafter mtp` (`K=1` or `K=2` drafts -> `W=2` or `W=3`
    /// graphed target verify, bit-exact greedy parity!).
    pub fn generate_mtp_greedy(
        &mut self,
        engine: &mut Qwen4Engine,
        prompt: &[u32],
        max_new_tokens: usize,
        k_drafts: usize,
        stop_eos: bool,
    ) -> Result<Qwen4SpecGenReport> {
        ensure!(!prompt.is_empty(), "prompt cannot be empty");
        let k_drafts = k_drafts.clamp(1, 3);
        engine.reset_sequence()?;
        self.reset(engine)?;

        // Prefill prompt on target engine
        let (first_tok, _rep) = engine.prefill_tokens_chunked(prompt, 2048, false)?;
        // Prime MTP on the last token's R_39 (at engine.r_wide_ptr() + (last_row * 8192 * 2))!
        let last_r_row = (prompt.len() - 1) % 2048;
        let last_r_ptr = engine.r_wide_ptr() + (last_r_row * HC_DIM * 2) as u64;

        let mut out_tokens = Vec::with_capacity(max_new_tokens);
        out_tokens.push(first_tok);
        let mut cur_tok = first_tok;
        let mut cur_r_ptr = last_r_ptr;

        let t_wall = Instant::now();
        let mut verify_ms = 0.0f64;
        let mut draft_ms = 0.0f64;
        let mut commit_ms = 0.0f64;
        let mut rounds = 0usize;
        let mut total_acc = 0usize;

        while out_tokens.len() < max_new_tokens {
            if stop_eos && (cur_tok == EOS_ID || cur_tok == IM_END_ID) {
                break;
            }
            let max_rem = engine.config().max_seq_len.saturating_sub(engine.cur_pos());
            let max_mtp_rem = self.max_seq.saturating_sub(self.cur_pos);
            if max_rem < 2 || max_mtp_rem < 2 {
                break;
            }
            let k = k_drafts.min(max_rem - 1).min(max_mtp_rem - 1);

            // Draft K tokens chained via MTP Layer 0
            let td0 = Instant::now();
            let mut block = Vec::with_capacity(k + 1);
            block.push(cur_tok);
            let mut draft_tok = cur_tok;
            let mut r_in_ptr = cur_r_ptr;
            for step_k in 0..k {
                // Only commit step_k == 0 after target verify; for K=1, commit_len = 1 on first draft
                let pred = self.step_mtp_tokens(engine, r_in_ptr, &[draft_tok], 0)?;
                draft_tok = pred[0];
                block.push(draft_tok);
                r_in_ptr = self.d_r_mtp.device_ptr();
                let _ = step_k;
            }
            draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

            // Target Verify W = k + 1
            let tv0 = Instant::now();
            let target_argmax = engine.verify_tokens_greedy(&block)?;
            verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

            let mut n_acc = 1usize;
            let mut next_tok = target_argmax[0];
            for j in 0..k {
                if target_argmax[j] == block[j + 1] {
                    n_acc += 1;
                    next_tok = target_argmax[j + 1];
                } else {
                    next_tok = target_argmax[j];
                    break;
                }
            }

            let tc0 = Instant::now();
            // Advance MTP KV cache by committing the n_acc accepted (r_39, token) pairs!
            if n_acc > 1 && self.cur_pos + n_acc - 1 <= self.max_seq {
                let _ = self.step_mtp_tokens(
                    engine,
                    engine.r_wide_ptr(),
                    &block[1..n_acc],
                    n_acc - 1,
                )?;
            }
            engine.commit_verify_accepted(n_acc)?;
            commit_ms += tc0.elapsed().as_secs_f64() * 1000.0;

            // Next step's R_39 is row (n_acc - 1) of engine.r_wide_ptr()!
            cur_r_ptr = engine.r_wide_ptr() + ((n_acc - 1) * HC_DIM * 2) as u64;

            rounds += 1;
            total_acc += n_acc;

            let mut stopped = false;
            for &dt in &block[1..n_acc] {
                if out_tokens.len() < max_new_tokens {
                    out_tokens.push(dt);
                    if stop_eos && (dt == EOS_ID || dt == IM_END_ID) {
                        stopped = true;
                        break;
                    }
                }
            }
            if !stopped && out_tokens.len() < max_new_tokens {
                out_tokens.push(next_tok);
            }
            cur_tok = next_tok;
            if stopped {
                break;
            }
        }

        let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
        let gen_in_rounds = out_tokens.len().saturating_sub(1);
        Ok(Qwen4SpecGenReport {
            tokens: out_tokens,
            rounds,
            mean_al: if rounds > 0 { total_acc as f64 / rounds as f64 } else { 1.0 },
            wall_ms,
            verify_ms,
            draft_ms,
            commit_ms,
            tok_per_s: if wall_ms > 0.0 { gen_in_rounds as f64 / (wall_ms / 1000.0) } else { 0.0 },
        })
    }
}
