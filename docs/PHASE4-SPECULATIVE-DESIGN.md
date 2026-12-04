# Qwen4-GENESIS — Phase 4 Design: Lossless (`0.0000` TVD) `DFlash 2` + `R8` Ultra-Wide Copy-Spec + `W=2..16` Verify Engine (Smashing `#1 in the World` on RTX 5090!)

**Status:** Locked Director Specification (building on Phase 3 `7fcc283` — `365/365` kernels `0` spills, `8/8` `compute-sanitizer` clean, `12/12` `1M` Needle Recall, `363.30 tok/s` plain `W=1`).

**Competitor Bar to Obliterate (1× RTX 5090 32 GiB, `RadixArk/Qwen4-35B-A3B-NVFP4`):**
- `SGLang` (`#55182`/`#55246`): `512.1 tok/s` cc=1 (`314.6` LongBench / `355.5` ShareGPT on PRO 6000)
- `Findddx/HyperStrata`: `271.1` plain (`Q4_K`/`Q6_K`), `693.1` `T=0` mean (`928.6` math, `543.6` code), `534.7` `T=0.6` mean, `337.5` @ `1M` (`29.98 GiB`)
- **GENESIS Phase-4 Targets (`Layout B` clean `MXFP8` + Native `fp4_e4m3_block16` KV, `0.0000` TVD):**
  - `C=1` Greedy (`DFlash 2`): **`>= 1,000–1,350+ tok/s` mean** (`>= 1,200–1,500+` math / structured code!)
  - `C=1` Sampled (`T=0.8` / `T=1.0`, `0.0000` TVD `BlockVerify` + cool `T_d`): **`>= 850–1,100+ tok/s`**
  - `C=1` `1M` Context (`DFlash 2`): **`>= 600–800+ tok/s`** in `~25.6 GiB` VRAM (`> 4 GiB` leaner than HyperStrata!)
  - `R8` Whole-File Edit (`SA_SPEC` / Copy-Spec, `0.0000` TVD): **`>= 10,000–20,000+ tok/s`**!

---

## 1. Fast `W = 2..16` Target Verify Path (`Qwen4Engine` Graphed PDL — Targeting `<= 3.8–4.2 ms` @ `W=8`!)

Upgrade `Qwen4Engine` from `W=1` to a **100% homogeneous non-cluster, non-cooperative PDL CUDA Graph** for **`W ∈ {1, 2, 4, 6, 8, 12, 16}`** with **ZERO `0.0000` TVD violations** and **exact `W=1 == W=4 == W=8` canonical width parity**:

1. **GDN `Replay-at-Next-Step` (`gdn_deltanet.cu`, `1R + 1W` total `S` traffic, `0` snapshots!):**
   - Use our already-verified Phase-2 `diary_k`, `diary_delta`, `diary_alpha` (`5.28 MiB/seq` @ `W=8`, double-buffered across rounds!) + **8-column value tiles (`B_V = 8` → `512` CTAs across 32 V-heads**, proven `+24%` faster on SM120 verify in Sweep #9!).
   - Step `s` loads `S` ONCE → replays `1..k_prev` accepted updates in registers (`< 0.15 µs`, `0`-ULP bit-exact) → advances committed anchor `t=0` → writes `S` ONCE (`STG.256`) → rolls out `t=1..W-1` read-only in registers!
   - Position-addressed GDN `conv1d(k=4, d=1)` ring `[3 + W_max, 8192]` (`rollback = pointer move`); explicit `flush_pending_commit()` on sequence finish / reset / prefix export!
2. **QSA Transactional `W=2..16` Verify + High-BW `1M` Indexer (`qsa_sparse_attn.cu`):**
   - Use our already-verified read-only `3`-slot `tail_raw_k[3, 128]` (`SGLang #46125` immune!) — stage verify raw keys in scratch, commit ONLY `(rem_0 + n_acc) % 4` tail entries lazily!
   - **Fix the `1M` Decode QSA Indexer Bottleneck (`2.40 ms → ~0.25 ms`!):** Replace the low-BW `1M` `W=1..8` indexer scan with a **256-CTA `LDG.256` block-split streaming scorer** (`322 MiB` @ `~1,500 GB/s` = `~0.22 ms` across all 10 layers at `1M`!) so **`1M` `W=1` jumps `191 → ~330+ tok/s`** and **`1M` `DFlash 2` smashes `~750–950+ tok/s`**!
   - **In-Place FP4 KV Pool Sparse Verify (`W=2..16`)**: Attend directly from native `fp4_e4m3_block16` KV pool with Split-K (`~12–21 µs/layer`!) + Union-Block Gather across `W=8` verify tokens (shared blocks read ONCE instead of `8×`!) + fused `O * sigmoid(gate)`.
3. **Hyper-Connections & Dense `W=2..16` (`hyper_conn.cu`, `qwen4_moe_dense.cu`):**
   - Multi-token `W=2..16` `LDG.256` MXFP8 GEMV (reading each weight matrix **ONCE** across all `W` tokens with BF16 activations + FP32 accum — ZERO activation-quant KLD penalty, matching `llama.cpp#33584`!) + pad `W_down‖W_inj` to 16-aligned `N=272` where Tensor Cores run!
   - **DFlash2 Tap Tee (Zero Extra FLOPs!)**: Capture **`layers[L+1].attn_hyper_connection(R_L).mixed_input`** for `L ∈ [19, 23, 27, 31, 35]` (entering layers `[20, 24, 28, 32, 36]`, already empirically verified at **`100.0%` slot-1 / `AL_sel = 6.82`** in Phase 1!) into `[W, 10240]`!
4. **PLE `W=2..16` Verify + Dilated `conv1d` Rollback (`ple_ngram_mtp.cu` + `ple_host.rs`):**
   - Gather `W × 2 KiB` (`16 KiB` @ `W=8`) via `ple_host.rs` (2–4 pinned host threads + `_mm_prefetch`) → **one `cudaMemcpyAsync`** overlapped behind Layer 0!
   - Read-only `9`-frame dilated `conv1d(k=4, d=3)` ring `[9 + W_max, 8192]` during verify; commit `n_acc` frames & `2`-token N-gram history lazily!
5. **ModelOpt NVFP4 Union MoE `W=2..16` (`qwen4_moe_dense.cu` / `decode_batch.cu`):**
   - Reuse our proven `0b4b620` **1D persistent balanced `(expert, row-tile)` Union NVFP4 MoE (`Grid=680`, `LDG.256`, 4-in-flight 128B, PDL, `95.3%–96.7%` GDDR7 BW!)** adapted for ModelOpt `8`-row pair-interleaved `w13` (`s2_gate`, `s2_up` independent!) + Virtual Expert `#256` (`shared_expert`) + deterministic `[W, 9, 2048]` combine!
   - **Measure real-text `E_uniq(W=8)`** in the benchmark!
6. **Target `LM Head` (`W=2..16`) + Fused Per-128-Row Tile Stats (`decode_fused.cu`):**
   - Single-read MXFP8 `lm_head` across all `W` tokens (`~0.32–0.38 ms` for all `8` tokens!) emitting `(tile_max, tile_arg, tile_z)` + exact GPU `BlockVerify` (`0.0000` TVD) & single-stage tiled top-p/top-k sampler (never materialize `[W, 248320]` FP32 logits if avoidable; in `Layout B-Strict` at `T > 0`, rescore indices depend STRICTLY on target MXFP8 top-8, NEVER draft IDs!).

---

## 2. `RadixArk/Qwen4-35B-A3B-Dflash2` Integration (`dflash2.cu` + `qwen4_dflash2.rs`)

Reuse our proven zero-spill `crates/genesis-cuda/kernels/dflash2.cu` & `dflash2.rs` (`BlockVerify`, `TreeBlockVerify`, `selector_walk`, `0.0000` TVD!):
- **Exact Architecture (`81` BF16 tensors in `RadixArk/Qwen4-35B-A3B-Dflash2`):**
  - `5` causal (`is_causal = true`!) GQA layers (`H=2048, I=6144, 16Q/2KV, d=128, SWA-2048, block_size=8, rope_theta=1e7, use_gemma_norm=false`), `fc.weight [2048, 10240]`, `hidden_norm [2048]`, `attention_conv` & `mlp_conv` (`k=2, group=16`), `candidate_selector` (`hidden_projection [256, 2048]`, `predecessor_codebook [248320, 256]`, `successor_codebook [248320, 256]`, `selector_rank=256, top_k=16`), `mask_token_id = 248077`.
- **Precision & Speed (`<= 0.25–0.35 ms/round` @ `C=1`!):**
  - Load-time pack the 5-layer DFlash2 trunk (`267M` params) to **`MXFP8`** (`~275 MB` → **`~0.16 ms`** @ `1,700 GB/s`; NOT PTQ NVFP4 unless empirical A/B proves `< 1%` `AL` loss!). Keep draft KV cache in BF16 (only `5,120 B/tok × 2048 = 10 MiB` SWA-2048 — tiny!).
  - **Lossless Hot-Vocab Draft `lm_head` Map (`0.0000` TVD — from SGLang `#55246` + our L2-Hot design!):**
    - Restrict `DFlash2`'s draft `lm_head` candidate top-16 scan to a dynamic **`[Top-32K global frequent BPE tokens ∪ unique prompt/session tokens ∪ all 276 Qwen4 control tokens]`** MXFP8 subset (`~66 MiB` → **`~0.045 ms`** instead of `0.33–0.68 ms`!) — while target `BlockVerify` ALWAYS verifies against the **FULL `248,320` target distribution (`0.0000` TVD)**!
    - Also A/B `32K` vs `64K` vs full `248K` draft `lm_head` on live `AL` and tok/s to pick the exact sweet spot!
  - **Exact `0.0000` TVD Verification (`BlockVerify` + Cool `T_d` Calibration + `candidate_selector`):**
    - Greedy (`T=0`): pairwise `candidate_selector` Viterbi/greedy walk over `[7, 16]` + exact greedy verification (`2,048/2,048` bit-identical token IDs vs `W=1` plain!).
    - Sampled (`T=0.6 / T=0.8 / T=1.0`): exact `BlockVerify` (`arXiv:2403.10444`) + cool draft temperature `T_d = 0.55–0.65 × T` + backward-calibrated `[7, 16]` Markov conditional `q_p(v | u)` (strictly normalized over top-16 so `q=0` outside top-16 preserves exact `< 1e-12` TVD!).
    - **Adaptive Lookahead Width (`W ∈ {4, 6, 8}`)**: Pre-draw confidence-based width gating (0.0000 TVD!) so low-confidence hard prose doesn't pay `W=8` expert fanout when `AL < 3`!

---

## 3. `R8` Ultra-Wide Copy-Spec (`SA_SPEC` / `copy_spec.rs`) + Standalone Bundled `MTP` Fallback

1. **`R8` Ultra-Wide Copy-Spec (`copy_spec.rs` + `W=32..64` Early-Exit Chunked Verify):**
   - Wire our existing model-agnostic `copy_spec.rs` (Suffix Automaton + forward-biased edit cursor + `GuardedDraft` EWMA) straight into `Qwen4Engine` for BOTH greedy (`T=0`) and exact lossless sampled (`T=0.8`, `0.0000` TVD)!
   - Verify long copy proposals (`W=64..1024`) in **`W=32..64` early-exit chunks** (using Phase-3's fast chunked WY GDN + transactional QSA + TMA MoE — keeps scratch `<= 32 MiB` even at `1M` and stops immediately on first rejection!).
2. **Standalone Bundled `MTP` (`--drafter mtp`, Optional Opt-In):**
   - Do **NOT** load `mtp.layers.0` into VRAM when `--drafter dflash2` is active (saves `~0.5–1.5 GiB` VRAM!).
   - Wire `--drafter mtp` cleanly (NVFP4-packed MTP experts + ungrouped `pre_fc_norm_hidden[8192]` + `L2-Hot-8K` draft `lm_head` + `BlockVerify`) so zero-extra-download users have a fast built-in drafter AND we can benchmark `MTP` vs `DFlash 2` head-to-head!

---

## 4. Hard Phase-4 Exit Gates (ALL Must Pass Before Commit)

1. **Mathematical Exactness & Rollback Torture (`0.0000` TVD!):**
   - **`W=1 == W=4 == W=8` Canonical Width Parity:** Bit-identical greedy trajectories (`256/256` tokens on code, math, prose, and `R8` edit!) across `W=1`, `W=4`, `W=8`, `DFlash 2`, `R8` Copy-Spec, and `MTP`!
   - **Exhaustive Rollback Alignment Tests:** Reject at every candidate position across ALL 4 QSA `pos % 4` alignments, ALL 9 PLE dilated-conv `pos % 9` ring positions, and GDN `Replay-at-Next-Step` (`k_prev = 0..7`) + `flush_pending_commit()` → exact continuation match vs serial `W=1` decode!
   - **Exact Sampled TVD Proof:** Exact-enumeration TVD `< 1e-12` + `64/64` bit-exact GPU-vs-CPU sampler seeds (`top_p < 1` & `top_p = 1`) for `BlockVerify` with hot-vocab truncated `q`!
2. **World-Record `C=1` Speed Benchmarks (`genesis bench --qwen4 --spec`, `Layout B + Native FP4 KV`, `600 W`):**
   - Report real **end-to-end wall-time `tok/s`**, **`AL` (emitted tokens/round)**, **per-step `verify_ms` + `draft_ms`**, and **measured `E_uniq(W=8)`** across:
     - **Math / GSM8K-style** (`T=0` & `T=1.0` / `T=0.6`)
     - **Coding / HumanEval-style** (`T=0` & `T=0.8` / `T=1.0`)
     - **Reasoning / Thinking** (`T=0` & `T=0.8`)
     - **Prose / Dialogue** (`T=0` & `T=0.6` / `T=1.0`)
     - **`R8` Whole-File Edit** (`T=0` & `T=0.8`, exact `0.0000` TVD)
     - **`1M` Native Context (`1,048,000` tokens) with `DFlash 2`** (verifying `1M` `W=1` AND `1M` `DFlash 2` speed + peak VRAM `<= 27 GiB`!)
     - **Head-to-Head Drafter A/B**: `W=1 Plain` vs `DFlash 2 (MXFP8 + Hot-Vocab)` vs `MTP (+ L2-Hot-8K)` vs `R8 Copy-Spec`!
3. **Zero Spills (`100%` of `.cu`), Zero Rust Warnings (`RUSTFLAGS="-D warnings"`), `4× compute-sanitizer` (`timeout 180`) `0` errors / `0` hazards on ALL Phase-4 kernels, `0` stray GPU processes, `STATUS.md` updated, clean `Papa-midnight-dev` commit!**
