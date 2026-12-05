# Phase 4B — `C=1` & `1M` Roofline Hill-Climb (Undisputed `#1` Single-5090 `Layout B` Design)

**Owner**: Creative Director -> `qwen4-builder` (`Gemini 4 Neon High`)
**Base Commit**: `28afe09` (Phase 4 complete: `398/398` zero-spill kernels, `4x` sanitizer clean, `256/256` bit-exact, `TVD = 2.214e-16`, `W=1 = 373.2 tok/s`, `DFlash2 = 437.8 / 441.1 tok/s`, `1M DFlash2 = 299.7 tok/s`)
**Hardware**: Single consumer RTX 5090 (32 GiB GDDR7, `sm_120a`, 170 SMs, `1,792 GB/s`).
**Quality Invariant**: **ZERO quality compromise** — keep `Layout B` (`MXFP8` dense trunk + `ModelOpt NVFP4` MoE, `KL <= 0.001`, `100%` Top-1), `TVD < 1e-12`, and `256/256` bit-exact `W=1 == W=4 == W=8 == DFlash2 == R8`!

---

## 1. Empirical Silicon Diagnosis (Measured on RTX 5090 at `28afe09`)

`test_phase4_profile_verify_and_draft` (`ctx=4096`) measured:
- Target graphed verify: `W=1 = 3.683 ms (830 nodes)` | `W=4 = 5.463 ms` | `W=6 = 6.639 ms` | **`W=8 = 7.759 ms (832 nodes)`** | `W=16 = 15.974 ms`.
- `DFlash 2` `B=8` graphed draft (`64K`): `0.735 ms` + eager `append_context_taps`: `~0.25 ms` = `~1.00 ms/round`.
- **Exact per-kernel `W=8` verify hot spots (`7.273 ms` warm-L2 / `7.759 ms` graphed)**:
  1. **`moe_w13_union` (`52.1 us x 40 = 2.083 ms`) + `moe_w2_union` (`33.8 us x 40 = 1.353 ms`) = `3.436 ms` (`85.9 us/layer`)** vs `2.17 ms` (`54 us/layer`) GDDR7 physics floor: scalar CUDA-core `dot16_e2m1_h2` inside `while (msk)` re-decodes E2M1 nibbles for every token hitting an expert, decodes `VE #256` (`shared_expert`) 8x on CUDA cores, and suffers ~15% wave tail imbalance on fixed `Grid=680`.
  2. **`gdn.out_proj` (`13.8 us x 30 = 0.413 ms`) & `qsa.o_proj` (`14.6 us x 10 = 0.146 ms`)**: `N=2048, K=4096` only launches `128` CTAs on `170` SMs (`35%` GDDR7 peak vs `4.83 us` in Phase 2!), PLUS **`832` graph nodes** (`+381` vs Phase 2's `451`!) from `81` standalone `quantize_bf16_to_mxfp8`, `40` `slice_rows_bf16`, `40` separate `router_topk8` + `40` `build_union`, and `30` separate `in_proj_ab`.
  3. **`hc_down_inj` (`0.523 ms`) + `hc_up_mix` (`0.418 ms`) + `hc_inject_and_rms_stats` (`0.131 ms`) = `1.072 ms`** across `242` launches vs `0.20 ms` HBM floor.
  4. **`gdn_verify_replay_b8` (`18.4 us x 30 = 0.552 ms`)** vs `0.070 ms` HBM floor: `512` CTAs (`B_V=8`) serializing `k_prev + W` rank-1 updates.
  5. **`qsa splitk_attn + reduce` (`0.359 ms`) + `fast_indexer` (`0.116 ms` at 4K; `1.25 ms` at 1M)**: does not skip indexer when `ctx <= 2048` (dense), and reads FP4 KV blocks separately per token instead of sharing union blocks across `W` tokens.
  6. **`DFlash 2` (`0.735 ms` MXFP8 + `~0.25 ms` eager `append_context_taps` = `~1.00 ms`)**: `~101` graph nodes + MXFP8 trunk (`~265 MiB`) + MXFP8 `65K` head (`134 MiB`) + eager ungraphed `append_context_taps`.

---

## 2. Four Surgical Hill-Climb Bundles

### Bundle 4B-1 — Decode-Once `HMMA` `m16n8k16` Union NVFP4 MoE + `QMMA.SF` Shared Expert (`VE #256`)
- **Target**: Slash `moe_w13_union + moe_w2_union` from **`85.9 us/layer` (`3.436 ms`) -> `<= 52 us/layer` (`<= 2.08 ms`)** at `W=8`, AND cut `W=16` MoE nearly in half (boosting `R8` copy-spec `966 -> 1,500+ tok/s`!).
- **Implementation**:
  - In `qwen4_moe_w13_union_nvfp4_kernel` and `qwen4_moe_w2_union_nvfp4_kernel`:
    - **Decode-Once + Tensor-Core `HMMA` (`m16n8k16.row.col.f32.f16.f16.f32`)**: for each active expert tile (`u_raw > 0`), decode each E2M1 weight block ONCE via `cvt.rn.f16x2.e2m1x2` + E4M3 per-16 scale into FP16 registers and multiply against ALL active tokens `t` in `msk` (`popc(msk)` up to `8` tokens in one `HMMA` tile; 2 tiles for `W <= 16`!) — NEVER re-decode E2M1 inside a per-token loop! Preserve exact independent `s2_gate`/`s2_up` in FP32 before `SiLU(g)*u`.
    - **Shared Expert (`VE #256`)**: since ALL `W` tokens activate `shared_expert`, execute `shared_w13` (`[1024, 2048]`) and `shared_w2` (`[2048, 512]`) using **`QMMA.SF` `m16n8k32`** (keeping it scheduled first inside the union kernel or in a zero-bubble `VE #256` CTA group — measure both and keep the faster one with 0 spills!).
    - **Eliminate `Grid=680` wave tail imbalance**: use balanced persistent grid sizing or exact `total_items`-aligned dispatch (with `VE #256` first) so all `170` SMs finish cleanly with `< 2%` tail waste.
    - **Support `W=1..16` cleanly in SMEM** (stream `K`-tiles for `W > 8` so `W=16` doesn't fall back to slow `dot16_from_glb`!).
  - **Parity check**: `W=1 == W=4 == W=8 == W=16` max diff `0.000000` (width-invariant!) and 40L `W=8` golden `KL <= 0.0005`, exact Top-1.

### Bundle 4B-2 — Full-170-SM `QMMA.SF` Dense Projections & Graph Node Slash (`832 -> <= 640` nodes)
- **Target**: Reclaim **`-0.90 to -1.20 ms`** across `gdn.out_proj`, `qsa.o_proj`, `in_proj_qkvz`, `qkv_idx_proj`, `router`, and graph transition bubbles!
- **Implementation**:
  - **Split-K / `256+`-CTA `gemv_mxfp8_w` for `N <= 2048`**: For `gdn.out_proj [2048, 4096]` (`30x`) and `qsa.o_proj [2048, 4096]` (`10x`), `N=2048` with `16` rows/CTA only launches `128` CTAs (`42` SMs idle!). Add a `2`-way Split-K (or `8` rows/CTA -> `256` CTAs) `QMMA.SF` path so all `170` SMs are saturated, dropping `gdn.out_proj` & `qsa.o_proj` from `13.8-14.6 us -> <= 6.5 us`!
  - **Fuse MXFP8 activation quantization into upstream producers (`-81` graph nodes!)**:
    1. `hc_up_mix_mxfp8_w`: optionally emit pre-quantized `(d_mixed_q, d_mixed_s)` alongside BF16 `d_mixed` (feeds `30x gdn.in_proj_qkvz`, `10x qsa.qkv_idx_proj`, `1x lm_head` -> `-41` nodes!).
    2. `gdn_rmsnorm_gated_sigmoid_mxfp8_prefill`: enable its existing `(d_gdn_normed_q, d_gdn_normed_s)` output for `gdn.out_proj` (`-30` nodes!).
    3. `qsa_sparse_attn_reduce`: emit `(d_qsa_attn_q, d_qsa_attn_s)` directly for `qsa.o_proj` (`-10` nodes!).
  - **Eliminate `40x slice_rows_bf16` in QSA**: pass row stride `9856` directly into `qsa_qk_norm_rope_kv_write` and `qsa_indexer_update_and_compress_mxfp8` (`-40` nodes!).
  - **Fuse `router_topk8_select + qwen4_moe_build_union`** into a single 1-CTA kernel (`-40` nodes!), and speed up `router_w [257, 2048]` (`40x`) + `in_proj_ab [64, 2048]` (`30x`) using fast `HMMA` / vectorized BF16 GEMM (or fuse `in_proj_ab` directly into `in_proj_qkvz` if bit-clean -> `-30` nodes!).

### Bundle 4B-3 — Full-SM Hyper-Connections, Fast `B_V=4` GDN Replay, & Faster `4K / 1M` QSA
- **Target**: Reclaim **`-0.70 to -1.00 ms`** at `4K` AND slash `1M` QSA from `1.25 ms -> <= 0.85 ms`!
- **Implementation**:
  - **Hyper-Connections (`1.072 ms -> <= 0.65 ms`)**:
    - Saturate all `170` SMs in `hc_down_inj_mxfp8_w` (`81x`) and `hc_up_mix_mxfp8_w` (`81x`) (split across blocks/K-chunks or `QMMA.SF` with fused MXFP8 activation output for `d_mixed`, ensuring `0` spills and `0` races).
  - **GDN Replay (`18.4 us x 30 = 0.552 ms -> <= 0.30 ms`)**:
    - Upgrade `gdn_verify_replay_b8` to `B_V = 4` (`1,024` CTAs = `6` CTAs/SM) with `float4` register-blocked `S` (`1R+1W`, zero snapshots) and fast `k_prev == 0` early-skip. Keep exact FP32 state recurrence (`max_diff < 1e-6`).
  - **QSA `4K` & `1M` (`0.475 ms -> <= 0.22 ms` at `4K`; `1.25 ms -> <= 0.85 ms` at `1M`)**:
    - Short-circuit `fast_indexer` Stage 1 & 2 when `total_blocks <= 512` (`ctx <= 2048`, 100% dense — write `0..total_blocks-1` directly without scoring!).
    - Vectorize `qsa_sparse_attn` FP4 KV decode across `W` tokens (and keep exact `W`-invariant Split-K reduction so `W=1 == W=4 == W=8` stays bit-exact!).
    - Tune `qsa_fast_indexer_1m` (`512` CTAs / `2x`-unrolled `LDG.256` / `QMMA.SF` MXFP8 scoring) so `1M` `W=1` hits `>= 315 tok/s` and `1M` `DFlash 2` **crushes `337.5 tok/s`** (`target >= 420-500+ tok/s`!).

### Bundle 4B-4 — Lossless Four-Over-Six NVFP4 `DFlash 2` (`144 MiB` Trunk + `98,304` Hot-Vocab Head) + Graphed `append_context_taps` + Adaptive `W`
- **Target**: Cut `DFlash 2` `draft + append` from **`~1.00 ms -> <= 0.45 ms/round`** while WIDENING hot-vocab from `65,536 -> 98,304` (`0.0000` TVD, `256/256` bit-exact!).
- **Implementation**:
  - **Load-time Four-Over-Six NVFP4 (`E2M1` + per-16 `E4M3` + `s2`) for `DFlash 2`**:
    - Pack all 46 `DFlash 2` linear projections (`fc`, `qkv`, `o`, `gate`, `up`, `down`, plus `ac_proj`/`mc_proj` if parity holds!) AND the **`98,304` Hot-Vocab draft `lm_head`** into Four-Over-Six NVFP4 (`~144 MiB` trunk + `~110 MiB` `98.3K` head — SMALLER than `65K` MXFP8!).
    - Verify against Phase-1 golden taps (`t64_dflash2_taps.f32.bin`): MUST hold **`slot-1 = 100.0% (6/6)`** and **`AL_sel >= 4.33`** (vs `4.50` BF16; if `fc` or any specific layer drops `AL_sel`, keep that tensor MXFP8!).
    - Write clean `sm_120a` `HMMA` `m16n8k16` / `OMMA.SF` NVFP4 `B=8` drafter kernels in `qwen4_dflash2.cu` (`0` spills), and fuse `rmsnorm` / `conv` / `quant` to slash drafter graph nodes from `~101 -> <= 55`!
  - **CUDA-Graphed `append_context_taps`**:
    - Capture static PDL CUDA graphs for `append_context_taps` (`n_acc = 1..8`, reading `start_pos` from `d_df_meta`) so `commit_ms` drops from `~0.25 ms -> <= 0.04 ms`!
  - **Adaptive `W in {4, 6, 8}` Tuning & Complete Benchmark Suite (`genesis bench --qwen4 --spec`)**:
    - Benchmark adaptive `W` vs fixed `W=8` on all domains and default to whichever is empirically faster (keeping `256/256` bit-exact parity).
    - Print **both** benchmark suites in `genesis bench --qwen4 --spec`:
      1. **4-Domain Thinking (`<think>`, `256` tok)**: Math, Code, Reasoning, Prose (`W=1` Plain, `DFlash 2 T=0`, `DFlash 2 T=0.8` 0-TVD, `R8` Edit).
      2. **4-Domain Direct / Non-Thinking (`<think>\n\n</think>\n`, `256` tok)**: Math, Code, Dialogue, Technical Synthesis (`T=0` & `T=0.6` 0-TVD), PLUS **SGLang Cookbook `8K -> 1K`** (`TTFT`, `E2E tok/s`, `TPOT`) and **`--spec-1m`** (`1,048,000` tok live `W=1` & `DFlash 2`)!

---

## 3. Hard Exit Gates (ALL Mandatory Before Commit)

1. **Speed Targets (`Layout B + Native FP4 KV`, RTX 5090 32 GiB)**:
   - `W=8` graphed PDL verify **`<= 5.0 ms`** (stretch **`<= 4.5 ms`**)
   - `DFlash 2` `draft + append` **`<= 0.45 ms/round`** (with `98,304` NVFP4 hot-vocab)
   - `W=1` Plain decode **`>= 390 tok/s`**
   - `DFlash 2` Direct 4-domain mean **`> 700 tok/s`** (beating HyperStrata `693.10`!) & Math **`> 930 tok/s`** (beating `928.57`!) & Sampled `T=0.6/0.8` **`> 550 tok/s`** (beating `534.7`!)
   - `1M` Native (`1,048,000` tok) `DFlash 2` **`> 380 tok/s`** (beating HyperStrata `337.5`!)
   - `R8` Whole-File Edit **`> 1,300 tok/s`** (`0.0000` TVD)
2. **Exact Mathematical & Parity Gates**:
   - `test_phase4_golden_verify_dflash2_and_mtp`: `40L W=8` golden `KL <= 0.001` & exact Top-1; `DFlash 2` NVFP4 golden `slot-1 = 100.0%` & `AL_sel >= 4.33`.
   - `test_phase4_block_verify_tvd_and_64_seeds`: `TVD < 1e-12`, `64/64` seeds (`top_p=0.95 & 1.0`).
   - `test_phase4_exhaustive_rollback_and_width_parity`: `64/64` rollback torture PASS, **`256/256` `W=1 == W=4 == W=8 == DFlash2 == R8` BIT-EXACT**.
   - `test_phase4_kernel_unit_parity`: ALL unit parity checks PASS.
3. **100% Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across **ALL `.cu` files** = `0` bytes stack frame, `0` spill stores, `0` spill loads.
4. **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` + `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` 100% PASS.
5. **4x `compute-sanitizer`** (`timeout 180`, `--error-exitcode 1`): `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across ALL Phase-4/4B kernels (including new `HMMA` MoE, fused HC/GDN/QSA, and NVFP4 `DFlash 2` kernels!).
6. **Zero Stray GPU Processes**, `STATUS.md` updated with full before/after `W=8` microsecond breakdown & both benchmark matrices, and clean `Papa-midnight-dev` commit (`0` PII).
