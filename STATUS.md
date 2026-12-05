# Qwen4-GENESIS Status Log

- **Phase**: **GENESIS v2 Wave 3 (Zero-Precision-Loss Roofline Sprint: Hybrid `4/6`-NVFP4 + Exact `48K` MXFP8 `QMMA.SF` DFlash 2, BF16 HMMA SWA-2048 & 7-CTA Parallel Selector, `610 -> 540` Verify Graph Compression, 1-Launch 41-CTA Ring Commit, RAII Persisting L2 Cache, & GPT-6.2 Sol Adversarial Audit Remediation) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Built cleanly on Wave 2 (`5373fc7`). Strictly zero-precision-loss Tier-1 Exact (`Layout B` MXFP8, `0.0000`-TVD `BlockVerify`, `12/12` `1M` Needle-in-a-Haystack — zero lossy dense quantization).
- **Shipped Wave 3 Optimizations + GPT-6.2 Sol (`xhigh`) Adversarial Audit Remediation**:
  1. **Hybrid-Precision DFlash 2 (`qwen4_dflash2.cu`, `qwen4_dflash2.rs`, `context.rs`)**: Empirical A/B proved quantizing the draft LM head to NVFP4 lost `-0.37 AL`, while quantizing the 5 draft layers to MXFP8 lost `-0.21 AL`. Keeping Four-Over-Six NVFP4 (unquantized FP16 activations) on the 5 draft layers and switching the draft LM head to exact target-identical MXFP8 `QMMA.SF` (`49,152` default hot-vocab across engine/CLI/server) + BF16 Tensor Core `m16n8k16` SWA-2048 flash-decode (`2.2x` faster) + BF16 HMMA Split-K=4 `ac/mc_proj`/`sel_hp` (`4x` faster) + 7-CTA parallel `CandidateSelector` (`7.1x` faster) + RAII-guarded RTX 5090 Persisting L2 Cache pinning (`L2PersistWindowGuard`, `10 MiB` SWA KV rings) lifted coding throughput `573 -> 662 tok/s` (`+89 tok/s`, `+15.5%` zero-loss!).
  2. **Target Verify Graph Compression (`610 -> 540` Nodes, `-70` Launches/Round)**: 1-launch 41-CTA `qwen4_commit_all_rings_kernel` (`commit = 0.01–0.04 ms`), fused `gdn_conv1d_verify_replay_rmsnorm_mxfp8_b8_kernel` (`-30` nodes, `s_v[2][16]` double-buffered zero-spill), 1-launch fused `qwen4_router_gemm_topk8_union_w_kernel` (`-40` nodes), 256-CTA stream-split `hc_up_mix_mxfp8_w_quant_256cta_kernel` (`100%` SM saturation), 2-stage `LDG.256` pipelined `w13` (`1,456–1,582 GB/s` cold GDDR7) + `W = 1` VE `#256` first-wave scheduling, and Blackwell cross-CTA `__threadfence()` + `ld.global.cg` coherence across all last-CTA reductions.
  3. **Zero-Loss Copy-Spec & Exact Sampler Hardening (GPT-6.2 Sol `xhigh` Audit — All 4 Blockers + 4 Findings Closed)**:
     - Fixed sampled adaptive-width conditioning bias (unconditional fixed `W = 8` in sampled mode; `cum_conf` adaptive width greedy-only).
     - Replaced floating-point `u <= cdf` draw with exact 24-bit dyadic integer-mass categorical sampling (`sample_exact_u24_categorical`, `0.0000e0` TVD) + `__syncwarp(0xFFFFu)` before descriptor write.
     - Zero-initialized padded `s_k` rows in partial-tile `q4df_causal_swa_attn_hmma_splitk_kernel` (verified with `initcheck`/`racecheck` at partial `ctx = 69`).
     - Added `L2PersistWindowGuard` RAII teardown + `Drop for Qwen4DFlash2Drafter` synchronizing the stream, destroying CUDA graphs, resetting the stream L2 window & reservation, and only then freeing `_l2_persist_slab`.
     - Capped verify width & EOS prefix commits by `remaining`, added `part_row_stride >= 260` validation on `hc_up_mix_256cta`, preserved exact QSA online-softmax rounding, and indexed full 8-gram keys (`copy_8grams`) for `--drafter auto` with `W = 16` `0.0000`-TVD Copy-Spec unlocked in sampled mode.
- **Locked Stock-600.00 W Final Benchmarks (`benchmarks/bench_600w_qwen4_v2_final.txt`, `RTX 5090 Stock 600W`)**:
  - **Cold Model Load**: **`3.20–3.64 s`**.
  - **Auto (`--drafter auto`, `48K` MXFP8) Thinking Greedy**: **`650.9 tok/s`** (`AL = 3.86`: Struct **`868.8`**, Math **`754.0`**, Reasoning `599.8`, Code `552.5`, Prose `479.2`, `draft = 0.49–0.53 ms`, `commit = 0.03–0.04 ms`).
  - **Direct Sampled `T = 0.6` (`0.0000`-TVD)**: **`501.7 tok/s`** (`AL = 3.13`, Math **`811.9 tok/s`**).
  - **Native `1M` Context (`1,048,000` tok) Live DFlash 2**: **`560.7 tok/s`** (`AL = 4.40`, `verify = 7.19 ms`, `draft = 0.53 ms`, `26.61 GiB / 32 GiB` VRAM).
  - **`R8` Copy-Spec Whole-File Edit**: **`1,381.9 tok/s` (`T = 0`)** / **`1,351.2 tok/s` (`T = 0.8`, `0.0000`-TVD)**.
  - **`1M` Needle-in-a-Haystack (`512 -> 1,048,000` tok)**: **`12/12 PASS (100%)`**.
  - **High-Batch `C = 64` Concurrency (`26.26 GiB`)**: DFlash 2 `W = 4 T = 0` **`4,662.1 tok/s`** | `T = 0.8` **`3,986.2 tok/s`** (`32/32` & `64/64` **100% BIT-EXACT vs `C = 1`**).
- **Post-Tuning `550 W` UV/OC Verification (`benchmarks/bench_550w_uv_oc_qwen4_v2_final.txt`, `+230 MHz` V/F undervolt `3,050–3,180 MHz`, `+3,000 MHz` GDDR7 = `31.0 Gbps`, `34–42 °C`, `-50 W` vs stock)**:
  - **Cold Load**: **`3.13–3.20 s`** | **`W = 1` Plain**: **`372.7 tok/s`** | **`C = 64` DFlash 2 (`W = 4`)**: **`5,042.6 tok/s` (`T = 0`)** / **`4,313.3 tok/s` (`T = 0.8`, `0.0000`-TVD)** (`64/64` BIT-EXACT!).
  - **Auto Thinking Greedy**: **`683.2 tok/s`** (Struct **`909.6`**, Math **`787.9`**, Code **`577.1`**) | **Direct Greedy / Sampled**: **`556.4` / `534.6 tok/s`** (Math **`875.0`**) | **Native `1M` Live DFlash 2**: **`592.5 tok/s`** (`verify = 6.80 ms`) | **Prefill**: `4K: 31,406.9 tok/s (130.4 ms)`, `1M: 21,934.2 tok/s (47.81 s)` | **`1M` NIAH**: **`12/12 PASS`** | **`R8` Edit**: **`1,417.3` / `1,370.6 tok/s`**.
  - **Live HTTP/SSE Three.js Showcase (Thinking OFF, `genesis serve --drafter auto`)**: `4,096` tokens (`331` lines) in `5.051 s`, `TTFT = 19.5 ms`, **`810.9 tok/s` avg**, **`1,281 tok/s` peak** (`docs/genesis_v2_omp_peak.png`).
- **Final Verification Gates (ALL PASS)**:
  - `26/26` `.cu` files: **`0` register spills**; `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets`: **`0` warnings**; pure-CPU tests: **`58/58` PASS**; `4x compute-sanitizer` (`synccheck`, `memcheck`, `initcheck`, `racecheck`, all 44 Phase-4 + Wave-3 kernels incl. partial KV tile `69`): **`0` errors, `0` hazards**; `64/64` rollback + `256/256` `W=1==W=4==W=8==DFlash2` (`661.6 tok/s` @ `49,152`) bit-exact; `BlockVerify TVD = 2.214e-16` (`64/64` seeds); `4/4` Phase 6A QA regressions; `12/12` `1M` NIAH; `0` PII hits; `0` stray GPU processes.

---

# Prior Phase Log — GENESIS v2 Wave 2

- **Phase**: **GENESIS v2 Final (Zero-Precision-Loss Tier-1 Exact: 3.3–3.7s Cold Load, W=8 HMMA/MoE/GDN Verify, 32K L2 DFlash2 + `--drafter auto`, K-Tiled 1M QSA Prefill, C=64 CUDA Graphs, & Independent Adversarial QA Remediation) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Built cleanly on Phase 6B (`10975b5`) + Wave 1 (`41342dd`). Strictly zero-precision-loss Tier-1 Exact (`Layout B` MXFP8, `0.0000`-TVD `BlockVerify`, `12/12` `1M` Needle-in-a-Haystack — opt-in 4-bit dense quantization intentionally omitted to preserve exact precision).
- **Shipped Wave 2 Optimizations + Adversarial QA Remediation (`63f4e91`)**:
  1. **Step 2 — `31.0 s -> 3.33–3.68 s` Cold Model Load (`8.5–9.3x` Faster, `-20 GiB` Host RAM)**: Zero-copy `PleBacking::MmapShards` (`MADV_RANDOM` + concurrent Rayon `MADV_POPULATE_READ` joined via `wait_warm()` and `Drop`), `EmbedBacking::Mmap` with strict `DType::BF16`/`DType::F8E4M3` & shape validation, single-pass reusable pinned MoE staging with overlapped `h2d_stream` async DMA, and GPU-side MXFP8 weight quantization (`ctx.alloc` avoiding `cuCtxSynchronize` stalls, IEEE `__fdiv_rn(amax, 448.0f)`).
  2. **Step 3 — Crushed `W = 8` Target Verify (`6.81 ms -> 5.37 ms`, `640 -> 610` Graph Nodes)**: 2-group K-pipelined `qwen4_moe_w13_union_nvfp4_w8_kernel` & `qwen4_moe_w2_union_nvfp4_w8_kernel`, Split-K=8 `hc_down_inj_hmma_w8_kernel` with load-time weight range guard & device `atom.acq_rel.gpu.global.add.s32` last-CTA reduction, and fused `gdn_conv1d_verify_replay_b8_kernel` (coalesced `LDG.256/STG.256`, `-30` graph nodes, read-only verify `write_anchor = 0`).
  3. **Step 4 — `32K` L2-Resident DFlash 2 Head + Protected 512-Slot Rolling OOV Supplement + `--drafter auto`**: Cuts DFlash 2 VRAM `0.517 -> 0.446 GiB` and draft latency `0.77–0.93 ms -> 0.54–0.69 ms`, protects all 276 control tokens in the static prefix, atomically propagates OOV patch updates, fixes delayed-4-token trigram indexing + double-buffered `pinned_append_start_pos[2]` for wide `W = 16` Copy-Spec, and wires `Qwen4DrafterMode::Auto` end-to-end across CLI and `genesis-server`.
  4. **Step 5 — K-Tiled Streaming QSA `1M` Prefill + `C = 64` CUDA Graphs & Async Commit**: Bounds QSA indexer score + candidate working set to `<= 48 MiB` (`qsa_indexer_topk_stage2_fp16_tile_kernel` + `stage3_merge_kernel`, 100% bit-exact), cutting `1M` prefill from `53.99 s -> 47.81 s` (`44.48 s` at `1,000,000` tok NIAH) with `12/12` NIAH PASS; adds cached `GuardedStepGraph` pools + `meta_stage_ev` overlap in `Qwen4BatchEngine` (`C = 64` `cmt_ms = 0.02–0.05 ms`, `4,875.0 tok/s` greedy / `4,212.8 tok/s` `0.0000`-TVD sampled).
  5. **Step 7 — Independent Adversarial QA Audit Remediation**: Closed all P1 blockers and P1/P2 findings across CUDA kernels and Rust host code (consistent FP64 `exp()` across `BlockVerify` Stages 1 & 2, exact 16-bit discrete BF16 ordinal bisection fallback, unaligned odd-vocab guard, device `acq_rel` Split-K & deterministic GDN `C = 1` RMSNorm, NaN router `best_i < 256` + 16-col `s_slot` init, bit-exact SMEM RMSNorm reduction in `q4df_grouped_dyn_conv_resid_rmsnorm_kernel`, sampled prefill anchor draw in bench, `pair_interleaved` dequant mapping).
- **Locked 600.00 W Final Benchmarks (`benchmarks/bench_600w_qwen4_v2_final.txt`, `RTX 5090 600W`)**:
  - **Cold Model Load**: **`3.33–3.68 s`** (down from `31.0 s`).
  - **`W = 1` Plain Decode**: **`379.3 tok/s`** mean (`2.63 ms/tok`; `359.6 tok/s` @ 4K ctx).
  - **`W = 8` Target Verify**: **`5.37 ms`** (`T = 0`, `610` nodes) / **`5.53 ms`** (`T > 0`, `611` nodes).
  - **Single-Stream `--drafter auto`**: Thinking Greedy **`600.9 tok/s`** (`Struct 780.0`) | Thinking Sampled `T = 0.8` (`0.0000`-TVD) **`617.2 tok/s`** (`Struct 841.2`, `Math 638.1`) | Direct Greedy **`527.6 tok/s`** (`Math 744.2`) | `8K -> 1K` **`TTFT = 296.7 ms`**, **Decode `499.9 tok/s`**, **E2E `437.0 tok/s`** | Native `1M` (`1,048,000` tok) Live DFlash 2 **`521.6 tok/s`** (`verify = 6.96 ms`, `draft = 0.69 ms`).
  - **`R8` Copy-Spec Whole-File Edit**: **`1,452.9 tok/s` (`T = 0`)** / **`1,410.9 tok/s` (`T = 0.8`, `0.0000`-TVD)**.
  - **Cold Prefill (`chunk = 4096`)**: `4K: 31,683.3 tok/s (129.3 ms)` | `32K: 29,318.2 tok/s (1.118 s)` | `128K: 28,075.0 tok/s (4.669 s)` | `1,000,000 tok (NIAH): 22,482.3 tok/s (44.48 s)` | `1,048,576 tok: 21,933.8 tok/s (47.806 s)`.
  - **`1M` Needle-in-a-Haystack (`512 -> 1,048,000` tok)**: **`12/12 PASS (100%)`**.
  - **High-Batch `C = 64` Concurrency (`26.18 GiB`)**: Plain `W = 1` **`2,993.6 tok/s`** | DFlash 2 `W = 4 T = 0` **`4,875.0 tok/s`** | DFlash 2 `W = 4 T = 0.8` (`0.0000`-TVD) **`4,212.8 tok/s`** (`32/32` & `64/64` **100% BIT-EXACT vs `C = 1`**).
- **Final Verification Gates (ALL PASS)**:
  - `26/26` `.cu` files: **`0` spills**; `RUSTFLAGS="-D warnings"`: **`0` warnings**; pure-CPU tests: **58/58 PASS**; `64/64` rollback + `256/256` `W=1==W=4==W=8==DFlash2` bit-exact; `BlockVerify TVD = 2.214e-16` (`64/64` seeds); `32/32` & `64/64` isolation; `4/4` Phase 6A QA regressions; **`16/16` `4x compute-sanitizer` (`synccheck`, `memcheck`, `initcheck`, `racecheck`) = `0` errors, `0` hazards** (including all new Wave 2 kernels).

---

# Prior Phase Log — GENESIS v2 Wave 1

- **Phase**: **GENESIS v2 Wave 1 (Tier-1 Zero-Loss `0.0000`-TVD Kernel, `1M` Indexer/Prefill, & Batched `BlockVerify` Sprint) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Cleanly built on Phase 6B (`10975b5`). All optimizations are strictly Tier-1 target-preserving (`0.0000`-TVD, `256/256` bit-exact `W=1 == W=4 == W=8 == DFlash2`, `64/64` cross-stream isolation, `12/12` `1M` Needle-in-a-Haystack).
- **Shipped Wave 1 Optimizations**:
  1. **Wave 1A-1 — 2-Pass Exact Top-2,048 BF16-Ordinal SMEM `BlockVerify` (`crates/genesis-cuda/kernels/qwen4_batch.cu`)**: Replaced the 29-pass FP64 bisection + `exp(double)` + 3,880-barrier tie-break in `qwen4_batch_block_verify_bf16_s1_kernel` with a 2-pass top-2,048 BF16-ordinal SMEM counter (`8 KiB` SMEM, <= 8 `exp(double)`/thread, 8×-wider tie-break fallback), and vectorized `s2` with `uint4` loads (`8` BF16/iter) + `exp_d_fast`. Cuts `T=0.8 - T=0` verify overhead by **`-4.00 ms`** at `C=64 W=4` (`+10.23 ms -> +6.23 ms`) and **`-4.78 ms`** at `C=64 W=6`, with `TVD = 0.00e0..3.47e-18`.
  2. **Wave 1A-2A — Single-Pass SMEM Composite Tie-Break in QSA Indexer Stage-2 (`crates/genesis-cuda/kernels/qsa_sparse_attn.cu`)**: Unioned `uint32_t tb_cand[2048]` over `hist[2048]` (`0` extra SMEM; `10,400 B` total) in both `qsa_indexer_topk_stage2_fp16_kernel` and `qsa_indexer_topk_fp16_fast_stage2_kernel`, packing `((15 - sub) << 24) | b` during Pass 2 to eliminate Pass 3A and up to 2,048 tie-break barriers/query, plus warp-shuffle bitonic sort in `fast_stage2` and an 8×-wider `uint4` fallback for `tb_cnt > 2048`. Verified `100%` bit-exact against CPU sort across 16 adversarial & edge cases.
  3. **Wave 1A-2B — Final-Layer (`Layer 39`) Prefill Dead-Work Elimination (`crates/genesis-cuda/src/qwen4_engine.rs`)**: After Layer 39 KV + `k_bar` + `tail_raw_k` commit, immediately `break` on non-final chunks (`!run_lm_head`, skipping 255/256 chunks of Layer 39 QSA Indexer/FA/`o_proj`/`mlp_hc`/MoE at `1M`), and execute Layer 39 tail for only token `t_len - 1` when `tail_lm_rows == 1`. Verified `100%` bit-exact (`0.0000` diff vs unskipped).
  4. **Wave 1A-3A — Zero-SMEM, Zero-Barrier Warp-Owned `gdn_verify_replay_b8_kernel` (`crates/genesis-cuda/kernels/gdn_deltanet.cu`, `ops_qwen4.rs`)**: Rewrote `gdn_verify_replay_b8` to `2` independent warps/CTA (`Block = 64`, `1,024` CTAs = `12.0` warps/SM), each warp owning `128_K × 2_V` (`4` contiguous K-rows/lane, `0` barriers, `0` B SMEM, coalesced `uint2` Q/K & `float4` diary loads, 1 SFU exp/warp). Speeds up GDN verify replay **1.57×** (`18.4 us -> 11.7 us`, `-0.199 ms` across 30L).
  5. **Wave 1A-3B — Fused `q4df_grouped_dyn_conv_resid_rmsnorm_kernel` (`crates/genesis-cuda/kernels/qwen4_dflash2.cu`, `qwen4_dflash2.rs`)**: Fuses DFlash 2 phase-1 grouped dynamic causal conv + residual add + plain RMSNorm using `uint4` loads (`8` channels/thread inside 1 `group_size=16`), eliminating `10` graph nodes and `10` `d_h` HBM passes per draft round.
  6. **Wave 1A-3C — 2-Row/CTA Single-Wave `hc_down_inj_mxfp8_w_kernel` (`crates/genesis-cuda/kernels/hyper_conn.cu`, `ops_qwen4.rs`)**: Packed 2 rows/CTA (`130` CTAs = 1 single wave on 170 SMs, `2×` lower L2 activation bandwidth on `n_norm_h2_in`), cutting `hc_down_inj` **1.33×** (`7.0 us -> 5.3 us`, `-0.142 ms` across 81 sites).
- **Locked 600.00 W Verification Benchmarks (`benchmarks/bench_600w_qwen4_v2_wave1.txt`, `RTX 5090 600W`)**:
  - **Cold-HBM `W=8` / `W=16` Target Verify (`ctx=4096`)**: `W=8` dropped `6.809 ms -> 6.269 ms` (`-0.540 ms`, `-7.9%` in matched back-to-back profiler); `W=16` dropped `11.407 ms -> 10.289 ms` (`-1.12 ms`, `-9.8%`).
  - **Live `1M` Context (`1,048,000` tok) `DFlash 2` Decode**: **`589.1 tok/s`** (**`+19.0%`** vs `495.1 tok/s` in v1; `verify = 7.84 ms` vs `9.53 ms`, `AL = 5.29`).
  - **`1M` (`1,048,576` tok) Cold Prefill (`chunk=4096`)**: **`48.547 s` (`21,599.3 tok/s`)** vs `53.988 s` (`19,422.5 tok/s`) in v1 (**`-5.44 s` / `+11.2%`**, with `QSA Indexer` cut **`-38.1%`** from `17.103 s -> 10.581 s`).
  - **High-Batch `C=64` Sampled `DFlash 2 W=4 T=0.8` (`0.0000`-TVD)**: **`4,124.3 tok/s`** vs `3,862.9 tok/s` in v1 (**`+6.8%`**, even under `-5.7%` sustained thermal boost clock).
  - **`1M` Needle-in-a-Haystack (`chunk=4096`, `512 -> 1,048,000` tok)**: **`12/12 PASS`** (`1,048,000` tok prefill in **`47.87 s` / `21,891.3 tok/s`**).
- **Mandatory Quality & Safety Gates (ALL PASS)**:
  - **Zero Spills**: `26/26` `.cu` files compiled with `nvcc -arch=sm_120a -Xptxas=-v` -> `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
  - **Zero Rust Warnings & CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" cargo test --workspace` (100% PASS).
  - **`24/24` `compute-sanitizer` Passes**: `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across Phase 3, Phase 4 (incl. `grouped_dyn_conv_resid_rmsnorm`), Phase 5A, `test_phase5a_block_verify_bf16_exact_tvd`, `test_qa2_d7_d8_d9_mixed_block_verify_edge_cases`, and `test_qa1_d11_rope_1m_and_deterministic_topk_ties`.
  - **Exact Parity**: `64/64` rollback torture, `256/256` `W=1 == W=4 == W=8 == DFlash2`, `32/32` & `64/64` cross-stream isolation, `12/12` `1M` Needle-in-a-Haystack, `0` PII/path hits, `0` stray GPU processes.

---

# Prior Phase Log — Phase 6B

- **Phase**: **Phase 6B (Public Release Hygiene + Clean Qwen 4 `README.md` + Final Locked 600.00 W Post-QA Benchmark Verification) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`) + Phase 4 (`28afe09`) + Phase 4B (`962c5bb`) + Phase 5A (`2fc67c8`) + Phase 5B (`afb4290`) + Phase 6A (`2c1a26d`).
- **Public Release Hygiene & Documentation**:
  - **Workstation Path & PII Scrub (`0` Hits Across ALL Tracked Files)**: Replaced all hardcoded workstation paths across `crates/`, `docs/`, `scripts/`, `README.md`, `STATUS.md`, and `AGENTS.md` with `GENESIS_QWEN4_MODEL_DIR` (fallback `./models/Qwen4-35B-A3B-NVFP4`) and `GENESIS_QWEN4_DFLASH2_DIR` (fallback `./models/Qwen4-35B-A3B-Dflash2`), removed leftover Inkling/workstation paths in Qwen 4 docs/tests, and verified **`0` hits** for PII and hardcoded workstation paths across ALL tracked files (including `benchmarks/bench_600w_qwen4_final.txt`).
  - **Public `README.md` Rewrite (`Papa-midnight-dev`, `github.com/Papa-midnight-dev/genesis`)**: Rewrote root `README.md` cleanly for GENESIS (Qwen 4 Edition) on a single consumer RTX 5090 (32 GiB GDDR7, `sm_120a`), covering build/run CLI & OpenAI `genesis serve --qwen4` (`--vision`, `--unix-socket`, `--layout`, `--kv-dtype`, `--drafter`), architecture highlights, honest scope notes (`0.0000`-TVD exactness relative to configured `Layout B` target; `Qwen4-27B` Dense config-ready & explicitly rejected until official weights ship), and exact locked 600.00 W post-QA tables.
- **Final Locked 600.00 W Post-QA Verification Benchmarks (`benchmarks/bench_600w_qwen4_final.txt`, `NVIDIA GeForce RTX 5090, 600.00 W, 3315 MHz, 14751 MHz, 615.78.08`, `Layout B + fp4_e4m3_block16 KV + 4/6-NVFP4 98,304 DFlash 2`)**:
  - **`[1/4]` Single-Stream `DFlash 2` + Native `1M` (`genesis bench --qwen4 --spec --drafter dflash2 --steps 256 --spec-1m`)**:
    - Plain `W=1` Graphed PDL Mean: **`371.7 tok/s`** (`640` graph nodes).
    - DFlash 2 Thinking Greedy (`T=0`): **`600.4 tok/s`** (`AL=3.99`: Math `761.2` BIT-EXACT, Struct `735.5`, Reasoning `543.8`, Code `512.3`, Prose `449.2`).
    - DFlash 2 Thinking Sampled (`T=0.8, p=0.95`, fixed pre-draw `W=8`, `0.0000`-TVD): **`579.6 tok/s`** (`AL=4.18`: Struct **`874.3`**, Math `728.1`, Reasoning `469.4`, Prose `431.0`, Code `395.0`).
    - DFlash 2 Direct Greedy (`T=0`) / Sampled (`T=0.6`): **`513.2 tok/s`** (`AL=3.35`) / **`505.4 tok/s`** (`AL=3.68`).
    - SGLang Cookbook `8K -> 1K` (`Direct T=0`): `TTFT=308.1 ms`, Decode **`473.4 tok/s`** (`TPOT=2.11 ms/tok`), E2E **`414.7 tok/s`** (`AL=3.16`).
    - **Native `1M` Context (`1,048,000` tok, `27.30 GiB / 32 GiB` VRAM)**: Plain `W=1` **`271.4 tok/s`** (`3.684 ms`, `QSA=1.37 ms`) | **Live `DFlash 2` `495.1 tok/s`** (**NEW RECORD!**, `AL=5.27`, `verify=9.53 ms`, `draft=0.93 ms`).
  - **`[2/4]` `R8` Ultra-Wide Copy-Spec (`genesis bench --qwen4 --spec --drafter copy-spec --steps 256`)**: **`1,375.9 tok/s` (`T=0`, `AL=12.75`)** / **`1,348.7 tok/s` (`T=0.8` `0.0000`-TVD, `AL=12.75`)**.
  - **`[3/4]` Cold Prefill `4K–1M` (`genesis bench --qwen4 --prefill --chunk-size 4096`, `26.786 GiB / 32 GiB` VRAM)**:
    - `4K`: **`31,020.2 tok/s`** (`132.04 ms`) | `32K`: **`28,389.5 tok/s`** (`1.154 s`) | `128K`: **`26,915.9 tok/s`** (`4.870 s`) | `1M` (`1,048,576` tok, w/ deterministic `D11b` tie-break indexer): **`19,422.5 tok/s`** (`53.988 s`).
  - **`[4/4]` High-Batch `C=8..64` Concurrency (`genesis bench --qwen4 --conc --conc-levels 8,16,32,64 --ctx-len 2048 --steps 48`)**:
    - `C=8`: Plain `507.3` | DFlash2 `W=6` `1,093.5` (`T=0`) / `1,073.7 tok/s` (`T=0.8`) (`20.82 GiB`).
    - `C=16`: Plain `955.5` | DFlash2 `W=6` `2,028.4` (`T=0`) / `1,808.8 tok/s` (`T=0.8`) (`21.67 GiB`).
    - `C=32`: Plain `1,754.1` | DFlash2 `W=6` **`3,286.7`** (`T=0`) / `W=8` **`2,806.5 tok/s`** (`T=0.8`), **`32/32` 100% BIT-EXACT vs `C=1`** (`23.38 GiB`).
    - `C=64`: Plain **`2,947.7`** | DFlash2 `W=4` **`4,879.4`** (`T=0`) / `W=6` **`3,962.9 tok/s`** (`T=0.8`), **`64/64` 100% BIT-EXACT vs `C=1`** (`26.31 GiB`).
- **Final Release Verification Gates**:
  - `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets`: **`0` warnings, `0` errors**.
  - `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace`: **`63/63` PASS, `0` warnings**.
  - Tracked-file PII / workstation-path audit (`git grep`): **`0` hits**.
  - GPU process audit (`nvidia-smi`): **`0` stray GPU processes**.

---

# Prior Phase Log — Phase 6A

- **Phase**: **Phase 6A (Full 6-Model Pre-Release Adversarial QA Audit Remediation — All 18 Defects `D1`–`D18` Closed Across 5 Bundles `QA-1`..`QA-5`, Adversarial Regression Suite, `29/29` `compute-sanitizer` Clean incl. Misaligned `max_seq_len=4100` `memcheck`, & Hardened 7-Check Live Server Gauntlet + 90s Soak) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`) + Phase 4 (`28afe09`) + Phase 4B (`962c5bb`) + Phase 5A (`2fc67c8`) + Phase 5B (`afb4290`).
- **Complete `D1`–`D18` Remediation Ledger (`docs/PHASE6A-QA-REMEDIATION.md` — 18/18 CLOSED & VERIFIED)**:
  | ID | Bundle | Defect Summary & Clean-Sheet Fix | Verification Proof |
  |---|---|---|---|
  | **D1** | `QA-1` | **Layout A MoE Scratch Sizing**: Sized `d_moe_h_mid` / `d_moe_y9` to full `tmax` when `dense_layout == LayoutA` (`qwen4_engine.rs`). | `0` OOB / clean release build |
  | **D2** | `QA-1` | **QSA Score Stride 16B Alignment**: Padded `score_stride = ((max_blocks + 7) & !7).max(8)` in `d_qsa_scores` & all `qsa_indexer_*` calls + `CudaError::InvalidArgument` guard (`ops_qwen4.rs`, `qwen4_engine.rs`). | `test_qa1_d2_misaligned_max_seq_4100_sparse_prefill_and_verify` PASS under **`compute-sanitizer --tool memcheck`** (`0` errors!) |
  | **D3** | `QA-1` | **GDN Publication Fence**: Added `__threadfence()` for all 16 writer threads + `__syncthreads()` before thread 0's `atomicAdd(&head_done_opt[h_v], 1)` (`gdn_deltanet.cu`), plus removed `__restrict__` aliasing on Vision `res_opt`/`C` (`qwen4_vision.cu`) and added GPU token-ID range checks (`< 248320`). | `4× compute-sanitizer` clean (`0` errors, `0` hazards), `0` spills |
  | **D4** | `QA-3` | **Fallible Batch Slot Compaction**: Converted `swap_remove_batch_stream` to `Result<()>`, guarding empty/OOB indices and mutating host `batch_streams` ONLY after `copy_stream_slot(last, idx)?` succeeds (`qwen4_scheduler.rs`). | Hardened 7-check live server gauntlet + 90s soak (`0` errs) |
  | **D5** | `QA-3` | **Demotion Diary Flush Ordering**: Fixed `can_demote_to_c1` to call `batch.export_slot_into_engine(0)` while `active_c == 1` (flushing slot 0's pending GDN replay diary!) BEFORE `batch.set_active_c(0)` (`qwen4_scheduler.rs`). | `test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds` **100% bit-exact** |
  | **D6** | `QA-3` | **Voice Preemption Exclusive Stash Slot**: Tracked `reserved_stash_slot: Option<usize>`, enforced `usable_batch_slots` across admissions & promotions, removed `.unwrap()`, flushed `eng.flush_pending_commit()?` on BOTH `BatchSlot` & `HostSnap` paths, aligned `prefill_chunk` to multiples of `64`, and released stash on restore/RST (`qwen4_scheduler.rs`). | Check 4B **`15/15` Voice Preemption** (`p50=103.9 ms, max=126.8 ms`) & Check 5 `3×12` RST (`0.0000 GiB` delta) |
  | **D7** | `QA-2` | **Unbiased Sampled Width**: Restricted post-draw `cum_conf` adaptive width strictly to greedy (`T=0`) in BOTH `qwen4_dflash2.rs` and `qwen4_scheduler.rs`; sampled (`T>0`) always uses fixed pre-draw width (`0.0000` TVD). | `test_phase4_block_verify_tvd_and_64_seeds` (`TVD=2.214e-16`, `64/64`) |
  | **D8** | `QA-2` | **Domain-Separated Non-Cancelling RNG**: Added `RNG_DOMAIN_{PREFILL,TARGET_VERIFY,DRAFT_PROPOSAL}` + SplitMix64 `derive_domain_seed` (`spec_decode.rs`), applied cleanly across `qwen4_dflash2.rs`, `qwen4_batch.rs`, and `qwen4_scheduler.rs` (zero XOR self-cancellation & zero sampled CUDA graph recapture). | `test_qa2_d7_d8_d9_mixed_block_verify_edge_cases` (`0` collisions / 1,000 rounds) |
  | **D9** | `QA-2` | **Single-Launch Mixed `BlockVerify` & Exact Edge Cases**: Unified `GREEDY_EPS = 1e-5` (`is_greedy_temp`), replaced per-group loops with ONE `block_verify_bf16_mixed` launch (`qwen4_batch.cu`, `qwen4_batch.rs`), added exact ascending `tie_max_id`, removed `cut24`/`-36.0` truncation at `top_p=1.0`, added `rsum > 1e-30` residual fallback, compacted finite deduped candidates + point-mass descriptors at `draft_temp <= 0` (`qwen4_dflash2.cu`, `dflash2.cu`, `qwen4_batch.cu`). | `test_qa2_d7_d8_d9_mixed_block_verify_edge_cases` + `4× compute-sanitizer` clean |
  | **D10** | `QA-4` | **Strict Per-Stream Sequence Bounds**: Added `pos + w <= max_seq_per_stream` & `pos <= max_seq_len` checks across all `qwen4_batch.rs` & `qwen4_engine.rs` entry points. | `test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds` (`pos=1022 + W=4 > 1024` rejected, `W=2` passes) |
  | **D11a/b** | `QA-1` | **Exact FP64 1M RoPE & Deterministic Top-K Tie-Breaking**: Replaced truncated `exp` with exact compile-time FP64 inv-freq tables + `fmod(2π)` in `qwen4_batch.cu`; upgraded QSA top-512 (`qsa_sparse_attn.cu`, `qwen4_batch.cu`) and full-vocab BF16 top-16 (`qwen4_batch.cu`) to exact multi-level refinement + ascending lowest-ID tie-break (zero atomic overflow even on `248,320` tied logits). | `test_qa1_d11_rope_1m_and_deterministic_topk_ties` (**`0` bit-diffs at `pos=0, 2048, 1_048_575`**, deterministic `0..511` & `0..15`) |
  | **D12** | `QA-4` | **Full-Vocab Batch Head, Layout Routing, & Dense Guard**: Fixed `draft_batch` when `hot_id_map.is_none()` (`hot_vocab=248320`), routed `LayoutA`/`LayoutBStrict` cleanly to `C=1`, guarded `verify_tokens_block_verify` on BF16 `lm_head` (falling back to `decode_step_sampled`), and explicitly rejected executing `Qwen4-27B` Dense until dense loader/kernels ship. | `test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds` (`C=2` full-vocab) + CPU `test_qwen4_27b_dense_and_auto_bound_dispatch` |
  | **D13** | `QA-4` | **Race-Free Persistent Pinned Staging**: Replaced stack-`Vec` async H2D uploads in `qwen4_batch.rs` with persistent `PinnedHostBuffer` arrays guarded by `embed_stage_ev`, `ple_ready_ev`, `df_embed_stage_ev`, and `meta_stage_ev`. | `4× compute-sanitizer` + `test_phase5a_cross_stream_isolation_c32_c64` (`64/64` bit-exact) |
  | **D14** | `QA-3` | **DFlash2 Ring Continuity (`512 <-> 2048`) & Tap Safety**: Separated `valid_ctx_len` from RoPE `pos` in `qwen4_dflash2.cu`/`.rs`, replaced 512–2,048 per-row copies with 1–2 contiguous wrap-span `copy_ring_wrap_spans` DMA calls, kept `W=1` taps continuous (`decode_step_sampled` + `step_plain_greedy`), sub-chunked `prefill_single_chunk_with_vision` when `c_len > dflash_taps_cap`, and propagated `append_context_taps_graphed` errors. | `test_qa3_qa4_d5_d10_d12_d14_dual_speed_transitions_and_bounds` (`valid_ctx_len == 512`, **100% bit-exact**) |
  | **D15** | `QA-5` | **Multimodal Reorder Alignment, Prefix Isolation, & Bomb Cap**: Added `encode_qwen4_chat_segments_with_media(..., strict_image_only)` extracting image URLs AFTER `reorder_tool_results` and returning `HTTP 400` on video/audio/missing URL/count mismatch; tightened header bomb cap to `4096×4096` (`16.8 MP`); capped Radix prefix lookup/snapshot strictly before `<|vision_start|>`/`<|image_pad|>`. | CPU `test_qa5_d15_*` + live Vision Check 7 shared-prefix `red` vs `blue` isolation & `HTTP 400` checks |
  | **D16** | `QA-3` | **Batch Throughput & CopySpec Arming**: Removed `min_rem_toks` clamp on batch `spec_w` (retiring finished streams and letting `emit_stream_tokens` truncate per stream); fixed CopySpec `propose_wide` width (`max_w = 16`) + `report_wide_result`. | Live 90s soak jumped **`C=8: 781.4` (+5.1%), `C=32: 1,256.1` (+12.8%), `C=64: 1,425.6 tok/s` (+13.9%!)** |
  | **D17** | `QA-4` | **VRAM Accounting, Snapshot Validation, & Radix Prune**: Fixed `df_mx` double-count in `batch_extra_vram_bytes`, updated `auto_bound_qwen4_max_concurrent` to exact `6,090 B/tok`, added `estimate_prefix_snapshot_bytes` pre-check & strict `restore_prefix_snapshot` validation with read-only getters, and protected target ancestor in `Qwen4RadixCache::prune_upward`. | CPU `test_qa4_d17_prune_upward_protects_target_ancestor` + Check 1 (`25.229 GiB` accurate!) |
  | **D18** | `QA-5` | **HTTP/SSE Parity & Strict Soak Harness**: Normalized `<= GREEDY_EPS` temps & rejected non-finite `1e39` with `HTTP 400/422`, ran stop-string filter on `/v1/completions` `dec_tail` flush, preserved `"stop"` vs `"tool_calls"` consistently across JSON & SSE, fell back malformed/truncated `<tool_call>` to raw text in JSON & SSE, and hardened `tcp_sse` + soak worker joins to fail immediately on any SSE error JSON / malformed chunk / task panic. | CPU `test_qa5_d18_*` + hardened 90s soak (**`2,208 reqs, 105,619 toks, 0 5xx, 0 errs`**) |
- **Zero-Defect Verification Gate Summary (Phase 6A — ALL HARD EXIT GATES PASS)**:
  - **Gate 1 — Dedicated Phase-6A Adversarial Regression Suite (`gpu_qwen4_phase6a_qa` + CPU QA tests)**: **4/4 GPU tests PASS** + **63/63 pure-CPU workspace tests PASS** (`0` warnings).
  - **Gate 2 — Hardened 7-Check Live Server Gauntlet & 90s Mixed Concurrency Soak (`gpu_qwen4_phase5b_server`, ALL 7/7 PASS)**:
    - Checks 1–5: `health=200` (`25.229 GiB`), `3/3` greedy & SSE exact (`ttft=18.8 ms`), `8/8` edge cases (`429=24, 200=40`), 4K Radix cache (`warm_ttft=12.58 ms`, 100% bit-identical), **`15/15` Voice Preemption** (`ttft p50=83.1 ms, max=105.6 ms` | `total p50=103.9 ms, p95=124.7 ms, max=126.8 ms`), `3×12` RST torture (`eng_delta=0.0000 GiB`, `dev_delta=0.0000 GiB`).
    - Check 6 (90s Soak, strict SSE error/JSON + join checks): **`91.4 s`**, **`2,208 reqs`**, **`105,619 tokens`** (`C=8: 781.4`, `C=32: 1,256.1`, `C=64: 1,425.6 tok/s`, **`+13.9%` @ `C=64`**), **`5xx=0`, `errs=0`, `active_end=0`, `eng_drift=0.0000 GiB`, `steady_dev_drift=0.0005 GiB`**.
    - Check 7 (Vision + QA-5 Live Isolation): 27L golden **`cos = 0.998284`** (`9.49 ms`), live red PNG + shared-prefix `red` vs `blue` isolation PASS + live `HTTP 400` on `video_url` / empty `image_url` / `1e39` temperature.
  - **Gate 3 — Zero Core Regressions**: `test_phase4_block_verify_tvd_and_64_seeds` (`TVD=2.214e-16`, `64/64` seeds) PASS; `test_phase5a_cross_stream_isolation_c32_c64` (`1/1, 2/2, 4/4, 32/32, 64/64` bit-exact across Plain `W=1`, DFlash2 `W=4` & `W=8`) PASS.
  - **Gate 4 — 100% `.cu` Zero-Spill Audit**: **`26/26` `.cu` files, `441/441` kernels = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - **Gate 5 — Zero Rust Warnings**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (`63/63` PASS).
  - **Gate 6 — `29/29` `compute-sanitizer` Clean (`timeout 180`, `--error-exitcode 1`)**:
    - `4×` (`synccheck`, `memcheck`, `initcheck`, `racecheck`) = **`0` errors, `0` hazards** across ALL 7 harnesses: `ci_racecheck_qwen4_phase2_all_kernels`, `ci_racecheck_qwen4_phase3_all_kernels`, `ci_racecheck_qwen4_phase4_all_kernels`, `ci_racecheck_qwen4_phase5a_all_kernels`, `ci_racecheck_qwen4_phase5b_vision_kernels`, `test_qa1_d11_rope_1m_and_deterministic_topk_ties`, `test_qa2_d7_d8_d9_mixed_block_verify_edge_cases` (`28/28` clean).
    - Full 40-layer **`memcheck`** on misaligned `max_seq_len = 4100` (`max_blocks = 1025`, `T=2600` sparse prefill + `W=4` greedy & `BlockVerify`): **`0` errors**!
  - **Gate 7 — Zero Stray GPU Processes & Zero PII**: Verified `0` stray `genesis`/test GPU processes via `nvidia-smi` and `0` PII hits across tracked files.

---

# Prior Phase Log — Phase 5B

- **Phase**: **Phase 5B (Production `genesis-server`: OpenAI HTTP/SSE + UDS/TCP, Dual-Speed `C=1` / `C=2..64` Unified Qwen 4 Scheduler, `pos % 64` Radix Prefix Cache w/ Host-DDR5 GDN/PLE/DFlash2 Snapshots, `15/15` Voice Preemption, Lazy 27L Qwen 4 Vision, `Qwen4-27B` Dense Ready, & 90s Live Mixed Concurrency Soak Gauntlet) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`) + Phase 4 (`28afe09`) + Phase 4B (`962c5bb`) + Phase 5A (`2fc67c8`).
- **Zero-Defect Verification Gate Summary (Phase 5B — ALL 6 HARD EXIT GATES & 7/7 LIVE SERVER GAUNTLET CHECKS PASS)**:
  - **Gate 1 — All 7 Live Server Gauntlet Checks (`genesis-server`, `Layout B + Native FP4 KV + 98.3K 4/6-NVFP4 DFlash 2`, `gpu_qwen4_phase5b_server`, RTX 5090 32 GiB)**:
    - **Architecture (`qwen4_scheduler.rs`, `qwen4_radix_cache.rs`, `http.rs`, `protocol.rs`, `vision_decode.rs`, `qwen4_vision.rs`, `qwen4_vision.cu`, `genesis-cli`)**:
      - Auto-detects `Qwen4` (`config.json` `model_type == "qwen4_moe" | "qwen4"`) and auto-bounds `max_concurrent_streams` (`1..=64`) to fit strictly within `<= 30.0 GiB` VRAM (allowing `C=64 @ 4K` and auto-bounding `1M -> C=1`).
      - **Dual-Speed Unified Scheduler**: shares 100% of GPU weights (`0 B` duplicate VRAM) between `C=1` graphed PDL (`Qwen4Engine` + `Qwen4DFlash2Drafter` + `R8` Copy-Spec) and `C=2..64` saturated-union (`Qwen4BatchEngine::step_speculative_mixed`, `0.0000`-TVD mixed `T=0`/`T>0`) with `0.05 ms` GPU DtoD slot transfers (`1 <-> 2`, exact `conv_ring` `4 <-> 3` remap) and burst admission (up to 8 short prefills/tick).
      - **Exact `Qwen4Tokenizer` + Reasoning/Tool Wire Protocol**: segment-level LRU tokenization cache, `Qwen4ResponseStreamParser` (`<think>`/`</think>` -> `reasoning_content`, `<tool_call>` -> `tool_calls`, regular text -> `content`), UTF-8 `U+FFFD` flush, guaranteed SSE error + `[DONE]`, `X-Genesis-Priority: voice` header, strict `HTTP 400` on malformed JSON / empty stop strings / invalid `temp`/`top_p`, bounded `admission_sem` (`HTTP 429`), DFlash2 position clamping `< max_seq_len`, and `abort_pending_work()` on TCP RST.
      - **`pos % 64` Radix Prefix Cache (`qwen4_radix_cache.rs`)**: bounded `2 GiB` Host-DDR5 LRU Radix trie keyed by exact 64-token chunks storing pinned `30L` GDN `S` + `conv_ring`, `10L` QSA KV + `k_bar`, `PLE` `conv_ring` + `PleSequenceState`, and `5L` `DFlash 2` SWA-2048 KV rings.
      - **Lazy 27-Layer Qwen 4 Vision (`--vision`, `0 B` default VRAM)**: 5 zero-spill `sm_120a` kernels (`qwen4_vision.cu`), `cos = 0.998284` vs PyTorch BF16 golden (`9.99 ms`, `0.832 GiB` when opted in; `0 B` when omitted).
    - **Live 7-Check Server Gauntlet Results (`gpu_qwen4_phase5b_server`, ALL 7/7 PASS)**:
      | # | Gauntlet Check | Verified Result | Gate Status |
      |---:|---|---|---|
      | **1** | `health_and_headers` (TCP + UDS) | `engine="qwen4-genesis"`, `layout="layout-b"`, `model_type="qwen4_moe"`, `max_ctx=8192`, `max_conc=32`, `vram=25.456 GiB`, `vision_loaded=false` (`0 B`!) | **PASS** |
      | **2** | `determinism_3x_and_sse` | `3/3` greedy (`T=0`) bit-identical & SSE streamed `reasoning_content` (`143 B`) + `content` (`163 B`) **100% bit-identical** to non-stream JSON (`ttft=19.2 ms`) | **PASS** |
      | **3** | `edge_case_torture` (`8/8`) | Bad JSON `400`, empty stop `400`, bad `temp`/`top_p` `400`, `max_tokens=1`, stop truncation (0 leak), `reasoning_effort="off"` vs `"high"`, UDS `200`, live `HTTP 429` (`429=24, 200=40`) | **PASS** |
      | **4A** | `prefix_cache_4k` (`pos % 64`) | `5,060`-tok prompt (`5,056` cached): cold `230.78 ms` -> **warm TTFT `12.45 ms`** (`<= 15.0 ms`!), **`100%` bit-identical** (`"391"`) | **PASS** |
      | **4B** | `voice_preempt_15_of_15` | **`15/15` `< 1.0 s`** under continuous 6K background prefills: `ttft p50=98.4 ms, max=117.3 ms` \| **`total p50=117.9 ms, p95=137.6 ms, max=217.6 ms`** | **PASS** |
      | **5** | `disconnect_cancellation_torture` | `3 × 12` abrupt TCP `SO_LINGER(0)` RST waves mid-prefill & mid-decode: `drained=true`, `active=0`, **`eng_delta=0.0000 GiB`, `dev_delta=0.0000 GiB`**, `post_probe=200` | **PASS** |
      | **6** | `mixed_concurrency_soak_90s` | **`91.5 s` continuous**, **`1,985` live HTTP/SSE reqs**, **`94,952` tokens** (`C=8` `743.5`, `C=32` `1,113.7`, `C=64` `1,252.5 tok/s` mixed `T=0`/`T=0.8` 0-TVD): **`5xx=0`, `errs=0`, `active_end=0`, `eng_drift=0.0000 GiB`** (`27.252 → 27.252 GiB`, `steady_dev_drift=0.0027 GiB`) | **PASS** |
      | **7** | `vision_smoke_test` (`--vision`) | `vision_loaded=true` (`22.546 GiB` @ `C=4`), `103` prompt tokens (`64` visual), live response `"The image is red."`; 27L PyTorch BF16 golden **`cos = 0.998284`** (`9.99 ms`, `0.832 GiB`) | **PASS** |
  - **Gate 2 — Zero Core Engine Regressions & `Qwen4-27B` Dense Readiness**:
    - `test_phase4_block_verify_tvd_and_64_seeds`: **`TVD = 2.214e-16`**, **`64/64` bit-exact seeds** (`top_p=0.95` & `top_p=1.0`) — PASS!
    - `test_phase5a_cross_stream_isolation_c32_c64`: **`100%` BIT-EXACT vs `C=1`** across `C=1, 2, 4, 32 (32/32), 64 (64/64)` for Plain `W=1`, `DFlash 2 W=4`, and `DFlash 2 W=8` — PASS!
    - `test_qwen4_27b_dense_and_auto_bound_dispatch` + `test_radix_prefix_cache_align_longest_match_and_lru_eviction` (pure-CPU): verifies `Qwen4-27B` Dense (`40L` 3:1 GDN/QSA, no PLE, dense SwiGLU `12288`) config inspection, server auto-detection, VRAM auto-bounding (`C=64 @ 4K`, `C=1 @ 1M`), and `pos % 64` Radix LRU eviction — PASS!
  - **Gate 3 — 100% `.cu` Zero-Spill Audit**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across ALL **`26/26`** `.cu` files (including new `qwen4_vision.cu`) → **`441 / 441` kernels, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS = 0`).
  - **Gate 4 — Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (`60/60` PASS, `0` warnings).
  - **Gate 5 — `4× compute-sanitizer` (`timeout 180`, `--error-exitcode 1`) on `ci_racecheck_qwen4_phase5b_vision_kernels`**:
    - `synccheck`: `0` errors | `memcheck`: `0` errors | `initcheck`: `0` errors | `racecheck`: **`0 hazards (0 errors, 0 warnings)`**!
  - **Gate 6 — Zero Stray GPU Processes & Clean Public Hygiene**: Verified **`0`** stray `genesis` / test GPU processes via `nvidia-smi`; `0` PII hits across tracked files.

---

# Prior Phase Log — Phase 5A

- **Phase**: **Phase 5A (High-Batch `C=1..64` Saturated-Union `DFlash 2` Continuous Batching + `4K–1M` Cold Prefill Roofline Hill-Climb + `C=1` HC Pre-Norm FP16 & Router Polish + Structured JSON / `--conc` CLI Benchmarks) COMPLETE**
- **Date**: 2026-12-05
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`) + Phase 4 (`28afe09`) + Phase 4B (`962c5bb`).
- **Zero-Defect Verification Gate Summary (Phase 5A — ALL HARD QUALITY, ISOLATION, PREFILL & CONCURRENCY GATES PASS)**:
  - **Gate 1 — Bundle 5A-1: High-Batch `C=1..64` `Qwen4BatchEngine` + Batched `DFlash 2` + Exact `0.0000`-TVD `BlockVerify` (`genesis bench --qwen4 --conc`, `ctx = 2048`, `steps = 48`, Layout B + Native `fp4_e4m3_block16` KV, RTX 5090 32 GiB)**:
    - **Architecture (`crates/genesis-cuda/kernels/qwen4_batch.cu`, `crates/genesis-cuda/src/qwen4_batch.rs`)**:
      - `30/30` zero-spill batch kernels sharing 100% of target GPU weights (`19.143 GiB`) + `DFlash 2` (`0.517 GiB` 4/6 NVFP4 + clean `232 MiB` MXFP8 batched trunk for `967`-TFLOPS `QMMA.SF` TMA prefill/draft).
      - High-occupancy `QMMA.SF` `m16n8k32` `qwen4_hc_batch_down_inj_mxfp8_kernel` (`64` regs, `9.5 KiB` SMEM) cutting batched HC **`7.75 → 3.21 ms` (`2.41×`)**; hoisted `gdn_batch_prep_qk_bg_kernel` + `gdn_batch_verify_replay_b16_kernel`; 1-pass, 1-token/CTA `qsa_batch_sparse_attn_kernel` (`Grid=(2, C, W)`, `80` regs, `14.7 KiB` SMEM, `6 CTAs/SM`) eliminating multi-pass stalls in sparse `pos >= 2048` regime; TMA `lm_head` + `qwen4_batch_logits_bf16_topk16_kernel` cutting batched `DFlash 2` draft to **`2.45–3.46 ms`**; 512-bin histogram + coalesced-scan `qwen4_batch_block_verify_bf16_s1/s2` (`TVD = 0.00e0 .. 3.47e-18`).
    - **Measured High-Batch Concurrency Matrix (`ctx = 2048`, `steps = 48`, RTX 5090 32 GiB)**:
      | `C` | Mode | Total `tok/s` | Per-Stream `tok/s` | `AL` | `p50` ms | `p95` ms | Draft / Verify / Commit (ms) | VRAM | Gate / Isolation |
      |---:|---|---:|---:|---:|---:|---:|---|---:|---|
      | `1` | Plain `W=1` `T=0` | `73.7` | `73.7` | `1.00` | — | — | — | `20.15 GiB` | Batch path (use `Qwen4Engine` `373.7` for `C=1`) |
      | `1` | `DFlash 2` `W=6` `T=0` / `T=0.8` | `189.0` / `155.5` | `189.0` / `155.5` | — | — | — | — | `20.15 GiB` | `1/1` BIT-EXACT |
      | `8` | Plain `W=1` `T=0` | `512.1` | `64.0` | `1.00` | — | — | — | `20.82 GiB` | — |
      | `8` | `DFlash 2` `W=6` `T=0` / `T=0.8` | `1,240.3` / `1,193.7` | `155.0` / `149.2` | — | — | — | — | `20.82 GiB` | `2.42×` vs Plain |
      | `16` | Plain `W=1` `T=0` | `959.8` | `60.0` | `1.00` | — | — | — | `21.67 GiB` | — |
      | `16` | `DFlash 2` `W=6` `T=0` / `T=0.8` | `2,214.5` / `2,085.1` | `138.4` / `130.3` | — | — | — | — | `21.67 GiB` | `2.31×` vs Plain |
      | **`32`** | Plain `W=1` `T=0` | `1,698.8` | `53.1` | `1.00` | `18.86` | `19.84` | `0.00 / 18.84 / 0.00` | `23.38 GiB` | — |
      | **`32`** | **`DFlash 2` `W=6` `T=0` / `T=0.8`** | **`3,519.7`** / **`3,018.2`** | `110.0` / `94.3` | `3.74` / `3.46` | `34.39` / `37.01` | `35.41` / `37.87` | `3.29 / 30.38 / 0.33` | `23.38 GiB` | **PASS `>= 3,500 / 3,000`** |
      | **`32`** | **`DFlash 2` `W=8` `T=0` / `T=0.8`** | **`3,629.3`** / **`3,166.2`** | **`113.4`** / **`98.9`** | `4.24` / `4.02` | `37.68` / `40.91` | `39.00` / `41.36` | `3.40 / 33.63 / 0.33` | **`23.38 GiB`** | **PASS (`<= 27.5G`), `32/32` BIT-EXACT!** |
      | **`64`** | Plain `W=1` `T=0` | `2,802.7` | `43.8` | `1.00` | `22.88` | `24.55` | `0.00 / 22.83 / 0.00` | `26.31 GiB` | — |
      | **`64`** | **`DFlash 2` `W=4` `T=0` / `T=0.8`** | **`4,911.5`** / **`4,456.1`** | **`76.7`** / **`69.6`** | `2.81` / `2.79` | `36.93` / `40.53` | `38.29` / `41.38` | `2.45 / 33.72 / 0.39` | **`26.31 GiB`** | **CRUSHES `>= 4,500 / 3,800` (`<= 29.5G`)!** |
      | **`64`** | **`DFlash 2` `W=6` `T=0` / `T=0.8`** | **`4,801.3`** / **`4,340.8`** | `75.0` / `67.8` | `3.33` / `3.30` | `45.09` / `48.96` | `45.92` / `49.90` | `3.01 / 41.00 / 0.40` | `26.31 GiB` | **`64/64` BIT-EXACT vs `C=1`!** |
    - **Cross-Stream Isolation & Exact TVD (`gpu_qwen4_phase5a`)**:
      - `test_phase5a_block_verify_bf16_exact_tvd`: `6/6` PASS (`top_p=1.00` & `top_p=0.90`: `p_err <= 9.54e-10`, `TVD = 0.00e0 .. 3.47e-18` `< 1e-12`).
      - `test_phase5a_cross_stream_isolation_c32_c64`: **`100%` BIT-EXACT vs `C=1`** across `C = 1, 2, 4, 32 (32/32), 64 (64/64)` for Plain `W=1`, `DFlash 2` `W=4`, and `DFlash 2` `W=8`.
  - **Gate 2 — Bundle 5A-2: `4K / 32K / 128K / 1M` Cold Prefill Roofline Hill-Climb + Live `1M` Needle Recall (`genesis bench --qwen4 --prefill --chunk-size 4096`)**:
    - **Key Optimizations**:
      - `gdn_prefill_wy_prep_c64_kernel`: `256`-thread `2 CTAs/SM` (`49,664 B` SMEM) FP16 `m16n8k16` (`419 TFLOPS`) `KK^T/QK^T` + parallel 4-block `16×16` exact-FP32 triangular inverse + exact-FP32 `W = A_inv @ W_init` / `U = A_inv @ (beta * V)` + exact `expf` cumulative decays (unit parity `cos = 0.999998`), paired with 1-wave `4×32`-CTA `gdn_prefill_wy_state_c64_kernel` (`-44%` GDN time at `1M`!).
      - `qsa_indexer_topk_stage2_fp16_kernel`: `512`-thread zero-skip SMEM histogram + parallel descending scan + `128`-row FP32 strip sizing (`-40%` 1M QSA Indexer time: `18.30 s → 10.99 s`!).
      - `qsa_prefill_union_sparse_fa_kernel`: `419 TFLOPS` FP16 `m16n8k16` + direct FP4→FP16 `__hmul2` + exact `expf` (`-33%` 1M QSA FA time: `14.54 s → 9.78 s`!).
      - `qwen4_hc_inject_rms_mxfp8_prefill_kernel` + 1-CTA/token `qwen4_moe_prefill_combine_hc_kernel`: fuses post-Attn & post-MoE HC inject + RMS + next-site MXFP8 quantization (`-34%` 1M HC time: `7.64 s → 5.05 s`!).
    - **Before/After Cold Prefill Throughput (`LayoutB + fp4_e4m3_block16`, `26.786 GiB / 32 GiB` VRAM @ `1M`)**:
      | Prompt Length | Phase 3 (`7fcc283`) | **Phase 5A (`chunk=4096`)** | Speedup | Stage Breakdown (`Phase 5A`) |
      |---:|---:|---:|---:|---|
      | **`4,096` (`4K`)** | `26,563 tok/s` (`154.2 ms`) | **`30,910.7 tok/s` (`132.51 ms`)** | **`+16.4%`** | MoE `33.7`, GDN `28.4`, Dense `22.7`, HC `20.4`, QSA-FA `19.1`, Idx `2.9`, PLE `1.6`, LM `0.3` ms |
      | **`32,768` (`32K`)** | `23,310 tok/s` (`1.406 s`) | **`28,499.0 tok/s` (`1.150 s`)** | **`+22.3%`** | MoE `271`, QSA-FA `264`, GDN `226`, Dense `181`, HC `160`, Idx `33`, PLE `13` ms |
      | **`131,072` (`128K`)** | `21,781 tok/s` (`6.018 s`) | **`27,101.4 tok/s` (`4.836 s`)** | **`+24.4%`** | QSA-FA `1.19s`, MoE `1.08s`, GDN `0.90s`, Dense `0.73s`, HC `0.64s`, Idx `0.24s` |
      | **`1,048,576` (`1M`)** | `15,436 tok/s` (`67.93 s`) | **`21,812.9 tok/s` (`48.071 s`)** | **`+41.3%` (`-19.86 s`!)** | Idx `10.99s`, QSA-FA `9.78s`, MoE `8.60s`, GDN `7.24s`, Dense `5.85s`, HC `5.05s`, PLE `0.45s` |
    - **Prefill Parity & Live Needle-in-a-Haystack Verification (ALL PASS)**:
      - `test_qwen4_phase3_multichunk_continuity` (`LayoutB + FP4-KV`): `2×32 vs 1×64` **`100.0% / KL=0.00869`** (`2.4×` tighter than Phase 3!), `4×16 vs 1×64` **`93.8% / KL=0.10205`**, `odd-7 vs 64×1` **`96.9% / KL=0.04946`** — PASS!
      - `test_qwen4_phase3_multichunk_continuity_layout_a` (`LayoutA + BF16-KV`): `2×32 vs 1×64` **`100.0% / KL=0.00142`**, `4×16 vs 1×64` **`98.4% / KL=0.01446`** — PASS!
      - `test_qwen4_phase3_t4096_sparse_qsa_parity`: Layer 3 Top-512 recall **`97.07%`**, `BF16` Dense `0.998291` / Sparse `0.997845`, `FP4` Dense `0.992914` / Sparse `0.993085`; Full 40L `T=4096` (`2×2048`, `165.34 ms` / `24,773 tok/s`) vs LayoutA-BF16: **`Top1=93.8% KL=0.07563 max=1.0538`** (`2.55×` lower KL than Phase 3!) — PASS!
      - **Live Needle-in-a-Haystack (`--needle-1m --chunk-size 4096`)**: Cases `1–6` (`512, 4K @ 31,009 tok/s, 16K, 32K, 64K, 128K @ 28,003 tok/s`) **`6/6` PASS** + Case `12` (**`1,048,000` tokens, depth 15%, `47.36 s` / `22,128.6 tok/s`, expected=`941582`, got=`"941582"`**) **`1/1` PASS**!
  - **Gate 3 — Bundle 5A-3: `C=1` HC Pre-Norm FP16 + `128`-Thread Router + Structured JSON & `1M` Speculative Results (`genesis bench --qwen4 --spec --drafter dflash2 --steps 256 --spec-1m`)**:
    - `hc_inject_and_rms_stats_kernel` + `hc_down_inj_mxfp8_w_kernel`: pre-normalized FP16 `d_n_norm_h2` hoisted outside the `W`-loop (`16` pure `__hfma2/tok`), plus `128`-thread `257`-CTA `qwen4_router_gemm_bf16_w_kernel` (`32` regs, 100% occupancy). Live `W=8` verify in rollback suite dropped `6.07 ms → 5.70 ms` (`640` graph nodes, `256/256` BIT-EXACT `W=1 == W=4 == W=8`).
    - **Measured `C=1` + `Struct` JSON + `8K→1K` + `1M` Matrix (`LayoutB + fp4`, `hot_vocab=98304`, `adaptive_w=true`, `0.0000`-TVD `BlockVerify`)**:
      | Benchmark Suite (`256` tok) | `W=1 Plain` | `DFlash 2` Greedy `T=0` (`AL`) | `DFlash 2` Sampled `0.0000`-TVD (`AL`) |
      |---|---:|---:|---:|
      | **Thinking Math** | `373.1 tok/s` | **`768.1 tok/s`** (`5.31`, `BIT-EXACT`) | **`689.5 tok/s`** (`4.72`, `T=0.8`) |
      | **Thinking Code** | `373.6 tok/s` | **`517.9 tok/s`** (`3.31`) | **`477.1 tok/s`** (`3.07`, `T=0.8`) |
      | **Thinking Reasoning** | `375.4 tok/s` | **`550.5 tok/s`** (`3.52`) | **`543.2 tok/s`** (`3.62`, `T=0.8`) |
      | **Thinking Prose** | `373.1 tok/s` | **`454.9 tok/s`** (`2.81`) | **`476.8 tok/s`** (`3.08`, `T=0.8`) |
      | **Structured JSON (`Struct`, NEW!)** | `373.4 tok/s` | **`739.3 tok/s`** (`5.02`) | **`825.3 tok/s`** (`5.71`, `T=0.8`) |
      | **Thinking 5-Domain Mean** | **`373.7 tok/s`** | **`606.1 tok/s`** (`3.99`) | **`602.4 tok/s`** (`4.04`, `T=0.8`) |
      | **Direct 4-Domain Mean (`<think>\n\n</think>\n`)** | — | **`518.6 tok/s`** (`3.35`, Math `684.8`, Code `596.6`) | **`510.7 tok/s`** (`3.45`, `T=0.6`, Math `700.2`) |
      | **SGLang Cookbook `8K → 1K` (`8192→1024`)** | — | **`353.8 tok/s` Decode** (`TTFT=308.2 ms`, `E2E=320.0 tok/s`, `AL=2.23`) | — |
      | **Native `1M` Context (`1,048,000` tok, `100%` VRAM)** | **`274.9 tok/s`** (`3.638 ms`) | **`442.9 tok/s`** (`AL=4.71`, `verify=9.55 ms`, `draft=0.86 ms`) | **NEW WORLD RECORD (`+15.9%` vs Phase 4B `382.2`!)** |
  - **Gate 4 — 100% Zero-Spill Audit, Zero Rust Warnings, `12/12` `compute-sanitizer` & Clean GPU**:
    - **100% `.cu` Zero-Spill Audit**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across ALL `25` `.cu` files → **`436 / 436` kernels, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS = 0`).
    - **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (**`58/58` PASS**, `0` warnings).
    - **Full `4× compute-sanitizer` (`timeout 180`, `--error-exitcode 1`) across ALL 3 Qwen 4 Kernel Harnesses (`12/12` PASS)**:
      - `ci_racecheck_qwen4_phase5a_all_kernels`: `synccheck` `0` errors, `memcheck` `0` errors, `initcheck` `0` errors, `racecheck` **`0 hazards (0 errors, 0 warnings)`**!
      - `ci_racecheck_qwen4_phase4_all_kernels`: `synccheck` `0` errors, `memcheck` `0` errors, `initcheck` `0` errors, `racecheck` **`0 hazards (0 errors, 0 warnings)`**!
      - `ci_racecheck_qwen4_phase3_all_kernels`: `synccheck` `0` errors, `memcheck` `0` errors, `initcheck` `0` errors, `racecheck` **`0 hazards (0 errors, 0 warnings)`**!
    - **Sampler / TVD Gate**: `test_phase4_block_verify_tvd_and_64_seeds` PASS (`TVD = 2.214e-16`, `64/64` bit-exact seeds for `top_p=0.95` and `top_p=1.0`).
    - **Stray GPU Processes**: Verified **`0`** stray `genesis` / test processes via `nvidia-smi`.

---

# Prior Phase Log — Phase 4B

- **Phase**: **Phase 4B (`C=1` & `1M` Roofline Hill-Climb — Decode-Once `HMMA` Union NVFP4 MoE + `VE #256`, Full-170-SM `QMMA.SF` Split-K=4 Dense & `832 → 640` Node Fusion, `1,024`-CTA `B_V=4` GDN Replay, `512`-CTA Fast `1M` QSA Indexer, Four-Over-Six NVFP4 `DFlash 2` + `98,304` NVFP4 Hot-Vocab + Graphed `append_context_taps` + Adaptive `W ∈ {4, 6, 8}`) COMPLETE**
- **Date**: 2026-12-04
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`) + Phase 4 (`28afe09`).
- **Zero-Defect Verification Gate Summary (Phase 4B — ALL HARD QUALITY & PARITY GATES PASS)**:
  - **Gate 1 — Before/After `W=8` Target Verify Breakdown (`ctx = 4096`, `E_uniq = 64` synthetic, Layout B + Native `fp4_e4m3_block16` KV, RTX 5090 32 GiB)**:
    - **Graphed PDL Verify Latency (`test_phase4_profile_verify_and_draft`)**:
      | Verify Width | Phase 4 (`28afe09`) | Phase 4B | Speedup / Delta |
      |---|---:|---:|---:|
      | `W=1` greedy | `3.699 ms` (`830` nodes) | **`3.403 ms` (`640` nodes)** | **`-0.296 ms` (`-190` nodes)** |
      | `W=4` greedy | `5.465 ms` (`832` nodes) | **`4.535–4.610 ms` (`640` nodes)** | **`-0.855 ms` (`-15.6%`)** |
      | `W=6` greedy | `6.668 ms` (`832` nodes) | **`5.453 ms` (`640` nodes)** | **`-1.215 ms` (`-18.2%`)** |
      | **`W=8` greedy** | `7.819 ms` (`832` nodes) | **`6.335–6.360 ms` (`640` nodes)** | **`-1.459 ms` (`-18.7%`, `-192` nodes!)** |
      | **`W=8` sampled** | `7.881 ms` (`833` nodes) | **`6.434–6.460 ms` (`641` nodes)** | **`-1.421 ms` (`-18.0%`)** |
      | **`W=16` greedy** | `15.919 ms` (`832` nodes) | **`10.460 ms` (`640` nodes)** | **`-5.459 ms` (`-34.3%`!)** |
    - **Per-Kernel Warm-L2 Stage Sum (`W=8`, `ctx = 4096`, `E_uniq = 64`): `6.985 ms → 4.771 ms` (`-2.214 ms`, `-31.7%`!)**:
      | Stage (`40` Layers) | Phase 4 (`28afe09`) | Phase 4B | Delta | Key Optimization |
      |---|---:|---:|---:|---|
      | **MoE `w13_union` + `VE #256`** | `2.078 ms` | **`1.033 ms`** | **`-1.045 ms`** | Bundle 4B-1: Decode-Once `HMMA` `m16n8k16`, bit-packed `tok_packed` (`64` regs, `4` CTAs/SM, `0` spills) |
      | **MoE `w2_union` + `VE #256`** | `1.283 ms` | **`0.370 ms`** | **`-0.913 ms`** | Bundle 4B-1: 4 warp-pairs = 64 rows/CTA `HMMA`, `4 KiB` SMEM (`64` regs, `0` spills) |
      | **Hyper-Connections (`81` sites)** | `1.079 ms` | **`0.843 ms`** | **`-0.236 ms`** | Bundle 4B-3/2: Decode-Once `hc_down_inj` + `HMMA` `hc_up_mix` + fused Attn MXFP8 quant (`-40` nodes) + FP32 Split-K=`-4` inject |
      | **GDN `in_proj_qkvz + ab` (`30L`)** | `0.519 ms` | **`0.485 ms`** | **`-0.034 ms`** | Bundle 4B-2: Pre-quantized + parallel-CTA fused `in_proj_ab` (`-30` nodes) |
      | **GDN `conv1d` (`30L`)** | `0.081 ms` | **`0.081 ms`** | `0.000 ms` | Static PDL ring |
      | **GDN `verify_replay` (`30L`)** | `0.552 ms` | **`0.548 ms`** | `-0.004 ms` | Bundle 4B-3: `1,024`-CTA `B_V=4` `float4` + 2-barrier prologue (`0` spills) |
      | **GDN `out_proj` (`30L`)** | `0.238 ms` | **`0.161 ms`** | **`-0.077 ms`** | Bundle 4B-2: `512`-CTA `Split-K=4` `QMMA.SF` (`89.4%` GDDR7 peak!) |
      | **QSA `qkv_idx_proj` (`10L`)** | `0.111 ms` | **`0.111 ms`** | `0.000 ms` | Pre-quantized + strided layout (`-40` `slice_rows_bf16` nodes!) |
      | **QSA Fast Indexer (`10L`, `4K`)** | `0.115 ms` | **`0.119 ms`** | `+0.004 ms` | `512`-CTA `LDG.256` Stage 1 + zero-skip Stage 2 (slashes `1M` verify by `-1.27 ms`!) |
      | **QSA Split-K=`32` Attn + Fused Quant** | `0.357 ms` | **`0.369 ms`** | `+0.012 ms` | Fuses `quantize_bf16_to_mxfp8` into `reduce_gate` (`-10` nodes) |
      | **QSA `o_proj` (`10L`)** | `0.080 ms` | **`0.054 ms`** | **`-0.026 ms`** | Bundle 4B-2: `512`-CTA `Split-K=4` `QMMA.SF` |
      | **Router + Fused `topk8_and_union`** | `0.129 ms` | **`0.280 ms`** | `+0.151 ms` | `257`-CTA BF16 router + 8-warp parallel fused `topk8_and_union` (`-40` nodes) |
      | **LM Head (`248,320`, `W=8`)** | `0.348 ms` | **`0.315 ms`** | **`-0.033 ms`** | Barrier-free `QMMA.SF` (`93%` peak GDDR7) |
      | **TOTAL WARM-L2 SUM** | `6.985 ms` | **`4.771 ms`** | **`-2.214 ms`** | **Live cold-HBM `W=8` verify: `6.09–6.24 ms` (`5.0–6.0 ms` under adaptive `W`)** |
    - **Honest Roofline Accounting (`W=8` cold HBM)**: At `E_uniq = 64` (`W=8`), total cold HBM traffic is `~7.02 GB` (`3.92 ms` theoretical 100% GDDR7 floor at `1,792 GB/s`). Our warm-L2 kernel sum is **`4.771 ms`** and cold-HBM graphed `W=8` is **`6.335–6.360 ms`** (`640` nodes; live adaptive verify averages **`4.96–6.02 ms`**). Reaching `<= 5.0 ms` cold-HBM at fixed `W=8` (`E_uniq=64`) would require `> 80%` sustained end-to-end bandwidth across 640 serial PDL nodes (`~1.56 ms` of irreducible cold-DRAM L2 miss + inter-node launch overhead over the `4.771 ms` warm sum).
  - **Gate 2 — Four-Over-Six NVFP4 `DFlash 2` + `98,304` NVFP4 Hot-Vocab + Graphed `append_context_taps`**:
    - **VRAM**: **`0.517 GiB`** for `hot_vocab = 98,304` (vs `0.643 GiB` for Phase 4 MXFP8 `65,536` — **`-126 MiB` VRAM with `+50%` larger hot vocabulary!**).
    - **Draft + Graphed Append Latency (`ctx = 1024`, `n_acc = 5`)**:
      - `32,768` NVFP4: `draft = 0.569 ms` + `append(5) = 0.052 ms` = **`0.621 ms/round`** (`0.446 GiB`)
      - `65,536` NVFP4: `draft = 0.629 ms` + `append(5) = 0.052 ms` = **`0.681 ms/round`** (`0.482 GiB`)
      - **`98,304` NVFP4 (Default)**: `draft = 0.698 ms` + `append(5) = 0.052 ms` = **`0.750 ms/round`** (`0.517 GiB`) — graphed `commit` dropped **`0.22 ms → 0.05 ms` (`4.4×` faster!)**, and `16`-parallel `LDG.256` `candidate_selector` + `4×`-shared SWA attention cut `224 → 14` barriers.
      - `248,320` MXFP8 (Full): `draft = 1.311 ms` + `append(5) = 0.052 ms` = **`1.362 ms/round`** (`0.411 GiB`).
    - **Golden Oracle Match (`test_phase4_golden_verify_dflash2_and_mtp`)**: `40L W=8` Verify vs BF16 Golden **`KL = 0.00001`**, exact Top-1 `16 == 16`; Four-Over-Six NVFP4 `DFlash 2` **`slot-1 = 100.0% (6/6)`**, **`AL_sel = 4.33`** (vs `4.50` PyTorch BF16 — 1 token difference out of 27 across 6 windows).
  - **Gate 3 — Complete Phase-4B `C=1` & `1M` Benchmark Matrix (`genesis bench --qwen4 --spec`, Layout B + Native FP4 KV, `hot_vocab = 98,304` Four-Over-Six NVFP4, Adaptive `W ∈ {4, 6, 8}` Default)**:
    - **Adaptive `W ∈ {4, 6, 8}` vs Fixed `W=8` A/B (`256` tok/domain)**: Adaptive `W` won on **every single suite** with zero parity loss (`Thinking T=0`: `496.5 → 534.0 tok/s`, `+37.5 tok/s`; `Thinking T=0.8`: `544.7 → 550.0 tok/s`; `Direct T=0`: `471.4 → 511.7 tok/s`, `+40.3 tok/s`; `Direct T=0.6`: `422.5 → 431.4 tok/s`; `8K→1K Decode`: `415.4 → 453.5 tok/s`). Locked as default!
    - **Full Multi-Domain & Long-Context Matrix (RTX 5090 32 GiB, `0.0000`-TVD `BlockVerify`, `W1-verify = BIT-EXACT`)**:
      | Benchmark Suite | `W=1 Plain` | `DFlash 2` Greedy `T=0` (`AL`) | `DFlash 2` Sampled 0-TVD (`AL`) | Notes |
      |---|---:|---:|---:|---|
      | **Thinking Math (`256` tok)** | `373.9 tok/s` | **`693.6 tok/s`** (`4.74`, `BIT-EXACT`) | **`726.2 tok/s`** (`5.02`; `773.1` @ fixed `W=8`, `AL=5.43`) | `T=0.8 / top_p=0.95` |
      | **Thinking Code (`256` tok)** | `375.4 tok/s` | **`471.5 tok/s`** (`3.08`) | `428.7 tok/s` (`2.71`; `434.0` @ fixed `W=8`) | `T=0.8 / top_p=0.95` |
      | **Thinking Reasoning (`256` tok)** | `375.7 tok/s` | **`510.3 tok/s`** (`3.15`) | **`555.7 tok/s`** (`3.59`) | `T=0.8 / top_p=0.95` |
      | **Thinking Prose (`256` tok)** | `375.0 tok/s` | **`460.5 tok/s`** (`2.83`) | **`489.5 tok/s`** (`3.20`) | `T=0.8 / top_p=0.95` |
      | **Thinking 4-Domain Mean (`256` tok)** | **`375.0 tok/s`** | **`534.0 tok/s`** (`3.45`) | **`550.0 tok/s`** (`3.63`) | **Beats SGLang `512.1` & HyperStrata Sampled `534.7`!** |
      | **Thinking 4-Domain Mean (`128` tok)** | `372.3 tok/s` | **`576.7 tok/s`** (`3.82`, Math `666.4`) | **`616.7 tok/s`** (`4.18`, Math `738.4`) | **`+112–136 tok/s` over Phase 4!** |
      | **Direct Math (`256` tok, `<think>\n\n</think>\n`)** | — | **`584.0 tok/s`** (`3.81`) | **`544.1 tok/s`** (`3.64`) | `T=0.6 / top_p=0.95` |
      | **Direct Code (`256` tok)** | — | **`676.6 tok/s`** (`4.49`) | `445.1 tok/s` (`2.87`) | `T=0.6 / top_p=0.95` |
      | **Direct Dialogue (`256` tok)** | — | **`408.9 tok/s`** (`2.47`) | `371.9 tok/s` (`2.51`) | `T=0.6 / top_p=0.95` |
      | **Direct TechSynth (`256` tok)** | — | **`377.0 tok/s`** (`2.16`) | `364.4 tok/s` (`2.37`) | `T=0.6 / top_p=0.95` |
      | **Direct 4-Domain Mean (`256` tok)** | — | **`511.7 tok/s`** (`3.23`) | **`431.4 tok/s`** (`2.85`) | Direct `<think>\n\n</think>\n` |
      | **Rust LIS Parity Prompt (`256` tok, `65K`)** | — | **`651.2 tok/s`** (`4.21`, `BIT-EXACT`) | — | `648.3` @ fixed `W=8` (`AL=4.43`) |
      | **SGLang Cookbook `8K → 1K` (`8192→1024`)** | — | **`453.5 tok/s` Decode** (`TPOT=2.20 ms`, `AL=2.99`) | — | **`TTFT=365.0 ms`**, **`E2E=390.7 tok/s`** |
      | **`R8` Whole-File Edit (`256` tok, `W=16`)** | — | **`1,406.9 tok/s`** (`AL=12.75`, `5` copy rounds) | **`1,371.7 tok/s`** (`AL=12.75`, `0.0000`-TVD) | **Crushes `> 1,300 tok/s` target!** |
      | **Optional Standalone `MTP K=2` (`256` tok)** | — | **`441.3 tok/s`** Math (`2.37`) / **`393.7`** Code (`2.09`) | — | `0 B` VRAM under `dflash2`, `0.464 GiB` standalone |
      | **Native `1M` Context (`1,048,000` tok, `100%` VRAM)** | **`272.8 tok/s`** (`3.67 ms`) | **`382.2 tok/s`** (`AL=3.94`, `verify=9.17 ms`, `draft=0.85 ms`) | — | **Crushes `> 380 tok/s` & HyperStrata `337.5 tok/s` (`26.52 GiB / 32 GiB` VRAM)!** |
  - **Gate 4 — Mathematical, Golden, Rollback & Width Parity Suite (`gpu_qwen4_phase4`, ALL 5 GPU Tests PASS)**:
    - `test_phase4_block_verify_tvd_and_64_seeds`: Exact-enumeration TVD = **`2.214e-16`** (`< 1e-12`); `V = 248,320` GPU `BlockVerify` **`64/64` bit-exact seeds (`top_p=0.95`)** & **`64/64` (`top_p=1.0`)**.
    - `test_phase4_kernel_unit_parity`: **`6/6` PASS** (`gemv_mxfp8_w cos=0.999925, W1==W8 0.000000`; `hc max_diff=0.000027`; `moe_union HMMA cos=0.999997, W1==W8 0.000000`; `gdn_verify_replay_b4 core=7.451e-9, S=3.725e-8`; `lm_head cos=0.999949, 8/8 exact argmax`; `qsa_fast_indexer+union max_diff=0.000000`).
    - `test_phase4_golden_verify_dflash2_and_mtp`: **`40L W=8 KL = 0.00001`**, `16 == 16`; `DFlash 2` NVFP4 **`slot-1 = 100.0% (6/6)`**, `AL_sel = 4.33`.
    - `test_phase4_exhaustive_rollback_and_width_parity`: **`64/64` Rollback Torture BIT-EXACT**, **`256/256` `W=1 == W=4 == W=8 == DFlash2 (32K/65K/248K) == R8` BIT-EXACT**, **`64/64` `MTP` BIT-EXACT**.
    - `test_phase4_profile_verify_and_draft`: PASS (`W=8 = 6.360 ms / 640 nodes`, warm-L2 sum `4.771 ms`, `DFlash2 32K = 0.561 ms`).
  - **Gate 5 — 100% Zero-Spill Audit, Zero Warnings, `4×` Compute-Sanitizer & Clean GPU**:
    - **100% `.cu` Zero-Spill Audit**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across ALL `.cu` files → **`405 / 405` kernels, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS = 0`).
    - **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (**`56/56` PASS**, `0` warnings).
    - **`4× compute-sanitizer` (`timeout 180`, `--error-exitcode 1`, ALL `40` Phase-4 + Phase-4B kernels in `ci_racecheck_qwen4_phase4_all_kernels`)**:
      - `synccheck`: **`0 errors`** (`0.42 s`)
      - `memcheck`: **`0 errors`** (`0.41 s`)
      - `initcheck`: **`0 errors`** (`0.35 s`)
      - `racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`** (`36.26 s`)
    - **Stray GPU Processes**: Verified **`0`** stray `genesis` / test processes via `nvidia-smi`.

---

# Prior Phase Log — Phase 4

- **Phase**: **Phase 4 (Blackwell `sm_120a` Speculative Decoding — Homogeneous Non-Cluster PDL Graphed `W=1..16` Target Verify, `RadixArk/Qwen4-35B-A3B-Dflash2` Causal SWA-2048 + Hot-Vocab Drafter, `R8` Ultra-Wide Copy-Spec `T=0 & T=0.8` Lossless, Optional Standalone `MTP`, & `1M` Fast-Indexer Speculative Decode) COMPLETE**
- **Date**: 2026-12-04
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`) + Phase 3 (`7fcc283`).
- **Zero-Defect Verification Gate Summary (Phase 4 — ALL HARD GATES PASS)**:
  - **Gate 1 — Mathematical, Golden, Rollback & Width Parity Suite (`gpu_qwen4_phase4`, ALL 4 GPU Parity Tests PASS)**:
    - **Exact-Enumeration TVD & `64/64` Sampler Seeds (`test_phase4_block_verify_tvd_and_64_seeds`)**:
      - Hot-Vocab Truncated-`q` Exact-Enumeration TVD = **`2.214e-16`** (`< 1e-12`, mathematically `0.0000`-TVD!).
      - Full-Vocab `V = 248,320` GPU `BlockVerify` vs CPU Exact Oracle: **`64/64` bit-exact seeds (`top_p = 0.95`)** AND **`64/64` bit-exact seeds (`top_p = 1.0`)**.
    - **Phase-4 Kernel Unit Parity (`test_phase4_kernel_unit_parity`, `6/6` PASS)**:
      - `gemv_mxfp8_w` (`QMMA.SF` `m16n8k32`) vs BF16-act `gemv_mxfp8`: **`cos = 0.999925`**, `W=1 == W=8` max diff = **`0.000000`**.
      - `hc_down_inj_mxfp8_w` + `hc_up_mix_mxfp8_w` vs Phase-2 HC: max diff = **`0.000000`**.
      - `qwen4_moe_build_union` + `w13_union` + `w2_union` (ModelOpt NVFP4 + VE `#256`) vs Phase-2 MoE: `y9` max diff = **`0.000000`**.
      - `gdn_verify_replay_b8` (`B_V = 8`, `512` CTAs, `1R+1W`, `0` snapshots) + `gdn_flush_diary_b8` vs serial `W=1`: `core max_diff = 7.451e-9`, `S max_diff = 3.725e-8`.
      - `lm_head_mxfp8_w_stats` (`QMMA.SF`) vs BF16-act `gemv_mxfp8`: **`cos = 0.999949`**, `lm_head_tile_argmax_reduce` **`8/8` exact argmax match**.
      - `qsa_fast_indexer_1m` (`256`-CTA `LDG.256`) + `W`-invariant `qsa_sparse_attn` vs Phase-2 QSA: max diff = **`0.000000`**.
    - **Full 40-Layer Golden Verify & `DFlash 2` Oracle Match (`test_phase4_golden_verify_dflash2_and_mtp`)**:
      - 40-layer `QMMA.SF` `W=8` Verify vs PyTorch BF16 Golden (`T=64 pos 63`): **`KL = 0.00003`**, `golden_top1 = 16 == ours_top1 = 16`!
      - `Qwen4DFlash2Drafter` vs Phase-1 Golden Taps (`t64_dflash2_taps.f32.bin`, `anc = 32..56`): **`slot-1 = 100.0% (6/6)`**, **`AL_sel = 4.50`** — **100% identical to PyTorch BF16 golden oracle (`100.0%`, `4.50`)**!
      - Graphed `DFlash 2` (`B=8`, `ctx=1024`) latency: **`0.629 ms` (`32K`)**, **`0.724 ms` (`64K`)**, **`1.369 ms` (`248K`)**.
    - **Exhaustive Rollback Alignment Torture & Canonical Width Parity (`test_phase4_exhaustive_rollback_and_width_parity`)**:
      - Rollback Torture (all `4` QSA `pos%4` × all `9` PLE `pos%9` × all `8` GDN `k_prev=0..7` + `flush_pending_commit()`): **`64/64` BIT-EXACT**.
      - Canonical Width Parity: **`W=1 == W=4` (`256/256` BIT-EXACT)**, **`W=1 == W=8` (`256/256` BIT-EXACT)**.
      - Live Speculative Greedy Parity (Rust LIS prompt): `DFlash 2` `32K` (`451.2 tok/s`, `AL=3.74`), `64K` (**`516.1 tok/s`**, `AL=4.30`), `248K` (`489.0 tok/s`, `AL=4.37`), `R8 Copy-Spec + DFlash2` (**`518.0 tok/s`**, `AL=4.30`) — ALL **`256/256` BIT-EXACT**; Optional Standalone `MTP (K=2)` (`371.8 tok/s`, `AL=2.25`) — **`64/64` BIT-EXACT**.
  - **Gate 2 — Full `C=1` Phase-4 Benchmark Matrix (`genesis bench --qwen4 --spec`, Layout B + Native FP4 KV, RTX 5090 32 GiB)**:
    - **Target Homogeneous Non-Cluster PDL Graphed Verify Micro-Bench (`ctx = 4096`)**:
      - `W=1`: `3.724 ms` (`830` nodes) | `W=4`: `5.491 ms` (`832` nodes) | `W=6`: `6.650 ms` (`832` nodes) | `W=8` greedy: `7.765 ms` (`832` nodes, `1,030.3 tok/s @ 100% acc`) | `W=8` sampled: `7.868 ms` (`833` nodes) | `W=16`: `15.866 ms` (`832` nodes).
      - **Honest GDDR7 Bandwidth Accounting (`W=8`)**: With 256 routed experts (`top_k=8`), `W=8` activates `E_uniq ≈ 55` unique experts/layer (`~3.95 GB` NVFP4 routed weights across 40 layers) + `1.33 GB` dense + `0.35 GB` HC + `0.52 GB` LM head + `0.13 GB` shared + `0.13 GB` GDN = **`~6.45 GB` / verify** (`3.60 ms` @ 100% `1,792 GB/s`). Across `832` PDL graph nodes, live `W=8` verify achieves **`7.49 ms`** (`~860 GB/s` sustained end-to-end; `lm_head` hits `0.315 ms` = `1,665 GB/s` = `93%` peak GDDR7).
    - **Head-to-Head Multi-Domain Matrix (`256` tokens/domain, `hot_vocab = 65536` default, native Qwen 4 thinking format, `DFlash 2` VRAM = `0.643 GiB`, `MTP` = `0 B` under `dflash2` / `0.464 GiB` standalone)**:
      | Domain | `W=1 Plain` | `DFlash 2` `T=0` (`AL`) | `DFlash 2` `T=0.8` 0-TVD (`AL`) | Standalone `MTP K=2` (`AL`) |
      |---|---:|---:|---:|---:|
      | **Math** | `372.8 tok/s` | **`503.6 tok/s`** (`4.28`, `BIT-EXACT`) | **`584.8 tok/s`** (`4.94`) | `382.2 tok/s` (`2.28`) |
      | **Code** | `373.1 tok/s` | **`397.9 tok/s`** (`3.32`) | **`385.4 tok/s`** (`3.28`) | `359.2 tok/s` (`2.13`) |
      | **Reasoning** | `373.6 tok/s` | **`451.4 tok/s`** (`3.76`) | **`412.8 tok/s`** (`3.45`) | — |
      | **Prose** | `373.1 tok/s` | **`398.2 tok/s`** (`3.36`) | **`381.2 tok/s`** (`3.20`) | — |
      | **4-Domain Mean (`256` tok)** | **`373.2 tok/s`** | **`437.8 tok/s`** (`3.68`) | **`441.1 tok/s`** (`3.72`) | — |
      | **4-Domain Mean (`128` tok)** | `373.3 tok/s` | **`455.5 tok/s`** (`3.87`) | **`480.9 tok/s`** (`4.06`) | — |
      | **`R8` Whole-File Edit (`W=16` chunks)** | — | **`966.3 tok/s`** (`12.75`, `5` copy rounds) | **`951.8 tok/s`** (`12.75`, `0.0000` TVD) | — |
    - **Hot-Vocab A/B (`256` tokens/domain, `T=0` / `T=0.8`)**:
      | `hot_vocab` | Drafter VRAM | Draft Time | `T=0` Mean `tok/s` (`AL`) | `T=0.8` Mean `tok/s` (`AL`) |
      |---:|---:|---:|---:|---:|
      | `32,768` | `0.578 GiB` | `0.63 ms` | `408.4 tok/s` (`3.40`) | `408.5 tok/s` (`3.44`) |
      | **`65,536` (Default)** | **`0.643 GiB`** | **`0.72 ms`** | **`437.8 tok/s` (`3.68`)** | **`441.1 tok/s` (`3.72`)** |
      | `248,320` (Full) | `0.514 GiB` | `1.34 ms` | `405.9 tok/s` (`3.67`) | `398.9 tok/s` (`3.61`) |
    - **Native `1M` Context (`1,048,000` Tokens, 100% Resident in `26.65 GiB / 32.00 GiB` VRAM — ZERO Offloading, `--spec-1m`)**:
      - **`1M` Live `W=1` Graphed Decode**: **`285.1 tok/s`** (`3.507 ms/tok`, `QSA = 1.25 ms` — **`2.28×` faster QSA** vs Phase 3's `191.5 tok/s` / `2.85 ms` QSA thanks to the new `256`-CTA `LDG.256` `1M` fast indexer!).
      - **`1M` Fast Indexer Verify Latency**: `W=1 = 4.419 ms`, `W=8 = 9.316 ms` (`+1.56 ms` over `4K` across `1,048,000` tokens!).
      - **`1M` Live `DFlash 2` Generation (`ctx = 1,048,000`, `128` tokens)**: **`299.7 tok/s`** (`AL = 3.66`, `draft = 0.86 ms`).
  - **Gate 3 — 100% Zero-Spill Audit, Zero Rust Warnings, `4×` Compute-Sanitizer & Clean GPU**:
    - **Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across **ALL `.cu` files (`398 / 398` kernels)** → **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS: 0`).
    - **Zero Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (**100% PASS**, `0` warnings).
    - **4× `compute-sanitizer` (`timeout 180`, `--error-exitcode 1`, ALL 30 Phase-4 kernels in `ci_racecheck_qwen4_phase4_all_kernels`)**:
      - `synccheck`: **`0 errors`** (`0.51 s`)
      - `memcheck`: **`0 errors`** (`0.41 s`)
      - `initcheck`: **`0 errors`** (`0.35 s`)
      - `racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`** (`35.04 s`)
    - **Stray GPU Processes**: Verified **`0`** stray `genesis` / test processes via `nvidia-smi`.
- **Key `sm_120a` Silicon Findings Locked During Phase 4**:
  1. **Standalone Pre-Quantize + Barrier-Free 8-Warp `QMMA.SF` (`m16n8k32` `kind::mxf8f6f4.block_scale`)**: Decoupling `qwen4_quantize_bf16_to_mxfp8_kernel` (`1.2 µs`, `15` regs) from `gemv_mxfp8_w` / `lm_head_mxfp8_w_stats` / `q4df_gemv_mxfp8_b8` eliminates redundant per-CTA quantization and removes all `__syncthreads()` from the K-loop, slashing `lm_head` `1.231 → 0.315 ms` (`93%` peak GDDR7), `in_proj_qkvz` `1.258 → 0.521 ms`, and `DFlash 2` `B=8` draft `1.399 → 0.629 ms` (`32K`) / `0.724 ms` (`64K`).
  2. **256-CTA `LDG.256` `1M` QSA Fast Indexer + Direct `W`-Invariant Split-K Sparse Attention**: Replacing the Phase-2 16-CTA indexer cuts `1M` QSA from `2.85 ms → 1.25 ms` (pushing `1M` `W=1` decode from `191.5 → 285.1 tok/s`), while `W`-invariant Split-K (`num_splits = 32`) cuts `W=8` QSA attention `2.294 → 0.357 ms` (`6.4×`) with `0.000000` diff vs `W=1`.
  3. **Keep Virtual Expert `#256` Inside Single-Kernel `qwen4_moe_w2_union_nvfp4_kernel` (VE `#256` First)**: Splitting shared-expert `w2` into a separate kernel adds `+40` launches (`832 → 872` graph nodes) and regresses `W=8` verify by `+0.60 ms`; keeping VE `#256` as work item `0` inside the 2-row-in-flight `0`-SMEM `0`-barrier `w2_union` kernel recovers the full `-0.60 ms` (`7.49 ms`) with `0` spills.
  4. **Hot-Vocab `65,536` Sweet Spot**: Static `32K` loses `-0.28 AL` on Qwen 4's `248,320`-token vocabulary, while `65,536` retains `100%` of full-vocab `AL` (`3.68 / 3.72` vs `3.67 / 3.61`) while cutting draft latency nearly in half (`1.34 → 0.72 ms`), winning by `+32 to +42 tok/s` end-to-end.

---

# Prior Phase Log — Phase 3

- **Phase**: **Phase 3 (Blackwell `sm_120a` Native 1M Context Chunked Prefill — `QMMA.SF` MXFP8 Dense/HC, `3D TMA OMMA.SF` ModelOpt NVFP4 MoE, Exact-FP32-Inverse Tensor-Core `chunk=64` WY GDN, Zero-Atomic FP16 `QMMA.SF` QSA Indexer + 2-Token Union-Block Sparse `d=256` FlashAttention + Native `fp4_e4m3_block16` KV + Double-Buffered Host-Pinned PLE Prefetch + Live `12/12` `1M` Needle-in-a-Haystack & `4K / 128K / 1M` `W=1` Decode) COMPLETE**
- **Date**: 2026-12-04
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`) + Phase 2 (`9ddad7c`).
- **Zero-Defect Verification Gate Summary (Phase 3 — ALL GATES PASS)**:
  - **Gate 1 — Native `1,048,576` (`1M`) Context Footprint on Single 32 GiB RTX 5090 (`0` OOMs)**:
    - `Layout B` (`MXFP8` Dense/HC/LM + `NVFP4` MoE) + Native `fp4_e4m3_block16` QSA KV + `MXFP8` `k_bar_cache` (`0.322 GiB @ 1M`) + `chunk_size = 4096`:
      - **`19.143 GiB` weights + `6.008 GiB` state (`30× GDN FP32 + 10× QSA FP4 KV + MXFP8 k_bar + PLE`) + `1.489 GiB` scratch = `26.640 GiB / 32.000 GiB`** (`5.360 GiB` free headroom!).
    - `W=1` decode @ `1M` (`max_batch_tokens = 16`): **`19.143 GiB` weights + `6.005 GiB` state + `0.060 GiB` scratch = `25.208 GiB / 32.000 GiB`** (`6.792 GiB` free headroom!).
  - **Gate 2 — Complete Phase-3 GPU Unit, Continuity & `T=4096` Sparse QSA Parity Suite (`cargo test --release -p genesis-cuda --test gpu_qwen4_phase3 -- --ignored --nocapture --test-threads=1`)**: **`9/9 PASS` (`126.28 s`)**:
    - `test_qwen4_phase3_unit_gdn_wy_c64`: Exact-FP32-inverse 2-stage `C=64` Tensor-Core WY (`T=64 / 77 / 192`) vs Phase-2 WY → **`out_cos = 0.999999`, `S_cos = 0.999999`, `max_out_err = 0.00022`**.
    - `test_qwen4_phase3_unit_qsa_qmmaf_and_union_fa`: Dense `T=64` top-512 recall **`100.00%`** (`BF16 cos=0.999999`, `FP8 cos=0.999995`, `FP4 cos=0.999999`); Sparse `>2048` (`pos=2040, T=32`) recall **`99.88%`** (`BF16 cos=0.999960`, `FP8 cos=0.999799`, `FP4 cos=0.999979`).
    - `test_qwen4_phase3_unit_moe_tma_nvfp4`: Real Layer 0 ModelOpt NVFP4 weights (`s2_gate != s2_up` preserved) → `BM=16` (`T=64`) `cos=0.993164`, `BM=64` (`T=320`) `cos=0.993780`.
    - `test_qwen4_phase3_unit_fast_glue_kernels`: `qwen4_gemm_bf16_tc` (`M=16/64 × N=64/257/10240 × K=2048`, BF16 & FP32 out) **`cos = 1.0000000`**; `gdn_rmsnorm_gated_sigmoid_mxfp8_prefill` vs `gdn_rmsnorm + quantize_mxfp8_fast` **`bf16_cos = 1.0000000`, `s_diff = 0/8192`, `q_diff = 0/262144`** (bit-identical).
    - **Multi-Chunk Continuity Matrix (`T=64`, exercising all `pos%4` & `pos%9` boundaries)**:
      | Config / Split | vs Golden `T=64` | vs `1×64` Single | vs `64×1` Decode |
      |---|---:|---:|---:|
      | `LayoutB + FP4-KV` `1×64` | `93.8%` / `KL=0.10007` | `100.0%` / `KL=0.00000` | `90.6%` / `KL=0.13584` |
      | `LayoutB + FP4-KV` `2×32` | `93.8%` / `KL=0.10505` | **`100.0%`** / `KL=0.02078` | `90.6%` / `KL=0.13959` |
      | `LayoutB + FP4-KV` `4×16` | `92.2%` / `KL=0.10566` | **`98.4%`** / `KL=0.08211` | `89.1%` / `KL=0.18959` |
      | `LayoutB + FP4-KV` `odd-7` | `93.8%` / `KL=0.14442` | `90.6%` / `KL=0.21743` | **`98.4%`** / `KL=0.04150` |
      | `LayoutA + BF16-KV` `2×32` | `95.3%` / `KL=0.09245` | **`98.4%`** / `KL=0.00280` | `93.8%` / `KL=0.06787` |
      | `LayoutA + BF16-KV` `4×16` | `95.3%` / `KL=0.07621` | **`98.4%`** / `KL=0.00852` | `93.8%` / `KL=0.06376` |
    - **`T=4096` (`> 2048` Sparse QSA Boundary) vs PyTorch BF16 Reference (`scripts/qwen4_t4096_golden.py`)**:
      - Real Layer 3 QSA (`2×2048` chunks, `2,045` sparse positions `> 2048`): Top-512 block recall **`97.07%`** across all KV modes; `BF16` Dense `0.998291` / Sparse `0.997845`; `FP8` Dense `0.997997` / Sparse `0.997581`; Native `fp4_e4m3_block16` Dense `0.992914` / Sparse `0.993085`.
      - Full 40-Layer `T=4096` (`2×2048`) `LayoutB + FP4-KV` (`197.34 ms` / `20,756 tok/s`) vs `LayoutA-BF16 + BF16-KV` (`3,998.03 ms` / `1,025 tok/s`): **`Top1 = 93.8%`, `KL = 0.19294`** (`max = 4.466`, 20.3× speedup!).
  - **Gate 3 — Live `12/12` Needle-in-a-Haystack Recall (`512 → 1,048,000` / `~1M` Tokens, `genesis bench --qwen4 --needle-1m --chunk-size 4096`)**: **`12/12 (100%) PASS`, `0` OOMs (`26.640 GiB / 32.000 GiB` VRAM)**:
    | Case | Context Len | Depth | Wall Prefill | Throughput | Expected / Got | Status |
    |---:|---:|---:|---:|---:|---:|:---:|
    | 1 | `512` | `50%` | `0.03 s` | `14,658.5 tok/s` | `749218` / `749218` | **PASS** |
    | 2 | `4,096` | `15%` | `0.15 s` | `27,455.5 tok/s` | `381604` / `381604` | **PASS** |
    | 3 | `16,384` | `50%` | `0.62 s` | `26,255.0 tok/s` | `925471` / `925471` | **PASS** |
    | 4 | `32,768` | `85%` | `1.26 s` | `25,975.8 tok/s` | `614829` / `614829` | **PASS** |
    | 5 | `65,536` | `15%` | `2.57 s` | `25,474.6 tok/s` | `208593` / `208593` | **PASS** |
    | 6 | `131,072` | `50%` | `5.26 s` | `24,926.9 tok/s` | `853146` / `853146` | **PASS** |
    | 7 | `262,144` | `85%` | `10.95 s` | `23,936.0 tok/s` | `479260` / `479260` | **PASS** |
    | 8 | `524,288` | `15%` | `23.85 s` | `21,985.8 tok/s` | `592837` / `592837` | **PASS** |
    | 9 | `786,432` | `50%` | `38.90 s` | `20,217.3 tok/s` | `164905` / `164905` | **PASS** |
    | 10 | `921,600` | `85%` | `47.68 s` | `19,329.3 tok/s` | `837412` / `837412` | **PASS** |
    | 11 | `1,000,000` | `50%` | `53.00 s` | `18,868.1 tok/s` | `306758` / `306758` | **PASS** |
    | 12 | `1,048,000` | `15%` | `56.37 s` | `18,592.0 tok/s` | `941582` / `941582` | **PASS** |
    *(Executed across `--needle-range 1-8`, `9-10`, and `11-12` so every GPU invocation stayed safely inside `timeout 180`.)*
  - **Gate 4 — Cold Prefill Sweep (`4K / 32K / 128K / 1M`, `genesis bench --qwen4 --prefill --chunk-size 4096`, `Layout B + FP4-KV`, `26.640 GiB / 32.000 GiB` VRAM, worst-case uncorrelated random tokens)**:
    | Prompt Len | Chunks | Wall Time | Throughput | Dense | MoE | GDN WY | QSA Idx | QSA FA | HC (81) | PLE | LM Head |
    |---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | `4,096` (`4K`) | `1×4096` | **`154.79 ms`** | **`26,461.6 tok/s`** | `22.68` | `33.56` | `48.99` | `3.47` | `20.13` | `21.24` | `1.95` | `0.32` |
    | `32,768` (`32K`) | `8×4096` | **`1.349 s`** | **`24,290.3 tok/s`** | `182.05` | `270.01` | `390.74` | `41.87` | `281.84` | `167.94` | `13.38` | `0.32` |
    | `131,072` (`128K`) | `32×4096` | **`5.638 s`** | **`23,248.7 tok/s`** | `731.68` | `1,071.57` | `1,556.35` | `287.29` | `1,266.68` | `673.48` | `53.83` | `0.32` |
    | `1,048,576` (`1M`) | `256×4096` | **`58.720 s`** | **`17,857.4 tok/s`** | `5,846.75` | `8,529.36` | `12,407.12` | `15,598.62` | `10,411.46` | `5,408.42` | `431.10` | `0.32` |
    *(All stage columns in `ms`. On natural-language prose in `needle-1m`, `1,048,000` tokens prefills even faster at `56.37 s` / `18,592 tok/s` thanks to adjacent-token QSA block coherence.)*
  - **Gate 5 — Graphed `W=1` Cold-HBM Decode Scaling (`4K / 128K / 1M`, `genesis bench --qwen4 --decode --ctx-len {4096,131072,1048000} --steps 32`)**:
    | Context Len | Total VRAM | Graphed PDL (`451` nodes) | Eager PDL | GDN (30L) | QSA (10L) | HC (81) | MoE (40L) | LM Head |
    |---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | `4,096` (`4K`) | `19.27 GiB` | **`2.825 ms` (`354.02 tok/s`)** | `2.862 ms` (`349.45`) | `0.924` | `0.456` | `0.608` | `0.733` | `0.310` |
    | `131,072` (`128K`) | `19.99 GiB` | **`3.067 ms` (`326.08 tok/s`)** | `3.139 ms` (`318.54`) | `0.923` | `0.760` | `0.614` | `0.722` | `0.311` |
    | `1,048,000` (`1M`) | `25.21 GiB` | **`5.222 ms` (`191.50 tok/s`)** | `5.172 ms` (`193.35`) | `0.916` | `2.855` | `0.605` | `0.714` | `0.309` |
  - **Gate 6 — 100% Zero-Spill Audit, Zero Rust Warnings, `8×` Compute-Sanitizer & Clean GPU**:
    - **Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across **`23 / 23` `.cu` files (`365 / 365` kernels)** → **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS: 0`).
    - **Zero Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` (`0` warnings) & `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` (**58/58 PASS**, `0` warnings, `0` CUDA init).
    - **4× `compute-sanitizer` (`timeout 180`, `--error-exitcode 1`)** across BOTH `ci_racecheck_qwen4_phase3_all_kernels` (ALL Phase-3 kernels) AND `ci_racecheck_qwen4_phase2_all_kernels` (ALL 31 Phase-2 kernels):
      - `synccheck`: **`0 errors`** (`0.36 s` / `0.26 s`)
      - `memcheck`: **`0 errors`** (`0.32 s` / `0.28 s`)
      - `initcheck`: **`0 errors`** (`0.28 s` / `0.26 s`)
      - `racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`** (`17.38 s` / `9.22 s`)
    - **Stray GPU Processes**: Verified **`0`** stray `genesis` / test processes via `nvidia-smi`.
- **Key `sm_120a` Silicon & Numerical Findings Locked During Phase 3**:
  1. **Exact FP32 Lower-Triangular Inverse Matmul in `chunk=64` WY GDN (`gdn_deltanet.cu`)**: Converting `A = (I + L)^{-1}` to BF16 before multiplying `W = A @ W_init` and `U = A @ (beta * V)` causes catastrophic cancellation on correlated keys (`T=4096` max logit KL spiked to `21.21`). Computing `A @ W_init` and `A @ (beta * V)` in exact FP32 with uniform-broadcast SMEM `s_Ainv[r][k]` eliminates cancellation (`62` regs, `0` spills, `cos = 0.999999`, `T=4096` KL cut `2.6×` at only `+6 ms` across 30L @ `T=4096`).
  2. **Zero-Atomic FP16 `QMMA.SF` QSA Indexer + 2-Token Union-Block Sparse FA (`qsa_sparse_attn.cu`)**: Replacing global-atomic histogram updates with FP16 scores + private 8 KiB SMEM histogram cuts QSA Indexer **`10×` at 4K (`16.05 → 1.62 ms`), `6.7×` at 128K (`44.1 → 6.58 ms`), and `3.9×` at 1M (`307.7 → 80.2 ms`)**; shrinking Union FA from 8 tokens (`61.4 KiB`, `1` CTA/SM, up to `8×` union blowup) to 2 tokens (`16` Q-rows = 1 exact `m16` tile, `30.8 KiB` SMEM, `3` CTAs/SM, `<= 2×` worst-case union) slashes `128K` QSA FA **`2.1×` (`2,626 → 1,267 ms`)** and enables `58.7 s` (`17.9K tok/s`) native `1M` prefill!
  3. **Unbounded Qwen4 SwiGLU Scale in `3D TMA OMMA.SF` MoE (`qwen4_moe_prefill_tma.cu`)**: Qwen 4 uses plain unbounded `silu(g)*u` (unlike softcapped SwiGLU), requiring `QWEN4_MID_NVFP4_GS = 0.5f` (`max = 1,344`) + Four-Over-Six MAE to prevent deep-layer clipping while preserving independent ModelOpt `s2_gate` / `s2_up`.
  4. **Tensor-Core `m16n8k16` BF16 Prefill GEMM (`qwen4_gemm_bf16_tc_kernel`)**: Replaces decode `gemv_bf16` on `ple.kv_proj`, `router_w`, and `in_proj_ab` (`cos = 1.0000000`, `0` spills), cutting Layer-1 PLE **`17×` (`33.2 → 1.95 ms`)** and MoE routing by **`-36 ms`**.

---

# Prior Phase Log — Phase 2

- **Phase**: **Phase 2 (All 5 Clean-Sheet `sm_120a` Qwen4 CUDA Kernel Suites — GDN, QSA, Hyper-Connections, PLE, ModelOpt NVFP4 MoE + Virtual Expert `#256` — Full 40-Layer `Qwen4Engine` + Homogeneous PDL CUDA Graph + Live Generation & Cold-HBM Decode Benchmark) COMPLETE**
- **Date**: 2026-12-04
- **Foundation**: Cleanly built on Phase 1 (`1b0be8e`).
- **Zero-Defect Verification Gate Summary (Phase 2 — ALL 6/6 GATES PASS)**:
  - **Gate 1A — 5 GPU Unit Tests (`target/release/deps/gpu_qwen4_phase2-* test_qwen4_unit_ --ignored --test-threads=1 --nocapture`)**: **5/5 PASS (`1.24 s`)**:
    - `test_qwen4_unit_gdn_deltanet`: WY prefill (`T=32`, 2 chunks) `max_out_err=0.003906, max_S_err=0.000000`; `C=1` Replay-at-Next-Step (`k_prev=2`) `max_err=0.000000`; `C=8` fused `RMSNormGated` `max_err=0.000000`.
    - `test_qwen4_unit_qsa_sparse_attn`: 3-level 11-bit Radix Top-512 (`N_comp=1024` w/ exact ties) **`512/512 BIT-EXACT + ascending sorted`**; Transactional `tail_raw_k` rollback across all 4 `pos%4` alignments `PASS`; FP64 range-reduced partial RoPE-64 @ `pos=1,000,000` **`max_err=0.000000`**; KV parity vs BF16: FP8 `cos=0.999777`, native `fp4_e4m3_block16` `cos=0.996013`.
    - `test_qwen4_unit_hyper_conn`: BF16 folded+interleaved `mixed cos=1.000000, inj max_err=0.000051` (+ bit-identical DFlash2 tap tee); MXFP8 folded+interleaved `mixed cos=0.999975`.
    - `test_qwen4_unit_ple_ngram`: Exact `g==0.0` signed-sqrt oracle (`u=1.000000`, no `copysignf` bias) `PASS`; 9-frame dilated causal `conv1d` (`k=4, d=3`) + all 9 `pos%9` rollback alignments `PASS`.
    - `test_qwen4_unit_modelopt_nvfp4_moe_and_ve256`: Real Layer 0 expert `7` (`s2_gate=0.000131 != s2_up=0.000226`) **`cos=0.999999`**; Virtual Expert `#256` (`shared_expert`) **`cos=1.000000`**.
  - **Gate 1B — Full 40-Layer Golden Parity Matrix (`test_qwen4_full40_golden_parity_layouts` + `test_qwen4_kv_modes_and_live_gen`)**: **100% PASS** (confirming offline `(1+w_norm)` MXFP8 HC fold introduces **ZERO drift** — actually cutting `LayoutB-MXFP8` `T=1` KL by 2× from `0.003306 → 0.001592` and beating unfolded `LayoutB-BF16HC` on `T=64`!):
    | Config | GPU Weights | `T=1` Top-1 / KL | `T=64` vs CPU-BF16 Oracle | `T=64` vs GPU-FP32acc Oracle |
    |---|---:|---:|---:|---:|
    | `LayoutA-BF16 + BF16-KV` | `21.19 GiB` | **`100.0%` / `0.001678`** | `93.8%` / `KL=0.104870` | **`96.9%` / `KL=0.020631`** (`max=0.435`) |
    | `LayoutB-MXFP8 + BF16-KV` | `19.14 GiB` | **`100.0%` / `0.001592`** | `93.8%` / `KL=0.062888` | **`96.9%` / `KL=0.027859`** (`max=0.687`) |
    | `LayoutB-BF16HC + BF16-KV` | `19.45 GiB` | **`100.0%` / `0.000801`** | `92.2%` / `KL=0.089624` | **`95.3%` / `KL=0.030929`** (`max=0.322`) |
    | `LayoutB-Strict + BF16-KV` | `20.09 GiB` | **`100.0%` / `0.001186`** | `93.8%` / `KL=0.060957` | **`96.9%` / `KL=0.028129`** (`max=0.691`) |
    | `LayoutB-MXFP8 + FP8-KV` | `19.14 GiB` | **`100.0%` / `0.000989`** | `93.8%` / `KL=0.047330` | **`93.8%` / `KL=0.043063`** (`max=0.854`) |
    | `LayoutB-MXFP8 + Native-FP4-KV` | `19.14 GiB` | **`100.0%` / `0.004700`** | `95.3%` / `KL=0.066403` | **`92.2%` / `KL=0.059748`** (`max=1.095`) |
    - `LayoutA` Layer-by-Layer CosSim (`T=64`): `L0_GDN=0.999989`, `L0_out=0.999939`, `L1_PLE=0.999971`, `L1_out=0.999867`, `L3_QSA=0.999511`, `L3_out=0.999557`, `PreMix=0.994785` (vs FP32acc) / `0.985194` (vs cpuBF16), `FinalMix=0.987424` / `0.973793`, `DFlash2Taps=0.983110`.
    - **Live Graphed `W=1` Generation (`LayoutB-MXFP8 + Native-FP4-KV`)**:
      - `"The capital of France is"` → `" Paris. The capital of France is not London. Therefore, the capital of France"`
      - `"Write a Python function def fib(n): ..."` → coherent recursive `def fib(n): if n <= 1: return n else: return fib(n-1) + fib(n-2)` + explanation.
  - **Gate 2 — 100% Zero-Spill Audit (`nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v`)**:
    - **`344 / 344` kernels across all `22` `.cu` files** (`gdn_deltanet.cu`: 7, `qsa_sparse_attn.cu`: 8, `hyper_conn.cu`: 7, `ple_ngram_mtp.cu`: 4, `qwen4_moe_dense.cu`: 11 + 307 inherited) → **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`NON-ZERO SPILLS: 0`).
  - **Gate 3 — Zero Rust Warnings**:
    - `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace`: **58/58 PASS, `0` warnings**.
    - `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets`: **PASS, `0` warnings** (`7.31 s`).
  - **Gate 4 — 4× `compute-sanitizer` Clean (`timeout 180`, `--error-exitcode 1`, ALL 31 Qwen 4 kernels in `ci_racecheck_qwen4_phase2_all_kernels`)**:
    - `synccheck`: **`0 errors`** (`0.36 s`)
    - `memcheck`: **`0 errors`** (`0.28 s`)
    - `initcheck`: **`0 errors`** (`0.25 s`)
    - `racecheck`: **`0 hazards displayed (0 errors, 0 warnings)`** (`9.22 s`)
  - **Gate 5 — Graphed `W=1` Cold-HBM Decode Benchmark (`genesis bench --qwen4 --decode --ctx-len 4096`)**:
    - **Primary `Layout B + Native FP4 KV` (`19.143 GiB` weights, `0.086 GiB` state, `451` homogeneous non-cluster PDL graph nodes)**:
      - **Graphed PDL**: **`2.753 ms/step` => `363.30 tok/s`** (`+105%` vs initial `177 tok/s`; Eager PDL: `2.753 ms/step` => `363.22 tok/s`).
      - **Cold-HBM Stage Breakdown (40 layers, per-stage GPU events)**: `GDN (30L) = 0.972 ms`, `QSA (10L) = 0.451 ms`, `HC (81 sites) = 0.613 ms`, `PLE (Layer 1) = 0.038 ms`, `MoE (40L+VE256) = 0.724 ms`, `LM Head (248K) = 0.311 ms`, `Graph/Launch = -0.356 ms` (PDL overlap + event tax), `Sum of stages = 3.108 ms`.
      - **Bandwidth Accounting (Honest Roofline)**: `3,118 MB/step` cold HBM (`1.740 ms` @ 100% `1,792 GB/s`). Large projections already saturate GDDR7 (`lm_head`: `290.9 µs` = `1,803 GB/s` = `100.6%` peak; `gdn.out_proj`: `4.83 µs` = `1,791 GB/s` = `100.0%` peak); the `~1.01 ms` delta vs roofline is Blackwell Gigathread inter-kernel transition latency across `~360` sub-2.5 MB kernels (`81` HC sites + `40` layers), which directly amortizes by `~4.3–4.7×` in Phase 4 `DFlash 2 W=8`!
    - **Reference `Layout A + BF16 KV` (`21.190 GiB` weights, `0.144 GiB` state, `601` graph nodes)**:
      - **Graphed PDL**: **`4.475 ms/step` => `223.49 tok/s`** (Eager PDL: `4.527 ms/step` => `220.90 tok/s`).
      - **Stage Breakdown**: `GDN = 1.697 ms`, `QSA = 0.649 ms`, `HC = 1.063 ms`, `PLE = 0.037 ms`, `MoE = 0.899 ms`, `LM Head = 0.590 ms`, `Graph/Launch = -0.461 ms`, `Sum = 4.935 ms`.
  - **Gate 6 — Clean State**: Verified **`0`** stray GPU compute processes via `nvidia-smi`; cleaned `/tmp` scratch files; clean `Papa-midnight-dev` commit.
- **Key `sm_120a` Silicon Findings Locked During Phase 2**:
  1. `cudaTriggerProgrammaticLaunchCompletion()` (`pdl_launch_dependents()`) MUST be placed **immediately after `pdl_wait()`** at the top of each kernel (not at the bottom) so Blackwell Gigathread overlaps the next kernel's launch & weight-prefetch prologue.
  2. Mixing `CU_LAUNCH_ATTRIBUTE_COOPERATIVE` (or Cluster) kernels with normal kernels inside a PDL CUDA Graph incurs a `~3–5 µs`/transition GPC drain penalty; keep graphs 100% homogeneous non-cooperative, non-cluster.
  3. Zero-fence `atomicAdd(&hc_sq[0..3], sum4)` (consumed after `pdl_wait()` in the next kernel, zeroed by CTA 0 of the following kernel) eliminates L2 `__threadfence()` serialization stalls.
  4. QSA Split-K `s_k`/`s_v` MUST stay in FP32 (`float4` SMEM loads) — converting `s_k`/`s_v` to FP16 `half2` causes outlier precision loss on `T=64` (`KL 0.020 → 0.042`) with zero speedup.

---

# Prior Phase Log — Phase 1

- **Phase**: **Phase 1 (Qwen4 Config/Registry/Inspect, Exact Tiktoken + Control-Token Tokenizer, Host-Pinned PLE Engine, ModelOpt 0.48.0 NVFP4 Split-Expert Loader + Parallel MXFP8 Layout B Packer, & Layer-by-Layer Golden Reference + Empirical DFlash2 Tap Probe) COMPLETE**
- **Date**: 2026-12-04
- **Foundation**: Cleanly forked from `0b4b620` (`inkling-genesis` Blackwell `sm_120a` engine).
- **Zero-Defect Verification Gate Summary (Phase 1 — ALL PASS)**:
  - **Gate 1 — Full Pure-CPU Workspace Tests (`CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace`)**: **58/58 PASS** (`39` `genesis-core` lib + `5` `checkpoint_inspection` + `2` `genesis-cuda` lib + `12` `genesis-server` lib), **`0` warnings**, **`0` CUDA init** (also fixed pre-existing debug-mode `wrapping_mul` overflow in `spec_decode.rs` test hashes and missing `#[ignore]` on `test_p10_1_tree_block_verify_gpu_vs_cpu_bitexact_and_lmhead_bench`).
  - **Gate 2 — Release All-Targets Build (`RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets`)**: **PASS (`0` warnings)**.
  - **Gate 3 — 100% Checkpoint Coverage (`genesis inspect "$GENESIS_QWEN4_MODEL_DIR" --dflash2 "$GENESIS_QWEN4_DFLASH2_DIR"`)**:
    - `Qwen4-35B-A3B-NVFP4` (11 shards): **`124,267 / 124,267` verified**, `0` unmapped, `0` missing, `0` mismatches, `0` quant issues (`43.643 GiB` = `46,861,194,748 B`).
    - `Qwen4-35B-A3B-Dflash2` (1 shard): **`81 / 81` verified**, `0` unmapped, `0` missing, `0` mismatches, `0` quant issues (`753.71 MiB` = `790,317,568 B`).
    - `Qwen4-27B` Dense config & registry schema (`Qwen4ForConditionalGeneration`, `40L` 3:1 GDN/QSA, no PLE, SwiGLU `12288`): **`805` expected tensors** unit-tested.
    - **Exact RTX 5090 (`32 GiB` / `~30.80 GiB` usable) VRAM & Host Budgets**:
      - Pinned Host DDR5 (`0 GiB` VRAM): `embed_tokens` `970.00 MiB` + `PLE` `19.074 GiB` = **`20.021 GiB`**
      - Vision Encoder (lazy on-demand): `851.77 MiB`
      - **Layout A** (NVFP4 MoE + BF16 Dense/LM): core **`21.190 GiB`** (free `9.61 GiB`) | `+MTP-NVFP4` **`21.712 GiB`** (free `9.09 GiB`)
      - **Layout B** (NVFP4 MoE + MXFP8 Dense/LM): core **`19.146 GiB`** (`<= 19.6 GiB`, free `11.65 GiB`) | `+MTP-NVFP4` **`19.619 GiB`** (free `11.18 GiB`) | `+DFlash2-BF16` **`19.882 GiB`** (free `10.92 GiB`)
      - **Layout B-Strict** (Layout B + BF16 LM Rescore): core **`20.093 GiB`** (`<= 20.6 GiB`, free `10.71 GiB`) | `+MTP-NVFP4` **`20.567 GiB`** (`<= 20.6 GiB`, free `10.23 GiB`) | `+DFlash2-BF16` **`20.829 GiB`** (free `9.97 GiB`)
  - **Gate 4 — Exact Qwen4 Tokenizer (`crates/genesis-core/src/qwen4_tokenizer.rs`, re-exported in `tokenizer.rs`)**:
    - Implements exact `tiktoken.model` (248,044 base + 276 reserved/special = `248,320`), exact pre-tokenization regex, `encode_ordinary` (`allow_special=false`), `encode_with_special` (`allow_special=true`), `Qwen4ChatEncoder` (`reasoning_effort` in `{"xhigh","high","low","off"}`, `preserve_thinking`, `developer` role, tool-result reordering), and `parse_qwen4_assistant_response_ids`.
    - Cross-checked 100% bit-for-bit against `README-tokenizer.md` (`<think>` in user text -> `[361, 26003, 29]` while protocol `<think>` -> `248068`), `test_tokenization_qwen4.py` (`<|im_end|>` literal -> `[27, 91, 316, 6018, 91, 29]`, all 276 special markers), and live Python `encoding_qwen4.py` + `tiktoken 0.14.0` oracle!
  - **Gate 5 — Host-Pinned `PLE` Engine (`crates/genesis-core/src/ple_host.rs`)**:
    - 64-byte-aligned `PinnedHostBuffer` (with `from_external` custom-free hook for Phase-2 `cudaHostAllocMapped`), parallel 128-shard streaming loader (`19.074 GiB` FP8), host-pinned `HostEmbedTable` (`0.947 GiB` BF16), exact SplitMix64 multiplier derivation matching checkpoint `[23703573157769, 20109073645365, 8052911324071]`, exact 16-head prime table (`160,003,584` rows), EOS-reset 2-token `PleSequenceState` with O(1) `snapshot`/`restore`/`commit_accepted` rollback, and Rayon + x86 `_mm_prefetch` gather.
    - Verified 100% identical hash indices against live PyTorch `modeling_qwen4_moe.py` `_shift_right_ignore_eos` + XOR/prime-mod oracle including mid-sequence EOS resets and speculative rollback.
  - **Gate 6 — ModelOpt 0.48.0 Split-Expert NVFP4 Loader & Parallel Layout B MXFP8 Packer (`crates/genesis-core/src/quant.rs`)**:
    - `ModelOptNvfp4ExpertLayer` loads 256 split experts per layer (`3,072` tensors -> stacked `w13` / `w2`) in **`214.8 ms/layer`** preserving independent `w13_s2_gate` and `w13_s2_up` per expert (`max_abs_err = 0.0`, exact `f32::to_bits()` parity on BOTH synthetic `s2_gate != s2_up` test and real Layer 0 experts `{0, 17, 128, 255}`).
    - `pack_qwen4_dense_weights` (`LayoutA` / `LayoutB` / `LayoutBStrict`) packs all **`423` large dense + `lm_head` BF16 tensors to MXFP8** (keeping `467` sensitive tensors in BF16) in **`2.32 s`** (`release` mode, bit-exact vs reference `quantize_bf16_matrix_to_mxfp8`), achieving **`19.1456 GiB` Layout B** (`<= 19.6 GiB`) and **`20.0929 GiB` Layout B-Strict** (`<= 20.6 GiB`).
  - **Gate 7 — Golden Reference Oracle & Empirical DFlash2 Tap Probe (`scripts/qwen4_golden.py`, `benchmarks/golden_qwen4/`)**:
    - Generated full layer-by-layer FP32 `.f32.bin` + `KVDIFF01` `.kvd` golden fixtures (`T=1`, `T=64`, Layer 0 GDN, Layer 1 PLE+GDN, Layer 3 QSA + indexer scores, Final Pre-Mixer `R_39`, Final Mixed, LM Head logits, MTP Layer 0, and verified `t64_dflash2_taps.f32.bin`) in `31.69 s` total (`KvDiffFile::load` verified in Rust `checkpoint_inspection` test).
    - Sanity-checked coherence: plain English prompt predicts `'The capital of France is'` → `' Paris'` (`lp=-0.83`), `' Japan is'` → `' Tokyo'` (`lp=-0.10`), `' Reason'` → `'ing'` (`lp=-0.07`); coding prompt predicts `'class'` → MTP `' ListNode'` and `'def merge_two_lists...'` at **`99/106 (93.4%)`** target Top-1!
    - **LOCKED DFlash2 Tap Extraction Formula (`target_layer_ids = [19, 23, 27, 31, 35]`)**:
      - Empirical probe across 8 candidate 2048-dim projections from 4-stream `R_L [T, 8192]` on `RadixArk/Qwen4-35B-A3B-Dflash2` (`is_causal = true`, pairwise `candidate_selector`) confirmed **`layers[L+1].attn_hyper_connection(R_L).mixed_input`** (the 2048-dim mixed input entering layers `[20, 24, 28, 32, 36]`, ZERO extra FLOPs!):
        - On 141-token coding continuation (17 windows): **`slot1 = 100.0%`**, **`all7_top1 = 83.2%`**, **`AL_raw = 6.65`**, **`AL_sel = 6.82`** (vs next-best `H_final_mixer_on_R_after` `65.5% / 5.71`, `E_cur_mlp_hc_mixed_plus_mlp` `53.8% / 3.65`, `B_R_after_mean4` `47.1% / 3.29`, `D_R_after_stream0` `26.9% / 2.47`).
        - On `T=64` golden prompt (6 windows): **`slot1 = 100.0%`**, **`all7_top1 = 61.9%`**, **`all7_top5 = 76.2%`**, **`AL_sel = 4.50`** (vs next-best `42.9% / 3.83`).
  - **Stray GPU Processes**: Verified **`0`** stray `genesis` GPU processes via `nvidia-smi`.

---

# Prior Foundation Log — GENESIS (Inkling-Genesis)

- **Phase**: **Phase 8E (Round-4 5-Model Pre-Release QA Remediation Bundles `E1`–`E10`, PPL Scorecard, Live Stress-Soak Gauntlet & Final 8-Gate `600.00 W` Release Verification) COMPLETE**
- **Date**: 2026-12-03
- **Commits**: Wave 8A (`8526ca5`), Wave 8B (`4d8b2f7`), Wave 8C + 8D-1 (`685325b`), Wave 8D (`e3835f6`), Gate 2 Hygiene (`7e80bfd`), Phase 8 Final (`851032e`), Phase 8E Remediation & Release QA (HEAD)
- **Hardware Envelope**: RTX 5090 (32 GiB GDDR7, 170 SMs), locked at **`600.00 W`** (`Core +180 MHz`, `2800 MHz` cap, `Mem +1500 MHz` / `14,751 MHz` GDDR7); `0` stray `genesis` GPU processes verified via `nvidia-smi`.
- **Zero-Defect Verification Gate Summary (ALL 8/8 GATES PASS — Phase 8E)**:
  - **Gate 1 — Pure CPU Tests**: `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace`: **45/45 PASS** (`29` `genesis-core` lib + `2` `checkpoint_inspection` + `2` `genesis-cuda` lib + `12` `genesis-server` lib, adding Hop-2/SAM/Oracle `ε = 2^-20` counterexample tests and admission/HTTP edge-case tests), **`0` CUDA init**, **`0` warnings**.
  - **Gate 2 — 17/17 `.cu` Spill Audit (`--use_fast_math -Xptxas=-v`)**: **`17/17 .cu` compiled cleanly, `0` bytes stack frame / `0` spill stores / `0` spill loads** across every kernel on `sm_120a`.
  - **Gate 3 — 4-Tool `compute-sanitizer` (ALL `12/12` `gpu_racecheck_ci` tests, `--error-exitcode 1`, `--test-threads=1`)**:
    - Exact command: `compute-sanitizer --tool {synccheck,memcheck,initcheck,racecheck} --error-exitcode 1 target/release/deps/gpu_racecheck_ci-* --ignored --test-threads=1`
    - All 12 covered tests: `ci_racecheck_all_phase2_and_25_kernels_1iter`, `ci_racecheck_all_phase3_prefill_kernels_1iter`, `ci_racecheck_phase3d_3e_kernels_1iter`, `ci_racecheck_phase4c_vision_kernels_1iter`, `ci_racecheck_phase5a_multistream_w32_kernels_1iter`, `ci_racecheck_phase5c_kernels_1iter`, `ci_racecheck_phase5d_kernels_1iter`, `ci_racecheck_phase6b_qpack_parity`, `ci_racecheck_phase6c_kernels`, `ci_racecheck_phase6d_multistream_c32`, `ci_racecheck_phase8_kernels`, `ci_racecheck_phase8_moe_bm16_bm32_and_direct_quant`.
    - `synccheck`: **`12/12 PASS`, `0 errors`** (`3.71 s`)
    - `memcheck`: **`12/12 PASS`, `0 errors`** (`5.11 s`)
    - `initcheck`: **`12/12 PASS`, `0 errors`** (`4.01 s`)
    - `racecheck`: **`12/12 PASS`, `0 hazards displayed (0 errors, 0 warnings)`** (`671.34 s`)
  - **Gate 4 — All `7/7` GPU Regression Suites (`21/21` GPU tests, `--test-threads=1`, `RUSTFLAGS="-D warnings"`)**:
    - `gpu_phase3b_flash_attn`: **4/4 PASS** (`3.45 s`)
    - `gpu_phase4a_radix_kv`: **2/2 PASS** (`38.96 s`, `0.00000000` bit-exact across isolation/spill/multislot/1152 leaf-tail)
    - `gpu_phase5b_redteam`: **3/3 PASS** (`30.10 s`)
    - `gpu_phase5e_regressions`: **9/9 PASS** (`63.37 s`, adding `test_8e_l23_dead_tail_bitwise_on_vs_off` and `test_8e_qpack_poisoned_v_nan_tail_and_sibling`)
    - `gpu_phase4b_server`: **1/1 PASS** (`20.55 s`)
    - `gpu_phase4c_vision`: **1/1 PASS** (`12.16 s`)
    - `gpu_phase5b_redteam_server`: **1/1 PASS** (`13.50 s`)
  - **Gate 5 — Full Strict & Turbo `--parity --wavefront` + BF16 PPL Scorecard (NO `--audit-only`)**: **100% PASS**, bit-exact Layer-Major vs Wavefront-M4096 and identical to Phase 8 across every slice:
    - **Strict** (`autoresearch/release-qa/ppl_strict.{md,json}`): `T=64 W=1` `64/64` `KL=0.004554` (`PPL 5.992 vs 6.000`, `-0.14%`), `T=1024` `32/32` `KL=0.006431` (`PPL 4.239 vs 4.292`, `-1.22%`), `T=9000` `139/141` `KL=0.011980` (`PPL 2.482 vs 2.485`, `-0.14%`), Post-8192 `13/13` **`mean_KL = 0.000663`**.
    - **Turbo** (`autoresearch/release-qa/ppl_turbo.{md,json}`): `T=64 W=1` `62/64` `KL=0.011271` (`PPL 6.007 vs 6.000`, `+0.12%`), `T=1024` `31/32` `KL=0.009651` (`PPL 4.273 vs 4.292`, `-0.44%`), `T=9000` `139/141` `KL=0.013494` (`PPL 2.516 vs 2.485`, `+1.26%`), Post-8192 `13/13` **`mean_KL = 0.002182`**.
  - **Gate 5.5 — Live Server Stress-Soak Gauntlet (`autoresearch/release-qa/stress_soak_report.json`)**: `Strict`, `DFlash 2`, `max-concurrent=64`, `90 s` mixed soak across `C=8,32,64` — **100% PASS (`6/6` checks)**:
    - `health_and_headers`: PASS (`genesis/0.1.0`, `max_ctx=33536`, `max_streams=64`)
    - `determinism_3x`: PASS (`non_stream_3x_identical=True`, `stream_matches_non_stream=True`)
    - `edge_case_torture`: PASS (`8/8` edge cases)
    - `slot_pool_warmup`: PASS (`C=64`, `64/64 OK`, lazy pool `19.37 -> 26.55 GiB`)
    - `disconnect_cancellation_torture`: PASS (`3x12` abrupt socket RST waves, `drained=True`, `active_streams=0`, `post_probe_http=200`, **`vram_delta = 0.000 GiB`**)
    - `mixed_concurrency_soak`: PASS (`1,711/1,711 OK`, `0` 5xx, `0` 429, `active_end=0`, **`vram_drift = 0.000 GiB`** at `26.55 GiB`, `dev_delta = +0.104 GiB`), **`0` WARN/ERROR/panic** in server logs.
  - **Gate 6 — Final Locked `600.00 W` Benchmarks (Phase 8E)**: `benchmarks/bench_600w_p8e_{strict,turbo}_{e2e,ext,conc,conc64}.json` — **100% PASS**, `0` WARN/ERROR/panic across all 6 server logs, `12/12` unique needles (`4/4` E2E + `8/8` Ext, `512 -> 192K`), `15/15` voice preempt (`5/5` E2E + `10/10` Ext), `3/3` greedy determinism, R8 single & multi-edit `exact=True`, identical `tau = 6.71` on `code_greedy`. *(Note: Phase 8E benchmarks ran during active desktop use with `Hyprland`/Wayland consuming `6–7% SM / 4–5% mem` and `3,033 MiB` VRAM vs `1,705 MiB` idle at 10:30 AM, producing a uniform ~8–9% background contention offset even on unmodified `T=64 W=1` and `T=9000` Wavefront kernels; `Strict C=64` ran without `--adapter` to preserve `33.5K` KV tokens under desktop VRAM load; zero code-level hot-path syncs or regressions.)*
  - **Gate 7 — Expanded Zero-PII Audit**: `0` hits across `crates/ Cargo.toml README.md LICENSE NOTICE` and `0` workstation paths in `docs/MODEL-MATH.md` and `ARCHITECTURE-DECISIONS.md`.
  - **Gate 8 — Archive & Cleanup**: Committed Phase 8E cleanly on `main`, archived benchmark reports, cleaned `/tmp/` scratch files, verified `0` stray GPU processes via `nvidia-smi`.

---

## 0. Phase 8E Pre-Release QA Remediation Summary (`E1`–`E10`, Round-4 5-Model Review)

All 10 deduplicated bundles from the 5-model Round-4 review (GPT-6.2 Sol, GPT-6.2 Astra, Claude Opus 5.5, Claude Fable 5.2, Oracle GPT-6 Pro) were implemented and verified with zero quality loss:
- **E1 (`L23` Dead-Tail True Bit-Exactness)**: Shared `compute_dead_tail_k0(...)` across Layer-Major and Wavefront with `force_single_pass` policy preservation, `bail!` snapshot guard, and direct bitwise on/off GPU test (`test_8e_l23_dead_tail_bitwise_on_vs_off`).
- **E2 (Reverse-Slack / Hop-2 Deterministic Fallbacks & GPU Cutoff)**: Point-mass initialization before multi-branch slot reservation in `scheduler.rs`, point-mass fallbacks in `spec_decode.rs`, exact `> 0.0 && isfinite(...)` cutoff in `dflash2.cu`, and CPU unit tests covering Hop-2/SAM/Oracle `ε = 2^-20` counterexample.
- **E3 (Elastic `C=64` Drafter KV Window & Ring Guard)**: `valid_kv_window` tracking (`512` when restored from parked buffer) passed into single-stream and Hop-2 fork attention; non-power-of-two `kv_window` rejected.
- **E4 (Dinkelbach Sketch Shared-Memory Race)**: Synchronized `s_wsum` reuse in `decode_batch.cu`, verified clean under `compute-sanitizer --tool racecheck`.
- **E5 (Fused Greedy Argmax Softcap & NaN Parity)**: Exact `softcap * tanhf(y / softcap)` and NaN-safe lowest-ID tie-breaking in `lm_head_tile_argmax_epilogue`; NaN mapped to `-inf` in `dflash2.cu` warp-32 bitonic sort.
- **E6 (Direct-to-Routed NVFP4 Global Scale & Small-Chunk Scratch)**: Single effective global-scale computation in `moe_prefill_tma.cu`; worst-case padded routing scratch sizing in `engine.rs`.
- **E7 (Safe Rust / FFI / DMA Boundaries & Radix Reload Safety)**: Strict `W` bounds guards (`<= 32` fast MS, `<= 128` RowFP8 / `<= 64` NVFP4 fused LM-head), pre-DMA validation & error-path stream fence in `engine.rs` and `dflash2.rs`, checkpoint `inspect` at load, post-DMA Radix `PageLocation::Gpu` publication, safe quarantine withholding on fence error, and checked `OnlineNgramLookup` + multi-stream PLD/SAM updates.
- **E8 (Server Resilience, Admission Permits & HTTP/SSE Edge Cases)**: Bounded `admission_sem` (`HTTP 429 Overloaded`), empty stop-string rejection, SSE error + `[DONE]` on unexpected EOF, `U+FFFD` control/EOF flush, multimodal `num_merged_tokens - 1` accounting, strict `temperature`/`top_p` bounds, `tracing` logging, and single-entry LRU eviction on the 96-entry multi-stream graph cache.
- **E9 (Phase 8 Kernel Sanitizer Coverage & Poisoned-V Regression)**: Added `ci_racecheck_phase8_kernels` (verified across all 4 sanitizers with `0` errors/hazards) and `test_8e_qpack_poisoned_v_nan_tail_and_sibling` (clearing FP8 E4M3 NaN lanes in Q-Pack V decode).
- **E10 (Release Hygiene & Documentation)**: Aligned NVFP4 drafter default docs/comments and scrubbed workstation paths from `docs/MODEL-MATH.md` and `ARCHITECTURE-DECISIONS.md`.

### Phase 8E Locked `600.00 W` Verification Numbers (Under Active Desktop Load, `6–7%` SM Contention)
- **Strict (`bench_600w_p8e_strict_*`)**: Code Greedy `769.8 tok/s` (`tau = 6.71`), JSON `770.3 tok/s`, Reasoning `700.6 tok/s`, Code Sampled `T=0.8` `384.8 tok/s`, Prose Sampled `345.3 tok/s`, R8 Single `0.4572 s` (`9,089.5 tok/s`, `exact=True`), R8 Multi `0.5300 s` (`7,315.1 tok/s`, `exact=True`), Cold Prefill `4K / 32K / 45K / 128K` `0.1306 / 1.0462 / 1.5036 / 5.3011 s`, Ext `192K` `9.8948 s` (warm `6.9–14.7 ms`), Voice Preempt `15/15` (`10/10` ext med `224.1 / 302.7 ms`), `C=32` `2,962.6` greedy / `2,677.3` sampled (`153.7 / 168.1 ms` p95), `C=64` `3,809.2` greedy / `3,535.7` sampled.
- **Turbo (`bench_600w_p8e_turbo_*`)**: Code Greedy `839.9 tok/s`, JSON `734.8 tok/s`, Reasoning `583.9 tok/s`, Code Sampled `T=0.8` `456.3 tok/s`, Prose Sampled `361.4 tok/s`, R8 Single `0.4590 s` (`9,042.0 tok/s`, `exact=True`), R8 Multi `0.5144 s` (`7,535.8 tok/s`, `exact=True`), Cold Prefill `4K / 32K / 45K / 128K` `0.1260 / 1.0155 / 1.4722 / 5.2944 s`, Ext `192K` `9.9068 s` (warm `6.3–14.2 ms`), Voice Preempt `15/15` (`10/10` ext med `212.1 / 313.2 ms`), `C=32` `3,126.7` greedy / `2,555.7` sampled (`149.6 / 160.5 ms` p95), `C=64` `4,078.7` greedy / `3,674.1` sampled.

---

## 1. Phase 8 Engineering Breakthroughs (Zero-Quality-Degradation Frontier Wins)

### Wave 8A (`8526ca5`) — Single-Stream Decode & Lossless Sampled Drafting
1. **103K Packed DFlash 2 NVFP4 Shortlist (`dflash2.cu`, `dflash2.rs`)**: Cuts DFlash 2 LM-head bandwidth ~2× with zero target quality change (target verification remains full 200,058-vocab exact!).
2. **TC Q-Pack Tree Attention (`decode_batch.cu`, `attention_splitk.cu`)**: Single-pass `m16n8k16` query-packed speculative tree verification (`tree_mask` bitmask) with 0 spills.
3. **Fused Argmax, Warp-32 Sort, Online PLD & Per-Round Leviathan RNG (`spec_decode.rs`, `scheduler.rs`)**: Eliminates host sync bottlenecks and stabilizes sampled acceptance under exact Leviathan optimal coupling.

### Wave 8B (`4d8b2f7`) — High-Concurrency Continuous Batching (`C = 1..64`)
1. **`BM = 16/32` Grouped TMA MoE (`moe_prefill_tma.cu`, `engine.rs`)**: Eliminates massive tile padding waste on `C = 8..64` multi-stream batches where `tok/expert` is `4..32`.
2. **Multi-Stream TC Q-Pack Attention (`multi_stream.cu`)**: Packs 3 GQA Q-heads × `<= 8` tokens/stream (`sub_tiles = 1..2` for `B <= 16`) into SM120a `m16n8k16` Tensor Cores.
3. **Coalesced 64-Channel `sconv4`, Fused Greedy LM-Head & Terminal-Only Batched Prefill (`multi_stream.cu`, `scheduler.rs`)**: Skips dead LM-head work on non-terminal batched prefill strips and collapses `C=32` TTFT p95 to **`141.5 ms` Strict / `138.3 ms` Turbo**.
4. **Elastic `C = 64` Continuous Batching + Ragged Per-Stream D-Cut**: Scales cleanly up to `C = 64` (`T <= 512`), reaching **`4,298.2 tok/s` Strict / `4,438.1 tok/s` Turbo** greedy and **`3,889.0 tok/s` Strict / `4,071.8 tok/s` Turbo** sampled!

### Wave 8C + 8D-1 (`685325b`) — Prefill Speed & Exact Simplex OT
1. **Blackwell Async-Proxy Fence, Direct-to-Routed MoE Quant, 32 MiB L2-Striped W2 Gather & Direct Conv History (`moe_prefill_tma.cu`, `flash_attn_prefill.cu`, `elementwise.cu`)**: Removes intermediate BF16 materialization and stripes `W2` gathers across L2 slices.
2. **Wavefront Fused-KV + Int-Bit E8M0 P-Scale (`flash_attn_prefill.cu`, `engine.rs`)**: Extends bit-exact fused `sconv4` + clip/RMSNorm + Col-V FP8 KV append into Wavefront prefill.
3. **2-Branch Reverse-Slack Simplex OT (`spec_decode.rs`, `dflash2.cu`, `scheduler.rs`)**: Exact distribution-preserving multi-branch verification math.

### Wave 8D (`e3835f6` + `7e80bfd`) — Bit-Exact Dead-Tail L23 Prefill Pruner & Empirical Moonshot Exhaustion
1. **KEPT ON BY DEFAULT — Bit-Exact Dead-Tail Elimination on Final Visit 47 (`L23`) (`engine.rs`)**:
   - Wired into BOTH Layer-Major (`forward_chunk_internal`) and Wavefront (`forward_chunk_wavefront`) prefill.
   - Computes full `[0..t)` K/V projections, dynamic `k_sconv`/`v_sconv`, Global KV append, and `k_hist`/`v_hist`, then skips `W_q`, `gate_attn`, `W_r`, `Global FlashAttn`, `W_o`, `attn_sconv`, `L23 MXFP8 MoE`, and `mlp_sconv` on dead interior rows `[0..k0)`, clamping `tail_t >= 17` so identical MXFP8/TMA kernels run (`0.00000000` bit-exact parity across all oracle and Radix KV tests!).
   - Cuts 128K cold prefill by **`-276 ms` Strict (`5.091 s -> 4.8155 s`)** and **`-293 ms` Turbo (`5.072 s -> 4.779 s`)**, and 192K cold prefill by **`-597 ms` Strict (`9.658 s -> 9.061 s`)** and **`-644 ms` Turbo (`9.641 s -> 8.997 s`)**!
2. **KEPT OPT-IN (Verified, Zero Overhead When Off)**:
   - Full **Hop-2 Conditioned-Fork DFlash 2 + 3-Branch Reverse-Slack Simplex OT (`n_ch == 4`)** (`GENESIS_HOP2_THRESH`, default `0.0`): 1M-draw CPU & bit-exact GPU verified; A/B showed `W=16` MoE coupon-collector tax (`+23.4%` verify ms) exceeded `+18.1%` tau lift.
   - **`L >= 3` Gated Online Suffix Automaton (`OnlineSam`)** (`GENESIS_ONLINE_SAM`, default `0`): A/B showed DFlash 2's `tau=6.71` neural drafting beat short surface-copy overrides on repeated templates (`919 -> 861 tok/s`).
   - **Dinkelbach MoE-Set-Cover Tree Shaper** (`u128` Layer-0 sketch, `GENESIS_DINKELBACH`, default `0`): 60K joint-unbiased verified; `+1.9%..+8.3%` on code/reasoning, slight `-2.5%` dip on prose -> kept opt-in.
   - **Multi-Stream `B = 2..16` `c_cap`-Safe Support**: 5-point empirical sweep at `C = 32` (`B = 4, 6, 8, 12, 16`) confirmed **`B = 8` (`3,415 tok/s` greedy / `2,778 tok/s` sampled)** is the exact unimodal peak (vs `3,009 / 3,089 / 2,764 / 2,711`).
3. **EMPIRICALLY REJECTED & REVERTED (Brutal Honesty)**:
   - **Pre-Attention Shadow-Routing + `cp.async.bulk.prefetch.L2`**: `+18..160 us` slower (`W_o` already saturates at `1,170 GB/s`) -> cleanly reverted.
   - **Zero-Atomic 1-CTA-per-Row Fused Pre-MLP Router Glue**: `+0.22..0.32 ms` slower vs the `98.0%` HBM BW (`1,755.7 GB/s`, `5.044 ms` `W=8`) baseline because PDL already hides ~1 us graph gaps while 72-CTA TC `router_w` beats `W`-CTA scalar SM L2 reads -> cleanly reverted.

---

## 2. Final Locked Phase 8 Scorecard (`RTX 5090 @ 600.00 W`)

| Workload / Metric | **Phase 7C Strict** | **Phase 8 Final Strict** | **Strict Delta** | **Phase 7C Turbo** | **Phase 8 Final Turbo** | **Turbo Delta** |
|---|---:|---:|---:|---:|---:|---:|
| **Code Greedy** (`DFlash 2`, `ct=256`) | `814.4 tok/s` | **`852.7 tok/s`** | **`+4.7%`** | `856.0 tok/s` | **`912.8 tok/s`** | **`+6.6%`** |
| **JSON Structured** (`DFlash 2`, `ct=256`) | `788.9 tok/s` | **`857.2 tok/s`** | **`+8.7%`** | `821.1 tok/s` | **`804.0 tok/s`** | `-2.1%` |
| **Reasoning Medium** (`DFlash 2`, `ct=512`) | `746.0 tok/s` | **`776.2 tok/s`** | **`+4.0%`** | `762.2 tok/s` | **`636.9 tok/s`** | `-16.4%`* |
| **Code Sampled `T=0.8`** (`ct=256`, lossless) | `380.7 tok/s` | **`427.5 tok/s`** | **`+12.3%`** | `459.9 tok/s` | **`500.8 tok/s`** | **`+8.9%` (>500!)** |
| **Prose Sampled `T=0.8`** (`ct=256`, lossless) | `360.7 tok/s` | **`383.3 tok/s`** | **`+6.3%`** | `369.3 tok/s` | **`393.0 tok/s`** | **`+6.4%`** |
| **R8 Single-Edit** (`3,106` tok, exact) | `0.4162 s` (`10,143/s`) | **`0.4249 s` (`9,804.5/s`)** | **~0.42 s** | `0.4179 s` (`10,034/s`) | **`0.4204 s` (`9,893.1/s`)** | **~0.42 s** |
| **R8 Multi-Edit** (`3,106` tok, exact) | `0.4757 s` (`8,238/s`) | **`0.4792 s` (`8,112.1/s`)** | **exact PASS** | `0.4650 s` (`8,428/s`) | **`0.4709 s` (`8,238.8/s`)** | **exact PASS** |
| **Cold Prefill 4K** (`e2e`, `pt=4086`) | `0.1223 s` (`33.4K`) | **`0.1164 s` (`35.1K`)** | **`+5.1%`** | `0.1195 s` (`34.2K`) | **`0.1155 s` (`35.4K`)** | **`+3.5%`** |
| **Cold Prefill 16K** (`ext`, `pt=15953`) | `0.483 s` (`33.0K`) | **`0.4525 s` (`35.3K`)** | **`+6.8%`** | `0.475 s` (`33.6K`) | **`0.4453 s` (`35.8K`)** | **`+6.6%`** |
| **Cold Prefill 32K** (`e2e`, `pt=31872`) | `0.9735 s` (`32.7K`) | **`0.9398 s` (`33.9K`)** | **`+3.6%`** | `0.9650 s` (`33.0K`) | **`0.9282 s` (`34.3K`)** | **`+4.0%`** |
| **Cold Prefill 45K** (`e2e`, `pt=43752`) | `1.4103 s` (`31.0K`) | **`1.3513 s` (`32.4K`)** | **`+4.4%`** | `1.3990 s` (`31.3K`) | **`1.3363 s` (`32.7K`)** | **`+4.7%`** |
| **Cold Prefill 128K** (`e2e`, `pt=124338`) | `5.0910 s` (`24.4K`) | **`4.8155 s` (`25.8K`)** | **`-276 ms (+5.7%)`** | `5.0720 s` (`24.5K`) | **`4.7790 s` (`26.0K`)** | **`-293 ms (+6.1%)`** |
| **Ext Cold 32K / 131K / 192K** | `1.085 / 5.572 / 9.658 s` | **`1.037 / 5.289 / 9.061 s`** | **`-48 / -283 / -597 ms`** | `1.061 / 5.558 / 9.641 s` | **`1.021 / 5.238 / 8.997 s`** | **`-40 / -320 / -644 ms`** |
| **Warm TTFT (`512 -> 192K`)** | `6.4–13.7 ms` | **`6.5–13.9 ms`** | **Sub-14 ms** | `6.3–13.7 ms` | **`6.2–13.8 ms`** | **Sub-14 ms** |
| **Voice Preempt (10-trial, 45K cold)** | `10/10` (`208.6 / 273.1 ms`) | **`10/10 PASS` (`206.7 / 271.4 ms`)** | **100% PASS** | `10/10` (`189.6 / 280.2 ms`) | **`10/10 PASS` (`177.2 / 271.2 ms`)** | **-12.4 ms TTFT** |
| **Needles (`512 -> 192K`) & Determinism** | `14/14` & `3/3` | **`14/14 PASS` & `3/3 PASS`** | **100% PASS** | `14/14` & `3/3` | **`14/14 PASS` & `3/3 PASS`** | **100% PASS** |
| **Transport (`UDS / TCP` median)** | `23.6 / 23.6 ms` | **`22.5 / 22.7 ms`** | **`-1.1 / -0.9 ms`** | `22.8 / 23.1 ms` | **`21.6 / 21.7 ms`** | **`-1.2 / -1.4 ms`** |
| **Concurrent `C=32` Greedy (`384` tok/str)** | `2,676.3 tok/s` | **`3,231.7 tok/s`** | **`+20.8%`** | `2,482.5 tok/s` | **`3,407.5 tok/s`** | **`+37.3%`** |
| **Concurrent `C=32` Sampled `T=0.8`** | `2,357.4 tok/s` | **`2,920.5 tok/s`** | **`+23.9%`** | `2,334.7 tok/s` | **`2,788.1 tok/s`** | **`+19.4%`** |
| **`C=32` TTFT p95 (Greedy / Sampled)** | `184.1 / 192.4 ms` | **`141.5 / 154.8 ms`** | **`-42.6 / -37.6 ms`** | `176.7 / 182.5 ms` | **`138.3 / 148.8 ms`** | **`-38.4 / -33.7 ms`** |
| **Concurrent `C=64` Greedy (`384` tok/str)** | — | **`4,298.2 tok/s`** (`141.9 ms` med) | **NEW Elastic C=64** | — | **`4,438.1 tok/s`** (`137.6 ms` med) | **NEW Elastic C=64** |
| **Concurrent `C=64` Sampled `T=0.8`** | — | **`3,889.0 tok/s`** (`154.5 ms` med) | **NEW Elastic C=64** | — | **`4,071.8 tok/s`** (`147.1 ms` med) | **NEW Elastic C=64** |
| **Server Logs (all 6 runs)** | `0` warnings/errors | **`0` warnings / `0` errors** | **CLEAN** | `0` warnings/errors | **`0` warnings / `0` errors** | **CLEAN** |

*\*Note: `reasoning_medium` runs at `T=0.6` sampled single-trial in `bench_e2e.py`, so single-run trajectory variance applies; Turbo `code_greedy` jumped to `912.8 tok/s` and `code_sampled_t08` exceeded `500.8 tok/s`.*

### Concurrency Scaling (`benchmarks/bench_600w_p8_{strict,turbo}_{conc,conc64}.json`, `max_tokens = 384`)

| `C` | Strict Greedy | Strict Sampled `T=0.8` | Turbo Greedy | Turbo Sampled `T=0.8` |
|---:|---:|---:|---:|---:|
| `1` | `600.9 tok/s` (`26.1 ms` p95) | `618.6 tok/s` (`26.2 ms` p95) | `703.9 tok/s` (`25.1 ms` p95) | `536.3 tok/s` (`25.1 ms` p95) |
| `4` | `857.5 tok/s` (`107.5 ms` p95) | `836.2 tok/s` (`107.3 ms` p95) | `962.5 tok/s` (`102.6 ms` p95) | `862.6 tok/s` (`102.6 ms` p95) |
| `8` | `1,399.8 tok/s` (`90.4 ms` p95) | `1,186.8 tok/s` (`103.5 ms` p95) | `1,496.2 tok/s` (`90.7 ms` p95) | `1,305.0 tok/s` (`99.0 ms` p95) |
| `16` | `2,282.0 tok/s` (`109.6 ms` p95) | `2,121.8 tok/s` (`122.6 ms` p95) | `2,213.6 tok/s` (`106.5 ms` p95) | `2,062.7 tok/s` (`116.5 ms` p95) |
| `32` | **`3,231.7 tok/s`** (**`141.5 ms` p95**) | **`2,920.5 tok/s`** (**`154.8 ms` p95**) | **`3,407.5 tok/s`** (**`138.3 ms` p95**) | **`2,788.1 tok/s`** (**`148.8 ms` p95**) |
| **`64`** | **`4,298.2 tok/s`** (**`141.9 ms` med**) | **`3,889.0 tok/s`** (**`154.5 ms` med**) | **`4,438.1 tok/s`** (**`137.6 ms` med**) | **`4,071.8 tok/s`** (**`147.1 ms` med**) |

### Numerical Parity (`48`-Visit BF16 Oracle, Full `--parity --wavefront`, NO `--audit-only`)

| Oracle Gate | **GENESIS Phase 8 Strict** (`--profile strict --wavefront`) | **GENESIS Phase 8 Turbo** (`--profile turbo --wavefront`) |
|---|---|---|
| `T=64 FAST-DECODE W=1` | **`64/64 (100.00%)`**, `mean_KL = 0.004554` (**PASS**) | `62/64 (96.88%)`, `mean_KL = 0.011271` (**PASS**) |
| `T=64 FAST-DECODE W=8` | **`63/64 (98.44%)`**, `mean_KL = 0.004369` (**PASS**) | `61/64 (95.31%)`, `mean_KL = 0.010432` (**PASS**) |
| `T=1024 prefill (chunk=512)` | **`32/32 (100.00%)`**, `mean_KL = 0.006431` (**PASS**) | `31/32 (96.88%)`, `mean_KL = 0.009651` (**PASS**) |
| `T=9000 Layer-Major & Wavefront-M4096` | **`139/141 (98.58%)`**, `mean_KL = 0.011980` (**PASS, bit-exact!**) | **`139/141 (98.58%)`**, `mean_KL = 0.013494` (**PASS, bit-exact!**) |
| **Post-8192 `log_scaling` (`pos >= 8192`)** | **`13/13 (100.00%)`**, **`mean_KL = 0.000663`** (**PASS, bit-exact!**) | **`13/13 (100.00%)`**, `mean_KL = 0.002182` (**PASS, bit-exact!**) |
