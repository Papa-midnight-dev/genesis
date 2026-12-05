# Phase 5A — High-Batch `C=32 / C=64` Saturated-Union `DFlash 2` Engine + Prefill Roofline Hill-Climb (`4K–1M`) + `C=1` HC/Router Polish

**Owner**: Creative Director -> `qwen4-builder` (`Gemini 4 Neon High`)
**Base Commit**: `962c5bb` (Phase 4B complete: `405/405` zero-spill kernels, `4x` sanitizer clean, `KL = 0.00001`, `TVD = 2.214e-16`, `256/256` bit-exact, `35.1 us/L` `HMMA` MoE, `W=1 = 375.0 tok/s`, `Thinking T=0.8 = 550.0 / 616.7 tok/s`, `R8 = 1,406.9 tok/s`, **`1M DFlash2 = 382.2 tok/s`**!)
**Hardware**: Single consumer RTX 5090 (32 GiB GDDR7, `sm_120a`, 170 SMs, `1,792 GB/s`).
**Quality Invariant**: **ZERO quality compromise** — keep `Layout B` (`MXFP8` dense + `ModelOpt NVFP4` MoE) + Native `fp4_e4m3_block16` QSA KV + FP32 GDN master state (`0.0000` TVD, `0` spills across 100% of `.cu`, `4x compute-sanitizer` clean).

---

## 1. Strategic Targets (Undisputed `#1` on Single RTX 5090 Across High-Batch, Prefill, AND `C=1`)

| Axis | Current Rival `#1` on 1x RTX 5090 | GENESIS Today (`962c5bb`) | **Phase 5A Target** |
|---|---:|---:|---:|
| **`C=32` Throughput (`T=0` / `T=0.8` 0-TVD)** | HyperStrata `1,084.4 tok/s` | — | **`>= 3,500–5,500+ tok/s`** (`3x–5x` HyperStrata!) |
| **`C=64` Throughput (`T=0` / `T=0.8` 0-TVD)** | HyperStrata `1,102.9 tok/s` | — | **`>= 4,500–7,500+ tok/s`** (`4x–7x` HyperStrata!) |
| **Cold Prefill `4K / 32K / 128K`** | HyperStrata `16.97K` / Basalt `15.2–18.1K` | `26.5K / 24.3K / 23.2K` | **`>= 42K / 40K / 36K+ tok/s`** (`2.5x–3x` rivals!) |
| **Cold Prefill `1M` (`1,048,576`)** | — | `17.9K–18.6K tok/s` (`56.4–58.7 s`) | **`>= 26K–30K tok/s` (`<= 36–40 s`)** |
| **SGLang Cookbook `8K -> 1K` E2E / TTFT** | HyperStrata `460.3 E2E / 493 ms TTFT` | `390.7 E2E / 365 ms TTFT` | **`>= 470+ E2E / <= 210 ms TTFT`** |
| **`C=1` `W=8` Verify / Structured JSON** | Basalt `783.8` overall (`1,040.2` struct) | `6.335 ms` `W=8` (`550` T=0.8) | **`<= 5.85 ms` `W=8`**, **`struct >= 1,150+ tok/s`**, **`1M >= 400+ tok/s`** |

---

## 2. Four Surgical Engineering Bundles

### Bundle 5A-1 — Multi-Stream `C=1..64` Continuous-Batching `Qwen4BatchEngine` (`Saturated-Union DFlash 2` + `0.0000`-TVD `BlockVerify`)
- **VRAM Budget Math (`C=64` on 32 GiB RTX 5090 — MUST FIT WITH HEADROOM!)**:
  - `Layout B` weights: `19.143 GiB` + Four-Over-Six NVFP4 `DFlash 2` (`98,304` hot-vocab): `0.517 GiB` = **`19.660 GiB`**.
  - Free VRAM for `C=64` states + KV + batch scratch: **`~11.1 GiB`** (`30.8 GiB` usable on 32 GiB desktop).
  - **Per-stream state footprint**:
    - `30` GDN layers × FP32 `S [32, 128, 128]` = **`60.0 MiB/stream` (`3.750 GiB` @ `C=64`!)** + conv ring `[3, 8192]` (`1.4 MiB/stream` = `90 MiB @ C=64`) + replay diary (`~0.25 GiB @ C=64` for `W=4..8`).
    - `10` QSA layers × Native `fp4_e4m3_block16` KV (`144 B/head/tok × 2 heads × 10L = 2,880 B/tok`!) + MXFP8 `k_bar` (`~330 B/tok`) = **`~3.21 KiB/tok` total!**
      - At `C=64 × 4,096` tokens (`262,144` pooled KV tokens!): **`0.80 GiB` TOTAL QSA KV!!** (Even `C=64 × 8,192` = `524K` pooled tokens is only **`1.60 GiB`**!!)
    - `PLE` 9-frame conv ring (`144 KiB/stream` = `9 MiB @ C=64`) + `DFlash 2` SWA-512/2048 elastic KV ring (`2.5 MiB/stream` @ SWA-512 = `160 MiB @ C=64`, `10 MiB/stream` @ SWA-2048 = `640 MiB @ C=64`).
    - Batch activation scratch (`T_total <= 512`, e.g. `C=64 × W=4..8` or `C=32 × W=8`): **`~0.45 GiB`**.
    - **TOTAL `C=64` @ `4K/stream` (`262K` total KV tokens) = `19.66 + 4.10 + 0.80 + 0.64 + 0.45 = ~25.65 GiB / 32.00 GiB` (`5+ GiB` FREE HEADROOM!! ZERO OFFLOADING!!)**
- **Clean Multi-Stream Slot Pool & Batch Kernels (`qwen4_batch.cu` / `qwen4_batch.rs`)**:
  - **Multi-Stream Slot Table**: Per-slot `pos`, `gdn_s_ptr`, `gdn_conv_ptr`, `gdn_diary_ptr`, `qsa_kv_slot_base`, `qsa_tail_raw_k`, `ple_conv_ring`, `ple_seq_state`, and `dflash2_kv_ring` (elastic SWA-2048 for `C <= 32`, SWA-512/1024 for `C > 32` — power-of-two ring guard!).
  - **Single-Pass Saturated-Union Target Verify (`T_total = sum_{s=0..C-1} W_s <= 512`)**:
    - Pack all `C` active streams' verify tokens (`W_s in {1, 2, 4, 6, 8}`) into one contiguous flat batch `[T_total]`!
    - **Dense / HC / LM Head (`T_total = 32..512`)**: Use our `sm_120a` `QMMA.SF` MXFP8 GEMM (`M = T_total`, single weight read across ALL `C` streams — remember `flashinfer#10174` two-wave tile balance for `M <= 192` and `vllm#71869` no cuBLAS heuristic cliffs!). For `lm_head`, reuse our single-read `QMMA.SF` tiled stats + exact `0.0000`-TVD `BlockVerify` across all `C` streams!
    - **MoE (`T_total = 32..512`, `256` experts)**: At `T_total >= 32`, nearly all `256` experts are active! Route directly into our **3D TMA `OMMA.SF` ModelOpt NVFP4 MoE (`BM=16` for `T_total <= 128`, `BM=64` for `T_total > 128`, preserving `s2_gate != s2_up` & `QWEN4_MID_NVFP4_GS = 0.5f`)** + `QMMA.SF` `shared_expert` — reading the `16.87 GiB` MoE weights **ONCE** across ALL `C=32/64` streams (`~10.5 ms` HBM floor for ALL 64 streams combined!)!
    - **Batched GDN Replay-at-Next-Step (`gdn_batch_verify_replay_b4`)**: Grid `(num_v_tiles, 32, C)` — every stream `s` replays its own `k_prev[s]`, commits its anchor `t=0` into its own `S[s]`, and logs `t=1..W_s-1` into its own diary (`1R+1W`, exact FP32 `S`, `0` snapshots, `0` cross-stream interference)!
    - **Batched QSA (`qsa_batch_decode_verify`)**: Grid indexed by `stream_id = tok_stream[t]` + `local_w = tok_local_w[t]`, reading each stream's own transactional `tail_raw_k[s]`, `k_bar[s]`, and `fp4_e4m3_block16` KV range!
    - **Batched PLE (`ple_batch_dequant_and_conv`)**: Host-pinned parallel Rayon gather across all `T_total` tokens (`1` single `cudaMemcpyAsync` overlapped behind Layer 0!) + per-stream transactional 9-frame `ple_conv_ring[s]`.
  - **Batched Four-Over-Six NVFP4 `DFlash 2` (`draft_batch`, `C=1..64 × B=4..8`)**:
    - Draft all `C` active streams in **ONE batched GPU pass** (single weight read of the `144 MiB` NVFP4 trunk + `110 MiB` `98.3K` NVFP4 hot-vocab head across ALL `C` streams!) + batched `append_context_taps_batch`!
    - Support **adaptive batch spec width** (`W=4` or `W=6` or `W=8` per stream, plus plain `W=1` fallback mode for comparison) so `C=32` and `C=64` hit the mathematical throughput peak (`tok/s = C * AL(W) / step_ms(C, W)`)!
  - **Hard Cross-Stream Isolation Gate**: Verify `C=32` and `C=64` mixed-prompt greedy streams match `C=1` `W=1` standalone outputs **`100%` BIT-IDENTICAL** across every stream (`0` cross-stream KV/GDN/PLE leakage!), AND `C=32/64` sampled `T=0.8` uses exact `0.0000`-TVD `BlockVerify`!

### Bundle 5A-2 — Prefill Roofline Hill-Climb (`4K / 32K / 128K / 1M` Cold Prefill)
Look at Phase 3's exact `4K` (`154.79 ms`) & `1M` (`58.720 s`) prefill breakdown (`STATUS.md` lines 113–116):
- `GDN WY`: **`48.99 ms` @ 4K (`12.41 s` @ 1M)** — #1 bottleneck at 4K–128K!
- `MoE TMA`: **`33.56 ms` @ 4K (`8.53 s` @ 1M)** — #2 bottleneck at 4K–128K!
- `HC (81)`: **`21.24 ms` @ 4K (`5.41 s` @ 1M)**
- `QSA FA`: **`20.13 ms` @ 4K (`10.41 s` @ 1M)**
- `QSA Indexer`: **`15.60 s` @ 1M** (`26.6%` of `1M` prefill!)

Attack EVERY ONE of the 5 prefill stages with clean `sm_120a` optimizations (`0` spills, parity preserved):
1. **GDN `chunk=64` WY Prefill (`48.99 ms -> <= 22 ms` @ 4K)**:
   - Profile Stage 1 (`A = (I+L)^{-1}` + `W, U`) vs Stage 2 (FP32 state recurrence + output).
   - Keep `A @ W_init` and `A @ (beta*V)` in exact FP32 (preventing correlated-key cancellation!), while switching the non-cancelling `K @ K^T`, `Q @ K^T`, `Q @ S`, `W @ S`, and `K^T @ U_new` GEMMs to **`HMMA`/`QMMA` Tensor Cores** with `float4` SMEM swizzling & multi-stage pipelining (`cp.async`), and fusing `conv1d + silu + split` with `in_proj_qkvz` output!
2. **3D TMA `OMMA.SF` MoE Prefill (`33.56 ms -> <= 20 ms` @ 4K)**:
   - Apply our proven `RTX5090-SM120-PLAYBOOK` hoisted `A`/`sfa` (`MI_GRP=4/2`, `4x` fewer B `ldmatrix` & `sfb` loads), double-buffered TMA staging, and fused `shared_expert` `QMMA.SF` + `combine_and_hc_inject` epilogue (`0` spills, keep `QWEN4_MID_NVFP4_GS = 0.5f` & independent `s2_gate`/`s2_up`)!
3. **Hyper-Connections Prefill (`21.24 ms -> <= 11 ms` @ 4K)**:
   - Upgrade `81` HC prefill sites to wide `BM=64/128` `QMMA.SF` MXFP8 GEMMs with fused `(R += inj * y) + inv_rms` epilogue and fused MXFP8 output quantization (`-80` prefill quantize passes!).
4. **QSA Sparse Prefill FA (`20.13 ms -> <= 12 ms` @ 4K; `10.41 s -> <= 6.5 s` @ 1M)**:
   - Reuse SMEM staging between K and V tiles (inspired by `basalt#4590111` half-SMEM trick) so more CTAs fit per SM, and use vectorized FP4 block-16 register unpack (`cvt.rn.f16x2.e2m1x2`) feeding `HMMA`!
5. **`1M` Prefill QSA Indexer (`15.60 s -> <= 6.5 s` @ 1M)**:
   - Replace slow scalar/unbatched `k_bar` scoring with wide **`BM=64/128` `QMMA.SF` MXFP8 Tensor-Core `Q_idx @ K_bar^T` scoring** (packed-PTX / `LDG.256` tile streaming across `k_bar` chunks with private SMEM radix histogram) — slashing `1M` prefill wall time from **`58.7 s -> <= 36–40 s` (`>= 26–30K tok/s`)**!
- **Parity Gate**: `T=64` multi-chunk continuity (`1x64`, `2x32`, `4x16`, `odd-7`), `T=4096` `>2048` sparse QSA golden parity, AND live **`12/12` Needle-in-a-Haystack (`512 -> 1,048,000`)** MUST remain `100%` PASS!

### Bundle 5A-3 — `C=1` HC Layer-Boundary Fusion (`sglang#55378`) + Router Fix + Structured JSON Suite
- **Fix the Phase-4B `+0.151 ms` router regression (`0.129 -> 0.280 ms` in `STATUS.md` line 31)**:
  - Inspect why `qwen4_router_gemm_bf16_w + router_topk8_and_union` hit `0.280 ms` across 40L (`7.0 us/L`) vs `0.129 ms` (`3.2 us/L`), and tighten back to **`<= 0.14 ms`** (`-0.14 ms` free!).
- **Fused SM120 HC Layer Boundary (`sglang#55378` trick, `-80` graph nodes, `-0.25 to -0.35 ms`)**:
  - Fold `hc_inject_and_rms_stats` (both 1-slot attn inject and 9-slot MoE combine+inject) directly into the prologue of the NEXT `hc_down_inj_mxfp8_w` (computing `R_new = R + sum(y) * inj`, updating `R`, computing `inv_rms`, and immediately projecting `W_down||W_inj` in one pass — eliminating **`80` standalone `hc_inject_and_rms_stats` graph nodes**: **`640 -> ~560` nodes!**)!
  - Verify `W=1 == W=4 == W=8` `0.000000` diff and `40L` golden `KL <= 0.0005`!
- **Add Structured JSON & Basalt/HyperStrata Comparable Suite to `genesis bench --qwen4`**:
  - Add `--conc` (`C=1, 8, 16, 32, 64`, `T=0` greedy + `T=0.8` 0-TVD sampled, reporting total `tok/s`, per-stream `tok/s`, `AL`, p50/p95 step latency, peak VRAM, and `C=32/64` vs `C=1` bit-exactness check!).
  - Add a **Structured JSON (`struct`)** prompt alongside Math/Code/Dialogue/Synthesis in `--spec` so our comparator table covers every competitor benchmark axis cleanly and honestly!

---

## 3. Hard Exit Gates (ALL Mandatory Before Commit)

1. **High-Batch Serving Benchmarks (`genesis bench --qwen4 --conc`, Layout B + FP4 KV, `ctx=2048..4096`, RTX 5090 32 GiB)**:
   - `C=32`: **`>= 3,500 tok/s`** (`T=0`) & **`>= 3,000 tok/s`** (`T=0.8` `0.0000` TVD), peak VRAM `<= 27.5 GiB`.
   - `C=64`: **`>= 4,500 tok/s`** (`T=0`) & **`>= 3,800 tok/s`** (`T=0.8` `0.0000` TVD), peak VRAM `<= 29.5 GiB` (`0` OOMs!).
   - **Cross-stream isolation test**: `C=32` & `C=64` greedy multi-prompt tokens match standalone `C=1` **`100%` BIT-EXACT** (`0` cross-stream leaks!).
2. **Prefill Roofline (`genesis bench --qwen4 --prefill --chunk-size 4096`)**:
   - `4K >= 40,000 tok/s`, `32K >= 38,000 tok/s`, `128K >= 35,000 tok/s`, `1M >= 25,000 tok/s` (`<= 42 s`), AND live **`12/12` `1M` Needle-in-a-Haystack PASS** (run key checkpoints including `4K`, `128K`, `1,048,000` to prove `0` regression!).
3. **`C=1` & `8K -> 1K` & `1M` Regression/Gain Check (`genesis bench --qwen4 --spec --spec-1m`)**:
   - `W=8` graphed verify **`<= 5.95 ms`** (`<= 570` nodes), `SGLang 8K -> 1K` **`TTFT <= 220 ms` / `E2E >= 460 tok/s`**, `1M DFlash 2 >= 395 tok/s`, `struct >= 1,100 tok/s`, `256/256` bit-exact `W=1 == W=4 == W=8 == DFlash2 == R8`, `TVD < 1e-12`, `40L` golden `KL <= 0.001`.
4. **100% Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across **ALL `.cu` files** = **`0` bytes stack frame, `0` spill stores, `0` spill loads**.
5. **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` + `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` 100% PASS.
6. **4x `compute-sanitizer`** (`timeout 180`, `--error-exitcode 1`): `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across ALL Phase-3, Phase-4/4B, and new Phase-5A batch/prefill kernels!
7. **Zero Stray GPU Processes**, `STATUS.md` updated with complete Phase-5A tables, and clean `Papa-midnight-dev` commit (`0` PII).
