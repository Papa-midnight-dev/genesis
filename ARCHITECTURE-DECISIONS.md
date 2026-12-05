# Inkling-Genesis — Coordinator-Vetted Architecture Decisions (v1.0)

**Authority**: Lead Coordinator (synthesizing independent critical audits from **Carbon (`gemini-4-carbon-high`)** and **`/oracle` (GPT-6 Pro)**; **Fable 5.2 max** review is still finalizing and any novel findings will be appended as v1.1).  
**Rule**: External advisors are treated as untrusted critics—every claim below has been independently checked against our measured RTX 5090 (450 W, `sm_120a`) rooflines and Inkling 2 Mini checkpoint ground truth.

---

## 1. Executive Architectural Decisions (Locked for Phases 1–4)

| Area | Decision | Key Justification (Vetted Against Hardware Ground Truth) |
|---|---|---|
| **Pillar 1: Cross-Pass Looped Prefill** | **Decoupled `4096` Pre/Post + `M = 2048` 3-Pass Wavefront Core** (enabled only for `L >= 8,192`), with **expert-major persistent M-loop** in MoE GEMM. Benchmark against `serial 4096` and `serial 6144` controls. | Carbon's closed-form HBM math proved naive `M=512/1024` wavefronts *increase* total HBM reads (`+117%` / `+10%`) because Prelude+Postlude (`8.84 GB`, incl. 4 MXFP8 layers) re-read too often. Decoupled `4096 / 2048` (`3M = 6,144`, `384` rows/expert > `266` compute ridge) cuts HBM reads **-58.7%** (`468 → 193 GB` @ 32K) while keeping preemption boundaries at **~34 ms** (`~50 ms` voice TTFT). Oracle caught that `384` rows = `3` M-tiles of `128`: MoE CTAs **must** loop over M-tiles per expert (expert-major) so weights really load once from HBM. |
| **Pillar 2: Global KV Cache** | **Default to FP8 E4M3 Global KV** (`mxfp8_f32` full-rate `967.2 TFLOP/s`) through Phase 3. Defer Sequence-Axis NVFP4 V-Cache to **Phase 4 opt-in (`>= 64K`)** with strict causal sealing. | All 8 global visits in FP8 cost only `16.5 KiB/tok` (**`2.06 GiB` @ 128K**). Both Carbon and Oracle confirmed `kind::mxf4nvf4` `P·V` requires quantizing softmax `P` to 7-level `E2M1`, risking DFlash 2 acceptance loss (already observed empirically in `apex-v4-nvfp4`: reasoning dropped `1,009 → 748 tok/s`). Oracle also caught a subtle **causal scale-leakage trap**: future positions `[21..31]` must NEVER enter the 16-token scale seen by query `20`. If built in Phase 4, completed 16-token blocks are immutable, active tails hold `256` BF16/FP8 tokens, and Radix forks align to 16-token multiples. |
| **Pillar 3: Decode Execution Loop** | **Pre-Instantiated Single-Step Standard CUDA Graphs** (bucketed `W ∈ {1, 8, 12, 16, 64, 128}`) + **PDL (`griddepcontrol`)** + on-device sampling/commit + `StepControlBlock` + mapped pinned SSE ring. **Reject persistent megakernel; defer `WHILE` conditional graphs.** | Both advisors independently warned against persistent megakernels on `sm_120a` (worst-case register allocation + ~192 full-GPU `grid.sync()` stalls) and CUDA 12.8 `WHILE` conditional graphs (cannot clone/embed, frozen `gridDim`, breaks preemption/CoW page refills). Standard single-step CUDA Graphs with on-device sampling/commit + double-buffered host submission get `< 5 µs` launch overhead with zero preemption headaches. |
| **Pillar 4: Speculation & Tree Width** | **Adaptive Confidence-Pruned Tree (`W ∈ [6, 18]`, knee at `W = 12–16`)** with marginal pruning rule `Π(u) >= 0.32` + depth priority + zero-cost suffix grafting + **`W = 64 → 128` cursor-locked copy-spec**. **Reject static `W = 24–32`.** | Exact coupon-collector math (`128 * (1 - 0.9375^W)`) proves `W = 24–32` activates `101–112` of 128 experts (`13.7–15.5 ms/step`), *regressing* prose (`479 → ~335 tok/s`) and failing to reach `1,000 tok/s` unless depth grows. Dynamically prune nodes below `Π(u) < 0.32` so prose stays `W = 6–10` and confident code expands to `W = 14–18`, optimizing **committed tokens/ms**. |
| **Pillar 5: Hybrid Paged Radix State** | **Tiered Architecture**: Global-8 CoW **64-token** KV pages (`1.03 MiB/page` FP8) + Active Stream `40 × SWA-1024` rings (`82.5 MiB`) & `192 × sconv4` (`1.83 MiB`) + **Frontier State Checkpoints (`84.3 MiB`)** at turn/branch boundaries (VRAM + async pinned DDR5 spillover) + **Ancestor-Indexed `sconv4` (`ancestors[u][3]`) from Day 1**. | Both advisors flagged naive Radix-paging of all 48 visits as the #1 month-stalling blind spot: paging all 48 visits blows 128K KV 6× to `12.38 GiB` (OOM!), while omitting SWA/`sconv4` snapshots silently corrupts internal prefix hits (48-layer `sconv4` receptive field is 288 tokens!). Functional ancestor-indexed `sconv4` also guarantees clean tree rollback with zero rewrite later. |

---

## 2. Specific Corrections Caught During Coordinator Audit

1. **PTX Opcode Verification (Carbon Slip Caught)**: Carbon wrote `kind::nvf4` for 16-element NVFP4 MMA. Our verified `sm_120a` opcode (`mma_roofline.cu`, `1,934.5 TFLOP/s`) is:
   `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
   *(Carbon's mathematical point—that BOTH A and B use 16-element UE4M3 scales—is correct; use the exact verified PTX string above!)*
2. **Oracle's `M = 512` Interactive Prefill Suggestion Rejected**: Carbon's byte math proved `M = 512` more than doubles total HBM weight traffic (`1,015 GB` vs `468 GB` at 32K). Use decoupled `4096` Pre/Post + `M = 2048` Wavefront Core (`~34 ms` per step -> `~50 ms` voice preemption, already 3× better than the `150 ms` target) with explicit yield checks at every step boundary.

---

## 3. Direct Answers to `genesis`'s 6 Phase 0 Questions

1. **Wavefront Micro-Chunk Size**: `M = 2048` in the `L6..17` core (`3M = 6,144` batched tokens) paired with `2M = 4096` macro-chunks for Prelude (`L0..5`) and Postlude (`L18..23`), activated ONLY for `L >= 8,192`. For `L <= 4,096`, run single-chunk unpipelined (`N = 1`).
2. **Global KV Default**: Start with **FP8 E4M3** (64-token physical pages) across Phases 1–3. Add Sequence-Axis NVFP4 `V` only in Phase 4 as an opt-in mode gated on BF16 KL and DFlash 2 acceptance.
3. **4-Bit Offset Scales (`L0..19` NVFP4 Experts)**: Run the load-time lossless/clamp audit across all 20 NVFP4 layers in Phase 1, and use 4-bit per-row offset scales (`base_x4 - offs` 4-instruction borrow-free register decode) for **BOTH** decode matvec AND SM120a TMA prefill GEMM (proven bit-exact and +3.6% decode / +1.0 ms/chunk prefill win!).
4. **MXFP8 Scale Layout (`L20..23`)**: Confirmed—consume on-disk `[128, 2304, 72]` / `[128, 2304, 36]` `[1, 32]` UE8M0 scales directly with zero broadcasting.
5. **Black-Box BF16 Reference Oracle**: Compare candidate log-probabilities against captured `KVDIFF01` unquantized BF16 reference fixtures (`$GENESIS_ORACLE_DIR/bf16_t{64,1024,9000}.kvd`) over `$GENESIS_TOKENS_FILE` (`eval_32k.u32`). Verify every sublayer cleanly against BF16 reference logits from clean-sheet mathematical derivations of `Inkling2LoopForConditionalGeneration`.
6. **Vision Weights (`607 MiB`)**: Keep Vision lazy-loaded (or pinned in host RAM) in Phases 1–3 so text-only VRAM stays well under `20.5 GiB` at 256K context; add `--vision` resident mode in Phase 4.

---

## 4. Clean 5-Crate Module Boundaries (Enforce Starting in Phase 1)

1. `genesis-core`: Model config, `mmap` safetensors, tokenizer/chat template, and immutable model specification.
2. `genesis-cuda` (`kernels-sm120` + `graph-runner`): Stateless SM120a CUDA kernels accepting immutable `PageTableView`, `TreeTopologyView` (with **`ancestors[u][3]`** for functional non-mutating `sconv4` from Day 1!), and `ExpertRouteView`; plus bucketed single-step CUDA Graph capture (`W ∈ {1, 8, 12, 16, 64, 128}`) with PDL.
3. `genesis-state` (module in `genesis-core` or crate): Global-8 CoW 64-token page pool + active `SWA-1024`/`sconv4` slots + `84.3 MiB` Frontier State Checkpoints (VRAM + pinned DDR5) with transactional `fork/append/commit/rollback`.
4. `genesis-spec`: Unified `DraftTree` IR driving confidence-pruned DFlash 2 (`Π(u) >= 0.32`) and `W = 64 → 128` cursor-locked copy-spec.
5. `genesis-server` & `genesis-cli`: Continuous batching, `< 60 ms` chunk-boundary preemption + Interactive Voice Yield, exact-match block token cache, OpenAI HTTP/SSE + native `--unix-socket`.

---

## 5. Phase 1 Concrete Milestone Scope (Start Now!)

Build and unit-test every core **SM120a CUDA operator + BF16 Golden Reference Parity** (targeting `KL < 0.005` vs black-box BF16 oracle on short & 10K-token prompts):
1. **Load-Time NVFP4 4-Bit Offset Scale Audit & Packer** across all 20 NVFP4 layers (`pack_nvfp4_scales_4bit` + exact clamp-rate report in `STATUS.md`).
2. **Core Operator Suite (all tested standalone against FP64/FP32 CPU reference on RTX 5090 inside `run_gpu_window.sh`)**:
   - **Ancestor-Indexed `sconv4`** (`static` for 20 local layers + `dynamic` `static_w + weight_proj` for 4 global layers, taking `ancestors[u][3]` from Day 1).
   - **Block `attn_res` + Recurrent Core `controllers` (`attn/k/v/mlp`, rank-64) + `middle_cycle_cross_pass_*`**.
   - **Dense GEMV / GEMM (`mxfp8_f32` `967.2 TFLOP/s` & `bf16`)** for QKV/O/Rel/Gate/Sink/LM-head.
   - **SM120a MoE Kernels**:
     - Top-8 router (`route_scale = 8.0`, `gate.bias`),
     - Decode `expert_matvec` (NVFP4 4-bit offset scales + MXFP8 `L20..23`) + SwiGLU softcaps (`4.0`, `25.0`),
     - Prefill/Verify **Expert-Major Grouped MoE GEMM** (`mxf4nvf4` `1,934.5 TFLOP/s` with 4-bit offset scales + `mxfp8` `967.2 TFLOP/s`, looping over M-tiles per expert so weights load once!).
   - **Hybrid Attention (FP8 Global 64-token paged + SWA-1024 ring)**: `d_rel=16` relative bias, `q_l2_clip` / `rel_l2_clip`, V-RMSNorm, learned attention sinks, `gate_attn`, and `log_scaling` past 8K.
3. **Black-Box BF16 Oracle Parity Harness (`genesis verify`)**: Compare single-token decode and chunked prefill logits across all 48 visits against black-box BF16 reference (`eval_32k.u32` slice: `T = 64`, `T = 1024`, `T = 9000` crossing the 8192 `log_scaling` boundary!), verifying `top-1 >= 98.5%` and `mean KL <= 0.005`!
4. Commit cleanly, update `STATUS.md` with per-kernel latencies + bandwidth + parity numbers, and signal coordinator for Phase 1 review before Phase 2!


---

## 6. Fable 5.2 (Max) Audit & v1.1 Refinements (All 3 Advisors Complete)

**Fable 5.2 (`claude-fable-5-2`, max effort, 1,679 s)** independently converged with Carbon & Oracle on every major trap (reject megakernels, defer `WHILE` loops, reject naive 48-visit KV paging, reject static `W=24–32` trees, defer sequence-axis NVFP4 V) and added **four high-value refinements** we adopt into Phases 2–4:

1. **Layer-Major `8K–16K` Prefill Spans with `1K–2K` Tile Preemption (Phase 3 Head-to-Head vs Wavefront)**:
   - Decouple **weight amortization** (`8K–16K` layer-major span reading every Prelude, Core, and Postlude expert weight ONCE per 8–16K tokens -> `~3.4 µs/tok` expert cost) from **preemption granularity** (`1K–2K` tiles inside each visit -> `1–3 ms` tile yield latency!).
   - In Phase 3, benchmark **Layer-Major `8K/16K` Spans** directly against **Decoupled `4096/2048` 3-Pass Wavefront** under identical VRAM and `< 100 ms` voice preemption gates—whichever wins on measured 450 W tok/s ships!
2. **Ultra-Wide Copy-Spec (`W = 512 → 2048` via Prefill Kernels) + Edit-Pattern Prediction (Phase 3)**:
   - `W = 128` hits `6,158 tok/s` because a full 128-expert sweep takes ~20 ms (`128 / 20.4 ms = 6,270 tok/s`). Expanding `verify_wide` to `W = 512 → 1024 → 2048` through the prefill kernels pushes verbatim file rewrites toward **`18K–25K tok/s`**.
   - For scattered renames (e.g., 29× `normalize_score → clamp_score`), add a lightweight host-side recurring-substitution predictor on top of the copy cursor so copy lock survives across repeated edits.
3. **Audit Sampled DFlash Acceptance Before Building Complex Trees (Phase 2–3)**:
   - Fable highlighted that the bimodal MoE cost curve strongly favors **short adaptive chains (`W = 4–12`) with higher per-token acceptance `α`** over wide 16–32 node trees. Before building multi-branch trees, log real router unions + audit DFlash 2 sampled acceptance (`α` at `T=0.8`, draft temperature scaling, rejection sampling)—raising `α` from `0.80 → 0.88` at `W = 8` alone approaches `~940 tok/s`.
4. **Guarded Pre-Enqueued Single-Step CUDA Graphs (`IF`/`SWITCH` Nodes) + Unified Token-Slot Batch IR (Phases 1–2)**:
   - Keep one unified token-slot batch abstraction `(stream, position, parent_slot, pass)` so `W=1`, chains, trees, copy windows, prefill tiles, and multi-stream batches share identical kernels and bit-exact RNG keyed by `(stream, position)`.
   - Wrap pre-enqueued single-step CUDA Graphs in CUDA 12.4/12.8 `IF`/`SWITCH` conditional guard nodes over device-resident `StepControlBlock` so host queues 1–2 steps ahead with zero GPU idle bubble and clean EOS/preemption abort.

*(Coordinator note on Fable's assumptions: Fable inferred ~1K chunks and 8-bit LM head; our actual `apex-v4` baseline already uses `4096` chunks and `--lm-head nvfp4`. All four architectural refinements above remain 100% valid and directly actionable.)*
