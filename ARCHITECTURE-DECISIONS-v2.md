# Inkling-Genesis Architecture Decisions v2.0 (Phase 3 Kernel & Speculation Blueprint)

- **Date**: 2026-12-01
- **Synthesized & Vetted By**: Coordinator (audited against RTX 5090 `450 W` rooflines & Phase 1/2 measurements)
- **Council Round 2 Inputs**: Oracle GPT-6 Pro (`36,940` chars), Carbon High (`gemini-4-carbon-high`, `1,337 s`), Fable 5.2 High (`claude-fable-5-2`, `1,031 s`)

---

## 1. Prefill Pipeline: Silicon Shootout — Adaptive Layer-Major `8K/16K` Span vs Coalesced `M=4096` 3-Pass Wavefront

**Decision (Coordinator Override — Test Both on 450 W Silicon, Ship the Stopwatch Winner!)**:
- All three Round 2 advisors proved `8K` Layer-Major beats a `M=2048` wavefront (`3.42–3.90 MB/tok` vs `5.26–5.98 MB/tok`). **However**, they omitted testing a **genuinely coalesced `M=4096` 3-pass wavefront** (`12,288` rows per core MoE GEMM -> `1.59 MB/tok` core + `1.04 MB/tok` pre/post = **`2.63 MB/tok`**, lower than `8K` Layer-Major's `3.42 MB/tok`!), which now fits easily because Phase 2 dropped idle engine VRAM to **`16.45 GiB`** (`~15 GiB` free!).
- Therefore, in Phase 3:
  1. **Build Adaptive Layer-Major `8K` Span (with 32-Expert-Batch MoE Subtiling) first** as our clean, fast baseline:
     - Never subtile `8K` across tokens (`4 × 2K` reloads all 128 experts 4× below `M_crit = 3,360`). Instead, subtile MoE across **4 batches of 32 LPT-paired experts × all `8,192` tokens** -> every expert weight is streamed **once** at full `M_expert = 512` saturation while MoE activation scratch stays at **`~146 MiB`**!
     - **Verified VRAM Budget** (`H_q = 24, H_kv = 8` GQA `3:1` -> 8 global visits @ 128K FP8 = **`2.06 GiB`**, 40 SWA-1024 rings @ `ring_cap=4096` = `165 MiB`): `16.45 GiB` base + `0.92 GiB` DFlash + `2.23 GiB` 128K KV + `0.85 GiB` `8K` scratch (even 100% FP32 `block_states`) = **`20.45 GiB` (`11.0 GiB` spare on 32 GiB RTX 5090!)**.
     - **Voice Preemption (`< 100 ms` gate)**: Check host-mapped preempt flag between any of the 48 visits (`v -> v+1`); longest single visit (`8K` Global Attention @ 128K) is `<= 9–10 ms` (`10×` faster than `100 ms`).
  2. **Benchmark Head-to-Head on 450 W Silicon**: Once `8K` Layer-Major is running, benchmark `8K` Layer-Major vs `16K` Layer-Major (at `<= 64K` ctx) vs **Coalesced `M=4096` 3-Pass Wavefront** at `T = 4K, 32K, 128K`, and ship whichever actually wins on measured wall-clock under `< 100 ms` voice preemption!

---

## 2. Blackwell `sm_120a` TMA Grouped MoE Prefill (`44` NVFP4 + `4` MXFP8 Visits)

**SM120a Hardware Ground Rules** (verified across all 3 advisors):
- `100 KiB` SMEM/SM (`1 KiB` driver reserve/CTA -> `99 KiB` max for `1 CTA/SM`; **`49 KiB` max/CTA for `2 CTAs/SM`**).
- No `tcgen05`/TMEM, no `wgmma`, no multi-CTA TMA multicast (`1×1×1` clusters only on GeForce `sm_120a`). `UINT8` TMA descriptors on packed nibbles (never `16U4_ALIGN*`).

**Exact Design**:
1. **Head-to-Head Tile Shootout on RTX 5090 (450 W)**: Benchmark two instantiations sharing the exact same PTX core (`mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`):
   - **Candidate A (Fable — `2 CTAs/SM` Ping-Pong)**: `128×128×64`, `5` stages (`45 KiB <= 49 KiB`), `4` MMA warps (`2×2`) + `1` TMA producer warp (`<= 168` regs/thread, `SWIZZLE_32B`), producer-warp SWAR unpack of 4-bit offset scales to `512 B` UE4M3 in SMEM.
   - **Candidate B (Carbon — `1 CTA/SM` Deep Pipe)**: `128×128×128` (`w13`, `4` stages, `86.3 KiB`, `SWIZZLE_64B`) & `128×256×128` (`w2`/dense, `3` stages, `94.3 KiB`, cuts XBAR power by 35–50 W!), `8` MMA warps (`2×4`) + `1` TMA producer warp (`<= 168/224` regs).
   - **Small/Skewed Bucket (`M <= 2048`)**: `64×128×128`, `2 CTAs/SM`, `3` stages (`47.2 KiB <= 49 KiB`), halves M-padding waste.
   - **Coordinator Catch**: Use **borrow-free plain `sub.u32`** (`1`-cycle `IADD3`, guaranteed borrow-free since all E4M3 scales are `[76..126] >= 15`), NEVER `vsub4` (emulated in multi-SASS on SM120)!
2. **Fused `w13` Epilogue (Unanimous)**: Fuse `w13 -> SoftcappedSwiGLU -> Four-Over-Six MAE -> NVFP4 store` directly in registers (`even=gate, odd=up` sit in `(d0, d1)` of each thread -> `0` shuffles for SwiGLU; `WN=32` = `16` post-SwiGLU channels -> `2` butterfly shuffles for `4/6-MAE`), rewriting `sigmoid(g) = fma(0.5, tanh.approx.f32(0.5*g), 0.5)` (`3` SFU ops = `< 10%` SFU duty). Keep `w2` as a separate PDL-chained persistent GEMM reading L2-hot NVFP4 intermediates.
3. **MXFP8 `L20..23` (`mxf8f6f4.m16n8k32`)**: `128×128×64` (`5` stages, `98.6 KiB`) or `128×128×32` (`2 CTAs/SM`, `5` stages `41 KiB`). *(Never `128×128×128` 3-stage = `99.000 KiB` exact overflow leaving 0 B for mbarrier!)*
4. **GPU-Only Persistent LPT Scheduler**: 1-CTA `moe_build_tiles_kernel` (`~2.5 µs`) sorting experts descending by `m_tiles` (`(expert, n_tile)`-major / `m_tile`-minor for L2 weight reuse, interleaving cold BW-bound experts with hot compute-bound experts) + single static 2D TMA descriptor over 16-row-aligned `permuted_A`. Zero host syncs, bit-deterministic outputs (disjoint slots, no float `atomicAdd`).

---

## 3. Clean-Sheet Blackwell `sm_120a` Hybrid FlashAttention Prefill

**Decision (Carbon + Fable Convergence + Unanimous `d_rel=16` Catch)**:
1. **Precision**: Use our verified full-rate **`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` (`967.2 TFLOP/s` WITH FP32 ACCUMULATION!)** for BOTH `Q×K^T` and `P×V` (saves **39–43%** of total 128K prefill time vs GeForce-capped `bf16.f32` `~242 TFLOP/s`!).
   - **`V` Layout & Scale**: Store `V` pages column-major **`[H_kv=8, d=128, page=64]`** with a **constant scale** (outlier-free thanks to `V-RMSNorm`; solves `ldmatrix.trans` 8-bit limitation AND eliminates cross-token shared scale rollback hazards!).
   - **`P_tilde` Dynamic `UE8M0` Scale**: Extract tile-local row-max exponent `e_row` into `sfa` (`UE8M0`) so `P_tilde` scales into `[0, 448]` `E4M3` (zero `2^-9` underflow even at `128K`!) and accumulate `l` from quantized `p_hat` so first-order error cancels.
   - Gate strictly on `genesis verify --parity` at `T=9000` AND `T=32K` (`mean KL <= 0.010`); benchmark directly against a clean BF16/FP32 fallback on our 450 W silicon.
2. **Tile & GQA `3:1` Geometry** *(Verified from `MODEL-MATH.md`: `H_q = 24, H_kv = 8, d_head = 128`)*: **GQA `3:1` Query Folding** -> `Br = 96` (`32` query tokens × `3` Q-heads sharing 1 KV-head load -> `3×` KV bandwidth arithmetic intensity!) or `Br = 192` (`64` query tokens × `3` Q-heads -> `6×`!), `Bc = 64` (exact 1:1 match with 64-tok global pages), `6` or `12` MMA warps (`16` rows/warp, `Q` & `O` in registers) + `1` TMA producer (`4–5` stages `(K, V)` in `<= 82 KiB` SMEM, `1 CTA/SM`). At `128K`, schedule global visits in `16K`-key L2-resident segments swept in lockstep.
3. **CRITICAL Algebraic Shift for `d_rel=16` + Sinks (Zero Overhead on `99.9%` of Tiles)**:
   - Because `bias[h, clamp(q-k, 0..15)]` adds `bias[h, 15]` (non-zero!) to all distant keys, pre-shift:
     - `Delta_bias_log2[h, d] = (bias[h, d] - bias[h, 15]) * LOG2E` for `d < 15`, `0` for `d = 15`.
     - `m_init = (sink[h] - bias[h, 15]) * LOG2E`, `l_init = 1.0f`, `O_init = 0`. *(Verify exact `log_scaling` multiplication order vs `bias`/`sink` against Phase 1 `engine.rs`!)*
   - Run **three straight-line loops** with zero branches in the hot loop: (1) fast unpredicated prefix (`q_min - k_max >= 15`, `2,046 / 2,048` tiles @ 128K -> `0` bias/mask ops!), (2) preceding boundary tile `j_diag - 1` (`Delta_bias` on last 15 keys), (3) diagonal tile `j_diag` (causal mask + `Delta_bias` LUT; plus leading-edge mask for SWA-1024).

---

## 4. DFlash 2 Sampled Acceptance (`α`) & Ultra-Wide Copy-Spec (`W = 512 → 2048`)

### 4.1 DFlash 2 Sampled Acceptance Audit & Lossless Fixes
1. **Run the 4-Counter Diagnostic First** (200 code prompts @ `T = 0.8, top_p = 0.95`, same prefixes greedy vs sampled):
   - Log per-position `α_i`, modal vs non-modal predecessor `α_i`, empirical `α` vs `E[1 - TV(p, q)]` & `E[p(x̂)]`, and nucleus-cliff rejections (`p_raw > 0, q_top_p > 0, p_top_p == 0`).
   - Run **prefix-invariance test**: extending speculative suffix must NOT alter earlier logits (catches batch-wide scale leaks!).
2. **Exact Lossless Remedies** (`x ~ p_target` 100% preserved):
   - **Exact DFlash 2 conditioned proposal `q_i`** (or **Gumbel-max CRN** keyed by `(seed, abs_pos)` so sampled verification becomes a deterministic equality test with bit-exact spec-on == spec-off verification!).
   - **Uncapped/Smooth Draft Proposal**: Keep target `p` at exact `(T=0.8, top_p=0.95)`, relax draft `top_p_draft = 0.99` + position-annealed `T_draft(i)` to kill nucleus-cliff rejections.
   - **Entropy-Triggered 2-Branch Token Tree inside `W=16` IR**: At first split `H(q_j*) > 0.6` (`max q < 0.75`), branch top-2 tokens with recursive residual rejection sampling (virtually free on RTX 5090 bandwidth curve).

### 4.2 Ultra-Wide Copy-Spec (`W = 512 → 2048`) Exact Transactional State Machine
1. **Two Clean Modes**: Narrow DFlash (`W = 4..16`) OR Ultra-Wide Copy-Spec (`W = 512..2048` through prefill kernels — because any `W >= 32` sweeps all 128 experts for `~19–22 ms`, widen to match available source!).
2. **Exact O(1) Commit/Rollback Across All 4 Subsystems**:
   - **(a) Global 64-Tok Paged FP8 KV**: Constant/per-token scale -> write in-place at `[L, L+W)`; rollback = `seq_len = L + k + 1` (O(1), `0` copies).
   - **(b) 40 SWA-1024 FP8 Rings**: Bump `ring_cap` from `2048 -> 4096` (`+82.5 MiB` total — `0.25%` of 32 GiB VRAM!) so `R >= 1024 + W_max` (`W_max = 2048`) holds with **TRUE zero-copy O(1) rollback** and zero risk of clobbering retained SWA history!
   - **(c) 192 `sconv4` 3-Token Histories**: Keep `conv_committed[192][3, D]` (`~1.2 MiB`) read-only; write `sconv_tape[192][W, D]` (`204 MiB` @ `W=512`, `408 MiB` @ `W=1024`) into **idle `8K` prefill arena** (`0` extra VRAM!) + `~8 µs` 1-grid stitch kernel on commit! For `W=2048`, either `816 MiB` aliased tape OR 64-tok checkpoints (`38 MiB` + `<= 63`-tok fixup).
   - **(d) AttnRes `block_states` + DFlash Tap**: `block_states` rollback = NO-OP; save DFlash target-feature taps for rows `0..k-1` only (drop rejected row `k`).
   - **(e) Streamed LM-Head Verification (Oracle Catch!)**: Never allocate `[2048 × 128K]` FP32 logits (`1 GiB`). Stream LM-head argmax/verify in `64`-row strips, stopping immediately on first mismatch `k`!
3. **Zero-Cost Async Host Recurring-Substitution Predictor**:
   - Rolling-hash 8-gram source index (`~2 MB` @ 128K) built during prefill; runs on background CPU thread during GPU step (`< 5 µs`, never blocks!).
   - Arming gate: enter wide sweep only after `>= 16–24` consecutive source matches + exponential backoff on `k < 16` (normal prose/novel code stays 100% on narrow DFlash!).
   - **Byte-Level Confirmed Edit Table (`CET`, `count >= 2` hysteresis, `32-byte` L1d Bloom filter)**: Diff source vs output at **byte level** (`foo -> bar`, retokenizing surrounding word for `.foo`/`_foo` boundary splits!), promote only at `count >= 2` (`>= 80%` consistency), 1-cycle Bloom skip for non-edited tokens, auto-specialize on mismatch inside strings/comments.

---

## 5. Native PEFT LoRA Adapter Support (`harness-hub/Inkling-2-Mini-pi-adapted`)

- **Motivation**: `harness-hub/Inkling-2-Mini-pi-adapted` (`51.0 MiB`, `r = 32`, `lora_alpha = 64`, `use_rslora = false`, targeting **only dense `q_proj, k_proj, v_proj, o_proj`** — zero MoE weights touched) cuts output tokens by **38–40%** and tool calls by **22–33%** on coding-agent tasks (`Terminal-Bench 2.1` & `SWE-bench Pro`), multiplying directly on top of engine `tok/s`.
- **Serving Architecture — Dual Pre-Merged Per-Row FP8 Attention Banks (`0.00 µs/step` Overhead!)**:
  1. **Why Dual Pre-Merged Beats Runtime Punica LoRA**: All 24 physical layers of `Q/K/V/O` in Per-Row FP8 + FP32 row scales occupy only **`432.7 MiB`** (`1.3%` of 32 GiB VRAM, out of `~15 GiB` free). Runtime BF16 LoRA would stream `53.5 MB/step` and cost `60–80 µs/step` (`3–4%`). Instead, keep **Bank 0** (`inkling-2-mini`, base) and **Bank 1** (`inkling-2-mini-pi`, merged `W' = W_bf16 + 2.0 * (B @ A)` in FP32 **once per physical layer 0..23** with fresh Per-Row FP8 scales) resident side-by-side, sharing 100% of MoE experts, embeddings, LM head, norms, controllers, and CUDA Graph topology!
  2. **Zero-Graph-Explosion Switching**: Kernels read `Q/K/V/O` weight + scale pointers from a tiny device bank table indexed by immutable per-step `adapter_bank_id` (never mutate a global pointer while queued work can read it). Switching between voice (`Bank 0`) and coding (`Bank 1`) takes `~10 µs` with **`0.00 µs/step` runtime tax** and a bit-identical base voice path.
  3. **Global-8 Radix KV Namespace Isolation**: Seed the Radix root with `hash(base_quant_rev, adapter_safetensors_sha256, scale)` so base and adapted KV pages never collide (they diverge at Visit 0, Token 0), and use namespace-aware LRU eviction so coding bursts never evict warm voice prefixes.
  4. **JSON-Escape-Aware Copy-Spec**: Make the Copy-Spec matcher JSON-escape-aware (`\n`, `\"`) so verbatim code spans inside `pi`/`edit` JSON tool arguments match unescaped source context cleanly.
- **Empirical Verification Gates (Test Before Adopting)**:
  1. **Quantization Parity Gate**: Measure KL of Pre-Merged Per-Row FP8 Bank 1 vs BF16-merged reference on `>= 2,000` tokens of `pi` rollouts (`mean KL <= 0.010`); only if merging degrades KL do we fall back to frozen FP8 + runtime BF16 LoRA (`25.5 MiB`, `60–80 µs/step`).
  2. **DFlash 2 Acceptance Gate**: Measure `τ` (tokens/cycle) on 50 `pi` trajectories (break-even allows up to `38%` `tok/s` drop). If `τ` drops `> 10–15%`, test 5-minute closed-form ridge alignment on DFlash's `hidden_proj` first before any drafter LoRA distillation.
  3. **Routing & Training Policy**: Expose explicit dual model IDs (`inkling-2-mini` base for voice/chat, `inkling-2-mini-pi` for coding agents with `reasoning_effort=high`, no user-facing intermediate `λ`). Treat `pi-adapted` as off-the-shelf (`UltraTerminals` AsyncGRPO took 4× B300s); align local coding tool schemas to `pi`'s 4 tools (`read`/`bash`/`edit`/`write`) for `$0`, and reserve Bank 2 (`+432 MiB`) for a future `< 30 min` local SFT/DPO Voice Persona LoRA if desired.


