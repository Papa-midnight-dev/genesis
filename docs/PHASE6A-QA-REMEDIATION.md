# Phase 6A — Full 6-Model Adversarial QA Remediation (`QA-1` through `QA-5`)

**Owner**: Creative Director -> `qwen4-builder` (`Gemini 4 Neon High`)
**Base Commit**: `afb4290` (Phase 5B complete)
**Source**: 6-Model Pre-Release Adversarial QA Audit (GPT-6.2 Sol XHigh, GPT-6.2 Astra High, Claude Opus 5.5 High, GPT-6 Pro Oracle, Gemini 4 Carbon High, Claude Fable 5.2 High).
**Mission**: Remediate **100% of real P0 & P1 findings (`D1`–`D18`)** with dedicated regression tests, ZERO quality or speed regressions (and major live `C=64` HTTP soak speedup!), `0` spills across 100% of `.cu`, `0` Rust warnings, `4x compute-sanitizer` clean, `0` stray GPU processes, and `0` PII!

---

## Bundle QA-1 — CUDA Kernel Safety, Alignment, Exact RoPE & Deterministic Top-K (`D1, D2, D3, D11, Vision __restrict__`)
1. **QSA Score Stride 16-Byte Alignment (`D2`: `qsa_sparse_attn.cu:2603, 2611`, `qwen4_engine.rs:629`, `ops_qwen4.rs:1345`)**:
   - Compute `score_stride = (max_blocks + 7) & !7` (padded to 8 FP16 elements = 16 B), size `d_qsa_scores` with `score_stride`, and pass `score_stride` consistently to all score producers and Stage-2 selectors so `uint4` loads/stores are ALWAYS 16-byte aligned even at `max_seq_len = 4100` (`max_blocks = 1025`).
2. **GDN Multi-Thread Publication Fence (`D3`: `gdn_deltanet.cu:919, 936, 945`)**:
   - Ensure ALL 16 writer threads in each CTA call `__threadfence()` BEFORE `__syncthreads()` and thread 0's completion `atomicAdd` (or use `cuda::atomic_ref` release/acquire / separate RMSNorm), so the last CTA is mathematically guaranteed to observe every producer thread's `core_out` stores on Blackwell!
3. **Exact Batch RoPE Constant (`D11a`: `qwen4_batch.cu:143, 153`)**:
   - Fix `0.5036905469586416` -> exact `ln(1e7)/32 = 0.5036904890924475` (and `ln(1e7)/64 = 0.25184524454622375` where applicable — share exact FP64 constants between single & batch QSA and DFlash2!) so `1M` RoPE has `0.000000` phase drift across slot transfers!
4. **Deterministic Exact-Score Cutoff Refinement (`D11b`: `qsa_sparse_attn.cu:1759`, `qwen4_batch.cu:1028`, `qwen4_batch.cu:1438`)**:
   - In sparse prefill QSA top-512, batch QSA top-512, and full-vocab batch draft top-16: refine the coarse threshold bucket using ALL score bits and deterministic ascending ID tie-breaking (NO non-deterministic atomic arrival fill `atomicAdd(&s_eq_cnt, 1u)` that can drop a higher-scoring block or alter ties!).
5. **Layout A Fallback Scratch Sizing (`D1`: `qwen4_engine.rs:1101, 1333, 2423`)**:
   - Size `d_moe_h_mid` / `d_moe_y9` for `max_batch_tokens` when `dense_layout == LayoutA`, OR enforce `chunk_size <= 64` for Layout A prefill so Layout A NEVER writes past scratch!
6. **Vision Residual Aliasing & Numerical Guards (`qwen4_vision.cu:67`, FP4/E4M3)**:
   - Make `res_opt` non-`__restrict__` (explicit in-place residual support) in `qwen4_vision.cu`.
   - Audit FP4/E4M3 quantizers for `amax > 0.0f ? ... : 0.0f` zero-block safety and `.satfinite` on E4M3 conversions; range-check GPU-returned token IDs (`tok < VOCAB_SIZE`) before host PLE/embed table indexing!

## Bundle QA-2 — Speculative Math `0.0000`-TVD Perfection & Independent RNG (`D7, D8, D9`)
1. **Eliminate Post-Draw Sampling Bias (`D7`: `qwen4_scheduler.rs:1570`, `qwen4_dflash2.rs:1932`)**:
   - Restrict `cum_conf` adaptive width strictly to **greedy (`T=0`)** decoding! For **sampled (`T>0`)**, ALWAYS use pre-draw/fixed width (`W=8` on `C=1`, `W=4/6` on batch) so the width decision NEVER depends on the already-sampled proposals of the current block (`0.0000` TVD mathematically!).
2. **Fix RNG XOR Self-Cancellation & Prefill/Round-0 Collision (`D8`: `qwen4_scheduler.rs:285, 1327, 1436, 1475, 1679`, `qwen4_batch.rs:3185`, `qwen4_batch.cu:241`)**:
   - Define distinct RNG domain mixers (`DOMAIN_PREFILL`, `DOMAIN_TARGET_VERIFY`, `DOMAIN_DRAFT_PROPOSAL`) and apply a single monotonic per-request counter ONCE (NEVER XORing `round * 0x9E3779B97F4A7C15` in both scheduler and CUDA kernel!). Preserve counter across promotion/demotion/compaction.
3. **Single-Launch Mixed `(T, top_p, greedy)` Batch Verifier + Exact Nucleus Parity (`D9`: `qwen4_batch.cu`, `qwen4_batch.rs:4879`, `qwen4_dflash2.cu:1381`, `qwen4_engine.rs:5804`)**:
   - Unify `pub const GREEDY_EPS: f32 = 1e-5;` and `is_greedy(t) -> t <= GREEDY_EPS` across HTTP, scheduler, `Qwen4Engine`, and `Qwen4BatchEngine` (HTTP normalizes `t <= GREEDY_EPS` to `0.0`).
   - Replace the O(G*C) `for &(tb, pb) in &groups` loop in `step_speculative_mixed` with **ONE** single-launch `qwen4_batch_block_verify_bf16_mixed` kernel reading per-stream `d_stream_temp[c]`, `d_stream_top_p[c]`, and `d_stream_greedy[c]` (writing each stream's `n_acc[s]` and `bonus_tok[s]` exactly once!).
   - Match the exact target nucleus distribution across `C=1` GPU, `C=2..64` GPU, and CPU reference: deterministic cutoff + **lowest-ID tie-break** on boundary ties, remove `cut24` mismatch when `top_p >= 1.0`, add explicit zero-mass residual fallback (`if !(rsum > 1e-30f)` sample from `p` / argmax, clamping output ID to `[0, V)`), and in `q4df_candidate_selector_kernel` / batch selector validate/compact finite candidate support and handle empty/degenerate rows cleanly without OOB codebook reads!
   - When `draft_temp <= 0.0` with a sampled target in `qwen4_batch.rs:3516`, emit exact `LeviathanRowDesc::from_point_mass` descriptors so direct callers never read stale/zero descriptors!

## Bundle QA-3 — Dual-Speed Scheduler, Demotion Flush, Stash Ownership, DFlash2 Ring & Live Soak Speed (`D4, D5, D6, D14, D16`)
1. **Fix Demotion Flush Order (`D5`: `qwen4_scheduler.rs:837`, `qwen4_batch.rs:4178, 4507`)**:
   - Call `export_slot_into_engine(0)` (which calls `flush_all_diaries()` while `active_c > 0`!) and synchronize BEFORE calling `batch.set_active_c(0)`!
2. **Make `swap_remove_batch_stream` Fallible (`D4`: `qwen4_scheduler.rs:960–978`)**:
   - Guard `if batch_streams.is_empty() { return Ok(()); }`. Return `Result<()>`, propagate `batch.copy_stream_slot(last, idx)?`, ONLY swap/pop host `batch_streams` AFTER GPU copy succeeds; on error, emit error events to affected batch streams and reset the batch cleanly!
3. **Exclusive Stash Slot Ownership & Non-64 Preemption Safety (`D6`: `qwen4_scheduler.rs:1007–1044`)**:
   - Track `reserved_stash_slot: Option<usize>` explicitly in scheduler state; enforce `effective_batch_cap = batch_cap.saturating_sub(usize::from(reserved_stash_slot.is_some()))` on ALL admissions!
   - Only take `BatchSlot(stash_slot)` when `reserved_stash_slot.is_none() && active_batch_len + 1 < batch_cap` (using `if let Some(batch) = backend.as_batch_mut()` — NO `.unwrap()`!), leaving room for the preempting voice request to decode without clobbering the stash; otherwise fall back to `HostSnap` (flushing `eng.flush_pending_commit()?` unconditionally on BOTH paths!).
   - Align preemptible prefill chunk sizes cleanly to multiples of `64` (rounding configured chunk sizes to a multiple of `64`, min `64`) AND release `reserved_stash_slot` / drop paused snapshot immediately if the paused client disconnects!
4. **DFlash2 Ring Parity (`512 <-> 2048`, `W=1`, Contiguous Wrap-Span Copy, Error Propagation) (`D14`)**:
   - Track `valid_ctx_len` separately from absolute RoPE `pos` in `Qwen4DFlash2Drafter` & `qwen4_dflash2.cu` (`swa_len = min(valid_ctx_len, 2048)` while RoPE uses `blk_pos0 = pos`), so `512 -> 2048` demotion NEVER attends to `1,536` stale rows!
   - Replace the `5,120`-call per-row loop (`qwen4_batch.rs:4484, 4618, 4314`) with **1–2 contiguous wrap-span `memcpy_dtod_async` calls per layer**!
   - Append accepted taps on `W=1` greedy batch steps (`commit_batch_accepted(..., self.dflash.is_some())`), propagate `append_context_taps_graphed(...)` errors with `?` (NEVER `let _ =`), ensure `C=1` `W=1` fallback updates `d_dflash_taps` (using `verify_tokens_greedy`/`verify_tokens_logits` with `W=1` or writing taps inside `decode_step_sampled`), and sub-chunk `on_chunk_taps` in `prefill_single_chunk_with_vision` when `c_len > dflash_taps_cap`!
5. **Fix Live `C=64` Soak `min_rem_toks` Collapse & Server CopySpec (`D16`)**:
   - In `qwen4_scheduler.rs:1687–1701`, do NOT clamp `spec_w` across all 64 streams by `min_rem_toks`! Compute `spec_w` from `target_w.min(min_rem_seq)` (keeping `DFlash 2 W=4/6` active even when 1 stream has `remaining_tokens == 1`), and let `emit_stream_tokens` truncate per stream at `max_tokens`!
   - In `qwen4_scheduler.rs:1480`, allow server `--drafter copy-spec` to pass `max_w = 16.min(max_rem_seq)` (or adjust proposal request width to `>= 16`) so CopySpec actually arms and fires copy rounds over HTTP!

## Bundle QA-4 — Bounds Safety, Pinned Staging, Layout/Vocab Guards & Exact VRAM/Cache Budgeting (`D10, D12, D13, D17`)
1. **Per-Stream Bounds Checks (`D10`: `qwen4_engine.rs:4982`, `qwen4_batch.rs:3718, 3775, 4766`)**:
   - Enforce `pos + w <= max_seq` for EVERY active stream BEFORE staging or launching any kernel (`verify_tokens_logits`, `step_plain`, `step_speculative`, `step_speculative_mixed`, `profile_step_stages`, `export_slot_into_engine`); retire streams at `pos >= slot_cap` before stepping!
2. **Pinned Persistent Staging + Completion Events (`D13`: `qwen4_batch.rs:2249, 3055, 3612, 4823`)**:
   - Use persistent pinned staging buffers for batch metadata (`tok_stream`, `tok_pos`, `tok_local_w`, `stream_*`, `ctx_pos`) and wait on H2D completion events before reusing pinned embedding/PLE staging across multi-chunk `prefill_prompts`!
3. **Full-Vocab Batch & Layout Guards (`D12`: `qwen4_batch.rs:3471, 2493, 2980`, `qwen4_engine.rs:4767`)**:
   - Select full-vocab head in `qwen4_batch.rs:3471` whenever `hot_id_map` is `None` (fixes `hot_vocab=248320` panic!).
   - Route `LayoutA` and `LayoutBStrict` cleanly to `C=1` verified single lane (`auto_bound` returns `1`), and reject/plain-fallback sampled `LayoutA` CopySpec so it never reads unwritten `d_verify_out_pair`!
   - Explicitly reject execution of `Qwen4-27B` Dense with a clear error message until dense weights/kernels exist (keep config recognition test labeled accurately as config/schema readiness!).
4. **Exact VRAM Auto-Bound, Pre-Capture Cache Budget, Snapshot Validation & `prune_upward` (`D17`)**:
   - Fix `auto_bound_qwen4_max_concurrent` (`qwen4_scheduler.rs:135–144`) using exact allocator byte math (**`6,090 B/tok`** for FP4 QSA KV + `k_bar` + GDN `S`/diary + single engine + scratch + `--vision` reservation + desktop headroom!).
   - Pre-compute `estimated_snapshot_bytes` BEFORE calling `capture_prefix_snapshot` (skip immediately if `max_host_bytes == 0` or `est > max_host_bytes`!).
   - Make `Qwen4PrefixSnapshot` fields read-only getters and validate every exact buffer length/alignment/kv_mode before the first DMA in `restore_prefix_snapshot`!
   - Fix `Qwen4RadixCache::prune_upward` (`qwen4_radix_cache.rs:217, 268`) to accept `protect: Option<usize>` and stop before pruning the protected insertion node!
   - Fix double-counting of `df_mx` in `qwen4_batch.rs:1797` VRAM ledger!

## Bundle QA-5 — Multimodal Vision Ordering/Cache Isolation, HTTP/SSE Parity & Independent Regression Suite (`D15, D18`)
1. **Multimodal Ordering, Media Validation & Prefix-Cache Isolation (`D15`)**:
   - Extract image URLs from the **exact post-reordered** chat message list (same order as `<|image_pad|>` rendering!) so out-of-order tool-result images NEVER swap!
   - Return `HTTP 400` on unsupported `video`/`audio` parts, image parts with missing URLs, or image count mismatch; validate image dimensions from header BEFORE full pixel decode (decompression-bomb cap, e.g. `<= 16.8 MP` / `4096x4096`)!
   - Strictly cap `Qwen4RadixCache` lookup & insertion strictly BEFORE the first `<|vision_start|>` token (zero cross-tenant image collision, zero mid-image split!).
2. **HTTP/SSE Parity, Tool Parsing & Soak Harness Integrity (`D18`)**:
   - Reject non-finite `temperature`/`top_p` (`1e39 -> inf`) at HTTP layer (`HTTP 400`).
   - Run the identical terminal stop-string filter on `dec_tail` flush in BOTH JSON `/v1/completions` and SSE!
   - Preserve explicit `stop` finish_reason consistently between SSE and JSON when a stop string matches after a tool call!
   - Return `Result` on malformed trailing tool parameters (falling back to raw text consistently across JSON and SSE instead of dropping content!).
   - Fix soak harness (`gpu_qwen4_phase5b_server.rs:222`) to FAIL on any SSE `error` JSON object before `[DONE]`, malformed chunk, or worker join error!
3. **Dedicated Phase-6A Adversarial Regression Suite (`gpu_qwen4_phase6a_qa.rs` + CPU tests)**:
   - Prove EVERY SINGLE fix permanently:
     1. Misaligned `max_seq_len = 4100` sparse prefill & `W=4/8` verify under `compute-sanitizer --tool memcheck` (`0` errors!).
     2. Exact FP64 single-vs-batch RoPE parity at `2K` & `1,048,575`, plus deterministic QSA top-512 exact-score tie-break at `512` & `513` blocks (`pos=2044..2056`).
     3. Independent FP64 enumeration of `BlockVerify` (`C=1` & `C=2..64` mixed `T=0/0.5/0.8/1.0`, `top_p=0.5/0.95/1.0`) covering exact logit ties, `top_p=1.0` tail, zero-mass residual `rsum=0`, degenerate NaN/`-inf` candidate rows, pre-draw fixed-W vs post-draw bias elimination, and non-cancelling RNG across prefill + consecutive rounds!
     4. Dual-speed `C=1 -> batch -> C=1` promotion/demotion & `stash_collision_torture` (`cap-1` active + voice preemption + 2nd pause + client RST during pause), `512->2048` DFlash2 valid-window parity + `W=1` tap continuity, `swap_remove` error path, `hot_vocab=248320` at `C=2`, `pos+W` exact-boundary rejection, and `Qwen4RadixCache::prune_upward` ancestor eviction!
     5. Out-of-order multimodal tool-result images + distinct same-size image prefix-cache isolation + `HTTP 400` bad media/non-finite temp + JSON vs SSE flush-stop & `stop`/`tool_calls` finish-reason parity!
     6. Re-run the hardened 7-check live server gauntlet + matched live HTTP `C=64` throughput check (proving the `min_rem_toks` fix recovers live multi-stream throughput dramatically with `0` SSE errors and `0.000 GiB` drift!).

---

## Hard Exit Gates (ALL Mandatory Before Commit)
1. **ALL Phase-6A Adversarial Regression Tests PASS** (CPU + GPU + Server).
2. **ALL Existing Phase 2 / 3 / 4 / 5A / 5B Regression Suites PASS** (0 regressions!).
3. **100% Zero Spills**: `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v` across ALL `26/26` `.cu` files = **`0` stack frame, `0` spill stores/loads**.
4. **Zero Rust Warnings & Pure-CPU Tests**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` + `CUDA_VISIBLE_DEVICES="" RUSTFLAGS="-D warnings" cargo test --workspace` 100% PASS.
5. **4x `compute-sanitizer`** (`timeout 180`, `--error-exitcode 1`): `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across ALL Qwen 4 kernel harnesses + `memcheck` on `max_seq_len = 4100`!
6. **Zero Stray GPU Processes**, `STATUS.md` updated with complete Phase-6A 6-Model QA Remediation ledger (`D1`–`D18`), and clean `Papa-midnight-dev` commit (`0` PII).
