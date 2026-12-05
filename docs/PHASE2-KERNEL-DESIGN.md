# Qwen4-GENESIS — Phase 2 Kernel Design & Exit Gates (`sm_120a`, RTX 5090)

**Status:** Locked Director Specification (synthesized from 5-Model Council + 4 World-Crown Research Tracks + Phase 1 Golden Oracle & Empirical `DFlash2` Probe).

---

## 1. Phase-2 Mission & Architecture Locks

Build, verify, sanitize, and graph-accelerate the **4 core Qwen 4 `sm_120a` kernels** + **ModelOpt NVFP4 Split-Expert MoE (with Virtual Expert `#256` `shared_expert`)** into a clean, modular **`Qwen4Engine`** achieving **full 40-layer end-to-end `W=1` decode** with exact golden parity (`Layout A` & `Layout B` + native `fp4_e4m3_block16` QSA KV), **0 register spills**, **4× `compute-sanitizer` clean**, and **`>= 440–470+ tok/s` (`Layout B` @ 4K)**.

### Non-Negotiable `sm_120a` Invariants (Do NOT Violate)
- **Homogeneous non-cluster PDL CUDA Graphs**: `clusterDim=(1,1,1)` on every kernel in the decode graph (no cluster/non-cluster GPC drain penalty); ALWAYS use `asm volatile(... ::: "memory")` or `cudaGridDependencySynchronize()` for PDL.
- **Coherent loads on mutable state**: Reserve `ld.global.nc.v4.u64` strictly for **immutable weights**; ALWAYS use coherent `ld.global.v4.u64` / `st.global.v4.u64` for mutable GDN `S`, KV cache, indexer cache, and scratch!
- **Zero Spills (`ptxas -v`)**: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on 100% of `.cu` files.
- **Keep `0 MiB` persisting L2 default** (do NOT pin `shared_expert` or `54 MiB` in L2).
- **Fixed device step metadata struct**: Zero `cudaGraphExecKernelNodeSetParams` updates per decode step!

---

## 2. Exact Specifications for the 4 New Kernels + MoE Adaptation

### Kernel 1: `crates/genesis-cuda/kernels/gdn_deltanet.cu` (30 Layers)
- **Canonical State Layout**: `V`-contiguous **`S[B, 32, 128, 128]` FP32** (`60 MiB/seq` across 30 layers, `512 B` per `k`-row, 128B-aligned; **FP32 master is non-negotiable** — BF16 RTN freezes decay past 177 tokens!).
- **Decode & Future Verify Tiling**:
  - `C <= 2`: Tile `[128 K, 16 V]`, `Grid = (B, 32, 8)` (`256` CTAs/layer at `C=1`), `4` warps (`128` thr), `16` `S`-regs/thread (`~56` regs total, `0` spills, coherent `ld.global.v4.u64` / `st.global.v4.u64`).
  - `C >= 8`: Tile `[128 K, 128 V]`, `Grid = (B, 32, 1)`, `8` warps (`256` thr), `64` `S`-regs/thread (`~102` regs, fuses plain-`w` `RMSNormGated(sigmoid(z))` in-CTA!).
- **Fused Math & Correctness**:
  - Position-addressed `conv1d(k=4, d=1)` ring `[3 + W_max, 8192]` BF16 → `SiLU` → split `[Q(2048) | K(2048) | V(4096)]`.
  - **CRITICAL**: V-head `h_v` maps to K-head **`h_v >> 1`** (`repeat_interleave(2)`, NOT `h_v % 16`!).
  - FP32 `A_log`, `dt_bias`, `a`, `b`: `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`, `alpha = exp(g)`.
  - FP32 L2Norm on Q & K (`eps = 1e-6`), then **`q *= 1.0f / sqrtf(128.0f)` AFTER L2Norm**.
  - Recurrence: `S = alpha * S; kv = S^T k; delta = beta * (v - kv); S += k ⊗ delta; o = S^T q`.
  - **SOLE plain-`w` RMSNorm**: `linear_attn.norm` (`[128]`) uses **`w` (NO `+1`)** and **`sigmoid(z)`** output gate (`output_gate_type = "sigmoid"`, NOT `silu`)!
  - **Phase-4 Forward-Compatible Hook**: Include the clean **Replay-at-Next-Step** diary parameters (`diary_k, diary_delta, diary_alpha, k_prev`) so Phase-4 `W=2..8` verify replays `1..k_prev` via pure elementwise `S_reg = fmaf(alpha_diary[t], S_reg, k_diary[t] * delta_diary[t])` with `1R + 1W` total `S` traffic and `0` snapshots!
- **Prefill (`T=64` golden + Phase 3)**:
  - Clean `chunk=64` WY prefill keeping `(I + T)^{-1}` triangular solve in **FP32** using safe `exp(G_t - G_i)` (`i <= t`), BF16→FP32 `mma.sync.m16n8k16` (no FP8 solver drift!), and fused output `O = (Q·S^T)⊙decay + tril(QK^T⊙Γ)·v'`.

### Kernel 2: `crates/genesis-cuda/kernels/qsa_sparse_attn.cu` (10 Layers + Optional MTP)
- **Native QSA KV Cache (`fp4_e4m3_block16`) + Exact FP8/BF16 Parity Mode**:
  - Implement **native Qwen 4 `fp4_e4m3_block16` KV** (`E2M1` + `E4M3` per-16 scale along `d=256`, no global scale, `144 B/head/tok` = **`5.625 GiB` @ `1M`**!) AND an exact `--kv-dtype bf16|fp8` mode so we verify bit-tight parity against `benchmarks/golden_qwen4/` (which uses BF16 KV) AND measure exact KL of native `fp4_e4m3_block16` vs BF16 KV!
- **Transactional Pending Raw-K (`SGLang #46125` Immune)**:
  - Read-only `3`-slot `tail_raw_k[B, 10, 3, 128]` BF16 (`7.5 KiB/seq`). Virtual view `[tail_raw_k[0..rem_0], k_raw_new[0..W]]` completes 4-token blocks ONLY at `b >= b_0`; commit copies only the new `(rem_0 + n_acc) % 4` tail entries.
  - Block key compression: FP32 mean of 4 raw keys → cast to BF16 → **bias-free offset `(1+w)` `k_layernorm`** → **FP64 range-reduced partial RoPE-64** (`double angle = fmod((double)pos * (double)inv_freq, 2.0 * M_PI)` before `sincosf`!) at **`pos = 4b`** (first token of block `b`).
- **Zero-Sort `sm_120a` Top-512 Indexer (`qsa_indexer_topk`)**:
  - Short-circuit `N_comp <= 512` (`ctx <= 2,051`): emit `0..N_comp-1` (`0 µs`).
  - **Partition ONLY along compressed-block axis** (NEVER split 128-dim dot before `ReLU`!).
  - Score `s_{t,b} = (1/sqrt(128)) * sum_{h=0..3} ReLU(q_h · k̄_b) >= 0`.
  - Stage 1: stream `k̄_b` (`LDG.256` coherent), accumulate `s_{t,b}`, build 11-bit `uint32` FP32-bit SMEM histogram (`< 36 KiB` SMEM — NEVER `128 KB`!). Stage 2: find threshold bin `bin_star`, refine boundary ties deterministically by block ID, bitonic-sort 512 winners ascending!
- **Operand-Swapped `N=8` `d=256` Sparse Attention (`qsa_sparse_attn`)**:
  - Zero-copy interleaved `[q(256) | gate(256)]`: read `q` at stride 512 (`q_norm(1+w)` + FP64-reduced partial RoPE-64 + interleaved MRoPE `[11,11,10]`), leave `gate` untouched in `q_proj_buf`.
  - **`swapAB` (`K @ Q^T` & `V^T @ P`)** mapping `8` GQA Q-heads onto `N=8` (`m16n8k32` `QMMA.SF` / FP16 MMA) with Split-K (`64..128` CTAs at `C=1`) → only `16` FP32 `O`-regs/thread, `0` spills!
  - Fuse `O_final * sigmoid(gate)` in the Split-K LSE reduction / attention epilogue before `o_proj`.

### Kernel 3: `crates/genesis-cuda/kernels/hyper_conn.cu` (80 Layer Sites + 1 Final Mixer)
- **Exact Math**: Grouped `(1+w)` RMSNorm (`group_size=2048` over `8192`), `a = silu((W_down @ n)/4)`, `inj = 2*sigmoid((W_inj @ n)/4)`, `mixed = 0.25 * sum_{s=0..3} (sigmoid(W_up @ a)_s * n_s)`, `R' = R + inj_s * y`. **No final RMSNorm after `hyper_connection_mixer`**!
- **2-Kernel Cross-Site Fusion + Offline Algebraic `(1+w)` Fold**:
  1. Fuse `R' = R + inj * y` + deterministic per-CTA sum-of-squares partials directly into `out_proj` / `o_proj` / MoE combine epilogue (zero float atomics!).
  2. Fold `(1 + w_norm)` offline from **BF16 masters** into concatenated `[260, 8192]` `W'_down || W'_inj` before MXFP8 packing! Run `260`-CTA per-stream split-K (`LDG.256`), emitting `a` and `inj`.
  3. Pack `W_up [8192, 256]` channel-interleaved across all 4 streams (`[64_blocks, 4_streams, 32_ch, 256]`) so each CTA computes `sigmoid(W_up @ a) * n` and reduces `0.25 * sum_s` **100% CTA-local** without ever materializing `[T, 8192]` gates!
  4. **DFlash2 Tap Hook (Zero Extra FLOPs!)**: At `layers[20, 24, 28, 32, 36]` (`L+1` for `L ∈ [19, 23, 27, 31, 35]`), optionally tee the already-computed `[T, 2048]` `attn_hyper_connection.mixed_input` into the DFlash2 tap buffer (`5 × 2048 = 10,240`)!
  5. **Empirical Precision Gate**: Test BOTH **Layout B (MXFP8 HC)** and **Layout B-BF16HC (BF16 HC, `+310 MiB`)** against `benchmarks/golden_qwen4/` KL — keep MXFP8 HC only if KL stays cleanly `< 0.012` and Top-1 `>= 99%`!

### Kernel 4: `crates/genesis-cuda/kernels/ple_ngram_mtp.cu` (Layer 1 PLE)
- **Host Overlap**: Gather `T × 2 KiB` FP8 PLE rows via `ple_host.rs` (2–4 pinned host threads + `_mm_prefetch`) into a contiguous pinned host buffer, then issue **one `cudaMemcpyAsync`** overlapped on an H2D stream behind Layer 0 (**NEVER** scattered GPU UVA loads!).
- **GPU Kernel (`layers.1`, BEFORE `layers.1.attn_hyper_connection`)**:
  - Dequant FP8 `E` (`* weight_scale`), compute `key_proj[8192,2048]` & `value_proj[2048,2048]`, grouped `(1+w)` RMSNorm (`norm_key`, `norm_query`), `g_s = dot(k_s, q_s) / sqrt(2048)`.
  - **CRITICAL ORACLE FIX (NO `copysignf`!)**:
    `float sg = (g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f)) * sqrtf(fmaxf(fabsf(g), 1e-6f));`
  - `u = sigmoid(sg) * v` (`[T, 4, 2048]` → `[T, 8192]`), grouped `(1+w)` `norm_conv(u)`.
  - **Dilated causal `conv1d(k=4, dilation=3)`** over position-addressed ring `[9 + W_max, 8192]` (taps `t-9, t-6, t-3, t`, zero-padded before `t=0`), then `R += u + silu(conv_out)`.

### MoE Adaptation (`decode_batch.cu` + `ops_moe.rs`)
- **Zero Double-Quantization ModelOpt NVFP4**: Pack `gate_proj` + `up_proj` **8-row pair-interleaved** (`[g0..g7, u0..u7]`) keeping ModelOpt E2M1 nibbles & E4M3 scales **bit-identical**; apply independent `s2_gate[e]` and `s2_up[e]` to their respective FP32 accumulators BEFORE `SiLU(g) * u`!
- **Router (`[257, 2048]` BF16)**: Top-8 FP32 softmax (`norm_topk_prob = true`) on rows `0..255`, plus `sigmoid(shared_expert_gate · x)` on row `256` (outside top-8 normalization!).
- **Fuse `shared_expert` as Virtual Expert `#256`** inside the persistent `Grid=680` Union MoE worklist, writing to fixed slot `8` of deterministic `y_moe[T, 9, 2048]` reduced in fixed order inside `hc_inject_norm_down_inj` (zero float atomics!).

---

## 3. Hard Phase-2 Exit Gates (ALL Must Pass Before Commit)

1. **Unit & Layer-by-Layer Golden Parity (`benchmarks/golden_qwen4/`)**:
   - Individual GPU unit tests for `gdn_deltanet.cu`, `qsa_sparse_attn.cu` (including all 4 QSA `pos % 4` rollback alignments & `N_comp > 512` indexer top-512 exactness!), `hyper_conn.cu`, `ple_ngram_mtp.cu` (including `g == 0.0` signed-sqrt & all 9 `pos % 9` dilated-conv rollback positions!), and ModelOpt NVFP4 MoE (`s2_gate != s2_up` expert!).
   - Full 40-layer end-to-end `T=1` & `T=64` parity against `benchmarks/golden_qwen4/`:
     - **Layout A (BF16 dense + BF16/FP8 KV)**: `Top-1 >= 99.5%`, `KL < 0.005`!
     - **Layout B (MXFP8 dense + `lm_head`, and `Layout B-Strict`)**: `Top-1 >= 99.0%`, `KL < 0.012`! (Report exact KL of MXFP8 HC vs BF16 HC, and native `fp4_e4m3_block16` QSA KV vs BF16 KV!)
     - Live coherent text generation smoke test (`The capital of France is` → ` Paris`, coding prompt → coherent Python!).
2. **Zero Register Spills**: `100%` of `.cu` files report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` under `nvcc -cubin -arch=sm_120a -O3 -std=c++20 --use_fast_math -Xptxas=-v`.
3. **Zero Rust Warnings**: `RUSTFLAGS="-D warnings" cargo build --release --workspace --all-targets` + `CUDA_VISIBLE_DEVICES="" cargo test --workspace` all green.
4. **4× `compute-sanitizer` Clean (`timeout 180`)**: `synccheck`, `memcheck`, `initcheck`, `racecheck` = **`0` errors, `0` hazards** across all new Qwen 4 kernels!
5. **Graphed `W=1` Decode Speed + Cold-HBM Stage Breakdown (`bench --qwen4 --decode`)**:
   - Print full cold-HBM stage breakdown (`GDN`, `QSA`, `HC`, `PLE`, `MoE`, `LM Head`, `Graph/Launch`) and hit **`W=1 >= 440–470+ tok/s`** (`Layout B` @ 4K ctx; report Layout A too!).
6. **Clean State**: `0` stray GPU processes (`nvidia-smi`), `STATUS.md` updated with all gate outputs, clean git commit by `Papa-midnight-dev`.
