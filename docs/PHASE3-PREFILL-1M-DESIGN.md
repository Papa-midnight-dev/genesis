# Qwen4-GENESIS — Phase 3 Design: High-Speed Long-Context Prefill (`4K → 1M`) & Native `1,048,576` Needle Recall

**Status:** Locked Director Specification (building cleanly on Phase 2 `9ddad7c` — `344/344` kernels `0` spills, `4× compute-sanitizer` clean, `363.30 tok/s` `W=1` plain Layout B + Native FP4 KV).

---

## 1. Phase-3 Mission & Physics Targets

Unlock **world-record Qwen 4 cold prefill (`4K`, `32K`, `128K`, and native `1,048,576` / `1M` tokens)** on a single **RTX 5090 (32 GiB, `600 W`, `sm_120a`)** with **100% resident native `fp4_e4m3_block16` QSA KV (`5.625 GiB` @ 1M) + FP8 Indexer K (`0.3125 GiB` @ 1M) + FP32 GDN (`0.060 GiB` O(1)) = `6.00 GiB` total at `1M`!**

### RTX 5090 Prefill Physics Targets
- **Chunked Prefill Architecture (`chunk_size = 2048` or `4096`, NEVER allocate `[1M, 8192]` activations!):**
  - Chunking caps peak activation scratch at `< 256 MiB` even at `1,048,576` tokens!
  - Total `1M` VRAM budget (`Layout B + Native FP4 KV`): `19.14 GiB` weights + `6.00 GiB` `1M` KV/Indexer/GDN state + `~0.6 GiB` chunk scratch & graphs = **`~25.75 GiB` / `32 GiB`** (`> 5 GiB` spare VRAM on RTX 5090!).
- **Target Speeds (`Layout B + Native FP4 KV`, `600 W`):**
  - **`4K` Cold Prefill**: **`>= 85,000–110,000+ tok/s`** (`<= 37–48 ms`)
  - **`32K` Cold Prefill**: **`>= 85,000–110,000+ tok/s`** (`<= 0.30–0.38 s`)
  - **`128K` Cold Prefill**: **`>= 80,000–105,000+ tok/s`** (`<= 1.2–1.6 s` — **`3×–4×` faster than Inkling-2-Mini `4.73 s`!**)
  - **`1,048,576` (`1M`) Cold Prefill**: **`>= 55,000–85,000+ tok/s`** (`<= 12–19 s` on ONE consumer GPU!!)
- **Target Long-Context Recall (`1M` Needle-in-a-Haystack):**
  - **`12 / 12` PASS** from `512` → `4K` → `32K` → `128K` → `256K` → `512K` → **`1,048,576` (`1M`)** with **exact FP64-reduced partial RoPE-64** and **100% resident native `fp4_e4m3_block16` KV**!

---

## 2. Core Phase-3 `sm_120a` Prefill Kernels (Reuse 90% of `inkling-genesis`!)

1. **Dense Prefill GEMMs (`QMMA.SF` Unit-Scale / Real-`UE8M0` FP8 — `838–967 TFLOPS`, NOT `209.5 TFLOPS` BF16!)**:
   - Wire our proven `dense_prefill_tma.cu` (`QMMA.SF` `m16n8k32` `kind::mxf8f6f4.block_scale`, `838–967 TFLOPS`!) for ALL large Qwen 4 dense prefill projections (`in_proj_qkvz`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `index_qk_proj`, `hc_down_inj`, `hc_up`, `ple.key_proj`, `ple.value_proj`, `shared_expert`!).
   - Dynamically quantize prefill chunk activations `X [T_chunk, K]` to MXFP8 (`E4M3` + `UE8M0` per-32 scale) directly in the preceding norm/epilogue so dense prefill runs at **full `QMMA.SF` Tensor Core speed** (`4×` faster than BF16!).
   - Keep small sensitive weights (`in_proj_a/b`, `mlp.gate`, `shared_expert_gate`, `conv1d`, `norms`) in BF16/FP32.
2. **MoE Prefill (`3D TMA` `OMMA.SF` NVFP4 — `1,676 TFLOPS`)**:
   - Wire our proven `moe_prefill_tma.cu` (3D `CUtensorMap(K, N, E)`, persistent 170-CTA, `MI_GRP=4/2`, fused `FC1 → SwiGLU → cvt.rn.satfinite.e2m1x2`) adapted cleanly for Qwen 4's `E=256, K=8, I=512, H=2048` and **ModelOpt independent `s2_gate[e]` / `s2_up[e]`** applied in FP32 BEFORE `SiLU(g) * u` (zero double-quantization!).
   - Run `shared_expert` cleanly on full `T_chunk` (`QMMA.SF` MXFP8) and combine with routed top-8 outputs in deterministic fixed order (zero float atomics).
   - **Guardrail**: NEVER call `setmaxnreg` on a 1-warp (32-thread) TMA producer; ALWAYS emit `fence.proxy.async.shared::cta`!
3. **Gated DeltaNet `chunk=64` WY Prefill (`gdn_deltanet.cu`)**:
   - Upgrade `gdn_deltanet.cu` prefill for multi-chunk `T_chunk = 2048..4096` (`32..64` chunks of `64`):
     - Keep `(I + T)^{-1}` triangular solve in **FP32** with safe `exp(G_t - G_i)` (`i <= t`),
     - Use fast **`mma.sync.m16n8k16` BF16→FP32** Tensor Cores (`~15 ms / 100K` tokens, zero FP8 solver drift!) with **fused chunk-state pass + output** `O = (Q·S^T)⊙decay + tril(QK^T⊙Γ)·v'` so per-chunk `h` never touches HBM!
     - Propagate `S [32, 128, 128]` FP32 and `conv1d` 3-frame state seamlessly across prefill chunks (`chunk 0 → chunk 1 → ... → chunk 255` at `1M`!).
4. **QSA Long-Context Prefill (`qsa_sparse_attn.cu`, `4K → 1M`)**:
   - **Indexer Prefill (`qsa_indexer_prefill_topk`)**:
     - For `pos <= 2,051` (`N_comp <= 512`), bypass indexer completely (`0 µs`, exact dense causal attention!).
     - For `pos > 2,051` (up to `1M` = `262,144` compressed blocks): **QMMA.SF (`m16n8k32`) tiled query scoring (`Q_tile = 64` tokens = `256` query heads × `N_comp` FP8 compressed keys!)** + exact causal mask (`4b + 3 <= pos_q`) + **11-bit FP32-bit Histogram-Radix Top-512** (keeping scratch bounded `<= 32 MiB`, NEVER allocating `[T_chunk, 262144]` FP32!).
   - **Sparse `d=256` QSA FlashAttention Prefill (`qsa_sparse_flash_attn_prefill`)**:
     - Below `2,051`: fast `QMMA.SF` (`0x7F7F7F7Fu`) / FP16-MMA dense causal `d=256` FlashAttention!
     - Above `2,051`: **Union-Block Grouped Sparse FlashAttention** (`M = 64` rows = `8` consecutive tokens × `8` GQA Q-heads attending to the union of their `top-512` 4-token micro-blocks with exact per-token 1-bit block membership + causal tail mask!), unpacking native `fp4_e4m3_block16` (or FP8/BF16) KV cleanly in registers/SMEM, and fusing `O * sigmoid(gate)` + MXFP8 quant in the epilogue for `o_proj`!
     - **CRITICAL**: Maintain exact FP64 range-reduced partial RoPE-64 (`fmod((double)pos * (double)inv_freq, 2.0 * M_PI)`) across ALL positions `0 .. 1,048,575`!
5. **Pipelined Host-Pinned `PLE` Prefill (`ple_host.rs` + `ple_ngram_mtp.cu`)**:
   - Double-buffer pinned host gather buffers (`2 × 4096 × 2 KiB = 16 MiB`): while the GPU prefills chunk `c`, Rayon threads on the Ryzen 9950X3D gather chunk `c+1`'s PLE embeddings with `_mm_prefetch` and issue a single `cudaMemcpyAsync` on the H2D stream overlapped behind chunk `c+1`'s Layer 0 → **`0.0 ms` exposed PLE stall at `128K` and `1M`!**
   - Propagate PLE's 2-token N-gram history and 9-frame dilated `conv1d(k=4, d=3)` state seamlessly across chunk boundaries!
6. **Breakable CUDA Graphs (BCG) for Prefill + Chunk-Boundary Determinism**:
   - Capture static `T_chunk` linear/MoE/HC/GDN subgraphs (or clean low-overhead chunk loops) and verify **exact parity between `1`-chunk `T=64` vs `2`-chunk `32+32` vs `W=1 × 64` sequential** (`KL < 0.005` on Layout A, `< 0.012` on Layout B)!

---

## 3. Hard Phase-3 Exit Gates (ALL Must Pass Before Commit)

1. **Multi-Chunk Continuity & Golden Parity**:
   - Exact continuity test: `T=64` single-chunk vs `2 × 32` chunks vs `4 × 16` chunks vs `64 × 1` sequential (GDN state + PLE 9-frame dilated conv + QSA 4-token pending raw-K crossing chunk boundaries at ALL 4 `pos%4` & 9 `pos%9` alignments!) → `Top-1 >= 99%`, tight KL parity vs `benchmarks/golden_qwen4/`!
   - Test `T = 4,096` (`> 2,048` QSA indexer activation boundary!) against PyTorch reference (`Top-1 >= 98%+` on sparse QSA!).
2. **`12/12` Needle-in-a-Haystack Recall Up to Native `1,048,576` (`1M`) Context**:
   - Run real live `Qwen4-35B-A3B-NVFP4` (`Layout B + Native FP4 KV`) needle recall across **`512, 4K, 16K, 32K, 64K, 128K, 256K, 512K, 768K, 900K, 1,000,000, 1,048,000`** (testing needles near beginning, middle, and end — **12/12 exact needle extraction!**), verifying peak VRAM stays safely inside `32 GiB` with `0` OOMs!
   - Also measure `W=1` decode speed at **`ctx = 4K`, `128K`, and `1M`** (verifying `1M` `W=1` decode stays `>= 300+ tok/s`, ~`85%+` of 4K speed!).
3. **Cold Prefill Speed Benchmarks (`genesis bench --qwen4 --prefill`)**:
   - Measure and report exact wall-clock seconds & `tok/s` at **`4K`, `32K`, `128K`, and `1,048,576` (`1M`)** (with per-stage breakdown: Dense `QMMA.SF`, MoE `OMMA.SF`, GDN WY, QSA Indexer, QSA Sparse FA, HC, PLE H2D!).
4. **Zero Spills, Zero Warnings, `4× compute-sanitizer` Clean (`timeout 180`), `0` Stray GPU Processes**:
   - `100%` of `.cu` files = `0` spills (`ptxas -v`), `RUSTFLAGS="-D warnings"` clean, `synccheck`/`memcheck`/`initcheck`/`racecheck` = `0` errors / `0` hazards on ALL new Phase-3 prefill kernels, `STATUS.md` updated, clean `Papa-midnight-dev` commit!
