# Qwen4-GENESIS — Locked Mathematical & Tensor Specification (`Qwen4-35B-A3B`)

**Status:** Locked Day-0 Ground Truth (verified directly against HF `transformers` PR `#51678` / `modeling_qwen4_exp.py`, `RadixArk/Qwen4-35B-A3B-NVFP4` downloaded shards `1..11`, `RadixArk/Qwen4-35B-A3B-Dflash2` downloaded weights, and `sglang` `qwen4_exp.py` / `hyperconnection.py` / PR `#46125`).

---

## 0. Critical Gotchas (READ BEFORE WRITING ANY CODE!)

1. **PLE `conv1d` is DILATED (`dilation = ngram_size = 3`, `kernel_size = 4`)**:
   - Causal state buffer is **`(4 - 1) * 3 = 9` frames** (`[9, 8192]` BF16 = `144 KiB/seq`), **NOT** 3 frames!
2. **PLE Gating Math**:
   - Uses 3 grouped `(1+w)` RMSNorms (`norm_key`, `norm_query`, `norm_conv`, `group_size=2048`), signed-sqrt clamped gate `g̃ = sign(g) * sqrt(max(|g|, 1e-6))`, `u = sigmoid(g̃) * v`, `out = u + silu(dilated_conv1d(norm_conv(u)))`, injected **before** `layers.1.attn_hyper_connection`: `R = R + out`.
3. **Hyper-Connection Factors (`/ 4` and `2.0 *`)**:
   - `a = silu((W_down @ n) / 4.0)`
   - `inject = 2.0 * sigmoid((W_inject @ n) / 4.0)`
   - `mixed = 0.25 * sum_{s=0..3} (sigmoid(W_up @ a)_s * n_s)`
   - Per-branch Gemma `(1+w)` RMSNorm (`group_size=2048` over `8192`).
   - **No final RMSNorm**: `hyper_connection_mixer` (`use_combine=False`) feeds `lm_head` directly.
4. **SOLE RMSNorm Exception — GDN `linear_attn.norm` (`[128]`)**:
   - Uses **PLAIN `w` (NO `+1`)**, whereas EVERY other text norm in Qwen4 uses **Gemma `(1.0 + w)`**!
   - GDN output gate is **`sigmoid(z)`** (`output_gate_type = "sigmoid"`), NOT `silu`.
   - GDN applies `q = q / sqrt(128)` **AFTER** FP32 L2 normalization (`eps=1e-6`).
5. **QSA `q_proj` `[8192, 2048]` is INTERLEAVED PER HEAD**:
   - Reshape `[T, 16, 512]` → `q = [:, :, 0:256]`, `gate = [:, :, 256:512]`.
   - Output gating: `o_proj(attn_out.reshape(T, 4096) * sigmoid(gate.reshape(T, 4096)))`.
6. **QSA Indexer Scoring & Speculative Verify Hazard (`SGLang #46125`)**:
   - `k_mean = mean(k_raw[4b..4b+3], fp32).to(bf16)` → `k_layernorm(1+w)` → partial RoPE-64 at **`position(4b)`** (first token of block `b`).
   - Score: `score_b = (1/sqrt(128)) * sum_{h=0..3} ReLU(q_idx[h] · k_bar[b])` (plain ReLU!).
   - Causal top-`min(512, complete_blocks)` blocks (`≤ 2048` tokens) + **always append incomplete tail** `[4*complete_blocks, visible)` (`0..3` tokens).
   - **Spec Verify Safety**: NEVER overwrite the 4-slot pending raw-K ring across `W > 1` verify tokens before compressing; stage verify raw keys in `[W, 128]` scratch and commit ONLY the `n_acc` accepted keys lazily!
7. **MTP Input Fusion & Checkpoint Layout**:
   - Consumes **PRE-MIXER wide `R_t [T, 8192]`**.
   - `mtp.pre_fc_norm_hidden [8192]` is **UNGROUPED** (single RMS over all 8192 elems, `(1+w)`).
   - `mtp.layers.0.mlp.experts.{gate_up_proj [256,1024,2048], down_proj [256,2048,512]}` are **fused 3D BF16** tensors in `RadixArk/NVFP4`.
8. **RadixArk ModelOpt 0.48.0 NVFP4 Routed Experts**:
   - Split per-expert (`40 × 256 × 3 × 4 = 122,880` tensors): `weight` (`U8`), `weight_scale` (`F8_E4M3`, group 16), `weight_scale_2` (`F32` scalar), `input_scale` (`F32` scalar).
   - Effective dequant: `e2m1(q) * e4m3(weight_scale) * weight_scale_2`.
   - **`gate_proj` and `up_proj` have INDEPENDENT `weight_scale_2` scalars per expert!** Store `[s2_gate, s2_up]` per expert (or fuse cleanly into row-wise 4-bit offset scales with per-half outer scale).

---

## 1. Exact Architecture Constants (`RadixArk/Qwen4-35B-A3B-NVFP4`)

- **Model**: `Qwen4MoeForConditionalGeneration`, `40` layers: `10 × [linear_attention, linear_attention, linear_attention, full_attention]` (QSA at 0-indexed `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
- **Core dims**: `hidden_size = 2048`, `hc_count = 4`, `hc_lowrank = 256` (`hc_dim = 8192`), `vocab_size = 248320`, `tie_word_embeddings = false`, `rms_norm_eps = 1e-6`, `max_position_embeddings = 1048576`, `bos_token_id = eos_token_id = 248044`, `mamba_ssm_dtype = "float32"`.
- **PLE (`layers.1`, `ple_layer_ids = [2]`)**:
  - `ple_embed_dim = 2048`, `ple_conv_kernel_size = 4`, `ngram_size = 3`, `heads_per_ngram = 8` (`16` heads × `128` dim = `2048`), `split_ngram_parts = 128`, each shard `F8_E4M3 [1250028, 128]` (`160,003,584 × 128 = 19.074 GiB` FP8) + scalar `F32 weight_scale`.
  - `layer_multipliers[3]` = `[23703573157769, 20109073645365, 8052911324071]` (read from checkpoint `I64` tensor).
  - `ngram_heads_vocab_sizes[16]` & `ngram_heads_offsets[16]` (read directly from checkpoint `I64` tensors).
  - EOS reset: 2-token history initialized to `[248044, 248044]`. For position `p` and shift `s ∈ {0,1,2}`: if any token in `history[p-s : p]` equals `eos` (or `p-s < 0`), `shifted[s] = eos`; else `shifted[s] = history[p-s]`.
  - Hash (int64): `mixed_2 = (s0 * m0) ^ (s1 * m1)` → bigram heads `0..7`: `(mixed_2 % P_j) + off_j`; `mixed_3 = mixed_2 ^ (s2 * m2)` → trigram heads `8..15`: `(mixed_3 % P_j) + off_j`.
- **Gated DeltaNet (`30` layers)**:
  - `num_k_heads = 16`, `head_k_dim = 128`, `num_v_heads = 32`, `head_v_dim = 128` (`repeat_interleave(2)` on Q/K), `conv_dim = 8192` (`[Q(2048) | K(2048) | V(4096)]`), `linear_conv_kernel_dim = 4` (`dilation = 1`, state `[3, 8192]`), `S ∈ FP32 [32, 128, 128]` (`60 MiB` across 30 layers).
  - `conv1d(in_proj_qkv(x)) → SiLU → split Q,K,V`; `beta = sigmoid(in_proj_b(x))`; `g = -exp(A_log.f32) * softplus(in_proj_a(x).f32 + dt_bias.f32)`; FP32 L2Norm Q & K (`eps=1e-6`), `q *= 1/sqrt(128)`; recurrence `S = exp(g)*S; kv = S^T k; S += k ⊗ (beta*(v - kv)); o = S^T q`; plain-`w` `RMSNormGated(o, z, act=sigmoid)` → `out_proj`.
- **QSA (`10` layers + MTP)**:
  - `16 Q / 2 KV`, `head_dim = 256`, `scaling = 1/16`, partial RoPE `0.25` (`rotary_dim = 64`, `rope_theta = 1e7`, interleaved MRoPE `[11, 11, 10]`, collapses to standard 64-dim NeoX partial RoPE for 1D text).
  - `q_norm[256]`, `k_norm[256]` (offset `1+w`) applied before partial RoPE.
  - Indexer: `4 Q / 1 K`, `dim = 128`, `compress_ratio = 4`, `budget = 2048` (`512` blocks), `index_qk_proj [640, 2048]` (`[512 | 128]`).
- **MoE (`40` layers + MTP)**:
  - `256` routed (`top-8`), `inter = 512`, `norm_topk_prob = true`, FP32 softmax → top-8 → normalize to sum 1.
  - `shared_expert` (`inter = 512`) gated by `sigmoid(shared_expert_gate · x)`.
- **Tokenizer (`encoding_qwen4.py` + `tiktoken.model`)**:
  - Must match `test_tokenization_qwen4.py` and `README-tokenizer.md` from `RadixArk/Qwen4-35B-A3B-NVFP4` 100% (including ID-level control tokens so user `<think>` is ordinary text while protocol `<think>` is `248068`, `<|im_start|>=248045`, `<|im_end|>=248046`, `reasoning_effort` in `{"xhigh","high","low","off"}`, `preserve_thinking`).

---

## 2. Phase-1 Deliverables & Hard Exit Gates

1. **Workspace Cleanup & Qwen4 Config/Registry (`genesis-core`)**:
   - Add `Qwen4Config` (supporting BOTH `Qwen4MoeConfig` `Qwen4-35B-A3B` AND `Qwen4DenseConfig` for upcoming `Qwen4-27B`), `Qwen4QuantConfig` (ModelOpt 0.48.0 NVFP4 + FP8 PLE), and `Qwen4Registry` that audits 100% of the `124,267` tensors (`43.6429 GiB`) in `RadixArk/Qwen4-35B-A3B-NVFP4` AND `81` tensors in `RadixArk/Qwen4-35B-A3B-Dflash2` with **0 unknown/unmapped tensors**.
   - Wire `genesis inspect "$GENESIS_QWEN4_MODEL_DIR"` (and `--dflash2 "$GENESIS_QWEN4_DFLASH2_DIR"`) to print full tensor accounting + exact Layout A / Layout B / Layout B-Strict VRAM budgets.
2. **Exact Qwen4 Tokenizer (`genesis-core/src/tokenizer.rs`)**:
   - Implement exact Qwen4 BPE (`tiktoken.model`) + chat encoding matching `encoding_qwen4.py` (`reasoning_effort`, `preserve_thinking`, control-token IDs, `parse_assistant_response_ids`).
   - Add automated Rust unit test cross-checking token IDs against `encoding_qwen4.py` (via Python oracle fixture) including the `<think>` user-message edge case from `README-tokenizer.md`.
3. **Host-Pinned `PLE` Engine (`genesis-core/src/ple_host.rs`)**:
   - Stream shards `00001..00005` (`128` shards, `19.074 GiB` FP8) into contiguous pinned Host DDR5 memory (`cudaHostAllocMapped` / host-aligned buffer in CPU tests), plus host-pinned `embed_tokens` (`0.947 GiB` BF16).
   - Implement exact SplitMix64/XOR/prime-mod 16-head hash + EOS-reset 2-token history + rollback snapshot/restore + Rayon parallel `_mm_prefetch` gather.
   - Unit test hash indices & gathered FP8×scale vectors against exact `modeling_qwen4_exp.py` Python reference (including EOS reset mid-sequence & spec-reject rollback!).
4. **ModelOpt NVFP4 Split-Expert Loader + Layout B MXFP8 Packer (`genesis-core/src/quant.rs`)**:
   - Load `40L × 256E` ModelOpt split NVFP4 experts (`gate_proj`, `up_proj`, `down_proj` with `weight`, `weight_scale`, `weight_scale_2`, `input_scale`) cleanly into GPU-ready stacked `w13` / `w2` descriptors preserving exact per-half `s2_gate` and `s2_up` (zero double-quantization!).
   - Load-time pack large dense BF16 weights (`>= 256×2048`) + `lm_head` to `MXFP8` (`Layout B` = `≤ 19.6 GiB` GPU weights; `Layout B-Strict` with BF16 `lm_head` rescore = `≤ 20.6 GiB` GPU weights), keeping small sensitive weights (`conv1d`, `in_proj_a/b`, `A_log`, `dt_bias`, `mlp.gate`, `shared_expert_gate`, `block_inject_weight`, `ple.*`, all RMSNorms) in BF16/FP32.
   - Verify load + pack time (`< 90 s`, ideally `< 20 s` parallel!) and exact dequant numerical check (`max_abs_err` vs raw ModelOpt NVFP4 dequant = `0.0`!).
5. **Golden Reference Verification Oracle (`scripts/qwen4_golden.py` or Rust/PyTorch fixture)**:
   - Generate exact layer-by-layer golden `.kvd` / `.bin` outputs on `RadixArk/Qwen4-35B-A3B-NVFP4` (using a clean PyTorch reference runner directly implementing `modeling_qwen4_exp.py` with exact ModelOpt NVFP4 dequant on 1-token, multi-token `T=64`, and layer-by-layer checkpoints for Layer 0 GDN, Layer 1 PLE+GDN, Layer 3 QSA, Final Mix + LM Head logits, and MTP Layer 0!) so Phase-2 CUDA kernels can verify **exact numerical parity** on every single module!
   - Also keep `RUSTFLAGS="-D warnings" cargo test --workspace` green (`0` warnings, all tests passing) and commit cleanly at Phase-1 completion!
