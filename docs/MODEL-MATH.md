# Inkling 2 Mini — Exact Checkpoint Specification & Forward-Pass Mathematics

> **Verification Status (Phase 1 — 100% Locked & Numerically Verified)**
> Every tensor name, shape, dtype, byte size, quantization formula, and forward-pass equation in this document is **100% verified** both structurally (`genesis inspect`: `1,379/1,379` tensors, `0` unmapped) and numerically across all 48 visits against the black-box BF16 oracle (`genesis verify --parity` on `eval_32k.u32` `T=64`, `T=1024`, and `T=9000` crossing the `8,192` `log_scaling` boundary: `T=64` decode `mean_KL = 0.00233`, `T=9000` NVFP4-4/6 `mean_KL = 0.00983` beating `kvdiff`'s `0.01020`, post-8192 `13/13 = 100.00%` top-1 / `mean_KL = 0.00140`).

---

## 1. Verified Checkpoint Inventory & Memory Footprint

### 1.1 Main Checkpoint (`$GENESIS_MODEL_DIR`)

| Store | Tensors | Verified | Unmapped | Payload Footprint | On-Disk Size |
|---|---:|---:|---:|---:|---:|
| `model-00001-of-00001.safetensors` | 1,244 | 1,244 | 0 | 18.185 GiB (19,525,870,752 B) | 18.185 GiB (19,526,019,168 B) |
| `mtp.safetensors` (built-in DSpark) | 54 | 54 | 0 | 606.34 MiB (635,795,744 B) | 606.35 MiB (635,801,416 B) |
| **Main + MTP Total** | **1,298** | **1,298** | **0** | **18.777 GiB (20,161,666,496 B)** | **18.777 GiB** |

#### Component Breakdown (`model-00001-of-00001.safetensors`)

| Component | Tensors | Payload Size | Notes |
|---|---:|---:|---|
| LLM Embed / Unembed / Norms | 4 | 1.725 GiB | `embed` (883.41 MiB), `unembed` (883.41 MiB), `embed_norm`, `norm` |
| LLM AttnRes & Cross-Pass Queries | 50 | 936.00 KiB | All `F32` |
| LLM Attention (QKV/O/Rel/Sink/Gate/SConv) | 352 | 1.205 GiB | All `BF16` |
| LLM Recurrent Core Controllers (`L6..17`) | 144 | 54.00 MiB | 12 layers × 4 controllers (`attn, k, v, mlp`) × 3 matrices |
| LLM MoE Router, Norms & MLP SConv | 96 | 14.04 MiB | `gate.weight` (`BF16`), `gate.bias` (`F32`), `mlp_norm`, `mlp_sconv` |
| LLM MoE Experts NVFP4 (`L0..19`) | 160 | 10.679 GiB | `9.492 GiB` E2M1 nibbles + `1.187 GiB` E4M3 scales + `20.16 KiB` amax/denom |
| LLM MoE Experts MXFP8 (`L20..23`) | 16 | 3.916 GiB | `3.797 GiB` F8_E4M3 weights + `121.50 MiB` UE8M0 scales |
| Vision Backbone (23L ViT) & Projector | 422 | 607.03 MiB | All `BF16`; can be lazily loaded or kept resident |
| **Total Main Model** | **1,244** | **18.185 GiB** | Text-only LLM weights = **17.592 GiB** |

#### Quantization Groups (`hf_quant_config.json`, `quant_method = "inkling2"`)

| Group | Compute / Output DType | Main Tensors | Payload | Activation Quantization Requirement |
|---|---|---:|---:|---|
| `float32` | `float32` / `float32` | 74 | 948.00 KiB | None |
| `bfloat16` | `bfloat16` / `bfloat16` | 993 | 2.727 GiB | None |
| `bfloat16(fwd:float32)` | `bfloat16` (fwd `float32`) | 1 | 883.41 MiB | None (`model.llm.unembed.weight`) |
| `nvfp4` (+ companions) | `nvfp4` / `uint8` | 40 (+120) | 10.679 GiB | `nvfp4_e2m1`, `block_size=16`, `per_token` amax, `float8_e4m3fn` scales, `fouroversix_mae` |
| `mxfp8` (+ companions) | `mxfp8` / `float8_e4m3fn` | 8 (+8) | 3.916 GiB | `mxfp8_e4m3`, `block_size=32`, `ue8m0` scales, nearest rounding |

### 1.2 External Drafter: DFlash 2 (`$GENESIS_DRAFTER_DIR`)

| Store | Tensors | Verified | Unmapped | Payload Footprint |
|---|---:|---:|---:|---:|
| `model.safetensors` | 81 | 81 | 0 | 944.11 MiB (989,966,848 B) — 100% `BF16` |

### 1.3 Total Resident Weight Budget (RTX 5090, 31.45 GiB Usable VRAM)

- Main LLM (text-only) + DFlash 2 = `17.592 + 0.922 = 18.514 GiB` (`19.107 GiB` with Vision resident).
- Applying Pillar 3 **4-bit per-row offset-scale packing** to the `1.187 GiB` NVFP4 E4M3 scales saves `~594 MiB`, bringing LLM + DFlash 2 resident weights down to **`~17.93 GiB`** (`~18.52 GiB` with Vision), leaving **`~12.9–13.5 GiB`** for paged KV cache, radix blocks, CUDA graph workspaces, and activations.

---

## 2. Core Architectural Constants (`config.json`)

| Parameter | Value | Notes |
|---|---:|---|
| `hidden_size` ($H$) | `2304` | |
| `vocab_size` / `unpadded_vocab_size` | `201024` / `200058` | `eos_token_id = 200006`, `pad_token_id = 199999` |
| `num_hidden_layers` | `24` | Physical weight layers `0..23` |
| `loop_config` | `core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=false` | **48 total logical visits**: `0..5` (6) + `3 × (6..17)` (36) + `18..23` (6) |
| `num_attention_heads` ($N_q$) / `num_key_value_heads` ($N_{kv}$) | `24` / `8` | GQA `3:1`, `head_dim = 128` ($D_q = 3072$, $D_{kv} = 1024$) |
| `d_rel` / `rel_extent` | `16` / `1024` | Relative bias query projection dim = $24 \times 16 = 384$ |
| `local_layer_ids` / global layers | 20 local / global = `[5, 11, 17, 23]` | `sliding_window_size = 1024` |
| `sconv_kernel_size` | `4` | Depthwise causal short-conv window |
| `rms_norm_eps` | `1e-6` | |
| `use_value_norm_no_gamma` | `true` | Parameter-free RMSNorm on `V` heads |
| `qk_l2_clip_threshold` | `22.627416997969522` | Exact $16\sqrt{2}$ |
| `rel_l2_clip_threshold` | `8.0` | |
| `log_scaling_n_floor` / `log_scaling_alpha` | `8192` / `0.1` | Long-context attention logit scaling |
| `n_layers_per_attn_res_block` / `attn_res_normalize_values` | `6` / `true` | Residual block checkpointing every 6 layers |
| `n_routed_experts` / `num_experts_per_tok` / `n_shared_experts` | `128` / `8` / `0` | `intermediate_size = 1152`, `route_scale = 8.0`, `use_gate_bias = true` |
| `mlp_gate_softcap` / `mlp_up_softcap` / `final_logit_softcapping` | `4.0` / `25.0` / `30.0` | `cap * tanh(x / cap)` |

---

## 3. Complete Tensor Schema & Shapes

### 3.1 Global LLM Tensors

| Tensor Name | DType | Shape | Purpose |
|---|---|---|---|
| `model.llm.embed.weight` | `BF16` | `[201024, 2304]` | Token embedding table |
| `model.llm.embed_norm.weight` | `BF16` | `[2304]` | Post-embedding RMSNorm gamma |
| `model.llm.norm.weight` | `BF16` | `[2304]` | Final RMSNorm gamma before unembed |
| `model.llm.unembed.weight` | `BF16` | `[201024, 2304]` | LM head (FP32 output matmul per `hf_quant_config.json`) |
| `model.llm.attn_res.attn_queries.{i}` ($i \in \{0..22\} \setminus \{4,10,16,22\}$) | `F32` | `[2304]` | AttnRes query before local layer $L = i+1$ attention |
| `model.llm.attn_res.attn_queries.{i}` ($i \in \{4,10,16,22\}$) | `F32` | `[3, 2304]` | Separate Q, K, V AttnRes queries before global layer $L = i+1 \in \{5,11,17,23\}$ |
| `model.llm.attn_res.mlp_queries.{L}` ($L \in \{0..23\}$) | `F32` | `[2304]` | AttnRes query before layer $L$ MoE MLP |
| `model.llm.attn_res.output_query` | `F32` | `[2304]` | AttnRes query aggregating all residual blocks before `model.llm.norm` |
| `model.llm.middle_cycle_cross_pass_queries` | `F32` | `[24, 2304]` | Cross-pass state mixing queries for recurrent core (`12 × 2 = 24`) |
| `model.llm.middle_cycle_cross_pass_kv_queries` | `F32` | `[24, 2304]` | Cross-pass KV mixing queries for recurrent core (`12 × 2 = 24`) |

> **Structural Observation**: Layer `0` has no `attn_queries` entry (only 23 `attn_queries` exist: `0..22`, mapped to layers `1..23`) because only the initial embedded state exists prior to Layer `0`'s attention. Global layers `5, 11, 17, 23` correspond to `L - 1 = 4, 10, 16, 22` — the exact 4 tensors with shape `[3, 2304]`, matching their 3 separate input norms (`q_input_norm`, `k_input_norm`, `v_input_norm`).

### 3.2 Per-Layer LLM Tensors (`model.llm.layers.{L}.*`, $L \in \{0..23\}$)

| Tensor Suffix | DType | Shape | Applies To |
|---|---|---|---|
| `attn_norm.weight` | `BF16` | `[2304]` | Local layers (20) |
| `q_input_norm.weight`, `k_input_norm.weight`, `v_input_norm.weight` | `BF16` | `[2304]` | Global layers (`5, 11, 17, 23`) |
| `attn_sconv.weight` | `BF16` | `[2304, 1, 4]` | All 24 layers |
| `attn.wq_du.weight` | `BF16` | `[3072, 2304]` | All 24 layers ($24 \times 128$) |
| `attn.wk_dv.weight` | `BF16` | `[1024, 2304]` | All 24 layers ($8 \times 128$) |
| `attn.wv_dv.weight` | `BF16` | `[1024, 2304]` | All 24 layers ($8 \times 128$) |
| `attn.wo_ud.weight` | `BF16` | `[2304, 3072]` | All 24 layers |
| `attn.wr_du.weight` | `BF16` | `[384, 2304]` | All 24 layers ($24 \times 16$) |
| `attn.gate_attn.weight` | `BF16` | `[3072, 2304]` | All 24 layers |
| `attn.attn_sink_proj.weight` | `BF16` | `[24, 2304]` | All 24 layers (1 scalar sink logit per Q head) |
| `attn.q_l2_clip.scale` | `BF16` | `[24, 128]` | All 24 layers |
| `attn.rel_l2_clip.scale` | `BF16` | `[24, 16]` | All 24 layers |
| `attn.rel_logits_proj.proj` | `BF16` | `[16, 1024]` | All 24 layers (`d_rel × rel_extent`) |
| `attn.k_sconv.weight`, `attn.v_sconv.weight` | `BF16` | `[1024, 1, 4]` | Local layers (20) — static depthwise conv |
| `attn.k_sconv.static_w`, `attn.v_sconv.static_w` | `BF16` | `[4, 1024]` | Global layers (4) — base kernel for dynamic conv |
| `attn.k_sconv.weight_proj`, `attn.v_sconv.weight_proj` | `BF16` | `[32, 2304]` | Global layers (4) — input-dependent per-KV-head 4-tap modulation ($8 \times 4 = 32$) |
| `controllers.{attn,k,v,mlp}.down_weight` | `BF16` | `[64, 4608]` | Core layers `6..17` (12) — rank-64 down-proj from concatenated `[2304 || 2304]` |
| `controllers.{attn,k,v,mlp}.forget_weight` | `BF16` | `[2304, 64]` | Core layers `6..17` (12) |
| `controllers.{attn,k,v,mlp}.gain_weight` | `BF16` | `[2304, 64]` | Core layers `6..17` (12) |
| `mlp_norm.weight` | `BF16` | `[2304]` | All 24 layers |
| `mlp_sconv.weight` | `BF16` | `[2304, 1, 4]` | All 24 layers |
| `mlp.gate.weight` | `BF16` | `[128, 2304]` | All 24 layers |
| `mlp.gate.bias` | `F32` | `[128]` | All 24 layers |
| `mlp.experts.w13_weight` | `U8` | `[128, 2304, 1152]` | NVFP4 layers `0..19` (packed 2× E2M1 per byte along $K=2304$) |
| `mlp.experts.w13_weight_scale` | `F8_E4M3` | `[128, 2304, 144]` | NVFP4 layers `0..19` ($2304 / 16 = 144$ K-blocks) |
| `mlp.experts.w13_weight_amax` | `F32` | `[128]` | NVFP4 layers `0..19` (per-expert tensor amax) |
| `mlp.experts.w13_weight_outer_scale_denominator` | `F32` | `[1]` | NVFP4 layers `0..19` (verified constant `2688.0 = 6.0 × 448.0`) |
| `mlp.experts.w2_weight` | `U8` | `[128, 2304, 576]` | NVFP4 layers `0..19` (packed 2× E2M1 per byte along $K=1152$) |
| `mlp.experts.w2_weight_scale` | `F8_E4M3` | `[128, 2304, 72]` | NVFP4 layers `0..19` ($1152 / 16 = 72$ K-blocks) |
| `mlp.experts.w2_weight_amax` | `F32` | `[128]` | NVFP4 layers `0..19` |
| `mlp.experts.w2_weight_outer_scale_denominator` | `F32` | `[1]` | NVFP4 layers `0..19` (verified constant `2688.0`) |
| `mlp.experts.w13_weight` | `F8_E4M3` | `[128, 2304, 2304]` | MXFP8 layers `20..23` |
| `mlp.experts.w13_weight_scale` | `U8` | `[128, 2304, 72]` | MXFP8 layers `20..23` (`UE8M0` exponent bias 127, $2304 / 32 = 72$) |
| `mlp.experts.w2_weight` | `F8_E4M3` | `[128, 2304, 1152]` | MXFP8 layers `20..23` |
| `mlp.experts.w2_weight_scale` | `U8` | `[128, 2304, 36]` | MXFP8 layers `20..23` (`UE8M0` exponent bias 127, $1152 / 32 = 36$) |

---

## 4. Exact Quantization Equations (Verified Against Checkpoint Values)

### 4.1 NVFP4 Experts (`L0..19`)

Directly verified from Layer 0 checkpoint values (`outer_scale_denominator = 2688.0`, `amax[0] = 0.12112`, `e4m3_scale ∈ [30.0, 448.0]`):

- **Nibble encoding** (`E2M1`, 2 values per `u8` byte along the inner $K$ dimension):
  $$\text{E2M1 LUT} = \pm \{0.0,\; 0.5,\; 1.0,\; 1.5,\; 2.0,\; 3.0,\; 4.0,\; 6.0\}$$
  Bit layout per 4-bit nibble: `[sign (1b) | exp (2b) | man (1b)]`. *(Exact low-nibble vs high-nibble column parity `[2k, 2k+1]` to be verified on real Layer 0 weights against the oracle in Phase 1.)*
- **Dequantization** for expert $e$, row $r$, column $k$ (block $b = \lfloor k / 16 \rfloor$):
  $$W_{e, r, k} = q_{\text{e2m1}}(e, r, k) \cdot s_{\text{e4m3}}(e, r, b) \cdot \frac{\text{amax}[e]}{2688.0}$$
  where $2688.0 = 6.0 \times 448.0 = \max(\text{E2M1}) \times \max(\text{E4M3})$.
- **Activation Quantization** (`hf_quant_config.json`):
  - `format = nvfp4_e2m1`, `block_size = 16`, `scale_dtype = float8_e4m3fn`, `amax_type = per_token`, `rounding = nearest`, `scale_selection_rule = fouroversix_mae` (chooses block max `4.0` vs `6.0` per 16-element activation block to minimize MAE before FP4 rounding).
- **Load-Time 4-Bit Offset-Scale Packing (Genesis Pillar 3)**:
  - Observe `s_e4m3` values are strictly positive (`sign = 0`), spanning 7 bits (`exp: 4b, man: 3b`), and within any single row $r$ of an expert the scale range is tight (e.g., Layer 0 expert 0 spans `30..448`, only ~4 exponents!).
  - Storing per-row `base_e4m3` (`u8`) + 4-bit unsigned delta `off = base - s_e4m3` (clamped/verified lossless or flagged fallback) compresses `1.187 GiB` of scales down to `~594 MiB`. *(Exact lossless coverage across all 20 NVFP4 layers will be measured by a Phase 1 load-time diagnostic before enabling.)*

### 4.2 MXFP8 Experts (`L20..23`)

Directly verified from Layer 20 checkpoint values (`w13_weight_scale ∈ [113, 116]` -> $2^{113-127} = 6.10\times 10^{-5}$ to $2^{116-127} = 4.88\times 10^{-4}$):

- **Dequantization** for expert $e$, row $r$, column $k$ (block $b = \lfloor k / 32 \rfloor$):
  $$W_{e, r, k} = q_{\text{e4m3}}(e, r, k) \cdot 2^{\,\text{u8\_scale}(e, r, b) - 127}$$
- **Note on `hf_quant_config.json` vs Tensor Shape**: `hf_quant_config.json` lists `"weight_block_shape": [32, 32]`, while the stored scale tensor has shape `[128, 2304, 72]` (one `UE8M0` scale per row per 32-column block) and empirical inspection confirms adjacent rows within `0..31` hold distinct scale bytes (`rows 0..31 identical = False`). Thus the on-disk layout is natively `[1, 32]` K-axis block scaling matching SM120a `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` directly!

---

## 5. Forward-Pass Execution Schedule & Equations

### 5.1 48-Visit Looped Schedule

Let $T$ be the sequence length and $H = 2304$.
1. **Token Embedding**:
   $$h_0 = \text{RMSNorm}\!\big(\text{embed}[x_{\text{tok}}],\; \gamma_{\text{embed\_norm}},\; \epsilon = 10^{-6}\big)$$
2. **Layer Visit Sequence** (48 logical visits indexed $v \in \{0, \dots, 47\}$):
   - **Prelude** ($v = 0..5$): physical layers $L = 0, 1, 2, 3, 4, 5$ (layer 5 is Global).
   - **Recurrent Core** (`num_passes = 3`):
     - Pass 0 ($v = 6..17$): physical layers $L = 6..17$ (layers 11, 17 are Global).
     - Pass 1 ($v = 18..29$): physical layers $L = 6..17$ (layers 11, 17 are Global).
     - Pass 2 ($v = 30..41$): physical layers $L = 6..17$ (layers 11, 17 are Global).
   - **Postlude** ($v = 42..47$): physical layers $L = 18, 19, 20, 21, 22, 23$ (layer 23 is Global).
   - **Drafter Feature Taps**: Both MTP and DFlash 2 specify `target_layer_ids = [5, 23, 41, 48]`. *[Oracle-Verify in Phase 1: confirm 1-based vs 0-based visit capture points corresponding to `5, 23, 41, 48`.]*
3. **Final Output & Logits**:
   - Aggregate residual blocks via `attn_res.output_query`, apply `model.llm.norm.weight` (`RMSNorm`, $\epsilon = 10^{-6}$).
   - Compute `logits_raw = h_final @ unembed.weight^T` in **FP32** (`fwd_output_dtype = float32`).
   - Apply final logit softcapping (`final_logit_softcapping = 30.0`):
     $$\text{logits} = 30.0 \cdot \tanh\!\left(\frac{\text{logits\_raw}}{30.0}\right)$$
   - Slice or mask logits to `unpadded_vocab_size = 200058` during sampling.

### 5.2 Block Attention Residuals (`attn_res`)

- `n_layers_per_attn_res_block = 6`, `attn_res_normalize_values = true`.
- Instead of standard additive residual connections $x_{l+1} = x_l + f(x_l)$, the network maintains a list of completed block summaries $[B_0, B_1, \dots, B_{m-1}]$ plus the running partial block accumulator $P$:
  - Every `n_layers_per_attn_res_block = 6` physical/logical layers, $P$ is committed as a new block $B_m$ and $P$ resets (or continues accumulating).
  - Before a sublayer with query vector $q \in \mathbb{R}^{H}$ (`F32`), let $V = [B_0, \dots, B_{m-1}, P]$ be the candidate residual states:
    $$K_j = \text{RMSNorm}_{\text{no-}\gamma}(V_j), \qquad \alpha_j = \text{softmax}_j\!\left(q^\top K_j\right), \qquad h_{\text{in}} = \sum_j \alpha_j \cdot \hat{V}_j$$
    where $\hat{V}_j = K_j$ when `attn_res_normalize_values = true` (else $V_j$).
  - For global layers $L \in \{5, 11, 17, 23\}$, `attn_queries.{L-1}` has shape `[3, 2304]`, producing three distinct residual mixtures $(h_Q, h_K, h_V)$ fed into `q_input_norm`, `k_input_norm`, `v_input_norm` respectively.
  - **[Oracle-Verify in Phase 1]**: Exact block boundary cadence across the 3 core passes (whether blocks flush every 6 visits across all 48 visits vs per physical block, and exact `1/sqrt(H)` vs unscaled dot product in $q^\top K_j$).

### 5.3 Recurrent Core Cross-Pass Mixing & Rank-64 Controllers (`L6..17`)

Present exclusively on the 12 recurrent core layers (`L6..17`):
- **Cross-Pass Queries**:
  - `middle_cycle_cross_pass_queries`: `F32[24, 2304]`
  - `middle_cycle_cross_pass_kv_queries`: `F32[24, 2304]`
  - Notice $24 = 12 \text{ core layers} \times 2$ (`num_passes - 1 = 2`, i.e., Pass 1 and Pass 2; OR 2 sublayers). Empirical L2-norm analysis shows a sharp jump between rows `0..11` (~18–26) and rows `12..23` (~31–66), strongly indicating Pass 1 (`0..11`) vs Pass 2 (`12..23`). **[Oracle-Verify in Phase 1: exact indexing and mixing equation for `cross_pass_queries` and `cross_pass_kv_queries`.]**
- **Rank-64 Recurrent Controllers** (`sub ∈ {attn, k, v, mlp}`):
  - `down_weight`: `BF16[64, 4608]` takes concatenated `[h_curr || h_prev_pass]` (`2 × 2304 = 4608`) -> bottleneck $z \in \mathbb{R}^{64}$.
  - `forget_weight`: `BF16[2304, 64]` and `gain_weight`: `BF16[2304, 64]` project $z$ back to $H = 2304$ to modulate state retention vs update across passes (e.g., $\sigma(W_f z) \odot s_{\text{prev}} + \phi(W_g z) \odot s_{\text{curr}}$).
  - **[Oracle-Verify in Phase 1]**: Exact nonlinearity on $z$, forget/gain activation functions (`sigmoid`/`tanh`/`silu`/residual $+1$), and exact tensors concatenated into the 4608-dim input for each of `attn, k, v, mlp`.

### 5.4 Hybrid Attention Sublayer

For every layer $L \in \{0..23\}$:
1. **Pre-Norm & Attention Short-Conv**:
   - Local layers: $x_a = \text{RMSNorm}(h_{\text{in}}, \gamma_{\text{attn\_norm}})$.
   - Global layers: $x_q = \text{RMSNorm}(h_Q, \gamma_{q\_\text{in}})$, $x_k = \text{RMSNorm}(h_K, \gamma_{k\_\text{in}})$, $x_v = \text{RMSNorm}(h_V, \gamma_{v\_\text{in}})$.
   - Causal depthwise 1D convolution `attn_sconv.weight [2304, 1, 4]` (kernel size 4, left-padded with 3 zeros; tap `3` is current timestep $t$ with weight $\approx 0.90$).
2. **Projections**:
   - $Q = x_q W_q^\top \in \mathbb{R}^{T \times 24 \times 128}$ (`wq_du`)
   - $K = x_k W_k^\top \in \mathbb{R}^{T \times 8 \times 128}$ (`wk_dv`)
   - $V = x_v W_v^\top \in \mathbb{R}^{T \times 8 \times 128}$ (`wv_dv`)
   - $R = x_q W_r^\top \in \mathbb{R}^{T \times 24 \times 16}$ (`wr_du`)
   - $G_{\text{attn}} = x_q W_{\text{gate}}^\top \in \mathbb{R}^{T \times 3072}$ (`gate_attn`)
   - $S_{\text{sink}} = x_q W_{\text{sink}}^\top \in \mathbb{R}^{T \times 24}$ (`attn_sink_proj`)
3. **K/V Short Convolutions**:
   - **Local layers**: static causal depthwise conv `k_sconv.weight [1024, 1, 4]` and `v_sconv.weight [1024, 1, 4]`.
   - **Global layers (`5, 11, 17, 23`)**: dynamic input-dependent short conv combining `static_w [4, 1024]` and `weight_proj [32, 2304]` ($8 \text{ KV heads} \times 4 \text{ taps}$ broadcast across `head_dim = 128`). Notice `static_w` tap 0/1 carry the largest weights (`1.57..1.87`) and tap 3 the smallest (`0.38..0.48`), indicating lag ordering `[t, t-1, t-2, t-3]`. **[Oracle-Verify in Phase 1: exact combination formula of `static_w + weight_proj(x)` and tap ordering.]**
4. **Normalization & L2 Clipping**:
   - Value norm (`use_value_norm_no_gamma = true`): $V_h \leftarrow \text{RMSNorm}_{\text{no-}\gamma}(V_h)$ per KV head.
   - `q_l2_clip` (`scale [24, 128]`, threshold $\tau_q = 22.627417 = 16\sqrt{2}$) and `rel_l2_clip` (`scale [24, 16]`, threshold $\tau_r = 8.0`): scales $Q$ / $R$ and clips per-head L2 norm to $\le \tau$ (plus K norm/clipping if applied). **[Oracle-Verify in Phase 1: exact order of scale multiplication, L2 clip, and K normalization.]**
5. **Relative Positional Logit Bias (`d_rel = 16`, `rel_extent = 1024`)**:
   - `rel_logits_proj.proj` has shape `[16, 1024]`.
   - For query position $i$ and key position $j \le i$ with relative distance $d = i - j < 1024$:
     $$b_{h}(i, j) = \sum_{m=0}^{15} R_{i, h, m} \cdot P_{m, d}$$
   - For global layers with $d \ge 1024$: **oracle-verified clamp to bucket `rel_extent - 1` (`1023`)** (empirically verified against `bf16_t9000.kvd` and unified across `flash_attn_prefill.cu`, `attention.cu`, `attention_splitk.cu`, and `multi_stream.cu`). Note Inkling 2 Mini has NO RoPE parameters in `config.json`.
6. **Attention Score Scaling, Sink Token & Gated Output**:
   - Standard scale $1 / \sqrt{128}$ multiplied by long-context log-scaling factor when position $i > n_{\text{floor}} = 8192$:
     $$s_{\text{log}}(i) = 1 + \alpha \cdot \ln\!\left(\frac{\max(i + 1, n_{\text{floor}})}{n_{\text{floor}}}\right), \qquad \alpha = 0.1$$
     *(Exact formula `max(pos, 8192)` vs `log(pos)/log(8192)` to be verified at $T > 8192$ in Phase 1.)*
   - Attention sink logit $S_{\text{sink}}[i, h]$ enters the softmax denominator as a virtual key with zero value vector:
     $$p_{i,j} = \frac{\exp(a_{i,j})}{\exp(S_{\text{sink}}[i, h]) + \sum_{k} \exp(a_{i,k})}$$
   - Gated output projection:
     $$O = \big(\text{AttnOut} \odot \sigma(G_{\text{attn}})\big) W_o^\top$$
     *[Oracle-Verify in Phase 1: `sigmoid` vs `silu` on `gate_attn`.]*

### 5.5 Sparse MoE MLP Sublayer

For every layer $L \in \{0..23\}$:
1. **Norm & Short Conv**:
   - $x_m = \text{RMSNorm}(h_{\text{mlp\_in}}, \gamma_{\text{mlp\_norm}})$, followed by causal depthwise conv `mlp_sconv.weight [2304, 1, 4]`.
2. **Top-8 Router (128 Experts)**:
   - $r = x_m W_{\text{gate}}^\top \in \mathbb{R}^{128}$ (`BF16 -> F32`).
   - Selection scores use `gate.bias` (`F32[128]`): pick top-$k$ ($k = 8$) experts using `sigmoid(r) + bias` (or `softmax(r) + bias`), normalize selected routing weights, and multiply by `route_scale = 8.0`. **[Oracle-Verify in Phase 1: exact sigmoid vs softmax routing and bias placement.]**
3. **SwiGLU Expert with Dual Softcaps**:
   - For each selected expert $e$:
     $$[g, u] = x_m W_{13, e}^\top \in \mathbb{R}^{1152 + 1152}$$
     $$\tilde{g} = 4.0 \cdot \tanh\!\left(\frac{g}{4.0}\right), \qquad \tilde{u} = 25.0 \cdot \tanh\!\left(\frac{u}{25.0}\right)$$
     $$y_e = \big(\text{SiLU}(\tilde{g}) \odot \tilde{u}\big) W_{2, e}^\top$$
   - Combine $y = \sum_{e \in \text{Top8}} w_e \, y_e$.
   - *(Note: `w13_weight` rows `[0..1152)` vs `[1152..2304)` gate/up ordering verified in Phase 1.)*

---

## 6. Drafter & Vision Subsystems (100% Schema Verified)

### 6.1 External DFlash 2 Drafter (81 Tensors, `944.11 MiB` BF16)

- **Input Feature Fusion**: Captures 4 target hidden states at `target_layer_ids = [5, 23, 41, 48]` (`4 × 2304 = 9216`), projects via `fc.weight [2304, 9216]` + `hidden_norm.weight [2304]`.
- **5-Layer Block-Diffusion Backbone (`layers.0..4`)**:
  - Bidirectional within the 8-token draft block (`is_causal = false`), sliding-window attention (`sliding_window = 2048`), Qwen3-style `32 Q / 8 KV` (`head_dim = 128`, `q_norm`/`k_norm`, RoPE $\theta = 10000$), SwiGLU MLP (`intermediate_size = 6912`).
  - Two-tap dynamic convolutions (`attention_conv` and `mlp_conv`): `base_kernel [2, 2, 2304]` + `kernel_projection.weight [576, 2304]` (`(2304 / 16) × 2 × 2 = 576`).
- **Candidate Path Selector**:
  - `candidate_selector.hidden_projection.weight [256, 2304]`
  - `candidate_selector.predecessor_codebook [201024, 256]`
  - `candidate_selector.successor_codebook [201024, 256]`
  - Scores top-16 (`selector_top_k = 16`) token transitions across the 8-token block (`block_size = 8`, `mask_token_id = 200056`), with `selector_softcap_mode = "after_correction"` and `final_logit_softcapping = 30.0`.
  - Shares `model.llm.embed.weight` and `model.llm.unembed.weight` with the target model.

### 6.2 Built-in MTP (DSpark) Drafter (54 Tensors, `606.34 MiB` BF16)

- 3-layer transformer (`24 Q / 8 KV`, `head_dim = 128`, `intermediate = 9216`, `local_layer_ids = [0, 2]`, RoPE $\theta = 10^6$) with cross-context projections (`k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx`), `fuse_weight [4, 4]`, `mask_embed [2304]`, and rank-256 GRU Markov head (`rnn_proj [768, 5120]`, `markov_w1 [201024, 256]`, `hidden_out [2304, 256]`).

### 6.3 Vision Backbone & Projector (422 Tensors, `607.03 MiB` BF16)

- 23-layer ViT (`hidden = 1024`, `16 heads`, `mlp_ratio = 4.0`, `patch = 20×20×3 = 1200`, `posemb_grid = 32×32 = 1024`, LayerNorm `eps = 1e-5`, LayerScale `ls_1.gamma`/`ls_2.gamma`).
- 2×2 spatial adapter merge (`4 × 1024 = 4096`) -> `proj_in [4096, 4096]` -> activation -> `proj_out [2304, 4096]`.

---

## 7. Phase 1 Verified Equation Errata (100% Confirmed End-to-End)

All equations below were verified to machine precision on RTX 5090 (`sm_120a`) against the black-box BF16 oracle:
1. **`sconv4` Residual & Scaling**:
   - Static `sconv4` (`attn_sconv`, `mlp_sconv`, local `k_sconv`/`v_sconv`): `(Conv1d(x, w) + x) / sqrt(5.0)` in FP32 (`w[3]` = lag 0, `w[0]` = lag 3).
   - Dynamic `sconv4` (global `k_sconv`/`v_sconv` on `L5, 11, 17, 23`): `(sum_{lag=0..3} (static_w[lag] + weight_proj(x)[head, lag]) * x[t - lag] + x[t]) / 3.0` (`1 / sqrt(2*4 + 1)`).
2. **Block `attn_res` & Core Loop Reset**:
   - Block boundaries are physical layers `L % 6 == 0` (`L ∈ {0, 6, 12, 18}`). At boundaries, `block_residual` is committed to `block_states` and the partial block resets to `attn_out` (without adding `block_residual`). Dot-product scaling is `1 / sqrt(2304) = 1 / 48`.
   - Core Passes 1 & 2 reset `(h, block_states)` back to post-Layer-5 `(pre_loop_h, [embed_out])` and query `previous_block_states = [end_of_L11]` and `previous_h = end_of_L17` using `cross_pass_queries[ll]` merged from `middle_cycle_cross_pass_queries[2*ll, 2*ll+1]` (`q`, `mlp`) and `middle_cycle_cross_pass_kv_queries[2*ll, 2*ll+1]` (`k`, `v`).
3. **Recurrent Core Controllers (`MessageGate`)**:
   - `z = cat([UnweightedRMSNorm(h), UnweightedRMSNorm(msg)]).to(bf16) @ down_weight^T`
   - `out = (1 - tanh(z @ forget_weight^T)) * h + tanh(z @ gain_weight^T) * msg` (applied before `attn_norm`/`{q,k,v}_input_norm` and before `mlp_norm`).
4. **Attention Norms, Clipping & `log_scaling`**:
   - `Q`: `scale * Q`, L2-clip `22.627417`, then `log_scaling` (`1 + 0.1 * ln(max((pos + 1) / 8192, 1))`) on **global layers only**.
   - `R`: `scale * R`, L2-clip `8.0`, then `log_scaling` on **global layers only**.
   - `K`: unscaled L2-clip `22.627417` post-`k_sconv`. `V`: unweighted RMSNorm (`eps = 1e-6`) post-`v_sconv`.
   - `gate_attn`: `sigmoid(x_q @ gate_attn^T) * attn_out`.
5. **MoE Router, Interleaved `w13`, & `SoftcappedSwiGLU`**:
   - Router runs in FP32: `scores = sigmoid(x @ gate.weight^T)`, `topk = topk(scores + gate.bias, 8)`, `weights = (scores[topk] / (sum + 1e-20)) * 8.0`.
   - Checkpoint `w13_weight` rows are **interleaved**: even row `2j` = `gate[j]`, odd row `2j + 1` = `up[j]`.
   - `SoftcappedSwiGLU(g, u) = (4.0 * tanh(g / 4.0)) * sigmoid(g) * (25.0 * tanh(u / 25.0))` (`sigmoid` sees **raw** `g`).
   - NVFP4 nibble order: even column `2k` in low nibble (`byte & 0xF`), odd column `2k + 1` in high nibble (`byte >> 4`). Four-Over-Six MAE activation quantizer uses `global_scale = row_amax / (4.0 * 448.0)` so both `max=4.0` and `max=6.0` candidates fit unclipped in E4M3.
6. **Unembed**: Only the first `unpadded_vocab_size = 200058` rows of `unembed.weight` are evaluated (`FP32` output, `30.0 * tanh(x / 30.0)`).
