#!/usr/bin/env python3
"""Clean-sheet PyTorch Golden Reference Runner for Qwen4-35B-A3B-NVFP4 + Empirical DFlash2 Tap Probe.

Implements the exact locked mathematical specification from `docs/QWEN4-SPEC.md` and
`ref/transformers-pr51678/modeling_qwen4_moe.py` with exact ModelOpt 0.48.0 NVFP4 dequantization,
generating layer-by-layer golden tensors and KVDIFF01 `.kvd` logits files for Phase-2 CUDA parity
verification:
  - T=1 and T=64 token sequences
  - Layer 0 GDN (attn_out + R_0)
  - Layer 1 PLE + GDN (ple_out + R_1)
  - Layer 3 QSA (attn_out + indexer scores + R_3)
  - Final Pre-Mixer R_39, Final Mixed [T, 2048], LM Head logits (.kvd + last-token .bin)
  - MTP Layer 0 (fused, R_mtp, mixed, logits .kvd)
  - Empirical DFlash2 tap extraction probe on `Qwen4-35B-A3B-Dflash2` across target_layer_ids=[19,23,27,31,35]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
import tiktoken
from tiktoken.load import load_tiktoken_bpe

E2M1_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)


class ShardStore:
    """Lazy zero-copy Safetensors shard reader (never loads unused PLE/expert weights into RAM)."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())
            self.weight_map: Dict[str, str] = idx["weight_map"]
        else:
            self.weight_map = {}
            with safe_open(model_dir / "model.safetensors", framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.weight_map[k] = "model.safetensors"
        self._handles: Dict[str, object] = {}

    def _handle(self, filename: str):
        h = self._handles.get(filename)
        if h is None:
            h = safe_open(self.model_dir / filename, framework="pt", device="cpu")
            self._handles[filename] = h
        return h

    def get(self, name: str) -> torch.Tensor:
        return self._handle(self.weight_map[name]).get_tensor(name)

    def get_slice(self, name: str):
        return self._handle(self.weight_map[name]).get_slice(name)


def dequant_nvfp4(weight_u8: torch.Tensor, scale_f8: torch.Tensor, s2_f32: torch.Tensor) -> torch.Tensor:
    """Exact ModelOpt 0.48.0 NVFP4 dequant: e2m1(q) * e4m3(scale) * weight_scale_2 -> bf16."""
    lo = (weight_u8 & 0x0F).to(torch.long)
    hi = ((weight_u8 >> 4) & 0x0F).to(torch.long)
    q = torch.stack([E2M1_LUT[lo], E2M1_LUT[hi]], dim=-1).reshape(weight_u8.shape[0], -1)
    sc = scale_f8.to(torch.float32) * s2_f32.to(torch.float32)
    return (q * sc.repeat_interleave(16, dim=-1)).to(torch.bfloat16)


def rmsnorm_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, group_size: Optional[int] = None) -> torch.Tensor:
    """Qwen4MoeTextRMSNorm: FP32 norm * (1.0 + w.float()) -> x.dtype."""
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.to(x.dtype)


def rmsnorm_plain(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNorm with plain `w` (used by DFlash2)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * weight.float()).to(x.dtype)


def rmsnorm_gated_gdn(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """SOLE Qwen4 RMSNorm exception: GDN linear_attn.norm uses PLAIN w (NO +1) and sigmoid(z)."""
    input_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    normed = (xf * torch.rsqrt(var + eps)).to(input_dtype)
    out = weight * normed
    out = out * torch.sigmoid(gate.float())
    return out.to(input_dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def build_rope_cos_sin(seq_len: int, rotary_dim: int = 64, theta: float = 1e7, dtype=torch.bfloat16) -> Tuple[torch.Tensor, torch.Tensor]:
    """1D text RoPE (interleaved MRoPE collapses to standard NeoX RoPE for 1D positions)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, rotary_dim // 2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, rotary_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., head_dim], cos/sin broadcastable to [..., rotary_dim]."""
    rdim = cos.shape[-1]
    x_rot, x_pass = x[..., :rdim], x[..., rdim:]
    x_rot = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat([x_rot, x_pass], dim=-1)


def hyper_connection(
    store: ShardStore,
    prefix: str,
    R: torch.Tensor,
    use_combine: bool = True,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
):
    w_norm = store.get(f"{prefix}.hc_norm.weight")
    w_down = store.get(f"{prefix}.input_mix_weight_down.weight")
    w_up = store.get(f"{prefix}.input_mix_weight_up.weight")
    n = rmsnorm_gemma(R, w_norm, eps=eps, group_size=hidden_size)
    a = F.silu(F.linear(n, w_down) / hc_count)
    w_mix = torch.sigmoid(F.linear(a, w_up)).unflatten(-1, (hc_count, hidden_size))
    mixed = (w_mix * n.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    if not use_combine:
        return mixed
    w_inj = store.get(f"{prefix}.block_inject_weight.weight")
    inject = 2.0 * torch.sigmoid(F.linear(n, w_inj) / hc_count)
    return mixed, R, inject


def run_ple_layer(store: ShardStore, lm_prefix: str, layer_idx: int, R: torch.Tensor, token_ids: List[int], eos: int = 248044) -> torch.Tensor:
    """Exact Qwen4 PLE layer with lazy per-row FP8 shard lookup & dilated conv1d (k=4, d=3)."""
    p = f"{lm_prefix}.layers.{layer_idx}.ple"
    pe = f"{p}.ple_embedding"
    mult = store.get(f"{pe}.layer_multipliers").tolist()
    sizes = store.get(f"{pe}.ngram_heads_vocab_sizes").tolist()
    offs = store.get(f"{pe}.ngram_heads_offsets").tolist()
    w_scale = float(store.get(f"{pe}.ngram_embedding.weight_scale").item())
    shard_rows = 1_250_028

    # Compute exact 16-head hashed indices with EOS reset
    prev_2, prev_1 = eos, eos
    T = len(token_ids)
    emb_rows = torch.empty((T, 16, 128), dtype=torch.bfloat16)
    for t, tok in enumerate(token_ids):
        s0 = tok
        s1 = prev_1
        s2 = eos if prev_1 == eos else prev_2
        prev_2, prev_1 = prev_1, tok
        m2 = (s0 * mult[0]) ^ (s1 * mult[1])
        m3 = m2 ^ (s2 * mult[2])
        for h in range(16):
            mixed = m2 if h < 8 else m3
            row = (mixed % sizes[h]) + offs[h]
            sh = row // shard_rows
            loc = row % shard_rows
            sl = store.get_slice(f"{pe}.ngram_embedding.shard_{sh}.weight")
            fp8_vec = sl[loc : loc + 1, :].squeeze(0)
            emb_rows[t, h] = (fp8_vec.to(torch.float32) * w_scale).to(torch.bfloat16)

    emb = emb_rows.reshape(T, 2048)
    key_proj = store.get(f"{p}.key_proj.weight")
    val_proj = store.get(f"{p}.value_proj.weight")
    norm_key = store.get(f"{p}.norm_key.weight")
    norm_query = store.get(f"{p}.norm_query.weight")
    norm_conv = store.get(f"{p}.norm_conv.weight")
    conv_w = store.get(f"{p}.conv1d.weight")  # [8192, 1, 4]

    key_normed = rmsnorm_gemma(F.linear(emb, key_proj), norm_key, group_size=2048).unflatten(-1, (4, 2048))
    value = F.linear(emb, val_proj)
    query_normed = rmsnorm_gemma(R, norm_query, group_size=2048).unflatten(-1, (4, 2048))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(2048.0)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)  # [T, 8192]
    gated_normed = rmsnorm_gemma(gated_value, norm_conv, group_size=2048)

    # Dilated causal conv1d: dilation = 3, kernel = 4, state_len = 9
    x_c = gated_normed.transpose(0, 1).unsqueeze(0)  # [1, 8192, T]
    x_c = F.pad(x_c, (9, 0))
    conv_out = F.silu(F.conv1d(x_c, conv_w, groups=8192, dilation=3)).squeeze(0).transpose(0, 1)
    return gated_value + conv_out


def run_gdn_layer(store: ShardStore, prefix: str, x: torch.Tensor) -> torch.Tensor:
    """Exact Qwen4 Gated DeltaNet forward (sequential FP32 recurrence, plain-w RMSNormGated + sigmoid)."""
    T = x.shape[0]
    w_qkv = store.get(f"{prefix}.in_proj_qkv.weight")
    w_z = store.get(f"{prefix}.in_proj_z.weight")
    w_a = store.get(f"{prefix}.in_proj_a.weight")
    w_b = store.get(f"{prefix}.in_proj_b.weight")
    w_conv = store.get(f"{prefix}.conv1d.weight")  # [8192, 1, 4]
    a_log = store.get(f"{prefix}.A_log")
    dt_bias = store.get(f"{prefix}.dt_bias")
    w_norm = store.get(f"{prefix}.norm.weight")  # [128]
    w_out = store.get(f"{prefix}.out_proj.weight")

    mixed_qkv = F.linear(x, w_qkv).transpose(0, 1).unsqueeze(0)  # [1, 8192, T]
    mixed_qkv = F.silu(F.conv1d(F.pad(mixed_qkv, (3, 0)), w_conv, groups=8192)).squeeze(0).transpose(0, 1)

    q, k, v = torch.split(mixed_qkv, [2048, 2048, 4096], dim=-1)
    q = q.reshape(T, 16, 128).repeat_interleave(2, dim=1).float()
    k = k.reshape(T, 16, 128).repeat_interleave(2, dim=1).float()
    v = v.reshape(T, 32, 128).float()

    q = l2norm(q, dim=-1, eps=1e-6) / math.sqrt(128.0)
    k = l2norm(k, dim=-1, eps=1e-6)

    z = F.linear(x, w_z).reshape(T, 32, 128)
    beta = torch.sigmoid(F.linear(x, w_b)).float()  # [T, 32]
    g = -a_log.float().exp() * F.softplus(F.linear(x, w_a).float() + dt_bias.float())  # [T, 32]

    S = torch.zeros((32, 128, 128), dtype=torch.float32)
    core_out = torch.empty((T, 32, 128), dtype=torch.float32)
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv_mem = (S * k[t, :, :, None]).sum(dim=-2)  # [32, 128]
        delta = (v[t] - kv_mem) * beta[t, :, None]
        S = S + k[t, :, :, None] * delta[:, None, :]
        core_out[t] = (S * q[t, :, :, None]).sum(dim=-2)

    o_norm = rmsnorm_gated_gdn(core_out.to(x.dtype).reshape(-1, 128), z.reshape(-1, 128), w_norm)
    return F.linear(o_norm.reshape(T, 4096), w_out)


def run_qsa_layer(
    store: ShardStore,
    prefix: str,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    return_indexer_info: bool = False,
):
    """Exact Qwen4 QSA layer (interleaved Q+gate, QK-norm, partial RoPE-64, ReLU indexer, GQA 16/2)."""
    T = x.shape[0]
    w_q = store.get(f"{prefix}.q_proj.weight")
    w_k = store.get(f"{prefix}.k_proj.weight")
    w_v = store.get(f"{prefix}.v_proj.weight")
    w_o = store.get(f"{prefix}.o_proj.weight")
    w_qn = store.get(f"{prefix}.q_norm.weight")
    w_kn = store.get(f"{prefix}.k_norm.weight")
    w_iqk = store.get(f"{prefix}.indexer.index_qk_proj.weight")
    w_iqn = store.get(f"{prefix}.indexer.q_layernorm.weight")
    w_ikn = store.get(f"{prefix}.indexer.k_layernorm.weight")

    # 1. Indexer
    iqk = F.linear(x, w_iqk)  # [T, 640]
    iq, ik_raw = torch.split(iqk, [512, 128], dim=-1)
    iq = rmsnorm_gemma(iq.reshape(T, 4, 128), w_iqn)
    iq = apply_partial_rope(iq, cos[:, None, :], sin[:, None, :])  # [T, 4, 128]

    num_complete_blocks_total = T // 4
    block_scores_last = None
    sel_mask = torch.zeros((T, T), dtype=torch.bool)
    if num_complete_blocks_total > 0:
        grouped = ik_raw[: num_complete_blocks_total * 4].reshape(num_complete_blocks_total, 4, 128)
        k_bar = rmsnorm_gemma(grouped.float().mean(dim=1).to(x.dtype), w_ikn)  # [B, 128]
        starts = torch.arange(num_complete_blocks_total) * 4
        k_bar = apply_partial_rope(k_bar, cos[starts], sin[starts])  # [B, 128]

    for t in range(T):
        vis = t + 1
        nb = vis // 4
        if nb > 0:
            sc = torch.matmul(iq[t].float(), k_bar[:nb].float().transpose(0, 1))  # [4, nb]
            sc = torch.relu(sc).sum(dim=0) / math.sqrt(128.0)  # [nb]
            if t == T - 1:
                block_scores_last = sc.clone()
            topk_b = torch.topk(sc, min(512, nb)).indices
            for b_idx in topk_b.tolist():
                sel_mask[t, b_idx * 4 : b_idx * 4 + 4] = True
        for tail_i in range(nb * 4, vis):
            sel_mask[t, tail_i] = True

    # 2. Main QSA Attention (interleaved Q + gate per head!)
    qg = F.linear(x, w_q).reshape(T, 16, 512)
    q, gate = torch.chunk(qg, 2, dim=-1)  # [T, 16, 256] each
    gate = gate.reshape(T, 4096)
    q = rmsnorm_gemma(q, w_qn).transpose(0, 1)  # [16, T, 256]
    k = rmsnorm_gemma(F.linear(x, w_k).reshape(T, 2, 256), w_kn).transpose(0, 1)  # [2, T, 256]
    v = F.linear(x, w_v).reshape(T, 2, 256).transpose(0, 1)  # [2, T, 256]

    q = apply_partial_rope(q, cos[None, :, :], sin[None, :, :])
    k = apply_partial_rope(k, cos[None, :, :], sin[None, :, :])

    k_rep = k.repeat_interleave(8, dim=0)  # [16, T, 256]
    v_rep = v.repeat_interleave(8, dim=0)

    attn_logits = torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) / 16.0
    attn_logits = attn_logits.masked_fill(~sel_mask[None, :, :], float("-inf"))
    attn_probs = F.softmax(attn_logits, dim=-1).to(x.dtype)
    attn_out = torch.matmul(attn_probs, v_rep).transpose(0, 1).contiguous().reshape(T, 4096)
    attn_out = attn_out * torch.sigmoid(gate)
    out = F.linear(attn_out, w_o)
    if return_indexer_info:
        return out, block_scores_last
    return out


def run_moe_layer_nvfp4(store: ShardStore, prefix: str, x: torch.Tensor) -> torch.Tensor:
    """Exact Qwen4 Sparse MoE with lazy ModelOpt NVFP4 dequantization ONLY for active experts."""
    T, H = x.shape
    w_gate = store.get(f"{prefix}.gate.weight")
    router_logits = F.linear(x, w_gate)
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_w, topk_idx = torch.topk(router_probs, 8, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    out = torch.zeros_like(x)
    active_experts = sorted(set(topk_idx.reshape(-1).tolist()))
    for e in active_experts:
        tok_pos, k_pos = torch.where(topk_idx == e)
        xe = x[tok_pos]
        ep = f"{prefix}.experts.{e}"
        wg = dequant_nvfp4(store.get(f"{ep}.gate_proj.weight"), store.get(f"{ep}.gate_proj.weight_scale"), store.get(f"{ep}.gate_proj.weight_scale_2"))
        wu = dequant_nvfp4(store.get(f"{ep}.up_proj.weight"), store.get(f"{ep}.up_proj.weight_scale"), store.get(f"{ep}.up_proj.weight_scale_2"))
        wd = dequant_nvfp4(store.get(f"{ep}.down_proj.weight"), store.get(f"{ep}.down_proj.weight_scale"), store.get(f"{ep}.down_proj.weight_scale_2"))
        ye = F.linear(F.silu(F.linear(xe, wg)) * F.linear(xe, wu), wd)
        ye = ye * topk_w[tok_pos, k_pos, None]
        out.index_add_(0, tok_pos, ye.to(out.dtype))

    # Shared expert
    ws_g = store.get(f"{prefix}.shared_expert.gate_proj.weight")
    ws_u = store.get(f"{prefix}.shared_expert.up_proj.weight")
    ws_d = store.get(f"{prefix}.shared_expert.down_proj.weight")
    ws_gate = store.get(f"{prefix}.shared_expert_gate.weight")
    shared_out = F.linear(F.silu(F.linear(x, ws_g)) * F.linear(x, ws_u), ws_d)
    shared_out = torch.sigmoid(F.linear(x, ws_gate)) * shared_out
    return out + shared_out


def run_moe_layer_fused_bf16(store: ShardStore, prefix: str, x: torch.Tensor) -> torch.Tensor:
    """Exact MTP Layer 0 fused 3D BF16 MoE."""
    w_gate = store.get(f"{prefix}.gate.weight")
    router_logits = F.linear(x, w_gate)
    router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_w, topk_idx = torch.topk(router_probs, 8, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(x.dtype)

    gate_up_sl = store.get_slice(f"{prefix}.experts.gate_up_proj")
    down_sl = store.get_slice(f"{prefix}.experts.down_proj")
    out = torch.zeros_like(x)
    for e in sorted(set(topk_idx.reshape(-1).tolist())):
        tok_pos, k_pos = torch.where(topk_idx == e)
        xe = x[tok_pos]
        w13 = gate_up_sl[e : e + 1, :, :].squeeze(0)
        w2 = down_sl[e : e + 1, :, :].squeeze(0)
        g, u = F.linear(xe, w13).chunk(2, dim=-1)
        ye = F.linear(F.silu(g) * u, w2) * topk_w[tok_pos, k_pos, None]
        out.index_add_(0, tok_pos, ye.to(out.dtype))

    ws_g = store.get(f"{prefix}.shared_expert.gate_proj.weight")
    ws_u = store.get(f"{prefix}.shared_expert.up_proj.weight")
    ws_d = store.get(f"{prefix}.shared_expert.down_proj.weight")
    ws_gate = store.get(f"{prefix}.shared_expert_gate.weight")
    shared_out = F.linear(F.silu(F.linear(x, ws_g)) * F.linear(x, ws_u), ws_d)
    return out + torch.sigmoid(F.linear(x, ws_gate)) * shared_out


def write_kvdiff01(path: Path, logits_f32: torch.Tensor, tokens: List[int], top_k: int = 32):
    """Write exact KVDIFF01 binary oracle file readable by `genesis_core::KvDiffFile::load`."""
    T, V = logits_f32.shape
    logp = F.log_softmax(logits_f32, dim=-1)
    top_vals, top_ids = torch.topk(logp, top_k, dim=-1)
    with open(path, "wb") as f:
        f.write(b"KVDIFF01")
        f.write(struct.pack("<II", T, top_k))
        for pos in range(T):
            top1_tok = int(top_ids[pos, 0].item())
            next_tok = tokens[pos + 1] if pos + 1 < T else top1_tok
            next_lp = float(logp[pos, next_tok].item())
            f.write(struct.pack("<IIf", pos, top1_tok, next_lp))
            for j in range(top_k):
                f.write(struct.pack("<If", int(top_ids[pos, j].item()), float(top_vals[pos, j].item())))


def save_f32_bin(path: Path, t: torch.Tensor):
    arr = t.detach().to(torch.float32).contiguous().numpy()
    arr.tofile(path)


def run_forward(
    store: ShardStore,
    tokens: List[int],
    capture_dflash_layers: Optional[set] = None,
):
    T = len(tokens)
    lm_prefix = "model.language_model"
    emb_sl = store.get_slice(f"{lm_prefix}.embed_tokens.weight")
    emb = torch.stack([emb_sl[tid : tid + 1, :].squeeze(0) for tid in tokens], dim=0)  # [T, 2048]
    R = emb.repeat(1, 4)  # [T, 8192]

    cos, sin = build_rope_cos_sin(T, rotary_dim=64, theta=1e7, dtype=emb.dtype)
    qsa_layers = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}

    golden = {"embed_out": emb.clone()}
    # Candidate DFlash2 tap banks keyed by candidate_name -> dict[layer_idx -> Tensor[T, 2048]]
    tap_candidates: Dict[str, Dict[int, torch.Tensor]] = {
        "A_next_attn_hc_mixed": {},
        "B_R_after_mean4": {},
        "C_R_after_sum4": {},
        "D_R_after_stream0": {},
        "E_cur_mlp_hc_mixed_plus_mlp": {},
        "F_cur_attn_hc_mixed": {},
        "G_R_before_mean4": {},
        "H_final_mixer_on_R_after": {},
    }

    for l in range(40):
        lp = f"{lm_prefix}.layers.{l}"
        if capture_dflash_layers and l in capture_dflash_layers:
            tap_candidates["G_R_before_mean4"][l] = R.reshape(T, 4, 2048).mean(dim=1).clone()
        # Capture A for layer l-1 using layer l's attn_hyper_connection
        if capture_dflash_layers and (l - 1) in capture_dflash_layers:
            mixed_next, _, _ = hyper_connection(store, f"{lp}.attn_hyper_connection", R, use_combine=True)
            tap_candidates["A_next_attn_hc_mixed"][l - 1] = mixed_next.clone()

        if l == 1:
            ple_out = run_ple_layer(store, lm_prefix, l, R, tokens)
            golden["layer1_ple_out"] = ple_out.clone()
            R = R + ple_out

        mixed_a, hyper_in, inj_a = hyper_connection(store, f"{lp}.attn_hyper_connection", R, use_combine=True)
        if capture_dflash_layers and l in capture_dflash_layers:
            tap_candidates["F_cur_attn_hc_mixed"][l] = mixed_a.clone()

        if l in qsa_layers:
            if l == 3:
                attn_out, idx_scores = run_qsa_layer(store, f"{lp}.self_attn", mixed_a, cos, sin, return_indexer_info=True)
                golden["layer3_qsa_attn_out"] = attn_out.clone()
                if idx_scores is not None:
                    golden["layer3_qsa_idx_scores_last"] = idx_scores.clone()
            else:
                attn_out = run_qsa_layer(store, f"{lp}.self_attn", mixed_a, cos, sin)
        else:
            attn_out = run_gdn_layer(store, f"{lp}.linear_attn", mixed_a)
            if l == 0:
                golden["layer0_gdn_attn_out"] = attn_out.clone()

        R = hyper_in + (attn_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)

        mixed_m, hyper_in_m, inj_m = hyper_connection(store, f"{lp}.mlp_hyper_connection", R, use_combine=True)
        mlp_out = run_moe_layer_nvfp4(store, f"{lp}.mlp", mixed_m)
        R = hyper_in_m + (mlp_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)

        if l == 0:
            golden["layer0_out"] = R.clone()
        elif l == 1:
            golden["layer1_out"] = R.clone()
        elif l == 3:
            golden["layer3_out"] = R.clone()

        if capture_dflash_layers and l in capture_dflash_layers:
            tap_candidates["B_R_after_mean4"][l] = R.reshape(T, 4, 2048).mean(dim=1).clone()
            tap_candidates["C_R_after_sum4"][l] = R.reshape(T, 4, 2048).sum(dim=1).clone()
            tap_candidates["D_R_after_stream0"][l] = R[:, :2048].clone()
            tap_candidates["E_cur_mlp_hc_mixed_plus_mlp"][l] = (mixed_m + mlp_out).clone()
            tap_candidates["H_final_mixer_on_R_after"][l] = hyper_connection(
                store, f"{lm_prefix}.hyper_connection_mixer", R, use_combine=False
            ).clone()

    golden["pre_mixer_wide"] = R.clone()
    final_mixed = hyper_connection(store, f"{lm_prefix}.hyper_connection_mixer", R, use_combine=False)
    golden["final_mixed"] = final_mixed.clone()

    lm_head = store.get("lm_head.weight")
    logits = F.linear(final_mixed.float(), lm_head.float())
    golden["logits"] = logits
    return golden, tap_candidates, lm_head


def run_mtp_layer0(store: ShardStore, R_39: torch.Tensor, next_tokens: List[int], lm_head: torch.Tensor):
    """Exact Qwen4 MTP Layer 0 forward pass (pre_fc_norm_hidden UNGROUPED over 8192!)."""
    T = len(next_tokens)
    emb_sl = store.get_slice("model.language_model.embed_tokens.weight")
    next_emb = torch.stack([emb_sl[tid : tid + 1, :].squeeze(0) for tid in next_tokens], dim=0)

    w_pne = store.get("mtp.pre_fc_norm_embedding.weight")
    w_pnh = store.get("mtp.pre_fc_norm_hidden.weight")
    w_fce = store.get("mtp.fc_embedding.weight")
    w_fch = store.get("mtp.fc_hidden.weight")

    e_proj = F.linear(rmsnorm_gemma(next_emb, w_pne, group_size=None), w_fce)  # [T, 2048]
    h_norm = rmsnorm_gemma(R_39, w_pnh, group_size=None)  # UNGROUPED over 8192!
    h_proj = F.linear(h_norm.view(T, 4, 2048), w_fch)  # [T, 4, 2048]
    fused = (e_proj.unsqueeze(-2) + h_proj).view(T, 8192)

    cos, sin = build_rope_cos_sin(T, rotary_dim=64, theta=1e7, dtype=fused.dtype)
    mp = "mtp.layers.0"
    mixed_a, h_in, inj_a = hyper_connection(store, f"{mp}.attn_hyper_connection", fused, use_combine=True)
    attn_out = run_qsa_layer(store, f"{mp}.self_attn", mixed_a, cos, sin)
    R_m = h_in + (attn_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)

    mixed_m, h_in_m, inj_m = hyper_connection(store, f"{mp}.mlp_hyper_connection", R_m, use_combine=True)
    mlp_out = run_moe_layer_fused_bf16(store, f"{mp}.mlp", mixed_m)
    R_m = h_in_m + (mlp_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)

    mtp_mixed = hyper_connection(store, "mtp.hyper_connection_mixer", R_m, use_combine=False)
    mtp_logits = F.linear(mtp_mixed.float(), lm_head.float())
    return {
        "mtp_fused": fused,
        "mtp_r0": R_m,
        "mtp_mixed": mtp_mixed,
        "mtp_logits": mtp_logits,
    }


def grouped_dyn_conv(x: torch.Tensor, delta: torch.Tensor, base_k: torch.Tensor, group_size: int = 16, phase: int = 0) -> torch.Tensor:
    """Exact DFlash2 two-tap grouped dynamic causal conv (matches dflash2.cu conv_mode=0)."""
    B, H = x.shape
    num_groups = H // group_size
    # delta: [B, 4 * num_groups] -> [B, 2(phase), 2(tap), num_groups]
    d = delta.reshape(B, 2, 2, num_groups)[:, phase]  # [B, 2, num_groups]
    d = d.repeat_interleave(group_size, dim=-1)  # [B, 2, H]
    # base_k: [2(phase), 2(tap), H]
    k0 = base_k[phase, 0][None, :] + d[:, 0, :]
    k1 = base_k[phase, 1][None, :] + d[:, 1, :]
    x_prev = torch.cat([torch.zeros((1, H), dtype=x.dtype), x[:-1]], dim=0)
    return (k0.float() * x.float() + k1.float() * x_prev.float()).to(x.dtype)


def run_dflash2_probe(
    df_store: ShardStore,
    main_store: ShardStore,
    lm_head: torch.Tensor,
    tokens: List[int],
    target_top1: List[int],
    tap_candidates: Dict[str, Dict[int, torch.Tensor]],
    target_layer_ids: List[int],
    probe_anchors: Optional[List[int]] = None,
    is_causal: bool = True,
):
    """Empirical probe of DFlash2 on real Qwen4 golden hidden states to lock exact tap formula."""
    T = len(tokens)
    mask_id = 248077
    B = 8
    emb_sl = main_store.get_slice("model.language_model.embed_tokens.weight")
    all_emb = torch.stack([emb_sl[tid : tid + 1, :].squeeze(0) for tid in tokens], dim=0)
    mask_emb = emb_sl[mask_id : mask_id + 1, :].squeeze(0)

    fc_w = df_store.get("fc.weight")  # [2048, 10240]
    hnorm_w = df_store.get("hidden_norm.weight")
    norm_w = df_store.get("norm.weight")
    sel_hp = df_store.get("candidate_selector.hidden_projection.weight")
    sel_pred = df_store.get("candidate_selector.predecessor_codebook")
    sel_succ = df_store.get("candidate_selector.successor_codebook")

    df_layers = []
    for l in range(5):
        p = f"layers.{l}"
        df_layers.append({
            "in_ln": df_store.get(f"{p}.input_layernorm.weight"),
            "post_ln": df_store.get(f"{p}.post_attention_layernorm.weight"),
            "ac_base": df_store.get(f"{p}.attention_conv.base_kernel"),
            "ac_proj": df_store.get(f"{p}.attention_conv.kernel_projection.weight"),
            "mc_base": df_store.get(f"{p}.mlp_conv.base_kernel"),
            "mc_proj": df_store.get(f"{p}.mlp_conv.kernel_projection.weight"),
            "wq": df_store.get(f"{p}.self_attn.q_proj.weight"),
            "wk": df_store.get(f"{p}.self_attn.k_proj.weight"),
            "wv": df_store.get(f"{p}.self_attn.v_proj.weight"),
            "wo": df_store.get(f"{p}.self_attn.o_proj.weight"),
            "qn": df_store.get(f"{p}.self_attn.q_norm.weight"),
            "kn": df_store.get(f"{p}.self_attn.k_norm.weight"),
            "wg": df_store.get(f"{p}.mlp.gate_proj.weight"),
            "wu": df_store.get(f"{p}.mlp.up_proj.weight"),
            "wd": df_store.get(f"{p}.mlp.down_proj.weight"),
        })

    cos_all, sin_all = build_rope_cos_sin(T + B, rotary_dim=128, theta=1e7, dtype=torch.bfloat16)
    if probe_anchors is None:
        probe_anchors = [a for a in range(max(16, T - 32), T - B, 4)]
    results = {}

    for cname, layer_map in tap_candidates.items():
        if len(layer_map) != len(target_layer_ids):
            continue
        concat_taps = torch.cat([layer_map[lid] for lid in target_layer_ids], dim=-1)  # [T, 10240]
        ctx_hidden = rmsnorm_plain(F.linear(concat_taps, fc_w), hnorm_w)  # [T, 2048]

        ctx_kv = []
        for l in range(5):
            ly = df_layers[l]
            kc = rmsnorm_plain(F.linear(ctx_hidden, ly["wk"]).reshape(T, 2, 128), ly["kn"])
            kc = apply_partial_rope(kc, cos_all[:T, None, :], sin_all[:T, None, :]).transpose(0, 1)
            vc = F.linear(ctx_hidden, ly["wv"]).reshape(T, 2, 128).transpose(0, 1)
            ctx_kv.append((kc, vc))

        pos1_hits = 0
        all7_hits = 0
        all7_top5 = 0
        total_al = 0.0
        total_al_sel = 0.0
        n_win = 0

        for anc in probe_anchors:
            if anc + B > T:
                continue
            ctx_len = anc + 1
            blk_pos0 = ctx_len
            h = torch.stack([all_emb[blk_pos0]] + [mask_emb] * (B - 1), dim=0)
            c_blk = cos_all[blk_pos0 : blk_pos0 + B, None, :]
            s_blk = sin_all[blk_pos0 : blk_pos0 + B, None, :]

            for l in range(5):
                ly = df_layers[l]
                h_norm = rmsnorm_plain(h, ly["in_ln"])
                ac_delta = F.linear(h_norm, ly["ac_proj"])
                h_conv = grouped_dyn_conv(h_norm, ac_delta, ly["ac_base"], group_size=16, phase=0)
                q = rmsnorm_plain(F.linear(h_conv, ly["wq"]).reshape(B, 16, 128), ly["qn"])
                k = rmsnorm_plain(F.linear(h_conv, ly["wk"]).reshape(B, 2, 128), ly["kn"])
                v = F.linear(h_conv, ly["wv"]).reshape(B, 2, 128).transpose(0, 1)
                q = apply_partial_rope(q, c_blk, s_blk).transpose(0, 1)
                k = apply_partial_rope(k, c_blk, s_blk).transpose(0, 1)

                kc, vc = ctx_kv[l]
                k_full = torch.cat([kc[:, :ctx_len, :], k], dim=1).repeat_interleave(8, dim=0)
                v_full = torch.cat([vc[:, :ctx_len, :], v], dim=1).repeat_interleave(8, dim=0)

                scores = torch.matmul(q.float(), k_full.float().transpose(-1, -2)) / math.sqrt(128.0)
                if is_causal:
                    cmask = torch.ones((B, ctx_len + B), dtype=torch.bool)
                    for bi in range(B):
                        cmask[bi, ctx_len + bi + 1 :] = False
                    scores = scores.masked_fill(~cmask[None, :, :], float("-inf"))
                probs = F.softmax(scores, dim=-1).to(h.dtype)
                ao = torch.matmul(probs, v_full).transpose(0, 1).contiguous().reshape(B, 2048)
                ao = F.linear(ao, ly["wo"])
                h = h + grouped_dyn_conv(ao, ac_delta, ly["ac_base"], group_size=16, phase=1)

                h_norm2 = rmsnorm_plain(h, ly["post_ln"])
                mc_delta = F.linear(h_norm2, ly["mc_proj"])
                h_conv2 = grouped_dyn_conv(h_norm2, mc_delta, ly["mc_base"], group_size=16, phase=0)
                mo = F.linear(F.silu(F.linear(h_conv2, ly["wg"])) * F.linear(h_conv2, ly["wu"]), ly["wd"])
                h = h + grouped_dyn_conv(mo, mc_delta, ly["mc_base"], group_size=16, phase=1)

            h_final = rmsnorm_plain(h, norm_w)
            d_logits = F.linear(h_final[1:].float(), lm_head.float())
            top16_v, top16_i = torch.topk(d_logits, 16, dim=-1)
            d_top1 = top16_i[:, 0].tolist()

            ref_next = [target_top1[blk_pos0 + j] for j in range(B - 1)]
            if d_top1[0] == ref_next[0]:
                pos1_hits += 1
            al = 1
            for j in range(B - 1):
                if d_top1[j] == ref_next[j]:
                    all7_hits += 1
                if ref_next[j] in top16_i[j, :5].tolist():
                    all7_top5 += 1
            for j in range(B - 1):
                if d_top1[j] == ref_next[j]:
                    al += 1
                else:
                    break
            total_al += al

            h_proj = F.linear(h_final[1:], sel_hp).float()
            prev_tok = tokens[blk_pos0]
            sel_toks = []
            for j in range(B - 1):
                cids = top16_i[j]
                gate = sel_pred[prev_tok].float() * h_proj[j]
                corr = (sel_succ[cids].float() * gate[None, :]).sum(dim=-1)
                best_c = int((top16_v[j] + corr).argmax().item())
                prev_tok = int(cids[best_c].item())
                sel_toks.append(prev_tok)
            al_s = 1
            for j in range(B - 1):
                if sel_toks[j] == ref_next[j]:
                    al_s += 1
                else:
                    break
            total_al_sel += al_s
            n_win += 1

        results[cname] = {
            "windows": n_win,
            "slot1_top1_pct": 100.0 * pos1_hits / max(n_win, 1),
            "all7_top1_pct": 100.0 * all7_hits / max(n_win * (B - 1), 1),
            "all7_top5_pct": 100.0 * all7_top5 / max(n_win * (B - 1), 1),
            "mean_al_raw": total_al / max(n_win, 1),
            "mean_al_selector": total_al_sel / max(n_win, 1),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("GENESIS_QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-NVFP4")),
    )
    ap.add_argument(
        "--dflash2-dir",
        type=Path,
        default=Path(os.environ.get("GENESIS_QWEN4_DFLASH2_DIR", "./models/Qwen4-35B-A3B-Dflash2")),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("benchmarks/golden_qwen4"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t_start = time.time()

    # Load Qwen4 tokenizer to encode a realistic T=64 coding/reasoning prompt
    cfg = json.loads((args.model_dir / "tokenizer_config.json").read_text())
    known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(str(args.model_dir / "tiktoken.model"))
    n_base = len(ranks)
    specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(n_base, n_base + 276)}
    enc = tiktoken.Encoding(name="tiktoken.model", pat_str=cfg["pretokenize_regex"], mergeable_ranks=ranks, special_tokens=specials)

    prompt_text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nWrite a Python function to merge two sorted linked lists.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>```python\n"
        "def merge_two_lists(l1, l2):\n"
        "    dummy = ListNode(0)\n"
        "    current = dummy\n"
        "    while l1 and l2:\n"
        "        if l1.val <= l2.val:\n"
        "            current.next = l1\n"
        "            l1 = l1.next\n"
    )
    all_toks = enc.encode(prompt_text, allowed_special="all")
    assert len(all_toks) >= 64, f"prompt too short: {len(all_toks)}"
    tokens_t64 = all_toks[:64]
    tokens_t1 = [tokens_t64[0]]

    # Save token streams
    (args.out_dir / "tokens_t64.u32").write_bytes(struct.pack(f"<{len(tokens_t64)}I", *tokens_t64))
    (args.out_dir / "tokens_t1.u32").write_bytes(struct.pack("<I", tokens_t1[0]))

    store = ShardStore(args.model_dir)

    print(f"[1/4] Running T=1 golden forward pass (token={tokens_t1[0]} {enc.decode(tokens_t1)!r})...")
    t0 = time.time()
    g1, _, lm_head = run_forward(store, tokens_t1, capture_dflash_layers=None)
    t1_dt = time.time() - t0
    top5_t1 = torch.topk(g1["logits"][0], 5)
    print(f"      T=1 done in {t1_dt:.2f}s | top-5 next tokens: {[(int(i), repr(enc.decode([int(i)])), round(float(v), 3)) for v, i in zip(top5_t1.values, top5_t1.indices)]}")

    for k in ["embed_out", "layer0_gdn_attn_out", "layer0_out", "layer1_ple_out", "layer1_out", "layer3_qsa_attn_out", "layer3_out", "pre_mixer_wide", "final_mixed"]:
        save_f32_bin(args.out_dir / f"t1_{k}.f32.bin", g1[k])
    save_f32_bin(args.out_dir / "t1_logits.f32.bin", g1["logits"])
    write_kvdiff01(args.out_dir / "golden_t1.kvd", g1["logits"], tokens_t1, top_k=32)

    print(f"[2/4] Running T=64 golden forward pass (40 layers, capturing DFlash2 tap candidates)...")
    t0 = time.time()
    target_layer_ids = [19, 23, 27, 31, 35]
    g64, tap_candidates, _ = run_forward(store, tokens_t64, capture_dflash_layers=set(target_layer_ids))
    t64_dt = time.time() - t0
    target_top1 = g64["logits"].argmax(dim=-1).tolist()
    top5_last = torch.topk(g64["logits"][-1], 5)
    # Compute perplexity / next-token accuracy on prompt positions 0..62
    nll = F.cross_entropy(g64["logits"][:-1], torch.tensor(tokens_t64[1:], dtype=torch.long)).item()
    ppl = math.exp(nll)
    acc = sum(1 for i in range(63) if target_top1[i] == tokens_t64[i + 1])
    print(f"      T=64 done in {t64_dt:.2f}s | prompt PPL={ppl:.3f}, next-tok top1={acc}/63 ({100*acc/63:.1f}%)")
    print(f"      pos 63 ({enc.decode([tokens_t64[63]])!r}) -> top-5: {[(int(i), repr(enc.decode([int(i)])), round(float(v), 3)) for v, i in zip(top5_last.values, top5_last.indices)]}")

    for k in ["embed_out", "layer0_gdn_attn_out", "layer0_out", "layer1_ple_out", "layer1_out", "layer3_qsa_attn_out", "layer3_qsa_idx_scores_last", "layer3_out", "pre_mixer_wide", "final_mixed"]:
        if k in g64:
            save_f32_bin(args.out_dir / f"t64_{k}.f32.bin", g64[k])
    save_f32_bin(args.out_dir / "t64_logits_last.f32.bin", g64["logits"][-1:])
    write_kvdiff01(args.out_dir / "golden_t64.kvd", g64["logits"], tokens_t64, top_k=32)

    print("[3/4] Running MTP Layer 0 golden forward pass (T=64)...")
    t0 = time.time()
    mtp_next_tokens = tokens_t64[1:] + [target_top1[-1]]
    g_mtp = run_mtp_layer0(store, g64["pre_mixer_wide"], mtp_next_tokens, lm_head)
    mtp_dt = time.time() - t0
    mtp_top1 = g_mtp["mtp_logits"].argmax(dim=-1).tolist()
    # MTP at pos t (given R_39[t] and token[t+1]) predicts token[t+2]!
    mtp_acc = sum(1 for i in range(62) if mtp_top1[i] == tokens_t64[i + 2])
    mtp_top5_last = torch.topk(g_mtp["mtp_logits"][-1], 5)
    print(f"      MTP done in {mtp_dt:.2f}s | t+2 prompt top1={mtp_acc}/62 ({100*mtp_acc/62:.1f}%)")
    print(f"      MTP pos 63 (t+2 after {enc.decode([target_top1[-1]])!r}) -> top-5: {[(int(i), repr(enc.decode([int(i)])), round(float(v), 3)) for v, i in zip(mtp_top5_last.values, mtp_top5_last.indices)]}")

    for k in ["mtp_fused", "mtp_r0", "mtp_mixed"]:
        save_f32_bin(args.out_dir / f"t64_{k}.f32.bin", g_mtp[k])
    save_f32_bin(args.out_dir / "t64_mtp_logits_last.f32.bin", g_mtp["mtp_logits"][-1:])
    write_kvdiff01(args.out_dir / "golden_mtp_t64.kvd", g_mtp["mtp_logits"], mtp_next_tokens, top_k=32)

    # Save verified DFlash2 taps [64, 10240] using locked A_next_attn_hc_mixed formula!
    locked_dflash_taps = torch.cat([tap_candidates["A_next_attn_hc_mixed"][lid] for lid in target_layer_ids], dim=-1)
    save_f32_bin(args.out_dir / "t64_dflash2_taps.f32.bin", locked_dflash_taps)

    print("[4/4] Running empirical DFlash2 tap extraction probe on Qwen4-35B-A3B-Dflash2 (is_causal=True)...")
    t0 = time.time()
    df_store = ShardStore(args.dflash2_dir)
    # Probe over assistant code continuation anchors [34, 38, 42, 46, 50, 54]
    code_anchors = [34, 38, 42, 46, 50, 54]
    probe_results = run_dflash2_probe(
        df_store, store, lm_head, tokens_t64, target_top1, tap_candidates, target_layer_ids,
        probe_anchors=code_anchors, is_causal=True,
    )
    probe_dt = time.time() - t0
    print(f"      DFlash2 probe done in {probe_dt:.2f}s:")
    for cname, m in sorted(probe_results.items(), key=lambda kv: -kv[1]["all7_top1_pct"]):
        print(
            f"        {cname:<30s} | slot1_top1={m['slot1_top1_pct']:5.1f}% | all7_top1={m['all7_top1_pct']:5.1f}% | all7_top5={m['all7_top5_pct']:5.1f}% | AL_raw={m['mean_al_raw']:.2f} | AL_sel={m['mean_al_selector']:.2f}"
        )

    manifest = {
        "model_dir": str(args.model_dir),
        "dflash2_dir": str(args.dflash2_dir),
        "tokens_t1": tokens_t1,
        "tokens_t64": tokens_t64,
        "t1_top1": int(top5_t1.indices[0].item()),
        "t64_prompt_ppl": ppl,
        "t64_prompt_top1_acc": f"{acc}/63",
        "t64_last_top1": target_top1[-1],
        "mtp_t_plus_2_acc": f"{mtp_acc}/62",
        "locked_dflash2_tap_formula": "layers[L+1].attn_hyper_connection(R_L).mixed_input for L in [19, 23, 27, 31, 35] (concat [T, 10240]), is_causal=True",
        "dflash2_tap_probe": probe_results,
        "timings_s": {
            "t1": round(t1_dt, 2),
            "t64": round(t64_dt, 2),
            "mtp": round(mtp_dt, 2),
            "dflash2_probe": round(probe_dt, 2),
            "total": round(time.time() - t_start, 2),
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nSaved all golden tensors + manifest to {args.out_dir} in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
