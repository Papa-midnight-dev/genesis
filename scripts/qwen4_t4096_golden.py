#!/usr/bin/env python3
"""Exact CPU PyTorch BF16 Reference for Real Layer 3 QSA at T=4096 (>2048 Sparse Indexer Boundary).

Generates exact PyTorch ground truth on real `model.language_model.layers.3.self_attn` weights
for T=4096 tokens (straddling and well past the 2048 QSA top-512 sparse boundary):
  - `t4096_l3_x.bf16.bin`: [4096, 2048] BF16 realistic input hidden states
  - `t4096_l3_qsa_out.f32.bin`: [4096, 2048] FP32 exact PyTorch sparse QSA output
  - `t4096_l3_idx_sel_tail.i32.bin`: [64, 512] INT32 sorted top-512 block IDs for pos 4032..4095
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_golden as g


@torch.no_grad()
def main():
    import os
    model_dir = Path(os.environ.get("GENESIS_QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-NVFP4"))
    out_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "golden_qwen4"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(16, torch.get_num_threads()))

    t0 = time.time()
    store = g.ShardStore(model_dir)
    T = 4096
    prefix = "model.language_model.layers.3.self_attn"

    # Realistic non-degenerate hidden states [4096, 2048] BF16 (matching real Layer 3 scale ~0.5)
    gen = torch.Generator().manual_seed(20261204)
    x = (torch.randn((T, 2048), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    w_q = store.get(f"{prefix}.q_proj.weight")
    w_k = store.get(f"{prefix}.k_proj.weight")
    w_v = store.get(f"{prefix}.v_proj.weight")
    w_o = store.get(f"{prefix}.o_proj.weight")
    w_qn = store.get(f"{prefix}.q_norm.weight")
    w_kn = store.get(f"{prefix}.k_norm.weight")
    w_iqk = store.get(f"{prefix}.indexer.index_qk_proj.weight")
    w_iqn = store.get(f"{prefix}.indexer.q_layernorm.weight")
    w_ikn = store.get(f"{prefix}.indexer.k_layernorm.weight")

    cos, sin = g.build_rope_cos_sin(T, rotary_dim=64, theta=1e7, dtype=torch.bfloat16)

    # 1. Exact QSA Indexer (T=4096 -> 1024 compressed 4-token blocks, top-512 active for pos >= 2051!)
    iqk = F.linear(x, w_iqk)  # [4096, 640]
    iq, ik_raw = torch.split(iqk, [512, 128], dim=-1)
    iq = g.rmsnorm_gemma(iq.reshape(T, 4, 128), w_iqn)
    iq = g.apply_partial_rope(iq, cos[:, None, :], sin[:, None, :])  # [4096, 4, 128]

    nb_total = T // 4  # 1024
    grouped = ik_raw[: nb_total * 4].reshape(nb_total, 4, 128)
    k_bar = g.rmsnorm_gemma(grouped.float().mean(dim=1).to(x.dtype), w_ikn)
    starts = torch.arange(nb_total) * 4
    k_bar = g.apply_partial_rope(k_bar, cos[starts], sin[starts])  # [1024, 128]

    # Score all [4096, 4, 1024] -> ReLU -> sum over 4 heads / sqrt(128)
    raw_sc = torch.einsum("thd,bd->thb", iq.float(), k_bar.float())
    scores = torch.relu(raw_sc).sum(dim=1) / math.sqrt(128.0)  # [4096, 1024]

    t_idx = torch.arange(T)
    nb_per_t = (t_idx + 1) // 4
    b_idx = torch.arange(nb_total)
    valid_b = b_idx[None, :] < nb_per_t[:, None]

    sel_mask = torch.zeros((T, T), dtype=torch.bool)
    dense_rows = nb_per_t <= 512
    sel_mask[dense_rows] = torch.tril(torch.ones((T, T), dtype=torch.bool))[dense_rows]

    sparse_t = torch.where(~dense_rows)[0]
    sp_scores = scores[sparse_t].masked_fill(~valid_b[sparse_t], float("-inf"))
    top_b = torch.topk(sp_scores, 512, dim=-1).indices  # [Ns, 512]
    tok_cols = (top_b[:, :, None] * 4 + torch.arange(4)[None, None, :]).reshape(-1, 2048)
    sp_mask = torch.zeros((sparse_t.numel(), T), dtype=torch.bool)
    sp_mask.scatter_(1, tok_cols, True)
    cols_all = torch.arange(T)[None, :]
    sp_mask |= (cols_all >= (nb_per_t[sparse_t] * 4)[:, None]) & (cols_all <= sparse_t[:, None])
    sel_mask[sparse_t] = sp_mask

    # Sorted top-512 blocks for tail 64 sparse positions (4032..4095)
    tail_sel = torch.sort(top_b[-64:], dim=-1).values.to(torch.int32).contiguous()

    # 2. Exact QSA Attention (tiled for speed & low RAM)
    qg = F.linear(x, w_q).reshape(T, 16, 512)
    q, gate = torch.chunk(qg, 2, dim=-1)
    gate = gate.reshape(T, 4096)
    q = g.rmsnorm_gemma(q, w_qn).transpose(0, 1)  # [16, 4096, 256]
    k = g.rmsnorm_gemma(F.linear(x, w_k).reshape(T, 2, 256), w_kn).transpose(0, 1)
    v = F.linear(x, w_v).reshape(T, 2, 256).transpose(0, 1)

    q = g.apply_partial_rope(q, cos[None, :, :], sin[None, :, :])
    k = g.apply_partial_rope(k, cos[None, :, :], sin[None, :, :])
    k_rep = k.repeat_interleave(8, dim=0)
    v_rep = v.repeat_interleave(8, dim=0)

    attn_out = torch.empty((16, T, 256), dtype=x.dtype)
    for t_s in range(0, T, 256):
        t_e = min(T, t_s + 256)
        logits = torch.matmul(q[:, t_s:t_e].float(), k_rep.float().transpose(-1, -2)) / 16.0
        logits = logits.masked_fill(~sel_mask[None, t_s:t_e, :], float("-inf"))
        probs = F.softmax(logits, dim=-1).to(x.dtype)
        attn_out[:, t_s:t_e] = torch.matmul(probs, v_rep)

    attn_out = attn_out.transpose(0, 1).contiguous().reshape(T, 4096)
    attn_out = attn_out * torch.sigmoid(gate.float()).to(x.dtype)
    out = F.linear(attn_out, w_o).float().contiguous()

    (out_dir / "t4096_l3_x.bf16.bin").write_bytes(x.view(torch.uint16).contiguous().numpy().tobytes())
    (out_dir / "t4096_l3_qsa_out.f32.bin").write_bytes(out.numpy().tobytes())
    (out_dir / "t4096_l3_idx_sel_tail.i32.bin").write_bytes(tail_sel.numpy().tobytes())
    print(f"Generated T=4096 Layer 3 QSA PyTorch Golden ({sparse_t.numel()} sparse positions >2048) in {time.time() - t0:.2f} s!")


if __name__ == "__main__":
    main()
