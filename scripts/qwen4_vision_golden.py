#!/usr/bin/env python3
"""Generate PyTorch BF16 golden merged visual embeddings for Qwen4-35B-A3B-NVFP4 (27L ViT).
Uses exact equations from ref/transformers-pr51678/modeling_qwen4_moe.py on real shard-6 weights.
"""
import math
import os
import struct
import torch
import torch.nn.functional as F
import safetensors.torch as st

MODEL_DIR = os.environ.get("GENESIS_QWEN4_MODEL_DIR", "./models/Qwen4-35B-A3B-NVFP4")
SHARD = os.path.join(MODEL_DIR, "model-00006-of-00011.safetensors")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "benchmarks", "golden_qwen4")

H, W = 256, 256
PATCH = 16
TPATCH = 2
MERGE = 2
GH, GW = H // PATCH, W // PATCH  # 16, 16
DIM = 1152
HEADS = 16
HEAD_DIM = DIM // HEADS  # 72
DEPTH = 27
NUM_GRID_SIDE = 48  # sqrt(2304)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Deterministic synthetic RGB image (colorful geometric pattern: red/green/blue quadrants + bright white square)
    rgb = torch.zeros((H, W, 3), dtype=torch.uint8)
    for y in range(H):
        for x in range(W):
            if 96 <= y < 160 and 96 <= x < 160:
                rgb[y, x] = torch.tensor([245, 245, 245], dtype=torch.uint8)
            elif y < H // 2 and x < W // 2:
                rgb[y, x] = torch.tensor([220, 40, 40], dtype=torch.uint8)
            elif y < H // 2 and x >= W // 2:
                rgb[y, x] = torch.tensor([40, 200, 50], dtype=torch.uint8)
            elif y >= H // 2 and x < W // 2:
                rgb[y, x] = torch.tensor([40, 70, 230], dtype=torch.uint8)
            else:
                rgb[y, x] = torch.tensor([230, 200, 30], dtype=torch.uint8)

    with open(os.path.join(OUT_DIR, "vision_256x256_rgb.u8.bin"), "wb") as f:
        f.write(rgb.numpy().tobytes())

    # Preprocess: (u8 / 255.0 - 0.5) / 0.5 -> [C, H, W], duplicate temporal_patch_size=2
    img = (rgb.float() / 255.0 - 0.5) / 0.5  # [H, W, 3]
    img_chw = img.permute(2, 0, 1).contiguous()  # [3, H, W]
    frames = img_chw.unsqueeze(0).repeat(TPATCH, 1, 1, 1)  # [2, 3, H, W]
    # Exact Qwen2VLImageProcessor patch ordering:
    # (grid_t=1, tp=2, C=3, gh//2, mh=2, p=16, gw//2, mw=2, p=16)
    patches = frames.reshape(1, TPATCH, 3, GH // MERGE, MERGE, PATCH, GW // MERGE, MERGE, PATCH)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
    patches = patches.reshape(GH * GW, 3 * TPATCH * PATCH * PATCH).to(device=device, dtype=torch.bfloat16)

    # Spatial coordinates (h, w) for each patch in 2x2 merge-block order
    coords = []
    for bh in range(GH // MERGE):
        for bw in range(GW // MERGE):
            for mh in range(MERGE):
                for mw in range(MERGE):
                    coords.append((bh * MERGE + mh, bw * MERGE + mw))
    pos_ids = torch.tensor(coords, dtype=torch.long, device=device)  # [N, 2]

    # Bilinear pos_embed interpolation (align_corners=True, num_grid_per_side=48)
    h_idx = pos_ids[:, 0].float() * (NUM_GRID_SIDE - 1) / max(GH - 1, 1)
    w_idx = pos_ids[:, 1].float() * (NUM_GRID_SIDE - 1) / max(GW - 1, 1)
    h0 = h_idx.floor().long().clamp(0, NUM_GRID_SIDE - 1)
    w0 = w_idx.floor().long().clamp(0, NUM_GRID_SIDE - 1)
    h1 = (h0 + 1).clamp(0, NUM_GRID_SIDE - 1)
    w1 = (w0 + 1).clamp(0, NUM_GRID_SIDE - 1)
    dh = h_idx - h0.float()
    dw = w_idx - w0.float()
    i00 = h0 * NUM_GRID_SIDE + w0
    i01 = h0 * NUM_GRID_SIDE + w1
    i10 = h1 * NUM_GRID_SIDE + w0
    i11 = h1 * NUM_GRID_SIDE + w1
    w00 = (1.0 - dh) * (1.0 - dw)
    w01 = (1.0 - dh) * dw
    w10 = dh * (1.0 - dw)
    w11 = dh * dw

    # 2D Axial RoPE (head_dim=72, spatial_dim=36, theta=10000.0)
    spatial_dim = HEAD_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=device) / spatial_dim))
    freq_h = pos_ids[:, 0:1].float() * inv_freq[None, :]  # [N, 18]
    freq_w = pos_ids[:, 1:2].float() * inv_freq[None, :]  # [N, 18]
    freq_hw = torch.cat([freq_h, freq_w], dim=-1)  # [N, 36]
    freqs = torch.cat([freq_hw, freq_hw], dim=-1)  # [N, 72]
    cos = freqs.cos().unsqueeze(1)  # [N, 1, 72]
    sin = freqs.sin().unsqueeze(1)  # [N, 1, 72]

    with st.safe_open(SHARD, framework="pt", device=str(device)) as f:
        def load(name):
            return f.get_tensor(f"model.visual.{name}")

        w_pe = load("patch_embed.proj.weight").reshape(DIM, -1)
        b_pe = load("patch_embed.proj.bias")
        x = F.linear(patches, w_pe, b_pe)

        pos_table = load("pos_embed.weight").float()  # [2304, 1152]
        pe = (
            pos_table[i00] * w00[:, None]
            + pos_table[i01] * w01[:, None]
            + pos_table[i10] * w10[:, None]
            + pos_table[i11] * w11[:, None]
        ).to(torch.bfloat16)
        x = x + pe

        for l in range(DEPTH):
            p = f"blocks.{l}"
            h = F.layer_norm(x, (DIM,), load(f"{p}.norm1.weight"), load(f"{p}.norm1.bias"), eps=1e-6)
            qkv = F.linear(h, load(f"{p}.attn.qkv.weight"), load(f"{p}.attn.qkv.bias"))
            q, k, v = qkv.reshape(GH * GW, 3, HEADS, HEAD_DIM).unbind(1)
            q = ((q.float() * cos) + (rotate_half(q.float()) * sin)).to(torch.bfloat16)
            k = ((k.float() * cos) + (rotate_half(k.float()) * sin)).to(torch.bfloat16)
            # Bidirectional SDPA [1, HEADS, N, HEAD_DIM]
            qt = q.transpose(0, 1).unsqueeze(0)
            kt = k.transpose(0, 1).unsqueeze(0)
            vt = v.transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(qt, kt, vt, scale=HEAD_DIM ** -0.5)
            attn = attn.squeeze(0).transpose(0, 1).reshape(GH * GW, DIM)
            x = x + F.linear(attn, load(f"{p}.attn.proj.weight"), load(f"{p}.attn.proj.bias"))

            h2 = F.layer_norm(x, (DIM,), load(f"{p}.norm2.weight"), load(f"{p}.norm2.bias"), eps=1e-6)
            m = F.linear(h2, load(f"{p}.mlp.linear_fc1.weight"), load(f"{p}.mlp.linear_fc1.bias"))
            m = F.gelu(m, approximate="tanh")
            m = F.linear(m, load(f"{p}.mlp.linear_fc2.weight"), load(f"{p}.mlp.linear_fc2.bias"))
            x = x + m

        # Patch merger (use_postshuffle_norm=False!)
        x = F.layer_norm(x, (DIM,), load("merger.norm.weight"), load("merger.norm.bias"), eps=1e-6)
        x = x.reshape((GH * GW) // (MERGE * MERGE), DIM * MERGE * MERGE)
        x = F.linear(x, load("merger.linear_fc1.weight"), load("merger.linear_fc1.bias"))
        x = F.gelu(x, approximate="none")
        merged = F.linear(x, load("merger.linear_fc2.weight"), load("merger.linear_fc2.bias"))

    out_f32 = merged.float().cpu().contiguous()
    out_path = os.path.join(OUT_DIR, "vision_256x256_merged.f32.bin")
    with open(out_path, "wb") as f:
        f.write(out_f32.numpy().tobytes())
    print(f"Saved Qwen4 Vision golden: shape={list(out_f32.shape)} min={out_f32.min():.4f} max={out_f32.max():.4f} norm={out_f32.norm():.4f} -> {out_path}")


if __name__ == "__main__":
    main()
