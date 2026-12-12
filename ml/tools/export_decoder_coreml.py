#!/usr/bin/env python3
"""Export G15Pass1Model (.pt) to ANE CoreML INT8 `decoder.mlmodelc`."""
from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_grad_enabled(False)

ENC_LEN = 105
MAX_CTX = 40
MAX_KEYS = 64
KEY_START = MAX_CTX + 1


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    s = x * 0.0625
    inv_rms = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps * 0.00390625)
    return (s * inv_rms) * weight


def precompute_rope(max_pos: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, half: int) -> torch.Tensor:
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class CoreMLEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv = n_kv_heads
        self.hd = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(self.hd)

        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.q_proj = nn.Linear(d_model, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = nn.Parameter(torch.ones(d_model))
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pad_bias: torch.Tensor) -> torch.Tensor:
        B, L, _ = h.shape
        hn = rmsnorm(h, self.norm1)
        q = self.q_proj(hn).view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(hn).view(B, L, self.n_kv, self.hd).transpose(1, 2)
        v = self.v_proj(hn).view(B, L, self.n_kv, self.hd).transpose(1, 2)

        q = apply_rope(q, cos, sin, self.hd // 2)
        k = apply_rope(k, cos, sin, self.hd // 2)

        if self.n_rep > 1:
            k = k.unsqueeze(2).repeat(1, 1, self.n_rep, 1, 1).view(B, self.n_heads, L, self.hd)
            v = v.unsqueeze(2).repeat(1, 1, self.n_rep, 1, 1).view(B, self.n_heads, L, self.hd)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale + pad_bias
        probs = torch.softmax(attn, dim=-1)
        o = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, L, self.d_model)
        h = h + self.o_proj(o)

        hn2 = rmsnorm(h, self.norm2)
        h = h + self.down_proj(F.silu(self.gate_proj(hn2)) * self.up_proj(hn2))
        return h


class CoreMLPass1Wrapper(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        V = cfg["vocab_size"]
        d = cfg["d_model"]
        self.tok_emb = nn.Embedding(V, d, padding_idx=0)
        self.seg_emb = nn.Embedding(3, d)
        self.shift_emb = nn.Embedding(2, d)

        self.dw_conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.pw_conv = nn.Conv1d(d, d, kernel_size=1)
        self.stem_norm = nn.Parameter(torch.ones(d))

        self.layers = nn.ModuleList([
            CoreMLEncoderBlock(d, cfg["n_heads"], cfg["n_kv_heads"], cfg["ffn_dim"])
            for _ in range(cfg["n_layers"])
        ])
        self.final_norm = nn.Parameter(torch.ones(d))

        self.mode_head = nn.Linear(d, 6)
        self.space_head = nn.Linear(d, 2)
        self.cn_head = nn.Linear(d, V, bias=False)
        self.cn_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(ENC_LEN, d // cfg["n_heads"])
        self.register_buffer("cos", cos.unsqueeze(0).unsqueeze(0))
        self.register_buffer("sin", sin.unsqueeze(0).unsqueeze(0))
        seg_const = torch.tensor([[0] * MAX_CTX + [1] + [2] * MAX_KEYS], dtype=torch.long)
        self.register_buffer("seg_const", seg_const)

    def forward(self, enc_ids: torch.Tensor, shift_ids: torch.Tensor, pad_bias: torch.Tensor):
        h = self.tok_emb(enc_ids) + self.seg_emb(self.seg_const) + self.shift_emb(shift_ids)
        c = self.pw_conv(F.silu(self.dw_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = h + rmsnorm(c, self.stem_norm)

        for layer in self.layers:
            h = layer(h, self.cos, self.sin, pad_bias)

        h_keys = rmsnorm(h, self.final_norm)[:, KEY_START:, :]

        # Explicit FP16-safe log_softmax for mode & space
        m_logits = self.mode_head(h_keys)
        m_shift = m_logits - m_logits.max(dim=-1, keepdim=True).values
        mode_logp = m_shift - torch.log(torch.exp(m_shift).sum(dim=-1, keepdim=True))

        s_logits = self.space_head(h_keys)
        s_shift = s_logits - s_logits.max(dim=-1, keepdim=True).values
        space_logp = s_shift - torch.log(torch.exp(s_shift).sum(dim=-1, keepdim=True))

        # Zero-centered cn_delta = cn_logits - max(cn_logits)
        cn_logits = F.linear(h_keys, self.tok_emb.weight)
        cn_delta = cn_logits - cn_logits.max(dim=-1, keepdim=True).values

        return mode_logp, space_logp, cn_delta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    model = CoreMLPass1Wrapper(cfg).eval()
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    print(f"[Load] missing={missing}, unexpected={unexpected}")

    ex_enc = torch.zeros((1, ENC_LEN), dtype=torch.int32)
    ex_sh = torch.zeros((1, ENC_LEN), dtype=torch.int32)
    ex_pb = torch.zeros((1, 1, 1, ENC_LEN), dtype=torch.float32)

    traced = torch.jit.trace(model, (ex_enc, ex_sh, ex_pb))
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.TensorType(name="enc_ids", shape=(1, ENC_LEN), dtype=np.int32),
            ct.TensorType(name="shift_ids", shape=(1, ENC_LEN), dtype=np.int32),
            ct.TensorType(name="pad_bias", shape=(1, 1, 1, ENC_LEN), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="mode_logp", dtype=np.float32),
            ct.TensorType(name="space_logp", dtype=np.float32),
            ct.TensorType(name="cn_delta", dtype=np.float16),
        ],
    )

    op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
    quant_cfg = cto.OptimizationConfig(global_config=op_cfg)
    mlmodel_q = cto.linear_quantize_weights(mlmodel, config=quant_cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = args.out_dir / "decoder.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel_q.save(str(pkg_path))

    compiled = args.out_dir / "decoder.mlmodelc"
    if compiled.exists():
        shutil.rmtree(compiled)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(args.out_dir)], check=True)
    shutil.rmtree(pkg_path)
    print(f"[Export] Compiled -> {compiled}")


if __name__ == "__main__":
    main()
