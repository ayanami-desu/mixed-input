#!/usr/bin/env python3
"""Export a distilled MiniMind2-Small (Llama) checkpoint to FP16 CoreML (.mlmodelc) + tokenizer.json.

Produces an ANE-optimized static-shape scorer (default B=8, L=32) with FP16-safe RMSNorm and
max-shifted log-softmax so `MixedCore`'s `CoreMLNeuralLM` can synchronously score Top-8 candidates
in ~3 ms on Apple Silicon (`CPU_AND_NE`, zero GPU wake-up).

Usage:
  uv run --python 3.12 --with "torch==2.7.0" --with transformers --with coremltools --with sentencepiece \
    python ml/src/mixed_ml/export_coreml_reranker.py \
      --checkpoint /path/to/minimind2_small_distilled \
      --out-dir "$HOME/Library/Application Support/MixedInput/models"
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_OUT_DIR = Path.home() / "Library" / "Application Support" / "MixedInput" / "models"


class StableMiniMindCoreMLScorer(nn.Module):
    """Static-shape FP16-safe Causal LM log-probability scorer for CoreML ANE."""

    def __init__(self, hf_model: nn.Module, batch_size: int = 8, seq_len: int = 32) -> None:
        super().__init__()
        cfg = hf_model.config
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.embed = hf_model.model.embed_tokens
        self.layers = hf_model.model.layers
        self.norm = hf_model.model.norm
        self.lm_head = hf_model.lm_head
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.n_heads // self.n_kv
        self.eps = cfg.rms_norm_eps

        pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0)
        dummy = torch.zeros(1, seq_len, cfg.hidden_size)
        cos, sin = hf_model.model.rotary_emb(dummy, pos)
        self.register_buffer("cos", cos.unsqueeze(1))
        self.register_buffer("sin", sin.unsqueeze(1))
        causal = torch.triu(torch.full((1, 1, seq_len, seq_len), -1e4), diagonal=1)
        self.register_buffer("causal", causal)

    def _rms(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # Pre-scale by 1/16 before squaring so FP16 x^2 never overflows.
        s = x * 0.0625
        inv_rms = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + self.eps * 0.00390625)
        return (s * inv_rms) * weight

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        half = self.hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat((-x2, x1), dim=-1)
        return x * self.cos + rot * self.sin

    def forward(self, input_ids: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
        B = self.batch_size
        L = self.seq_len
        h = self.embed(input_ids)
        for layer in self.layers:
            residual = h
            hn = self._rms(h, layer.input_layernorm.weight)
            q = layer.self_attn.q_proj(hn).view(B, L, self.n_heads, self.hd).transpose(1, 2)
            k = layer.self_attn.k_proj(hn).view(B, L, self.n_kv, self.hd).transpose(1, 2)
            v = layer.self_attn.v_proj(hn).view(B, L, self.n_kv, self.hd).transpose(1, 2)
            q = self._apply_rope(q)
            k = self._apply_rope(k)
            if self.n_rep > 1:
                k = k.unsqueeze(2).expand(B, self.n_kv, self.n_rep, L, self.hd).reshape(B, self.n_heads, L, self.hd)
                v = v.unsqueeze(2).expand(B, self.n_kv, self.n_rep, L, self.hd).reshape(B, self.n_heads, L, self.hd)
            att = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5) + self.causal
            att = F.softmax(att, dim=-1)
            o = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, self.n_heads * self.hd)
            h = residual + layer.self_attn.o_proj(o)

            residual = h
            hn2 = self._rms(h, layer.post_attention_layernorm.weight)
            mlp = layer.mlp
            h = residual + mlp.down_proj(F.silu(mlp.gate_proj(hn2)) * mlp.up_proj(hn2))

        h = self._rms(h[:, :-1, :], self.norm.weight)
        logits = self.lm_head(h)
        # Max-shifted log_softmax prevents exp() overflow in FP16.
        m = logits.max(dim=-1, keepdim=True).values
        lse = m.squeeze(-1) + torch.log(torch.exp(logits - m).sum(dim=-1))
        tgt = input_ids[:, 1:].long().unsqueeze(-1)
        tgt_logit = torch.gather(logits, dim=-1, index=tgt).squeeze(-1)
        return ((tgt_logit - lse) * cand_mask).sum(dim=-1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MiniMind2-Small checkpoint to CoreML .mlmodelc.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Local checkpoint dir or HF model ID")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Destination models directory")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--int8", action="store_true", help="Apply linear symmetric INT8 weight compression (~26 MB)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    hf = AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=torch.float32).eval()

    # Copy tokenizer.json alongside the CoreML model
    tok_tmp = args.out_dir / "_tok_tmp"
    tok_tmp.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(tok_tmp)
    tok_dest = args.out_dir / "neural_lm_tokenizer.json"
    shutil.copy2(tok_tmp / "tokenizer.json", tok_dest)
    shutil.rmtree(tok_tmp)
    print(f"Exported tokenizer -> {tok_dest} ({tok_dest.stat().st_size / 1024:.1f} KB)")

    wrapper = StableMiniMindCoreMLScorer(hf, batch_size=args.batch_size, seq_len=args.seq_len).eval()
    sample_texts = [
        "\n用 Rust 写高并发服务",
        "\n用 Rust 写稿并发服务",
        "\n写得相当干净",
        "\n写的相当干净",
        "\nmemory cache 没释放",
        "\nmemory cache 美食坊",
        "\n把告警推到 Slack 频道",
        "\n把告警推倒 Slack 频道",
    ][: args.batch_size]
    bos = tok.bos_token_id if tok.bos_token_id is not None else 1
    pad = tok.eos_token_id if tok.eos_token_id is not None else 2
    ids_list, mask_list = [], []
    for t in sample_texts:
        seq = ([bos] + tok.encode(t, add_special_tokens=False))[: args.seq_len]
        valid = len(seq) - 1
        ids_list.append(seq + [pad] * (args.seq_len - len(seq)))
        mask_list.append([1.0] * valid + [0.0] * (args.seq_len - 1 - valid))
    while len(ids_list) < args.batch_size:
        ids_list.append([bos] + [pad] * (args.seq_len - 1))
        mask_list.append([0.0] * (args.seq_len - 1))

    ex_ids = torch.tensor(ids_list, dtype=torch.int32)
    ex_mask = torch.tensor(mask_list, dtype=torch.float32)

    with torch.no_grad():
        ref_scores = wrapper(ex_ids, ex_mask).numpy()
        traced = torch.jit.trace(wrapper, (ex_ids, ex_mask))

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(args.batch_size, args.seq_len), dtype=np.int32),
            ct.TensorType(name="cand_mask", shape=(args.batch_size, args.seq_len - 1), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="scores")],
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS14,
    )

    if args.int8:
        op_cfg = ct.optimize.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        cfg = ct.optimize.coreml.OptimizationConfig(global_config=op_cfg)
        mlmodel = ct.optimize.coreml.linear_quantize_weights(mlmodel, config=cfg)

    pkg_path = args.out_dir / "neural_lm.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))

    # Compile to .mlmodelc for instant zero-compile startup in IMKit
    compiled_path = args.out_dir / "neural_lm.mlmodelc"
    if compiled_path.exists():
        shutil.rmtree(compiled_path)
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(args.out_dir)],
        check=True,
    )
    shutil.rmtree(pkg_path)

    # Verify accuracy & latency on real Chinese/Mixed pairs
    cm_scores = mlmodel.predict({"input_ids": ex_ids.numpy(), "cand_mask": ex_mask.numpy()})["scores"]
    print("PyTorch FP32 scores:", np.round(ref_scores, 3))
    print("CoreML  FP16 scores:", np.round(cm_scores, 3))
    print(f"Max abs diff on real sentences: {np.abs(cm_scores - ref_scores).max():.4f}")

    for _ in range(15):
        mlmodel.predict({"input_ids": ex_ids.numpy(), "cand_mask": ex_mask.numpy()})
    times = []
    for _ in range(60):
        t0 = time.perf_counter()
        mlmodel.predict({"input_ids": ex_ids.numpy(), "cand_mask": ex_mask.numpy()})
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    size_mb = sum(f.stat().st_size for f in compiled_path.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Compiled {compiled_path} ({size_mb:.1f} MB) | ANE P50={times[30]:.2f}ms | P95={times[57]:.2f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
