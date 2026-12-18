#!/usr/bin/env python3
"""
Export a (vocab-pruned) Hunyuan-0.5B (16L or 24L) Causal LM checkpoint to a pure Apple Neural Engine
(CPU_AND_NE) CoreML Packed-Trie Rescorer (`rescorer.mlmodelc`) + zero-copy mmap embedding table
(`rescorer_embed.bin`), using LUT6 palettization or INT8.

Architecture details matched 1:1 with HuggingFace HunYuanDenseV1ForCausalLM:
  - Tied input embedding & lm_head (`embed_tokens.weight`, no sqrt(dim) scaling) exported outside CoreML
    as per-row symmetric INT8 + FP16 scales (`rescorer_embed.bin`, format MXEMB01) so CoreML never splits
    the graph into CPU BNNS partitions or duplicates 236 MB FP16 embedding copies in E5 bundle cache.
  - 2 RMSNorms per layer (`input_layernorm`, `post_attention_layernorm`) + QK-Norm
    (`query_layernorm`, `key_layernorm`) applied AFTER RoPE (exact HunYuanDenseV1Attention order!)
  - NTK-aware RoPE (`base = rope_theta * (alpha ** (head_dim / (head_dim - 2)))`)
  - SwiGLU MLP (`down_proj(silu(gate_proj(h)) * up_proj(h))`)
  - Compact FP16 `LogZMLP` predicting `logsumexp(W_emb @ h)` so runtime avoids giant V-axis matmul
  - Pure 2-entry Prefix KV-Cache Multi-Function export (`kv_prefill_<CAP>` + `kv_score_<T>_<CAP>_<K>`)
  - LUT6 (`palettize_weights`, nbits=6, native M1 Pro ANE!) or INT8 (`linear_quantize_weights`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

torch.set_grad_enabled(False)


class RMSNorm(nn.Module):
    """Exact RMSNorm for Hunyuan-0.5B with optional FP16-safe max|x| normalization (guards against both overflow and underflow)."""

    def __init__(self, dim: int, eps: float = 1e-5, use_maxabs: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.use_maxabs = use_maxabs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_maxabs:
            m = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            inv_m = 1.0 / m
            y = x * inv_m
            eps_s = (self.eps * inv_m) * inv_m
            var = y.pow(2).mean(dim=-1, keepdim=True)
            return (y * torch.rsqrt(var + eps_s)) * self.weight
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)) * self.weight


def build_hunyuan_rope_tables(
    max_pos: int, head_dim: int, rope_theta: float = 10000.0, alpha: float = 1000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Exact HunYuanDenseV1RotaryEmbedding NTK scaling when alpha > 1
    if alpha and alpha > 1.0:
        base = rope_theta * (alpha ** (head_dim / float(head_dim - 2)))
    else:
        base = rope_theta
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, half: int) -> torch.Tensor:
    x1 = x[..., :half]
    x2 = x[..., half:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class HunyuanCoreMLBlock(nn.Module):
    def __init__(
        self,
        seq_len: int,
        dim: int,
        ffn_dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        eps: float,
        use_maxabs_rms: bool = False,
    ):
        super().__init__()
        self.l = seq_len
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.half = head_dim // 2
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(float(head_dim))

        self.input_layernorm = RMSNorm(dim, eps=eps, use_maxabs=use_maxabs_rms)
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.query_layernorm = RMSNorm(head_dim, eps=eps, use_maxabs=use_maxabs_rms)
        self.key_layernorm = RMSNorm(head_dim, eps=eps, use_maxabs=use_maxabs_rms)
        self.post_attention_layernorm = RMSNorm(dim, eps=eps, use_maxabs=use_maxabs_rms)

        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward_with_kv_out(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = x
        h = self.input_layernorm(x)
        q = self.q_proj(h).reshape(1, self.l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # CRITICAL: Exact HunYuanDenseV1Attention order — RoPE FIRST, then QK-Norm!
        q = self.query_layernorm(apply_rope(q, cos, sin, self.half))
        k = self.key_layernorm(apply_rope(k, cos, sin, self.half))

        # Standard 4D [1, H, L, HD] attention is faster on M1 Pro CoreML ANE than 3D GQA folding.
        k_rep = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_rep = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        attn_scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale + mask
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v_rep).transpose(1, 2).reshape(1, self.l, self.n_heads * self.head_dim)
        x = residual + self.o_proj(attn_out)

        residual = x
        h2 = self.post_attention_layernorm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        x = residual + ffn_out
        return x, k.squeeze(0), v.squeeze(0)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x, _, _ = self.forward_with_kv_out(x, cos, sin, mask)
        return x

    def forward_with_kv_cache(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        k_hist: torch.Tensor,
        v_hist: torch.Tensor,
        cap: int,
    ) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        q = self.q_proj(h).reshape(1, self.l, self.n_heads, self.head_dim).transpose(1, 2)
        k_cur = self.k_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_cur = self.v_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # CRITICAL: Exact HunYuanDenseV1Attention order — RoPE FIRST, then QK-Norm!
        q = self.query_layernorm(apply_rope(q, cos, sin, self.half))
        k_cur = self.key_layernorm(apply_rope(k_cur, cos, sin, self.half))

        # Split 4D attention against read-only (k_hist, v_hist) + current trie nodes.
        kh_4d = k_hist.unsqueeze(0)
        vh_4d = v_hist.unsqueeze(0)
        if self.n_rep > 1:
            kh_rep = kh_4d.repeat_interleave(self.n_rep, dim=1)
            vh_rep = vh_4d.repeat_interleave(self.n_rep, dim=1)
            kc_rep = k_cur.repeat_interleave(self.n_rep, dim=1)
            vc_rep = v_cur.repeat_interleave(self.n_rep, dim=1)
        else:
            kh_rep, vh_rep, kc_rep, vc_rep = kh_4d, vh_4d, k_cur, v_cur

        sc_h = torch.matmul(q, kh_rep.transpose(-2, -1)) * self.scale
        sc_b = torch.matmul(q, kc_rep.transpose(-2, -1)) * self.scale
        attn_probs = torch.softmax(torch.cat([sc_h, sc_b], dim=-1) + mask, dim=-1)
        attn_out = (
            torch.matmul(attn_probs[:, :, :, :cap], vh_rep)
            + torch.matmul(attn_probs[:, :, :, cap:], vc_rep)
        ).transpose(1, 2).reshape(1, self.l, self.n_heads * self.head_dim)
        x = residual + self.o_proj(attn_out)

        residual = x
        h2 = self.post_attention_layernorm(x)
        ffn_out = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        x = residual + ffn_out
        return x


class LogZMLP(nn.Module):
    """Compact <1.5MB FP16 MLP predicting exact logZ(h) = logsumexp(W_emb @ h) directly from final RMSNorm hidden state."""

    def __init__(self, dim: int, hidden1: int = 1024, hidden2: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, 1)
        self.skip = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return (self.fc3(h) + self.skip(x)).squeeze(-1)


class HunyuanPackedTrieCoreML(nn.Module):
    """Pure-ANE Hunyuan-0.5B Packed-Trie rescorer for CoreML (`B=1, L=seq_len, K=cand_tokens`).

    Token embeddings are looked up externally via `rescorer_embed.bin` (zero-copy mmap INT8+FP16),
    keeping the entire CoreML graph 100% on ANE with zero BNNS embedding duplication.
    """

    def __init__(
        self,
        cfg: Dict,
        logz_head_sd: Dict[str, torch.Tensor],
        seq_len: int = 64,
        cand_tokens: int = 48,
        use_maxabs_rms: bool = False,
    ):
        super().__init__()
        vocab_size = int(cfg["vocab_size"])
        dim = int(cfg["hidden_size"])
        ffn_dim = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg.get("head_dim", cfg.get("attention_head_dim", dim // n_heads)))
        eps = float(cfg.get("rms_norm_eps", 1e-5))
        rp = cfg.get("rope_parameters") or {}
        rope_theta = float(rp.get("rope_theta", cfg.get("rope_theta", 10000.0)))
        rope_alpha = float(rp.get("alpha", cfg.get("rope_scaling", {}).get("alpha", 1000.0) if isinstance(cfg.get("rope_scaling"), dict) else 1000.0))

        self.seq_len = seq_len
        self.cand_tokens = cand_tokens
        self.dim = dim
        self.head_dim = head_dim
        self.vocab_size = vocab_size

        self.layers = nn.ModuleList([
            HunyuanCoreMLBlock(
                seq_len=seq_len,
                dim=dim,
                ffn_dim=ffn_dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                eps=eps,
                use_maxabs_rms=use_maxabs_rms,
            )
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim, eps=eps, use_maxabs=use_maxabs_rms)
        h1 = int(logz_head_sd["fc1.weight"].shape[0])
        h2 = int(logz_head_sd["fc2.weight"].shape[0])
        self.logz_head = LogZMLP(dim, h1, h2)
        self.logz_head.load_state_dict(logz_head_sd)

        cos, sin = build_hunyuan_rope_tables(max(seq_len, 256), head_dim, rope_theta=rope_theta, alpha=rope_alpha)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def load_hf_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.norm.weight.data.copy_(sd["model.norm.weight"].float())
        for i, layer in enumerate(self.layers):
            p = f"model.layers.{i}"
            layer.input_layernorm.weight.data.copy_(sd[f"{p}.input_layernorm.weight"].float())
            layer.post_attention_layernorm.weight.data.copy_(sd[f"{p}.post_attention_layernorm.weight"].float())
            layer.query_layernorm.weight.data.copy_(sd[f"{p}.self_attn.query_layernorm.weight"].float())
            layer.key_layernorm.weight.data.copy_(sd[f"{p}.self_attn.key_layernorm.weight"].float())
            layer.q_proj.weight.data.copy_(sd[f"{p}.self_attn.q_proj.weight"].float())
            layer.k_proj.weight.data.copy_(sd[f"{p}.self_attn.k_proj.weight"].float())
            layer.v_proj.weight.data.copy_(sd[f"{p}.self_attn.v_proj.weight"].float())
            layer.o_proj.weight.data.copy_(sd[f"{p}.self_attn.o_proj.weight"].float())
            layer.gate_proj.weight.data.copy_(sd[f"{p}.mlp.gate_proj.weight"].float())
            layer.up_proj.weight.data.copy_(sd[f"{p}.mlp.up_proj.weight"].float())
            layer.down_proj.weight.data.copy_(sd[f"{p}.mlp.down_proj.weight"].float())

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        score_pos: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = inputs_embeds
        cos = torch.index_select(self.rope_cos, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)
        sin = torch.index_select(self.rope_sin, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)

        x = self.norm(x)
        h_sel = torch.index_select(x.squeeze(0), 0, score_pos)
        total_lse = self.logz_head(h_sel)
        return h_sel, total_lse


class HunyuanPrefixPrefillCoreML(HunyuanPackedTrieCoreML):
    """Pure-ANE prefix prefill function (`CAP` context tokens -> packed `k_hist`/`v_hist` + `prefix_h`/`prefix_lse`)."""

    def __init__(self, cfg: Dict, logz_head_sd: Dict[str, torch.Tensor], cap: int = 64, use_maxabs_rms: bool = False):
        super().__init__(cfg, logz_head_sd=logz_head_sd, seq_len=cap, cand_tokens=cap, use_maxabs_rms=use_maxabs_rms)
        self.cap = cap

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = inputs_embeds
        cos = torch.index_select(self.rope_cos, 0, position_ids).reshape(1, 1, self.cap, self.head_dim)
        sin = torch.index_select(self.rope_sin, 0, position_ids).reshape(1, 1, self.cap, self.head_dim)

        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for layer in self.layers:
            x, k, v = layer.forward_with_kv_out(x, cos, sin, attn_mask)
            ks.append(k)
            vs.append(v)

        k_hist = torch.stack(ks, dim=0)
        v_hist = torch.stack(vs, dim=0)
        prefix_h = self.norm(x).squeeze(0)
        prefix_lse = self.logz_head(prefix_h)
        return k_hist, v_hist, prefix_h, prefix_lse


class HunyuanPackedTrieKVCoreML(HunyuanPackedTrieCoreML):
    """Pure-ANE Packed-Trie rescorer attending to read-only packed prefix KV (`k_hist`/`v_hist`)."""

    def __init__(self, cfg: Dict, logz_head_sd: Dict[str, torch.Tensor], trie_len: int = 40, cap: int = 64, cand_tokens: int = 48, use_maxabs_rms: bool = False):
        super().__init__(cfg, logz_head_sd=logz_head_sd, seq_len=trie_len, cand_tokens=cand_tokens, use_maxabs_rms=use_maxabs_rms)
        self.trie_len = trie_len
        self.cap = cap

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        score_pos: torch.Tensor,
        k_hist: torch.Tensor,
        v_hist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = inputs_embeds
        cos = torch.index_select(self.rope_cos, 0, position_ids).reshape(1, 1, self.trie_len, self.head_dim)
        sin = torch.index_select(self.rope_sin, 0, position_ids).reshape(1, 1, self.trie_len, self.head_dim)

        for i, layer in enumerate(self.layers):
            x = layer.forward_with_kv_cache(x, cos, sin, attn_mask, k_hist[i], v_hist[i], self.cap)

        x = self.norm(x)
        h_sel = torch.index_select(x.squeeze(0), 0, score_pos)
        total_lse = self.logz_head(h_sel)
        return h_sel, total_lse


EMBED_MAGIC = b"MXEMB01\x00"
EMBED_VERSION = 1
EMBED_DTYPE_INT8_SYM_FP16_SCALE = 1


def export_embedding_binary(embed_weight: torch.Tensor, out_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Export `[V, D]` tied embedding table as 64-byte aligned symmetric per-row INT8 + FP16 scale."""
    w_f32 = embed_weight.detach().float().cpu().numpy()
    vocab_size, hidden_dim = w_f32.shape
    max_abs = np.max(np.abs(w_f32), axis=1)
    scales_f16 = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype("<f2")
    scales_f32 = scales_f16.astype(np.float32)[:, None]
    safe_scales = np.where(scales_f32 > 0.0, scales_f32, 1.0)
    q_i8 = np.where(
        scales_f32 > 0.0,
        np.clip(np.rint(w_f32 / safe_scales), -127, 127),
        0.0,
    ).astype(np.int8)

    scales_offset = 64
    scales_bytes = scales_f16.tobytes()
    scales_pad = (64 - (len(scales_bytes) % 64)) % 64
    weights_offset = scales_offset + len(scales_bytes) + scales_pad

    header = struct.pack(
        "<8sIIIIQQ24s",
        EMBED_MAGIC,
        EMBED_VERSION,
        vocab_size,
        hidden_dim,
        EMBED_DTYPE_INT8_SYM_FP16_SCALE,
        scales_offset,
        weights_offset,
        b"\x00" * 24,
    )
    assert len(header) == 64
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(scales_bytes)
        if scales_pad:
            f.write(b"\x00" * scales_pad)
        f.write(q_i8.tobytes())
    return q_i8, scales_f16


def lookup_quantized_embeddings(q_i8: np.ndarray, scales_f16: np.ndarray, ids: np.ndarray) -> np.ndarray:
    rows = q_i8[ids].astype(np.float32)
    sc = scales_f16[ids].astype(np.float32)[..., None]
    return rows * sc


def load_safetensors_dir(ckpt_dir: Path) -> Dict[str, torch.Tensor]:
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        return load_file(str(single))
    sd: Dict[str, torch.Tensor] = {}
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        sd.update(load_file(str(sf)))
    if not sd:
        raise FileNotFoundError(f"No safetensors found in {ckpt_dir}")
    return sd


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += (Path(root) / f).stat().st_size
    return total / (1024 * 1024)


def resolve_bos_pad_ids(ckpt_dir: Path, cfg: Dict) -> Tuple[int, int]:
    """Resolve true BOS/PAD IDs from tokenizer.json added_tokens first (HF Hunyuan-0.5B config.json lists legacy bos_token_id=1)."""
    bos_id = int(cfg.get("bos_token_id", 120000))
    pad_id = int(cfg.get("pad_token_id", 120002))
    tok_path = ckpt_dir / "tokenizer.json"
    if tok_path.exists():
        tok_data = json.loads(tok_path.read_text())
        for tok in tok_data.get("added_tokens", []):
            content = tok.get("content")
            if content == "<｜hy_begin▁of▁sentence｜>":
                bos_id = int(tok["id"])
            elif content == "<｜hy_▁pad▁｜>":
                pad_id = int(tok["id"])
    return bos_id, pad_id


def quantize_coreml_model(
    ml: ct.models.MLModel,
    quant: str,
    kmeans_workers: int = 4,
) -> ct.models.MLModel:
    # Exempt LogZMLP (trailing 4 linear ops) so it remains exact FP16.
    logz_exempt = {}
    prog = ml._mil_program
    for blk in prog.functions.values():
        linear_ops = [op for op in blk.operations if op.op_type == "linear"]
        for op in linear_ops[-4:]:
            logz_exempt[op.name] = None

    if quant == "lut6":
        np.random.seed(42)
        op_cfg = cto.OpPalettizerConfig(
            mode="kmeans",
            nbits=6,
            granularity="per_grouped_channel",
            group_size=16,
            num_kmeans_workers=max(1, kmeans_workers),
            weight_threshold=65536,
        )
        opt_cfg = cto.OptimizationConfig(global_config=op_cfg, op_name_configs=logz_exempt or None)
        return cto.palettize_weights(ml, config=opt_cfg)
    if quant == "int8":
        op_cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=65536,
        )
        opt_cfg = cto.OptimizationConfig(global_config=op_cfg, op_name_configs=logz_exempt or None)
        return cto.linear_quantize_weights(ml, config=opt_cfg)
    raise ValueError(f"Unsupported quant: {quant}")


def convert_kv_prefill(
    cfg: Dict,
    sd: Dict[str, torch.Tensor],
    cap: int,
    logz_sd: Dict[str, torch.Tensor],
    quant: str,
    use_maxabs_rms: bool = False,
    kmeans_workers: int = 4,
) -> ct.models.MLModel:
    dim = int(cfg["hidden_size"])
    model = HunyuanPrefixPrefillCoreML(cfg, logz_head_sd=logz_sd, cap=cap, use_maxabs_rms=use_maxabs_rms).eval()
    model.load_hf_state_dict(sd)
    ex = (
        torch.zeros((1, cap, dim), dtype=torch.float32),
        torch.arange(cap, dtype=torch.int32),
        torch.zeros((1, 1, cap, cap), dtype=torch.float32),
    )
    traced = torch.jit.trace(model, ex)
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="inputs_embeds", shape=(1, cap, dim), dtype=np.float16),
            ct.TensorType(name="position_ids", shape=(cap,), dtype=np.int32),
            ct.TensorType(name="attn_mask", shape=(1, 1, cap, cap), dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="k_hist", dtype=np.float16),
            ct.TensorType(name="v_hist", dtype=np.float16),
            ct.TensorType(name="prefix_h", dtype=np.float16),
            ct.TensorType(name="prefix_lse", dtype=np.float16),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    return quantize_coreml_model(ml, quant, kmeans_workers=kmeans_workers)


def convert_kv_score(
    cfg: Dict,
    sd: Dict[str, torch.Tensor],
    trie_len: int,
    cap: int,
    cand_tokens: int,
    logz_sd: Dict[str, torch.Tensor],
    quant: str,
    use_maxabs_rms: bool = False,
    kmeans_workers: int = 4,
) -> ct.models.MLModel:
    dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", cfg.get("attention_head_dim", dim // int(cfg["num_attention_heads"]))))
    model = HunyuanPackedTrieKVCoreML(
        cfg, logz_head_sd=logz_sd, trie_len=trie_len, cap=cap, cand_tokens=cand_tokens, use_maxabs_rms=use_maxabs_rms
    ).eval()
    model.load_hf_state_dict(sd)
    ex = (
        torch.zeros((1, trie_len, dim), dtype=torch.float32),
        torch.arange(trie_len, dtype=torch.int32),
        torch.zeros((1, 1, trie_len, cap + trie_len), dtype=torch.float32),
        torch.zeros((cand_tokens,), dtype=torch.int32),
        torch.zeros((n_layers, n_kv, cap, head_dim), dtype=torch.float32),
        torch.zeros((n_layers, n_kv, cap, head_dim), dtype=torch.float32),
    )
    traced = torch.jit.trace(model, ex)
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="inputs_embeds", shape=(1, trie_len, dim), dtype=np.float16),
            ct.TensorType(name="position_ids", shape=(trie_len,), dtype=np.int32),
            ct.TensorType(name="attn_mask", shape=(1, 1, trie_len, cap + trie_len), dtype=np.float16),
            ct.TensorType(name="score_pos", shape=(cand_tokens,), dtype=np.int32),
            ct.TensorType(name="k_hist", shape=(n_layers, n_kv, cap, head_dim), dtype=np.float16),
            ct.TensorType(name="v_hist", shape=(n_layers, n_kv, cap, head_dim), dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="h_sel", dtype=np.float16),
            ct.TensorType(name="total_lse", dtype=np.float16),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    return quantize_coreml_model(ml, quant, kmeans_workers=kmeans_workers)


def _worker_export_job(args_tuple: Tuple) -> Tuple:
    kind = args_tuple[0]
    ckpt_dir = Path(args_tuple[1])
    logz_sd = torch.load(args_tuple[2], map_location="cpu", weights_only=True)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    sd = load_safetensors_dir(ckpt_dir)

    if kind == "kv_prefill":
        _, _, _, cap, quant, use_maxabs_rms, km_workers, save_path_str = args_tuple
        fn_name = f"kv_prefill_{cap}"
        print(f"[Export] Worker converting KV prefill {fn_name} (CAP={cap})...", flush=True)
        qml = convert_kv_prefill(cfg, sd, cap, logz_sd, quant, use_maxabs_rms=use_maxabs_rms, kmeans_workers=km_workers)
        save_p = Path(save_path_str)
        if save_p.exists():
            shutil.rmtree(save_p)
        qml.save(str(save_p))
        print(f"[Export] Worker finished {fn_name} -> {save_p.name}", flush=True)
        return ("kv_prefill", fn_name, save_path_str)
    if kind == "kv_score":
        _, _, _, T, cap, K, quant, use_maxabs_rms, km_workers, save_path_str = args_tuple
        fn_name = f"kv_score_{T}_{cap}_{K}"
        print(f"[Export] Worker converting KV score {fn_name} (T={T}, CAP={cap}, K={K})...", flush=True)
        qml = convert_kv_score(cfg, sd, T, cap, K, logz_sd, quant, use_maxabs_rms=use_maxabs_rms, kmeans_workers=km_workers)
        save_p = Path(save_path_str)
        if save_p.exists():
            shutil.rmtree(save_p)
        qml.save(str(save_p))
        print(f"[Export] Worker finished {fn_name} -> {save_p.name}", flush=True)
        return ("kv_score", fn_name, save_path_str)
    raise ValueError(f"Unknown job kind: {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Hunyuan HF checkpoint directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for rescorer.mlmodelc, rescorer_embed.bin & rescorer_tokenizer.json")
    ap.add_argument("--quantize", choices=["lut6", "int8"], default="lut6")
    ap.add_argument("--rmsnorm-mode", choices=["standard", "maxabs"], default="standard", help="RMSNorm formulation (maxabs guards against FP16 overflow/underflow)")
    ap.add_argument("--logz-head", type=str, required=True, help="Path to distilled LogZMLP .pt state_dict")
    ap.add_argument("--kv-cap", type=int, default=64, help="Prefix KV-Cache history capacity CAP (default: 64)")
    ap.add_argument("--kv-trie-len", type=int, default=40, help="Candidate Packed-Trie sequence length T for KV-Cache scoring (default: 40)")
    ap.add_argument("--kv-cand-edges", type=int, default=48, help="Max scored edges K for KV-Cache scoring (default: 48)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes (default: 2)")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ckpt_dir / "config.json").read_text())
    vocab_size = int(cfg["vocab_size"])
    bos_id, pad_id = resolve_bos_pad_ids(ckpt_dir, cfg)
    use_maxabs_rms = args.rmsnorm_mode == "maxabs"
    logz_sd = torch.load(args.logz_head, map_location="cpu", weights_only=True)

    kv_str = f"PrefixKV(CAP={args.kv_cap},T={args.kv_trie_len},K={args.kv_cand_edges})"
    rms_str = "+MaxAbsRMS" if use_maxabs_rms else ""
    mode_str = f"{args.quantize.upper()}{rms_str}+PureANE+ExtEmbed+LogZHead+{kv_str}"
    print(f"[Export] Hunyuan-{cfg['num_hidden_layers']}L {mode_str} (V={vocab_size}, bos={bos_id}) -> {out_dir}", flush=True)

    sd = load_safetensors_dir(ckpt_dir)
    embed_bin_path = out_dir / "rescorer_embed.bin"
    q_i8, scales_f16 = export_embedding_binary(sd["model.embed_tokens.weight"], embed_bin_path)
    embed_mb = embed_bin_path.stat().st_size / (1024 * 1024)
    print(f"[Export] Wrote {embed_bin_path.name} ({embed_mb:.2f} MB, shape={q_i8.shape}, symmetric INT8+FP16 scale)", flush=True)

    pkg_path = out_dir / "rescorer.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)

    # ProcessPoolExecutor workers are daemonic and cannot spawn nested k-means worker pools.
    km_per_worker = 1 if args.workers > 1 else max(1, min(8, os.cpu_count() or 4))
    jobs: List[Tuple] = [
        ("kv_prefill", str(ckpt_dir), str(args.logz_head), args.kv_cap, args.quantize, use_maxabs_rms, km_per_worker, str(out_dir / f"_tmp_kv_prefill_{args.kv_cap}.mlpackage")),
        ("kv_score", str(ckpt_dir), str(args.logz_head), args.kv_trie_len, args.kv_cap, args.kv_cand_edges, args.quantize, use_maxabs_rms, km_per_worker, str(out_dir / f"_tmp_kv_score_{args.kv_trie_len}_{args.kv_cap}_{args.kv_cand_edges}.mlpackage")),
    ]

    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=ctx) as ex:
            results = list(ex.map(_worker_export_job, jobs))
    else:
        results = [_worker_export_job(j) for j in jobs]

    mf_pkgs = [(fn_name, Path(save_str)) for _, fn_name, save_str in results]
    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name, b_pkg in mf_pkgs:
        desc.add_function(str(b_pkg), src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = mf_pkgs[-1][0]
    print(f"[Export] Merging 2 KV functions with shared weights (default={desc.default_function_name})...", flush=True)
    ct.utils.save_multifunction(desc, str(pkg_path))
    for _, b_pkg in mf_pkgs:
        shutil.rmtree(b_pkg)

    mlmodelc_path = out_dir / "rescorer.mlmodelc"
    if mlmodelc_path.exists():
        shutil.rmtree(mlmodelc_path)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)], check=True)
    shutil.rmtree(pkg_path)

    tok_src = ckpt_dir / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, out_dir / "rescorer_tokenizer.json")

    size_mb = dir_size_mb(mlmodelc_path)
    print(f"[Export] Compiled {mlmodelc_path} | Size = {size_mb:.2f} MB (+ {embed_mb:.2f} MB rescorer_embed.bin)", flush=True)

    CAP = args.kv_cap
    T = args.kv_trie_len
    K = args.kv_cand_edges
    pre_fn = f"kv_prefill_{CAP}"
    sc_fn = f"kv_score_{T}_{CAP}_{K}"
    t0 = time.perf_counter()
    cm_pre = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=pre_fn)
    pre_load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    cm_sc = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=sc_fn)
    sc_load_s = time.perf_counter() - t0

    # Reference PyTorch FP32 forward on [prefix (min(CAP-4, 40) tokens) + cand (8 tokens)]
    P = min(CAP - 4, 40)
    C = 8
    prefix_ids = [bos_id] + [1000 + (i * 97) % max(1000, vocab_size - 2000) for i in range(P - 1)]
    cand_ids = [5000 + (i * 131) % max(1000, vocab_size - 6000) for i in range(C)]
    full_ids = prefix_ids + cand_ids
    full_L = len(full_ids)
    embed_w = sd["model.embed_tokens.weight"].float()
    ref_model = HunyuanPackedTrieCoreML(cfg, logz_head_sd=logz_sd, seq_len=full_L, cand_tokens=C).eval()
    ref_model.load_hf_state_dict(sd)
    ref_emb = F.embedding(torch.tensor([full_ids], dtype=torch.long), embed_w)
    ref_pos = torch.arange(full_L, dtype=torch.int32)
    ref_mask = torch.full((1, 1, full_L, full_L), -1e4, dtype=torch.float32)
    for i in range(full_L):
        ref_mask[0, 0, i, : i + 1] = 0.0
    ref_sp = torch.arange(P - 1, P - 1 + C, dtype=torch.int32)
    ref_h, ref_lse = ref_model(ref_emb, ref_pos, ref_mask, ref_sp)
    cand_tgt_emb = lookup_quantized_embeddings(q_i8, scales_f16, np.array(cand_ids, dtype=np.int64)).astype(np.float32)
    pt_lp = ((ref_h * F.embedding(torch.tensor(cand_ids, dtype=torch.long), embed_w)).sum(dim=-1) - ref_lse).numpy()

    # Run kv_prefill
    pre_ids = np.full((1, CAP), pad_id, dtype=np.int64)
    pre_ids[0, :P] = prefix_ids
    pre_pos = np.zeros((CAP,), dtype=np.int32)
    pre_pos[:P] = np.arange(P, dtype=np.int32)
    pre_mask = np.full((1, 1, CAP, CAP), -10000.0, dtype=np.float16)
    for i in range(P):
        pre_mask[0, 0, i, : i + 1] = 0.0
    for i in range(P, CAP):
        pre_mask[0, 0, i, 0] = 0.0
    pre_sample = {
        "inputs_embeds": lookup_quantized_embeddings(q_i8, scales_f16, pre_ids).astype(np.float16),
        "position_ids": pre_pos,
        "attn_mask": pre_mask,
    }
    pre_out = cm_pre.predict(pre_sample)
    kh = np.ascontiguousarray(pre_out["k_hist"], dtype=np.float16)
    vh = np.ascontiguousarray(pre_out["v_hist"], dtype=np.float16)
    ph = pre_out["prefix_h"].astype(np.float32)
    plse = pre_out["prefix_lse"].astype(np.float32)

    # Run kv_score
    tr_ids = np.full((1, T), pad_id, dtype=np.int64)
    tr_ids[0, : C - 1] = cand_ids[:-1]
    tr_pos = np.zeros((T,), dtype=np.int32)
    tr_pos[: C - 1] = np.arange(P, P + C - 1, dtype=np.int32)
    tr_mask = np.full((1, 1, T, CAP + T), -10000.0, dtype=np.float16)
    for i in range(C - 1):
        tr_mask[0, 0, i, :P] = 0.0
        tr_mask[0, 0, i, CAP : CAP + i + 1] = 0.0
    for i in range(C - 1, T):
        tr_mask[0, 0, i, 0] = 0.0
    sp_arr = np.zeros((K,), dtype=np.int32)
    sp_arr[: C - 1] = np.arange(C - 1, dtype=np.int32)
    sc_sample = {
        "inputs_embeds": lookup_quantized_embeddings(q_i8, scales_f16, tr_ids).astype(np.float16),
        "position_ids": tr_pos,
        "attn_mask": tr_mask,
        "score_pos": sp_arr,
        "k_hist": kh,
        "v_hist": vh,
    }
    sc_out = cm_sc.predict(sc_sample)
    lp0 = float((ph[P - 1] * cand_tgt_emb[0]).sum() - plse[P - 1])
    lp_rest = (sc_out["h_sel"].astype(np.float32)[: C - 1] * cand_tgt_emb[1:]).sum(axis=-1) - sc_out["total_lse"].astype(np.float32)[: C - 1]
    kv_lp = np.concatenate([[lp0], lp_rest])
    diff = np.abs(kv_lp - pt_lp)
    assert np.isfinite(kv_lp).all(), f"CoreML produced NaN/Inf on {sc_fn}!"

    # Also verify LCP rollback (-2 tokens via mask truncation only, 0 prefill!)
    lcp = P - 2
    rb_seq = prefix_ids[lcp:] + cand_ids[:-1]
    rb_ids = np.full((1, T), pad_id, dtype=np.int64)
    rb_ids[0, : len(rb_seq)] = rb_seq
    rb_pos = np.zeros((T,), dtype=np.int32)
    rb_pos[: len(rb_seq)] = np.arange(lcp, lcp + len(rb_seq), dtype=np.int32)
    rb_mask = np.full((1, 1, T, CAP + T), -10000.0, dtype=np.float16)
    for i in range(len(rb_seq)):
        rb_mask[0, 0, i, :lcp] = 0.0
        rb_mask[0, 0, i, CAP : CAP + i + 1] = 0.0
    for i in range(len(rb_seq), T):
        rb_mask[0, 0, i, 0] = 0.0
    rb_sp = np.zeros((K,), dtype=np.int32)
    rb_sp[:C] = np.arange(1, 1 + C, dtype=np.int32)
    rb_out = cm_sc.predict({
        "inputs_embeds": lookup_quantized_embeddings(q_i8, scales_f16, rb_ids).astype(np.float16),
        "position_ids": rb_pos,
        "attn_mask": rb_mask,
        "score_pos": rb_sp,
        "k_hist": kh,
        "v_hist": vh,
    })
    rb_lp = (rb_out["h_sel"].astype(np.float32)[:C] * cand_tgt_emb).sum(axis=-1) - rb_out["total_lse"].astype(np.float32)[:C]
    rb_diff = np.abs(rb_lp - pt_lp)

    for _ in range(10):
        _ = cm_pre.predict(pre_sample)
        _ = cm_sc.predict(sc_sample)
    pre_ts, sc_ts = [], []
    for _ in range(40):
        t0 = time.perf_counter()
        _ = cm_pre.predict(pre_sample)
        pre_ts.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        _ = cm_sc.predict(sc_sample)
        sc_ts.append((time.perf_counter() - t0) * 1000.0)
    print(
        f"[Bench] {pre_fn:18s} | load={pre_load_s:.2f}s | P50={np.percentile(pre_ts, 50):.2f} ms | P95={np.percentile(pre_ts, 95):.2f} ms",
        flush=True,
    )
    print(
        f"[Bench] {sc_fn:18s} | load={sc_load_s:.2f}s | "
        f"mean_diff={diff.mean():.4f} max_diff={diff.max():.4f} | "
        f"lcp_rb_diff={rb_diff.mean():.4f} (max={rb_diff.max():.4f}) | "
        f"py_P50={np.percentile(sc_ts, 50):.2f} ms | py_P95={np.percentile(sc_ts, 95):.2f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
