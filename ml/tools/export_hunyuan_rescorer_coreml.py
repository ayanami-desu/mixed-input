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
  - Single-bucket pure-ANE export by default (`64:48`), with optional Multi-Function export if >=2 buckets given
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
    """Exact RMSNorm for Hunyuan-0.5B (no 1/64 downscaling, which underflows Hunyuan's ~0.04 RMS embeddings in FP16)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
    ):
        super().__init__()
        self.l = seq_len
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.half = head_dim // 2
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(float(head_dim))

        self.input_layernorm = RMSNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.query_layernorm = RMSNorm(head_dim, eps=eps)
        self.key_layernorm = RMSNorm(head_dim, eps=eps)
        self.post_attention_layernorm = RMSNorm(dim, eps=eps)

        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        q = self.q_proj(h).reshape(1, self.l, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # CRITICAL: Exact HunYuanDenseV1Attention order — RoPE FIRST, then QK-Norm!
        q = self.query_layernorm(apply_rope(q, cos, sin, self.half))
        k = self.key_layernorm(apply_rope(k, cos, sin, self.half))
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + mask
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(1, self.l, self.n_heads * self.head_dim)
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
            )
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim, eps=eps)
        h1 = int(logz_head_sd["fc1.weight"].shape[0])
        h2 = int(logz_head_sd["fc2.weight"].shape[0])
        self.logz_head = LogZMLP(dim, h1, h2)
        self.logz_head.load_state_dict(logz_head_sd)

        cos, sin = build_hunyuan_rope_tables(seq_len, head_dim, rope_theta=rope_theta, alpha=rope_alpha)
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


def build_test_sample(L: int, K: int, bos_id: int, pad_id: int) -> Tuple[torch.Tensor, ...]:
    test_ids = torch.full((1, L), pad_id, dtype=torch.int32)
    test_pos = torch.zeros((L,), dtype=torch.int32)
    test_mask = torch.full((1, 1, L, L), -1e4, dtype=torch.float32)

    seq_a = [bos_id, 100, 200, 300, 400, 500, 600, 700]
    for i, tid in enumerate(seq_a):
        test_ids[0, i] = tid
        test_pos[i] = i
        test_mask[0, 0, i, : i + 1] = 0.0
    for i in range(len(seq_a), L):
        test_pos[i] = 0
        test_mask[0, 0, i, 0] = 0.0

    score_pos = torch.zeros((K,), dtype=torch.int32)
    target_ids = torch.zeros((K,), dtype=torch.int32)
    for k in range(len(seq_a) - 1):
        score_pos[k] = k
        target_ids[k] = seq_a[k + 1]
    return test_ids, test_pos, test_mask, score_pos, target_ids, seq_a


def convert_single_bucket(
    cfg: Dict,
    sd: Dict[str, torch.Tensor],
    L: int,
    K: int,
    logz_sd: Dict[str, torch.Tensor],
    quant: str,
) -> Tuple[ct.models.MLModel, torch.Tensor, Tuple[torch.Tensor, ...]]:
    bos_id = int(cfg.get("bos_token_id", 120000))
    pad_id = int(cfg.get("pad_token_id", 120002))
    dim = int(cfg["hidden_size"])
    model = HunyuanPackedTrieCoreML(cfg, logz_head_sd=logz_sd, seq_len=L, cand_tokens=K).eval()
    model.load_hf_state_dict(sd)
    test_ids, test_pos, test_mask, score_pos, target_ids, seq_a = build_test_sample(L, K, bos_id, pad_id)

    embed_w = sd["model.embed_tokens.weight"].float()
    test_embeds = F.embedding(test_ids.long(), embed_w)
    pt_h_sel, pt_lse = model(test_embeds, test_pos, test_mask, score_pos)
    pt_tgt_emb = F.embedding(target_ids.long(), embed_w)
    pt_out = (pt_h_sel * pt_tgt_emb).sum(dim=-1) - pt_lse

    traced = torch.jit.trace(model, (test_embeds, test_pos, test_mask, score_pos))
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="inputs_embeds", shape=(1, L, dim), dtype=np.float16),
            ct.TensorType(name="position_ids", shape=(L,), dtype=np.int32),
            ct.TensorType(name="attn_mask", shape=(1, 1, L, L), dtype=np.float16),
            ct.TensorType(name="score_pos", shape=(K,), dtype=np.int32),
        ],
        outputs=[
            ct.TensorType(name="h_sel", dtype=np.float16),
            ct.TensorType(name="total_lse", dtype=np.float16),
        ],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    op_name_cfgs = {}
    prog = ml._mil_program
    for blk in prog.functions.values():
        linear_ops = [op for op in blk.operations if op.op_type == "linear"]
        for op in linear_ops[-4:]:
            op_name_cfgs[op.name] = None

    if quant == "lut6":
        # Transformer linear layers -> native M1 Pro ANE LUT6 (6-bit k-means, seeded for deterministic dedup);
        # LogZMLP (final 4 linear ops) -> exact FP16.
        np.random.seed(42)
        op_cfg = cto.OpPalettizerConfig(
            mode="kmeans",
            nbits=6,
            granularity="per_grouped_channel",
            group_size=16,
            weight_threshold=65536,
        )
        opt_cfg = cto.OptimizationConfig(
            global_config=op_cfg,
            op_name_configs=op_name_cfgs if op_name_cfgs else None,
        )
        qml = cto.palettize_weights(ml, config=opt_cfg)
    elif quant == "int8":
        op_cfg = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype="int8",
            granularity="per_channel",
            weight_threshold=65536,
        )
        opt_cfg = cto.OptimizationConfig(global_config=op_cfg, op_name_configs=op_name_cfgs) if op_name_cfgs else cto.OptimizationConfig(global_config=op_cfg)
        qml = cto.linear_quantize_weights(ml, config=opt_cfg)
    else:
        raise ValueError(f"Unsupported quant: {quant}")

    return qml, pt_out, (test_ids, test_pos, test_mask, score_pos, target_ids, seq_a)


def _worker_export_bucket(args_tuple: Tuple[str, str, int, int, str, str]) -> Tuple[str, int, int, str, np.ndarray]:
    ckpt_str, logz_str, L, K, quant, save_path_str = args_tuple
    ckpt_dir = Path(ckpt_str)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    logz_sd = torch.load(logz_str, map_location="cpu", weights_only=True)
    sd = load_safetensors_dir(ckpt_dir)
    fn_name = f"f_{L}_{K}"
    print(f"[Export] Worker converting bucket {fn_name} (L={L}, K={K})...", flush=True)
    qml, pt_out, _ = convert_single_bucket(cfg, sd, L, K, logz_sd, quant)
    save_p = Path(save_path_str)
    if save_p.exists():
        shutil.rmtree(save_p)
    qml.save(str(save_p))
    print(f"[Export] Worker finished bucket {fn_name} -> {save_p.name}", flush=True)
    return fn_name, L, K, save_path_str, pt_out.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Hunyuan HF checkpoint directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for rescorer.mlmodelc, rescorer_embed.bin & rescorer_tokenizer.json")
    ap.add_argument("--buckets", type=str, default="64:48", help="Single bucket (e.g. 64:48) or comma-separated Multi-Function buckets")
    ap.add_argument("--quantize", choices=["lut6", "int8"], default="lut6")
    ap.add_argument("--logz-head", type=str, required=True, help="Path to distilled LogZMLP .pt state_dict")
    ap.add_argument("--workers", type=int, default=4, help="Parallel bucket worker processes when >=2 buckets")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ckpt_dir / "config.json").read_text())
    vocab_size = int(cfg["vocab_size"])
    bos_id = int(cfg.get("bos_token_id", 120000))
    pad_id = int(cfg.get("pad_token_id", 120002))
    logz_sd = torch.load(args.logz_head, map_location="cpu", weights_only=True)

    buckets: List[Tuple[int, int]] = []
    for part in args.buckets.split(","):
        l_s, k_s = part.strip().split(":")
        buckets.append((int(l_s), int(k_s)))
    if not buckets:
        raise ValueError("At least 1 bucket is required (e.g. 64:48)")

    mode_str = f"{args.quantize.upper()}+PureANE+ExtEmbed+LogZHead"
    print(f"[Export] Hunyuan-{cfg['num_hidden_layers']}L {mode_str} (V={vocab_size}) buckets={buckets} -> {out_dir}", flush=True)

    sd = load_safetensors_dir(ckpt_dir)
    embed_bin_path = out_dir / "rescorer_embed.bin"
    q_i8, scales_f16 = export_embedding_binary(sd["model.embed_tokens.weight"], embed_bin_path)
    embed_mb = embed_bin_path.stat().st_size / (1024 * 1024)
    print(f"[Export] Wrote {embed_bin_path.name} ({embed_mb:.2f} MB, shape={q_i8.shape}, symmetric INT8+FP16 scale)", flush=True)

    pkg_path = out_dir / "rescorer.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)

    tmp_pkgs: List[Tuple[str, int, int, Path, torch.Tensor, Tuple]] = []
    if len(buckets) == 1:
        L, K = buckets[0]
        fn_name = f"f_{L}_{K}"
        print(f"[Export] Converting single pure-ANE bucket {fn_name} (L={L}, K={K})...", flush=True)
        qml, pt_out, test_bundle = convert_single_bucket(cfg, sd, L, K, logz_sd, args.quantize)
        qml.save(str(pkg_path))
        tmp_pkgs.append((fn_name, L, K, pkg_path, pt_out, test_bundle))
    else:
        if args.workers > 1:
            jobs = [
                (str(ckpt_dir), str(args.logz_head), L, K, args.quantize, str(out_dir / f"_tmp_f_{L}_{K}.mlpackage"))
                for L, K in buckets
            ]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=min(args.workers, len(buckets)), mp_context=ctx) as ex:
                results = list(ex.map(_worker_export_bucket, jobs))
            for fn_name, L, K, save_str, pt_np in results:
                test_bundle = build_test_sample(L, K, bos_id, pad_id)
                tmp_pkgs.append((fn_name, L, K, Path(save_str), torch.from_numpy(pt_np), test_bundle))
        else:
            for L, K in buckets:
                fn_name = f"f_{L}_{K}"
                print(f"[Export] Converting bucket {fn_name} (L={L}, K={K})...", flush=True)
                qml, pt_out, test_bundle = convert_single_bucket(cfg, sd, L, K, logz_sd, args.quantize)
                b_pkg = out_dir / f"_tmp_{fn_name}.mlpackage"
                if b_pkg.exists():
                    shutil.rmtree(b_pkg)
                qml.save(str(b_pkg))
                tmp_pkgs.append((fn_name, L, K, b_pkg, pt_out, test_bundle))

        desc = ct.utils.MultiFunctionDescriptor()
        for fn_name, L, K, b_pkg, _, _ in tmp_pkgs:
            desc.add_function(str(b_pkg), src_function_name="main", target_function_name=fn_name)
        desc.default_function_name = tmp_pkgs[-1][0]
        print(f"[Export] Merging {len(buckets)} functions with shared weights (default={desc.default_function_name})...", flush=True)
        ct.utils.save_multifunction(desc, str(pkg_path))
        for _, _, _, b_pkg, _, _ in tmp_pkgs:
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

    is_multifunc = len(buckets) > 1
    for fn_name, L, K, _, pt_out, (test_ids, test_pos, test_mask, score_pos, target_ids, seq_a) in tmp_pkgs:
        t_compile0 = time.perf_counter()
        if is_multifunc:
            compiled = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
        else:
            compiled = ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        load_s = time.perf_counter() - t_compile0

        embeds_np = lookup_quantized_embeddings(q_i8, scales_f16, test_ids.numpy()).astype(np.float16)
        tgt_emb_np = lookup_quantized_embeddings(q_i8, scales_f16, target_ids.numpy()).astype(np.float32)
        sample = {
            "inputs_embeds": embeds_np,
            "position_ids": test_pos.numpy(),
            "attn_mask": test_mask.numpy().astype(np.float16),
            "score_pos": score_pos.numpy(),
        }
        out_dict = compiled.predict(sample)
        h_sel = out_dict["h_sel"].astype(np.float32)
        total_lse = out_dict["total_lse"].astype(np.float32)
        cm_out = (h_sel * tgt_emb_np).sum(axis=-1) - total_lse
        cm_vals = cm_out[: len(seq_a) - 1]
        pt_vals = pt_out[: len(seq_a) - 1].numpy()
        diff = np.abs(cm_vals - pt_vals)
        assert np.isfinite(cm_vals).all(), f"CoreML produced NaN/Inf on {fn_name}!"
        for _ in range(15):
            _ = compiled.predict(sample)
        ts = []
        for _ in range(60):
            t0 = time.perf_counter()
            _ = compiled.predict(sample)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        print(
            f"[Bench] {fn_name:8s} ({mode_str}, L={L:3d}, K={K:2d}) | load={load_s:.2f}s | "
            f"mean_diff={diff.mean():.4f} max_diff={diff.max():.4f} | "
            f"P50={np.percentile(arr, 50):.2f} ms | P95={np.percentile(arr, 95):.2f} ms | Min={np.min(arr):.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
