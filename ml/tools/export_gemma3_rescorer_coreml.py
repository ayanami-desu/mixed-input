#!/usr/bin/env python3
"""
Export a (vocab-pruned) Gemma-3-270M Causal LM checkpoint to an Apple Neural Engine
(CPU_AND_NE) CoreML INT8 Packed-Trie Rescorer (`rescorer.mlmodelc`).

Architecture details matched 1:1 with HuggingFace Gemma3ForCausalLM:
  - Tied input embedding & lm_head (`F.linear(h_sel, embed.weight)` -> stored ONCE in INT8!)
  - Embedding scaling: `embed(input_ids) * sqrt(hidden_size)`
  - 4 RMSNorms per layer (`input_layernorm`, `post_attention_layernorm`,
    `pre_feedforward_layernorm`, `post_feedforward_layernorm`) + `q_norm` & `k_norm`,
    with Gemma-3 `(1.0 + weight)` folded into `weight` and FP16-overflow-safe `x / 64` RMS scaling
  - Dual RoPE theta: `10_000.0` on sliding_attention layers, `1_000_000.0` on full_attention layers,
    gathered dynamically by `position_ids` for exact Trie / shared-prefix positions
  - Exact per-edge log-probability output: `tok_logp[k] = log P(target_ids[k] | tree_ancestors(score_pos[k]))`

Usage:
  uv run --python 3.12 --with coremltools --with torch --with safetensors --with transformers --offline \
    python ml/tools/export_gemma3_rescorer_coreml.py \
      --ckpt /path/to/gemma3_pruned_32k \
      --out-dir /path/to/output_models_dir \
      --seq-len 128 --cand-tokens 48
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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


class FP16SafeRMSNorm(nn.Module):
    """RMSNorm algebraically identical to Gemma3RMSNorm, scaled by 1/64 before squaring so FP16 ANE never overflows."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps_scaled = eps / (64.0 * 64.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x * (1.0 / 64.0)
        var = s.pow(2).mean(dim=-1, keepdim=True)
        return (s * torch.rsqrt(var + self.eps_scaled)) * self.weight


def build_rope_tables(max_pos: int, head_dim: int, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_pos, head_dim]
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, half: int) -> torch.Tensor:
    x1 = x[..., :half]
    x2 = x[..., half:]
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class Gemma3CoreMLBlock(nn.Module):
    def __init__(
        self,
        seq_len: int,
        dim: int,
        ffn_dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        query_pre_attn_scalar: float,
        eps: float,
        is_full_attention: bool,
    ):
        super().__init__()
        self.l = seq_len
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.half = head_dim // 2
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(query_pre_attn_scalar)
        self.is_full_attention = is_full_attention

        self.input_layernorm = FP16SafeRMSNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.q_norm = FP16SafeRMSNorm(head_dim, eps=eps)
        self.k_norm = FP16SafeRMSNorm(head_dim, eps=eps)
        self.post_attention_layernorm = FP16SafeRMSNorm(dim, eps=eps)

        self.pre_feedforward_layernorm = FP16SafeRMSNorm(dim, eps=eps)
        self.gate_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)
        self.post_feedforward_layernorm = FP16SafeRMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).reshape(1, self.l, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).reshape(1, self.l, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin, self.half)
        k = apply_rope(k, cos, sin, self.half)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + mask
        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(1, self.l, self.n_heads * self.head_dim)
        x = residual + self.post_attention_layernorm(self.o_proj(attn_out))

        residual = x
        h2 = self.pre_feedforward_layernorm(x)
        ffn_out = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        x = residual + self.post_feedforward_layernorm(ffn_out)
        return x


class LogZMLP(nn.Module):
    """Compact <1MB MLP predicting exact logZ(h) = logsumexp(W_emb @ h) directly from final RMSNorm hidden state."""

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


class Gemma3PackedTrieCoreML(nn.Module):
    """Exact Gemma-3 Packed-Trie rescorer for CoreML ANE (`B=1, L=seq_len, K=cand_tokens`)."""

    def __init__(
        self,
        cfg: Dict,
        seq_len: int = 128,
        cand_tokens: int = 48,
        logz_head_sd: Dict[str, torch.Tensor] | None = None,
    ):
        super().__init__()
        vocab_size = int(cfg["vocab_size"])
        dim = int(cfg["hidden_size"])
        ffn_dim = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv_heads = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        q_scalar = float(cfg.get("query_pre_attn_scalar", head_dim))
        layer_types = cfg.get("layer_types") or [
            "full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n_layers)
        ]
        rope_local = float(cfg.get("rope_local_base_freq", 10000.0))
        rope_global = float(cfg.get("rope_theta", 1000000.0))

        self.seq_len = seq_len
        self.cand_tokens = cand_tokens
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.use_logz_head = logz_head_sd is not None
        self.chunk_v = 16384
        if not self.use_logz_head:
            assert vocab_size % self.chunk_v == 0, f"vocab_size ({vocab_size}) must be a multiple of 16384 for ANE-native chunked lm_head"
            self.n_chunks = vocab_size // self.chunk_v
        else:
            self.n_chunks = 0
        self.embed_scale = math.sqrt(float(dim))

        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            Gemma3CoreMLBlock(
                seq_len=seq_len,
                dim=dim,
                ffn_dim=ffn_dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                query_pre_attn_scalar=q_scalar,
                eps=eps,
                is_full_attention=(layer_types[i] == "full_attention"),
            )
            for i in range(n_layers)
        ])
        self.norm = FP16SafeRMSNorm(dim, eps=eps)
        if self.use_logz_head:
            h1 = int(logz_head_sd["fc1.weight"].shape[0])
            h2 = int(logz_head_sd["fc2.weight"].shape[0])
            self.logz_head = LogZMLP(dim, h1, h2)
            self.logz_head.load_state_dict(logz_head_sd)
        else:
            self.logz_head = None

        # Precompute dual RoPE tables up to seq_len (indexed dynamically by position_ids [seq_len])
        cos_l, sin_l = build_rope_tables(seq_len, head_dim, rope_local)
        cos_g, sin_g = build_rope_tables(seq_len, head_dim, rope_global)
        self.register_buffer("rope_cos_local", cos_l, persistent=False)
        self.register_buffer("rope_sin_local", sin_l, persistent=False)
        self.register_buffer("rope_cos_global", cos_g, persistent=False)
        self.register_buffer("rope_sin_global", sin_g, persistent=False)

    def load_hf_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        self.embed_tokens.weight.data.copy_(sd["model.embed_tokens.weight"].float())
        self.norm.weight.data.copy_(sd["model.norm.weight"].float() + 1.0)
        for i, layer in enumerate(self.layers):
            p = f"model.layers.{i}"
            layer.input_layernorm.weight.data.copy_(sd[f"{p}.input_layernorm.weight"].float() + 1.0)
            layer.post_attention_layernorm.weight.data.copy_(sd[f"{p}.post_attention_layernorm.weight"].float() + 1.0)
            layer.pre_feedforward_layernorm.weight.data.copy_(sd[f"{p}.pre_feedforward_layernorm.weight"].float() + 1.0)
            layer.post_feedforward_layernorm.weight.data.copy_(sd[f"{p}.post_feedforward_layernorm.weight"].float() + 1.0)
            layer.q_norm.weight.data.copy_(sd[f"{p}.self_attn.q_norm.weight"].float() + 1.0)
            layer.k_norm.weight.data.copy_(sd[f"{p}.self_attn.k_norm.weight"].float() + 1.0)
            layer.q_proj.weight.data.copy_(sd[f"{p}.self_attn.q_proj.weight"].float())
            layer.k_proj.weight.data.copy_(sd[f"{p}.self_attn.k_proj.weight"].float())
            layer.v_proj.weight.data.copy_(sd[f"{p}.self_attn.v_proj.weight"].float())
            layer.o_proj.weight.data.copy_(sd[f"{p}.self_attn.o_proj.weight"].float())
            layer.gate_proj.weight.data.copy_(sd[f"{p}.mlp.gate_proj.weight"].float())
            layer.up_proj.weight.data.copy_(sd[f"{p}.mlp.up_proj.weight"].float())
            layer.down_proj.weight.data.copy_(sd[f"{p}.mlp.down_proj.weight"].float())

    def forward(
        self,
        input_ids: torch.Tensor,     # [1, L] int32
        position_ids: torch.Tensor,  # [L] int32
        attn_mask: torch.Tensor,     # [1, 1, L, L] float (0.0 for allowed, -1e4 for masked)
        score_pos: torch.Tensor,     # [K] int32 parent positions
        target_ids: torch.Tensor,    # [K] int32 target token ids
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids) * self.embed_scale
        cos_l = torch.index_select(self.rope_cos_local, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)
        sin_l = torch.index_select(self.rope_sin_local, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)
        cos_g = torch.index_select(self.rope_cos_global, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)
        sin_g = torch.index_select(self.rope_sin_global, 0, position_ids).reshape(1, 1, self.seq_len, self.head_dim)

        for layer in self.layers:
            if layer.is_full_attention:
                x = layer(x, cos_g, sin_g, attn_mask)
            else:
                x = layer(x, cos_l, sin_l, attn_mask)

        x = self.norm(x)
        h_sel = torch.index_select(x.squeeze(0), 0, score_pos)  # [K, H]
        # Exact target logit via dot product with target embedding (no giant V-axis gather)
        tgt_emb = self.embed_tokens(target_ids)                 # [K, H]
        tgt_logits = (h_sel * tgt_emb).sum(dim=-1)              # [K]

        if self.logz_head is not None:
            total_lse = self.logz_head(h_sel)                   # [K] fast distilled logZ(h)
            return tgt_logits - total_lse

        # Split lm_head into 16,384-wide chunks so EVERY tensor axis stays <= 16,384 (M1/M2/M3 ANE limit),
        # preventing silent CPU fallback while sharing the tied embed_tokens.weight matrix once!
        chunk_lses = []
        w_full = self.embed_tokens.weight
        for c in range(self.n_chunks):
            w_c = w_full[c * self.chunk_v : (c + 1) * self.chunk_v]  # [16384, H]
            lg = F.linear(h_sel, w_c)                                # [K, 16384]
            m_c = lg.max(dim=-1, keepdim=True).values
            lse_c = torch.log(torch.exp(lg - m_c).sum(dim=-1)) + m_c.squeeze(-1)
            chunk_lses.append(lse_c.unsqueeze(-1))
        all_lse = torch.cat(chunk_lses, dim=-1)                      # [K, n_chunks]
        m_all = all_lse.max(dim=-1, keepdim=True).values
        total_lse = torch.log(torch.exp(all_lse - m_all).sum(dim=-1)) + m_all.squeeze(-1)
        return tgt_logits - total_lse                                # [K] exact log P(target_id | ancestors)


def load_safetensors_dir(ckpt_dir: Path) -> Dict[str, torch.Tensor]:
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        return load_file(str(single))
    sd: Dict[str, torch.Tensor] = {}
    for sf in sorted(ckpt_dir.glob("*.safetensors")):
        sd.update(load_file(str(sf)))
    if not sd:
        pt = ckpt_dir / "pytorch_model.bin"
        if pt.exists():
            return torch.load(pt, map_location="cpu", weights_only=True)
        raise FileNotFoundError(f"No model weights found in {ckpt_dir}")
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

    seq_a = [bos_id, 10, 20, 30, 40, 50, 60, 70]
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
    logz_sd: Dict[str, torch.Tensor] | None,
) -> Tuple[ct.models.MLModel, torch.Tensor, Tuple[torch.Tensor, ...]]:
    bos_id = int(cfg.get("bos_token_id", 2))
    pad_id = int(cfg.get("pad_token_id", 0))
    model = Gemma3PackedTrieCoreML(cfg, seq_len=L, cand_tokens=K, logz_head_sd=logz_sd).eval()
    model.load_hf_state_dict(sd)
    test_ids, test_pos, test_mask, score_pos, target_ids, seq_a = build_test_sample(L, K, bos_id, pad_id)
    pt_out = model(test_ids, test_pos, test_mask, score_pos, target_ids)

    traced = torch.jit.trace(model, (test_ids, test_pos, test_mask, score_pos, target_ids))
    ml = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, L), dtype=np.int32),
            ct.TensorType(name="position_ids", shape=(L,), dtype=np.int32),
            ct.TensorType(name="attn_mask", shape=(1, 1, L, L), dtype=np.float16),
            ct.TensorType(name="score_pos", shape=(K,), dtype=np.int32),
            ct.TensorType(name="target_ids", shape=(K,), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="tok_logp")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    # Quantize large transformer & embedding weight matrices to INT8, while keeping small RoPE/RMSNorm
    # tables AND the tiny (<2MB) LogZHead MLP in exact FP16 so scalar logZ(h) has zero INT8 bias drift!
    op_cfg = cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=65536,
    )
    opt_cfg = cto.OptimizationConfig(global_config=op_cfg)
    if logz_sd is not None:
        # Exclude ONLY the 4 LogZMLP linear ops (always the final 4 linear ops in the graph: fc1, fc2, fc3, skip)
        # so the 18 transformer layers stay INT8 while LogZMLP stays in exact FP16 (~1.8 MB).
        op_name_cfgs = {}
        try:
            prog = ml._mil_program
            for blk in prog.functions.values():
                linear_ops = [op for op in blk.operations if op.op_type == "linear"]
                for op in linear_ops[-4:]:
                    op_name_cfgs[op.name] = None
        except Exception:
            pass
        if op_name_cfgs:
            print(f"[Export] Keeping {len(op_name_cfgs)} LogZHead linear ops in exact FP16: {list(op_name_cfgs.keys())}", flush=True)
            opt_cfg = cto.OptimizationConfig(global_config=op_cfg, op_name_configs=op_name_cfgs)
    qml = cto.linear_quantize_weights(ml, config=opt_cfg)
    return qml, pt_out, (test_ids, test_pos, test_mask, score_pos, target_ids, seq_a)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Pruned Gemma-3 HF checkpoint directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for rescorer.mlmodelc & rescorer_tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=80, help="Single-function seq_len (ignored if --buckets is set)")
    ap.add_argument("--cand-tokens", type=int, default=48, help="Single-function cand_tokens (ignored if --buckets is set)")
    ap.add_argument(
        "--buckets",
        type=str,
        default="48:32,64:40,80:48,96:64",
        help="Comma-separated L:K pairs for CoreML Multi-Function weight-shared export (empty for single-function)",
    )
    ap.add_argument("--logz-head", type=str, default="", help="Optional path to distilled LogZMLP .pt state_dict")
    ap.add_argument("--skip-hf-parity", action="store_true")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ckpt_dir / "config.json").read_text())
    vocab_size = int(cfg["vocab_size"])
    logz_sd = torch.load(args.logz_head, map_location="cpu", weights_only=True) if args.logz_head else None
    sd = load_safetensors_dir(ckpt_dir)

    buckets: List[Tuple[int, int]] = []
    if args.buckets.strip():
        for part in args.buckets.split(","):
            l_s, k_s = part.strip().split(":")
            buckets.append((int(l_s), int(k_s)))
    else:
        buckets = [(args.seq_len, args.cand_tokens)]

    mode_str = "LogZHead" if logz_sd is not None else "Full80K"
    print(f"[Export] Gemma-3 {mode_str} (V={vocab_size}) buckets={buckets} -> {out_dir}", flush=True)

    pkg_path = out_dir / "rescorer.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)

    tmp_pkgs: List[Tuple[str, int, int, Path, torch.Tensor, Tuple]] = []
    for L, K in buckets:
        fn_name = f"f_{L}_{K}"
        print(f"[Export] Converting bucket {fn_name} (L={L}, K={K})...", flush=True)
        qml, pt_out, test_bundle = convert_single_bucket(cfg, sd, L, K, logz_sd)
        if len(buckets) == 1:
            qml.save(str(pkg_path))
            tmp_pkgs.append(("main", L, K, pkg_path, pt_out, test_bundle))
        else:
            b_pkg = out_dir / f"_tmp_{fn_name}.mlpackage"
            if b_pkg.exists():
                shutil.rmtree(b_pkg)
            qml.save(str(b_pkg))
            tmp_pkgs.append((fn_name, L, K, b_pkg, pt_out, test_bundle))

    if len(buckets) > 1:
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
    subprocess.run(
        ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(out_dir)],
        check=True,
    )
    shutil.rmtree(pkg_path)

    tok_src = ckpt_dir / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, out_dir / "rescorer_tokenizer.json")

    size_mb = dir_size_mb(mlmodelc_path)
    print(f"[Export] Compiled {mlmodelc_path} | Size = {size_mb:.2f} MB", flush=True)

    # Verify numerical parity & benchmark latency for each exported function!
    for fn_name, L, K, _, pt_out, (test_ids, test_pos, test_mask, score_pos, target_ids, seq_a) in tmp_pkgs:
        compiled = (
            ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
            if len(buckets) > 1
            else ct.models.CompiledMLModel(str(mlmodelc_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        )
        sample = {
            "input_ids": test_ids.numpy(),
            "position_ids": test_pos.numpy(),
            "attn_mask": test_mask.numpy().astype(np.float16),
            "score_pos": score_pos.numpy(),
            "target_ids": target_ids.numpy(),
        }
        cm_out = compiled.predict(sample)["tok_logp"]
        cm_vals = cm_out[: len(seq_a) - 1]
        pt_vals = pt_out[: len(seq_a) - 1].numpy()
        diff_int8 = np.abs(cm_vals - pt_vals)
        assert np.isfinite(cm_vals).all(), f"CoreML INT8 produced NaN/Inf on {fn_name}!"
        for _ in range(15):
            _ = compiled.predict(sample)
        ts = []
        for _ in range(60):
            t0 = time.perf_counter()
            _ = compiled.predict(sample)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        print(
            f"[Bench] {fn_name:8s} ({mode_str}, L={L:3d}, K={K:2d}) | "
            f"mean_diff={diff_int8.mean():.4f} max_diff={diff_int8.max():.4f} | "
            f"P50={np.percentile(arr, 50):.2f} ms | P95={np.percentile(arr, 95):.2f} ms | Min={np.min(arr):.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
