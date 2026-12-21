#!/usr/bin/env python3
"""
Export streaming neural decoder (.pt) to ANE CoreML INT8 `decoder.mlmodelc`.

Supports:
  - Tied or untied `cn_head` checkpoints (auto-detected, strict=True load)
  - BF16 weights-only checkpoints (`decoder_best.pt` / `decoder_epoch*.pt`) as well as full FP32 checkpoints
  - CoreML Multi-Function shared-weight aligned 3-bucket export (`f_32`, `f_64`, `f_128`, macOS 15+)
  - Baked per-head calibration temperatures (`T_mode`, `T_space`, `T_cn`)
  - Post-export CoreML-vs-PyTorch numerical parity, per-layer FP16 `max|h|` check, and ANE latency benchmark
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import time
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_grad_enabled(False)

PAD_ID = 0
SEP_ID = 3
DEFAULT_BUCKETS = "32:26:5,64:31:32,128:63:64"


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, scale: float = 0.0625, eps: float = 1e-5) -> torch.Tensor:
    s = x * scale
    inv_rms = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps * (scale * scale))
    return (s * inv_rms) * weight


def precompute_rope(max_pos: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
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
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dim: int,
        rmsnorm_scale: float = 0.0625,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv = n_kv_heads
        self.hd = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.rmsnorm_scale = rmsnorm_scale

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
        hn = rmsnorm(h, self.norm1, scale=self.rmsnorm_scale)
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

        hn2 = rmsnorm(h, self.norm2, scale=self.rmsnorm_scale)
        h = h + self.down_proj(F.silu(self.gate_proj(hn2)) * self.up_proj(hn2))
        return h


class CoreMLDecoderWrapper(nn.Module):
    def __init__(
        self,
        cfg: dict,
        enc_len: int,
        max_ctx: int,
        max_keys: int,
        untied_cn_head: bool,
        t_mode: float = 1.0,
        t_space: float = 1.0,
        t_cn: float = 1.0,
        rmsnorm_scale: float = 0.0625,
    ) -> None:
        super().__init__()
        if max_ctx + 1 + max_keys != enc_len:
            raise ValueError(f"Invalid bucket layout ({enc_len}, {max_ctx}, {max_keys}): max_ctx + 1 + max_keys != enc_len")
        V = int(cfg["vocab_size"])
        d = int(cfg["d_model"])
        self.enc_len = enc_len
        self.max_ctx = max_ctx
        self.max_keys = max_keys
        self.key_start = max_ctx + 1
        self.untied_cn_head = untied_cn_head
        self.inv_t_mode = 1.0 / float(t_mode)
        self.inv_t_space = 1.0 / float(t_space)
        self.inv_t_cn = 1.0 / float(t_cn)
        self.rmsnorm_scale = float(rmsnorm_scale)

        self.tok_emb = nn.Embedding(V, d, padding_idx=PAD_ID)
        self.seg_emb = nn.Embedding(3, d)
        self.shift_emb = nn.Embedding(2, d)

        self.dw_conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)
        self.pw_conv = nn.Conv1d(d, d, kernel_size=1)
        self.stem_norm = nn.Parameter(torch.ones(d))

        self.layers = nn.ModuleList([
            CoreMLEncoderBlock(
                d,
                int(cfg["n_heads"]),
                int(cfg["n_kv_heads"]),
                int(cfg["ffn_dim"]),
                rmsnorm_scale=self.rmsnorm_scale,
            )
            for _ in range(int(cfg["n_layers"]))
        ])
        self.final_norm = nn.Parameter(torch.ones(d))

        self.mode_head = nn.Linear(d, 6)
        self.space_head = nn.Linear(d, 2)
        self.cn_head = nn.Linear(d, V, bias=False)
        if not untied_cn_head:
            self.cn_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(enc_len, d // int(cfg["n_heads"]))
        self.register_buffer("cos", cos.unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer("sin", sin.unsqueeze(0).unsqueeze(0), persistent=False)
        seg_const = torch.tensor([[0] * max_ctx + [1] + [2] * max_keys], dtype=torch.long)
        self.register_buffer("seg_const", seg_const, persistent=False)

    def forward(self, enc_ids: torch.Tensor, shift_ids: torch.Tensor, pad_bias: torch.Tensor):
        h = self.tok_emb(enc_ids) + self.seg_emb(self.seg_const) + self.shift_emb(shift_ids)
        c = self.pw_conv(F.silu(self.dw_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = h + rmsnorm(c, self.stem_norm, scale=self.rmsnorm_scale)

        for layer in self.layers:
            h = layer(h, self.cos, self.sin, pad_bias)

        h_keys = rmsnorm(h, self.final_norm, scale=self.rmsnorm_scale)[:, self.key_start :, :]

        # Explicit FP16-safe log_softmax for mode & space with optional baked temperature calibration
        m_logits = self.mode_head(h_keys)
        if self.inv_t_mode != 1.0:
            m_logits = m_logits * self.inv_t_mode
        m_shift = m_logits - m_logits.max(dim=-1, keepdim=True).values
        mode_logp = m_shift - torch.log(torch.exp(m_shift).sum(dim=-1, keepdim=True))

        s_logits = self.space_head(h_keys)
        if self.inv_t_space != 1.0:
            s_logits = s_logits * self.inv_t_space
        s_shift = s_logits - s_logits.max(dim=-1, keepdim=True).values
        space_logp = s_shift - torch.log(torch.exp(s_shift).sum(dim=-1, keepdim=True))

        # Zero-centered cn_delta = cn_logits - max(cn_logits)
        if self.untied_cn_head:
            cn_logits = self.cn_head(h_keys)
        else:
            cn_logits = F.linear(h_keys, self.tok_emb.weight)
        if self.inv_t_cn != 1.0:
            cn_logits = cn_logits * self.inv_t_cn
        cn_delta = cn_logits - cn_logits.max(dim=-1, keepdim=True).values

        return mode_logp, space_logp, cn_delta

    def inspect_layer_max(self, enc_ids: torch.Tensor, shift_ids: torch.Tensor, pad_bias: torch.Tensor) -> list[float]:
        h = self.tok_emb(enc_ids) + self.seg_emb(self.seg_const) + self.shift_emb(shift_ids)
        c = self.pw_conv(F.silu(self.dw_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = h + rmsnorm(c, self.stem_norm, scale=self.rmsnorm_scale)
        peaks = [float(h.abs().max().item())]
        for layer in self.layers:
            h = layer(h, self.cos, self.sin, pad_bias)
            peaks.append(float(h.abs().max().item()))
        h_norm = rmsnorm(h, self.final_norm, scale=self.rmsnorm_scale)
        peaks.append(float(h_norm.abs().max().item()))
        return peaks


def parse_buckets(spec: str) -> list[tuple[str, int, int, int]]:
    buckets: list[tuple[str, int, int, int]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        pieces = part.split(":")
        if len(pieces) != 3:
            raise ValueError(f"Expected bucket spec ENC_LEN:MAX_CTX:MAX_KEYS, got '{part}'")
        enc_l, max_c, max_k = int(pieces[0]), int(pieces[1]), int(pieces[2])
        if max_c + 1 + max_k != enc_l:
            raise ValueError(f"Bucket '{part}' invalid: {max_c} + 1 + {max_k} != {enc_l}")
        buckets.append((f"f_{enc_l}", enc_l, max_c, max_k))
    if not buckets:
        raise ValueError("At least one bucket must be specified")
    return buckets


def load_checkpoint(
    ckpt_path: Path,
    config_json: Path | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Safely load a decoder checkpoint with weights_only=True and validate its structure."""
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise pickle.UnpicklingError(
            f"Failed to load checkpoint '{ckpt_path}' with weights_only=True: {exc}. "
            "Refusing unsafe pickle deserialization; re-save the checkpoint with tensor weights "
            "and primitive config values only, or pass --config-json with a weights-only checkpoint."
        ) from exc

    if not isinstance(ck, dict):
        raise ValueError(
            f"Expected checkpoint '{ckpt_path}' to be a dict, got {type(ck).__name__}"
        )

    if config_json is not None:
        cfg = json.loads(config_json.read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise ValueError(
                f"Expected config JSON '{config_json}' to be a JSON object, got {type(cfg).__name__}"
            )
        raw_sd = ck["model"] if "model" in ck else ck
    else:
        if "model_config" not in ck:
            raise ValueError(
                f"Checkpoint '{ckpt_path}' is missing 'model_config'; "
                "provide a checkpoint with 'model_config' or pass --config-json"
            )
        cfg = ck["model_config"]
        if not isinstance(cfg, dict):
            raise ValueError(
                f"Expected checkpoint['model_config'] to be a dict, got {type(cfg).__name__}"
            )
        if "model" not in ck:
            raise ValueError(f"Checkpoint '{ckpt_path}' is missing 'model' state_dict")
        raw_sd = ck["model"]

    if not isinstance(raw_sd, dict) or not raw_sd:
        raise ValueError(
            f"Expected checkpoint model state_dict to be a non-empty dict of tensors, got {type(raw_sd).__name__}"
        )
    for k, v in raw_sd.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise ValueError(
                f"Expected checkpoint model state_dict entries to map str -> torch.Tensor, "
                f"got key={type(k).__name__}, value={type(v).__name__} for key {k!r}"
            )

    return cfg, raw_sd


def prepare_state_dict(raw_sd: dict[str, torch.Tensor], cfg: dict) -> tuple[dict[str, torch.Tensor], bool]:
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        if k in ("cos", "sin", "seg_const") or (k.startswith("seg_") and k[4:].isdigit()):
            continue
        cleaned[k] = v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()

    if "untied_cn_head" in cfg:
        untied = bool(cfg["untied_cn_head"])
    elif "cn_head.weight" in cleaned and "tok_emb.weight" in cleaned:
        untied = not torch.equal(cleaned["cn_head.weight"], cleaned["tok_emb.weight"])
    else:
        untied = False

    if not untied and "cn_head.weight" not in cleaned and "tok_emb.weight" in cleaned:
        cleaned["cn_head.weight"] = cleaned["tok_emb.weight"]

    return cleaned, untied


def build_realistic_test_sample(
    enc_len: int,
    max_ctx: int,
    max_keys: int,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Create a realistic non-zero (ctx + SEP + keys) sample for parity & FP16 stability checks."""
    enc_ids = torch.full((1, enc_len), PAD_ID, dtype=torch.int32)
    shift_ids = torch.zeros((1, enc_len), dtype=torch.int32)
    pad_bias = torch.full((1, 1, 1, enc_len), -10000.0, dtype=torch.float32)

    n_ctx = min(max_ctx, 12)
    ctx_start = max_ctx - n_ctx
    for i in range(n_ctx):
        enc_ids[0, ctx_start + i] = int(200 + (i * 37) % max(1, vocab_size - 250))
        pad_bias[0, 0, 0, ctx_start + i] = 0.0

    enc_ids[0, max_ctx] = SEP_ID
    pad_bias[0, 0, 0, max_ctx] = 0.0

    active_keys = min(max_keys, max(4, min(16, max_keys)))
    for i in range(active_keys):
        # Printable lowercase ASCII range in decoder vocab starts near token id 71 ('a')
        enc_ids[0, max_ctx + 1 + i] = int(71 + (i * 5) % 26)
        shift_ids[0, max_ctx + 1 + i] = 1 if (i == 0 and active_keys >= 4) else 0
        pad_bias[0, 0, 0, max_ctx + 1 + i] = 0.0

    return enc_ids, shift_ids, pad_bias, active_keys


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += (Path(root) / f).stat().st_size
    return total / (1024.0 * 1024.0)


def convert_single_bucket(
    cfg: dict,
    sd: dict[str, torch.Tensor],
    untied_cn_head: bool,
    enc_len: int,
    max_ctx: int,
    max_keys: int,
    t_mode: float,
    t_space: float,
    t_cn: float,
    rmsnorm_scale: float,
    weight_threshold: int,
) -> tuple[ct.models.MLModel, tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, int], list[float]]:
    model = CoreMLDecoderWrapper(
        cfg=cfg,
        enc_len=enc_len,
        max_ctx=max_ctx,
        max_keys=max_keys,
        untied_cn_head=untied_cn_head,
        t_mode=t_mode,
        t_space=t_space,
        t_cn=t_cn,
        rmsnorm_scale=rmsnorm_scale,
    ).eval()
    # Strict load guarantees untied cn_head.weight can never silently drop or alias tok_emb.weight!
    model.load_state_dict(sd, strict=True)

    test_enc, test_sh, test_pb, active_keys = build_realistic_test_sample(
        enc_len=enc_len,
        max_ctx=max_ctx,
        max_keys=max_keys,
        vocab_size=int(cfg["vocab_size"]),
    )
    layer_peaks = model.inspect_layer_max(test_enc, test_sh, test_pb)
    pt_out = model(test_enc, test_sh, test_pb)

    traced = torch.jit.trace(model, (test_enc, test_sh, test_pb))
    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        inputs=[
            ct.TensorType(name="enc_ids", shape=(1, enc_len), dtype=np.int32),
            ct.TensorType(name="shift_ids", shape=(1, enc_len), dtype=np.int32),
            ct.TensorType(name="pad_bias", shape=(1, 1, 1, enc_len), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="mode_logp", dtype=np.float32),
            ct.TensorType(name="space_logp", dtype=np.float32),
            ct.TensorType(name="cn_delta", dtype=np.float16),
        ],
    )

    op_cfg = cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        weight_threshold=weight_threshold,
    )
    quant_cfg = cto.OptimizationConfig(global_config=op_cfg)
    mlmodel_q = cto.linear_quantize_weights(mlmodel, config=quant_cfg)
    return mlmodel_q, pt_out, (test_enc, test_sh, test_pb, active_keys), layer_peaks


def main() -> None:
    p = argparse.ArgumentParser(description="Export streaming neural decoder (.pt) to ANE CoreML INT8 decoder.mlmodelc")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to streaming decoder .pt checkpoint")
    p.add_argument(
        "--config-json",
        type=Path,
        default=None,
        help="Optional JSON file with model_config (for weights-only checkpoints without embedded model_config)",
    )
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for decoder.mlmodelc")
    p.add_argument(
        "--buckets",
        type=str,
        default=DEFAULT_BUCKETS,
        help="Comma-separated ENC_LEN:MAX_CTX:MAX_KEYS bucket list (default: '32:26:5,64:31:32,128:63:64')",
    )
    p.add_argument("--t-mode", type=float, default=1.0, help="Baked temperature divisor for mode_head logits")
    p.add_argument("--t-space", type=float, default=1.0, help="Baked temperature divisor for space_head logits")
    p.add_argument("--t-cn", type=float, default=1.0, help="Baked temperature divisor for cn_head logits")
    p.add_argument("--temperatures-json", type=Path, default=None, help="Optional JSON file with T_mode/T_space/T_cn")
    p.add_argument("--rmsnorm-scale", type=float, default=0.0625, help="FP16-safe RMSNorm prescale factor")
    p.add_argument(
        "--weight-threshold",
        type=int,
        default=16384,
        help="Minimum elements to INT8-quantize (default 16384 keeps tiny mode/space/conv/seg heads in FP16)",
    )
    p.add_argument("--skip-verify", action="store_true", help="Skip post-export CoreML parity & ANE latency benchmark")
    p.add_argument("--bench-iters", type=int, default=60, help="Timed iterations per bucket for ANE benchmark")
    args = p.parse_args()

    t_mode, t_space, t_cn = args.t_mode, args.t_space, args.t_cn
    if args.temperatures_json is not None:
        t_data = json.loads(args.temperatures_json.read_text(encoding="utf-8"))
        t_mode = float(t_data.get("T_mode", t_data.get("t_mode", t_mode)))
        t_space = float(t_data.get("T_space", t_data.get("t_space", t_space)))
        t_cn = float(t_data.get("T_cn", t_data.get("t_cn", t_cn)))
    if t_mode <= 0.0 or t_space <= 0.0 or t_cn <= 0.0:
        raise ValueError(f"Temperatures must be positive, got T_mode={t_mode}, T_space={t_space}, T_cn={t_cn}")

    buckets = parse_buckets(args.buckets)
    if len(buckets) < 2:
        raise ValueError("Multi-Function export requires at least 2 buckets (default: 32:26:5,64:31:32,128:63:64)")

    cfg, raw_sd = load_checkpoint(args.ckpt, config_json=args.config_json)
    sd, untied_cn_head = prepare_state_dict(raw_sd, cfg)

    print(
        f"[Load] ckpt={args.ckpt.name} | {cfg['n_layers']}L d={cfg['d_model']} "
        f"h={cfg['n_heads']} kv={cfg['n_kv_heads']} ffn={cfg['ffn_dim']} V={cfg['vocab_size']} | "
        f"untied_cn_head={untied_cn_head} | T=({t_mode:.4f}, {t_space:.4f}, {t_cn:.4f}) | "
        f"buckets={[(n, l, c, k) for n, l, c, k in buckets]}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = args.out_dir / "decoder.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)

    exported: list[tuple[str, int, int, int, Path, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], list[float]]] = []
    for fn_name, enc_l, max_c, max_k in buckets:
        print(f"[Export] Converting {fn_name} ({max_c}+1+{max_k} = {enc_l})...", flush=True)
        qml, pt_out, test_bundle, layer_peaks = convert_single_bucket(
            cfg=cfg,
            sd=sd,
            untied_cn_head=untied_cn_head,
            enc_len=enc_l,
            max_ctx=max_c,
            max_keys=max_k,
            t_mode=t_mode,
            t_space=t_space,
            t_cn=t_cn,
            rmsnorm_scale=args.rmsnorm_scale,
            weight_threshold=args.weight_threshold,
        )
        peak_h = max(layer_peaks[:-1]) if len(layer_peaks) > 1 else layer_peaks[0]
        scaled_peak = peak_h * args.rmsnorm_scale
        warn = " [WARN: approaching FP16 square limit!]" if scaled_peak > 180.0 else ""
        print(
            f"  [LayerMax] {fn_name} peak_hidden={peak_h:.2f} (scaled={scaled_peak:.2f}, final_norm={layer_peaks[-1]:.2f}){warn}",
            flush=True,
        )
        b_pkg = args.out_dir / f"_tmp_{fn_name}.mlpackage"
        if b_pkg.exists():
            shutil.rmtree(b_pkg)
        qml.save(str(b_pkg))
        exported.append((fn_name, enc_l, max_c, max_k, b_pkg, pt_out, test_bundle, layer_peaks))

    desc = ct.utils.MultiFunctionDescriptor()
    for fn_name, _, _, _, b_pkg, _, _, _ in exported:
        desc.add_function(str(b_pkg), src_function_name="main", target_function_name=fn_name)
    desc.default_function_name = exported[-1][0]
    print(
        f"[Export] Merging {len(exported)} functions with shared weights (default={desc.default_function_name})...",
        flush=True,
    )
    ct.utils.save_multifunction(desc, str(pkg_path))
    for _, _, _, _, b_pkg, _, _, _ in exported:
        shutil.rmtree(b_pkg)

    compiled = args.out_dir / "decoder.mlmodelc"
    if compiled.exists():
        shutil.rmtree(compiled)
    subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg_path), str(args.out_dir)], check=True)
    shutil.rmtree(pkg_path)
    print(f"[Export] Compiled -> {compiled} | Size = {dir_size_mb(compiled):.2f} MB", flush=True)

    if args.skip_verify:
        return

    for fn_name, enc_l, max_c, max_k, _, pt_out, test_bundle, _ in exported:
        test_enc, test_sh, test_pb, active_keys = test_bundle
        pt_m, pt_s, pt_c = (x.numpy() for x in pt_out)
        cm = ct.models.CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn_name)
        sample = {
            "enc_ids": test_enc.numpy(),
            "shift_ids": test_sh.numpy(),
            "pad_bias": test_pb.numpy(),
        }
        out = cm.predict(sample)
        cm_m = np.asarray(out["mode_logp"], dtype=np.float32)
        cm_s = np.asarray(out["space_logp"], dtype=np.float32)
        cm_c = np.asarray(out["cn_delta"], dtype=np.float32)

        assert cm_m.shape == (1, max_k, 6), f"Unexpected mode_logp shape {cm_m.shape} for {fn_name}"
        assert cm_s.shape == (1, max_k, 2), f"Unexpected space_logp shape {cm_s.shape} for {fn_name}"
        assert cm_c.shape == (1, max_k, int(cfg["vocab_size"])), f"Unexpected cn_delta shape {cm_c.shape} for {fn_name}"
        assert np.isfinite(cm_m).all() and np.isfinite(cm_s).all() and np.isfinite(cm_c).all(), (
            f"CoreML output contains NaN/Inf on {fn_name}!"
        )

        # Evaluate numerical parity on active key slots [0..active_keys)
        dm = np.abs(cm_m[0, :active_keys] - pt_m[0, :active_keys])
        ds = np.abs(cm_s[0, :active_keys] - pt_s[0, :active_keys])
        dc = np.abs(cm_c[0, :active_keys] - pt_c[0, :active_keys])
        pt_top1 = np.argmax(pt_c[0, :active_keys], axis=-1)
        cm_top1 = np.argmax(cm_c[0, :active_keys], axis=-1)
        top1_agree = float((pt_top1 == cm_top1).mean()) * 100.0

        for _ in range(15):
            _ = cm.predict(sample)
        ts = []
        for _ in range(max(1, args.bench_iters)):
            t0 = time.perf_counter()
            _ = cm.predict(sample)
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(ts)
        print(
            f"[Verify] {fn_name:6s} ({max_c:2d}+1+{max_k:2d}={enc_l:3d}) | "
            f"maxΔ mode={dm.max():.4f} sp={ds.max():.4f} cn={dc.max():.4f} (mean={dc.mean():.4f}) "
            f"cn_top1={top1_agree:.1f}% | "
            f"P50={np.percentile(arr, 50):.2f} ms P95={np.percentile(arr, 95):.2f} ms Min={np.min(arr):.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
