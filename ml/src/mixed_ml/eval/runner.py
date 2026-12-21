"""`mixed-bench --mode replay` runner, document sharding, fingerprinting & A/A checks."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .dataset import (
    DEFAULT_OUT_DIR,
    DEFAULT_SEED,
    DEFAULT_V2_OUT_DIR,
    REPO_ROOT,
    legacy_rows_to_documents,
    load_jsonl,
    stratified_select,
    write_jsonl,
)
from mixed_ml.lexicon_binary import FLAG_IS_ENGLISH, LexiconBinaryReader

DEFAULT_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_BENCH_BIN = REPO_ROOT / "macos" / ".build" / "release" / "mixed-bench"
DEFAULT_LEXICON_BIN = DEFAULT_APP_SUPPORT / "lexicon.bin"
DEFAULT_MODELS_DIR = DEFAULT_APP_SUPPORT / "models" / "neural"
DEFAULT_SCHEME = REPO_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = REPO_ROOT / "config" / "user_hotwords.example.yaml"
DEFAULT_NOISE = REPO_ROOT / "ml" / "data" / "workspace_noise_500.txt"
DEFAULT_SMOKE_DATASET = DEFAULT_OUT_DIR / "smoke.jsonl"
DEFAULT_DEV_DATASET = DEFAULT_OUT_DIR / "dev.jsonl"
DEFAULT_V2_SMOKE_DATASET = DEFAULT_V2_OUT_DIR / "smoke.jsonl"
DEFAULT_V2_DEV_DATASET = DEFAULT_V2_OUT_DIR / "dev.jsonl"
DEFAULT_FLUENCY_DATASET = REPO_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl"
DEFAULT_DIAGNOSTIC_CLAUSES = 200
DEFAULT_ARCHIVE_DIR = REPO_ROOT / "ml" / "artifacts" / "eval" / "runs"
DEFAULT_DEV_BASELINE = REPO_ROOT / "ml" / "artifacts" / "eval" / "dev_baseline.json"
DEFAULT_V2_DEV_BASELINE = REPO_ROOT / "ml" / "artifacts" / "eval" / "dev_v2_baseline.json"


@dataclass(frozen=True)
class RunnerConfig:
    bench_bin: Path = DEFAULT_BENCH_BIN
    lexicon_bin: Path = DEFAULT_LEXICON_BIN
    scheme: Path = DEFAULT_SCHEME
    models_dir: Optional[Path] = DEFAULT_MODELS_DIR
    hotwords: Optional[Path] = DEFAULT_HOTWORDS
    workspace_noise: Optional[Path] = DEFAULT_NOISE
    noise_mode: str = "filtered"
    strict_assets: bool = True
    workers: int = 1
    sealed: bool = False


@dataclass(frozen=True)
class ReplayRunResult:
    rows: List[Dict[str, Any]]
    wall_seconds: float
    workers: int
    diagnostics: Optional[Dict[str, Any]]
    policy: Dict[str, Any]


def sha256_file(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _short_cmd(cmd: Sequence[str], cwd: Optional[Path] = None) -> Optional[str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() or None if proc.returncode == 0 else None
    except Exception:
        return None


def load_en_known_from_lexicon(lexicon_bin: Optional[Path]) -> Optional[set[str]]:
    """Load lowercase English vocabulary from lexicon.bin for post-hoc OOV slice tagging."""
    if lexicon_bin is None or not lexicon_bin.is_file():
        return None
    try:
        reader = LexiconBinaryReader(lexicon_bin, verify_crc=False)
        return {
            lower_key
            for lower_key, rec in reader.iter_en_entries()
            if (rec.flags & FLAG_IS_ENGLISH) and lower_key.isascii() and lower_key.isalpha()
        }
    except Exception:
        return None


def collect_fingerprint(
    config: RunnerConfig,
    dataset_path: Path,
    *,
    profile: str,
    track: str = "v1",
    repo_root: Path = REPO_ROOT,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    git_commit = _short_cmd(["git", "rev-parse", "HEAD"], cwd=repo_root)
    git_dirty = bool(_short_cmd(["git", "status", "--porcelain"], cwd=repo_root)) if git_commit else None
    assets: Dict[str, Optional[str]] = {
        "lexicon_bin": sha256_file(config.lexicon_bin),
        "scheme": sha256_file(config.scheme),
        "hotwords": sha256_file(config.hotwords),
        "workspace_noise": sha256_file(config.workspace_noise),
    }
    if config.models_dir is not None:
        assets["models_manifest"] = sha256_file(config.models_dir / "manifest.json")
    return {
        "profile": profile,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "environment": {
            "hardware_model": _short_cmd(["sysctl", "-n", "hw.model"]) or platform.machine(),
            "macos_version": _short_cmd(["sw_vers", "-productVersion"]) or platform.mac_ver()[0],
            "python_version": sys.version.split()[0],
        },
        "config": {
            "track": track,
            "neural_enabled": config.models_dir is not None,
            "noise_mode": config.noise_mode,
            "strict_assets": config.strict_assets,
            "workers": config.workers,
            "sealed": config.sealed,
        },
        "assets_sha256": assets,
        "dataset": {"path": str(dataset_path), "sha256": sha256_file(dataset_path)},
        "diagnostics": diagnostics,
    }


def split_jsonl_shards(dataset_path: Path, workers: int, work_dir: Path) -> List[Path]:
    """Split a document JSONL into `workers` clause-balanced contiguous shards, preserving order."""
    raw_lines = [line for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if workers <= 1 or len(raw_lines) <= 1:
        return [dataset_path]
    n_shards = min(workers, len(raw_lines))
    weights = [max(1, len(json.loads(line).get("clauses", []))) for line in raw_lines]
    total = sum(weights)

    shards: List[List[str]] = [[] for _ in range(n_shards)]
    idx = 0
    acc = 0
    for line, w in zip(raw_lines, weights):
        while idx + 1 < n_shards and acc >= total * (idx + 1) / n_shards and shards[idx]:
            idx += 1
        shards[idx].append(line)
        acc += w

    paths: List[Path] = []
    for i, lines in enumerate(shards):
        if not lines:
            continue
        p = work_dir / f"shard_{i}.jsonl"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(p)
    return paths


def build_bench_command(
    config: RunnerConfig,
    dataset_path: Path,
    out_jsonl: Path,
    summary_json: Path,
) -> List[str]:
    cmd = [
        str(config.bench_bin),
        "--mode", "replay",
        "--lexicon-bin", str(config.lexicon_bin),
        "--scheme", str(config.scheme),
        "--dataset", str(dataset_path),
        "--output", str(out_jsonl),
        "--summary-json", str(summary_json),
    ]
    if config.models_dir is not None:
        cmd.extend(["--models-dir", str(config.models_dir)])
    if config.hotwords is not None and config.hotwords.is_file():
        cmd.extend(["--hotwords", str(config.hotwords)])
    if config.workspace_noise is not None and config.workspace_noise.is_file():
        cmd.extend(["--workspace-noise", str(config.workspace_noise), "--noise-mode", config.noise_mode])
    if config.strict_assets and config.models_dir is not None:
        cmd.append("--strict-assets")
    if config.sealed:
        cmd.append("--sealed")
    return cmd


def run_replay(dataset_path: Path, config: RunnerConfig) -> ReplayRunResult:
    """Run `mixed-bench --mode replay` across 1 or more document shards and merge rows in order."""
    for label, path in (("bench_bin", config.bench_bin), ("lexicon_bin", config.lexicon_bin), ("scheme", config.scheme), ("dataset", dataset_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if config.models_dir is not None and not config.models_dir.is_dir():
        raise FileNotFoundError(f"models_dir not found: {config.models_dir}")

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mixed_eval_") as tmp:
        work_dir = Path(tmp)
        shards = split_jsonl_shards(dataset_path, max(1, config.workers), work_dir)
        procs = []
        outputs = []
        for i, shard_path in enumerate(shards):
            out_jsonl = work_dir / f"out_{i}.jsonl"
            summary_json = work_dir / f"summary_{i}.json"
            cmd = build_bench_command(config, shard_path, out_jsonl, summary_json)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            procs.append((i, proc, out_jsonl, summary_json))

        for i, proc, out_jsonl, summary_json in procs:
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                tail = "\n".join(stderr.strip().splitlines()[-20:])
                raise RuntimeError(f"mixed-bench shard {i} failed (exit {proc.returncode}):\n{tail}")
            outputs.append((out_jsonl, summary_json))

        rows: List[Dict[str, Any]] = []
        diagnostics: Optional[Dict[str, Any]] = None
        policy: Dict[str, Any] = {}
        for out_jsonl, summary_json in outputs:
            rows.extend(load_jsonl(out_jsonl))
            if diagnostics is None and summary_json.is_file():
                s = json.loads(summary_json.read_text(encoding="utf-8"))
                diagnostics = s.get("diagnostics")
                policy = {"page_size": s.get("policy_page_size"), "max_pages": s.get("policy_max_pages")}

    return ReplayRunResult(
        rows=rows,
        wall_seconds=round(time.monotonic() - t0, 2),
        workers=len(shards),
        diagnostics=diagnostics,
        policy=policy,
    )


def check_aa_determinism(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    *,
    max_examples: int = 5,
) -> Dict[str, Any]:
    """Verify two replay runs are byte-for-byte identical on every field except `decode_ms`."""
    strip = lambda r: {k: v for k, v in r.items() if k != "decode_ms"}
    examples: List[Dict[str, Any]] = []
    mismatches = abs(len(rows_a) - len(rows_b))
    for a, b in zip(rows_a, rows_b):
        sa, sb = strip(a), strip(b)
        if sa != sb:
            mismatches += 1
            if len(examples) < max_examples:
                diff_keys = sorted(k for k in (sa.keys() | sb.keys()) if sa.get(k) != sb.get(k))
                examples.append({
                    "doc_id": a.get("doc_id"),
                    "clause_index": a.get("clause_index"),
                    "diff_keys": diff_keys,
                    "run_a": {k: sa.get(k) for k in diff_keys},
                    "run_b": {k: sb.get(k) for k in diff_keys},
                })
    return {
        "identical": mismatches == 0 and len(rows_a) == len(rows_b),
        "total_clauses": max(len(rows_a), len(rows_b)),
        "mismatched_clauses": mismatches,
        "examples": examples,
    }


def _append_asset_args(cmd: List[str], config: RunnerConfig) -> None:
    if config.models_dir is not None:
        cmd.extend(["--models-dir", str(config.models_dir)])
    if config.hotwords is not None and config.hotwords.is_file():
        cmd.extend(["--hotwords", str(config.hotwords)])
    if config.workspace_noise is not None and config.workspace_noise.is_file():
        cmd.extend(["--workspace-noise", str(config.workspace_noise), "--noise-mode", config.noise_mode])
    if config.strict_assets and config.models_dir is not None:
        cmd.append("--strict-assets")
    if config.sealed:
        cmd.append("--sealed")


def build_streaming_bench_command(
    config: RunnerConfig,
    dataset_path: Path,
    out_jsonl: Path,
    summary_json: Path,
) -> List[str]:
    """Build a single-process `mixed-bench --mode streaming` command."""
    cmd = [
        str(config.bench_bin),
        "--mode", "streaming",
        "--lexicon-bin", str(config.lexicon_bin),
        "--scheme", str(config.scheme),
        "--dataset", str(dataset_path),
        "--output", str(out_jsonl),
        "--summary-json", str(summary_json),
    ]
    _append_asset_args(cmd, config)
    return cmd


def prepare_streaming_slice_jsonl(
    dataset_path: Path,
    out_path: Path,
    max_clauses: int = DEFAULT_DIAGNOSTIC_CLAUSES,
) -> int:
    """Deterministically flatten up to `max_clauses` from a document JSONL into `BenchInputCase` rows."""
    docs = load_jsonl(dataset_path)
    lines: List[str] = []
    limit = max(0, int(max_clauses))
    for doc in docs:
        if len(lines) >= limit:
            break
        doc_id = str(doc.get("doc_id") or "")
        app_prior = doc.get("app_prior") or "balanced"
        setup = doc.get("setup") or {}
        running_ctx = str(doc.get("preceding_context") or "")
        for idx, clause in enumerate(doc.get("clauses") or []):
            if len(lines) >= limit:
                break
            expected = str(clause.get("expected") or "")
            raw_code = str(clause.get("raw_code") or "")
            if not expected or not raw_code:
                continue
            item: Dict[str, Any] = {
                "id": f"{doc_id}#{idx}",
                "category": clause.get("category") or "uncategorized",
                "context": running_ctx,
                "raw_code": raw_code,
                "expected": expected,
                "app_prior": app_prior,
            }
            if setup.get("topic_history"):
                item["topic_history"] = setup["topic_history"]
            if setup.get("prior_user_selection"):
                item["prior_user_selection"] = setup["prior_user_selection"]
            lines.append(json.dumps(item, ensure_ascii=False))
            running_ctx = f"{running_ctx}{expected}"
    out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return len(lines)


def run_streaming_diagnostic(
    dataset_path: Path,
    config: RunnerConfig,
    *,
    max_clauses: int = DEFAULT_DIAGNOSTIC_CLAUSES,
) -> Dict[str, Any]:
    """Run the diagnostic-only streaming slice in a single process (avoids ANE contention)."""
    for label, path in (
        ("bench_bin", config.bench_bin),
        ("lexicon_bin", config.lexicon_bin),
        ("scheme", config.scheme),
        ("dataset", dataset_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if config.models_dir is not None and not config.models_dir.is_dir():
        raise FileNotFoundError(f"models_dir not found: {config.models_dir}")

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mixed_eval_stream_") as tmp:
        work_dir = Path(tmp)
        slice_jsonl = work_dir / "streaming_slice.jsonl"
        count = prepare_streaming_slice_jsonl(dataset_path, slice_jsonl, max_clauses=max_clauses)
        if count == 0:
            return {
                "name": "streaming",
                "gated": False,
                "skipped": True,
                "reason": "no clauses available for streaming diagnostic slice",
            }
        out_jsonl = work_dir / "streaming_out.jsonl"
        summary_json = work_dir / "streaming_summary.json"
        single_cfg = replace(config, workers=1)
        cmd = build_streaming_bench_command(single_cfg, slice_jsonl, out_jsonl, summary_json)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode != 0:
            tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
            raise RuntimeError(f"mixed-bench streaming diagnostic failed (exit {proc.returncode}):\n{tail}")
        s = json.loads(summary_json.read_text(encoding="utf-8"))

    return {
        "name": "streaming",
        "gated": False,
        "skipped": False,
        "workers": 1,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "total_cases": int(s.get("total_cases", 0)),
        "total_keystrokes": int(s.get("total_keystrokes", 0)),
        "flicker_rate": float(s.get("flicker_rate", 0.0)),
        "harmful_flicker_rate": float(s.get("harmful_flicker_rate", 0.0)),
        "distance_weighted_flicker": float(s.get("distance_weighted_flicker", 0.0)),
        "prefix_stability": float(s.get("prefix_stability", 0.0)),
        "even_to_odd_stability": float(s.get("even_to_odd_stability", 0.0)),
        "candidate_monotonicity": float(s.get("candidate_monotonicity", 0.0)),
        "preedit_fidelity": float(s.get("preedit_fidelity", 0.0)),
        "keystroke_p50_ms": float(s.get("keystroke_p50_ms", 0.0)),
        "keystroke_p95_ms": float(s.get("keystroke_p95_ms", 0.0)),
        "keystroke_p99_ms": float(s.get("keystroke_p99_ms", 0.0)),
        "worst_flickers": s.get("worst_flickers") or [],
    }


def prepare_fluency_slice_jsonl(
    fluency_path: Path,
    out_path: Path,
    *,
    max_clauses: int = DEFAULT_DIAGNOSTIC_CLAUSES,
    seed: int = DEFAULT_SEED,
) -> int:
    """Deterministically sample a stratified fluency slice in document JSONL format."""
    raw_rows = load_jsonl(fluency_path)
    docs = legacy_rows_to_documents(raw_rows, fluency_path.name, "fluency")
    selected = stratified_select(docs, max(0, int(max_clauses)), seed=seed, slice_shares={"fluency": 1.0})
    write_jsonl(out_path, selected)
    return sum(len(d.clauses) for d in selected)


def run_fluency_diagnostic(
    fluency_path: Path,
    config: RunnerConfig,
    *,
    max_clauses: int = DEFAULT_DIAGNOSTIC_CLAUSES,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run the diagnostic-only fluency / typo-tolerance slice via `mixed-bench --mode replay`."""
    if not fluency_path.is_file():
        return {
            "name": "fluency",
            "gated": False,
            "skipped": True,
            "reason": f"dataset not found: {fluency_path}",
        }

    from .report import summarize_rows  # local import avoids module cycle

    with tempfile.TemporaryDirectory(prefix="mixed_eval_fluency_") as tmp:
        slice_jsonl = Path(tmp) / "fluency_slice.jsonl"
        count = prepare_fluency_slice_jsonl(fluency_path, slice_jsonl, max_clauses=max_clauses, seed=seed)
        if count == 0:
            return {
                "name": "fluency",
                "gated": False,
                "skipped": True,
                "reason": f"no clauses sampled from {fluency_path}",
            }
        result = run_replay(slice_jsonl, replace(config, workers=1))

    summary = summarize_rows(result.rows)
    by_category: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in result.rows:
        grouped.setdefault(row.get("category") or "uncategorized", []).append(row)
    for cat in sorted(grouped):
        cat_rows = grouped[cat]
        cat_chars = sum(int(r["target_chars"]) for r in cat_rows)
        cat_extra = sum(int(r["extra_actions"]) for r in cat_rows)
        cat_top1 = sum(1 for r in cat_rows if r["outcome"] == "one_shot_top1")
        cat_unr = sum(1 for r in cat_rows if r["outcome"] == "unreachable")
        by_category[cat] = {
            "clauses": len(cat_rows),
            "ea_per_100c": round(100.0 * cat_extra / cat_chars, 4) if cat_chars else 0.0,
            "one_shot_top1_rate": round(cat_top1 / len(cat_rows), 4) if cat_rows else 0.0,
            "unreachable_rate": round(cat_unr / len(cat_rows), 4) if cat_rows else 0.0,
        }

    return {
        "name": "fluency",
        "gated": False,
        "skipped": False,
        "workers": 1,
        "wall_seconds": result.wall_seconds,
        "source": str(fluency_path),
        "clauses": summary["clauses"],
        "target_chars": summary["target_chars"],
        "ea_per_100c": summary["ea_per_100c"],
        "one_shot_top1_rate": summary["one_shot_top1_rate"],
        "first_page_rate": summary["first_page_rate"],
        "unreachable_rate": summary["unreachable_rate"],
        "cn_targets": summary["cn_targets"],
        "cn_hijack_fp": summary["cn_hijack_fp"],
        "categories": by_category,
    }
