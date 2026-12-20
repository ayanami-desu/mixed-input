"""Subprocess runners for mixed-bench and Rime baselines, plus wild streaming selection."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .models import (
    DEFAULT_MODELS_DIR,
    StaticSystemMetrics,
    compute_static_from_predictions,
    load_jsonl,
)


def inspect_supported_flags(binary: Path) -> Set[str]:
    proc = subprocess.run(
        [str(binary), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", proc.stdout or ""))


def run_mixed_bench(
    binary: Path,
    supported_flags: Set[str],
    mode: str,
    dataset_path: Path,
    lexicon_bin_path: Path,
    scheme_path: Path,
    hotwords_path: Optional[Path],
    noise_path: Optional[Path],
    noise_mode: str,
    extra_args: Sequence[str],
    out_jsonl: Optional[Path],
    summary_json: Optional[Path],
    models_dir: Optional[Path] = DEFAULT_MODELS_DIR,
    use_neural: bool = True,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    cmd: List[str] = [str(binary), "--mode", mode]

    if mode != "formatting":
        if "--lexicon-bin" not in extra_args:
            cmd.extend(["--lexicon-bin", str(lexicon_bin_path)])
        cmd.extend(["--scheme", str(scheme_path)])
    cmd.extend(["--dataset", str(dataset_path)])

    if mode != "formatting":
        if hotwords_path and hotwords_path.exists() and "--hotwords" in supported_flags:
            cmd.extend(["--hotwords", str(hotwords_path)])
        if use_neural and "--models-dir" not in extra_args:
            if models_dir is None or not models_dir.exists():
                raise FileNotFoundError(
                    f"Neural models directory not found: {models_dir}. "
                    "Pass use_neural=False (or --no-neural) to run LexiconEngine."
                )
            if "--models-dir" in supported_flags:
                cmd.extend(["--models-dir", str(models_dir)])
        if noise_path and noise_path.exists() and "--workspace-noise" in supported_flags:
            cmd.extend(["--workspace-noise", str(noise_path)])
            if "--noise-mode" in supported_flags:
                cmd.extend(["--noise-mode", noise_mode])

    for tok in extra_args:
        if not tok.startswith("--") or tok in supported_flags:
            cmd.append(tok)

    if out_jsonl is not None and "--output" in supported_flags:
        cmd.extend(["--output", str(out_jsonl)])
    if summary_json is not None and "--summary-json" in supported_flags:
        cmd.extend(["--summary-json", str(summary_json)])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    rows = load_jsonl(out_jsonl) if (out_jsonl and out_jsonl.exists()) else None
    summary = json.loads(summary_json.read_text(encoding="utf-8")) if (summary_json and summary_json.exists()) else None
    return rows, summary


def try_run_rime_static(
    system_name: str,
    rime_bin: Path,
    rime_shared: Path,
    rime_user: Path,
    oracle_script: Path,
    lexicon_bin_path: Path,
    dataset_name: str,
    dataset_path: Path,
    cases: Sequence[Dict[str, Any]],
    sequential: bool,
    work_dir: Path,
) -> StaticSystemMetrics:
    if not rime_bin.exists():
        return StaticSystemMetrics(
            system=system_name,
            dataset=dataset_name,
            total=len(cases),
            top1=0,
            top5=0,
            cn_target_total=0,
            cn_hijack_fp=0,
            p50_ms=0.0,
            p95_ms=0.0,
            skipped_reason=f"missing binary ({rime_bin})",
        )
    if not rime_shared.exists():
        return StaticSystemMetrics(
            system=system_name,
            dataset=dataset_name,
            total=len(cases),
            top1=0,
            top5=0,
            cn_target_total=0,
            cn_hijack_fp=0,
            p50_ms=0.0,
            p95_ms=0.0,
            skipped_reason=f"missing rime shared dir ({rime_shared})",
        )
    rime_user.mkdir(parents=True, exist_ok=True)

    safe_ds = re.sub(r"[^a-zA-Z0-9_.-]+", "_", dataset_name)
    target_dataset = dataset_path
    mode_arg = "single"
    if sequential:
        if not oracle_script.exists():
            return StaticSystemMetrics(
                system=system_name,
                dataset=dataset_name,
                total=len(cases),
                top1=0,
                top5=0,
                cn_target_total=0,
                cn_hijack_fp=0,
                p50_ms=0.0,
                p95_ms=0.0,
                skipped_reason=f"missing oracle script ({oracle_script})",
            )
        oracle_ds = work_dir / f"oracle_{safe_ds}.jsonl"
        oproc = subprocess.run(
            [
                sys.executable,
                str(oracle_script),
                "--lexicon-bin",
                str(lexicon_bin_path),
                "--input",
                str(dataset_path),
                "--output",
                str(oracle_ds),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if oproc.returncode != 0 or not oracle_ds.exists():
            err = (oproc.stderr or oproc.stdout or "").strip().splitlines()
            reason = err[-1] if err else f"exit={oproc.returncode}"
            return StaticSystemMetrics(
                system=system_name,
                dataset=dataset_name,
                total=len(cases),
                top1=0,
                top5=0,
                cn_target_total=0,
                cn_hijack_fp=0,
                p50_ms=0.0,
                p95_ms=0.0,
                skipped_reason=f"make_oracle failed ({reason})",
            )
        target_dataset = oracle_ds
        mode_arg = "sequential"

    out_jsonl = work_dir / f"rime_{mode_arg}_{safe_ds}.jsonl"
    sum_json_p = work_dir / f"rime_{mode_arg}_{safe_ds}_summary.json"
    cmd = [
        str(rime_bin),
        "--shared",
        str(rime_shared),
        "--user",
        str(rime_user),
        "--dataset",
        str(target_dataset),
        "--mode",
        mode_arg,
        "--output",
        str(out_jsonl),
        "--summary-json",
        str(sum_json_p),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0 or not out_jsonl.exists():
        return StaticSystemMetrics(
            system=system_name,
            dataset=dataset_name,
            total=len(cases),
            top1=0,
            top5=0,
            cn_target_total=0,
            cn_hijack_fp=0,
            p50_ms=0.0,
            p95_ms=0.0,
            skipped_reason=f"rime_eval failed (exit={proc.returncode})",
        )

    preds_by_id = {str(r["id"]): r for r in load_jsonl(out_jsonl)}
    sum_json = json.loads(sum_json_p.read_text(encoding="utf-8")) if sum_json_p.exists() else None
    return compute_static_from_predictions(system_name, dataset_name, cases, preds_by_id, sum_json)


def try_run_rime_streaming(
    rime_bin: Path,
    rime_shared: Path,
    rime_user: Path,
    dataset_path: Path,
    work_dir: Path,
    tag: str = "streaming",
) -> Optional[Dict[str, Any]]:
    if not rime_bin.exists() or not rime_shared.exists():
        return None
    rime_user.mkdir(parents=True, exist_ok=True)
    out_jsonl = work_dir / f"rime_{tag}.jsonl"
    sum_json_p = work_dir / f"rime_{tag}_summary.json"
    cmd = [
        str(rime_bin),
        "--shared",
        str(rime_shared),
        "--user",
        str(rime_user),
        "--dataset",
        str(dataset_path),
        "--mode",
        "streaming",
        "--output",
        str(out_jsonl),
        "--summary-json",
        str(sum_json_p),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0 or not sum_json_p.exists():
        return None
    return json.loads(sum_json_p.read_text(encoding="utf-8"))


def select_wild_streaming_cases(
    cases: Sequence[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """Deterministically pick up to `limit` stratified, longest-clause cases."""
    if limit <= 0 or not cases:
        return []
    if len(cases) <= limit:
        return list(cases)

    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for case in cases:
        cat = str(case.get("category") or "uncategorized")
        by_cat.setdefault(cat, []).append(case)

    cats = sorted(by_cat.keys())
    for cat in cats:
        by_cat[cat].sort(
            key=lambda c: (-len(str(c.get("raw_code", ""))), str(c.get("id", "")))
        )

    total = len(cases)
    exact_shares = {c: limit * len(by_cat[c]) / total for c in cats}
    quotas = {c: int(exact_shares[c]) for c in cats}

    if limit >= len(cats):
        for c in cats:
            if quotas[c] == 0 and by_cat[c]:
                quotas[c] = 1
        while sum(quotas.values()) > limit:
            reducible = [c for c in cats if quotas[c] > 1]
            if not reducible:
                break
            victim = max(reducible, key=lambda c: (quotas[c] - exact_shares[c], c))
            quotas[victim] -= 1

    rem = limit - sum(quotas.values())
    if rem > 0:
        order = sorted(
            cats,
            key=lambda c: (-(exact_shares[c] - quotas[c]), c),
        )
        for c in order:
            if rem <= 0:
                break
            if quotas[c] < len(by_cat[c]):
                quotas[c] += 1
                rem -= 1

    selected: List[Dict[str, Any]] = []
    for c in cats:
        selected.extend(by_cat[c][: quotas[c]])
    return selected


def capture_engine_rss_mb(process_name: str = "MixedInputEngine") -> Optional[float]:
    """Capture live MixedInputEngine RSS memory in MB via pgrep + ps, or None if not running."""
    pids: List[int] = []
    ignored_pids = {os.getpid(), os.getppid()}
    for pgrep_cmd in (["pgrep", "-x", process_name], ["pgrep", "-f", process_name]):
        try:
            proc = subprocess.run(
                pgrep_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode == 0 and proc.stdout:
            for line in proc.stdout.splitlines():
                tok = line.strip()
                if tok.isdigit():
                    pid = int(tok)
                    if pid > 0 and pid not in ignored_pids:
                        pids.append(pid)
            if pids:
                break

    if not pids:
        return None

    rss_kb_values: List[int] = []
    for pid in pids:
        try:
            ps_proc = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(pid)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if ps_proc.returncode != 0 or not ps_proc.stdout:
            continue
        for line in ps_proc.stdout.splitlines():
            tok = line.strip()
            if tok.isdigit():
                val = int(tok)
                if val > 0:
                    rss_kb_values.append(val)

    if not rss_kb_values:
        return None
    return round(max(rss_kb_values) / 1024.0, 2)
