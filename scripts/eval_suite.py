#!/usr/bin/env python3
"""Unified 5-Dimension Hard-Standard Evaluator & Multi-Baseline Scorecard for MixedInput.

Evaluates up to 5 systems side-by-side:
  1. Rime Single-Shot       (optional: ml/build/rime_eval --mode single)
  2. Rime Oracle-Seg        (optional: ml/tools/make_oracle.py + rime_eval --mode sequential)
  3. MixedInput V1          (optional: /Users/hzx/Documents/mixed-input/.../mixed-bench)
  4. MixedInput V2 (No-Fuzzy)
  5. MixedInput V2 (Full)

Dimensions:
  1. Static Decoding (Top-1, Top-5, KSPC, PrefixReach@7, CN-Hijack FPR) across
     benchmark_all, benchmark_heldout, benchmark_real_pain
  2. Streaming Keystroke Replay (Preedit Fidelity, Prefix Stability, Even->Odd Stability,
     Candidate Monotonicity, Keystroke P50/P95/P99)
  3. Error Tolerance vs False Correction (benchmark_fluency_v2 vs benchmark_all delta
     between V2 No-Fuzzy and V2 Full)
  4. Stateful Multi-Turn Sessions (benchmark_sessions.jsonl)
  5. Deterministic Formatting/Punctuation (benchmark_formatting.jsonl)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

V2_ROOT = Path(__file__).resolve().parent.parent
V1_ROOT = Path("/Users/hzx/Documents/mixed-input-v1")

DEFAULT_RIME_BIN = V2_ROOT / "ml" / "build" / "rime_eval"
DEFAULT_ORACLE_SCRIPT = V2_ROOT / "ml" / "tools" / "make_oracle.py"
DEFAULT_RIME_SHARED = V2_ROOT / "ml" / "build" / "rime-ice"
DEFAULT_RIME_USER = Path("/tmp/rime-eval-user")

DEFAULT_V1_BIN = V1_ROOT / "macos" / ".build" / "release" / "mixed-bench"
DEFAULT_V2_BIN = V2_ROOT / "macos" / ".build" / "release" / "mixed-bench"

DEFAULT_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_DB = DEFAULT_APP_SUPPORT / "lexicon.sqlite"
DEFAULT_LEXICON_BIN = DEFAULT_APP_SUPPORT / "lexicon.bin"
DEFAULT_GRAM = DEFAULT_APP_SUPPORT / "zh-hans-t-essay-bgw-compact.gram"
DEFAULT_CHAR_GRAM = DEFAULT_APP_SUPPORT / "zh-hans-t-essay-bgc-compact.gram"
DEFAULT_NEURAL_LM = DEFAULT_APP_SUPPORT / "models" / "neural_lm.mlmodelc"
DEFAULT_SCHEME = V2_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = V2_ROOT / "config" / "user_hotwords.example.yaml"
DEFAULT_NOISE = V2_ROOT / "ml" / "data" / "workspace_noise_500.txt"

DEFAULT_STATIC_DATASETS: List[Tuple[str, Path]] = [
    ("benchmark_all", V2_ROOT / "ml" / "data" / "benchmark_all.jsonl"),
    ("benchmark_heldout", V2_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"),
    ("benchmark_real_pain", V2_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl"),
]
DEFAULT_FLUENCY_DATASET = V2_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl"
DEFAULT_STREAMING_DATASET = V2_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"
DEFAULT_SESSIONS_DATASET = V2_ROOT / "ml" / "data" / "benchmark_sessions.jsonl"
DEFAULT_FORMATTING_DATASET = V2_ROOT / "ml" / "data" / "benchmark_formatting.jsonl"


@dataclass(frozen=True)
class StaticSystemMetrics:
    system: str
    dataset: str
    total: int
    top1: int
    top5: int
    cn_target_total: int
    cn_hijack_fp: int
    p50_ms: float
    p95_ms: float
    kspc: Optional[float] = None
    prefix_reach_hits: Optional[int] = None
    prefix_reach_total: Optional[int] = None
    by_category: Dict[str, Dict[str, int]] = field(default_factory=dict)
    predictions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    skipped_reason: Optional[str] = None

    @property
    def top1_pct(self) -> float:
        return (self.top1 * 100.0 / self.total) if self.total else 0.0

    @property
    def top5_pct(self) -> float:
        return (self.top5 * 100.0 / self.total) if self.total else 0.0

    @property
    def fpr_pct(self) -> float:
        return (self.cn_hijack_fp * 100.0 / self.cn_target_total) if self.cn_target_total else 0.0

    @property
    def prefix_reach_pct(self) -> Optional[float]:
        if self.prefix_reach_hits is None or not self.prefix_reach_total:
            return None
        return self.prefix_reach_hits * 100.0 / self.prefix_reach_total


@dataclass(frozen=True)
class GateResult:
    name: str
    rule: str
    actual: str
    passed: bool


def contains_ascii_letter(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def inspect_supported_flags(binary: Path) -> Set[str]:
    proc = subprocess.run(
        [str(binary), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", proc.stdout or ""))


def pct_str(hits: int, total: int) -> str:
    if total == 0:
        return "0/0 (N/A)"
    return f"{hits}/{total} ({hits * 100.0 / total:.1f}%)"


def pct_val(rate: Optional[float]) -> str:
    if rate is None:
        return "N/A"
    return f"{rate * 100.0:.2f}%"


def esc_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def compute_static_from_predictions(
    system: str,
    dataset_name: str,
    cases: Sequence[Dict[str, Any]],
    preds_by_id: Dict[str, Dict[str, Any]],
    summary_json: Optional[Dict[str, Any]] = None,
) -> StaticSystemMetrics:
    total = 0
    top1 = 0
    top5 = 0
    cn_target_total = 0
    cn_hijack_fp = 0
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, int]] = {}

    for case in cases:
        cid = str(case["id"])
        cat = str(case.get("category") or "uncategorized")
        expected = str(case["expected"])
        pred_row = preds_by_id.get(cid)
        pred_text = str(pred_row.get("predicted", "")) if pred_row else ""
        top_cands = [str(x) for x in pred_row.get("top_candidates", [])] if pred_row else []
        if pred_row and "exact" in pred_row:
            is_exact = bool(pred_row["exact"])
        else:
            is_exact = pred_text == expected
        in_top5 = expected in top_cands[:5]
        is_pure_cn = not contains_ascii_letter(expected)
        is_fp = is_pure_cn and contains_ascii_letter(pred_text)

        if pred_row and "latency_ms" in pred_row:
            latencies.append(float(pred_row["latency_ms"]))

        total += 1
        top1 += int(is_exact)
        top5 += int(in_top5)
        if is_pure_cn:
            cn_target_total += 1
            cn_hijack_fp += int(is_fp)

        b = by_cat.setdefault(
            cat,
            {"total": 0, "top1": 0, "top5": 0, "cn_total": 0, "cn_fp": 0},
        )
        b["total"] += 1
        b["top1"] += int(is_exact)
        b["top5"] += int(in_top5)
        if is_pure_cn:
            b["cn_total"] += 1
            b["cn_fp"] += int(is_fp)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    kspc: Optional[float] = None
    pr_hits: Optional[int] = None
    pr_total: Optional[int] = None
    if summary_json:
        if "kspc" in summary_json:
            kspc = float(summary_json["kspc"])
        if "prefix_reach_hits" in summary_json and "prefix_reach_total" in summary_json:
            pr_hits = int(summary_json["prefix_reach_hits"])
            pr_total = int(summary_json["prefix_reach_total"])
        if "p50_ms" in summary_json:
            p50 = float(summary_json["p50_ms"])
        if "p95_ms" in summary_json:
            p95 = float(summary_json["p95_ms"])

    return StaticSystemMetrics(
        system=system,
        dataset=dataset_name,
        total=total,
        top1=top1,
        top5=top5,
        cn_target_total=cn_target_total,
        cn_hijack_fp=cn_hijack_fp,
        p50_ms=p50,
        p95_ms=p95,
        kspc=kspc,
        prefix_reach_hits=pr_hits,
        prefix_reach_total=pr_total,
        by_category=by_cat,
        predictions=preds_by_id,
    )


def run_mixed_bench(
    binary: Path,
    supported_flags: Set[str],
    mode: str,
    dataset_path: Path,
    db_path: Path,
    scheme_path: Path,
    hotwords_path: Optional[Path],
    gram_path: Optional[Path],
    noise_path: Optional[Path],
    noise_mode: str,
    extra_args: Sequence[str],
    out_jsonl: Optional[Path],
    summary_json: Optional[Path],
    lexicon_bin_path: Optional[Path] = None,
    use_neural_lm: bool = True,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    cmd: List[str] = [str(binary)]
    if "--mode" in supported_flags:
        cmd.extend(["--mode", mode])
    elif mode != "static":
        raise RuntimeError(f"Binary {binary} does not support --mode {mode}")

    if mode != "formatting":
        if (
            lexicon_bin_path
            and lexicon_bin_path.exists()
            and "--lexicon-bin" in supported_flags
            and "--lexicon-bin" not in extra_args
        ):
            cmd.extend(["--lexicon-bin", str(lexicon_bin_path)])
        if "--db" in supported_flags and db_path.exists():
            cmd.extend(["--db", str(db_path)])
    if "--scheme" in supported_flags and mode != "formatting":
        cmd.extend(["--scheme", str(scheme_path)])
    cmd.extend(["--dataset", str(dataset_path)])

    if mode != "formatting":
        if hotwords_path and hotwords_path.exists() and "--hotwords" in supported_flags:
            cmd.extend(["--hotwords", str(hotwords_path)])
        if gram_path and gram_path.exists() and "--gram" in supported_flags:
            cmd.extend(["--gram", str(gram_path)])
            char_gram_candidate = gram_path.parent / "zh-hans-t-essay-bgc-compact.gram"
            if (
                "bgc" not in gram_path.name.lower()
                and char_gram_candidate.exists()
                and "--char-gram" in supported_flags
                and "--char-gram" not in extra_args
            ):
                cmd.extend(["--char-gram", str(char_gram_candidate)])
        if (
            use_neural_lm
            and DEFAULT_NEURAL_LM.exists()
            and "--neural-lm" in supported_flags
            and "--neural-lm" not in extra_args
            and "--no-neural-lm" not in extra_args
        ):
            cmd.extend(["--neural-lm", str(DEFAULT_NEURAL_LM)])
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
    db_path: Path,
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
        oracle_ds = work_dir / f"oracle_{dataset_name}.jsonl"
        oproc = subprocess.run(
            [
                sys.executable,
                str(oracle_script),
                "--db",
                str(db_path),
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

    out_jsonl = work_dir / f"rime_{mode_arg}_{dataset_name}.jsonl"
    sum_json_p = work_dir / f"rime_{mode_arg}_{dataset_name}_summary.json"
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
) -> Optional[Dict[str, Any]]:
    if not rime_bin.exists() or not rime_shared.exists():
        return None
    rime_user.mkdir(parents=True, exist_ok=True)
    out_jsonl = work_dir / "rime_streaming.jsonl"
    sum_json_p = work_dir / "rime_streaming_summary.json"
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


def resolve_lexicon_bin_path(
    lexicon_bin_arg: Optional[Path],
    db_path: Path,
    db_only: bool,
) -> Optional[Path]:
    if db_only:
        return None
    if lexicon_bin_arg is not None:
        return lexicon_bin_arg
    candidate = db_path.parent / "lexicon.bin"
    return candidate if candidate.exists() else None


def _streaming_latency_ms(summary: Dict[str, Any]) -> Tuple[float, float, float]:
    p50 = (
        float(summary["keystroke_p50_us"]) / 1000.0
        if "keystroke_p50_us" in summary
        else float(summary.get("keystroke_p50_ms", 0.0))
    )
    p95 = (
        float(summary["keystroke_p95_us"]) / 1000.0
        if "keystroke_p95_us" in summary
        else float(summary.get("keystroke_p95_ms", 0.0))
    )
    p99 = (
        float(summary["keystroke_p99_us"]) / 1000.0
        if "keystroke_p99_us" in summary
        else float(summary.get("keystroke_p99_ms", 0.0))
    )
    return p50, p95, p99


def evaluate_gates(
    heldout_v2: Optional[StaticSystemMetrics],
    streaming_v2: Optional[Dict[str, Any]],
    session_v2: Optional[Dict[str, Any]],
    formatting_v2: Optional[Dict[str, Any]],
    enforce_statistical_latency_gate: bool = False,
) -> List[GateResult]:
    gates: List[GateResult] = []

    if streaming_v2 is not None:
        fid_hits = int(streaming_v2.get("preedit_fidelity_hits", 0))
        tot_ks = int(streaming_v2.get("total_keystrokes", 0))
        fid = float(streaming_v2.get("preedit_fidelity", 0.0))
        gates.append(
            GateResult(
                name="Preedit Fidelity",
                rule="== 100.0%",
                actual=f"{fid * 100.0:.2f}% ({fid_hits}/{tot_ks})",
                passed=(tot_ks > 0 and fid_hits == tot_ks),
            )
        )
        mono_hits = int(streaming_v2.get("monotonic_hits", 0))
        mono = float(streaming_v2.get("candidate_monotonicity", 0.0))
        gates.append(
            GateResult(
                name="Candidate Monotonicity",
                rule="== 100.0%",
                actual=f"{mono * 100.0:.2f}% ({mono_hits}/{tot_ks})",
                passed=(tot_ks > 0 and mono_hits == tot_ks),
            )
        )
        ks_p50, ks_p95, ks_p99 = _streaming_latency_ms(streaming_v2)
        gates.append(
            GateResult(
                name="Per-Keystroke Latency P95",
                rule="<= 8.00 ms",
                actual=f"{ks_p95:.3f} ms ({ks_p95 * 1000.0:.1f} us)",
                passed=(ks_p95 <= 8.0),
            )
        )
        if enforce_statistical_latency_gate:
            gates.append(
                GateResult(
                    name="Streaming Latency (Statistical lexicon.bin)",
                    rule="P50 <= 0.10 ms (100 us) & P95 <= 0.25 ms (250 us)",
                    actual=(
                        f"P50={ks_p50:.3f} ms ({ks_p50 * 1000.0:.1f} us), "
                        f"P95={ks_p95:.3f} ms ({ks_p95 * 1000.0:.1f} us), "
                        f"P99={ks_p99:.3f} ms ({ks_p99 * 1000.0:.1f} us)"
                    ),
                    passed=(ks_p50 <= 0.10 + 1e-9 and ks_p95 <= 0.25 + 1e-9),
                )
            )
    else:
        gates.extend([
            GateResult("Preedit Fidelity", "== 100.0%", "N/A (not run)", False),
            GateResult("Candidate Monotonicity", "== 100.0%", "N/A (not run)", False),
            GateResult("Per-Keystroke Latency P95", "<= 8.00 ms", "N/A (not run)", False),
        ])
        if enforce_statistical_latency_gate:
            gates.append(
                GateResult(
                    name="Streaming Latency (Statistical lexicon.bin)",
                    rule="P50 <= 0.10 ms (100 us) & P95 <= 0.25 ms (250 us)",
                    actual="N/A (not run)",
                    passed=False,
                )
            )

    if heldout_v2 is not None and heldout_v2.skipped_reason is None:
        fpr_pct = heldout_v2.fpr_pct
        gates.append(
            GateResult(
                name="CN-Hijack FPR (heldout)",
                rule="<= 1.0%",
                actual=f"{fpr_pct:.1f}% ({heldout_v2.cn_hijack_fp}/{heldout_v2.cn_target_total})",
                passed=(fpr_pct <= 1.0 + 1e-9),
            )
        )
    else:
        gates.append(GateResult("CN-Hijack FPR (heldout)", "<= 1.0%", "N/A (not run)", False))

    if session_v2 is not None:
        s_pass = float(session_v2.get("pass_rate", 0.0))
        s_ok = int(session_v2.get("passed", 0))
        s_tot = int(session_v2.get("total", 0))
        gates.append(
            GateResult(
                name="Session Learning / Forgetting",
                rule=">= 95.0%",
                actual=f"{s_pass * 100.0:.1f}% ({s_ok}/{s_tot})",
                passed=(s_tot > 0 and s_pass >= 0.95 - 1e-9),
            )
        )
    else:
        gates.append(GateResult("Session Learning / Forgetting", ">= 95.0%", "N/A (not run)", False))

    if formatting_v2 is not None:
        f_pass = float(formatting_v2.get("pass_rate", 0.0))
        f_ok = int(formatting_v2.get("passed", 0))
        f_tot = int(formatting_v2.get("total", 0))
        gates.append(
            GateResult(
                name="Formatting Determinism",
                rule=">= 98.0%",
                actual=f"{f_pass * 100.0:.1f}% ({f_ok}/{f_tot})",
                passed=(f_tot > 0 and f_pass >= 0.98 - 1e-9),
            )
        )
    else:
        gates.append(GateResult("Formatting Determinism", ">= 98.0%", "N/A (not run)", False))

    return gates


def build_scorecard_markdown(
    gates: Sequence[GateResult],
    system_order: Sequence[str],
    static_results: Dict[str, Dict[str, StaticSystemMetrics]],
    skipped_baselines: Dict[str, str],
    streaming_results: Dict[str, Dict[str, Any]],
    fluency_no_fuzzy: Optional[StaticSystemMetrics],
    fluency_full: Optional[StaticSystemMetrics],
    all_no_fuzzy: Optional[StaticSystemMetrics],
    all_full: Optional[StaticSystemMetrics],
    all_cases: Sequence[Dict[str, Any]],
    session_summary: Optional[Dict[str, Any]],
    formatting_summary: Optional[Dict[str, Any]],
    noise_mode: str,
    lexicon_source: str = "SQLite",
    neural_lm_enabled: bool = False,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    passed_count = sum(1 for g in gates if g.passed)
    overall_badge = "PASS" if passed_count == len(gates) and gates else "FAIL"

    lines: List[str] = [
        "# MixedInput V2 — 5-Dimension Hard-Standard Scorecard",
        "",
        f"- Generated: `{now_str}`",
        f"- Lexicon mode: `{lexicon_source}`",
        f"- Neural LM: `{'enabled' if neural_lm_enabled else 'disabled'}`",
        f"- Noise mode: `{noise_mode}`",
        f"- Hard-Standard Gate Status: **{overall_badge}** (`{passed_count}/{len(gates)}` red-line gates passed)",
        "",
    ]

    if skipped_baselines:
        lines.append("### Optional Baselines Status")
        lines.append("")
        for sys_name, reason in skipped_baselines.items():
            lines.append(f"- `{sys_name}`: *(skipped — {reason})*")
        lines.append("")

    # Gate Table
    lines.extend([
        "## Hard-Standard Red-Line Gates (`MixedInput V2 (Full)`)",
        "",
        "| Gate | Threshold | Actual | Status |",
        "|---|---|---|---|",
    ])
    for g in gates:
        badge = "**PASS**" if g.passed else "**FAIL**"
        lines.append(f"| {g.name} | `{g.rule}` | {g.actual} | {badge} |")

    # Dimension 1
    lines.extend(["", "## Dimension 1 — Static Decoding Multi-Baseline Scorecard", ""])
    for ds_name, ds_results in static_results.items():
        lines.extend([
            f"### Dataset: `{ds_name}`",
            "",
            "| System | Top-1 | Top-5 | KSPC | PrefixReach@7 | CN-Hijack FPR | P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in system_order:
            m = ds_results.get(sys_name)
            if m is None:
                continue
            if m.skipped_reason:
                lines.append(f"| `{sys_name}` | *(skipped: {esc_md(m.skipped_reason)})* | - | - | - | - | - |")
                continue
            kspc_s = f"{m.kspc:.3f}" if m.kspc is not None else "N/A"
            pr_s = (
                pct_str(m.prefix_reach_hits, m.prefix_reach_total)
                if m.prefix_reach_hits is not None and m.prefix_reach_total is not None
                else "N/A"
            )
            fpr_s = pct_str(m.cn_hijack_fp, m.cn_target_total) if m.cn_target_total else "N/A"
            lines.append(
                f"| `{sys_name}` | {pct_str(m.top1, m.total)} | {pct_str(m.top5, m.total)} "
                f"| {kspc_s} | {pr_s} | {fpr_s} | {m.p50_ms:.3f} / {m.p95_ms:.3f} ms |"
            )
        lines.append("")

    # Dimension 2
    lines.extend(["## Dimension 2 — Streaming Keystroke Replay", ""])
    if streaming_results:
        lines.extend([
            "| System | Cases | Keystrokes | Preedit Fidelity | Prefix Stability | Even→Odd Stability | Monotonicity | KS P50 / P95 / P99 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in system_order:
            s = streaming_results.get(sys_name)
            if not s:
                continue
            p50, p95, p99 = _streaming_latency_ms(s)
            lines.append(
                f"| `{sys_name}` | {s.get('total_cases', 0)} | {s.get('total_keystrokes', 0)} "
                f"| {pct_val(s.get('preedit_fidelity'))} "
                f"| {pct_val(s.get('prefix_stability'))} "
                f"| {pct_val(s.get('even_to_odd_stability'))} "
                f"| {pct_val(s.get('candidate_monotonicity'))} "
                f"| {p50:.3f} / {p95:.3f} / {p99:.3f} ms ({p50 * 1000.0:.0f} / {p95 * 1000.0:.0f} / {p99 * 1000.0:.0f} us) |"
            )
        full_stream = streaming_results.get("MixedInput V2 (Full)")
        if full_stream and full_stream.get("worst_flickers"):
            lines.extend(["", "### Worst Streaming Flickers (`MixedInput V2 (Full)`)", ""])
            lines.extend([
                "| ID | Category | k | Prefix | Prev Top-1 | Curr Top-1 | Flickers |",
                "|---|---|---:|---|---|---|---:|",
            ])
            for ev in full_stream["worst_flickers"][:8]:
                lines.append(
                    f"| `{ev['id']}` | `{ev.get('category', '')}` | {ev['k']} | `{esc_md(ev['prefix'])}` "
                    f"| {esc_md(ev['prev_top1'])} | {esc_md(ev['curr_top1'])} | {ev['case_flickers']}/{ev['case_transitions']} |"
                )
    else:
        lines.append("*(No streaming results available)*")
    lines.append("")

    # Dimension 3
    lines.extend(["## Dimension 3 — Error Tolerance vs False Correction (`No-Fuzzy` vs `Full`)", ""])
    if fluency_no_fuzzy and fluency_full:
        lines.extend([
            "| Dataset | V2 (No-Fuzzy) Top-1 | V2 (Full) Top-1 | Δ Top-1 | No-Fuzzy CN-FPR | Full CN-FPR |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        delta_fl = fluency_full.top1_pct - fluency_no_fuzzy.top1_pct
        lines.append(
            f"| `benchmark_fluency_v2` | {pct_str(fluency_no_fuzzy.top1, fluency_no_fuzzy.total)} "
            f"| {pct_str(fluency_full.top1, fluency_full.total)} | {delta_fl:+.1f} pp "
            f"| {pct_str(fluency_no_fuzzy.cn_hijack_fp, fluency_no_fuzzy.cn_target_total)} "
            f"| {pct_str(fluency_full.cn_hijack_fp, fluency_full.cn_target_total)} |"
        )
        if all_no_fuzzy and all_full:
            delta_all = all_full.top1_pct - all_no_fuzzy.top1_pct
            lines.append(
                f"| `benchmark_all` (exact regression check) | {pct_str(all_no_fuzzy.top1, all_no_fuzzy.total)} "
                f"| {pct_str(all_full.top1, all_full.total)} | {delta_all:+.1f} pp "
                f"| {pct_str(all_no_fuzzy.cn_hijack_fp, all_no_fuzzy.cn_target_total)} "
                f"| {pct_str(all_full.cn_hijack_fp, all_full.cn_target_total)} |"
            )

        # Category breakdown on fluency_v2
        lines.extend(["", "### `benchmark_fluency_v2` Category Breakdown", ""])
        lines.extend([
            "| Category | N | No-Fuzzy Top-1 | Full Top-1 | Δ Top-1 | Full CN-FP |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        cats = sorted(set(fluency_no_fuzzy.by_category.keys()) | set(fluency_full.by_category.keys()))
        for cat in cats:
            c0 = fluency_no_fuzzy.by_category.get(cat, {"total": 0, "top1": 0, "top5": 0, "cn_total": 0, "cn_fp": 0})
            c1 = fluency_full.by_category.get(cat, {"total": 0, "top1": 0, "top5": 0, "cn_total": 0, "cn_fp": 0})
            n = c1["total"] or c0["total"]
            p0 = (c0["top1"] * 100.0 / c0["total"]) if c0["total"] else 0.0
            p1 = (c1["top1"] * 100.0 / c1["total"]) if c1["total"] else 0.0
            fp_s = f"{c1['cn_fp']}/{c1['cn_total']}" if c1["cn_total"] else "-"
            lines.append(
                f"| `{cat}` | {n} | {pct_str(c0['top1'], c0['total'])} | {pct_str(c1['top1'], c1['total'])} "
                f"| {p1 - p0:+.1f} pp | {fp_s} |"
            )

        # False-correction audit on benchmark_all
        if all_no_fuzzy and all_full:
            false_corrs = []
            gains = []
            for case in all_cases:
                cid = str(case["id"])
                p0 = all_no_fuzzy.predictions.get(cid)
                p1 = all_full.predictions.get(cid)
                if not p0 or not p1:
                    continue
                ex0 = bool(p0.get("exact", False))
                ex1 = bool(p1.get("exact", False))
                if ex0 and not ex1:
                    false_corrs.append((case, p0, p1))
                elif not ex0 and ex1:
                    gains.append((case, p0, p1))
            lines.extend([
                "",
                f"- `benchmark_all` False-Correction Delta (`exact -> wrong`): **{len(false_corrs)}** cases "
                f"(improvements `wrong -> exact`: **{len(gains)}** cases)",
            ])
            if false_corrs:
                lines.extend(["", "| ID | Raw Code | Expected | No-Fuzzy | Full (False Correction) |", "|---|---|---|---|---|"])
                for case, p0, p1 in false_corrs[:10]:
                    lines.append(
                        f"| `{case['id']}` | `{esc_md(str(case['raw_code']))}` | {esc_md(str(case['expected']))} "
                        f"| {esc_md(str(p0.get('predicted', '')))} | {esc_md(str(p1.get('predicted', '')))} |"
                    )
    else:
        lines.append("*(No fluency comparison results available)*")
    lines.append("")

    # Dimension 4
    lines.extend(["## Dimension 4 — Stateful Multi-Turn Sessions (`benchmark_sessions.jsonl`)", ""])
    if session_summary:
        lines.append(
            f"- Overall: **{session_summary.get('passed', 0)}/{session_summary.get('total', 0)}** "
            f"({session_summary.get('pass_rate', 0.0) * 100.0:.1f}%) | "
            f"Assertions: {session_summary.get('assertions_passed', 0)}/{session_summary.get('assertions_total', 0)}"
        )
        lines.append("")
        lines.extend(["| Category | Scenarios | Passed | Pass Rate |", "|---|---:|---:|---:|"])
        for cat, stats in sorted((session_summary.get("categories") or {}).items()):
            lines.append(
                f"| `{cat}` | {stats['total']} | {stats['passed']} | {stats['pass_rate'] * 100.0:.1f}% |"
            )
        failures = session_summary.get("failures") or []
        if failures:
            lines.extend(["", "### Session Failures", ""])
            for f in failures[:15]:
                lines.append(f"- `{f['id']}` (`{f['category']}`, step {f['step_index']}): {f['detail']}")
    else:
        lines.append("*(Session evaluation not run)*")
    lines.append("")

    # Dimension 5
    lines.extend(["## Dimension 5 — Deterministic Formatting & Punctuation (`benchmark_formatting.jsonl`)", ""])
    if formatting_summary:
        lines.append(
            f"- Overall: **{formatting_summary.get('passed', 0)}/{formatting_summary.get('total', 0)}** "
            f"({formatting_summary.get('pass_rate', 0.0) * 100.0:.1f}%)"
        )
        lines.append("")
        lines.extend(["| Category | Cases | Passed | Pass Rate |", "|---|---:|---:|---:|"])
        for cat, stats in sorted((formatting_summary.get("categories") or {}).items()):
            lines.append(
                f"| `{cat}` | {stats['total']} | {stats['passed']} | {stats['pass_rate'] * 100.0:.1f}% |"
            )
        failures = formatting_summary.get("failures") or []
        if failures:
            lines.extend(["", "### Formatting Failures", ""])
            for f in failures[:20]:
                lines.append(
                    f"- `{f['id']}` (`{f['category']}/{f['kind']}`): expected `{f['expected']}` got `{f['actual']}`"
                )
    else:
        lines.append("*(Formatting evaluation not run)*")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-Dimension Hard-Standard Evaluator & Multi-Baseline Scorecard."
    )
    parser.add_argument("--v2-bin", type=Path, default=DEFAULT_V2_BIN, help="Path to V2 mixed-bench binary")
    parser.add_argument("--v1-bin", type=Path, default=DEFAULT_V1_BIN, help="Path to V1 mixed-bench binary")
    parser.add_argument("--rime-bin", type=Path, default=DEFAULT_RIME_BIN, help="Path to rime_eval binary")
    parser.add_argument("--rime-shared", type=Path, default=DEFAULT_RIME_SHARED, help="Rime shared data dir")
    parser.add_argument("--rime-user", type=Path, default=DEFAULT_RIME_USER, help="Rime user data dir")
    parser.add_argument("--oracle-script", type=Path, default=DEFAULT_ORACLE_SCRIPT, help="Path to make_oracle.py")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to lexicon.sqlite")
    parser.add_argument(
        "--lexicon-bin",
        type=Path,
        default=None,
        help="Optional path to Spec A lexicon.bin (auto-detected alongside --db if present unless --db-only)",
    )
    parser.add_argument(
        "--db-only",
        action="store_true",
        help="Force SQLite --db mode and skip auto-detecting lexicon.bin alongside --db",
    )
    parser.add_argument(
        "--no-neural-lm",
        action="store_true",
        help="Disable CoreML Neural LM even if present in Application Support",
    )
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME, help="Path to xiaohe.json")
    parser.add_argument("--hotwords", type=Path, default=DEFAULT_HOTWORDS, help="Path to hotwords YAML")
    parser.add_argument("--gram", type=Path, default=DEFAULT_GRAM, help="Path to Rime .gram")
    parser.add_argument("--no-gram", action="store_true", help="Disable Rime .gram")
    parser.add_argument("--workspace-noise", type=Path, default=DEFAULT_NOISE, help="Path to workspace_noise_500.txt")
    parser.add_argument("--noise-mode", choices=["tiered", "naive"], default="tiered")
    parser.add_argument("--streaming-dataset", type=Path, default=DEFAULT_STREAMING_DATASET)
    parser.add_argument("--fluency-dataset", type=Path, default=DEFAULT_FLUENCY_DATASET)
    parser.add_argument("--sessions-dataset", type=Path, default=DEFAULT_SESSIONS_DATASET)
    parser.add_argument("--formatting-dataset", type=Path, default=DEFAULT_FORMATTING_DATASET)
    parser.add_argument(
        "--local-replay",
        type=Path,
        default=None,
        help="Optional local-only replay JSONL (e.g. ~/.config/mixed-input/personal_replay.jsonl); evaluated cold-start with user_freq stripped unless --keep-user-memory",
    )
    parser.add_argument(
        "--keep-user-memory",
        action="store_true",
        help="Keep user_freq/user_context_margin when evaluating --local-replay (default strips them to avoid memorization inflation)",
    )
    parser.add_argument("--skip-rime", action="store_true", help="Skip Rime baselines")
    parser.add_argument("--skip-v1", action="store_true", help="Skip MixedInput V1 baseline")
    parser.add_argument("--v2-only", action="store_true", help="Run only MixedInput V2 (No-Fuzzy & Full)")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any red-line gate fails")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Write Markdown scorecard to path")
    parser.add_argument("--json-output", type=Path, default=None, help="Write machine-readable scorecard JSON")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.v2_bin.exists():
        print(f"Error: V2 mixed-bench binary not found at {args.v2_bin}", file=sys.stderr)
        return 2
    if not args.db_only and args.lexicon_bin is not None and not args.lexicon_bin.exists():
        print(f"Error: lexicon binary not found at {args.lexicon_bin}", file=sys.stderr)
        return 2
    lexicon_bin_path = resolve_lexicon_bin_path(args.lexicon_bin, args.db, args.db_only)
    if lexicon_bin_path is None and not args.db.exists():
        print(f"Error: lexicon SQLite not found at {args.db}", file=sys.stderr)
        return 2
    if not args.scheme.exists():
        print(f"Error: Xiaohe scheme not found at {args.scheme}", file=sys.stderr)
        return 2

    gram_path: Optional[Path] = None if args.no_gram else (args.gram if args.gram.exists() else None)
    hotwords_path: Optional[Path] = args.hotwords if args.hotwords.exists() else None
    noise_path: Optional[Path] = args.workspace_noise if args.workspace_noise.exists() else None

    v2_flags = inspect_supported_flags(args.v2_bin)
    use_neural_lm = not args.no_neural_lm
    neural_lm_active = use_neural_lm and DEFAULT_NEURAL_LM.exists() and ("--neural-lm" in v2_flags)
    lexicon_bin_active = lexicon_bin_path is not None and ("--lexicon-bin" in v2_flags)
    enforce_statistical_latency_gate = lexicon_bin_active and (not neural_lm_active)
    v1_available = (not args.v2_only) and (not args.skip_v1) and args.v1_bin.exists()
    v1_flags = inspect_supported_flags(args.v1_bin) if v1_available else set()

    run_rime = (not args.v2_only) and (not args.skip_rime)
    rime_single_ok = run_rime and args.rime_bin.exists() and args.rime_shared.exists()

    skipped_baselines: Dict[str, str] = {}
    if not args.v2_only:
        if args.skip_rime:
            skipped_baselines["Rime Single-Shot"] = "disabled via --skip-rime"
            skipped_baselines["Rime Oracle-Seg"] = "disabled via --skip-rime"
        elif not args.rime_bin.exists():
            skipped_baselines["Rime Single-Shot"] = f"binary not found at {args.rime_bin}"
            skipped_baselines["Rime Oracle-Seg"] = f"binary not found at {args.rime_bin}"
        elif not args.rime_shared.exists():
            skipped_baselines["Rime Single-Shot"] = f"missing rime shared dir ({args.rime_shared})"
            skipped_baselines["Rime Oracle-Seg"] = f"missing rime shared dir ({args.rime_shared})"
        if args.skip_v1:
            skipped_baselines["MixedInput V1"] = "disabled via --skip-v1"
        elif not args.v1_bin.exists():
            skipped_baselines["MixedInput V1"] = f"binary not found at {args.v1_bin}"

    system_order = [
        "Rime Single-Shot",
        "Rime Oracle-Seg",
        "MixedInput V1",
        "MixedInput V2 (No-Fuzzy)",
        "MixedInput V2 (Full)",
    ]

    with tempfile.TemporaryDirectory(prefix="mixed_eval_suite_") as tmp_str:
        work_dir = Path(tmp_str)

        # Dimension 1: Static Decoding across benchmark_all, benchmark_heldout, benchmark_real_pain (+ optional local_replay)
        static_results: Dict[str, Dict[str, StaticSystemMetrics]] = {}
        all_cases_cache: List[Dict[str, Any]] = []

        static_datasets: List[Tuple[str, Path, Path]] = [
            (ds_name, ds_path, args.db) for ds_name, ds_path in DEFAULT_STATIC_DATASETS
        ]
        if args.local_replay is not None:
            if not args.local_replay.exists():
                print(f"Error: --local-replay dataset not found at {args.local_replay}", file=sys.stderr)
                return 2
            replay_db = args.db
            replay_label = "local_personal_replay (live-memory)"
            if not args.keep_user_memory and args.db.exists():
                replay_db = work_dir / "cold_start_lexicon.sqlite"
                shutil.copy2(args.db, replay_db)
                conn = sqlite3.connect(str(replay_db))
                try:
                    cur = conn.cursor()
                    tables = {
                        r[0]
                        for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    }
                    for tbl in ("user_freq", "user_context_margin"):
                        if tbl in tables:
                            cur.execute(f"DELETE FROM {tbl}")
                    conn.commit()
                finally:
                    conn.close()
                replay_label = "local_personal_replay (cold-start)"
            static_datasets.append((replay_label, args.local_replay, replay_db))

        for ds_name, ds_path, ds_db in static_datasets:
            if not ds_path.exists():
                continue
            cases = load_jsonl(ds_path)
            if ds_name == "benchmark_all":
                all_cases_cache = cases
            ds_map: Dict[str, StaticSystemMetrics] = {}

            if rime_single_ok:
                ds_map["Rime Single-Shot"] = try_run_rime_static(
                    "Rime Single-Shot",
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    args.oracle_script,
                    ds_db,
                    ds_name,
                    ds_path,
                    cases,
                    sequential=False,
                    work_dir=work_dir,
                )
                ds_map["Rime Oracle-Seg"] = try_run_rime_static(
                    "Rime Oracle-Seg",
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    args.oracle_script,
                    ds_db,
                    ds_name,
                    ds_path,
                    cases,
                    sequential=True,
                    work_dir=work_dir,
                )

            if v1_available:
                v1_out = work_dir / f"v1_{re.sub(r'[^a-zA-Z0-9_]+', '_', ds_name)}.jsonl"
                rows, _ = run_mixed_bench(
                    args.v1_bin,
                    v1_flags,
                    "static",
                    ds_path,
                    ds_db,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    [],
                    v1_out,
                    None,
                )
                preds = {str(r["id"]): r for r in (rows or [])}
                ds_map["MixedInput V1"] = compute_static_from_predictions("MixedInput V1", ds_name, cases, preds)

            safe_ds = re.sub(r"[^a-zA-Z0-9_]+", "_", ds_name)
            for sys_label, extra in [
                ("MixedInput V2 (No-Fuzzy)", ["--no-fuzzy"]),
                ("MixedInput V2 (Full)", []),
            ]:
                tag = "nofuzzy" if extra else "full"
                out_p = work_dir / f"v2_{tag}_{safe_ds}.jsonl"
                sum_p = work_dir / f"v2_{tag}_{safe_ds}_summary.json"
                rows, sum_json = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "static",
                    ds_path,
                    ds_db,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    out_p,
                    sum_p,
                    lexicon_bin_path=lexicon_bin_path,
                    use_neural_lm=use_neural_lm,
                )
                preds = {str(r["id"]): r for r in (rows or [])}
                ds_map[sys_label] = compute_static_from_predictions(sys_label, ds_name, cases, preds, sum_json)

            static_results[ds_name] = ds_map

        # Dimension 2: Streaming Keystroke Replay
        streaming_results: Dict[str, Dict[str, Any]] = {}
        if args.streaming_dataset.exists():
            if rime_single_ok:
                rime_stream = try_run_rime_streaming(
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    args.streaming_dataset,
                    work_dir,
                )
                if rime_stream:
                    streaming_results["Rime Single-Shot"] = rime_stream
            if "--mode" in v2_flags:
                for sys_label, extra in [
                    ("MixedInput V2 (No-Fuzzy)", ["--no-fuzzy"]),
                    ("MixedInput V2 (Full)", []),
                ]:
                    tag = "nofuzzy" if extra else "full"
                    sum_p = work_dir / f"v2_{tag}_streaming_summary.json"
                    _, sum_json = run_mixed_bench(
                        args.v2_bin,
                        v2_flags,
                        "streaming",
                        args.streaming_dataset,
                        args.db,
                        args.scheme,
                        hotwords_path,
                        gram_path,
                        noise_path,
                        args.noise_mode,
                        extra,
                        None,
                        sum_p,
                        lexicon_bin_path=lexicon_bin_path,
                        use_neural_lm=use_neural_lm,
                    )
                    if sum_json:
                        streaming_results[sys_label] = sum_json

        # Dimension 3: Error Tolerance vs False Correction (benchmark_fluency_v2 vs benchmark_all)
        fluency_no_fuzzy: Optional[StaticSystemMetrics] = None
        fluency_full: Optional[StaticSystemMetrics] = None
        if args.fluency_dataset.exists():
            fl_cases = load_jsonl(args.fluency_dataset)
            for sys_label, extra in [
                ("MixedInput V2 (No-Fuzzy)", ["--no-fuzzy"]),
                ("MixedInput V2 (Full)", []),
            ]:
                tag = "nofuzzy" if extra else "full"
                out_p = work_dir / f"v2_{tag}_fluency.jsonl"
                sum_p = work_dir / f"v2_{tag}_fluency_summary.json"
                rows, sum_json = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "static",
                    args.fluency_dataset,
                    args.db,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    out_p,
                    sum_p,
                    lexicon_bin_path=lexicon_bin_path,
                    use_neural_lm=use_neural_lm,
                )
                preds = {str(r["id"]): r for r in (rows or [])}
                m = compute_static_from_predictions(sys_label, "benchmark_fluency_v2", fl_cases, preds, sum_json)
                if extra:
                    fluency_no_fuzzy = m
                else:
                    fluency_full = m

        # Dimension 4: Stateful Multi-Turn Sessions
        session_summary: Optional[Dict[str, Any]] = None
        if args.sessions_dataset.exists() and "--mode" in v2_flags:
            sum_p = work_dir / "v2_session_summary.json"
            _, session_summary = run_mixed_bench(
                args.v2_bin,
                v2_flags,
                "session",
                args.sessions_dataset,
                args.db,
                args.scheme,
                hotwords_path,
                gram_path,
                noise_path,
                args.noise_mode,
                [],
                None,
                sum_p,
                lexicon_bin_path=lexicon_bin_path,
                use_neural_lm=use_neural_lm,
            )

        # Dimension 5: Deterministic Formatting/Punctuation
        formatting_summary: Optional[Dict[str, Any]] = None
        if args.formatting_dataset.exists() and "--mode" in v2_flags:
            sum_p = work_dir / "v2_formatting_summary.json"
            _, formatting_summary = run_mixed_bench(
                args.v2_bin,
                v2_flags,
                "formatting",
                args.formatting_dataset,
                args.db,
                args.scheme,
                hotwords_path,
                gram_path,
                noise_path,
                args.noise_mode,
                [],
                None,
                sum_p,
                lexicon_bin_path=lexicon_bin_path,
                use_neural_lm=use_neural_lm,
            )

    heldout_v2 = static_results.get("benchmark_heldout", {}).get("MixedInput V2 (Full)")
    all_no_fuzzy = static_results.get("benchmark_all", {}).get("MixedInput V2 (No-Fuzzy)")
    all_full = static_results.get("benchmark_all", {}).get("MixedInput V2 (Full)")
    streaming_v2 = streaming_results.get("MixedInput V2 (Full)")

    gates = evaluate_gates(
        heldout_v2,
        streaming_v2,
        session_summary,
        formatting_summary,
        enforce_statistical_latency_gate=enforce_statistical_latency_gate,
    )
    lexicon_source_label = (
        f"lexicon.bin ({lexicon_bin_path})"
        if lexicon_bin_active and lexicon_bin_path is not None
        else f"SQLite ({args.db})"
    )
    report_md = build_scorecard_markdown(
        gates=gates,
        system_order=system_order,
        static_results=static_results,
        skipped_baselines=skipped_baselines,
        streaming_results=streaming_results,
        fluency_no_fuzzy=fluency_no_fuzzy,
        fluency_full=fluency_full,
        all_no_fuzzy=all_no_fuzzy,
        all_full=all_full,
        all_cases=all_cases_cache,
        session_summary=session_summary,
        formatting_summary=formatting_summary,
        noise_mode=args.noise_mode,
        lexicon_source=lexicon_source_label,
        neural_lm_enabled=neural_lm_active,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        print(f"Wrote 5-dimension scorecard -> {args.output}")
    else:
        print(report_md)

    if args.json_output:
        payload = {
            "lexicon_bin": str(lexicon_bin_path) if lexicon_bin_active and lexicon_bin_path is not None else None,
            "neural_lm_enabled": neural_lm_active,
            "gates": [
                {"name": g.name, "rule": g.rule, "actual": g.actual, "passed": g.passed}
                for g in gates
            ],
            "streaming": streaming_results,
            "session": session_summary,
            "formatting": formatting_summary,
        }
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.strict and any(not g.passed for g in gates):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
