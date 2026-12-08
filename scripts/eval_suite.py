#!/usr/bin/env python3
"""Unified 5-Dimension Hard-Standard Evaluator & Multi-Baseline Scorecard for MixedInput.

Evaluates up to 4 systems side-by-side:
  1. Rime Single-Shot       (optional: ml/build/rime_eval --mode single)
  2. Rime Oracle-Seg        (optional: ml/tools/make_oracle.py + rime_eval --mode sequential)
  3. MixedInput V2 (No-Fuzzy)
  4. MixedInput V2 (Full)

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
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

V2_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RIME_BIN = V2_ROOT / "ml" / "build" / "rime_eval"
DEFAULT_ORACLE_SCRIPT = V2_ROOT / "ml" / "tools" / "make_oracle.py"
DEFAULT_RIME_SHARED = V2_ROOT / "ml" / "build" / "rime-ice"
DEFAULT_RIME_USER = Path("/tmp/rime-eval-user")

DEFAULT_V2_BIN = V2_ROOT / "macos" / ".build" / "release" / "mixed-bench"

DEFAULT_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_LEXICON_BIN = DEFAULT_APP_SUPPORT / "lexicon.bin"
DEFAULT_GRAM = DEFAULT_APP_SUPPORT / "wanxiang-lts-zh-hans.gram"
DEFAULT_NEURAL_LM = DEFAULT_APP_SUPPORT / "models" / "neural_lm.mlmodelc"
DEFAULT_SCHEME = V2_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = V2_ROOT / "config" / "user_hotwords.example.yaml"
DEFAULT_NOISE = V2_ROOT / "ml" / "data" / "workspace_noise_500.txt"

DEFAULT_STATIC_DATASETS: List[Tuple[str, Path]] = [
    ("benchmark_all", V2_ROOT / "ml" / "data" / "benchmark_all.jsonl"),
    ("benchmark_heldout", V2_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"),
    ("benchmark_real_pain", V2_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl"),
]
DEFAULT_WILD_DATASET = V2_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl"
DEFAULT_MULTISOURCE_DATASET = V2_ROOT / "ml" / "data" / "real_multisource_heldout.jsonl"
if DEFAULT_WILD_DATASET.exists():
    DEFAULT_STATIC_DATASETS.append(("benchmark_wild_blind", DEFAULT_WILD_DATASET))

DEFAULT_FLUENCY_DATASET = V2_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl"
DEFAULT_STREAMING_DATASET = V2_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"
DEFAULT_SESSIONS_DATASET = V2_ROOT / "ml" / "data" / "benchmark_sessions.jsonl"
DEFAULT_FORMATTING_DATASET = V2_ROOT / "ml" / "data" / "benchmark_formatting.jsonl"
DEFAULT_SEALED_OOD_DATASET = V2_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl"
DEFAULT_PARAGRAPHS_DATASET = V2_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl"
DEFAULT_STREAMING_WILD_LIMIT = 500
DEFAULT_WILD_NOISY_LIMIT = 500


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
    case_insensitive_top1: Optional[int] = None
    cer: Optional[float] = None
    cer_edits: Optional[int] = None
    cer_ref_chars: Optional[int] = None
    by_category: Dict[str, Dict[str, Any]] = field(default_factory=dict)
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
    by_cat: Dict[str, Dict[str, Any]] = {}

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
    ci_top1: Optional[int] = None
    cer: Optional[float] = None
    cer_edits: Optional[int] = None
    cer_ref_chars: Optional[int] = None
    if summary_json:
        if "kspc" in summary_json:
            kspc = float(summary_json["kspc"])
        if "prefix_reach_hits" in summary_json and "prefix_reach_total" in summary_json:
            pr_hits = int(summary_json["prefix_reach_hits"])
            pr_total = int(summary_json["prefix_reach_total"])
        if "case_insensitive_top1" in summary_json:
            ci_top1 = int(summary_json["case_insensitive_top1"])
        if "cer" in summary_json:
            cer = float(summary_json["cer"])
        if "cer_edits" in summary_json:
            cer_edits = int(summary_json["cer_edits"])
        if "cer_ref_chars" in summary_json:
            cer_ref_chars = int(summary_json["cer_ref_chars"])
        if "p50_ms" in summary_json:
            p50 = float(summary_json["p50_ms"])
        if "p95_ms" in summary_json:
            p95 = float(summary_json["p95_ms"])
        if not preds_by_id and "total" in summary_json:
            total = int(summary_json["total"])
            top1 = int(summary_json.get("top1", 0))
            top5 = int(summary_json.get("top5", 0))
            cn_target_total = int(summary_json.get("cn_target_total", 0))
            cn_hijack_fp = int(summary_json.get("cn_hijack_fp", 0))

    if ci_top1 is None and preds_by_id:
        ci_top1 = sum(
            1
            for case in cases
            if str((preds_by_id.get(str(case["id"])) or {}).get("predicted", "")).lower()
            == str(case["expected"]).lower()
        )

    summary_cats = (summary_json.get("categories") or {}) if summary_json else {}
    for cat, stats in by_cat.items():
        cs = summary_cats.get(cat)
        if isinstance(cs, dict):
            if "kspc" in cs:
                stats["kspc"] = float(cs["kspc"])
            if "prefix_reach_hits" in cs and "prefix_reach_total" in cs:
                stats["prefix_reach_hits"] = int(cs["prefix_reach_hits"])
                stats["prefix_reach_total"] = int(cs["prefix_reach_total"])
            if "case_insensitive_top1" in cs:
                stats["case_insensitive_top1"] = int(cs["case_insensitive_top1"])
            if "cer" in cs:
                stats["cer"] = float(cs["cer"])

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
        case_insensitive_top1=ci_top1,
        cer=cer,
        cer_edits=cer_edits,
        cer_ref_chars=cer_ref_chars,
        by_category=by_cat,
        predictions=preds_by_id,
    )


def run_mixed_bench(
    binary: Path,
    supported_flags: Set[str],
    mode: str,
    dataset_path: Path,
    lexicon_bin_path: Path,
    scheme_path: Path,
    hotwords_path: Optional[Path],
    gram_path: Optional[Path],
    noise_path: Optional[Path],
    noise_mode: str,
    extra_args: Sequence[str],
    out_jsonl: Optional[Path],
    summary_json: Optional[Path],
    use_neural_lm: bool = True,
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
        if gram_path and gram_path.exists() and "--gram" in supported_flags:
            cmd.extend(["--gram", str(gram_path)])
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


def _count_mixed_and_cn(cases: Sequence[Dict[str, Any]], kind: str) -> Tuple[int, int]:
    mixed = 0
    for case in cases:
        if kind == "session":
            has_ascii = any(
                contains_ascii_letter(
                    str(st.get("expect_top1") or st.get("expect_in_top5") or st.get("chosen") or "")
                )
                for st in (case.get("steps") or [])
            )
        elif kind == "formatting":
            sample = (
                str(case.get("preceding") or "")
                + str(case.get("text") or "")
                + str(case.get("candidate") or "")
                + str(case.get("expected") or "")
                + str(case.get("expected_final") or "")
            )
            has_ascii = contains_ascii_letter(sample)
        else:
            has_ascii = contains_ascii_letter(str(case.get("expected", "")))
        if has_ascii:
            mixed += 1
    return mixed, len(cases) - mixed


def build_coverage_entry(
    dataset: str,
    dimension: str,
    cases: Sequence[Dict[str, Any]],
    kind: str = "decoding",
    volume_override: Optional[str] = None,
) -> Dict[str, Any]:
    mixed, pure_cn = _count_mixed_and_cn(cases, kind=kind)
    if volume_override is not None:
        volume = volume_override
    elif kind == "session":
        total_steps = sum(len(c.get("steps") or []) for c in cases)
        volume = f"{total_steps:,} steps"
    elif kind == "formatting":
        total_events = sum(len(c.get("keys") or []) or 1 for c in cases)
        volume = f"{total_events:,} input events"
    else:
        total_ks = sum(len(str(c.get("raw_code", ""))) for c in cases)
        volume = f"{total_ks:,} keystrokes"
    return {
        "dataset": dataset,
        "dimension": dimension,
        "cases": len(cases),
        "volume": volume,
        "mixed_count": mixed,
        "pure_cn_count": pure_cn,
    }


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


def _build_static_category_breakdown_lines(
    ds_name: str,
    ds_results: Dict[str, StaticSystemMetrics],
) -> List[str]:
    v2_full = ds_results.get("MixedInput V2 (Full)")
    v2_nf = ds_results.get("MixedInput V2 (No-Fuzzy)")
    if not v2_full or v2_full.skipped_reason or not v2_full.by_category:
        return []

    rime_single = ds_results.get("Rime Single-Shot")
    if rime_single and rime_single.skipped_reason:
        rime_single = None
    rime_oracle = ds_results.get("Rime Oracle-Seg")
    if rime_oracle and rime_oracle.skipped_reason:
        rime_oracle = None
    has_rime = (rime_single is not None) or (rime_oracle is not None)

    lines: List[str] = [f"#### Per-Category Accuracy Breakdown (`{ds_name}`)", ""]
    if has_rime:
        lines.extend([
            "| Category | N | Rime Single Top-1 | Rime Oracle Top-1 | V2 (No-Fuzzy) Top-1 | V2 (Full) Top-1 | V2 (Full) Top-5 | KSPC | PrefixReach@7 | CN-FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
    else:
        lines.extend([
            "| Category | N | V2 (No-Fuzzy) Top-1 | V2 (Full) Top-1 | V2 (Full) Top-5 | KSPC | PrefixReach@7 | CN-FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])

    for cat in sorted(v2_full.by_category.keys()):
        c_full = v2_full.by_category[cat]
        c_nf = v2_nf.by_category.get(cat, {}) if (v2_nf and not v2_nf.skipped_reason) else {}
        n = int(c_full.get("total", 0))
        nf_str = pct_str(int(c_nf.get("top1", 0)), int(c_nf.get("total", 0))) if c_nf else "N/A"
        full_t1 = pct_str(int(c_full.get("top1", 0)), n)
        full_t5 = pct_str(int(c_full.get("top5", 0)), n)
        kspc_val = c_full.get("kspc")
        kspc_str = f"{float(kspc_val):.3f}" if kspc_val is not None else "N/A"
        pr_hits = c_full.get("prefix_reach_hits")
        pr_tot = c_full.get("prefix_reach_total")
        pr_str = pct_str(int(pr_hits), int(pr_tot)) if pr_hits is not None and pr_tot else "N/A"
        cn_tot = int(c_full.get("cn_total", 0))
        cn_fp = int(c_full.get("cn_fp", 0))
        fp_str = pct_str(cn_fp, cn_tot) if cn_tot else "-"

        if has_rime:
            rs_cat = rime_single.by_category.get(cat, {}) if rime_single else {}
            ro_cat = rime_oracle.by_category.get(cat, {}) if rime_oracle else {}
            rs_str = pct_str(int(rs_cat.get("top1", 0)), int(rs_cat.get("total", 0))) if rs_cat else "N/A"
            ro_str = pct_str(int(ro_cat.get("top1", 0)), int(ro_cat.get("total", 0))) if ro_cat else "N/A"
            lines.append(
                f"| `{cat}` | {n} | {rs_str} | {ro_str} | {nf_str} | {full_t1} | {full_t5} "
                f"| {kspc_str} | {pr_str} | {fp_str} |"
            )
        else:
            lines.append(
                f"| `{cat}` | {n} | {nf_str} | {full_t1} | {full_t5} | {kspc_str} | {pr_str} | {fp_str} |"
            )
    lines.append("")
    return lines


def _build_false_correction_audit_lines(
    label: str,
    cases: Sequence[Dict[str, Any]],
    no_fuzzy: StaticSystemMetrics,
    full: StaticSystemMetrics,
    category_filter: Optional[str] = None,
) -> List[str]:
    filtered = (
        [c for c in cases if str(c.get("category") or "") == category_filter]
        if category_filter is not None
        else list(cases)
    )
    if not filtered:
        return []

    false_corrs: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    gains: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    cn_total = 0
    cn_fp = 0
    for case in filtered:
        cid = str(case["id"])
        p0 = no_fuzzy.predictions.get(cid)
        p1 = full.predictions.get(cid)
        if not p0 or not p1:
            continue
        is_pure_cn = not contains_ascii_letter(str(case.get("expected", "")))
        if is_pure_cn:
            cn_total += 1
            if contains_ascii_letter(str(p1.get("predicted", ""))):
                cn_fp += 1
        ex0 = bool(p0.get("exact", False))
        ex1 = bool(p1.get("exact", False))
        if ex0 and not ex1:
            false_corrs.append((case, p0, p1))
        elif not ex0 and ex1:
            gains.append((case, p0, p1))

    if category_filter is not None:
        fp_note = f", Full CN-Hijack FP: **{cn_fp}/{cn_total}**" if cn_total else ""
        summary_line = (
            f"- `{label}` False-Correction Audit (`exact -> wrong`): "
            f"**{len(false_corrs)}/{len(filtered)}** cases "
            f"(improvements `wrong -> exact`: **{len(gains)}** cases{fp_note})"
        )
    else:
        summary_line = (
            f"- `{label}` False-Correction Delta (`exact -> wrong`): **{len(false_corrs)}** cases "
            f"(improvements `wrong -> exact`: **{len(gains)}** cases)"
        )

    lines: List[str] = ["", summary_line]
    if false_corrs:
        lines.extend([
            "",
            "| ID | Raw Code | Expected | No-Fuzzy | Full (False Correction) |",
            "|---|---|---|---|---|",
        ])
        for case, p0, p1 in false_corrs[:10]:
            lines.append(
                f"| `{case['id']}` | `{esc_md(str(case['raw_code']))}` | {esc_md(str(case['expected']))} "
                f"| {esc_md(str(p0.get('predicted', '')))} | {esc_md(str(p1.get('predicted', '')))} |"
            )
    return lines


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
    dataset_coverage: Optional[Sequence[Dict[str, Any]]] = None,
    wild_dataset_name: Optional[str] = None,
    multisource_dataset_name: Optional[str] = None,
    wild_streaming_results: Optional[Dict[str, Dict[str, Any]]] = None,
    wild_streaming_limit: Optional[int] = None,
    fluency_cases: Optional[Sequence[Dict[str, Any]]] = None,
    streaming_dataset_name: str = "benchmark_heldout",
    sealed_ood_summary: Optional[Dict[str, Any]] = None,
    wild_noisy_summary: Optional[Dict[str, Any]] = None,
    paragraph_summary: Optional[Dict[str, Any]] = None,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    passed_count = sum(1 for g in gates if g.passed)
    overall_badge = "PASS" if passed_count == len(gates) and gates else "FAIL"

    dim_count = 5 + int(bool(sealed_ood_summary)) + int(bool(wild_noisy_summary)) + int(bool(paragraph_summary))
    lines: List[str] = [
        f"# MixedInput V2 — {dim_count}-Dimension Hard-Standard Scorecard",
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

    # Dataset Scale & Coverage Summary
    if dataset_coverage:
        lines.extend([
            "## Dataset Scale & Coverage Summary",
            "",
            "| Dataset | Dimension | Cases | Volume | Mixed / EN Share | Pure-CN Share |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in dataset_coverage:
            n_cases = int(row["cases"])
            mixed = int(row["mixed_count"])
            pure_cn = int(row["pure_cn_count"])
            lines.append(
                f"| `{row['dataset']}` | {row['dimension']} | {n_cases:,} | {row['volume']} "
                f"| {pct_str(mixed, n_cases)} | {pct_str(pure_cn, n_cases)} |"
            )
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
            "| System | Top-1 | CI-Top1 | Top-5 | CER | KSPC | PrefixReach@7 | CN-Hijack FPR | P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in system_order:
            m = ds_results.get(sys_name)
            if m is None:
                continue
            if m.skipped_reason:
                lines.append(f"| `{sys_name}` | *(skipped: {esc_md(m.skipped_reason)})* | - | - | - | - | - | - | - |")
                continue
            ci_s = pct_str(m.case_insensitive_top1, m.total) if m.case_insensitive_top1 is not None else "N/A"
            cer_s = f"{m.cer * 100.0:.2f}%" if m.cer is not None else "N/A"
            kspc_s = f"{m.kspc:.3f}" if m.kspc is not None else "N/A"
            pr_s = (
                pct_str(m.prefix_reach_hits, m.prefix_reach_total)
                if m.prefix_reach_hits is not None and m.prefix_reach_total is not None
                else "N/A"
            )
            fpr_s = pct_str(m.cn_hijack_fp, m.cn_target_total) if m.cn_target_total else "N/A"
            lines.append(
                f"| `{sys_name}` | {pct_str(m.top1, m.total)} | {ci_s} | {pct_str(m.top5, m.total)} "
                f"| {cer_s} | {kspc_s} | {pr_s} | {fpr_s} | {m.p50_ms:.3f} / {m.p95_ms:.3f} ms |"
            )
        lines.append("")
        if ds_name in {wild_dataset_name, multisource_dataset_name, "benchmark_wild_blind"}:
            lines.extend(_build_static_category_breakdown_lines(ds_name, ds_results))

    # Dimension 2
    lines.extend(["## Dimension 2 — Streaming Keystroke Replay", ""])
    if streaming_results:
        lines.extend([
            f"### Heldout Streaming (`{streaming_dataset_name}`)",
            "",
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

    if wild_streaming_results and wild_dataset_name:
        limit_note = f", limit {wild_streaming_limit} stratified/longest clauses" if wild_streaming_limit else ""
        lines.extend([
            f"### Large-Scale Wild Streaming (`{wild_dataset_name}`{limit_note})",
            "",
            "| System | Cases | Keystrokes | Preedit Fidelity | Prefix Stability | Even→Odd Stability | Monotonicity | KSPC | KS P50 / P95 / P99 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in system_order:
            s = wild_streaming_results.get(sys_name)
            if not s:
                continue
            p50, p95, p99 = _streaming_latency_ms(s)
            kspc_val = s.get("kspc")
            kspc_s = f"{float(kspc_val):.3f}" if kspc_val is not None else "N/A"
            lines.append(
                f"| `{sys_name}` | {s.get('total_cases', 0)} | {s.get('total_keystrokes', 0)} "
                f"| {pct_val(s.get('preedit_fidelity'))} "
                f"| {pct_val(s.get('prefix_stability'))} "
                f"| {pct_val(s.get('even_to_odd_stability'))} "
                f"| {pct_val(s.get('candidate_monotonicity'))} "
                f"| {kspc_s} "
                f"| {p50:.3f} / {p95:.3f} / {p99:.3f} ms ({p50 * 1000.0:.0f} / {p95 * 1000.0:.0f} / {p99 * 1000.0:.0f} us) |"
            )
        wild_full_stream = wild_streaming_results.get("MixedInput V2 (Full)")
        if wild_full_stream and wild_full_stream.get("worst_flickers"):
            lines.extend(["", "#### Worst Wild Streaming Flickers (`MixedInput V2 (Full)`)", ""])
            lines.extend([
                "| ID | Category | k | Prefix | Prev Top-1 | Curr Top-1 | Flickers |",
                "|---|---|---:|---|---|---|---:|",
            ])
            for ev in wild_full_stream["worst_flickers"][:8]:
                lines.append(
                    f"| `{ev['id']}` | `{ev.get('category', '')}` | {ev['k']} | `{esc_md(ev['prefix'])}` "
                    f"| {esc_md(ev['prev_top1'])} | {esc_md(ev['curr_top1'])} | {ev['case_flickers']}/{ev['case_transitions']} |"
                )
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

        # False-correction audit on clean_cn_fuzzy_guard (if present in benchmark_fluency_v2)
        if fluency_cases:
            lines.extend(
                _build_false_correction_audit_lines(
                    label="clean_cn_fuzzy_guard",
                    cases=fluency_cases,
                    no_fuzzy=fluency_no_fuzzy,
                    full=fluency_full,
                    category_filter="clean_cn_fuzzy_guard",
                )
            )

        # False-correction audit on benchmark_all
        if all_no_fuzzy and all_full:
            lines.extend(
                _build_false_correction_audit_lines(
                    label="benchmark_all",
                    cases=all_cases,
                    no_fuzzy=all_no_fuzzy,
                    full=all_full,
                    category_filter=None,
                )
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

    # Dimension 6: Sealed Cross-Domain OOD Lockbox (strictly aggregate-only)
    if sealed_ood_summary:
        lines.extend([
            "",
            f"## Dimension 6 — Sealed Cross-Domain OOD Lockbox (`{sealed_ood_summary.get('dataset', 'benchmark_sealed_ood')}`, aggregate-only)",
            "",
            "| System | Top-1 | CI-Top1 | Top-5 | CER | CN-Hijack FPR | P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in ("MixedInput V2 (No-Fuzzy)", "MixedInput V2 (Full)"):
            ov = (sealed_ood_summary.get("overall") or {}).get(sys_name)
            if not ov:
                continue
            tot = int(ov.get("total", 0))
            cn_tot = int(ov.get("cn_target_total", 0))
            lines.append(
                f"| `{sys_name}` | {pct_str(int(ov.get('top1', 0)), tot)} "
                f"| {pct_str(int(ov.get('case_insensitive_top1', 0)), tot)} "
                f"| {pct_str(int(ov.get('top5', 0)), tot)} "
                f"| {float(ov.get('cer', 0.0)) * 100.0:.2f}% "
                f"| {pct_str(int(ov.get('cn_hijack_fp', 0)), cn_tot) if cn_tot else 'N/A'} "
                f"| {float(ov.get('p50_ms', 0.0)):.3f} / {float(ov.get('p95_ms', 0.0)):.3f} ms |"
            )
        by_dom = sealed_ood_summary.get("by_domain") or {}
        if by_dom:
            lines.extend([
                "",
                "### Sealed OOD Per-Domain Breakdown (`MixedInput V2 (Full)`)",
                "",
                "| Domain | N | Top-1 | CI-Top1 | Top-5 | CER | CN-FP |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ])
            for dom, st in sorted(by_dom.items()):
                n_d = int(st.get("total", 0))
                cn_d = int(st.get("cn_target_total", 0))
                lines.append(
                    f"| `{dom}` | {n_d} | {pct_str(int(st.get('top1', 0)), n_d)} "
                    f"| {pct_str(int(st.get('case_insensitive_top1', 0)), n_d)} "
                    f"| {pct_str(int(st.get('top5', 0)), n_d)} "
                    f"| {float(st.get('cer', 0.0)) * 100.0:.2f}% "
                    f"| {pct_str(int(st.get('cn_hijack_fp', 0)), cn_d) if cn_d else '-'} |"
                )

    # Dimension 7: Dynamic Seeded Wild-Noisy Stress
    if wild_noisy_summary:
        lines.extend([
            "",
            f"## Dimension 7 — Dynamic Seeded Wild-Noisy Stress (seed=`{wild_noisy_summary.get('seed')}`, source=`{wild_noisy_summary.get('source')}`)",
            "",
            "| Slice | N | No-Fuzzy Top-1 | Full Top-1 | Δ Top-1 | No-Fuzzy CER | Full CER |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for slice_key, label in [("noisy", "Perturbed (Noisy)"), ("clean", "Clean Control (Guard)"), ("overall", "Overall")]:
            sl = (wild_noisy_summary.get("slices") or {}).get(slice_key)
            if not sl:
                continue
            n_s = int(sl.get("total", 0))
            nf_t1 = int(sl.get("no_fuzzy_top1", 0))
            f_t1 = int(sl.get("full_top1", 0))
            delta_pp = ((f_t1 - nf_t1) * 100.0 / n_s) if n_s else 0.0
            lines.append(
                f"| {label} | {n_s} | {pct_str(nf_t1, n_s)} | {pct_str(f_t1, n_s)} "
                f"| {delta_pp:+.1f} pp | {float(sl.get('no_fuzzy_cer', 0.0)) * 100.0:.2f}% "
                f"| {float(sl.get('full_cer', 0.0)) * 100.0:.2f}% |"
            )
        fc_count = wild_noisy_summary.get("clean_false_corrections")
        fc_tot = wild_noisy_summary.get("clean_total")
        if fc_count is not None and fc_tot:
            lines.append("")
            lines.append(
                f"- Clean Control False-Correction Rate (`exact -> wrong`): **{fc_count}/{fc_tot} ({fc_count * 100.0 / fc_tot:.2f}%)**"
            )

    # Dimension 8: Multi-Turn Paragraph Continuity
    if paragraph_summary:
        lines.extend([
            "",
            "## Dimension 8 — Multi-Turn Paragraph Continuity (`benchmark_paragraphs.jsonl`, aggregate-only)",
            "",
        ])
        n_p = int(paragraph_summary.get("total_paragraphs", 0))
        n_s = int(paragraph_summary.get("total_sentences", 0))
        f_tot = int(paragraph_summary.get("first_sentence_total", 0))
        f_hit = int(paragraph_summary.get("first_sentence_real_top1", 0))
        fu_tot = int(paragraph_summary.get("followup_sentence_total", 0))
        fu_real = int(paragraph_summary.get("followup_sentence_real_top1", 0))
        fu_or = int(paragraph_summary.get("followup_sentence_oracle_top1", 0))
        lines.extend([
            f"- Scope: **{n_p} paragraphs / {n_s} sentences** | Per-sentence P50 / P95: **{float(paragraph_summary.get('p50_ms', 0.0)):.3f} / {float(paragraph_summary.get('p95_ms', 0.0)):.3f} ms**",
            f"- First Sentence Top-1: **{pct_str(f_hit, f_tot)}** | Follow-up Sentences Top-1: Real **{pct_str(fu_real, fu_tot)}** vs Oracle **{pct_str(fu_or, fu_tot)}**",
            "",
            "| Chain | Top-1 | CI-Top1 | Top-5 | CER |",
            "|---|---:|---:|---:|---:|",
            f"| `real_chain` (actual prev output + TopicCache) | {pct_str(int(paragraph_summary.get('real_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('real_ci_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('real_top5', 0)), n_s)} "
            f"| {float(paragraph_summary.get('real_cer', 0.0)) * 100.0:.2f}% |",
            f"| `oracle_chain` (gold prev context + TopicCache) | {pct_str(int(paragraph_summary.get('oracle_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('oracle_ci_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('oracle_top5', 0)), n_s)} "
            f"| {float(paragraph_summary.get('oracle_cer', 0.0)) * 100.0:.2f}% |",
        ])
        by_dom = paragraph_summary.get("by_domain") or {}
        if by_dom:
            lines.extend([
                "",
                "### Paragraph Per-Domain Breakdown",
                "",
                "| Domain | Paragraphs | Sentences | Real Top-1 | Real CI-Top1 | Real CER | Oracle Top-1 | Oracle CER |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for dom, st in sorted(by_dom.items()):
                ds_n = int(st.get("sentences", 0))
                lines.append(
                    f"| `{dom}` | {int(st.get('paragraphs', 0))} | {ds_n} "
                    f"| {pct_str(int(st.get('real_top1', 0)), ds_n)} "
                    f"| {pct_str(int(st.get('real_ci_top1', 0)), ds_n)} "
                    f"| {float(st.get('real_cer', 0.0)) * 100.0:.2f}% "
                    f"| {pct_str(int(st.get('oracle_top1', 0)), ds_n)} "
                    f"| {float(st.get('oracle_cer', 0.0)) * 100.0:.2f}% |"
                )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-Dimension Hard-Standard Evaluator & Multi-Baseline Scorecard."
    )
    parser.add_argument("--v2-bin", type=Path, default=DEFAULT_V2_BIN, help="Path to V2 mixed-bench binary")
    parser.add_argument("--rime-bin", type=Path, default=DEFAULT_RIME_BIN, help="Path to rime_eval binary")
    parser.add_argument("--rime-shared", type=Path, default=DEFAULT_RIME_SHARED, help="Rime shared data dir")
    parser.add_argument("--rime-user", type=Path, default=DEFAULT_RIME_USER, help="Rime user data dir")
    parser.add_argument("--oracle-script", type=Path, default=DEFAULT_ORACLE_SCRIPT, help="Path to make_oracle.py")
    parser.add_argument(
        "--lexicon-bin",
        type=Path,
        default=DEFAULT_LEXICON_BIN,
        help="Path to Spec A zero-copy lexicon.bin",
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
    parser.add_argument(
        "--wild-dataset",
        type=Path,
        default=None,
        help="Path to wild blind dataset (auto-includes ml/data/benchmark_wild_blind.jsonl when present)",
    )
    parser.add_argument(
        "--skip-wild",
        action="store_true",
        help="Skip wild blind static and large-scale wild streaming evaluation",
    )
    parser.add_argument(
        "--include-multisource",
        action="store_true",
        help="Also evaluate ml/data/real_multisource_heldout.jsonl in Dimension 1",
    )
    parser.add_argument(
        "--streaming-wild-limit",
        type=int,
        default=DEFAULT_STREAMING_WILD_LIMIT,
        help=f"Max stratified/longest wild clauses for Dimension 2 Wild Streaming (default: {DEFAULT_STREAMING_WILD_LIMIT}; 0 disables)",
    )
    parser.add_argument("--fluency-dataset", type=Path, default=DEFAULT_FLUENCY_DATASET)
    parser.add_argument("--sessions-dataset", type=Path, default=DEFAULT_SESSIONS_DATASET)
    parser.add_argument("--formatting-dataset", type=Path, default=DEFAULT_FORMATTING_DATASET)
    parser.add_argument(
        "--include-sealed",
        action="store_true",
        help="Run Dimension 6 Sealed Cross-Domain OOD Lockbox in aggregate-only --sealed mode",
    )
    parser.add_argument("--sealed-dataset", type=Path, default=DEFAULT_SEALED_OOD_DATASET)
    parser.add_argument(
        "--wild-noisy-seed",
        type=int,
        default=None,
        help="Enable Dimension 7 Dynamic Seeded Wild-Noisy stress test with this RNG seed",
    )
    parser.add_argument("--wild-noisy-limit", type=int, default=DEFAULT_WILD_NOISY_LIMIT)
    parser.add_argument("--wild-noisy-source", type=Path, default=DEFAULT_WILD_DATASET)
    parser.add_argument(
        "--include-paragraphs",
        action="store_true",
        help="Run Dimension 8 Multi-Turn Paragraph Continuity evaluation (--mode paragraph --sealed)",
    )
    parser.add_argument("--paragraphs-dataset", type=Path, default=DEFAULT_PARAGRAPHS_DATASET)
    parser.add_argument(
        "--local-replay",
        type=Path,
        default=None,
        help="Optional local-only replay JSONL (evaluated cold-start against static lexicon.bin)",
    )
    parser.add_argument("--skip-rime", action="store_true", help="Skip Rime baselines")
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
    lexicon_bin_path = args.lexicon_bin
    if not lexicon_bin_path.exists():
        print(f"Error: lexicon binary not found at {lexicon_bin_path}", file=sys.stderr)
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
    enforce_statistical_latency_gate = not neural_lm_active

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

    system_order = [
        "Rime Single-Shot",
        "Rime Oracle-Seg",
        "MixedInput V2 (No-Fuzzy)",
        "MixedInput V2 (Full)",
    ]

    with tempfile.TemporaryDirectory(prefix="mixed_eval_suite_") as tmp_str:
        work_dir = Path(tmp_str)

        # Dimension 1: Static Decoding across benchmark_all, benchmark_heldout, benchmark_real_pain
        # (+ benchmark_wild_blind when present, optional real_multisource_heldout, optional local_replay)
        static_results: Dict[str, Dict[str, StaticSystemMetrics]] = {}
        all_cases_cache: List[Dict[str, Any]] = []
        dataset_coverage: List[Dict[str, Any]] = []

        static_datasets: List[Tuple[str, Path]] = [
            item for item in DEFAULT_STATIC_DATASETS if item[0] != "benchmark_wild_blind"
        ]

        wild_dataset_name: Optional[str] = None
        wild_dataset_path: Optional[Path] = None
        if not args.skip_wild:
            if args.wild_dataset is not None:
                if not args.wild_dataset.exists():
                    print(f"Error: --wild-dataset not found at {args.wild_dataset}", file=sys.stderr)
                    return 2
                wild_dataset_path = args.wild_dataset
                wild_dataset_name = (
                    "benchmark_wild_blind"
                    if args.wild_dataset.resolve() == DEFAULT_WILD_DATASET.resolve()
                    else args.wild_dataset.stem
                )
            elif DEFAULT_WILD_DATASET.exists():
                wild_dataset_path = DEFAULT_WILD_DATASET
                wild_dataset_name = "benchmark_wild_blind"

        if wild_dataset_path is not None and wild_dataset_name is not None:
            static_datasets.append((wild_dataset_name, wild_dataset_path))

        multisource_dataset_name: Optional[str] = None
        if args.include_multisource:
            if not DEFAULT_MULTISOURCE_DATASET.exists():
                print(
                    f"Error: --include-multisource dataset not found at {DEFAULT_MULTISOURCE_DATASET}",
                    file=sys.stderr,
                )
                return 2
            if wild_dataset_path is None or wild_dataset_path.resolve() != DEFAULT_MULTISOURCE_DATASET.resolve():
                multisource_dataset_name = "real_multisource_heldout"
                static_datasets.append((multisource_dataset_name, DEFAULT_MULTISOURCE_DATASET))

        if args.local_replay is not None:
            if not args.local_replay.exists():
                print(f"Error: --local-replay dataset not found at {args.local_replay}", file=sys.stderr)
                return 2
            static_datasets.append(("local_personal_replay (cold-start)", args.local_replay))

        wild_cases_cache: List[Dict[str, Any]] = []

        for ds_name, ds_path in static_datasets:
            if not ds_path.exists():
                continue
            cases = load_jsonl(ds_path)
            dataset_coverage.append(build_coverage_entry(ds_name, "Dim 1 (Static)", cases, kind="decoding"))
            if ds_name == "benchmark_all":
                all_cases_cache = cases
            if wild_dataset_name and ds_name == wild_dataset_name:
                wild_cases_cache = cases
            ds_map: Dict[str, StaticSystemMetrics] = {}

            if rime_single_ok:
                ds_map["Rime Single-Shot"] = try_run_rime_static(
                    "Rime Single-Shot",
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    args.oracle_script,
                    lexicon_bin_path,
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
                    lexicon_bin_path,
                    ds_name,
                    ds_path,
                    cases,
                    sequential=True,
                    work_dir=work_dir,
                )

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
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    out_p,
                    sum_p,
                    use_neural_lm=use_neural_lm,
                )
                preds = {str(r["id"]): r for r in (rows or [])}
                ds_map[sys_label] = compute_static_from_predictions(sys_label, ds_name, cases, preds, sum_json)

            static_results[ds_name] = ds_map

        # Dimension 2: Streaming Keystroke Replay
        streaming_results: Dict[str, Dict[str, Any]] = {}
        streaming_dataset_name = args.streaming_dataset.stem
        if args.streaming_dataset.exists():
            stream_cases = load_jsonl(args.streaming_dataset)
            dataset_coverage.append(
                build_coverage_entry(streaming_dataset_name, "Dim 2 (Streaming)", stream_cases, kind="decoding")
            )
            if rime_single_ok:
                rime_stream = try_run_rime_streaming(
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    args.streaming_dataset,
                    work_dir,
                    tag="streaming_heldout",
                )
                if rime_stream:
                    streaming_results["Rime Single-Shot"] = rime_stream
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
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    None,
                    sum_p,
                    use_neural_lm=use_neural_lm,
                )
                if sum_json:
                    streaming_results[sys_label] = sum_json

        # Dimension 2b: Large-Scale Wild Streaming (stratified/longest clauses)
        wild_streaming_results: Dict[str, Dict[str, Any]] = {}
        if wild_cases_cache and args.streaming_wild_limit > 0 and wild_dataset_name and wild_dataset_path:
            wild_stream_cases = select_wild_streaming_cases(wild_cases_cache, args.streaming_wild_limit)
            is_full_wild = len(wild_stream_cases) == len(wild_cases_cache)
            if is_full_wild:
                wild_stream_path = wild_dataset_path
                wild_cov_name = wild_dataset_name
            else:
                wild_stream_path = work_dir / "wild_streaming_subset.jsonl"
                with wild_stream_path.open("w", encoding="utf-8") as fh:
                    for row in wild_stream_cases:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                wild_cov_name = f"{wild_dataset_name} (stratified subset)"

            dataset_coverage.append(
                build_coverage_entry(wild_cov_name, "Dim 2 (Wild Streaming)", wild_stream_cases, kind="decoding")
            )

            if rime_single_ok:
                rime_wild_stream = try_run_rime_streaming(
                    args.rime_bin,
                    args.rime_shared,
                    args.rime_user,
                    wild_stream_path,
                    work_dir,
                    tag="streaming_wild",
                )
                if rime_wild_stream:
                    wild_streaming_results["Rime Single-Shot"] = rime_wild_stream

            for sys_label, extra in [
                ("MixedInput V2 (No-Fuzzy)", ["--no-fuzzy"]),
                ("MixedInput V2 (Full)", []),
            ]:
                tag = "nofuzzy" if extra else "full"
                sum_p = work_dir / f"v2_{tag}_wild_streaming_summary.json"
                _, sum_json = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "streaming",
                    wild_stream_path,
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    None,
                    sum_p,
                    use_neural_lm=use_neural_lm,
                )
                if sum_json:
                    if is_full_wild:
                        static_metric = static_results.get(wild_dataset_name, {}).get(sys_label)
                        if static_metric and static_metric.kspc is not None:
                            sum_json["kspc"] = static_metric.kspc
                    else:
                        kspc_sum_p = work_dir / f"v2_{tag}_wild_streaming_static_kspc.json"
                        _, kspc_sum = run_mixed_bench(
                            args.v2_bin,
                            v2_flags,
                            "static",
                            wild_stream_path,
                            lexicon_bin_path,
                            args.scheme,
                            hotwords_path,
                            gram_path,
                            noise_path,
                            args.noise_mode,
                            extra,
                            None,
                            kspc_sum_p,
                            use_neural_lm=use_neural_lm,
                        )
                        if kspc_sum and "kspc" in kspc_sum:
                            sum_json["kspc"] = float(kspc_sum["kspc"])
                    wild_streaming_results[sys_label] = sum_json

        # Dimension 3: Error Tolerance vs False Correction (benchmark_fluency_v2 vs benchmark_all)
        fluency_no_fuzzy: Optional[StaticSystemMetrics] = None
        fluency_full: Optional[StaticSystemMetrics] = None
        fl_cases: List[Dict[str, Any]] = []
        if args.fluency_dataset.exists():
            fl_cases = load_jsonl(args.fluency_dataset)
            dataset_coverage.append(
                build_coverage_entry(
                    args.fluency_dataset.stem,
                    "Dim 3 (Error Tolerance)",
                    fl_cases,
                    kind="decoding",
                )
            )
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
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    out_p,
                    sum_p,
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
        if args.sessions_dataset.exists():
            sess_cases = load_jsonl(args.sessions_dataset)
            sum_p = work_dir / "v2_session_summary.json"
            _, session_summary = run_mixed_bench(
                args.v2_bin,
                v2_flags,
                "session",
                args.sessions_dataset,
                lexicon_bin_path,
                args.scheme,
                hotwords_path,
                gram_path,
                noise_path,
                args.noise_mode,
                [],
                None,
                sum_p,
                use_neural_lm=use_neural_lm,
            )
            sess_steps = sum(len(c.get("steps") or []) for c in sess_cases)
            sess_vol = (
                f"{sess_steps:,} steps ({session_summary.get('assertions_total', 0)} assertions)"
                if session_summary and "assertions_total" in session_summary
                else f"{sess_steps:,} steps"
            )
            dataset_coverage.append(
                build_coverage_entry(
                    args.sessions_dataset.stem,
                    "Dim 4 (Sessions)",
                    sess_cases,
                    kind="session",
                    volume_override=sess_vol,
                )
            )

        # Dimension 5: Deterministic Formatting/Punctuation
        formatting_summary: Optional[Dict[str, Any]] = None
        if args.formatting_dataset.exists():
            fmt_cases = load_jsonl(args.formatting_dataset)
            dataset_coverage.append(
                build_coverage_entry(
                    args.formatting_dataset.stem,
                    "Dim 5 (Formatting)",
                    fmt_cases,
                    kind="formatting",
                )
            )
            sum_p = work_dir / "v2_formatting_summary.json"
            _, formatting_summary = run_mixed_bench(
                args.v2_bin,
                v2_flags,
                "formatting",
                args.formatting_dataset,
                lexicon_bin_path,
                args.scheme,
                hotwords_path,
                gram_path,
                noise_path,
                args.noise_mode,
                [],
                None,
                sum_p,
                use_neural_lm=use_neural_lm,
            )

        # Dimension 6: Sealed Cross-Domain OOD Lockbox (strictly aggregate-only via --sealed)
        sealed_ood_summary: Optional[Dict[str, Any]] = None
        if args.include_sealed and args.sealed_dataset.exists():
            sealed_cases = load_jsonl(args.sealed_dataset)
            dataset_coverage.append(
                build_coverage_entry(
                    args.sealed_dataset.stem,
                    "Dim 6 (Sealed OOD)",
                    sealed_cases,
                    kind="decoding",
                )
            )
            sealed_overall: Dict[str, Any] = {}
            for sys_label, extra in [
                ("MixedInput V2 (No-Fuzzy)", ["--no-fuzzy", "--sealed"]),
                ("MixedInput V2 (Full)", ["--sealed"]),
            ]:
                tag = "nofuzzy" if "--no-fuzzy" in extra else "full"
                sum_p = work_dir / f"v2_{tag}_sealed_summary.json"
                _, sum_json = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "static",
                    args.sealed_dataset,
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    None,
                    sum_p,
                    use_neural_lm=use_neural_lm,
                )
                if sum_json:
                    sealed_overall[sys_label] = sum_json

            by_dom_rows: Dict[str, List[Dict[str, Any]]] = {}
            for row in sealed_cases:
                by_dom_rows.setdefault(str(row.get("domain") or "unknown"), []).append(row)
            sealed_by_domain: Dict[str, Any] = {}
            for dom, dom_rows in sorted(by_dom_rows.items()):
                dom_path = work_dir / f"sealed_dom_{dom}.jsonl"
                dom_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in dom_rows) + "\n",
                    encoding="utf-8",
                )
                dom_sum_p = work_dir / f"sealed_dom_{dom}_summary.json"
                _, dom_sum = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "static",
                    dom_path,
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    ["--sealed"],
                    None,
                    dom_sum_p,
                    use_neural_lm=use_neural_lm,
                )
                if dom_sum:
                    sealed_by_domain[dom] = dom_sum
            sealed_ood_summary = {
                "dataset": args.sealed_dataset.stem,
                "overall": sealed_overall,
                "by_domain": sealed_by_domain,
            }

        # Dimension 7: Dynamic Seeded Wild-Noisy Stress
        wild_noisy_summary: Optional[Dict[str, Any]] = None
        if args.wild_noisy_seed is not None and args.wild_noisy_source.exists():
            ml_src = str(V2_ROOT / "ml" / "src")
            if ml_src not in sys.path:
                sys.path.insert(0, ml_src)
            from mixed_ml.wild_noisy import generate_wild_noisy_dataset

            noisy_path = work_dir / f"wild_noisy_seed_{args.wild_noisy_seed}.jsonl"
            gen_stats = generate_wild_noisy_dataset(
                source_jsonl=args.wild_noisy_source,
                out_jsonl=noisy_path,
                seed=args.wild_noisy_seed,
                limit=args.wild_noisy_limit,
            )
            noisy_cases = load_jsonl(noisy_path)
            dataset_coverage.append(
                build_coverage_entry(
                    f"wild_noisy(seed={args.wild_noisy_seed})",
                    "Dim 7 (Wild-Noisy)",
                    noisy_cases,
                    kind="decoding",
                )
            )
            wn_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
            for sys_label, extra in [
                ("no_fuzzy", ["--no-fuzzy"]),
                ("full", []),
            ]:
                out_p = work_dir / f"v2_{sys_label}_wild_noisy.jsonl"
                sum_p = work_dir / f"v2_{sys_label}_wild_noisy_sum.json"
                rows, _ = run_mixed_bench(
                    args.v2_bin,
                    v2_flags,
                    "static",
                    noisy_path,
                    lexicon_bin_path,
                    args.scheme,
                    hotwords_path,
                    gram_path,
                    noise_path,
                    args.noise_mode,
                    extra,
                    out_p,
                    sum_p,
                    use_neural_lm=use_neural_lm,
                )
                wn_preds[sys_label] = {str(r["id"]): r for r in (rows or [])}

            slices_out: Dict[str, Any] = {}
            for skey, subset in [
                ("noisy", [c for c in noisy_cases if c.get("is_noisy")]),
                ("clean", [c for c in noisy_cases if not c.get("is_noisy")]),
                ("overall", noisy_cases),
            ]:
                nf_t1 = sum(1 for c in subset if bool((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("exact", False)))
                f_t1 = sum(1 for c in subset if bool((wn_preds["full"].get(str(c["id"])) or {}).get("exact", False)))
                ref_chars = sum(len(str(c["expected"])) for c in subset)
                nf_ed = sum(int((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in subset)
                f_ed = sum(int((wn_preds["full"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in subset)
                slices_out[skey] = {
                    "total": len(subset),
                    "no_fuzzy_top1": nf_t1,
                    "full_top1": f_t1,
                    "no_fuzzy_cer": (nf_ed / ref_chars) if ref_chars else 0.0,
                    "full_cer": (f_ed / ref_chars) if ref_chars else 0.0,
                }
            clean_subset = [c for c in noisy_cases if not c.get("is_noisy")]
            clean_fc = sum(
                1
                for c in clean_subset
                if bool((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("exact", False))
                and not bool((wn_preds["full"].get(str(c["id"])) or {}).get("exact", False))
            )
            wild_noisy_summary = {
                "seed": args.wild_noisy_seed,
                "source": args.wild_noisy_source.stem,
                "gen_stats": gen_stats,
                "slices": slices_out,
                "clean_false_corrections": clean_fc,
                "clean_total": len(clean_subset),
            }

        # Dimension 8: Multi-Turn Paragraph Continuity (--mode paragraph --sealed)
        paragraph_summary: Optional[Dict[str, Any]] = None
        if args.include_paragraphs and args.paragraphs_dataset.exists() and "--sealed" in v2_flags:
            para_cases = load_jsonl(args.paragraphs_dataset)
            total_para_sents = sum(len(p.get("sentences") or []) for p in para_cases)
            mixed_paras = sum(
                1
                for p in para_cases
                if any(contains_ascii_letter(str(s.get("expected", ""))) for s in (p.get("sentences") or []))
            )
            dataset_coverage.append(
                {
                    "dataset": args.paragraphs_dataset.stem,
                    "dimension": "Dim 8 (Paragraphs)",
                    "cases": len(para_cases),
                    "volume": f"{total_para_sents:,} sentences",
                    "mixed_count": mixed_paras,
                    "pure_cn_count": len(para_cases) - mixed_paras,
                }
            )
            sum_p = work_dir / "v2_paragraph_summary.json"
            _, paragraph_summary = run_mixed_bench(
                args.v2_bin,
                v2_flags,
                "paragraph",
                args.paragraphs_dataset,
                lexicon_bin_path,
                args.scheme,
                hotwords_path,
                gram_path,
                noise_path,
                args.noise_mode,
                ["--sealed"],
                None,
                sum_p,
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
    lexicon_source_label = f"lexicon.bin ({lexicon_bin_path})"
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
        dataset_coverage=dataset_coverage,
        wild_dataset_name=wild_dataset_name,
        multisource_dataset_name=multisource_dataset_name,
        wild_streaming_results=wild_streaming_results,
        wild_streaming_limit=args.streaming_wild_limit,
        fluency_cases=fl_cases,
        streaming_dataset_name=streaming_dataset_name,
        sealed_ood_summary=sealed_ood_summary,
        wild_noisy_summary=wild_noisy_summary,
        paragraph_summary=paragraph_summary,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        print(f"Wrote 5-dimension scorecard -> {args.output}")
    else:
        print(report_md)

    if args.json_output:
        static_json: Dict[str, Dict[str, Any]] = {}
        for ds_name, ds_map in static_results.items():
            static_json[ds_name] = {
                sys_name: {
                    "total": m.total,
                    "top1": m.top1,
                    "case_insensitive_top1": m.case_insensitive_top1,
                    "top5": m.top5,
                    "cer": m.cer,
                    "cer_edits": m.cer_edits,
                    "cer_ref_chars": m.cer_ref_chars,
                    "cn_target_total": m.cn_target_total,
                    "cn_hijack_fp": m.cn_hijack_fp,
                    "p50_ms": m.p50_ms,
                    "p95_ms": m.p95_ms,
                    "kspc": m.kspc,
                    "prefix_reach_hits": m.prefix_reach_hits,
                    "prefix_reach_total": m.prefix_reach_total,
                    "by_category": m.by_category,
                    "skipped_reason": m.skipped_reason,
                }
                for sys_name, m in ds_map.items()
            }
        payload = {
            "lexicon_bin": str(lexicon_bin_path),
            "neural_lm_enabled": neural_lm_active,
            "wild_dataset": wild_dataset_name,
            "dataset_coverage": dataset_coverage,
            "gates": [
                {"name": g.name, "rule": g.rule, "actual": g.actual, "passed": g.passed}
                for g in gates
            ],
            "static": static_json,
            "streaming": streaming_results,
            "streaming_wild": wild_streaming_results,
            "session": session_summary,
            "formatting": formatting_summary,
            "sealed_ood": sealed_ood_summary,
            "wild_noisy": wild_noisy_summary,
            "paragraph": paragraph_summary,
        }
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.strict and any(not g.passed for g in gates):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
