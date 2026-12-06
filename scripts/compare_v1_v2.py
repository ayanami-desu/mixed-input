#!/usr/bin/env python3
"""Side-by-side V1 vs V2 MixedInput benchmark comparison harness."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_V1_BIN = Path("/Users/hzx/Documents/mixed-input/macos/.build/release/mixed-bench")
DEFAULT_V2_ROOT = Path("/Users/hzx/Documents/mixed-input-v2")
DEFAULT_V2_BIN = DEFAULT_V2_ROOT / "macos" / ".build" / "release" / "mixed-bench"
DEFAULT_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_DB = DEFAULT_APP_SUPPORT / "lexicon.sqlite"
DEFAULT_GRAM = DEFAULT_APP_SUPPORT / "zh-hans-t-essay-bgw-compact.gram"
DEFAULT_SCHEME = DEFAULT_V2_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = DEFAULT_V2_ROOT / "config" / "user_hotwords.example.yaml"
DEFAULT_NOISE = DEFAULT_V2_ROOT / "ml" / "data" / "workspace_noise_500.txt"

DEFAULT_DATASETS: List[Tuple[str, Path]] = [
    ("benchmark_all", DEFAULT_V2_ROOT / "ml" / "data" / "benchmark_all.jsonl"),
    ("benchmark_heldout", DEFAULT_V2_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"),
    ("benchmark_fluency_v2", DEFAULT_V2_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl"),
]

# Candidate V2-only flags that Wave 2 MixedBenchCLI may expose; detected dynamically via `--help`.
KNOWN_V2_OPT_IN_FLAGS: Sequence[str] = (
    "--v2",
    "--use-v2",
    "--eval-extended",
    "--extended-v2",
)


@dataclass(frozen=True)
class PredictionRow:
    case_id: str
    category: str
    predicted: str
    top_candidates: List[str]
    latency_ms: float
    exact: bool
    cn_hijack_fp: bool


@dataclass(frozen=True)
class MetricsSummary:
    total: int
    top1: int
    top5: int
    cn_target_total: int
    cn_hijack_fp: int
    p50_ms: float
    p95_ms: float

    @property
    def top1_pct(self) -> float:
        return (self.top1 * 100.0 / self.total) if self.total else 0.0

    @property
    def top5_pct(self) -> float:
        return (self.top5 * 100.0 / self.total) if self.total else 0.0

    @property
    def fpr_pct(self) -> float:
        return (self.cn_hijack_fp * 100.0 / self.cn_target_total) if self.cn_target_total else 0.0


@dataclass(frozen=True)
class DatasetEvalResult:
    name: str
    dataset_path: Path
    cases: List[Dict[str, object]]
    predictions: Dict[str, PredictionRow]
    overall: MetricsSummary
    by_category: Dict[str, MetricsSummary]
    flags_used: List[str]
    noise_banner: Optional[str]


def contains_ascii_letter(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


def inspect_supported_flags(binary: Path) -> Set[str]:
    """Run `<binary> --help` to discover supported CLI flags without guessing."""
    proc = subprocess.run(
        [str(binary), "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return set(re.findall(r"--[a-zA-Z0-9][a-zA-Z0-9-]*", proc.stdout or ""))


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def compute_metrics(
    cases: Sequence[Dict[str, object]],
    predictions: Dict[str, PredictionRow],
) -> Tuple[MetricsSummary, Dict[str, MetricsSummary]]:
    latencies: List[float] = []
    total = 0
    top1 = 0
    top5 = 0
    cn_target_total = 0
    cn_hijack_fp = 0

    cat_buckets: Dict[str, Dict[str, int]] = {}

    for case in cases:
        cid = str(case["id"])
        cat = str(case.get("category") or "uncategorized")
        expected = str(case["expected"])
        pred = predictions.get(cid)
        pred_text = pred.predicted if pred else ""
        top_cands = pred.top_candidates if pred else []
        is_exact = pred.exact if pred else (pred_text == expected)
        in_top5 = expected in top_cands
        is_pure_cn = not contains_ascii_letter(expected)
        is_fp = is_pure_cn and contains_ascii_letter(pred_text)

        if pred is not None:
            latencies.append(pred.latency_ms)

        total += 1
        top1 += int(is_exact)
        top5 += int(in_top5)
        if is_pure_cn:
            cn_target_total += 1
            cn_hijack_fp += int(is_fp)

        bucket = cat_buckets.setdefault(
            cat,
            {"total": 0, "top1": 0, "top5": 0, "cn_total": 0, "cn_fp": 0},
        )
        bucket["total"] += 1
        bucket["top1"] += int(is_exact)
        bucket["top5"] += int(in_top5)
        if is_pure_cn:
            bucket["cn_total"] += 1
            bucket["cn_fp"] += int(is_fp)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = (
        sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
        if sorted_lat
        else 0.0
    )

    overall = MetricsSummary(
        total=total,
        top1=top1,
        top5=top5,
        cn_target_total=cn_target_total,
        cn_hijack_fp=cn_hijack_fp,
        p50_ms=p50,
        p95_ms=p95,
    )
    by_cat = {
        cat: MetricsSummary(
            total=b["total"],
            top1=b["top1"],
            top5=b["top5"],
            cn_target_total=b["cn_total"],
            cn_hijack_fp=b["cn_fp"],
            p50_ms=0.0,
            p95_ms=0.0,
        )
        for cat, b in sorted(cat_buckets.items())
    }
    return overall, by_cat


def run_bench_binary(
    binary: Path,
    supported_flags: Set[str],
    dataset_name: str,
    dataset_path: Path,
    cases: Sequence[Dict[str, object]],
    db_path: Path,
    scheme_path: Path,
    hotwords_path: Optional[Path],
    gram_path: Optional[Path],
    gram_weight: Optional[float],
    noise_path: Optional[Path],
    noise_mode: str,
    extra_args: Sequence[str],
    out_jsonl: Path,
) -> DatasetEvalResult:
    cmd: List[str] = [
        str(binary),
        "--db",
        str(db_path),
        "--scheme",
        str(scheme_path),
        "--dataset",
        str(dataset_path),
        "--output",
        str(out_jsonl),
    ]
    used_flags: List[str] = []

    if hotwords_path and hotwords_path.exists() and "--hotwords" in supported_flags:
        cmd.extend(["--hotwords", str(hotwords_path)])
    if gram_path and gram_path.exists() and "--gram" in supported_flags:
        cmd.extend(["--gram", str(gram_path)])
        if gram_weight is not None and "--gram-weight" in supported_flags:
            cmd.extend(["--gram-weight", str(gram_weight)])
    if noise_path and noise_path.exists() and "--workspace-noise" in supported_flags:
        cmd.extend(["--workspace-noise", str(noise_path)])
        if "--noise-mode" in supported_flags:
            cmd.extend(["--noise-mode", noise_mode])

    # Auto-enable V2 extended evaluation flags only when advertised by the binary.
    for opt_flag in KNOWN_V2_OPT_IN_FLAGS:
        if opt_flag in supported_flags and opt_flag not in extra_args:
            cmd.append(opt_flag)
            used_flags.append(opt_flag)

    # Pass user-specified extra args only if the binary supports the leading flag.
    i = 0
    while i < len(extra_args):
        tok = extra_args[i]
        if tok.startswith("--"):
            if tok in supported_flags:
                cmd.append(tok)
                used_flags.append(tok)
                if i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
                    cmd.append(extra_args[i + 1])
                    i += 2
                    continue
            else:
                # Gracefully skip unsupported V2-only flag (plus its value if any).
                if i + 1 < len(extra_args) and not extra_args[i + 1].startswith("--"):
                    i += 2
                    continue
        else:
            cmd.append(tok)
        i += 1

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark failed ({binary} on {dataset_name}, exit={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDERR:\n{proc.stderr}"
        )

    noise_banner: Optional[str] = None
    for line in (proc.stderr or "").splitlines():
        if "Workspace noise" in line:
            noise_banner = line.strip()
            break

    predictions: Dict[str, PredictionRow] = {}
    for row in load_jsonl(out_jsonl):
        cid = str(row["id"])
        predictions[cid] = PredictionRow(
            case_id=cid,
            category=str(row.get("category") or "uncategorized"),
            predicted=str(row.get("predicted") or ""),
            top_candidates=[str(x) for x in row.get("top_candidates", [])],
            latency_ms=float(row.get("latency_ms", 0.0)),
            exact=bool(row.get("exact", False)),
            cn_hijack_fp=bool(row.get("cn_hijack_fp", False)),
        )

    overall, by_cat = compute_metrics(cases, predictions)
    return DatasetEvalResult(
        name=dataset_name,
        dataset_path=dataset_path,
        cases=list(cases),
        predictions=predictions,
        overall=overall,
        by_category=by_cat,
        flags_used=used_flags,
        noise_banner=noise_banner,
    )


def fmt_ratio(hits: int, total: int) -> str:
    if total == 0:
        return "0/0 (N/A)"
    return f"{hits}/{total} ({hits * 100.0 / total:.1f}%)"


def fmt_delta_pp(v1_pct: float, v2_pct: float, invert_good: bool = False) -> str:
    diff = v2_pct - v1_pct
    if abs(diff) < 0.05:
        return "0.0 pp"
    sign = "+" if diff > 0 else ""
    marker = ""
    if invert_good:
        marker = " (better)" if diff < 0 else " (worse)"
    return f"{sign}{diff:.1f} pp{marker}"


def fmt_delta_ms(v1_ms: float, v2_ms: float) -> str:
    diff = v2_ms - v1_ms
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.2f} ms"


def escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def build_markdown_report(
    pairs: Sequence[Tuple[DatasetEvalResult, Optional[DatasetEvalResult]]],
    v1_bin: Path,
    v2_bin: Optional[Path],
    db_path: Path,
    gram_path: Optional[Path],
    noise_path: Optional[Path],
    noise_mode: str,
    max_examples: int,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: List[str] = [
        "# MixedInput V1 vs V2 Benchmark Comparison Report",
        "",
        f"- Generated: `{now_str}`",
        f"- V1 binary: `{v1_bin}`",
        f"- V2 binary: `{v2_bin}`" if v2_bin else "- V2 binary: *(not run / `--v1-only`)*",
        f"- Lexicon DB: `{db_path}`",
        f"- Rime `.gram`: `{gram_path}`" if gram_path and gram_path.exists() else "- Rime `.gram`: *(disabled)*",
        f"- Workspace noise: `{noise_path}` (`{noise_mode}`)" if noise_path and noise_path.exists() else "- Workspace noise: *(disabled)*",
        "",
        "## Overall Summary",
        "",
    ]

    if v2_bin is not None:
        lines.extend([
            "| Dataset | Cases | V1 Top-1 | V2 Top-1 | Δ Top-1 | V1 Top-5 | V2 Top-5 | Δ Top-5 | V1 CN-FPR | V2 CN-FPR | Δ FPR | V1 P50/P95 | V2 P50/P95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for v1_res, v2_res in pairs:
            assert v2_res is not None
            o1, o2 = v1_res.overall, v2_res.overall
            lines.append(
                f"| `{v1_res.name}` | {o1.total} "
                f"| {fmt_ratio(o1.top1, o1.total)} | {fmt_ratio(o2.top1, o2.total)} | {fmt_delta_pp(o1.top1_pct, o2.top1_pct)} "
                f"| {fmt_ratio(o1.top5, o1.total)} | {fmt_ratio(o2.top5, o2.total)} | {fmt_delta_pp(o1.top5_pct, o2.top5_pct)} "
                f"| {fmt_ratio(o1.cn_hijack_fp, o1.cn_target_total)} | {fmt_ratio(o2.cn_hijack_fp, o2.cn_target_total)} | {fmt_delta_pp(o1.fpr_pct, o2.fpr_pct, invert_good=True)} "
                f"| {o1.p50_ms:.2f}/{o1.p95_ms:.2f} ms | {o2.p50_ms:.2f}/{o2.p95_ms:.2f} ms |"
            )
    else:
        lines.extend([
            "| Dataset | Cases | V1 Top-1 | V1 Top-5 | V1 CN-FPR | V1 P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for v1_res, _ in pairs:
            o1 = v1_res.overall
            lines.append(
                f"| `{v1_res.name}` | {o1.total} "
                f"| {fmt_ratio(o1.top1, o1.total)} | {fmt_ratio(o1.top5, o1.total)} "
                f"| {fmt_ratio(o1.cn_hijack_fp, o1.cn_target_total)} | {o1.p50_ms:.2f} / {o1.p95_ms:.2f} ms |"
            )

    for v1_res, v2_res in pairs:
        lines.extend(["", f"## Dataset: `{v1_res.name}` ({v1_res.overall.total} cases)", ""])
        if v1_res.noise_banner:
            lines.append(f"- V1 {v1_res.noise_banner}")
        if v2_res is not None:
            if v2_res.noise_banner:
                lines.append(f"- V2 {v2_res.noise_banner}")
            v2_flags_str = " ".join(v2_res.flags_used) if v2_res.flags_used else "(default)"
            v1_flags_str = " ".join(v1_res.flags_used) if v1_res.flags_used else "(v1 fallback: none)"
            lines.append(f"- Flags: V1 `{v1_flags_str}` | V2 `{v2_flags_str}`")
            lines.append(
                f"- Latency delta: P50 {fmt_delta_ms(v1_res.overall.p50_ms, v2_res.overall.p50_ms)}, "
                f"P95 {fmt_delta_ms(v1_res.overall.p95_ms, v2_res.overall.p95_ms)}"
            )
        lines.append("")

        all_cats = sorted(set(v1_res.by_category.keys()) | (set(v2_res.by_category.keys()) if v2_res else set()))
        if v2_res is not None:
            lines.extend([
                "| Category | N | V1 Top-1 | V2 Top-1 | Δ Top-1 | V1 Top-5 | V2 Top-5 | Δ Top-5 | V1 CN-FP | V2 CN-FP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for cat in all_cats:
                c1 = v1_res.by_category.get(cat, MetricsSummary(0, 0, 0, 0, 0, 0.0, 0.0))
                c2 = v2_res.by_category.get(cat, MetricsSummary(0, 0, 0, 0, 0, 0.0, 0.0))
                fp1 = f"{c1.cn_hijack_fp}/{c1.cn_target_total}" if c1.cn_target_total else "-"
                fp2 = f"{c2.cn_hijack_fp}/{c2.cn_target_total}" if c2.cn_target_total else "-"
                lines.append(
                    f"| `{cat}` | {c1.total or c2.total} "
                    f"| {fmt_ratio(c1.top1, c1.total)} | {fmt_ratio(c2.top1, c2.total)} | {fmt_delta_pp(c1.top1_pct, c2.top1_pct)} "
                    f"| {fmt_ratio(c1.top5, c1.total)} | {fmt_ratio(c2.top5, c2.total)} | {fmt_delta_pp(c1.top5_pct, c2.top5_pct)} "
                    f"| {fp1} | {fp2} |"
                )

            improved = []
            regressed = []
            for case in v1_res.cases:
                cid = str(case["id"])
                p1 = v1_res.predictions.get(cid)
                p2 = v2_res.predictions.get(cid)
                if not p1 or not p2:
                    continue
                if not p1.exact and p2.exact:
                    improved.append((case, p1, p2))
                elif p1.exact and not p2.exact:
                    regressed.append((case, p1, p2))

            lines.extend(["", f"### Top Improved Examples ({len(improved)} total)", ""])
            if improved:
                lines.extend([
                    "| ID | Category | Raw Code | Expected | V1 Predicted | V2 Predicted |",
                    "|---|---|---|---|---|---|",
                ])
                for case, p1, p2 in improved[:max_examples]:
                    lines.append(
                        f"| `{case['id']}` | `{case.get('category', '')}` | `{escape_md(str(case['raw_code']))}` "
                        f"| {escape_md(str(case['expected']))} | {escape_md(p1.predicted)} | {escape_md(p2.predicted)} |"
                    )
            else:
                lines.append("*(None)*")

            lines.extend(["", f"### Top Regressed Examples ({len(regressed)} total)", ""])
            if regressed:
                lines.extend([
                    "| ID | Category | Raw Code | Expected | V1 Predicted | V2 Predicted |",
                    "|---|---|---|---|---|---|",
                ])
                for case, p1, p2 in regressed[:max_examples]:
                    lines.append(
                        f"| `{case['id']}` | `{case.get('category', '')}` | `{escape_md(str(case['raw_code']))}` "
                        f"| {escape_md(str(case['expected']))} | {escape_md(p1.predicted)} | {escape_md(p2.predicted)} |"
                    )
            else:
                lines.append("*(None)*")
        else:
            lines.extend([
                "| Category | N | V1 Top-1 | V1 Top-5 | V1 CN-FP |",
                "|---|---:|---:|---:|---:|",
            ])
            for cat in all_cats:
                c1 = v1_res.by_category[cat]
                fp1 = f"{c1.cn_hijack_fp}/{c1.cn_target_total}" if c1.cn_target_total else "-"
                lines.append(
                    f"| `{cat}` | {c1.total} "
                    f"| {fmt_ratio(c1.top1, c1.total)} | {fmt_ratio(c1.top5, c1.total)} | {fp1} |"
                )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run V1 vs V2 mixed-bench side-by-side and generate a Markdown comparison report."
    )
    parser.add_argument("--v1-bin", type=Path, default=DEFAULT_V1_BIN, help="Path to V1 mixed-bench binary")
    parser.add_argument("--v2-bin", type=Path, default=DEFAULT_V2_BIN, help="Path to V2 mixed-bench binary")
    parser.add_argument("--v1-only", action="store_true", help="Run only V1 baseline (useful before V2 is built)")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to lexicon.sqlite")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME, help="Path to xiaohe.json")
    parser.add_argument("--hotwords", type=Path, default=DEFAULT_HOTWORDS, help="Path to hotwords YAML")
    parser.add_argument("--gram", type=Path, default=DEFAULT_GRAM, help="Path to Rime .gram file")
    parser.add_argument("--no-gram", action="store_true", help="Disable Rime .gram language model")
    parser.add_argument("--gram-weight", type=float, default=None, help="Optional --gram-weight override")
    parser.add_argument("--workspace-noise", type=Path, default=DEFAULT_NOISE, help="Path to workspace_noise_500.txt")
    parser.add_argument("--noise-mode", choices=["tiered", "naive"], default="tiered")
    parser.add_argument(
        "--dataset",
        action="append",
        type=Path,
        default=None,
        help="Optional custom dataset JSONL (repeatable). Defaults to all, heldout, and fluency_v2.",
    )
    parser.add_argument(
        "--v2-args",
        type=str,
        default="",
        help="Optional whitespace-separated extra CLI args for V2 (e.g. '--use-v2 --eval-extended'); ignored by V1 if unsupported.",
    )
    parser.add_argument(
        "--v2-extra-arg",
        action="append",
        default=[],
        help="Extra flag/value passed only to V2 if supported by V2 --help (use --v2-extra-arg=--flag for dashed values).",
    )
    parser.add_argument("--max-examples", type=int, default=15, help="Max improved/regressed examples per dataset")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional directory to keep raw prediction JSONLs")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Write Markdown report to this path")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.v1_bin.exists():
        print(f"Error: V1 mixed-bench binary not found at {args.v1_bin}", file=sys.stderr)
        return 2
    if not args.v1_only and not args.v2_bin.exists():
        print(
            f"Error: V2 mixed-bench binary not found at {args.v2_bin}\n"
            f"Build V2 first (`cd /Users/hzx/Documents/mixed-input-v2/macos && swift build -c release --product mixed-bench`) "
            f"or pass --v1-only for a V1 baseline report.",
            file=sys.stderr,
        )
        return 2
    if not args.db.exists():
        print(f"Error: lexicon SQLite DB not found at {args.db}", file=sys.stderr)
        return 2
    if not args.scheme.exists():
        print(f"Error: Shuangpin scheme not found at {args.scheme}", file=sys.stderr)
        return 2

    gram_path: Optional[Path] = None if args.no_gram else args.gram
    if gram_path is not None and not gram_path.exists():
        gram_path = None

    hotwords_path: Optional[Path] = args.hotwords if args.hotwords and args.hotwords.exists() else None
    noise_path: Optional[Path] = (
        args.workspace_noise if args.workspace_noise and args.workspace_noise.exists() else None
    )

    if args.dataset:
        datasets = [(p.stem, p) for p in args.dataset]
    else:
        datasets = DEFAULT_DATASETS

    for name, path in datasets:
        if not path.exists():
            print(f"Error: dataset `{name}` not found at {path}", file=sys.stderr)
            return 2

    v1_flags = inspect_supported_flags(args.v1_bin)
    v2_flags = inspect_supported_flags(args.v2_bin) if not args.v1_only else set()
    v2_extra = list(shlex.split(args.v2_args)) + list(args.v2_extra_arg)

    def run_all(work_dir: Path) -> List[Tuple[DatasetEvalResult, Optional[DatasetEvalResult]]]:
        pairs: List[Tuple[DatasetEvalResult, Optional[DatasetEvalResult]]] = []
        for name, ds_path in datasets:
            cases = load_jsonl(ds_path)
            v1_out = work_dir / f"v1_{name}.jsonl"
            v1_res = run_bench_binary(
                binary=args.v1_bin,
                supported_flags=v1_flags,
                dataset_name=name,
                dataset_path=ds_path,
                cases=cases,
                db_path=args.db,
                scheme_path=args.scheme,
                hotwords_path=hotwords_path,
                gram_path=gram_path,
                gram_weight=args.gram_weight,
                noise_path=noise_path,
                noise_mode=args.noise_mode,
                extra_args=v2_extra,  # gracefully filtered out if V1 lacks them
                out_jsonl=v1_out,
            )
            v2_res: Optional[DatasetEvalResult] = None
            if not args.v1_only:
                v2_out = work_dir / f"v2_{name}.jsonl"
                v2_res = run_bench_binary(
                    binary=args.v2_bin,
                    supported_flags=v2_flags,
                    dataset_name=name,
                    dataset_path=ds_path,
                    cases=cases,
                    db_path=args.db,
                    scheme_path=args.scheme,
                    hotwords_path=hotwords_path,
                    gram_path=gram_path,
                    gram_weight=args.gram_weight,
                    noise_path=noise_path,
                    noise_mode=args.noise_mode,
                    extra_args=v2_extra,
                    out_jsonl=v2_out,
                )
            pairs.append((v1_res, v2_res))
        return pairs

    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        pairs = run_all(args.work_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="mixed_v1_v2_") as tmp_dir:
            pairs = run_all(Path(tmp_dir))

    report = build_markdown_report(
        pairs=pairs,
        v1_bin=args.v1_bin,
        v2_bin=None if args.v1_only else args.v2_bin,
        db_path=args.db,
        gram_path=gram_path,
        noise_path=noise_path,
        noise_mode=args.noise_mode,
        max_examples=args.max_examples,
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"Wrote comparison report -> {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
