"""CLI argument parsing and profile-based dimension orchestration for MixedInput eval_suite."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import models
from .compare import build_comparison
from .fingerprint import collect_fingerprint
from .gates import build_coverage_entry, evaluate_gates
from .models import (
    BENCH_ROOT,
    StaticSystemMetrics,
    compute_static_from_predictions,
    contains_ascii_letter,
    load_jsonl,
)
from .runners import (
    capture_engine_rss_mb,
    inspect_supported_flags,
    run_mixed_bench,
    select_wild_streaming_cases,
    try_run_rime_static,
    try_run_rime_streaming,
)
from .scorecard import build_json_payload, build_scorecard_markdown

LOCAL_REPLAY_DATASET_NAME = "local_personal_replay (cold-start)"

PROFILES: Tuple[str, ...] = ("quick", "dev", "milestone", "external")


@dataclass(frozen=True)
class EvalContext:
    args: argparse.Namespace
    lexicon_bin_path: Path
    models_dir: Optional[Path]
    hotwords_path: Optional[Path]
    noise_path: Optional[Path]
    bench_flags: Set[str]
    use_neural: bool
    variants: Tuple[Tuple[str, Tuple[str, ...]], ...]
    rime_single_ok: bool
    work_dir: Path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Multi-Dimension Evaluator & Multi-Profile Scorecard for MixedInput."
    )
    parser.add_argument(
        "--profile",
        choices=PROFILES,
        default="dev",
        help=(
            "Evaluation profile: "
            "'quick' (Core regression guards + Heldout streaming), "
            "'dev' (Core + Dev wild/multisource, strict zero-lockbox isolation, default), "
            "'milestone' (Full 9-dimension lockbox incl. Sealed OOD, Wild-Noisy, Paragraphs & External CS), "
            "'external' (Dim 9 External CS only)"
        ),
    )
    parser.add_argument("--bench-bin", type=Path, default=models.DEFAULT_BENCH_BIN, help="Path to mixed-bench binary")
    parser.add_argument("--lexicon-bin", type=Path, default=models.DEFAULT_LEXICON_BIN, help="Path to lexicon.bin")
    parser.add_argument("--models-dir", type=Path, default=models.DEFAULT_MODELS_DIR, help="Path to neural models directory (models/neural)")
    parser.add_argument("--no-neural", action="store_true", help="Disable NeuralEngine (run LexiconEngine only)")
    parser.add_argument("--with-no-fuzzy", action="store_true", help="Also run --no-fuzzy ablation alongside Full")
    parser.add_argument("--with-4way-fuzzy", action="store_true", help="Run 4-way fuzzy ablation (Off / Lexicon-only / Neural-only / Full) on Dim 3 Fluency")
    parser.add_argument("--with-interaction", action="store_true", help="Run real Mach XPC interaction benchmark (Dim 2C: Echo-First, Candidate Paint, Backspace cache, Burst)")
    parser.add_argument("--interaction-gap-ms", type=int, default=0, help="Inter-keystroke delay in ms for --with-interaction ANE DVFS sweep (default: 0)")
    parser.add_argument("--no-trace", action="store_true", help="Disable automatic DecodeTrace stage drop-off capture on benchmark_heldout")
    parser.add_argument("--trace-all", action="store_true", help="Capture DecodeTrace stage drop-off on all Core static datasets (benchmark_all, benchmark_heldout, benchmark_real_pain)")
    parser.add_argument("--strict-assets", action="store_true", help="Abort if neural lexicon/rescorer fail to load instead of silently degrading (auto-enabled by --strict)")
    parser.add_argument("--stream-limit", type=int, default=210, help="Candidate budget for streaming evaluation (default: 210, matching production InputSessionCoordinator)")
    parser.add_argument("--sealed-with-env", action="store_true", help="Pass global hotwords & workspace noise into Dim 6/8 sealed runs (default: clean zero-hotword/zero-noise sealed runs)")
    parser.add_argument("--with-rime", action="store_true", help="Also run Rime Single-Shot / Oracle-Seg baselines")
    parser.add_argument("--rime-bin", type=Path, default=models.DEFAULT_RIME_BIN, help="Path to rime_eval binary")
    parser.add_argument("--rime-shared", type=Path, default=models.DEFAULT_RIME_SHARED, help="Rime shared data dir")
    parser.add_argument("--rime-user", type=Path, default=models.DEFAULT_RIME_USER, help="Rime user data dir")
    parser.add_argument("--oracle-script", type=Path, default=models.DEFAULT_ORACLE_SCRIPT, help="Path to make_oracle.py")
    parser.add_argument("--scheme", type=Path, default=models.DEFAULT_SCHEME, help="Path to xiaohe.json")
    parser.add_argument("--hotwords", type=Path, default=models.DEFAULT_HOTWORDS, help="Path to hotwords YAML")
    parser.add_argument("--workspace-noise", type=Path, default=models.DEFAULT_NOISE, help="Path to workspace_noise_500.txt")
    parser.add_argument("--noise-mode", choices=["filtered", "naive"], default="filtered")

    # Dataset path overrides
    parser.add_argument("--streaming-dataset", type=Path, default=models.DEFAULT_STREAMING_DATASET)
    parser.add_argument("--wild-dataset", type=Path, default=None, help="Override wild blind dataset path")
    parser.add_argument(
        "--streaming-wild-limit",
        type=int,
        default=models.DEFAULT_STREAMING_WILD_LIMIT,
        help=f"Max stratified/longest wild clauses for Dim 2 Wild Streaming (default: {models.DEFAULT_STREAMING_WILD_LIMIT}; 0 disables)",
    )
    parser.add_argument("--fluency-dataset", type=Path, default=models.DEFAULT_FLUENCY_DATASET)
    parser.add_argument("--cn-hijack-dataset", type=Path, default=models.DEFAULT_CN_HIJACK_DATASET)
    parser.add_argument("--sessions-dataset", type=Path, default=models.DEFAULT_SESSIONS_DATASET)
    parser.add_argument("--formatting-dataset", type=Path, default=models.DEFAULT_FORMATTING_DATASET)
    parser.add_argument("--sealed-dataset", type=Path, default=models.DEFAULT_SEALED_OOD_DATASET)
    parser.add_argument("--wild-noisy-seed", type=int, default=models.DEFAULT_WILD_NOISY_SEED, help=f"RNG seed for Dim 7 Wild-Noisy in milestone profile (default: {models.DEFAULT_WILD_NOISY_SEED})")
    parser.add_argument("--wild-noisy-limit", type=int, default=models.DEFAULT_WILD_NOISY_LIMIT)
    parser.add_argument("--wild-noisy-source", type=Path, default=models.DEFAULT_WILD_DATASET)
    parser.add_argument("--paragraphs-dataset", type=Path, default=models.DEFAULT_PARAGRAPHS_DATASET)
    parser.add_argument("--local-replay", type=Path, default=None, help="Optional local-only replay JSONL (cold-start against lexicon.bin)")

    # Dim 9 External CS options
    parser.add_argument("--external-cache-dir", type=Path, default=models.DEFAULT_EXTERNAL_CACHE_DIR, help="Local gitignored cache dir for external repos")
    parser.add_argument("--chieng-dir", type=Path, default=None, help="Existing local clone of LingLing0117/ChiEngMixBench")
    parser.add_argument("--lfang-dir", type=Path, default=None, help="Existing local clone of lfang1/CodeSwitchingResearch")
    parser.add_argument("--external-datasets", choices=("both", "chieng", "lfang"), default="both")
    parser.add_argument("--chieng-split", choices=("all", "strict"), default="all")
    parser.add_argument("--no-external-cn-control", action="store_true", help="Skip pure-CN control slices in Dim 9")
    parser.add_argument("--fetch-external", action="store_true", help="Shallow-clone missing external repos into --external-cache-dir")

    # Output, archival & comparison
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any Hard Red-Line Gate fails")
    parser.add_argument("--tag", type=str, default=None, help="Optional suffix tag for auto-archived report filenames")
    parser.add_argument("--archive-dir", type=Path, default=models.DEFAULT_ARCHIVE_DIR, help="Auto-archive directory for Markdown & JSON scorecards")
    parser.add_argument("--no-archive", action="store_true", help="Disable auto-archiving to ml/artifacts/eval/")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Explicit Markdown scorecard output path")
    parser.add_argument("--json-output", type=Path, default=None, help="Explicit machine-readable JSON output path")
    parser.add_argument("--compare", type=Path, default=None, help="Baseline scorecard JSON to diff against")
    return parser.parse_args(argv)


def _run_bench(
    ctx: EvalContext,
    mode: str,
    dataset_path: Path,
    extra_args: Sequence[str],
    out_jsonl: Optional[Path],
    summary_json: Optional[Path],
    *,
    clean_env: bool = False,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    effective_extra: List[str] = list(extra_args)
    if (ctx.args.strict or ctx.args.strict_assets) and "--strict-assets" in ctx.bench_flags:
        if "--strict-assets" not in effective_extra:
            effective_extra.append("--strict-assets")
    if mode == "streaming" and "--stream-limit" in ctx.bench_flags:
        if "--stream-limit" not in effective_extra:
            effective_extra.extend(["--stream-limit", str(ctx.args.stream_limit)])
    return run_mixed_bench(
        ctx.args.bench_bin,
        ctx.bench_flags,
        mode,
        dataset_path,
        ctx.lexicon_bin_path,
        ctx.args.scheme,
        None if clean_env else ctx.hotwords_path,
        None if clean_env else ctx.noise_path,
        ctx.args.noise_mode,
        effective_extra,
        out_jsonl,
        summary_json,
        models_dir=ctx.models_dir,
        use_neural=ctx.use_neural,
    )


def _resolve_static_datasets(
    args: argparse.Namespace,
) -> Tuple[List[Tuple[str, Path]], Optional[str], Optional[Path], Optional[str]]:
    if args.profile == "external":
        return [], None, None, None

    static_datasets: List[Tuple[str, Path]] = [
        item for item in models.DEFAULT_STATIC_DATASETS if item[0] != "benchmark_wild_blind"
    ]

    wild_dataset_name: Optional[str] = None
    wild_dataset_path: Optional[Path] = None
    multisource_dataset_name: Optional[str] = None

    if args.profile in ("dev", "milestone"):
        if args.wild_dataset is not None:
            if not args.wild_dataset.exists():
                print(f"Error: --wild-dataset not found at {args.wild_dataset}", file=sys.stderr)
                raise SystemExit(2)
            wild_dataset_path = args.wild_dataset
            wild_dataset_name = (
                "benchmark_wild_blind"
                if args.wild_dataset.resolve() == models.DEFAULT_WILD_DATASET.resolve()
                else args.wild_dataset.stem
            )
        elif models.DEFAULT_WILD_DATASET.exists():
            wild_dataset_path = models.DEFAULT_WILD_DATASET
            wild_dataset_name = "benchmark_wild_blind"

        if wild_dataset_path is not None and wild_dataset_name is not None:
            static_datasets.append((wild_dataset_name, wild_dataset_path))

        if models.DEFAULT_MULTISOURCE_DATASET.exists():
            if wild_dataset_path is None or wild_dataset_path.resolve() != models.DEFAULT_MULTISOURCE_DATASET.resolve():
                multisource_dataset_name = "real_multisource_heldout"
                static_datasets.append((multisource_dataset_name, models.DEFAULT_MULTISOURCE_DATASET))

        if args.cn_hijack_dataset is not None and args.cn_hijack_dataset.exists():
            static_datasets.append(("benchmark_cn_hijack_guard", args.cn_hijack_dataset))

    if args.local_replay is not None:
        if not args.local_replay.exists():
            print(f"Error: --local-replay dataset not found at {args.local_replay}", file=sys.stderr)
            raise SystemExit(2)
        static_datasets.append((LOCAL_REPLAY_DATASET_NAME, args.local_replay))

    return static_datasets, wild_dataset_name, wild_dataset_path, multisource_dataset_name


def _summarize_trace_report(raw_trace: Dict[str, Any]) -> Dict[str, Any]:
    by_cat_outcomes: Dict[str, Dict[str, int]] = {}
    for err in raw_trace.get("error_cases") or []:
        if not isinstance(err, dict):
            continue
        cat = str(err.get("category") or "unknown")
        outcome = str((err.get("analysis") or {}).get("outcome") or "unknown")
        cat_map = by_cat_outcomes.setdefault(cat, {})
        cat_map[outcome] = cat_map.get(outcome, 0) + 1
    return {
        "total_cases": int(raw_trace.get("total_cases", 0)),
        "outcome_counts": dict(raw_trace.get("outcome_counts") or {}),
        "stage_recall_exact": dict(raw_trace.get("stage_recall_exact") or {}),
        "stage_recall_ci": dict(raw_trace.get("stage_recall_ci") or {}),
        "in_rescorer_budget_exact": int(raw_trace.get("in_rescorer_budget_exact", 0)),
        "in_rescorer_budget_ci": int(raw_trace.get("in_rescorer_budget_ci", 0)),
        "by_category_error_outcomes": by_cat_outcomes,
    }


def _run_dim1_static(
    ctx: EvalContext,
    static_datasets: Sequence[Tuple[str, Path]],
    wild_dataset_name: Optional[str],
    dataset_coverage: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, StaticSystemMetrics]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    static_results: Dict[str, Dict[str, StaticSystemMetrics]] = {}
    all_cases_cache: List[Dict[str, Any]] = []
    wild_cases_cache: List[Dict[str, Any]] = []
    trace_summaries: Dict[str, Dict[str, Any]] = {}
    trace_targets: Set[str] = set()
    if not ctx.args.no_trace and ctx.use_neural and "--trace-json" in ctx.bench_flags:
        trace_targets.add("benchmark_heldout")
        if ctx.args.trace_all:
            trace_targets.update({"benchmark_all", "benchmark_real_pain"})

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

        if ctx.rime_single_ok:
            for sys_name, seq_flag in (("Rime Single-Shot", False), ("Rime Oracle-Seg", True)):
                ds_map[sys_name] = try_run_rime_static(
                    sys_name,
                    ctx.args.rime_bin,
                    ctx.args.rime_shared,
                    ctx.args.rime_user,
                    ctx.args.oracle_script,
                    ctx.lexicon_bin_path,
                    ds_name,
                    ds_path,
                    cases,
                    sequential=seq_flag,
                    work_dir=ctx.work_dir,
                )

        safe_ds = re.sub(r"[^a-zA-Z0-9_]+", "_", ds_name)
        for sys_label, extra in ctx.variants:
            tag = "nofuzzy" if extra else "full"
            out_p = ctx.work_dir / f"bench_{tag}_{safe_ds}.jsonl"
            sum_p = ctx.work_dir / f"bench_{tag}_{safe_ds}_summary.json"
            run_extra = list(extra)
            trace_p: Optional[Path] = None
            if sys_label == "MixedInput (Full)" and ds_name in trace_targets:
                trace_p = ctx.work_dir / f"bench_{tag}_{safe_ds}_trace.json"
                run_extra.extend(["--trace-json", str(trace_p)])
            rows, sum_json = _run_bench(ctx, "static", ds_path, run_extra, out_p, sum_p)
            preds = {str(r["id"]): r for r in (rows or [])}
            ds_map[sys_label] = compute_static_from_predictions(sys_label, ds_name, cases, preds, sum_json)
            if trace_p is not None and trace_p.exists():
                try:
                    raw_trace = json.loads(trace_p.read_text(encoding="utf-8"))
                    if isinstance(raw_trace, dict):
                        trace_summaries[ds_name] = _summarize_trace_report(raw_trace)
                except Exception:
                    pass

        static_results[ds_name] = ds_map

    return static_results, all_cases_cache, wild_cases_cache, trace_summaries


def _run_dim2c_interaction(
    ctx: EvalContext,
) -> Optional[Dict[str, Any]]:
    if not ctx.args.with_interaction or not ctx.args.streaming_dataset.exists():
        return None
    extra: List[str] = []
    if ctx.args.interaction_gap_ms > 0 and "--gap-ms" in ctx.bench_flags:
        extra.extend(["--gap-ms", str(ctx.args.interaction_gap_ms)])
    sum_p = ctx.work_dir / "bench_full_interaction_summary.json"
    _, sum_json = _run_bench(ctx, "interaction", ctx.args.streaming_dataset, extra, None, sum_p)
    if isinstance(sum_json, dict) and sum_json.get("engine_rss_mb") is None:
        sum_json["engine_rss_mb"] = capture_engine_rss_mb()
    return sum_json


def _run_dim2_streaming(
    ctx: EvalContext,
    dataset_coverage: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    streaming_results: Dict[str, Dict[str, Any]] = {}
    streaming_dataset_name = ctx.args.streaming_dataset.stem
    if ctx.args.streaming_dataset.exists():
        stream_cases = load_jsonl(ctx.args.streaming_dataset)
        dataset_coverage.append(
            build_coverage_entry(streaming_dataset_name, "Dim 2 (Streaming)", stream_cases, kind="decoding")
        )
        if ctx.rime_single_ok:
            rime_stream = try_run_rime_streaming(
                ctx.args.rime_bin,
                ctx.args.rime_shared,
                ctx.args.rime_user,
                ctx.args.streaming_dataset,
                ctx.work_dir,
                tag="streaming_heldout",
            )
            if rime_stream:
                streaming_results["Rime Single-Shot"] = rime_stream
        for sys_label, extra in ctx.variants:
            tag = "nofuzzy" if extra else "full"
            sum_p = ctx.work_dir / f"bench_{tag}_streaming_summary.json"
            _, sum_json = _run_bench(ctx, "streaming", ctx.args.streaming_dataset, extra, None, sum_p)
            if sum_json:
                streaming_results[sys_label] = sum_json
    return streaming_results, streaming_dataset_name


def _run_dim2b_wild_streaming(
    ctx: EvalContext,
    wild_cases_cache: Sequence[Dict[str, Any]],
    wild_dataset_name: Optional[str],
    wild_dataset_path: Optional[Path],
    static_results: Dict[str, Dict[str, StaticSystemMetrics]],
    dataset_coverage: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    wild_streaming_results: Dict[str, Dict[str, Any]] = {}
    if not (wild_cases_cache and ctx.args.streaming_wild_limit > 0 and wild_dataset_name and wild_dataset_path):
        return wild_streaming_results

    wild_stream_cases = select_wild_streaming_cases(wild_cases_cache, ctx.args.streaming_wild_limit)
    is_full_wild = len(wild_stream_cases) == len(wild_cases_cache)
    if is_full_wild:
        wild_stream_path = wild_dataset_path
        wild_cov_name = wild_dataset_name
    else:
        wild_stream_path = ctx.work_dir / "wild_streaming_subset.jsonl"
        with wild_stream_path.open("w", encoding="utf-8") as fh:
            for row in wild_stream_cases:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        wild_cov_name = f"{wild_dataset_name} (stratified subset)"

    dataset_coverage.append(
        build_coverage_entry(wild_cov_name, "Dim 2 (Wild Streaming)", wild_stream_cases, kind="decoding")
    )

    if ctx.rime_single_ok:
        rime_wild_stream = try_run_rime_streaming(
            ctx.args.rime_bin,
            ctx.args.rime_shared,
            ctx.args.rime_user,
            wild_stream_path,
            ctx.work_dir,
            tag="streaming_wild",
        )
        if rime_wild_stream:
            wild_streaming_results["Rime Single-Shot"] = rime_wild_stream

    for sys_label, extra in ctx.variants:
        tag = "nofuzzy" if extra else "full"
        sum_p = ctx.work_dir / f"bench_{tag}_wild_streaming_summary.json"
        _, sum_json = _run_bench(ctx, "streaming", wild_stream_path, extra, None, sum_p)
        if sum_json:
            if is_full_wild:
                static_metric = static_results.get(wild_dataset_name, {}).get(sys_label)
                if static_metric and static_metric.kspc is not None:
                    sum_json["kspc"] = static_metric.kspc
            else:
                kspc_sum_p = ctx.work_dir / f"bench_{tag}_wild_streaming_static_kspc.json"
                _, kspc_sum = _run_bench(ctx, "static", wild_stream_path, extra, None, kspc_sum_p)
                if kspc_sum and "kspc" in kspc_sum:
                    sum_json["kspc"] = float(kspc_sum["kspc"])
            wild_streaming_results[sys_label] = sum_json
    return wild_streaming_results


def _run_dim3_fluency(
    ctx: EvalContext,
    dataset_coverage: List[Dict[str, Any]],
) -> Tuple[
    Optional[StaticSystemMetrics],
    Optional[StaticSystemMetrics],
    List[Dict[str, Any]],
    Optional[Dict[str, StaticSystemMetrics]],
]:
    fluency_no_fuzzy: Optional[StaticSystemMetrics] = None
    fluency_full: Optional[StaticSystemMetrics] = None
    fluency_4way: Optional[Dict[str, StaticSystemMetrics]] = None
    fl_cases: List[Dict[str, Any]] = []
    if ctx.args.fluency_dataset.exists():
        fl_cases = load_jsonl(ctx.args.fluency_dataset)
        dataset_coverage.append(
            build_coverage_entry(ctx.args.fluency_dataset.stem, "Dim 3 (Error Tolerance)", fl_cases, kind="decoding")
        )
        for sys_label, extra in ctx.variants:
            tag = "nofuzzy" if extra else "full"
            out_p = ctx.work_dir / f"bench_{tag}_fluency.jsonl"
            sum_p = ctx.work_dir / f"bench_{tag}_fluency_summary.json"
            rows, sum_json = _run_bench(ctx, "static", ctx.args.fluency_dataset, extra, out_p, sum_p)
            preds = {str(r["id"]): r for r in (rows or [])}
            m = compute_static_from_predictions(sys_label, "benchmark_fluency_v2", fl_cases, preds, sum_json)
            if extra:
                fluency_no_fuzzy = m
            else:
                fluency_full = m

        if ctx.args.with_4way_fuzzy:
            fluency_4way = {}
            if fluency_no_fuzzy is not None:
                fluency_4way["A: No-Fuzzy (Both Off)"] = fluency_no_fuzzy
            else:
                out_p = ctx.work_dir / "bench_4way_a_fluency.jsonl"
                sum_p = ctx.work_dir / "bench_4way_a_fluency_summary.json"
                rows, sum_json = _run_bench(ctx, "static", ctx.args.fluency_dataset, ["--no-fuzzy"], out_p, sum_p)
                preds = {str(r["id"]): r for r in (rows or [])}
                fluency_4way["A: No-Fuzzy (Both Off)"] = compute_static_from_predictions(
                    "A: No-Fuzzy (Both Off)", "benchmark_fluency_v2", fl_cases, preds, sum_json
                )
            for label, tag, flag in (
                ("B: Lexicon-Fuzzy Only", "4way_b", "--no-neural-fuzzy"),
                ("C: Neural-Fuzzy Only", "4way_c", "--no-lexicon-fuzzy"),
            ):
                out_p = ctx.work_dir / f"bench_{tag}_fluency.jsonl"
                sum_p = ctx.work_dir / f"bench_{tag}_fluency_summary.json"
                rows, sum_json = _run_bench(ctx, "static", ctx.args.fluency_dataset, [flag], out_p, sum_p)
                preds = {str(r["id"]): r for r in (rows or [])}
                fluency_4way[label] = compute_static_from_predictions(
                    label, "benchmark_fluency_v2", fl_cases, preds, sum_json
                )
            if fluency_full is not None:
                fluency_4way["D: Full (Both On)"] = fluency_full
    return fluency_no_fuzzy, fluency_full, fl_cases, fluency_4way


def _run_dim4_sessions(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ctx.args.sessions_dataset.exists():
        return None
    sess_cases = load_jsonl(ctx.args.sessions_dataset)
    sum_p = ctx.work_dir / "bench_session_summary.json"
    _, session_summary = _run_bench(ctx, "session", ctx.args.sessions_dataset, [], None, sum_p)
    sess_steps = sum(len(c.get("steps") or []) for c in sess_cases)
    sess_vol = (
        f"{sess_steps:,} steps ({session_summary.get('assertions_total', 0)} assertions)"
        if session_summary and "assertions_total" in session_summary
        else f"{sess_steps:,} steps"
    )
    dataset_coverage.append(
        build_coverage_entry(
            ctx.args.sessions_dataset.stem,
            "Dim 4 (Sessions)",
            sess_cases,
            kind="session",
            volume_override=sess_vol,
        )
    )
    return session_summary


def _run_dim5_formatting(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ctx.args.formatting_dataset.exists():
        return None
    fmt_cases = load_jsonl(ctx.args.formatting_dataset)
    dataset_coverage.append(
        build_coverage_entry(ctx.args.formatting_dataset.stem, "Dim 5 (Formatting)", fmt_cases, kind="formatting")
    )
    sum_p = ctx.work_dir / "bench_formatting_summary.json"
    _, formatting_summary = _run_bench(ctx, "formatting", ctx.args.formatting_dataset, [], None, sum_p)
    return formatting_summary


def _run_dim6_sealed_ood(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ctx.args.sealed_dataset.exists():
        return None
    sealed_cases = load_jsonl(ctx.args.sealed_dataset)
    dataset_coverage.append(
        build_coverage_entry(ctx.args.sealed_dataset.stem, "Dim 6 (Sealed OOD)", sealed_cases, kind="decoding")
    )
    clean_sealed = not ctx.args.sealed_with_env
    sealed_overall: Dict[str, Any] = {}
    for sys_label, extra in ctx.variants:
        tag = "nofuzzy" if extra else "full"
        sum_p = ctx.work_dir / f"bench_{tag}_sealed_summary.json"
        _, sum_json = _run_bench(
            ctx, "static", ctx.args.sealed_dataset, [*extra, "--sealed"], None, sum_p, clean_env=clean_sealed
        )
        if sum_json:
            sealed_overall[sys_label] = sum_json

    by_dom_rows: Dict[str, List[Dict[str, Any]]] = {}
    for row in sealed_cases:
        by_dom_rows.setdefault(str(row.get("domain") or "unknown"), []).append(row)
    sealed_by_domain: Dict[str, Any] = {}
    for dom, dom_rows in sorted(by_dom_rows.items()):
        dom_path = ctx.work_dir / f"sealed_dom_{dom}.jsonl"
        dom_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dom_rows) + "\n", encoding="utf-8")
        dom_sum_p = ctx.work_dir / f"sealed_dom_{dom}_summary.json"
        _, dom_sum = _run_bench(ctx, "static", dom_path, ["--sealed"], None, dom_sum_p, clean_env=clean_sealed)
        if dom_sum:
            sealed_by_domain[dom] = dom_sum
    return {"dataset": ctx.args.sealed_dataset.stem, "overall": sealed_overall, "by_domain": sealed_by_domain}


def _merge_weighted_float(pairs: Sequence[Tuple[Optional[float], int]]) -> Optional[float]:
    num = 0.0
    den = 0
    for val, weight in pairs:
        if val is not None and weight > 0:
            num += float(val) * weight
            den += weight
    return (num / den) if den > 0 else None


def _merge_by_language_slices(slice_maps: Sequence[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    non_empty = [m for m in slice_maps if isinstance(m, dict) and m]
    if not non_empty:
        return {}
    merged: Dict[str, Dict[str, Any]] = {}
    for lang in models.LANGUAGE_SLICE_ORDER:
        entries = [m[lang] for m in non_empty if isinstance(m.get(lang), dict)]
        total = sum(int(e.get("total", 0)) for e in entries)
        top1 = sum(int(e.get("top1", 0)) for e in entries)
        ci_top1 = sum(int(e.get("case_insensitive_top1", e.get("top1", 0))) for e in entries)
        top5 = sum(int(e.get("top5", 0)) for e in entries)
        cer_edits = sum(int(e.get("cer_edits", 0)) for e in entries)
        cer_ref_chars = sum(int(e.get("cer_ref_chars", 0)) for e in entries)
        cn_target_total = sum(int(e.get("cn_target_total", 0)) for e in entries)
        cn_hijack_fp = sum(int(e.get("cn_hijack_fp", 0)) for e in entries)
        cer = (cer_edits / cer_ref_chars) if cer_ref_chars > 0 else 0.0
        kspc = _merge_weighted_float([(e.get("kspc"), int(e.get("cer_ref_chars", 0))) for e in entries])
        fp_rate = _merge_weighted_float([(e.get("first_page_success_rate"), int(e.get("total", 0))) for e in entries])
        mea = _merge_weighted_float([(e.get("mean_extra_actions"), int(e.get("total", 0))) for e in entries])
        cat_rate = _merge_weighted_float([(e.get("catastrophic_error_rate"), int(e.get("total", 0))) for e in entries])
        merged[lang] = {
            "total": total,
            "top1": top1,
            "case_insensitive_top1": ci_top1,
            "top5": top5,
            "cer_edits": cer_edits,
            "cer_ref_chars": cer_ref_chars,
            "cer": round(cer, 6),
            "kspc": round(kspc, 4) if kspc is not None else None,
            "first_page_success_rate": round(fp_rate, 6) if fp_rate is not None else None,
            "mean_extra_actions": round(mea, 4) if mea is not None else None,
            "catastrophic_error_rate": round(cat_rate, 6) if cat_rate is not None else None,
            "cn_target_total": cn_target_total,
            "cn_hijack_fp": cn_hijack_fp,
        }
    return merged


def _run_dim7_wild_noisy(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ctx.args.wild_noisy_source.exists():
        return None
    ml_src = str(BENCH_ROOT / "ml" / "src")
    if ml_src not in sys.path:
        sys.path.insert(0, ml_src)
    from mixed_ml.wild_noisy import generate_wild_noisy_dataset

    noisy_path = ctx.work_dir / f"wild_noisy_seed_{ctx.args.wild_noisy_seed}.jsonl"
    gen_stats = generate_wild_noisy_dataset(
        source_jsonl=ctx.args.wild_noisy_source,
        out_jsonl=noisy_path,
        seed=ctx.args.wild_noisy_seed,
        limit=ctx.args.wild_noisy_limit,
    )
    noisy_cases = load_jsonl(noisy_path)
    dataset_coverage.append(
        build_coverage_entry(f"wild_noisy(seed={ctx.args.wild_noisy_seed})", "Dim 7 (Wild-Noisy)", noisy_cases, kind="decoding")
    )

    noisy_subset = [c for c in noisy_cases if c.get("is_noisy")]
    clean_subset = [c for c in noisy_cases if not c.get("is_noisy")]
    subset_specs: List[Tuple[str, List[Dict[str, Any]], Path]] = [
        ("noisy", noisy_subset, ctx.work_dir / f"wild_noisy_seed_{ctx.args.wild_noisy_seed}_noisy.jsonl"),
        ("clean", clean_subset, ctx.work_dir / f"wild_noisy_seed_{ctx.args.wild_noisy_seed}_clean.jsonl"),
    ]

    wn_preds: Dict[str, Dict[str, Dict[str, Any]]] = {"no_fuzzy": {}, "full": {}}
    slice_sums: Dict[str, Dict[str, Optional[Dict[str, Any]]]] = {
        "noisy": {"no_fuzzy": None, "full": None},
        "clean": {"no_fuzzy": None, "full": None},
    }
    for skey, subset, sub_path in subset_specs:
        if not subset:
            continue
        sub_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in subset) + "\n",
            encoding="utf-8",
        )
        for sys_label, extra in (("no_fuzzy", ["--no-fuzzy"]), ("full", [])):
            out_p = ctx.work_dir / f"bench_{sys_label}_wild_noisy_{skey}.jsonl"
            sum_p = ctx.work_dir / f"bench_{sys_label}_wild_noisy_{skey}_sum.json"
            rows, sum_json = _run_bench(ctx, "static", sub_path, extra, out_p, sum_p)
            slice_sums[skey][sys_label] = sum_json
            for r in rows or []:
                wn_preds[sys_label][str(r["id"])] = r

    slices_out: Dict[str, Any] = {}
    slice_ref_chars: Dict[str, int] = {}
    for skey, subset in (("noisy", noisy_subset), ("clean", clean_subset)):
        nf_t1 = sum(1 for c in subset if bool((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("exact", False)))
        f_t1 = sum(1 for c in subset if bool((wn_preds["full"].get(str(c["id"])) or {}).get("exact", False)))
        ref_chars = sum(len(str(c["expected"])) for c in subset)
        slice_ref_chars[skey] = ref_chars
        nf_ed = sum(int((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in subset)
        f_ed = sum(int((wn_preds["full"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in subset)
        nf_sum = slice_sums[skey]["no_fuzzy"] or {}
        f_sum = slice_sums[skey]["full"] or {}
        full_metrics = compute_static_from_predictions(
            "MixedInput (Full)",
            f"wild_noisy_{skey}",
            subset,
            {str(c["id"]): wn_preds["full"][str(c["id"])] for c in subset if str(c["id"]) in wn_preds["full"]},
            f_sum or None,
        )
        slices_out[skey] = {
            "total": len(subset),
            "no_fuzzy_top1": nf_t1,
            "full_top1": f_t1,
            "no_fuzzy_cer": (nf_ed / ref_chars) if ref_chars else 0.0,
            "full_cer": (f_ed / ref_chars) if ref_chars else 0.0,
            "no_fuzzy_kspc": float(nf_sum["kspc"]) if nf_sum.get("kspc") is not None else None,
            "full_kspc": float(f_sum["kspc"]) if f_sum.get("kspc") is not None else None,
            "no_fuzzy_mean_extra_actions": (
                float(nf_sum["mean_extra_actions"]) if nf_sum.get("mean_extra_actions") is not None else None
            ),
            "full_mean_extra_actions": (
                float(f_sum["mean_extra_actions"]) if f_sum.get("mean_extra_actions") is not None else None
            ),
            "by_language": full_metrics.by_language,
        }

    overall_ref_chars = sum(len(str(c["expected"])) for c in noisy_cases)
    overall_nf_t1 = sum(1 for c in noisy_cases if bool((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("exact", False)))
    overall_f_t1 = sum(1 for c in noisy_cases if bool((wn_preds["full"].get(str(c["id"])) or {}).get("exact", False)))
    overall_nf_ed = sum(int((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in noisy_cases)
    overall_f_ed = sum(int((wn_preds["full"].get(str(c["id"])) or {}).get("cer_edits", 0)) for c in noisy_cases)
    overall_nf_kspc = _merge_weighted_float([
        (slices_out["noisy"].get("no_fuzzy_kspc"), slice_ref_chars.get("noisy", 0)),
        (slices_out["clean"].get("no_fuzzy_kspc"), slice_ref_chars.get("clean", 0)),
    ])
    overall_f_kspc = _merge_weighted_float([
        (slices_out["noisy"].get("full_kspc"), slice_ref_chars.get("noisy", 0)),
        (slices_out["clean"].get("full_kspc"), slice_ref_chars.get("clean", 0)),
    ])
    overall_nf_mea = _merge_weighted_float([
        (slices_out["noisy"].get("no_fuzzy_mean_extra_actions"), slices_out["noisy"]["total"]),
        (slices_out["clean"].get("no_fuzzy_mean_extra_actions"), slices_out["clean"]["total"]),
    ])
    overall_f_mea = _merge_weighted_float([
        (slices_out["noisy"].get("full_mean_extra_actions"), slices_out["noisy"]["total"]),
        (slices_out["clean"].get("full_mean_extra_actions"), slices_out["clean"]["total"]),
    ])
    slices_out["overall"] = {
        "total": len(noisy_cases),
        "no_fuzzy_top1": overall_nf_t1,
        "full_top1": overall_f_t1,
        "no_fuzzy_cer": (overall_nf_ed / overall_ref_chars) if overall_ref_chars else 0.0,
        "full_cer": (overall_f_ed / overall_ref_chars) if overall_ref_chars else 0.0,
        "no_fuzzy_kspc": round(overall_nf_kspc, 4) if overall_nf_kspc is not None else None,
        "full_kspc": round(overall_f_kspc, 4) if overall_f_kspc is not None else None,
        "no_fuzzy_mean_extra_actions": round(overall_nf_mea, 4) if overall_nf_mea is not None else None,
        "full_mean_extra_actions": round(overall_f_mea, 4) if overall_f_mea is not None else None,
        "by_language": _merge_by_language_slices([
            slices_out["noisy"].get("by_language") or {},
            slices_out["clean"].get("by_language") or {},
        ]),
    }

    clean_fc = sum(
        1
        for c in clean_subset
        if bool((wn_preds["no_fuzzy"].get(str(c["id"])) or {}).get("exact", False))
        and not bool((wn_preds["full"].get(str(c["id"])) or {}).get("exact", False))
    )
    return {
        "seed": ctx.args.wild_noisy_seed,
        "source": ctx.args.wild_noisy_source.stem,
        "gen_stats": gen_stats,
        "slices": slices_out,
        "clean_false_corrections": clean_fc,
        "clean_total": len(clean_subset),
    }


def _run_dim8_paragraphs(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not (ctx.args.paragraphs_dataset.exists() and "--sealed" in ctx.bench_flags):
        return None
    para_cases = load_jsonl(ctx.args.paragraphs_dataset)
    total_para_sents = sum(len(p.get("sentences") or []) for p in para_cases)
    mixed_paras = sum(
        1
        for p in para_cases
        if any(contains_ascii_letter(str(s.get("expected", ""))) for s in (p.get("sentences") or []))
    )
    dataset_coverage.append(
        {
            "dataset": ctx.args.paragraphs_dataset.stem,
            "dimension": "Dim 8 (Paragraphs)",
            "cases": len(para_cases),
            "volume": f"{total_para_sents:,} sentences",
            "mixed_count": mixed_paras,
            "pure_cn_count": len(para_cases) - mixed_paras,
        }
    )
    sum_p = ctx.work_dir / "bench_paragraph_summary.json"
    _, paragraph_summary = _run_bench(
        ctx,
        "paragraph",
        ctx.args.paragraphs_dataset,
        ["--sealed"],
        None,
        sum_p,
        clean_env=not ctx.args.sealed_with_env,
    )
    return paragraph_summary


def _run_dim9_external_cs(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Dict[str, Any]:
    ml_src = str(BENCH_ROOT / "ml" / "src")
    if ml_src not in sys.path:
        sys.path.insert(0, ml_src)
    from mixed_ml.external_cs_eval import evaluate_external_cs

    result = evaluate_external_cs(
        bench_bin=ctx.args.bench_bin,
        lexicon_bin=ctx.lexicon_bin_path,
        scheme_path=ctx.args.scheme,
        models_dir=ctx.models_dir if ctx.use_neural else None,
        work_dir=ctx.work_dir,
        cache_dir=ctx.args.external_cache_dir,
        chieng_dir=ctx.args.chieng_dir,
        lfang_dir=ctx.args.lfang_dir,
        datasets=ctx.args.external_datasets,
        chieng_split=ctx.args.chieng_split,
        include_cn_control=not ctx.args.no_external_cn_control,
        fetch=ctx.args.fetch_external,
        with_no_fuzzy=ctx.args.with_no_fuzzy,
    )
    for st in result.get("conversion_stats") or []:
        n_cases = int(st.get("cases", st.get("converted", 0)))
        mixed = int(st.get("mixed_count", 0))
        ks = int(st.get("total_keystrokes", 0))
        dataset_coverage.append(
            {
                "dataset": str(st["name"]),
                "dimension": "Dim 9 (External CS)",
                "cases": n_cases,
                "volume": f"{ks:,} keystrokes",
                "mixed_count": mixed,
                "pure_cn_count": n_cases - mixed,
            }
        )
    return result


def _resolve_output_paths(args: argparse.Namespace) -> Tuple[Optional[Path], Optional[Path]]:
    if args.no_archive:
        return args.output, args.json_output

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{ts}_{args.profile}"
    if args.tag:
        clean_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.tag).strip("_")
        if clean_tag:
            stem = f"{stem}_{clean_tag}"
    md_path = args.output if args.output is not None else (args.archive_dir / f"{stem}.md")
    json_path = args.json_output if args.json_output is not None else (args.archive_dir / f"{stem}.json")
    return md_path, json_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.bench_bin.exists():
        print(f"Error: mixed-bench binary not found at {args.bench_bin}", file=sys.stderr)
        return 2
    lexicon_bin_path = args.lexicon_bin
    if not lexicon_bin_path.exists():
        print(f"Error: lexicon binary not found at {lexicon_bin_path}", file=sys.stderr)
        return 2
    if not args.scheme.exists():
        print(f"Error: Xiaohe scheme not found at {args.scheme}", file=sys.stderr)
        return 2
    if args.compare is not None and not args.compare.exists():
        print(f"Error: --compare baseline JSON not found at {args.compare}", file=sys.stderr)
        return 2

    hotwords_path: Optional[Path] = args.hotwords if args.hotwords.exists() else None
    noise_path: Optional[Path] = args.workspace_noise if args.workspace_noise.exists() else None

    bench_flags = inspect_supported_flags(args.bench_bin)
    use_neural = not args.no_neural
    models_dir: Optional[Path] = args.models_dir if (use_neural and args.models_dir.exists()) else None
    neural_active = (models_dir is not None) and ("--models-dir" in bench_flags)
    enforce_lexicon_latency_gate = not neural_active

    variants: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        (("MixedInput (No-Fuzzy)", ("--no-fuzzy",)), ("MixedInput (Full)", ()))
        if args.with_no_fuzzy
        else (("MixedInput (Full)", ()),)
    )

    rime_single_ok = args.with_rime and args.rime_bin.exists() and args.rime_shared.exists()
    skipped_baselines: Dict[str, str] = {}
    if args.with_rime and not rime_single_ok:
        reason = (
            f"binary not found at {args.rime_bin}"
            if not args.rime_bin.exists()
            else f"missing rime shared dir ({args.rime_shared})"
        )
        skipped_baselines["Rime Single-Shot"] = reason
        skipped_baselines["Rime Oracle-Seg"] = reason

    system_order: List[str] = []
    if args.with_rime:
        system_order.extend(["Rime Single-Shot", "Rime Oracle-Seg"])
    if args.with_no_fuzzy:
        system_order.append("MixedInput (No-Fuzzy)")
    system_order.append("MixedInput (Full)")

    try:
        static_datasets, wild_dataset_name, wild_dataset_path, multisource_dataset_name = _resolve_static_datasets(args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    run_core = args.profile in ("quick", "dev", "milestone")
    run_wild_streaming = args.profile in ("dev", "milestone")
    run_lockbox = args.profile == "milestone"
    run_external = args.profile in ("milestone", "external")

    with tempfile.TemporaryDirectory(prefix="mixed_eval_suite_") as tmp_str:
        ctx = EvalContext(
            args=args,
            lexicon_bin_path=lexicon_bin_path,
            models_dir=models_dir,
            hotwords_path=hotwords_path,
            noise_path=noise_path,
            bench_flags=bench_flags,
            use_neural=use_neural,
            variants=variants,
            rime_single_ok=rime_single_ok,
            work_dir=Path(tmp_str),
        )
        dataset_coverage: List[Dict[str, Any]] = []

        static_results: Dict[str, Dict[str, StaticSystemMetrics]] = {}
        all_cases_cache: List[Dict[str, Any]] = []
        wild_cases_cache: List[Dict[str, Any]] = []
        trace_summaries: Dict[str, Dict[str, Any]] = {}
        streaming_results: Dict[str, Dict[str, Any]] = {}
        streaming_dataset_name = args.streaming_dataset.stem
        wild_streaming_results: Dict[str, Dict[str, Any]] = {}
        interaction_summary: Optional[Dict[str, Any]] = None
        fluency_no_fuzzy: Optional[StaticSystemMetrics] = None
        fluency_full: Optional[StaticSystemMetrics] = None
        fluency_4way: Optional[Dict[str, StaticSystemMetrics]] = None
        fl_cases: List[Dict[str, Any]] = []
        session_summary: Optional[Dict[str, Any]] = None
        formatting_summary: Optional[Dict[str, Any]] = None
        sealed_ood_summary: Optional[Dict[str, Any]] = None
        wild_noisy_summary: Optional[Dict[str, Any]] = None
        paragraph_summary: Optional[Dict[str, Any]] = None
        external_cs_summary: Optional[Dict[str, Any]] = None

        if run_core:
            static_results, all_cases_cache, wild_cases_cache, trace_summaries = _run_dim1_static(
                ctx, static_datasets, wild_dataset_name, dataset_coverage
            )
            streaming_results, streaming_dataset_name = _run_dim2_streaming(ctx, dataset_coverage)
            if run_wild_streaming:
                wild_streaming_results = _run_dim2b_wild_streaming(
                    ctx, wild_cases_cache, wild_dataset_name, wild_dataset_path, static_results, dataset_coverage
                )
            interaction_summary = _run_dim2c_interaction(ctx)
            fluency_no_fuzzy, fluency_full, fl_cases, fluency_4way = _run_dim3_fluency(ctx, dataset_coverage)
            session_summary = _run_dim4_sessions(ctx, dataset_coverage)
            formatting_summary = _run_dim5_formatting(ctx, dataset_coverage)

        if run_lockbox:
            sealed_ood_summary = _run_dim6_sealed_ood(ctx, dataset_coverage)
            wild_noisy_summary = _run_dim7_wild_noisy(ctx, dataset_coverage)
            paragraph_summary = _run_dim8_paragraphs(ctx, dataset_coverage)

        if run_external:
            external_cs_summary = _run_dim9_external_cs(ctx, dataset_coverage)
            if args.profile == "external" and external_cs_summary.get("skipped_reason"):
                print(f"Error: {external_cs_summary['skipped_reason']}", file=sys.stderr)
                return 2

    if run_core:
        heldout_bench = static_results.get("benchmark_heldout", {}).get("MixedInput (Full)")
        cn_hijack_bench = static_results.get("benchmark_cn_hijack_guard", {}).get("MixedInput (Full)")
        streaming_bench = streaming_results.get("MixedInput (Full)")
        hard_gates, tracked_targets = evaluate_gates(
            heldout_bench,
            streaming_bench,
            session_summary,
            formatting_summary,
            enforce_lexicon_latency_gate=enforce_lexicon_latency_gate,
            cn_hijack_metrics=cn_hijack_bench,
        )
    else:
        hard_gates, tracked_targets = [], []

    all_no_fuzzy = static_results.get("benchmark_all", {}).get("MixedInput (No-Fuzzy)")
    all_full = static_results.get("benchmark_all", {}).get("MixedInput (Full)")

    # Extract engine diagnostics from streaming or session summary (emitted by mixed-bench)
    engine_diagnostics: Optional[Dict[str, Any]] = None
    for cand_summary in (
        streaming_results.get("MixedInput (Full)"),
        session_summary,
    ):
        if isinstance(cand_summary, dict) and isinstance(cand_summary.get("engine_diagnostics"), dict):
            engine_diagnostics = cand_summary["engine_diagnostics"]
            break

    # Collect compact per-case outcomes ONLY for non-sealed Core/Dev static datasets (never sealed/lockbox or personal replay)
    case_outcomes: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ds_name, ds_path in static_datasets:
        if ds_name == LOCAL_REPLAY_DATASET_NAME:
            continue
        full_m = static_results.get(ds_name, {}).get("MixedInput (Full)")
        if full_m is None or not full_m.predictions or not ds_path.exists():
            continue
        cases_by_id = {str(c["id"]): str(c.get("expected", "")) for c in load_jsonl(ds_path)}
        case_outcomes[ds_name] = {
            cid: {
                "expected": cases_by_id.get(cid, ""),
                "predicted": str(pred.get("predicted", "")),
                "exact": bool(pred.get("exact", False)),
                "ci_exact": bool(pred.get("case_insensitive_exact", False)),
                "cn_hijack_fp": bool(
                    pred.get(
                        "cn_hijack_fp",
                        not contains_ascii_letter(cases_by_id.get(cid, ""))
                        and contains_ascii_letter(str(pred.get("predicted", ""))),
                    )
                ),
            }
            for cid, pred in full_m.predictions.items()
        }

    fp_datasets: List[Tuple[str, Path, int]] = []
    for ds_name, ds_path in static_datasets:
        if ds_path.exists():
            m = static_results.get(ds_name, {}).get("MixedInput (Full)")
            fp_datasets.append((ds_name, ds_path, m.total if m else 0))
    if run_core and args.fluency_dataset.exists() and fluency_full is not None:
        fp_datasets.append((args.fluency_dataset.stem, args.fluency_dataset, fluency_full.total))
    if run_core and args.sessions_dataset.exists() and session_summary is not None:
        fp_datasets.append((args.sessions_dataset.stem, args.sessions_dataset, int(session_summary.get("total", 0))))
    if run_core and args.formatting_dataset.exists() and formatting_summary is not None:
        fp_datasets.append((args.formatting_dataset.stem, args.formatting_dataset, int(formatting_summary.get("total", 0))))
    if run_lockbox and args.sealed_dataset.exists() and sealed_ood_summary is not None:
        ov = (sealed_ood_summary.get("overall") or {}).get("MixedInput (Full)") or {}
        fp_datasets.append((args.sealed_dataset.stem, args.sealed_dataset, int(ov.get("total", 0))))
    if run_lockbox and args.paragraphs_dataset.exists() and paragraph_summary is not None:
        fp_datasets.append((args.paragraphs_dataset.stem, args.paragraphs_dataset, int(paragraph_summary.get("total_paragraphs", 0))))

    per_case_hw_by_ds: Dict[str, int] = {}
    for row in dataset_coverage:
        if str(row.get("dimension", "")).startswith("Dim 2"):
            continue
        hw_cnt = int(row.get("hotwords_metadata_cases", 0))
        ds_label = str(row["dataset"])
        if hw_cnt > 0:
            per_case_hw_by_ds[ds_label] = max(per_case_hw_by_ds.get(ds_label, 0), hw_cnt)
    hotwords_audit = {
        "global_hotwords_enabled": hotwords_path is not None,
        "global_hotwords_path": str(hotwords_path) if hotwords_path is not None else None,
        "per_case_hotwords_applied": False,
        "per_case_hotwords_cases_total": sum(per_case_hw_by_ds.values()),
        "per_case_hotwords_by_dataset": per_case_hw_by_ds,
    }

    fingerprint = collect_fingerprint(
        repo_root=BENCH_ROOT,
        profile=args.profile,
        lexicon_bin_path=lexicon_bin_path,
        scheme_path=args.scheme,
        models_dir=models_dir,
        hotwords_path=hotwords_path,
        noise_path=noise_path,
        datasets=fp_datasets,
        config={
            "profile": args.profile,
            "neural_enabled": neural_active,
            "strict": bool(args.strict),
            "strict_assets": bool(args.strict or args.strict_assets),
            "noise_mode": args.noise_mode,
            "hotwords_enabled": hotwords_path is not None,
            "workspace_noise_enabled": noise_path is not None,
            "per_case_hotwords_applied": False,
            "sealed_clean_env": not args.sealed_with_env,
            "stream_limit": args.stream_limit,
            "with_no_fuzzy": bool(args.with_no_fuzzy),
            "with_4way_fuzzy": bool(args.with_4way_fuzzy),
            "with_interaction": bool(args.with_interaction),
            "interaction_gap_ms": int(args.interaction_gap_ms) if args.with_interaction else None,
            "wild_noisy_seed": args.wild_noisy_seed if run_lockbox else None,
        },
        engine_diagnostics=engine_diagnostics,
        hotwords_audit=hotwords_audit,
    )

    payload = build_json_payload(
        profile=args.profile,
        lexicon_bin_path=lexicon_bin_path,
        neural_enabled=neural_active,
        wild_dataset_name=wild_dataset_name,
        dataset_coverage=dataset_coverage,
        hard_gates=hard_gates,
        tracked_targets=tracked_targets,
        static_results=static_results,
        streaming_results=streaming_results,
        wild_streaming_results=wild_streaming_results,
        fluency_no_fuzzy=fluency_no_fuzzy,
        fluency_full=fluency_full,
        session_summary=session_summary,
        formatting_summary=formatting_summary,
        sealed_ood_summary=sealed_ood_summary,
        wild_noisy_summary=wild_noisy_summary,
        paragraph_summary=paragraph_summary,
        external_cs_summary=external_cs_summary,
        fingerprint=fingerprint,
        fluency_4way=fluency_4way,
        case_outcomes=case_outcomes or None,
        trace_summaries=trace_summaries or None,
        interaction_summary=interaction_summary,
    )

    comparison: Optional[Dict[str, Any]] = None
    if args.compare is not None:
        baseline_payload = json.loads(args.compare.read_text(encoding="utf-8"))
        comparison = build_comparison(baseline_payload, payload, baseline_label=args.compare.name)
        payload["comparison"] = comparison

    report_md = build_scorecard_markdown(
        hard_gates=hard_gates,
        tracked_targets=tracked_targets,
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
        profile=args.profile,
        lexicon_source=f"lexicon.bin ({lexicon_bin_path})",
        neural_enabled=neural_active,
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
        external_cs_summary=external_cs_summary,
        comparison=comparison,
        fingerprint=fingerprint,
        fluency_4way=fluency_4way,
        trace_summaries=trace_summaries or None,
        interaction_summary=interaction_summary,
    )

    md_path, json_path = _resolve_output_paths(args)
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(report_md, encoding="utf-8")
        print(f"Wrote [{args.profile}] scorecard -> {md_path}")
    else:
        print(report_md)

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote [{args.profile}] JSON      -> {json_path}")

    if args.strict and any(not g.passed for g in hard_gates):
        return 1
    return 0
