"""CLI argument parsing and dimension orchestration for MixedInput eval_suite."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import models
from .gates import build_coverage_entry, evaluate_gates
from .models import (
    StaticSystemMetrics,
    V2_ROOT,
    compute_static_from_predictions,
    contains_ascii_letter,
    load_jsonl,
)
from .runners import (
    inspect_supported_flags,
    run_mixed_bench,
    select_wild_streaming_cases,
    try_run_rime_static,
    try_run_rime_streaming,
)
from .scorecard import build_json_payload, build_scorecard_markdown

V2_VARIANTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("MixedInput V2 (No-Fuzzy)", ("--no-fuzzy",)),
    ("MixedInput V2 (Full)", ()),
)


@dataclass(frozen=True)
class EvalContext:
    args: argparse.Namespace
    lexicon_bin_path: Path
    gram_path: Optional[Path]
    en_lm_path: Optional[Path]
    hotwords_path: Optional[Path]
    noise_path: Optional[Path]
    v2_flags: Set[str]
    use_neural_lm: bool
    rime_single_ok: bool
    work_dir: Path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 5-Dimension Hard-Standard Evaluator & Multi-Baseline Scorecard."
    )
    parser.add_argument("--v2-bin", type=Path, default=models.DEFAULT_V2_BIN, help="Path to V2 mixed-bench binary")
    parser.add_argument("--rime-bin", type=Path, default=models.DEFAULT_RIME_BIN, help="Path to rime_eval binary")
    parser.add_argument("--rime-shared", type=Path, default=models.DEFAULT_RIME_SHARED, help="Rime shared data dir")
    parser.add_argument("--rime-user", type=Path, default=models.DEFAULT_RIME_USER, help="Rime user data dir")
    parser.add_argument("--oracle-script", type=Path, default=models.DEFAULT_ORACLE_SCRIPT, help="Path to make_oracle.py")
    parser.add_argument("--lexicon-bin", type=Path, default=models.DEFAULT_LEXICON_BIN, help="Path to Spec A zero-copy lexicon.bin")
    parser.add_argument("--no-neural-lm", action="store_true", help="Disable CoreML Neural LM even if present in Application Support")
    parser.add_argument("--scheme", type=Path, default=models.DEFAULT_SCHEME, help="Path to xiaohe.json")
    parser.add_argument("--hotwords", type=Path, default=models.DEFAULT_HOTWORDS, help="Path to hotwords YAML")
    parser.add_argument("--gram", type=Path, default=models.DEFAULT_GRAM, help="Path to Rime .gram")
    parser.add_argument("--no-gram", action="store_true", help="Disable Rime .gram")
    parser.add_argument("--en-lm", type=Path, default=models.DEFAULT_EN_LM, help="Path to English statistical LM (en_lm.bin)")
    parser.add_argument("--no-en-lm", action="store_true", help="Disable English statistical LM even if present")
    parser.add_argument("--workspace-noise", type=Path, default=models.DEFAULT_NOISE, help="Path to workspace_noise_500.txt")
    parser.add_argument("--noise-mode", choices=["tiered", "naive"], default="tiered")
    parser.add_argument("--streaming-dataset", type=Path, default=models.DEFAULT_STREAMING_DATASET)
    parser.add_argument(
        "--wild-dataset",
        type=Path,
        default=None,
        help="Path to wild blind dataset (auto-includes ml/data/benchmark_wild_blind.jsonl when present)",
    )
    parser.add_argument("--skip-wild", action="store_true", help="Skip wild blind static and large-scale wild streaming evaluation")
    parser.add_argument("--include-multisource", action="store_true", help="Also evaluate ml/data/real_multisource_heldout.jsonl in Dimension 1")
    parser.add_argument(
        "--streaming-wild-limit",
        type=int,
        default=models.DEFAULT_STREAMING_WILD_LIMIT,
        help=f"Max stratified/longest wild clauses for Dimension 2 Wild Streaming (default: {models.DEFAULT_STREAMING_WILD_LIMIT}; 0 disables)",
    )
    parser.add_argument("--fluency-dataset", type=Path, default=models.DEFAULT_FLUENCY_DATASET)
    parser.add_argument("--sessions-dataset", type=Path, default=models.DEFAULT_SESSIONS_DATASET)
    parser.add_argument("--formatting-dataset", type=Path, default=models.DEFAULT_FORMATTING_DATASET)
    parser.add_argument("--include-sealed", action="store_true", help="Run Dimension 6 Sealed Cross-Domain OOD Lockbox in aggregate-only --sealed mode")
    parser.add_argument("--sealed-dataset", type=Path, default=models.DEFAULT_SEALED_OOD_DATASET)
    parser.add_argument("--wild-noisy-seed", type=int, default=None, help="Enable Dimension 7 Dynamic Seeded Wild-Noisy stress test with this RNG seed")
    parser.add_argument("--wild-noisy-limit", type=int, default=models.DEFAULT_WILD_NOISY_LIMIT)
    parser.add_argument("--wild-noisy-source", type=Path, default=models.DEFAULT_WILD_DATASET)
    parser.add_argument("--include-paragraphs", action="store_true", help="Run Dimension 8 Multi-Turn Paragraph Continuity evaluation (--mode paragraph --sealed)")
    parser.add_argument("--paragraphs-dataset", type=Path, default=models.DEFAULT_PARAGRAPHS_DATASET)
    parser.add_argument("--local-replay", type=Path, default=None, help="Optional local-only replay JSONL (evaluated cold-start against static lexicon.bin)")
    parser.add_argument("--skip-rime", action="store_true", help="Skip Rime baselines")
    parser.add_argument("--v2-only", action="store_true", help="Run only MixedInput V2 (No-Fuzzy & Full)")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any red-line gate fails")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Write Markdown scorecard to path")
    parser.add_argument("--json-output", type=Path, default=None, help="Write machine-readable scorecard JSON")
    return parser.parse_args(argv)


def _run_v2(
    ctx: EvalContext,
    mode: str,
    dataset_path: Path,
    extra_args: Sequence[str],
    out_jsonl: Optional[Path],
    summary_json: Optional[Path],
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    return run_mixed_bench(
        ctx.args.v2_bin,
        ctx.v2_flags,
        mode,
        dataset_path,
        ctx.lexicon_bin_path,
        ctx.args.scheme,
        ctx.hotwords_path,
        ctx.gram_path,
        ctx.noise_path,
        ctx.args.noise_mode,
        extra_args,
        out_jsonl,
        summary_json,
        use_neural_lm=ctx.use_neural_lm,
        en_lm_path=ctx.en_lm_path,
    )


def _resolve_static_datasets(
    args: argparse.Namespace,
) -> Tuple[List[Tuple[str, Path]], Optional[str], Optional[Path], Optional[str]]:
    static_datasets: List[Tuple[str, Path]] = [
        item for item in models.DEFAULT_STATIC_DATASETS if item[0] != "benchmark_wild_blind"
    ]

    wild_dataset_name: Optional[str] = None
    wild_dataset_path: Optional[Path] = None
    if not args.skip_wild:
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

    multisource_dataset_name: Optional[str] = None
    if args.include_multisource:
        if not models.DEFAULT_MULTISOURCE_DATASET.exists():
            print(f"Error: --include-multisource dataset not found at {models.DEFAULT_MULTISOURCE_DATASET}", file=sys.stderr)
            raise SystemExit(2)
        if wild_dataset_path is None or wild_dataset_path.resolve() != models.DEFAULT_MULTISOURCE_DATASET.resolve():
            multisource_dataset_name = "real_multisource_heldout"
            static_datasets.append((multisource_dataset_name, models.DEFAULT_MULTISOURCE_DATASET))

    if args.local_replay is not None:
        if not args.local_replay.exists():
            print(f"Error: --local-replay dataset not found at {args.local_replay}", file=sys.stderr)
            raise SystemExit(2)
        static_datasets.append(("local_personal_replay (cold-start)", args.local_replay))

    return static_datasets, wild_dataset_name, wild_dataset_path, multisource_dataset_name


def _run_dim1_static(
    ctx: EvalContext,
    static_datasets: Sequence[Tuple[str, Path]],
    wild_dataset_name: Optional[str],
    dataset_coverage: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, StaticSystemMetrics]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    static_results: Dict[str, Dict[str, StaticSystemMetrics]] = {}
    all_cases_cache: List[Dict[str, Any]] = []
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
        for sys_label, extra in V2_VARIANTS:
            tag = "nofuzzy" if extra else "full"
            out_p = ctx.work_dir / f"v2_{tag}_{safe_ds}.jsonl"
            sum_p = ctx.work_dir / f"v2_{tag}_{safe_ds}_summary.json"
            rows, sum_json = _run_v2(ctx, "static", ds_path, extra, out_p, sum_p)
            preds = {str(r["id"]): r for r in (rows or [])}
            ds_map[sys_label] = compute_static_from_predictions(sys_label, ds_name, cases, preds, sum_json)

        static_results[ds_name] = ds_map

    return static_results, all_cases_cache, wild_cases_cache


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
        for sys_label, extra in V2_VARIANTS:
            tag = "nofuzzy" if extra else "full"
            sum_p = ctx.work_dir / f"v2_{tag}_streaming_summary.json"
            _, sum_json = _run_v2(ctx, "streaming", ctx.args.streaming_dataset, extra, None, sum_p)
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

    for sys_label, extra in V2_VARIANTS:
        tag = "nofuzzy" if extra else "full"
        sum_p = ctx.work_dir / f"v2_{tag}_wild_streaming_summary.json"
        _, sum_json = _run_v2(ctx, "streaming", wild_stream_path, extra, None, sum_p)
        if sum_json:
            if is_full_wild:
                static_metric = static_results.get(wild_dataset_name, {}).get(sys_label)
                if static_metric and static_metric.kspc is not None:
                    sum_json["kspc"] = static_metric.kspc
            else:
                kspc_sum_p = ctx.work_dir / f"v2_{tag}_wild_streaming_static_kspc.json"
                _, kspc_sum = _run_v2(ctx, "static", wild_stream_path, extra, None, kspc_sum_p)
                if kspc_sum and "kspc" in kspc_sum:
                    sum_json["kspc"] = float(kspc_sum["kspc"])
            wild_streaming_results[sys_label] = sum_json
    return wild_streaming_results


def _run_dim3_fluency(
    ctx: EvalContext,
    dataset_coverage: List[Dict[str, Any]],
) -> Tuple[Optional[StaticSystemMetrics], Optional[StaticSystemMetrics], List[Dict[str, Any]]]:
    fluency_no_fuzzy: Optional[StaticSystemMetrics] = None
    fluency_full: Optional[StaticSystemMetrics] = None
    fl_cases: List[Dict[str, Any]] = []
    if ctx.args.fluency_dataset.exists():
        fl_cases = load_jsonl(ctx.args.fluency_dataset)
        dataset_coverage.append(
            build_coverage_entry(ctx.args.fluency_dataset.stem, "Dim 3 (Error Tolerance)", fl_cases, kind="decoding")
        )
        for sys_label, extra in V2_VARIANTS:
            tag = "nofuzzy" if extra else "full"
            out_p = ctx.work_dir / f"v2_{tag}_fluency.jsonl"
            sum_p = ctx.work_dir / f"v2_{tag}_fluency_summary.json"
            rows, sum_json = _run_v2(ctx, "static", ctx.args.fluency_dataset, extra, out_p, sum_p)
            preds = {str(r["id"]): r for r in (rows or [])}
            m = compute_static_from_predictions(sys_label, "benchmark_fluency_v2", fl_cases, preds, sum_json)
            if extra:
                fluency_no_fuzzy = m
            else:
                fluency_full = m
    return fluency_no_fuzzy, fluency_full, fl_cases


def _run_dim4_sessions(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ctx.args.sessions_dataset.exists():
        return None
    sess_cases = load_jsonl(ctx.args.sessions_dataset)
    sum_p = ctx.work_dir / "v2_session_summary.json"
    _, session_summary = _run_v2(ctx, "session", ctx.args.sessions_dataset, [], None, sum_p)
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
    sum_p = ctx.work_dir / "v2_formatting_summary.json"
    _, formatting_summary = _run_v2(ctx, "formatting", ctx.args.formatting_dataset, [], None, sum_p)
    return formatting_summary


def _run_dim6_sealed_ood(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not (ctx.args.include_sealed and ctx.args.sealed_dataset.exists()):
        return None
    sealed_cases = load_jsonl(ctx.args.sealed_dataset)
    dataset_coverage.append(
        build_coverage_entry(ctx.args.sealed_dataset.stem, "Dim 6 (Sealed OOD)", sealed_cases, kind="decoding")
    )
    sealed_overall: Dict[str, Any] = {}
    for sys_label, extra in V2_VARIANTS:
        tag = "nofuzzy" if extra else "full"
        sum_p = ctx.work_dir / f"v2_{tag}_sealed_summary.json"
        _, sum_json = _run_v2(ctx, "static", ctx.args.sealed_dataset, [*extra, "--sealed"], None, sum_p)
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
        _, dom_sum = _run_v2(ctx, "static", dom_path, ["--sealed"], None, dom_sum_p)
        if dom_sum:
            sealed_by_domain[dom] = dom_sum
    return {"dataset": ctx.args.sealed_dataset.stem, "overall": sealed_overall, "by_domain": sealed_by_domain}


def _run_dim7_wild_noisy(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not (ctx.args.wild_noisy_seed is not None and ctx.args.wild_noisy_source.exists()):
        return None
    ml_src = str(V2_ROOT / "ml" / "src")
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
    wn_preds: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for sys_label, extra in (("no_fuzzy", ["--no-fuzzy"]), ("full", [])):
        out_p = ctx.work_dir / f"v2_{sys_label}_wild_noisy.jsonl"
        sum_p = ctx.work_dir / f"v2_{sys_label}_wild_noisy_sum.json"
        rows, _ = _run_v2(ctx, "static", noisy_path, extra, out_p, sum_p)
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
    return {
        "seed": ctx.args.wild_noisy_seed,
        "source": ctx.args.wild_noisy_source.stem,
        "gen_stats": gen_stats,
        "slices": slices_out,
        "clean_false_corrections": clean_fc,
        "clean_total": len(clean_subset),
    }


def _run_dim8_paragraphs(ctx: EvalContext, dataset_coverage: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not (ctx.args.include_paragraphs and ctx.args.paragraphs_dataset.exists() and "--sealed" in ctx.v2_flags):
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
    sum_p = ctx.work_dir / "v2_paragraph_summary.json"
    _, paragraph_summary = _run_v2(ctx, "paragraph", ctx.args.paragraphs_dataset, ["--sealed"], None, sum_p)
    return paragraph_summary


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
    en_lm_path: Optional[Path] = None if args.no_en_lm else (args.en_lm if args.en_lm.exists() else None)
    hotwords_path: Optional[Path] = args.hotwords if args.hotwords.exists() else None
    noise_path: Optional[Path] = args.workspace_noise if args.workspace_noise.exists() else None

    v2_flags = inspect_supported_flags(args.v2_bin)
    use_neural_lm = not args.no_neural_lm
    neural_lm_active = use_neural_lm and models.DEFAULT_NEURAL_LM.exists() and ("--neural-lm" in v2_flags)
    enforce_statistical_latency_gate = not neural_lm_active

    run_rime = (not args.v2_only) and (not args.skip_rime)
    rime_single_ok = run_rime and args.rime_bin.exists() and args.rime_shared.exists()

    skipped_baselines: Dict[str, str] = {}
    if not args.v2_only:
        if args.skip_rime:
            reason = "disabled via --skip-rime"
        elif not args.rime_bin.exists():
            reason = f"binary not found at {args.rime_bin}"
        elif not args.rime_shared.exists():
            reason = f"missing rime shared dir ({args.rime_shared})"
        else:
            reason = ""
        if reason:
            skipped_baselines["Rime Single-Shot"] = reason
            skipped_baselines["Rime Oracle-Seg"] = reason

    system_order = [
        "Rime Single-Shot",
        "Rime Oracle-Seg",
        "MixedInput V2 (No-Fuzzy)",
        "MixedInput V2 (Full)",
    ]

    try:
        static_datasets, wild_dataset_name, wild_dataset_path, multisource_dataset_name = _resolve_static_datasets(args)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    with tempfile.TemporaryDirectory(prefix="mixed_eval_suite_") as tmp_str:
        ctx = EvalContext(
            args=args,
            lexicon_bin_path=lexicon_bin_path,
            gram_path=gram_path,
            en_lm_path=en_lm_path,
            hotwords_path=hotwords_path,
            noise_path=noise_path,
            v2_flags=v2_flags,
            use_neural_lm=use_neural_lm,
            rime_single_ok=rime_single_ok,
            work_dir=Path(tmp_str),
        )
        dataset_coverage: List[Dict[str, Any]] = []

        static_results, all_cases_cache, wild_cases_cache = _run_dim1_static(
            ctx, static_datasets, wild_dataset_name, dataset_coverage
        )
        streaming_results, streaming_dataset_name = _run_dim2_streaming(ctx, dataset_coverage)
        wild_streaming_results = _run_dim2b_wild_streaming(
            ctx, wild_cases_cache, wild_dataset_name, wild_dataset_path, static_results, dataset_coverage
        )
        fluency_no_fuzzy, fluency_full, fl_cases = _run_dim3_fluency(ctx, dataset_coverage)
        session_summary = _run_dim4_sessions(ctx, dataset_coverage)
        formatting_summary = _run_dim5_formatting(ctx, dataset_coverage)
        sealed_ood_summary = _run_dim6_sealed_ood(ctx, dataset_coverage)
        wild_noisy_summary = _run_dim7_wild_noisy(ctx, dataset_coverage)
        paragraph_summary = _run_dim8_paragraphs(ctx, dataset_coverage)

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
        lexicon_source=f"lexicon.bin ({lexicon_bin_path})",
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
        payload = build_json_payload(
            lexicon_bin_path=lexicon_bin_path,
            neural_lm_enabled=neural_lm_active,
            wild_dataset_name=wild_dataset_name,
            dataset_coverage=dataset_coverage,
            gates=gates,
            static_results=static_results,
            streaming_results=streaming_results,
            wild_streaming_results=wild_streaming_results,
            session_summary=session_summary,
            formatting_summary=formatting_summary,
            sealed_ood_summary=sealed_ood_summary,
            wild_noisy_summary=wild_noisy_summary,
            paragraph_summary=paragraph_summary,
        )
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.strict and any(not g.passed for g in gates):
        return 1
    return 0
