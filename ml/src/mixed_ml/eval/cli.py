"""CLI entrypoint for MixedInput Evaluation (`test` / `dev` / `milestone`)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from .holdout_builder import main as run_build_holdout_cli
from .milestone import add_milestone_arguments, run_milestone_cli
from .report import build_report_payload, compare_reports, render_markdown, summarize_rows
from .runner import (
    DEFAULT_APP_SUPPORT,
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_BENCH_BIN,
    DEFAULT_DEV_BASELINE,
    DEFAULT_DEV_DATASET,
    DEFAULT_DIAGNOSTIC_CLAUSES,
    DEFAULT_FLUENCY_DATASET,
    DEFAULT_HOTWORDS,
    DEFAULT_LEXICON_BIN,
    DEFAULT_MODELS_DIR,
    DEFAULT_NOISE,
    DEFAULT_SCHEME,
    DEFAULT_SMOKE_DATASET,
    RunnerConfig,
    check_aa_determinism,
    collect_fingerprint,
    run_fluency_diagnostic,
    run_replay,
    run_streaming_diagnostic,
)
from .usage_report import (
    load_friction_summary,
    load_usage_daily,
    render_usage_markdown,
    summarize_usage,
)


def _attach_milestone_arguments(parser: argparse.ArgumentParser) -> None:
    """Reuse `milestone.add_milestone_arguments` without conflicting with shared CLI options."""
    existing_opts = set(parser._option_string_actions.keys())
    group = parser.add_argument_group("milestone options (--profile milestone)")
    temp = argparse.ArgumentParser(add_help=False)
    add_milestone_arguments(temp)
    for action in temp._actions:
        if not action.option_strings:
            continue
        if any(opt in existing_opts for opt in action.option_strings):
            continue
        kwargs: dict[str, Any] = {
            "dest": action.dest,
            "default": action.default,
            "help": action.help,
        }
        if isinstance(action, argparse._StoreTrueAction):
            kwargs["action"] = "store_true"
        elif isinstance(action, argparse._StoreFalseAction):
            kwargs["action"] = "store_false"
        else:
            kwargs["type"] = action.type
            if action.choices is not None:
                kwargs["choices"] = action.choices
            # `--holdout` is only required when `--profile milestone` runs without `--dataset`.
            kwargs["required"] = False
        group.add_argument(*action.option_strings, **kwargs)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MixedInput Evaluation (conservative-user replay + paired bootstrap).",
        epilog="Subcommands:\n  build-holdout   Build a fresh sealed Milestone holdout dataset (run `scripts/eval.py build-holdout --help`).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--profile", choices=("test", "dev", "milestone"), default="dev")
    p.add_argument("--dataset", type=Path, default=None, help="Override dataset JSONL (defaults to ml/data/eval/ smoke/dev)")
    p.add_argument("--workers", type=int, default=None, help="Document-sharded workers (default: 1 for test, 2 for dev)")
    p.add_argument("--bench-bin", type=Path, default=DEFAULT_BENCH_BIN)
    p.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--no-neural", action="store_true", help="Disable NeuralEngine")
    p.add_argument("--no-strict-assets", action="store_true", help="Allow neural asset degradation")
    p.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    p.add_argument("--hotwords", type=Path, default=DEFAULT_HOTWORDS)
    p.add_argument("--workspace-noise", type=Path, default=DEFAULT_NOISE)
    p.add_argument("--noise-mode", choices=("filtered", "naive"), default="filtered")
    p.add_argument("--compare", type=Path, default=None, help="Baseline report JSON to compare against")
    p.add_argument("--no-compare", action="store_true", help="Disable automatic comparison with dev_baseline.json")
    p.add_argument("--pin-baseline", action="store_true", help="Pin this run's JSON as the dev baseline")
    p.add_argument("--baseline-path", type=Path, default=DEFAULT_DEV_BASELINE)
    p.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    p.add_argument("--no-archive", action="store_true")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--output", "-o", type=Path, default=None, help="Explicit Markdown output path")
    p.add_argument("--json-output", type=Path, default=None, help="Explicit JSON output path")
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--with-diagnostics", action="store_true", help="Run optional streaming (200c, single-process) and fluency (200c) diagnostic slices (not gated)")
    p.add_argument("--skip-diagnostics", action="store_true", help="Skip optional diagnostic slices")
    p.add_argument("--diagnostic-clauses", type=int, default=DEFAULT_DIAGNOSTIC_CLAUSES, help="Clause count per diagnostic slice (default: 200)")
    p.add_argument("--fluency-dataset", type=Path, default=DEFAULT_FLUENCY_DATASET, help="Path to benchmark_fluency_v2.jsonl")
    p.add_argument("--usage-daily", type=Path, default=None, help="Path to usage_daily.jsonl for real usage reporting")
    p.add_argument("--friction-log", type=Path, default=None, help="Optional path to friction_log.jsonl for counts-only summary")
    p.add_argument("--usage-since", type=str, default=None, help="Inclusive start date (YYYY-MM-DD) for usage report")
    p.add_argument("--usage-until", type=str, default=None, help="Inclusive end date (YYYY-MM-DD) for usage report")
    p.add_argument("--usage-only", action="store_true", help="Render the real usage report from usage_daily.jsonl without running mixed-bench")
    p.add_argument("--strict", action="store_true", help="Exit 1 if any gate / guardrail fails")
    _attach_milestone_arguments(p)
    return p.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _smoke_baseline_ea_from_dev(baseline: dict[str, Any], smoke_rows: Sequence[dict[str, Any]]) -> float | None:
    smoke_ids = {r["doc_id"] for r in smoke_rows}
    matched = [r for r in (baseline.get("clauses") or []) if r.get("doc_id") in smoke_ids]
    if len({r["doc_id"] for r in matched}) != len(smoke_ids):
        return None
    return summarize_rows(matched)["ea_per_100c"]


def _run_usage_only(args: argparse.Namespace) -> int:
    usage_path = args.usage_daily or (DEFAULT_APP_SUPPORT / "usage_daily.jsonl")
    friction_path = args.friction_log or (DEFAULT_APP_SUPPORT / "friction_log.jsonl")
    loaded = load_usage_daily(usage_path)
    friction = load_friction_summary(friction_path) if friction_path is not None else None
    summary = summarize_usage(
        loaded.rows,
        since_date=args.usage_since,
        until_date=args.usage_until,
        skipped_lines=loaded.skipped_lines,
        friction_summary=friction,
    )
    markdown = render_usage_markdown(summary)
    print(markdown)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.json_output}", file=sys.stderr)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "build-holdout":
        return run_build_holdout_cli(raw_argv[1:])
    args = parse_args(raw_argv)
    if args.usage_only:
        return _run_usage_only(args)
    if args.profile == "milestone":
        if args.holdout is None and args.dataset is None:
            print(
                "Error: --profile milestone requires --holdout <path> (or --dataset <path>).",
                file=sys.stderr,
            )
            return 2
        if args.workers is None:
            args.workers = 2
        return run_milestone_cli(args)

    dataset_path = args.dataset or (DEFAULT_SMOKE_DATASET if args.profile == "test" else DEFAULT_DEV_DATASET)
    workers = args.workers if args.workers is not None else (1 if args.profile == "test" else 2)

    if args.compare is not None and not args.compare.is_file():
        print(
            f"Error: --compare baseline file not found: {args.compare}",
            file=sys.stderr,
        )
        return 2

    compare_path: Path | None = args.compare
    if compare_path is None and not args.no_compare and args.baseline_path.is_file():
        compare_path = args.baseline_path

    is_initial_pin = bool(
        args.pin_baseline
        and args.profile == "dev"
        and not args.baseline_path.is_file()
    )
    require_baseline = bool(
        args.strict
        and not args.no_compare
        and not is_initial_pin
    )
    if require_baseline and compare_path is None:
        print(
            f"Error: --profile {args.profile} --strict requires a baseline report, "
            f"but `{args.baseline_path}` does not exist and --compare was not provided. "
            "Initialize the baseline with `python3 scripts/eval.py --profile dev --pin-baseline --no-compare`, "
            "pass `--compare <baseline.json>`, or pass `--no-compare` for an exploratory run.",
            file=sys.stderr,
        )
        return 2

    config = RunnerConfig(
        bench_bin=args.bench_bin,
        lexicon_bin=args.lexicon_bin,
        scheme=args.scheme,
        models_dir=None if args.no_neural else args.models_dir,
        hotwords=args.hotwords,
        workspace_noise=args.workspace_noise,
        noise_mode=args.noise_mode,
        strict_assets=not args.no_strict_assets,
        workers=max(1, workers),
    )

    run_a = run_replay(dataset_path, config)
    aa_check: dict[str, Any] | None = None
    total_wall = run_a.wall_seconds
    if args.profile == "test":
        run_b = run_replay(dataset_path, config)
        aa_check = check_aa_determinism(run_a.rows, run_b.rows)
        total_wall = round(run_a.wall_seconds + run_b.wall_seconds, 2)

    fp = collect_fingerprint(config, dataset_path, profile=args.profile, diagnostics=run_a.diagnostics)
    draft = build_report_payload(
        profile=args.profile,
        rows=run_a.rows,
        wall_seconds=total_wall,
        fingerprint=fp,
        policy=run_a.policy,
        aa_check=aa_check,
    )

    comparison: dict[str, Any] | None = None
    smoke_baseline_ea: float | None = None
    if compare_path is not None:
        baseline = _load_json(compare_path)
        if args.profile == "test":
            base_sha = (baseline.get("fingerprint") or {}).get("dataset", {}).get("sha256")
            if base_sha == fp["dataset"]["sha256"]:
                comparison = compare_reports(baseline, draft, n_resamples=args.bootstrap_resamples)
                smoke_baseline_ea = baseline["summary"]["ea_per_100c"]
            else:
                smoke_baseline_ea = _smoke_baseline_ea_from_dev(baseline, run_a.rows)
        else:
            comparison = compare_reports(baseline, draft, n_resamples=args.bootstrap_resamples)

    diagnostic_slices: dict[str, Any] | None = None
    if args.with_diagnostics and not args.skip_diagnostics:
        streaming_diag = run_streaming_diagnostic(dataset_path, config, max_clauses=args.diagnostic_clauses)
        fluency_diag = run_fluency_diagnostic(args.fluency_dataset, config, max_clauses=args.diagnostic_clauses)
        diagnostic_slices = {
            "streaming": streaming_diag,
            "fluency": fluency_diag,
        }
        total_wall = round(
            total_wall
            + float(streaming_diag.get("wall_seconds", 0.0))
            + float(fluency_diag.get("wall_seconds", 0.0)),
            2,
        )

    report = build_report_payload(
        profile=args.profile,
        rows=run_a.rows,
        wall_seconds=total_wall,
        fingerprint=fp,
        policy=run_a.policy,
        aa_check=aa_check,
        comparison=comparison,
        smoke_baseline_ea=smoke_baseline_ea,
        diagnostic_slices=diagnostic_slices,
        require_baseline=require_baseline,
        baseline_hint=str(compare_path or args.baseline_path),
    )
    markdown = render_markdown(report)
    print(markdown)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{ts}_{args.profile}" + (f"_{args.tag}" if args.tag else "")
    md_path = args.output or (None if args.no_archive else args.archive_dir / f"{stem}.md")
    json_path = args.json_output or (None if args.no_archive else args.archive_dir / f"{stem}.json")
    for path, content in (
        (md_path, markdown),
        (json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n"),
    ):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {path}", file=sys.stderr)

    if args.pin_baseline:
        if args.profile != "dev":
            print("Warning: --pin-baseline is intended for --profile dev; skipping.", file=sys.stderr)
        elif not report["passed"]:
            print("Error: refusing to pin baseline because one or more checks failed.", file=sys.stderr)
            return 1
        else:
            args.baseline_path.parent.mkdir(parents=True, exist_ok=True)
            args.baseline_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Pinned dev baseline -> {args.baseline_path}", file=sys.stderr)

    return 0 if (not args.strict or report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
