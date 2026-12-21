"""Milestone orchestrator (paired replay + perf bench + usage + Rime + archive).

Implements `docs/EVALUATION_DESIGN.md` §4.3. Designed to integrate cleanly with `cli.py`
via `add_milestone_arguments()` and `run_milestone_cli(args)`.

Pure Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .holdout_builder import append_access_log, record_holdout_access
from .perf_bench import compare_perf_runs, render_perf_markdown, run_perf_bench
from .report import build_report_payload, compare_reports
from .runner import (
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_BENCH_BIN,
    DEFAULT_HOTWORDS,
    DEFAULT_LEXICON_BIN,
    DEFAULT_MODELS_DIR,
    DEFAULT_NOISE,
    DEFAULT_SCHEME,
    ReplayRunResult,
    RunnerConfig,
    collect_fingerprint,
    run_replay,
    sha256_file,
)


def _try_import_usage_report() -> Optional[Any]:
    try:
        from . import usage_report  # type: ignore[attr-defined]
        return usage_report
    except Exception:
        return None


def retire_holdout_to_archive(
    holdout_path: Path,
    archive_path: Path,
    access_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Append completed holdout documents into `archive.jsonl` (deduping by `doc_id`)."""
    if not holdout_path.is_file():
        raise FileNotFoundError(f"holdout_path not found: {holdout_path}")

    holdout_sha = sha256_file(holdout_path)
    existing_ids = set()
    if archive_path.is_file():
        with archive_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                doc_id = obj.get("doc_id")
                if doc_id is not None:
                    existing_ids.add(str(doc_id))

    to_append: List[str] = []
    skipped = 0
    total_holdout_docs = 0
    with holdout_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            total_holdout_docs += 1
            obj = json.loads(s)
            doc_id = str(obj.get("doc_id") or "")
            if doc_id and doc_id in existing_ids:
                skipped += 1
                continue
            if doc_id:
                existing_ids.add(doc_id)
            to_append.append(json.dumps(obj, ensure_ascii=False))

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if to_append:
        needs_leading_nl = False
        if archive_path.is_file() and archive_path.stat().st_size > 0:
            with archive_path.open("rb") as fh:
                fh.seek(-1, 2)
                needs_leading_nl = fh.read(1) != b"\n"
        with archive_path.open("a", encoding="utf-8") as fh:
            if needs_leading_nl:
                fh.write("\n")
            fh.write("\n".join(to_append) + "\n")

    result = {
        "holdout_path": str(holdout_path),
        "holdout_sha256": holdout_sha,
        "archive_path": str(archive_path),
        "total_holdout_docs": total_holdout_docs,
        "appended_docs": len(to_append),
        "skipped_existing_docs": skipped,
        "retired_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if access_log_path is not None:
        append_access_log(
            access_log_path,
            "holdout_retired",
            holdout_sha256=holdout_sha,
            archive_path=str(archive_path),
            appended_docs=len(to_append),
            skipped_existing_docs=skipped,
        )
    return result


def run_rime_anchor(
    *,
    rime_results_path: Optional[Path] = None,
    rime_summary: Optional[Dict[str, Any]] = None,
    rime_cmd: Optional[Sequence[str]] = None,
    run_cmd: Optional[Callable[[Sequence[str]], Tuple[int, str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Load or execute an external Rime anchor summary slot for Milestone comparison."""
    if rime_summary is not None:
        return {"available": True, "source": "inline", **rime_summary}

    if rime_results_path is not None:
        if not rime_results_path.is_file():
            return {"available": False, "source": str(rime_results_path), "error": "file not found"}
        data = json.loads(rime_results_path.read_text(encoding="utf-8"))
        return {"available": True, "source": str(rime_results_path), **data}

    if rime_cmd:
        def _default_run(cmd: Sequence[str]) -> Tuple[int, str, str]:
            p = subprocess.run(
                list(cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            return p.returncode, p.stdout, p.stderr

        runner = run_cmd or _default_run
        rc, stdout, stderr = runner(list(rime_cmd))
        if rc != 0:
            return {
                "available": False,
                "source": "command",
                "error": f"exit {rc}: {stderr.strip()[:200]}",
            }
        data = json.loads(stdout)
        return {"available": True, "source": "command", **data}

    return None


def _build_usage_section(
    *,
    usage_summary: Optional[Dict[str, Any]] = None,
    usage_daily_path: Optional[Path] = None,
    since_date: Optional[str] = None,
    until_date: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    if usage_summary is not None:
        return {"available": True, "summary": usage_summary, "markdown": None}
    if usage_daily_path is None:
        return None

    ur = _try_import_usage_report()
    if ur is None:
        return {
            "available": False,
            "path": str(usage_daily_path),
            "error": "eval.usage_report module not available",
        }
    if not usage_daily_path.is_file():
        return {
            "available": False,
            "path": str(usage_daily_path),
            "error": f"usage_daily file not found: {usage_daily_path}",
        }
    loaded = ur.load_usage_daily(usage_daily_path)
    if hasattr(loaded, "rows"):
        rows = loaded.rows
    elif isinstance(loaded, tuple):
        rows = loaded[0]
    else:
        rows = loaded
    summary = ur.summarize_usage(rows, since_date=since_date, until_date=until_date)
    md = ur.render_usage_markdown(summary) if hasattr(ur, "render_usage_markdown") else None
    return {"available": True, "path": str(usage_daily_path), "summary": summary, "markdown": md}


def run_milestone(
    *,
    holdout_path: Path,
    candidate_config: RunnerConfig,
    baseline_config: Optional[RunnerConfig] = None,
    baseline_report: Optional[Dict[str, Any]] = None,
    access_log_path: Optional[Path] = None,
    bootstrap_resamples: int = 2000,
    perf_current: Optional[Dict[str, Any]] = None,
    perf_baseline: Optional[Dict[str, Any]] = None,
    perf_dataset_path: Optional[Path] = None,
    perf_runs: int = 5,
    perf_force: bool = False,
    run_perf: bool = False,
    usage_summary: Optional[Dict[str, Any]] = None,
    usage_daily_path: Optional[Path] = None,
    usage_since_date: Optional[str] = None,
    usage_until_date: Optional[str] = None,
    rime_results_path: Optional[Path] = None,
    rime_summary: Optional[Dict[str, Any]] = None,
    rime_cmd: Optional[Sequence[str]] = None,
    retire: bool = False,
    archive_path: Optional[Path] = None,
    sealed: bool = True,
    replay_fn: Optional[Callable[[Path, RunnerConfig], ReplayRunResult]] = None,
    fingerprint_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    perf_bench_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    rime_run_cmd: Optional[Callable[[Sequence[str]], Tuple[int, str, str]]] = None,
) -> Dict[str, Any]:
    """Orchestrate a complete Milestone evaluation on a single fresh holdout JSONL."""
    if not holdout_path.is_file():
        raise FileNotFoundError(f"holdout_path not found: {holdout_path}")
    if baseline_config is None and baseline_report is None:
        raise ValueError("Provide either baseline_config or baseline_report for paired Milestone evaluation")

    holdout_sha = sha256_file(holdout_path)
    if access_log_path is not None:
        record_holdout_access(
            access_log_path,
            holdout_sha256=holdout_sha or "unknown",
            purpose="milestone_paired_replay",
        )

    exec_replay = replay_fn or run_replay
    exec_fp = fingerprint_fn or collect_fingerprint

    # 1. Baseline (either precomputed on identical holdout SHA-256 or freshly replayed).
    if baseline_report is not None:
        base_sha = (baseline_report.get("fingerprint") or {}).get("dataset", {}).get("sha256")
        if not base_sha or base_sha != holdout_sha:
            raise ValueError(
                f"baseline_report dataset SHA-256 mismatch (baseline={base_sha}, holdout={holdout_sha})"
            )
        baseline_payload = baseline_report
        baseline_wall = float(baseline_report.get("wall_seconds") or 0.0)
        baseline_source = "precomputed"
    else:
        assert baseline_config is not None
        base_cfg = RunnerConfig(
            **{**baseline_config.__dict__, "sealed": sealed}
        )
        base_run = exec_replay(holdout_path, base_cfg)
        base_fp = exec_fp(base_cfg, holdout_path, profile="milestone", diagnostics=base_run.diagnostics)
        baseline_payload = build_report_payload(
            profile="milestone",
            rows=base_run.rows,
            wall_seconds=base_run.wall_seconds,
            fingerprint=base_fp,
            policy=base_run.policy,
        )
        baseline_wall = base_run.wall_seconds
        baseline_source = "replayed"

    # 2. Candidate replay on the exact same holdout JSONL.
    cand_cfg = RunnerConfig(**{**candidate_config.__dict__, "sealed": sealed})
    cand_run = exec_replay(holdout_path, cand_cfg)
    cand_fp = exec_fp(cand_cfg, holdout_path, profile="milestone", diagnostics=cand_run.diagnostics)
    cand_payload = build_report_payload(
        profile="milestone",
        rows=cand_run.rows,
        wall_seconds=cand_run.wall_seconds,
        fingerprint=cand_fp,
        policy=cand_run.policy,
    )

    # 3. Paired cluster bootstrap comparison.
    comparison = compare_reports(
        baseline_payload,
        cand_payload,
        n_resamples=bootstrap_resamples,
        require_same_dataset=True,
    )

    # Build milestone decision checks (guardrails + primary paired verdict).
    cand_sum = cand_payload["summary"]
    checks: List[Dict[str, Any]] = []
    ucb = cand_sum.get("cn_hijack_ucb95")
    checks.append(
        {
            "name": "Guardrail: CN-Hijack 95% UCB",
            "rule": "<= 1.0%",
            "actual": (
                f"{cand_sum['cn_hijack_fp']}/{cand_sum['cn_targets']} (UCB={ucb * 100:.2f}%)"
                if ucb is not None
                else "N/A"
            ),
            "passed": ucb is not None and ucb <= 0.01,
        }
    )
    cn_cmp = comparison.get("cn_hijack_pp")
    if cn_cmp is not None:
        checks.append(
            {
                "name": "Guardrail: CN-Hijack Paired",
                "rule": "not significantly worse (one-sided α=0.05)",
                "actual": f"{cn_cmp['delta']:+.3f} pp [{cn_cmp['ci_low']:+.3f}, {cn_cmp['ci_high']:+.3f}] ({cn_cmp['verdict']})",
                "passed": cn_cmp["verdict"] != "regressed",
            }
        )
    unr = comparison["unreachable_pp"]
    checks.append(
        {
            "name": "Guardrail: Unreachable Paired",
            "rule": "not significantly worse (one-sided α=0.05)",
            "actual": f"{unr['delta']:+.3f} pp [{unr['ci_low']:+.3f}, {unr['ci_high']:+.3f}] ({unr['verdict']})",
            "passed": unr["verdict"] != "regressed",
        }
    )
    ea = comparison["ea_per_100c"]
    checks.append(
        {
            "name": "Primary: EA/100c Paired",
            "rule": "not significantly regressed (95% CI)",
            "actual": f"{ea['delta']:+.3f} [{ea['ci_low']:+.3f}, {ea['ci_high']:+.3f}] ({ea['verdict']})",
            "passed": ea["verdict"] != "regressed",
        }
    )

    # 4. Optional perf bench section.
    perf_section: Optional[Dict[str, Any]] = None
    cur_perf = perf_current
    if cur_perf is None and run_perf:
        exec_perf = perf_bench_fn or run_perf_bench
        cur_perf = exec_perf(
            cand_cfg.bench_bin,
            perf_dataset_path or holdout_path,
            cand_cfg.lexicon_bin,
            cand_cfg.scheme,
            models_dir=cand_cfg.models_dir,
            hotwords=cand_cfg.hotwords,
            workspace_noise=cand_cfg.workspace_noise,
            noise_mode=cand_cfg.noise_mode,
            strict_assets=cand_cfg.strict_assets,
            runs=perf_runs,
            force=perf_force,
        )
    if cur_perf is not None:
        perf_cmp = compare_perf_runs(cur_perf, perf_baseline) if perf_baseline is not None else None
        perf_section = {"current": cur_perf, "baseline": perf_baseline, "comparison": perf_cmp}

    # 5. Optional real usage report section.
    usage_section = _build_usage_section(
        usage_summary=usage_summary,
        usage_daily_path=usage_daily_path,
        since_date=usage_since_date,
        until_date=usage_until_date,
    )

    # 6. Optional Rime external anchor.
    rime_section = run_rime_anchor(
        rime_results_path=rime_results_path,
        rime_summary=rime_summary,
        rime_cmd=rime_cmd,
        run_cmd=rime_run_cmd,
    )

    # 7. Optional retirement into archive.
    retirement: Optional[Dict[str, Any]] = None
    if retire:
        if archive_path is None:
            raise ValueError("archive_path is required when retire=True")
        retirement = retire_holdout_to_archive(holdout_path, archive_path, access_log_path=access_log_path)

    if sealed:
        # Strip raw sentence text from comparison movers in sealed milestone payload.
        for key in ("top_improved", "top_regressed"):
            for mover in comparison.get(key) or []:
                mover.pop("expected", None)
                mover.pop("baseline_top1", None)
                mover.pop("current_top1", None)

    return {
        "schema_version": 2,
        "profile": "milestone",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed": sealed,
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "holdout": {
            "path": str(holdout_path),
            "sha256": holdout_sha,
            "documents": cand_sum["documents"],
            "clauses": cand_sum["clauses"],
        },
        "replay": {
            "baseline_source": baseline_source,
            "baseline_wall_seconds": round(baseline_wall, 2),
            "candidate_wall_seconds": round(cand_run.wall_seconds, 2),
            "baseline_fingerprint": baseline_payload.get("fingerprint"),
            "candidate_fingerprint": cand_payload.get("fingerprint"),
            "baseline_summary": baseline_payload.get("summary"),
            "candidate_summary": cand_sum,
            "policy": cand_run.policy,
        },
        "comparison": comparison,
        "perf": perf_section,
        "usage": usage_section,
        "rime_anchor": rime_section,
        "retirement": retirement,
    }


def render_milestone_markdown(payload: Dict[str, Any]) -> str:
    """Render an executive Markdown report for a Milestone evaluation."""
    status = "PASS" if payload.get("passed") else "FAIL"
    ho = payload.get("holdout") or {}
    rep = payload.get("replay") or {}
    cand_s = rep.get("candidate_summary") or {}
    base_s = rep.get("baseline_summary") or {}
    cmp_d = payload.get("comparison") or {}

    base_commit = ((rep.get("baseline_fingerprint") or {}).get("git_commit") or "unknown")[:10]
    cand_commit = ((rep.get("candidate_fingerprint") or {}).get("git_commit") or "unknown")[:10]

    lines = [
        f"# MixedInput Evaluation (`milestone`) — **{status}**",
        "",
        f"- Generated: `{payload.get('generated_at', '')}` | Sealed: `{bool(payload.get('sealed', True))}`",
        f"- Holdout: `{ho.get('sha256', 'unknown')[:12]}` ({ho.get('documents', 0)} docs, {ho.get('clauses', 0)} clauses)",
        f"- Baseline: `{base_commit}` ({rep.get('baseline_source', 'unknown')}, `{rep.get('baseline_wall_seconds', 0)}s`) → Candidate: `{cand_commit}` (`{rep.get('candidate_wall_seconds', 0)}s`)",
        "",
        "## Paired Quality on Fresh Holdout",
        "",
        "| Metric | Baseline | Candidate | Δ (95% CI) | Verdict |",
        "|---|---:|---:|---|---|",
    ]
    ea = cmp_d.get("ea_per_100c")
    if ea:
        lines.append(
            f"| **EA/100c** (primary, lower better) | {base_s.get('ea_per_100c', 0.0):.2f} | "
            f"**{cand_s.get('ea_per_100c', 0.0):.2f}** | "
            f"`{ea['delta']:+.2f}` [`{ea['ci_low']:+.2f}`, `{ea['ci_high']:+.2f}`] | **{ea['verdict']}** |"
        )
    unr = cmp_d.get("unreachable_pp")
    if unr:
        lines.append(
            f"| Guardrail: Unreachable | {base_s.get('unreachable_rate', 0.0)*100:.2f}% | "
            f"{cand_s.get('unreachable_rate', 0.0)*100:.2f}% | "
            f"`{unr['delta']:+.2f} pp` [`{unr['ci_low']:+.2f}`, `{unr['ci_high']:+.2f}`] | {unr['verdict']} |"
        )
    t1 = cmp_d.get("one_shot_top1_pp")
    if t1:
        lines.append(
            f"| Diag: One-Shot Top-1 | {base_s.get('one_shot_top1_rate', 0.0)*100:.2f}% | "
            f"{cand_s.get('one_shot_top1_rate', 0.0)*100:.2f}% | "
            f"`{t1['delta']:+.2f} pp` [`{t1['ci_low']:+.2f}`, `{t1['ci_high']:+.2f}`] | {t1['verdict']} |"
        )
    ucb = cand_s.get("cn_hijack_ucb95")
    lines.append(
        f"| Guardrail: CN-Hijack | {base_s.get('cn_hijack_fp', 0)}/{base_s.get('cn_targets', 0)} | "
        f"{cand_s.get('cn_hijack_fp', 0)}/{cand_s.get('cn_targets', 0)} | "
        f"UCB95 `{(ucb * 100):.2f}%` | {'PASS' if (ucb is not None and ucb <= 0.01) else 'FAIL'} |" if ucb is not None else
        f"| Guardrail: CN-Hijack | {base_s.get('cn_hijack_fp', 0)}/{base_s.get('cn_targets', 0)} | {cand_s.get('cn_hijack_fp', 0)}/{cand_s.get('cn_targets', 0)} | N/A | - |"
    )

    if payload.get("checks"):
        lines.extend(["", "### Gates & Guardrails", "", "| Check | Rule | Actual | Status |", "|---|---|---|---|"])
        for c in payload["checks"]:
            lines.append(f"| {c['name']} | {c['rule']} | {c['actual']} | **{'PASS' if c['passed'] else 'FAIL'}** |")

    slices = cand_s.get("slices") or {}
    base_slices = base_s.get("slices") or {}
    if slices:
        lines.extend([
            "",
            "### Domain Slices (diagnostic)",
            "",
            "| Domain/Slice | Docs | Clauses | Baseline EA | Candidate EA | Top-1 |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for name, sl in sorted(slices.items()):
            b_ea = base_slices.get(name, {}).get("ea_per_100c")
            b_str = f"{b_ea:.2f}" if b_ea is not None else "-"
            lines.append(
                f"| `{name}` | {sl['documents']} | {sl['clauses']} | {b_str} | "
                f"{sl['ea_per_100c']:.2f} | {sl['one_shot_top1_rate']*100:.1f}% |"
            )

    perf = payload.get("perf")
    if perf and perf.get("current"):
        lines.extend(["", render_perf_markdown(perf["current"], perf.get("comparison")).rstrip()])

    usage = payload.get("usage")
    if usage:
        lines.extend(["", "## Real Usage Report", ""])
        if usage.get("available"):
            if usage.get("markdown"):
                lines.append(str(usage["markdown"]).rstrip())
            else:
                lines.append(f"```json\n{json.dumps(usage.get('summary') or {}, ensure_ascii=False, indent=2)}\n```")
        else:
            lines.append(f"- Unavailable: {usage.get('error', 'unknown')}")

    rime = payload.get("rime_anchor")
    if rime is not None:
        lines.extend(["", "## External Anchor (Rime)", ""])
        if rime.get("available"):
            cand_ea = cand_s.get("ea_per_100c")
            rime_ea = rime.get("ea_per_100c")
            rel = ""
            if isinstance(cand_ea, (int, float)) and isinstance(rime_ea, (int, float)):
                rel = f" (MixedInput − Rime = `{cand_ea - rime_ea:+.2f}` EA/100c)"
            lines.append(
                f"- Source: `{rime.get('source', 'unknown')}` | Rime EA/100c: `{rime_ea}`{rel} | "
                f"Top-1: `{rime.get('one_shot_top1_rate')}` | Unreachable: `{rime.get('unreachable_rate')}`"
            )
        else:
            lines.append(f"- Unavailable: {rime.get('error', 'unknown')}")

    ret = payload.get("retirement")
    if ret:
        lines.extend([
            "",
            "## Holdout Retirement",
            "",
            f"- Archived `{ret.get('appended_docs', 0)}` new docs (skipped `{ret.get('skipped_existing_docs', 0)}` existing) → `{ret.get('archive_path')}`",
        ])

    return "\n".join(lines) + "\n"


def add_milestone_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach Milestone CLI options to an `argparse.ArgumentParser`."""
    parser.add_argument("--holdout", type=Path, required=True, help="Fresh Milestone holdout JSONL")
    parser.add_argument("--bench-bin", type=Path, default=DEFAULT_BENCH_BIN)
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--no-neural", action="store_true")
    parser.add_argument("--no-strict-assets", action="store_true")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    parser.add_argument("--hotwords", type=Path, default=DEFAULT_HOTWORDS)
    parser.add_argument("--workspace-noise", type=Path, default=DEFAULT_NOISE)
    parser.add_argument("--noise-mode", choices=("filtered", "naive"), default="filtered")
    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument("--baseline-bench-bin", type=Path, default=None)
    parser.add_argument("--baseline-lexicon-bin", type=Path, default=None)
    parser.add_argument("--baseline-models-dir", type=Path, default=None)
    parser.add_argument("--baseline-report", type=Path, default=None, help="Precomputed baseline JSON on same holdout SHA-256")
    parser.add_argument("--access-log", type=Path, default=None, help="Sealed holdout_access.jsonl path")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)

    parser.add_argument("--run-perf", action="store_true", help="Run single-process XPC perf bench")
    parser.add_argument("--perf-dataset", type=Path, default=None)
    parser.add_argument("--perf-runs", type=int, default=5)
    parser.add_argument("--perf-force", action="store_true")
    parser.add_argument("--perf-baseline", type=Path, default=None)

    parser.add_argument("--usage-daily", type=Path, default=None)
    parser.add_argument("--usage-since", type=str, default=None)
    parser.add_argument("--usage-until", type=str, default=None)
    parser.add_argument("--rime-results", type=Path, default=None)

    parser.add_argument("--retire", action="store_true")
    parser.add_argument("--archive-path", type=Path, default=None)
    parser.add_argument("--unsealed", action="store_true", help="Allow text movers in report JSON")

    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--output", "-o", type=Path, default=None)
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--strict", action="store_true")
    return parser


def run_milestone_cli(args: argparse.Namespace) -> int:
    """Clean CLI entrypoint so `cli.py` can delegate `--profile milestone` in a few lines."""
    cand_cfg = RunnerConfig(
        bench_bin=args.bench_bin,
        lexicon_bin=args.lexicon_bin,
        scheme=args.scheme,
        models_dir=None if getattr(args, "no_neural", False) else args.models_dir,
        hotwords=args.hotwords,
        workspace_noise=args.workspace_noise,
        noise_mode=getattr(args, "noise_mode", "filtered"),
        strict_assets=not getattr(args, "no_strict_assets", False),
        workers=max(1, getattr(args, "workers", 2)),
        sealed=not getattr(args, "unsealed", False),
    )

    baseline_report = None
    baseline_cfg = None
    base_rep_path = getattr(args, "baseline_report", None)
    if base_rep_path is not None:
        baseline_report = json.loads(Path(base_rep_path).read_text(encoding="utf-8"))
    else:
        baseline_cfg = RunnerConfig(
            bench_bin=getattr(args, "baseline_bench_bin", None) or args.bench_bin,
            lexicon_bin=getattr(args, "baseline_lexicon_bin", None) or args.lexicon_bin,
            scheme=args.scheme,
            models_dir=getattr(args, "baseline_models_dir", None) or cand_cfg.models_dir,
            hotwords=args.hotwords,
            workspace_noise=args.workspace_noise,
            noise_mode=cand_cfg.noise_mode,
            strict_assets=cand_cfg.strict_assets,
            workers=cand_cfg.workers,
            sealed=cand_cfg.sealed,
        )

    perf_baseline = None
    pb_path = getattr(args, "perf_baseline", None)
    if pb_path is not None:
        perf_baseline = json.loads(Path(pb_path).read_text(encoding="utf-8"))

    payload = run_milestone(
        holdout_path=Path(getattr(args, "holdout", None) or args.dataset),
        candidate_config=cand_cfg,
        baseline_config=baseline_cfg,
        baseline_report=baseline_report,
        access_log_path=getattr(args, "access_log", None),
        bootstrap_resamples=getattr(args, "bootstrap_resamples", 2000),
        perf_baseline=perf_baseline,
        perf_dataset_path=getattr(args, "perf_dataset", None),
        perf_runs=getattr(args, "perf_runs", 5),
        perf_force=bool(getattr(args, "perf_force", False)),
        run_perf=bool(getattr(args, "run_perf", False)),
        usage_daily_path=getattr(args, "usage_daily", None),
        usage_since_date=getattr(args, "usage_since", None),
        usage_until_date=getattr(args, "usage_until", None),
        rime_results_path=getattr(args, "rime_results", None),
        retire=bool(getattr(args, "retire", False)),
        archive_path=getattr(args, "archive_path", None),
        sealed=not getattr(args, "unsealed", False),
    )
    markdown = render_milestone_markdown(payload)
    print(markdown)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = getattr(args, "tag", None)
    stem = f"{ts}_milestone" + (f"_{tag}" if tag else "")
    archive_dir = getattr(args, "archive_dir", DEFAULT_ARCHIVE_DIR)
    md_path = getattr(args, "output", None) or (archive_dir / f"{stem}.md")
    json_path = getattr(args, "json_output", None) or (archive_dir / f"{stem}.json")
    for path, content in (
        (Path(md_path), markdown),
        (Path(json_path), json.dumps(payload, ensure_ascii=False, indent=2) + "\n"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path}", file=sys.stderr)

    strict = bool(getattr(args, "strict", False))
    return 0 if (not strict or payload["passed"]) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="MixedInput Evaluation Milestone Orchestrator.")
    add_milestone_arguments(parser)
    return run_milestone_cli(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
