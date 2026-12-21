"""Hardware-checked single-process XPC performance bench.

Wraps `mixed-bench --mode interaction` with mandatory AC-power, thermal-throttling,
and system-load preconditions (see `docs/EVALUATION_DESIGN.md` §4.3 item 2). Executes
sequential single-process runs (default 5) and compares 5-run distributions cleanly.

Pure Python standard library only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FRAME_BUDGET_MS = 16.667
DEFAULT_PERF_RUNS = 5
DEFAULT_MAX_LOAD_RATIO = 0.5
DEFAULT_MIN_LOAD_THRESHOLD = 2.0

TRACKED_METRICS: Tuple[Tuple[str, bool], ...] = (
    # (metric_key, lower_is_better)
    ("candidate_paint_p50_ms", True),
    ("candidate_paint_p95_ms", True),
    ("over_1_frame_pct", True),
    ("first_keystroke_ms", True),
    ("cold_handshake_ms", True),
    ("engine_rss_mb", True),
    ("echo_p50_ms", True),
    ("echo_p95_ms", True),
    ("engine_decode_p50_ms", True),
    ("engine_decode_p95_ms", True),
)

_THERM_LIMIT_RE = re.compile(r"\bCPU_Speed_Limit\s*=\s*(\d+)")
_WARNING_LEVEL_RE = re.compile(
    r"(?:thermal|performance)\s+warning\s+level\s*[:=]\s*(\S+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PreconditionCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class PreconditionResult:
    ok: bool
    checks: List[PreconditionCheck]
    reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [asdict(c) for c in self.checks],
            "reasons": list(self.reasons),
        }


def _default_run_cmd(cmd: Sequence[str], timeout: float = 10.0) -> Tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _parse_batt_output(stdout: str) -> Tuple[bool, str]:
    text = stdout.strip()
    lower = text.lower()
    if "ac power" in lower:
        first_line = text.splitlines()[0] if text else "AC Power"
        return True, first_line
    if "battery power" in lower:
        first_line = text.splitlines()[0] if text else "Battery Power"
        return False, f"on battery ({first_line})"
    return False, f"unable to confirm AC power from pmset output: {text!r}"


def _parse_therm_output(stdout: str) -> Tuple[bool, str]:
    text = stdout.strip()
    issues: List[str] = []

    limits = [int(m.group(1)) for m in _THERM_LIMIT_RE.finditer(text)]
    for limit in limits:
        if limit < 100:
            issues.append(f"CPU_Speed_Limit={limit} (<100)")

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if "no thermal warning" in low or "no performance warning" in low or "no cpu power status" in low:
            continue
        m = _WARNING_LEVEL_RE.search(s)
        if m:
            val = m.group(1).strip().strip(".,")
            if val.lower() not in {"0", "none", "no"}:
                issues.append(s)
        elif "warning level" in low and "no " not in low:
            issues.append(s)

    if issues:
        return False, "; ".join(issues)
    if limits:
        return True, f"CPU_Speed_Limit={min(limits)}, no thermal warnings"
    return True, "no thermal or performance warnings"


def check_perf_preconditions(
    *,
    run_cmd: Optional[Callable[[Sequence[str]], Tuple[int, str, str]]] = None,
    get_loadavg: Optional[Callable[[], Tuple[float, float, float]]] = None,
    cpu_count: Optional[Callable[[], Optional[int]]] = None,
    max_load_ratio: float = DEFAULT_MAX_LOAD_RATIO,
    min_load_threshold: float = DEFAULT_MIN_LOAD_THRESHOLD,
) -> PreconditionResult:
    """Verify AC power, absence of thermal throttling, and low system load."""
    runner = run_cmd or _default_run_cmd
    loadavg_fn = get_loadavg or os.getloadavg
    cpu_fn = cpu_count or os.cpu_count

    checks: List[PreconditionCheck] = []
    reasons: List[str] = []

    # 1. AC power via `pmset -g batt`
    try:
        rc, out, err = runner(["pmset", "-g", "batt"])
        if rc != 0:
            ok, detail = False, f"pmset -g batt failed (exit {rc}): {err.strip() or out.strip()}"
        else:
            ok, detail = _parse_batt_output(out)
    except Exception as exc:
        ok, detail = False, f"pmset -g batt error: {exc}"
    checks.append(PreconditionCheck(name="ac_power", ok=ok, detail=detail))
    if not ok:
        reasons.append(f"AC power check failed: {detail}")

    # 2. Thermal throttling via `pmset -g therm`
    try:
        rc, out, err = runner(["pmset", "-g", "therm"])
        if rc != 0:
            ok, detail = False, f"pmset -g therm failed (exit {rc}): {err.strip() or out.strip()}"
        else:
            ok, detail = _parse_therm_output(out)
    except Exception as exc:
        ok, detail = False, f"pmset -g therm error: {exc}"
    checks.append(PreconditionCheck(name="thermal", ok=ok, detail=detail))
    if not ok:
        reasons.append(f"Thermal check failed: {detail}")

    # 3. System load via `os.getloadavg()[0]`
    try:
        cpus = cpu_fn() or 1
        threshold = max(min_load_threshold, max_load_ratio * float(cpus))
        load1 = float(loadavg_fn()[0])
        ok = load1 <= threshold
        detail = f"load1={load1:.2f}, threshold={threshold:.2f} (cpus={cpus})"
    except Exception as exc:
        ok, detail = False, f"loadavg error: {exc}"
    checks.append(PreconditionCheck(name="system_load", ok=ok, detail=detail))
    if not ok:
        reasons.append(f"System load check failed: {detail}")

    return PreconditionResult(ok=len(reasons) == 0, checks=checks, reasons=reasons)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def summarize_distribution(values: Sequence[float]) -> Dict[str, Any]:
    """Compute median, Q25, Q75, IQR, min, max over a sequence of numeric samples."""
    clean = sorted(float(v) for v in values)
    if not clean:
        return {
            "count": 0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
            "values": [],
        }
    q25 = _percentile(clean, 0.25)
    med = _percentile(clean, 0.50)
    q75 = _percentile(clean, 0.75)
    return {
        "count": len(clean),
        "median": round(med, 4),
        "q25": round(q25, 4),
        "q75": round(q75, 4),
        "iqr": round(q75 - q25, 4),
        "min": round(clean[0], 4),
        "max": round(clean[-1], 4),
        "values": [round(float(v), 4) for v in values],
    }


def _ru_maxrss_to_mb(ru_maxrss: int) -> float:
    # Darwin reports ru_maxrss in bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def _exec_bench_with_rss(cmd: Sequence[str]) -> Tuple[int, str, str, Optional[float]]:
    """Run a child command synchronously and capture its exact peak RSS via wait4."""
    proc = subprocess.Popen(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stdout = proc.stdout.read()
    stderr = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    returncode = os.waitstatus_to_exitcode(status)
    # Prevent Popen.__del__ from emitting unwaited-child warnings.
    proc.returncode = returncode
    rss_mb = _ru_maxrss_to_mb(rusage.ru_maxrss) if rusage is not None else None
    return returncode, stdout, stderr, rss_mb


def prepare_interaction_dataset(dataset_path: Path, out_path: Path) -> Path:
    """Ensure input is flat BenchInputCase JSONL; convert document JSONL if needed."""
    lines = [ln for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return dataset_path
    first = json.loads(lines[0])
    if "clauses" not in first:
        return dataset_path

    out_rows: List[str] = []
    for raw in lines:
        doc = json.loads(raw)
        doc_id = str(doc.get("doc_id") or "doc")
        app_prior = doc.get("app_prior") or "balanced"
        prev_ctx = str(doc.get("preceding_context") or "")
        for idx, clause in enumerate(doc.get("clauses") or []):
            case = {
                "id": f"{doc_id}#{idx}",
                "category": clause.get("category") or doc.get("domain") or "mixed",
                "context": prev_ctx,
                "raw_code": clause["raw_code"],
                "expected": clause["expected"],
                "app_prior": app_prior,
            }
            out_rows.append(json.dumps(case, ensure_ascii=False))
            prev_ctx = str(clause["expected"])[-28:]
    out_path.write_text("\n".join(out_rows) + "\n", encoding="utf-8")
    return out_path


def build_interaction_command(
    *,
    bench_bin: Path,
    dataset_path: Path,
    lexicon_bin: Path,
    scheme: Path,
    summary_json: Path,
    models_dir: Optional[Path] = None,
    hotwords: Optional[Path] = None,
    workspace_noise: Optional[Path] = None,
    noise_mode: str = "filtered",
    strict_assets: bool = True,
    gap_ms: int = 0,
) -> List[str]:
    cmd = [
        str(bench_bin),
        "--mode", "interaction",
        "--lexicon-bin", str(lexicon_bin),
        "--scheme", str(scheme),
        "--dataset", str(dataset_path),
        "--gap-ms", str(max(0, gap_ms)),
        "--summary-json", str(summary_json),
    ]
    if models_dir is not None:
        cmd.extend(["--models-dir", str(models_dir)])
    if hotwords is not None and hotwords.is_file():
        cmd.extend(["--hotwords", str(hotwords)])
    if workspace_noise is not None and workspace_noise.is_file():
        cmd.extend(["--workspace-noise", str(workspace_noise), "--noise-mode", noise_mode])
    if strict_assets and models_dir is not None:
        cmd.append("--strict-assets")
    return cmd


def _extract_run_metrics(
    summary: Dict[str, Any],
    *,
    run_index: int,
    wall_seconds: float,
    process_rss_mb: Optional[float],
) -> Dict[str, Any]:
    json_rss = summary.get("engine_rss_mb")
    if json_rss is None:
        json_rss = summary.get("max_rss_mb")
    rss_val = json_rss if json_rss is not None else process_rss_mb

    over_1_pct = summary.get("over_1_frame_pct")
    if over_1_pct is None:
        total_keys = float(summary.get("total_keystrokes") or 0)
        over_cnt = float(summary.get("over_1_frame_count") or 0)
        over_1_pct = (100.0 * over_cnt / total_keys) if total_keys > 0 else 0.0

    return {
        "run_index": run_index,
        "wall_seconds": round(wall_seconds, 3),
        "total_cases": int(summary.get("total_cases") or 0),
        "total_keystrokes": int(summary.get("total_keystrokes") or 0),
        "candidate_paint_p50_ms": float(summary.get("candidate_paint_p50_ms") or 0.0),
        "candidate_paint_p95_ms": float(summary.get("candidate_paint_p95_ms") or 0.0),
        "candidate_paint_max_ms": float(summary.get("candidate_paint_max_ms") or 0.0),
        "over_1_frame_count": int(summary.get("over_1_frame_count") or 0),
        "over_1_frame_pct": float(over_1_pct),
        "first_keystroke_ms": float(summary.get("first_keystroke_ms") or 0.0),
        "cold_handshake_ms": float(summary.get("cold_handshake_ms") or 0.0),
        "echo_p50_ms": float(summary.get("echo_p50_ms") or 0.0),
        "echo_p95_ms": float(summary.get("echo_p95_ms") or 0.0),
        "engine_decode_p50_ms": float(summary.get("engine_decode_p50_ms") or 0.0),
        "engine_decode_p95_ms": float(summary.get("engine_decode_p95_ms") or 0.0),
        "engine_rss_mb": round(float(rss_val), 3) if rss_val is not None else None,
        "engine_diagnostics": summary.get("engine_diagnostics"),
    }


def run_perf_bench(
    bench_bin: Path,
    dataset_path: Path,
    lexicon_bin: Path,
    scheme: Path,
    *,
    models_dir: Optional[Path] = None,
    hotwords: Optional[Path] = None,
    workspace_noise: Optional[Path] = None,
    noise_mode: str = "filtered",
    strict_assets: bool = True,
    gap_ms: int = 0,
    runs: int = DEFAULT_PERF_RUNS,
    force: bool = False,
    run_cmd: Optional[Callable[[Sequence[str]], Tuple[Any, ...]]] = None,
    check_preconditions_fn: Optional[Callable[[], PreconditionResult]] = None,
) -> Dict[str, Any]:
    """Run single-process `mixed-bench --mode interaction` sequentially `runs` times."""
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    precond_fn = check_preconditions_fn or check_perf_preconditions
    precond = precond_fn()
    if not precond.ok and not force:
        joined = "; ".join(precond.reasons) or "unknown precondition failure"
        raise RuntimeError(
            f"Performance bench preconditions failed ({joined}). "
            "Fix environment or pass force=True (--force) for debugging only."
        )

    for label, path in (
        ("bench_bin", bench_bin),
        ("dataset", dataset_path),
        ("lexicon_bin", lexicon_bin),
        ("scheme", scheme),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    if models_dir is not None and not models_dir.is_dir():
        raise FileNotFoundError(f"models_dir not found: {models_dir}")

    exec_fn = run_cmd or _exec_bench_with_rss
    run_records: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="mixed_perf_bench_") as tmp:
        work_dir = Path(tmp)
        bench_dataset = prepare_interaction_dataset(dataset_path, work_dir / "interaction_cases.jsonl")
        for idx in range(runs):
            summary_path = work_dir / f"interaction_run_{idx}.json"
            cmd = build_interaction_command(
                bench_bin=bench_bin,
                dataset_path=bench_dataset,
                lexicon_bin=lexicon_bin,
                scheme=scheme,
                summary_json=summary_path,
                models_dir=models_dir,
                hotwords=hotwords,
                workspace_noise=workspace_noise,
                noise_mode=noise_mode,
                strict_assets=strict_assets,
                gap_ms=gap_ms,
            )
            t0 = time.monotonic()
            result = exec_fn(cmd)
            wall = time.monotonic() - t0
            if len(result) == 4:
                rc, _stdout, stderr, rss_mb = result
            else:
                rc, _stdout, stderr = result[:3]
                rss_mb = None
            if rc != 0:
                tail = "\n".join(str(stderr).strip().splitlines()[-20:])
                raise RuntimeError(f"interaction perf bench run {idx + 1}/{runs} failed (exit {rc}):\n{tail}")
            if not summary_path.is_file():
                raise RuntimeError(f"interaction perf bench run {idx + 1}/{runs} did not produce {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            run_records.append(
                _extract_run_metrics(summary, run_index=idx, wall_seconds=wall, process_rss_mb=rss_mb)
            )

    distributions: Dict[str, Dict[str, Any]] = {}
    for key, _lower_better in TRACKED_METRICS:
        vals = [float(r[key]) for r in run_records if r.get(key) is not None]
        if vals:
            distributions[key] = summarize_distribution(vals)

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "single_process": True,
        "runs_requested": runs,
        "runs_completed": len(run_records),
        "gap_ms": gap_ms,
        "frame_budget_ms": FRAME_BUDGET_MS,
        "forced": bool(force and not precond.ok),
        "preconditions": precond.to_dict(),
        "distributions": distributions,
        "runs": run_records,
    }


def compare_perf_runs(current: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two multi-run perf bench results using median deltas and range/IQR overlap."""
    cur_dist = current.get("distributions") or {}
    base_dist = baseline.get("distributions") or {}

    metrics: Dict[str, Dict[str, Any]] = {}
    any_regressed = False
    for key, lower_is_better in TRACKED_METRICS:
        c = cur_dist.get(key)
        b = base_dist.get(key)
        if not c or not b:
            continue
        c_med = float(c["median"])
        b_med = float(b["median"])
        delta = c_med - b_med
        pct = (100.0 * delta / b_med) if b_med != 0.0 else None

        c_min, c_max = float(c["min"]), float(c["max"])
        b_min, b_max = float(b["min"]), float(b["max"])
        ranges_overlap = not (c_min > b_max or b_min > c_max)

        c_q25, c_q75 = float(c["q25"]), float(c["q75"])
        b_q25, b_q75 = float(b["q25"]), float(b["q75"])
        iqr_overlap = not (c_q25 > b_q75 or b_q25 > c_q75)

        if ranges_overlap or delta == 0.0:
            status = "within_noise"
        elif (delta < 0.0) == lower_is_better:
            status = "improved"
        else:
            status = "regressed"
            any_regressed = True

        metrics[key] = {
            "lower_is_better": lower_is_better,
            "baseline_median": round(b_med, 4),
            "current_median": round(c_med, 4),
            "delta_median": round(delta, 4),
            "pct_change": round(pct, 2) if pct is not None else None,
            "baseline_iqr": float(b["iqr"]),
            "current_iqr": float(c["iqr"]),
            "baseline_range": [round(b_min, 4), round(b_max, 4)],
            "current_range": [round(c_min, 4), round(c_max, 4)],
            "ranges_overlap": ranges_overlap,
            "iqr_overlap": iqr_overlap,
            "status": status,
        }

    return {
        "baseline_runs": baseline.get("runs_completed"),
        "current_runs": current.get("runs_completed"),
        "baseline_forced": bool(baseline.get("forced", False)),
        "current_forced": bool(current.get("forced", False)),
        "any_regressed": any_regressed,
        "metrics": metrics,
    }


def _fmt_dist(d: Optional[Dict[str, Any]], unit: str) -> str:
    if not d:
        return "n/a"
    return f"{d['median']:.2f}{unit} (IQR {d['iqr']:.2f}, range {d['min']:.2f}–{d['max']:.2f})"


def render_perf_markdown(
    current: Dict[str, Any],
    comparison: Optional[Dict[str, Any]] = None,
) -> str:
    """Render a concise Markdown summary of a single-process perf bench run."""
    pre = current.get("preconditions") or {}
    pre_status = "OK" if pre.get("ok") else ("FORCED (INVALID FOR RELEASE)" if current.get("forced") else "FAILED")
    lines = [
        f"## Performance Bench (`--mode interaction`, single-process, n={current.get('runs_completed', 0)})",
        "",
        f"- Preconditions: **{pre_status}**",
    ]
    for chk in pre.get("checks") or []:
        mark = "PASS" if chk.get("ok") else "FAIL"
        lines.append(f"  - `{chk['name']}`: {mark} ({chk['detail']})")

    dists = current.get("distributions") or {}
    cmp_metrics = (comparison or {}).get("metrics") or {}
    lines.extend([
        "",
        "| Metric | Median (IQR, Range) | vs Baseline | Status |",
        "|---|---|---|---|",
    ])
    display = (
        ("candidate_paint_p50_ms", "Candidate Paint P50", "ms"),
        ("candidate_paint_p95_ms", "Candidate Paint P95", "ms"),
        ("over_1_frame_pct", ">16.7ms Frame Overrun", "%"),
        ("first_keystroke_ms", "Cold-Start First Key", "ms"),
        ("cold_handshake_ms", "Cold XPC Handshake", "ms"),
        ("engine_rss_mb", "Engine Peak RSS", " MiB"),
    )
    for key, label, unit in display:
        if key not in dists:
            continue
        cm = cmp_metrics.get(key)
        if cm:
            pct = f" ({cm['pct_change']:+.1f}%)" if cm.get("pct_change") is not None else ""
            vs = f"`{cm['baseline_median']:.2f}` → `{cm['delta_median']:+.2f}{unit}`{pct}"
            status = cm["status"]
        else:
            vs = "-"
            status = "-"
        lines.append(f"| {label} | {_fmt_dist(dists.get(key), unit)} | {vs} | {status} |")
    return "\n".join(lines) + "\n"
