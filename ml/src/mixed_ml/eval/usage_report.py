"""Privacy-safe daily usage aggregation and legacy-tolerant friction summary.

Reads append-only delta rows from `usage_daily.jsonl` (produced by `UsageDailyLogger` in Swift)
and optional event summaries from `friction_log.jsonl`. Pure Python standard library only.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
Z_95 = 1.959963984540054

KEY_FIELDS: Tuple[str, ...] = (
    "date",
    "engine_build_hash",
    "model_manifest_hash",
    "app_prior",
)

COUNTER_FIELDS: Tuple[str, ...] = (
    "commits",
    "committed_chars",
    "rank_1_commits",
    "rank_2_to_7_commits",
    "rank_paged_commits",
    "prefix_commits",
    "post_commit_backspace_5s",
    "page_flips",
    "forgets",
)


@dataclass(frozen=True)
class UsageDailyLoadResult:
    rows: List[Dict[str, Any]]
    skipped_lines: int
    raw_rows: int


def wilson_ci(successes: int, total: int, z: float = Z_95) -> Optional[Tuple[float, float]]:
    """Two-sided Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == int(total) else min(1.0, center + half)
    return (lo, hi)


def _is_valid_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _parse_usage_row(raw: Any) -> Optional[Tuple[Tuple[str, str, str, str], Dict[str, int]]]:
    if not isinstance(raw, dict):
        return None
    if "schema_version" in raw:
        sv = raw["schema_version"]
        if not _is_valid_int(sv) or sv != SCHEMA_VERSION:
            return None

    key_vals: List[str] = []
    for field in KEY_FIELDS:
        val = raw.get(field)
        if not isinstance(val, str) or not val.strip():
            return None
        key_vals.append(val.strip())

    counters: Dict[str, int] = {}
    for field in COUNTER_FIELDS:
        val = raw.get(field, 0)
        if not _is_valid_int(val) or val < 0:
            return None
        counters[field] = val

    return (key_vals[0], key_vals[1], key_vals[2], key_vals[3]), counters


def load_usage_daily(path: Path) -> UsageDailyLoadResult:
    """Load and sum append-only `usage_daily.jsonl` delta rows by their 4-tuple key.

    Malformed lines, unsupported schema versions, and rows with invalid/negative counters
    are skipped gracefully and counted in `skipped_lines`.
    """
    if not path.is_file():
        return UsageDailyLoadResult(rows=[], skipped_lines=0, raw_rows=0)

    merged: Dict[Tuple[str, str, str, str], Dict[str, int]] = {}
    skipped = 0
    raw_rows = 0

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                skipped += 1
                continue
            parsed = _parse_usage_row(payload)
            if parsed is None:
                skipped += 1
                continue
            key, counters = parsed
            raw_rows += 1
            acc = merged.setdefault(key, {f: 0 for f in COUNTER_FIELDS})
            for f in COUNTER_FIELDS:
                acc[f] += counters[f]

    rows: List[Dict[str, Any]] = []
    for key in sorted(merged):
        date_str, engine_hash, manifest_hash, app_prior = key
        row: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "date": date_str,
            "engine_build_hash": engine_hash,
            "model_manifest_hash": manifest_hash,
            "app_prior": app_prior,
        }
        row.update(merged[key])
        rows.append(row)

    return UsageDailyLoadResult(rows=rows, skipped_lines=skipped, raw_rows=raw_rows)


def _extract_iso_date(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc).strftime("%Y-%m-%d")
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromtimestamp(float(text), tz=timezone.utc).strftime("%Y-%m-%d")
        except ValueError:
            pass
        if len(text) >= 10 and text[4] == "-" and text[7] == "-":
            candidate = text[:10]
            try:
                datetime.strptime(candidate, "%Y-%m-%d")
                return candidate
            except ValueError:
                return None
    return None


def load_friction_summary(path: Path) -> Dict[str, Any]:
    """Summarize `friction_log.jsonl` event counts and date range without retaining any text.

    Tolerates unknown and legacy event `type` values (e.g. `punctuation_flip`).
    """
    if not path.is_file():
        return {
            "exists": False,
            "path": str(path),
            "total_events": 0,
            "skipped_lines": 0,
            "counts_by_type": {},
            "date_min": None,
            "date_max": None,
        }

    counts: Counter = Counter()
    skipped = 0
    total = 0
    date_min: Optional[str] = None
    date_max: Optional[str] = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(payload, dict):
                skipped += 1
                continue
            ev_type = payload.get("type")
            type_name = ev_type.strip() if isinstance(ev_type, str) and ev_type.strip() else "unknown"
            counts[type_name] += 1
            total += 1
            date_str = _extract_iso_date(payload.get("timestamp") or payload.get("date"))
            if date_str:
                if date_min is None or date_str < date_min:
                    date_min = date_str
                if date_max is None or date_str > date_max:
                    date_max = date_str

    return {
        "exists": True,
        "path": str(path),
        "total_events": total,
        "skipped_lines": skipped,
        "counts_by_type": dict(sorted(counts.items())),
        "date_min": date_min,
        "date_max": date_max,
    }


def _compute_metrics(counters: Mapping[str, int]) -> Dict[str, Any]:
    commits = int(counters.get("commits", 0))
    committed_chars = int(counters.get("committed_chars", 0))
    r1 = int(counters.get("rank_1_commits", 0))
    r2_7 = int(counters.get("rank_2_to_7_commits", 0))
    r_paged = int(counters.get("rank_paged_commits", 0))
    prefix = int(counters.get("prefix_commits", 0))
    backspace_5s = int(counters.get("post_commit_backspace_5s", 0))
    page_flips = int(counters.get("page_flips", 0))
    forgets = int(counters.get("forgets", 0))

    non_top1_num = r2_7 + r_paged
    if commits > 0:
        non_top1_rate: Optional[float] = round(non_top1_num / commits, 6)
        non_top1_bounds = wilson_ci(non_top1_num, commits)
        non_top1_ci: Optional[Dict[str, float]] = (
            {"low": round(non_top1_bounds[0], 6), "high": round(non_top1_bounds[1], 6)}
            if non_top1_bounds is not None
            else None
        )
        post_edit_rate: Optional[float] = round(backspace_5s / commits, 6)
        post_edit_bounds = wilson_ci(backspace_5s, commits)
        post_edit_ci: Optional[Dict[str, float]] = (
            {"low": round(post_edit_bounds[0], 6), "high": round(post_edit_bounds[1], 6)}
            if post_edit_bounds is not None
            else None
        )
        paged_rate: Optional[float] = round(r_paged / commits, 6)
    else:
        non_top1_rate = None
        non_top1_ci = None
        post_edit_rate = None
        post_edit_ci = None
        paged_rate = None

    extra_actions_approx = r2_7 + r_paged + page_flips + prefix + backspace_5s
    real_ea_approx: Optional[float] = (
        round(100.0 * extra_actions_approx / committed_chars, 4) if committed_chars > 0 else None
    )

    return {
        "commits": commits,
        "committed_chars": committed_chars,
        "rank_1_commits": r1,
        "rank_2_to_7_commits": r2_7,
        "rank_paged_commits": r_paged,
        "prefix_commits": prefix,
        "post_commit_backspace_5s": backspace_5s,
        "page_flips": page_flips,
        "forgets": forgets,
        "non_top1_rate": non_top1_rate,
        "non_top1_ci95": non_top1_ci,
        "post_commit_edit_rate": post_edit_rate,
        "post_commit_edit_ci95": post_edit_ci,
        "paged_rate": paged_rate,
        "real_ea_per_100c_approx": real_ea_approx,
    }


def _zero_counters() -> Dict[str, int]:
    return {f: 0 for f in COUNTER_FIELDS}


def summarize_usage(
    rows: Iterable[Mapping[str, Any]],
    *,
    since_date: Optional[str] = None,
    until_date: Optional[str] = None,
    skipped_lines: int = 0,
    friction_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate usage rows by `(engine_build_hash, model_manifest_hash)` with `app_prior` breakdown."""
    filtered: List[Mapping[str, Any]] = []
    for row in rows:
        date_str = str(row.get("date", ""))
        if since_date is not None and date_str < since_date:
            continue
        if until_date is not None and date_str > until_date:
            continue
        filtered.append(row)

    overall_acc = _zero_counters()
    group_acc: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(_zero_counters)
    group_app_acc: Dict[Tuple[str, str], Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(_zero_counters))
    group_dates: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    all_dates: List[str] = []

    for row in filtered:
        engine_hash = str(row.get("engine_build_hash", "unknown"))
        manifest_hash = str(row.get("model_manifest_hash", "none"))
        app_prior = str(row.get("app_prior", "balanced"))
        date_str = str(row.get("date", ""))
        gkey = (engine_hash, manifest_hash)
        if date_str:
            group_dates[gkey].append(date_str)
            all_dates.append(date_str)
        for field in COUNTER_FIELDS:
            val = int(row.get(field, 0))
            overall_acc[field] += val
            group_acc[gkey][field] += val
            group_app_acc[gkey][app_prior][field] += val

    groups: List[Dict[str, Any]] = []
    for gkey in sorted(
        group_acc,
        key=lambda k: (min(group_dates[k]) if group_dates[k] else "", k[0], k[1]),
    ):
        dates = group_dates[gkey]
        metrics = _compute_metrics(group_acc[gkey])
        by_app = {
            app: _compute_metrics(group_app_acc[gkey][app])
            for app in sorted(group_app_acc[gkey])
        }
        groups.append({
            "engine_build_hash": gkey[0],
            "model_manifest_hash": gkey[1],
            "date_min": min(dates) if dates else None,
            "date_max": max(dates) if dates else None,
            **metrics,
            "by_app_prior": by_app,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "since_date": since_date,
        "until_date": until_date,
        "date_min": min(all_dates) if all_dates else None,
        "date_max": max(all_dates) if all_dates else None,
        "total_rows": len(filtered),
        "skipped_lines": skipped_lines,
        "overall": _compute_metrics(overall_acc),
        "groups": groups,
        "friction": friction_summary,
    }


def _fmt_rate_ci(rate: Optional[float], ci: Optional[Mapping[str, float]]) -> str:
    if rate is None:
        return "N/A"
    if ci is None:
        return f"{rate * 100:.2f}%"
    return f"{rate * 100:.2f}% [{ci['low'] * 100:.2f}%, {ci['high'] * 100:.2f}%]"


def _fmt_opt_rate(rate: Optional[float]) -> str:
    return "N/A" if rate is None else f"{rate * 100:.2f}%"


def _fmt_opt_ea(ea: Optional[float]) -> str:
    return "N/A" if ea is None else f"{ea:.2f}"


def render_usage_markdown(summary: Mapping[str, Any]) -> str:
    """Render a concise Markdown usage report section suitable for CLI and Milestone reports."""
    lines: List[str] = ["## Real Usage Report (`usage_daily.jsonl`)", ""]

    date_min = summary.get("date_min")
    date_max = summary.get("date_max")
    window = f"{date_min} .. {date_max}" if date_min and date_max else "no data"
    skipped = int(summary.get("skipped_lines", 0))
    meta = f"- Dates: `{window}` | Merged rows: `{summary.get('total_rows', 0)}`"
    if skipped:
        meta += f" | Skipped malformed lines: `{skipped}`"
    lines.append(meta)
    lines.append(
        "- Trend reference only: cross-version comparisons may reflect content distribution drift."
    )

    groups: Sequence[Mapping[str, Any]] = summary.get("groups") or []
    if not groups:
        lines.extend(["", "_No daily usage records in the selected window._"])
    else:
        lines.extend([
            "",
            "| Engine | Model | Dates | Commits | Chars | Non-Top-1 (95% CI) | Post-Commit Edit (95% CI) | Paged | Real EA/100c~ | Flips | Forgets |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for g in groups:
            g_dates = f"{g.get('date_min') or '?'}..{g.get('date_max') or '?'}"
            lines.append(
                f"| `{g['engine_build_hash']}` | `{g['model_manifest_hash']}` | `{g_dates}` | "
                f"{g['commits']} | {g['committed_chars']} | "
                f"{_fmt_rate_ci(g['non_top1_rate'], g['non_top1_ci95'])} | "
                f"{_fmt_rate_ci(g['post_commit_edit_rate'], g['post_commit_edit_ci95'])} | "
                f"{_fmt_opt_rate(g['paged_rate'])} | "
                f"{_fmt_opt_ea(g['real_ea_per_100c_approx'])} | "
                f"{g['page_flips']} | {g['forgets']} |"
            )

        app_rows: List[str] = []
        for g in groups:
            for app, m in (g.get("by_app_prior") or {}).items():
                app_rows.append(
                    f"| `{g['engine_build_hash']}` / `{g['model_manifest_hash']}` | `{app}` | "
                    f"{m['commits']} | {_fmt_opt_rate(m['non_top1_rate'])} | "
                    f"{_fmt_opt_rate(m['post_commit_edit_rate'])} | "
                    f"{_fmt_opt_ea(m['real_ea_per_100c_approx'])} |"
                )
        if app_rows:
            lines.extend([
                "",
                "### By `app_prior`",
                "",
                "| Version | `app_prior` | Commits | Non-Top-1 | Post-Commit Edit | Real EA/100c~ |",
                "|---|---|---:|---:|---:|---:|",
                *app_rows,
            ])

    friction = summary.get("friction")
    if isinstance(friction, Mapping) and friction.get("exists"):
        f_min = friction.get("date_min") or "?"
        f_max = friction.get("date_max") or "?"
        lines.extend([
            "",
            "### Friction Log Summary (counts only, no text)",
            "",
            f"- Events: `{friction.get('total_events', 0)}` | Dates: `{f_min} .. {f_max}` | Skipped lines: `{friction.get('skipped_lines', 0)}`",
        ])
        counts = friction.get("counts_by_type") or {}
        if counts:
            lines.extend([
                "",
                "| Event Type | Count |",
                "|---|---:|",
            ])
            for ev_type, count in sorted(counts.items()):
                lines.append(f"| `{ev_type}` | {count} |")

    return "\n".join(lines) + "\n"
