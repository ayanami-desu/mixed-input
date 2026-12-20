"""Markdown scorecard and machine-readable JSON payload builders."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .compare import render_comparison_markdown
from .gates import _streaming_latency_ms
from .models import (
    LANGUAGE_SLICE_ORDER,
    GateResult,
    StaticSystemMetrics,
    contains_ascii_letter,
    esc_md,
    pct_str,
    pct_val,
)


def _fmt_kspc(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        return f"{float(val):.3f}"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_opt_rate_pct(val: Any, decimals: int = 1) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        return f"{float(val) * 100.0:.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_opt_float(val: Any, decimals: int = 3) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"


def _render_language_slice_table(
    by_language: Optional[Dict[str, Any]],
    heading: str,
) -> List[str]:
    if not isinstance(by_language, dict) or not by_language:
        return []
    if not any(
        isinstance(by_language.get(lang), dict) and int((by_language.get(lang) or {}).get("total", 0)) > 0
        for lang in LANGUAGE_SLICE_ORDER
    ):
        return []
    lines: List[str] = [
        heading,
        "",
        "| Language Slice | N | Top-1 | CI-Top1 | Top-5 | CER | KSPC | FirstPage@7 | Mean Extra Actions | CN-Hijack FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lang in LANGUAGE_SLICE_ORDER:
        sl = by_language.get(lang) if isinstance(by_language.get(lang), dict) else {}
        n = int(sl.get("total", 0))
        if n <= 0:
            lines.append(f"| `{lang}` | 0 | - | - | - | - | - | - | - | - |")
            continue
        t1 = int(sl.get("top1", 0))
        ci1 = int(sl.get("case_insensitive_top1", t1))
        t5 = int(sl.get("top5", 0))
        cer_s = _fmt_opt_rate_pct(sl.get("cer"), decimals=2)
        kspc_s = _fmt_kspc(sl.get("kspc"))
        fp7_s = _fmt_opt_rate_pct(sl.get("first_page_success_rate"), decimals=1)
        mea_s = _fmt_opt_float(sl.get("mean_extra_actions"), decimals=3)
        cn_tot = int(sl.get("cn_target_total", 0))
        cn_fp = int(sl.get("cn_hijack_fp", 0))
        fpr_s = pct_str(cn_fp, cn_tot) if cn_tot > 0 else "-"
        lines.append(
            f"| `{lang}` | {n:,} | {pct_str(t1, n)} | {pct_str(ci1, n)} | {pct_str(t5, n)} "
            f"| {cer_s} | {kspc_s} | {fp7_s} | {mea_s} | {fpr_s} |"
        )
    lines.append("")
    return lines


def _render_paragraph_language_slice_table(
    by_language: Optional[Dict[str, Any]],
    heading: str,
) -> List[str]:
    if not isinstance(by_language, dict) or not by_language:
        return []
    if not any(
        isinstance(by_language.get(lang), dict) and int((by_language.get(lang) or {}).get("sentences", 0)) > 0
        for lang in LANGUAGE_SLICE_ORDER
    ):
        return []
    lines: List[str] = [
        heading,
        "",
        "| Language Slice | Sentences | Real Top-1 | Real CI-Top1 | Real CER | Real KSPC | Oracle Top-1 | Oracle CER | Oracle KSPC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lang in LANGUAGE_SLICE_ORDER:
        sl = by_language.get(lang) if isinstance(by_language.get(lang), dict) else {}
        n = int(sl.get("sentences", 0))
        if n <= 0:
            lines.append(f"| `{lang}` | 0 | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| `{lang}` | {n:,} "
            f"| {pct_str(int(sl.get('real_top1', 0)), n)} "
            f"| {pct_str(int(sl.get('real_ci_top1', 0)), n)} "
            f"| {_fmt_opt_rate_pct(sl.get('real_cer'), decimals=2)} "
            f"| {_fmt_kspc(sl.get('real_kspc'))} "
            f"| {pct_str(int(sl.get('oracle_top1', 0)), n)} "
            f"| {_fmt_opt_rate_pct(sl.get('oracle_cer'), decimals=2)} "
            f"| {_fmt_kspc(sl.get('oracle_kspc'))} |"
        )
    lines.append("")
    return lines


def _build_static_category_breakdown_lines(
    ds_name: str,
    ds_results: Dict[str, StaticSystemMetrics],
) -> List[str]:
    bench_full = ds_results.get("MixedInput (Full)")
    bench_nf = ds_results.get("MixedInput (No-Fuzzy)")
    if not bench_full or bench_full.skipped_reason or not bench_full.by_category:
        return []

    has_nf = bench_nf is not None and not bench_nf.skipped_reason
    rime_single = ds_results.get("Rime Single-Shot")
    if rime_single and rime_single.skipped_reason:
        rime_single = None
    rime_oracle = ds_results.get("Rime Oracle-Seg")
    if rime_oracle and rime_oracle.skipped_reason:
        rime_oracle = None
    has_rime = (rime_single is not None) or (rime_oracle is not None)

    lines: List[str] = [f"#### Per-Category Accuracy Breakdown (`{ds_name}`)", ""]
    headers = ["Category", "N"]
    aligns = ["---", "---:"]
    if has_rime:
        headers.extend(["Rime Single Top-1", "Rime Oracle Top-1"])
        aligns.extend(["---:", "---:"])
    if has_nf:
        headers.append("No-Fuzzy Top-1")
        aligns.append("---:")
    headers.extend(["Full Top-1", "Full Top-5", "KSPC", "PrefixReach@7", "CN-FP"])
    aligns.extend(["---:", "---:", "---:", "---:", "---:"])
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(aligns) + "|")

    for cat in sorted(bench_full.by_category.keys()):
        c_full = bench_full.by_category[cat]
        n = int(c_full.get("total", 0))
        row_cells = [f"`{cat}`", str(n)]
        if has_rime:
            rs_cat = rime_single.by_category.get(cat, {}) if rime_single else {}
            ro_cat = rime_oracle.by_category.get(cat, {}) if rime_oracle else {}
            row_cells.append(pct_str(int(rs_cat.get("top1", 0)), int(rs_cat.get("total", 0))) if rs_cat else "N/A")
            row_cells.append(pct_str(int(ro_cat.get("top1", 0)), int(ro_cat.get("total", 0))) if ro_cat else "N/A")
        if has_nf:
            c_nf = bench_nf.by_category.get(cat, {}) if bench_nf else {}
            row_cells.append(pct_str(int(c_nf.get("top1", 0)), int(c_nf.get("total", 0))) if c_nf else "N/A")
        kspc_val = c_full.get("kspc")
        kspc_str = f"{float(kspc_val):.3f}" if kspc_val is not None else "N/A"
        pr_hits = c_full.get("prefix_reach_hits")
        pr_tot = c_full.get("prefix_reach_total")
        pr_str = pct_str(int(pr_hits), int(pr_tot)) if pr_hits is not None and pr_tot else "N/A"
        cn_tot = int(c_full.get("cn_total", 0))
        cn_fp = int(c_full.get("cn_fp", 0))
        fp_str = pct_str(cn_fp, cn_tot) if cn_tot else "-"
        row_cells.extend([
            pct_str(int(c_full.get("top1", 0)), n),
            pct_str(int(c_full.get("top5", 0)), n),
            kspc_str,
            pr_str,
            fp_str,
        ])
        lines.append("| " + " | ".join(row_cells) + " |")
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


def _build_external_cs_lines(external_cs_summary: Dict[str, Any]) -> List[str]:
    lines: List[str] = [
        "",
        "## Dimension 9 — External Code-Switching Lockbox (`ChiEngMixBench` + `lfang1`, aggregate-only)",
        "",
    ]
    if external_cs_summary.get("skipped_reason"):
        lines.append(f"*(skipped — {external_cs_summary['skipped_reason']})*")
        return lines

    for warn in external_cs_summary.get("warnings") or []:
        lines.append(f"> Warning: {warn}")
    if external_cs_summary.get("warnings"):
        lines.append("")

    conv_stats = external_cs_summary.get("conversion_stats") or []
    results_by_ds = external_cs_summary.get("results") or {}
    variants = external_cs_summary.get("variants") or ["MixedInput (Full)"]

    if conv_stats:
        lines.extend([
            "### Conversion Yield Summary",
            "",
            "| Benchmark Slice | Source Rows | Converted Clauses | Contains OOV EN | Skipped Adj-EN | Skipped Other/Dup |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for st in conv_stats:
            other_skip = (
                int(st.get("skipped_no_valid_clause", 0))
                + int(st.get("skipped_encode_fail", 0))
                + int(st.get("skipped_duplicate", 0))
            )
            lines.append(
                f"| `{st['name']}` | {int(st.get('source_rows', 0)):,} | {int(st.get('converted', 0)):,} "
                f"| {int(st.get('oov_en_cases', 0)):,} | {int(st.get('skipped_adjacent_en', 0)):,} | {other_skip:,} |"
            )
        lines.append("")

    lines.extend([
        "### Aggregate Accuracy & Latency",
        "",
        "| Benchmark Slice | System | N | Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-Hijack FPR | P50 / P95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for st in conv_stats:
        ds_name = str(st["name"])
        ds_res = results_by_ds.get(ds_name, {})
        for label in variants:
            s = ds_res.get(label)
            if not s:
                continue
            total = int(s.get("total", 0))
            t1 = int(s.get("top1", 0))
            ci1 = int(s.get("case_insensitive_top1", t1))
            t5 = int(s.get("top5", 0))
            cer = float(s.get("cer", 0.0)) * 100.0
            kspc_s = _fmt_kspc(s.get("kspc"))
            cn_tot = int(s.get("cn_target_total", 0))
            cn_fp = int(s.get("cn_hijack_fp", 0))
            cn_str = pct_str(cn_fp, cn_tot) if cn_tot > 0 else "-"
            p50 = float(s.get("p50_ms", 0.0))
            p95 = float(s.get("p95_ms", 0.0))
            lines.append(
                f"| `{ds_name}` | `{label}` | {total:,} | {pct_str(t1, total)} | {pct_str(ci1, total)} "
                f"| {pct_str(t5, total)} | {cer:.2f}% | {kspc_s} | {cn_str} | {p50:.3f} / {p95:.3f} ms |"
            )
    lines.append("")

    primary_label = variants[-1] if variants else "MixedInput (Full)"
    for st in conv_stats:
        ds_name = str(st["name"])
        s = (results_by_ds.get(ds_name) or {}).get(primary_label)
        if not s:
            continue
        lines.extend(
            _render_language_slice_table(
                s.get("by_language"),
                f"### Language-Slice Breakdown — `{ds_name}` (`{primary_label}`)",
            )
        )
        by_cat = s.get("categories") or s.get("by_category") or {}
        if len(by_cat) <= 1:
            continue
        lines.extend([
            f"### Per-Category Breakdown — `{ds_name}` (`{primary_label}`)",
            "",
            "| Category | N | Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-FP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cat_name in sorted(by_cat.keys()):
            c = by_cat[cat_name]
            ct = int(c.get("total", 0))
            c1 = int(c.get("top1", 0))
            cci = int(c.get("case_insensitive_top1", c1))
            c5 = int(c.get("top5", 0))
            ccer = float(c.get("cer", 0.0)) * 100.0
            ckspc = _fmt_kspc(c.get("kspc"))
            ccn_t = int(c.get("cn_target_total", 0))
            ccn_fp = int(c.get("cn_hijack_fp", 0))
            ccn_str = pct_str(ccn_fp, ccn_t) if ccn_t > 0 else "-"
            lines.append(
                f"| `{cat_name}` | {ct:,} | {pct_str(c1, ct)} | {pct_str(cci, ct)} "
                f"| {pct_str(c5, ct)} | {ccer:.2f}% | {ckspc} | {ccn_str} |"
            )
        lines.append("")
    return lines


def _render_trace_dropoff_lines(ds_name: str, trace: Dict[str, Any]) -> List[str]:
    total = int(trace.get("total_cases", 0))
    if total <= 0:
        return []
    outcomes = trace.get("outcome_counts") or {}
    rec_ex = trace.get("stage_recall_exact") or {}
    rec_ci = trace.get("stage_recall_ci") or {}
    in_b_ex = int(trace.get("in_rescorer_budget_exact", 0))
    in_b_ci = int(trace.get("in_rescorer_budget_ci", 0))

    lines: List[str] = [
        f"#### Candidate Lifecycle & Stage Drop-Off Attribution (`{ds_name}`)",
        "",
        "| Stage | Exact Recall | CI Recall | Notes |",
        "|---|---:|---:|---|",
    ]
    stage_meta = [
        ("rawBeam", "Stage-1 neural decoder beam"),
        ("fallback", "Lexicon fallback full-span"),
        ("sanitized", "After casing/hygiene sanitization"),
        ("mergedPool", "Merged Stage-1 + fallback pool"),
        ("__budget__", "Within Stage-2 rescorer batch budget"),
        ("rescored", "Scored by Stage-2 Rescorer ANE"),
        ("postRanked", "After calibrated ranking & safety guards"),
        ("casingResolved", "After canonical casing resolution"),
        ("final", "Final top candidates"),
    ]
    for st_key, note in stage_meta:
        if st_key == "__budget__":
            lines.append(f"| `rescorerBudget` | {pct_str(in_b_ex, total)} | {pct_str(in_b_ci, total)} | {note} |")
            continue
        if st_key in rec_ex or st_key in rec_ci:
            ex_v = int(rec_ex.get(st_key, 0))
            ci_v = int(rec_ci.get(st_key, 0))
            lines.append(f"| `{st_key}` | {pct_str(ex_v, total)} | {pct_str(ci_v, total)} | {note} |")
    lines.append("")

    outcome_meta = [
        ("top1_exact", "Exact match at Top-1"),
        ("casing_only_at_top1", "Canonical casing resolver"),
        ("ranked_2_to_5", "Rescorer / calibration / language prior"),
        ("dropped_at_merge_budget", "CandidateMerger budget & short-code protection"),
        ("demoted_after_rescorer", "SafetyPolicy / CN-hijack / tier arbitration"),
        ("dropped_at_sanitize", "Sanitization filter review"),
        ("dropped_at_prefix_interleave", "Prefix interleaving / presentation"),
        ("ranked_beyond_5", "Ranking / rescorer calibration"),
        ("never_recalled", "Stage-1 decoder / Beam / Lexicon coverage"),
        ("lost_in_pipeline", "Pipeline attribution audit"),
    ]
    lines.extend([
        "| Drop-Off / Outcome | Count | Share | Primary Optimization Lever |",
        "|---|---:|---:|---|",
    ])
    for key, lever in outcome_meta:
        cnt = int(outcomes.get(key, 0))
        if cnt > 0:
            lines.append(f"| `{key}` | {cnt} | {cnt * 100.0 / total:.1f}% | {lever} |")
    lines.append("")
    return lines


def _render_interaction_lines(inter: Dict[str, Any]) -> List[str]:
    total_cases = int(inter.get("total_cases", 0))
    total_ks = int(inter.get("total_keystrokes", 0))
    gap_ms = int(inter.get("gap_ms", 0))
    limit = int(inter.get("candidate_limit", 210))
    lines: List[str] = [
        f"### Real Mach XPC Interaction Benchmark (`limit={limit}`, `gap_ms={gap_ms}`, {total_cases} cases / {total_ks} keystrokes)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Cold Handshake / First Keystroke | {float(inter.get('cold_handshake_ms', 0.0)):.2f} ms / {float(inter.get('first_keystroke_ms', 0.0)):.2f} ms |",
        f"| Echo-First Latency (P50 / P95 / Max) | {float(inter.get('echo_p50_ms', 0.0)):.3f} / {float(inter.get('echo_p95_ms', 0.0)):.3f} / {float(inter.get('echo_max_ms', 0.0)):.3f} ms |",
        f"| Candidate Paint Latency (P50 / P95 / Max) | {float(inter.get('candidate_paint_p50_ms', 0.0)):.3f} / {float(inter.get('candidate_paint_p95_ms', 0.0)):.3f} / {float(inter.get('candidate_paint_max_ms', 0.0)):.3f} ms |",
        f"| Frame Budget Violations (>16.7ms / >33.3ms) | {int(inter.get('over_1_frame_count', 0))} ({float(inter.get('over_1_frame_pct', 0.0)):.2f}%) / {int(inter.get('over_2_frames_count', 0))} ({float(inter.get('over_2_frames_pct', 0.0)):.2f}%) |",
        f"| Async Pending Rate / Rollover Barrier Wait P95 | {float(inter.get('candidates_pending_pct', 0.0)):.1f}% / {float(inter.get('barrier_wait_p95_ms', 0.0)):.3f} ms (n={int(inter.get('barrier_wait_count', 0))}) |",
        f"| XPC + JSON IPC Overhead (P50 / P95 / Max) | {float(inter.get('xpc_ipc_codec_p50_us', 0.0)):.1f} / {float(inter.get('xpc_ipc_codec_p95_us', 0.0)):.1f} / {float(inter.get('xpc_ipc_codec_max_us', 0.0)):.1f} us |",
        f"| Engine Decode (P50 / P95 / P99) | {float(inter.get('engine_decode_p50_ms', 0.0)):.3f} / {float(inter.get('engine_decode_p95_ms', 0.0)):.3f} / {float(inter.get('engine_decode_p99_ms', 0.0)):.3f} ms |",
        f"| Stage-1 ANE Active (P50 / P95) | {float(inter.get('active_stage1_ane_p50_us', 0.0)) / 1000.0:.3f} / {float(inter.get('active_stage1_ane_p95_us', 0.0)) / 1000.0:.3f} ms |",
        f"| Stage-2 Rescorer Active (P50 / P95) / Skipped | {float(inter.get('active_rescorer_p50_us', 0.0)) / 1000.0:.3f} / {float(inter.get('active_rescorer_p95_us', 0.0)) / 1000.0:.3f} ms / {float(inter.get('rescorer_skipped_pct', 0.0)):.1f}% |",
        f"| Wire Payload (avg / max) | {float(inter.get('avg_response_json_bytes', 0.0)):.0f} B / {int(inter.get('max_response_json_bytes', 0))} B (avg {float(inter.get('avg_response_candidates', 0.0)):.1f} cands) |",
        f"| Backspace Prefix-Cache Probe (E2E P50 / P95 / Hit%) | {float(inter.get('backspace_e2e_p50_ms', 0.0)):.3f} / {float(inter.get('backspace_e2e_p95_ms', 0.0)):.3f} ms / {float(inter.get('backspace_cache_hit_pct', 0.0)):.1f}% (n={int(inter.get('backspace_keystrokes', 0))}) |",
        f"| Burst 2x8 Contention (P50 / P95 / LockWait P95) | {float(inter.get('burst_p50_ms', 0.0)):.3f} / {float(inter.get('burst_p95_ms', 0.0)):.3f} ms / {float(inter.get('burst_lock_wait_p95_us', 0.0)):.1f} us |",
    ]
    rss_raw = inter.get("engine_rss_mb")
    if rss_raw is not None and not isinstance(rss_raw, bool):
        try:
            rss_mb = float(rss_raw)
        except (TypeError, ValueError):
            rss_mb = 0.0
        if rss_mb > 0.0:
            lines.append(f"| Engine RSS (MB) | {rss_mb:.2f} MB |")
    lines.append("")
    bucket_hits = inter.get("rescorer_bucket_hits") or {}
    if bucket_hits:
        hit_str = ", ".join(f"`{k}`={v}" for k, v in sorted(bucket_hits.items()))
        lines.append(f"- Stage-2 Bucket Hits: {hit_str}")
        lines.append("")
    len_buckets = inter.get("length_buckets") or []
    if len_buckets:
        lines.extend([
            "| Keystroke Length Bucket | N | Echo P50 (ms) | Echo P95 (ms) | Max (ms) | >16.7ms |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for b in len_buckets:
            lines.append(
                f"| `{b.get('bucket', '')}` | {int(b.get('count', 0))} "
                f"| {float(b.get('p50_ms', 0.0)):.3f} | {float(b.get('p95_ms', 0.0)):.3f} "
                f"| {float(b.get('max_ms', 0.0)):.3f} | {int(b.get('over_1_frame', 0))} |"
            )
        lines.append("")
    return lines


def _render_fingerprint_lines(fingerprint: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(fingerprint, dict):
        return []
    lines: List[str] = ["## Reproducibility & Environment Fingerprint", ""]
    git_commit = fingerprint.get("git_commit") or "N/A"
    dirty_str = " (dirty)" if fingerprint.get("git_dirty") else ""
    env = fingerprint.get("environment") or {}
    cfg = fingerprint.get("config") or {}
    diag = fingerprint.get("engine_diagnostics") or {}

    lines.append(f"- Git commit: `{git_commit[:12]}{dirty_str}`")
    lines.append(
        f"- Host: `{env.get('hardware_model', 'N/A')}` / `{env.get('cpu_brand', 'N/A')}` | "
        f"macOS `{env.get('macos_version', 'N/A')}` | `{env.get('swift_version', 'N/A')}`"
    )
    lines.append(
        f"- Runtime config: `stream_limit={cfg.get('stream_limit', 'N/A')}`, "
        f"`strict_assets={cfg.get('strict_assets', False)}`, "
        f"`per_case_hotwords_applied={cfg.get('per_case_hotwords_applied', False)}`, "
        f"`sealed_clean_env={cfg.get('sealed_clean_env', True)}`"
    )
    hw_audit = fingerprint.get("hotwords_audit")
    if isinstance(hw_audit, dict):
        by_ds = hw_audit.get("per_case_hotwords_by_dataset") or {}
        ds_note = ", ".join(f"{k}={v}" for k, v in sorted(by_ds.items()) if v) or "none"
        lines.append(
            f"- Hotwords audit (metadata vs runtime): `global_hotwords_enabled={hw_audit.get('global_hotwords_enabled', False)}` "
            f"| `per_case_hotwords_applied={hw_audit.get('per_case_hotwords_applied', False)}` "
            f"| per-case `hotwords` metadata present in **{int(hw_audit.get('per_case_hotwords_cases_total', 0))}** cases ({ds_note}; metadata only, NOT injected at runtime)"
        )
    if diag:
        buckets = ", ".join(diag.get("rescorer_buckets") or []) or "none"
        lines.append(
            f"- Engine diagnostics: `kind={diag.get('engine_kind', 'N/A')}`, "
            f"`lexicon_binary_loaded={diag.get('lexicon_binary_loaded')}`, "
            f"`rescorer_loaded={diag.get('rescorer_loaded')}`, "
            f"`buckets=[{buckets}]`, "
            f"`lex_fuzzy={diag.get('enable_lexicon_fuzzy')}`, "
            f"`neural_fuzzy={diag.get('enable_neural_fuzzy')}`"
        )
    assets = fingerprint.get("assets") or {}
    if assets:
        lines.extend([
            "",
            "| Asset | Size | SHA-256 (prefix) |",
            "|---|---:|---|",
        ])
        for name, meta in sorted(assets.items()):
            size_mb = float(meta.get("size_bytes", 0)) / (1024.0 * 1024.0)
            size_str = f"{size_mb:.2f} MB" if size_mb >= 0.1 else f"{int(meta.get('size_bytes', 0)):,} B"
            sha = str(meta.get("sha256") or "N/A")[:16]
            lines.append(f"| `{name}` | {size_str} | `{sha}` |")
    lines.append("")
    return lines


def _render_4class_stability_lines(
    streaming_results: Dict[str, Dict[str, Any]],
    system_order: Sequence[str],
    heading: str,
) -> List[str]:
    rows: List[str] = []
    for sys_name in system_order:
        s = streaming_results.get(sys_name)
        if not s or s.get("harmful_flicker_rate") is None:
            continue
        trans = int(s.get("stability_total", 0))
        c2c = int(s.get("correct_to_correct", 0))
        e2c = int(s.get("error_to_correct", 0))
        c2e = int(s.get("correct_to_error", 0))
        e2oe = int(s.get("error_to_other_error", 0))
        e2se = int(s.get("error_to_same_error", 0))
        hfr = float(s.get("harmful_flicker_rate", 0.0)) * 100.0
        dwf = float(s.get("distance_weighted_flicker", 0.0))
        rows.append(
            f"| `{sys_name}` | {trans:,} | {c2c:,} | {e2c:,} | {c2e:,} | {e2oe:,} | {e2se:,} | {hfr:.2f}% | {dwf:.4f} |"
        )
    if not rows:
        return []
    return [
        "",
        f"#### {heading}",
        "",
        "| System | Transitions | C→C | E→C (Beneficial) | C→E (Regress) | E→OtherE (Churn) | E→SameE | Harmful Flicker | Dist-Weighted Flicker |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
    ]


def _render_neural_stage_timings_lines(stream_summary: Optional[Dict[str, Any]], heading: str) -> List[str]:
    if not isinstance(stream_summary, dict):
        return []
    ns = stream_summary.get("neural_stage_timings")
    if not isinstance(ns, dict):
        return []
    limit = stream_summary.get("candidate_limit")
    limit_note = f", limit={limit}" if limit is not None else ""
    return [
        "",
        f"#### {heading} (`MixedInput (Full)`{limit_note})",
        "",
        "| Stage | P50 (ms) | P95 (ms) |",
        "|---|---:|---:|",
        f"| Stage-1 Decoder ANE | {float(ns.get('stage1_ane_p50_us', 0.0)) / 1000.0:.3f} | {float(ns.get('stage1_ane_p95_us', 0.0)) / 1000.0:.3f} |",
        f"| Stage-1 FSA Beam | {float(ns.get('stage1_beam_p50_us', 0.0)) / 1000.0:.3f} | {float(ns.get('stage1_beam_p95_us', 0.0)) / 1000.0:.3f} |",
        f"| Fallback Wait (residual) | {float(ns.get('fallback_wait_p50_us', 0.0)) / 1000.0:.3f} | - |",
        f"| Sanitize & Merge | {float(ns.get('sanitize_merge_p50_us', 0.0)) / 1000.0:.3f} | - |",
        f"| Stage-2 Rescorer ANE | {float(ns.get('rescorer_p50_us', 0.0)) / 1000.0:.3f} | {float(ns.get('rescorer_p95_us', 0.0)) / 1000.0:.3f} |",
        f"| Post-Rank & Sort | {float(ns.get('post_rank_p50_us', 0.0)) / 1000.0:.3f} | {float(ns.get('post_rank_p95_us', 0.0)) / 1000.0:.3f} |",
        f"| Prefix Interleaving | {float(ns.get('prefix_p50_us', 0.0)) / 1000.0:.3f} | {float(ns.get('prefix_p95_us', 0.0)) / 1000.0:.3f} |",
    ]


def build_scorecard_markdown(
    hard_gates: Sequence[GateResult],
    tracked_targets: Sequence[GateResult],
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
    profile: str = "dev",
    lexicon_source: str = "lexicon.bin",
    neural_enabled: bool = False,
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
    external_cs_summary: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
    fingerprint: Optional[Dict[str, Any]] = None,
    fluency_4way: Optional[Dict[str, StaticSystemMetrics]] = None,
    trace_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
    interaction_summary: Optional[Dict[str, Any]] = None,
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    passed_hard = sum(1 for g in hard_gates if g.passed)
    if hard_gates:
        gate_summary = f"**{'PASS' if passed_hard == len(hard_gates) else 'FAIL'}** (`{passed_hard}/{len(hard_gates)}` hard red-line gates passed)"
    else:
        gate_summary = "`N/A` (external-only profile)"

    lines: List[str] = [
        f"# MixedInput — Unified Evaluation Scorecard (`profile: {profile}`)",
        "",
        f"- Generated: `{now_str}`",
        f"- Profile: `{profile}`",
        f"- Lexicon mode: `{lexicon_source}`",
        f"- Neural Engine: `{'enabled' if neural_enabled else 'disabled'}`",
        f"- Noise mode: `{noise_mode}`",
        f"- Hard Red-Line Gate Status: {gate_summary}",
        "",
    ]

    if comparison:
        lines.extend(render_comparison_markdown(comparison))

    if fingerprint:
        lines.extend(_render_fingerprint_lines(fingerprint))

    if skipped_baselines:
        lines.append("### Optional Baselines Status")
        lines.append("")
        for sys_name, reason in skipped_baselines.items():
            lines.append(f"- `{sys_name}`: *(skipped — {reason})*")
        lines.append("")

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

    if hard_gates:
        lines.extend([
            "## Hard Red-Line Gates (Tier-1, `--strict` blocking, `MixedInput (Full)`)",
            "",
            "| Gate | Threshold | Actual | Status |",
            "|---|---|---|---|",
        ])
        for g in hard_gates:
            badge = "**PASS**" if g.passed else "**FAIL**"
            lines.append(f"| {g.name} | `{g.rule}` | {g.actual} | {badge} |")
        lines.append("")

    if tracked_targets:
        lines.extend([
            "## Tracked Health Targets (Tier-2 Quality & Tier-3 Perf, non-blocking)",
            "",
            "| Indicator | Target | Actual | Status |",
            "|---|---|---|---|",
        ])
        for g in tracked_targets:
            badge = "ON TARGET" if g.passed else "BELOW TARGET"
            lines.append(f"| {g.name} | `{g.rule}` | {g.actual} | {badge} |")
        lines.append("")

    # Dimension 1
    if static_results:
        lines.extend(["## Dimension 1 — Static Decoding Scorecard", ""])
        for ds_name, ds_results in static_results.items():
            lines.extend([
                f"### Dataset: `{ds_name}`",
                "",
                "| System | Top-1 | CI-Top1 | Top-5 | CER | KSPC | PrefixReach@7 | CN-Hijack FPR (95% UCB) | P50 / P95 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            action_rows: List[str] = []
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
                if m.cn_target_total:
                    ucb_s = f", UCB95 {m.cn_hijack_ucb95_pct:.2f}%" if m.cn_hijack_ucb95_pct is not None else ""
                    fpr_s = f"{m.cn_hijack_fp}/{m.cn_target_total} ({m.fpr_pct:.2f}%{ucb_s})"
                else:
                    fpr_s = "N/A"
                lines.append(
                    f"| `{sys_name}` | {pct_str(m.top1, m.total)} | {ci_s} | {pct_str(m.top5, m.total)} "
                    f"| {cer_s} | {kspc_s} | {pr_s} | {fpr_s} | {m.p50_ms:.3f} / {m.p95_ms:.3f} ms |"
                )
                if m.first_page_success_rate is not None or m.mean_extra_actions is not None:
                    fp7_s = f"{m.first_page_success_rate * 100.0:.1f}%" if m.first_page_success_rate is not None else "N/A"
                    r1_s = f"{m.reachable_at_1 * 100.0:.1f}%" if m.reachable_at_1 is not None else "N/A"
                    r2_s = f"{m.reachable_at_2 * 100.0:.1f}%" if m.reachable_at_2 is not None else "N/A"
                    r3_s = f"{m.reachable_at_3 * 100.0:.1f}%" if m.reachable_at_3 is not None else "N/A"
                    mea_s = f"{m.mean_extra_actions:.3f}" if m.mean_extra_actions is not None else "N/A"
                    cat_s = f"{m.catastrophic_error_rate * 100.0:.2f}%" if m.catastrophic_error_rate is not None else "N/A"
                    action_rows.append(
                        f"| `{sys_name}` | {fp7_s} | {r1_s} | {r2_s} | {r3_s} | {mea_s} | {cat_s} |"
                    )
            lines.append("")
            if action_rows:
                lines.extend([
                    f"#### Real User Action-Cost Metrics (`{ds_name}`)",
                    "",
                    "| System | FirstPage@7 | Reachable@1 | Reachable@2 | Reachable@3 | Mean Extra Actions | Catastrophic Err |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    *action_rows,
                    "",
                ])
            full_ds_metric = ds_results.get("MixedInput (Full)")
            if full_ds_metric and not full_ds_metric.skipped_reason:
                lines.extend(
                    _render_language_slice_table(
                        full_ds_metric.by_language,
                        f"#### Language-Slice Breakdown (`{ds_name}`, `MixedInput (Full)`)",
                    )
                )
            if ds_name in {wild_dataset_name, multisource_dataset_name, "benchmark_wild_blind", "benchmark_cn_hijack_guard"}:
                lines.extend(_build_static_category_breakdown_lines(ds_name, ds_results))
            if trace_summaries and ds_name in trace_summaries:
                lines.extend(_render_trace_dropoff_lines(ds_name, trace_summaries[ds_name]))

    # Dimension 2
    if streaming_results or wild_streaming_results or interaction_summary:
        lines.extend(["## Dimension 2 — Streaming Keystroke Replay", ""])
    if streaming_results:
        lines.extend(_render_streaming_block(
            f"### Heldout Streaming (`{streaming_dataset_name}`)",
            streaming_results,
            system_order,
            include_kspc=False,
            stability_title="4-Class Prefix Stability (Heldout Streaming)",
            stage_title="Neural Stage Latency Breakdown",
            flicker_heading="### Worst Streaming Flickers (`MixedInput (Full)`)",
        ))

    if wild_streaming_results and wild_dataset_name:
        limit_note = f", limit {wild_streaming_limit} stratified/longest clauses" if wild_streaming_limit else ""
        lines.extend(_render_streaming_block(
            f"### Large-Scale Wild Streaming (`{wild_dataset_name}`{limit_note})",
            wild_streaming_results,
            system_order,
            include_kspc=True,
            stability_title="4-Class Prefix Stability (Wild Streaming)",
            stage_title="Wild Streaming Neural Stage Breakdown",
            flicker_heading="#### Worst Wild Streaming Flickers (`MixedInput (Full)`)",
        ))

    if interaction_summary:
        lines.extend(_render_interaction_lines(interaction_summary))

    # Dimension 3
    if fluency_full is not None:
        if fluency_no_fuzzy is not None:
            lines.extend(["## Dimension 3 — Error Tolerance vs False Correction (`No-Fuzzy` vs `Full`)", ""])
            lines.extend([
                "| Dataset | MixedInput (No-Fuzzy) Top-1 | MixedInput (Full) Top-1 | Δ Top-1 | No-Fuzzy CN-FPR | Full CN-FPR | No-Fuzzy KSPC | Full KSPC |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            delta_fl = fluency_full.top1_pct - fluency_no_fuzzy.top1_pct
            lines.append(
                f"| `benchmark_fluency_v2` | {pct_str(fluency_no_fuzzy.top1, fluency_no_fuzzy.total)} "
                f"| {pct_str(fluency_full.top1, fluency_full.total)} | {delta_fl:+.1f} pp "
                f"| {pct_str(fluency_no_fuzzy.cn_hijack_fp, fluency_no_fuzzy.cn_target_total)} "
                f"| {pct_str(fluency_full.cn_hijack_fp, fluency_full.cn_target_total)} "
                f"| {_fmt_kspc(fluency_no_fuzzy.kspc)} | {_fmt_kspc(fluency_full.kspc)} |"
            )
            if all_no_fuzzy and all_full:
                delta_all = all_full.top1_pct - all_no_fuzzy.top1_pct
                lines.append(
                    f"| `benchmark_all` (exact regression check) | {pct_str(all_no_fuzzy.top1, all_no_fuzzy.total)} "
                    f"| {pct_str(all_full.top1, all_full.total)} | {delta_all:+.1f} pp "
                    f"| {pct_str(all_no_fuzzy.cn_hijack_fp, all_no_fuzzy.cn_target_total)} "
                    f"| {pct_str(all_full.cn_hijack_fp, all_full.cn_target_total)} "
                    f"| {_fmt_kspc(all_no_fuzzy.kspc)} | {_fmt_kspc(all_full.kspc)} |"
                )
            lines.extend(["", "### `benchmark_fluency_v2` Category Breakdown", ""])
            lines.extend([
                "| Category | N | No-Fuzzy Top-1 | Full Top-1 | Δ Top-1 | Full KSPC | Full CN-FP |",
                "|---|---:|---:|---:|---:|---:|---:|",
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
                    f"| {p1 - p0:+.1f} pp | {_fmt_kspc(c1.get('kspc'))} | {fp_s} |"
                )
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
            lines.extend(["## Dimension 3 — Error Tolerance (`benchmark_fluency_v2`, `MixedInput (Full)`)", ""])
            ci_s = (
                pct_str(fluency_full.case_insensitive_top1, fluency_full.total)
                if fluency_full.case_insensitive_top1 is not None
                else "N/A"
            )
            cer_s = f"{fluency_full.cer * 100.0:.2f}%" if fluency_full.cer is not None else "N/A"
            lines.extend([
                "| Dataset | Full Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-FPR | P50 / P95 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
                f"| `benchmark_fluency_v2` | {pct_str(fluency_full.top1, fluency_full.total)} | {ci_s} "
                f"| {pct_str(fluency_full.top5, fluency_full.total)} | {cer_s} | {_fmt_kspc(fluency_full.kspc)} "
                f"| {pct_str(fluency_full.cn_hijack_fp, fluency_full.cn_target_total)} "
                f"| {fluency_full.p50_ms:.3f} / {fluency_full.p95_ms:.3f} ms |",
                "",
                "### `benchmark_fluency_v2` Category Breakdown *(pass `--with-no-fuzzy` for ablation delta)*",
                "",
                "| Category | N | Full Top-1 | Full Top-5 | KSPC | CN-FP |",
                "|---|---:|---:|---:|---:|---:|",
            ])
            for cat in sorted(fluency_full.by_category.keys()):
                c1 = fluency_full.by_category[cat]
                n = int(c1.get("total", 0))
                fp_s = f"{c1['cn_fp']}/{c1['cn_total']}" if c1.get("cn_total") else "-"
                lines.append(
                    f"| `{cat}` | {n} | {pct_str(int(c1['top1']), n)} | {pct_str(int(c1['top5']), n)} | {_fmt_kspc(c1.get('kspc'))} | {fp_s} |"
                )
        if fluency_4way:
            lines.extend([
                "",
                "### 4-Way Fuzzy Ablation Matrix (`benchmark_fluency_v2`)",
                "",
                "| Group | Lexicon Fuzzy | Neural Sub-Edit | Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-FPR |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ])
            for key, lex_f, neu_f in (
                ("A: No-Fuzzy (Both Off)", "OFF", "OFF"),
                ("B: Lexicon-Fuzzy Only", "ON", "OFF"),
                ("C: Neural-Fuzzy Only", "OFF", "ON"),
                ("D: Full (Both On)", "ON", "ON"),
            ):
                m = fluency_4way.get(key)
                if not m:
                    continue
                ci_s = pct_str(m.case_insensitive_top1, m.total) if m.case_insensitive_top1 is not None else "N/A"
                cer_s = f"{m.cer * 100.0:.2f}%" if m.cer is not None else "N/A"
                lines.append(
                    f"| `{key}` | {lex_f} | {neu_f} | {pct_str(m.top1, m.total)} | {ci_s} "
                    f"| {pct_str(m.top5, m.total)} | {cer_s} | {_fmt_kspc(m.kspc)} | {pct_str(m.cn_hijack_fp, m.cn_target_total)} |"
                )
        lang_lines_dim3 = _render_language_slice_table(
            fluency_full.by_language,
            "### `benchmark_fluency_v2` Language-Slice Breakdown (`MixedInput (Full)`)",
        )
        if lang_lines_dim3:
            lines.append("")
            lines.extend(lang_lines_dim3)
        else:
            lines.append("")

    # Dimension 4
    if session_summary is not None:
        lines.extend(["## Dimension 4 — Stateful Multi-Turn Sessions (`benchmark_sessions.jsonl`)", ""])
        lines.append(
            f"- Legacy Overall: **{session_summary.get('passed', 0)}/{session_summary.get('total', 0)}** "
            f"({session_summary.get('pass_rate', 0.0) * 100.0:.1f}%) | "
            f"Assertions: {session_summary.get('assertions_passed', 0)}/{session_summary.get('assertions_total', 0)}"
        )
        if "learning_scenarios_total" in session_summary:
            lines.append(
                f"- Learning (Post-Mutation): **{session_summary.get('learning_scenarios_passed', 0)}/{session_summary.get('learning_scenarios_total', 0)}** "
                f"({session_summary.get('learning_pass_rate', 0.0) * 100.0:.1f}%) | "
                f"Effective Learning (excl. already-correct baselines): **{session_summary.get('effective_learning_scenarios_passed', 0)}/{session_summary.get('effective_learning_scenarios_total', 0)}** "
                f"({session_summary.get('effective_learning_pass_rate', 0.0) * 100.0:.1f}%) | "
                f"Already-Correct-Only Scenarios: **{session_summary.get('already_correct_only_scenarios', 0)}** | "
                f"Post-Mutation Real Failures: **{session_summary.get('post_mutation_real_failures', 0)}**"
            )
        lines.append("")

        dims = session_summary.get("dimensions") or {}
        if dims:
            lines.extend([
                "### 5-Dimension Session Decomposition (Initial vs Learning)",
                "",
                "| Dimension | Scenarios | Effective Scenarios (excl. already-correct) | Assertions | Already-Correct |",
                "|---|---:|---:|---:|---:|",
            ])
            dim_labels = (
                ("initial_ranking", "Initial Ranking (pre-mutation)"),
                ("correction_success", "Correction Success (`one_shot_correction`)"),
                ("retention", "Retention (`persistence` + `topic_cache`)"),
                ("forget_undo", "Forget & Undo (`forget_demote` + `backspace_undo`)"),
                ("collateral_damage", "Collateral Damage (`app_isolation` + cross-word)"),
            )
            for dkey, dlabel in dim_labels:
                ds = dims.get(dkey)
                if not isinstance(ds, dict):
                    continue
                lines.append(
                    f"| {dlabel} "
                    f"| {pct_str(int(ds.get('scenarios_passed', 0)), int(ds.get('scenarios_total', 0)))} "
                    f"| {pct_str(int(ds.get('effective_scenarios_passed', 0)), int(ds.get('effective_scenarios_total', 0)))} "
                    f"| {pct_str(int(ds.get('assertions_passed', 0)), int(ds.get('assertions_total', 0)))} "
                    f"| {int(ds.get('already_correct_count', 0))} |"
                )
            lines.append("")

        has_split_cats = any(
            isinstance(st, dict) and "learning_total" in st
            for st in (session_summary.get("categories") or {}).values()
        )
        if has_split_cats:
            lines.extend([
                "### Per-Category Session Breakdown",
                "",
                "| Category | Scenarios | Legacy Passed | Learning Passed | Already-Correct-Only |",
                "|---|---:|---:|---:|---:|",
            ])
            for cat, stats in sorted((session_summary.get("categories") or {}).items()):
                lines.append(
                    f"| `{cat}` | {stats['total']} "
                    f"| {pct_str(int(stats['passed']), int(stats['total']))} "
                    f"| {pct_str(int(stats.get('learning_passed', 0)), int(stats.get('learning_total', 0)))} "
                    f"| {int(stats.get('already_correct_only', 0))} |"
                )
        else:
            lines.extend(["| Category | Scenarios | Passed | Pass Rate |", "|---|---:|---:|---:|"])
            for cat, stats in sorted((session_summary.get("categories") or {}).items()):
                lines.append(
                    f"| `{cat}` | {stats['total']} | {stats['passed']} | {stats['pass_rate'] * 100.0:.1f}% |"
                )

        post_failures = session_summary.get("post_mutation_failures")
        if post_failures is not None:
            if post_failures:
                lines.extend(["", "### Post-Mutation Real Failures", ""])
                for f in post_failures[:20]:
                    lines.append(f"- `{f['id']}` (`{f['category']}`, step {f['step_index']}): {f['detail']}")
            init_mismatches = [
                f for f in (session_summary.get("all_failures") or [])
                if f.get("phase") == "initial_mismatch"
            ]
            if init_mismatches:
                lines.extend(["", "### Initial-Step Real Mismatches (Pre-Mutation Recall / Ranking)", ""])
                for f in init_mismatches[:15]:
                    lines.append(f"- `{f['id']}` (`{f['category']}`, step {f['step_index']}): {f['detail']}")
            already_ok = [
                f for f in (session_summary.get("all_failures") or [])
                if f.get("phase") in ("initial_already_correct", "post_decay_baseline_already_top1")
            ]
            if already_ok:
                lines.extend(["", "### Already-Correct Baseline Artifacts (Base Model Already Matches Target)", ""])
                for f in already_ok[:15]:
                    lines.append(f"- `{f['id']}` (`{f['category']}`, step {f['step_index']}, `{f['phase']}`): {f['detail']}")
        else:
            failures = session_summary.get("failures") or []
            if failures:
                lines.extend(["", "### Session Failures", ""])
                for f in failures[:15]:
                    lines.append(f"- `{f['id']}` (`{f['category']}`, step {f['step_index']}): {f['detail']}")
        lines.append("")

    # Dimension 5
    if formatting_summary is not None:
        lines.extend(["## Dimension 5 — Deterministic Formatting & Punctuation (`benchmark_formatting.jsonl`)", ""])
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
        lines.append("")

    # Dimension 6: Sealed Cross-Domain OOD Lockbox (strictly aggregate-only)
    if sealed_ood_summary:
        lines.extend([
            f"## Dimension 6 — Sealed Cross-Domain OOD Lockbox (`{sealed_ood_summary.get('dataset', 'benchmark_sealed_ood')}`, aggregate-only)",
            "",
            "| System | Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-Hijack FPR | P50 / P95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for sys_name in ("MixedInput (No-Fuzzy)", "MixedInput (Full)"):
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
                f"| {_fmt_kspc(ov.get('kspc'))} "
                f"| {pct_str(int(ov.get('cn_hijack_fp', 0)), cn_tot) if cn_tot else 'N/A'} "
                f"| {float(ov.get('p50_ms', 0.0)):.3f} / {float(ov.get('p95_ms', 0.0)):.3f} ms |"
            )
        full_ood = (sealed_ood_summary.get("overall") or {}).get("MixedInput (Full)")
        if isinstance(full_ood, dict):
            ood_lang_lines = _render_language_slice_table(
                full_ood.get("by_language"),
                "### Sealed OOD Language-Slice Breakdown (`MixedInput (Full)`)",
            )
            if ood_lang_lines:
                lines.append("")
                lines.extend(ood_lang_lines)
        by_dom = sealed_ood_summary.get("by_domain") or {}
        if by_dom:
            lines.extend([
                "",
                "### Sealed OOD Per-Domain Breakdown (`MixedInput (Full)`)",
                "",
                "| Domain | N | Top-1 | CI-Top1 | Top-5 | CER | KSPC | CN-FP |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for dom, st in sorted(by_dom.items()):
                n_d = int(st.get("total", 0))
                cn_d = int(st.get("cn_target_total", 0))
                lines.append(
                    f"| `{dom}` | {n_d} | {pct_str(int(st.get('top1', 0)), n_d)} "
                    f"| {pct_str(int(st.get('case_insensitive_top1', 0)), n_d)} "
                    f"| {pct_str(int(st.get('top5', 0)), n_d)} "
                    f"| {float(st.get('cer', 0.0)) * 100.0:.2f}% "
                    f"| {_fmt_kspc(st.get('kspc'))} "
                    f"| {pct_str(int(st.get('cn_hijack_fp', 0)), cn_d) if cn_d else '-'} |"
                )
        lines.append("")

    # Dimension 7: Dynamic Seeded Wild-Noisy Stress
    if wild_noisy_summary:
        lines.extend([
            f"## Dimension 7 — Dynamic Seeded Wild-Noisy Stress (seed=`{wild_noisy_summary.get('seed')}`, source=`{wild_noisy_summary.get('source')}`)",
            "",
            "| Slice | N | No-Fuzzy Top-1 | Full Top-1 | Δ Top-1 | No-Fuzzy CER | Full CER | No-Fuzzy KSPC | Full KSPC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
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
                f"| {float(sl.get('full_cer', 0.0)) * 100.0:.2f}% "
                f"| {_fmt_kspc(sl.get('no_fuzzy_kspc'))} | {_fmt_kspc(sl.get('full_kspc'))} |"
            )
        wn_lang_rows: List[str] = []
        for slice_key, slice_label in [("noisy", "noisy"), ("clean", "clean"), ("overall", "overall")]:
            sl = (wild_noisy_summary.get("slices") or {}).get(slice_key)
            by_lang = sl.get("by_language") if isinstance(sl, dict) else None
            if not isinstance(by_lang, dict) or not by_lang:
                continue
            for lang in LANGUAGE_SLICE_ORDER:
                ls = by_lang.get(lang) if isinstance(by_lang.get(lang), dict) else {}
                ln = int(ls.get("total", 0))
                if ln <= 0:
                    wn_lang_rows.append(f"| `{slice_label}` | `{lang}` | 0 | - | - | - | - | - |")
                else:
                    lt1 = int(ls.get("top1", 0))
                    lci = int(ls.get("case_insensitive_top1", lt1))
                    cn_t = int(ls.get("cn_target_total", 0))
                    cn_f = int(ls.get("cn_hijack_fp", 0))
                    wn_lang_rows.append(
                        f"| `{slice_label}` | `{lang}` | {ln:,} | {pct_str(lt1, ln)} | {pct_str(lci, ln)} "
                        f"| {_fmt_opt_rate_pct(ls.get('cer'), decimals=2)} | {_fmt_kspc(ls.get('kspc'))} "
                        f"| {pct_str(cn_f, cn_t) if cn_t > 0 else '-'} |"
                    )
        if wn_lang_rows:
            lines.extend([
                "",
                "### Wild-Noisy Language-Slice Breakdown (`MixedInput (Full)`)",
                "",
                "| Split | Language Slice | N | Top-1 | CI-Top1 | CER | KSPC | CN-Hijack FPR |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
                *wn_lang_rows,
            ])
        fc_count = wild_noisy_summary.get("clean_false_corrections")
        fc_tot = wild_noisy_summary.get("clean_total")
        if fc_count is not None and fc_tot:
            lines.append("")
            lines.append(
                f"- Clean Control False-Correction Rate (`exact -> wrong`): **{fc_count}/{fc_tot} ({fc_count * 100.0 / fc_tot:.2f}%)**"
            )
        lines.append("")

    # Dimension 8: Multi-Turn Paragraph Continuity
    if paragraph_summary:
        lines.extend([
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
            "| Chain | Top-1 | CI-Top1 | Top-5 | CER | KSPC | FirstPage@7 | Mean Extra Actions | Catastrophic Err |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `real_chain` (actual prev output + TopicCache) | {pct_str(int(paragraph_summary.get('real_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('real_ci_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('real_top5', 0)), n_s)} "
            f"| {float(paragraph_summary.get('real_cer', 0.0)) * 100.0:.2f}% "
            f"| {_fmt_kspc(paragraph_summary.get('real_kspc'))} "
            f"| {_fmt_opt_rate_pct(paragraph_summary.get('real_first_page_success_rate'), decimals=1)} "
            f"| {_fmt_opt_float(paragraph_summary.get('real_mean_extra_actions'), decimals=3)} "
            f"| {_fmt_opt_rate_pct(paragraph_summary.get('real_catastrophic_error_rate'), decimals=2)} |",
            f"| `oracle_chain` (gold prev context + TopicCache) | {pct_str(int(paragraph_summary.get('oracle_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('oracle_ci_top1', 0)), n_s)} "
            f"| {pct_str(int(paragraph_summary.get('oracle_top5', 0)), n_s)} "
            f"| {float(paragraph_summary.get('oracle_cer', 0.0)) * 100.0:.2f}% "
            f"| {_fmt_kspc(paragraph_summary.get('oracle_kspc'))} "
            f"| {_fmt_opt_rate_pct(paragraph_summary.get('oracle_first_page_success_rate'), decimals=1)} "
            f"| {_fmt_opt_float(paragraph_summary.get('oracle_mean_extra_actions'), decimals=3)} "
            f"| {_fmt_opt_rate_pct(paragraph_summary.get('oracle_catastrophic_error_rate'), decimals=2)} |",
        ])
        para_lang_lines = _render_paragraph_language_slice_table(
            paragraph_summary.get("by_language"),
            "### Paragraph Language-Slice Breakdown",
        )
        if para_lang_lines:
            lines.append("")
            lines.extend(para_lang_lines)
        by_dom = paragraph_summary.get("by_domain") or {}
        if by_dom:
            lines.extend([
                "",
                "### Paragraph Per-Domain Breakdown",
                "",
                "| Domain | Paragraphs | Sentences | Real Top-1 | Real CI-Top1 | Real CER | Real KSPC | Oracle Top-1 | Oracle CER | Oracle KSPC |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for dom, st in sorted(by_dom.items()):
                ds_n = int(st.get("sentences", 0))
                lines.append(
                    f"| `{dom}` | {int(st.get('paragraphs', 0))} | {ds_n} "
                    f"| {pct_str(int(st.get('real_top1', 0)), ds_n)} "
                    f"| {pct_str(int(st.get('real_ci_top1', 0)), ds_n)} "
                    f"| {float(st.get('real_cer', 0.0)) * 100.0:.2f}% "
                    f"| {_fmt_kspc(st.get('real_kspc'))} "
                    f"| {pct_str(int(st.get('oracle_top1', 0)), ds_n)} "
                    f"| {float(st.get('oracle_cer', 0.0)) * 100.0:.2f}% "
                    f"| {_fmt_kspc(st.get('oracle_kspc'))} |"
                )
        lines.append("")

    # Dimension 9: External Code-Switching Lockbox
    if external_cs_summary is not None:
        lines.extend(_build_external_cs_lines(external_cs_summary))

    return "\n".join(lines).rstrip() + "\n"


def _render_streaming_block(
    title: str,
    results: Dict[str, Dict[str, Any]],
    system_order: Sequence[str],
    *,
    include_kspc: bool,
    stability_title: str,
    stage_title: str,
    flicker_heading: str,
) -> List[str]:
    kspc_hdr = " KSPC |" if include_kspc else ""
    kspc_sep = "---:|" if include_kspc else ""
    out: List[str] = [
        title,
        "",
        f"| System | Cases | Keystrokes | Preedit Fidelity | Prefix Stability | Even→Odd Stability | Monotonicity |{kspc_hdr} KS P50 / P95 / P99 |",
        f"|---|---:|---:|---:|---:|---:|---:|{kspc_sep}---:|",
    ]
    for sys_name in system_order:
        s = results.get(sys_name)
        if not s:
            continue
        p50, p95, p99 = _streaming_latency_ms(s)
        kspc_col = ""
        if include_kspc:
            kv = s.get("kspc")
            kspc_col = f" {f'{float(kv):.3f}' if kv is not None else 'N/A'} |"
        out.append(
            f"| `{sys_name}` | {s.get('total_cases', 0)} | {s.get('total_keystrokes', 0)} "
            f"| {pct_val(s.get('preedit_fidelity'))} "
            f"| {pct_val(s.get('prefix_stability'))} "
            f"| {pct_val(s.get('even_to_odd_stability'))} "
            f"| {pct_val(s.get('candidate_monotonicity'))} |{kspc_col} "
            f"{p50:.3f} / {p95:.3f} / {p99:.3f} ms ({p50 * 1000.0:.0f} / {p95 * 1000.0:.0f} / {p99 * 1000.0:.0f} us) |"
        )
    full_stream = results.get("MixedInput (Full)")
    out.extend(_render_4class_stability_lines(results, system_order, stability_title))
    out.extend(_render_neural_stage_timings_lines(full_stream, stage_title))
    if full_stream and full_stream.get("worst_flickers"):
        out.extend([
            "",
            flicker_heading,
            "",
            "| ID | Category | k | Prefix | Prev Top-1 | Curr Top-1 | Flickers |",
            "|---|---|---:|---|---|---|---:|",
        ])
        for ev in full_stream["worst_flickers"][:8]:
            out.append(
                f"| `{ev['id']}` | `{ev.get('category', '')}` | {ev['k']} | `{esc_md(ev['prefix'])}` "
                f"| {esc_md(ev['prev_top1'])} | {esc_md(ev['curr_top1'])} | {ev['case_flickers']}/{ev['case_transitions']} |"
            )
    out.append("")
    return out


def _static_metric_to_dict(m: StaticSystemMetrics) -> Dict[str, Any]:
    from dataclasses import asdict

    d = asdict(m)
    for k in ("system", "dataset", "predictions"):
        d.pop(k, None)
    d["cn_hijack_ucb95_pct"] = m.cn_hijack_ucb95_pct
    return d


def build_json_payload(
    profile: str,
    lexicon_bin_path: Path,
    neural_enabled: bool,
    wild_dataset_name: Optional[str],
    dataset_coverage: Sequence[Dict[str, Any]],
    hard_gates: Sequence[GateResult],
    tracked_targets: Sequence[GateResult],
    static_results: Dict[str, Dict[str, StaticSystemMetrics]],
    streaming_results: Dict[str, Dict[str, Any]],
    wild_streaming_results: Dict[str, Dict[str, Any]],
    fluency_no_fuzzy: Optional[StaticSystemMetrics],
    fluency_full: Optional[StaticSystemMetrics],
    session_summary: Optional[Dict[str, Any]],
    formatting_summary: Optional[Dict[str, Any]],
    sealed_ood_summary: Optional[Dict[str, Any]],
    wild_noisy_summary: Optional[Dict[str, Any]],
    paragraph_summary: Optional[Dict[str, Any]],
    external_cs_summary: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
    fingerprint: Optional[Dict[str, Any]] = None,
    fluency_4way: Optional[Dict[str, StaticSystemMetrics]] = None,
    case_outcomes: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    trace_summaries: Optional[Dict[str, Dict[str, Any]]] = None,
    interaction_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    static_json: Dict[str, Dict[str, Any]] = {
        ds_name: {sys_name: _static_metric_to_dict(m) for sys_name, m in ds_map.items()}
        for ds_name, ds_map in static_results.items()
    }
    fluency_json: Dict[str, Any] = {}
    if fluency_no_fuzzy is not None:
        fluency_json["MixedInput (No-Fuzzy)"] = _static_metric_to_dict(fluency_no_fuzzy)
    if fluency_full is not None:
        fluency_json["MixedInput (Full)"] = _static_metric_to_dict(fluency_full)
    fluency_4way_json: Optional[Dict[str, Any]] = (
        {k: _static_metric_to_dict(v) for k, v in fluency_4way.items()}
        if fluency_4way
        else None
    )

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "lexicon_bin": str(lexicon_bin_path),
        "neural_enabled": neural_enabled,
        "wild_dataset": wild_dataset_name,
        "fingerprint": fingerprint,
        "dataset_coverage": list(dataset_coverage),
        "hard_gates": [
            {"name": g.name, "rule": g.rule, "actual": g.actual, "passed": g.passed, "level": g.level}
            for g in hard_gates
        ],
        "tracked_targets": [
            {"name": g.name, "rule": g.rule, "actual": g.actual, "passed": g.passed, "level": g.level}
            for g in tracked_targets
        ],
        "static": static_json,
        "streaming": streaming_results,
        "streaming_wild": wild_streaming_results,
        "fluency": fluency_json or None,
        "fluency_4way": fluency_4way_json,
        "session": session_summary,
        "formatting": formatting_summary,
        "sealed_ood": sealed_ood_summary,
        "wild_noisy": wild_noisy_summary,
        "paragraph": paragraph_summary,
        "external_cs": external_cs_summary,
        "case_outcomes": case_outcomes,
        "trace_summaries": trace_summaries,
        "interaction": interaction_summary,
        "comparison": comparison,
    }
