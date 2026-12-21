"""Evaluation aggregation, guardrails, baseline comparison, and one-page Markdown report."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from mixed_ml.build_wild_blind import ADJ_EN_WORDS_RE, ENGLISH_STOPWORDS, EN_WORD_RE
from .stats import clopper_pearson_upper, paired_cluster_bootstrap, per_document_ratio

CN_HIJACK_UCB95_LIMIT = 0.01  # 1.0%
SMOKE_COLLAPSE_FACTOR = 1.5
OUTCOME_ORDER = ("one_shot_top1", "one_shot_first_page", "prefix_steps", "paged", "unreachable")
STRATIFIED_SLICE_ORDER = (
    "pure_cn",
    "mixed_all",
    "en_in_vocab",
    "en_oov",
    "en_single_word",
    "en_multiword_adjacent",
    "en_over3_words",
    "en_with_stopword",
    "external_cs_multiword",
)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(len(sorted_vals) * q)))
    return float(sorted_vals[idx])


def _compact_clause(row: Dict[str, Any]) -> Dict[str, Any]:
    first_page = row.get("initial_first_page") or []
    return {
        "doc_id": row["doc_id"],
        "clause_index": row["clause_index"],
        "slice": row.get("slice", ""),
        "category": row.get("category", "uncategorized"),
        "expected": row.get("expected"),
        "target_chars": int(row["target_chars"]),
        "extra_actions": int(row["extra_actions"]),
        "outcome": row["outcome"],
        "cn_target": bool(row["cn_target"]),
        "cn_hijack_fp": bool(row["cn_hijack_fp"]),
        "normalization_fixes": int(row.get("normalization_fixes", 0)),
        "initial_top1_exact": bool(row.get("initial_top1_exact", False)),
        "initial_top1": row.get("initial_top1") if "initial_top1" in row else (first_page[0] if first_page else None),
    }


def _aggregate_bucket(bucket_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    s_chars = sum(int(r["target_chars"]) for r in bucket_rows)
    s_extra = sum(int(r["extra_actions"]) for r in bucket_rows)
    s_top1 = sum(1 for r in bucket_rows if r["outcome"] == "one_shot_top1")
    s_first_page = s_top1 + sum(1 for r in bucket_rows if r["outcome"] == "one_shot_first_page")
    s_unreach = sum(1 for r in bucket_rows if r["outcome"] == "unreachable")
    n = len(bucket_rows)
    return {
        "documents": len({r["doc_id"] for r in bucket_rows}),
        "clauses": n,
        "target_chars": s_chars,
        "extra_actions": s_extra,
        "ea_per_100c": round(100.0 * s_extra / s_chars, 4) if s_chars else 0.0,
        "one_shot_top1_rate": round(s_top1 / n, 4) if n else 0.0,
        "first_page_rate": round(s_first_page / n, 4) if n else 0.0,
        "unreachable_rate": round(s_unreach / n, 4) if n else 0.0,
    }


def stratify_clause_rows(
    rows: Sequence[Dict[str, Any]],
    en_known: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute post-hoc OOV, multiword, stopword, and >3-EN-word stratified slices."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        expected = r.get("expected")
        category = str(r.get("category") or "")
        if isinstance(expected, str) and expected:
            en_tokens = EN_WORD_RE.findall(expected)
            low_tokens = [t.lower() for t in en_tokens]
            en_count = len(en_tokens)
            has_en = en_count > 0
            has_adj = bool(ADJ_EN_WORDS_RE.search(expected))
            has_stop = any(t in ENGLISH_STOPWORDS for t in low_tokens)
            has_oov: Optional[bool] = (
                any(t not in en_known for t in low_tokens) if (en_known is not None and has_en) else None
            )
        else:
            # Sealed fallback when expected text is redacted: use metadata/category tags if present
            en_count = int(r.get("en_token_count") or 0)
            has_en = bool(r.get("has_en")) or en_count > 0 or (not bool(r.get("cn_target", True)))
            has_adj = bool(r.get("has_adjacent_en")) or ("multiword" in category) or (category == "mixed_adjacent_en")
            has_stop = bool(r.get("has_en_stopword")) or (category == "mixed_stopword_en")
            has_oov = r.get("has_oov_en") if "has_oov_en" in r else (
                True if ("oov" in category and has_en) else (False if ("in_vocab" in category and has_en) else None)
            )

        if not has_en:
            buckets["pure_cn"].append(r)
        else:
            buckets["mixed_all"].append(r)
            if has_oov is True:
                buckets["en_oov"].append(r)
            elif has_oov is False:
                buckets["en_in_vocab"].append(r)
            if en_count == 1:
                buckets["en_single_word"].append(r)
            if has_adj:
                buckets["en_multiword_adjacent"].append(r)
            if en_count > 3 or bool(r.get("has_over3_en")) or category == "mixed_over3_en":
                buckets["en_over3_words"].append(r)
            if has_stop:
                buckets["en_with_stopword"].append(r)
        if "multiword" in category:
            buckets["external_cs_multiword"].append(r)

    ordered: Dict[str, Dict[str, Any]] = {}
    for key in STRATIFIED_SLICE_ORDER:
        if buckets.get(key):
            ordered[key] = _aggregate_bucket(buckets[key])
    return ordered


def summarize_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    en_known: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Compute primary EA/100c, outcome distribution, guardrails, and per-slice diagnostics."""
    docs = {r["doc_id"] for r in rows}
    clauses = len(rows)
    target_chars = sum(int(r["target_chars"]) for r in rows)
    extra_actions = sum(int(r["extra_actions"]) for r in rows)
    ea_per_100c = (100.0 * extra_actions / target_chars) if target_chars else 0.0

    outcomes = Counter(r["outcome"] for r in rows)
    one_shot_top1 = outcomes.get("one_shot_top1", 0)
    first_page = one_shot_top1 + outcomes.get("one_shot_first_page", 0)
    unreachable = outcomes.get("unreachable", 0)
    cn_targets = sum(1 for r in rows if r["cn_target"])
    cn_hijack = sum(1 for r in rows if r["cn_hijack_fp"])
    cn_ucb95 = clopper_pearson_upper(cn_hijack, cn_targets, alpha=0.05)

    norm_fix_clauses = sum(1 for r in rows if int(r.get("normalization_fixes", 0)) > 0)
    decodes = sum(int(r.get("decodes", 0)) for r in rows)
    per_decode_ms = sorted(
        float(r["decode_ms"]) / int(r["decodes"])
        for r in rows
        if r.get("decodes") and r.get("decode_ms") is not None
    )

    by_slice_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_slice_rows[r.get("slice") or "default"].append(r)

    slices: Dict[str, Dict[str, Any]] = {}
    for s_name in sorted(by_slice_rows):
        s_rows = by_slice_rows[s_name]
        s_chars = sum(int(r["target_chars"]) for r in s_rows)
        s_extra = sum(int(r["extra_actions"]) for r in s_rows)
        s_top1 = sum(1 for r in s_rows if r["outcome"] == "one_shot_top1")
        s_unreach = sum(1 for r in s_rows if r["outcome"] == "unreachable")
        s_cn = sum(1 for r in s_rows if r["cn_target"])
        s_fp = sum(1 for r in s_rows if r["cn_hijack_fp"])
        slices[s_name] = {
            "documents": len({r["doc_id"] for r in s_rows}),
            "clauses": len(s_rows),
            "target_chars": s_chars,
            "extra_actions": s_extra,
            "ea_per_100c": round(100.0 * s_extra / s_chars, 4) if s_chars else 0.0,
            "one_shot_top1_rate": round(s_top1 / len(s_rows), 4) if s_rows else 0.0,
            "unreachable_rate": round(s_unreach / len(s_rows), 4) if s_rows else 0.0,
            "cn_targets": s_cn,
            "cn_hijack_fp": s_fp,
        }

    return {
        "documents": len(docs),
        "clauses": clauses,
        "target_chars": target_chars,
        "extra_actions": extra_actions,
        "ea_per_100c": round(ea_per_100c, 4),
        "one_shot_top1_rate": round(one_shot_top1 / clauses, 4) if clauses else 0.0,
        "first_page_rate": round(first_page / clauses, 4) if clauses else 0.0,
        "unreachable_rate": round(unreachable / clauses, 4) if clauses else 0.0,
        "outcome_counts": {k: outcomes.get(k, 0) for k in OUTCOME_ORDER},
        "normalization_fix_clauses": norm_fix_clauses,
        "cn_targets": cn_targets,
        "cn_hijack_fp": cn_hijack,
        "cn_hijack_rate": round(cn_hijack / cn_targets, 6) if cn_targets else 0.0,
        "cn_hijack_ucb95": round(cn_ucb95, 6) if cn_ucb95 is not None else None,
        "decodes": decodes,
        "mean_decodes_per_clause": round(decodes / clauses, 3) if clauses else 0.0,
        "decode_p50_ms": round(_percentile(per_decode_ms, 0.50), 3),
        "decode_p95_ms": round(_percentile(per_decode_ms, 0.95), 3),
        "slices": slices,
        "stratified_slices": stratify_clause_rows(rows, en_known=en_known),
    }


def _doc_binary_ratio(rows: Sequence[Dict[str, Any]], flag_fn, denom_fn=lambda _: True) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, List[float]] = {}
    for r in rows:
        if not denom_fn(r):
            continue
        acc = out.setdefault(r["doc_id"], [0.0, 0.0])
        acc[0] += 1.0 if flag_fn(r) else 0.0
        acc[1] += 1.0
    return {k: (v[0], v[1]) for k, v in out.items()}


def compare_reports(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    top_movers: int = 8,
    require_same_dataset: bool = True,
) -> Dict[str, Any]:
    """Paired document-level bootstrap comparison of `current` against `baseline`."""
    base_sha = (baseline.get("fingerprint") or {}).get("dataset", {}).get("sha256")
    cur_sha = (current.get("fingerprint") or {}).get("dataset", {}).get("sha256")
    if require_same_dataset and (not base_sha or not cur_sha or base_sha != cur_sha):
        raise ValueError(
            f"dataset SHA-256 mismatch (baseline={base_sha}, current={cur_sha}); "
            "rebuild baseline with --pin-baseline"
        )

    base_rows = baseline.get("clauses") or []
    cur_rows = current.get("clauses") or []
    if not base_rows or not cur_rows:
        raise ValueError("baseline and current payloads must include per-clause rows")

    ea = paired_cluster_bootstrap(
        per_document_ratio(base_rows, "doc_id", "extra_actions", "target_chars"),
        per_document_ratio(cur_rows, "doc_id", "extra_actions", "target_chars"),
        scale=100.0,
        lower_is_better=True,
        n_resamples=n_resamples,
        alpha=0.05,
        seed=seed,
    )
    # Guardrails use one-sided α=0.05 regression test (equivalent to two-sided α=0.10 lower bound > 0).
    unreachable = paired_cluster_bootstrap(
        _doc_binary_ratio(base_rows, lambda r: r["outcome"] == "unreachable"),
        _doc_binary_ratio(cur_rows, lambda r: r["outcome"] == "unreachable"),
        scale=100.0,
        lower_is_better=True,
        n_resamples=n_resamples,
        alpha=0.10,
        seed=seed + 1,
    )
    base_cn = _doc_binary_ratio(base_rows, lambda r: r["cn_hijack_fp"], lambda r: r["cn_target"])
    cur_cn = _doc_binary_ratio(cur_rows, lambda r: r["cn_hijack_fp"], lambda r: r["cn_target"])
    cn_hijack = (
        asdict(
            paired_cluster_bootstrap(
                base_cn,
                cur_cn,
                scale=100.0,
                lower_is_better=True,
                n_resamples=n_resamples,
                alpha=0.10,
                seed=seed + 2,
            )
        )
        if (base_cn.keys() & cur_cn.keys())
        else None
    )
    top1 = paired_cluster_bootstrap(
        _doc_binary_ratio(base_rows, lambda r: r["outcome"] == "one_shot_top1"),
        _doc_binary_ratio(cur_rows, lambda r: r["outcome"] == "one_shot_top1"),
        scale=100.0,
        lower_is_better=False,
        n_resamples=n_resamples,
        alpha=0.05,
        seed=seed + 3,
    )

    base_by_key = {(r["doc_id"], r["clause_index"]): r for r in base_rows}
    diffs = []
    for r in cur_rows:
        b = base_by_key.get((r["doc_id"], r["clause_index"]))
        if b is None:
            continue
        delta = int(r["extra_actions"]) - int(b["extra_actions"])
        if delta != 0:
            diffs.append({
                "doc_id": r["doc_id"],
                "clause_index": r["clause_index"],
                "slice": r.get("slice", ""),
                "expected": r.get("expected"),
                "delta_extra_actions": delta,
                "baseline_extra": int(b["extra_actions"]),
                "current_extra": int(r["extra_actions"]),
                "baseline_outcome": b["outcome"],
                "current_outcome": r["outcome"],
                "baseline_top1": b.get("initial_top1"),
                "current_top1": r.get("initial_top1"),
            })
    improved = sorted((d for d in diffs if d["delta_extra_actions"] < 0), key=lambda d: (d["delta_extra_actions"], d["doc_id"]))[:top_movers]
    regressed = sorted((d for d in diffs if d["delta_extra_actions"] > 0), key=lambda d: (-d["delta_extra_actions"], d["doc_id"]))[:top_movers]

    base_strat = (baseline.get("summary") or {}).get("stratified_slices") or stratify_clause_rows(base_rows)
    cur_strat = (current.get("summary") or {}).get("stratified_slices") or stratify_clause_rows(cur_rows)
    stratified_deltas: Dict[str, Dict[str, Any]] = {}
    for name in STRATIFIED_SLICE_ORDER:
        if name in base_strat and name in cur_strat:
            b_sl = base_strat[name]
            c_sl = cur_strat[name]
            stratified_deltas[name] = {
                "clauses": c_sl["clauses"],
                "baseline_ea_per_100c": b_sl["ea_per_100c"],
                "current_ea_per_100c": c_sl["ea_per_100c"],
                "delta_ea_per_100c": round(c_sl["ea_per_100c"] - b_sl["ea_per_100c"], 4),
                "baseline_top1_rate": b_sl["one_shot_top1_rate"],
                "current_top1_rate": c_sl["one_shot_top1_rate"],
                "delta_top1_pp": round((c_sl["one_shot_top1_rate"] - b_sl["one_shot_top1_rate"]) * 100.0, 2),
            }

    return {
        "baseline_git_commit": (baseline.get("fingerprint") or {}).get("git_commit"),
        "baseline_generated_at": baseline.get("generated_at"),
        "ea_per_100c": asdict(ea),
        "cn_hijack_pp": cn_hijack,
        "unreachable_pp": asdict(unreachable),
        "one_shot_top1_pp": asdict(top1),
        "stratified_deltas": stratified_deltas,
        "changed_clauses": len(diffs),
        "improved_clauses": sum(1 for d in diffs if d["delta_extra_actions"] < 0),
        "regressed_clauses": sum(1 for d in diffs if d["delta_extra_actions"] > 0),
        "top_improved": improved,
        "top_regressed": regressed,
    }


def evaluate_gates(
    profile: str,
    summary: Dict[str, Any],
    *,
    aa_check: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
    smoke_baseline_ea: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Evaluate hard gates / guardrails and return `(checks, all_passed)`."""
    checks: List[Dict[str, Any]] = []
    if profile == "test":
        if aa_check is not None:
            checks.append({
                "name": "A/A Determinism",
                "rule": "0 mismatches (excl. decode_ms)",
                "actual": f"{aa_check['mismatched_clauses']}/{aa_check['total_clauses']}",
                "passed": bool(aa_check["identical"]),
            })
        if smoke_baseline_ea is not None and smoke_baseline_ea > 0:
            limit = smoke_baseline_ea * SMOKE_COLLAPSE_FACTOR
            checks.append({
                "name": "Smoke Non-Collapse",
                "rule": f"EA/100c <= {limit:.2f} (1.5x baseline {smoke_baseline_ea:.2f})",
                "actual": f"{summary['ea_per_100c']:.2f}",
                "passed": summary["ea_per_100c"] <= limit,
            })
    elif profile == "dev":
        ucb = summary.get("cn_hijack_ucb95")
        checks.append({
            "name": "Guardrail: CN-Hijack 95% UCB",
            "rule": f"<= {CN_HIJACK_UCB95_LIMIT * 100:.1f}%",
            "actual": (
                f"{summary['cn_hijack_fp']}/{summary['cn_targets']} (UCB={ucb * 100:.2f}%)"
                if ucb is not None
                else "N/A"
            ),
            "passed": ucb is not None and ucb <= CN_HIJACK_UCB95_LIMIT,
        })
        if comparison is not None:
            cn_cmp = comparison.get("cn_hijack_pp")
            if cn_cmp is not None:
                checks.append({
                    "name": "Guardrail: CN-Hijack Paired",
                    "rule": "not significantly worse (one-sided α=0.05)",
                    "actual": f"{cn_cmp['delta']:+.3f} pp [{cn_cmp['ci_low']:+.3f}, {cn_cmp['ci_high']:+.3f}] ({cn_cmp['verdict']})",
                    "passed": cn_cmp["verdict"] != "regressed",
                })
            unr = comparison["unreachable_pp"]
            checks.append({
                "name": "Guardrail: Unreachable Paired",
                "rule": "not significantly worse (one-sided α=0.05)",
                "actual": f"{unr['delta']:+.3f} pp [{unr['ci_low']:+.3f}, {unr['ci_high']:+.3f}] ({unr['verdict']})",
                "passed": unr["verdict"] != "regressed",
            })
            ea = comparison["ea_per_100c"]
            checks.append({
                "name": "Primary: EA/100c Paired",
                "rule": "not significantly regressed (95% CI)",
                "actual": f"{ea['delta']:+.3f} [{ea['ci_low']:+.3f}, {ea['ci_high']:+.3f}] ({ea['verdict']})",
                "passed": ea["verdict"] != "regressed",
            })
    return checks, all(c["passed"] for c in checks)


def build_report_payload(
    *,
    profile: str,
    rows: Sequence[Dict[str, Any]],
    wall_seconds: float,
    fingerprint: Dict[str, Any],
    policy: Dict[str, Any],
    aa_check: Optional[Dict[str, Any]] = None,
    comparison: Optional[Dict[str, Any]] = None,
    smoke_baseline_ea: Optional[float] = None,
    diagnostic_slices: Optional[Dict[str, Any]] = None,
    en_known: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    summary = summarize_rows(rows, en_known=en_known)
    checks, passed = evaluate_gates(
        profile,
        summary,
        aa_check=aa_check,
        comparison=comparison,
        smoke_baseline_ea=smoke_baseline_ea,
    )
    return {
        "schema_version": 2,
        "profile": profile,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_seconds": wall_seconds,
        "policy": policy,
        "fingerprint": fingerprint,
        "passed": passed,
        "checks": checks,
        "aa_check": aa_check,
        "summary": summary,
        "comparison": comparison,
        "diagnostics_slices": diagnostic_slices,
        "clauses": [_compact_clause(r) for r in rows],
    }


def render_markdown(report: Dict[str, Any]) -> str:
    """Render a concise one-page Markdown summary of an evaluation run."""
    fp = report["fingerprint"]
    s = report["summary"]
    cmp_data = report.get("comparison")
    commit = (fp.get("git_commit") or "unknown")[:10]
    if fp.get("git_dirty"):
        commit += " (dirty)"
    assets = fp.get("assets_sha256") or {}
    ds_sha = (fp.get("dataset") or {}).get("sha256") or "unknown"
    status = "PASS" if report["passed"] else "FAIL"

    track = (fp.get("config") or {}).get("track")
    track_badge = f" / `{track}`" if track else ""
    lines = [
        f"# MixedInput Evaluation (`{report['profile']}`{track_badge}) — **{status}**",
        "",
        f"- Generated: `{report['generated_at']}` | Wall: `{report['wall_seconds']}s` (workers=`{fp['config']['workers']}`)",
        f"- Commit: `{commit}` | Dataset: `{ds_sha[:12]}` | Lexicon: `{(assets.get('lexicon_bin') or 'n/a')[:12]}` | Models: `{(assets.get('models_manifest') or 'n/a')[:12]}`",
        "",
        "## Primary & Guardrails",
        "",
        "| Metric | Value | Baseline / Delta (CI) |",
        "|---|---:|---|",
    ]

    if cmp_data:
        ea = cmp_data["ea_per_100c"]
        ea_cmp = f"`{ea['baseline']:.2f}` → `{ea['delta']:+.2f}` [`{ea['ci_low']:+.2f}`, `{ea['ci_high']:+.2f}`] (**{ea['verdict']}**)"
        unr = cmp_data["unreachable_pp"]
        unr_cmp = f"`{unr['baseline']:.2f}%` → `{unr['delta']:+.2f} pp` [`{unr['ci_low']:+.2f}`, `{unr['ci_high']:+.2f}`] ({unr['verdict']})"
        cn_c = cmp_data.get("cn_hijack_pp")
        cn_cmp = f"`{cn_c['baseline']:.2f}%` → `{cn_c['delta']:+.2f} pp` ({cn_c['verdict']})" if cn_c else "-"
        t1 = cmp_data["one_shot_top1_pp"]
        t1_cmp = f"`{t1['baseline']:.2f}%` → `{t1['delta']:+.2f} pp` [`{t1['ci_low']:+.2f}`, `{t1['ci_high']:+.2f}`]"
    else:
        ea_cmp = unr_cmp = cn_cmp = t1_cmp = "-"

    ucb_str = f"{s['cn_hijack_ucb95'] * 100:.2f}%" if s["cn_hijack_ucb95"] is not None else "N/A"
    lines.extend([
        f"| **EA/100c** (primary, lower better) | **{s['ea_per_100c']:.2f}** | {ea_cmp} |",
        f"| Guardrail: CN-Hijack | {s['cn_hijack_fp']}/{s['cn_targets']} (`{s['cn_hijack_rate']*100:.2f}%`, UCB95 `{ucb_str}`) | {cn_cmp} |",
        f"| Guardrail: Unreachable | {s['outcome_counts']['unreachable']}/{s['clauses']} (`{s['unreachable_rate']*100:.2f}%`) | {unr_cmp} |",
        f"| Diag: One-Shot Top-1 | {s['outcome_counts']['one_shot_top1']}/{s['clauses']} (`{s['one_shot_top1_rate']*100:.2f}%`) | {t1_cmp} |",
        "",
        (
            f"Outcomes ({s['documents']} docs, {s['clauses']} clauses, {s['target_chars']} chars): "
            + ", ".join(f"`{k}`={s['outcome_counts'][k]}" for k in OUTCOME_ORDER)
            + f", `norm_fixes`={s['normalization_fix_clauses']} | "
            + f"decodes={s['decodes']} ({s['mean_decodes_per_clause']:.2f}/clause, P50={s['decode_p50_ms']:.2f}ms, P95={s['decode_p95_ms']:.2f}ms)"
        ),
    ])

    if report["checks"]:
        lines.extend(["", "## Checks", "", "| Check | Rule | Actual | Status |", "|---|---|---|---|"])
        for c in report["checks"]:
            lines.append(f"| {c['name']} | {c['rule']} | {c['actual']} | **{'PASS' if c['passed'] else 'FAIL'}** |")

    lines.extend([
        "",
        "## Diagnostic Slices (not gated)",
        "",
        "| Slice | Docs | Clauses | EA/100c | Top-1 | Unreachable | CN-Hijack |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, sl in s["slices"].items():
        lines.append(
            f"| `{name}` | {sl['documents']} | {sl['clauses']} | {sl['ea_per_100c']:.2f} | "
            f"{sl['one_shot_top1_rate']*100:.1f}% | {sl['unreachable_rate']*100:.1f}% | {sl['cn_hijack_fp']}/{sl['cn_targets']} |"
        )

    strat = s.get("stratified_slices") or {}
    strat_deltas = (cmp_data or {}).get("stratified_deltas") or {}
    if strat:
        lines.extend([
            "",
            "## Stratified English Slices (OOV / Multiword / Stopwords, not gated)",
            "",
            "| Stratum | Docs | Clauses | EA/100c | Δ EA | Top-1 | First-Page | Unreachable |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, sl in strat.items():
            d_info = strat_deltas.get(name)
            delta_str = f"`{d_info['delta_ea_per_100c']:+.2f}`" if d_info else "-"
            lines.append(
                f"| `{name}` | {sl['documents']} | {sl['clauses']} | {sl['ea_per_100c']:.2f} | "
                f"{delta_str} | {sl['one_shot_top1_rate']*100:.1f}% | "
                f"{sl['first_page_rate']*100:.1f}% | {sl['unreachable_rate']*100:.1f}% |"
            )

    diag_slices = report.get("diagnostics_slices")
    if isinstance(diag_slices, dict) and diag_slices:
        lines.extend(["", "## Diagnostics (not gated)", ""])
        stream = diag_slices.get("streaming")
        if isinstance(stream, dict):
            if stream.get("skipped"):
                lines.append(f"- **Streaming**: skipped ({stream.get('reason', 'n/a')})")
            else:
                lines.extend([
                    "### Streaming (single-process, rank-1 jitter & per-keystroke latency)",
                    "",
                    "| Cases | Keystrokes | Flicker Rate | Harmful Flicker | Stability | Even→Odd | Monotonicity | P50 (ms) | P95 (ms) | P99 (ms) | Wall (s) |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    (
                        f"| {stream.get('total_cases', 0)} | {stream.get('total_keystrokes', 0)} | "
                        f"{stream.get('flicker_rate', 0.0)*100:.2f}% | "
                        f"{stream.get('harmful_flicker_rate', 0.0)*100:.2f}% | "
                        f"{stream.get('prefix_stability', 0.0)*100:.2f}% | "
                        f"{stream.get('even_to_odd_stability', 0.0)*100:.2f}% | "
                        f"{stream.get('candidate_monotonicity', 0.0)*100:.2f}% | "
                        f"{stream.get('keystroke_p50_ms', 0.0):.3f} | "
                        f"{stream.get('keystroke_p95_ms', 0.0):.3f} | "
                        f"{stream.get('keystroke_p99_ms', 0.0):.3f} | "
                        f"{stream.get('wall_seconds', 0.0):.2f} |"
                    ),
                ])
        fluency = diag_slices.get("fluency")
        if isinstance(fluency, dict):
            if lines and lines[-1] != "":
                lines.append("")
            if fluency.get("skipped"):
                lines.append(f"- **Fluency (typo tolerance)**: skipped ({fluency.get('reason', 'n/a')})")
            else:
                lines.extend([
                    "### Fluency / Typo-Tolerance (replay, not gated)",
                    "",
                    "| Clauses | EA/100c | One-Shot Top-1 | First-Page | Unreachable | CN-Hijack | Wall (s) |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                    (
                        f"| {fluency.get('clauses', 0)} | {fluency.get('ea_per_100c', 0.0):.2f} | "
                        f"{fluency.get('one_shot_top1_rate', 0.0)*100:.1f}% | "
                        f"{fluency.get('first_page_rate', 0.0)*100:.1f}% | "
                        f"{fluency.get('unreachable_rate', 0.0)*100:.1f}% | "
                        f"{fluency.get('cn_hijack_fp', 0)}/{fluency.get('cn_targets', 0)} | "
                        f"{fluency.get('wall_seconds', 0.0):.2f} |"
                    ),
                ])
                cats = fluency.get("categories") or {}
                if cats:
                    lines.extend([
                        "",
                        "| Category | Clauses | EA/100c | Top-1 | Unreachable |",
                        "|---|---:|---:|---:|---:|",
                    ])
                    for cat, m in sorted(cats.items()):
                        lines.append(
                            f"| `{cat}` | {m['clauses']} | {m['ea_per_100c']:.2f} | "
                            f"{m['one_shot_top1_rate']*100:.1f}% | {m['unreachable_rate']*100:.1f}% |"
                        )

    if cmp_data and (cmp_data["top_improved"] or cmp_data["top_regressed"]):
        lines.extend([
            "",
            f"## Top Clause Movers ({cmp_data['improved_clauses']} improved, {cmp_data['regressed_clauses']} regressed)",
            "",
            "| Dir | Doc | Slice | Δ EA | Outcome | Expected | Top-1 (base → cur) |",
            "|---|---|---|---:|---|---|---|",
        ])
        for tag, items in (("↓", cmp_data["top_improved"]), ("↑", cmp_data["top_regressed"])):
            for m in items:
                exp = (m.get("expected") or "").replace("|", "\\|")
                t1_pair = f"{m.get('baseline_top1') or '-'} → {m.get('current_top1') or '-'}".replace("|", "\\|")
                lines.append(
                    f"| {tag} | `{m['doc_id']}#{m['clause_index']}` | `{m['slice']}` | "
                    f"`{m['delta_extra_actions']:+d}` ({m['baseline_extra']}→{m['current_extra']}) | "
                    f"`{m['baseline_outcome']}`→`{m['current_outcome']}` | {exp} | {t1_pair} |"
                )

    return "\n".join(lines) + "\n"
