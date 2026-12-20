"""Baseline JSON comparison and Markdown delta table renderer for eval_suite."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .gates import _streaming_latency_ms, evaluate_regression_gates
from .models import esc_md

PRIMARY_SYS = "MixedInput (Full)"


def _pct(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or not den:
        return None
    return float(num) * 100.0 / float(den)


def _fmt_pct_delta(base: Optional[float], curr: Optional[float], *, unit: str = "pp") -> str:
    if base is None or curr is None:
        return "-"
    delta = curr - base
    return f"{base:.1f}% → {curr:.1f}% (`{delta:+.1f} {unit}`)"


def _fmt_cer_delta(base: Optional[float], curr: Optional[float]) -> str:
    if base is None or curr is None:
        return "-"
    b_pct = base * 100.0
    c_pct = curr * 100.0
    delta = c_pct - b_pct
    return f"{b_pct:.2f}% → {c_pct:.2f}% (`{delta:+.2f} pp`)"


def _fmt_float_delta(base: Optional[float], curr: Optional[float], *, decimals: int = 3) -> str:
    if base is None or curr is None:
        return "-"
    delta = curr - base
    return f"{base:.{decimals}f} → {curr:.{decimals}f} (`{delta:+.{decimals}f}`)"


def _fmt_rate_pct_delta(base: Optional[float], curr: Optional[float]) -> str:
    if base is None or curr is None:
        return "-"
    return _fmt_pct_delta(float(base) * 100.0, float(curr) * 100.0)


def _fmt_ms_delta(base: Optional[float], curr: Optional[float]) -> str:
    if base is None or curr is None:
        return "-"
    delta = curr - base
    return f"{base:.2f} → {curr:.2f} ms (`{delta:+.2f} ms`)"


from .gates import pick_primary_variant as _extract_primary_variant


def build_comparison(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    baseline_label: str,
) -> Dict[str, Any]:
    """Compare overlapping metrics between baseline and current JSON scorecard payloads."""
    rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    # 1. Static datasets (Dim 1)
    base_static = baseline.get("static") or {}
    curr_static = current.get("static") or {}
    action_cost_rows: List[Dict[str, Any]] = []
    for ds_name in curr_static.keys():
        b_m = _extract_primary_variant(base_static.get(ds_name))
        c_m = _extract_primary_variant(curr_static.get(ds_name))
        if not b_m or not c_m:
            continue
        rows.append({
            "metric": f"Dim 1 · `{ds_name}`",
            "top1": (_pct(b_m.get("top1"), b_m.get("total")), _pct(c_m.get("top1"), c_m.get("total"))),
            "ci_top1": (
                _pct(b_m.get("case_insensitive_top1"), b_m.get("total")),
                _pct(c_m.get("case_insensitive_top1"), c_m.get("total")),
            ),
            "cer": (b_m.get("cer"), c_m.get("cer")),
        })
        if not (b_m.get("instrumentation_active") or c_m.get("instrumentation_active")):
            if (b_m.get("p50_ms") is not None and c_m.get("p50_ms") is not None) or (
                b_m.get("p95_ms") is not None and c_m.get("p95_ms") is not None
            ):
                runtime_rows.append({
                    "metric": f"Dim 1 · `{ds_name}`",
                    "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
                    "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
                })
        if any(
            k in b_m and k in c_m and b_m.get(k) is not None and c_m.get(k) is not None
            for k in ("first_page_success_rate", "mean_extra_actions", "catastrophic_error_rate")
        ):
            action_cost_rows.append({
                "metric": f"Dim 1 · `{ds_name}`",
                "first_page": (b_m.get("first_page_success_rate"), c_m.get("first_page_success_rate")),
                "r2": (b_m.get("reachable_at_2"), c_m.get("reachable_at_2")),
                "r3": (b_m.get("reachable_at_3"), c_m.get("reachable_at_3")),
                "extra_actions": (b_m.get("mean_extra_actions"), c_m.get("mean_extra_actions")),
                "catastrophic": (b_m.get("catastrophic_error_rate"), c_m.get("catastrophic_error_rate")),
            })

    # 2. Streaming (Dim 2)
    stability_rows: List[Dict[str, Any]] = []
    for key, label in (("streaming", "Dim 2 · Heldout Streaming"), ("streaming_wild", "Dim 2 · Wild Streaming")):
        b_s = _extract_primary_variant(baseline.get(key))
        c_s = _extract_primary_variant(current.get(key))
        if not b_s or not c_s:
            continue
        bp50, bp95, _ = _streaming_latency_ms(b_s)
        cp50, cp95, _ = _streaming_latency_ms(c_s)
        b_stab = float(b_s["prefix_stability"]) * 100.0 if b_s.get("prefix_stability") is not None else None
        c_stab = float(c_s["prefix_stability"]) * 100.0 if c_s.get("prefix_stability") is not None else None
        rows.append({
            "metric": label,
            "top1": (b_stab, c_stab),
            "top1_note": "stability",
            "ci_top1": (None, None),
            "cer": (None, None),
        })
        runtime_rows.append({
            "metric": label,
            "p50_ms": (bp50, cp50),
            "p95_ms": (bp95, cp95),
        })
        if (
            b_s.get("harmful_flicker_rate") is not None
            and c_s.get("harmful_flicker_rate") is not None
        ):
            stability_rows.append({
                "metric": label,
                "harmful_flicker": (b_s.get("harmful_flicker_rate"), c_s.get("harmful_flicker_rate")),
                "dist_weighted_flicker": (b_s.get("distance_weighted_flicker"), c_s.get("distance_weighted_flicker")),
                "e2c": (b_s.get("error_to_correct"), c_s.get("error_to_correct")),
            })

    # 3. Sessions & Formatting (Dim 4 / Dim 5)
    b_sess = baseline.get("session")
    c_sess = current.get("session")
    if isinstance(b_sess, dict) and isinstance(c_sess, dict):
        if "effective_learning_pass_rate" in b_sess and "effective_learning_pass_rate" in c_sess:
            rows.append({
                "metric": "Dim 4 · Sessions (Effective Learning)",
                "top1": (
                    float(b_sess["effective_learning_pass_rate"]) * 100.0,
                    float(c_sess["effective_learning_pass_rate"]) * 100.0,
                ),
                "ci_top1": (None, None),
                "cer": (None, None),
            })
        b_rate = float(b_sess["pass_rate"]) * 100.0 if b_sess.get("pass_rate") is not None else None
        c_rate = float(c_sess["pass_rate"]) * 100.0 if c_sess.get("pass_rate") is not None else None
        rows.append({
            "metric": "Dim 4 · Sessions (Legacy)",
            "top1": (b_rate, c_rate),
            "ci_top1": (None, None),
            "cer": (None, None),
        })

    b_fmt = baseline.get("formatting")
    c_fmt = current.get("formatting")
    if isinstance(b_fmt, dict) and isinstance(c_fmt, dict):
        b_rate = float(b_fmt["pass_rate"]) * 100.0 if b_fmt.get("pass_rate") is not None else None
        c_rate = float(c_fmt["pass_rate"]) * 100.0 if c_fmt.get("pass_rate") is not None else None
        rows.append({
            "metric": "Dim 5 · Formatting",
            "top1": (b_rate, c_rate),
            "ci_top1": (None, None),
            "cer": (None, None),
        })

    # 4. Sealed OOD (Dim 6)
    b_ood = _extract_primary_variant((baseline.get("sealed_ood") or {}).get("overall"))
    c_ood = _extract_primary_variant((current.get("sealed_ood") or {}).get("overall"))
    if b_ood and c_ood:
        rows.append({
            "metric": "Dim 6 · `benchmark_sealed_ood`",
            "top1": (_pct(b_ood.get("top1"), b_ood.get("total")), _pct(c_ood.get("top1"), c_ood.get("total"))),
            "ci_top1": (
                _pct(b_ood.get("case_insensitive_top1"), b_ood.get("total")),
                _pct(c_ood.get("case_insensitive_top1"), c_ood.get("total")),
            ),
            "cer": (b_ood.get("cer"), c_ood.get("cer")),
        })
        if not (b_ood.get("instrumentation_active") or c_ood.get("instrumentation_active")):
            if (b_ood.get("p50_ms") is not None and c_ood.get("p50_ms") is not None) or (
                b_ood.get("p95_ms") is not None and c_ood.get("p95_ms") is not None
            ):
                runtime_rows.append({
                    "metric": "Dim 6 · `benchmark_sealed_ood`",
                    "p50_ms": (b_ood.get("p50_ms"), c_ood.get("p50_ms")),
                    "p95_ms": (b_ood.get("p95_ms"), c_ood.get("p95_ms")),
                })

    # 5. Wild-Noisy (Dim 7)
    b_wn = ((baseline.get("wild_noisy") or {}).get("slices") or {}).get("noisy")
    c_wn = ((current.get("wild_noisy") or {}).get("slices") or {}).get("noisy")
    if isinstance(b_wn, dict) and isinstance(c_wn, dict):
        rows.append({
            "metric": "Dim 7 · `wild_noisy` (noisy)",
            "top1": (_pct(b_wn.get("full_top1"), b_wn.get("total")), _pct(c_wn.get("full_top1"), c_wn.get("total"))),
            "ci_top1": (None, None),
            "cer": (b_wn.get("full_cer"), c_wn.get("full_cer")),
        })

    # 6. Paragraphs (Dim 8)
    b_para = baseline.get("paragraph")
    c_para = current.get("paragraph")
    if isinstance(b_para, dict) and isinstance(c_para, dict):
        rows.append({
            "metric": "Dim 8 · `benchmark_paragraphs` (real)",
            "top1": (
                _pct(b_para.get("real_top1"), b_para.get("total_sentences")),
                _pct(c_para.get("real_top1"), c_para.get("total_sentences")),
            ),
            "ci_top1": (
                _pct(b_para.get("real_ci_top1"), b_para.get("total_sentences")),
                _pct(c_para.get("real_ci_top1"), c_para.get("total_sentences")),
            ),
            "cer": (b_para.get("real_cer"), c_para.get("real_cer")),
        })
        if (b_para.get("p50_ms") is not None and c_para.get("p50_ms") is not None) or (
            b_para.get("p95_ms") is not None and c_para.get("p95_ms") is not None
        ):
            runtime_rows.append({
                "metric": "Dim 8 · `benchmark_paragraphs` (real)",
                "p50_ms": (b_para.get("p50_ms"), c_para.get("p50_ms")),
                "p95_ms": (b_para.get("p95_ms"), c_para.get("p95_ms")),
            })

    # 7. External CS (Dim 9)
    b_ext = (baseline.get("external_cs") or {}).get("results") or {}
    c_ext = (current.get("external_cs") or {}).get("results") or {}
    for slice_name in c_ext.keys():
        b_m = _extract_primary_variant(b_ext.get(slice_name))
        c_m = _extract_primary_variant(c_ext.get(slice_name))
        if not b_m or not c_m:
            continue
        rows.append({
            "metric": f"Dim 9 · `{slice_name}`",
            "top1": (_pct(b_m.get("top1"), b_m.get("total")), _pct(c_m.get("top1"), c_m.get("total"))),
            "ci_top1": (
                _pct(b_m.get("case_insensitive_top1"), b_m.get("total")),
                _pct(c_m.get("case_insensitive_top1"), c_m.get("total")),
            ),
            "cer": (b_m.get("cer"), c_m.get("cer")),
        })
        if not (b_m.get("instrumentation_active") or c_m.get("instrumentation_active")):
            if (b_m.get("p50_ms") is not None and c_m.get("p50_ms") is not None) or (
                b_m.get("p95_ms") is not None and c_m.get("p95_ms") is not None
            ):
                runtime_rows.append({
                    "metric": f"Dim 9 · `{slice_name}`",
                    "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
                    "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
                })

    # 8. Fingerprint / Asset drift checks
    fingerprint_diffs: List[str] = []
    b_fp = baseline.get("fingerprint")
    c_fp = current.get("fingerprint")
    if isinstance(b_fp, dict) and isinstance(c_fp, dict):
        if b_fp.get("git_commit") != c_fp.get("git_commit"):
            fingerprint_diffs.append(
                f"git_commit: `{(b_fp.get('git_commit') or 'N/A')[:10]}` → `{(c_fp.get('git_commit') or 'N/A')[:10]}`"
            )
        b_assets = b_fp.get("assets") or {}
        c_assets = c_fp.get("assets") or {}
        for asset_key in sorted(set(b_assets.keys()) | set(c_assets.keys())):
            bh = (b_assets.get(asset_key) or {}).get("sha256")
            ch = (c_assets.get(asset_key) or {}).get("sha256")
            if bh != ch:
                fingerprint_diffs.append(
                    f"asset `{asset_key}`: `{(bh or 'missing')[:12]}` → `{(ch or 'missing')[:12]}`"
                )
        b_cfg = b_fp.get("config") or {}
        c_cfg = c_fp.get("config") or {}
        for cfg_key in ("stream_limit", "noise_mode", "neural_enabled", "strict_assets", "sealed_clean_env"):
            if b_cfg.get(cfg_key) != c_cfg.get(cfg_key):
                fingerprint_diffs.append(f"config `{cfg_key}`: `{b_cfg.get(cfg_key)}` → `{c_cfg.get(cfg_key)}`")

    # 9. Per-case regression diff (non-sealed static datasets only)
    case_diffs: Dict[str, Any] = {}
    b_cases_all = baseline.get("case_outcomes") or {}
    c_cases_all = current.get("case_outcomes") or {}
    if isinstance(b_cases_all, dict) and isinstance(c_cases_all, dict):
        for ds_name, c_map in c_cases_all.items():
            b_map = b_cases_all.get(ds_name)
            if not isinstance(b_map, dict) or not isinstance(c_map, dict):
                continue
            improved: List[Dict[str, Any]] = []
            regressed: List[Dict[str, Any]] = []
            for cid in sorted(set(b_map.keys()) & set(c_map.keys())):
                br = b_map[cid]
                cr = c_map[cid]
                b_ok = bool(br.get("exact", False))
                c_ok = bool(cr.get("exact", False))
                if not b_ok and c_ok:
                    improved.append({
                        "id": cid,
                        "expected": cr.get("expected", ""),
                        "baseline": br.get("predicted", ""),
                        "current": cr.get("predicted", ""),
                    })
                elif b_ok and not c_ok:
                    regressed.append({
                        "id": cid,
                        "expected": cr.get("expected", ""),
                        "baseline": br.get("predicted", ""),
                        "current": cr.get("predicted", ""),
                    })
            if improved or regressed:
                case_diffs[ds_name] = {
                    "improved_count": len(improved),
                    "regressed_count": len(regressed),
                    "improved": improved[:15],
                    "regressed": regressed[:15],
                }

    accuracy_reg_gates, runtime_reg_gates = evaluate_regression_gates(baseline, current)
    accuracy_reg_checks = [
        {
            "name": g.name,
            "rule": g.rule,
            "actual": g.actual,
            "passed": g.passed,
            "level": g.level,
        }
        for g in accuracy_reg_gates
    ]
    runtime_reg_checks = [
        {
            "name": g.name,
            "rule": g.rule,
            "actual": g.actual,
            "passed": g.passed,
            "level": g.level,
        }
        for g in runtime_reg_gates
    ]
    accuracy_review_required = any(not g.passed for g in accuracy_reg_gates)
    runtime_review_required = any(not g.passed for g in runtime_reg_gates)

    return {
        "baseline": baseline_label,
        "rows": rows,
        "runtime_rows": runtime_rows,
        "action_cost_rows": action_cost_rows,
        "stability_rows": stability_rows,
        "accuracy_regression_checks": accuracy_reg_checks,
        "runtime_regression_checks": runtime_reg_checks,
        "regression_checks": accuracy_reg_checks + runtime_reg_checks,
        "accuracy_review_required": accuracy_review_required,
        "runtime_review_required": runtime_review_required,
        "fingerprint_diffs": fingerprint_diffs,
        "case_diffs": case_diffs,
    }


def render_comparison_markdown(comparison: Optional[Dict[str, Any]]) -> List[str]:
    if not comparison or not (
        comparison.get("rows")
        or comparison.get("runtime_rows")
        or comparison.get("accuracy_regression_checks")
        or comparison.get("runtime_regression_checks")
        or comparison.get("regression_checks")
    ):
        return []

    acc_checks = comparison.get("accuracy_regression_checks")
    rt_checks = comparison.get("runtime_regression_checks")
    if acc_checks is None and rt_checks is None:
        all_checks = comparison.get("regression_checks") or []
        acc_checks = [c for c in all_checks if c.get("level") != "tier3_perf"]
        rt_checks = [c for c in all_checks if c.get("level") == "tier3_perf"]
    else:
        acc_checks = acc_checks or []
        rt_checks = rt_checks or []

    if "accuracy_review_required" in comparison:
        acc_review = bool(comparison["accuracy_review_required"])
    else:
        acc_review = any(not c.get("passed", True) for c in acc_checks)

    if "runtime_review_required" in comparison:
        rt_review = bool(comparison["runtime_review_required"])
    else:
        rt_review = any(not c.get("passed", True) for c in rt_checks)

    runtime_rows = comparison.get("runtime_rows")
    if runtime_rows is None:
        runtime_rows = [
            {"metric": r["metric"], "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"]}
            for r in (comparison.get("rows") or [])
            if (
                isinstance(r.get("p50_ms"), (tuple, list))
                and len(r["p50_ms"]) == 2
                and (r["p50_ms"][0] is not None or r["p50_ms"][1] is not None)
            )
            or (
                isinstance(r.get("p95_ms"), (tuple, list))
                and len(r["p95_ms"]) == 2
                and (r["p95_ms"][0] is not None or r["p95_ms"][1] is not None)
            )
        ]

    lines: List[str] = [
        f"## Delta Comparison vs Baseline (`{comparison['baseline']}`)",
        "",
    ]
    if acc_review:
        lines.append(
            "> **ACCURACY REVIEW REQUIRED**: One or more Tier-2 Quality relative regression checks failed against baseline."
        )
        lines.append("")
    if rt_review:
        lines.append(
            "> **RUNTIME NOTICE**: One or more Tier-3 Runtime performance checks shifted beyond budget against baseline (non-blocking for accuracy)."
        )
        lines.append("")
    fp_diffs = comparison.get("fingerprint_diffs") or []
    if fp_diffs:
        lines.append("> **Environment / Asset Changes Detected**: " + "; ".join(fp_diffs))
        lines.append("")

    if acc_checks:
        lines.extend([
            "### Tier-2 Accuracy Regression Gates",
            "",
            "| Check | Budget | Actual | Status |",
            "|---|---|---|---|",
        ])
        for rc in acc_checks:
            status = "**PASS**" if rc.get("passed") else "**ACCURACY REVIEW REQUIRED**"
            lines.append(f"| {rc['name']} | `{rc['rule']}` | {esc_md(str(rc['actual']))} | {status} |")
        lines.append("")

    if comparison.get("rows"):
        lines.extend([
            "### Accuracy Delta",
            "",
            "| Slice | Top-1 / Pass / Stability | CI-Top1 | CER |",
            "|---|---:|---:|---:|",
        ])
        for r in comparison["rows"]:
            t1 = _fmt_pct_delta(*r["top1"])
            ci1 = _fmt_pct_delta(*r["ci_top1"])
            cer = _fmt_cer_delta(*r["cer"])
            lines.append(f"| {r['metric']} | {t1} | {ci1} | {cer} |")
        lines.append("")

    ac_rows = comparison.get("action_cost_rows") or []
    if ac_rows:
        lines.extend([
            "### User Action-Cost Delta",
            "",
            "| Slice | FirstPage@7 | Reachable@2 | Reachable@3 | Mean Extra Actions | Catastrophic Err |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for r in ac_rows:
            lines.append(
                f"| {r['metric']} "
                f"| {_fmt_rate_pct_delta(*r['first_page'])} "
                f"| {_fmt_rate_pct_delta(*r['r2'])} "
                f"| {_fmt_rate_pct_delta(*r['r3'])} "
                f"| {_fmt_float_delta(*r['extra_actions'], decimals=3)} "
                f"| {_fmt_rate_pct_delta(*r['catastrophic'])} |"
            )
        lines.append("")

    stab_rows = comparison.get("stability_rows") or []
    if stab_rows:
        lines.extend([
            "### 4-Class Prefix Stability Delta",
            "",
            "| Slice | Harmful Flicker Rate | Distance-Weighted Flicker | Beneficial Corrections (E→C) |",
            "|---|---:|---:|---:|",
        ])
        for r in stab_rows:
            b_e2c, c_e2c = r["e2c"]
            e2c_str = f"{int(b_e2c)} → {int(c_e2c)} (`{int(c_e2c) - int(b_e2c):+d}`)" if b_e2c is not None and c_e2c is not None else "-"
            lines.append(
                f"| {r['metric']} "
                f"| {_fmt_rate_pct_delta(*r['harmful_flicker'])} "
                f"| {_fmt_float_delta(*r['dist_weighted_flicker'], decimals=4)} "
                f"| {e2c_str} |"
            )
        lines.append("")

    case_diffs = comparison.get("case_diffs") or {}
    if case_diffs:
        lines.extend(["### Per-Case Regression Diff (Non-Sealed Static)", ""])
        for ds_name, diff in case_diffs.items():
            lines.append(
                f"- `{ds_name}`: **+{diff['improved_count']}** improved (`wrong → exact`), "
                f"**-{diff['regressed_count']}** regressed (`exact → wrong`)"
            )
            reg = diff.get("regressed") or []
            if reg:
                lines.extend([
                    "",
                    "| ID | Expected | Baseline | Current (Regressed) |",
                    "|---|---|---|---|",
                ])
                for item in reg[:10]:
                    lines.append(
                        f"| `{item['id']}` | {esc_md(str(item['expected']))} "
                        f"| {esc_md(str(item['baseline']))} | {esc_md(str(item['current']))} |"
                    )
                lines.append("")
        lines.append("")

    if rt_checks:
        lines.extend([
            "### Tier-3 Runtime Performance Notices",
            "",
            "| Check | Budget | Actual | Status |",
            "|---|---|---|---|",
        ])
        for rc in rt_checks:
            status = "**PASS**" if rc.get("passed") else "**RUNTIME NOTICE**"
            lines.append(f"| {rc['name']} | `{rc['rule']}` | {esc_md(str(rc['actual']))} | {status} |")
        lines.append("")

    if runtime_rows:
        lines.extend([
            "### Runtime Latency Delta",
            "",
            "| Slice | P50 | P95 |",
            "|---|---:|---:|",
        ])
        for r in runtime_rows:
            p50 = _fmt_ms_delta(*r["p50_ms"])
            p95 = _fmt_ms_delta(*r["p95_ms"])
            lines.append(f"| {r['metric']} | {p50} | {p95} |")
        lines.append("")

    return lines
