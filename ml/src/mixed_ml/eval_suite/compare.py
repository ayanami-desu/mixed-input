"""Baseline JSON comparison and Markdown delta table renderer for eval_suite."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .gates import _streaming_latency_ms, evaluate_regression_gates
from .models import LANGUAGE_SLICE_ORDER, esc_md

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


def _append_language_slice_deltas(
    target_rows: List[Dict[str, Any]],
    skipped_gates: List[str],
    metric_label: str,
    b_langs: Any,
    c_langs: Any,
    *,
    is_paragraph: bool = False,
) -> None:
    if isinstance(c_langs, dict) and c_langs and not (isinstance(b_langs, dict) and b_langs):
        skipped_gates.append(f"{metric_label}: baseline lacks `by_language`")
        return
    if not (isinstance(b_langs, dict) and isinstance(c_langs, dict) and b_langs and c_langs):
        return
    total_key = "sentences" if is_paragraph else "total"
    top1_key = "real_top1" if is_paragraph else "top1"
    cer_key = "real_cer" if is_paragraph else "cer"
    kspc_key = "real_kspc" if is_paragraph else "kspc"
    for lang in LANGUAGE_SLICE_ORDER:
        b_sl = b_langs.get(lang)
        c_sl = c_langs.get(lang)
        if not isinstance(b_sl, dict) or not isinstance(c_sl, dict):
            continue
        bt = int(b_sl.get(total_key) or 0)
        ct = int(c_sl.get(total_key) or 0)
        if bt <= 0 or ct <= 0:
            continue
        target_rows.append({
            "metric": metric_label,
            "language": lang,
            "n": (bt, ct),
            "top1": (_pct(b_sl.get(top1_key), bt), _pct(c_sl.get(top1_key), ct)),
            "cer": (b_sl.get(cer_key), c_sl.get(cer_key)),
            "kspc": (b_sl.get(kspc_key), c_sl.get(kspc_key)),
        })


def build_comparison(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    baseline_label: str,
) -> Dict[str, Any]:
    """Compare overlapping metrics between baseline and current JSON scorecard payloads."""
    rows: List[Dict[str, Any]] = []
    language_slice_rows: List[Dict[str, Any]] = []
    skipped_gates: List[str] = []

    # 1. Static datasets (Dim 1)
    base_static = baseline.get("static") or {}
    curr_static = current.get("static") or {}
    action_cost_rows: List[Dict[str, Any]] = []
    for ds_name in curr_static.keys():
        b_m = _extract_primary_variant(base_static.get(ds_name))
        c_m = _extract_primary_variant(curr_static.get(ds_name))
        if not b_m or not c_m:
            continue
        label = f"Dim 1 · `{ds_name}`"
        rows.append({
            "metric": label,
            "top1": (_pct(b_m.get("top1"), b_m.get("total")), _pct(c_m.get("top1"), c_m.get("total"))),
            "ci_top1": (
                _pct(b_m.get("case_insensitive_top1"), b_m.get("total")),
                _pct(c_m.get("case_insensitive_top1"), c_m.get("total")),
            ),
            "cer": (b_m.get("cer"), c_m.get("cer")),
            "kspc": (b_m.get("kspc"), c_m.get("kspc")),
            "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
            "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
        })
        _append_language_slice_deltas(
            language_slice_rows, skipped_gates, label, b_m.get("by_language"), c_m.get("by_language")
        )
        if any(
            k in b_m and k in c_m and b_m.get(k) is not None and c_m.get(k) is not None
            for k in ("first_page_success_rate", "mean_extra_actions", "catastrophic_error_rate")
        ):
            action_cost_rows.append({
                "metric": label,
                "first_page": (b_m.get("first_page_success_rate"), c_m.get("first_page_success_rate")),
                "r2": (b_m.get("reachable_at_2"), c_m.get("reachable_at_2")),
                "r3": (b_m.get("reachable_at_3"), c_m.get("reachable_at_3")),
                "extra_actions": (b_m.get("mean_extra_actions"), c_m.get("mean_extra_actions")),
                "catastrophic": (b_m.get("catastrophic_error_rate"), c_m.get("catastrophic_error_rate")),
            })

    # 1b. Fluency (Dim 3)
    b_fl = _extract_primary_variant(baseline.get("fluency"))
    c_fl = _extract_primary_variant(current.get("fluency"))
    if b_fl and c_fl:
        fl_label = "Dim 3 · `benchmark_fluency_v2`"
        rows.append({
            "metric": fl_label,
            "top1": (_pct(b_fl.get("top1"), b_fl.get("total")), _pct(c_fl.get("top1"), c_fl.get("total"))),
            "ci_top1": (
                _pct(b_fl.get("case_insensitive_top1"), b_fl.get("total")),
                _pct(c_fl.get("case_insensitive_top1"), c_fl.get("total")),
            ),
            "cer": (b_fl.get("cer"), c_fl.get("cer")),
            "kspc": (b_fl.get("kspc"), c_fl.get("kspc")),
            "p50_ms": (b_fl.get("p50_ms"), c_fl.get("p50_ms")),
            "p95_ms": (b_fl.get("p95_ms"), c_fl.get("p95_ms")),
        })
        _append_language_slice_deltas(
            language_slice_rows, skipped_gates, fl_label, b_fl.get("by_language"), c_fl.get("by_language")
        )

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
            "kspc": (b_s.get("kspc"), c_s.get("kspc")),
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
                "kspc": (None, None),
                "p50_ms": (None, None),
                "p95_ms": (None, None),
            })
        b_rate = float(b_sess["pass_rate"]) * 100.0 if b_sess.get("pass_rate") is not None else None
        c_rate = float(c_sess["pass_rate"]) * 100.0 if c_sess.get("pass_rate") is not None else None
        rows.append({
            "metric": "Dim 4 · Sessions (Legacy)",
            "top1": (b_rate, c_rate),
            "ci_top1": (None, None),
            "cer": (None, None),
            "kspc": (None, None),
            "p50_ms": (None, None),
            "p95_ms": (None, None),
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
            "kspc": (None, None),
            "p50_ms": (None, None),
            "p95_ms": (None, None),
        })

    # 4. Sealed OOD (Dim 6)
    b_ood = _extract_primary_variant((baseline.get("sealed_ood") or {}).get("overall"))
    c_ood = _extract_primary_variant((current.get("sealed_ood") or {}).get("overall"))
    if b_ood and c_ood:
        ood_label = "Dim 6 · `benchmark_sealed_ood`"
        rows.append({
            "metric": ood_label,
            "top1": (_pct(b_ood.get("top1"), b_ood.get("total")), _pct(c_ood.get("top1"), c_ood.get("total"))),
            "ci_top1": (
                _pct(b_ood.get("case_insensitive_top1"), b_ood.get("total")),
                _pct(c_ood.get("case_insensitive_top1"), c_ood.get("total")),
            ),
            "cer": (b_ood.get("cer"), c_ood.get("cer")),
            "kspc": (b_ood.get("kspc"), c_ood.get("kspc")),
            "p50_ms": (b_ood.get("p50_ms"), c_ood.get("p50_ms")),
            "p95_ms": (b_ood.get("p95_ms"), c_ood.get("p95_ms")),
        })
        _append_language_slice_deltas(
            language_slice_rows, skipped_gates, ood_label, b_ood.get("by_language"), c_ood.get("by_language")
        )
    elif c_ood and not b_ood:
        skipped_gates.append("Dim 6 (`sealed_ood`): baseline lacks `sealed_ood` summary")

    # 5. Wild-Noisy (Dim 7)
    b_wn_slices = (baseline.get("wild_noisy") or {}).get("slices") or {}
    c_wn_slices = (current.get("wild_noisy") or {}).get("slices") or {}
    if isinstance(c_wn_slices, dict) and c_wn_slices and not (isinstance(b_wn_slices, dict) and b_wn_slices):
        skipped_gates.append("Dim 7 (`wild_noisy`): baseline lacks `wild_noisy` summary")
    for skey in ("noisy", "clean", "overall"):
        b_wn = b_wn_slices.get(skey) if isinstance(b_wn_slices, dict) else None
        c_wn = c_wn_slices.get(skey) if isinstance(c_wn_slices, dict) else None
        if isinstance(b_wn, dict) and isinstance(c_wn, dict):
            wn_label = f"Dim 7 · `wild_noisy` ({skey})"
            rows.append({
                "metric": wn_label,
                "top1": (_pct(b_wn.get("full_top1"), b_wn.get("total")), _pct(c_wn.get("full_top1"), c_wn.get("total"))),
                "ci_top1": (None, None),
                "cer": (b_wn.get("full_cer"), c_wn.get("full_cer")),
                "kspc": (b_wn.get("full_kspc"), c_wn.get("full_kspc")),
                "p50_ms": (None, None),
                "p95_ms": (None, None),
            })
            _append_language_slice_deltas(
                language_slice_rows, skipped_gates, wn_label, b_wn.get("by_language"), c_wn.get("by_language")
            )

    # 6. Paragraphs (Dim 8)
    b_para = baseline.get("paragraph")
    c_para = current.get("paragraph")
    if isinstance(b_para, dict) and isinstance(c_para, dict):
        para_label = "Dim 8 · `benchmark_paragraphs` (real)"
        rows.append({
            "metric": para_label,
            "top1": (
                _pct(b_para.get("real_top1"), b_para.get("total_sentences")),
                _pct(c_para.get("real_top1"), c_para.get("total_sentences")),
            ),
            "ci_top1": (
                _pct(b_para.get("real_ci_top1"), b_para.get("total_sentences")),
                _pct(c_para.get("real_ci_top1"), c_para.get("total_sentences")),
            ),
            "cer": (b_para.get("real_cer"), c_para.get("real_cer")),
            "kspc": (b_para.get("real_kspc"), c_para.get("real_kspc")),
            "p50_ms": (b_para.get("p50_ms"), c_para.get("p50_ms")),
            "p95_ms": (b_para.get("p95_ms"), c_para.get("p95_ms")),
        })
        if c_para.get("real_kspc") is not None and b_para.get("real_kspc") is None:
            skipped_gates.append("Dim 8 (`paragraph`): baseline lacks `real_kspc`")
        _append_language_slice_deltas(
            language_slice_rows,
            skipped_gates,
            para_label,
            b_para.get("by_language"),
            c_para.get("by_language"),
            is_paragraph=True,
        )
    elif isinstance(c_para, dict) and not isinstance(b_para, dict):
        skipped_gates.append("Dim 8 (`paragraph`): baseline lacks `paragraph` summary")

    # 7. External CS (Dim 9)
    b_ext = (baseline.get("external_cs") or {}).get("results") or {}
    c_ext = (current.get("external_cs") or {}).get("results") or {}
    if c_ext and not b_ext:
        skipped_gates.append("Dim 9 (`external_cs`): baseline lacks `external_cs` summary")
    for slice_name in c_ext.keys():
        b_m = _extract_primary_variant(b_ext.get(slice_name))
        c_m = _extract_primary_variant(c_ext.get(slice_name))
        if not b_m or not c_m:
            continue
        ext_label = f"Dim 9 · `{slice_name}`"
        rows.append({
            "metric": ext_label,
            "top1": (_pct(b_m.get("top1"), b_m.get("total")), _pct(c_m.get("top1"), c_m.get("total"))),
            "ci_top1": (
                _pct(b_m.get("case_insensitive_top1"), b_m.get("total")),
                _pct(c_m.get("case_insensitive_top1"), c_m.get("total")),
            ),
            "cer": (b_m.get("cer"), c_m.get("cer")),
            "kspc": (b_m.get("kspc"), c_m.get("kspc")),
            "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
            "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
        })
        _append_language_slice_deltas(
            language_slice_rows, skipped_gates, ext_label, b_m.get("by_language"), c_m.get("by_language")
        )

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

    reg_gates = evaluate_regression_gates(baseline, current)
    reg_checks = [
        {
            "name": g.name,
            "rule": g.rule,
            "actual": g.actual,
            "passed": g.passed,
            "level": g.level,
        }
        for g in reg_gates
    ]
    review_required = any(not g.passed for g in reg_gates)

    return {
        "baseline": baseline_label,
        "rows": rows,
        "language_slice_rows": language_slice_rows,
        "action_cost_rows": action_cost_rows,
        "stability_rows": stability_rows,
        "regression_checks": reg_checks,
        "skipped_gates": skipped_gates,
        "review_required": review_required,
        "fingerprint_diffs": fingerprint_diffs,
        "case_diffs": case_diffs,
    }


def render_comparison_markdown(comparison: Optional[Dict[str, Any]]) -> List[str]:
    if not comparison or (not comparison.get("rows") and not comparison.get("regression_checks")):
        return []
    lines: List[str] = [
        f"## Delta Comparison vs Baseline (`{comparison['baseline']}`)",
        "",
    ]
    if comparison.get("review_required"):
        lines.append(
            "> **REVIEW REQUIRED**: One or more Tier-2 Quality / Tier-3 Performance relative regression checks failed against baseline."
        )
        lines.append("")
    fp_diffs = comparison.get("fingerprint_diffs") or []
    if fp_diffs:
        lines.append("> **Environment / Asset Changes Detected**: " + "; ".join(fp_diffs))
        lines.append("")

    reg_checks = comparison.get("regression_checks") or []
    if reg_checks:
        lines.extend([
            "### Tier-2 Quality & Tier-3 Performance Regression Gates",
            "",
            "| Check | Budget | Actual | Status |",
            "|---|---|---|---|",
        ])
        for rc in reg_checks:
            status = "**PASS**" if rc.get("passed") else "**REVIEW REQUIRED**"
            lines.append(f"| {rc['name']} | `{rc['rule']}` | {esc_md(str(rc['actual']))} | {status} |")
        lines.append("")

    skipped_gates = comparison.get("skipped_gates") or []
    if skipped_gates:
        lines.append(
            "> **Skipped Backward-Compat Checks**: " + "; ".join(skipped_gates)
        )
        lines.append("")

    if comparison.get("rows"):
        lines.extend([
            "| Slice | Top-1 / Pass / Stability | CI-Top1 | CER | KSPC | P50 | P95 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in comparison["rows"]:
            t1 = _fmt_pct_delta(*r["top1"])
            ci1 = _fmt_pct_delta(*r["ci_top1"])
            cer = _fmt_cer_delta(*r["cer"])
            kspc = _fmt_float_delta(*(r.get("kspc") or (None, None)), decimals=3)
            p50 = _fmt_ms_delta(*r["p50_ms"])
            p95 = _fmt_ms_delta(*r["p95_ms"])
            lines.append(f"| {r['metric']} | {t1} | {ci1} | {cer} | {kspc} | {p50} | {p95} |")
        lines.append("")

    lang_rows = comparison.get("language_slice_rows") or []
    if lang_rows:
        lines.extend([
            "### Language-Slice Delta",
            "",
            "| Slice | Language | N | Top-1 | CER | KSPC |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for r in lang_rows:
            bn, cn = r["n"]
            n_str = f"{cn}" if bn == cn else f"{bn} → {cn}"
            lines.append(
                f"| {r['metric']} | `{r['language']}` | {n_str} "
                f"| {_fmt_pct_delta(*r['top1'])} "
                f"| {_fmt_cer_delta(*r['cer'])} "
                f"| {_fmt_float_delta(*r['kspc'], decimals=3)} |"
            )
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
    return lines
