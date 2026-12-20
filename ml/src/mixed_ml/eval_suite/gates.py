"""Dataset coverage summaries and hard-standard red-line gate evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import (
    LANGUAGE_SLICE_ORDER,
    GateResult,
    StaticSystemMetrics,
    clopper_pearson_upper,
    contains_ascii_letter,
)

MIN_SLICE_GATE_SAMPLES = 20
MAX_KSPC_RISE = 0.02
MAX_EXTRA_ACTIONS_RISE = 0.03


def _count_mixed_and_cn(cases: Sequence[Dict[str, Any]], kind: str) -> Tuple[int, int]:
    mixed = 0
    for case in cases:
        if kind == "session":
            has_ascii = any(
                contains_ascii_letter(
                    str(st.get("expect_top1") or st.get("expect_in_top5") or st.get("chosen") or "")
                )
                for st in (case.get("steps") or [])
            )
        elif kind == "formatting":
            sample = (
                str(case.get("preceding") or "")
                + str(case.get("text") or "")
                + str(case.get("candidate") or "")
                + str(case.get("expected") or "")
                + str(case.get("expected_final") or "")
            )
            has_ascii = contains_ascii_letter(sample)
        else:
            has_ascii = contains_ascii_letter(str(case.get("expected", "")))
        if has_ascii:
            mixed += 1
    return mixed, len(cases) - mixed


def build_coverage_entry(
    dataset: str,
    dimension: str,
    cases: Sequence[Dict[str, Any]],
    kind: str = "decoding",
    volume_override: Optional[str] = None,
) -> Dict[str, Any]:
    mixed, pure_cn = _count_mixed_and_cn(cases, kind=kind)
    if volume_override is not None:
        volume = volume_override
    elif kind == "session":
        total_steps = sum(len(c.get("steps") or []) for c in cases)
        volume = f"{total_steps:,} steps"
    elif kind == "formatting":
        total_events = sum(len(c.get("keys") or []) or 1 for c in cases)
        volume = f"{total_events:,} input events"
    else:
        total_ks = sum(len(str(c.get("raw_code", ""))) for c in cases)
        volume = f"{total_ks:,} keystrokes"
    hotwords_meta_cases = sum(1 for c in cases if c.get("hotwords")) if kind == "decoding" else 0
    return {
        "dataset": dataset,
        "dimension": dimension,
        "cases": len(cases),
        "volume": volume,
        "mixed_count": mixed,
        "pure_cn_count": pure_cn,
        "hotwords_metadata_cases": hotwords_meta_cases,
    }


def _streaming_latency_ms(summary: Dict[str, Any]) -> Tuple[float, float, float]:
    p50 = (
        float(summary["keystroke_p50_us"]) / 1000.0
        if "keystroke_p50_us" in summary
        else float(summary.get("keystroke_p50_ms", 0.0))
    )
    p95 = (
        float(summary["keystroke_p95_us"]) / 1000.0
        if "keystroke_p95_us" in summary
        else float(summary.get("keystroke_p95_ms", 0.0))
    )
    p99 = (
        float(summary["keystroke_p99_us"]) / 1000.0
        if "keystroke_p99_us" in summary
        else float(summary.get("keystroke_p99_ms", 0.0))
    )
    return p50, p95, p99


def evaluate_gates(
    heldout_metrics: Optional[StaticSystemMetrics],
    streaming_summary: Optional[Dict[str, Any]],
    session_summary: Optional[Dict[str, Any]],
    formatting_summary: Optional[Dict[str, Any]],
    enforce_lexicon_latency_gate: bool = False,
    cn_hijack_metrics: Optional[StaticSystemMetrics] = None,
) -> Tuple[List[GateResult], List[GateResult]]:
    """Split evaluation checks into Tier-1 hard red-line gates (--strict) and Tier-2/3 tracked targets."""
    hard_gates: List[GateResult] = []
    tracked_targets: List[GateResult] = []

    if streaming_summary is not None:
        fid_hits = int(streaming_summary.get("preedit_fidelity_hits", 0))
        tot_ks = int(streaming_summary.get("total_keystrokes", 0))
        fid = float(streaming_summary.get("preedit_fidelity", 0.0))
        hard_gates.append(
            GateResult(
                name="Preedit Fidelity",
                rule="== 100.0%",
                actual=f"{fid * 100.0:.2f}% ({fid_hits}/{tot_ks})",
                passed=(tot_ks > 0 and fid_hits == tot_ks),
                level="hard",
            )
        )
        mono_hits = int(streaming_summary.get("monotonic_hits", 0))
        mono = float(streaming_summary.get("candidate_monotonicity", 0.0))
        hard_gates.append(
            GateResult(
                name="Candidate Monotonicity",
                rule="== 100.0%",
                actual=f"{mono * 100.0:.2f}% ({mono_hits}/{tot_ks})",
                passed=(tot_ks > 0 and mono_hits == tot_ks),
                level="hard",
            )
        )
        ks_p50, ks_p95, ks_p99 = _streaming_latency_ms(streaming_summary)
        tracked_targets.append(
            GateResult(
                name="Per-Keystroke Latency P95",
                rule="<= 8.00 ms",
                actual=f"P50={ks_p50:.2f} ms, P95={ks_p95:.2f} ms, P99={ks_p99:.2f} ms",
                passed=(ks_p95 <= 8.0),
                level="tracked",
            )
        )
        if enforce_lexicon_latency_gate:
            hard_gates.append(
                GateResult(
                    name="Streaming Latency (Lexicon-Only)",
                    rule="P50 <= 0.10 ms (100 us) & P95 <= 0.25 ms (250 us)",
                    actual=(
                        f"P50={ks_p50:.3f} ms ({ks_p50 * 1000.0:.1f} us), "
                        f"P95={ks_p95:.3f} ms ({ks_p95 * 1000.0:.1f} us), "
                        f"P99={ks_p99:.3f} ms ({ks_p99 * 1000.0:.1f} us)"
                    ),
                    passed=(ks_p50 <= 0.10 + 1e-9 and ks_p95 <= 0.25 + 1e-9),
                    level="hard",
                )
            )
    else:
        hard_gates.extend([
            GateResult("Preedit Fidelity", "== 100.0%", "N/A (not run)", False, level="hard"),
            GateResult("Candidate Monotonicity", "== 100.0%", "N/A (not run)", False, level="hard"),
        ])
        tracked_targets.append(
            GateResult("Per-Keystroke Latency P95", "<= 8.00 ms", "N/A (not run)", False, level="tracked")
        )
        if enforce_lexicon_latency_gate:
            hard_gates.append(
                GateResult(
                    name="Streaming Latency (Lexicon-Only)",
                    rule="P50 <= 0.10 ms (100 us) & P95 <= 0.25 ms (250 us)",
                    actual="N/A (not run)",
                    passed=False,
                    level="hard",
                )
            )

    if heldout_metrics is not None and heldout_metrics.skipped_reason is None:
        fpr_pct = heldout_metrics.fpr_pct
        ucb95 = clopper_pearson_upper(heldout_metrics.cn_hijack_fp, heldout_metrics.cn_target_total)
        ucb_note = f", 95% UCB={ucb95 * 100.0:.2f}%" if ucb95 is not None else ""
        hard_gates.append(
            GateResult(
                name="CN-Hijack FPR (heldout)",
                rule="<= 1.0%",
                actual=f"{fpr_pct:.2f}% ({heldout_metrics.cn_hijack_fp}/{heldout_metrics.cn_target_total}{ucb_note})",
                passed=(fpr_pct <= 1.0 + 1e-9),
                level="hard",
            )
        )
    else:
        hard_gates.append(GateResult("CN-Hijack FPR (heldout)", "<= 1.0%", "N/A (not run)", False, level="hard"))

    if cn_hijack_metrics is not None and cn_hijack_metrics.skipped_reason is None:
        g_fpr_pct = cn_hijack_metrics.fpr_pct
        g_ucb95 = clopper_pearson_upper(cn_hijack_metrics.cn_hijack_fp, cn_hijack_metrics.cn_target_total)
        g_ucb_note = f", 95% UCB={g_ucb95 * 100.0:.2f}%" if g_ucb95 is not None else ""
        hard_gates.append(
            GateResult(
                name="CN-Hijack FPR (guard)",
                rule="<= 1.0% (95% UCB <= 1.0% @0/300+)",
                actual=f"{g_fpr_pct:.2f}% ({cn_hijack_metrics.cn_hijack_fp}/{cn_hijack_metrics.cn_target_total}{g_ucb_note})",
                passed=(cn_hijack_metrics.cn_target_total > 0 and g_fpr_pct <= 1.0 + 1e-9),
                level="hard",
            )
        )

    if formatting_summary is not None:
        f_pass = float(formatting_summary.get("pass_rate", 0.0))
        f_ok = int(formatting_summary.get("passed", 0))
        f_tot = int(formatting_summary.get("total", 0))
        hard_gates.append(
            GateResult(
                name="Formatting Determinism",
                rule=">= 98.0%",
                actual=f"{f_pass * 100.0:.1f}% ({f_ok}/{f_tot})",
                passed=(f_tot > 0 and f_pass >= 0.98 - 1e-9),
                level="hard",
            )
        )
    else:
        hard_gates.append(GateResult("Formatting Determinism", ">= 98.0%", "N/A (not run)", False, level="hard"))

    if session_summary is not None:
        s_pass = float(session_summary.get("pass_rate", 0.0))
        s_ok = int(session_summary.get("passed", 0))
        s_tot = int(session_summary.get("total", 0))
        if "effective_learning_pass_rate" in session_summary:
            eff_rate = float(session_summary.get("effective_learning_pass_rate", 0.0))
            eff_ok = int(session_summary.get("effective_learning_scenarios_passed", 0))
            eff_tot = int(session_summary.get("effective_learning_scenarios_total", 0))
            learn_ok = int(session_summary.get("learning_scenarios_passed", 0))
            learn_tot = int(session_summary.get("learning_scenarios_total", 0))
            ac_only = int(session_summary.get("already_correct_only_scenarios", 0))
            actual_str = (
                f"Effective {eff_rate * 100.0:.1f}% ({eff_ok}/{eff_tot}) · "
                f"Post-Mut {learn_ok}/{learn_tot} · Legacy {s_pass * 100.0:.1f}% ({s_ok}/{s_tot}, already-correct={ac_only})"
            )
            passed_flag = eff_tot > 0 and eff_rate >= 0.95 - 1e-9
        else:
            actual_str = f"{s_pass * 100.0:.1f}% ({s_ok}/{s_tot})"
            passed_flag = s_tot > 0 and s_pass >= 0.95 - 1e-9
        tracked_targets.append(
            GateResult(
                name="Session Learning / Forgetting",
                rule=">= 95.0%",
                actual=actual_str,
                passed=passed_flag,
                level="tracked",
            )
        )
    else:
        tracked_targets.append(
            GateResult("Session Learning / Forgetting", ">= 95.0%", "N/A (not run)", False, level="tracked")
        )

    return hard_gates, tracked_targets


def pick_primary_variant(container: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(container, dict):
        return None
    for name in ("MixedInput (Full)", "Neural (Full)", "Lexicon (Full)"):
        if isinstance(container.get(name), dict):
            return container[name]
    return None


_pick_primary_variant = pick_primary_variant


def _positive_float(container: Any, key: str) -> Optional[float]:
    if not isinstance(container, dict):
        return None
    val = container.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if fval > 0.0 else None


def _opt_float(container: Any, key: str) -> Optional[float]:
    if not isinstance(container, dict):
        return None
    val = container.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _adapt_wild_noisy_slice(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    return {
        "total": int(raw.get("total", 0)),
        "top1": int(raw.get("full_top1", 0)),
        "cer": _opt_float(raw, "full_cer"),
        "kspc": _opt_float(raw, "full_kspc"),
        "mean_extra_actions": _opt_float(raw, "full_mean_extra_actions"),
        "by_language": raw.get("by_language") if isinstance(raw.get("by_language"), dict) else None,
    }


def _adapt_paragraph_summary(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    adapted_langs: Optional[Dict[str, Dict[str, Any]]] = None
    raw_langs = raw.get("by_language")
    if isinstance(raw_langs, dict) and raw_langs:
        adapted_langs = {}
        for lang in LANGUAGE_SLICE_ORDER:
            sl = raw_langs.get(lang)
            if isinstance(sl, dict):
                adapted_langs[lang] = {
                    "total": int(sl.get("sentences", 0)),
                    "top1": int(sl.get("real_top1", 0)),
                    "cer": _opt_float(sl, "real_cer"),
                    "kspc": _opt_float(sl, "real_kspc"),
                    "mean_extra_actions": _opt_float(sl, "real_mean_extra_actions"),
                }
    return {
        "total": int(raw.get("total_sentences", 0)),
        "top1": int(raw.get("real_top1", 0)),
        "cer": _opt_float(raw, "real_cer"),
        "kspc": _opt_float(raw, "real_kspc"),
        "mean_extra_actions": _opt_float(raw, "real_mean_extra_actions"),
        "p95_ms": _opt_float(raw, "p95_ms"),
        "by_language": adapted_langs,
    }


def _collect_lockbox_pairs(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []

    # Dim 6: Sealed OOD
    b_ood = _pick_primary_variant((baseline.get("sealed_ood") or {}).get("overall"))
    c_ood = _pick_primary_variant((current.get("sealed_ood") or {}).get("overall"))
    if b_ood and c_ood:
        pairs.append(("dim6:benchmark_sealed_ood", b_ood, c_ood))

    # Dim 7: Wild-Noisy
    b_wn_slices = (baseline.get("wild_noisy") or {}).get("slices") or {}
    c_wn_slices = (current.get("wild_noisy") or {}).get("slices") or {}
    for skey in ("noisy", "clean", "overall"):
        b_sl = _adapt_wild_noisy_slice(b_wn_slices.get(skey))
        c_sl = _adapt_wild_noisy_slice(c_wn_slices.get(skey))
        if b_sl and c_sl:
            pairs.append((f"dim7:wild_noisy({skey})", b_sl, c_sl))

    # Dim 8: Paragraphs (real_chain)
    b_para = _adapt_paragraph_summary(baseline.get("paragraph"))
    c_para = _adapt_paragraph_summary(current.get("paragraph"))
    if b_para and c_para:
        pairs.append(("dim8:benchmark_paragraphs(real)", b_para, c_para))

    # Dim 9: External CS
    b_ext = (baseline.get("external_cs") or {}).get("results") or {}
    c_ext = (current.get("external_cs") or {}).get("results") or {}
    for slice_name in c_ext.keys():
        b_m = _pick_primary_variant(b_ext.get(slice_name))
        c_m = _pick_primary_variant(c_ext.get(slice_name))
        if b_m and c_m:
            pairs.append((f"dim9:{slice_name}", b_m, c_m))

    return pairs


def evaluate_regression_gates(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
) -> List[GateResult]:
    """Evaluate Tier-2 Quality & Tier-3 Performance relative regression gates against baseline."""
    checks: List[GateResult] = []
    base_static = baseline.get("static") or {}
    curr_static = current.get("static") or {}

    # Collect overlapping static / fluency slices
    static_pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    for ds_name, c_container in curr_static.items():
        b_m = _pick_primary_variant(base_static.get(ds_name))
        c_m = _pick_primary_variant(c_container)
        if b_m and c_m and not b_m.get("skipped_reason") and not c_m.get("skipped_reason"):
            static_pairs.append((ds_name, b_m, c_m))
    b_fl = _pick_primary_variant(baseline.get("fluency"))
    c_fl = _pick_primary_variant(current.get("fluency"))
    if b_fl and c_fl:
        static_pairs.append(("benchmark_fluency_v2", b_fl, c_fl))

    lockbox_pairs = _collect_lockbox_pairs(baseline, current)
    all_pairs = static_pairs + lockbox_pairs

    # 1. Tier-2 Quality: Dev Top-1 drop <= 0.5pp
    top1_deltas: List[Tuple[str, float]] = []
    for ds_name, b_m, c_m in static_pairs:
        bt = int(b_m.get("total") or 0)
        ct = int(c_m.get("total") or 0)
        if bt > 0 and ct > 0:
            delta_pp = (int(c_m.get("top1", 0)) * 100.0 / ct) - (int(b_m.get("top1", 0)) * 100.0 / bt)
            top1_deltas.append((ds_name, delta_pp))
    if top1_deltas:
        worst_ds, worst_delta = min(top1_deltas, key=lambda x: x[1])
        regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in top1_deltas if v < -0.5 - 1e-9]
        checks.append(
            GateResult(
                name="Tier-2: Dev Top-1 Regression",
                rule="delta >= -0.50 pp",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_list)
                    if regressed_list
                    else f"worst={worst_ds} ({worst_delta:+.2f} pp)"
                ),
                passed=not regressed_list,
                level="tier2_quality",
            )
        )

    # 2. Tier-2 Quality: CER rise <= 0.2pp
    cer_deltas: List[Tuple[str, float]] = []
    for ds_name, b_m, c_m in static_pairs:
        if b_m.get("cer") is not None and c_m.get("cer") is not None:
            delta_pp = (float(c_m["cer"]) - float(b_m["cer"])) * 100.0
            cer_deltas.append((ds_name, delta_pp))
    if cer_deltas:
        worst_ds, worst_rise = max(cer_deltas, key=lambda x: x[1])
        regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in cer_deltas if v > 0.2 + 1e-9]
        checks.append(
            GateResult(
                name="Tier-2: CER Regression",
                rule="delta <= +0.20 pp",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_list)
                    if regressed_list
                    else f"worst={worst_ds} ({worst_rise:+.2f} pp)"
                ),
                passed=not regressed_list,
                level="tier2_quality",
            )
        )

    # 3. Tier-2 Quality: Any new CN-Hijack FP
    fp_increases: List[str] = []
    total_base_fp = 0
    total_curr_fp = 0
    for ds_name, b_m, c_m in static_pairs:
        bfp = int(b_m.get("cn_hijack_fp", 0))
        cfp = int(c_m.get("cn_hijack_fp", 0))
        total_base_fp += bfp
        total_curr_fp += cfp
        if cfp > bfp:
            fp_increases.append(f"{ds_name} ({bfp}->{cfp})")

    # Also check per-case new CN-Hijack FP in case_outcomes
    b_cases_all = baseline.get("case_outcomes") or {}
    c_cases_all = current.get("case_outcomes") or {}
    new_case_fps: List[str] = []
    if isinstance(b_cases_all, dict) and isinstance(c_cases_all, dict):
        for ds_name, c_map in c_cases_all.items():
            b_map = b_cases_all.get(ds_name)
            if not isinstance(b_map, dict) or not isinstance(c_map, dict):
                continue
            for cid in sorted(set(b_map.keys()) & set(c_map.keys())):
                br = b_map[cid]
                cr = c_map[cid]
                b_fp = bool(
                    br.get(
                        "cn_hijack_fp",
                        not contains_ascii_letter(str(br.get("expected", "")))
                        and contains_ascii_letter(str(br.get("predicted", ""))),
                    )
                )
                c_fp = bool(
                    cr.get(
                        "cn_hijack_fp",
                        not contains_ascii_letter(str(cr.get("expected", "")))
                        and contains_ascii_letter(str(cr.get("predicted", ""))),
                    )
                )
                if not b_fp and c_fp:
                    new_case_fps.append(f"{ds_name}:{cid}")
    if static_pairs or new_case_fps:
        passed_fp = (not fp_increases) and (not new_case_fps)
        details: List[str] = []
        if fp_increases:
            details.append("counts: " + ", ".join(fp_increases))
        if new_case_fps:
            details.append("new cases: " + ", ".join(new_case_fps[:5]))
        checks.append(
            GateResult(
                name="Tier-2: New CN-Hijack FP",
                rule="== 0 new FP",
                actual=(
                    "REGRESSION (" + "; ".join(details) + ")"
                    if not passed_fp
                    else f"0 new ({total_base_fp}->{total_curr_fp} total)"
                ),
                passed=passed_fp,
                level="tier2_quality",
            )
        )

    # 3b. Tier-2 Quality: Pure-CN & Mixed-Language Top-1 Regression (N >= MIN_SLICE_GATE_SAMPLES)
    for lang_key, gate_title in (
        ("pure_cn", "Tier-2: Pure-CN Top-1 Regression"),
        ("mixed", "Tier-2: Mixed-Language Top-1 Regression"),
    ):
        lang_deltas: List[Tuple[str, float]] = []
        for ds_name, b_m, c_m in all_pairs:
            b_langs = b_m.get("by_language")
            c_langs = c_m.get("by_language")
            if not isinstance(b_langs, dict) or not isinstance(c_langs, dict):
                continue
            b_sl = b_langs.get(lang_key)
            c_sl = c_langs.get(lang_key)
            if not isinstance(b_sl, dict) or not isinstance(c_sl, dict):
                continue
            bt = int(b_sl.get("total") or 0)
            ct = int(c_sl.get("total") or 0)
            if bt >= MIN_SLICE_GATE_SAMPLES and ct >= MIN_SLICE_GATE_SAMPLES:
                delta_pp = (int(c_sl.get("top1", 0)) * 100.0 / ct) - (int(b_sl.get("top1", 0)) * 100.0 / bt)
                lang_deltas.append((ds_name, delta_pp))
        if lang_deltas:
            worst_ds, worst_delta = min(lang_deltas, key=lambda x: x[1])
            regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in lang_deltas if v < -0.5 - 1e-9]
            checks.append(
                GateResult(
                    name=gate_title,
                    rule=f"delta >= -0.50 pp (N >= {MIN_SLICE_GATE_SAMPLES})",
                    actual=(
                        "REGRESSION: " + ", ".join(regressed_list)
                        if regressed_list
                        else f"worst={worst_ds} ({worst_delta:+.2f} pp)"
                    ),
                    passed=not regressed_list,
                    level="tier2_quality",
                )
            )

    # 3c. Tier-2 Quality: Per-Language-Slice CER Regression (N >= MIN_SLICE_GATE_SAMPLES)
    slice_cer_deltas: List[Tuple[str, float]] = []
    for ds_name, b_m, c_m in all_pairs:
        b_langs = b_m.get("by_language")
        c_langs = c_m.get("by_language")
        if not isinstance(b_langs, dict) or not isinstance(c_langs, dict):
            continue
        for lang_key in LANGUAGE_SLICE_ORDER:
            b_sl = b_langs.get(lang_key)
            c_sl = c_langs.get(lang_key)
            if not isinstance(b_sl, dict) or not isinstance(c_sl, dict):
                continue
            bt = int(b_sl.get("total") or 0)
            ct = int(c_sl.get("total") or 0)
            b_cer = _opt_float(b_sl, "cer")
            c_cer = _opt_float(c_sl, "cer")
            if bt >= MIN_SLICE_GATE_SAMPLES and ct >= MIN_SLICE_GATE_SAMPLES and b_cer is not None and c_cer is not None:
                slice_cer_deltas.append((f"{ds_name}[{lang_key}]", (c_cer - b_cer) * 100.0))
    if slice_cer_deltas:
        worst_lbl, worst_rise = max(slice_cer_deltas, key=lambda x: x[1])
        regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in slice_cer_deltas if v > 0.2 + 1e-9]
        checks.append(
            GateResult(
                name="Tier-2: Language-Slice CER Regression",
                rule=f"delta <= +0.20 pp (N >= {MIN_SLICE_GATE_SAMPLES})",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_list)
                    if regressed_list
                    else f"worst={worst_lbl} ({worst_rise:+.2f} pp)"
                ),
                passed=not regressed_list,
                level="tier2_quality",
            )
        )

    # 3d. Tier-2 Quality: KSPC Regression (overall + language slices with N >= MIN_SLICE_GATE_SAMPLES)
    kspc_deltas: List[Tuple[str, float, float, float]] = []
    for ds_name, b_m, c_m in all_pairs:
        bk = _positive_float(b_m, "kspc")
        ck = _positive_float(c_m, "kspc")
        if bk is not None and ck is not None:
            kspc_deltas.append((ds_name, bk, ck, ck - bk))
        b_langs = b_m.get("by_language")
        c_langs = c_m.get("by_language")
        if isinstance(b_langs, dict) and isinstance(c_langs, dict):
            for lang_key in LANGUAGE_SLICE_ORDER:
                b_sl = b_langs.get(lang_key)
                c_sl = c_langs.get(lang_key)
                if not isinstance(b_sl, dict) or not isinstance(c_sl, dict):
                    continue
                bt = int(b_sl.get("total") or 0)
                ct = int(c_sl.get("total") or 0)
                bsk = _positive_float(b_sl, "kspc")
                csk = _positive_float(c_sl, "kspc")
                if bt >= MIN_SLICE_GATE_SAMPLES and ct >= MIN_SLICE_GATE_SAMPLES and bsk is not None and csk is not None:
                    kspc_deltas.append((f"{ds_name}[{lang_key}]", bsk, csk, csk - bsk))
    if kspc_deltas:
        worst_lbl, w_bk, w_ck, w_delta = max(kspc_deltas, key=lambda x: x[3])
        regressed_kspc = [
            f"{d} ({b:.3f}->{c:.3f}, {v:+.3f})" for d, b, c, v in kspc_deltas if v > MAX_KSPC_RISE + 1e-9
        ]
        checks.append(
            GateResult(
                name="Tier-2: KSPC Regression",
                rule=f"delta <= +{MAX_KSPC_RISE:.3f}",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_kspc)
                    if regressed_kspc
                    else f"worst={worst_lbl} ({w_bk:.3f}->{w_ck:.3f}, {w_delta:+.3f})"
                ),
                passed=not regressed_kspc,
                level="tier2_quality",
            )
        )

    # 3e. Tier-2 Quality: Mean Extra Actions Regression (overall + language slices with N >= MIN_SLICE_GATE_SAMPLES)
    mea_deltas: List[Tuple[str, float, float, float]] = []
    for ds_name, b_m, c_m in all_pairs:
        bm = _opt_float(b_m, "mean_extra_actions")
        cm = _opt_float(c_m, "mean_extra_actions")
        if bm is not None and cm is not None:
            mea_deltas.append((ds_name, bm, cm, cm - bm))
        b_langs = b_m.get("by_language")
        c_langs = c_m.get("by_language")
        if isinstance(b_langs, dict) and isinstance(c_langs, dict):
            for lang_key in LANGUAGE_SLICE_ORDER:
                b_sl = b_langs.get(lang_key)
                c_sl = c_langs.get(lang_key)
                if not isinstance(b_sl, dict) or not isinstance(c_sl, dict):
                    continue
                bt = int(b_sl.get("total") or 0)
                ct = int(c_sl.get("total") or 0)
                bsm = _opt_float(b_sl, "mean_extra_actions")
                csm = _opt_float(c_sl, "mean_extra_actions")
                if bt >= MIN_SLICE_GATE_SAMPLES and ct >= MIN_SLICE_GATE_SAMPLES and bsm is not None and csm is not None:
                    mea_deltas.append((f"{ds_name}[{lang_key}]", bsm, csm, csm - bsm))
    if mea_deltas:
        worst_lbl, w_bm, w_cm, w_delta = max(mea_deltas, key=lambda x: x[3])
        regressed_mea = [
            f"{d} ({b:.3f}->{c:.3f}, {v:+.3f})" for d, b, c, v in mea_deltas if v > MAX_EXTRA_ACTIONS_RISE + 1e-9
        ]
        checks.append(
            GateResult(
                name="Tier-2: Mean Extra Actions Regression",
                rule=f"delta <= +{MAX_EXTRA_ACTIONS_RISE:.3f}",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_mea)
                    if regressed_mea
                    else f"worst={worst_lbl} ({w_bm:.3f}->{w_cm:.3f}, {w_delta:+.3f})"
                ),
                passed=not regressed_mea,
                level="tier2_quality",
            )
        )

    # 3f. Tier-2 Quality: Lockbox Dimensions (Dim 6, 7, 8, 9) Top-1, CER, and CN-Hijack FP
    if lockbox_pairs:
        lb_top1: List[Tuple[str, float]] = []
        lb_cer: List[Tuple[str, float]] = []
        lb_fp_inc: List[str] = []
        lb_base_fp = 0
        lb_curr_fp = 0
        lb_has_fp = False
        for ds_name, b_m, c_m in lockbox_pairs:
            bt = int(b_m.get("total") or 0)
            ct = int(c_m.get("total") or 0)
            if bt > 0 and ct > 0:
                delta_pp = (int(c_m.get("top1", 0)) * 100.0 / ct) - (int(b_m.get("top1", 0)) * 100.0 / bt)
                lb_top1.append((ds_name, delta_pp))
            b_cer = _opt_float(b_m, "cer")
            c_cer = _opt_float(c_m, "cer")
            if b_cer is not None and c_cer is not None:
                lb_cer.append((ds_name, (c_cer - b_cer) * 100.0))
            if "cn_hijack_fp" in b_m and "cn_hijack_fp" in c_m:
                lb_has_fp = True
                bfp = int(b_m.get("cn_hijack_fp", 0))
                cfp = int(c_m.get("cn_hijack_fp", 0))
                lb_base_fp += bfp
                lb_curr_fp += cfp
                if cfp > bfp:
                    lb_fp_inc.append(f"{ds_name} ({bfp}->{cfp})")

        if lb_top1:
            worst_ds, worst_delta = min(lb_top1, key=lambda x: x[1])
            regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in lb_top1 if v < -0.5 - 1e-9]
            checks.append(
                GateResult(
                    name="Tier-2: Lockbox Top-1 Regression",
                    rule="delta >= -0.50 pp",
                    actual=(
                        "REGRESSION: " + ", ".join(regressed_list)
                        if regressed_list
                        else f"worst={worst_ds} ({worst_delta:+.2f} pp)"
                    ),
                    passed=not regressed_list,
                    level="tier2_quality",
                )
            )
        if lb_cer:
            worst_ds, worst_rise = max(lb_cer, key=lambda x: x[1])
            regressed_list = [f"{d} ({v:+.2f} pp)" for d, v in lb_cer if v > 0.2 + 1e-9]
            checks.append(
                GateResult(
                    name="Tier-2: Lockbox CER Regression",
                    rule="delta <= +0.20 pp",
                    actual=(
                        "REGRESSION: " + ", ".join(regressed_list)
                        if regressed_list
                        else f"worst={worst_ds} ({worst_rise:+.2f} pp)"
                    ),
                    passed=not regressed_list,
                    level="tier2_quality",
                )
            )
        if lb_has_fp:
            checks.append(
                GateResult(
                    name="Tier-2: Lockbox New CN-Hijack FP",
                    rule="== 0 new FP",
                    actual=(
                        "REGRESSION (counts: " + ", ".join(lb_fp_inc) + ")"
                        if lb_fp_inc
                        else f"0 new ({lb_base_fp}->{lb_curr_fp} total)"
                    ),
                    passed=not lb_fp_inc,
                    level="tier2_quality",
                )
            )

    # 4. Tier-2 Quality: Post-Mutation Session Regression
    b_sess = baseline.get("session")
    c_sess = current.get("session")
    if isinstance(b_sess, dict) and isinstance(c_sess, dict):
        if "post_mutation_real_failures" in b_sess and "post_mutation_real_failures" in c_sess:
            b_pm_fail = int(b_sess.get("post_mutation_real_failures", 0))
            c_pm_fail = int(c_sess.get("post_mutation_real_failures", 0))
            b_eff = float(b_sess.get("effective_learning_pass_rate", b_sess.get("pass_rate", 0.0)))
            c_eff = float(c_sess.get("effective_learning_pass_rate", c_sess.get("pass_rate", 0.0)))
            regressed = (c_pm_fail > b_pm_fail) or (c_eff < b_eff - 1e-6)
            actual = (
                f"post_mut_failures {b_pm_fail}->{c_pm_fail}, "
                f"effective {b_eff * 100.0:.1f}%->{c_eff * 100.0:.1f}%"
            )
        else:
            b_pass = int(b_sess.get("passed", 0))
            c_pass = int(c_sess.get("passed", 0))
            b_rate = float(b_sess.get("pass_rate", 0.0))
            c_rate = float(c_sess.get("pass_rate", 0.0))
            regressed = (c_rate < b_rate - 1e-6) or (
                b_sess.get("total") == c_sess.get("total") and c_pass < b_pass
            )
            actual = f"pass_rate {b_rate * 100.0:.1f}%->{c_rate * 100.0:.1f}% ({b_pass}->{c_pass})"
        checks.append(
            GateResult(
                name="Tier-2: Session Post-Mutation",
                rule="no regression vs baseline",
                actual=("REGRESSION: " + actual) if regressed else actual,
                passed=not regressed,
                level="tier2_quality",
            )
        )

    # 5. Tier-3 Performance: Latency P95 rise <= 10%
    p95_changes: List[Tuple[str, float, float, float]] = []
    for ds_name, b_m, c_m in static_pairs:
        bp95 = float(b_m.get("p95_ms") or 0.0)
        cp95 = float(c_m.get("p95_ms") or 0.0)
        if bp95 > 0.0 and cp95 > 0.0:
            p95_changes.append((ds_name, bp95, cp95, (cp95 - bp95) * 100.0 / bp95))
    for skey, slabel in (("streaming", "streaming_heldout"), ("streaming_wild", "streaming_wild")):
        bs = _pick_primary_variant(baseline.get(skey))
        cs = _pick_primary_variant(current.get(skey))
        if bs and cs:
            _, bp95, _ = _streaming_latency_ms(bs)
            _, cp95, _ = _streaming_latency_ms(cs)
            if bp95 > 0.0 and cp95 > 0.0:
                p95_changes.append((slabel, bp95, cp95, (cp95 - bp95) * 100.0 / bp95))
    if p95_changes:
        worst_ds, w_bp95, w_cp95, w_pct = max(p95_changes, key=lambda x: x[3])
        regressed_p95 = [
            f"{d} ({b:.2f}->{c:.2f} ms, {pct:+.1f}%)" for d, b, c, pct in p95_changes if pct > 10.0 + 1e-9
        ]
        checks.append(
            GateResult(
                name="Tier-3: P95 Latency Regression",
                rule="rise <= +10.0%",
                actual=(
                    "REGRESSION: " + ", ".join(regressed_p95)
                    if regressed_p95
                    else f"worst={worst_ds} ({w_bp95:.2f}->{w_cp95:.2f} ms, {w_pct:+.1f}%)"
                ),
                passed=not regressed_p95,
                level="tier3_perf",
            )
        )

    # 6. Tier-3 Performance: Engine RSS Memory rise <= 10%
    b_inter = baseline.get("interaction")
    c_inter = current.get("interaction")
    b_rss = _positive_float(b_inter, "engine_rss_mb")
    c_rss = _positive_float(c_inter, "engine_rss_mb")
    if b_rss is not None and c_rss is not None:
        rss_pct = (c_rss - b_rss) * 100.0 / b_rss
        regressed_rss = rss_pct > 10.0 + 1e-9
        rss_detail = f"{b_rss:.2f}->{c_rss:.2f} MB ({rss_pct:+.1f}%)"
        checks.append(
            GateResult(
                name="Tier-3: Engine RSS Memory Regression",
                rule="rise <= +10.0%",
                actual=f"REGRESSION: {rss_detail}" if regressed_rss else rss_detail,
                passed=not regressed_rss,
                level="tier3_perf",
            )
        )

    # 7. Tier-3 Performance: Cold-Start First-Keystroke rise <= max(+10.0%, +1.0 ms)
    b_fk = _positive_float(b_inter, "first_keystroke_ms")
    c_fk = _positive_float(c_inter, "first_keystroke_ms")
    if b_fk is not None and c_fk is not None:
        fk_delta = c_fk - b_fk
        fk_pct = fk_delta * 100.0 / b_fk
        allowed_rise_ms = max(b_fk * 0.10, 1.0)
        regressed_fk = fk_delta > allowed_rise_ms + 1e-9
        fk_detail = f"{b_fk:.2f}->{c_fk:.2f} ms ({fk_delta:+.2f} ms, {fk_pct:+.1f}%)"
        checks.append(
            GateResult(
                name="Tier-3: Cold-Start First-Keystroke Regression",
                rule="rise <= max(+10.0%, +1.0 ms)",
                actual=f"REGRESSION: {fk_detail}" if regressed_fk else fk_detail,
                passed=not regressed_fk,
                level="tier3_perf",
            )
        )

    return checks
