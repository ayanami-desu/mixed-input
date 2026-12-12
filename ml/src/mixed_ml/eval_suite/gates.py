"""Dataset coverage summaries and hard-standard red-line gate evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .models import GateResult, StaticSystemMetrics, contains_ascii_letter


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
    return {
        "dataset": dataset,
        "dimension": dimension,
        "cases": len(cases),
        "volume": volume,
        "mixed_count": mixed,
        "pure_cn_count": pure_cn,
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
) -> Tuple[List[GateResult], List[GateResult]]:
    """Split evaluation checks into hard red-line gates (--strict) and tracked health targets."""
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
        hard_gates.append(
            GateResult(
                name="CN-Hijack FPR (heldout)",
                rule="<= 1.0%",
                actual=f"{fpr_pct:.1f}% ({heldout_metrics.cn_hijack_fp}/{heldout_metrics.cn_target_total})",
                passed=(fpr_pct <= 1.0 + 1e-9),
                level="hard",
            )
        )
    else:
        hard_gates.append(GateResult("CN-Hijack FPR (heldout)", "<= 1.0%", "N/A (not run)", False, level="hard"))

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
