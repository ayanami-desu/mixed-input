"""Baseline JSON comparison and Markdown delta table renderer for eval_suite."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .gates import _streaming_latency_ms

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


def _fmt_ms_delta(base: Optional[float], curr: Optional[float]) -> str:
    if base is None or curr is None:
        return "-"
    delta = curr - base
    return f"{base:.2f} → {curr:.2f} ms (`{delta:+.2f} ms`)"


def _extract_primary_variant(container: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(container, dict):
        return None
    if PRIMARY_SYS in container:
        return container[PRIMARY_SYS]
    for fallback in ("Neural (Full)", "Lexicon (Full)"):
        if fallback in container:
            return container[fallback]
    return None


def build_comparison(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    baseline_label: str,
) -> Dict[str, Any]:
    """Compare overlapping metrics between baseline and current JSON scorecard payloads."""
    rows: List[Dict[str, Any]] = []

    # 1. Static datasets (Dim 1)
    base_static = baseline.get("static") or {}
    curr_static = current.get("static") or {}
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
            "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
            "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
        })

    # 2. Streaming (Dim 2)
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
            "p50_ms": (bp50, cp50),
            "p95_ms": (bp95, cp95),
        })

    # 3. Sessions & Formatting (Dim 4 / Dim 5)
    for key, label in (("session", "Dim 4 · Sessions"), ("formatting", "Dim 5 · Formatting")):
        b_x = baseline.get(key)
        c_x = current.get(key)
        if not isinstance(b_x, dict) or not isinstance(c_x, dict):
            continue
        b_rate = float(b_x["pass_rate"]) * 100.0 if b_x.get("pass_rate") is not None else None
        c_rate = float(c_x["pass_rate"]) * 100.0 if c_x.get("pass_rate") is not None else None
        rows.append({
            "metric": label,
            "top1": (b_rate, c_rate),
            "ci_top1": (None, None),
            "cer": (None, None),
            "p50_ms": (None, None),
            "p95_ms": (None, None),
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
            "p50_ms": (None, None),
            "p95_ms": (None, None),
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
            "p50_ms": (b_m.get("p50_ms"), c_m.get("p50_ms")),
            "p95_ms": (b_m.get("p95_ms"), c_m.get("p95_ms")),
        })

    return {"baseline": baseline_label, "rows": rows}


def render_comparison_markdown(comparison: Optional[Dict[str, Any]]) -> List[str]:
    if not comparison or not comparison.get("rows"):
        return []
    lines: List[str] = [
        f"## Delta Comparison vs Baseline (`{comparison['baseline']}`)",
        "",
        "| Slice | Top-1 / Pass / Stability | CI-Top1 | CER | P50 | P95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in comparison["rows"]:
        t1 = _fmt_pct_delta(*r["top1"])
        ci1 = _fmt_pct_delta(*r["ci_top1"])
        cer = _fmt_cer_delta(*r["cer"])
        p50 = _fmt_ms_delta(*r["p50_ms"])
        p95 = _fmt_ms_delta(*r["p95_ms"])
        lines.append(f"| {r['metric']} | {t1} | {ci1} | {cer} | {p50} | {p95} |")
    lines.append("")
    return lines
