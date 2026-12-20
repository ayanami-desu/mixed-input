"""Path constants, core metric dataclasses, and text/static scoring helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCH_ROOT = Path(__file__).resolve().parents[4]

DEFAULT_RIME_BIN = BENCH_ROOT / "ml" / "build" / "rime_eval"
DEFAULT_ORACLE_SCRIPT = BENCH_ROOT / "ml" / "tools" / "make_oracle.py"
DEFAULT_RIME_SHARED = BENCH_ROOT / "ml" / "build" / "rime-ice"
DEFAULT_RIME_USER = Path("/tmp/rime-eval-user")

DEFAULT_BENCH_BIN = BENCH_ROOT / "macos" / ".build" / "release" / "mixed-bench"

DEFAULT_APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_LEXICON_BIN = DEFAULT_APP_SUPPORT / "lexicon.bin"
DEFAULT_MODELS_DIR = DEFAULT_APP_SUPPORT / "models" / "neural"
DEFAULT_SCHEME = BENCH_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = BENCH_ROOT / "config" / "user_hotwords.example.yaml"
DEFAULT_NOISE = BENCH_ROOT / "ml" / "data" / "workspace_noise_500.txt"

DEFAULT_STATIC_DATASETS: List[Tuple[str, Path]] = [
    ("benchmark_all", BENCH_ROOT / "ml" / "data" / "benchmark_all.jsonl"),
    ("benchmark_heldout", BENCH_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"),
    ("benchmark_real_pain", BENCH_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl"),
]
DEFAULT_WILD_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl"
DEFAULT_MULTISOURCE_DATASET = BENCH_ROOT / "ml" / "data" / "real_multisource_heldout.jsonl"
if DEFAULT_WILD_DATASET.exists():
    DEFAULT_STATIC_DATASETS.append(("benchmark_wild_blind", DEFAULT_WILD_DATASET))

DEFAULT_FLUENCY_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl"
DEFAULT_CN_HIJACK_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_cn_hijack_guard.jsonl"
DEFAULT_STREAMING_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_heldout.jsonl"
DEFAULT_SESSIONS_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_sessions.jsonl"
DEFAULT_FORMATTING_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_formatting.jsonl"
DEFAULT_SEALED_OOD_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl"
DEFAULT_PARAGRAPHS_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl"
DEFAULT_ARCHIVE_DIR = BENCH_ROOT / "ml" / "artifacts" / "eval"
DEFAULT_EXTERNAL_CACHE_DIR = BENCH_ROOT / "ml" / "cache" / "external_benchmarks"
DEFAULT_STREAMING_WILD_LIMIT = 500
DEFAULT_WILD_NOISY_SEED = 20261209
DEFAULT_WILD_NOISY_LIMIT = 500


@dataclass(frozen=True)
class StaticSystemMetrics:
    system: str
    dataset: str
    total: int
    top1: int
    top5: int
    cn_target_total: int
    cn_hijack_fp: int
    p50_ms: float
    p95_ms: float
    kspc: Optional[float] = None
    prefix_reach_hits: Optional[int] = None
    prefix_reach_total: Optional[int] = None
    case_insensitive_top1: Optional[int] = None
    cer: Optional[float] = None
    cer_edits: Optional[int] = None
    cer_ref_chars: Optional[int] = None
    first_page_hits: Optional[int] = None
    first_page_success_rate: Optional[float] = None
    reachable_at_1: Optional[float] = None
    reachable_at_2: Optional[float] = None
    reachable_at_3: Optional[float] = None
    mean_extra_actions: Optional[float] = None
    catastrophic_errors: Optional[int] = None
    catastrophic_error_rate: Optional[float] = None
    by_category: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    by_language: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    predictions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    skipped_reason: Optional[str] = None

    @property
    def top1_pct(self) -> float:
        return (self.top1 * 100.0 / self.total) if self.total else 0.0

    @property
    def fpr_pct(self) -> float:
        return (self.cn_hijack_fp * 100.0 / self.cn_target_total) if self.cn_target_total else 0.0

    @property
    def cn_hijack_ucb95_pct(self) -> Optional[float]:
        ucb = clopper_pearson_upper(self.cn_hijack_fp, self.cn_target_total, alpha=0.05)
        return (ucb * 100.0) if ucb is not None else None


def clopper_pearson_upper(failures: int, total: int, alpha: float = 0.05) -> Optional[float]:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper confidence bound for binomial proportion."""
    if total <= 0:
        return None
    if failures >= total:
        return 1.0
    if failures <= 0:
        return 1.0 - (alpha ** (1.0 / total))

    def _binom_cdf(k: int, n: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        log_p = math.log(p)
        log_q = math.log(1.0 - p)
        log_n_fact = math.lgamma(n + 1)
        acc = 0.0
        for i in range(k + 1):
            log_term = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
            acc += math.exp(log_term)
        return acc

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(failures, total, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class GateResult:
    name: str
    rule: str
    actual: str
    passed: bool
    level: str = "hard"  # "hard" (strict red-line) or "tracked" (monitored target)


LANGUAGE_SLICE_ORDER: Tuple[str, ...] = ("pure_cn", "mixed", "pure_en")


def contains_ascii_letter(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


def contains_cjk(text: str) -> bool:
    return any(
        0x4E00 <= ord(ch) <= 0x9FFF
        or 0x3400 <= ord(ch) <= 0x4DBF
        or 0xF900 <= ord(ch) <= 0xFAFF
        for ch in text
    )


def classify_target_language(text: str) -> str:
    """Classify an expected target string as 'pure_cn', 'mixed', or 'pure_en'."""
    if not contains_ascii_letter(text):
        return "pure_cn"
    return "mixed" if contains_cjk(text) else "pure_en"


def _char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    short, long_s = (a, b) if len(a) <= len(b) else (b, a)
    prev = list(range(len(short) + 1))
    for i, lc in enumerate(long_s, start=1):
        curr = [i] + [0] * len(short)
        for j, sc in enumerate(short, start=1):
            cost = 0 if lc == sc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _normalize_language_slice_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    total = int(raw.get("total", 0))
    cer_edits = int(raw.get("cer_edits", 0))
    cer_ref_chars = int(raw.get("cer_ref_chars", 0))
    cer_val = raw.get("cer")
    if cer_val is None:
        cer_val = (cer_edits / cer_ref_chars) if cer_ref_chars > 0 else 0.0
    out: Dict[str, Any] = {
        "total": total,
        "top1": int(raw.get("top1", 0)),
        "case_insensitive_top1": int(raw.get("case_insensitive_top1", raw.get("top1", 0))),
        "top5": int(raw.get("top5", 0)),
        "cer_edits": cer_edits,
        "cer_ref_chars": cer_ref_chars,
        "cer": float(cer_val),
        "kspc": float(raw["kspc"]) if raw.get("kspc") is not None else None,
        "first_page_success_rate": (
            float(raw["first_page_success_rate"]) if raw.get("first_page_success_rate") is not None else None
        ),
        "mean_extra_actions": (
            float(raw["mean_extra_actions"]) if raw.get("mean_extra_actions") is not None else None
        ),
        "catastrophic_error_rate": (
            float(raw["catastrophic_error_rate"]) if raw.get("catastrophic_error_rate") is not None else None
        ),
        "cn_target_total": int(raw.get("cn_target_total", 0)),
        "cn_hijack_fp": int(raw.get("cn_hijack_fp", 0)),
    }
    return out


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def pct_str(hits: int, total: int) -> str:
    if total == 0:
        return "0/0 (N/A)"
    return f"{hits}/{total} ({hits * 100.0 / total:.1f}%)"


def pct_val(rate: Optional[float]) -> str:
    if rate is None:
        return "N/A"
    return f"{rate * 100.0:.2f}%"


def esc_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def compute_static_from_predictions(
    system: str,
    dataset_name: str,
    cases: Sequence[Dict[str, Any]],
    preds_by_id: Dict[str, Dict[str, Any]],
    summary_json: Optional[Dict[str, Any]] = None,
) -> StaticSystemMetrics:
    total = 0
    top1 = 0
    top5 = 0
    cn_target_total = 0
    cn_hijack_fp = 0
    latencies: List[float] = []
    by_cat: Dict[str, Dict[str, Any]] = {}
    pred_by_lang: Dict[str, Dict[str, Any]] = {
        lang: {
            "total": 0,
            "top1": 0,
            "case_insensitive_top1": 0,
            "top5": 0,
            "cer_edits": 0,
            "cer_ref_chars": 0,
            "first_page_hits": 0,
            "cn_target_total": 0,
            "cn_hijack_fp": 0,
        }
        for lang in LANGUAGE_SLICE_ORDER
    }

    for case in cases:
        cid = str(case["id"])
        cat = str(case.get("category") or "uncategorized")
        expected = str(case["expected"])
        pred_row = preds_by_id.get(cid)
        pred_text = str(pred_row.get("predicted", "")) if pred_row else ""
        top_cands = [str(x) for x in pred_row.get("top_candidates", [])] if pred_row else []
        if pred_row and "exact" in pred_row:
            is_exact = bool(pred_row["exact"])
        else:
            is_exact = pred_text == expected
        if pred_row and "case_insensitive_exact" in pred_row:
            is_ci_exact = bool(pred_row["case_insensitive_exact"])
        else:
            is_ci_exact = pred_text.lower() == expected.lower()
        in_top5 = expected in top_cands[:5]
        in_first_page = expected in top_cands[:7]
        if pred_row and "cer_edits" in pred_row:
            edit_dist = int(pred_row["cer_edits"])
        else:
            edit_dist = _char_edit_distance(pred_text, expected)
        ref_chars = len(expected)
        lang = classify_target_language(expected)
        is_pure_cn = lang == "pure_cn"
        is_fp = is_pure_cn and contains_ascii_letter(pred_text)

        if pred_row and "latency_ms" in pred_row:
            latencies.append(float(pred_row["latency_ms"]))

        total += 1
        top1 += int(is_exact)
        top5 += int(in_top5)
        if is_pure_cn:
            cn_target_total += 1
            cn_hijack_fp += int(is_fp)

        b = by_cat.setdefault(
            cat,
            {"total": 0, "top1": 0, "top5": 0, "cn_total": 0, "cn_fp": 0},
        )
        b["total"] += 1
        b["top1"] += int(is_exact)
        b["top5"] += int(in_top5)
        if is_pure_cn:
            b["cn_total"] += 1
            b["cn_fp"] += int(is_fp)

        lb = pred_by_lang[lang]
        lb["total"] += 1
        lb["top1"] += int(is_exact)
        lb["case_insensitive_top1"] += int(is_ci_exact)
        lb["top5"] += int(in_top5)
        lb["cer_edits"] += edit_dist
        lb["cer_ref_chars"] += ref_chars
        lb["first_page_hits"] += int(in_first_page)
        if is_pure_cn:
            lb["cn_target_total"] += 1
            lb["cn_hijack_fp"] += int(is_fp)

    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    kspc: Optional[float] = None
    pr_hits: Optional[int] = None
    pr_total: Optional[int] = None
    ci_top1: Optional[int] = None
    cer: Optional[float] = None
    cer_edits: Optional[int] = None
    cer_ref_chars: Optional[int] = None
    first_page_hits: Optional[int] = None
    first_page_success_rate: Optional[float] = None
    reachable_at_1: Optional[float] = None
    reachable_at_2: Optional[float] = None
    reachable_at_3: Optional[float] = None
    mean_extra_actions: Optional[float] = None
    catastrophic_errors: Optional[int] = None
    catastrophic_error_rate: Optional[float] = None
    if summary_json:
        if "kspc" in summary_json:
            kspc = float(summary_json["kspc"])
        if "prefix_reach_hits" in summary_json and "prefix_reach_total" in summary_json:
            pr_hits = int(summary_json["prefix_reach_hits"])
            pr_total = int(summary_json["prefix_reach_total"])
        if "case_insensitive_top1" in summary_json:
            ci_top1 = int(summary_json["case_insensitive_top1"])
        if "cer" in summary_json:
            cer = float(summary_json["cer"])
        if "cer_edits" in summary_json:
            cer_edits = int(summary_json["cer_edits"])
        if "cer_ref_chars" in summary_json:
            cer_ref_chars = int(summary_json["cer_ref_chars"])
        if "first_page_hits" in summary_json:
            first_page_hits = int(summary_json["first_page_hits"])
        if "first_page_success_rate" in summary_json:
            first_page_success_rate = float(summary_json["first_page_success_rate"])
        if "reachable_at_1" in summary_json:
            reachable_at_1 = float(summary_json["reachable_at_1"])
        if "reachable_at_2" in summary_json:
            reachable_at_2 = float(summary_json["reachable_at_2"])
        if "reachable_at_3" in summary_json:
            reachable_at_3 = float(summary_json["reachable_at_3"])
        if "mean_extra_actions" in summary_json:
            mean_extra_actions = float(summary_json["mean_extra_actions"])
        if "catastrophic_errors" in summary_json:
            catastrophic_errors = int(summary_json["catastrophic_errors"])
        if "catastrophic_error_rate" in summary_json:
            catastrophic_error_rate = float(summary_json["catastrophic_error_rate"])
        if "p50_ms" in summary_json:
            p50 = float(summary_json["p50_ms"])
        if "p95_ms" in summary_json:
            p95 = float(summary_json["p95_ms"])
        if not preds_by_id and "total" in summary_json:
            total = int(summary_json["total"])
            top1 = int(summary_json.get("top1", 0))
            top5 = int(summary_json.get("top5", 0))
            cn_target_total = int(summary_json.get("cn_target_total", 0))
            cn_hijack_fp = int(summary_json.get("cn_hijack_fp", 0))

    if preds_by_id and total > 0:
        if first_page_hits is None:
            first_page_hits = sum(
                1
                for case in cases
                if str(case["expected"]) in [str(x) for x in ((preds_by_id.get(str(case["id"])) or {}).get("top_candidates") or [])[:7]]
            )
            first_page_success_rate = first_page_hits / total
        if reachable_at_1 is None:
            reachable_at_1 = top1 / total
        if reachable_at_2 is None:
            r2_hits = sum(
                1
                for case in cases
                if str(case["expected"]) in [str(x) for x in ((preds_by_id.get(str(case["id"])) or {}).get("top_candidates") or [])[:2]]
            )
            reachable_at_2 = r2_hits / total
        if reachable_at_3 is None:
            r3_hits = sum(
                1
                for case in cases
                if str(case["expected"]) in [str(x) for x in ((preds_by_id.get(str(case["id"])) or {}).get("top_candidates") or [])[:3]]
            )
            reachable_at_3 = r3_hits / total

    if ci_top1 is None and preds_by_id:
        ci_top1 = sum(
            1
            for case in cases
            if str((preds_by_id.get(str(case["id"])) or {}).get("predicted", "")).lower()
            == str(case["expected"]).lower()
        )

    summary_cats = (summary_json.get("categories") or {}) if summary_json else {}
    for cat, stats in by_cat.items():
        cs = summary_cats.get(cat)
        if isinstance(cs, dict):
            for f_key in (
                "kspc",
                "cer",
                "first_page_success_rate",
                "reachable_at_1",
                "reachable_at_2",
                "reachable_at_3",
                "mean_extra_actions",
                "catastrophic_error_rate",
            ):
                if f_key in cs:
                    stats[f_key] = float(cs[f_key])
            for i_key in (
                "case_insensitive_top1",
                "first_page_hits",
                "catastrophic_errors",
            ):
                if i_key in cs:
                    stats[i_key] = int(cs[i_key])
            if "prefix_reach_hits" in cs and "prefix_reach_total" in cs:
                stats["prefix_reach_hits"] = int(cs["prefix_reach_hits"])
                stats["prefix_reach_total"] = int(cs["prefix_reach_total"])

    by_language: Dict[str, Dict[str, Any]] = {}
    summary_langs = (summary_json.get("by_language") or {}) if summary_json else {}
    if isinstance(summary_langs, dict) and summary_langs:
        for lang in LANGUAGE_SLICE_ORDER:
            raw_slice = summary_langs.get(lang)
            if isinstance(raw_slice, dict):
                by_language[lang] = _normalize_language_slice_dict(raw_slice)
            else:
                by_language[lang] = _normalize_language_slice_dict({"total": 0})
    elif preds_by_id and cases:
        for lang in LANGUAGE_SLICE_ORDER:
            lb = pred_by_lang[lang]
            lt = int(lb["total"])
            l_ref = int(lb["cer_ref_chars"])
            l_ed = int(lb["cer_edits"])
            by_language[lang] = {
                "total": lt,
                "top1": int(lb["top1"]),
                "case_insensitive_top1": int(lb["case_insensitive_top1"]),
                "top5": int(lb["top5"]),
                "cer_edits": l_ed,
                "cer_ref_chars": l_ref,
                "cer": (l_ed / l_ref) if l_ref > 0 else 0.0,
                "kspc": None,
                "first_page_success_rate": (int(lb["first_page_hits"]) / lt) if lt > 0 else 0.0,
                "mean_extra_actions": None,
                "catastrophic_error_rate": None,
                "cn_target_total": int(lb["cn_target_total"]),
                "cn_hijack_fp": int(lb["cn_hijack_fp"]),
            }

    return StaticSystemMetrics(
        system=system,
        dataset=dataset_name,
        total=total,
        top1=top1,
        top5=top5,
        cn_target_total=cn_target_total,
        cn_hijack_fp=cn_hijack_fp,
        p50_ms=p50,
        p95_ms=p95,
        kspc=kspc,
        prefix_reach_hits=pr_hits,
        prefix_reach_total=pr_total,
        case_insensitive_top1=ci_top1,
        cer=cer,
        cer_edits=cer_edits,
        cer_ref_chars=cer_ref_chars,
        first_page_hits=first_page_hits,
        first_page_success_rate=first_page_success_rate,
        reachable_at_1=reachable_at_1,
        reachable_at_2=reachable_at_2,
        reachable_at_3=reachable_at_3,
        mean_extra_actions=mean_extra_actions,
        catastrophic_errors=catastrophic_errors,
        catastrophic_error_rate=catastrophic_error_rate,
        by_category=by_cat,
        by_language=by_language,
        predictions=preds_by_id,
    )
