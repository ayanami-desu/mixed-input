"""Path constants, core metric dataclasses, and text/static scoring helpers."""

from __future__ import annotations

import json
import math
import secrets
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

DEFAULT_DEV_CORE_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_dev_core.jsonl"
DEFAULT_STATIC_DATASETS: List[Tuple[str, Path]] = [
    ("benchmark_dev_core", DEFAULT_DEV_CORE_DATASET),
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
DEFAULT_WILD_NOISY_SOURCE = DEFAULT_SEALED_OOD_DATASET
DEFAULT_PARAGRAPHS_DATASET = BENCH_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl"
DEFAULT_ARCHIVE_DIR = BENCH_ROOT / "ml" / "artifacts" / "eval"
DEFAULT_EXTERNAL_CACHE_DIR = BENCH_ROOT / "ml" / "cache" / "external_benchmarks"
DEFAULT_STREAMING_WILD_LIMIT = 500
DEFAULT_WILD_NOISY_SEED: Optional[int] = None
DEFAULT_WILD_NOISY_LIMIT = 500

DEV_PROFILE_DIM7_FORBIDDEN_SOURCES: Tuple[Path, ...] = (
    DEFAULT_DEV_CORE_DATASET,
    BENCH_ROOT / "ml" / "data" / "benchmark_heldout.jsonl",
    BENCH_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl",
    DEFAULT_WILD_DATASET,
    DEFAULT_MULTISOURCE_DATASET,
    BENCH_ROOT / "ml" / "data" / "real_multisource_train.jsonl",
    DEFAULT_FLUENCY_DATASET,
    DEFAULT_CN_HIJACK_DATASET,
)


def resolve_wild_noisy_seed(explicit_seed: Optional[int] = None) -> int:
    """Return explicit seed for deterministic debugging, or a fresh run-scoped seed when omitted."""
    if explicit_seed is not None:
        return int(explicit_seed)
    return secrets.randbelow((1 << 31) - 1) + 1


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


def contains_ascii_letter(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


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
        in_top5 = expected in top_cands[:5]
        is_pure_cn = not contains_ascii_letter(expected)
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
        predictions=preds_by_id,
    )
