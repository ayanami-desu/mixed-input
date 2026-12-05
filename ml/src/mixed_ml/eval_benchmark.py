"""Offline evaluation benchmark for Xiaohe Shuangpin + English mixed input."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set


EN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str
    context: str
    hotwords: Sequence[str]
    raw_code: str
    expected: str


@dataclass(frozen=True)
class EvalReport:
    total: int
    exact_match: float
    english_token_f1: float
    casing_accuracy: float
    category_exact_match: Dict[str, float]


def load_benchmark(path: Path) -> List[EvalCase]:
    cases: List[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cases.append(
                EvalCase(
                    case_id=obj["id"],
                    category=obj.get("category", "general"),
                    context=obj.get("context", ""),
                    hotwords=obj.get("hotwords", []),
                    raw_code=obj["raw_code"],
                    expected=obj["expected"],
                )
            )
    return cases


def extract_english_tokens(text: str) -> List[str]:
    return EN_TOKEN_RE.findall(text)


def compute_english_f1(predicted: str, expected: str) -> float:
    pred_set: Set[str] = {t.lower() for t in extract_english_tokens(predicted)}
    exp_set: Set[str] = {t.lower() for t in extract_english_tokens(expected)}
    if not pred_set and not exp_set:
        return 1.0
    if not pred_set or not exp_set:
        return 0.0
    inter = len(pred_set & exp_set)
    if inter == 0:
        return 0.0
    precision = inter / len(pred_set)
    recall = inter / len(exp_set)
    return 2 * precision * recall / (precision + recall)


def compute_casing_score(predicted: str, expected: str) -> float:
    exp_tokens = extract_english_tokens(expected)
    if not exp_tokens:
        return 1.0
    pred_map = {t.lower(): t for t in extract_english_tokens(predicted)}
    correct = sum(1 for tok in exp_tokens if pred_map.get(tok.lower()) == tok)
    return correct / len(exp_tokens)


def evaluate_predictions(
    cases: Sequence[EvalCase], predictor: Callable[[EvalCase], str]
) -> EvalReport:
    total = len(cases)
    if total == 0:
        return EvalReport(0, 0.0, 0.0, 0.0, {})

    exact_hits = 0
    f1_sum = 0.0
    casing_sum = 0.0
    cat_hits: Dict[str, int] = {}
    cat_total: Dict[str, int] = {}

    for case in cases:
        pred = predictor(case).strip()
        exp = case.expected.strip()
        is_exact = int(pred == exp)
        exact_hits += is_exact
        f1_sum += compute_english_f1(pred, exp)
        casing_sum += compute_casing_score(pred, exp)
        cat_hits[case.category] = cat_hits.get(case.category, 0) + is_exact
        cat_total[case.category] = cat_total.get(case.category, 0) + 1

    cat_acc = {cat: cat_hits[cat] / cat_total[cat] for cat in sorted(cat_total)}
    return EvalReport(
        total=total,
        exact_match=exact_hits / total,
        english_token_f1=f1_sum / total,
        casing_accuracy=casing_sum / total,
        category_exact_match=cat_acc,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a MixedInput prediction JSONL against benchmark_seed.jsonl."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Optional JSONL with {id, predicted}. If omitted, runs an echo sanity check.",
    )
    args = parser.parse_args()

    cases = load_benchmark(args.dataset)
    if args.predictions:
        pred_map: Dict[str, str] = {}
        with args.predictions.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    pred_map[row["id"]] = row["predicted"]
        predictor = lambda c: pred_map.get(c.case_id, "")
    else:
        predictor = lambda c: c.raw_code

    report = evaluate_predictions(cases, predictor)
    print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
