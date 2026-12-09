#!/usr/bin/env python3
"""External Chinese-English code-switching benchmark adapter & evaluator.

Evaluates MixedInput against two external academic code-switching corpora WITHOUT
committing any third-party raw data into this repository:

  1. ChiEngMixBench (LingLing0117/ChiEngMixBench, arXiv:2601.16217, CC BY-NC 4.0)
     - 1,706 audited AI/CS Chinese-English terminology pairs
       (`data/mcp/mcp_collection_annotated_1706.json`, including 1,167 strict pairs)
  2. CodeSwitchingResearch (lfang1/CodeSwitchingResearch, EMNLP 2020)
     - 1,476 real human CSSA BBS Chinese-English code-switched sentences +
       1,476 syntactically matched pure-Chinese control sentences
       (`11152019_two_entropies_appended_input_R_v4.csv`)

Raw datasets are cloned or read from a local cache directory outside git
(default: ~/.cache/mixed-input/external_benchmarks) and converted on the fly
inside a temporary directory before invoking `mixed-bench --mode static`.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from mixed_ml.build_wild_blind import (
    CJK_RE,
    CLAUSE_SPLIT_RE,
    EN_WORD_RE,
    STRICT_CLAUSE_RE,
    STRICT_RAW_CODE_RE,
    build_encoder,
    load_canonical_english_map,
)
from mixed_ml.collect_github_corpus import (
    DEFAULT_LEXICON_BIN,
    REPO_ROOT,
    normalize_pangu,
)

CHIENG_REPO_URL = "https://github.com/LingLing0117/ChiEngMixBench.git"
LFANG_REPO_URL = "https://github.com/lfang1/CodeSwitchingResearch.git"

CHIENG_REL_JSON = Path("data/mcp/mcp_collection_annotated_1706.json")
LFANG_REL_CSV = Path("11152019_two_entropies_appended_input_R_v4.csv")

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mixed-input" / "external_benchmarks"
DEFAULT_BENCH_BIN = REPO_ROOT / "macos" / ".build" / "release" / "mixed-bench"
DEFAULT_SCHEME = REPO_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_GRAM = Path.home() / "Library" / "Application Support" / "MixedInput" / "wanxiang-lts-zh-hans.gram"
DEFAULT_EN_LM = Path.home() / "Library" / "Application Support" / "MixedInput" / "en_lm.bin"
DEFAULT_NEURAL_LM = (
    Path.home() / "Library" / "Application Support" / "MixedInput" / "models" / "neural_lm.mlmodelc"
)

CJK_PUNCT_CLASS = r"，。！？；：、（）【】《》“”‘’—…·"
ADJ_EN_WORDS_RE = re.compile(r"[A-Za-z]+\s+[A-Za-z]+")


@dataclass
class ConversionStats:
    name: str
    source_rows: int = 0
    converted: int = 0
    oov_en_cases: int = 0
    skipped_adjacent_en: int = 0
    skipped_no_valid_clause: int = 0
    skipped_encode_fail: int = 0
    skipped_duplicate: int = 0
    by_category: Dict[str, int] = field(default_factory=dict)


def detokenize_stanford_zh_en(text: str) -> str:
    """Restore natural Chinese-English spacing from Stanford-segmented text.

    Removes artificial token-boundary spaces between CJK characters and around
    CJK punctuation, preserves single spaces between ASCII words, and applies
    standard Pangu spacing at CJK/English boundaries.
    """
    if not text:
        return ""
    s = re.sub(r"\s+", " ", text).strip()
    if not s:
        return ""
    # Remove spaces between CJK chars / CJK punctuation
    s = re.sub(rf"(?<=[\u4e00-\u9fff{CJK_PUNCT_CLASS}])\s+(?=[\u4e00-\u9fff{CJK_PUNCT_CLASS}])", "", s)
    # Remove spaces adjacent to CJK punctuation
    s = re.sub(rf"\s+(?=[{CJK_PUNCT_CLASS}])", "", s)
    s = re.sub(rf"(?<=[{CJK_PUNCT_CLASS}])\s+", "", s)
    # Remove spaces before ASCII closing punct and after ASCII opening punct
    s = re.sub(r"\s+([,.;:!?)\]\}])", r"\1", s)
    s = re.sub(r"([(\[\{])\s+", r"\1", s)
    return normalize_pangu(s)


def _split_clean_clauses(text: str) -> List[str]:
    out: List[str] = []
    for seg in CLAUSE_SPLIT_RE.split(text):
        cleaned = normalize_pangu(seg)
        if cleaned:
            out.append(cleaned)
    return out


def _contains_oov_en(clause: str, en_known: Set[str]) -> bool:
    for tok in EN_WORD_RE.findall(clause):
        if tok.lower() not in en_known:
            return True
    return False


def _has_short_en(clause: str, max_len: int = 4) -> bool:
    return any(len(tok) <= max_len for tok in EN_WORD_RE.findall(clause))


def convert_chieng_mix(
    json_path: Path,
    encoder: Any,
    en_known: Set[str],
    split: str = "all",
    include_cn_control: bool = True,
) -> Tuple[List[Dict[str, Any]], ConversionStats, List[Dict[str, Any]], ConversionStats]:
    """Convert ChiEngMixBench JSON into mixed target cases and optional pure-CN controls."""
    records = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected JSON list in {json_path}")

    mixed_cases: List[Dict[str, Any]] = []
    cn_cases: List[Dict[str, Any]] = []
    mixed_stats = ConversionStats(name=f"chieng_mix_{split}")
    cn_stats = ConversionStats(name="chieng_cn_control")
    seen_mixed: Set[Tuple[str, str]] = set()
    seen_cn: Set[Tuple[str, str]] = set()
    cat_counts: collections.Counter[str] = collections.Counter()
    cn_cat_counts: collections.Counter[str] = collections.Counter()

    for idx, item in enumerate(records, start=1):
        if not isinstance(item, dict):
            continue
        is_strict = bool(item.get("primary_analysis_included", False))
        if split == "strict" and not is_strict:
            continue

        mixed_stats.source_rows += 1
        sent_a = normalize_pangu(str(item.get("sentence_A") or ""))
        term = str(item.get("target_term") or "").strip()
        prefix = normalize_pangu(str(item.get("prefix") or ""))
        rec_id = item.get("id", idx)

        prev_ctx = prefix[-32:] if prefix else ""
        matched_case: Optional[Dict[str, Any]] = None
        saw_adj_en = False
        saw_encode_fail = False

        for seg in _split_clean_clauses(sent_a):
            contains_target = bool(term) and (term.lower() in seg.lower())
            has_en = bool(EN_WORD_RE.search(seg))
            if (contains_target or (not term and has_en)) and STRICT_CLAUSE_RE.fullmatch(seg):
                if ADJ_EN_WORDS_RE.search(seg):
                    saw_adj_en = True
                elif len(CJK_RE.findall(seg)) >= 2:
                    raw = encoder.encode_clause(seg)
                    if raw and STRICT_RAW_CODE_RE.fullmatch(raw) and 4 <= len(raw) <= 64:
                        dedup_key = (prev_ctx, seg)
                        if dedup_key in seen_mixed:
                            mixed_stats.skipped_duplicate += 1
                            matched_case = {}
                            break
                        seen_mixed.add(dedup_key)
                        is_oov = _contains_oov_en(seg, en_known)
                        tier = "strict" if is_strict else "extended"
                        vocab_tag = "oov" if is_oov else "in_vocab"
                        category = f"{tier}_{vocab_tag}"
                        matched_case = {
                            "id": f"chieng_a_{rec_id}",
                            "category": category,
                            "raw_code": raw,
                            "expected": seg,
                            "preceding_text": prev_ctx,
                            "hotwords": [],
                        }
                        if is_oov:
                            mixed_stats.oov_en_cases += 1
                        cat_counts[category] += 1
                        break
                    else:
                        saw_encode_fail = True
            prev_ctx = (f"{prev_ctx}，{seg}" if prev_ctx else seg)[-32:]

        if matched_case:
            mixed_cases.append(matched_case)
            mixed_stats.converted += 1
        elif matched_case is None:
            if saw_adj_en:
                mixed_stats.skipped_adjacent_en += 1
            elif saw_encode_fail:
                mixed_stats.skipped_encode_fail += 1
            else:
                mixed_stats.skipped_no_valid_clause += 1

        # Optional pure-CN control from sentence_B (same AI/CS minimal-pair context)
        if include_cn_control:
            cn_stats.source_rows += 1
            sent_b = normalize_pangu(str(item.get("sentence_B") or ""))
            prev_b = prefix[-32:] if prefix else ""
            cn_added = False
            cn_enc_fail = False
            for seg in _split_clean_clauses(sent_b):
                if (
                    STRICT_CLAUSE_RE.fullmatch(seg)
                    and not EN_WORD_RE.search(seg)
                    and len(CJK_RE.findall(seg)) >= 3
                ):
                    raw_b = encoder.encode_clause(seg)
                    if raw_b and STRICT_RAW_CODE_RE.fullmatch(raw_b) and 4 <= len(raw_b) <= 64:
                        dkey = (prev_b, seg)
                        if dkey in seen_cn:
                            cn_stats.skipped_duplicate += 1
                            cn_added = True
                            break
                        seen_cn.add(dkey)
                        cn_cat = "strict_cn" if is_strict else "extended_cn"
                        cn_cases.append({
                            "id": f"chieng_b_{rec_id}",
                            "category": cn_cat,
                            "raw_code": raw_b,
                            "expected": seg,
                            "preceding_text": prev_b,
                            "hotwords": [],
                        })
                        cn_stats.converted += 1
                        cn_cat_counts[cn_cat] += 1
                        cn_added = True
                        break
                    else:
                        cn_enc_fail = True
                prev_b = (f"{prev_b}，{seg}" if prev_b else seg)[-32:]
            if not cn_added:
                if cn_enc_fail:
                    cn_stats.skipped_encode_fail += 1
                else:
                    cn_stats.skipped_no_valid_clause += 1

    mixed_stats.by_category = dict(sorted(cat_counts.items()))
    cn_stats.by_category = dict(sorted(cn_cat_counts.items()))
    return mixed_cases, mixed_stats, cn_cases, cn_stats


def convert_lfang1_corpus(
    csv_path: Path,
    encoder: Any,
    en_known: Set[str],
    include_non_cs: bool = True,
) -> Tuple[List[Dict[str, Any]], ConversionStats, List[Dict[str, Any]], ConversionStats]:
    """Convert lfang1/CodeSwitchingResearch CSV into CS and paired Non-CS cases."""
    cs_cases: List[Dict[str, Any]] = []
    non_cs_cases: List[Dict[str, Any]] = []
    cs_stats = ConversionStats(name="lfang1_cs")
    non_cs_stats = ConversionStats(name="lfang1_non_cs")
    seen_cs: Set[Tuple[str, str]] = set()
    seen_non: Set[Tuple[str, str]] = set()
    cs_cats: collections.Counter[str] = collections.Counter()
    non_cats: collections.Counter[str] = collections.Counter()

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, row in enumerate(reader, start=1):
            sent_type = (row.get("sent_type") or "").strip()
            univ = (row.get("university") or "UNK").strip().lower()
            sent_id = (row.get("sent_id") or str(row_idx)).strip()

            if sent_type == "code-switch":
                cs_stats.source_rows += 1
                raw_sent = detokenize_stanford_zh_en(row.get("original_sentence") or "")
                cs_word = (row.get("first_cs_word_form") or "").strip().lower()
                clauses = _split_clean_clauses(raw_sent)

                # Prefer the clause containing first_cs_word_form, else first mixed clause
                candidate_indices: List[int] = []
                if cs_word:
                    for i, seg in enumerate(clauses):
                        if cs_word in seg.lower() and EN_WORD_RE.search(seg):
                            candidate_indices.append(i)
                for i, seg in enumerate(clauses):
                    if i not in candidate_indices and EN_WORD_RE.search(seg):
                        candidate_indices.append(i)

                added = False
                saw_adj_en = False
                saw_enc_fail = False
                for i in candidate_indices:
                    seg = clauses[i]
                    if not STRICT_CLAUSE_RE.fullmatch(seg):
                        continue
                    if ADJ_EN_WORDS_RE.search(seg):
                        saw_adj_en = True
                        continue
                    if len(CJK_RE.findall(seg)) < 2:
                        continue
                    raw = encoder.encode_clause(seg)
                    if not (raw and STRICT_RAW_CODE_RE.fullmatch(raw) and 4 <= len(raw) <= 64):
                        saw_enc_fail = True
                        continue
                    prev_ctx = "，".join(clauses[:i])[-32:] if i > 0 else ""
                    dkey = (prev_ctx, seg)
                    if dkey in seen_cs:
                        cs_stats.skipped_duplicate += 1
                        added = True
                        break
                    seen_cs.add(dkey)
                    is_oov = _contains_oov_en(seg, en_known)
                    if is_oov:
                        category = "cs_oov"
                        cs_stats.oov_en_cases += 1
                    elif _has_short_en(seg, max_len=4):
                        category = "cs_short_en_in_vocab"
                    else:
                        category = "cs_regular_en_in_vocab"
                    cs_cases.append({
                        "id": f"lfang_cs_{univ}_{sent_id}",
                        "category": category,
                        "raw_code": raw,
                        "expected": seg,
                        "preceding_text": prev_ctx,
                        "hotwords": [],
                    })
                    cs_stats.converted += 1
                    cs_cats[category] += 1
                    added = True
                    break

                if not added:
                    if saw_adj_en:
                        cs_stats.skipped_adjacent_en += 1
                    elif saw_enc_fail:
                        cs_stats.skipped_encode_fail += 1
                    else:
                        cs_stats.skipped_no_valid_clause += 1

            elif sent_type == "non-code-switch" and include_non_cs:
                non_cs_stats.source_rows += 1
                raw_sent = detokenize_stanford_zh_en(row.get("translation") or "")
                clauses = _split_clean_clauses(raw_sent)
                added = False
                saw_enc_fail = False
                for i, seg in enumerate(clauses):
                    if (
                        STRICT_CLAUSE_RE.fullmatch(seg)
                        and not EN_WORD_RE.search(seg)
                        and len(CJK_RE.findall(seg)) >= 3
                    ):
                        raw = encoder.encode_clause(seg)
                        if not (raw and STRICT_RAW_CODE_RE.fullmatch(raw) and 4 <= len(raw) <= 64):
                            saw_enc_fail = True
                            continue
                        prev_ctx = "，".join(clauses[:i])[-32:] if i > 0 else ""
                        dkey = (prev_ctx, seg)
                        if dkey in seen_non:
                            non_cs_stats.skipped_duplicate += 1
                            added = True
                            break
                        seen_non.add(dkey)
                        category = f"pure_cn_{univ}"
                        non_cs_cases.append({
                            "id": f"lfang_cn_{univ}_{sent_id}",
                            "category": category,
                            "raw_code": raw,
                            "expected": seg,
                            "preceding_text": prev_ctx,
                            "hotwords": [],
                        })
                        non_cs_stats.converted += 1
                        non_cats[category] += 1
                        added = True
                        break
                if not added:
                    if saw_enc_fail:
                        non_cs_stats.skipped_encode_fail += 1
                    else:
                        non_cs_stats.skipped_no_valid_clause += 1

    cs_stats.by_category = dict(sorted(cs_cats.items()))
    non_cs_stats.by_category = dict(sorted(non_cats.items()))
    return cs_cases, cs_stats, non_cs_cases, non_cs_stats


def resolve_repo_dir(
    explicit_dir: Optional[Path],
    cache_dir: Path,
    repo_name: str,
    repo_url: str,
    expected_rel_file: Path,
    allow_fetch: bool,
) -> Path:
    """Locate an external dataset repo locally, optionally shallow-cloning into cache_dir."""
    candidates: List[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.append(cache_dir / repo_name)
    candidates.append(Path("/tmp") / repo_name)

    for cand in candidates:
        if (cand / expected_rel_file).exists():
            return cand

    if not allow_fetch:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"External dataset '{repo_name}' not found (checked: {tried}). "
            f"Pass --fetch to shallow-clone into {cache_dir / repo_name}, "
            f"or clone {repo_url} manually."
        )

    target = explicit_dir if explicit_dir is not None else (cache_dir / repo_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(
            f"Target directory {target} exists but lacks {expected_rel_file}. "
            f"Remove it or point to a valid clone of {repo_url}."
        )
    print(f"[fetch] Cloning {repo_url} -> {target} ...", file=sys.stderr)
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target)],
        check=True,
    )
    if not (target / expected_rel_file).exists():
        raise FileNotFoundError(f"Cloned {repo_url} but missing expected file {expected_rel_file}")
    return target


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_mixed_bench_static(
    binary: Path,
    dataset_path: Path,
    summary_json_path: Path,
    lexicon_bin: Path,
    scheme_path: Path,
    gram_path: Optional[Path],
    en_lm_path: Optional[Path] = None,
    neural_lm_path: Optional[Path] = None,
    no_fuzzy: bool = False,
    sealed: bool = True,
) -> Dict[str, Any]:
    """Run `mixed-bench --mode static` and return parsed JSON summary."""
    cmd: List[str] = [
        str(binary),
        "--mode", "static",
        "--lexicon-bin", str(lexicon_bin),
        "--scheme", str(scheme_path),
        "--dataset", str(dataset_path),
        "--summary-json", str(summary_json_path),
    ]
    if gram_path and gram_path.exists():
        cmd.extend(["--gram", str(gram_path)])
    if en_lm_path and en_lm_path.exists():
        cmd.extend(["--en-lm", str(en_lm_path)])
    if neural_lm_path and neural_lm_path.exists():
        cmd.extend(["--neural-lm", str(neural_lm_path)])
    else:
        cmd.append("--no-neural-lm")
    if no_fuzzy:
        cmd.append("--no-fuzzy")
    if sealed:
        cmd.append("--sealed")

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"mixed-bench failed (exit={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(summary_json_path.read_text(encoding="utf-8"))


def _pct(num: int, den: int) -> str:
    if den <= 0:
        return "0/0 (0.0%)"
    return f"{num}/{den} ({100.0 * num / den:.1f}%)"


def render_markdown_report(
    stats_list: Sequence[ConversionStats],
    results_by_dataset: Dict[str, Dict[str, Dict[str, Any]]],
    engine_labels: Sequence[str],
) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: List[str] = [
        "# External Chinese-English Code-Switching Benchmark Scorecard",
        "",
        f"- Generated: `{now_str}`",
        "- External sources (kept out of git): `LingLing0117/ChiEngMixBench` (1,706) + `lfang1/CodeSwitchingResearch` (1,476 CS + 1,476 Non-CS)",
        "- Evaluation discipline: `hotwords: []`, zero OOV cherry-picking, aggregate-only (`--sealed`)",
        "",
        "## Conversion Yield Summary",
        "",
        "| Benchmark Slice | Source Rows | Converted Clauses | Contains OOV EN | Skipped Adj-EN | Skipped Other/Dup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for st in stats_list:
        other_skip = st.skipped_no_valid_clause + st.skipped_encode_fail + st.skipped_duplicate
        lines.append(
            f"| `{st.name}` | {st.source_rows:,} | {st.converted:,} | {st.oov_en_cases:,} "
            f"| {st.skipped_adjacent_en:,} | {other_skip:,} |"
        )
    lines.append("")

    lines.extend([
        "## Aggregate Accuracy & Latency",
        "",
        "| Benchmark Slice | Engine | N | Top-1 | CI-Top1 | Top-5 | CER | CN-Hijack FPR | P50 / P95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for st in stats_list:
        ds_res = results_by_dataset.get(st.name, {})
        for label in engine_labels:
            s = ds_res.get(label)
            if not s:
                continue
            total = int(s.get("total", 0))
            t1 = int(s.get("top1", 0))
            ci1 = int(s.get("case_insensitive_top1", t1))
            t5 = int(s.get("top5", 0))
            cer = float(s.get("cer", 0.0)) * 100.0
            cn_tot = int(s.get("cn_target_total", 0))
            cn_fp = int(s.get("cn_hijack_fp", 0))
            cn_str = _pct(cn_fp, cn_tot) if cn_tot > 0 else "-"
            p50 = float(s.get("p50_ms", 0.0))
            p95 = float(s.get("p95_ms", 0.0))
            lines.append(
                f"| `{st.name}` | `{label}` | {total:,} | {_pct(t1, total)} | {_pct(ci1, total)} "
                f"| {_pct(t5, total)} | {cer:.2f}% | {cn_str} | {p50:.3f} / {p95:.3f} ms |"
            )
    lines.append("")

    # Per-category breakdown for primary mixed slices
    primary_label = engine_labels[-1] if engine_labels else ""
    for st in stats_list:
        ds_res = results_by_dataset.get(st.name, {})
        s = ds_res.get(primary_label)
        if not s:
            continue
        by_cat = s.get("categories") or s.get("by_category") or {}
        if len(by_cat) <= 1:
            continue
        lines.extend([
            f"### Per-Category Breakdown — `{st.name}` (`{primary_label}`)",
            "",
            "| Category | N | Top-1 | CI-Top1 | Top-5 | CER | CN-FP |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cat_name in sorted(by_cat.keys()):
            c = by_cat[cat_name]
            ct = int(c.get("total", 0))
            c1 = int(c.get("top1", 0))
            cci = int(c.get("case_insensitive_top1", c1))
            c5 = int(c.get("top5", 0))
            ccer = float(c.get("cer", 0.0)) * 100.0
            ccn_t = int(c.get("cn_target_total", 0))
            ccn_fp = int(c.get("cn_hijack_fp", 0))
            ccn_str = _pct(ccn_fp, ccn_t) if ccn_t > 0 else "-"
            lines.append(
                f"| `{cat_name}` | {ct:,} | {_pct(c1, ct)} | {_pct(cci, ct)} "
                f"| {_pct(c5, ct)} | {ccer:.2f}% | {ccn_str} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run MixedInput evaluation on external ChiEngMixBench + lfang1/CodeSwitchingResearch corpora (no raw data in git)."
    )
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local cache dir outside git for cloned repos")
    p.add_argument("--chieng-dir", type=Path, default=None, help="Existing local clone of LingLing0117/ChiEngMixBench")
    p.add_argument("--lfang-dir", type=Path, default=None, help="Existing local clone of lfang1/CodeSwitchingResearch")
    p.add_argument("--fetch", action="store_true", help="Shallow-clone missing external repos into --cache-dir")
    p.add_argument(
        "--datasets",
        choices=("both", "chieng", "lfang"),
        default="both",
        help="Which external datasets to evaluate (default: both)",
    )
    p.add_argument(
        "--chieng-split",
        choices=("all", "strict"),
        default="all",
        help="ChiEngMixBench subset: all (1,706) or strict (1,167) (default: all)",
    )
    p.add_argument("--no-cn-control", action="store_true", help="Skip pure-CN control slices (sentence_B / non-code-switch)")
    p.add_argument(
        "--engine",
        choices=("both", "stat", "ane"),
        default="both",
        help="Engine modes to run: stat, ane, or both (default: both)",
    )
    p.add_argument("--compare-no-fuzzy", action="store_true", help="Also run --no-fuzzy alongside Full")
    p.add_argument("--bench-bin", type=Path, default=DEFAULT_BENCH_BIN, help="Path to Release mixed-bench binary")
    p.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN, help="Path to lexicon.bin")
    p.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME, help="Path to xiaohe.json")
    p.add_argument("--gram", type=Path, default=DEFAULT_GRAM, help="Path to .gram language model")
    p.add_argument("--en-lm", type=Path, default=DEFAULT_EN_LM, help="Path to en_lm.bin English statistical LM")
    p.add_argument("--no-en-lm", action="store_true", help="Disable en_lm.bin even if present at default path")
    p.add_argument("--neural-lm", type=Path, default=DEFAULT_NEURAL_LM, help="Path to neural_lm.mlmodelc")
    p.add_argument("--output", type=Path, default=None, help="Write Markdown report to this file")
    p.add_argument("--json-output", type=Path, default=None, help="Write aggregate JSON results to this file")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.bench_bin.exists():
        print(
            f"[error] mixed-bench binary not found at {args.bench_bin}. "
            "Build it first with: (cd macos && swift build -c release --product mixed-bench)",
            file=sys.stderr,
        )
        return 2
    if not args.lexicon_bin.exists():
        print(f"[error] lexicon.bin not found at {args.lexicon_bin}", file=sys.stderr)
        return 2

    chieng_json: Optional[Path] = None
    lfang_csv: Optional[Path] = None
    if args.datasets in ("both", "chieng"):
        chieng_dir = resolve_repo_dir(
            args.chieng_dir, args.cache_dir, "ChiEngMixBench", CHIENG_REPO_URL, CHIENG_REL_JSON, args.fetch
        )
        chieng_json = chieng_dir / CHIENG_REL_JSON
    if args.datasets in ("both", "lfang"):
        lfang_dir = resolve_repo_dir(
            args.lfang_dir, args.cache_dir, "CodeSwitchingResearch", LFANG_REPO_URL, LFANG_REL_CSV, args.fetch
        )
        lfang_csv = lfang_dir / LFANG_REL_CSV

    print(f"[init] Loading Xiaohe encoder & EN vocab from {args.lexicon_bin} ...", file=sys.stderr)
    encoder = build_encoder(args.lexicon_bin)
    en_known = set(load_canonical_english_map(args.lexicon_bin).keys())

    datasets_to_eval: List[Tuple[ConversionStats, List[Dict[str, Any]]]] = []
    include_cn = not args.no_cn_control

    if chieng_json is not None:
        m_cases, m_stats, cn_cases, cn_stats = convert_chieng_mix(
            chieng_json, encoder, en_known, split=args.chieng_split, include_cn_control=include_cn
        )
        datasets_to_eval.append((m_stats, m_cases))
        if include_cn and cn_cases:
            datasets_to_eval.append((cn_stats, cn_cases))

    if lfang_csv is not None:
        cs_cases, cs_stats, non_cases, non_stats = convert_lfang1_corpus(
            lfang_csv, encoder, en_known, include_non_cs=include_cn
        )
        datasets_to_eval.append((cs_stats, cs_cases))
        if include_cn and non_cases:
            datasets_to_eval.append((non_stats, non_cases))

    engine_specs: List[Tuple[str, Optional[Path], bool]] = []
    want_stat = args.engine in ("both", "stat")
    want_ane = args.engine in ("both", "ane")
    if want_ane and not args.neural_lm.exists():
        print(f"[warn] CoreML neural LM not found at {args.neural_lm}; skipping ANE mode.", file=sys.stderr)
        want_ane = False

    if want_stat:
        if args.compare_no_fuzzy:
            engine_specs.append(("Stat (No-Fuzzy)", None, True))
        engine_specs.append(("Stat (Full)", None, False))
    if want_ane:
        if args.compare_no_fuzzy:
            engine_specs.append(("CoreML ANE (No-Fuzzy)", args.neural_lm, True))
        engine_specs.append(("CoreML ANE (Full)", args.neural_lm, False))

    if not engine_specs:
        print("[error] No runnable engine configuration selected.", file=sys.stderr)
        return 2

    results_by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    with tempfile.TemporaryDirectory(prefix="mixed_ext_cs_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        for st, cases in datasets_to_eval:
            ds_path = tmpdir / f"{st.name}.jsonl"
            write_jsonl(ds_path, cases)
            results_by_dataset[st.name] = {}
            for label, nlm_path, no_fuzzy in engine_specs:
                safe_lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", label).strip("_")
                sum_path = tmpdir / f"{st.name}_{safe_lbl}_summary.json"
                print(f"[eval] {st.name} ({len(cases)} cases) | {label} ...", file=sys.stderr)
                summary = run_mixed_bench_static(
                    binary=args.bench_bin,
                    dataset_path=ds_path,
                    summary_json_path=sum_path,
                    lexicon_bin=args.lexicon_bin,
                    scheme_path=args.scheme,
                    gram_path=args.gram if args.gram.exists() else None,
                    en_lm_path=None if args.no_en_lm else (args.en_lm if args.en_lm.exists() else None),
                    neural_lm_path=nlm_path,
                    no_fuzzy=no_fuzzy,
                    sealed=True,
                )
                results_by_dataset[st.name][label] = summary

    stats_list = [st for st, _ in datasets_to_eval]
    engine_labels = [lbl for lbl, _, _ in engine_specs]
    report_md = render_markdown_report(stats_list, results_by_dataset, engine_labels)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_md, encoding="utf-8")
        print(f"[done] Wrote Markdown report to {args.output}", file=sys.stderr)
    else:
        print(report_md)

    if args.json_output is not None:
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "conversion_stats": [
                {
                    "name": st.name,
                    "source_rows": st.source_rows,
                    "converted": st.converted,
                    "oov_en_cases": st.oov_en_cases,
                    "skipped_adjacent_en": st.skipped_adjacent_en,
                    "skipped_no_valid_clause": st.skipped_no_valid_clause,
                    "skipped_encode_fail": st.skipped_encode_fail,
                    "skipped_duplicate": st.skipped_duplicate,
                    "by_category": st.by_category,
                }
                for st in stats_list
            ],
            "results": results_by_dataset,
        }
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[done] Wrote JSON summary to {args.json_output}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
