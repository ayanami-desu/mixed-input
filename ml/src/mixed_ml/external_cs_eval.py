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

Raw datasets are cloned or read from a local gitignored cache directory
(default: ml/cache/external_benchmarks) and converted on the fly
inside a temporary directory before invoking `mixed-bench --mode static`.
"""

from __future__ import annotations

import collections
import csv
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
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
CHIENG_PINNED_COMMIT = "43412c3810b50b6d29ebc60877d650c0bc6d1b87"
LFANG_REPO_URL = "https://github.com/lfang1/CodeSwitchingResearch.git"
LFANG_PINNED_COMMIT = "80757512bc86c386302269f070b2a5e7fe57dfa2"

CHIENG_REL_JSON = Path("data/mcp/mcp_collection_annotated_1706.json")
LFANG_REL_CSV = Path("11152019_two_entropies_appended_input_R_v4.csv")

DEFAULT_CACHE_DIR = REPO_ROOT / "ml" / "cache" / "external_benchmarks"
DEFAULT_BENCH_BIN = REPO_ROOT / "macos" / ".build" / "release" / "mixed-bench"
DEFAULT_SCHEME = REPO_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_MODELS_DIR = Path.home() / "Library" / "Application Support" / "MixedInput" / "models" / "neural"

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
                            "context": prev_ctx,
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
                            "context": prev_b,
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
                        "context": prev_ctx,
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
                            "context": prev_ctx,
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


def inspect_git_repo(repo_dir: Path, pinned_commit: Optional[str] = None) -> Dict[str, Any]:
    """Inspect a local repository directory's Git HEAD SHA and dirty status."""
    git_marker = repo_dir / ".git"
    if not git_marker.exists():
        return {
            "path": str(repo_dir),
            "pinned_commit": pinned_commit,
            "commit": None,
            "dirty": None,
            "verified": False,
            "status": "unverified_no_git",
        }

    commit: Optional[str] = None
    dirty: Optional[bool] = None
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=False,
        )
        if head_proc.returncode == 0:
            commit = (head_proc.stdout or "").strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None

    if commit is not None:
        try:
            st_proc = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(repo_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
                check=False,
            )
            if st_proc.returncode == 0:
                dirty = bool((st_proc.stdout or "").strip())
        except (OSError, subprocess.SubprocessError):
            dirty = None

    if commit is None:
        status = "unverified"
        verified = False
    elif pinned_commit and commit != pinned_commit:
        status = "commit_mismatch"
        verified = False
    elif dirty:
        status = "dirty"
        verified = False
    else:
        status = "verified"
        verified = True

    return {
        "path": str(repo_dir),
        "pinned_commit": pinned_commit,
        "commit": commit,
        "dirty": dirty,
        "verified": verified,
        "status": status,
    }


def resolve_repo_dir(
    explicit_dir: Optional[Path],
    cache_dir: Path,
    repo_name: str,
    repo_url: str,
    expected_rel_file: Path,
    allow_fetch: bool,
    pinned_commit: Optional[str] = None,
    allow_unpinned_external: bool = False,
) -> Path:
    """Locate an external dataset repo locally, verifying pinned commit SHA or cloning pinned revision."""
    candidates: List[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.append(cache_dir / repo_name)
    candidates.append(Path("/tmp") / repo_name)

    for cand in candidates:
        if (cand / expected_rel_file).exists():
            if pinned_commit and not allow_unpinned_external:
                meta = inspect_git_repo(cand, pinned_commit=pinned_commit)
                if meta["commit"] is None:
                    raise RuntimeError(
                        f"Cached external repo '{repo_name}' at {cand} has no .git metadata "
                        f"(cannot verify pinned commit {pinned_commit}). "
                        "Pass --allow-unpinned-external to override."
                    )
                if meta["commit"] != pinned_commit:
                    raise RuntimeError(
                        f"Cached external repo '{repo_name}' at {cand} is at commit {meta['commit']}, "
                        f"expected pinned commit {pinned_commit}. "
                        "Checkout the pinned commit or pass --allow-unpinned-external to override."
                    )
            return cand

    if not allow_fetch:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"External dataset '{repo_name}' not found (checked: {tried}). "
            f"Pass --fetch-external to clone pinned commit into {cache_dir / repo_name}, "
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
    if pinned_commit:
        subprocess.run(
            ["git", "clone", "--no-checkout", repo_url, str(target)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(target), "checkout", "--detach", pinned_commit],
            check=True,
        )
    else:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target)],
            check=True,
        )
    if not (target / expected_rel_file).exists():
        raise FileNotFoundError(f"Cloned {repo_url} but missing expected file {expected_rel_file}")
    if pinned_commit and not allow_unpinned_external:
        meta = inspect_git_repo(target, pinned_commit=pinned_commit)
        if meta["commit"] != pinned_commit:
            raise RuntimeError(
                f"Cloned external repo '{repo_name}' at {target} resolved to {meta['commit']}, "
                f"expected pinned commit {pinned_commit}."
            )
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
    models_dir: Optional[Path] = None,
    no_fuzzy: bool = False,
    sealed: bool = True,
    strict_assets: bool = False,
    hotwords_path: Optional[Path] = None,
    noise_path: Optional[Path] = None,
    noise_mode: str = "filtered",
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
    if models_dir is not None:
        cmd.extend(["--models-dir", str(models_dir)])
    if strict_assets:
        cmd.append("--strict-assets")
    if hotwords_path is not None and hotwords_path.exists():
        cmd.extend(["--hotwords", str(hotwords_path)])
    if noise_path is not None and noise_path.exists():
        cmd.extend(["--workspace-noise", str(noise_path), "--noise-mode", noise_mode])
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


def evaluate_external_cs(
    *,
    bench_bin: Path,
    lexicon_bin: Path,
    scheme_path: Path,
    models_dir: Optional[Path],
    work_dir: Path,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    chieng_dir: Optional[Path] = None,
    lfang_dir: Optional[Path] = None,
    datasets: str = "both",
    chieng_split: str = "all",
    include_cn_control: bool = True,
    fetch: bool = False,
    with_no_fuzzy: bool = False,
    strict_assets: Optional[bool] = None,
    hotwords_path: Optional[Path] = None,
    noise_path: Optional[Path] = None,
    noise_mode: str = "filtered",
    allow_unpinned_external: bool = False,
) -> Dict[str, Any]:
    """Run external code-switching benchmarks (Dim 9) and return structured aggregate results."""
    chieng_json: Optional[Path] = None
    lfang_csv: Optional[Path] = None
    missing_notes: List[str] = []
    external_repos: Dict[str, Dict[str, Any]] = {}

    if datasets in ("both", "chieng"):
        try:
            resolved = resolve_repo_dir(
                chieng_dir,
                cache_dir,
                "ChiEngMixBench",
                CHIENG_REPO_URL,
                CHIENG_REL_JSON,
                fetch,
                pinned_commit=CHIENG_PINNED_COMMIT,
                allow_unpinned_external=allow_unpinned_external,
            )
            chieng_json = resolved / CHIENG_REL_JSON
            external_repos["ChiEngMixBench"] = {
                "url": CHIENG_REPO_URL,
                **inspect_git_repo(resolved, pinned_commit=CHIENG_PINNED_COMMIT),
            }
        except FileNotFoundError as exc:
            missing_notes.append(str(exc))

    if datasets in ("both", "lfang"):
        try:
            resolved = resolve_repo_dir(
                lfang_dir,
                cache_dir,
                "CodeSwitchingResearch",
                LFANG_REPO_URL,
                LFANG_REL_CSV,
                fetch,
                pinned_commit=LFANG_PINNED_COMMIT,
                allow_unpinned_external=allow_unpinned_external,
            )
            lfang_csv = resolved / LFANG_REL_CSV
            external_repos["CodeSwitchingResearch"] = {
                "url": LFANG_REPO_URL,
                **inspect_git_repo(resolved, pinned_commit=LFANG_PINNED_COMMIT),
            }
        except FileNotFoundError as exc:
            missing_notes.append(str(exc))

    if chieng_json is None and lfang_csv is None:
        return {
            "skipped_reason": "; ".join(missing_notes) or "no external datasets available",
            "conversion_stats": [],
            "results": {},
            "variants": [],
            "external_repos": external_repos,
        }

    encoder = build_encoder(lexicon_bin)
    en_known = set(load_canonical_english_map(lexicon_bin).keys())

    datasets_to_eval: List[Tuple[ConversionStats, List[Dict[str, Any]]]] = []
    if chieng_json is not None:
        m_cases, m_stats, cn_cases, cn_stats = convert_chieng_mix(
            chieng_json, encoder, en_known, split=chieng_split, include_cn_control=include_cn_control
        )
        datasets_to_eval.append((m_stats, m_cases))
        if include_cn_control and cn_cases:
            datasets_to_eval.append((cn_stats, cn_cases))

    if lfang_csv is not None:
        cs_cases, cs_stats, non_cases, non_stats = convert_lfang1_corpus(
            lfang_csv, encoder, en_known, include_non_cs=include_cn_control
        )
        datasets_to_eval.append((cs_stats, cs_cases))
        if include_cn_control and non_cases:
            datasets_to_eval.append((non_stats, non_cases))

    variant_specs: List[Tuple[str, bool]] = []
    if with_no_fuzzy:
        variant_specs.append(("MixedInput (No-Fuzzy)", True))
    variant_specs.append(("MixedInput (Full)", False))

    effective_strict_assets = (models_dir is not None) if strict_assets is None else bool(strict_assets)

    ext_dir = work_dir / "external_cs"
    ext_dir.mkdir(parents=True, exist_ok=True)
    results_by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for st, cases in datasets_to_eval:
        ds_path = ext_dir / f"{st.name}.jsonl"
        write_jsonl(ds_path, cases)
        results_by_dataset[st.name] = {}
        for label, no_fuzzy in variant_specs:
            safe_lbl = re.sub(r"[^a-zA-Z0-9_]+", "_", label).strip("_")
            sum_path = ext_dir / f"{st.name}_{safe_lbl}_summary.json"
            summary = run_mixed_bench_static(
                binary=bench_bin,
                dataset_path=ds_path,
                summary_json_path=sum_path,
                lexicon_bin=lexicon_bin,
                scheme_path=scheme_path,
                models_dir=models_dir,
                no_fuzzy=no_fuzzy,
                sealed=True,
                strict_assets=effective_strict_assets,
                hotwords_path=hotwords_path,
                noise_path=noise_path,
                noise_mode=noise_mode,
            )
            results_by_dataset[st.name][label] = summary

    conversion_stats_payload = [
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
            "cases": len(cases),
            "mixed_count": sum(1 for c in cases if any(ch.isascii() and ch.isalpha() for ch in str(c.get("expected", "")))),
            "total_keystrokes": sum(len(str(c.get("raw_code", ""))) for c in cases),
        }
        for st, cases in datasets_to_eval
    ]

    payload: Dict[str, Any] = {
        "conversion_stats": conversion_stats_payload,
        "results": results_by_dataset,
        "variants": [lbl for lbl, _ in variant_specs],
        "external_repos": external_repos,
    }
    if missing_notes:
        payload["warnings"] = missing_notes
    return payload
