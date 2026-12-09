"""General English vocabulary expander (`wordfreq` Zipf-weighted TSV export)."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from mixed_ml.en_lm.word_lm import (
    _CHUNK_SPLIT_RE,
    _assert_no_eval_leakage,
    _hash_dedup_text,
    _iter_corpus_files,
    _open_text_maybe_gz,
    normalize_dedup_text,
)
from mixed_ml.lexicon_compiler import parse_english_tsv, parse_rime_en_dict_yaml

DEFAULT_EN_TECH_SUPPLEMENT_PATH = (
    Path(__file__).resolve().parents[4] / "config" / "en_dicts" / "tech_supplement.txt"
)

_VOWELS_Y = frozenset("aeiouy")
_REPEAT_4_RE = re.compile(r"(.)\1{3,}")
_CONSONANT_RUN_7_RE = re.compile(r"[^aeiouy]{7,}")
_ALPHA_TOKEN_RE = re.compile(r"[A-Za-z]+")

# ---------------------------------------------------------------------------
# 1. General English vocabulary expander (`export_expanded_en_vocab`)
# ---------------------------------------------------------------------------


def zipf_to_lexicon_weight(zipf: float) -> int:
    """Map wordfreq Zipf frequency (`~1.5..7.8`) monotonically to integer lexicon weight (`5..25000`)."""
    clamped_z = max(1.0, min(8.5, float(zipf)))
    raw = 5.0 * (10.0 ** (0.62 * (clamped_z - 1.5)))
    return int(round(max(5.0, min(25_000.0, raw))))


def _is_clean_english_vocab_word(
    word: str,
    zipf: float,
    *,
    authoritative_lower: Mapping[str, str],
) -> bool:
    """Filter non-ASCII, too-short/too-long, and gibberish tokens from wordfreq."""
    if not (2 <= len(word) <= 24):
        return False
    if not (word.isascii() and word.isalpha()):
        return False
    if word in authoritative_lower:
        return True
    if _REPEAT_4_RE.search(word):
        return False
    if len(set(word)) == 1:
        return False
    has_vowel = any(ch in _VOWELS_Y for ch in word)
    if not has_vowel and len(word) >= 4 and zipf < 3.4:
        return False
    if _CONSONANT_RUN_7_RE.search(word) and zipf < 3.5:
        return False
    return True


def collect_authoritative_en_casing(
    *,
    rime_en_dicts: Optional[Sequence[Path]] = None,
    en_dicts: Optional[Sequence[Path]] = None,
) -> Dict[str, str]:
    """Collect authoritative mixed/uppercase spellings (`PyTorch`, `CUDA`, `API`, ...).

    Priority (later overrides earlier when both carry non-lowercase casing):
      `en.dict.yaml` < `en_ext.dict.yaml` < `en_dicts` (e.g. `tech_supplement.txt`).
    Only maps direct spellings where `canonical.lower() == lower_key`.
    """
    casing: Dict[str, str] = {}
    best_prio: Dict[str, int] = {}

    def register(lower_key: str, canonical: str, *, priority: int) -> None:
        if not lower_key or not canonical or not canonical.isascii():
            return
        if canonical.lower() != lower_key:
            return
        if not any(ch.isupper() for ch in canonical):
            return
        prev_prio = best_prio.get(lower_key, -1)
        if priority > prev_prio:
            casing[lower_key] = canonical
            best_prio[lower_key] = priority

    for rime_path in rime_en_dicts or ():
        if not rime_path.exists():
            continue
        prio = 2 if "ext" in rime_path.name.lower() else 1
        for lk, canonical, _, _ in parse_rime_en_dict_yaml(rime_path):
            register(lk, canonical, priority=prio)

    for en_path in en_dicts or ():
        if not en_path.exists():
            continue
        for lk, canonical, _, _ in parse_english_tsv(en_path):
            register(lk, canonical, priority=3)

    return casing


def _iter_wordfreq_top_n(top_n: int, lang: str = "en") -> Iterator[Tuple[str, float]]:
    """Lazily import `wordfreq` (e.g. via `uv run --with wordfreq`) and yield `(word, zipf)`."""
    try:
        from wordfreq import top_n_list, zipf_frequency  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "wordfreq is required for general English vocabulary expansion. "
            "Run via `uv run --with wordfreq python3 -m mixed_ml.en_lm_trainer ...`."
        ) from exc

    # Request extra headroom so we still hit `top_n` after ASCII/gibberish filtering.
    fetch_n = int(top_n * 1.45) + 5000
    for token in top_n_list(lang, fetch_n):
        yield token, float(zipf_frequency(token, lang))


def collect_corpus_canonical_casing(
    corpus_paths: Sequence[Path],
    *,
    min_count: int = 5,
    title_ratio: float = 0.75,
    mixed_ratio: float = 0.60,
    acronym_ratio: float = 0.80,
    exclude_hashes: Optional[Set[str]] = None,
) -> Dict[str, str]:
    """Learn canonical proper-noun / acronym / CamelCase spellings from mid-sentence corpus statistics.

    Strictly ignores the first token of every sentence/clause chunk so sentence-initial
    capitalization never falsely title-cases ordinary lowercase words.
    """
    form_counts: Dict[str, Counter[str]] = defaultdict(Counter)

    def scan_text(text: str) -> None:
        if exclude_hashes:
            norm = normalize_dedup_text(text)
            if len(norm) >= 4 and _hash_dedup_text(norm) in exclude_hashes:
                return
        for chunk in _CHUNK_SPLIT_RE.split(text):
            if not chunk:
                continue
            toks = _ALPHA_TOKEN_RE.findall(chunk)
            # Skip token 0 (sentence/clause-initial) to avoid sentence-start TitleCase bias.
            if len(toks) < 2:
                continue
            for tok in toks[1:]:
                if 2 <= len(tok) <= 24 and tok.isascii():
                    form_counts[tok.lower()][tok] += 1

    for fpath in _iter_corpus_files(corpus_paths):
        _assert_no_eval_leakage(fpath)
        name_lower = fpath.name.lower()
        is_jsonl = name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz")
        with _open_text_maybe_gz(fpath) as fh:
            if is_jsonl:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        row = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        for field in ("text", "expected", "context", "content"):
                            val = row.get(field)
                            if isinstance(val, str) and val:
                                scan_text(val)
            else:
                for line in fh:
                    if line:
                        scan_text(line)

    canonical: Dict[str, str] = {}
    for lower_key, counts in form_counts.items():
        total = sum(counts.values())
        if total < min_count:
            continue
        best_form, best_cnt = counts.most_common(1)[0]
        if best_form == lower_key:
            continue
        ratio = best_cnt / float(total)
        lower_cnt = counts.get(lower_key, 0)
        if best_form.isupper():
            # Restrict ALL-CAPS acronyms to 2..6 chars (avoid all-caps headings)
            if len(lower_key) <= 6 and ratio >= acronym_ratio and best_cnt >= 3 * lower_cnt:
                canonical[lower_key] = best_form
        elif any(ch.isupper() for ch in best_form[1:]):
            # CamelCase / internal uppercase (e.g. PostgreSQL, JavaScript, PyTorch, macOS)
            if ratio >= mixed_ratio and best_cnt > lower_cnt:
                canonical[lower_key] = best_form
        elif best_form[0].isupper() and best_form[1:].islower():
            # TitleCase proper noun / eponym / brand (e.g. Bayesian, Gaussian, Linux, Stanford)
            if ratio >= title_ratio and best_cnt >= 3 * lower_cnt:
                canonical[lower_key] = best_form

    return canonical


def export_expanded_en_vocab(
    output_path: Path,
    *,
    top_n: int = 150_000,
    rime_en_dicts: Optional[Sequence[Path]] = None,
    en_dicts: Optional[Sequence[Path]] = None,
    casing_corpus_paths: Optional[Sequence[Path]] = None,
    exclude_hashes: Optional[Set[str]] = None,
    word_zipf_iter: Optional[Iterable[Tuple[str, float]]] = None,
) -> Dict[str, Any]:
    """Export top-N general English words with Zipf weights in `lexicon_compiler.py` TSV format.

    Output line format: `canonical<TAB>weight` (exact format expected by `parse_english_tsv`).
    Casing priority: Wikipedia/corpus mid-sentence truecasing < `en.dict.yaml` < `en_ext.dict.yaml`
    < `config/en_dicts/tech_supplement.txt`.
    """
    resolved_en_dicts: List[Path] = list(en_dicts or ())
    if en_dicts is None and DEFAULT_EN_TECH_SUPPLEMENT_PATH.exists():
        resolved_en_dicts.append(DEFAULT_EN_TECH_SUPPLEMENT_PATH)

    auth_casing = collect_authoritative_en_casing(
        rime_en_dicts=rime_en_dicts,
        en_dicts=resolved_en_dicts,
    )
    corpus_casing: Dict[str, str] = {}
    if casing_corpus_paths:
        corpus_casing = collect_corpus_canonical_casing(
            casing_corpus_paths,
            exclude_hashes=exclude_hashes,
        )

    source = word_zipf_iter if word_zipf_iter is not None else _iter_wordfreq_top_n(top_n)

    seen_lower: set[str] = set()
    rows: List[Tuple[str, int, float]] = []
    skipped = 0
    preserved_casing_count = 0
    wiki_casing_count = 0

    for raw_word, zipf in source:
        word = raw_word.strip().lower()
        if word in seen_lower:
            continue
        if not _is_clean_english_vocab_word(word, zipf, authoritative_lower=auth_casing):
            skipped += 1
            continue
        seen_lower.add(word)
        if word in auth_casing:
            canonical = auth_casing[word]
            if canonical != word:
                preserved_casing_count += 1
        elif word in corpus_casing:
            canonical = corpus_casing[word]
            wiki_casing_count += 1
        else:
            canonical = word
        weight = zipf_to_lexicon_weight(zipf)
        rows.append((canonical, weight, zipf))
        if len(rows) >= top_n:
            break

    rows.sort(key=lambda item: (-item[1], item[0].lower()))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(
                "# Expanded general English vocabulary (wordfreq Zipf-weighted + Wiki mid-sentence truecasing)\n"
                "# Format: canonical<TAB>weight (compatible with lexicon_compiler.py --general-en-dict)\n"
            )
            for canonical, weight, _ in rows:
                fh.write(f"{canonical}\t{weight}\n")
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return {
        "output_path": str(output_path),
        "exported_words": len(rows),
        "skipped_tokens": skipped,
        "preserved_authoritative_casing": preserved_casing_count,
        "wiki_corpus_casing_applied": wiki_casing_count,
        "min_weight": rows[-1][1] if rows else 0,
        "max_weight": rows[0][1] if rows else 0,
    }


def load_weighted_en_words_from_tsv(path: Path) -> List[Tuple[str, int]]:
    """Read `(lowercase_alpha_word, log_weight)` pairs from an English TSV (`canonical\\tweight`)."""
    counts: Dict[str, int] = {}
    for lk, _, weight, _ in parse_english_tsv(path):
        if not (2 <= len(lk) <= 24) or not (lk.isascii() and lk.isalpha()):
            continue
        w = max(1, int(round(math.log1p(max(weight, 1)))))
        prev = counts.get(lk)
        if prev is None or w > prev:
            counts[lk] = w
    return list(counts.items())
