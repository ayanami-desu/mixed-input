"""Compile rime-ice YAML dictionaries + English lexicons + hotwords into SQLite DB or binary lexicon.bin."""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from mixed_ml.lexicon_binary import (
    DEFAULT_CLASS_LM_PATH,
    FLAG_IS_TECH,
    compute_cn_flags,
    compute_en_flags,
    load_class_token_map,
    score_to_score_q,
    write_lexicon_bin,
)
from mixed_ml.rime_gram import RimeGramReader, rime_encode
from mixed_ml.shuangpin import DEFAULT_XIAOHE_PATH, ShuangpinScheme

DEFAULT_CN_TECH_SUPPLEMENT_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "cn_dicts" / "tech_cn_supplement.txt"
)

MAX_CN_CODE_LEN = 16
# Strict grammatical boundary filters for uncalibrated extension / web-crawl entries (len >= 3):
# never include productive lexical endings like `地` (基地/高地), `都` (首都), `了` (记下了/人麻了),
# or productive starters like `把` (把关), `可` (可以), `对` (对端), `和` (和平).
DANGLING_TAIL_CHARS = frozenset("把被的与及或而但")
DANGLING_HEAD_CHARS = frozenset("的了着过地得吗呢吧啊嘛")
CN_NUMERAL_CHARS = frozenset("〇零一二三四五六七八九十百千万亿两")


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cn_entries (
    sp_code TEXT NOT NULL,
    pinyin TEXT NOT NULL,
    text TEXT NOT NULL,
    weight INTEGER NOT NULL DEFAULT 100
);

CREATE INDEX IF NOT EXISTS idx_cn_sp_code ON cn_entries (sp_code, weight DESC);

CREATE TABLE IF NOT EXISTS en_entries (
    lower_key TEXT NOT NULL,
    canonical TEXT NOT NULL,
    weight INTEGER NOT NULL DEFAULT 100,
    is_proper_noun INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_en_lower_key ON en_entries (lower_key, weight DESC);

CREATE TABLE IF NOT EXISTS user_freq (
    raw_code TEXT NOT NULL,
    selected_text TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 1,
    last_used_ts INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (raw_code, selected_text)
);
"""


def parse_rime_dict_yaml(path: Path) -> Iterable[Tuple[str, List[str], int]]:
    """Stream (text, full_pinyin_syllables, weight) rows from a Rime .dict.yaml file."""
    in_body = False
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not in_body:
                if line == "...":
                    in_body = True
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            syllables = [s for s in parts[1].strip().split() if s]
            weight = 100
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = 100
            if text and syllables:
                yield text, syllables, weight


def parse_rime_unannotated_dict_yaml(
    path: Path,
    char_pinyins: Dict[str, List[Tuple[str, int]]],
    max_chars: int = 8,
    max_polyphone_combos: int = 4,
    default_weight: int = 100,
) -> Iterable[Tuple[str, List[str], int]]:
    """Stream (text, syllables, weight) from a Rime unannotated dict (e.g. tencent.dict.yaml).

    Mirrors Rime's built-in auto-annotation rule from 8105.dict.yaml: for each character, keep its
    primary pronunciation plus secondary readings whose weight >= 5% of the primary reading, capped
    to `max_polyphone_combos` per phrase to avoid combinatorial blowup.
    """
    # Precompute eligible readings per character using Rime's 5% threshold
    eligible: Dict[str, List[str]] = {}
    for ch, readings in char_pinyins.items():
        if not readings:
            continue
        sorted_r = sorted(readings, key=lambda x: x[1], reverse=True)
        top_w = max(sorted_r[0][1], 1)
        chosen = [sorted_r[0][0]]
        for py, w in sorted_r[1:]:
            if w * 20 >= top_w and py not in chosen:
                chosen.append(py)
        eligible[ch] = chosen

    in_body = False
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not in_body:
                if line == "...":
                    in_body = True
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            text = parts[0].strip()
            if not text or len(text) < 2 or len(text) > max_chars:
                continue
            weight = default_weight
            if len(parts) >= 2:
                try:
                    weight = int(parts[1].strip())
                except ValueError:
                    weight = default_weight

            per_char: List[List[str]] = []
            ok = True
            for ch in text:
                pys = eligible.get(ch)
                if not pys:
                    ok = False
                    break
                per_char.append(pys)
            if not ok:
                continue

            # Expand up to max_polyphone_combos combinations (always includes primary reading first)
            combos: List[List[str]] = [[]]
            for pys in per_char:
                next_combos: List[List[str]] = []
                for prefix in combos:
                    for py in pys:
                        next_combos.append(prefix + [py])
                        if len(next_combos) >= max_polyphone_combos:
                            break
                    if len(next_combos) >= max_polyphone_combos:
                        break
                combos = next_combos

            for syllables in combos:
                yield text, syllables, weight


def parse_rime_en_dict_yaml(
    path: Path, default_weight: int = 5000
) -> Iterable[Tuple[str, str, int, int]]:
    """Stream (lower_key, canonical, weight, is_proper_noun) from Rime en.dict.yaml / en_ext.dict.yaml."""
    in_body = False
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not in_body:
                if line == "...":
                    in_body = True
                continue
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            canonical = parts[0].strip()
            if not canonical:
                continue
            code = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else canonical
            weight = default_weight
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = default_weight
            is_proper = 1 if any(c.isupper() or c.isdigit() or c in "-." for c in canonical) else 0
            lower_key = code.lower()
            # Drop verbose multi-word dictionary/acronym expansions on short keys (e.g.
            # `ip -> internet protocol`, `dns -> Domain Name System`, `hk -> Hong Kong`)
            # while keeping compact branded 2-token names such as `osx -> OS X`.
            if len(lower_key) <= 4 and " " in canonical and len(canonical) > len(lower_key) + 3:
                continue
            # Demote remaining verbose abbreviation expansions (e.g. `cs -> Counter-Strike`,
            # `yaml -> YAML Ain't Markup Language`) below direct spellings.
            if canonical.lower() != lower_key and len(canonical) > len(code) + 2:
                weight = min(weight, 500)
            yield lower_key, canonical, weight, is_proper


def parse_chinese_tsv(path: Path, default_weight: int = 10000) -> Iterable[Tuple[str, List[str], int]]:
    """Parse Chinese supplement TSV: `text<TAB>pinyin_syllables<TAB>[weight]`."""
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            syllables = [s for s in parts[1].strip().split() if s]
            weight = default_weight
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = default_weight
            if text and syllables:
                yield text, syllables, weight


def parse_rime_mixed_table(
    path: Path, default_weight: int = 12000
) -> Iterable[Tuple[str, str, str, int]]:
    """Stream (sp_code, pinyin_placeholder, text, weight) from rime-ice cn_en_flypy.txt."""
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            text = parts[0].strip()
            sp_code = parts[1].strip().lower()
            weight = default_weight
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = default_weight
            if text and sp_code:
                yield sp_code, sp_code, text, weight


def parse_english_tsv(path: Path) -> Iterable[Tuple[str, str, int, int]]:
    """Parse TSV/whitespace English word list: `canonical [weight]`.

    Lines starting with `#` are ignored. Words containing uppercase letters,
    digits, hyphens, or dots are flagged as proper nouns/tech tokens.
    """
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = re.split(r"[\t,]+", line)
            canonical = parts[0].strip()
            if not canonical:
                continue
            weight = 100
            if len(parts) >= 2:
                try:
                    weight = int(parts[1].strip())
                except ValueError:
                    weight = 100
            is_proper = 1 if any(c.isupper() or c.isdigit() or c in "-." for c in canonical) else 0
            yield canonical.lower(), canonical, weight, is_proper


def parse_simple_hotwords_yaml(path: Path) -> List[Tuple[str, str, int, int]]:
    """Zero-dependency parser for config/user_hotwords.example.yaml format."""
    rows: List[Tuple[str, str, int, int]] = []
    current_text: Optional[str] = None
    current_aliases: List[str] = []
    current_weight = 150

    def flush() -> None:
        if not current_text:
            return
        keys = {current_text.lower(), *(a.lower() for a in current_aliases)}
        for k in keys:
            rows.append((k, current_text, current_weight, 1))

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("- text:"):
                flush()
                current_text = line.split(":", 1)[1].strip().strip("\"'")
                current_aliases = []
                current_weight = 150
            elif line.startswith("aliases:"):
                raw_list = line.split(":", 1)[1].strip().strip("[]")
                current_aliases = [
                    item.strip().strip("\"'")
                    for item in raw_list.split(",")
                    if item.strip()
                ]
            elif line.startswith("weight:"):
                try:
                    current_weight = int(line.split(":", 1)[1].strip())
                except ValueError:
                    current_weight = 150
    flush()
    return rows


def _is_bmp_text(text: str) -> bool:
    return all(ord(ch) <= 0xFFFF for ch in text)


def _is_clean_cjk_phrase(text: str) -> bool:
    return all((0x4E00 <= ord(ch) <= 0x9FFF) or ch == "〇" for ch in text)


def _is_pure_numeral_phrase(text: str) -> bool:
    return all(ch in CN_NUMERAL_CHARS for ch in text)


def _has_dangling_boundary(text: str) -> bool:
    return len(text) >= 3 and (text[-1] in DANGLING_TAIL_CHARS or text[0] in DANGLING_HEAD_CHARS)


def _should_keep_cleaned_cn_entry(
    text: str,
    syllables: List[str],
    sp_code: str,
    weight: int,
    *,
    source_kind: str,
    gram_scores_fn: Any,
) -> bool:
    """Apply principled source-aware hygiene filters to Chinese lexicon entries.

    source_kind: '8105' | 'base' | 'ext' | 'tencent'
    - `8105`: keep all valid single-character readings.
    - `base`: preserve empirical-frequency vocabulary, pruning only ultra-rare encyclopedic /
      species / game-item tails (`weight < 10/15/30` with no `.gram` backing) and non-BMP / `·` / `len > 8`.
    - `ext`: preserve curated modern Chinese vocabulary (`len 3..6`), pruning only structural defects,
      dangling clause boundaries, and unbacked 7–8 char translated titles (never gating modern 3–6 char
      curated words on the 2015 `.gram` corpus).
    - `tencent`: strictly clean unannotated web-crawl word2vec dump — drop numeral spam, dangling
      boundaries, unbacked 3-char fragments (require `.gram >= 7.0`), and unbacked 5–8 char web
      sentence fragments, while preserving clean 4-char (8-code) compounds whose collision risk is negligible.
    """
    if not sp_code or not sp_code.isascii() or len(sp_code) > MAX_CN_CODE_LEN:
        return False
    if source_kind == "8105":
        return len(text) == 1 and len(syllables) == 1 and _is_bmp_text(text)
    if not _is_bmp_text(text) or "·" in text or "-" in text or len(text) != len(syllables):
        return False
    if len(sp_code) != len(text) * 2:
        return False

    char_len = len(text)
    if char_len == 2:
        return True

    if source_kind == "base":
        min_w = 10 if char_len == 3 else (15 if char_len == 4 else 30)
        if weight >= min_w:
            return True
        if gram_scores_fn is None:
            return False
        ex, re_s = gram_scores_fn(text)
        return (re_s is not None) or (ex is not None and ex >= 7.0)

    if source_kind == "ext":
        if not _is_clean_cjk_phrase(text):
            return False
        if _has_dangling_boundary(text):
            if gram_scores_fn is None:
                return False
            _, re_s = gram_scores_fn(text)
            return re_s is not None
        if char_len <= 6 or gram_scores_fn is None:
            return True
        ex, re_s = gram_scores_fn(text)
        return (re_s is not None) or (ex is not None and ex >= 7.5)

    if source_kind == "tencent":
        if not _is_clean_cjk_phrase(text) or _is_pure_numeral_phrase(text):
            return False
        if _has_dangling_boundary(text):
            if gram_scores_fn is None:
                return False
            _, re_s = gram_scores_fn(text)
            return re_s is not None
        if gram_scores_fn is None:
            return False
        ex, re_s = gram_scores_fn(text)
        if char_len == 3:
            return (re_s is not None) or (ex is not None and ex >= 7.0)
        if char_len == 4:
            # Clean 4-char (8-code) compounds have negligible accidental collision risk and include
            # modern tech/daily compounds absent from the 2015 `.gram` corpus; calibrated to weight 80.
            return True
        if char_len <= 6:
            return (re_s is not None) or (ex is not None and ex >= 7.5)
        return (re_s is not None) or (ex is not None and ex >= 9.0)

    return True


def _collect_lexicon_entries(
    scheme: ShuangpinScheme,
    rime_dicts: Optional[List[Path]] = None,
    rime_unannotated_dicts: Optional[List[Path]] = None,
    rime_en_dicts: Optional[List[Path]] = None,
    rime_mixed_tables: Optional[List[Path]] = None,
    cn_dicts: Optional[List[Path]] = None,
    en_dicts: Optional[List[Path]] = None,
    hotwords_yaml: Optional[Path] = None,
    gram_reader: Optional[RimeGramReader] = None,
    clean_noise: bool = False,
) -> Dict[str, Any]:
    """Parse, clean, calibrate, and deduplicate Chinese, mixed CN-EN, and English entries."""
    # Deduplicate Chinese entries keeping max weight per (sp_code, text), while
    # protecting explicitly weighted entries (`8105`/`base`) from being overwritten
    # by flat-default (`weight=100`) extension/unannotated dictionaries.
    cn_best: Dict[Tuple[str, str], Tuple[str, int, bool]] = {}
    cn_explicit: set[Tuple[str, str]] = set()
    mixed_best: Dict[Tuple[str, str], Tuple[str, int]] = {}
    char_pinyins: Dict[str, List[Tuple[str, int]]] = {}
    gram_weight_cache_curated: Dict[str, int] = {}
    gram_weight_cache_unannotated: Dict[str, int] = {}
    gram_raw_cache: Dict[str, Tuple[Optional[float], Optional[float]]] = {}

    cn_skipped = 0
    cn_calibrated_curated = 0
    cn_calibrated_unannotated = 0
    raw_by_source: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    kept_by_source_len: Dict[str, Counter[int]] = defaultdict(Counter)

    def gram_scores(text: str) -> Tuple[Optional[float], Optional[float]]:
        assert gram_reader is not None
        cached = gram_raw_cache.get(text)
        if cached is not None:
            return cached
        enc = rime_encode(text)
        res = (gram_reader.exact_bytes(enc), gram_reader.exact_bytes(enc + b"$"))
        gram_raw_cache[text] = res
        return res

    gram_scores_fn = gram_scores if gram_reader is not None else None

    for dict_path in rime_dicts or []:
        parsed_rows = list(parse_rime_dict_yaml(dict_path))
        is_flat_curated = (
            len(parsed_rows) >= 50 and all(w == 100 for _, _, w in parsed_rows)
        )
        dict_name = dict_path.name.lower()
        if "8105" in dict_name:
            src_kind = "8105"
        elif is_flat_curated or "ext" in dict_name:
            src_kind = "ext"
        else:
            src_kind = "base"

        for text, syllables, weight in parsed_rows:
            raw_by_source[src_kind] += 1
            if len(text) == 1 and len(syllables) == 1:
                char_pinyins.setdefault(text, []).append((syllables[0], weight))
            sp_code = scheme.encode_syllables(syllables)
            if sp_code is None:
                cn_skipped += 1
                continue
            if clean_noise and not _should_keep_cleaned_cn_entry(
                text,
                syllables,
                sp_code,
                weight,
                source_kind=src_kind,
                gram_scores_fn=gram_scores_fn,
            ):
                cn_skipped += 1
                continue

            key = (sp_code, text)
            if is_flat_curated and gram_reader is not None:
                if key in cn_explicit:
                    continue
                cal_w = gram_weight_cache_curated.get(text)
                if cal_w is None:
                    cal_w = gram_reader.calibrate_flat_weight(text, is_unannotated=False)
                    gram_weight_cache_curated[text] = cal_w
                weight = cal_w
                cn_calibrated_curated += 1
            else:
                cn_explicit.add(key)

            prev = cn_best.get(key)
            if prev is None or weight > prev[1]:
                if prev is None:
                    kept_by_source[src_kind] += 1
                    kept_by_source_len[src_kind][len(text)] += 1
                cn_best[key] = (" ".join(syllables), weight, prev[2] if prev else False)

    for dict_path in rime_unannotated_dicts or []:
        for text, syllables, weight in parse_rime_unannotated_dict_yaml(dict_path, char_pinyins):
            raw_by_source["tencent"] += 1
            sp_code = scheme.encode_syllables(syllables)
            if sp_code is None:
                cn_skipped += 1
                continue
            if clean_noise and not _should_keep_cleaned_cn_entry(
                text,
                syllables,
                sp_code,
                weight,
                source_kind="tencent",
                gram_scores_fn=gram_scores_fn,
            ):
                cn_skipped += 1
                continue
            key = (sp_code, text)
            if key in cn_explicit:
                continue
            if gram_reader is not None and weight == 100:
                cal_w = gram_weight_cache_unannotated.get(text)
                if cal_w is None:
                    cal_w = gram_reader.calibrate_flat_weight(text, is_unannotated=True)
                    gram_weight_cache_unannotated[text] = cal_w
                weight = cal_w
                cn_calibrated_unannotated += 1
            prev = cn_best.get(key)
            if prev is None or weight > prev[1]:
                if prev is None:
                    kept_by_source["tencent"] += 1
                    kept_by_source_len["tencent"][len(text)] += 1
                cn_best[key] = (" ".join(syllables), weight, prev[2] if prev else False)

    for table_path in rime_mixed_tables or []:
        for sp_code, pinyin, text, weight in parse_rime_mixed_table(table_path):
            raw_by_source["mixed"] += 1
            if clean_noise and (not sp_code.isascii() or len(sp_code) > MAX_CN_CODE_LEN or "\x00" in sp_code):
                continue
            key = (sp_code, text)
            prev_m = mixed_best.get(key)
            if prev_m is None or weight > prev_m[1]:
                if prev_m is None:
                    kept_by_source["mixed"] += 1
                mixed_best[key] = (pinyin, weight)

    resolved_cn_dicts = cn_dicts
    if resolved_cn_dicts is None:
        resolved_cn_dicts = (
            [DEFAULT_CN_TECH_SUPPLEMENT_PATH]
            if DEFAULT_CN_TECH_SUPPLEMENT_PATH.exists()
            else []
        )
    for cn_path in resolved_cn_dicts:
        for text, syllables, weight in parse_chinese_tsv(cn_path):
            raw_by_source["tech_cn"] += 1
            sp_code = scheme.encode_syllables(syllables)
            if sp_code is None or (clean_noise and len(sp_code) > MAX_CN_CODE_LEN):
                cn_skipped += 1
                continue
            key = (sp_code, text)
            prev = cn_best.get(key)
            if prev is None or weight > prev[1]:
                if prev is None:
                    kept_by_source["tech_cn"] += 1
                    kept_by_source_len["tech_cn"][len(text)] += 1
                cn_best[key] = (" ".join(syllables), weight, True)
            else:
                cn_best[key] = (prev[0], prev[1], True)

    # English entries: (weight, is_proper, is_tech)
    en_best: Dict[Tuple[str, str], Tuple[int, int, bool]] = {}

    def add_en_row(lower_key: str, canonical: str, weight: int, is_proper: int, is_tech: bool) -> None:
        if not lower_key or not lower_key.isascii() or "\x00" in lower_key:
            return
        key = (lower_key, canonical)
        prev = en_best.get(key)
        if prev is None:
            en_best[key] = (weight, is_proper, is_tech)
        else:
            en_best[key] = (max(weight, prev[0]), max(is_proper, prev[1]), prev[2] or is_tech)

    for rime_en_path in rime_en_dicts or []:
        default_w = 12000 if "ext" in rime_en_path.name else 5000
        for lk, can, w, prop in parse_rime_en_dict_yaml(rime_en_path, default_weight=default_w):
            add_en_row(lk, can, w, prop, False)

    for en_path in en_dicts or []:
        for lk, can, w, prop in parse_english_tsv(en_path):
            add_en_row(lk, can, w, prop, True)

    if hotwords_yaml and hotwords_yaml.exists():
        for lk, can, w, prop in parse_simple_hotwords_yaml(hotwords_yaml):
            add_en_row(lk, can, max(w * 200, 30000), prop, True)

    return {
        "cn_best": cn_best,
        "mixed_best": mixed_best,
        "en_best": en_best,
        "cn_skipped": cn_skipped,
        "cn_calibrated_curated": cn_calibrated_curated,
        "cn_calibrated_unannotated": cn_calibrated_unannotated,
        "raw_by_source": dict(raw_by_source),
        "kept_by_source": dict(kept_by_source),
        "kept_by_source_len": {k: dict(sorted(v.items())) for k, v in kept_by_source_len.items()},
    }


def compile_lexicon(
    output_db: Path,
    scheme_path: Path = DEFAULT_XIAOHE_PATH,
    rime_dicts: Optional[List[Path]] = None,
    rime_unannotated_dicts: Optional[List[Path]] = None,
    rime_en_dicts: Optional[List[Path]] = None,
    rime_mixed_tables: Optional[List[Path]] = None,
    cn_dicts: Optional[List[Path]] = None,
    en_dicts: Optional[List[Path]] = None,
    hotwords_yaml: Optional[Path] = None,
    gram_path: Optional[Path] = None,
    preserve_user_data: bool = True,
    clean_noise: bool = False,
) -> Dict[str, int]:
    """Build the SQLite lexicon database consumed by Swift MixedCore."""
    scheme = ShuangpinScheme.from_json(scheme_path)
    gram_reader = RimeGramReader(gram_path) if (gram_path is not None and gram_path.exists()) else None
    output_db.parent.mkdir(parents=True, exist_ok=True)

    saved_user_freq: List[Tuple[str, str, int, int]] = []
    saved_user_margin: List[Tuple[str, str, str, str, float, int, int]] = []
    if preserve_user_data and output_db.exists():
        try:
            old_conn = sqlite3.connect(f"file:{output_db}?mode=ro", uri=True)
            tables = {
                r[0]
                for r in old_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "user_freq" in tables:
                saved_user_freq = old_conn.execute(
                    "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq"
                ).fetchall()
            if "user_context_margin" in tables:
                saved_user_margin = old_conn.execute(
                    "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin"
                ).fetchall()
            old_conn.close()
        except sqlite3.DatabaseError:
            saved_user_freq = []
            saved_user_margin = []

    collected = _collect_lexicon_entries(
        scheme=scheme,
        rime_dicts=rime_dicts,
        rime_unannotated_dicts=rime_unannotated_dicts,
        rime_en_dicts=rime_en_dicts,
        rime_mixed_tables=rime_mixed_tables,
        cn_dicts=cn_dicts,
        en_dicts=en_dicts,
        hotwords_yaml=hotwords_yaml,
        gram_reader=gram_reader,
        clean_noise=clean_noise,
    )

    # Build into a sibling temp file first and atomically swap via os.replace so any
    # running MixedInputApp never sees a missing or unlinked -wal/-shm during compilation.
    tmp_db = output_db.with_name(f".{output_db.name}.tmp.{os.getpid()}")

    def cleanup_sqlite_files(base: Path) -> None:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(base) + suffix)
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    pass

    cleanup_sqlite_files(tmp_db)
    conn: Optional[sqlite3.Connection] = sqlite3.connect(str(tmp_db))
    cn_count = 0
    en_count = 0
    try:
        conn.executescript(SCHEMA_SQL)

        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [
                    ("scheme_name", scheme.name),
                    ("scheme_display_name", scheme.display_name),
                    ("schema_version", "1"),
                ],
            )

            cn_combined: Dict[Tuple[str, str], Tuple[str, int]] = {
                key: (pinyin, weight)
                for key, (pinyin, weight, _) in collected["cn_best"].items()
            }
            for key, (pinyin, weight) in collected["mixed_best"].items():
                prev = cn_combined.get(key)
                if prev is None or weight > prev[1]:
                    cn_combined[key] = (pinyin, weight)

            cn_rows = [
                (sp_code, pinyin, text, weight)
                for (sp_code, text), (pinyin, weight) in cn_combined.items()
            ]
            conn.executemany(
                "INSERT INTO cn_entries (sp_code, pinyin, text, weight) VALUES (?, ?, ?, ?)",
                cn_rows,
            )
            cn_count = len(cn_rows)

            en_rows = [
                (lk, can, w, prop)
                for (lk, can), (w, prop, _) in collected["en_best"].items()
            ]
            conn.executemany(
                "INSERT INTO en_entries (lower_key, canonical, weight, is_proper_noun) VALUES (?, ?, ?, ?)",
                en_rows,
            )
            en_count = len(en_rows)

            if saved_user_freq:
                conn.executemany(
                    "INSERT OR REPLACE INTO user_freq (raw_code, selected_text, count, last_used_ts) VALUES (?, ?, ?, ?)",
                    saved_user_freq,
                )
            if saved_user_margin:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_context_margin (
                        app_scope TEXT NOT NULL,
                        prev_token TEXT NOT NULL,
                        raw_code TEXT NOT NULL,
                        text TEXT NOT NULL,
                        margin REAL NOT NULL,
                        count INTEGER NOT NULL,
                        last_used_ts INTEGER NOT NULL,
                        PRIMARY KEY (app_scope, prev_token, raw_code, text)
                    )
                    """
                )
                conn.executemany(
                    "INSERT OR REPLACE INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    saved_user_margin,
                )

        conn.execute("ANALYZE;")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.close()
        conn = None

        for suffix in ("-wal", "-shm"):
            tmp_sidecar = Path(str(tmp_db) + suffix)
            if tmp_sidecar.exists():
                tmp_sidecar.unlink()

        os.replace(tmp_db, output_db)
        # Clear any stale WAL/SHM sidecars left from the previous DB inode after atomic swap.
        for suffix in ("-wal", "-shm"):
            old_sidecar = Path(str(output_db) + suffix)
            if old_sidecar.exists():
                try:
                    old_sidecar.unlink()
                except OSError:
                    pass
    except BaseException:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        cleanup_sqlite_files(tmp_db)
        raise

    return {
        "cn_entries": cn_count,
        "cn_skipped": collected["cn_skipped"],
        "cn_calibrated_curated": collected["cn_calibrated_curated"],
        "cn_calibrated_unannotated": collected["cn_calibrated_unannotated"],
        "en_entries": en_count,
        "preserved_user_freq": len(saved_user_freq),
        "preserved_user_margin": len(saved_user_margin),
    }


def compile_binary_lexicon(
    output_bin: Path,
    scheme_path: Path = DEFAULT_XIAOHE_PATH,
    rime_dicts: Optional[List[Path]] = None,
    rime_unannotated_dicts: Optional[List[Path]] = None,
    rime_en_dicts: Optional[List[Path]] = None,
    rime_mixed_tables: Optional[List[Path]] = None,
    cn_dicts: Optional[List[Path]] = None,
    en_dicts: Optional[List[Path]] = None,
    hotwords_yaml: Optional[Path] = None,
    gram_path: Optional[Path] = None,
    class_lm_path: Optional[Path] = DEFAULT_CLASS_LM_PATH,
    clean_noise: bool = True,
) -> Dict[str, Any]:
    """Compile cleaned dictionaries into Spec A zero-copy `lexicon.bin`."""
    scheme = ShuangpinScheme.from_json(scheme_path)
    gram_reader = RimeGramReader(gram_path) if (gram_path is not None and gram_path.exists()) else None
    class_map = load_class_token_map(class_lm_path)

    collected = _collect_lexicon_entries(
        scheme=scheme,
        rime_dicts=rime_dicts,
        rime_unannotated_dicts=rime_unannotated_dicts,
        rime_en_dicts=rime_en_dicts,
        rime_mixed_tables=rime_mixed_tables,
        cn_dicts=cn_dicts,
        en_dicts=en_dicts,
        hotwords_yaml=hotwords_yaml,
        gram_reader=gram_reader,
        clean_noise=clean_noise,
    )

    cn_entries_by_code: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    initial_best: Dict[str, Dict[str, Tuple[int, int]]] = defaultdict(dict)

    for (sp_code, text), (_, weight, is_tech) in collected["cn_best"].items():
        flags = compute_cn_flags(text, is_tech=is_tech, is_mixed=False)
        score_q = score_to_score_q(weight)
        cn_entries_by_code[sp_code].append((text, flags, score_q))
        if len(sp_code) == 2 and len(text) == 1 and "a" <= sp_code[0] <= "z":
            init_ch = sp_code[0]
            cal_w = max(weight, 16_000_000) if (init_ch == "l" and text == "了") else weight
            prev = initial_best[init_ch].get(text)
            if prev is None or cal_w > prev[0]:
                initial_best[init_ch][text] = (cal_w, flags)

    for code, entries in cn_entries_by_code.items():
        entries.sort(key=lambda item: (-item[2], item[0]))

    cn_initial_top: Dict[str, List[Tuple[str, int, int]]] = {}
    for init_ch, char_map in initial_best.items():
        ranked = [
            (text, flags, score_to_score_q(cal_w))
            for text, (cal_w, flags) in char_map.items()
        ]
        ranked.sort(key=lambda item: (-item[2], item[0]))
        cn_initial_top[init_ch] = ranked[:20]

    # Build EnEntryPool (English + mixed CN-EN)
    en_entries_by_key: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    for (lk, can), (w, prop, is_tech) in collected["en_best"].items():
        flags = compute_en_flags(lk, can, w, prop, is_tech=is_tech, class_map=class_map)
        score_q = score_to_score_q(w)
        en_entries_by_key[lk].append((can, flags, score_q))

    for (sp_code, text), (_, weight) in collected["mixed_best"].items():
        flags = compute_cn_flags(text, is_tech=False, is_mixed=True)
        score_q = score_to_score_q(weight)
        en_entries_by_key[sp_code].append((text, flags, score_q))

    for lk, entries in en_entries_by_key.items():
        # Deduplicate case-insensitively for English tokens, keeping mixed CN-EN distinct
        dedup_en: Dict[Tuple[bool, str], Tuple[str, int, int]] = {}
        for text, flags, score_q in entries:
            is_mixed = bool(flags & (1 << 5))
            d_key = (is_mixed, text if is_mixed else text.lower())
            prev = dedup_en.get(d_key)
            if prev is None or score_q > prev[2]:
                dedup_en[d_key] = (text, flags, score_q)
        ranked = list(dedup_en.values())
        ranked.sort(key=lambda item: (-item[2], item[0]))
        en_entries_by_key[lk] = ranked

    bin_stats = write_lexicon_bin(
        output_path=output_bin,
        scheme=scheme,
        cn_entries_by_code=cn_entries_by_code,
        cn_initial_top=cn_initial_top,
        en_entries_by_key=en_entries_by_key,
    )
    bin_stats.update(
        {
            "cn_skipped": collected["cn_skipped"],
            "cn_calibrated_curated": collected["cn_calibrated_curated"],
            "cn_calibrated_unannotated": collected["cn_calibrated_unannotated"],
            "raw_by_source": collected["raw_by_source"],
            "kept_by_source": collected["kept_by_source"],
            "kept_by_source_len": collected["kept_by_source_len"],
        }
    )
    return bin_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile rime-ice YAML + English/Hotwords into MixedInput SQLite DB or lexicon.bin."
    )
    parser.add_argument("--output", type=Path, default=None, help="Output SQLite DB path")
    parser.add_argument(
        "--binary-output",
        type=Path,
        default=None,
        help="Output Spec A zero-copy binary lexicon path (e.g. lexicon.bin)",
    )
    parser.add_argument("--scheme", type=Path, default=DEFAULT_XIAOHE_PATH)
    parser.add_argument("--rime-dict", type=Path, action="append", default=[])
    parser.add_argument("--rime-unannotated-dict", type=Path, action="append", default=[])
    parser.add_argument("--rime-en-dict", type=Path, action="append", default=[])
    parser.add_argument("--rime-mixed-table", type=Path, action="append", default=[])
    parser.add_argument(
        "--cn-dict",
        type=Path,
        action="append",
        default=None,
        help="Additional Chinese TSV lexicon (text<TAB>pinyin<TAB>weight). Defaults to config/cn_dicts/tech_cn_supplement.txt if present.",
    )
    parser.add_argument("--en-dict", type=Path, action="append", default=[])
    parser.add_argument("--hotwords", type=Path, default=None)
    parser.add_argument(
        "--gram",
        type=Path,
        default=None,
        help="Optional Rime Octagram .gram model used to calibrate flat-weight (100) ext/tencent entries.",
    )
    parser.add_argument(
        "--class-lm",
        type=Path,
        default=DEFAULT_CLASS_LM_PATH,
        help="Optional config/class_lm.json used to tag 4-bit classID in EntryFlags.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Apply data-cleaning rules to SQLite output as well (always enabled for --binary-output).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Do not preserve user_freq / user_context_margin from an existing DB",
    )
    args = parser.parse_args()

    if args.output is None and args.binary_output is None:
        parser.error("At least one of --output or --binary-output must be specified.")

    if args.output is not None:
        stats = compile_lexicon(
            output_db=args.output,
            scheme_path=args.scheme,
            rime_dicts=args.rime_dict,
            rime_unannotated_dicts=args.rime_unannotated_dict,
            rime_en_dicts=args.rime_en_dict,
            rime_mixed_tables=args.rime_mixed_table,
            cn_dicts=args.cn_dict,
            en_dicts=args.en_dict,
            hotwords_yaml=args.hotwords,
            gram_path=args.gram,
            preserve_user_data=not args.fresh,
            clean_noise=args.clean,
        )
        print(f"Compiled SQLite lexicon -> {args.output}: {stats}")

    if args.binary_output is not None:
        bin_stats = compile_binary_lexicon(
            output_bin=args.binary_output,
            scheme_path=args.scheme,
            rime_dicts=args.rime_dict,
            rime_unannotated_dicts=args.rime_unannotated_dict,
            rime_en_dicts=args.rime_en_dict,
            rime_mixed_tables=args.rime_mixed_table,
            cn_dicts=args.cn_dict,
            en_dicts=args.en_dict,
            hotwords_yaml=args.hotwords,
            gram_path=args.gram,
            class_lm_path=args.class_lm,
            clean_noise=True,
        )
        print(f"Compiled binary lexicon -> {args.binary_output}: {bin_stats}")


if __name__ == "__main__":
    main()
