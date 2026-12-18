"""Compile Wanxiang CC BY 4.0 YAML dictionaries + curated config layers + hotwords into Lexicon Binary v1 (MXLEX01) `lexicon.bin`."""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from mixed_ml.lexicon_binary import (
    compute_cn_flags,
    compute_en_flags,
    score_to_score_q,
    write_lexicon_bin,
)
from mixed_ml.shuangpin import DEFAULT_XIAOHE_PATH, ShuangpinScheme

DEFAULT_CN_TECH_SUPPLEMENT_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "cn_dicts" / "tech_cn_supplement.txt"
)
DEFAULT_BLOCKLIST_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "lexicon_blocklist.txt"
)


def parse_lexicon_blocklist(path: Optional[Path]) -> Dict[str, Set[str]]:
    """Parse declarative blocklist (`en:<lower>`, `cn:<text>`, `mixed:<text>`)."""
    out: Dict[str, Set[str]] = {"en": set(), "cn": set(), "mixed": set()}
    if not path or not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            kind, val = line.split(":", 1)
            kind = kind.strip().lower()
            val = val.strip()
            if not val or kind not in out:
                continue
            out[kind].add(val.lower() if kind == "en" else val)
    return out


def parse_base_en_dict_yaml(
    path: Path, default_weight: int = 10
) -> Iterable[Tuple[str, str, int, int, int]]:
    """Stream (lower_key, canonical, calibrated_weight, is_proper, raw_weight) from Wanxiang en.dict.yaml.

    Deduplicates case variants that tie on identical raw weight in favor of the all-lowercase
    spelling (avoiding spurious `IN`/`He`/`Be` proper-noun flags), and compresses raw corpus
    frequencies monotonically into `[50, 5000]` so common English words never overpower Chinese.
    """
    grouped: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    for lk, can, raw_w, prop in parse_rime_en_dict_yaml(path, default_weight=default_weight):
        if not lk.isascii() or not can.isascii() or " " in can:
            continue
        grouped[lk].append((can, raw_w, prop))

    for lk, rows in grouped.items():
        max_w = max(w for _, w, _ in rows)
        top_rows = [r for r in rows if r[1] == max_w]
        # Prefer all-lowercase when casing variants share identical weight; otherwise keep canonical.
        top_rows.sort(key=lambda r: (0 if r[0].islower() else 1, r[0]))
        can, raw_w, prop = top_rows[0]
        cal_w = int(min(5000, max(2500, round(2200.0 + 350.0 * math.log1p(max(0, raw_w))))))
        if prop:
            cal_w = max(cal_w, 4500)
        yield lk, can, cal_w, prop, raw_w

MAX_CN_CODE_LEN = 16
# Strict grammatical boundary filters for uncalibrated extension / web-crawl entries (len >= 3):
# never include productive lexical endings like `地` (基地/高地), `都` (首都), `了` (记下了/人麻了),
# or productive starters like `把` (把关), `可` (可以), `对` (对端), `和` (和平).
DANGLING_TAIL_CHARS = frozenset("把被的与及或而但")
DANGLING_HEAD_CHARS = frozenset("的了着过地得吗呢吧啊嘛")


def strip_pinyin_tones(syllable: str) -> str:
    """Normalize a possibly tone-marked pinyin syllable (e.g. `lǜ`, `ā`, `zhǎng`) to plain ASCII (`lv`, `a`, `zhang`)."""
    if syllable.isascii():
        return syllable.lower()
    nfd = unicodedata.normalize("NFD", syllable.lower())
    out: List[str] = []
    i = 0
    n = len(nfd)
    while i < n:
        ch = nfd[i]
        j = i + 1
        has_diaeresis = False
        while j < n and unicodedata.category(nfd[j]) == "Mn":
            if nfd[j] == "\u0308":
                has_diaeresis = True
            j += 1
        if ch == "u" and has_diaeresis:
            out.append("v")
        elif ch.isascii() and ch.isalpha():
            out.append(ch)
        i = j
    return "".join(out)


def parse_rime_dict_yaml(path: Path) -> Iterable[Tuple[str, List[str], int]]:
    """Stream (text, full_pinyin_syllables, weight) rows from a Rime .dict.yaml file (plain or tone-marked)."""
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
            syllables = [strip_pinyin_tones(s) for s in parts[1].strip().split() if s]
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


# Chinese province abbreviations that form 2-char vehicle license plates (e.g. `川A`, `鄂C`)
# whose 3-key Xiaohe codes (`gja`, `hub`, `jka`) collide with common odd Chinese prefixes.
PROVINCE_PLATE_PREFIXES = frozenset("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")


def parse_rime_mixed_dict_yaml(
    path: Path, scheme: ShuangpinScheme, default_weight: int = 12000
) -> Iterable[Tuple[str, str, str, int]]:
    """Stream (sp_code, sp_code, text, weight) from Wanxiang mixed.dict.yaml (`AB胶\\tAB'jiāo`)."""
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
            raw_code = parts[1].strip()
            if not text or not raw_code or len(text) > 8:
                continue
            if any(ch in text for ch in " ·（）()"):
                continue
            # Skip 2-char province license plates (`京A`, `沪B`, `鄂C`) to prevent 3-key CN prefix hijacking.
            if len(text) == 2 and text[0] in PROVINCE_PLATE_PREFIXES and text[1].isascii() and text[1].isalpha():
                continue
            cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
            has_ascii = any(ch.isascii() and ch.isalnum() for ch in text)
            if cjk_count == 0 or not has_ascii or "'" not in raw_code:
                continue
            weight = default_weight
            if len(parts) >= 3:
                try:
                    weight = int(parts[2].strip())
                except ValueError:
                    weight = default_weight

            tokens = [tok for tok in raw_code.split("'") if tok]
            sp_parts: List[str] = []
            syl_count = 0
            ok = True
            text_lower = text.lower()
            for tok in tokens:
                if tok.isascii() and tok.lower() in text_lower:
                    sp_parts.append(tok.lower())
                    continue
                py = strip_pinyin_tones(tok)
                sp = scheme.encode_syllables([py]) if py else None
                if sp is not None:
                    sp_parts.append(sp)
                    syl_count += 1
                elif tok.isascii():
                    sp_parts.append(tok.lower())
                else:
                    ok = False
                    break
            if not ok or syl_count != cjk_count:
                continue
            sp_code = "".join(sp_parts)
            if sp_code and sp_code.isascii() and len(sp_code) <= MAX_CN_CODE_LEN:
                yield sp_code, sp_code, text, weight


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


def _has_dangling_boundary(text: str) -> bool:
    return len(text) >= 3 and (text[-1] in DANGLING_TAIL_CHARS or text[0] in DANGLING_HEAD_CHARS)


def _should_keep_cleaned_cn_entry(
    text: str,
    syllables: List[str],
    sp_code: str,
    weight: int,
    *,
    source_kind: str,
) -> bool:
    """Apply principled source-aware hygiene filters to Chinese lexicon entries.

    source_kind: '8105' | 'base' | 'ext' | 'tencent'
    - `8105`: keep all valid single-character readings.
    - `base`: preserve empirical-frequency vocabulary, pruning ultra-rare tail entries
      (`weight < 10/15/30`) and non-BMP / `·` / `len > 8`.
    - `ext`: preserve curated modern Chinese vocabulary (`len 2..8`), pruning structural defects
      and dangling clause boundaries.
    - `tencent`: keep 2-char entries and drop unannotated web-crawl phrases of length >= 3.
    """
    if not sp_code or not sp_code.isascii() or len(sp_code) > MAX_CN_CODE_LEN:
        return False
    if source_kind in {"8105", "zi"}:
        return len(text) == 1 and len(syllables) == 1 and _is_bmp_text(text) and _is_clean_cjk_phrase(text)
    if not _is_bmp_text(text) or "·" in text or "-" in text or len(text) != len(syllables):
        return False
    if len(sp_code) != len(text) * 2:
        return False

    char_len = len(text)
    if char_len == 2:
        return True

    if source_kind == "base":
        min_w = 5 if char_len == 3 else (10 if char_len == 4 else 30)
        return weight >= min_w

    if source_kind == "ext":
        if not _is_clean_cjk_phrase(text):
            return False
        return not _has_dangling_boundary(text)

    if source_kind == "tencent":
        return False

    return True


def _is_all_valid_shuangpin_pairs(code: str, valid_pairs: set[str]) -> bool:
    if len(code) < 2 or (len(code) & 1) != 0:
        return False
    for idx in range(0, len(code), 2):
        if code[idx : idx + 2] not in valid_pairs:
            return False
    return True


def _collect_lexicon_entries(
    scheme: ShuangpinScheme,
    rime_dicts: Optional[List[Path]] = None,
    rime_unannotated_dicts: Optional[List[Path]] = None,
    rime_en_dicts: Optional[List[Path]] = None,
    base_en_dicts: Optional[List[Path]] = None,
    rime_mixed_tables: Optional[List[Path]] = None,
    cn_dicts: Optional[List[Path]] = None,
    en_dicts: Optional[List[Path]] = None,
    general_en_dicts: Optional[List[Path]] = None,
    min_general_en_weight: int = 5,
    hotwords_yaml: Optional[Path] = None,
    blocklist_path: Optional[Path] = None,
    clean_noise: bool = False,
) -> Dict[str, Any]:
    """Parse, clean, and deduplicate Chinese, mixed CN-EN, and English entries."""
    blocklist = parse_lexicon_blocklist(blocklist_path)
    # Deduplicate Chinese entries keeping max weight per (sp_code, text), while
    # summing same-reading tones from single-character `zi.dict.yaml` and protecting
    # explicitly weighted entries from flat-default (`weight=100`) overwrites.
    cn_best: Dict[Tuple[str, str], Tuple[str, int, bool]] = {}
    cn_explicit: set[Tuple[str, str]] = set()
    mixed_best: Dict[Tuple[str, str], Tuple[str, int]] = {}
    char_pinyins: Dict[str, List[Tuple[str, int]]] = {}
    in_word_char_weight: Dict[Tuple[str, str], int] = defaultdict(int)
    base_word_mass = 0

    cn_skipped = 0
    raw_by_source: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    kept_by_source_len: Dict[str, Counter[int]] = defaultdict(Counter)

    for dict_path in rime_dicts or []:
        parsed_rows = list(parse_rime_dict_yaml(dict_path))
        is_flat_curated = (
            len(parsed_rows) >= 50 and all(w == 100 for _, _, w in parsed_rows)
        )
        dict_name = dict_path.name.lower()
        if "8105" in dict_name:
            src_kind = "8105"
        elif dict_name == "zi.dict.yaml":
            src_kind = "zi"
        elif is_flat_curated or "ext" in dict_name:
            src_kind = "ext"
        else:
            src_kind = "base"

        for text, syllables, weight in parsed_rows:
            raw_by_source[src_kind] += 1
            if text in blocklist["cn"]:
                cn_skipped += 1
                continue
            if len(text) == 1 and len(syllables) == 1:
                char_pinyins.setdefault(text, []).append((syllables[0], weight))
            elif src_kind == "base" and len(text) >= 2 and len(text) == len(syllables) and weight > 0:
                base_word_mass += weight
                for ch, syl in zip(text, syllables):
                    ch_sp = scheme.encode_syllables([syl])
                    if ch_sp:
                        in_word_char_weight[(ch_sp, ch)] += weight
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
            ):
                cn_skipped += 1
                continue

            key = (sp_code, text)
            cn_explicit.add(key)

            prev = cn_best.get(key)
            if prev is None:
                kept_by_source[src_kind] += 1
                kept_by_source_len[src_kind][len(text)] += 1
                cn_best[key] = (" ".join(syllables), weight, False)
            elif src_kind == "zi":
                # Sum raw weights across distinct tones sharing the same toneless Xiaohe code.
                cn_best[key] = (prev[0], prev[1] + weight, prev[2])
            elif weight > prev[1]:
                cn_best[key] = (" ".join(syllables), weight, prev[2])

    # Normalize Wanxiang `zi.dict.yaml` single-character entries via parameter-free MLE over
    # Wanxiang's own corpus: `P(c) = max(zi(c) / N_tokens, (zi(c) + in_word(c)) / N_chars)`.
    # Standalone particles (`的`/`得`/`呢`/`再`) naturally keep their segmented token probability,
    # while bound/classifier chars (`第`/`期`/`起`/`实`) recover their true unsegmented character
    # probability without any hand-tuned multipliers or power-law distortion.
    if kept_by_source.get("zi", 0) > 0 and kept_by_source.get("8105", 0) == 0:
        zi_mass = sum(
            w
            for (sp, txt), (_, w, _) in cn_best.items()
            if len(sp) == 2 and len(txt) == 1 and w > 0
        )
        in_word_mass = sum(in_word_char_weight.values())
        total_tokens = zi_mass + base_word_mass
        total_chars = zi_mass + in_word_mass
        if total_tokens > 0 and total_chars > 0:
            for key, (py, w, is_tech) in list(cn_best.items()):
                if len(key[0]) == 2 and len(key[1]) == 1 and w > 0:
                    p_token = float(w) / float(total_tokens)
                    p_char = float(w + in_word_char_weight.get(key, 0)) / float(total_chars)
                    cal_zi_w = max(1, int(round(1_000_000_000.0 * max(p_token, p_char))))
                    cn_best[key] = (py, cal_zi_w, is_tech)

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
            ):
                cn_skipped += 1
                continue
            key = (sp_code, text)
            if key in cn_explicit:
                continue
            prev = cn_best.get(key)
            if prev is None or weight > prev[1]:
                if prev is None:
                    kept_by_source["tencent"] += 1
                    kept_by_source_len["tencent"][len(text)] += 1
                cn_best[key] = (" ".join(syllables), weight, prev[2] if prev else False)

    for table_path in rime_mixed_tables or []:
        if table_path.suffix.lower() in {".yaml", ".yml"}:
            mixed_rows = parse_rime_mixed_dict_yaml(table_path, scheme)
        else:
            mixed_rows = parse_rime_mixed_table(table_path)
        for sp_code, pinyin, text, weight in mixed_rows:
            raw_by_source["mixed"] += 1
            if text in blocklist["mixed"]:
                continue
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

    # English entries: (weight, is_proper, is_tech, is_rare_tail)
    en_best: Dict[Tuple[str, str], Tuple[int, int, bool, bool]] = {}

    def add_en_row(
        lower_key: str,
        canonical: str,
        weight: int,
        is_proper: int,
        is_tech: bool,
        is_rare_tail: bool = False,
    ) -> None:
        if not lower_key or not lower_key.isascii() or "\x00" in lower_key:
            return
        if not is_tech and lower_key in blocklist["en"]:
            return
        key = (lower_key, canonical)
        prev = en_best.get(key)
        if prev is None:
            en_best[key] = (weight, is_proper, is_tech, is_rare_tail)
        else:
            en_best[key] = (
                max(weight, prev[0]),
                max(is_proper, prev[1]),
                prev[2] or is_tech,
                prev[3] and is_rare_tail,
            )

    cn_code_set = {sp_code for sp_code, _ in cn_best.keys()}

    for base_en_path in base_en_dicts or []:
        base_added = 0
        base_skipped = 0
        for lk, can, cal_w, prop, raw_w in parse_base_en_dict_yaml(base_en_path):
            if lk in blocklist["en"]:
                base_skipped += 1
                continue
            n = len(lk)
            if n < 2 or not lk.isalpha():
                base_skipped += 1
                continue
            if n == 2:
                # Only high-frequency real 2-letter English function words; acronyms live in config/en_dicts/.
                if raw_w < 10_000 or not can.islower():
                    base_skipped += 1
                    continue
            elif n <= 4:
                # Preserve proper nouns/acronyms (`GPT`, `MBR`, `SUV`, `DLC`, `YAML`) and attested lowercase (`docs`, `org`).
                if not prop and raw_w < 5:
                    base_skipped += 1
                    continue
            else:
                if (not prop and raw_w < min_general_en_weight) or lk in cn_code_set:
                    base_skipped += 1
                    continue
            add_en_row(lk, can, cal_w, prop, False, is_rare_tail=(not prop and raw_w < 20))
            base_added += 1
        kept_by_source["base_en"] += base_added
        raw_by_source["base_en_skipped"] += base_skipped

    for rime_en_path in rime_en_dicts or []:
        default_w = 12000 if "ext" in rime_en_path.name else 5000
        for lk, can, w, prop in parse_rime_en_dict_yaml(rime_en_path, default_weight=default_w):
            add_en_row(lk, can, w, prop, False)

    for en_path in en_dicts or []:
        for lk, can, w, prop in parse_english_tsv(en_path):
            # Ensure curated multi-char proper tech nouns sit cleanly above base_en's 5000 cap.
            eff_w = max(w, 6000) if (prop and len(lk) >= 4) else w
            add_en_row(lk, can, eff_w, prop, True)

    if general_en_dicts:
        existing_en_keys = {lk for lk, _ in en_best.keys()}
        gen_added = 0
        gen_skipped = 0
        for gen_path in general_en_dicts:
            if gen_path.suffix.lower() in {".yaml", ".yml"}:
                gen_rows = parse_rime_en_dict_yaml(gen_path, default_weight=50)
            else:
                gen_rows = parse_english_tsv(gen_path)
            for lk, can, w, prop in gen_rows:
                if lk in existing_en_keys or lk in blocklist["en"]:
                    continue
                if len(lk) < 5 or not lk.isascii() or not lk.isalpha() or not can.isascii() or " " in can:
                    gen_skipped += 1
                    continue
                if w < min_general_en_weight:
                    gen_skipped += 1
                    continue
                if lk in cn_code_set:
                    gen_skipped += 1
                    continue
                capped_w = min(w, 4500)
                add_en_row(lk, can, capped_w, prop, False, is_rare_tail=(w < 20))
                existing_en_keys.add(lk)
                gen_added += 1
        kept_by_source["general_en"] = gen_added
        raw_by_source["general_en_skipped"] = gen_skipped

    if hotwords_yaml and hotwords_yaml.exists():
        for lk, can, w, prop in parse_simple_hotwords_yaml(hotwords_yaml):
            add_en_row(lk, can, max(w * 200, 30000), prop, True)

    return {
        "cn_best": cn_best,
        "mixed_best": mixed_best,
        "en_best": en_best,
        "cn_skipped": cn_skipped,
        "raw_by_source": dict(raw_by_source),
        "kept_by_source": dict(kept_by_source),
        "kept_by_source_len": {k: dict(sorted(v.items())) for k, v in kept_by_source_len.items()},
    }


def compile_binary_lexicon(
    output_bin: Path,
    scheme_path: Path = DEFAULT_XIAOHE_PATH,
    rime_dicts: Optional[List[Path]] = None,
    rime_unannotated_dicts: Optional[List[Path]] = None,
    rime_en_dicts: Optional[List[Path]] = None,
    base_en_dicts: Optional[List[Path]] = None,
    rime_mixed_tables: Optional[List[Path]] = None,
    cn_dicts: Optional[List[Path]] = None,
    en_dicts: Optional[List[Path]] = None,
    general_en_dicts: Optional[List[Path]] = None,
    min_general_en_weight: int = 5,
    hotwords_yaml: Optional[Path] = None,
    blocklist_path: Optional[Path] = None,
    clean_noise: bool = True,
    max_symspell_words: Optional[int] = 35_000,
) -> Dict[str, Any]:
    """Compile cleaned dictionaries into Lexicon Binary v1 (MXLEX01) zero-copy `lexicon.bin`."""
    scheme = ShuangpinScheme.from_json(scheme_path)

    collected = _collect_lexicon_entries(
        scheme=scheme,
        rime_dicts=rime_dicts,
        rime_unannotated_dicts=rime_unannotated_dicts,
        rime_en_dicts=rime_en_dicts,
        base_en_dicts=base_en_dicts,
        rime_mixed_tables=rime_mixed_tables,
        cn_dicts=cn_dicts,
        en_dicts=en_dicts,
        general_en_dicts=general_en_dicts,
        min_general_en_weight=min_general_en_weight,
        hotwords_yaml=hotwords_yaml,
        blocklist_path=blocklist_path,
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
    for (lk, can), (w, prop, is_tech, is_rare_tail) in collected["en_best"].items():
        flags = compute_en_flags(lk, can, w, prop, is_tech=is_tech)
        # Rare non-tech general English tail carries a modest -3.0 prior offset so 1-edit SymSpell
        # corrections of high-frequency tech/common words win over rare web-typo homographs
        # (e.g. `claud`/`reids` vs `Claude`/`Redis`) while genuine rare words without high-frequency
        # fuzzy neighbors still win cleanly over broken Chinese parses.
        score_offset = -3.0 if (not is_tech and (is_rare_tail or w < 20)) else 0.0
        score_q = score_to_score_q(w, score_offset=score_offset)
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
        max_symspell_words=max_symspell_words,
    )
    bin_stats.update(
        {
            "cn_skipped": collected["cn_skipped"],
            "raw_by_source": collected["raw_by_source"],
            "kept_by_source": collected["kept_by_source"],
            "kept_by_source_len": collected["kept_by_source_len"],
        }
    )
    return bin_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile Wanxiang YAML + config supplements into Lexicon Binary v1 (MXLEX01) zero-copy lexicon.bin."
    )
    parser.add_argument(
        "--binary-output",
        required=True,
        type=Path,
        help="Output Lexicon Binary v1 (MXLEX01) zero-copy binary lexicon path (e.g. lexicon.bin)",
    )
    parser.add_argument("--scheme", type=Path, default=DEFAULT_XIAOHE_PATH)
    parser.add_argument("--rime-dict", type=Path, action="append", default=[])
    parser.add_argument("--rime-unannotated-dict", type=Path, action="append", default=[])
    parser.add_argument("--rime-en-dict", type=Path, action="append", default=[])
    parser.add_argument(
        "--base-en-dict",
        type=Path,
        action="append",
        default=[],
        help="Primary corpus-weighted English YAML lexicon (e.g. Wanxiang en.dict.yaml) with log-compressed calibration and 2-4 char hygiene.",
    )
    parser.add_argument("--rime-mixed-table", type=Path, action="append", default=[])
    parser.add_argument(
        "--cn-dict",
        type=Path,
        action="append",
        default=None,
        help="Additional Chinese TSV lexicon (text<TAB>pinyin<TAB>weight). Defaults to config/cn_dicts/tech_cn_supplement.txt if present.",
    )
    parser.add_argument("--en-dict", type=Path, action="append", default=[])
    parser.add_argument(
        "--general-en-dict",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional supplemental general English lexicon (TSV or YAML). "
            "New additions are filtered to len >= 5, non-CN-Shuangpin-colliding, and is_tech=False."
        ),
    )
    parser.add_argument(
        "--min-general-en-weight",
        type=int,
        default=5,
        help="Minimum raw weight for --base-en-dict (len>=5) and --general-en-dict additions (default: 5).",
    )
    parser.add_argument(
        "--max-symspell-words",
        type=int,
        default=35_000,
        help="Cap SymSpellDelete1Table indexing to top-N highest-weight English words (always keeping tech words; default: 35000).",
    )
    parser.add_argument("--hotwords", type=Path, default=None)
    parser.add_argument(
        "--blocklist",
        type=Path,
        default=DEFAULT_BLOCKLIST_PATH if DEFAULT_BLOCKLIST_PATH.exists() else None,
        help="Declarative blocklist file (`en:`, `cn:`, `mixed:` entries to exclude from upstream dicts).",
    )
    args = parser.parse_args()

    bin_stats = compile_binary_lexicon(
        output_bin=args.binary_output,
        scheme_path=args.scheme,
        rime_dicts=args.rime_dict,
        rime_unannotated_dicts=args.rime_unannotated_dict,
        rime_en_dicts=args.rime_en_dict,
        base_en_dicts=args.base_en_dict,
        rime_mixed_tables=args.rime_mixed_table,
        cn_dicts=args.cn_dict,
        en_dicts=args.en_dict,
        general_en_dicts=args.general_en_dict,
        min_general_en_weight=args.min_general_en_weight,
        hotwords_yaml=args.hotwords,
        blocklist_path=args.blocklist,
        clean_noise=True,
        max_symspell_words=args.max_symspell_words,
    )
    print(f"Compiled binary lexicon -> {args.binary_output}: {bin_stats}")


if __name__ == "__main__":
    main()
