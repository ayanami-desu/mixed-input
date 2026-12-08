"""Compile rime-ice YAML dictionaries + English lexicons + hotwords into L1 SQLite DB."""

from __future__ import annotations

import argparse
import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from mixed_ml.rime_gram import RimeGramReader
from mixed_ml.shuangpin import DEFAULT_XIAOHE_PATH, ShuangpinScheme

DEFAULT_CN_TECH_SUPPLEMENT_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "cn_dicts" / "tech_cn_supplement.txt"
)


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
    cn_skipped = 0
    cn_calibrated_curated = 0
    cn_calibrated_unannotated = 0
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

            # Deduplicate Chinese entries keeping max weight per (sp_code, text), while
            # protecting explicitly weighted entries (`8105`/`base`) from being overwritten
            # by flat-default (`weight=100`) extension/unannotated dictionaries.
            cn_best: Dict[Tuple[str, str], Tuple[str, int]] = {}
            cn_explicit: set[Tuple[str, str]] = set()
            char_pinyins: Dict[str, List[Tuple[str, int]]] = {}
            gram_weight_cache_curated: Dict[str, int] = {}
            gram_weight_cache_unannotated: Dict[str, int] = {}

            for dict_path in rime_dicts or []:
                parsed_rows = list(parse_rime_dict_yaml(dict_path))
                # Detect flat-weight extension dicts (e.g. `ext.dict.yaml`, where every entry has default weight 100).
                is_flat_curated = (
                    gram_reader is not None
                    and len(parsed_rows) >= 50
                    and all(w == 100 for _, _, w in parsed_rows)
                )
                for text, syllables, weight in parsed_rows:
                    if len(text) == 1 and len(syllables) == 1:
                        char_pinyins.setdefault(text, []).append((syllables[0], weight))
                    sp_code = scheme.encode_syllables(syllables)
                    if sp_code is None:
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
                        cn_best[key] = (" ".join(syllables), weight)

            for dict_path in rime_unannotated_dicts or []:
                for text, syllables, weight in parse_rime_unannotated_dict_yaml(dict_path, char_pinyins):
                    sp_code = scheme.encode_syllables(syllables)
                    if sp_code is None:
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
                        cn_best[key] = (" ".join(syllables), weight)

            for table_path in rime_mixed_tables or []:
                for sp_code, pinyin, text, weight in parse_rime_mixed_table(table_path):
                    key = (sp_code, text)
                    prev = cn_best.get(key)
                    if prev is None or weight > prev[1]:
                        cn_best[key] = (pinyin, weight)

            resolved_cn_dicts = cn_dicts
            if resolved_cn_dicts is None:
                resolved_cn_dicts = (
                    [DEFAULT_CN_TECH_SUPPLEMENT_PATH]
                    if DEFAULT_CN_TECH_SUPPLEMENT_PATH.exists()
                    else []
                )
            for cn_path in resolved_cn_dicts:
                for text, syllables, weight in parse_chinese_tsv(cn_path):
                    sp_code = scheme.encode_syllables(syllables)
                    if sp_code is None:
                        cn_skipped += 1
                        continue
                    key = (sp_code, text)
                    prev = cn_best.get(key)
                    if prev is None or weight > prev[1]:
                        cn_best[key] = (" ".join(syllables), weight)

            cn_rows = [
                (sp_code, pinyin, text, weight)
                for (sp_code, text), (pinyin, weight) in cn_best.items()
            ]
            conn.executemany(
                "INSERT INTO cn_entries (sp_code, pinyin, text, weight) VALUES (?, ?, ?, ?)",
                cn_rows,
            )
            cn_count = len(cn_rows)

            # Deduplicate English entries keeping max weight per (lower_key, canonical)
            en_best: Dict[Tuple[str, str], Tuple[int, int]] = {}

            def add_en_row(lower_key: str, canonical: str, weight: int, is_proper: int) -> None:
                key = (lower_key, canonical)
                prev = en_best.get(key)
                if prev is None or weight > prev[0]:
                    en_best[key] = (weight, max(is_proper, prev[1] if prev else 0))

            for rime_en_path in rime_en_dicts or []:
                default_w = 12000 if "ext" in rime_en_path.name else 5000
                for lk, can, w, prop in parse_rime_en_dict_yaml(rime_en_path, default_weight=default_w):
                    add_en_row(lk, can, w, prop)

            for en_path in en_dicts or []:
                for lk, can, w, prop in parse_english_tsv(en_path):
                    add_en_row(lk, can, w, prop)

            if hotwords_yaml and hotwords_yaml.exists():
                for lk, can, w, prop in parse_simple_hotwords_yaml(hotwords_yaml):
                    # Boost explicit user hotwords above generic English dictionary weights
                    add_en_row(lk, can, max(w * 200, 30000), prop)

            en_rows = [
                (lk, can, w, prop)
                for (lk, can), (w, prop) in en_best.items()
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
        "cn_skipped": cn_skipped,
        "cn_calibrated_curated": cn_calibrated_curated,
        "cn_calibrated_unannotated": cn_calibrated_unannotated,
        "en_entries": en_count,
        "preserved_user_freq": len(saved_user_freq),
        "preserved_user_margin": len(saved_user_margin),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile rime-ice YAML + English/Hotwords into MixedInput L1 SQLite DB."
    )
    parser.add_argument("--output", type=Path, required=True, help="Output SQLite DB path")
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
        "--fresh",
        action="store_true",
        help="Do not preserve user_freq / user_context_margin from an existing DB",
    )
    args = parser.parse_args()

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
    )
    print(f"Compiled lexicon -> {args.output}: {stats}")


if __name__ == "__main__":
    main()
