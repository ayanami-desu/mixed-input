"""Derive 'ideal' delimited Xiaohe Shuangpin codes from benchmark expected text.

Reconstructs the code a perfect typist would produce, splitting Chinese runs by
phrase/syllable run and English/ASCII tokens verbatim, joined with apostrophes,
to feed the Rime baseline (`ml/tools/rime_eval.c`).

Polyphone resolution strategy (zero external dependencies):
1. If the input row has `raw_code`, align `expected` against `raw_code` using all
   candidate Xiaohe codes from `lexicon.sqlite` (`cn_entries`) so polyphones
   match `raw_code` 100% accurately.
2. Otherwise (or when `raw_code` has intentional typos, e.g. fuzzy benchmarks),
   use `pypinyin` if installed, or fall back to DP phrase/character lookup from
   `lexicon.sqlite` (`SELECT text, sp_code, weight FROM cn_entries`).

Usage:
  python3 ml/tools/make_oracle.py [input.jsonl] [output.jsonl] [--db PATH]
  python3 ml/tools/make_oracle.py --input IN.jsonl --output OUT.jsonl --db PATH
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_DB = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.sqlite"
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "benchmark_v1.jsonl"
DEFAULT_OUTPUT = Path("/tmp/bench_oracle.jsonl")

TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+")

try:
    from pypinyin import Style, lazy_pinyin, load_phrases_dict  # type: ignore

    _HAS_PYPINYIN = True
    _PYPINYIN_PHRASES_LOADED = False
except ImportError:
    _HAS_PYPINYIN = False
    _PYPINYIN_PHRASES_LOADED = False

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mixed_ml.shuangpin import load_xiaohe

    _SCHEME = load_xiaohe()
except Exception:
    _SCHEME = None


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class OracleLexicon:
    """Zero-dependency Hanzi/phrase -> Xiaohe code lookup backed by lexicon.sqlite."""

    def __init__(self, db_path: Optional[Path]) -> None:
        self.char_codes: Dict[str, List[str]] = {}
        self.phrase_codes: Dict[str, Tuple[str, int]] = {}
        if not db_path or not db_path.exists():
            return

        conn = sqlite3.connect(str(db_path))
        try:
            # Load single-Hanzi 2-key codes ordered by descending frequency weight.
            for text, sp_code, _weight in conn.execute(
                "SELECT text, sp_code, weight FROM cn_entries "
                "WHERE length(sp_code) = 2 ORDER BY weight DESC"
            ):
                if len(text) == 1 and is_cjk(text):
                    lst = self.char_codes.setdefault(text, [])
                    if sp_code not in lst:
                        lst.append(sp_code)

            # Load multi-Hanzi phrases (2..6 chars) for polyphone disambiguation on fallback.
            for text, sp_code, weight in conn.execute(
                "SELECT text, sp_code, weight FROM cn_entries "
                "WHERE length(text) BETWEEN 2 AND 6 "
                "AND length(sp_code) = 2 * length(text) "
                "ORDER BY weight DESC"
            ):
                if all(is_cjk(c) for c in text) and text not in self.phrase_codes:
                    self.phrase_codes[text] = (sp_code, int(weight))
        finally:
            conn.close()

    def codes_for_char(self, ch: str) -> List[str]:
        codes = list(self.char_codes.get(ch, ()))
        if _HAS_PYPINYIN and _SCHEME is not None:
            syl = lazy_pinyin(ch, style=Style.NORMAL, strict=False)[0]
            c = _SCHEME.encode_syllable(syl)
            if c and c not in codes:
                codes.append(c)
        return codes

    def encode_cn_fallback(self, text: str) -> Optional[str]:
        """Encode a pure CJK string using pypinyin (if available) or sqlite DP."""
        global _PYPINYIN_PHRASES_LOADED
        if _HAS_PYPINYIN and _SCHEME is not None:
            if not _PYPINYIN_PHRASES_LOADED:
                load_phrases_dict(
                    {
                        "微调": [["wei"], ["tiao"]],
                        "重构": [["chong"], ["gou"]],
                        "重排": [["chong"], ["pai"]],
                        "调参": [["tiao"], ["can"]],
                        "回调": [["hui"], ["diao"]],
                        "加载": [["jia"], ["zai"]],
                    }
                )
                _PYPINYIN_PHRASES_LOADED = True
            syls = lazy_pinyin(text, style=Style.NORMAL, strict=False)
            if len(syls) == len(text):
                parts: List[str] = []
                ok = True
                for ch, syl in zip(text, syls):
                    c = _SCHEME.encode_syllable(syl)
                    if c is None:
                        fb = self.char_codes.get(ch)
                        c = fb[0] if fb else None
                    if c is None:
                        ok = False
                        break
                    parts.append(c)
                if ok:
                    return "".join(parts)

        # DP segmentation maximizing phrase length + log(weight), falling back to top single char.
        n = len(text)
        best_score: List[float] = [-1e18] * (n + 1)
        best_prev: List[Tuple[int, str]] = [(-1, "")] * (n + 1)
        best_score[0] = 0.0

        for i in range(n):
            if best_score[i] < -1e17:
                continue
            # Single character transition
            ch = text[i]
            c_list = self.char_codes.get(ch)
            if c_list:
                cand = best_score[i] + 1.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = (i, c_list[0])
            # Multi-character phrase transition
            for length in range(2, min(6, n - i) + 1):
                sub = text[i : i + length]
                entry = self.phrase_codes.get(sub)
                if entry is not None:
                    sp_code, weight = entry
                    bonus = length * 3.0 + 0.5 * math.log1p(max(weight, 1))
                    cand = best_score[i] + bonus
                    if cand > best_score[i + length]:
                        best_score[i + length] = cand
                        best_prev[i + length] = (i, sp_code)

        if best_score[n] < -1e17:
            return None

        segs: List[str] = []
        cur = n
        while cur > 0:
            prev_i, sp_code = best_prev[cur]
            segs.append(sp_code)
            cur = prev_i
        segs.reverse()
        return "".join(segs)


def tokenize_expected(expected: str) -> List[Tuple[str, str]]:
    """Split expected text into ('cn', run) and ('en', word) tokens."""
    tokens: List[Tuple[str, str]] = []
    for m in TOKEN_RE.finditer(expected):
        seg = m.group()
        if is_cjk(seg[0]):
            tokens.append(("cn", seg))
        else:
            for word in seg.split():
                tokens.append(("en", word))
    return tokens


def ascii_variants(word: str) -> List[str]:
    """Candidate raw_code forms for an ASCII/non-CJK token."""
    low = word.lower()
    variants: List[str] = [low]
    for pattern in (r"[^a-z0-9.:_-]", r"[^a-z0-9.:]", r"[^a-z0-9]"):
        cleaned = re.sub(pattern, "", low)
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
    return variants


def align_with_raw_code(
    tokens: Sequence[Tuple[str, str]],
    raw_code: str,
    lex: OracleLexicon,
) -> Optional[List[str]]:
    """Align expected tokens exactly against raw_code to disambiguate polyphones."""
    raw = raw_code.replace("'", "").lower()
    if not raw:
        return None

    def dfs(ti: int, ri: int) -> Optional[List[str]]:
        if ti == len(tokens):
            return [] if ri == len(raw) else None
        kind, txt = tokens[ti]
        if kind == "cn":
            def dfs_cn(ci: int, rj: int, acc: List[str]) -> Optional[List[str]]:
                if ci == len(txt):
                    rest = dfs(ti + 1, rj)
                    return ["".join(acc)] + rest if rest is not None else None
                for code in lex.codes_for_char(txt[ci]):
                    if raw.startswith(code, rj):
                        acc.append(code)
                        res = dfs_cn(ci + 1, rj + len(code), acc)
                        if res is not None:
                            return res
                        acc.pop()
                return None

            return dfs_cn(0, ri, [])

        for cand in ascii_variants(txt):
            if cand and raw.startswith(cand, ri):
                rest = dfs(ti + 1, ri + len(cand))
                if rest is not None:
                    return [cand] + rest
        # Pure punctuation token that contributes nothing to raw_code
        if not re.sub(r"[^a-z0-9]", "", txt.lower()):
            return dfs(ti + 1, ri)
        return None

    return dfs(0, 0)


def oracle_code(
    expected: str,
    lex: OracleLexicon,
    raw_code: str = "",
) -> Optional[str]:
    """Segment expected text into Chinese runs and English/ASCII tokens, encode each."""
    tokens = tokenize_expected(expected)
    if not tokens:
        return None

    if raw_code:
        aligned = align_with_raw_code(tokens, raw_code, lex)
        if aligned is not None:
            parts = [p for p in aligned if p]
            return "'".join(parts) if parts else None

    parts = []
    for kind, txt in tokens:
        if kind == "en":
            cleaned = re.sub(r"[^a-z0-9.:_-]", "", txt.lower())
            if cleaned:
                parts.append(cleaned)
        else:
            code = lex.encode_cn_fallback(txt)
            if code is None:
                return None
            parts.append(code)
    return "'".join(parts) if parts else None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate apostrophe-delimited Xiaohe Shuangpin oracle JSONL."
    )
    parser.add_argument("input_pos", nargs="?", help="Input dataset JSONL path")
    parser.add_argument("output_pos", nargs="?", help="Output oracle JSONL path")
    parser.add_argument("-i", "--input", dest="input_flag", help="Input dataset JSONL path")
    parser.add_argument("-o", "--output", dest="output_flag", help="Output oracle JSONL path")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Path to lexicon.sqlite (default: {DEFAULT_DB})",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    src = Path(args.input_flag or args.input_pos or DEFAULT_INPUT)
    dst = Path(args.output_flag or args.output_pos or DEFAULT_OUTPUT)

    if not args.db.exists() and not _HAS_PYPINYIN:
        print(
            f"error: neither lexicon DB ({args.db}) nor pypinyin is available",
            file=sys.stderr,
        )
        return 1

    lex = OracleLexicon(args.db)
    rows = [json.loads(line) for line in src.open("r", encoding="utf-8") if line.strip()]
    out: List[dict] = []
    skipped = 0
    for r in rows:
        code = oracle_code(r["expected"], lex, raw_code=r.get("raw_code", ""))
        if code is None:
            skipped += 1
            continue
        out.append(
            {
                "id": r["id"],
                "category": r.get("category"),
                "raw_code": code,
                "expected": r["expected"],
                "context": r.get("context", ""),
                "hotwords": r.get("hotwords", []),
            }
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(f"oracle cases: {len(out)}, skipped: {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
