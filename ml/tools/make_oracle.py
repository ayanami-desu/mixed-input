"""Derive 'ideal' delimited Xiaohe Shuangpin codes from benchmark expected text.

Reconstructs the code a perfect typist would produce, splitting Chinese runs by
phrase/syllable run and English/ASCII tokens verbatim, joined with apostrophes,
to feed the Rime baseline (`ml/tools/rime_eval.c`).

Polyphone resolution strategy (zero external dependencies):
1. If the input row has `raw_code`, align `expected` against `raw_code` using all
   candidate Xiaohe codes from `lexicon.bin` so polyphones match `raw_code` 100% accurately.
2. Otherwise (or when `raw_code` has intentional typos, e.g. fuzzy benchmarks),
   use `pypinyin` if installed, or fall back to DP phrase/character lookup from `lexicon.bin`.

Usage:
  python3 ml/tools/make_oracle.py [input.jsonl] [output.jsonl] [--lexicon-bin PATH]
  python3 ml/tools/make_oracle.py --input IN.jsonl --output OUT.jsonl --lexicon-bin PATH
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_LEXICON_BIN = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.bin"
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "data" / "benchmark_all.jsonl"
DEFAULT_OUTPUT = Path("/tmp/bench_oracle.jsonl")

TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+")

try:
    from pypinyin import Style, lazy_pinyin, load_phrases_dict  # type: ignore

    _HAS_PYPINYIN = True
    _PYPINYIN_PHRASES_LOADED = False
except ImportError:
    _HAS_PYPINYIN = False
    _PYPINYIN_PHRASES_LOADED = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mixed_ml.lexicon_binary import LOG_NORM, SCORE_Q_SCALE, LexiconBinaryReader

try:
    from mixed_ml.shuangpin import load_xiaohe

    _SCHEME = load_xiaohe()
except Exception:
    _SCHEME = None


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


class OracleLexicon:
    """Zero-dependency Hanzi/phrase -> Xiaohe code lookup backed by lexicon.bin."""

    def __init__(self, lexicon_bin_path: Optional[Path]) -> None:
        self.char_codes: Dict[str, List[str]] = {}
        self.phrase_codes: Dict[str, Tuple[str, int]] = {}
        if not lexicon_bin_path or not lexicon_bin_path.exists():
            return

        reader = LexiconBinaryReader(lexicon_bin_path, verify_crc=False)
        char_scores: Dict[str, Dict[str, int]] = {}
        phrase_best_q: Dict[str, Tuple[str, int]] = {}
        for sp_code, rec in reader.iter_cn_entries():
            text = rec.text
            if len(sp_code) == 2 and len(text) == 1 and is_cjk(text):
                prev_q = char_scores.setdefault(text, {}).get(sp_code)
                if prev_q is None or rec.score_q > prev_q:
                    char_scores[text][sp_code] = rec.score_q
            elif 2 <= len(text) <= 6 and len(sp_code) == 2 * len(text) and all(is_cjk(c) for c in text):
                prev = phrase_best_q.get(text)
                if prev is None or rec.score_q > prev[1]:
                    phrase_best_q[text] = (sp_code, rec.score_q)

        for ch, code_map in char_scores.items():
            self.char_codes[ch] = [c for c, _ in sorted(code_map.items(), key=lambda kv: -kv[1])]
        for text, (sp_code, score_q) in phrase_best_q.items():
            weight = max(1, int(round(math.exp(score_q / SCORE_Q_SCALE + LOG_NORM) - 1.0)))
            self.phrase_codes[text] = (sp_code, weight)

    def codes_for_char(self, ch: str) -> List[str]:
        codes = list(self.char_codes.get(ch, ()))
        if _HAS_PYPINYIN and _SCHEME is not None:
            syl = lazy_pinyin(ch, style=Style.NORMAL, strict=False)[0]
            c = _SCHEME.encode_syllable(syl)
            if c and c not in codes:
                codes.append(c)
        return codes

    def encode_cn_fallback(self, text: str) -> Optional[str]:
        """Encode a pure CJK string using pypinyin (if available) or lexicon.bin DP."""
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
        "--lexicon-bin",
        type=Path,
        default=DEFAULT_LEXICON_BIN,
        help=f"Path to lexicon.bin (default: {DEFAULT_LEXICON_BIN})",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    src = Path(args.input_flag or args.input_pos or DEFAULT_INPUT)
    dst = Path(args.output_flag or args.output_pos or DEFAULT_OUTPUT)

    if not args.lexicon_bin.exists() and not _HAS_PYPINYIN:
        print(
            f"error: neither lexicon.bin ({args.lexicon_bin}) nor pypinyin is available",
            file=sys.stderr,
        )
        return 1

    lex = OracleLexicon(args.lexicon_bin)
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
