#!/usr/bin/env python3
"""Zero-dependency CLI to record daily typing pain cases into benchmark_real_pain.jsonl.

Automatically verifies Xiaohe Shuangpin codes against config/shuangpin/xiaohe.json
and lexicon.bin, checks for duplicates, and assigns the next `pain_NNN` id.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))
from mixed_ml.lexicon_binary import LexiconBinaryReader

DEFAULT_DATASET = REPO_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl"
DEFAULT_SCHEME = REPO_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_LEXICON_BIN = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.bin"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PAIN_ID_RE = re.compile(r"^pain_(\d+)$")


class XiaoheVerifier:
    """Minimal stdlib-only Xiaohe Shuangpin + lexicon.bin verifier."""

    def __init__(self, scheme_path: Path, lexicon_bin_path: Path) -> None:
        raw = json.loads(scheme_path.read_text(encoding="utf-8"))
        self.initials: Dict[str, str] = dict(raw["initials"])
        self.zero_initials: Dict[str, str] = dict(raw["zero_initials"])
        self.valid_syllables = set(raw["valid_syllables"])

        self.code_to_syllable: Dict[str, str] = {}
        for code, syl in self.zero_initials.items():
            if syl in self.valid_syllables:
                self.code_to_syllable[code] = syl
        for ik, iv in self.initials.items():
            for fk, fcands in raw["finals"].items():
                code = ik + fk
                if code in self.code_to_syllable:
                    continue
                for fv in fcands:
                    cand = iv + fv
                    if cand in self.valid_syllables:
                        self.code_to_syllable[code] = cand
                        break

        if not lexicon_bin_path.exists():
            raise FileNotFoundError(f"Lexicon binary not found: {lexicon_bin_path}")
        self.reader = LexiconBinaryReader(lexicon_bin_path, verify_crc=False)

    def close(self) -> None:
        return None

    def is_valid_initial(self, ch: str) -> bool:
        k = ch.lower()
        return k in self.initials or k in {"a", "e", "o"}

    def has_cn_exact(self, sp_code: str, text: str) -> bool:
        code = sp_code.lower()
        if any(r.text == text for r in self.reader.lookup_chinese(code, limit=512)):
            return True
        return any(r.text == text for r in self.reader.lookup_mixed_cn_en(code, limit=32))

    def has_cn_prefix_char(self, initial: str, ch: str) -> bool:
        init = initial.lower()
        for fk in "abcdefghijklmnopqrstuvwxyz":
            pair = init + fk
            if self.reader.is_valid_pair(pair) and any(
                r.text == ch for r in self.reader.lookup_chinese(pair, limit=512)
            ):
                return True
        return False

    def verify(
        self,
        raw_code: str,
        expected: str,
        allow_incomplete: bool = False,
        allow_fuzzy: bool = False,
    ) -> Tuple[bool, str]:
        """Verify that `raw_code` encodes `expected` in Xiaohe + mixed English."""
        code = raw_code.strip().lower()
        target = expected.strip()
        if not code or not target:
            return False, "raw_code and expected must be non-empty"

        # Fast-path for built-in entries (including single-letter compounds like `upj -> U盘`).
        if self.has_cn_exact(code, target):
            return True, "exact cn_entries match"

        tokens = self._tokenize_expected(target)
        ok, pos, detail = self._match_tokens(code, 0, tokens, 0, allow_incomplete)
        if ok and pos == len(code):
            return True, detail
        if allow_fuzzy:
            return True, f"accepted with --allow-fuzzy ({detail})"
        return False, detail

    @staticmethod
    def _tokenize_expected(text: str) -> List[Tuple[str, str]]:
        tokens: List[Tuple[str, str]] = []
        i = 0
        while i < len(text):
            ch = text[i]
            if CJK_RE.match(ch):
                tokens.append(("cjk", ch))
                i += 1
            elif ch.isascii() and ch.isalnum():
                j = i
                while j < len(text) and text[j].isascii() and (text[j].isalnum() or text[j] in "._-"):
                    j += 1
                # Strip trailing punctuation characters like '.' that aren't part of token unless internal
                tok = text[i:j].rstrip("._-")
                if tok:
                    tokens.append(("en", tok.lower()))
                    i += len(tok)
                else:
                    i += 1
            else:
                i += 1
        return tokens

    def _match_tokens(
        self,
        code: str,
        pos: int,
        tokens: Sequence[Tuple[str, str]],
        idx: int,
        allow_incomplete: bool,
    ) -> Tuple[bool, int, str]:
        if idx == len(tokens):
            if pos == len(code):
                return True, pos, "verified segment alignment"
            return False, pos, f"trailing unconsumed raw_code {code[pos:]!r}"

        kind, val = tokens[idx]
        if kind == "en":
            # Support single-letter CN-EN compounds like U盘/B站/T恤/C盘 inside sentences.
            if (
                len(val) == 1
                and idx + 1 < len(tokens)
                and tokens[idx + 1][0] == "cjk"
                and pos + 3 <= len(code)
                and code[pos] == val
            ):
                compound_code = code[pos : pos + 3]
                compound_text = val.upper() + tokens[idx + 1][1]
                if self.has_cn_exact(compound_code, compound_text):
                    ok, end_pos, msg = self._match_tokens(
                        code, pos + 3, tokens, idx + 2, allow_incomplete
                    )
                    if ok:
                        return True, end_pos, msg

            stripped = "".join(c for c in val if c.isalnum() or c in "._-")
            if code.startswith(stripped, pos):
                return self._match_tokens(code, pos + len(stripped), tokens, idx + 1, allow_incomplete)
            # Also handle stripped punctuation inside English tokens (e.g. Node.js -> nodejs)
            alnum_only = "".join(c for c in val if c.isalnum())
            if alnum_only and code.startswith(alnum_only, pos):
                return self._match_tokens(code, pos + len(alnum_only), tokens, idx + 1, allow_incomplete)
            return False, pos, f"English token {val!r} mismatch at offset {pos} ({code[pos:pos+12]!r})"

        # CJK character
        remaining = len(code) - pos
        is_last = idx == len(tokens) - 1
        if remaining >= 2:
            pair = code[pos : pos + 2]
            if pair in self.code_to_syllable and self.has_cn_exact(pair, val):
                ok, end_pos, msg = self._match_tokens(
                    code, pos + 2, tokens, idx + 1, allow_incomplete
                )
                if ok:
                    return True, end_pos, msg
            if allow_incomplete and is_last and remaining == 1 and self.is_valid_initial(code[pos]):
                if self.has_cn_prefix_char(code[pos], val):
                    return True, pos + 1, "verified trailing initial prefix"
            return (
                False,
                pos,
                f"CJK {val!r} does not match Xiaohe pair {pair!r} (decoded={self.code_to_syllable.get(pair)})",
            )

        if remaining == 1 and is_last and (allow_incomplete or len(tokens) == 1 or len(code) % 2 == 1):
            ch_init = code[pos]
            if self.is_valid_initial(ch_init) and self.has_cn_prefix_char(ch_init, val):
                return True, pos + 1, "verified trailing incomplete initial"

        return False, pos, f"insufficient raw_code at offset {pos} for CJK {val!r}"


def load_existing_rows(dataset_path: Path) -> List[Dict[str, object]]:
    if not dataset_path.exists():
        return []
    rows: List[Dict[str, object]] = []
    for line_no, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {dataset_path}:{line_no}: {exc}") from exc
    return rows


def next_pain_id(rows: Sequence[Dict[str, object]]) -> str:
    max_num = 0
    for row in rows:
        cid = str(row.get("id", ""))
        m = PAIN_ID_RE.match(cid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"pain_{max_num + 1:03d}"


def find_duplicate(
    rows: Sequence[Dict[str, object]],
    raw_code: str,
    expected: str,
    context: str,
    app_prior: Optional[str],
) -> Optional[str]:
    norm_code = raw_code.strip().lower()
    norm_exp = expected.strip()
    norm_ctx = context.strip()
    for row in rows:
        if (
            str(row.get("raw_code", "")).strip().lower() == norm_code
            and str(row.get("expected", "")).strip() == norm_exp
            and str(row.get("context", "")).strip() == norm_ctx
            and row.get("app_prior") == app_prior
        ):
            return str(row.get("id", "<unknown>"))
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and append a real daily typing pain case to benchmark_real_pain.jsonl."
    )
    parser.add_argument("--raw-code", "--code", required=True, help="Raw Xiaohe/mixed keystroke string")
    parser.add_argument("--expected", required=True, help="Desired output text")
    parser.add_argument("--category", default="real_pain", help="Case category (default: real_pain)")
    parser.add_argument("--context", default="", help="Preceding text before cursor")
    parser.add_argument(
        "--hotwords",
        default="",
        help="Comma-separated hotwords (e.g. 'Claude,AI')",
    )
    parser.add_argument(
        "--app-prior",
        choices=["balanced", "englishHeavy", "chineseHeavy"],
        default=None,
        help="Optional app language prior",
    )
    parser.add_argument(
        "--topic-history",
        default="",
        help="Comma-separated recent topic tokens",
    )
    parser.add_argument("--notes", default="", help="Optional description of the failure/friction")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Target JSONL path")
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN, help="Path to lexicon.bin")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME, help="Path to xiaohe.json")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow trailing incomplete Xiaohe initial (auto-enabled for 1-char/odd tail)",
    )
    parser.add_argument(
        "--allow-fuzzy",
        action="store_true",
        help="Allow fuzzy/typo raw_code that does not strictly match Xiaohe",
    )
    parser.add_argument(
        "--allow-duplicate",
        action="store_true",
        help="Append even if an identical (raw_code, expected, context, app_prior) case exists",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print entry without writing")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    rows = load_existing_rows(args.dataset)

    if not args.allow_duplicate:
        dup_id = find_duplicate(rows, args.raw_code, args.expected, args.context, args.app_prior)
        if dup_id is not None:
            print(
                f"Duplicate case already exists as {dup_id!r} (pass --allow-duplicate to override).",
                file=sys.stderr,
            )
            return 1

    verifier = XiaoheVerifier(args.scheme, args.lexicon_bin)
    try:
        ok, detail = verifier.verify(
            args.raw_code,
            args.expected,
            allow_incomplete=args.allow_incomplete,
            allow_fuzzy=args.allow_fuzzy,
        )
    finally:
        verifier.close()

    if not ok:
        print(f"Xiaohe verification failed: {detail}", file=sys.stderr)
        return 2

    new_id = next_pain_id(rows)
    hotwords = [h.strip() for h in args.hotwords.split(",") if h.strip()]
    topic_history = [t.strip() for t in args.topic_history.split(",") if t.strip()]

    entry: Dict[str, object] = {
        "id": new_id,
        "category": args.category,
        "context": args.context,
        "hotwords": hotwords,
        "raw_code": args.raw_code.strip().lower(),
        "expected": args.expected.strip(),
    }
    if args.app_prior is not None:
        entry["app_prior"] = args.app_prior
    if topic_history:
        entry["topic_history"] = topic_history
    if args.notes.strip():
        entry["notes"] = args.notes.strip()

    line = json.dumps(entry, ensure_ascii=False)
    if args.dry_run:
        print(f"[dry-run] Validated ({detail}):")
        print(line)
        return 0

    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = args.dataset.exists() and args.dataset.stat().st_size > 0 and not args.dataset.read_text(encoding="utf-8").endswith("\n")
    with args.dataset.open("a", encoding="utf-8") as fh:
        if needs_newline:
            fh.write("\n")
        fh.write(line + "\n")

    print(f"Added {new_id} to {args.dataset} ({detail}): {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
