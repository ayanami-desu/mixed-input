"""Configurable Shuangpin (default: Xiaohe) encoder/decoder sharing config/shuangpin/*.json."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple


CJK_RUN_RE = re.compile(r"([\u4e00-\u9fff]+)")
_PYPINYIN_PHRASES_LOADED = False


DEFAULT_XIAOHE_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "shuangpin" / "xiaohe.json"
)


@dataclass(frozen=True)
class ShuangpinScheme:
    name: str
    display_name: str
    initials: Dict[str, str]
    finals: Dict[str, Tuple[str, ...]]
    zero_initials: Dict[str, str]
    valid_syllables: Set[str]
    code_to_syllable: Dict[str, str]
    syllable_to_code: Dict[str, str]

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_XIAOHE_PATH) -> "ShuangpinScheme":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        initials: Dict[str, str] = dict(raw["initials"])
        finals: Dict[str, Tuple[str, ...]] = {
            k: tuple(v) for k, v in raw["finals"].items()
        }
        zero_initials: Dict[str, str] = dict(raw["zero_initials"])
        valid_syllables: Set[str] = set(raw["valid_syllables"])

        code_to_syllable: Dict[str, str] = {}
        syllable_to_code: Dict[str, str] = {}

        # Zero-initial syllables
        for code, syl in zero_initials.items():
            if syl in valid_syllables:
                code_to_syllable[code] = syl
                syllable_to_code[syl] = code

        # Initial + final combinations
        for init_key, init_val in initials.items():
            for fin_key, fin_candidates in finals.items():
                code = init_key + fin_key
                if code in code_to_syllable:
                    continue
                for fin_val in fin_candidates:
                    candidate = init_val + fin_val
                    if candidate in valid_syllables:
                        code_to_syllable[code] = candidate
                        syllable_to_code.setdefault(candidate, code)
                        break

        return cls(
            name=raw["name"],
            display_name=raw["display_name"],
            initials=initials,
            finals=finals,
            zero_initials=zero_initials,
            valid_syllables=valid_syllables,
            code_to_syllable=code_to_syllable,
            syllable_to_code=syllable_to_code,
        )

    def decode_code(self, two_key_code: str) -> Optional[str]:
        """Convert a 2-key Shuangpin code (e.g. 'hr') to Full Pinyin ('huan')."""
        return self.code_to_syllable.get(two_key_code.lower())

    def encode_syllable(self, full_pinyin: str) -> Optional[str]:
        """Convert a Full Pinyin syllable (e.g. 'huan', 'lv', 'ang') to a 2-key code."""
        normalized = full_pinyin.lower().replace("ü", "v").replace("u:", "v")
        return self.syllable_to_code.get(normalized)

    def encode_syllables(self, syllables: Sequence[str]) -> Optional[str]:
        """Encode a sequence of Full Pinyin syllables into concatenated Shuangpin code."""
        out: List[str] = []
        for syl in syllables:
            code = self.encode_syllable(syl)
            if code is None:
                return None
            out.append(code)
        return "".join(out)

    def decode_full_stream(self, raw_code: str) -> Optional[List[str]]:
        """Decode an even-length pure Shuangpin string into Full Pinyin syllables."""
        s = raw_code.lower()
        if len(s) == 0 or len(s) % 2 != 0:
            return None
        syllables: List[str] = []
        for idx in range(0, len(s), 2):
            syl = self.decode_code(s[idx : idx + 2])
            if syl is None:
                return None
            syllables.append(syl)
        return syllables

    def possible_initial_prefix(self, single_key: str) -> Optional[str]:
        """Return Mandarin initial if a single trailing key can start a syllable."""
        k = single_key.lower()
        if k in self.initials:
            return self.initials[k]
        if k in {"a", "e", "o"}:
            return k
        return None


def load_xiaohe() -> ShuangpinScheme:
    return ShuangpinScheme.from_json(DEFAULT_XIAOHE_PATH)


def encode_annotated_segments(
    segments: Sequence[object],
    scheme: ShuangpinScheme,
    lowercase_english: bool = True,
) -> Optional[str]:
    """Encode mixed segments: (pinyin, hanzi) tuples and plain English strings."""
    pieces: List[str] = []
    for seg in segments:
        if isinstance(seg, tuple):
            pinyin, _hanzi = seg
            code = scheme.encode_syllable(pinyin)
            if code is None:
                return None
            pieces.append(code)
        elif isinstance(seg, str):
            token = seg.lower() if lowercase_english else seg
            pieces.append(token.replace(" ", ""))
        else:
            return None
    return "".join(pieces)


def encode_mixed_text(
    target_text: str,
    scheme: ShuangpinScheme,
    lowercase_english: bool = True,
) -> Optional[str]:
    """Convert raw mixed Chinese-English text into a Xiaohe Shuangpin stream using pypinyin."""
    global _PYPINYIN_PHRASES_LOADED
    try:
        from pypinyin import Style, lazy_pinyin, load_phrases_dict  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "pypinyin is required to encode plain text corpora. "
            "Install with: pip install pypinyin"
        ) from exc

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

    tokens = CJK_RUN_RE.split(target_text)
    raw_parts: List[str] = []
    for tok in tokens:
        if not tok:
            continue
        if CJK_RUN_RE.fullmatch(tok):
            syllables = lazy_pinyin(tok, style=Style.NORMAL, v_to_u=False)
            sp = scheme.encode_syllables(syllables)
            if sp is None:
                return None
            raw_parts.append(sp)
        else:
            cleaned = tok.strip()
            if not cleaned:
                continue
            ascii_piece = "".join(
                ch for ch in cleaned if ch.isascii() and (ch.isalnum() or ch in ".-_:")
            )
            if ascii_piece:
                raw_parts.append(ascii_piece.lower() if lowercase_english else ascii_piece)

    raw_code = "".join(raw_parts)
    return raw_code or None
