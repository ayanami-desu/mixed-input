"""Zero-dependency Python reader for Rime Octagram `.gram` Double-Array Trie models.

Matches the binary layout and compact Unicode encoding of `RimeGramLM.swift` (`Rime::Grammar/1.0`)
so `lexicon_compiler.py` can calibrate flat-weight (`weight=100`) dictionary entries in
`ext.dict.yaml` and `tencent.dict.yaml` onto the empirical `base.dict.yaml` frequency scale.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Optional


def rime_encode(text: str) -> bytes:
    """Encode a Unicode string using Rime Octagram's compact encoding (`gram_encoding.cc`)."""
    out = bytearray()
    for ch in text:
        u = ord(ch)
        if u < 0x80:
            out.append(0xE0 if u == 0 else u)
        elif 0x4000 <= u < 0xA000:
            if (u & 0xFF) == 0:
                out.append(0xE1)
                out.append((u >> 8) + 0x40)
            else:
                out.append((u >> 8) + 0x40)
                out.append(u & 0xFF)
        else:
            bits = 32
            while bits > 0 and (u & 0xFE000000) == 0:
                bits -= 7
                u = (u << 7) & 0xFFFFFFFF
            nbytes = (bits + 6) // 7
            out.append(0xE0 | nbytes)
            while nbytes > 0:
                nbytes -= 1
                out.append(((u >> 25) & 0x7F) | 0x80)
                u = (u << 7) & 0xFFFFFFFF
    return bytes(out)


class RimeGramReader:
    """Read-only Darts-clone Double-Array Trie lookup over a Rime `.gram` binary model."""

    _VALUE_SCALE = 10_000.0

    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        if len(data) < 44 or data[:14] != b"Rime::Grammar/":
            raise ValueError(f"Unsupported or corrupt Rime .gram header: {path}")
        da_size = struct.unpack_from("<I", data, 36)[0]
        rel_off = struct.unpack_from("<i", data, 40)[0]
        arr_off = 40 + rel_off
        if da_size <= 0 or arr_off < 44 or arr_off + da_size * 4 > len(data):
            raise ValueError(f"Invalid Rime .gram Double-Array bounds: {path}")
        self._data = data
        self._da_size = da_size
        self._units = memoryview(data)[arr_off : arr_off + da_size * 4].cast("I")

    def exact_bytes(self, key_bytes: bytes) -> Optional[float]:
        """Exact key lookup returning scaled log-score, or `None` if absent."""
        units = self._units
        da_size = self._da_size
        pos = 0
        unit = units[0]
        for b in key_bytes:
            next_pos = pos ^ ((unit >> 10) << ((unit & (1 << 9)) >> 6)) ^ b
            if next_pos >= da_size:
                return None
            unit = units[next_pos]
            if (unit & 0x800000FF) != b:
                return None
            pos = next_pos
        if ((unit >> 8) & 1) == 0:
            return None
        leaf_pos = pos ^ ((unit >> 10) << ((unit & (1 << 9)) >> 6))
        if leaf_pos >= da_size:
            return None
        return (units[leaf_pos] & 0x7FFFFFFF) / self._VALUE_SCALE

    def exact_score(self, text: str) -> Optional[float]:
        """Return Octagram score for `text` (exact match in `.gram`), or `None`."""
        if not text:
            return None
        return self.exact_bytes(rime_encode(text))

    def rear_score(self, text: str) -> Optional[float]:
        """Return Octagram end-of-sentence score for `text + "$" `, or `None`."""
        if not text:
            return None
        return self.exact_bytes(rime_encode(text) + b"$")

    def calibrate_flat_weight(self, text: str, *, is_unannotated: bool) -> int:
        """Map a flat-weight (`100`) entry onto the empirical `base.dict.yaml` weight scale.

        Empirical fit over 40,000 3–5 char `base.dict.yaml` entries against
        `zh-hans-t-essay-bgw-compact.gram`:
            median_weight(g) ≈ exp(0.86 * g - 0.25)

        - Curated extension dicts (`ext.dict.yaml`, `is_unannotated=False`):
          preserve curated entities at 60 when absent from `.gram`, and scale `.gram` hits
          conservatively (`0.75x`, capped at 120,000) so `base.dict.yaml` stays primary.
        - Noisy unannotated web dicts (`tencent.dict.yaml`, `is_unannotated=True`):
          demote zero-evidence entries (e.g. web crawl junk) to `10` so they stay reachable
          when typed directly without hijacking natural splits (`索引+要`, `没+释放`), while
          verified `.gram` rear/exact hits receive bounded calibrated weights.
        """
        enc = rime_encode(text)
        exact = self.exact_bytes(enc)
        rear = self.exact_bytes(enc + b"$")

        if is_unannotated:
            # 4+ char multi-word compounds (e.g. `安装依赖`, `表结构变更`) almost never collide
            # accidentally with unrelated splits, whereas 3-char web-crawl noise (`缩阴药`, `美食坊`)
            # frequently hijacks 2+1 / 1+2 splits (`索引+要`, `没+释放`).
            if len(text) >= 4:
                best_u = max(
                    (x for x in (exact, rear) if x is not None),
                    default=None,
                )
                if best_u is not None:
                    raw = math.exp(0.86 * best_u - 0.25) * 0.50
                    return max(80, min(30_000, int(round(raw))))
                return 80
            if rear is not None:
                raw = math.exp(0.86 * rear - 0.25) * 0.45
                return max(30, min(20_000, int(round(raw))))
            if exact is not None:
                raw = math.exp(0.86 * exact - 0.25) * 0.08
                return max(20, min(1_500, int(round(raw))))
            return 10

        best: Optional[float] = None
        if exact is not None and rear is not None:
            best = max(exact, rear)
        elif exact is not None:
            best = exact
        elif rear is not None:
            best = rear

        if best is not None:
            raw = math.exp(0.86 * best - 0.25) * 0.75
            return max(80, min(120_000, int(round(raw))))
        return 60
