"""MXENLM01 binary format constants, hashing primitives, writer, reader, and verifier."""

from __future__ import annotations

import math
import os
import struct
from array import array
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Binary format constants & primitives (`MXENLM01`)
# ---------------------------------------------------------------------------

MAGIC = b"MXENLM01"
VERSION = 1
FLAGS = 0
HEADER_SIZE = 64
SLOT_SIZE = 12
Q8_SCALE = 256.0
MAX_LOAD_FACTOR = 0.65

MASK64 = 0xFFFFFFFFFFFFFFFF
FNV1A_OFFSET = 14695981039346656037
FNV1A_PRIME = 1099511628211

_HEADER_STRUCT = struct.Struct("<8sII6Q")
_SLOT_STRUCT = struct.Struct("<Qhh")

# Character symbol vocabulary: 1..26 = 'a'..'z', 27 = BOS, 28 = EOS
SYM_BOS = 27
SYM_EOS = 28
ALL_CHAR_SYMS: Tuple[int, ...] = tuple(range(1, 29))
PREDICTABLE_CHAR_SYMS: Tuple[int, ...] = tuple(range(1, 27)) + (SYM_EOS,)



def splitmix64(x: int) -> int:
    """64-bit SplitMix finalizer matching the Swift `MXENLM01` table probe."""
    z = (x + 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def fnv1a64(data: bytes) -> int:
    """64-bit FNV-1a hash over raw bytes."""
    h = FNV1A_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV1A_PRIME) & MASK64
    return h


def encode_q8(val: float) -> int:
    """Quantize a finite float into Q8 signed int16 (`val * 256.0`)."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite Q8 value: {val!r}")
    q = int(round(val * Q8_SCALE))
    if q < -32768:
        return -32768
    if q > 32767:
        return 32767
    return q


def decode_q8(q: int) -> float:
    """Dequantize a Q8 signed int16 back to float."""
    return float(q) / Q8_SCALE


def pack_char_ngram_key(syms: Sequence[int]) -> int:
    """Pack 1..5 character symbols (each in 1..28) into a non-zero uint64 key."""
    order = len(syms)
    if not (1 <= order <= 5):
        raise ValueError(f"Character n-gram order must be 1..5, got {order}")
    key = order
    shift = 4
    for s in syms:
        if not (1 <= s <= 28):
            raise ValueError(f"Character symbol out of range 1..28: {s}")
        key |= s << shift
        shift += 5
    return key


def unpack_char_ngram_key(key: int) -> Tuple[int, ...]:
    """Decode a packed character n-gram key back into its symbol tuple."""
    order = key & 0xF
    if not (1 <= order <= 5):
        raise ValueError(f"Invalid packed char n-gram order: {order}")
    syms = []
    shift = 4
    for _ in range(order):
        syms.append((key >> shift) & 0x1F)
        shift += 5
    return tuple(syms)


def _char_key_prefix(key: int) -> int:
    """Return packed key for `syms[:-1]` (requires order >= 2)."""
    order = key & 0xF
    prev_order = order - 1
    mask = ((1 << (5 * prev_order)) - 1) << 4
    return prev_order | (key & mask)


def _char_key_suffix(key: int) -> int:
    """Return packed key for `syms[1:]` (requires order >= 2)."""
    order = key & 0xF
    return (order - 1) | ((key >> 9) << 4)


def _char_key_first(key: int) -> int:
    """Return `syms[0]` from a packed character n-gram key."""
    return (key >> 4) & 0x1F


def _char_key_last(key: int) -> int:
    """Return `syms[-1]` from a packed character n-gram key."""
    order = key & 0xF
    return (key >> (4 + 5 * (order - 1))) & 0x1F


def pack_word_unigram_key(word: str) -> int:
    """Encode lowercase ASCII word unigram key (LSB = 1, guaranteed non-zero)."""
    raw = word.lower().encode("ascii")
    if not raw:
        raise ValueError("Word unigram cannot be empty")
    return fnv1a64(raw) | 1


def pack_word_bigram_key(w1: str, w2: str) -> int:
    """Encode lowercase ASCII word bigram `(w1, w2)` key (LSB = 0, guaranteed non-zero)."""
    b1 = w1.lower().encode("ascii")
    b2 = w2.lower().encode("ascii")
    if not b1 or not b2:
        raise ValueError("Word bigram components cannot be empty")
    h = fnv1a64(b1 + b"\t" + b2) & (~1 & MASK64)
    return h if h != 0 else 2


def choose_table_capacity(count: int, max_load_factor: float = MAX_LOAD_FACTOR) -> int:
    """Smallest power-of-2 capacity with `count / capacity <= max_load_factor` (0 if empty)."""
    if count < 0:
        raise ValueError(f"Negative entry count: {count}")
    if count == 0:
        return 0
    min_cap = max(2, math.ceil(count / max_load_factor))
    cap = 1 << (min_cap - 1).bit_length()
    while count / cap > max_load_factor:
        cap <<= 1
    return cap


def build_open_addressing_table(
    entries: Mapping[int, Tuple[float, float]],
    *,
    max_load_factor: float = MAX_LOAD_FACTOR,
) -> Tuple[bytes, int]:
    """Pack `{key: (val, bo)}` into a flat SplitMix64 open-addressing 12B-slot table."""
    count = len(entries)
    if count == 0:
        return b"", 0

    capacity = choose_table_capacity(count, max_load_factor=max_load_factor)
    mask = capacity - 1
    keys = array("Q", [0]) * capacity
    buf = bytearray(capacity * SLOT_SIZE)
    pack_into = _SLOT_STRUCT.pack_into
    mask64 = MASK64

    for key, (val, bo) in entries.items():
        if key == 0 or key < 0 or key > mask64:
            raise ValueError(f"Invalid uint64 open-addressing key: {key!r}")
        vq = encode_q8(val)
        bq = encode_q8(bo)

        z = (key + 0x9E3779B97F4A7C15) & mask64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        idx = ((z ^ (z >> 31)) & mask64) & mask

        while True:
            cur = keys[idx]
            if cur == 0:
                keys[idx] = key
                pack_into(buf, idx * SLOT_SIZE, key, vq, bq)
                break
            if cur == key:
                raise ValueError(f"Duplicate key in open-addressing table: {key:#x}")
            idx = (idx + 1) & mask

    return bytes(buf), capacity


def _pad8(buf: bytearray) -> None:
    rem = len(buf) & 7
    if rem:
        buf.extend(b"\x00" * (8 - rem))


def write_en_lm_bin(
    output_path: Path,
    en_char_table: Mapping[int, Tuple[float, float]],
    sp_char_table: Mapping[int, Tuple[float, float]],
    word_bigram_table: Mapping[int, Tuple[float, float]],
) -> Dict[str, Any]:
    """Atomically write an `MXENLM01` binary file containing all three LM tables."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    en_bytes, en_cap = build_open_addressing_table(en_char_table)
    sp_bytes, sp_cap = build_open_addressing_table(sp_char_table)
    wb_bytes, wb_cap = build_open_addressing_table(word_bigram_table)

    payload = bytearray()

    en_offset = HEADER_SIZE + len(payload)
    payload.extend(en_bytes)
    _pad8(payload)

    sp_offset = HEADER_SIZE + len(payload)
    payload.extend(sp_bytes)
    _pad8(payload)

    wb_offset = HEADER_SIZE + len(payload)
    payload.extend(wb_bytes)
    _pad8(payload)

    header = _HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        FLAGS,
        en_offset,
        en_cap,
        sp_offset,
        sp_cap,
        wb_offset,
        wb_cap,
    )
    assert len(header) == HEADER_SIZE

    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(header)
            fh.write(payload)
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    file_size = HEADER_SIZE + len(payload)
    return {
        "output_path": str(output_path),
        "file_size_bytes": file_size,
        "file_size_mb": round(file_size / (1024 * 1024), 3),
        "en_char_entries": len(en_char_table),
        "en_char_capacity": en_cap,
        "en_char_offset": en_offset,
        "en_char_load_factor": round(len(en_char_table) / en_cap, 4) if en_cap else 0.0,
        "sp_char_entries": len(sp_char_table),
        "sp_char_capacity": sp_cap,
        "sp_char_offset": sp_offset,
        "sp_char_load_factor": round(len(sp_char_table) / sp_cap, 4) if sp_cap else 0.0,
        "word_bigram_entries": len(word_bigram_table),
        "word_bigram_capacity": wb_cap,
        "word_bigram_offset": wb_offset,
        "word_bigram_load_factor": round(len(word_bigram_table) / wb_cap, 4) if wb_cap else 0.0,
    }


# ---------------------------------------------------------------------------
# Binary reader & verifier
# ---------------------------------------------------------------------------


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


class EnLMBinaryReader:
    """Pure-Python reader for `MXENLM01` (`en_lm.bin`) files."""

    def __init__(self, path: Path) -> None:
        data = path.read_bytes()
        if len(data) < HEADER_SIZE:
            raise ValueError(f"File too small for MXENLM01 header ({len(data)} bytes): {path}")

        (
            magic,
            version,
            flags,
            en_off,
            en_cap,
            sp_off,
            sp_cap,
            wb_off,
            wb_cap,
        ) = _HEADER_STRUCT.unpack_from(data, 0)

        if magic != MAGIC:
            raise ValueError(f"Invalid MXENLM01 magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"Unsupported MXENLM01 version: {version}")

        file_size = len(data)
        for name, off, cap in (
            ("enCharTable", en_off, en_cap),
            ("spCharTable", sp_off, sp_cap),
            ("wordBigramTable", wb_off, wb_cap),
        ):
            if off % 8 != 0 or off < HEADER_SIZE or off > file_size:
                raise ValueError(f"Invalid or unaligned {name} offset: {off}")
            if cap != 0 and not _is_power_of_two(cap):
                raise ValueError(f"{name} capacity must be 0 or power of 2, got {cap}")
            if off + cap * SLOT_SIZE > file_size:
                raise ValueError(
                    f"{name} exceeds file bounds: offset={off}, cap={cap}, file_size={file_size}"
                )

        self.path = path
        self._data = data
        self.version = version
        self.flags = flags
        self.file_size = file_size
        self.en_char_offset = en_off
        self.en_char_capacity = en_cap
        self.sp_char_offset = sp_off
        self.sp_char_capacity = sp_cap
        self.word_bigram_offset = wb_off
        self.word_bigram_capacity = wb_cap

    def _lookup_table(self, offset: int, capacity: int, key: int) -> Optional[Tuple[float, float]]:
        if capacity == 0 or key == 0:
            return None
        mask = capacity - 1
        idx = splitmix64(key) & mask
        data = self._data
        unpack_from = _SLOT_STRUCT.unpack_from
        for _ in range(capacity):
            slot_key, val_q, bo_q = unpack_from(data, offset + idx * SLOT_SIZE)
            if slot_key == 0:
                return None
            if slot_key == key:
                return (val_q / Q8_SCALE, bo_q / Q8_SCALE)
            idx = (idx + 1) & mask
        return None

    def lookup_en_char_key(self, key: int) -> Optional[Tuple[float, float]]:
        return self._lookup_table(self.en_char_offset, self.en_char_capacity, key)

    def lookup_sp_char_key(self, key: int) -> Optional[Tuple[float, float]]:
        return self._lookup_table(self.sp_char_offset, self.sp_char_capacity, key)

    def lookup_en_char(self, syms: Sequence[int]) -> Optional[Tuple[float, float]]:
        return self.lookup_en_char_key(pack_char_ngram_key(syms))

    def lookup_sp_char(self, syms: Sequence[int]) -> Optional[Tuple[float, float]]:
        return self.lookup_sp_char_key(pack_char_ngram_key(syms))

    def lookup_word_unigram(self, word: str) -> Optional[Tuple[float, float]]:
        if not word or not word.isascii():
            return None
        return self._lookup_table(
            self.word_bigram_offset,
            self.word_bigram_capacity,
            pack_word_unigram_key(word),
        )

    def lookup_word_bigram(self, w1: str, w2: str) -> Optional[float]:
        if not w1 or not w2 or not w1.isascii() or not w2.isascii():
            return None
        res = self._lookup_table(
            self.word_bigram_offset,
            self.word_bigram_capacity,
            pack_word_bigram_key(w1, w2),
        )
        return None if res is None else res[0]

    def _score_char_ngram_recursive(
        self,
        lookup_fn: Callable[[int], Optional[Tuple[float, float]]],
        syms: Sequence[int],
    ) -> float:
        key = pack_char_ngram_key(syms)
        hit = lookup_fn(key)
        if hit is not None:
            return hit[0]
        if len(syms) == 1:
            return -math.log(len(PREDICTABLE_CHAR_SYMS))
        ctx_hit = lookup_fn(pack_char_ngram_key(syms[:-1]))
        bo = ctx_hit[1] if ctx_hit is not None else 0.0
        return bo + self._score_char_ngram_recursive(lookup_fn, syms[1:])

    def score_char_word(self, word: str, *, table: str = "en") -> float:
        """Compute total natural-log probability of `[BOS] + word + [EOS]` under `en` or `sp` table."""
        lower = word.lower()
        if not lower or not lower.isascii() or not lower.isalpha():
            raise ValueError(f"Expected non-empty ASCII alphabetic word, got {word!r}")
        if table == "en":
            lookup_fn = self.lookup_en_char_key
        elif table == "sp":
            lookup_fn = self.lookup_sp_char_key
        else:
            raise ValueError(f"Unknown char table {table!r}; expected 'en' or 'sp'")

        seq = [SYM_BOS] + [ord(ch) - 96 for ch in lower] + [SYM_EOS]
        total = 0.0
        for i in range(1, len(seq)):
            start = max(0, i - 4)
            total += self._score_char_ngram_recursive(lookup_fn, seq[start : i + 1])
        return total

    def score_char_llr(self, word: str, *, per_symbol: bool = False) -> float:
        """Compute `log P_en(word) - log P_sp(word)` (optionally normalized per symbol)."""
        ll_en = self.score_char_word(word, table="en")
        ll_sp = self.score_char_word(word, table="sp")
        diff = ll_en - ll_sp
        if per_symbol:
            return diff / float(len(word) + 1)
        return diff


def _as_reader(bin_or_reader: Union[Path, str, EnLMBinaryReader]) -> EnLMBinaryReader:
    if isinstance(bin_or_reader, EnLMBinaryReader):
        return bin_or_reader
    return EnLMBinaryReader(Path(bin_or_reader))


def score_char_word_from_bin(
    bin_or_reader: Union[Path, str, EnLMBinaryReader],
    word: str,
    *,
    table: str = "en",
) -> float:
    """Score a lowercase ASCII word under `en` or `sp` 5-gram char LM in `en_lm.bin`."""
    return _as_reader(bin_or_reader).score_char_word(word, table=table)


def lookup_word_bigram_from_bin(
    bin_or_reader: Union[Path, str, EnLMBinaryReader],
    w1: str,
    w2: str,
) -> Optional[float]:
    """Lookup relative bigram delta `logP(w2|w1) - logP(w2)` in `en_lm.bin`."""
    return _as_reader(bin_or_reader).lookup_word_bigram(w1, w2)


def lookup_word_unigram_from_bin(
    bin_or_reader: Union[Path, str, EnLMBinaryReader],
    word: str,
) -> Optional[Tuple[float, float]]:
    """Lookup word unigram `(logP(w), backoff(w))` in `en_lm.bin`."""
    return _as_reader(bin_or_reader).lookup_word_unigram(word)


def verify_en_lm_bin(path: Path) -> Dict[str, Any]:
    """Comprehensively verify an `MXENLM01` binary file and return diagnostics."""
    reader = EnLMBinaryReader(path)
    data = reader._data
    unpack_from = _SLOT_STRUCT.unpack_from

    def inspect_table(
        name: str,
        offset: int,
        capacity: int,
        *,
        check_char_unigrams: bool = False,
    ) -> Dict[str, Any]:
        if capacity == 0:
            return {
                "capacity": 0,
                "occupied": 0,
                "load_factor": 0.0,
                "unigram_prob_sum": None,
            }
        occupied = 0
        sample_keys: List[Tuple[int, int, int]] = []
        sample_stride = max(1, capacity // 256)
        for idx in range(capacity):
            slot_key, val_q, bo_q = unpack_from(data, offset + idx * SLOT_SIZE)
            if slot_key != 0:
                occupied += 1
                if len(sample_keys) < 256 and (idx % sample_stride == 0):
                    sample_keys.append((slot_key, val_q, bo_q))

        load_factor = occupied / capacity
        if load_factor > MAX_LOAD_FACTOR + 1e-6:
            raise ValueError(
                f"{name} load factor {load_factor:.4f} exceeds {MAX_LOAD_FACTOR}"
            )
        if occupied == capacity:
            raise ValueError(f"{name} has zero empty slots (infinite probe risk)")

        for sk, vq, bq in sample_keys:
            got = reader._lookup_table(offset, capacity, sk)
            if got is None or got != (vq / Q8_SCALE, bq / Q8_SCALE):
                raise ValueError(f"{name} probe mismatch for key {sk:#x}")

        unigram_sum: Optional[float] = None
        if check_char_unigrams:
            prob_sum = 0.0
            for sym in ALL_CHAR_SYMS:
                k1 = pack_char_ngram_key((sym,))
                res = reader._lookup_table(offset, capacity, k1)
                if res is None:
                    raise ValueError(f"{name} missing mandatory 1-gram symbol {sym}")
                if not (math.isfinite(res[0]) and math.isfinite(res[1])):
                    raise ValueError(f"{name} non-finite 1-gram entry for symbol {sym}")
                if sym in PREDICTABLE_CHAR_SYMS:
                    prob_sum += math.exp(res[0])
            if not (0.90 <= prob_sum <= 1.10):
                raise ValueError(
                    f"{name} 1-gram probability sum out of bounds: {prob_sum:.6f}"
                )
            unigram_sum = round(prob_sum, 6)

        return {
            "capacity": capacity,
            "occupied": occupied,
            "load_factor": round(load_factor, 4),
            "unigram_prob_sum": unigram_sum,
        }

    en_info = inspect_table(
        "enCharTable",
        reader.en_char_offset,
        reader.en_char_capacity,
        check_char_unigrams=True,
    )
    sp_info = inspect_table(
        "spCharTable",
        reader.sp_char_offset,
        reader.sp_char_capacity,
        check_char_unigrams=True,
    )
    wb_info = inspect_table(
        "wordBigramTable",
        reader.word_bigram_offset,
        reader.word_bigram_capacity,
        check_char_unigrams=False,
    )

    return {
        "path": str(path),
        "version": reader.version,
        "flags": reader.flags,
        "file_size_bytes": reader.file_size,
        "file_size_mb": round(reader.file_size / (1024 * 1024), 3),
        "en_char_table": en_info,
        "sp_char_table": sp_info,
        "word_bigram_table": wb_info,
    }
