"""Compact zero-copy binary lexicon compiler (`lexicon.bin` / Spec A) and verifier.

Binary layout (Little-Endian, all sections 8-byte aligned):
  Header (64B)
  ShuangpinBitmap (88B: 11 x UInt64 = 676 pair bits + 26 initial bits)
  CnDAT (8B sub-header + Darts-clone UInt32 array)
  CnEntryPool (cnEntryCount x 12B PackedEntry, sorted scoreQ DESC per sp_code)
  CnInitialTopTable (26 x (8B sub-header + 20 x 12B PackedEntry))
  CnOddPrefixTopTable (8B sub-header + sorted UInt64 keys + count x 3 x UInt32 CnEntryPool indices)
  EnDAT (8B sub-header + Darts-clone UInt32 array)
  EnEntryPool (enEntryCount x 12B PackedEntry, sorted scoreQ DESC per lower_key)
  SymSpellDelete1Table (8B sub-header + SymSpellDAT + bucketPool [UInt32])
  Utf8StringBlob (deduplicated UTF-8 byte slab)
"""

from __future__ import annotations

import json
import math
import os
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from mixed_ml.shuangpin import ShuangpinScheme

MAGIC = b"MXLEX01\x00"
VERSION = 1
HEADER_SIZE = 64
ENTRY_SIZE = 12

LOG_NORM = math.log(1_000_000_000.0)
SCORE_Q_SCALE = 1024.0
EMPTY_INDEX = 0xFFFF_FFFF

# EntryFlags (UInt16)
FLAG_IS_PROPER = 1 << 0
FLAG_IS_TECH = 1 << 1
FLAG_IS_HIGH_CONFLICT_2 = 1 << 2
FLAG_IS_AMBIGUOUS_TECH_3 = 1 << 3
FLAG_IS_PARTICLE = 1 << 4
FLAG_IS_MIXED_CN_EN = 1 << 5
FLAG_IS_LOW_FREQ_TITLE_CASE_4 = 1 << 6
FLAG_IS_KNOWN_TECH_3 = 1 << 7
FLAG_IS_FUZZY_ELIGIBLE = 1 << 8
FLAG_IS_ENGLISH = 1 << 9
CLASS_ID_SHIFT = 12
CLASS_ID_MASK = 0xF << CLASS_ID_SHIFT

# Mirrors CrossLingualClass in macos/Sources/MixedCore/Lexicon/CrossLingualClassLM.swift
CLASS_NAME_TO_ID: Dict[str, int] = {
    "none": 0,
    "llm": 1,
    "aiConcept": 2,
    "programmingLang": 3,
    "frameworkUI": 4,
    "devOpsInfra": 5,
    "databaseStorage": 6,
    "genericTechEn": 7,
    "genericProseEn": 8,
}

# Pre-encoded decoder symptom-patch sets (migrated from MixedLatticeDecoder.swift)
HIGH_CONFLICT_SHORT_TOKENS = frozenset(
    {
        "ui", "ts", "go", "ai", "js", "os", "pr",
        "db", "ml", "pm", "ux", "ci", "cd", "qa",
        "kv", "vm", "io", "ip", "id",
    }
)

HIGH_FREQ_TECH_THREE_LETTER_TOKENS = frozenset(
    {
        "bug", "api", "git", "log", "tcp", "dns", "sql", "llm", "gpu", "cpu", "ssh",
        "key", "get", "set", "dev", "run", "map", "fix", "max", "min", "pip", "npm",
        "hot", "wrk", "mlx", "ios", "ram", "rom", "ssd", "hdd", "css", "dom",
        "cli", "cmd", "esc", "sdk", "ide", "url", "uri", "app", "env", "var", "err",
        "req", "res", "ctx", "cfg", "arg", "int", "str", "obj", "val", "ptr", "ref",
        "len", "idx", "sum", "avg", "add", "del", "put", "pop", "new", "old", "out",
        "top", "end", "tab", "tag", "nav", "btn", "img", "txt", "msg", "src", "bin",
        "lib", "tmp", "doc", "pkg", "usr", "foo", "bar", "baz", "tls", "ssl", "cdn",
        "vpn", "nat", "ack", "syn", "fin", "rpc", "ipc", "jwt", "dto", "pid", "uid",
        "tid", "tty", "pty", "eof", "nan", "inf", "ops", "sre", "rag", "ocr", "nlp",
        "vlm", "moe", "npu", "tts", "asr", "ssr", "csr", "pwa", "koa", "zed", "sku",
        "kyc", "amd", "arm", "x86", "mac", "vim", "zsh", "awk", "sed", "lua", "php",
        "gcc", "gdb", "asm", "elf", "pdf", "csv", "xml", "svg", "png", "jpg", "gif",
        "zip", "tar", "iso", "md5", "sha", "utf", "rfc", "gui", "usb", "nfc", "gps",
        "led", "lcd", "fps", "hdr", "rgb", "hex", "gpt", "bot", "aws", "gcp", "waf",
        "slb", "qps", "tps", "sla", "slo", "mvc", "orm", "svn", "pod", "jar", "war",
        "apk", "dmg", "exe", "bat", "yml", "jsx", "tsx", "vue", "mcp", "tun", "sso",
        "rss", "aur", "gpg", "wal", "oom", "udp", "lru", "pro", "web", "gib", "kib",
        "mib", "nas", "gpl", "mit", "zig", "nio", "pin", "row", "for", "cut", "dna",
        "rna", "com", "org", "net",
    }
)

AMBIGUOUS_TECH_THREE_LETTER_TOKENS = frozenset(
    {
        "key", "run", "map", "get", "set", "hot", "max", "min",
        "add", "put", "pop", "new", "old", "out", "top", "end",
        "cut", "pin", "row", "for",
    }
)

CN_PARTICLE_CHARS = frozenset("了的吧吗啊呢里上中和把着过地得嘛么")

DEFAULT_CLASS_LM_PATH = Path(__file__).resolve().parents[3] / "config" / "class_lm.json"


def score_to_score_q(weight: float, score_offset: float = 0.0) -> int:
    """Convert raw weight into fixed-point Q10 log-probability `Int16`."""
    raw = math.log(max(float(weight), 1.0) + 1.0) - LOG_NORM + score_offset
    q = int(round(raw * SCORE_Q_SCALE))
    if q < -32768:
        return -32768
    if q > 32767:
        return 32767
    return q


def score_q_to_score(score_q: int) -> float:
    return float(score_q) / SCORE_Q_SCALE


def score_q_to_weight(score_q: int) -> float:
    return max(1.0, math.exp(score_q_to_score(score_q) + LOG_NORM) - 1.0)


def load_class_token_map(class_lm_path: Optional[Path] = DEFAULT_CLASS_LM_PATH) -> Dict[str, int]:
    """Load lowercase English token -> 4-bit classID mapping from `config/class_lm.json`."""
    mapping: Dict[str, int] = {}
    if class_lm_path is None or not class_lm_path.exists():
        return mapping
    data = json.loads(class_lm_path.read_text(encoding="utf-8"))
    for cls_name, tokens in data.get("tokens", {}).items():
        cid = CLASS_NAME_TO_ID.get(cls_name, 0)
        if cid == 0:
            continue
        for tok in tokens:
            mapping[tok.lower()] = cid
    generic_cid = CLASS_NAME_TO_ID["genericTechEn"]
    for tok in data.get("genericTechTokens", []):
        mapping.setdefault(tok.lower(), generic_cid)
    return mapping


def compute_cn_flags(
    text: str,
    *,
    is_tech: bool = False,
    is_mixed: bool = False,
) -> int:
    """Compute compile-time `EntryFlags: UInt16` for a Chinese or mixed CN-EN entry."""
    flags = 0
    if is_tech:
        flags |= FLAG_IS_TECH
    if is_mixed:
        flags |= FLAG_IS_MIXED_CN_EN
        if any(c.isascii() and (c.isupper() or c.isdigit() or c in "-.") for c in text):
            flags |= FLAG_IS_PROPER
    if len(text) == 1 and text in CN_PARTICLE_CHARS:
        flags |= FLAG_IS_PARTICLE
    return flags


def is_ascii_fuzzy_token(text: str) -> bool:
    if len(text) < 4:
        return False
    for c in text:
        o = ord(c)
        if not ((65 <= o <= 90) or (97 <= o <= 122) or (48 <= o <= 57) or o in (45, 95, 46)):
            return False
    return True


def compute_en_flags(
    lower_key: str,
    canonical: str,
    weight: int,
    is_proper: int,
    *,
    is_tech: bool = False,
    class_map: Optional[Dict[str, int]] = None,
) -> int:
    """Compute compile-time `EntryFlags: UInt16` for an English entry."""
    flags = FLAG_IS_ENGLISH
    if is_proper or any(c.isupper() or c.isdigit() or c in "-." for c in canonical):
        flags |= FLAG_IS_PROPER
    if is_tech:
        flags |= FLAG_IS_TECH
    if len(lower_key) == 2 and lower_key in HIGH_CONFLICT_SHORT_TOKENS:
        flags |= FLAG_IS_HIGH_CONFLICT_2
    if len(lower_key) == 3:
        if lower_key in HIGH_FREQ_TECH_THREE_LETTER_TOKENS or weight >= 30_000:
            flags |= FLAG_IS_KNOWN_TECH_3
        if lower_key in AMBIGUOUS_TECH_THREE_LETTER_TOKENS:
            flags |= FLAG_IS_AMBIGUOUS_TECH_3
    if (
        len(lower_key) == 4
        and (flags & FLAG_IS_PROPER) != 0
        and weight <= 5000
        and len(canonical) == 4
        and canonical[0].isupper()
        and sum(1 for c in canonical if c.isupper()) == 1
    ):
        flags |= FLAG_IS_LOW_FREQ_TITLE_CASE_4
    if is_ascii_fuzzy_token(canonical):
        flags |= FLAG_IS_FUZZY_ELIGIBLE

    if class_map:
        cid = class_map.get(lower_key) or class_map.get(canonical.lower()) or 0
        if cid:
            flags |= (cid & 0xF) << CLASS_ID_SHIFT
            flags |= FLAG_IS_TECH
    return flags


def pack_odd_prefix_key(prefix_bytes: bytes) -> int:
    """Lossless 38-bit integer encoding for 3/5/7-byte lowercase `'a'..'z'` prefixes."""
    acc = 0
    for b in prefix_bytes:
        acc = (acc << 5) | (b - 96)
    return (acc << 3) | len(prefix_bytes)


def build_shuangpin_bitmap(scheme: ShuangpinScheme) -> bytes:
    """Build 88-byte (11 x UInt64) bitmap of valid Xiaohe 2-char pairs + 1-char initials."""
    words = [0] * 11
    for code in scheme.code_to_syllable.keys():
        if len(code) != 2:
            continue
        c0 = ord(code[0]) - 97
        c1 = ord(code[1]) - 97
        if 0 <= c0 < 26 and 0 <= c1 < 26:
            bit_idx = c0 * 26 + c1
            words[bit_idx >> 6] |= 1 << (bit_idx & 63)
            init_bit = 676 + c0
            words[init_bit >> 6] |= 1 << (init_bit & 63)
    for k in scheme.initials.keys():
        if len(k) == 1:
            c0 = ord(k) - 97
            if 0 <= c0 < 26:
                init_bit = 676 + c0
                words[init_bit >> 6] |= 1 << (init_bit & 63)
    for k in ("a", "e", "o"):
        c0 = ord(k) - 97
        init_bit = 676 + c0
        words[init_bit >> 6] |= 1 << (init_bit & 63)
    return struct.pack("<11Q", *words)


class DartsCloneBuilder:
    """Pure-Python Darts-clone Double-Array Trie builder matching `RimeGramLM.swift` units."""

    def __init__(self) -> None:
        self._units: List[int] = [0] * 256
        self._used = bytearray(256)
        self._used_bases = bytearray(256)
        self._block_free: List[int] = [256]
        self._open_blocks: List[int] = [0]
        self._used[0] = 1
        self._block_free[0] = 255

    def _add_block(self) -> int:
        block_id = len(self._block_free)
        self._units.extend([0] * 256)
        self._used.extend(b"\x00" * 256)
        self._used_bases.extend(b"\x00" * 256)
        self._block_free.append(256)
        self._open_blocks.append(block_id)
        return block_id

    def _find_valid_offset(self, node_pos: int, labels: List[int]) -> int:
        first_label = labels[0]
        needed = len(labels)
        used = self._used
        used_bases = self._used_bases
        block_free = self._block_free
        open_blocks = self._open_blocks
        node_low = node_pos & 0xFF
        node_high = node_pos & ~0xFF

        scan_idx = 0
        retired: List[int] = []
        while scan_idx < len(open_blocks):
            b = open_blocks[scan_idx]
            if block_free[b] < needed:
                if block_free[b] <= 12:
                    retired.append(scan_idx)
                scan_idx += 1
                continue

            base_b = b << 8
            offset_large = node_high ^ base_b
            if offset_large >= (1 << 21):
                # Large offsets (>= 2^21) must have (offset & 0xFF) == 0.
                # Darts-clone invariant: `base = node_pos ^ offset` must be globally unique
                # so two distinct nodes can never alias each other's children with the same label.
                if offset_large < (1 << 29):
                    base_val = base_b | node_low
                    if not used_bases[base_val]:
                        ok = True
                        for lbl in labels:
                            if used[base_val ^ lbl]:
                                ok = False
                                break
                        if ok:
                            for idx in reversed(retired):
                                open_blocks.pop(idx)
                            return offset_large
            else:
                search_start = base_b
                search_end = base_b + 256
                while search_start < search_end:
                    free_pos = used.find(0, search_start, search_end)
                    if free_pos < 0:
                        break
                    base_val = free_pos ^ first_label
                    if not used_bases[base_val]:
                        offset = node_pos ^ base_val
                        if offset < (1 << 21):
                            ok = True
                            for lbl in labels[1:]:
                                if used[base_val ^ lbl]:
                                    ok = False
                                    break
                            if ok:
                                for idx in reversed(retired):
                                    open_blocks.pop(idx)
                                return offset
                    search_start = free_pos + 1

            if block_free[b] <= 6 or len(open_blocks) - len(retired) > 64:
                retired.append(scan_idx)
            scan_idx += 1

        for idx in reversed(retired):
            open_blocks.pop(idx)

        # Allocate a fresh empty block (and ensure it lies within 2^29 offset reach)
        b = self._add_block()
        base_b = b << 8
        offset_large = node_high ^ base_b
        if offset_large >= (1 << 21):
            return offset_large
        # In a fresh empty block, offset = node_pos ^ base_b ^ first_label places first_label at base_b
        return node_pos ^ base_b ^ first_label

    def build(self, sorted_items: Sequence[Tuple[bytes, int]]) -> List[int]:
        """Build Darts-clone `uint32_t` array from sorted unique `(key_bytes, val)` pairs."""
        if not sorted_items:
            return [0]

        for i, (k, v) in enumerate(sorted_items):
            if not k or 0 in k:
                raise ValueError(f"Invalid DAT key at {i}: {k!r}")
            if not (0 <= v <= 0x7FFF_FFFF):
                raise ValueError(f"DAT value out of 31-bit range at {i}: {v}")
            if i > 0 and sorted_items[i - 1][0] >= k:
                raise ValueError(f"DAT keys must be strictly sorted & unique near index {i}")

        # Explicit stack entries: (node_pos, node_label, begin, end, depth)
        stack: List[Tuple[int, int, int, int, int]] = [(0, 0, 0, len(sorted_items), 0)]
        used = self._used
        units = self._units
        block_free = self._block_free

        while stack:
            node_pos, node_label, begin, end, depth = stack.pop()
            has_leaf = 0
            leaf_val = 0
            child_begin = begin
            if len(sorted_items[begin][0]) == depth:
                has_leaf = 1
                leaf_val = sorted_items[begin][1]
                child_begin = begin + 1

            labels: List[int] = []
            spans: List[Tuple[int, int, int]] = []
            if has_leaf:
                labels.append(0)
            idx = child_begin
            while idx < end:
                b = sorted_items[idx][0][depth]
                j = idx + 1
                while j < end and sorted_items[j][0][depth] == b:
                    j += 1
                labels.append(b)
                spans.append((b, idx, j))
                idx = j

            offset = self._find_valid_offset(node_pos, labels)
            self._used_bases[node_pos ^ offset] = 1
            is_large = 1 if offset >= (1 << 21) else 0
            shifted_offset = (offset >> 8) if is_large else offset
            units[node_pos] = (
                (node_label & 0xFF)
                | (has_leaf << 8)
                | (is_large << 9)
                | (shifted_offset << 10)
            )

            for lbl in labels:
                child_pos = node_pos ^ offset ^ lbl
                used[child_pos] = 1
                block_free[child_pos >> 8] -= 1

            if has_leaf:
                leaf_pos = node_pos ^ offset
                units[leaf_pos] = 0x8000_0000 | leaf_val

            # Push children in reverse so lower bytes are allocated in order
            for b, s_begin, s_end in reversed(spans):
                child_pos = node_pos ^ offset ^ b
                stack.append((child_pos, b, s_begin, s_end, depth + 1))

        # Trim unused trailing blocks/slots beyond last used index
        last_used = len(units) - 1
        while last_used > 0 and units[last_used] == 0 and not used[last_used]:
            last_used -= 1
        return units[: last_used + 1]


def dat_exact_lookup(units: Sequence[int], key_bytes: bytes) -> Optional[int]:
    """Lookup exact key in Darts-clone `uint32_t` array (mirrors `RimeGramLM.swift`)."""
    n = len(units)
    if n == 0 or not key_bytes:
        return None
    pos = 0
    unit = units[0]
    for b in key_bytes:
        offset = (unit >> 10) << ((unit & (1 << 9)) >> 6)
        next_pos = pos ^ offset ^ b
        if next_pos >= n:
            return None
        unit = units[next_pos]
        if (unit & 0x8000_00FF) != b:
            return None
        pos = next_pos
    if ((unit >> 8) & 1) == 0:
        return None
    offset = (unit >> 10) << ((unit & (1 << 9)) >> 6)
    leaf_pos = pos ^ offset
    if leaf_pos >= n:
        return None
    leaf_unit = units[leaf_pos]
    if (leaf_unit & 0x8000_0000) == 0:
        return None
    return leaf_unit & 0x7FFF_FFFF


def _pad8(buf: bytearray) -> None:
    rem = len(buf) & 7
    if rem:
        buf.extend(b"\x00" * (8 - rem))


@dataclass(frozen=True)
class BinaryEntryRecord:
    text: str
    flags: int
    score_q: int


def write_lexicon_bin(
    output_path: Path,
    scheme: ShuangpinScheme,
    cn_entries_by_code: Dict[str, List[Tuple[str, int, int]]],
    cn_initial_top: Dict[str, List[Tuple[str, int, int]]],
    en_entries_by_key: Dict[str, List[Tuple[str, int, int]]],
    *,
    max_symspell_words: Optional[int] = 35_000,
) -> Dict[str, int]:
    """Compile and atomically write Spec A `lexicon.bin`.

    Parameters
    ----------
    cn_entries_by_code:
        `sp_code -> [(text, flags, score_q), ...]` (already sorted descending by `score_q`, then `text`).
    cn_initial_top:
        `initial ('a'..'z') -> [(text, flags, score_q), ...]` (up to 20 per initial, already sorted).
    en_entries_by_key:
        `lower_key -> [(canonical, flags, score_q), ...]` (includes both English and `isMixedCnEn`).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Deduplicated UTF-8 string blob
    blob = bytearray()
    intern: Dict[str, Tuple[int, int]] = {}

    def intern_str(s: str) -> Tuple[int, int]:
        cached = intern.get(s)
        if cached is not None:
            return cached
        raw = s.encode("utf-8")
        if len(raw) > 0xFFFF:
            raise ValueError(f"String too long for UInt16 length: {s[:32]!r}")
        off = len(blob)
        blob.extend(raw)
        pair = (off, len(raw))
        intern[s] = pair
        return pair

    # 2. Pack CnEntryPool + CnDAT keys + track 4/6/8-char indices for CnOddPrefixTopTable
    cn_pool_bytes = bytearray()
    cn_dat_items: List[Tuple[bytes, int]] = []
    odd_prefix_candidates: Dict[int, List[Tuple[int, str, int]]] = defaultdict(list)

    sorted_cn_codes = sorted(cn_entries_by_code.keys())
    cn_entry_count = 0
    for code in sorted_cn_codes:
        entries = cn_entries_by_code[code]
        if not entries:
            continue
        code_bytes = code.encode("ascii")
        if 0 in code_bytes:
            continue
        # Clamp per-key count to 9-bit max (511)
        sliced = entries[:511]
        pool_offset = cn_entry_count
        if pool_offset > 0x3F_FFFF:
            raise ValueError("CnEntryPool exceeded 22-bit capacity (4,194,303 entries)")
        is_even_alpha_468 = len(code_bytes) in (4, 6, 8) and all(97 <= b <= 122 for b in code_bytes)
        odd_packed = pack_odd_prefix_key(code_bytes[:-1]) if is_even_alpha_468 else 0

        for text, flags, score_q in sliced:
            t_off, t_len = intern_str(text)
            cn_pool_bytes.extend(struct.pack("<IHHhH", t_off, t_len, flags & 0xFFFF, score_q, 0))
            if is_even_alpha_468:
                odd_prefix_candidates[odd_packed].append((score_q, text, cn_entry_count))
            cn_entry_count += 1

        leaf_val = pool_offset | (len(sliced) << 22)
        cn_dat_items.append((code_bytes, leaf_val))

    cn_dat_units = DartsCloneBuilder().build(cn_dat_items)

    # 3. CnInitialTopTable (26 x 248B = 6,448B)
    cn_initial_bytes = bytearray()
    for ch_ord in range(ord("a"), ord("z") + 1):
        ch = chr(ch_ord)
        bucket = (cn_initial_top.get(ch) or [])[:20]
        cn_initial_bytes.extend(struct.pack("<II", len(bucket), 0))
        for text, flags, score_q in bucket:
            t_off, t_len = intern_str(text)
            cn_initial_bytes.extend(struct.pack("<IHHhH", t_off, t_len, flags & 0xFFFF, score_q, 0))
        for _ in range(20 - len(bucket)):
            cn_initial_bytes.extend(b"\x00" * ENTRY_SIZE)

    # 4. CnOddPrefixTopTable (sorted UInt64 keys + triples of UInt32 CnEntryPool indices)
    # Keep all 3-code prefixes (covering 2-char words) and 5/7-code prefixes (weight >= 50,
    # covering calibrated curated ext=60 and clean 4-char compounds=80).
    min_long_odd_score_q = score_to_score_q(50)
    sorted_odd_keys = sorted(odd_prefix_candidates.keys())
    odd_keys_bytes = bytearray()
    odd_triples_bytes = bytearray()
    kept_odd_count = 0
    for packed_key in sorted_odd_keys:
        prefix_len = packed_key & 0x7
        cands = odd_prefix_candidates[packed_key]
        cands.sort(key=lambda item: (-item[0], item[1]))
        if prefix_len >= 5 and cands[0][0] < min_long_odd_score_q:
            continue
        chosen: List[int] = []
        seen_texts = set()
        for _, text, pool_idx in cands:
            if text in seen_texts:
                continue
            seen_texts.add(text)
            chosen.append(pool_idx)
            if len(chosen) == 3:
                break
        while len(chosen) < 3:
            chosen.append(EMPTY_INDEX)
        odd_keys_bytes.extend(struct.pack("<Q", packed_key))
        odd_triples_bytes.extend(struct.pack("<3I", *chosen))
        kept_odd_count += 1

    # 5. EnEntryPool + EnDAT + collect eligible entries for SymSpellDelete1Table
    en_pool_bytes = bytearray()
    en_dat_items: List[Tuple[bytes, int]] = []
    # Deduplicate fuzzy-eligible English entries by canonical.lower()
    # Tuple: (is_tech, score_q, is_prop, canonical, pool_idx)
    fuzzy_by_lower: Dict[str, Tuple[int, int, int, str, int]] = {}

    sorted_en_keys = sorted(en_entries_by_key.keys())
    en_entry_count = 0
    for lk in sorted_en_keys:
        entries = en_entries_by_key[lk]
        if not entries:
            continue
        key_bytes = lk.encode("ascii")
        if 0 in key_bytes:
            continue
        sliced = entries[:511]
        pool_offset = en_entry_count
        if pool_offset > 0x3F_FFFF:
            raise ValueError("EnEntryPool exceeded 22-bit capacity")

        for canonical, flags, score_q in sliced:
            t_off, t_len = intern_str(canonical)
            en_pool_bytes.extend(struct.pack("<IHHhH", t_off, t_len, flags & 0xFFFF, score_q, 0))
            if (flags & FLAG_IS_ENGLISH) and not (flags & FLAG_IS_MIXED_CN_EN) and (flags & FLAG_IS_FUZZY_ELIGIBLE):
                can_lower = canonical.lower()
                is_tech = 1 if (flags & FLAG_IS_TECH) else 0
                is_prop = 1 if (flags & FLAG_IS_PROPER) else 0
                prev_f = fuzzy_by_lower.get(can_lower)
                if (
                    prev_f is None
                    or score_q > prev_f[1]
                    or (score_q == prev_f[1] and (is_tech, is_prop) > (prev_f[0], prev_f[2]))
                ):
                    fuzzy_by_lower[can_lower] = (is_tech, score_q, is_prop, canonical, en_entry_count)
            en_entry_count += 1

        leaf_val = pool_offset | (len(sliced) << 22)
        en_dat_items.append((key_bytes, leaf_val))

    en_dat_units = DartsCloneBuilder().build(en_dat_items)

    # 6. SymSpellDelete1Table (maxBucketSize = 16, sorted by score_q DESC; cap to top `max_symspell_words`, preserving tech words)
    if max_symspell_words and len(fuzzy_by_lower) > max_symspell_words:
        tech_items = [kv for kv in fuzzy_by_lower.items() if kv[1][0] == 1]
        non_tech_items = sorted((kv for kv in fuzzy_by_lower.items() if kv[1][0] == 0), key=lambda kv: (-kv[1][1], kv[0]))
        selected_fuzzy = tech_items + non_tech_items[: max(0, max_symspell_words - len(tech_items))]
    else:
        selected_fuzzy = list(fuzzy_by_lower.items())
    sorted_fuzzy = sorted(selected_fuzzy, key=lambda kv: (-kv[1][1], kv[0]))
    delete1_buckets: Dict[bytes, List[int]] = defaultdict(list)
    for can_lower, (_, _, _, _, pool_idx) in sorted_fuzzy:
        lower_b = can_lower.encode("ascii")
        seen_dels = set()
        for del_pos in range(len(lower_b)):
            del_key = lower_b[:del_pos] + lower_b[del_pos + 1 :]
            if not del_key or del_key in seen_dels:
                continue
            seen_dels.add(del_key)
            bucket = delete1_buckets[del_key]
            if len(bucket) < 16:
                bucket.append(pool_idx)

    symspell_dat_items: List[Tuple[bytes, int]] = []
    symspell_bucket_pool: List[int] = []
    for del_key in sorted(delete1_buckets.keys()):
        b_indices = delete1_buckets[del_key]
        b_off = len(symspell_bucket_pool)
        if b_off > 0xFF_FFFF:
            raise ValueError("SymSpellBucketPool exceeded 24-bit capacity")
        symspell_bucket_pool.extend(b_indices)
        symspell_dat_items.append((del_key, b_off | (len(b_indices) << 24)))

    symspell_dat_units = DartsCloneBuilder().build(symspell_dat_items)

    # 7. Assemble all sections 8-byte aligned
    payload = bytearray()

    shuangpin_offset = HEADER_SIZE
    payload.extend(build_shuangpin_bitmap(scheme))
    _pad8(payload)

    cn_dat_offset = HEADER_SIZE + len(payload)
    payload.extend(struct.pack("<II", len(cn_dat_units), 0))
    payload.extend(struct.pack(f"<{len(cn_dat_units)}I", *cn_dat_units))
    _pad8(payload)

    cn_pool_offset = HEADER_SIZE + len(payload)
    payload.extend(cn_pool_bytes)
    _pad8(payload)

    cn_initial_offset = HEADER_SIZE + len(payload)
    payload.extend(cn_initial_bytes)
    _pad8(payload)

    cn_odd_offset = HEADER_SIZE + len(payload)
    payload.extend(struct.pack("<II", kept_odd_count, 0))
    payload.extend(odd_keys_bytes)
    payload.extend(odd_triples_bytes)
    _pad8(payload)

    en_dat_offset = HEADER_SIZE + len(payload)
    payload.extend(struct.pack("<II", len(en_dat_units), 0))
    payload.extend(struct.pack(f"<{len(en_dat_units)}I", *en_dat_units))
    _pad8(payload)

    en_pool_offset = HEADER_SIZE + len(payload)
    payload.extend(en_pool_bytes)
    _pad8(payload)

    symspell_offset = HEADER_SIZE + len(payload)
    payload.extend(struct.pack("<II", len(symspell_dat_units), len(symspell_bucket_pool)))
    payload.extend(struct.pack(f"<{len(symspell_dat_units)}I", *symspell_dat_units))
    if symspell_bucket_pool:
        payload.extend(struct.pack(f"<{len(symspell_bucket_pool)}I", *symspell_bucket_pool))
    _pad8(payload)

    string_blob_offset = HEADER_SIZE + len(payload)
    payload.extend(blob)
    _pad8(payload)

    file_size = HEADER_SIZE + len(payload)
    crc32_val = zlib.crc32(payload) & 0xFFFF_FFFF

    header = struct.pack(
        "<8s14I",
        MAGIC,
        VERSION,
        crc32_val,
        file_size,
        cn_entry_count,
        en_entry_count,
        shuangpin_offset,
        cn_dat_offset,
        cn_pool_offset,
        cn_initial_offset,
        cn_odd_offset,
        en_dat_offset,
        en_pool_offset,
        symspell_offset,
        string_blob_offset,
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

    return {
        "file_size_bytes": file_size,
        "crc32": crc32_val,
        "cn_entries": cn_entry_count,
        "cn_dat_keys": len(cn_dat_items),
        "cn_dat_units": len(cn_dat_units),
        "cn_odd_prefixes": kept_odd_count,
        "en_entries": en_entry_count,
        "en_dat_keys": len(en_dat_items),
        "en_dat_units": len(en_dat_units),
        "symspell_delete1_keys": len(symspell_dat_items),
        "symspell_bucket_entries": len(symspell_bucket_pool),
        "unique_strings": len(intern),
        "string_blob_bytes": len(blob),
    }


class LexiconBinaryReader:
    """Pure-Python reader and integrity verifier for `lexicon.bin`."""

    def __init__(self, path: Path, *, verify_crc: bool = True) -> None:
        data = path.read_bytes()
        if len(data) < HEADER_SIZE:
            raise ValueError(f"File too small for lexicon.bin header: {path}")
        (
            magic,
            version,
            crc32_val,
            file_size,
            cn_entry_count,
            en_entry_count,
            shuangpin_offset,
            cn_dat_offset,
            cn_pool_offset,
            cn_initial_offset,
            cn_odd_offset,
            en_dat_offset,
            en_pool_offset,
            symspell_offset,
            string_blob_offset,
        ) = struct.unpack_from("<8s14I", data, 0)
        if magic != MAGIC:
            raise ValueError(f"Invalid magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"Unsupported version: {version}")
        if file_size != len(data):
            raise ValueError(f"File size mismatch: header={file_size}, actual={len(data)}")
        if verify_crc:
            actual_crc = zlib.crc32(memoryview(data)[HEADER_SIZE:]) & 0xFFFF_FFFF
            if actual_crc != crc32_val:
                raise ValueError(f"CRC32 mismatch: expected={crc32_val:#x}, actual={actual_crc:#x}")

        for off in (
            shuangpin_offset,
            cn_dat_offset,
            cn_pool_offset,
            cn_initial_offset,
            cn_odd_offset,
            en_dat_offset,
            en_pool_offset,
            symspell_offset,
            string_blob_offset,
        ):
            if off % 8 != 0 or off < HEADER_SIZE or off > file_size:
                raise ValueError(f"Invalid or unaligned section offset: {off}")

        self._data = data
        self.version = version
        self.crc32 = crc32_val
        self.file_size = file_size
        self.cn_entry_count = cn_entry_count
        self.en_entry_count = en_entry_count
        self.shuangpin_offset = shuangpin_offset
        self.cn_dat_offset = cn_dat_offset
        self.cn_pool_offset = cn_pool_offset
        self.cn_initial_offset = cn_initial_offset
        self.cn_odd_offset = cn_odd_offset
        self.en_dat_offset = en_dat_offset
        self.en_pool_offset = en_pool_offset
        self.symspell_offset = symspell_offset
        self.string_blob_offset = string_blob_offset

        mv = memoryview(data)
        self._bitmap = struct.unpack_from("<11Q", data, shuangpin_offset)

        cn_dat_count = struct.unpack_from("<I", data, cn_dat_offset)[0]
        self._cn_dat = mv[cn_dat_offset + 8 : cn_dat_offset + 8 + cn_dat_count * 4].cast("I")

        en_dat_count = struct.unpack_from("<I", data, en_dat_offset)[0]
        self._en_dat = mv[en_dat_offset + 8 : en_dat_offset + 8 + en_dat_count * 4].cast("I")

        self._odd_count = struct.unpack_from("<I", data, cn_odd_offset)[0]
        odd_keys_start = cn_odd_offset + 8
        odd_keys_end = odd_keys_start + self._odd_count * 8
        self._odd_keys = mv[odd_keys_start:odd_keys_end].cast("Q")
        self._odd_triples = mv[odd_keys_end : odd_keys_end + self._odd_count * 12].cast("I")

        sym_dat_count, sym_bucket_count = struct.unpack_from("<II", data, symspell_offset)
        sym_dat_start = symspell_offset + 8
        sym_dat_end = sym_dat_start + sym_dat_count * 4
        self._sym_dat = mv[sym_dat_start:sym_dat_end].cast("I")
        self._sym_buckets = mv[sym_dat_end : sym_dat_end + sym_bucket_count * 4].cast("I")

    def _decode_str(self, off: int, length: int) -> str:
        start = self.string_blob_offset + off
        return self._data[start : start + length].decode("utf-8")

    def _read_entry(self, pool_offset: int, idx: int) -> BinaryEntryRecord:
        t_off, t_len, flags, score_q, _ = struct.unpack_from(
            "<IHHhH", self._data, pool_offset + idx * ENTRY_SIZE
        )
        return BinaryEntryRecord(
            text=self._decode_str(t_off, t_len),
            flags=flags,
            score_q=score_q,
        )

    def is_valid_pair(self, code2: str) -> bool:
        if len(code2) != 2:
            return False
        c0 = ord(code2[0].lower()) - 97
        c1 = ord(code2[1].lower()) - 97
        if not (0 <= c0 < 26 and 0 <= c1 < 26):
            return False
        bit = c0 * 26 + c1
        return (self._bitmap[bit >> 6] & (1 << (bit & 63))) != 0

    def is_valid_initial(self, ch: str) -> bool:
        if len(ch) != 1:
            return False
        c0 = ord(ch.lower()) - 97
        if not (0 <= c0 < 26):
            return False
        bit = 676 + c0
        return (self._bitmap[bit >> 6] & (1 << (bit & 63))) != 0

    def lookup_chinese(self, sp_code: str, limit: int = 6) -> List[BinaryEntryRecord]:
        val = dat_exact_lookup(self._cn_dat, sp_code.lower().encode("ascii"))
        if val is None:
            return []
        pool_off = val & 0x3F_FFFF
        count = (val >> 22) & 0x1FF
        take = min(count, max(0, limit))
        return [self._read_entry(self.cn_pool_offset, pool_off + i) for i in range(take)]

    def lookup_chinese_initial(self, initial: str, limit: int = 6) -> List[BinaryEntryRecord]:
        if len(initial) != 1:
            return []
        c0 = ord(initial.lower()) - 97
        if not (0 <= c0 < 26):
            return []
        bucket_off = self.cn_initial_offset + c0 * (8 + 20 * ENTRY_SIZE)
        count = min(struct.unpack_from("<I", self._data, bucket_off)[0], 20, max(0, limit))
        return [self._read_entry(bucket_off + 8, i) for i in range(count)]

    def lookup_chinese_odd_prefix(self, sp_prefix: str, limit: int = 3) -> List[BinaryEntryRecord]:
        b = sp_prefix.lower().encode("ascii")
        if len(b) not in (3, 5, 7) or not all(97 <= x <= 122 for x in b):
            return []
        target = pack_odd_prefix_key(b)
        lo, hi = 0, self._odd_count - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            k = self._odd_keys[mid]
            if k == target:
                out: List[BinaryEntryRecord] = []
                base = mid * 3
                for j in range(min(3, max(0, limit))):
                    idx = self._odd_triples[base + j]
                    if idx == EMPTY_INDEX:
                        break
                    out.append(self._read_entry(self.cn_pool_offset, idx))
                return out
            if k < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return []

    def lookup_english(self, key: str, limit: int = 4) -> List[BinaryEntryRecord]:
        val = dat_exact_lookup(self._en_dat, key.lower().encode("ascii"))
        if val is None:
            return []
        pool_off = val & 0x3F_FFFF
        count = (val >> 22) & 0x1FF
        out: List[BinaryEntryRecord] = []
        for i in range(count):
            rec = self._read_entry(self.en_pool_offset, pool_off + i)
            if (rec.flags & FLAG_IS_ENGLISH) and not (rec.flags & FLAG_IS_MIXED_CN_EN):
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    def lookup_mixed_cn_en(self, code: str, limit: int = 4) -> List[BinaryEntryRecord]:
        val = dat_exact_lookup(self._en_dat, code.lower().encode("ascii"))
        if val is None:
            return []
        pool_off = val & 0x3F_FFFF
        count = (val >> 22) & 0x1FF
        out: List[BinaryEntryRecord] = []
        for i in range(count):
            rec = self._read_entry(self.en_pool_offset, pool_off + i)
            if rec.flags & FLAG_IS_MIXED_CN_EN:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    def lookup_symspell_delete1(self, del_key: str) -> List[BinaryEntryRecord]:
        val = dat_exact_lookup(self._sym_dat, del_key.lower().encode("ascii"))
        if val is None:
            return []
        b_off = val & 0xFF_FFFF
        count = (val >> 24) & 0x7F
        return [
            self._read_entry(self.en_pool_offset, self._sym_buckets[b_off + i])
            for i in range(count)
        ]

    @staticmethod
    def _iter_dat_items(units: Sequence[int], alphabet: Sequence[int]) -> Iterable[Tuple[str, int]]:
        n = len(units)
        if n == 0:
            return
        stack: List[Tuple[int, bytearray]] = [(0, bytearray())]
        while stack:
            pos, prefix = stack.pop()
            unit = units[pos]
            offset = (unit >> 10) << ((unit & (1 << 9)) >> 6)
            if (unit >> 8) & 1:
                leaf_pos = pos ^ offset
                if leaf_pos < n:
                    leaf = units[leaf_pos]
                    if leaf & 0x8000_0000:
                        yield prefix.decode("ascii"), leaf & 0x7FFF_FFFF
            base = pos ^ offset
            for b in alphabet:
                nxt = base ^ b
                if nxt < n and (units[nxt] & 0x8000_00FF) == b:
                    child = bytearray(prefix)
                    child.append(b)
                    stack.append((nxt, child))

    def iter_cn_entries(self) -> Iterable[Tuple[str, BinaryEntryRecord]]:
        """Yield `(sp_code, BinaryEntryRecord)` for every Chinese entry in `CnDAT`."""
        for sp_code, val in self._iter_dat_items(self._cn_dat, range(97, 123)):
            pool_off = val & 0x3F_FFFF
            count = (val >> 22) & 0x1FF
            for i in range(count):
                yield sp_code, self._read_entry(self.cn_pool_offset, pool_off + i)

    def iter_en_entries(self) -> Iterable[Tuple[str, BinaryEntryRecord]]:
        """Yield `(lower_key, BinaryEntryRecord)` for every English / mixed CN-EN entry in `EnDAT`."""
        for lower_key, val in self._iter_dat_items(self._en_dat, range(33, 127)):
            pool_off = val & 0x3F_FFFF
            count = (val >> 22) & 0x1FF
            for i in range(count):
                yield lower_key, self._read_entry(self.en_pool_offset, pool_off + i)
