"""English word-level Kneser-Ney bigram LM trainer and open corpus fetcher."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from mixed_ml.en_lm.binary import pack_word_bigram_key, pack_word_unigram_key

DEFAULT_CORPUS_CACHE_DIR = Path.home() / ".cache" / "mixed-input" / "en_lm_corpus"
DEFAULT_EVAL_DATA_DIR = Path(__file__).resolve().parents[4] / "ml" / "data"

# Zero-leakage guard: never allow eval/benchmark files into LM training.
_FORBIDDEN_CORPUS_PATTERNS = (
    "benchmark",
    "heldout",
    "sealed",
    "wild_blind",
)

_SINGLE_LETTER_WORDS = frozenset({"a", "i", "c", "r", "x", "y", "z"})
_CHUNK_SPLIT_RE = re.compile(r"[^\x20-\x7E]+|[.!?;:\r\n()\[\]{}<>\"/|\\]+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_DEDUP_STRIP_RE = re.compile(r"[\s\W_]+", flags=re.UNICODE)


def normalize_dedup_text(text: str) -> str:
    """Normalize text for exact sentence-level zero-overlap deduplication."""
    if not text:
        return ""
    return _DEDUP_STRIP_RE.sub("", text.lower())


def _hash_dedup_text(norm: str) -> str:
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


def discover_default_eval_jsonl_paths(data_dir: Path = DEFAULT_EVAL_DATA_DIR) -> List[Path]:
    """Return all L0/L1/L2 evaluation JSONL files in `ml/data/` for zero-overlap exclusion."""
    if not data_dir.exists():
        return []
    out: List[Path] = []
    for p in sorted(data_dir.glob("*.jsonl")):
        low = p.name.lower()
        if any(pat in low for pat in _FORBIDDEN_CORPUS_PATTERNS):
            out.append(p)
    return out


def load_eval_exclusion_hashes(
    eval_paths: Optional[Sequence[Path]] = None,
) -> Set[str]:
    """Load normalized sentence SHA-256 hashes from all evaluation/sealed JSONL datasets."""
    paths = list(eval_paths) if eval_paths is not None else discover_default_eval_jsonl_paths()
    hashes: Set[str] = set()
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                candidates: List[str] = []
                for key in ("expected", "text", "preceding_text"):
                    val = row.get(key)
                    if isinstance(val, str) and val:
                        candidates.append(val)
                sentences = row.get("sentences")
                if isinstance(sentences, list):
                    for sent in sentences:
                        if isinstance(sent, dict):
                            ev = sent.get("expected")
                            if isinstance(ev, str) and ev:
                                candidates.append(ev)
                for cand in candidates:
                    norm = normalize_dedup_text(cand)
                    if len(norm) >= 4:
                        hashes.add(_hash_dedup_text(norm))
    return hashes

# ---------------------------------------------------------------------------
# 3. English word-level Bigram LM trainer & open-source corpus fetcher
# ---------------------------------------------------------------------------


def _assert_no_eval_leakage(path: Path) -> None:
    """Refuse any path matching benchmark/heldout/sealed/wild_blind naming."""
    lower_name = path.name.lower()
    for pat in _FORBIDDEN_CORPUS_PATTERNS:
        if pat in lower_name:
            raise ValueError(
                f"Zero-leakage guard: refusing to read evaluation file as training corpus: {path}"
            )


def _iter_english_token_sequences_from_text(text: str) -> Iterator[List[str]]:
    """Split arbitrary text into clean lowercase ASCII English token sequences."""
    for chunk in _CHUNK_SPLIT_RE.split(text):
        if not chunk:
            continue
        seq: List[str] = []
        for match in _TOKEN_RE.finditer(chunk):
            raw = match.group(0)
            if "'" in raw:
                if seq:
                    yield seq
                    seq = []
                continue
            tok = raw.lower()
            if not (1 <= len(tok) <= 24) or not ("a" <= tok[0] <= "z"):
                if seq:
                    yield seq
                    seq = []
                continue
            if len(tok) == 1 and tok not in _SINGLE_LETTER_WORDS:
                if seq:
                    yield seq
                    seq = []
                continue
            seq.append(tok)
        if seq:
            yield seq


def _open_text_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return path.open("r", encoding="utf-8", errors="ignore")


def _iter_corpus_files(paths: Sequence[Path]) -> Iterator[Path]:
    for p in paths:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in (".txt", ".gz", ".jsonl", ".md"):
                    _assert_no_eval_leakage(child)
                    yield child
        elif p.is_file():
            _assert_no_eval_leakage(p)
            yield p
        else:
            raise FileNotFoundError(f"Corpus path not found: {p}")


def _iter_token_sequences_from_file(
    path: Path,
    *,
    exclude_hashes: Optional[Set[str]] = None,
    overlap_counter: Optional[List[int]] = None,
) -> Iterator[List[str]]:
    """Stream clean English token sequences from `.txt`, `.txt.gz`, `.jsonl`, or `.jsonl.gz`.

    When `exclude_hashes` is provided, any line or JSONL text field whose normalized content
    matches an evaluation/sealed benchmark sentence is skipped and counted in `overlap_counter`.
    """
    _assert_no_eval_leakage(path)
    name_lower = path.name.lower()
    is_jsonl = name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz")

    def is_excluded(raw_text: str) -> bool:
        if not exclude_hashes:
            return False
        norm = normalize_dedup_text(raw_text)
        if len(norm) >= 4 and _hash_dedup_text(norm) in exclude_hashes:
            if overlap_counter is not None:
                overlap_counter[0] += 1
            return True
        return False

    with _open_text_maybe_gz(path) as fh:
        if is_jsonl:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    for field in ("text", "expected", "context", "content"):
                        val = row.get(field)
                        if isinstance(val, str) and val:
                            if is_excluded(val):
                                continue
                            yield from _iter_english_token_sequences_from_text(val)
        else:
            for line in fh:
                if line:
                    if is_excluded(line):
                        continue
                    yield from _iter_english_token_sequences_from_text(line)


def extract_corpus_word_weights(
    corpus_paths: Sequence[Path],
    *,
    train_jsonl_paths: Optional[Sequence[Path]] = None,
    max_words: int = 200_000,
    min_count: int = 2,
    exclude_hashes: Optional[Set[str]] = None,
) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    """Extract `(lowercase_alpha_word, log_weight)` counts from running English/mixed corpora."""
    all_inputs: List[Path] = list(_iter_corpus_files(corpus_paths))
    if train_jsonl_paths:
        all_inputs.extend(_iter_corpus_files(train_jsonl_paths))

    word_counts: Counter[str] = Counter()
    overlap_counter = [0]
    for fpath in all_inputs:
        for seq in _iter_token_sequences_from_file(
            fpath, exclude_hashes=exclude_hashes, overlap_counter=overlap_counter
        ):
            for tok in seq:
                if 2 <= len(tok) <= 24 and tok.isascii() and tok.isalpha():
                    word_counts[tok] += 1

    weighted: List[Tuple[str, int]] = []
    for w, c in word_counts.most_common(max_words):
        if c < min_count:
            break
        weighted.append((w, max(1, int(round(math.log1p(c))))))

    return weighted, {
        "corpus_unique_alpha_words": len(word_counts),
        "corpus_kept_char_words": len(weighted),
        "eval_overlap_dropped": overlap_counter[0],
    }


def fetch_english_corpus(
    *,
    cache_dir: Path = DEFAULT_CORPUS_CACHE_DIR,
    target_mb: float = 60.0,
    timeout_sec: float = 20.0,
    max_requests: int = 1200,
) -> List[Path]:
    """Fetch open-source English text corpora via HuggingFace Datasets Server into local cache.

    Streams articles from `wikimedia/wikipedia` (`20231101.en`) and/or `Salesforce/wikitext`
    (`wikitext-103-raw-v1`) into `~/.cache/mixed-input/en_lm_corpus/` (outside git).
    Returns cached `.txt.gz` corpus paths.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_mb * 1024 * 1024)
    out_file = cache_dir / f"hf_en_corpus_{int(round(target_mb))}mb.txt.gz"

    if out_file.exists() and out_file.stat().st_size >= max(1024 * 1024, target_bytes // 6):
        return [out_file]

    datasets_plan = [
        ("wikimedia/wikipedia", "20231101.en", "train", "text", 100),
        ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text", 100),
    ]

    tmp_file = cache_dir / f".{out_file.name}.tmp.{os.getpid()}"
    written_raw_bytes = 0
    total_reqs = 0

    try:
        with gzip.open(tmp_file, "wt", encoding="utf-8") as gz_out:
            for dataset, config, split, text_col, batch_len in datasets_plan:
                if written_raw_bytes >= target_bytes or total_reqs >= max_requests:
                    break
                offset = 0
                consecutive_errors = 0
                while written_raw_bytes < target_bytes and total_reqs < max_requests:
                    qs = urllib.parse.urlencode(
                        {
                            "dataset": dataset,
                            "config": config,
                            "split": split,
                            "offset": offset,
                            "length": batch_len,
                        }
                    )
                    url = f"https://datasets-server.huggingface.co/rows?{qs}"
                    req = urllib.request.Request(
                        url,
                        headers={"User-Agent": "mixed-input-en-lm-trainer/1.0"},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                            payload = json.loads(resp.read().decode("utf-8"))
                        consecutive_errors = 0
                    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                        consecutive_errors += 1
                        if consecutive_errors >= 4:
                            break
                        time.sleep(min(2.0 * consecutive_errors, 6.0))
                        continue

                    total_reqs += 1
                    rows = payload.get("rows") or []
                    if not rows:
                        break
                    for item in rows:
                        row_obj = item.get("row") if isinstance(item, dict) else None
                        if not isinstance(row_obj, dict):
                            continue
                        txt = row_obj.get(text_col)
                        if isinstance(txt, str) and txt.strip():
                            gz_out.write(txt)
                            gz_out.write("\n\n")
                            written_raw_bytes += len(txt.encode("utf-8")) + 2
                    offset += len(rows)
                    if len(rows) < batch_len:
                        break

        if written_raw_bytes == 0:
            raise RuntimeError(
                "Failed to fetch English corpus from HuggingFace Datasets Server "
                "(network unavailable or rate-limited). Pass local text files via `--en-corpus`."
            )
        os.replace(tmp_file, out_file)
    except BaseException:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
        raise

    return [out_file]


def train_word_bigram_lm(
    corpus_paths: Sequence[Path],
    *,
    train_jsonl_paths: Optional[Sequence[Path]] = None,
    max_unigrams: int = 200_000,
    max_bigrams: int = 1_150_000,
    min_bigram_count: int = 2,
    bigram_prune_watermark: Optional[int] = None,
    exclude_hashes: Optional[Set[str]] = None,
    eval_exclude_paths: Optional[Sequence[Path]] = None,
    enforce_zero_overlap: bool = True,
) -> Tuple[Dict[int, Tuple[float, float]], Dict[str, Any]]:
    """Stream English corpora and train smoothed word unigram + bigram delta table.

    Table layout (packed into `wordBigramTable`):
      - Unigram `w`:
          key  = fnv1a64(w.encode("ascii")) | 1
          val  = logP(w)
          bo   = log(backoff_lambda(w))
      - Bigram `(w1, w2)`:
          key  = fnv1a64((w1 + "\\t" + w2).encode("ascii")) & ~1  (or 2 if 0)
          val  = clamp(logP(w2 | w1) - logP(w2), -4.0, 6.0)
          bo   = 0.0
    """
    all_inputs: List[Path] = list(_iter_corpus_files(corpus_paths))
    if train_jsonl_paths:
        all_inputs.extend(_iter_corpus_files(train_jsonl_paths))

    resolved_excludes: Optional[Set[str]] = exclude_hashes
    if resolved_excludes is None and enforce_zero_overlap:
        resolved_excludes = load_eval_exclusion_hashes(eval_exclude_paths)

    uni_counts: Counter[str] = Counter()
    bi_counts: Counter[Tuple[str, str]] = Counter()
    watermark = bigram_prune_watermark or max(5_000_000, max_bigrams * 5)

    total_tokens = 0
    total_bigrams = 0
    overlap_counter = [0]

    for file_path in all_inputs:
        for seq in _iter_token_sequences_from_file(
            file_path, exclude_hashes=resolved_excludes, overlap_counter=overlap_counter
        ):
            if not seq:
                continue
            total_tokens += len(seq)
            uni_counts.update(seq)
            if len(seq) >= 2:
                pairs = list(zip(seq, seq[1:]))
                total_bigrams += len(pairs)
                bi_counts.update(pairs)
                if len(bi_counts) > watermark:
                    bi_counts = Counter(
                        {k: v for k, v in bi_counts.items() if v >= 2}
                    )

    if not uni_counts:
        return {}, {
            "files_processed": len(all_inputs),
            "total_tokens": 0,
            "total_bigrams": 0,
            "kept_unigrams": 0,
            "kept_bigrams": 0,
            "eval_exclusion_hashes": len(resolved_excludes or ()),
            "eval_overlap_dropped": overlap_counter[0],
        }

    # 1. Select top `max_unigrams` vocabulary
    top_unis = uni_counts.most_common(max_unigrams)
    vocab_counts: Dict[str, int] = dict(top_unis)
    vocab_size = len(vocab_counts)

    # Smoothed unigram probabilities with add-0.5 smoothing
    uni_denom = float(sum(vocab_counts.values())) + 0.5 * float(vocab_size)
    uni_prob: Dict[str, float] = {
        w: (c + 0.5) / uni_denom for w, c in vocab_counts.items()
    }
    uni_logp: Dict[str, float] = {w: math.log(p) for w, p in uni_prob.items()}

    # 2. Filter bigrams to vocabulary and min_bigram_count, estimate absolute discount D
    filtered_bigrams: Dict[Tuple[str, str], int] = {}
    n1 = n2 = 0
    w1_total: Dict[str, int] = defaultdict(int)
    w1_unique: Dict[str, int] = defaultdict(int)

    for (w1, w2), c in bi_counts.items():
        if w1 not in vocab_counts or w2 not in vocab_counts:
            continue
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        w1_total[w1] += c
        w1_unique[w1] += 1
        if c >= min_bigram_count:
            filtered_bigrams[(w1, w2)] = c

    if n1 > 0 and n2 > 0:
        discount = max(0.35, min(0.95, n1 / float(n1 + 2 * n2)))
    else:
        discount = 0.75

    # Backoff lambda per w1: lambda(w1) = D * n1+(w1) / T(w1)
    w1_lambda: Dict[str, float] = {}
    for w1 in vocab_counts:
        tot = w1_total.get(w1, 0)
        if tot <= 0:
            w1_lambda[w1] = 1.0
        else:
            lam = (discount * float(w1_unique[w1])) / float(tot)
            w1_lambda[w1] = max(1e-6, min(0.999999, lam))

    # 3. Compute smoothed conditional probability & relative delta, then rank top `max_bigrams`
    scored_bigrams: List[Tuple[float, int, str, str, float]] = []
    for (w1, w2), c in filtered_bigrams.items():
        tot = float(w1_total[w1])
        lam = w1_lambda[w1]
        p_w2 = uni_prob[w2]
        p_cond = max(float(c) - discount, 0.0) / tot + lam * p_w2
        p_cond = max(min(p_cond, 1.0 - 1e-12), 1e-12)
        raw_delta = math.log(p_cond) - uni_logp[w2]
        delta = max(-4.0, min(6.0, raw_delta))
        importance = float(c) * abs(delta)
        scored_bigrams.append((importance, c, w1, w2, delta))

    scored_bigrams.sort(key=lambda item: (item[0], item[1]), reverse=True)
    kept_bigrams = scored_bigrams[:max_bigrams]

    # 4. Pack unigrams and bigrams into single open-addressing table mapping
    table: Dict[int, Tuple[float, float]] = {}
    uni_collisions = 0
    bi_collisions = 0

    # Insert unigrams ordered by frequency descending so rarer collisions never overwrite frequent words
    for w, _ in top_unis:
        k = pack_word_unigram_key(w)
        if k in table:
            uni_collisions += 1
            continue
        bo_log = max(-12.0, min(0.0, math.log(w1_lambda[w])))
        table[k] = (uni_logp[w], bo_log)

    # Insert bigrams ordered by importance descending
    kept_bi_inserted = 0
    for _, _, w1, w2, delta in kept_bigrams:
        k = pack_word_bigram_key(w1, w2)
        if k in table:
            bi_collisions += 1
            continue
        table[k] = (delta, 0.0)
        kept_bi_inserted += 1

    stats = {
        "files_processed": len(all_inputs),
        "total_tokens": total_tokens,
        "total_bigrams": total_bigrams,
        "unique_unigrams_seen": len(uni_counts),
        "kept_unigrams": vocab_size - uni_collisions,
        "kept_bigrams": kept_bi_inserted,
        "discount": round(discount, 4),
        "uni_hash_collisions": uni_collisions,
        "bi_hash_collisions": bi_collisions,
        "eval_exclusion_hashes": len(resolved_excludes or ()),
        "eval_overlap_dropped": overlap_counter[0],
    }
    return table, stats
