#!/usr/bin/env python3
"""Collect real human Chinese + Chinese-English mixed corpora from V2EX, Zhihu, Douban,
SegmentFault (via public V2EX JSON API and HuggingFace m-a-p/COIG-CQIA), and merge with
GitHub corpus into a unified stratified multi-source train + heldout benchmark.

Zero external Python dependencies (stdlib + lexicon.bin).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mixed_ml.collect_github_corpus import (
    DEFAULT_LEXICON_BIN,
    REPO_ROOT,
    PhraseFirstXiaoheEncoder,
    classify_clause,
    clean_markdown_to_clauses,
)

USER_AGENT = "MixedInputCorpusCollector/1.0 (+https://github.com/ayanami-desu/mixed-input)"

V2EX_NODES: Sequence[str] = (
    "programmer",
    "apple",
    "macos",
    "python",
    "create",
    "share",
    "qna",
    "hardware",
    "linux",
    "iphone",
    "career",
    "nodejs",
    "go",
    "rust",
)

HF_COIG_SOURCES: Sequence[Tuple[str, str, int]] = (
    # (source_tag, hf_config, max_rows_to_fetch)
    ("zhihu", "zhihu", 2000),
    ("douban", "douban", 1500),
    ("segmentfault", "segmentfault", 458),
)


def http_get_json(url: str, timeout: float = 15.0) -> Optional[object]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        print(f"  [warn] GET failed {url[:80]}: {exc}", file=sys.stderr)
        return None


def fetch_v2ex_texts(max_reply_topics: int = 25) -> List[str]:
    texts: List[str] = []
    seen_ids: Set[int] = set()
    hot_topic_ids: List[int] = []

    endpoints = [
        "https://www.v2ex.com/api/topics/hot.json",
        "https://www.v2ex.com/api/topics/latest.json",
    ] + [f"https://www.v2ex.com/api/topics/show.json?node_name={n}" for n in V2EX_NODES]

    for url in endpoints:
        data = http_get_json(url, timeout=12.0)
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            tid = item.get("id")
            if isinstance(tid, int):
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                if len(hot_topic_ids) < max_reply_topics and (item.get("replies", 0) or 0) >= 8:
                    hot_topic_ids.append(tid)
            title = str(item.get("title") or "")
            content = str(item.get("content") or "")
            if title or content:
                texts.append(f"{title}\n{content}")
        time.sleep(0.15)

    # Pull conversational replies from active topics
    for tid in hot_topic_ids:
        data = http_get_json(f"https://www.v2ex.com/api/replies/show.json?topic_id={tid}", timeout=10.0)
        if isinstance(data, list):
            for rep in data:
                if isinstance(rep, dict):
                    c = str(rep.get("content") or "")
                    if c:
                        texts.append(c)
        time.sleep(0.12)

    return texts


def fetch_hf_coig_texts(config: str, max_rows: int) -> List[str]:
    """Fetch rows from m-a-p/COIG-CQIA via HuggingFace datasets-server paginated JSON API."""
    texts: List[str] = []
    offset = 0
    page_size = 100
    while offset < max_rows:
        length = min(page_size, max_rows - offset)
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.parse.quote('m-a-p/COIG-CQIA')}"
            f"&config={urllib.parse.quote(config)}&split=train"
            f"&offset={offset}&length={length}"
        )
        data = http_get_json(url, timeout=20.0)
        if not isinstance(data, dict):
            break
        rows = data.get("rows")
        if not isinstance(rows, list) or not rows:
            break
        for entry in rows:
            row = entry.get("row") if isinstance(entry, dict) else None
            if not isinstance(row, dict):
                continue
            instr = str(row.get("instruction") or "")
            inp = str(row.get("input") or "")
            out = str(row.get("output") or "")
            combined = "\n".join(p for p in (instr, inp, out) if p.strip())
            if combined:
                texts.append(combined)
        offset += len(rows)
        if len(rows) < length:
            break
        time.sleep(0.08)
    return texts


def extract_rows_from_blobs(
    blobs: Sequence[str],
    source_name: str,
    encoder: PhraseFirstXiaoheEncoder,
    seen_expected: Set[str],
    seen_raw: Set[str],
    max_per_source: int = 4000,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for blob in blobs:
        for ctx, clause in clean_markdown_to_clauses(blob):
            if clause in seen_expected:
                continue
            raw_code = encoder.encode_clause(clause)
            if raw_code is None or raw_code in seen_raw:
                continue
            if len(raw_code) < 6 or len(raw_code) > 36:
                continue
            cat = classify_clause(clause, raw_code, encoder.en_known)
            seen_expected.add(clause)
            seen_raw.add(raw_code)
            out.append(
                {
                    "source": source_name,
                    "category": cat,
                    "context": ctx,
                    "hotwords": [],
                    "raw_code": raw_code,
                    "expected": clause,
                }
            )
            if len(out) >= max_per_source:
                return out
    return out


def load_sourced_rows(
    input_paths: Sequence[Path],
    seen_expected: Set[str],
    seen_raw: Set[str],
) -> Dict[str, List[Dict[str, object]]]:
    """Load explicit, independent, source-tagged JSONL files without relabeling."""
    by_source: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"Explicit input file not found: {p}")
        for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            src = str(obj.get("source") or "").strip()
            if not src:
                raise ValueError(f"Missing required 'source' field in {p}:{line_no}")
            exp = str(obj.get("expected", ""))
            raw = str(obj.get("raw_code", ""))
            if not exp or not raw or exp in seen_expected or raw in seen_raw:
                continue
            seen_expected.add(exp)
            seen_raw.add(raw)
            by_source[src].append(
                {
                    "source": src,
                    "category": str(obj.get("category", "pure_chinese")),
                    "context": str(obj.get("context", "")),
                    "hotwords": obj.get("hotwords", []),
                    "raw_code": raw,
                    "expected": exp,
                }
            )
    return dict(by_source)


def load_frozen_heldout(
    heldout_path: Path,
    seen_expected: Set[str],
    seen_raw: Set[str],
) -> List[Dict[str, object]]:
    """Load a frozen heldout JSONL and reserve all its expected/raw_code keys."""
    if not heldout_path.exists():
        raise FileNotFoundError(f"Frozen heldout file not found: {heldout_path}")
    frozen: List[Dict[str, object]] = []
    for line_no, raw_line in enumerate(heldout_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        obj = json.loads(line)
        src = str(obj.get("source") or "").strip()
        if not src:
            raise ValueError(f"Missing required 'source' field in frozen heldout {heldout_path}:{line_no}")
        exp = str(obj.get("expected", ""))
        raw = str(obj.get("raw_code", ""))
        if not exp or not raw:
            continue
        seen_expected.add(exp)
        seen_raw.add(raw)
        frozen.append(
            {
                "source": src,
                "category": str(obj.get("category", "pure_chinese")),
                "context": str(obj.get("context", "")),
                "hotwords": obj.get("hotwords", []),
                "raw_code": raw,
                "expected": exp,
            }
        )
    return frozen


def validate_io_paths(
    input_paths: Sequence[Path],
    train_out: Path,
    heldout_out: Path,
) -> None:
    """Reject self-feeding or overlapping input/output paths."""
    resolved_train = train_out.resolve()
    resolved_heldout = heldout_out.resolve()
    if resolved_train == resolved_heldout:
        raise ValueError(
            f"--train-out and --heldout-out must be distinct paths: {resolved_train}"
        )
    for inp in input_paths:
        resolved_inp = inp.resolve()
        if resolved_inp in (resolved_train, resolved_heldout):
            raise ValueError(
                f"Input path must not match an output path (refusing self-feeding): {resolved_inp}"
            )


def verify_zero_overlap(
    train_rows: Sequence[Dict[str, object]],
    heldout_rows: Sequence[Dict[str, object]],
) -> None:
    """Ensure train and heldout sets share zero expected texts and zero raw_code strings."""
    ho_expected = {str(r["expected"]) for r in heldout_rows}
    ho_raw = {str(r["raw_code"]) for r in heldout_rows}
    tr_expected = {str(r["expected"]) for r in train_rows}
    tr_raw = {str(r["raw_code"]) for r in train_rows}
    dup_expected = tr_expected & ho_expected
    dup_raw = tr_raw & ho_raw
    if dup_expected or dup_raw:
        raise ValueError(
            f"Train/heldout leakage detected: {len(dup_expected)} overlapping expected, "
            f"{len(dup_raw)} overlapping raw_code"
        )


def build_splits(
    by_source: Dict[str, List[Dict[str, object]]],
    *,
    heldout_per_source: int,
    seed: int,
    frozen_heldout: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Split multi-source rows into train/heldout, or preserve a frozen heldout set."""
    rng = random.Random(seed)
    train_all: List[Dict[str, object]] = []
    heldout_all: List[Dict[str, object]] = []

    if frozen_heldout is not None:
        heldout_all.extend(frozen_heldout)
        for src, rows in sorted(by_source.items()):
            train_all.extend(rows)
            cat_summary = collections.Counter(str(r["category"]) for r in rows)
            en_mix = sum(v for k, v in cat_summary.items() if k not in {"pure_chinese", "short_code_disambig_cn"})
            print(
                f"  - {src:12s}: total={len(rows):4d} (mixed={en_mix:4d}, {100.0*en_mix/max(len(rows),1):4.1f}%) "
                f"| train={len(rows):4d} | heldout=frozen",
                file=sys.stderr,
            )
    else:
        for src, rows in sorted(by_source.items()):
            if not rows:
                continue
            # Stratify heldout split inside each source by category
            by_cat: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
            for r in rows:
                by_cat[str(r["category"])].append(r)

            target_ho = min(heldout_per_source, max(20, len(rows) // 5))
            ratio = target_ho / max(len(rows), 1)
            src_ho: List[Dict[str, object]] = []
            src_tr: List[Dict[str, object]] = []
            for cat, items in sorted(by_cat.items()):
                rng.shuffle(items)
                h_n = max(1, int(round(len(items) * ratio))) if len(items) >= 5 else 0
                src_ho.extend(items[:h_n])
                src_tr.extend(items[h_n:])

            # Cap heldout closely to target_ho
            rng.shuffle(src_ho)
            if len(src_ho) > target_ho:
                src_tr.extend(src_ho[target_ho:])
                src_ho = src_ho[:target_ho]

            train_all.extend(src_tr)
            heldout_all.extend(src_ho)
            cat_summary = collections.Counter(str(r["category"]) for r in rows)
            en_mix = sum(v for k, v in cat_summary.items() if k not in {"pure_chinese", "short_code_disambig_cn"})
            print(
                f"  - {src:12s}: total={len(rows):4d} (mixed={en_mix:4d}, {100.0*en_mix/max(len(rows),1):4.1f}%) "
                f"| train={len(src_tr):4d} | heldout={len(src_ho):3d}",
                file=sys.stderr,
            )

    rng.shuffle(train_all)
    if frozen_heldout is None:
        rng.shuffle(heldout_all)
    verify_zero_overlap(train_all, heldout_all)
    return train_all, heldout_all


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Collect multi-source real Chinese/mixed corpora.")
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    parser.add_argument(
        "--extra-input",
        type=Path,
        action="append",
        default=[],
        help="Explicit independent source-tagged JSONL input(s) (e.g. raw GitHub corpus). Must not match output paths.",
    )
    parser.add_argument(
        "--frozen-heldout",
        type=Path,
        default=None,
        help="Optional existing heldout JSONL to keep frozen and exclude from training (must not match output paths).",
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip live V2EX / HuggingFace fetching and only rebuild from --extra-input / --frozen-heldout.",
    )
    parser.add_argument("--train-out", type=Path, required=True, help="Output path for rebuilt training JSONL.")
    parser.add_argument("--heldout-out", type=Path, required=True, help="Output path for rebuilt heldout JSONL.")
    parser.add_argument("--heldout-per-source", type=int, default=200)
    parser.add_argument("--max-per-source", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    input_paths: List[Path] = list(args.extra_input)
    if args.frozen_heldout is not None:
        input_paths.append(args.frozen_heldout)
    validate_io_paths(input_paths, args.train_out, args.heldout_out)

    seen_expected: Set[str] = set()
    seen_raw: Set[str] = set()
    frozen_rows: Optional[List[Dict[str, object]]] = None
    if args.frozen_heldout is not None:
        frozen_rows = load_frozen_heldout(args.frozen_heldout, seen_expected, seen_raw)
        print(f"  [frozen-heldout] locked {len(frozen_rows)} rows from {args.frozen_heldout}", file=sys.stderr)

    by_source: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)

    # 1. Load explicit independent source-tagged inputs (never self-read outputs or rewrite source tags)
    if args.extra_input:
        loaded = load_sourced_rows(args.extra_input, seen_expected, seen_raw)
        for src, rows in sorted(loaded.items()):
            by_source[src].extend(rows)
            print(f"  [{src}] loaded {len(rows)} explicit sourced clauses", file=sys.stderr)

    if not args.skip_fetch:
        encoder = PhraseFirstXiaoheEncoder(args.lexicon_bin)

        # 2. V2EX public JSON API
        print("Fetching V2EX public topics & replies...", file=sys.stderr)
        v2ex_blobs = fetch_v2ex_texts(max_reply_topics=25)
        v2ex_rows = extract_rows_from_blobs(
            v2ex_blobs, "v2ex", encoder, seen_expected, seen_raw, max_per_source=args.max_per_source
        )
        by_source["v2ex"].extend(v2ex_rows)
        print(f"  [v2ex] collected {len(v2ex_rows)} clean clauses from {len(v2ex_blobs)} posts/replies", file=sys.stderr)

        # 3. HuggingFace COIG-CQIA: Zhihu, Douban, SegmentFault
        for src_tag, hf_cfg, max_rows in HF_COIG_SOURCES:
            print(f"Fetching HuggingFace COIG-CQIA/{hf_cfg} (up to {max_rows} docs)...", file=sys.stderr)
            blobs = fetch_hf_coig_texts(hf_cfg, max_rows=max_rows)
            rows = extract_rows_from_blobs(
                blobs, src_tag, encoder, seen_expected, seen_raw, max_per_source=args.max_per_source
            )
            by_source[src_tag].extend(rows)
            print(f"  [{src_tag}] collected {len(rows)} clean clauses from {len(blobs)} docs", file=sys.stderr)

    print("\nMulti-source breakdown:", file=sys.stderr)
    train_all, heldout_all = build_splits(
        dict(by_source),
        heldout_per_source=args.heldout_per_source,
        seed=args.seed,
        frozen_heldout=frozen_rows,
    )

    args.train_out.parent.mkdir(parents=True, exist_ok=True)
    args.heldout_out.parent.mkdir(parents=True, exist_ok=True)
    with args.train_out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(train_all, 1):
            out = {"id": f"ms_tr_{idx:05d}", **row}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    with args.heldout_out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(heldout_all, 1):
            out = {"id": f"ms_ho_{idx:04d}", **row}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(
        f"\nWrote {len(train_all)} train -> {args.train_out}\n"
        f"Wrote {len(heldout_all)} heldout -> {args.heldout_out}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
