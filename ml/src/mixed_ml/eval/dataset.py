"""Document-level evaluation dataset schema and dev / smoke / archive set builder.

Migrates the legacy flat benchmark files in `ml/data/` into the document schema
(see `docs/EVALUATION_DESIGN.md` §5):

    {"doc_id", "origin_dataset", "domain", "source", "app_prior", "preceding_context",
     "setup": {...}, "clauses": [{"expected", "raw_code", "category", "segments", "accept"}]}

Pipeline (deterministic for a fixed seed):
  1. Load legacy datasets in priority order; paragraphs become multi-clause documents,
     every other case becomes a single-clause document.
  2. Deduplicate clauses across datasets by normalized `expected` (higher-priority dataset wins);
     a multi-clause document is dropped if any clause duplicates an earlier one.
  3. Drop documents whose clauses overlap `real_multisource_train.jsonl` (normalized text or raw code).
  4. Stratified sampling by (slice, category) to a clause budget -> dev; smoke is a stratified
     subset of dev; everything else goes to archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable, Sequence
from typing import Any

from .annotations import annotate_clause

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = REPO_ROOT / "ml" / "data"
DEFAULT_OUT_DIR = DATA_DIR / "eval"
DEFAULT_SEED = 20261218
DEFAULT_DEV_CLAUSES = 2000
DEFAULT_SMOKE_CLAUSES = 300

# Legacy datasets merged into the evaluation pool, in dedup priority order (earlier wins).
# `slice` groups datasets for stratification and reporting.
POOL_SOURCES: tuple[tuple[str, str], ...] = (
    ("benchmark_paragraphs.jsonl", "paragraph"),
    ("benchmark_real_pain.jsonl", "real_pain"),
    ("benchmark_cn_hijack_guard.jsonl", "cn_guard"),
    ("benchmark_all.jsonl", "curated"),
    ("benchmark_heldout.jsonl", "curated"),
    ("real_multisource_heldout.jsonl", "wild"),
    ("benchmark_wild_blind.jsonl", "wild"),
    ("benchmark_sealed_ood.jsonl", "ood"),
)
TRAIN_FILE = "real_multisource_train.jsonl"

# Clause budget share per slice in the dev set (remainder after rounding goes to `wild`).
SLICE_SHARES: dict[str, float] = {
    "paragraph": 0.15,
    "real_pain": 0.06,
    "cn_guard": 0.10,
    "curated": 0.09,
    "wild": 0.35,
    "ood": 0.25,
}

SETUP_KEYS = ("topic_history", "prior_user_selection", "hotwords")


def normalize_text(text: str) -> str:
    """Normalization used for dedup / leakage checks: NFKC, casefold, drop whitespace."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass
class Clause:
    expected: str
    raw_code: str
    category: str
    segments: list[str] | None = None
    accept: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "expected": self.expected,
            "raw_code": self.raw_code,
            "category": self.category,
            "segments": self.segments,
            "accept": self.accept,
        }


@dataclass
class Document:
    doc_id: str
    origin_dataset: str
    slice: str
    domain: str
    source: str
    app_prior: str
    preceding_context: str
    clauses: list[Clause]
    setup: dict[str, Any] = field(default_factory=dict)

    @property
    def stratum(self) -> tuple[str, str]:
        # Paragraphs stratify by domain; single-clause docs by clause category.
        key = self.domain if self.slice == "paragraph" else self.clauses[0].category
        return (self.slice, key)

    def to_json(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "origin_dataset": self.origin_dataset,
            "slice": self.slice,
            "domain": self.domain,
            "source": self.source,
            "app_prior": self.app_prior,
            "preceding_context": self.preceding_context,
            "setup": self.setup,
            "clauses": [c.to_json() for c in self.clauses],
        }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def legacy_rows_to_documents(
    rows: Iterable[dict[str, Any]],
    dataset: str,
    slice_name: str,
    *,
    default_domain: str = "",
    default_source: str = "",
    default_category: str = "uncategorized",
    id_prefix: str | None = None,
    id_width: int = 5,
    prefix_doc_id_with_stem: bool = True,
    include_setup: bool = True,
) -> list[Document]:
    stem = dataset.removesuffix(".jsonl")
    docs: list[Document] = []
    seen_ids: Counter = Counter()
    for idx, row in enumerate(rows, 1):
        if "sentences" in row:
            clauses = []
            running_ctx = ""
            for s in row["sentences"]:
                segs, acc = annotate_clause(
                    s["expected"],
                    s["raw_code"],
                    preceding_context=running_ctx,
                    existing_segments=s.get("segments"),
                    existing_accept=s.get("accept"),
                )
                clauses.append(
                    Clause(
                        expected=s["expected"],
                        raw_code=s["raw_code"],
                        category=s.get("category") or "paragraph",
                        segments=segs,
                        accept=acc,
                    )
                )
                running_ctx += s["expected"]
            context = ""
        else:
            context = row.get("context") or ""
            segs, acc = annotate_clause(
                row["expected"],
                row["raw_code"],
                preceding_context=context,
                existing_segments=row.get("segments"),
                existing_accept=row.get("accept"),
            )
            clauses = [
                Clause(
                    expected=row["expected"],
                    raw_code=row["raw_code"],
                    category=row.get("category") or default_category,
                    segments=segs,
                    accept=acc,
                )
            ]
        setup = {k: row[k] for k in SETUP_KEYS if row.get(k)} if include_setup else {}
        if prefix_doc_id_with_stem:
            base_id = f"{stem}:{row['id']}"
        else:
            base_id = str(row.get("id") or f"{id_prefix or stem}_{idx:0{id_width}d}")
        seen_ids[base_id] += 1
        doc_id = base_id if seen_ids[base_id] == 1 else f"{base_id}#{seen_ids[base_id]}"
        docs.append(Document(
            doc_id=doc_id,
            origin_dataset=dataset,
            slice=slice_name,
            domain=row.get("domain") or default_domain,
            source=row.get("source") or default_source,
            app_prior=row.get("app_prior") or "balanced",
            preceding_context=context,
            clauses=clauses,
            setup=setup,
        ))
    return docs


@dataclass
class PoolStats:
    loaded_docs: int = 0
    dropped_duplicate_docs: int = 0
    dropped_train_overlap_docs: int = 0
    dropped_empty_docs: int = 0


def build_pool(
    sources: Sequence[tuple[str, Sequence[Document]]],
    train_rows: Iterable[dict[str, Any]],
) -> tuple[list[Document], PoolStats]:
    """Merge documents in priority order, removing cross-dataset duplicates and train overlap."""
    train_texts = set()
    train_codes = set()
    for r in train_rows:
        train_texts.add(normalize_text(r["expected"]))
        train_codes.add(r["raw_code"].lower())

    stats = PoolStats()
    seen: set = set()
    pool: list[Document] = []
    for _, docs in sources:
        for doc in docs:
            stats.loaded_docs += 1
            if not doc.clauses or any(not c.expected or not c.raw_code for c in doc.clauses):
                stats.dropped_empty_docs += 1
                continue
            keys = [normalize_text(c.expected) for c in doc.clauses]
            if any(k in seen for k in keys):
                stats.dropped_duplicate_docs += 1
                continue
            if any(k in train_texts or c.raw_code.lower() in train_codes for k, c in zip(keys, doc.clauses)):
                stats.dropped_train_overlap_docs += 1
                continue
            seen.update(keys)
            pool.append(doc)
    return pool, stats


def largest_remainder_alloc(budget: int, sizes: dict[Any, int]) -> dict[Any, int]:
    """Largest-remainder proportional allocation of `budget` over strata, capped by stratum size."""
    total = sum(sizes.values())
    if total == 0 or budget <= 0:
        return {k: 0 for k in sizes}
    if budget >= total:
        return dict(sizes)
    alloc: dict[Any, int] = {}
    remainders: list[tuple[float, Any]] = []
    for k in sorted(sizes):
        exact = budget * sizes[k] / total
        alloc[k] = min(int(exact), sizes[k])
        remainders.append((exact - int(exact), k))
    left = budget - sum(alloc.values())
    for _, k in sorted(remainders, key=lambda x: (-x[0], str(x[1]))):
        if left <= 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            left -= 1
    return alloc


_allocate = largest_remainder_alloc


def _sample_docs(docs: list[Document], clause_budget: int, rng: random.Random) -> list[Document]:
    """Sample whole documents until the clause budget is met (documents are never split)."""
    order = sorted(docs, key=lambda d: d.doc_id)
    rng.shuffle(order)
    picked: list[Document] = []
    used = 0
    for doc in order:
        if used >= clause_budget:
            break
        picked.append(doc)
        used += len(doc.clauses)
    return picked


def stratified_select(
    pool: Sequence[Document],
    clause_budget: int,
    seed: int,
    slice_shares: dict[str, float] | None = None,
) -> list[Document]:
    """Two-level stratified sample: slice shares, then proportional to clause count per stratum."""
    shares = slice_shares or SLICE_SHARES
    by_slice: dict[str, list[Document]] = defaultdict(list)
    for d in pool:
        by_slice[d.slice].append(d)

    present = {s: shares.get(s, 0.0) for s in by_slice}
    share_total = sum(present.values()) or 1.0
    slice_budget = {s: int(round(clause_budget * w / share_total)) for s, w in present.items()}

    selected: list[Document] = []
    for s in sorted(by_slice):
        strata: dict[tuple[str, str], list[Document]] = defaultdict(list)
        for d in by_slice[s]:
            strata[d.stratum].append(d)
        sizes = {k: sum(len(d.clauses) for d in v) for k, v in strata.items()}
        alloc = largest_remainder_alloc(slice_budget[s], sizes)
        for k in sorted(strata):
            rng = random.Random(f"{seed}:{s}:{k[1]}")
            selected.extend(_sample_docs(strata[k], alloc[k], rng))
    selected.sort(key=lambda d: d.doc_id)
    return selected


def clause_count(docs: Iterable[Document]) -> int:
    return sum(len(d.clauses) for d in docs)


def summarize(docs: Sequence[Document]) -> dict[str, Any]:
    by_slice = Counter()
    by_category = Counter()
    for d in docs:
        by_slice[d.slice] += len(d.clauses)
        for c in d.clauses:
            by_category[c.category] += 1
    return {
        "documents": len(docs),
        "clauses": clause_count(docs),
        "clauses_by_slice": dict(sorted(by_slice.items())),
        "clauses_by_category": dict(sorted(by_category.items())),
    }


def write_jsonl_records(path: Path, records: Iterable[dict[str, Any]]) -> str:
    """Write dictionary records as UTF-8 JSONL (creating parent dirs) and return SHA-256 hex digest."""
    payload = "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, docs: Sequence[Document]) -> str:
    return write_jsonl_records(path, (d.to_json() for d in docs))


def ensure_replay_docs_jsonl(
    dataset_path: Path,
    out_path: Path,
    *,
    slice_name: str,
    domain: str = "",
    source: str = "",
    default_category: str = "uncategorized",
    id_prefix: str = "doc",
    id_width: int = 5,
    include_setup: bool = False,
) -> Path:
    """Ensure `dataset_path` is in document JSONL format for `mixed-bench --mode replay`.

    Returns `dataset_path` unchanged if it does not exist, is empty, or already uses the
    document schema (`clauses` present). Otherwise converts flat rows into replay documents
    and writes them to `out_path`.
    """
    if not dataset_path.is_file():
        return dataset_path
    rows = load_jsonl(dataset_path)
    if not rows or "clauses" in rows[0]:
        return dataset_path
    docs = legacy_rows_to_documents(
        rows,
        dataset_path.name,
        slice_name,
        default_domain=domain,
        default_source=source,
        default_category=default_category,
        id_prefix=id_prefix,
        id_width=id_width,
        prefix_doc_id_with_stem=False,
        include_setup=include_setup,
    )
    write_jsonl(out_path, docs)
    return out_path


def build_sets(
    data_dir: Path = DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
    dev_clauses: int = DEFAULT_DEV_CLAUSES,
    smoke_clauses: int = DEFAULT_SMOKE_CLAUSES,
) -> dict[str, Any]:
    sources = []
    source_hashes = {}
    for name, slice_name in POOL_SOURCES:
        path = data_dir / name
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.append((name, legacy_rows_to_documents(load_jsonl(path), name, slice_name)))
    train_path = data_dir / TRAIN_FILE
    source_hashes[TRAIN_FILE] = hashlib.sha256(train_path.read_bytes()).hexdigest()

    pool, stats = build_pool(sources, load_jsonl(train_path))
    dev = stratified_select(pool, dev_clauses, seed)
    smoke = stratified_select(dev, smoke_clauses, seed + 1)
    dev_ids = {d.doc_id for d in dev}
    archive = [d for d in pool if d.doc_id not in dev_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "source_sha256": source_hashes,
        "pool_stats": stats.__dict__,
        "sets": {},
    }
    for name, docs in (("dev", dev), ("smoke", smoke), ("archive", archive)):
        digest = write_jsonl(out_dir / f"{name}.jsonl", docs)
        manifest["sets"][name] = {"sha256": digest, **summarize(docs)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build dev / smoke / archive evaluation document sets from legacy benchmarks.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dev-clauses", type=int, default=DEFAULT_DEV_CLAUSES)
    parser.add_argument("--smoke-clauses", type=int, default=DEFAULT_SMOKE_CLAUSES)
    args = parser.parse_args(argv)
    manifest = build_sets(args.data_dir, args.out_dir, args.seed, args.dev_clauses, args.smoke_clauses)
    print(json.dumps({"pool_stats": manifest["pool_stats"], **{k: {kk: v[kk] for kk in ("documents", "clauses", "clauses_by_slice")} for k, v in manifest["sets"].items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
