"""Fresh Milestone holdout builder with dedup & sealed audit discipline.

Implements `docs/EVALUATION_DESIGN.md` §5.1–§5.2:
  - Strict date window filtering: `date > max(last_milestone_date, model_train_cutoff_date)`.
  - Stratified quota sampling across domains (`tech`, `community`, `news_wiki`, `non_it`)
    and sources within each domain.
  - Approximate n-gram Jaccard deduplication against training, dev/archive pools,
    and lexicon/hotwords on BOTH normalized text AND `raw_code`.
  - Sealed discipline: never prints sentence text; writes companion manifest JSON
    with counts/date range/dedup stats/SHA-256 and logs every generation/access/audit
    event to `holdout_access.jsonl`.
  - Deterministic 100-clause `audit_sample.jsonl` export for manual `raw_code`/`segments` QA.

Pure Python standard library only.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .dataset import load_jsonl, normalize_text

DEFAULT_DOMAIN_QUOTAS: Dict[str, int] = {
    "tech": 900,
    "community": 900,
    "news_wiki": 600,
    "non_it": 600,
}

DEFAULT_TEXT_NGRAM_N = 4
DEFAULT_CODE_NGRAM_N = 5
DEFAULT_TEXT_THRESHOLD = 0.70
DEFAULT_CODE_THRESHOLD = 0.75
DEFAULT_AUDIT_SAMPLE_SIZE = 100


def parse_iso_date(value: Optional[str]) -> Optional[date]:
    """Parse `YYYY-MM-DD` or ISO-8601 datetime strings into a calendar `date`."""
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.date()
    except ValueError:
        return None


def effective_cutoff_date(last_milestone_date: str, model_train_cutoff_date: str) -> date:
    """Return `max(last_milestone_date, model_train_cutoff_date)`."""
    d_last = parse_iso_date(last_milestone_date)
    d_train = parse_iso_date(model_train_cutoff_date)
    if d_last is None:
        raise ValueError(f"Invalid last_milestone_date: {last_milestone_date!r}")
    if d_train is None:
        raise ValueError(f"Invalid model_train_cutoff_date: {model_train_cutoff_date!r}")
    return max(d_last, d_train)


def _normalize_code(raw_code: str) -> str:
    return "".join(ch for ch in raw_code.casefold() if not ch.isspace())


def char_ngrams(text: str, n: int) -> FrozenSet[str]:
    """Return character n-gram shingles; for strings shorter than `n`, return `{text}`."""
    if not text:
        return frozenset()
    if n <= 1:
        return frozenset(text)
    if len(text) < n:
        return frozenset((text,))
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard_similarity(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a) + len(b) - inter)


class NGramDedupIndex:
    """Inverted shingle index for exact + approximate Jaccard dedup on text & raw_code."""

    def __init__(
        self,
        *,
        text_ngram_n: int = DEFAULT_TEXT_NGRAM_N,
        code_ngram_n: int = DEFAULT_CODE_NGRAM_N,
        text_threshold: float = DEFAULT_TEXT_THRESHOLD,
        code_threshold: float = DEFAULT_CODE_THRESHOLD,
    ) -> None:
        self.text_ngram_n = text_ngram_n
        self.code_ngram_n = code_ngram_n
        self.text_threshold = text_threshold
        self.code_threshold = code_threshold

        self._exact_texts: Set[str] = set()
        self._exact_codes: Set[str] = set()
        self._text_shingles: List[FrozenSet[str]] = []
        self._code_shingles: List[FrozenSet[str]] = []
        self._text_inv: Dict[str, List[int]] = defaultdict(list)
        self._code_inv: Dict[str, List[int]] = defaultdict(list)

    def add(self, text: Optional[str] = None, raw_code: Optional[str] = None) -> None:
        if text:
            nt = normalize_text(text)
            if nt and nt not in self._exact_texts:
                self._exact_texts.add(nt)
                sh = char_ngrams(nt, self.text_ngram_n)
                if sh:
                    idx = len(self._text_shingles)
                    self._text_shingles.append(sh)
                    for g in sh:
                        self._text_inv[g].append(idx)
        if raw_code:
            nc = _normalize_code(raw_code)
            if nc and nc not in self._exact_codes:
                self._exact_codes.add(nc)
                sh = char_ngrams(nc, self.code_ngram_n)
                if sh:
                    idx = len(self._code_shingles)
                    self._code_shingles.append(sh)
                    for g in sh:
                        self._code_inv[g].append(idx)

    def _check_space(
        self,
        norm_val: str,
        exact_set: Set[str],
        shingles_list: List[FrozenSet[str]],
        inv_index: Dict[str, List[int]],
        n: int,
        threshold: float,
        label: str,
    ) -> Optional[str]:
        if not norm_val:
            return None
        if norm_val in exact_set:
            return f"exact_{label}"
        query = char_ngrams(norm_val, n)
        if not query or threshold > 1.0:
            return None
        # Compute candidate overlap counts via inverted index.
        overlap: Counter = Counter()
        for g in query:
            posting = inv_index.get(g)
            if posting:
                for doc_idx in posting:
                    overlap[doc_idx] += 1
        q_len = len(query)
        for doc_idx, inter in overlap.items():
            target = shingles_list[doc_idx]
            # Fast upper bound check before division.
            denom = q_len + len(target) - inter
            if denom > 0 and (inter / float(denom)) >= threshold:
                return f"ngram_{label}"
        return None

    def match_reason(self, text: str, raw_code: str) -> Optional[str]:
        nt = normalize_text(text)
        reason = self._check_space(
            nt,
            self._exact_texts,
            self._text_shingles,
            self._text_inv,
            self.text_ngram_n,
            self.text_threshold,
            "text",
        )
        if reason is not None:
            return reason
        nc = _normalize_code(raw_code)
        return self._check_space(
            nc,
            self._exact_codes,
            self._code_shingles,
            self._code_inv,
            self.code_ngram_n,
            self.code_threshold,
            "raw_code",
        )

    def add_jsonl_pool(self, path: Path) -> int:
        """Index texts & raw codes from legacy flat JSONL or document JSONL."""
        if not path.is_file():
            return 0
        count = 0
        for row in load_jsonl(path):
            if "clauses" in row and isinstance(row["clauses"], list):
                for c in row["clauses"]:
                    if isinstance(c, dict):
                        self.add(c.get("expected"), c.get("raw_code"))
                        count += 1
            elif "sentences" in row and isinstance(row["sentences"], list):
                for s in row["sentences"]:
                    if isinstance(s, dict):
                        self.add(s.get("expected"), s.get("raw_code"))
                        count += 1
            else:
                self.add(row.get("expected"), row.get("raw_code"))
                count += 1
        return count

    def add_terms_file(self, path: Path) -> int:
        """Index plain-text or YAML/TSV hotword/lexicon terms (first column if TSV)."""
        if not path.is_file():
            return 0
        count = 0
        for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("- "):
                line = line[2:].strip().strip("'\"")
            term = line.split("\t", 1)[0].strip()
            # Only index meaningful multi-char terms to avoid short-string false collisions.
            if len(normalize_text(term)) >= 4:
                self.add(text=term, raw_code=None)
                count += 1
        return count


def normalize_candidate_doc(raw: Dict[str, Any], index: int) -> Optional[Dict[str, Any]]:
    """Normalize a raw candidate dict (single-clause or doc) into the document schema."""
    domain = str(raw.get("domain") or "non_it").strip() or "non_it"
    source = str(raw.get("source") or "unknown").strip() or "unknown"
    dt = parse_iso_date(raw.get("date"))
    date_str = dt.isoformat() if dt is not None else ""
    app_prior = str(raw.get("app_prior") or "balanced").strip() or "balanced"
    preceding = str(raw.get("preceding_context") or raw.get("context") or "")
    setup = dict(raw.get("setup") or {})
    doc_id = str(raw.get("doc_id") or raw.get("id") or f"mh_{domain}_{source}_{index:05d}")

    clauses_in: List[Dict[str, Any]]
    if "clauses" in raw and isinstance(raw["clauses"], list):
        clauses_in = raw["clauses"]
    else:
        clauses_in = [raw]

    clauses: List[Dict[str, Any]] = []
    for c in clauses_in:
        expected = str(c.get("expected") or "").strip()
        raw_code = str(c.get("raw_code") or "").strip()
        if not expected or not raw_code:
            return None
        segs = c.get("segments")
        if isinstance(segs, list):
            segments: Optional[List[str]] = [str(s) for s in segs]
        else:
            segments = None
        accept = [str(a) for a in (c.get("accept") or [])]
        clauses.append(
            {
                "expected": expected,
                "segments": segments,
                "raw_code": raw_code,
                "accept": accept,
                "category": str(c.get("category") or domain),
            }
        )
    if not clauses:
        return None

    return {
        "doc_id": doc_id,
        "origin_dataset": str(raw.get("origin_dataset") or f"fresh_{source}"),
        "slice": str(raw.get("slice") or domain),
        "domain": domain,
        "source": source,
        "date": date_str,
        "app_prior": app_prior,
        "preceding_context": preceding,
        "setup": setup,
        "clauses": clauses,
    }


def filter_by_date_window(
    docs: Sequence[Dict[str, Any]],
    *,
    cutoff: date,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Keep only documents whose calendar date is strictly newer than `cutoff`."""
    kept: List[Dict[str, Any]] = []
    dropped_missing = 0
    dropped_before = 0
    for d in docs:
        dt = parse_iso_date(d.get("date"))
        if dt is None:
            dropped_missing += 1
            continue
        if dt <= cutoff:
            dropped_before += 1
            continue
        kept.append(d)
    return kept, {
        "dropped_missing_date": dropped_missing,
        "dropped_before_or_on_cutoff": dropped_before,
        "kept_after_date_filter": len(kept),
    }


def _largest_remainder_alloc(budget: int, sizes: Dict[str, int]) -> Dict[str, int]:
    total = sum(sizes.values())
    if total == 0 or budget <= 0:
        return {k: 0 for k in sizes}
    if budget >= total:
        return dict(sizes)
    alloc: Dict[str, int] = {}
    rems: List[Tuple[float, str]] = []
    for k in sorted(sizes):
        exact = budget * sizes[k] / float(total)
        alloc[k] = min(int(exact), sizes[k])
        rems.append((exact - int(exact), k))
    left = budget - sum(alloc.values())
    for _, k in sorted(rems, key=lambda x: (-x[0], x[1])):
        if left <= 0:
            break
        if alloc[k] < sizes[k]:
            alloc[k] += 1
            left -= 1
    return alloc


def stratified_sample_by_domain(
    docs: Sequence[Dict[str, Any]],
    domain_quotas: Dict[str, int],
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, int]]]:
    """Deterministically sample whole documents per domain, balanced across sources."""
    by_domain: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for d in docs:
        by_domain[d["domain"]][d["source"]].append(d)

    selected: List[Dict[str, Any]] = []
    report: Dict[str, Dict[str, int]] = {}
    for domain in sorted(domain_quotas):
        quota = int(domain_quotas[domain])
        sources = by_domain.get(domain, {})
        if quota <= 0 or not sources:
            report[domain] = {"quota": quota, "available_clauses": 0, "selected_clauses": 0}
            continue
        sizes = {src: sum(len(d["clauses"]) for d in items) for src, items in sources.items()}
        alloc = _largest_remainder_alloc(quota, sizes)
        dom_picked: List[Dict[str, Any]] = []
        used_dom = 0
        for src in sorted(sources):
            rng = random.Random(f"{seed}:{domain}:{src}")
            order = sorted(sources[src], key=lambda d: d["doc_id"])
            rng.shuffle(order)
            used_src = 0
            target_src = alloc[src]
            for d in order:
                if used_src >= target_src:
                    break
                dom_picked.append(d)
                used_src += len(d["clauses"])
            used_dom += used_src
        selected.extend(dom_picked)
        report[domain] = {
            "quota": quota,
            "available_clauses": sum(sizes.values()),
            "selected_clauses": used_dom,
        }
    selected.sort(key=lambda d: d["doc_id"])
    return selected, report


def append_access_log(log_path: Path, event: str, **details: Any) -> Dict[str, Any]:
    """Append a text-free sealed audit record to `holdout_access.jsonl`."""
    entry: Dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "event": event,
        **details,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def record_holdout_access(
    access_log_path: Path,
    *,
    holdout_sha256: str,
    purpose: str,
    actor: str = "mixed_eval",
) -> Dict[str, Any]:
    return append_access_log(
        access_log_path,
        "holdout_accessed",
        holdout_sha256=holdout_sha256,
        purpose=purpose,
        actor=actor,
    )


def export_audit_sample(
    docs: Sequence[Dict[str, Any]],
    audit_out_path: Path,
    *,
    sample_size: int = DEFAULT_AUDIT_SAMPLE_SIZE,
    seed: int = 0,
    access_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export a deterministic clause sample for manual `raw_code`/`segments` verification."""
    all_clauses: List[Dict[str, Any]] = []
    for d in docs:
        for idx, c in enumerate(d["clauses"]):
            all_clauses.append(
                {
                    "doc_id": d["doc_id"],
                    "clause_index": idx,
                    "domain": d["domain"],
                    "source": d["source"],
                    "date": d["date"],
                    "expected": c["expected"],
                    "segments": c["segments"],
                    "raw_code": c["raw_code"],
                    "accept": c["accept"],
                }
            )
    rng = random.Random(f"audit:{seed}")
    order = sorted(all_clauses, key=lambda r: (r["doc_id"], r["clause_index"]))
    rng.shuffle(order)
    picked = order[: max(0, min(sample_size, len(order)))]
    picked.sort(key=lambda r: (r["doc_id"], r["clause_index"]))

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in picked)
    audit_out_path.parent.mkdir(parents=True, exist_ok=True)
    audit_out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    meta = {
        "path": str(audit_out_path),
        "clauses": len(picked),
        "sha256": digest,
        "seed": seed,
    }
    if access_log_path is not None:
        append_access_log(
            access_log_path,
            "audit_sample_exported",
            audit_sha256=digest,
            clauses=len(picked),
            seed=seed,
        )
    return meta


def build_fresh_holdout(
    candidates: Iterable[Dict[str, Any]],
    *,
    out_path: Path,
    manifest_path: Path,
    access_log_path: Path,
    last_milestone_date: str,
    model_train_cutoff_date: str,
    domain_quotas: Optional[Dict[str, int]] = None,
    exclusion_jsonl_paths: Sequence[Path] = (),
    hotword_paths: Sequence[Path] = (),
    text_ngram_n: int = DEFAULT_TEXT_NGRAM_N,
    code_ngram_n: int = DEFAULT_CODE_NGRAM_N,
    text_threshold: float = DEFAULT_TEXT_THRESHOLD,
    code_threshold: float = DEFAULT_CODE_THRESHOLD,
    seed: int = 20261220,
    audit_sample_path: Optional[Path] = None,
    audit_sample_size: int = DEFAULT_AUDIT_SAMPLE_SIZE,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a fresh sealed Milestone holdout JSONL + manifest + access log entry.

    Never prints any sentence text.
    """
    quotas = dict(domain_quotas or DEFAULT_DOMAIN_QUOTAS)
    cutoff = effective_cutoff_date(last_milestone_date, model_train_cutoff_date)

    normalized: List[Dict[str, Any]] = []
    dropped_invalid = 0
    for idx, raw in enumerate(candidates):
        doc = normalize_candidate_doc(raw, idx)
        if doc is None:
            dropped_invalid += 1
            continue
        normalized.append(doc)

    date_kept, date_stats = filter_by_date_window(normalized, cutoff=cutoff)

    dedup = NGramDedupIndex(
        text_ngram_n=text_ngram_n,
        code_ngram_n=code_ngram_n,
        text_threshold=text_threshold,
        code_threshold=code_threshold,
    )
    pool_entries_indexed = 0
    for p in exclusion_jsonl_paths:
        pool_entries_indexed += dedup.add_jsonl_pool(p)
    hotword_terms_indexed = 0
    for p in hotword_paths:
        hotword_terms_indexed += dedup.add_terms_file(p)

    deduped: List[Dict[str, Any]] = []
    dedup_drops: Counter = Counter()
    # Sort deterministically by doc_id before internal dedup so results are reproducible.
    for doc in sorted(date_kept, key=lambda d: d["doc_id"]):
        drop_reason: Optional[str] = None
        for clause in doc["clauses"]:
            reason = dedup.match_reason(clause["expected"], clause["raw_code"])
            if reason is not None:
                drop_reason = reason
                break
        if drop_reason is not None:
            dedup_drops[drop_reason] += 1
            continue
        for clause in doc["clauses"]:
            dedup.add(clause["expected"], clause["raw_code"])
        deduped.append(doc)

    selected, quota_report = stratified_sample_by_domain(deduped, quotas, seed=seed)

    payload = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    by_domain: Counter = Counter()
    by_source: Counter = Counter()
    dates: List[str] = []
    for d in selected:
        n_cl = len(d["clauses"])
        by_domain[d["domain"]] += n_cl
        by_source[d["source"]] += n_cl
        if d.get("date"):
            dates.append(d["date"])

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed": True,
        "seed": seed,
        "holdout_path": str(out_path),
        "sha256": digest,
        "cutoff": {
            "last_milestone_date": parse_iso_date(last_milestone_date).isoformat(),  # type: ignore[union-attr]
            "model_train_cutoff_date": parse_iso_date(model_train_cutoff_date).isoformat(),  # type: ignore[union-attr]
            "effective_cutoff_date": cutoff.isoformat(),
        },
        "date_range": {
            "min": min(dates) if dates else None,
            "max": max(dates) if dates else None,
        },
        "documents": len(selected),
        "clauses": sum(len(d["clauses"]) for d in selected),
        "clauses_by_domain": dict(sorted(by_domain.items())),
        "clauses_by_source": dict(sorted(by_source.items())),
        "quota_report": quota_report,
        "dedup": {
            "text_ngram_n": text_ngram_n,
            "code_ngram_n": code_ngram_n,
            "text_threshold": text_threshold,
            "code_threshold": code_threshold,
            "pool_entries_indexed": pool_entries_indexed,
            "hotword_terms_indexed": hotword_terms_indexed,
            "dropped_invalid": dropped_invalid,
            **date_stats,
            "dropped_duplicates": dict(sorted(dedup_drops.items())),
            "dropped_duplicates_total": sum(dedup_drops.values()),
            "candidates_after_dedup": len(deduped),
        },
    }
    if extra_meta:
        manifest["extra_meta"] = extra_meta

    if audit_sample_path is not None:
        manifest["audit_sample"] = export_audit_sample(
            selected,
            audit_sample_path,
            sample_size=audit_sample_size,
            seed=seed,
            access_log_path=access_log_path,
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    append_access_log(
        access_log_path,
        "holdout_generated",
        holdout_sha256=digest,
        documents=manifest["documents"],
        clauses=manifest["clauses"],
        effective_cutoff_date=cutoff.isoformat(),
        clauses_by_domain=manifest["clauses_by_domain"],
        dropped_duplicates_total=manifest["dedup"]["dropped_duplicates_total"],
    )
    return manifest


def collect_github_fresh_candidates(
    repos: Sequence[str],
    encoder: Any,
    *,
    since: str,
    candidate_date: Optional[str] = None,
    pages: int = 2,
    domain: str = "tech",
    source: str = "github_issue",
    fetch_blobs_fn: Optional[Callable[..., List[str]]] = None,
) -> List[Dict[str, Any]]:
    """Optional online adapter wrapping `corpus_fetch.fetch_github_repo_blobs`.

    `since` is treated as an exclusive cutoff (`date > since`): we query GitHub with
    `since + 1 day` because `fetch_github_repo_blobs` filters inclusively (`>=`).
    Because raw text blobs carry no per-item timestamps, each candidate is stamped
    with `candidate_date` when provided or `since + 1 day` otherwise.
    """
    from mixed_ml.collect_github_corpus import clean_markdown_to_clauses
    from mixed_ml.corpus_fetch import fetch_github_repo_blobs

    cutoff_d = parse_iso_date(since)
    if cutoff_d is None:
        raise ValueError(f"Invalid since date: {since!r}")
    fetch_since = (cutoff_d + timedelta(days=1)).isoformat()

    if candidate_date is not None:
        parsed_cd = parse_iso_date(candidate_date)
        if parsed_cd is None:
            raise ValueError(f"Invalid candidate_date: {candidate_date!r}")
        stamped_date = parsed_cd.isoformat()
    else:
        stamped_date = fetch_since

    fetcher = fetch_blobs_fn or fetch_github_repo_blobs
    candidates: List[Dict[str, Any]] = []
    idx = 0
    for repo in repos:
        blobs = fetcher(repo, pages=pages, since=fetch_since)
        for blob in blobs:
            for ctx, clause in clean_markdown_to_clauses(blob):
                raw_code = encoder.encode_clause(clause)
                if not raw_code or len(raw_code) < 6 or len(raw_code) > 36:
                    continue
                idx += 1
                candidates.append(
                    {
                        "doc_id": f"fresh_{source}_{idx:05d}",
                        "domain": domain,
                        "source": source,
                        "date": stamped_date,
                        "app_prior": "code" if domain == "tech" else "balanced",
                        "preceding_context": ctx,
                        "expected": clause,
                        "raw_code": raw_code,
                        "segments": None,
                        "accept": [],
                    }
                )
    return candidates
