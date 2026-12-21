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

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .dataset import REPO_ROOT, largest_remainder_alloc, load_jsonl, normalize_text

DEFAULT_DOMAIN_QUOTAS: dict[str, int] = {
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
DEFAULT_MIN_QUOTA_RATIO = 1.0
DEFAULT_SEED = 20261220

MIN_RAW_CODE_LEN = 2
MAX_RAW_CODE_LEN = 128
VALID_RAW_CODE_RE = re.compile(r"^[a-z0-9._-]+$")

DEFAULT_USER_AGENT = "MixedInputHoldoutBuilder/1.0 (+https://github.com/ayanami-desu/mixed-input)"
DEFAULT_NON_IT_V2EX_NODES: tuple[str, ...] = (
    "life",
    "reading",
    "movie",
    "music",
    "travel",
    "food",
    "pet",
    "photography",
    "fit",
    "coffee",
)
DEFAULT_EXCLUSION_JSONL_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "ml" / "data" / "real_multisource_train.jsonl",
    REPO_ROOT / "ml" / "data" / "eval" / "dev.jsonl",
    REPO_ROOT / "ml" / "data" / "eval" / "smoke.jsonl",
    REPO_ROOT / "ml" / "data" / "eval" / "archive.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl",
)
DEFAULT_HOTWORD_PATHS: tuple[Path, ...] = (
    REPO_ROOT / "config" / "user_hotwords.example.yaml",
)
DEFAULT_HOLDOUT_DIR = REPO_ROOT / "ml" / "artifacts" / "eval" / "holdout"


class HoldoutQuotaError(ValueError):
    """Raised when one or more domain quotas are not satisfied under strict quota mode."""

    def __init__(
        self,
        quota_report: dict[str, dict[str, Any]],
        shortfalls: dict[str, dict[str, Any]],
        *,
        min_quota_ratio: float = DEFAULT_MIN_QUOTA_RATIO,
    ) -> None:
        self.quota_report = quota_report
        self.shortfalls = shortfalls
        self.min_quota_ratio = min_quota_ratio
        details = ", ".join(
            f"{dom}(selected={info['selected_clauses']}/{info['quota']}, "
            f"available={info['available_clauses']}, shortfall={info['shortfall']}, "
            f"coverage={info['coverage_ratio']:.1%})"
            for dom, info in sorted(shortfalls.items())
        )
        super().__init__(
            f"Holdout domain quota check failed (min_quota_ratio={min_quota_ratio:.2f}): {details}"
        )


def is_valid_raw_code(raw_code: str) -> bool:
    """Validate that `raw_code` contains only lowercase shuangpin/ASCII encoding chars within length bounds."""
    return (
        MIN_RAW_CODE_LEN <= len(raw_code) <= MAX_RAW_CODE_LEN
        and VALID_RAW_CODE_RE.fullmatch(raw_code) is not None
    )


def _strip_yaml_comment(line: str) -> str:
    """Strip trailing `# ...` YAML comments outside single/double quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _unquote_yaml_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            return str(decoded).strip()
        except json.JSONDecodeError:
            return s[1:-1].strip()
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'").strip()
    return s


def _parse_yaml_flow_list(raw: str) -> list[str]:
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return []
    inner = s[1:-1].strip()
    if not inner:
        return []
    # Fast path for JSON-compatible flow lists like ["pytorch", "torch"].
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except json.JSONDecodeError:
        pass
    # Fallback quote-aware splitter for single-quoted or unquoted YAML flow sequences.
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            val = _unquote_yaml_scalar("".join(buf))
            if val:
                items.append(val)
            buf = []
        else:
            buf.append(ch)
    tail = _unquote_yaml_scalar("".join(buf))
    if tail:
        items.append(tail)
    return items


_YAML_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:\s*(.*)$")


def _looks_like_yaml_terms(lines: Sequence[str]) -> bool:
    for raw_line in lines:
        cleaned = _strip_yaml_comment(raw_line).strip()
        if not cleaned or cleaned in ("---", "..."):
            continue
        if cleaned == "hotwords:":
            return True
        if cleaned.startswith("- "):
            rest = cleaned[2:].strip()
            m = _YAML_KEY_RE.match(rest)
            if m and m.group(1).lower() in ("text", "aliases", "weight", "term"):
                return True
        else:
            m = _YAML_KEY_RE.match(cleaned)
            if m and m.group(1).lower() in ("hotwords", "text", "aliases", "weight"):
                return True
    return False


def parse_terms_content(content: str, *, is_yaml: bool = False) -> list[str]:
    """Parse hotword/lexicon terms from YAML (`hotwords:` objects or list), plain text, or TSV."""
    lines = content.splitlines()
    yaml_mode = is_yaml or _looks_like_yaml_terms(lines)
    terms: list[str] = []

    if yaml_mode:
        in_aliases_block = False
        aliases_indent = -1
        for raw_line in lines:
            no_comment = _strip_yaml_comment(raw_line)
            if not no_comment.strip():
                continue
            indent = len(no_comment) - len(no_comment.lstrip(" "))
            stripped = no_comment.strip()
            if stripped in ("---", "..."):
                in_aliases_block = False
                continue

            if in_aliases_block and indent <= aliases_indent and not stripped.startswith("- "):
                in_aliases_block = False

            if stripped.startswith("- "):
                item_body = stripped[2:].strip()
                m = _YAML_KEY_RE.match(item_body)
                if m:
                    in_aliases_block = False
                    key = m.group(1).lower()
                    val = m.group(2).strip()
                    if key in ("text", "term"):
                        term = _unquote_yaml_scalar(val)
                        if term:
                            terms.append(term)
                    elif key == "aliases":
                        if val.startswith("["):
                            terms.extend(_parse_yaml_flow_list(val))
                        elif not val:
                            in_aliases_block = True
                            aliases_indent = indent
                        else:
                            term = _unquote_yaml_scalar(val)
                            if term:
                                terms.append(term)
                    continue
                # Bare list entry (`- PyTorch` or block alias `- "torch"`).
                term = _unquote_yaml_scalar(item_body)
                if term:
                    terms.append(term)
                continue

            m = _YAML_KEY_RE.match(stripped)
            if m:
                key = m.group(1).lower()
                val = m.group(2).strip()
                in_aliases_block = False
                if key in ("text", "term"):
                    term = _unquote_yaml_scalar(val)
                    if term:
                        terms.append(term)
                elif key == "aliases":
                    if val.startswith("["):
                        terms.extend(_parse_yaml_flow_list(val))
                    elif not val:
                        in_aliases_block = True
                        aliases_indent = indent
                    else:
                        term = _unquote_yaml_scalar(val)
                        if term:
                            terms.append(term)
                # Ignore `hotwords:`, `weight:`, and any other metadata keys.
                continue

            # Plain scalar line inside a YAML file (defensive fallback)
            term = _unquote_yaml_scalar(stripped)
            if term:
                terms.append(term)
        return terms

    # Plain-text or TSV mode (first column when tab-separated).
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("- "):
            line = _unquote_yaml_scalar(line[2:])
        term = _unquote_yaml_scalar(line.split("\t", 1)[0])
        if term:
            terms.append(term)
    return terms


def parse_iso_date(value: str | None) -> date | None:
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


def char_ngrams(text: str, n: int) -> frozenset[str]:
    """Return character n-gram shingles; for strings shorter than `n`, return `{text}`."""
    if not text:
        return frozenset()
    if n <= 1:
        return frozenset(text)
    if len(text) < n:
        return frozenset((text,))
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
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

        self._exact_texts: set[str] = set()
        self._exact_codes: set[str] = set()
        self._text_shingles: list[frozenset[str]] = []
        self._code_shingles: list[frozenset[str]] = []
        self._text_inv: dict[str, list[int]] = defaultdict(list)
        self._code_inv: dict[str, list[int]] = defaultdict(list)

    def add(self, text: str | None = None, raw_code: str | None = None) -> None:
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
        exact_set: set[str],
        shingles_list: list[frozenset[str]],
        inv_index: dict[str, list[int]],
        n: int,
        threshold: float,
        label: str,
    ) -> str | None:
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

    def match_reason(self, text: str, raw_code: str) -> str | None:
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
        """Index plain-text, TSV (first column), or YAML hotword/lexicon terms."""
        if not path.is_file():
            return 0
        content = path.read_text(encoding="utf-8", errors="ignore")
        is_yaml = path.suffix.lower() in {".yaml", ".yml"}
        before = len(self._exact_texts)
        for term in parse_terms_content(content, is_yaml=is_yaml):
            # Only index meaningful multi-char terms to avoid short-string false collisions.
            if len(normalize_text(term)) >= 4:
                self.add(text=term, raw_code=None)
        return len(self._exact_texts) - before


def normalize_candidate_doc(
    raw: dict[str, Any],
    index: int,
    *,
    require_segments: bool = True,
) -> dict[str, Any] | None:
    """Normalize and validate a raw candidate dict (single-clause or doc) into the document schema."""
    domain = str(raw.get("domain") or "non_it").strip() or "non_it"
    source = str(raw.get("source") or "unknown").strip() or "unknown"
    dt = parse_iso_date(raw.get("date"))
    date_str = dt.isoformat() if dt is not None else ""
    app_prior = str(raw.get("app_prior") or "balanced").strip() or "balanced"
    preceding = str(raw.get("preceding_context") or raw.get("context") or "")
    setup = dict(raw.get("setup") or {})
    doc_id = str(raw.get("doc_id") or raw.get("id") or f"mh_{domain}_{source}_{index:05d}")

    clauses_in: list[dict[str, Any]]
    if "clauses" in raw and isinstance(raw["clauses"], list):
        clauses_in = raw["clauses"]
    else:
        clauses_in = [raw]

    clauses: list[dict[str, Any]] = []
    for c in clauses_in:
        if not isinstance(c, dict):
            return None
        expected = str(c.get("expected") or "").strip()
        raw_code = str(c.get("raw_code") or "").strip()
        if not expected or not is_valid_raw_code(raw_code):
            return None
        segs = c.get("segments")
        if segs is None:
            if require_segments:
                return None
            segments: list[str] | None = None
        elif isinstance(segs, list):
            cleaned_segs = [str(s).strip() for s in segs]
            if not cleaned_segs or any(not s for s in cleaned_segs):
                return None
            if normalize_text("".join(cleaned_segs)) != normalize_text(expected):
                return None
            segments = cleaned_segs
        else:
            return None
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
    docs: Sequence[dict[str, Any]],
    *,
    cutoff: date,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep only documents whose calendar date is strictly newer than `cutoff`."""
    kept: list[dict[str, Any]] = []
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


def evaluate_quota_report(
    quota_report: dict[str, dict[str, Any]],
    *,
    min_quota_ratio: float = DEFAULT_MIN_QUOTA_RATIO,
) -> tuple[bool, dict[str, dict[str, Any]]]:
    """Annotate `quota_report` with shortfall/coverage/satisfied and return `(all_ok, shortfalls)`."""
    if not (0.0 < min_quota_ratio <= 1.0):
        raise ValueError(f"min_quota_ratio must be in (0.0, 1.0], got {min_quota_ratio!r}")
    shortfalls: dict[str, dict[str, Any]] = {}
    for domain, info in quota_report.items():
        quota = int(info["quota"])
        selected = int(info["selected_clauses"])
        available = int(info["available_clauses"])
        if quota <= 0:
            info["shortfall"] = 0
            info["coverage_ratio"] = 1.0
            info["satisfied"] = True
            continue
        shortfall = max(0, quota - selected)
        coverage = round(selected / float(quota), 4)
        min_required = max(1, int(math.ceil(quota * min_quota_ratio - 1e-12)))
        satisfied = selected >= min_required
        info["shortfall"] = shortfall
        info["coverage_ratio"] = coverage
        info["satisfied"] = satisfied
        if not satisfied:
            shortfalls[domain] = {
                "quota": quota,
                "available_clauses": available,
                "selected_clauses": selected,
                "shortfall": shortfall,
                "coverage_ratio": coverage,
                "min_required_clauses": min_required,
            }
    return len(shortfalls) == 0, shortfalls


def stratified_sample_by_domain(
    docs: Sequence[dict[str, Any]],
    domain_quotas: dict[str, int],
    seed: int,
    *,
    min_quota_ratio: float = DEFAULT_MIN_QUOTA_RATIO,
    allow_partial_quotas: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Deterministically sample whole documents per domain, balanced across sources."""
    by_domain: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for d in docs:
        by_domain[d["domain"]][d["source"]].append(d)

    selected: list[dict[str, Any]] = []
    report: dict[str, dict[str, Any]] = {}
    for domain in sorted(domain_quotas):
        quota = int(domain_quotas[domain])
        sources = by_domain.get(domain, {})
        if quota <= 0 or not sources:
            report[domain] = {"quota": quota, "available_clauses": 0, "selected_clauses": 0}
            continue
        sizes = {src: sum(len(d["clauses"]) for d in items) for src, items in sources.items()}
        alloc = largest_remainder_alloc(quota, sizes)
        dom_picked: list[dict[str, Any]] = []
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

    quota_ok, shortfalls = evaluate_quota_report(report, min_quota_ratio=min_quota_ratio)
    if not quota_ok and not allow_partial_quotas:
        raise HoldoutQuotaError(report, shortfalls, min_quota_ratio=min_quota_ratio)

    selected.sort(key=lambda d: d["doc_id"])
    return selected, report


def append_access_log(log_path: Path, event: str, **details: Any) -> dict[str, Any]:
    """Append a text-free sealed audit record to `holdout_access.jsonl`."""
    entry: dict[str, Any] = {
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
) -> dict[str, Any]:
    return append_access_log(
        access_log_path,
        "holdout_accessed",
        holdout_sha256=holdout_sha256,
        purpose=purpose,
        actor=actor,
    )


def export_audit_sample(
    docs: Sequence[dict[str, Any]],
    audit_out_path: Path,
    *,
    sample_size: int = DEFAULT_AUDIT_SAMPLE_SIZE,
    seed: int = 0,
    access_log_path: Path | None = None,
) -> dict[str, Any]:
    """Export a deterministic clause sample for manual `raw_code`/`segments` verification."""
    all_clauses: list[dict[str, Any]] = []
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
    candidates: Iterable[dict[str, Any]],
    *,
    out_path: Path,
    manifest_path: Path,
    access_log_path: Path,
    last_milestone_date: str,
    model_train_cutoff_date: str,
    domain_quotas: dict[str, int] | None = None,
    exclusion_jsonl_paths: Sequence[Path] = (),
    hotword_paths: Sequence[Path] = (),
    text_ngram_n: int = DEFAULT_TEXT_NGRAM_N,
    code_ngram_n: int = DEFAULT_CODE_NGRAM_N,
    text_threshold: float = DEFAULT_TEXT_THRESHOLD,
    code_threshold: float = DEFAULT_CODE_THRESHOLD,
    seed: int = DEFAULT_SEED,
    audit_sample_path: Path | None = None,
    audit_sample_size: int = DEFAULT_AUDIT_SAMPLE_SIZE,
    min_quota_ratio: float = DEFAULT_MIN_QUOTA_RATIO,
    allow_partial_quotas: bool = False,
    require_segments: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fresh sealed Milestone holdout JSONL + manifest + access log entry.

    Never prints any sentence text. Raises `HoldoutQuotaError` before writing any
    output files when positive-quota domains are under-filled unless `allow_partial_quotas=True`.
    """
    quotas = dict(domain_quotas or DEFAULT_DOMAIN_QUOTAS)
    cutoff = effective_cutoff_date(last_milestone_date, model_train_cutoff_date)

    normalized: list[dict[str, Any]] = []
    dropped_invalid = 0
    for idx, raw in enumerate(candidates):
        doc = normalize_candidate_doc(raw, idx, require_segments=require_segments)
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

    deduped: list[dict[str, Any]] = []
    dedup_drops: Counter = Counter()
    # Sort deterministically by doc_id before internal dedup so results are reproducible.
    for doc in sorted(date_kept, key=lambda d: d["doc_id"]):
        drop_reason: str | None = None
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

    selected, quota_report = stratified_sample_by_domain(
        deduped,
        quotas,
        seed=seed,
        min_quota_ratio=min_quota_ratio,
        allow_partial_quotas=allow_partial_quotas,
    )
    quota_satisfied, quota_shortfalls = evaluate_quota_report(
        quota_report,
        min_quota_ratio=min_quota_ratio,
    )

    payload = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    by_domain: Counter = Counter()
    by_source: Counter = Counter()
    dates: list[str] = []
    for d in selected:
        n_cl = len(d["clauses"])
        by_domain[d["domain"]] += n_cl
        by_source[d["source"]] += n_cl
        if d.get("date"):
            dates.append(d["date"])

    manifest: dict[str, Any] = {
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
        "quota_satisfied": quota_satisfied,
        "min_quota_ratio": min_quota_ratio,
        "allow_partial_quotas": allow_partial_quotas,
        "quota_shortfalls": quota_shortfalls,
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
        quota_satisfied=quota_satisfied,
        dropped_duplicates_total=manifest["dedup"]["dropped_duplicates_total"],
    )
    return manifest


_FALLBACK_SEG_RE = re.compile(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]|[^\s]")


def _fallback_segments(clause: str) -> list[str]:
    """Deterministic fallback segmentation when a custom/mock encoder only exposes `encode_clause`."""
    return [m.group(0) for m in _FALLBACK_SEG_RE.finditer(clause) if m.group(0).strip()]


def _encode_clause_and_segments(encoder: Any, clause: str) -> tuple[str, list[str]] | None:
    """Encode a clause into `(raw_code, segments)` using `encode_clause_with_segments` when available."""
    if hasattr(encoder, "encode_clause_with_segments"):
        encoded = encoder.encode_clause_with_segments(clause)
        if encoded is None:
            return None
        raw_code, segments = encoded
        if not raw_code or not segments or not is_valid_raw_code(raw_code):
            return None
        return raw_code, list(segments)
    raw_code = encoder.encode_clause(clause)
    if not raw_code or not is_valid_raw_code(raw_code):
        return None
    segments = _fallback_segments(clause)
    if not segments:
        return None
    return raw_code, segments


def _items_to_fresh_candidates(
    items: Sequence[dict[str, Any]],
    encoder: Any,
    *,
    cutoff_d: date,
    domain: str,
    default_source: str,
    app_prior: str,
    candidate_date: str | None = None,
    id_prefix: str | None = None,
) -> list[dict[str, Any]]:
    """Convert timestamped raw text items into normalized candidate dicts with real per-item dates."""
    from mixed_ml.collect_github_corpus import clean_markdown_to_clauses

    override_date: str | None = None
    if candidate_date is not None:
        parsed_cd = parse_iso_date(candidate_date)
        if parsed_cd is None:
            raise ValueError(f"Invalid candidate_date: {candidate_date!r}")
        override_date = parsed_cd.isoformat()

    candidates: list[dict[str, Any]] = []
    prefix = id_prefix or f"fresh_{default_source}"
    idx = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_date = override_date or item.get("date") or item.get("created_at") or item.get("published_at")
        dt = parse_iso_date(str(raw_date) if raw_date is not None else None)
        if dt is None or dt <= cutoff_d:
            continue
        item_source = str(item.get("source") or default_source).strip() or default_source
        text = str(item.get("text") or item.get("body") or item.get("content") or "")
        title = str(item.get("title") or "")
        blob = f"{title}\n{text}".strip() if title and title not in text else text
        if not blob:
            continue
        for ctx, clause in clean_markdown_to_clauses(blob):
            encoded = _encode_clause_and_segments(encoder, clause)
            if encoded is None:
                continue
            raw_code, segments = encoded
            if len(raw_code) < 6 or len(raw_code) > 36:
                continue
            idx += 1
            candidates.append(
                {
                    "doc_id": f"{prefix}_{idx:05d}",
                    "domain": domain,
                    "source": item_source,
                    "date": dt.isoformat(),
                    "app_prior": app_prior,
                    "preceding_context": ctx,
                    "expected": clause,
                    "raw_code": raw_code,
                    "segments": segments,
                    "accept": [],
                }
            )
    return candidates


def collect_github_fresh_candidates(
    repos: Sequence[str],
    encoder: Any,
    *,
    since: str,
    candidate_date: str | None = None,
    pages: int = 2,
    domain: str = "tech",
    source: str = "github_issue",
    fetch_items_fn: Callable[..., list[dict[str, Any]]] | None = None,
    fetch_blobs_fn: Callable[..., list[Any]] | None = None,
) -> list[dict[str, Any]]:
    """Online adapter for GitHub issues/comments preserving real per-item `created_at` dates.

    `since` is treated as an exclusive cutoff (`date > since`): upstream queries use
    `since + 1 day`. The default fetcher (`corpus_fetch.fetch_github_repo_items`) preserves
    real per-item timestamps and never fabricates dates. Legacy `fetch_blobs_fn` returning
    plain strings remains supported for backward compatibility.
    """
    from mixed_ml.corpus_fetch import fetch_github_repo_items

    cutoff_d = parse_iso_date(since)
    if cutoff_d is None:
        raise ValueError(f"Invalid since date: {since!r}")
    fetch_since = (cutoff_d + timedelta(days=1)).isoformat()

    if candidate_date is not None and parse_iso_date(candidate_date) is None:
        raise ValueError(f"Invalid candidate_date: {candidate_date!r}")

    items: list[dict[str, Any]] = []
    if fetch_blobs_fn is not None and fetch_items_fn is None:
        fallback_date = candidate_date or fetch_since
        for repo in repos:
            blobs = fetch_blobs_fn(repo, pages=pages, since=fetch_since)
            for blob in blobs:
                if isinstance(blob, dict):
                    items.append(blob)
                elif isinstance(blob, str) and blob.strip():
                    items.append({"text": blob, "date": fallback_date, "source": source})
    else:
        fetcher = fetch_items_fn or fetch_github_repo_items
        for repo in repos:
            items.extend(fetcher(repo, pages=pages, since=fetch_since))

    return _items_to_fresh_candidates(
        items,
        encoder,
        cutoff_d=cutoff_d,
        domain=domain,
        default_source=source,
        app_prior="code" if domain == "tech" else "balanced",
        candidate_date=candidate_date,
        id_prefix=f"fresh_{source}",
    )


def collect_v2ex_fresh_candidates(
    nodes: Sequence[str],
    encoder: Any,
    *,
    since: str,
    domain: str = "community",
    source: str = "v2ex",
    user_agent: str = DEFAULT_USER_AGENT,
    max_reply_topics: int = 40,
    min_replies: int = 6,
    fetch_items_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Online adapter for V2EX topics & replies preserving real per-item `created` UTC dates."""
    from mixed_ml.corpus_fetch import fetch_v2ex_items

    cutoff_d = parse_iso_date(since)
    if cutoff_d is None:
        raise ValueError(f"Invalid since date: {since!r}")
    fetch_since = (cutoff_d + timedelta(days=1)).isoformat()

    if fetch_items_fn is not None:
        res = fetch_items_fn(nodes, since=fetch_since)
        items = res[0] if isinstance(res, tuple) else res
    else:
        items, _ = fetch_v2ex_items(
            nodes,
            user_agent=user_agent,
            since=fetch_since,
            max_reply_topics=max_reply_topics,
            min_replies=min_replies,
        )

    return _items_to_fresh_candidates(
        items,
        encoder,
        cutoff_d=cutoff_d,
        domain=domain,
        default_source=source,
        app_prior="balanced",
        id_prefix=f"fresh_{domain}_{source}",
    )


def load_local_dated_candidates(
    path: Path,
    *,
    domain: str,
    source: str | None = None,
    encoder: Any | None = None,
    since: str | None = None,
    app_prior: str | None = None,
) -> list[dict[str, Any]]:
    """Load local dated JSONL candidates (document, flat clause, or raw text blob rows)."""
    if not path.is_file():
        raise FileNotFoundError(f"Local candidate file not found: {path}")

    cutoff_d: date | None = None
    if since is not None:
        cutoff_d = parse_iso_date(since)
        if cutoff_d is None:
            raise ValueError(f"Invalid since date: {since!r}")

    default_source = source or path.stem
    default_prior = app_prior or ("code" if domain == "tech" else "balanced")
    candidates: list[dict[str, Any]] = []
    raw_items: list[dict[str, Any]] = []

    for idx, row in enumerate(load_jsonl(path)):
        if not isinstance(row, dict):
            continue
        row_date = row.get("date") or row.get("created_at") or row.get("published_at")
        dt = parse_iso_date(str(row_date) if row_date is not None else None)
        if dt is None:
            continue
        if cutoff_d is not None and dt <= cutoff_d:
            continue

        row_domain = str(row.get("domain") or domain).strip() or domain
        row_source = str(row.get("source") or default_source).strip() or default_source

        # Case 1: document or flat clause row with `clauses` or `expected`
        if "clauses" in row and isinstance(row["clauses"], list):
            enriched_clauses: list[dict[str, Any]] = []
            valid_doc = True
            for cl in row["clauses"]:
                if not isinstance(cl, dict):
                    valid_doc = False
                    break
                cl_copy = dict(cl)
                expected = str(cl_copy.get("expected") or "").strip()
                if (not cl_copy.get("raw_code") or cl_copy.get("segments") is None) and encoder is not None and expected:
                    encoded = _encode_clause_and_segments(encoder, expected)
                    if encoded is not None:
                        cl_copy["raw_code"] = cl_copy.get("raw_code") or encoded[0]
                        if cl_copy.get("segments") is None:
                            cl_copy["segments"] = encoded[1]
                enriched_clauses.append(cl_copy)
            if valid_doc and enriched_clauses:
                doc_copy = dict(row)
                doc_copy["doc_id"] = str(row.get("doc_id") or f"local_{row_domain}_{row_source}_{idx:05d}")
                doc_copy["domain"] = row_domain
                doc_copy["source"] = row_source
                doc_copy["date"] = dt.isoformat()
                doc_copy["app_prior"] = str(row.get("app_prior") or default_prior)
                doc_copy["clauses"] = enriched_clauses
                candidates.append(doc_copy)
            continue

        if row.get("expected"):
            expected = str(row["expected"]).strip()
            raw_code = str(row.get("raw_code") or "").strip()
            segments = row.get("segments")
            if (not raw_code or segments is None) and encoder is not None:
                encoded = _encode_clause_and_segments(encoder, expected)
                if encoded is not None:
                    raw_code = raw_code or encoded[0]
                    if segments is None:
                        segments = encoded[1]
            candidates.append(
                {
                    "doc_id": str(row.get("doc_id") or row.get("id") or f"local_{row_domain}_{row_source}_{idx:05d}"),
                    "domain": row_domain,
                    "source": row_source,
                    "date": dt.isoformat(),
                    "app_prior": str(row.get("app_prior") or default_prior),
                    "preceding_context": str(row.get("preceding_context") or row.get("context") or ""),
                    "expected": expected,
                    "raw_code": raw_code,
                    "segments": segments,
                    "accept": list(row.get("accept") or []),
                }
            )
            continue

        # Case 2: raw dated text/article blob row
        if row.get("text") or row.get("body") or row.get("content"):
            raw_items.append(
                {
                    "title": row.get("title") or "",
                    "text": row.get("text") or row.get("body") or row.get("content") or "",
                    "date": dt.isoformat(),
                    "source": row_source,
                }
            )

    if raw_items:
        if encoder is None:
            raise ValueError(
                f"Local raw-text file {path} requires an encoder (--lexicon-bin) to generate raw_code and segments."
            )
        candidates.extend(
            _items_to_fresh_candidates(
                raw_items,
                encoder,
                cutoff_d=cutoff_d or date.min,
                domain=domain,
                default_source=default_source,
                app_prior=default_prior,
                id_prefix=f"local_{domain}_{default_source}",
            )
        )
    return candidates


def collect_news_wiki_fresh_candidates(
    encoder: Any | None,
    *,
    since: str,
    feed_urls: Sequence[str] = (),
    include_wikipedia: bool = True,
    wikipedia_limit: int = 50,
    local_paths: Sequence[Path] = (),
    domain: str = "news_wiki",
    source: str = "zh_wikipedia",
    user_agent: str = DEFAULT_USER_AGENT,
    fetch_items_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Collect fresh `news_wiki` candidates from Chinese Wikipedia, RSS/Atom feeds, and/or local dated JSONL."""
    from mixed_ml.corpus_fetch import fetch_rss_feed_items, fetch_wikipedia_recent_items

    cutoff_d = parse_iso_date(since)
    if cutoff_d is None:
        raise ValueError(f"Invalid since date: {since!r}")
    fetch_since = (cutoff_d + timedelta(days=1)).isoformat()

    candidates: list[dict[str, Any]] = []
    online_items: list[dict[str, Any]] = []
    if fetch_items_fn is not None:
        online_items.extend(fetch_items_fn(since=fetch_since))
    else:
        if include_wikipedia and encoder is not None:
            online_items.extend(
                fetch_wikipedia_recent_items(
                    user_agent=user_agent,
                    since=fetch_since,
                    limit=wikipedia_limit,
                )
            )
        if feed_urls and encoder is not None:
            online_items.extend(
                fetch_rss_feed_items(
                    feed_urls,
                    user_agent=user_agent,
                    since=fetch_since,
                    source="news_rss",
                )
            )

    if online_items:
        if encoder is None:
            raise ValueError("encoder is required to convert online news_wiki items into candidates")
        candidates.extend(
            _items_to_fresh_candidates(
                online_items,
                encoder,
                cutoff_d=cutoff_d,
                domain=domain,
                default_source=source,
                app_prior="balanced",
                id_prefix=f"fresh_{domain}",
            )
        )

    for lp in local_paths:
        candidates.extend(
            load_local_dated_candidates(lp, domain=domain, encoder=encoder, since=since, app_prior="balanced")
        )
    return candidates


def collect_non_it_fresh_candidates(
    encoder: Any | None,
    *,
    since: str,
    feed_urls: Sequence[str] = (),
    v2ex_nodes: Sequence[str] = DEFAULT_NON_IT_V2EX_NODES,
    local_paths: Sequence[Path] = (),
    domain: str = "non_it",
    source: str = "non_it_feed",
    user_agent: str = DEFAULT_USER_AGENT,
    fetch_items_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Collect fresh `non_it` candidates from RSS/Atom feeds, non-IT V2EX nodes, and/or local dated JSONL."""
    from mixed_ml.corpus_fetch import fetch_rss_feed_items, fetch_v2ex_items

    cutoff_d = parse_iso_date(since)
    if cutoff_d is None:
        raise ValueError(f"Invalid since date: {since!r}")
    fetch_since = (cutoff_d + timedelta(days=1)).isoformat()

    candidates: list[dict[str, Any]] = []
    online_items: list[dict[str, Any]] = []
    if fetch_items_fn is not None:
        online_items.extend(fetch_items_fn(since=fetch_since))
    else:
        if feed_urls and encoder is not None:
            online_items.extend(
                fetch_rss_feed_items(
                    feed_urls,
                    user_agent=user_agent,
                    since=fetch_since,
                    source="non_it_rss",
                )
            )
        if v2ex_nodes and encoder is not None:
            v_items, _ = fetch_v2ex_items(
                v2ex_nodes,
                user_agent=user_agent,
                since=fetch_since,
                max_reply_topics=20,
                min_replies=4,
            )
            online_items.extend(v_items)

    if online_items:
        if encoder is None:
            raise ValueError("encoder is required to convert online non_it items into candidates")
        candidates.extend(
            _items_to_fresh_candidates(
                online_items,
                encoder,
                cutoff_d=cutoff_d,
                domain=domain,
                default_source=source,
                app_prior="balanced",
                id_prefix=f"fresh_{domain}",
            )
        )

    for lp in local_paths:
        candidates.extend(
            load_local_dated_candidates(lp, domain=domain, encoder=encoder, since=since, app_prior="balanced")
        )
    return candidates


def _parse_domain_quota_arg(spec: str) -> tuple[str, int]:
    if "=" not in spec:
        raise ValueError(f"Invalid --quota specification (expected <domain>=<int>): {spec!r}")
    dom, val = spec.split("=", 1)
    dom = dom.strip()
    if not dom:
        raise ValueError(f"Empty domain in --quota specification: {spec!r}")
    try:
        quota = int(val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer quota in {spec!r}") from exc
    if quota < 0:
        raise ValueError(f"Quota must be >= 0 in {spec!r}")
    return dom, quota


def _parse_extra_candidates_arg(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --extra-candidates specification (expected <domain>=<path>): {spec!r}")
    dom, raw_path = spec.split("=", 1)
    dom = dom.strip()
    path_str = raw_path.strip()
    if not dom or not path_str:
        raise ValueError(f"Invalid --extra-candidates specification: {spec!r}")
    return dom, Path(path_str)


def build_arg_parser() -> argparse.ArgumentParser:
    from mixed_ml.collect_github_corpus import DEFAULT_LEXICON_BIN

    p = argparse.ArgumentParser(
        prog="mixed-eval build-holdout",
        description=(
            "Build a fresh sealed Milestone holdout dataset with strict date windowing, "
            "dual-space n-gram dedup (including YAML hotwords), four-domain quota enforcement, "
            "deterministic audit sample export, and sealed access logging."
        ),
    )
    p.add_argument("--last-milestone-date", required=True, help="Previous milestone date (YYYY-MM-DD)")
    p.add_argument("--model-train-cutoff-date", required=True, help="Model training data cutoff date (YYYY-MM-DD)")
    p.add_argument(
        "--out",
        "-o",
        type=Path,
        default=DEFAULT_HOLDOUT_DIR / "holdout.jsonl",
        help="Output holdout JSONL path",
    )
    p.add_argument("--manifest", type=Path, default=None, help="Output manifest JSON path (default: sibling manifest.json)")
    p.add_argument("--access-log", type=Path, default=None, help="Access log JSONL path (default: sibling holdout_access.jsonl)")
    p.add_argument("--audit-sample", type=Path, default=None, help="Audit sample JSONL path (default: sibling audit_sample.jsonl)")
    p.add_argument("--no-audit-sample", action="store_true", help="Disable audit_sample.jsonl export")
    p.add_argument("--audit-sample-size", type=int, default=DEFAULT_AUDIT_SAMPLE_SIZE, help="Audit sample clause count (default: 100)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed")
    p.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN, help="Path to lexicon.bin for PhraseFirstXiaoheEncoder")

    p.add_argument(
        "--exclude-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Additional exclusion JSONL pool path (repeatable)",
    )
    p.add_argument("--no-default-exclusions", action="store_true", help="Do not load default repo train/dev/archive exclusion pools")
    p.add_argument(
        "--hotwords",
        action="append",
        type=Path,
        default=[],
        help="Additional hotwords YAML/TXT/TSV file path (repeatable)",
    )
    p.add_argument("--no-default-hotwords", action="store_true", help="Do not load default config/user_hotwords.example.yaml")

    p.add_argument(
        "--quota",
        action="append",
        default=[],
        metavar="DOMAIN=N",
        help="Override domain clause quota (e.g. --quota tech=900 --quota news_wiki=600)",
    )
    p.add_argument("--min-quota-ratio", type=float, default=DEFAULT_MIN_QUOTA_RATIO, help="Minimum coverage ratio per positive-quota domain (default: 1.0)")
    p.add_argument("--allow-partial-quotas", action="store_true", help="Allow writing holdout even if domain quotas are not fully met")
    p.add_argument("--allow-missing-segments", action="store_true", help="Allow clauses with segments=None (disables strict segment validation)")

    p.add_argument(
        "--extra-candidates",
        action="append",
        default=[],
        metavar="DOMAIN=PATH",
        help="Supplement a domain with a local dated JSONL file (e.g. --extra-candidates news_wiki=/path/to/news.jsonl)",
    )
    p.add_argument("--offline", action="store_true", help="Disable all online fetchers and build strictly from --extra-candidates")
    p.add_argument("--github-repo", action="append", default=[], help="GitHub repo for tech domain (repeatable; defaults to DEFAULT_REPOS)")
    p.add_argument("--github-pages", type=int, default=2, help="GitHub API pages per repo (default: 2)")
    p.add_argument("--v2ex-node", action="append", default=[], help="V2EX node for community domain (repeatable; defaults to V2EX_NODES)")
    p.add_argument("--news-feed", action="append", default=[], help="RSS/Atom feed URL for news_wiki domain (repeatable)")
    p.add_argument("--non-it-feed", action="append", default=[], help="RSS/Atom feed URL for non_it domain (repeatable)")
    p.add_argument("--skip-github", action="store_true", help="Skip online GitHub tech collection")
    p.add_argument("--skip-v2ex", action="store_true", help="Skip online V2EX community collection")
    p.add_argument("--skip-news-wiki", action="store_true", help="Skip online news_wiki collection")
    p.add_argument("--skip-non-it", action="store_true", help="Skip online non_it collection")

    p.add_argument("--text-ngram-n", type=int, default=DEFAULT_TEXT_NGRAM_N)
    p.add_argument("--code-ngram-n", type=int, default=DEFAULT_CODE_NGRAM_N)
    p.add_argument("--text-threshold", type=float, default=DEFAULT_TEXT_THRESHOLD)
    p.add_argument("--code-threshold", type=float, default=DEFAULT_CODE_THRESHOLD)
    return p


def _format_sealed_summary(manifest: dict[str, Any]) -> str:
    """Return a sealed JSON summary containing only aggregate counts, date range, and hashes."""
    summary = {
        "sealed": True,
        "holdout_path": manifest["holdout_path"],
        "sha256": manifest["sha256"],
        "cutoff": manifest["cutoff"],
        "date_range": manifest["date_range"],
        "documents": manifest["documents"],
        "clauses": manifest["clauses"],
        "clauses_by_domain": manifest["clauses_by_domain"],
        "clauses_by_source": manifest["clauses_by_source"],
        "quota_satisfied": manifest["quota_satisfied"],
        "quota_shortfalls": manifest["quota_shortfalls"],
        "dedup": manifest["dedup"],
    }
    if "audit_sample" in manifest:
        summary["audit_sample"] = manifest["audit_sample"]
    return json.dumps(summary, ensure_ascii=False, indent=2)


def main(argv: Sequence[str] | None = None) -> int:
    """Unified sealed CLI entrypoint for fresh Milestone holdout generation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        cutoff = effective_cutoff_date(args.last_milestone_date, args.model_train_cutoff_date)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    quotas = dict(DEFAULT_DOMAIN_QUOTAS)
    try:
        for spec in args.quota:
            dom, val = _parse_domain_quota_arg(spec)
            quotas[dom] = val
        extra_by_domain: dict[str, list[Path]] = defaultdict(list)
        for spec in args.extra_candidates:
            dom, p = _parse_extra_candidates_arg(spec)
            extra_by_domain[dom].append(p)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    out_path: Path = args.out
    manifest_path: Path = args.manifest or (out_path.parent / "manifest.json")
    access_log_path: Path = args.access_log or (out_path.parent / "holdout_access.jsonl")
    audit_sample_path: Path | None = (
        None if args.no_audit_sample else (args.audit_sample or (out_path.parent / "audit_sample.jsonl"))
    )

    exclusion_paths: list[Path] = []
    if not args.no_default_exclusions:
        exclusion_paths.extend(p for p in DEFAULT_EXCLUSION_JSONL_PATHS if p.is_file())
    exclusion_paths.extend(args.exclude_jsonl)

    hotword_paths: list[Path] = []
    if not args.no_default_hotwords:
        hotword_paths.extend(p for p in DEFAULT_HOTWORD_PATHS if p.is_file())
    hotword_paths.extend(args.hotwords)

    needs_online = not args.offline and not (
        args.skip_github and args.skip_v2ex and args.skip_news_wiki and args.skip_non_it
    )
    encoder: Any | None = None
    if args.lexicon_bin.is_file():
        from mixed_ml.collect_github_corpus import PhraseFirstXiaoheEncoder

        encoder = PhraseFirstXiaoheEncoder(args.lexicon_bin)
    elif needs_online:
        print(
            f"Error: --lexicon-bin not found at {args.lexicon_bin} (required for online collection; "
            "pass --offline with pre-encoded --extra-candidates or provide --lexicon-bin).",
            file=sys.stderr,
        )
        return 2

    since_str = cutoff.isoformat()
    candidates: list[dict[str, Any]] = []

    if not args.offline:
        from mixed_ml.collect_community_corpus import V2EX_NODES
        from mixed_ml.collect_github_corpus import DEFAULT_REPOS

        if not args.skip_github and quotas.get("tech", 0) > 0:
            repos = args.github_repo or list(DEFAULT_REPOS)
            candidates.extend(
                collect_github_fresh_candidates(
                    repos,
                    encoder,
                    since=since_str,
                    pages=args.github_pages,
                )
            )
        if not args.skip_v2ex and quotas.get("community", 0) > 0:
            nodes = args.v2ex_node or list(V2EX_NODES)
            candidates.extend(
                collect_v2ex_fresh_candidates(
                    nodes,
                    encoder,
                    since=since_str,
                )
            )
        if not args.skip_news_wiki and quotas.get("news_wiki", 0) > 0:
            candidates.extend(
                collect_news_wiki_fresh_candidates(
                    encoder,
                    since=since_str,
                    feed_urls=args.news_feed,
                )
            )
        if not args.skip_non_it and quotas.get("non_it", 0) > 0:
            candidates.extend(
                collect_non_it_fresh_candidates(
                    encoder,
                    since=since_str,
                    feed_urls=args.non_it_feed,
                )
            )

    try:
        for dom in sorted(extra_by_domain):
            for lp in extra_by_domain[dom]:
                candidates.extend(
                    load_local_dated_candidates(
                        lp,
                        domain=dom,
                        encoder=encoder,
                        since=since_str,
                    )
                )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        manifest = build_fresh_holdout(
            candidates,
            out_path=out_path,
            manifest_path=manifest_path,
            access_log_path=access_log_path,
            last_milestone_date=args.last_milestone_date,
            model_train_cutoff_date=args.model_train_cutoff_date,
            domain_quotas=quotas,
            exclusion_jsonl_paths=exclusion_paths,
            hotword_paths=hotword_paths,
            text_ngram_n=args.text_ngram_n,
            code_ngram_n=args.code_ngram_n,
            text_threshold=args.text_threshold,
            code_threshold=args.code_threshold,
            seed=args.seed,
            audit_sample_path=audit_sample_path,
            audit_sample_size=args.audit_sample_size,
            min_quota_ratio=args.min_quota_ratio,
            allow_partial_quotas=args.allow_partial_quotas,
            require_segments=not args.allow_missing_segments,
        )
    except HoldoutQuotaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(_format_sealed_summary(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
