#!/usr/bin/env python3
"""Build a 150-paragraph real human multi-sentence benchmark dataset (`ml/data/benchmark_paragraphs.jsonl`).

Collects 100% genuine human multi-sentence paragraphs across 3 balanced domains (~50 each):
  1. `tech_editorial`    (`ruanyf_weekly`):     Odd-numbered issues from ruanyf/weekly (shallow cloned to
                                                 /tmp/ruanyf-weekly-para and removed on exit).
  2. `wiki_encyclopedia` (`zh_wikipedia`):      Simplified Chinese Wikipedia paragraphs via MediaWiki API
                                                 (`variant=zh-hans`), rich in proper nouns & topic continuity.
  3. `tech_discussion`   (`github_discussion`): Multi-turn Chinese GitHub issue threads created after
                                                 2025-06-01 via `gh api`, rich in recurring technical terms.

Each paragraph contains 5 to 8 sequential sentences/clauses from the SAME real document or
issue thread, encoded to strict `^[a-z]+$` Xiaohe Shuangpin + English `raw_code` (length 4..44)
via `PhraseFirstXiaoheEncoder`, with strict ZERO normalized-sentence overlap against all 9
existing datasets in `ml/data/`.

Sealed discipline: NEVER prints individual paragraph or sentence texts to stdout/stderr.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mixed_ml.build_wild_blind import (
    ENGLISH_STOPWORDS,
    EXTRA_BOILERPLATE_SUBSTRINGS,
    STRICT_CLAUSE_RE,
    STRICT_RAW_CODE_RE,
    TRAILING_DANGLING_CHARS,
    canonicalize_english_tokens,
    compute_clause_slice_tags,
    encode_clause_spaced_en,
    load_canonical_english_map,
    normalize_expected_for_dedup,
    strip_markdown_noise,
    strip_markdown_noise_v2,
    validate_and_canonicalize_clause,
    validate_clause_v2,
)
from mixed_ml.collect_github_corpus import (
    DEFAULT_LEXICON_BIN,
    REPO_ROOT,
    TEMPLATE_BOILERPLATE_SUBSTRINGS,
    PhraseFirstXiaoheEncoder,
    is_cjk,
    normalize_pangu,
)

USER_AGENT = "MixedInputParagraphBuilder/1.0 (+https://github.com/ayanami-desu/mixed-input)"
DEFAULT_OUTPUT = REPO_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl"
DEFAULT_V2_OUTPUT = REPO_ROOT / "ml" / "data" / "benchmark_paragraphs_v2.jsonl"
RUANYF_CLONE_DIR = Path("/tmp/ruanyf-weekly-para")

# All 9 existing datasets in ml/data/ that MUST have strict ZERO overlap
EXISTING_NINE_DATASETS: Tuple[Path, ...] = (
    REPO_ROOT / "ml" / "data" / "real_multisource_train.jsonl",
    REPO_ROOT / "ml" / "data" / "real_multisource_heldout.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_all.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_heldout.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_sessions.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_formatting.jsonl",
)

# High-activity Chinese technical repositories for post-2025-06-01 multi-turn issue threads
GITHUB_DISCUSSION_REPOS: Sequence[str] = (
    "lobehub/lobe-chat",
    "langgenius/dify",
    "CherryHQ/cherry-studio",
    "infiniflow/ragflow",
    "hiyouga/LLaMA-Factory",
    "clash-verge-rev/clash-verge-rev",
    "siyuan-note/siyuan",
    "1Panel-dev/1Panel",
    "element-plus/element-plus",
    "ant-design/x",
    "vbenjs/vue-vben-admin",
    "iDvel/rime-ice",
    "RSSNext/Folo",
    "PaddlePaddle/PaddleOCR",
    "FunAudioLLM/CosyVoice",
    "modelscope/ms-swift",
    "SagerNet/sing-box",
    "MetaCubeX/mihomo",
    "rustdesk/rustdesk",
    "tw93/Pake",
    "halo-dev/halo",
    "dromara/hutool",
    "alibaba/nacos",
    "QwenLM/Qwen3",
    "deepseek-ai/DeepSeek-R1",
    "cloudwego/eino",
    "bytedance/deer-flow",
    "ant-design/ant-design",
    "Tencent/tdesign-vue-next",
    "arco-design/arco-design",
)

# Rich zh.wikipedia categories yielding well-written multi-sentence Chinese prose
WIKI_CATEGORIES: Sequence[str] = (
    "Category:典范条目",
    "Category:优良条目",
    "Category:计算机科学",
    "Category:人工智能",
    "Category:软件工程",
    "Category:中国历史",
    "Category:物理学",
    "Category:天文学",
    "Category:生物学",
    "Category:经济学",
    "Category:建筑学",
    "Category:世界遗产",
)

CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;，,：:\n\r\t()（）\[\]【】{}「」『』《》〈〉\"'“”‘’|/\\~—…·•]+")
EDGE_STRIP_RE = re.compile(r"^[\s.\-_*+>]+|[\s.\-_*+]+$")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z]+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")
ISSUE_NUM_RE = re.compile(r"issue-(\d+)\.md$")
WIKI_FOOTNOTE_RE = re.compile(r"\[\d+\]")
WIKI_PAREN_NOISE_RE = re.compile(r"（[^）]{1,40}）|\([^)]{1,40}\)")


from mixed_ml.corpus_fetch import (
    _github_api_get_json,
    http_get_json as _shared_http_get_json,
    load_jsonl_exclusions,
)

V2_EXTRA_EXCLUSION_DATASETS: Tuple[Path, ...] = (
    REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_paragraphs.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_cn_hijack_guard.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_wild_blind_v2.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood_v2.jsonl",
)


def load_all_existing_normalized_expected(
    paths: Sequence[Path] = EXISTING_NINE_DATASETS,
    extra_optional: Sequence[Path] = (REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl",),
) -> Set[str]:
    """Load normalized expected strings from all 9 existing datasets (plus optional sealed set)."""
    all_paths = list(paths) + [p for p in extra_optional if p.exists()]
    _, norm_exp, _, _ = load_jsonl_exclusions(
        all_paths,
        top_text_keys=("expected",),
        step_text_keys=("expect_top1", "expect_in_top5", "chosen", "text"),
        norm_text_fn=normalize_expected_for_dedup,
    )
    return norm_exp


def clean_and_encode_clause(
    raw_seg: str,
    encoder: PhraseFirstXiaoheEncoder,
    en_canonical: Dict[str, str],
    excluded_norm: Set[str],
    min_raw_len: int = 6,
    max_raw_len: int = 44,
) -> Optional[Dict[str, str]]:
    """Validate, normalize, and encode a single real clause into {raw_code, expected}."""
    canon_s, _ = validate_and_canonicalize_clause(raw_seg, encoder.en_known, en_canonical, max_len=24)
    if canon_s is None:
        return None
    norm = normalize_expected_for_dedup(canon_s)
    if not norm or norm in excluded_norm:
        return None
    raw_code = encoder.encode_clause(canon_s)
    if raw_code is None or not (min_raw_len <= len(raw_code) <= max_raw_len) or not STRICT_RAW_CODE_RE.fullmatch(raw_code):
        return None
    return {"raw_code": raw_code, "expected": canon_s}


def clean_and_encode_clause_v2(
    raw_seg: str,
    encoder: PhraseFirstXiaoheEncoder,
    excluded_norm: Set[str],
    min_raw_len: int = 6,
    max_raw_len: int = 80,
) -> Optional[Dict[str, Any]]:
    """Lexicon-independent v2 clause validation and encoding preserving original casing."""
    valid_s, _ = validate_clause_v2(raw_seg, max_len=64)
    if valid_s is None:
        return None
    norm = normalize_expected_for_dedup(valid_s)
    if not norm or norm in excluded_norm:
        return None
    raw_code = encoder.encode_clause(valid_s)
    if raw_code is None or not (min_raw_len <= len(raw_code) <= max_raw_len) or not STRICT_RAW_CODE_RE.fullmatch(raw_code):
        return None
    tags = compute_clause_slice_tags(valid_s, en_known=None)
    item: Dict[str, Any] = {
        "raw_code": raw_code,
        "expected": valid_s,
        "en_token_count": tags["en_token_count"],
        "has_en_stopword": tags["has_en_stopword"],
        "has_adjacent_en": tags["has_adjacent_en"],
        "has_over3_en": tags["has_over3_en"],
        "keystream_convention": tags["keystream_convention"],
    }
    if tags["has_adjacent_en"]:
        spaced = encode_clause_spaced_en(encoder, valid_s)
        if spaced:
            item["raw_code_spaced_en"] = spaced
    return item


def extract_consecutive_runs_from_paragraph(
    paragraph_text: str,
    encoder: PhraseFirstXiaoheEncoder,
    en_canonical: Dict[str, str],
    excluded_norm: Set[str],
    min_sentences: int = 5,
    max_sentences: int = 8,
    max_gap: int = 1,
    *,
    v2: bool = False,
) -> List[List[Dict[str, Any]]]:
    """Extract sequential 5..8 sentence runs from a single coherent paragraph block.

    Allows at most `max_gap` skipped noisy segments (e.g. a date/year clause with digits)
    inside the same paragraph so genuine narrative continuity is preserved while strictly
    enforcing `[a-z]+` raw_code quality.
    """
    cleaned = strip_markdown_noise_v2(paragraph_text) if v2 else strip_markdown_noise(paragraph_text)
    if not cleaned:
        return []

    segments = [seg.strip() for seg in CLAUSE_SPLIT_RE.split(cleaned) if seg.strip()]
    runs: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    seen_in_run: Set[str] = set()
    gap = 0

    for seg in segments:
        item = (
            clean_and_encode_clause_v2(seg, encoder, excluded_norm)
            if v2
            else clean_and_encode_clause(seg, encoder, en_canonical, excluded_norm)
        )
        if item is None:
            gap += 1
            if gap > max_gap:
                if len(current) >= min_sentences:
                    runs.append(current[:max_sentences])
                current = []
                seen_in_run = set()
                gap = 0
            continue

        norm = normalize_expected_for_dedup(item["expected"])
        if norm in seen_in_run:
            continue
        seen_in_run.add(norm)
        current.append(item)
        gap = 0

        if len(current) == max_sentences:
            runs.append(current)
            current = []
            seen_in_run = set()

    if len(current) >= min_sentences:
        runs.append(current[:max_sentences])

    return runs


def _http_get_json(url: str, timeout: float = 15.0) -> Optional[Any]:
    return _shared_http_get_json(url, user_agent=USER_AGENT, timeout=timeout, warn_url_limit=0)


def _has_en(sentences: Sequence[Dict[str, str]]) -> bool:
    return any(bool(EN_WORD_RE.search(s["expected"])) for s in sentences)


def _topic_repeat_score(sentences: Sequence[Dict[str, str]]) -> int:
    """Count repeated 2-char CJK terms or English tokens across sentences in a paragraph."""
    en_seen: Dict[str, int] = collections.Counter()
    cjk_seen: Dict[str, int] = collections.Counter()
    for sent in sentences:
        text = sent["expected"]
        for tok in set(t.lower() for t in EN_WORD_RE.findall(text)):
            en_seen[tok] += 1
        cjk_chars = "".join(CJK_RE.findall(text))
        bigrams = {cjk_chars[i : i + 2] for i in range(len(cjk_chars) - 1)}
        for bg in bigrams:
            cjk_seen[bg] += 1
    en_rep = sum(1 for c in en_seen.values() if c >= 2)
    cjk_rep = sum(1 for c in cjk_seen.values() if c >= 2)
    return en_rep * 3 + cjk_rep


# ---------------------------------------------------------------------------
# Source 1: ruanyf/weekly (ODD-numbered issues ONLY, shallow clone to /tmp/ruanyf-weekly-para)
# ---------------------------------------------------------------------------
def collect_ruanyf_editorial_paragraphs(
    encoder: PhraseFirstXiaoheEncoder,
    en_canonical: Dict[str, str],
    excluded_norm: Set[str],
    target_pool: int = 120,
    *,
    v2: bool = False,
) -> List[Dict[str, Any]]:
    """Collect continuous multi-sentence paragraphs from odd-numbered ruanyf/weekly issues."""
    if RUANYF_CLONE_DIR.exists():
        shutil.rmtree(RUANYF_CLONE_DIR, ignore_errors=True)

    candidates: List[Dict[str, Any]] = []
    try:
        proc = subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ruanyf/weekly.git",
                str(RUANYF_CLONE_DIR),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            print(f"  [warn] git clone ruanyf/weekly failed (rc={proc.returncode})", file=sys.stderr)
            return []

        docs_dir = RUANYF_CLONE_DIR / "docs"
        odd_files: List[Tuple[int, Path]] = []
        for md_file in docs_dir.glob("issue-*.md"):
            m = ISSUE_NUM_RE.search(md_file.name)
            if not m:
                continue
            num = int(m.group(1))
            if num % 2 == 1:  # STRICTLY ODD ISSUES ONLY (no conflict with sibling worker)
                odd_files.append((num, md_file))

        # Newest odd issues first
        odd_files.sort(key=lambda x: -x[0])
        print(f"  [ruanyf_weekly] found {len(odd_files)} odd-numbered issues", file=sys.stderr)

        for issue_num, md_file in odd_files:
            if len(candidates) >= target_pool:
                break
            raw_md = md_file.read_text(encoding="utf-8", errors="ignore")
            # Split into sections/paragraphs by blank lines, keeping multi-sentence prose blocks
            blocks = re.split(r"\n{2,}", raw_md)
            per_issue = 0
            # Merge adjacent short prose blocks within the same subsection only if neither is heading/code/image
            prose_blocks: List[str] = []
            buf: List[str] = []
            for blk in blocks:
                st = blk.strip()
                if (
                    not st
                    or st.startswith("#")
                    or st.startswith("```")
                    or st.startswith("![")
                    or st.startswith("<")
                    or st.startswith("|")
                    or st.startswith("---")
                ):
                    if buf:
                        prose_blocks.append("\n".join(buf))
                        buf = []
                    continue
                buf.append(st)
                if len("".join(buf)) >= 140:
                    prose_blocks.append("\n".join(buf))
                    buf = []
            if buf:
                prose_blocks.append("\n".join(buf))

            for block in prose_blocks:
                if per_issue >= 2 or len(candidates) >= target_pool:
                    break
                if len(CJK_RE.findall(block)) < 35:
                    continue
                runs = extract_consecutive_runs_from_paragraph(
                    block,
                    encoder=encoder,
                    en_canonical=en_canonical,
                    excluded_norm=excluded_norm,
                    min_sentences=5,
                    max_sentences=8,
                    max_gap=1,
                    v2=v2,
                )
                for run in runs:
                    v2_bonus = (
                        sum(
                            2 * int(bool(s.get("has_adjacent_en")))
                            + 2 * int(bool(s.get("has_over3_en")))
                            + int(bool(s.get("has_en_stopword")))
                            for s in run
                        )
                        if v2
                        else 0
                    )
                    candidates.append(
                        {
                            "domain": "tech_editorial",
                            "source": "ruanyf_weekly",
                            "app_prior": "balanced",
                            "sentences": run,
                            "score": _topic_repeat_score(run) + (3 if _has_en(run) else 0) + v2_bonus,
                            "doc_key": f"ruanyf_issue_{issue_num}",
                        }
                    )
                    per_issue += 1
                    if per_issue >= 2:
                        break
    finally:
        if RUANYF_CLONE_DIR.exists():
            shutil.rmtree(RUANYF_CLONE_DIR, ignore_errors=True)

    print(f"  [ruanyf_weekly] extracted {len(candidates)} candidate paragraphs", file=sys.stderr)
    return candidates


# ---------------------------------------------------------------------------
# Source 2: Chinese Wikipedia (`zh.wikipedia.org/w/api.php`, `variant=zh-hans`)
# ---------------------------------------------------------------------------
def _fetch_wiki_extracts_by_titles(titles: Sequence[str]) -> Dict[str, str]:
    if not titles:
        return {}
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "titles": "|".join(titles),
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "exintro": "1",
            "exlimit": str(len(titles)),
            "variant": "zh-hans",
            "format": "json",
        }
    )
    data = _http_get_json(f"https://zh.wikipedia.org/w/api.php?{params}", timeout=18.0)
    if not isinstance(data, dict):
        return {}
    pages = data.get("query", {}).get("pages", {})
    out: Dict[str, str] = {}
    for page in pages.values():
        if not isinstance(page, dict):
            continue
        title = str(page.get("title") or "")
        ext = str(page.get("extract") or "")
        if title and len(ext) >= 120:
            out[title] = ext
    return out


def collect_wiki_encyclopedia_paragraphs(
    encoder: PhraseFirstXiaoheEncoder,
    en_canonical: Dict[str, str],
    excluded_norm: Set[str],
    target_pool: int = 120,
    seed: int = 20260601,
    *,
    v2: bool = False,
) -> List[Dict[str, Any]]:
    """Collect continuous multi-sentence Simplified Chinese Wikipedia paragraphs."""
    rng = random.Random(seed)
    titles: List[str] = []
    seen_titles: Set[str] = set()

    # 1. Gather high-quality article titles from curated categories
    for cat in WIKI_CATEGORIES:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmnamespace": "0",
                "cmlimit": "40",
                "variant": "zh-hans",
                "format": "json",
            }
        )
        data = _http_get_json(f"https://zh.wikipedia.org/w/api.php?{params}", timeout=15.0)
        if isinstance(data, dict):
            for item in data.get("query", {}).get("categorymembers", []):
                t = str(item.get("title") or "")
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
        time.sleep(0.10)

    rng.shuffle(titles)
    candidates: List[Dict[str, Any]] = []

    def _process_extract(title: str, extract: str) -> Optional[Dict[str, Any]]:
        clean_ext = WIKI_FOOTNOTE_RE.sub("", extract)
        clean_ext = WIKI_PAREN_NOISE_RE.sub("，", clean_ext)
        # Try single paragraphs first, then full intro if intro paragraphs are tightly related
        paras = [p.strip() for p in clean_ext.splitlines() if len(CJK_RE.findall(p)) >= 40]
        blocks = paras + ([clean_ext] if len(paras) >= 2 else [])
        for blk in blocks:
            runs = extract_consecutive_runs_from_paragraph(
                blk,
                encoder=encoder,
                en_canonical=en_canonical,
                excluded_norm=excluded_norm,
                min_sentences=5,
                max_sentences=8,
                max_gap=1,
                v2=v2,
            )
            if runs:
                best_run = max(runs, key=lambda r: (len(r), _topic_repeat_score(r)))
                return {
                    "domain": "wiki_encyclopedia",
                    "source": "zh_wikipedia",
                    "app_prior": "balanced",
                    "sentences": best_run,
                    "score": _topic_repeat_score(best_run) + (2 if _has_en(best_run) else 0),
                    "doc_key": f"wiki_{title}",
                }
        return None

    # Fetch in batches of 20
    for start in range(0, len(titles), 20):
        if len(candidates) >= target_pool:
            break
        batch = titles[start : start + 20]
        extracts = _fetch_wiki_extracts_by_titles(batch)
        for title, ext in extracts.items():
            if len(candidates) >= target_pool:
                break
            cand = _process_extract(title, ext)
            if cand is not None:
                candidates.append(cand)
        time.sleep(0.12)

    # Fallback: random zh.wikipedia introductions if category pool was smaller than target
    random_rounds = 0
    while len(candidates) < target_pool and random_rounds < 15:
        random_rounds += 1
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "generator": "random",
                "grnnamespace": "0",
                "grnlimit": "20",
                "prop": "extracts",
                "exintro": "1",
                "exlimit": "20",
                "explaintext": "1",
                "variant": "zh-hans",
                "format": "json",
            }
        )
        data = _http_get_json(f"https://zh.wikipedia.org/w/api.php?{params}", timeout=18.0)
        if isinstance(data, dict):
            for page in data.get("query", {}).get("pages", {}).values():
                title = str(page.get("title") or "")
                ext = str(page.get("extract") or "")
                if not title or title in seen_titles or len(ext) < 120:
                    continue
                seen_titles.add(title)
                cand = _process_extract(title, ext)
                if cand is not None:
                    candidates.append(cand)
                    if len(candidates) >= target_pool:
                        break
        time.sleep(0.15)

    print(f"  [zh_wikipedia] extracted {len(candidates)} candidate paragraphs", file=sys.stderr)
    return candidates


# ---------------------------------------------------------------------------
# Source 3: Multi-turn Chinese GitHub issue threads created after 2025-06-01
# ---------------------------------------------------------------------------
def _gh_api_json(endpoint: str) -> Optional[Any]:
    return _github_api_get_json(endpoint, user_agent=USER_AGENT)


def collect_github_discussion_paragraphs(
    encoder: PhraseFirstXiaoheEncoder,
    en_canonical: Dict[str, str],
    excluded_norm: Set[str],
    target_pool: int = 110,
    since_iso: str = "2025-06-01T00:00:00Z",
    *,
    v2: bool = False,
) -> List[Dict[str, Any]]:
    """Collect multi-turn sequential paragraphs from Chinese GitHub issue threads (>2025-06-01)."""
    candidates: List[Dict[str, Any]] = []
    seen_threads: Set[str] = set()

    for repo in GITHUB_DISCUSSION_REPOS:
        if len(candidates) >= target_pool:
            break
        issues = _gh_api_json(
            f"repos/{repo}/issues?state=all&sort=comments&direction=desc&since={since_iso}&per_page=25"
        )
        if not isinstance(issues, list):
            continue

        repo_added = 0
        for issue in issues:
            if repo_added >= 5 or len(candidates) >= target_pool:
                break
            if not isinstance(issue, dict) or issue.get("pull_request") is not None:
                continue
            created_at = str(issue.get("created_at") or "")
            if created_at < "2025-06-01":
                continue
            num = issue.get("number")
            comments_count = int(issue.get("comments") or 0)
            if not isinstance(num, int) or comments_count < 2:
                continue

            thread_key = f"{repo}#{num}"
            if thread_key in seen_threads:
                continue
            seen_threads.add(thread_key)

            # Quick Chinese check on title + body before fetching comments
            title = str(issue.get("title") or "")
            body = str(issue.get("body") or "")
            if len(CJK_RE.findall(title + body)) < 12:
                continue

            comments = _gh_api_json(f"repos/{repo}/issues/{num}/comments?per_page=20")
            if not isinstance(comments, list) or not comments:
                continue

            # Build sequential multi-turn utterances from the same issue thread
            turns: List[str] = []
            if title or body:
                turns.append(f"{title}\n{body}")
            for cm in comments:
                if not isinstance(cm, dict):
                    continue
                user = cm.get("user") or {}
                login = str(user.get("login") or "").lower()
                if login.endswith("[bot]") or "bot" in login:
                    continue
                cbody = str(cm.get("body") or "")
                if len(CJK_RE.findall(cbody)) >= 8:
                    turns.append(cbody)

            if len(turns) < 2:
                continue

            # Collect sequential clean clauses across turns of this issue thread
            thread_sentences: List[Dict[str, str]] = []
            seen_in_thread: Set[str] = set()
            for turn_text in turns:
                cleaned = strip_markdown_noise_v2(turn_text) if v2 else strip_markdown_noise(turn_text)
                if not cleaned:
                    continue
                turn_added = 0
                for seg in CLAUSE_SPLIT_RE.split(cleaned):
                    if turn_added >= 3:
                        # Keep turn diversity across multiple replies in the thread
                        break
                    item = (
                        clean_and_encode_clause_v2(seg, encoder, excluded_norm)
                        if v2
                        else clean_and_encode_clause(seg, encoder, en_canonical, excluded_norm)
                    )
                    if item is None:
                        continue
                    norm = normalize_expected_for_dedup(item["expected"])
                    if norm in seen_in_thread:
                        continue
                    seen_in_thread.add(norm)
                    thread_sentences.append(item)
                    turn_added += 1
                    if len(thread_sentences) >= 8:
                        break
                if len(thread_sentences) >= 8:
                    break

            if len(thread_sentences) >= 5:
                candidates.append(
                    {
                        "domain": "tech_discussion",
                        "source": "github_discussion",
                        "app_prior": "balanced",
                        "sentences": thread_sentences[:8],
                        "score": _topic_repeat_score(thread_sentences[:8])
                        + (4 if _has_en(thread_sentences[:8]) else 0),
                        "doc_key": thread_key,
                    }
                )
                repo_added += 1

    print(f"  [github_discussion] extracted {len(candidates)} candidate paragraphs", file=sys.stderr)
    return candidates


def select_balanced_paragraphs(
    domain_pools: Dict[str, List[Dict[str, Any]]],
    per_domain: int,
    seed: int,
    *,
    id_prefix: str = "para",
) -> List[Dict[str, Any]]:
    """Select balanced, globally sentence-unique paragraphs across domains."""
    rng = random.Random(seed)
    used_sentences: Set[str] = set()
    selected: List[Dict[str, Any]] = []

    for domain in ("tech_editorial", "wiki_encyclopedia", "tech_discussion"):
        pool = list(domain_pools.get(domain, []))
        # Slight preference for higher topic continuity / mixed-EN richness while remaining diverse
        rng.shuffle(pool)
        pool.sort(key=lambda c: (-int(c.get("score", 0)), rng.random()))

        chosen_for_domain = 0
        for cand in pool:
            if chosen_for_domain >= per_domain:
                break
            sents = cand["sentences"]
            norms = [normalize_expected_for_dedup(s["expected"]) for s in sents]
            if any(n in used_sentences for n in norms):
                continue
            used_sentences.update(norms)
            selected.append(
                {
                    "domain": cand["domain"],
                    "source": cand["source"],
                    "app_prior": cand["app_prior"],
                    "sentences": sents,
                }
            )
            chosen_for_domain += 1

    # Assign sequential deterministic IDs para_001 .. para_NNN
    final_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(selected, 1):
        final_rows.append(
            {
                "id": f"{id_prefix}_{idx:03d}",
                "domain": row["domain"],
                "source": row["source"],
                "app_prior": row["app_prior"],
                "sentences": row["sentences"],
            }
        )
    return final_rows


def summarize_dataset(rows: Sequence[Dict[str, Any]], excluded_norm: Set[str]) -> Dict[str, Any]:
    """Compute sealed-safe aggregate statistics (never emits any individual sentence)."""
    by_domain_paras: Dict[str, int] = collections.Counter()
    by_domain_sents: Dict[str, int] = collections.Counter()
    mixed_sents = 0
    pure_cn_sents = 0
    overlap_count = 0
    total_sents = 0
    raw_lens: List[int] = []

    for row in rows:
        dom = str(row["domain"])
        sents = row["sentences"]
        by_domain_paras[dom] += 1
        by_domain_sents[dom] += len(sents)
        for s in sents:
            total_sents += 1
            raw_lens.append(len(s["raw_code"]))
            if EN_WORD_RE.search(s["expected"]):
                mixed_sents += 1
            else:
                pure_cn_sents += 1
            if normalize_expected_for_dedup(s["expected"]) in excluded_norm:
                overlap_count += 1

    return {
        "total_paragraphs": len(rows),
        "total_sentences": total_sents,
        "avg_sentences_per_paragraph": round(total_sents / len(rows), 2) if rows else 0.0,
        "paragraphs_by_domain": dict(sorted(by_domain_paras.items())),
        "sentences_by_domain": dict(sorted(by_domain_sents.items())),
        "pure_cn_sentences": pure_cn_sents,
        "mixed_cn_en_sentences": mixed_sents,
        "mixed_ratio": round(mixed_sents / total_sents, 4) if total_sents else 0.0,
        "raw_code_len_min": min(raw_lens) if raw_lens else 0,
        "raw_code_len_max": max(raw_lens) if raw_lens else 0,
        "overlap_with_existing_9_datasets": overlap_count,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build 150-paragraph real human multi-sentence benchmark dataset."
    )
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--v2", action="store_true", help="Build lexicon-decoupled v2 paragraphs dataset")
    parser.add_argument("--per-domain", type=int, default=50, help="Target paragraphs per domain (default: 50)")
    parser.add_argument("--seed", type=int, default=20260601)
    args = parser.parse_args(argv)

    out_path = args.output or (DEFAULT_V2_OUTPUT if args.v2 else DEFAULT_OUTPUT)

    if not args.lexicon_bin.exists():
        print(f"Error: lexicon.bin not found at {args.lexicon_bin}", file=sys.stderr)
        return 2

    encoder = PhraseFirstXiaoheEncoder(args.lexicon_bin)
    en_canonical = {} if args.v2 else load_canonical_english_map(args.lexicon_bin)
    extra_excl = V2_EXTRA_EXCLUSION_DATASETS if args.v2 else (REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl",)
    excluded_norm = load_all_existing_normalized_expected(extra_optional=extra_excl)
    print(
        f"Loaded encoder ({len(encoder.char_to_code)} chars, {len(encoder.phrase_to_code)} phrases, "
        f"mode={'v2-decoupled' if args.v2 else 'v1'}) and {len(excluded_norm)} excluded normalized texts.",
        file=sys.stderr,
    )

    pool_target = max(args.per_domain * 2, 100)
    domain_pools: Dict[str, List[Dict[str, Any]]] = {
        "tech_editorial": collect_ruanyf_editorial_paragraphs(
            encoder, en_canonical, excluded_norm, target_pool=pool_target, v2=args.v2
        ),
        "wiki_encyclopedia": collect_wiki_encyclopedia_paragraphs(
            encoder, en_canonical, excluded_norm, target_pool=pool_target, seed=args.seed, v2=args.v2
        ),
        "tech_discussion": collect_github_discussion_paragraphs(
            encoder, en_canonical, excluded_norm, target_pool=pool_target, v2=args.v2
        ),
    }

    rows = select_balanced_paragraphs(
        domain_pools,
        per_domain=args.per_domain,
        seed=args.seed,
        id_prefix="para2" if args.v2 else "para",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize_dataset(rows, excluded_norm)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
