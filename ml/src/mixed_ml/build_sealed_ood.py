#!/usr/bin/env python3
"""Build the Sealed Cross-Domain & Time-Split OOD Blind Evaluation Dataset.

Generates `ml/data/benchmark_sealed_ood.jsonl` (~3,000 real human cases) across
5 distinct out-of-distribution (OOD) domains:
  1. tech_2025_2026    (~750): GitHub repos created after 2025-06-01 (issues & comments)
  2. colloquial        (~750): Real Chinese colloquial & dialogue corpora (Weibo, CLUE C3, Multi-Emotion)
  3. wiki_encyclopedia (~600): Live zh.wikipedia random summaries + Wikimedia zhwiki + COIG-CQIA wiki
  4. non_it_domain     (~600): Medical (Huatuo26M-Lite), Finance (COIG-CQIA), Law, News (CLUE TNews)
  5. tech_editorial    (~300): ruanyf/weekly tech editorial essays (strictly EVEN issue numbers)

Strict invariants:
  - 100% real human public corpora (zero synthetic fabrication).
  - ZERO overlap on BOTH normalized `expected` AND normalized `raw_code` against all 9
    existing datasets in `ml/data/`.
  - ZERO hotwords (`"hotwords": []`) on every case.
  - Strict `^[a-z]+$` Xiaohe Shuangpin + English `raw_code`, length 6..44.
  - SEALED DISCIPLINE: never logs or prints individual benchmark sentences.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import io
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from mixed_ml.build_wild_blind import (
    CLAUSE_SPLIT_RE,
    CJK_RE,
    EDGE_STRIP_RE,
    EN_WORD_RE,
    EXTRA_BOILERPLATE_SUBSTRINGS,
    REPEAT_CHAR_RE,
    STRICT_CLAUSE_RE,
    STRICT_RAW_CODE_RE,
    TRAILING_DANGLING_CHARS,
    build_encoder,
    canonicalize_english_tokens,
    classify_blind_clause,
    load_canonical_english_map,
    normalize_expected_for_dedup,
    normalize_raw_for_dedup,
    strip_markdown_noise,
)
from mixed_ml.collect_github_corpus import (
    DEFAULT_LEXICON_BIN,
    REPO_ROOT,
    TEMPLATE_BOILERPLATE_SUBSTRINGS,
    normalize_pangu,
)

USER_AGENT = "MixedInputSealedOODBuilder/1.0 (+https://github.com/ayanami-desu/mixed-input)"

DEFAULT_OUTPUT = REPO_ROOT / "ml" / "data" / "benchmark_sealed_ood.jsonl"
DEFAULT_WEEKLY_DIR = Path("/tmp/ruanyf-weekly-ood")
DEFAULT_CACHE_PATH = Path("/tmp/sealed_ood_raw_cache.json")

# All 9 existing datasets in ml/data/ that MUST have ZERO overlap with benchmark_sealed_ood.jsonl
ALL_EXISTING_DATASETS: Tuple[Path, ...] = (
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

# Domain target quotas (sum = 3,000)
DOMAIN_TARGETS: Dict[str, int] = {
    "tech_2025_2026": 750,
    "colloquial": 750,
    "wiki_encyclopedia": 600,
    "non_it_domain": 600,
    "tech_editorial": 300,
}

# Desired per-domain mixed/EN share so overall dataset lands cleanly in 40%-50% mixed / 50%-60% pure CN
DOMAIN_MIXED_RATIO: Dict[str, float] = {
    "tech_2025_2026": 0.78,
    "tech_editorial": 0.78,
    "wiki_encyclopedia": 0.40,
    "non_it_domain": 0.30,
    "colloquial": 0.22,
}

MIXED_CATEGORIES: Tuple[str, ...] = (
    "proper_noun_casing",
    "mixed_single_en",
    "mixed_multi_en",
    "short_code_disambig_en",
)
CN_CATEGORIES: Tuple[str, ...] = (
    "pure_chinese",
    "short_code_disambig_cn",
)

# Fresh Chinese-active GitHub repos created strictly after 2025-06-01,
# completely disjoint from collect_github_corpus.py and build_wild_blind.py.
REPOS_2025_2026: Sequence[str] = (
    # AI Agent / MCP / LLM tooling
    "QwenLM/qwen-code",
    "alibaba/page-agent",
    "Wei-Shaw/sub2api",
    "Wei-Shaw/claude-relay-service",
    "lbjlaq/Antigravity-Manager",
    "hsliuping/TradingAgents-CN",
    "NanmiCoder/cc-haha",
    "Lee-xeo/Claude-Cage",
    "BytePioneer-AI/openclaw-china",
    "Anionex/banana-slides",
    "ZhuLinsen/daily_stock_analysis",
    "lingfengQAQ/webnovel-writer",
    "liguobao/ds-harness-remote",
    # Rust / Go / Swift / Indie macOS & desktop tools
    "t8y2/dbx",
    "zerx-lab/FluxDown",
    "Achilng/floral-notepaper",
    "mosheng1/QuickClipboard",
    "jlcodes99/cockpit-tools",
    "changexbc/workbuddy-switch",
    "Turbo1123/turbometa-rayban-ai",
    "guohuiyuan/go-music-dl",
    # Frontend / Web / Mobile
    "ZToolsCenter/ZTools",
    "mtvpls/MoonTVPlus",
    "omdsh-dev/DSH-better-sidebar",
    "rddmwmddr/android-ad-cleaner",
    "ArcReel/ArcReel",
    "Yu9191/wloc",
)

OOD_BOILERPLATE_SUBSTRINGS: Tuple[str, ...] = (
    "科技爱好者周刊",
    "这里记录每周值得分享的科技内容",
    "欢迎投稿",
    "赞助商",
    "历史上的本周",
    "本周刊由",
    "消歧义页",
    "可以指",
    "参考文献",
    "外部链接",
    "参见",
    "转发微博",
    "回复@",
    "查看图片",
    "秒拍视频",
    "微博视频",
    "展开全文",
    "根据您描述的情况",
    "根据您的描述",
    "祝您早日康复",
    "希望我的回答",
    "希望能帮到您",
    "祝您身体健康",
)

WEIBO_EMOJI_RE = re.compile(r"\[[\u4e00-\u9fffA-Za-z0-9_]{1,8}\]")
WEIBO_RETWEET_RE = re.compile(r"//@[A-Za-z0-9_\u4e00-\u9fff-]+[:：]?")
WEIBO_REPLY_RE = re.compile(r"回复@[A-Za-z0-9_\u4e00-\u9fff-]+[:：]?")
WEIBO_TOPIC_RE = re.compile(r"#([^#\n]{1,30})#")
WIKI_REF_RE = re.compile(r"\[\s*(?:注\s*)?\d+\s*\]")


def _add_exclusion(
    val: str,
    exact_set: Set[str],
    norm_set: Set[str],
    is_raw: bool,
) -> None:
    if not val:
        return
    exact_set.add(val)
    norm = normalize_raw_for_dedup(val) if is_raw else normalize_expected_for_dedup(val)
    if norm:
        norm_set.add(norm)


def load_all_leak_exclusions(
    paths: Sequence[Path] = ALL_EXISTING_DATASETS,
) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    """Load exact & normalized expected and raw_code exclusion sets from all 9 datasets."""
    exact_exp: Set[str] = set()
    norm_exp: Set[str] = set()
    exact_raw: Set[str] = set()
    norm_raw: Set[str] = set()

    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    continue
                for key in ("expected", "expect_top1", "chosen", "text"):
                    v = obj.get(key)
                    if isinstance(v, str) and v.strip():
                        _add_exclusion(v, exact_exp, norm_exp, is_raw=False)
                raw = obj.get("raw_code")
                if isinstance(raw, str) and raw.strip():
                    _add_exclusion(raw, exact_raw, norm_raw, is_raw=True)

                # Handle session benchmarks with nested steps
                steps = obj.get("steps")
                if isinstance(steps, list):
                    for step in steps:
                        if not isinstance(step, dict):
                            continue
                        for key in ("expected", "expect_top1", "expect_in_top5", "chosen", "text"):
                            v = step.get(key)
                            if isinstance(v, str) and v.strip():
                                _add_exclusion(v, exact_exp, norm_exp, is_raw=False)
                        s_raw = step.get("raw_code")
                        if isinstance(s_raw, str) and s_raw.strip():
                            _add_exclusion(s_raw, exact_raw, norm_raw, is_raw=True)
    return exact_exp, norm_exp, exact_raw, norm_raw


def http_get_text(url: str, timeout: float = 25.0, retries: int = 3) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 4.0 * (attempt + 1)
                time.sleep(min(wait_s, 15.0))
                continue
            if attempt < retries and exc.code >= 500:
                time.sleep(1.0 * (attempt + 1))
                continue
            print(f"  [warn] GET failed {url[:95]}: {exc}", file=sys.stderr)
            return None
        except Exception as exc:
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            print(f"  [warn] GET failed {url[:95]}: {exc}", file=sys.stderr)
            return None
    return None


def http_get_json(url: str, timeout: float = 20.0, retries: int = 3) -> Optional[Any]:
    raw = http_get_text(url, timeout=timeout, retries=retries)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception as exc:
        print(f"  [warn] JSON parse failed {url[:95]}: {exc}", file=sys.stderr)
        return None


def fetch_hf_rows_pages(
    dataset: str,
    config: str,
    split: str,
    offsets: Sequence[int],
    page_size: int = 100,
    delay: float = 0.35,
) -> List[Dict[str, Any]]:
    """Fetch paginated rows from HuggingFace Datasets Server API at specified offsets."""
    collected: List[Dict[str, Any]] = []
    for off in offsets:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.parse.quote(dataset)}"
            f"&config={urllib.parse.quote(config)}"
            f"&split={urllib.parse.quote(split)}"
            f"&offset={off}&length={page_size}"
        )
        data = http_get_json(url, timeout=20.0)
        if not isinstance(data, dict):
            continue
        rows = data.get("rows")
        if not isinstance(rows, list) or not rows:
            continue
        for entry in rows:
            row = entry.get("row") if isinstance(entry, dict) else None
            if isinstance(row, dict):
                collected.append(row)
        if delay > 0:
            time.sleep(delay)
    return collected


# ---------------------------------------------------------------------------
# Domain 1: tech_2025_2026 (GitHub repos created > 2025-06-01)
# ---------------------------------------------------------------------------
def fetch_github_2025_2026(repos: Sequence[str] = REPOS_2025_2026, pages: int = 2) -> List[str]:
    blobs: List[str] = []
    for repo in repos:
        fetched = 0
        for page in range(1, pages + 1):
            proc = subprocess.run(
                [
                    "gh", "api",
                    f"repos/{repo}/issues?state=all&per_page=100&page={page}",
                    "--jq",
                    '.[] | select(.pull_request == null and (.created_at // "") >= "2025-06-01") '
                    '| [(.title // ""), (.body // "")] | join("\n")',
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                break
            if proc.stdout.strip():
                blobs.append(proc.stdout)
                fetched += 1

            proc_c = subprocess.run(
                [
                    "gh", "api",
                    f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}",
                    "--jq",
                    '.[] | select((.created_at // "") >= "2025-06-01") | (.body // "")',
                ],
                capture_output=True,
                text=True,
            )
            if proc_c.returncode == 0 and proc_c.stdout.strip():
                blobs.append(proc_c.stdout)
                fetched += 1
        print(f"  [tech_2025_2026:github] {repo}: {fetched} page(s)", file=sys.stderr)
    return blobs


# ---------------------------------------------------------------------------
# Domain 2: colloquial (Weibo + CLUE C3 dialogues + Multi-Emotion dialogues)
# ---------------------------------------------------------------------------
def clean_weibo_text(raw: str) -> str:
    s = WEIBO_RETWEET_RE.sub("\n", raw)
    s = WEIBO_REPLY_RE.sub("\n", s)
    s = WEIBO_EMOJI_RE.sub(" ", s)
    s = WEIBO_TOPIC_RE.sub(r" \1 ", s)
    return s


def fetch_colloquial_sources() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}

    # 2a. Sina Weibo colloquial posts (dispersed offsets across 120k posts)
    weibo_offsets = [i * 4000 for i in range(18)]  # 1,800 posts
    weibo_rows = fetch_hf_rows_pages("dirtycomputer/weibo_senti_100k", "default", "train", weibo_offsets)
    weibo_blobs = [clean_weibo_text(str(r.get("review") or "")) for r in weibo_rows if r.get("review")]
    out["hf_weibo"] = weibo_blobs
    print(f"  [colloquial:hf_weibo] {len(weibo_blobs)} posts", file=sys.stderr)

    # 2b. CLUE C3 multi-turn everyday dialogues
    c3_offsets = [i * 900 for i in range(10)]  # 1,000 dialogues
    c3_rows = fetch_hf_rows_pages("clue/clue", "c3", "train", c3_offsets)
    c3_blobs: List[str] = []
    for r in c3_rows:
        ctx = r.get("context")
        if isinstance(ctx, list):
            # Strip speaker labels like "男：" / "女："
            turns = [re.sub(r"^[男女甲乙AB][:：]\s*", "", str(t).strip()) for t in ctx if str(t).strip()]
            if turns:
                c3_blobs.append("\n".join(turns))
    out["hf_clue_c3"] = c3_blobs
    print(f"  [colloquial:hf_clue_c3] {len(c3_blobs)} dialogues", file=sys.stderr)

    # 2c. Multi-Emotion Chinese conversational utterances (direct CSV download, avoids API rate limit)
    emo_blobs = fetch_multi_emotion_direct()
    out["hf_multi_emotion"] = emo_blobs
    print(f"  [colloquial:hf_multi_emotion] {len(emo_blobs)} utterances", file=sys.stderr)

    return out


def fetch_multi_emotion_direct() -> List[str]:
    url = "https://huggingface.co/datasets/Johnson8187/Chinese_Multi-Emotion_Dialogue_Dataset/resolve/main/data.csv"
    raw = http_get_text(url, timeout=25.0)
    if not raw:
        return []
    blobs: List[str] = []
    reader = csv.DictReader(io.StringIO(raw))
    for row in reader:
        txt = str(row.get("text") or "").strip()
        if txt:
            blobs.append(txt)
    return blobs


# ---------------------------------------------------------------------------
# Domain 3: wiki_encyclopedia (zh.wiki random REST + wikimedia/wikipedia zh + COIG wiki)
# ---------------------------------------------------------------------------
def _fetch_one_wiki_random(_: int) -> Optional[str]:
    url = "https://zh.wikipedia.org/api/rest_v1/page/random/summary"
    data = http_get_json(url, timeout=10.0, retries=1)
    if not isinstance(data, dict):
        return None
    if data.get("type") == "disambiguation":
        return None
    extract = str(data.get("extract") or "").strip()
    if len(extract) < 20:
        return None
    return WIKI_REF_RE.sub("", extract)


def fetch_wiki_sources(random_count: int = 160) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}

    # 3a. Live Chinese Wikipedia random summary REST API (polite concurrency = 4)
    rand_blobs: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_fetch_one_wiki_random, range(random_count)):
            if res:
                rand_blobs.append(res)
    out["zhwiki_rest"] = rand_blobs
    print(f"  [wiki_encyclopedia:zhwiki_rest] {len(rand_blobs)} summaries", file=sys.stderr)

    # 3b. Wikimedia Chinese Wikipedia (20231101.zh) via HF Datasets Server
    # Sample dispersed offsets across 1.38M articles; take first ~1200 chars of each article
    wm_offsets = [5000 + i * 25000 for i in range(18)]  # 1,800 articles
    wm_rows = fetch_hf_rows_pages("wikimedia/wikipedia", "20231101.zh", "train", wm_offsets)
    wm_blobs: List[str] = []
    for r in wm_rows:
        txt = str(r.get("text") or "").strip()
        if len(txt) >= 40:
            wm_blobs.append(WIKI_REF_RE.sub("", txt[:1200]))
    out["hf_wikimedia_zh"] = wm_blobs
    print(f"  [wiki_encyclopedia:hf_wikimedia_zh] {len(wm_blobs)} articles", file=sys.stderr)

    # 3c. COIG-CQIA `wiki` config (unused before)
    coig_wiki_offsets = [i * 500 for i in range(12)]  # 1,200 rows
    coig_wiki_rows = fetch_hf_rows_pages("m-a-p/COIG-CQIA", "wiki", "train", coig_wiki_offsets)
    coig_wiki_blobs: List[str] = []
    for r in coig_wiki_rows:
        parts = [str(r.get(k) or "").strip() for k in ("instruction", "input", "output")]
        combined = "\n".join(p for p in parts if p)
        if combined:
            coig_wiki_blobs.append(WIKI_REF_RE.sub("", combined))
    out["hf_coig_wiki"] = coig_wiki_blobs
    print(f"  [wiki_encyclopedia:hf_coig_wiki] {len(coig_wiki_blobs)} rows", file=sys.stderr)

    return out


# ---------------------------------------------------------------------------
# Domain 4: non_it_domain (Medical, Finance, Law, News)
# ---------------------------------------------------------------------------
def fetch_coig_finance_direct() -> List[str]:
    url = "https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/finance/finance_coig_pc.jsonl"
    raw = http_get_text(url, timeout=30.0)
    if not raw:
        return []
    blobs: List[str] = []
    dec = json.JSONDecoder(strict=False)
    idx = 0
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx].isspace():
            idx += 1
        if idx >= n:
            break
        try:
            rw, end = dec.raw_decode(raw, idx)
            idx = end
        except json.JSONDecodeError:
            nl = raw.find("\n", idx)
            idx = n if nl < 0 else nl + 1
            continue
        if isinstance(rw, dict):
            parts = [str(rw.get(k) or "").strip() for k in ("instruction", "input", "output")]
            combined = "\n".join(p for p in parts if p)
            if combined:
                blobs.append(combined)
    return blobs


def fetch_chinese_law_direct(max_files: int = 16) -> List[str]:
    tree = http_get_json("https://huggingface.co/api/datasets/Kuugo/Chinese_Law/tree/main", timeout=20.0)
    if not isinstance(tree, list):
        return []
    txt_files = [str(item.get("path")) for item in tree if isinstance(item, dict) and str(item.get("path", "")).endswith(".txt")]
    # Pick diverse statutes spaced across the catalog
    step = max(1, len(txt_files) // max_files)
    chosen = txt_files[::step][:max_files]
    blobs: List[str] = []
    for path in chosen:
        url = f"https://huggingface.co/datasets/Kuugo/Chinese_Law/resolve/main/{urllib.parse.quote(path)}"
        txt = http_get_text(url, timeout=20.0)
        if txt:
            blobs.append(txt[:25000])
        time.sleep(0.1)
    return blobs


def fetch_clue_tnews_pages() -> List[str]:
    news_offsets = [i * 5000 for i in range(10)]  # 1,000 headlines
    news_rows = fetch_hf_rows_pages("clue/clue", "tnews", "train", news_offsets, delay=0.5)
    return [str(r.get("sentence") or "") for r in news_rows if r.get("sentence")]


def fetch_non_it_sources() -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}

    # 4a. Medical: FreedomIntelligence/Huatuo26M-Lite
    med_offsets = [1000 + i * 8000 for i in range(10)]  # 1,000 consultations
    med_rows = fetch_hf_rows_pages("FreedomIntelligence/Huatuo26M-Lite", "default", "train", med_offsets)
    med_blobs: List[str] = []
    for r in med_rows:
        q = str(r.get("question") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q or a:
            med_blobs.append(f"{q}\n{a}")
    out["hf_huatuo_med"] = med_blobs
    print(f"  [non_it_domain:hf_huatuo_med] {len(med_blobs)} Q&As", file=sys.stderr)

    # 4b. Finance: m-a-p/COIG-CQIA `finance` (direct JSONL download)
    fin_blobs = fetch_coig_finance_direct()
    out["hf_coig_finance"] = fin_blobs
    print(f"  [non_it_domain:hf_coig_finance] {len(fin_blobs)} rows", file=sys.stderr)

    # 4c. Law: Kuugo/Chinese_Law (direct .txt statutes)
    law_blobs = fetch_chinese_law_direct(max_files=16)
    out["hf_chinese_law"] = law_blobs
    print(f"  [non_it_domain:hf_chinese_law] {len(law_blobs)} statutes", file=sys.stderr)

    # 4d. News: clue/clue `tnews` (real Jinri Toutiao headlines across 15 general domains)
    news_blobs = fetch_clue_tnews_pages()
    out["hf_clue_tnews"] = news_blobs
    print(f"  [non_it_domain:hf_clue_tnews] {len(news_blobs)} headlines", file=sys.stderr)

    return out


# ---------------------------------------------------------------------------
# Domain 5: tech_editorial (ruanyf/weekly strictly EVEN issue numbers)
# ---------------------------------------------------------------------------
def fetch_ruanyf_weekly_even(weekly_dir: Path = DEFAULT_WEEKLY_DIR, min_issue: int = 300) -> List[str]:
    docs_dir = weekly_dir / "docs"
    if not docs_dir.exists():
        if weekly_dir.exists():
            shutil.rmtree(weekly_dir)
        print(f"  Cloning ruanyf/weekly (depth=1) into {weekly_dir}...", file=sys.stderr)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ruanyf/weekly.git", str(weekly_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"  [warn] git clone ruanyf/weekly failed: {proc.stderr[:200]}", file=sys.stderr)
            return []

    issue_re = re.compile(r"^issue-(\d+)\.md$")
    even_files: List[Tuple[int, Path]] = []
    for p in docs_dir.iterdir():
        m = issue_re.match(p.name)
        if not m:
            continue
        num = int(m.group(1))
        # STRICTLY EVEN issue numbers ONLY (odd numbers reserved for sibling paragraph worker)
        if num % 2 == 0 and num >= min_issue:
            even_files.append((num, p))
    even_files.sort(key=lambda x: x[0], reverse=True)

    blobs: List[str] = []
    for _, path in even_files:
        try:
            blobs.append(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
    print(
        f"  [tech_editorial:ruanyf_weekly_even] read {len(blobs)} EVEN issues "
        f"(range {even_files[-1][0] if even_files else 0}..{even_files[0][0] if even_files else 0})",
        file=sys.stderr,
    )
    return blobs


# ---------------------------------------------------------------------------
# Clause extraction & filtering
# ---------------------------------------------------------------------------
def extract_ood_clauses(
    blob: str,
    en_known: Set[str],
    en_canonical: Dict[str, str],
) -> List[Tuple[str, str]]:
    """Extract clean (context, clause) pairs valid for single-burst Xiaohe + EN typing."""
    cleaned_doc = strip_markdown_noise(blob)
    if not cleaned_doc:
        return []

    results: List[Tuple[str, str]] = []
    prev_clean = ""

    for seg in CLAUSE_SPLIT_RE.split(cleaned_doc):
        s = EDGE_STRIP_RE.sub("", seg)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            prev_clean = ""
            continue
        if not STRICT_CLAUSE_RE.fullmatch(s):
            prev_clean = ""
            continue

        s = normalize_pangu(s)
        if not s or not STRICT_CLAUSE_RE.fullmatch(s):
            prev_clean = ""
            continue

        cjk_count = len(CJK_RE.findall(s))
        if cjk_count < 3 or len(s) < 4 or len(s) > 28:
            prev_clean = s[-28:] if cjk_count >= 3 and len(s) <= 32 else ""
            continue
        if s[-1] in TRAILING_DANGLING_CHARS:
            prev_clean = ""
            continue
        if len(s) >= 4 and s[0] in ("但", "因", "虽", "若", "如") and s[-1] == "的":
            prev_clean = ""
            continue
        if REPEAT_CHAR_RE.search(s):
            prev_clean = ""
            continue
        if (
            any(bp in s for bp in TEMPLATE_BOILERPLATE_SUBSTRINGS)
            or any(bp in s for bp in EXTRA_BOILERPLATE_SUBSTRINGS)
            or any(bp in s for bp in OOD_BOILERPLATE_SUBSTRINGS)
        ):
            prev_clean = ""
            continue

        canon_s = canonicalize_english_tokens(s, en_known, en_canonical)
        if canon_s is None:
            prev_clean = ""
            continue
        canon_s = normalize_pangu(canon_s)
        if len(canon_s) < 4 or len(canon_s) > 28:
            prev_clean = ""
            continue

        ctx = prev_clean[-28:] if prev_clean else ""
        results.append((ctx, canon_s))
        prev_clean = canon_s[-28:]

    return results


# ---------------------------------------------------------------------------
# Stratified selection across domains, sub-sources, and mixed/CN balance
# ---------------------------------------------------------------------------
def select_for_domain(
    domain: str,
    by_source: Dict[str, List[Dict[str, Any]]],
    target_n: int,
    mixed_ratio: float,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Select `target_n` items for a single domain with sub-source balance and target mixed ratio."""
    sources = sorted(s for s, items in by_source.items() if items)
    if not sources:
        return []

    # Partition each source into mixed vs pure CN pools, interleaving longer clauses (>=16 keys)
    mixed_pools: Dict[str, List[Dict[str, Any]]] = {}
    cn_pools: Dict[str, List[Dict[str, Any]]] = {}
    for src in sources:
        m_items = [r for r in by_source[src] if r["category"] in MIXED_CATEGORIES]
        c_items = [r for r in by_source[src] if r["category"] in CN_CATEGORIES]
        for bucket in (m_items, c_items):
            long_b = [x for x in bucket if len(str(x["raw_code"])) >= 16]
            short_b = [x for x in bucket if len(str(x["raw_code"])) < 16]
            rng.shuffle(long_b)
            rng.shuffle(short_b)
            interleaved: List[Dict[str, Any]] = []
            li = si = 0
            while li < len(long_b) or si < len(short_b):
                if li < len(long_b):
                    interleaved.append(long_b[li])
                    li += 1
                if si < len(short_b):
                    interleaved.append(short_b[si])
                    si += 1
            if bucket is m_items:
                mixed_pools[src] = interleaved
            else:
                cn_pools[src] = interleaved

    selected: List[Dict[str, Any]] = []
    seen_exp: Set[str] = set()
    src_counts: collections.Counter[str] = collections.Counter()

    def _draw(pools: Dict[str, List[Dict[str, Any]]], quota: int) -> int:
        taken = 0
        while taken < quota:
            progressed = False
            for src in sorted(sources, key=lambda s: (src_counts[s], s)):
                if taken >= quota:
                    break
                pool = pools[src]
                while pool:
                    cand = pool.pop(0)
                    ek = str(cand["expected"])
                    if ek in seen_exp:
                        continue
                    seen_exp.add(ek)
                    selected.append(cand)
                    src_counts[src] += 1
                    taken += 1
                    progressed = True
                    break
            if not progressed:
                break
        return taken

    target_mixed = int(round(target_n * mixed_ratio))
    got_mixed = _draw(mixed_pools, target_mixed)
    target_cn = target_n - got_mixed
    got_cn = _draw(cn_pools, target_cn)

    # Top up from whichever side still has items if one side ran short
    rem = target_n - (got_mixed + got_cn)
    if rem > 0:
        rem -= _draw(mixed_pools, rem)
    if rem > 0:
        _draw(cn_pools, rem)

    rng.shuffle(selected)
    return selected[:target_n]


def collect_raw_by_domain(
    cache_path: Optional[Path],
    refresh: bool,
    weekly_dir: Path,
) -> Dict[str, Dict[str, List[str]]]:
    if cache_path and cache_path.exists() and not refresh:
        print(f"Loading cached raw OOD blobs from {cache_path}...", file=sys.stderr)
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        # Backfill any previously rate-limited empty sub-sources automatically
        updated = False
        if not raw.get("colloquial", {}).get("hf_multi_emotion"):
            raw.setdefault("colloquial", {})["hf_multi_emotion"] = fetch_multi_emotion_direct()
            print(
                f"  [backfill:hf_multi_emotion] {len(raw['colloquial']['hf_multi_emotion'])} utterances",
                file=sys.stderr,
            )
            updated = True
        if not raw.get("non_it_domain", {}).get("hf_coig_finance"):
            raw.setdefault("non_it_domain", {})["hf_coig_finance"] = fetch_coig_finance_direct()
            print(
                f"  [backfill:hf_coig_finance] {len(raw['non_it_domain']['hf_coig_finance'])} rows",
                file=sys.stderr,
            )
            updated = True
        if not raw.get("non_it_domain", {}).get("hf_chinese_law"):
            raw.setdefault("non_it_domain", {})["hf_chinese_law"] = fetch_chinese_law_direct(max_files=16)
            print(
                f"  [backfill:hf_chinese_law] {len(raw['non_it_domain']['hf_chinese_law'])} statutes",
                file=sys.stderr,
            )
            updated = True
        if not raw.get("non_it_domain", {}).get("hf_clue_tnews"):
            raw.setdefault("non_it_domain", {})["hf_clue_tnews"] = fetch_clue_tnews_pages()
            print(
                f"  [backfill:hf_clue_tnews] {len(raw['non_it_domain']['hf_clue_tnews'])} headlines",
                file=sys.stderr,
            )
            updated = True
        if updated:
            cache_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return raw

    raw: Dict[str, Dict[str, List[str]]] = {}

    print("1/5 Fetching tech_2025_2026 (GitHub repos created > 2025-06-01)...", file=sys.stderr)
    raw["tech_2025_2026"] = {"github_2025": fetch_github_2025_2026()}

    print("2/5 Fetching colloquial (Weibo, CLUE C3, Multi-Emotion)...", file=sys.stderr)
    raw["colloquial"] = fetch_colloquial_sources()

    print("3/5 Fetching wiki_encyclopedia (zh.wiki REST, Wikimedia zh, COIG wiki)...", file=sys.stderr)
    raw["wiki_encyclopedia"] = fetch_wiki_sources(random_count=160)

    print("4/5 Fetching non_it_domain (Huatuo medical, COIG finance, Chinese law, CLUE TNews)...", file=sys.stderr)
    raw["non_it_domain"] = fetch_non_it_sources()

    print("5/5 Fetching tech_editorial (ruanyf/weekly EVEN issues only)...", file=sys.stderr)
    raw["tech_editorial"] = {"ruanyf_weekly_even": fetch_ruanyf_weekly_even(weekly_dir=weekly_dir)}

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"Saved raw OOD blob cache to {cache_path}", file=sys.stderr)

    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Sealed Cross-Domain & Time-Split OOD Blind Evaluation Dataset.")
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--weekly-dir", type=Path, default=DEFAULT_WEEKLY_DIR)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--no-cache", action="store_true", help="Do not read/write raw cache in /tmp")
    parser.add_argument("--refresh", action="store_true", help="Ignore existing cache and re-fetch")
    args = parser.parse_args()

    if not args.lexicon_bin.exists():
        print(f"Error: lexicon.bin not found at {args.lexicon_bin}", file=sys.stderr)
        return 2

    print("Loading leak-check exclusion sets from all 9 existing datasets...", file=sys.stderr)
    excl_exact_exp, excl_norm_exp, excl_exact_raw, excl_norm_raw = load_all_leak_exclusions()
    print(
        f"  Loaded {len(excl_norm_exp)} normalized expected + {len(excl_norm_raw)} normalized raw_code exclusions",
        file=sys.stderr,
    )

    print("Loading PhraseFirstXiaoheEncoder and canonical English lexicon...", file=sys.stderr)
    encoder = build_encoder(args.lexicon_bin)
    en_canonical = load_canonical_english_map(args.lexicon_bin)
    print(
        f"  Encoder ready: {len(encoder.char_to_code)} chars, {len(encoder.phrase_to_code)} phrases, "
        f"{len(encoder.en_known)} known EN words",
        file=sys.stderr,
    )

    cache_path = None if args.no_cache else args.cache_path
    raw_by_domain = collect_raw_by_domain(cache_path=cache_path, refresh=args.refresh, weekly_dir=args.weekly_dir)

    seen_norm_exp: Set[str] = set(excl_norm_exp)
    seen_norm_raw: Set[str] = set(excl_norm_raw)
    candidates_by_domain: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for domain, source_map in raw_by_domain.items():
        dom_map: Dict[str, List[Dict[str, Any]]] = {}
        for src, blobs in source_map.items():
            src_rows: List[Dict[str, Any]] = []
            cat_ctr: collections.Counter[str] = collections.Counter()
            for blob in blobs:
                for ctx, clause in extract_ood_clauses(blob, encoder.en_known, en_canonical):
                    norm_e = normalize_expected_for_dedup(clause)
                    if not norm_e or norm_e in seen_norm_exp:
                        continue
                    raw_code = encoder.encode_clause(clause)
                    if raw_code is None or not STRICT_RAW_CODE_RE.fullmatch(raw_code):
                        continue
                    if len(raw_code) < 6 or len(raw_code) > 44:
                        continue
                    norm_r = normalize_raw_for_dedup(raw_code)
                    if norm_r in seen_norm_raw:
                        continue
                    cat = classify_blind_clause(clause, raw_code)
                    seen_norm_exp.add(norm_e)
                    seen_norm_raw.add(norm_r)
                    cat_ctr[cat] += 1
                    src_rows.append(
                        {
                            "domain": domain,
                            "source": src,
                            "category": cat,
                            "context": ctx,
                            "hotwords": [],
                            "raw_code": raw_code,
                            "expected": clause,
                        }
                    )
            dom_map[src] = src_rows
            mixed_cnt = sum(cat_ctr[c] for c in MIXED_CATEGORIES)
            print(
                f"  [pool:{domain:18s}/{src:18s}] total={len(src_rows):5d} | mixed={mixed_cnt:4d}",
                file=sys.stderr,
            )
        candidates_by_domain[domain] = dom_map

    rng = random.Random(args.seed)
    selected: List[Dict[str, Any]] = []
    for domain, target_n in DOMAIN_TARGETS.items():
        dom_sel = select_for_domain(
            domain=domain,
            by_source=candidates_by_domain.get(domain, {}),
            target_n=target_n,
            mixed_ratio=DOMAIN_MIXED_RATIO[domain],
            rng=rng,
        )
        selected.extend(dom_sel)

    rng.shuffle(selected)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(selected, 1):
            out_row = {
                "id": f"sood_{idx:04d}",
                "domain": row["domain"],
                "source": row["source"],
                "category": row["category"],
                "context": row["context"],
                "hotwords": [],
                "raw_code": row["raw_code"],
                "expected": row["expected"],
            }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    # Aggregate-only summary & leak verification (NEVER print individual sealed sentences)
    dom_summary = collections.Counter(str(r["domain"]) for r in selected)
    src_summary = collections.Counter(str(r["source"]) for r in selected)
    cat_summary = collections.Counter(str(r["category"]) for r in selected)
    mixed_total = sum(cat_summary[c] for c in MIXED_CATEGORIES)
    cn_total = sum(cat_summary[c] for c in CN_CATEGORIES)
    key_lens = [len(str(r["raw_code"])) for r in selected]
    avg_keys = sum(key_lens) / max(len(key_lens), 1)
    min_keys = min(key_lens) if key_lens else 0
    max_keys = max(key_lens) if key_lens else 0
    long_14 = sum(1 for k in key_lens if k >= 14)
    long_20 = sum(1 for k in key_lens if k >= 20)
    with_ctx = sum(1 for r in selected if str(r["context"]).strip())

    overlap_exp = sum(1 for r in selected if normalize_expected_for_dedup(str(r["expected"])) in excl_norm_exp)
    overlap_raw = sum(1 for r in selected if normalize_raw_for_dedup(str(r["raw_code"])) in excl_norm_raw)
    overlap_exact_exp = sum(1 for r in selected if str(r["expected"]) in excl_exact_exp)
    overlap_exact_raw = sum(1 for r in selected if str(r["raw_code"]) in excl_exact_raw)

    print(f"\nWrote {len(selected)} sealed OOD cases -> {args.out}", file=sys.stderr)
    print(f"  Domains ({len(dom_summary)}): {dict(sorted(dom_summary.items()))}", file=sys.stderr)
    print(f"  Sources ({len(src_summary)}): {dict(sorted(src_summary.items()))}", file=sys.stderr)
    print(f"  Categories ({len(cat_summary)}): {dict(sorted(cat_summary.items()))}", file=sys.stderr)
    print(
        f"  Mixed/EN: {mixed_total}/{len(selected)} ({100.0 * mixed_total / max(len(selected), 1):.1f}%) "
        f"| Pure CN: {cn_total}/{len(selected)} ({100.0 * cn_total / max(len(selected), 1):.1f}%)",
        file=sys.stderr,
    )
    print(
        f"  Keystrokes: min={min_keys}, avg={avg_keys:.1f}, max={max_keys}, "
        f">=14: {long_14} ({100.0 * long_14 / max(len(selected), 1):.1f}%), "
        f">=20: {long_20} ({100.0 * long_20 / max(len(selected), 1):.1f}%)",
        file=sys.stderr,
    )
    print(
        f"  With non-empty context: {with_ctx}/{len(selected)} ({100.0 * with_ctx / max(len(selected), 1):.1f}%)",
        file=sys.stderr,
    )
    print(
        f"  Zero-overlap check vs 9 existing datasets: "
        f"norm_exp={overlap_exp}, norm_raw={overlap_raw}, "
        f"exact_exp={overlap_exact_exp}, exact_raw={overlap_exact_raw}",
        file=sys.stderr,
    )

    if overlap_exp != 0 or overlap_raw != 0 or overlap_exact_exp != 0 or overlap_exact_raw != 0:
        print("ERROR: Leakage detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
