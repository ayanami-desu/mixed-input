#!/usr/bin/env python3
"""Build a clean, strictly zero-leakage ~2,000-case wild blind evaluation dataset.

Collects real human Chinese and Chinese-English mixed clauses from 6 public sources:
  - github:   Fresh Chinese-active GitHub repositories (AI/LLM, macOS/iOS, Frontend, Cloud/DevOps)
  - v2ex:     Fresh V2EX topics & replies across tech/Apple/career/community nodes
  - zhihu:    HuggingFace m-a-p/COIG-CQIA `zhihu` rows strictly beyond offset 2000
  - douban:   HuggingFace m-a-p/COIG-CQIA `douban` rows strictly beyond offset 1500
  - xhs:      HuggingFace m-a-p/COIG-CQIA `xhs` (unused config)
  - wikihow:  HuggingFace m-a-p/COIG-CQIA `wikihow` (unused config)

Enforces strict cleaning (no markdown list markers, URLs, code fences, broken quotes,
digits, or punctuation fragments), strict `[a-z]+` Xiaohe Shuangpin + English raw_code
encoding via PhraseFirstXiaoheEncoder, zero overlap (normalized expected AND raw_code)
against all existing train/heldout/benchmark datasets, and balanced stratification.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mixed_ml.collect_github_corpus import (
    DEFAULT_LEXICON_BIN,
    REPO_ROOT,
    PhraseFirstXiaoheEncoder,
    SHORT_TECH_ACRONYMS,
    TEMPLATE_BOILERPLATE_SUBSTRINGS,
    is_cjk,
    normalize_pangu,
)
from mixed_ml.lexicon_binary import FLAG_IS_ENGLISH, LexiconBinaryReader

USER_AGENT = "MixedInputWildBlindBuilder/1.0 (+https://github.com/ayanami-desu/mixed-input)"

DEFAULT_OUTPUT = REPO_ROOT / "ml" / "data" / "benchmark_wild_blind.jsonl"
DEFAULT_CACHE_PATH = Path("/tmp/wild_blind_raw_cache.json")

# All existing datasets that MUST have ZERO overlap with benchmark_wild_blind.jsonl
LEAK_CHECK_FILES: Tuple[Path, ...] = (
    REPO_ROOT / "ml" / "data" / "real_multisource_train.jsonl",
    REPO_ROOT / "ml" / "data" / "real_corpus_train.jsonl",
    REPO_ROOT / "ml" / "data" / "real_multisource_heldout.jsonl",
    REPO_ROOT / "ml" / "data" / "real_corpus_heldout.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_all.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_heldout.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_v1.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_seed.jsonl",
    REPO_ROOT / "ml" / "data" / "benchmark_fluency_v2.jsonl",
)

# Fresh GitHub repos distinct from collect_github_corpus.DEFAULT_REPOS
FRESH_GITHUB_REPOS: Sequence[str] = (
    # AI / LLM
    "chatchat-space/Langchain-Chatchat",
    "zhayujie/chatgpt-on-wechat",
    "infiniflow/ragflow",
    "hiyouga/LLaMA-Factory",
    "modelscope/ms-swift",
    "PaddlePaddle/PaddleOCR",
    "FunAudioLLM/CosyVoice",
    "netease-youdao/QAnything",
    "THUDM/GLM-4",
    "QwenLM/Qwen2.5",
    "cloudwego/eino",
    # macOS / iOS / Desktop
    "tw93/Pake",
    "2dust/v2rayN",
    "SagerNet/sing-box",
    "MetaCubeX/mihomo",
    "localsend/localsend",
    "exelban/stats",
    "iina/iina",
    # Frontend
    "Tencent/tdesign-vue-next",
    "vueComponent/ant-design-vue",
    "arco-design/arco-design",
    "ant-design/x",
    "vbenjs/vue-vben-admin",
    "element-plus/element-plus",
    # Cloud / Backend / DevOps
    "1Panel-dev/1Panel",
    "dromara/hutool",
    "alibaba/nacos",
    "go-kratos/kratos",
    "juicedata/juicefs",
    "rustdesk/rustdesk",
)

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
    "dev",
    "fe",
    "js",
    "java",
    "php",
    "db",
    "cloud",
    "openai",
    "claude",
    "swift",
    "ios",
    "android",
    "docker",
    "vscode",
    "design",
    "ideas",
    "jobs",
    "bb",
    "life",
)

# Direct COIG-CQIA JSONL paths on HuggingFace (beyond already-used rows in collect_community_corpus.py)
HF_COIG_JSONL_SPECS: Sequence[Tuple[str, Sequence[str]]] = (
    ("douban", (
        "douban/tv_reviews.jsonl",
        "douban/tv_synopsis_more_prompt.jsonl",
        "douban/tv_anime_synopsis_more_prompt.jsonl",
    )),
    ("xhs", ("xhs/xhs.jsonl",)),
    ("wikihow", ("wikihow/wikihow.jsonl",)),
    ("ruozhiba", ("ruozhiba/ruozhiba_ruozhiba.jsonl",)),
)

# HF COIG-CQIA paginated API specs (used for zhihu offset >= 2000)
HF_COIG_SPECS: Sequence[Tuple[str, str, int, int]] = (
    ("zhihu", "zhihu", 2000, 5631),
)

EXTRA_BOILERPLATE_SUBSTRINGS: Tuple[str, ...] = (
    "欢迎关注", "点赞收藏", "一键三连", "小红书", "原文链接", "转载请注明出处",
    "免责声明", "版权声明", "运行环境", "系统信息", "报错信息", "如下所示",
    "如下图", "代码如下", "详情请见", "点击进入", "私信联系", "扫码关注",
    "公众号", "免费送", "实力宠粉", "求点赞", "求关注", "欢迎留言",
    "感谢阅读", "以上内容", "仅供参考", "如有侵权", "联系删除",
)

# English function words that indicate half-English sentences when embedded in Chinese text
ENGLISH_STOPWORDS: Set[str] = {
    "the", "of", "in", "on", "at", "to", "for", "is", "are", "was", "were",
    "be", "been", "being", "by", "with", "from", "as", "or", "and", "but",
    "so", "it", "its", "we", "you", "he", "she", "they", "my", "your", "our",
    "his", "her", "this", "that", "these", "those", "does", "did", "have",
    "has", "had", "can", "could", "will", "would", "should", "may", "might",
    "not", "yes", "than", "then", "into", "onto", "upon", "about", "over",
    "under", "between", "among", "through", "during", "before", "after",
    "above", "below", "each", "every", "both", "few", "more", "most",
    "other", "some", "such", "only", "own", "same", "very", "just", "also",
    "here", "there", "when", "where", "why", "how", "all", "any", "who",
    "whom", "which", "what", "whose", "an", "am",
}

TRAILING_DANGLING_CHARS: Set[str] = set("和与及或把被将向以按跟比从对于")

FENCE_RE = re.compile(r"(```|~~~).*?\1", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]{1,40})`")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PATH_RE = re.compile(r"(?:[A-Za-z]:\\[^\s]+|(?<![A-Za-z0-9])/(?:[A-Za-z0-9_.-]+/){1,}[A-Za-z0-9_.-]*)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"@[A-Za-z0-9_.-]+")
ISSUE_REF_RE = re.compile(r"#\d+")
XHS_EMOJI_RE = re.compile(r"\[[^\]\n]{1,12}[RH]\]")

LINE_QUOTE_RE = re.compile(r"^\s*>+\s*")
LINE_HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
LINE_TASK_RE = re.compile(r"^\s*[-*+]\s+\[[ xX]\]\s*")
LINE_BULLET_RE = re.compile(r"^\s*[-*+•·◦▪▸▹►]+\s+")
LINE_OLIST_RE = re.compile(r"^\s*\d{1,3}[.)、．]\s*")
LINE_HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
LINE_LOG_RE = re.compile(r"^\s*(?:[\[{|]|Traceback|Error:|Exception:|at 0x|[A-Za-z_][A-Za-z0-9_]*:\s)")

CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;，,、：:\n\r\t()（）\[\]【】{}「」『』《》〈〉\"'“”‘’|/\\~—…·•]+")
EDGE_STRIP_RE = re.compile(r"^[\s.\-_*+>]+|[\s.\-_*+]+$")
STRICT_CLAUSE_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z ]+$")
STRICT_RAW_CODE_RE = re.compile(r"^[a-z]+$")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z]+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{3,}")


def normalize_expected_for_dedup(text: str) -> str:
    """Strict normalization for zero-leakage check (lowercased CJK + ASCII alnum)."""
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", text.lower())


def normalize_raw_for_dedup(raw_code: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", raw_code.lower())


def load_leak_exclusion_sets(
    paths: Sequence[Path] = LEAK_CHECK_FILES,
) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    """Return (exact_expected, norm_expected, exact_raw, norm_raw) across all reference files."""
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
                exp = str(obj.get("expected", ""))
                raw = str(obj.get("raw_code", ""))
                if exp:
                    exact_exp.add(exp)
                    norm_exp.add(normalize_expected_for_dedup(exp))
                if raw:
                    exact_raw.add(raw)
                    norm_raw.add(normalize_raw_for_dedup(raw))
    return exact_exp, norm_exp, exact_raw, norm_raw


def load_canonical_english_map(lexicon_bin_path: Path) -> Dict[str, str]:
    """Load highest-score canonical pure-alpha English casing from lexicon.bin."""
    reader = LexiconBinaryReader(lexicon_bin_path, verify_crc=False)
    best: Dict[str, Tuple[str, int]] = {}
    for lower_key, rec in reader.iter_en_entries():
        if not (rec.flags & FLAG_IS_ENGLISH):
            continue
        if not lower_key.isalpha() or not rec.text.isascii() or not rec.text.isalpha():
            continue
        if len(lower_key) != len(rec.text):
            continue
        cur = best.get(lower_key)
        if cur is None or rec.score_q > cur[1]:
            best[lower_key] = (rec.text, rec.score_q)
    return {k: v[0] for k, v in best.items()}


def http_get_json(url: str, timeout: float = 15.0) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        print(f"  [warn] GET failed {url[:90]}: {exc}", file=sys.stderr)
        return None


def fetch_github_blobs(repos: Sequence[str], pages: int = 2) -> List[str]:
    blobs: List[str] = []
    for repo in repos:
        repo_blobs = 0
        for page in range(1, pages + 1):
            proc = subprocess.run(
                [
                    "gh", "api",
                    f"repos/{repo}/issues?state=all&per_page=100&page={page}",
                    "--jq", '.[] | select(.pull_request == null) | [(.title // ""), (.body // "")] | join("\n")',
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                break
            if proc.stdout.strip():
                blobs.append(proc.stdout)
                repo_blobs += 1

            proc_c = subprocess.run(
                [
                    "gh", "api",
                    f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}",
                    "--jq", '.[] | (.body // "")',
                ],
                capture_output=True,
                text=True,
            )
            if proc_c.returncode == 0 and proc_c.stdout.strip():
                blobs.append(proc_c.stdout)
                repo_blobs += 1
        print(f"  [github] {repo}: {repo_blobs} pages fetched", file=sys.stderr)
    return blobs


def fetch_v2ex_blobs(max_reply_topics: int = 60) -> List[str]:
    blobs: List[str] = []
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
                if len(hot_topic_ids) < max_reply_topics and (item.get("replies", 0) or 0) >= 6:
                    hot_topic_ids.append(tid)
            title = str(item.get("title") or "")
            content = str(item.get("content") or "")
            if title or content:
                blobs.append(f"{title}\n{content}")
        time.sleep(0.12)

    for tid in hot_topic_ids:
        data = http_get_json(f"https://www.v2ex.com/api/replies/show.json?topic_id={tid}", timeout=10.0)
        if isinstance(data, list):
            for rep in data:
                if isinstance(rep, dict):
                    c = str(rep.get("content") or "")
                    if c:
                        blobs.append(c)
        time.sleep(0.10)
    print(f"  [v2ex] fetched {len(blobs)} posts/replies across {len(seen_ids)} topics", file=sys.stderr)
    return blobs


def fetch_hf_coig_jsonl(src_tag: str, rel_paths: Sequence[str]) -> List[str]:
    blobs: List[str] = []
    dec = json.JSONDecoder(strict=False)
    for rel_path in rel_paths:
        url = f"https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/{rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:
            print(f"  [warn] HF JSONL failed {rel_path}: {exc}", file=sys.stderr)
            continue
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
                combined = "\n".join(
                    str(rw.get(k) or "") for k in ("instruction", "input", "output") if str(rw.get(k) or "").strip()
                )
                if combined:
                    blobs.append(combined)
    print(f"  [hf:{src_tag}] fetched {len(blobs)} rows from {len(rel_paths)} JSONL file(s)", file=sys.stderr)
    return blobs


def fetch_hf_coig_range(config: str, start_offset: int, end_offset: int) -> List[str]:
    blobs: List[str] = []
    offset = start_offset
    page_size = 100
    while offset < end_offset:
        length = min(page_size, end_offset - offset)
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
                blobs.append(combined)
        offset += len(rows)
        if len(rows) < length:
            break
        time.sleep(0.06)
    print(f"  [hf:{config}] fetched {len(blobs)} rows (offset {start_offset}..{offset})", file=sys.stderr)
    return blobs


def strip_markdown_noise(raw_text: str) -> str:
    """Clean raw Markdown / community text while preserving clause boundaries."""
    if not raw_text:
        return ""
    text = html.unescape(raw_text)
    text = FENCE_RE.sub("\n", text)
    text = MD_IMAGE_RE.sub("\n", text)
    text = MD_LINK_RE.sub(lambda m: m.group(1) if "http" not in m.group(1).lower() else "\n", text)
    text = URL_RE.sub("\n", text)
    text = EMAIL_RE.sub("\n", text)
    text = PATH_RE.sub("\n", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = ISSUE_REF_RE.sub(" ", text)
    text = XHS_EMOJI_RE.sub(" ", text)
    text = INLINE_CODE_RE.sub(
        lambda m: f" {m.group(1).strip()} " if re.fullmatch(r"[A-Za-z]{2,18}", m.group(1).strip()) else "\n",
        text,
    )
    text = text.replace("**", "").replace("__", "").replace("~~", "")

    cleaned_lines: List[str] = []
    for line in text.splitlines():
        if LINE_HR_RE.match(line) or LINE_LOG_RE.match(line):
            cleaned_lines.append("")
            continue
        cur = line
        for _ in range(4):
            nxt = LINE_QUOTE_RE.sub("", cur)
            nxt = LINE_HEADING_RE.sub("", nxt)
            nxt = LINE_TASK_RE.sub("", nxt)
            nxt = LINE_BULLET_RE.sub("", nxt)
            nxt = LINE_OLIST_RE.sub("", nxt)
            if nxt == cur:
                break
            cur = nxt
        cleaned_lines.append(cur.strip())
    return "\n".join(cleaned_lines)


def canonicalize_english_tokens(
    clause: str,
    en_known: Set[str],
    en_canonical: Dict[str, str],
) -> Optional[str]:
    """Validate English tokens and normalize sloppy all-lowercase proper nouns/acronyms."""
    tokens = EN_WORD_RE.findall(clause)
    if len(tokens) > 3:
        return None
    for tok in tokens:
        if len(tok) < 2 or len(tok) > 18:
            return None
        low = tok.lower()
        if low in ENGLISH_STOPWORDS:
            return None
        if low not in en_known:
            return None

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        low = tok.lower()
        canon = en_canonical.get(low)
        if not canon:
            return tok
        # Normalize sloppy all-lowercase proper nouns/acronyms (e.g. macos -> macOS, api -> API)
        if tok.islower() and any(c.isupper() for c in canon):
            return canon
        # Normalize shouting ALL-CAPS regular words (e.g. ERROR -> error)
        if tok.isupper() and len(tok) >= 4 and canon.islower():
            return canon
        return tok

    return EN_WORD_RE.sub(_replace, clause)


def extract_strict_clauses(
    blob: str,
    en_known: Set[str],
    en_canonical: Dict[str, str],
) -> List[Tuple[str, str]]:
    """Extract (clean_context, clean_clause) pairs strictly valid for single-IME-burst typing."""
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
        if cjk_count < 3 or len(s) < 4 or len(s) > 24:
            prev_clean = s[-24:] if cjk_count >= 3 and len(s) <= 28 else ""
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
        if any(bp in s for bp in TEMPLATE_BOILERPLATE_SUBSTRINGS) or any(
            bp in s for bp in EXTRA_BOILERPLATE_SUBSTRINGS
        ):
            prev_clean = ""
            continue

        canon_s = canonicalize_english_tokens(s, en_known, en_canonical)
        if canon_s is None:
            prev_clean = ""
            continue
        canon_s = normalize_pangu(canon_s)
        if len(canon_s) < 4 or len(canon_s) > 24:
            prev_clean = ""
            continue

        ctx = prev_clean[-24:] if prev_clean else ""
        results.append((ctx, canon_s))
        prev_clean = canon_s[-24:]

    return results


def classify_blind_clause(clause: str, raw_code: str) -> str:
    """Classify into the 6 target evaluation categories."""
    en_tokens = EN_WORD_RE.findall(clause)
    if not en_tokens:
        for tok in ("ui", "ts", "go", "ai", "ci", "db", "pr", "pm"):
            if tok in raw_code:
                return "short_code_disambig_cn"
        return "pure_chinese"

    if any(t.lower() in SHORT_TECH_ACRONYMS for t in en_tokens):
        return "short_code_disambig_en"
    if len(en_tokens) >= 2:
        return "mixed_multi_en"
    if any(any(ch.isupper() for ch in t) for t in en_tokens):
        return "proper_noun_casing"
    return "mixed_single_en"


def build_encoder(lexicon_bin_path: Path) -> PhraseFirstXiaoheEncoder:
    enc = PhraseFirstXiaoheEncoder(lexicon_bin_path)
    # Standalone '得' (when not matched inside phrases like 总得/还得) is structural 'de'
    enc.char_to_code["得"] = "de"
    return enc


def collect_all_blobs(cache_path: Optional[Path], refresh: bool) -> Dict[str, List[str]]:
    if cache_path and cache_path.exists() and not refresh:
        print(f"Loading cached raw blobs from {cache_path}...", file=sys.stderr)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    raw_by_source: Dict[str, List[str]] = {}
    print("Fetching GitHub issues & comments via gh CLI...", file=sys.stderr)
    raw_by_source["github"] = fetch_github_blobs(FRESH_GITHUB_REPOS, pages=2)

    print("Fetching V2EX topics & replies...", file=sys.stderr)
    raw_by_source["v2ex"] = fetch_v2ex_blobs(max_reply_topics=60)

    for src_tag, cfg, start_off, end_off in HF_COIG_SPECS:
        print(f"Fetching HuggingFace COIG-CQIA/{cfg} [{start_off}:{end_off}]...", file=sys.stderr)
        raw_by_source[src_tag] = fetch_hf_coig_range(cfg, start_off, end_off)

    for src_tag, rel_paths in HF_COIG_JSONL_SPECS:
        print(f"Fetching HuggingFace COIG-CQIA/{src_tag} JSONL...", file=sys.stderr)
        raw_by_source[src_tag] = fetch_hf_coig_jsonl(src_tag, rel_paths)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(raw_by_source, ensure_ascii=False), encoding="utf-8")
        print(f"Saved raw blobs cache to {cache_path}", file=sys.stderr)
    return raw_by_source


def stratify_select(
    candidates_by_source: Dict[str, List[Dict[str, Any]]],
    target_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Select balanced cases across >=4 sources, 50/50 mixed vs CN, and >=500 long clauses."""
    rng = random.Random(seed)

    # Desired category ratios: 50% mixed (4 categories), 50% pure/ambig CN (2 categories)
    cat_targets: Dict[str, int] = {
        "proper_noun_casing": int(round(target_total * 0.17)),
        "mixed_single_en": int(round(target_total * 0.14)),
        "mixed_multi_en": int(round(target_total * 0.11)),
        "short_code_disambig_en": int(round(target_total * 0.08)),
        "pure_chinese": int(round(target_total * 0.30)),
        "short_code_disambig_cn": int(round(target_total * 0.20)),
    }
    # Fix rounding so sum == target_total
    cat_targets["pure_chinese"] += target_total - sum(cat_targets.values())

    # Preferred source targets (sum == target_total across 6 core sources + optional ruozhiba)
    source_caps: Dict[str, int] = {
        "github": int(round(target_total * 0.22)),
        "v2ex": int(round(target_total * 0.22)),
        "zhihu": int(round(target_total * 0.18)),
        "douban": int(round(target_total * 0.13)),
        "xhs": int(round(target_total * 0.12)),
        "wikihow": int(round(target_total * 0.10)),
        "ruozhiba": int(round(target_total * 0.03)),
    }

    # Build shuffled pools per (category, source), interleaving longer clauses (>=14) early
    pools: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for src, rows in candidates_by_source.items():
        for r in rows:
            pools[(str(r["category"]), src)].append(r)

    for key, items in pools.items():
        long_items = [x for x in items if len(str(x["raw_code"])) >= 14]
        short_items = [x for x in items if len(str(x["raw_code"])) < 14]
        rng.shuffle(long_items)
        rng.shuffle(short_items)
        merged: List[Dict[str, Any]] = []
        li = si = 0
        while li < len(long_items) or si < len(short_items):
            if li < len(long_items):
                merged.append(long_items[li])
                li += 1
            if si < len(short_items):
                merged.append(short_items[si])
                si += 1
        pools[key] = merged

    selected: List[Dict[str, Any]] = []
    selected_ids_seen: Set[str] = set()
    src_counts: collections.Counter[str] = collections.Counter()
    cat_counts: collections.Counter[str] = collections.Counter()

    sources = sorted(candidates_by_source.keys())

    # Pass 1: fill each category (smallest-first) round-robin across under-represented sources
    cat_order = (
        "short_code_disambig_en",
        "mixed_multi_en",
        "mixed_single_en",
        "proper_noun_casing",
        "short_code_disambig_cn",
        "pure_chinese",
    )
    for cat in cat_order:
        target_n = cat_targets[cat]
        while cat_counts[cat] < target_n:
            progressed = False
            ordered_srcs = sorted(
                sources,
                key=lambda s: (src_counts[s] / max(source_caps.get(s, 100), 1), s),
            )
            for src in ordered_srcs:
                if cat_counts[cat] >= target_n:
                    break
                pool = pools[(cat, src)]
                while pool:
                    cand = pool.pop(0)
                    exp_key = str(cand["expected"])
                    if exp_key in selected_ids_seen:
                        continue
                    selected_ids_seen.add(exp_key)
                    selected.append(cand)
                    src_counts[src] += 1
                    cat_counts[cat] += 1
                    progressed = True
                    break
            if not progressed:
                break

    # Pass 2: if any category fell short (e.g. a mixed category), top up from same super-group
    # (mixed vs CN) or remaining pools while keeping 45-55% mixed balance
    mixed_cats = ("proper_noun_casing", "mixed_single_en", "mixed_multi_en", "short_code_disambig_en")
    cn_cats = ("pure_chinese", "short_code_disambig_cn")

    def _fill_from(allowed_cats: Sequence[str], needed: int) -> None:
        nonlocal selected
        if needed <= 0:
            return
        candidates: List[Dict[str, Any]] = []
        for c in allowed_cats:
            for src in sources:
                candidates.extend(pools[(c, src)])
        # Prefer under-represented sources and longer clauses
        candidates.sort(
            key=lambda r: (
                src_counts[str(r["source"])] / max(source_caps.get(str(r["source"]), 200), 1),
                0 if len(str(r["raw_code"])) >= 14 else 1,
            )
        )
        added = 0
        for cand in candidates:
            if added >= needed:
                break
            exp_key = str(cand["expected"])
            if exp_key in selected_ids_seen:
                continue
            selected_ids_seen.add(exp_key)
            selected.append(cand)
            src_counts[str(cand["source"])] += 1
            cat_counts[str(cand["category"])] += 1
            added += 1

    mixed_target = sum(cat_targets[c] for c in mixed_cats)
    mixed_cur = sum(cat_counts[c] for c in mixed_cats)
    if mixed_cur < mixed_target:
        _fill_from(mixed_cats, mixed_target - mixed_cur)

    cn_target = target_total - sum(cat_counts[c] for c in mixed_cats)
    cn_cur = sum(cat_counts[c] for c in cn_cats)
    if cn_cur < cn_target:
        _fill_from(cn_cats, cn_target - cn_cur)

    if len(selected) < target_total:
        _fill_from(list(cat_targets.keys()), target_total - len(selected))

    # Ensure >= 500 clauses have len(raw_code) >= 14; if short, swap shorter pure_chinese/mixed items
    long_count = sum(1 for r in selected if len(str(r["raw_code"])) >= 14)
    if long_count < 550:
        for cat in list(cat_targets.keys()):
            if long_count >= 550:
                break
            extra_long: List[Dict[str, Any]] = []
            for src in sources:
                extra_long.extend(
                    r for r in pools[(cat, src)]
                    if len(str(r["raw_code"])) >= 14 and str(r["expected"]) not in selected_ids_seen
                )
            rng.shuffle(extra_long)
            for idx, r in enumerate(selected):
                if not extra_long or long_count >= 550:
                    break
                if str(r["category"]) == cat and len(str(r["raw_code"])) < 14:
                    rep = extra_long.pop()
                    selected_ids_seen.add(str(rep["expected"]))
                    selected[idx] = rep
                    long_count += 1

    rng.shuffle(selected)
    return selected[:target_total]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean zero-leakage wild blind evaluation dataset.")
    parser.add_argument("--lexicon-bin", type=Path, default=DEFAULT_LEXICON_BIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-total", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--refresh", action="store_true", help="Ignore raw blob cache and re-fetch from sources")
    args = parser.parse_args()

    if not args.lexicon_bin.exists():
        print(f"Error: lexicon.bin not found at {args.lexicon_bin}", file=sys.stderr)
        return 2

    print("Loading leak-check exclusion sets...", file=sys.stderr)
    excl_exact_exp, excl_norm_exp, excl_exact_raw, excl_norm_raw = load_leak_exclusion_sets()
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

    raw_by_source = collect_all_blobs(args.cache_path, refresh=args.refresh)

    seen_norm_exp: Set[str] = set(excl_norm_exp)
    seen_norm_raw: Set[str] = set(excl_norm_raw)
    candidates_by_source: Dict[str, List[Dict[str, Any]]] = {}

    for src, blobs in raw_by_source.items():
        src_rows: List[Dict[str, Any]] = []
        cat_ctr: collections.Counter[str] = collections.Counter()
        for blob in blobs:
            for ctx, clause in extract_strict_clauses(blob, encoder.en_known, en_canonical):
                norm_e = normalize_expected_for_dedup(clause)
                if not norm_e or norm_e in seen_norm_exp:
                    continue
                raw_code = encoder.encode_clause(clause)
                if raw_code is None or not STRICT_RAW_CODE_RE.fullmatch(raw_code):
                    continue
                if len(raw_code) < 8 or len(raw_code) > 32:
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
                        "source": src,
                        "category": cat,
                        "context": ctx,
                        "hotwords": [],
                        "raw_code": raw_code,
                        "expected": clause,
                    }
                )
        candidates_by_source[src] = src_rows
        mixed_cnt = sum(
            cat_ctr[c]
            for c in ("proper_noun_casing", "mixed_single_en", "mixed_multi_en", "short_code_disambig_en")
        )
        print(
            f"  [pool:{src:8s}] total={len(src_rows):5d} | mixed={mixed_cnt:4d} "
            f"| cats={dict(sorted(cat_ctr.items()))}",
            file=sys.stderr,
        )

    selected = stratify_select(candidates_by_source, target_total=args.target_total, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(selected, 1):
            out_row = {
                "id": f"wb_{idx:04d}",
                "source": row["source"],
                "category": row["category"],
                "context": row["context"],
                "hotwords": [],
                "raw_code": row["raw_code"],
                "expected": row["expected"],
            }
            fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")

    # Summary & leak verification
    src_summary = collections.Counter(str(r["source"]) for r in selected)
    cat_summary = collections.Counter(str(r["category"]) for r in selected)
    mixed_total = sum(
        cat_summary[c]
        for c in ("proper_noun_casing", "mixed_single_en", "mixed_multi_en", "short_code_disambig_en")
    )
    long_total = sum(1 for r in selected if len(str(r["raw_code"])) >= 14)

    overlap_exp = sum(1 for r in selected if normalize_expected_for_dedup(str(r["expected"])) in excl_norm_exp)
    overlap_raw = sum(1 for r in selected if normalize_raw_for_dedup(str(r["raw_code"])) in excl_norm_raw)

    print(f"\nWrote {len(selected)} cases -> {args.out}", file=sys.stderr)
    print(f"  Sources ({len(src_summary)}): {dict(sorted(src_summary.items()))}", file=sys.stderr)
    print(f"  Categories ({len(cat_summary)}): {dict(sorted(cat_summary.items()))}", file=sys.stderr)
    print(
        f"  Mixed: {mixed_total}/{len(selected)} ({100.0 * mixed_total / max(len(selected), 1):.1f}%) "
        f"| Long (>=14 keys): {long_total}/{len(selected)}",
        file=sys.stderr,
    )
    print(
        f"  Leak check vs reference datasets: overlap_expected={overlap_exp}, overlap_raw_code={overlap_raw}",
        file=sys.stderr,
    )
    if overlap_exp != 0 or overlap_raw != 0:
        print("ERROR: Leakage detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
