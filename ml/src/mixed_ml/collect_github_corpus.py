#!/usr/bin/env python3
"""Collect real human Chinese + Chinese-English mixed typing clauses from public GitHub issues/comments.

Zero external Python dependencies: uses `gh api` + local `lexicon.sqlite` (phrase-first MaxMatch
Xiaohe Shuangpin encoder) to build clean, deduplicated, stratified train & heldout corpora.

Usage:
  PYTHONPATH=ml/src python3 -m mixed_ml.collect_github_corpus \
    --db "$HOME/Library/Application Support/MixedInput/lexicon.sqlite" \
    --train-out ml/data/real_corpus_train.jsonl \
    --heldout-out ml/data/real_corpus_heldout.jsonl \
    --target-total 3000 --heldout-size 500
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_DB = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.sqlite"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_OUT = REPO_ROOT / "ml" / "data" / "real_corpus_train.jsonl"
DEFAULT_HELDOUT_OUT = REPO_ROOT / "ml" / "data" / "real_corpus_heldout.jsonl"

# Active Chinese-first open-source repos spanning AI/LLM, Frontend/UI, Backend/Go/Rust, macOS/IME, Notes/Daily
DEFAULT_REPOS: Sequence[str] = (
    "lobehub/lobe-chat",
    "langgenius/dify",
    "CherryHQ/cherry-studio",
    "iDvel/rime-ice",
    "clash-verge-rev/clash-verge-rev",
    "siyuan-note/siyuan",
    "ant-design/ant-design",
    "halo-dev/halo",
    "alist-org/alist",
    "ChatGPTNextWeb/NextChat",
    "RSSNext/Folo",
    "AUTOMATIC1111/stable-diffusion-webui",
)

SHORT_TECH_ACRONYMS: Set[str] = {
    "ui", "ts", "go", "ai", "js", "os", "pr", "db", "ml", "pm", "ux",
    "ci", "cd", "qa", "kv", "vm", "io", "ip", "id", "api", "sdk", "llm", "mcp",
}

TEMPLATE_BOILERPLATE_SUBSTRINGS: Tuple[str, ...] = (
    "复现步骤", "预期行为", "实际行为", "问题描述", "环境信息", "补充信息",
    "请描述", "是否已搜索", "确认已阅读", "最新版本", "截图如下", "日志如下",
    "系统版本", "浏览器版本", "重现步骤", "期望结果", "实际结果", "相关日志",
    "点击查看", "详见", "如下图所示", "如图所示", "感谢反馈", "谢谢反馈",
    "请提供", "麻烦提供", "参考文档", "见附件", "详见下方", "如下报错",
)

CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`\n]{1,40})`")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
MENTION_RE = re.compile(r"@[A-Za-z0-9_-]+")
ISSUE_REF_RE = re.compile(r"#\d+")
CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;，,、：:\n\r\t()（）\[\]【】\"'“”‘’《》<>|]+")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
VALID_CLAUSE_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9 ._-]+$")
EN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]*")
LONG_DIGITS_RE = re.compile(r"\d{5,}")
MIXED_COMPOUND_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][\u4e00-\u9fff]")


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF


def is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def normalize_pangu(text: str) -> str:
    """Normalize whitespace and apply consistent Pangu spacing matching MixedTextFormatter."""
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) < 2:
        return s
    # First remove spaces around single-uppercase-letter CJK compounds (`在 B站` -> `在B站`, `U 盘` -> `U盘`)
    s = re.sub(r"([\u4e00-\u9fff])\s+([A-Z][\u4e00-\u9fff])", r"\1\2", s)
    s = re.sub(r"(?<![A-Za-z0-9])([A-Z])\s+([\u4e00-\u9fff])", r"\1\2", s)
    # Remove spaces between two CJK characters
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)

    chars = list(s)
    out: List[str] = []
    for idx, ch in enumerate(chars):
        if idx > 0:
            prev = chars[idx - 1]
            needs = (is_cjk(prev) and is_ascii_alnum(ch)) or (is_ascii_alnum(prev) and is_cjk(ch))
            if needs:
                single_upper_before_cjk = (
                    prev.isascii() and prev.isupper() and is_cjk(ch)
                    and (idx == 1 or not is_ascii_alnum(chars[idx - 2]))
                )
                cjk_before_single_upper_compound = (
                    is_cjk(prev) and ch.isascii() and ch.isupper()
                    and idx + 1 < len(chars) and is_cjk(chars[idx + 1])
                )
                if not single_upper_before_cjk and not cjk_before_single_upper_compound:
                    out.append(" ")
        out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


class PhraseFirstXiaoheEncoder:
    """Zero-dependency phrase-first MaxMatch Xiaohe Shuangpin encoder backed by lexicon.sqlite."""

    def __init__(self, db_path: Path) -> None:
        self.phrase_to_code: Dict[str, str] = {}
        self.char_to_code: Dict[str, str] = {}
        self.mixed_to_code: Dict[str, str] = {}
        self.en_known: Set[str] = set()
        self.max_phrase_len = 6

        conn = sqlite3.connect(str(db_path))
        try:
            # Load top-weight single-char codes
            best_char_w: Dict[str, int] = {}
            for text, sp_code, weight in conn.execute(
                "SELECT text, sp_code, weight FROM cn_entries WHERE length(sp_code) = 2"
            ):
                if len(text) == 1 and is_cjk(text):
                    if weight > best_char_w.get(text, -1):
                        best_char_w[text] = weight
                        self.char_to_code[text] = sp_code.lower()

            # Load top-weight 2..6 char Chinese phrase codes (resolves polyphones accurately!)
            best_phrase_w: Dict[str, int] = {}
            for text, sp_code, weight in conn.execute(
                "SELECT text, sp_code, weight FROM cn_entries WHERE length(sp_code) BETWEEN 4 AND 12 AND length(sp_code) % 2 = 0"
            ):
                if 2 <= len(text) <= self.max_phrase_len and len(sp_code) == len(text) * 2:
                    if weight > best_phrase_w.get(text, -1):
                        best_phrase_w[text] = weight
                        self.phrase_to_code[text] = sp_code.lower()

            # Load mixed CN-EN compounds (e.g. U盘 -> upj, B站 -> bvj)
            best_mix_w: Dict[str, int] = {}
            for text, sp_code, weight in conn.execute(
                "SELECT text, sp_code, weight FROM cn_entries WHERE pinyin = sp_code AND (length(sp_code) % 2 = 1 OR text GLOB '*[A-Za-z0-9]*')"
            ):
                if any(ch.isascii() and ch.isalnum() for ch in text) and any(is_cjk(ch) for ch in text):
                    if weight > best_mix_w.get(text, -1):
                        best_mix_w[text] = weight
                        self.mixed_to_code[text] = sp_code.lower()

            for (lower_key,) in conn.execute("SELECT lower_key FROM en_entries"):
                self.en_known.add(lower_key)
        finally:
            conn.close()

        # Override high-frequency tech polyphones to be 100% accurate
        overrides = {
            "微调": "wwtc",
            "重构": "isgz",
            "重排": "ispk",
            "重启": "isqi",
            "重复": "isfu",
            "重新": "isxb",
            "重要": "vsyc",
            "调参": "tccj",
            "调试": "tcui",
            "回调": "hvdc",
            "加载": "jizd",
            "卸载": "xpzd",
            "下载": "xxzd",
            "缓存": "hrcy",
            "长词组": "ihcizu",
            "长文本": "ihwfbf",
            "长度": "ihdu",
            "行号": "hhhcl"[:4],
        }
        for phrase, code in overrides.items():
            if len(code) == len(phrase) * 2:
                self.phrase_to_code[phrase] = code
        self.phrase_to_code["行号"] = "hhhc"
        self.phrase_to_code["行业"] = "hhye"
        self.phrase_to_code["银行"] = "ybhh"

    def encode_clause(self, clause: str) -> Optional[str]:
        """Encode a clean mixed CN/EN clause into lowercase Xiaohe Shuangpin + English stream."""
        n = len(clause)
        i = 0
        parts: List[str] = []

        while i < n:
            ch = clause[i]
            if ch == " ":
                i += 1
                continue

            # 1. Mixed CN-EN compound match (e.g. U盘, B站, T恤, X光)
            matched_mix = False
            for length in (4, 3, 2):
                if i + length <= n:
                    sub = clause[i : i + length]
                    code = self.mixed_to_code.get(sub)
                    if code is not None:
                        parts.append(code)
                        i += length
                        matched_mix = True
                        break
            if matched_mix:
                continue

            # 2. CJK run: phrase-first MaxMatch
            if is_cjk(ch):
                j = i
                while j < n and is_cjk(clause[j]):
                    j += 1
                run = clause[i:j]
                p = 0
                rlen = len(run)
                while p < rlen:
                    matched = None
                    for l in range(min(self.max_phrase_len, rlen - p), 1, -1):
                        code = self.phrase_to_code.get(run[p : p + l])
                        if code is not None:
                            matched = (l, code)
                            break
                    if matched is not None:
                        parts.append(matched[1])
                        p += matched[0]
                    else:
                        c = self.char_to_code.get(run[p])
                        if c is None:
                            return None
                        parts.append(c)
                        p += 1
                i = j
                continue

            # 3. ASCII token (English word / version / domain / number)
            if ch.isascii() and (ch.isalnum() or ch in "._-"):
                j = i
                while j < n and clause[j].isascii() and (clause[j].isalnum() or clause[j] in "._-"):
                    j += 1
                tok = clause[i:j]
                # Keep lowercase typed code (simulate no-Shift typing) unless explicit CamelCase/Upper > 1
                parts.append(tok.lower())
                i = j
                continue

            return None

        raw = "".join(parts)
        return raw if len(raw) >= 4 else None


def clean_markdown_to_clauses(body: str) -> List[Tuple[str, str]]:
    """Return list of (preceding_context, clean_clause) extracted from raw Markdown text."""
    if not body:
        return []
    text = CODE_BLOCK_RE.sub("\n", body)
    text = MD_IMAGE_RE.sub(" ", text)
    text = MD_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub("\n", text)
    text = HTML_TAG_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = ISSUE_REF_RE.sub(" ", text)
    # Keep short inline code (e.g. `Docker`, `macOS`, `npm run build`), drop long code snippets
    text = INLINE_CODE_RE.sub(lambda m: f" {m.group(1).strip()} " if len(m.group(1).strip().split()) <= 2 else "\n", text)

    raw_clauses = CLAUSE_SPLIT_RE.split(text)
    results: List[Tuple[str, str]] = []
    prev_clean = ""

    for seg in raw_clauses:
        cleaned = normalize_pangu(seg)
        if not cleaned:
            continue
        if not VALID_CLAUSE_RE.fullmatch(cleaned):
            prev_clean = ""
            continue
        if LONG_DIGITS_RE.search(cleaned):
            prev_clean = ""
            continue
        if any(bp in cleaned for bp in TEMPLATE_BOILERPLATE_SUBSTRINGS):
            prev_clean = ""
            continue

        cjk_count = len(CJK_RE.findall(cleaned))
        en_tokens = EN_TOKEN_RE.findall(cleaned)
        # Require meaningful Chinese content (or clear mixed phrase), reasonable length (4..18 logical units)
        logical_len = cjk_count + len(en_tokens) * 2
        if cjk_count < 3 or logical_len < 4 or logical_len > 20 or len(cleaned) > 36:
            prev_clean = cleaned[-28:] if cjk_count >= 2 else ""
            continue
        # Reject clauses with stray single lowercase ASCII letters like `a` or `x`
        if any(len(t) == 1 and t.islower() for t in en_tokens):
            prev_clean = cleaned[-28:]
            continue
        # Reject weird long gibberish ASCII tokens (> 18 chars) or underscore-heavy identifiers
        if any(len(t) > 18 or t.count("_") >= 2 for t in en_tokens):
            prev_clean = cleaned[-28:]
            continue

        ctx = prev_clean[-28:] if prev_clean else ""
        results.append((ctx, cleaned))
        prev_clean = cleaned[-28:]

    return results


def classify_clause(clause: str, raw_code: str, en_known: Set[str]) -> str:
    en_tokens = EN_TOKEN_RE.findall(clause)
    if not en_tokens:
        # Check if raw_code contains high-conflict 2-letter Xiaohe syllables like `ui`/`ts`/`go`/`ai`/`ci`
        for tok in ("ui", "ts", "go", "ai", "ci", "db", "pr", "pm"):
            if tok in raw_code:
                return "short_code_disambig_cn"
        return "pure_chinese"

    if MIXED_COMPOUND_RE.search(clause):
        return "mixed_cn_en_compounds"

    if any(("." in t or "-" in t) and any(ch.isdigit() for ch in t) or ("." in t and len(t) >= 4) for t in en_tokens):
        return "punctuation_url"

    if any(t.lower() in SHORT_TECH_ACRONYMS for t in en_tokens):
        return "short_code_disambig_en"

    if len(en_tokens) >= 2:
        return "mixed_multi_en"

    if any(any(ch.isupper() for ch in t) for t in en_tokens):
        return "proper_noun_casing"

    return "mixed_single_en"


def fetch_repo_texts(repo: str, pages: int = 2) -> List[str]:
    texts: List[str] = []
    for page in range(1, pages + 1):
        cmd = [
            "gh", "api",
            f"repos/{repo}/issues?state=all&per_page=100&page={page}",
            "--jq", '.[] | select(.pull_request == null) | [(.title // ""), (.body // "")] | join("\n")',
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            break
        if proc.stdout.strip():
            texts.append(proc.stdout)

        # Also pull recent issue comments (more conversational, closer to real chat/typing)
        cmd_c = [
            "gh", "api",
            f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}",
            "--jq", '.[] | (.body // "")',
        ]
        proc_c = subprocess.run(cmd_c, capture_output=True, text=True)
        if proc_c.returncode == 0 and proc_c.stdout.strip():
            texts.append(proc_c.stdout)
    return texts


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect real Chinese-English mixed corpus from GitHub via gh CLI.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--heldout-out", type=Path, default=DEFAULT_HELDOUT_OUT)
    parser.add_argument("--pages", type=int, default=2, help="API pages per repo (100 items/page)")
    parser.add_argument("--target-total", type=int, default=3000)
    parser.add_argument("--heldout-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.db.exists():
        print(f"Error: lexicon DB not found at {args.db}", file=sys.stderr)
        return 2

    encoder = PhraseFirstXiaoheEncoder(args.db)
    print(
        f"Loaded encoder: {len(encoder.char_to_code)} chars, "
        f"{len(encoder.phrase_to_code)} phrases, {len(encoder.mixed_to_code)} mixed compounds",
        file=sys.stderr,
    )

    by_category: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
    seen_expected: Set[str] = set()
    seen_raw: Set[str] = set()

    for repo in DEFAULT_REPOS:
        blobs = fetch_repo_texts(repo, pages=args.pages)
        repo_added = 0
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
                by_category[cat].append(
                    {
                        "category": cat,
                        "context": ctx,
                        "hotwords": [],
                        "raw_code": raw_code,
                        "expected": clause,
                        "source_repo": repo,
                    }
                )
                repo_added += 1
        print(f"  {repo}: +{repo_added} clean clauses", file=sys.stderr)

    print("\nRaw collected counts by category:", file=sys.stderr)
    for cat, items in sorted(by_category.items()):
        print(f"  - {cat}: {len(items)}", file=sys.stderr)

    # Stratified sampling so pure Chinese and mixed categories stay balanced
    rng = random.Random(args.seed)
    target_ratios: Dict[str, float] = {
        "pure_chinese": 0.24,
        "short_code_disambig_cn": 0.14,
        "short_code_disambig_en": 0.20,
        "proper_noun_casing": 0.18,
        "mixed_multi_en": 0.12,
        "mixed_single_en": 0.06,
        "punctuation_url": 0.04,
        "mixed_cn_en_compounds": 0.02,
    }

    selected: List[Dict[str, object]] = []
    remaining_pool: List[Dict[str, object]] = []
    for cat, items in by_category.items():
        rng.shuffle(items)
        quota = int(args.target_total * target_ratios.get(cat, 0.05))
        take = min(len(items), max(quota, 1))
        selected.extend(items[:take])
        remaining_pool.extend(items[take:])

    if len(selected) < args.target_total and remaining_pool:
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[: args.target_total - len(selected)])

    # Deterministic split into heldout & train stratified by category
    rng.shuffle(selected)
    heldout_ratio = min(0.35, max(0.10, args.heldout_size / max(len(selected), 1)))
    grouped_sel: Dict[str, List[Dict[str, object]]] = collections.defaultdict(list)
    for row in selected:
        grouped_sel[str(row["category"])].append(row)

    heldout: List[Dict[str, object]] = []
    train: List[Dict[str, object]] = []
    for cat, items in sorted(grouped_sel.items()):
        h_n = max(1, int(round(len(items) * heldout_ratio))) if len(items) >= 4 else 0
        heldout.extend(items[:h_n])
        train.extend(items[h_n:])

    rng.shuffle(heldout)
    rng.shuffle(train)

    args.train_out.parent.mkdir(parents=True, exist_ok=True)
    args.heldout_out.parent.mkdir(parents=True, exist_ok=True)

    with args.train_out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(train, 1):
            out = {"id": f"gh_tr_{idx:04d}", **{k: v for k, v in row.items() if k != "source_repo"}}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    with args.heldout_out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(heldout, 1):
            out = {"id": f"gh_ho_{idx:04d}", **{k: v for k, v in row.items() if k != "source_repo"}}
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(
        f"\nWrote {len(train)} train -> {args.train_out}\n"
        f"Wrote {len(heldout)} heldout -> {args.heldout_out}",
        file=sys.stderr,
    )
    print("\nHeldout category breakdown:", file=sys.stderr)
    ho_counts = collections.Counter(str(r["category"]) for r in heldout)
    for cat, cnt in sorted(ho_counts.items()):
        print(f"  - {cat}: {cnt}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
