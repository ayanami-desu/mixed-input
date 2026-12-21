"""Shared stdlib-only HTTP/GitHub/V2EX/HuggingFace corpus fetching and JSONL exclusion helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


def http_get_json(
    url: str,
    *,
    user_agent: str,
    timeout: float = 15.0,
    warn_url_limit: int = 90,
) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        label = f"{url[:warn_url_limit]}: {exc}" if warn_url_limit > 0 else type(exc).__name__
        print(f"  [warn] GET failed {label}", file=sys.stderr)
        return None


def _github_api_get_json(endpoint: str, user_agent: str = "MixedInputCorpusFetch/1.0") -> Optional[Any]:
    """Fetch a GitHub REST API endpoint via `gh api`, falling back to unauthenticated HTTPS."""
    try:
        proc = subprocess.run(
            ["gh", "api", endpoint],
            capture_output=True,
            text=True,
            timeout=25,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    url = f"https://api.github.com/{endpoint.lstrip('/')}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def fetch_github_repo_blobs(
    repo: str,
    *,
    pages: int = 2,
    since: Optional[str] = None,
) -> List[str]:
    blobs: List[str] = []
    for page in range(1, pages + 1):
        issues = _github_api_get_json(f"repos/{repo}/issues?state=all&per_page=100&page={page}")
        if not isinstance(issues, list) or not issues:
            break
        issue_lines: List[str] = []
        for item in issues:
            if not isinstance(item, dict) or item.get("pull_request") is not None:
                continue
            if since and str(item.get("created_at") or "") < since:
                continue
            title = str(item.get("title") or "")
            body = str(item.get("body") or "")
            if title or body:
                issue_lines.append(f"{title}\n{body}")
        if issue_lines:
            blobs.append("\n".join(issue_lines))

        comments = _github_api_get_json(
            f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}"
        )
        if isinstance(comments, list) and comments:
            comment_lines: List[str] = []
            for item in comments:
                if not isinstance(item, dict):
                    continue
                if since and str(item.get("created_at") or "") < since:
                    continue
                body = str(item.get("body") or "")
                if body:
                    comment_lines.append(body)
            if comment_lines:
                blobs.append("\n".join(comment_lines))
    return blobs


def fetch_v2ex_posts(
    nodes: Sequence[str],
    *,
    user_agent: str,
    max_reply_topics: int = 60,
    min_replies: int = 6,
    node_sleep: float = 0.12,
    reply_sleep: float = 0.10,
) -> Tuple[List[str], int]:
    blobs: List[str] = []
    seen_ids: Set[int] = set()
    hot_topic_ids: List[int] = []

    endpoints = [
        "https://www.v2ex.com/api/topics/hot.json",
        "https://www.v2ex.com/api/topics/latest.json",
    ] + [f"https://www.v2ex.com/api/topics/show.json?node_name={n}" for n in nodes]

    for url in endpoints:
        data = http_get_json(url, user_agent=user_agent, timeout=12.0)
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
                if len(hot_topic_ids) < max_reply_topics and (item.get("replies", 0) or 0) >= min_replies:
                    hot_topic_ids.append(tid)
            title = str(item.get("title") or "")
            content = str(item.get("content") or "")
            if title or content:
                blobs.append(f"{title}\n{content}")
        time.sleep(node_sleep)

    for tid in hot_topic_ids:
        data = http_get_json(
            f"https://www.v2ex.com/api/replies/show.json?topic_id={tid}",
            user_agent=user_agent,
            timeout=10.0,
        )
        if isinstance(data, list):
            for rep in data:
                if isinstance(rep, dict):
                    c = str(rep.get("content") or "")
                    if c:
                        blobs.append(c)
        time.sleep(reply_sleep)

    return blobs, len(seen_ids)


def fetch_hf_coig_rows(
    config: str,
    *,
    start_offset: int = 0,
    end_offset: int,
    user_agent: str,
    delay: float = 0.06,
) -> Tuple[List[str], int]:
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
        data = http_get_json(url, user_agent=user_agent, timeout=20.0)
        if not isinstance(data, dict):
            break
        rows = data.get("rows")
        if not isinstance(rows, list) or not rows:
            break
        for entry in rows:
            row = entry.get("row") if isinstance(entry, dict) else None
            if not isinstance(row, dict):
                continue
            combined = "\n".join(
                str(row.get(k) or "") for k in ("instruction", "input", "output") if str(row.get(k) or "").strip()
            )
            if combined:
                blobs.append(combined)
        offset += len(rows)
        if len(rows) < length:
            break
        time.sleep(delay)
    return blobs, offset


def load_jsonl_exclusions(
    paths: Sequence[Path],
    *,
    top_text_keys: Sequence[str],
    step_text_keys: Sequence[str] = (),
    norm_text_fn: Callable[[str], str],
    norm_raw_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    exact_exp: Set[str] = set()
    norm_exp: Set[str] = set()
    exact_raw: Set[str] = set()
    norm_raw: Set[str] = set()

    def _add(val: str, exact_set: Set[str], norm_set: Set[str], norm_fn: Callable[[str], str]) -> None:
        exact_set.add(val)
        n = norm_fn(val)
        if n:
            norm_set.add(n)

    def _collect_obj(obj: Dict[str, Any], text_keys: Sequence[str]) -> None:
        for key in text_keys:
            v = obj.get(key)
            if isinstance(v, str) and v.strip():
                _add(v, exact_exp, norm_exp, norm_text_fn)
        if norm_raw_fn is not None:
            raw = obj.get("raw_code")
            if isinstance(raw, str) and raw.strip():
                _add(raw, exact_raw, norm_raw, norm_raw_fn)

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
                _collect_obj(obj, top_text_keys)
                if step_text_keys and isinstance(obj.get("steps"), list):
                    for step in obj["steps"]:
                        if isinstance(step, dict):
                            _collect_obj(step, step_text_keys)
                for nested_key in ("sentences", "clauses"):
                    if isinstance(obj.get(nested_key), list):
                        for child in obj[nested_key]:
                            if isinstance(child, dict):
                                _collect_obj(child, top_text_keys)

    return exact_exp, norm_exp, exact_raw, norm_raw
