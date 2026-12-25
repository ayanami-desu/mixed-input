"""Shared stdlib-only HTTP/GitHub/V2EX/HuggingFace corpus fetching and JSONL exclusion helpers."""

from __future__ import annotations

import email.utils
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any


def _format_warn_label(url: str, exc: Exception, warn_url_limit: int) -> str:
    return f"{url[:warn_url_limit]}: {exc}" if warn_url_limit > 0 else type(exc).__name__


def http_get_text(
    url: str,
    *,
    user_agent: str,
    timeout: float = 15.0,
    retries: int = 0,
    warn_url_limit: int = 90,
) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    max_retries = max(0, retries)
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                retry_after_str = retry_after.strip() if isinstance(retry_after, str) else ""
                wait_s = float(retry_after_str) if retry_after_str.isdigit() else 4.0 * (attempt + 1)
                time.sleep(min(wait_s, 15.0))
                continue
            if attempt < max_retries and exc.code >= 500:
                time.sleep(1.0 * (attempt + 1))
                continue
            label = _format_warn_label(url, exc, warn_url_limit)
            print(f"  [warn] GET failed {label}", file=sys.stderr)
            return None
        except Exception as exc:
            if attempt < max_retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            label = _format_warn_label(url, exc, warn_url_limit)
            print(f"  [warn] GET failed {label}", file=sys.stderr)
            return None
    return None


def http_get_json(
    url: str,
    *,
    user_agent: str,
    timeout: float = 15.0,
    retries: int = 0,
    warn_url_limit: int = 90,
) -> Any | None:
    raw = http_get_text(
        url,
        user_agent=user_agent,
        timeout=timeout,
        retries=retries,
        warn_url_limit=warn_url_limit,
    )
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception as exc:
        label = _format_warn_label(url, exc, warn_url_limit)
        print(f"  [warn] JSON parse failed {label}", file=sys.stderr)
        return None


def fetch_github_repo_blobs(
    repo: str,
    *,
    pages: int = 2,
    since: str | None = None,
) -> list[str]:
    blobs: list[str] = []
    if since:
        issue_jq = (
            f'.[] | select(.pull_request == null and (.created_at // "") >= "{since}") '
            '| [(.title // ""), (.body // "")] | join("\n")'
        )
        comment_jq = f'.[] | select((.created_at // "") >= "{since}") | (.body // "")'
    else:
        issue_jq = '.[] | select(.pull_request == null) | [(.title // ""), (.body // "")] | join("\n")'
        comment_jq = '.[] | (.body // "")'

    for page in range(1, pages + 1):
        proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/issues?state=all&per_page=100&page={page}", "--jq", issue_jq],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            break
        if proc.stdout.strip():
            blobs.append(proc.stdout)

        proc_c = subprocess.run(
            [
                "gh",
                "api",
                f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}",
                "--jq",
                comment_jq,
            ],
            capture_output=True,
            text=True,
        )
        if proc_c.returncode == 0 and proc_c.stdout.strip():
            blobs.append(proc_c.stdout)
    return blobs


def _iso_date_from_timestamp(value: Any) -> tuple[str, str]:
    """Return `(iso_datetime, YYYY-MM-DD)` from an ISO string, RFC-2822 date, or Unix timestamp."""
    if value is None:
        return "", ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.strftime("%Y-%m-%d")
        except (OverflowError, OSError, ValueError):
            return "", ""
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return "", ""
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.strftime("%Y-%m-%d")
        except ValueError:
            pass
        try:
            dt = email.utils.parsedate_to_datetime(s)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.strftime("%Y-%m-%d")
        except (TypeError, ValueError):
            pass
        if len(s) >= 10:
            try:
                dt = datetime.fromisoformat(s[:10])
                return s[:10], dt.strftime("%Y-%m-%d")
            except ValueError:
                pass
    return "", ""


def fetch_github_repo_items(
    repo: str,
    *,
    pages: int = 2,
    since: str | None = None,
) -> list[dict[str, str]]:
    """Fetch GitHub issues (excluding PRs) and issue comments preserving per-item `created_at`."""
    items: list[dict[str, str]] = []
    for page in range(1, pages + 1):
        proc = subprocess.run(
            ["gh", "api", f"repos/{repo}/issues?state=all&per_page=100&page={page}"],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            break
        try:
            issues = json.loads(proc.stdout) if proc.stdout.strip() else []
        except json.JSONDecodeError:
            issues = []
        if isinstance(issues, list):
            for issue in issues:
                if not isinstance(issue, dict) or issue.get("pull_request") is not None:
                    continue
                created_at, iso_date = _iso_date_from_timestamp(issue.get("created_at"))
                if not iso_date:
                    continue
                if since and iso_date < since:
                    continue
                title = str(issue.get("title") or "")
                body = str(issue.get("body") or "")
                text = f"{title}\n{body}".strip()
                if text:
                    items.append(
                        {
                            "text": text,
                            "created_at": created_at,
                            "date": iso_date,
                            "source": "github_issue",
                            "repo": repo,
                        }
                    )

        proc_c = subprocess.run(
            [
                "gh",
                "api",
                f"repos/{repo}/issues/comments?sort=updated&direction=desc&per_page=100&page={page}",
            ],
            capture_output=True,
            text=True,
        )
        if proc_c.returncode == 0 and proc_c.stdout.strip():
            try:
                comments = json.loads(proc_c.stdout)
            except json.JSONDecodeError:
                comments = []
            if isinstance(comments, list):
                for comment in comments:
                    if not isinstance(comment, dict):
                        continue
                    created_at, iso_date = _iso_date_from_timestamp(comment.get("created_at"))
                    if not iso_date:
                        continue
                    if since and iso_date < since:
                        continue
                    body = str(comment.get("body") or "").strip()
                    if body:
                        items.append(
                            {
                                "text": body,
                                "created_at": created_at,
                                "date": iso_date,
                                "source": "github_comment",
                                "repo": repo,
                            }
                        )
    return items


def fetch_v2ex_posts(
    nodes: Sequence[str],
    *,
    user_agent: str,
    max_reply_topics: int = 60,
    min_replies: int = 6,
    node_sleep: float = 0.12,
    reply_sleep: float = 0.10,
) -> tuple[list[str], int]:
    blobs: list[str] = []
    seen_ids: set[int] = set()
    hot_topic_ids: list[int] = []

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


def fetch_v2ex_items(
    nodes: Sequence[str],
    *,
    user_agent: str,
    since: str | None = None,
    max_reply_topics: int = 60,
    min_replies: int = 6,
    node_sleep: float = 0.12,
    reply_sleep: float = 0.10,
) -> tuple[list[dict[str, str]], int]:
    """Fetch V2EX topics and replies preserving per-item `created` UTC timestamps."""
    items: list[dict[str, str]] = []
    seen_ids: set[int] = set()
    hot_topic_ids: list[int] = []

    endpoints: list[tuple[str, str]] = [
        ("hot", "https://www.v2ex.com/api/topics/hot.json"),
        ("latest", "https://www.v2ex.com/api/topics/latest.json"),
    ] + [(n, f"https://www.v2ex.com/api/topics/show.json?node_name={n}") for n in nodes]

    for node_label, url in endpoints:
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
            created_at, iso_date = _iso_date_from_timestamp(item.get("created"))
            if not iso_date:
                continue
            if since and iso_date < since:
                continue
            title = str(item.get("title") or "")
            content = str(item.get("content") or "")
            text = f"{title}\n{content}".strip()
            if text:
                items.append(
                    {
                        "text": text,
                        "created_at": created_at,
                        "date": iso_date,
                        "source": "v2ex_topic",
                        "node": node_label,
                    }
                )
        if node_sleep > 0:
            time.sleep(node_sleep)

    for tid in hot_topic_ids:
        data = http_get_json(
            f"https://www.v2ex.com/api/replies/show.json?topic_id={tid}",
            user_agent=user_agent,
            timeout=10.0,
        )
        if isinstance(data, list):
            for rep in data:
                if not isinstance(rep, dict):
                    continue
                created_at, iso_date = _iso_date_from_timestamp(rep.get("created"))
                if not iso_date:
                    continue
                if since and iso_date < since:
                    continue
                c = str(rep.get("content") or "").strip()
                if c:
                    items.append(
                        {
                            "text": c,
                            "created_at": created_at,
                            "date": iso_date,
                            "source": "v2ex_reply",
                        }
                    )
        if reply_sleep > 0:
            time.sleep(reply_sleep)

    return items, len(seen_ids)


def fetch_rss_feed_items(
    feed_urls: Sequence[str],
    *,
    user_agent: str,
    since: str | None = None,
    timeout: float = 15.0,
    source: str = "rss_feed",
) -> list[dict[str, str]]:
    """Fetch RSS 2.0 or Atom feed entries preserving real publication timestamps."""
    items: list[dict[str, str]] = []
    for url in feed_urls:
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_xml = resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:
            print(f"  [warn] GET failed {url[:90]}: {exc}", file=sys.stderr)
            continue
        try:
            root = ET.fromstring(raw_xml)
        except ET.ParseError as exc:
            print(f"  [warn] XML parse failed {url[:90]}: {exc}", file=sys.stderr)
            continue

        # RSS 2.0 <item> entries
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            desc = (elem.findtext("description") or "").strip()
            pub = elem.findtext("pubDate") or elem.findtext("{http://purl.org/dc/elements/1.1/}date")
            created_at, iso_date = _iso_date_from_timestamp(pub)
            if not iso_date or (since and iso_date < since):
                continue
            text = f"{title}\n{desc}".strip()
            if text:
                items.append(
                    {
                        "text": text,
                        "created_at": created_at,
                        "date": iso_date,
                        "source": source,
                        "feed": url,
                    }
                )

        # Atom <entry> entries
        atom_ns = "{http://www.w3.org/2005/Atom}"
        for elem in root.findall(f".//{atom_ns}entry"):
            title = (elem.findtext(f"{atom_ns}title") or "").strip()
            summary = (
                elem.findtext(f"{atom_ns}summary")
                or elem.findtext(f"{atom_ns}content")
                or ""
            ).strip()
            pub = elem.findtext(f"{atom_ns}published") or elem.findtext(f"{atom_ns}updated")
            created_at, iso_date = _iso_date_from_timestamp(pub)
            if not iso_date or (since and iso_date < since):
                continue
            text = f"{title}\n{summary}".strip()
            if text:
                items.append(
                    {
                        "text": text,
                        "created_at": created_at,
                        "date": iso_date,
                        "source": source,
                        "feed": url,
                    }
                )
    return items


def fetch_wikipedia_recent_items(
    *,
    user_agent: str,
    since: str | None = None,
    limit: int = 50,
    timeout: float = 15.0,
) -> list[dict[str, str]]:
    """Fetch newly created Chinese Wikipedia main-namespace article extracts with real timestamps."""
    rc_url = (
        "https://zh.wikipedia.org/w/api.php"
        "?action=query&list=recentchanges&rcnamespace=0&rctype=new"
        f"&rcprop=title|timestamp&rclimit={max(1, min(limit, 500))}&format=json"
    )
    data = http_get_json(rc_url, user_agent=user_agent, timeout=timeout)
    if not isinstance(data, dict):
        return []
    rc_list = (data.get("query") or {}).get("recentchanges")
    if not isinstance(rc_list, list):
        return []

    title_to_ts: dict[str, tuple[str, str]] = {}
    for entry in rc_list:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        created_at, iso_date = _iso_date_from_timestamp(entry.get("timestamp"))
        if not title or not iso_date:
            continue
        if since and iso_date < since:
            continue
        if title not in title_to_ts:
            title_to_ts[title] = (created_at, iso_date)

    if not title_to_ts:
        return []

    items: list[dict[str, str]] = []
    titles = list(title_to_ts.keys())
    for idx in range(0, len(titles), 20):
        batch = titles[idx : idx + 20]
        ext_url = (
            "https://zh.wikipedia.org/w/api.php"
            "?action=query&prop=extracts&exintro=1&explaintext=1&format=json"
            f"&titles={urllib.parse.quote('|'.join(batch))}"
        )
        ext_data = http_get_json(ext_url, user_agent=user_agent, timeout=timeout)
        pages = ((ext_data or {}).get("query") or {}).get("pages") if isinstance(ext_data, dict) else None
        if not isinstance(pages, dict):
            continue
        for page in pages.values():
            if not isinstance(page, dict):
                continue
            title = str(page.get("title") or "").strip()
            extract = str(page.get("extract") or "").strip()
            if not title or not extract or title not in title_to_ts:
                continue
            created_at, iso_date = title_to_ts[title]
            items.append(
                {
                    "text": f"{title}\n{extract}",
                    "created_at": created_at,
                    "date": iso_date,
                    "source": "zh_wikipedia",
                }
            )
    return items


def parse_coig_jsonl_text(raw: str) -> list[str]:
    """Parse streamed COIG-CQIA JSONL text with line-skipping recovery on malformed records."""
    if not raw:
        return []
    blobs: list[str] = []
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


def fetch_hf_coig_jsonl(
    rel_paths: Sequence[str],
    *,
    user_agent: str,
    timeout: float = 30.0,
    retries: int = 0,
    warn_url_limit: int = 90,
) -> list[str]:
    """Fetch and parse one or more m-a-p/COIG-CQIA JSONL files directly from HuggingFace."""
    blobs: list[str] = []
    for rel_path in rel_paths:
        url = f"https://huggingface.co/datasets/m-a-p/COIG-CQIA/resolve/main/{rel_path.lstrip('/')}"
        raw = http_get_text(
            url,
            user_agent=user_agent,
            timeout=timeout,
            retries=retries,
            warn_url_limit=warn_url_limit,
        )
        if not raw:
            continue
        blobs.extend(parse_coig_jsonl_text(raw))
    return blobs


def fetch_hf_coig_rows(
    config: str,
    *,
    start_offset: int = 0,
    end_offset: int,
    user_agent: str,
    delay: float = 0.06,
) -> tuple[list[str], int]:
    blobs: list[str] = []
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
    norm_raw_fn: Callable[[str], str] | None = None,
) -> tuple[set[str], set[str], set[str], set[str]]:
    exact_exp: set[str] = set()
    norm_exp: set[str] = set()
    exact_raw: set[str] = set()
    norm_raw: set[str] = set()

    def _add(val: str, exact_set: set[str], norm_set: set[str], norm_fn: Callable[[str], str]) -> None:
        exact_set.add(val)
        n = norm_fn(val)
        if n:
            norm_set.add(n)

    def _collect_obj(obj: dict[str, Any], text_keys: Sequence[str]) -> None:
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

    return exact_exp, norm_exp, exact_raw, norm_raw
