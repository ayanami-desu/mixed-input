#!/usr/bin/env python3
"""Export local friction_log.jsonl into a clean, deduplicated local-only replay benchmark.

Keeps personal typing data strictly outside the Git repository (default output:
~/.config/mixed-input/personal_replay.jsonl) while producing JSONL compatible with
`mixed-bench` and `scripts/eval_suite.py --local-replay`.

Usage:
  # Export full deduplicated local replay set
  python3 scripts/export_local_replay.py

  # Export with chronological dev / blind-heldout split (latest 20% held out)
  python3 scripts/export_local_replay.py --heldout-ratio 0.2

  # Export and immediately evaluate Cold-Start vs Live-Memory accuracy
  python3 scripts/export_local_replay.py --eval
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = Path.home() / ".config" / "mixed-input" / "friction_log.jsonl"
DEFAULT_OUT = Path.home() / ".config" / "mixed-input" / "personal_replay.jsonl"
DEFAULT_HELDOUT_OUT = Path.home() / ".config" / "mixed-input" / "personal_heldout.jsonl"
DEFAULT_DB = Path.home() / "Library" / "Application Support" / "MixedInput" / "lexicon.sqlite"
DEFAULT_GRAM = Path.home() / "Library" / "Application Support" / "MixedInput" / "zh-hans-t-essay-bgw-compact.gram"
DEFAULT_SCHEME = REPO_ROOT / "config" / "shuangpin" / "xiaohe.json"
DEFAULT_HOTWORDS = Path.home() / ".config" / "mixed-input" / "hotwords.yaml"
DEFAULT_BENCH_BIN = REPO_ROOT / "macos" / ".build" / "release" / "mixed-bench"

ALLOWED_EVENT_TYPES = {"non_top1_select", "backspace_retype", "multi_step_compose"}
VALID_CODE_RE = re.compile(r"^[a-zA-Z0-9_'\-]+$")


def contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def contains_ascii_alpha(text: str) -> bool:
    return any(ch.isascii() and ch.isalpha() for ch in text)


def count_cjk(text: str) -> int:
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def count_ascii_alnum(text: str) -> int:
    return sum(1 for ch in text if ch.isascii() and ch.isalnum())


def is_valid_replay_event(ev: Dict[str, Any]) -> Tuple[bool, str]:
    ev_type = str(ev.get("type", ""))
    if ev_type not in ALLOWED_EVENT_TYPES:
        return False, f"ignored_type:{ev_type or 'unknown'}"

    raw_code = str(ev.get("raw_code", "")).strip()
    chosen = str(ev.get("chosen_text", "")).strip()
    if not raw_code or not chosen:
        return False, "empty_code_or_text"

    if any(ch in chosen for ch in ("\n", "\r", "\t")):
        return False, "control_whitespace"

    if not VALID_CODE_RE.fullmatch(raw_code):
        return False, "invalid_code_chars"

    cjk = count_cjk(chosen)
    ascii_alnum = count_ascii_alnum(chosen)
    if cjk == 0 and ascii_alnum == 0:
        return False, "punct_only_text"

    # Length sanity: Xiaohe uses 1-2 keys per CJK char (trailing initial allowed) and ~1 key per ASCII char
    min_len = max(1, cjk + ascii_alnum - 2)
    max_len = 2 * cjk + ascii_alnum + max(3, cjk)
    if len(raw_code) < min_len or len(raw_code) > max_len:
        return False, "length_mismatch"

    return True, "ok"


def classify_replay_category(ev_type: str, raw_code: str, chosen: str) -> str:
    has_cjk = contains_cjk(chosen)
    has_ascii = contains_ascii_alpha(chosen)
    if has_cjk and has_ascii:
        return "mixed_cn_en"
    if has_ascii and not has_cjk:
        return "pure_en"
    cjk = count_cjk(chosen)
    if cjk >= 2 and count_ascii_alnum(chosen) == 0 and len(raw_code) == 2 * cjk - 1:
        return "partial_initial"
    return ev_type


def load_friction_events(log_path: Path) -> List[Dict[str, Any]]:
    if not log_path.exists():
        return []
    events: List[Dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            events.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    events.sort(key=lambda e: float(e.get("timestamp", 0) or 0))
    return events


def build_replay_cases(
    events: Sequence[Dict[str, Any]],
    *,
    since_ts: Optional[float] = None,
    until_ts: Optional[float] = None,
    dedupe: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    stats: Dict[str, int] = collections.Counter()
    dedup_index: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    ordered_rows: List[Dict[str, Any]] = []

    for ev in events:
        stats["total_events"] += 1
        ts = float(ev.get("timestamp", 0) or 0)
        if since_ts is not None and ts < since_ts:
            stats["skipped_before_since"] += 1
            continue
        if until_ts is not None and ts > until_ts:
            stats["skipped_after_until"] += 1
            continue

        ok, reason = is_valid_replay_event(ev)
        if not ok:
            stats[f"dropped_{reason}"] += 1
            continue

        ev_type = str(ev.get("type", ""))
        raw_code = str(ev.get("raw_code", "")).strip()
        chosen = str(ev.get("chosen_text", "")).strip()
        context = str(ev.get("preceding_tail", "") or "")
        app_prior = str(ev.get("app_prior", "balanced") or "balanced")
        category = classify_replay_category(ev_type, raw_code, chosen)

        sig = (raw_code, context[-12:], chosen, app_prior)
        if dedupe and sig in dedup_index:
            dedup_index[sig]["occurrences"] = int(dedup_index[sig].get("occurrences", 1)) + 1
            stats["deduped"] += 1
            continue

        row: Dict[str, Any] = {
            "id": "",  # assigned after filtering
            "category": category,
            "context": context,
            "hotwords": [],
            "raw_code": raw_code,
            "expected": chosen,
            "app_prior": app_prior,
            "source_type": ev_type,
            "timestamp": ts,
            "occurrences": 1,
        }
        ordered_rows.append(row)
        if dedupe:
            dedup_index[sig] = row
        stats["kept"] += 1

    for idx, row in enumerate(ordered_rows, 1):
        row["id"] = f"local_{idx:04d}"

    return ordered_rows, dict(stats)


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_cold_start_db(src_db: Path, dst_db: Path) -> Path:
    """Copy lexicon.sqlite and wipe user personalization tables for unbiased cold-start evaluation."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)
    conn = sqlite3.connect(str(dst_db))
    try:
        cur = conn.cursor()
        tables = {
            row[0]
            for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        for tbl in ("user_freq", "user_context_margin"):
            if tbl in tables:
                cur.execute(f"DELETE FROM {tbl}")
        conn.commit()
    finally:
        conn.close()
    return dst_db


def run_bench_summary(
    bench_bin: Path,
    dataset_path: Path,
    db_path: Path,
    scheme_path: Path,
    gram_path: Optional[Path],
    hotwords_path: Optional[Path],
    work_dir: Path,
    tag: str,
) -> Dict[str, Any]:
    sum_path = work_dir / f"{tag}_summary.json"
    cmd = [
        str(bench_bin),
        "--mode",
        "static",
        "--db",
        str(db_path),
        "--scheme",
        str(scheme_path),
        "--dataset",
        str(dataset_path),
        "--summary-json",
        str(sum_path),
    ]
    if gram_path and gram_path.exists():
        cmd.extend(["--gram", str(gram_path)])
        char_gram = gram_path.parent / "zh-hans-t-essay-bgc-compact.gram"
        if "bgc" not in gram_path.name.lower() and char_gram.exists():
            cmd.extend(["--char-gram", str(char_gram)])
    neural_lm = db_path.parent / "models" / "neural_lm.mlmodelc"
    if not neural_lm.exists():
        neural_lm = DEFAULT_DB.parent / "models" / "neural_lm.mlmodelc"
    if neural_lm.exists():
        cmd.extend(["--neural-lm", str(neural_lm)])
    if hotwords_path and hotwords_path.exists():
        cmd.extend(["--hotwords", str(hotwords_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"mixed-bench failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(sum_path.read_text(encoding="utf-8"))


def format_eval_summary(label: str, summary: Dict[str, Any]) -> str:
    total = int(summary.get("total", 0))
    top1 = int(summary.get("top1", 0))
    top5 = int(summary.get("top5", 0))
    cn_tot = int(summary.get("cn_target_total", 0))
    cn_fp = int(summary.get("cn_hijack_fp", 0))
    kspc = float(summary.get("kspc", 0.0))
    p95 = float(summary.get("p95_ms", 0.0))
    lines = [
        f"[{label}] Top-1: {top1}/{total} ({top1 * 100.0 / max(total, 1):.1f}%) | "
        f"Top-5: {top5}/{total} ({top5 * 100.0 / max(total, 1):.1f}%) | "
        f"KSPC: {kspc:.3f} | CN-FP: {cn_fp}/{cn_tot} ({cn_fp * 100.0 / max(cn_tot, 1):.1f}%) | "
        f"P95: {p95:.2f} ms"
    ]
    cats = summary.get("categories") or {}
    for cat, st in sorted(cats.items()):
        ct = int(st.get("total", 0))
        c1 = int(st.get("top1", 0))
        c5 = int(st.get("top5", 0))
        lines.append(
            f"  - {cat:20s}: Top-1 {c1:3d}/{ct:<3d} ({c1 * 100.0 / max(ct, 1):5.1f}%) | "
            f"Top-5 {c5:3d}/{ct:<3d} ({c5 * 100.0 / max(ct, 1):5.1f}%)"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export local friction_log.jsonl into a clean local-only replay benchmark."
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="Input friction_log.jsonl")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output replay JSONL (local, outside Git)")
    parser.add_argument(
        "--heldout-ratio",
        type=float,
        default=0.0,
        help="Optional chronological tail fraction (0.0-0.5) to split into --heldout-out",
    )
    parser.add_argument("--heldout-out", type=Path, default=DEFAULT_HELDOUT_OUT, help="Output blind heldout JSONL")
    parser.add_argument("--since-ts", type=float, default=None, help="Include only events with timestamp >= since-ts")
    parser.add_argument("--until-ts", type=float, default=None, help="Include only events with timestamp <= until-ts")
    parser.add_argument("--no-dedupe", action="store_true", help="Keep duplicate (raw_code, context, chosen) events")
    parser.add_argument("--eval", action="store_true", help="Immediately evaluate with mixed-bench (cold-start & live)")
    parser.add_argument("--bench-bin", type=Path, default=DEFAULT_BENCH_BIN)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    parser.add_argument("--gram", type=Path, default=DEFAULT_GRAM)
    parser.add_argument("--hotwords", type=Path, default=DEFAULT_HOTWORDS)
    args = parser.parse_args(argv)

    events = load_friction_events(args.log)
    if not events:
        print(f"No friction events found at {args.log}", file=sys.stderr)
        return 1

    rows, stats = build_replay_cases(
        events,
        since_ts=args.since_ts,
        until_ts=args.until_ts,
        dedupe=not args.no_dedupe,
    )
    if not rows:
        print("No valid replay cases after filtering.", file=sys.stderr)
        return 1

    by_cat = collections.Counter(r["category"] for r in rows)
    if args.heldout_ratio > 0.0:
        if not (0.0 < args.heldout_ratio <= 0.5):
            print("--heldout-ratio must be in (0.0, 0.5]", file=sys.stderr)
            return 2
        n_heldout = max(1, int(round(len(rows) * args.heldout_ratio)))
        dev_rows = rows[:-n_heldout]
        heldout_rows = rows[-n_heldout:]
        write_jsonl(args.out, dev_rows)
        write_jsonl(args.heldout_out, heldout_rows)
        print(
            f"Exported {len(dev_rows)} dev replay cases -> {args.out}\n"
            f"Exported {len(heldout_rows)} chronological blind heldout cases -> {args.heldout_out}"
        )
    else:
        write_jsonl(args.out, rows)
        print(f"Exported {len(rows)} replay cases -> {args.out}")

    print(
        f"Filter summary: total={stats.get('total_events', 0)}, kept={stats.get('kept', 0)}, "
        f"deduped={stats.get('deduped', 0)}"
    )
    print("Categories:", dict(by_cat.most_common()))

    if args.eval:
        if not args.bench_bin.exists():
            print(f"Error: mixed-bench not found at {args.bench_bin}", file=sys.stderr)
            return 2
        eval_target = args.heldout_out if args.heldout_ratio > 0.0 else args.out
        with tempfile.TemporaryDirectory(prefix="mixed_local_replay_") as tmp_str:
            work_dir = Path(tmp_str)
            cold_db = make_cold_start_db(args.db, work_dir / "cold_lexicon.sqlite")
            cold_sum = run_bench_summary(
                args.bench_bin, eval_target, cold_db, args.scheme, args.gram, args.hotwords, work_dir, "cold"
            )
            live_sum = run_bench_summary(
                args.bench_bin, eval_target, args.db, args.scheme, args.gram, args.hotwords, work_dir, "live"
            )
        print("\n" + format_eval_summary(f"Cold-Start (zero user_freq) on {eval_target.name}", cold_sum))
        print("\n" + format_eval_summary(f"Live-Memory (current DB)   on {eval_target.name}", live_sum))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
