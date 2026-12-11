#!/usr/bin/env python3
"""Inspect, summarize, sanitize, and curate local friction_log.jsonl into benchmark_real_pain.jsonl.

Usage:
  # Summarize friction hotspots & error patterns
  python3 scripts/curate_friction.py --stats

  # Interactive review & promotion into ml/data/benchmark_real_pain.jsonl
  python3 scripts/curate_friction.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Dict, List, Set

APP_SUPPORT = Path.home() / "Library" / "Application Support" / "MixedInput"
DEFAULT_LOG = APP_SUPPORT / "friction_log.jsonl"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIN = REPO_ROOT / "ml" / "data" / "benchmark_real_pain.jsonl"
DEFAULT_REVIEWED = APP_SUPPORT / "friction_reviewed.json"


def load_events(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    out: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def event_key(ev: Dict[str, object]) -> str:
    return f"{ev.get('timestamp')}|{ev.get('type')}|{ev.get('raw_code')}|{ev.get('chosen_text')}"


def print_stats(events: List[Dict[str, object]]) -> None:
    if not events:
        print("No friction events recorded yet. Enable '记录本地纠错日志' in the menu bar.")
        return
    by_type = collections.Counter(str(e.get("type", "unknown")) for e in events)
    by_app = collections.Counter(str(e.get("app_prior", "balanced")) for e in events)
    by_code = collections.Counter(
        (str(e.get("raw_code", "")), str(e.get("chosen_text", "")))
        for e in events
        if e.get("type") in {"non_top1_select", "backspace_retype", "multi_step_compose"}
    )
    print(f"Total friction events: {len(events)}")
    print("\nBy friction type:")
    for k, v in by_type.most_common():
        print(f"  - {k}: {v}")
    print("\nBy app prior:")
    for k, v in by_app.most_common():
        print(f"  - {k}: {v}")
    print("\nTop 15 recurring friction pairs (raw_code -> chosen):")
    for (code, text), cnt in by_code.most_common(15):
        print(f"  - {code} -> {text} ({cnt}x)")


def next_pain_id(pain_path: Path) -> int:
    max_id = 0
    if pain_path.exists():
        for line in pain_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = str(obj.get("id", ""))
                if cid.startswith("pain_"):
                    max_id = max(max_id, int(cid.split("_", 1)[1]))
            except Exception:
                continue
    return max_id + 1


def existing_pain_pairs(pain_path: Path) -> Set[str]:
    pairs: Set[str] = set()
    if pain_path.exists():
        for line in pain_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                pairs.add(f"{obj.get('raw_code', '')}|{obj.get('expected', '')}")
            except Exception:
                continue
    return pairs


def interactive_curate(log_path: Path, pain_path: Path, reviewed_path: Path) -> None:
    events = load_events(log_path)
    if not events:
        print(f"No events found in {log_path}")
        return

    reviewed: Set[str] = set()
    if reviewed_path.exists():
        try:
            reviewed = set(json.loads(reviewed_path.read_text(encoding="utf-8")))
        except Exception:
            reviewed = set()

    known_pairs = existing_pain_pairs(pain_path)
    next_id = next_pain_id(pain_path)
    added = 0

    candidates = [
        ev for ev in events
        if ev.get("type") in {"non_top1_select", "backspace_retype", "multi_step_compose"}
        and event_key(ev) not in reviewed
    ]
    if not candidates:
        print("All friction events have already been reviewed.")
        return

    print(f"Found {len(candidates)} unreviewed friction events. Commands: [y] add, [e] edit & add, [n] skip, [q] quit\n")
    for idx, ev in enumerate(candidates, 1):
        raw_code = str(ev.get("raw_code", ""))
        chosen = str(ev.get("chosen_text", ""))
        ctx = str(ev.get("preceding_tail", ""))
        app_prior = str(ev.get("app_prior", "balanced"))
        top = ev.get("top_candidates", [])
        ev_type = str(ev.get("type", ""))
        wrong_text = ev.get("wrong_text")

        print(f"[{idx}/{len(candidates)}] ({ev_type}, {app_prior})")
        if ctx:
            print(f"  context : {ctx}")
        print(f"  raw_code: {raw_code}")
        if wrong_text:
            print(f"  wrong   : {wrong_text}")
        print(f"  top5    : {top}")
        print(f"  chosen  : {chosen}")

        pair_sig = f"{raw_code}|{chosen}"
        if pair_sig in known_pairs:
            print("  (already in benchmark_real_pain.jsonl, auto-skipping)\n")
            reviewed.add(event_key(ev))
            continue

        ans = input("  Promote to benchmark_real_pain.jsonl? [y/e/n/q]: ").strip().lower()
        if ans == "q":
            break
        if ans == "e":
            new_ctx = input(f"  context [{ctx}]: ").strip()
            if new_ctx:
                ctx = new_ctx
            new_code = input(f"  raw_code [{raw_code}]: ").strip()
            if new_code:
                raw_code = new_code
            new_chosen = input(f"  expected [{chosen}]: ").strip()
            if new_chosen:
                chosen = new_chosen
            ans = "y"
        if ans == "y":
            row = {
                "id": f"pain_{next_id:03d}",
                "category": "real_pain",
                "context": ctx,
                "hotwords": [],
                "raw_code": raw_code,
                "expected": chosen,
                "app_prior": app_prior,
            }
            with pain_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            known_pairs.add(f"{raw_code}|{chosen}")
            next_id += 1
            added += 1
            print(f"  -> Added as {row['id']}\n")
        else:
            print("  -> Skipped\n")
        reviewed.add(event_key(ev))

    reviewed_path.parent.mkdir(parents=True, exist_ok=True)
    reviewed_path.write_text(json.dumps(sorted(reviewed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. Promoted {added} new real-pain cases to {pain_path}.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and curate local friction logs.")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--pain", type=Path, default=DEFAULT_PAIN)
    parser.add_argument("--reviewed", type=Path, default=DEFAULT_REVIEWED)
    parser.add_argument("--stats", action="store_true", help="Print summary statistics and exit")
    args = parser.parse_args()

    if args.stats:
        print_stats(load_events(args.log))
        return 0
    interactive_curate(args.log, args.pain, args.reviewed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
