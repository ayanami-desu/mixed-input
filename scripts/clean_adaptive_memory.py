#!/usr/bin/env python3
"""Safely inspect and clean polluted rows in UserMemory (`user_context_margin`).

Default mode is `--dry-run` (read-only inspection). Pass `--apply` to create a
WAL-safe timestamped SQLite backup first and delete:
1. Mismatched negative-feedback rows in `user_context_margin` where `margin < 0`
   and `text` requires more Shuangpin/ASCII characters than `raw_code` contains
   (artifact of prefix commits penalizing longer candidate sentences).
2. Runaway unconditioned short-code rows (`length(raw_code) <= 2 AND prev_token = ''
   AND margin > 1.2`) in `user_context_margin` without touching learned multi-char
   phrases in `user_freq` or `user_context_margin`.
"""

from __future__ import annotations

import argparse
import datetime
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

DEFAULT_DB = Path.home() / "Library" / "Application Support" / "MixedInput" / "user.sqlite"
DEFAULT_MAX_SHORT_MARGIN = 1.2


def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def min_required_raw_code_len(text: str) -> int:
    """Return the minimum Xiaohe Shuangpin + ASCII code length needed to form `text`."""
    cjk_count = 0
    ascii_count = 0
    for ch in text:
        if is_cjk_char(ch):
            cjk_count += 1
        elif ch.isascii() and not ch.isspace():
            ascii_count += 1
    # Each CJK syllable needs 2 keys except at most one trailing incomplete initial (1 key).
    cjk_min = max(0, 2 * cjk_count - 1) if cjk_count > 0 else 0
    return ascii_count + cjk_min


RowKey = Tuple[str, str, str, str]


@dataclass(frozen=True)
class CleanupPlan:
    mismatched_negative_keys: List[Tuple[str, str, str, str, float]]
    runaway_short_keys: List[Tuple[str, str, str, str, float, int]]
    total_margin_rows: int
    total_user_freq_rows: int


def inspect_cleanup(
    conn: sqlite3.Connection, max_short_margin: float = DEFAULT_MAX_SHORT_MARGIN
) -> CleanupPlan:
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    total_user_freq = (
        conn.execute("SELECT COUNT(*) FROM user_freq").fetchone()[0]
        if "user_freq" in tables
        else 0
    )
    if "user_context_margin" not in tables:
        return CleanupPlan([], [], 0, total_user_freq)

    total_margin = conn.execute("SELECT COUNT(*) FROM user_context_margin").fetchone()[0]

    neg_rows = conn.execute(
        "SELECT app_scope, prev_token, raw_code, text, margin "
        "FROM user_context_margin WHERE margin < 0"
    ).fetchall()
    mismatched_negative: List[Tuple[str, str, str, str, float]] = []
    for app_scope, prev_token, raw_code, text, margin in neg_rows:
        code_len = len(raw_code.strip())
        if min_required_raw_code_len(text) > code_len:
            mismatched_negative.append((app_scope, prev_token, raw_code, text, float(margin)))

    runaway_rows = conn.execute(
        "SELECT app_scope, prev_token, raw_code, text, margin, count "
        "FROM user_context_margin "
        "WHERE length(raw_code) <= 2 AND prev_token = '' AND margin > ?",
        (max_short_margin,),
    ).fetchall()
    runaway_short = [
        (app_scope, prev_token, raw_code, text, float(margin), int(count))
        for app_scope, prev_token, raw_code, text, margin, count in runaway_rows
    ]

    return CleanupPlan(
        mismatched_negative_keys=mismatched_negative,
        runaway_short_keys=runaway_short,
        total_margin_rows=total_margin,
        total_user_freq_rows=total_user_freq,
    )


def create_wal_safe_backup(db_path: Path) -> Path:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = db_path.with_name(f"{db_path.name}.bak.{stamp}")
    counter = 1
    while backup_path.exists():
        backup_path = db_path.with_name(f"{db_path.name}.bak.{stamp}.{counter}")
        counter += 1

    src = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    dst = sqlite3.connect(str(backup_path))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return backup_path


def apply_cleanup(
    db_path: Path, max_short_margin: float = DEFAULT_MAX_SHORT_MARGIN
) -> Tuple[CleanupPlan, int, Path | None]:
    conn = sqlite3.connect(str(db_path))
    try:
        plan = inspect_cleanup(conn, max_short_margin=max_short_margin)
        keys_to_delete: List[RowKey] = sorted(
            {
                *((a, p, c, t) for a, p, c, t, _ in plan.mismatched_negative_keys),
                *((a, p, c, t) for a, p, c, t, _, _ in plan.runaway_short_keys),
            }
        )
        if not keys_to_delete:
            return plan, 0, None
    finally:
        conn.close()

    backup_path = create_wal_safe_backup(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA busy_timeout = 5000;")
        with conn:
            conn.executemany(
                "DELETE FROM user_context_margin "
                "WHERE app_scope = ? AND prev_token = ? AND raw_code = ? AND text = ?",
                keys_to_delete,
            )
        return plan, len(keys_to_delete), backup_path
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely inspect and clean polluted rows in user_context_margin."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="UserMemory SQLite path (user.sqlite)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect only without modifying the database (default)",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Create a WAL-safe timestamped .bak copy and delete polluted rows",
    )
    parser.add_argument(
        "--max-short-margin",
        type=float,
        default=DEFAULT_MAX_SHORT_MARGIN,
        help="Threshold above which unconditioned len(raw_code)<=2 rows are cleared (default: 1.2)",
    )
    args = parser.parse_args()

    db_path = args.db.expanduser()
    if not db_path.exists():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return 1

    if not args.apply:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            plan = inspect_cleanup(conn, max_short_margin=args.max_short_margin)
        finally:
            conn.close()
        print(f"[DRY-RUN] DB: {db_path}")
        print(f"  user_freq rows (untouched): {plan.total_user_freq_rows}")
        print(f"  user_context_margin total rows: {plan.total_margin_rows}")
        print(
            f"  mismatched negative-margin rows to delete: {len(plan.mismatched_negative_keys)}"
        )
        for row in plan.mismatched_negative_keys[:10]:
            print(f"    - {row}")
        print(
            f"  runaway unconditioned short rows (len<=2, prev='', margin>{args.max_short_margin}) to delete: "
            f"{len(plan.runaway_short_keys)}"
        )
        for row in plan.runaway_short_keys[:10]:
            print(f"    - {row}")
        print("Pass --apply to back up and clean these rows.")
        return 0

    plan, deleted_count, backup_path = apply_cleanup(
        db_path, max_short_margin=args.max_short_margin
    )
    if deleted_count == 0:
        print(f"[APPLY] DB: {db_path} — already clean (0 rows deleted).")
        return 0

    print(f"[APPLY] Backup created: {backup_path}")
    print(f"  deleted total unique rows: {deleted_count}")
    print(f"  - mismatched negative-margin rows: {len(plan.mismatched_negative_keys)}")
    print(f"  - runaway unconditioned short rows: {len(plan.runaway_short_keys)}")
    print(f"  user_freq rows (untouched): {plan.total_user_freq_rows}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
