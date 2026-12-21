#!/usr/bin/env python3
"""Unified CLI entrypoint for MixedInput Evaluation (profiles: test / dev / milestone)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))

from mixed_ml.eval.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
