#!/usr/bin/env python3
"""Thin CLI entrypoint for external code-switching benchmarks (ChiEngMixBench + lfang1)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "ml" / "src"))

from mixed_ml.external_cs_eval import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
