"""Unified multi-dimension evaluator package for MixedInput."""

from __future__ import annotations

from .cli import PROFILES, main, parse_args
from .compare import build_comparison, render_comparison_markdown
from .fingerprint import collect_fingerprint
from .gates import evaluate_gates, evaluate_regression_gates
from .models import (
    BENCH_ROOT,
    DEFAULT_ARCHIVE_DIR,
    DEFAULT_BENCH_BIN,
    DEFAULT_CN_HIJACK_DATASET,
    DEFAULT_EXTERNAL_CACHE_DIR,
    DEFAULT_MODELS_DIR,
    LANGUAGE_SLICE_ORDER,
    StaticSystemMetrics,
    classify_target_language,
    clopper_pearson_upper,
    compute_static_from_predictions,
    contains_cjk,
)
from .runners import run_mixed_bench
from .scorecard import build_scorecard_markdown
