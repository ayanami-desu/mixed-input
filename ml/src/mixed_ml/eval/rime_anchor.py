"""External Rime anchor runner & conservative-user adapter.

Drives `ml/tools/rime_eval.c --mode replay` (Xiaohe double pinyin via librime) and
normalizes output into the exact dictionary shape consumed by `eval.milestone`
(see `docs/EVALUATION_DESIGN.md` §4.3 item 4).

Pure Python standard library only.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .dataset import REPO_ROOT

DEFAULT_RIME_BIN = REPO_ROOT / "ml" / "build" / "rime_eval"
DEFAULT_RIME_SCHEMA = "double_pinyin_flypy"
DEFAULT_PAGE_SIZE = 7
DEFAULT_MAX_PAGES = 3


def _loose_norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if not ch.isspace())


def replay_clause_conservative(
    expected: str,
    raw_code: str,
    decode_fn: Callable[[str], Sequence[str]],
    *,
    accept: Sequence[str] = (),
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> Dict[str, Any]:
    """Reference conservative-user simulation mirroring `ConservativeUserSimulator.swift`.

    `decode_fn(remaining_code)` returns ordered candidate texts (page-flattened).
    Action cost: key=1, page-1 rank-1=1, any other pick=2, each page flip=1,
    loose (case/space) match fix=+1, unreachable remainder=2*rem+1.
    """
    accepted = [expected] + [a for a in accept if a != expected]
    accepted_set = set(accepted)
    loose_accepted = [_loose_norm(a) for a in accepted]
    loose_set = set(loose_accepted)

    code_len = len(raw_code)
    ideal = code_len + 1
    actions = code_len
    locked = ""
    steps = 0
    max_page_used = 0
    first_rank = -1
    norm_fixes = 0
    committed = False
    remaining = raw_code
    initial_top1_exact = False

    max_steps = code_len + 2
    while steps < max_steps:
        if not remaining:
            committed = steps > 0
            break
        candidates = list(decode_fn(remaining))
        if steps == 0:
            top1 = candidates[0] if candidates else remaining
            initial_top1_exact = top1 in accepted_set

        chosen_idx: Optional[int] = None
        chosen_page = 0
        chosen_loose = False
        chosen_whole = False
        chosen_cand_text = ""

        for p in range(max_pages):
            start = p * page_size
            if start >= len(candidates):
                break
            end = min(start + page_size, len(candidates))

            loose_whole: Optional[Tuple[int, str]] = None
            best_part: Optional[Tuple[int, int, bool, str]] = None  # (idx, len, is_loose, cand_text)

            for i in range(start, end):
                cand = candidates[i]
                if not cand:
                    continue
                trial = locked + cand
                if trial in accepted_set:
                    chosen_idx, chosen_page, chosen_loose, chosen_whole, chosen_cand_text = i, p, False, True, cand
                    break
                trial_loose = _loose_norm(trial)
                if trial_loose in loose_set:
                    if loose_whole is None:
                        loose_whole = (i, cand)
                    continue
                if any(a.startswith(trial) for a in accepted):
                    tlen = len(trial)
                    if best_part is None or best_part[2] or tlen > best_part[1]:
                        best_part = (i, tlen, False, cand)
                elif trial_loose and any(la.startswith(trial_loose) for la in loose_accepted):
                    tlen = len(trial_loose)
                    if best_part is None or (best_part[2] and tlen > best_part[1]):
                        best_part = (i, tlen, True, cand)

            if chosen_idx is not None:
                break
            if loose_whole is not None:
                chosen_idx, chosen_cand_text = loose_whole
                chosen_page, chosen_loose, chosen_whole = p, True, True
                break
            if best_part is not None:
                chosen_idx, _, chosen_loose, chosen_cand_text = best_part
                chosen_page, chosen_whole = p, False
                break

        if chosen_idx is None:
            actions += 2 * len(remaining) + 1
            break

        idx_in_page = chosen_idx - chosen_page * page_size
        actions += chosen_page + (1 if (chosen_page == 0 and idx_in_page == 0) else 2)
        if chosen_loose:
            norm_fixes += 1
            actions += 1
        if steps == 0:
            first_rank = chosen_idx
        if chosen_page > max_page_used:
            max_page_used = chosen_page
        steps += 1
        locked += chosen_cand_text

        if chosen_whole:
            committed = True
            remaining = ""
            break
        # Advance proportionally by estimated consumed code when caller only returns texts.
        est_consume = max(1, min(len(remaining), len(chosen_cand_text) * 2))
        remaining = remaining[est_consume:]

    if not committed and steps >= max_steps:
        actions += 2 * max(1, len(remaining)) + 1

    if not committed:
        outcome = "unreachable"
    elif max_page_used > 0:
        outcome = "paged"
    elif steps == 1:
        outcome = "one_shot_top1" if first_rank == 0 else "one_shot_first_page"
    else:
        outcome = "prefix_steps"

    return {
        "expected": expected,
        "code_length": code_len,
        "target_chars": len(expected),
        "actions": actions,
        "ideal_actions": ideal,
        "extra_actions": actions - ideal,
        "outcome": outcome,
        "steps": steps,
        "max_page": max_page_used,
        "normalization_fixes": norm_fixes,
        "initial_top1_exact": initial_top1_exact,
    }


def prepare_rime_dataset(dataset_path: Path, out_path: Path) -> Tuple[Path, int]:
    """Flatten document JSONL into `{id, raw_code, expected}` lines for `rime_eval`."""
    lines = [ln for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        out_path.write_text("", encoding="utf-8")
        return out_path, 0

    first = json.loads(lines[0])
    if "clauses" not in first:
        return dataset_path, len(lines)

    out_rows: List[str] = []
    for raw in lines:
        doc = json.loads(raw)
        doc_id = str(doc.get("doc_id") or "doc")
        for idx, clause in enumerate(doc.get("clauses") or []):
            expected = clause.get("expected")
            raw_code = clause.get("raw_code")
            if not expected or not raw_code:
                continue
            out_rows.append(
                json.dumps(
                    {"id": f"{doc_id}#{idx}", "raw_code": str(raw_code), "expected": str(expected)},
                    ensure_ascii=False,
                )
            )
    out_path.write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
    return out_path, len(out_rows)


def normalize_rime_summary(
    raw: Dict[str, Any],
    *,
    source: str,
    candidate_ea_per_100c: Optional[float] = None,
) -> Dict[str, Any]:
    """Normalize a `rime_eval` JSON summary into the `milestone.py` `rime_anchor` shape."""
    ea = raw.get("ea_per_100c")
    ea_val = round(float(ea), 4) if isinstance(ea, (int, float)) else None
    top1 = raw.get("one_shot_top1_rate")
    if top1 is None:
        top1 = raw.get("top1_accuracy")
    top1_val = round(float(top1), 6) if isinstance(top1, (int, float)) else None
    unr = raw.get("unreachable_rate")
    unr_val = round(float(unr), 6) if isinstance(unr, (int, float)) else None

    delta_ea: Optional[float] = None
    rel_ratio: Optional[float] = None
    if ea_val is not None and isinstance(candidate_ea_per_100c, (int, float)):
        delta_ea = round(float(candidate_ea_per_100c) - ea_val, 4)
        if ea_val > 0.0:
            rel_ratio = round(float(candidate_ea_per_100c) / ea_val, 4)

    out: Dict[str, Any] = {
        "available": True,
        "source": source,
        "mode": raw.get("mode", "replay"),
        "schema": raw.get("schema"),
        "total_cases": raw.get("total_cases"),
        "target_chars": raw.get("target_chars"),
        "extra_actions": raw.get("extra_actions"),
        "ea_per_100c": ea_val,
        "one_shot_top1_rate": top1_val,
        "first_page_rate": raw.get("first_page_rate"),
        "unreachable_rate": unr_val,
        "cn_target_cases": raw.get("cn_target_cases"),
        "cn_hijack_fp": raw.get("cn_hijack_fp"),
        "cn_hijack_fpr": raw.get("cn_hijack_fpr"),
        "outcome_counts": raw.get("outcome_counts"),
        "p50_ms": raw.get("p50_ms"),
        "p95_ms": raw.get("p95_ms"),
        "p99_ms": raw.get("p99_ms"),
        "policy_page_size": raw.get("policy_page_size"),
        "policy_max_pages": raw.get("policy_max_pages"),
        "delta_ea_vs_rime": delta_ea,
        "relative_cost_ratio": rel_ratio,
    }
    if candidate_ea_per_100c is not None:
        out["candidate_ea_per_100c"] = round(float(candidate_ea_per_100c), 4)
    return out


def load_rime_anchor_json(
    path: Path,
    *,
    candidate_ea_per_100c: Optional[float] = None,
) -> Dict[str, Any]:
    """Load a precomputed `rime_eval` summary JSON gracefully."""
    if not path.is_file():
        return {"available": False, "source": str(path), "error": f"file not found: {path}"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False, "source": str(path), "error": f"invalid JSON: {exc}"}
    if not isinstance(raw, dict):
        return {"available": False, "source": str(path), "error": "expected JSON object"}
    return normalize_rime_summary(raw, source=str(path), candidate_ea_per_100c=candidate_ea_per_100c)


def build_rime_command(
    *,
    rime_bin: Path,
    dataset_path: Path,
    out_jsonl: Path,
    summary_json: Path,
    schema: str = DEFAULT_RIME_SCHEMA,
    shared_dir: Optional[Path] = None,
    user_dir: Optional[Path] = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> List[str]:
    cmd = [
        str(rime_bin),
        "--mode", "replay",
        "--dataset", str(dataset_path),
        "--schema", schema,
        "--page-size", str(max(1, page_size)),
        "--max-pages", str(max(1, max_pages)),
        "--output", str(out_jsonl),
        "--summary-json", str(summary_json),
    ]
    if shared_dir is not None:
        cmd.extend(["--shared", str(shared_dir)])
    if user_dir is not None:
        cmd.extend(["--user", str(user_dir)])
    return cmd


def _default_run_cmd(cmd: Sequence[str], timeout: float) -> Tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_rime_anchor_eval(
    dataset_path: Path,
    *,
    rime_bin: Path = DEFAULT_RIME_BIN,
    schema: str = DEFAULT_RIME_SCHEMA,
    shared_dir: Optional[Path] = None,
    user_dir: Optional[Path] = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
    candidate_ea_per_100c: Optional[float] = None,
    run_cmd: Optional[Callable[[Sequence[str]], Tuple[int, str, str]]] = None,
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Run `rime_eval --mode replay` on a dataset and return a normalized anchor dict.

    Gracefully returns `{"available": False, "source": ..., "error": ...}` when the
    binary, schema data dirs, or dataset are unavailable or execution fails.
    """
    if not dataset_path.is_file():
        return {"available": False, "source": str(rime_bin), "error": f"dataset not found: {dataset_path}"}

    if run_cmd is None:
        if not rime_bin.is_file() or not os.access(rime_bin, os.X_OK):
            return {"available": False, "source": str(rime_bin), "error": f"rime_eval binary not executable: {rime_bin}"}
        if shared_dir is not None and not shared_dir.is_dir():
            return {"available": False, "source": str(rime_bin), "error": f"Rime shared_dir not found: {shared_dir}"}
        if user_dir is not None and not user_dir.is_dir():
            return {"available": False, "source": str(rime_bin), "error": f"Rime user_dir not found: {user_dir}"}

    exec_fn = run_cmd or (lambda cmd: _default_run_cmd(cmd, timeout=timeout))

    with tempfile.TemporaryDirectory(prefix="mixed_rime_anchor_") as tmp:
        work_dir = Path(tmp)
        rime_ds, n_clauses = prepare_rime_dataset(dataset_path, work_dir / "rime_cases.jsonl")
        if n_clauses == 0:
            return {"available": False, "source": str(rime_bin), "error": "dataset contains 0 clauses"}
        out_jsonl = work_dir / "rime_rows.jsonl"
        summary_json = work_dir / "rime_summary.json"
        cmd = build_rime_command(
            rime_bin=rime_bin,
            dataset_path=rime_ds,
            out_jsonl=out_jsonl,
            summary_json=summary_json,
            schema=schema,
            shared_dir=shared_dir,
            user_dir=user_dir,
            page_size=page_size,
            max_pages=max_pages,
        )
        try:
            rc, _stdout, stderr = exec_fn(cmd)
        except subprocess.TimeoutExpired:
            return {"available": False, "source": str(rime_bin), "error": f"timed out after {timeout}s"}
        except Exception as exc:
            return {"available": False, "source": str(rime_bin), "error": str(exc)}

        if rc != 0:
            tail = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit {rc}"
            return {"available": False, "source": str(rime_bin), "error": f"rime_eval failed (exit {rc}): {tail}"}
        if not summary_json.is_file():
            return {"available": False, "source": str(rime_bin), "error": "rime_eval did not emit summary JSON"}
        try:
            raw = json.loads(summary_json.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"available": False, "source": str(rime_bin), "error": f"invalid summary JSON: {exc}"}

    return normalize_rime_summary(raw, source=str(rime_bin), candidate_ea_per_100c=candidate_ea_per_100c)
