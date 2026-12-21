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
from collections.abc import Callable, Sequence
from typing import Any

from .dataset import REPO_ROOT
from .runner import run_subprocess_cmd

DEFAULT_RIME_BIN = REPO_ROOT / "ml" / "build" / "rime_eval"
DEFAULT_RIME_SCHEMA = "double_pinyin_flypy"
DEFAULT_PAGE_SIZE = 7
DEFAULT_MAX_PAGES = 3


_SINGLE_LETTER_RIGHT_PUNCT_EXEMPT = frozenset("。，！？、；：）】》”’")
_SINGLE_LETTER_LEFT_TOKEN_CONNECTORS = frozenset("-/_+.&")
_PRECEDING_CONTEXT_NOTE = (
    "Rime does not support cross-clause preceding_context injection; "
    "clauses with preceding_context are decoded without prior-sentence context."
)


def _is_cjk(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF)


def _is_ascii_alnum(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (48 <= cp <= 57) or (65 <= cp <= 90) or (97 <= cp <= 122)


def _is_ascii_upper(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return 65 <= cp <= 90


def _needs_pangu_space(prev2: str | None, left: str, right: str, next2: str | None) -> bool:
    is_cjk_to_ascii = _is_cjk(left) and _is_ascii_alnum(right)
    is_ascii_to_cjk = _is_ascii_alnum(left) and _is_cjk(right)
    if not (is_cjk_to_ascii or is_ascii_to_cjk):
        return False

    # Exempt single uppercase letter before CJK (`U盘`, `B站`, `C语言`, `N次`)
    # unless preceded by an ASCII token/connector (`USB-C 接口`, `A/B 测试`).
    if is_ascii_to_cjk and _is_ascii_upper(left):
        preceded = prev2 is not None and (
            _is_ascii_alnum(prev2) or prev2 in _SINGLE_LETTER_LEFT_TOKEN_CONNECTORS
        )
        if not preceded:
            return False

    # Exempt CJK before a standalone single uppercase letter (`用U盘`, `在B站`, `大V`, `他是大V。`).
    if is_cjk_to_ascii and _is_ascii_upper(right):
        is_standalone_right = (
            next2 is None
            or _is_cjk(next2)
            or next2 in _SINGLE_LETTER_RIGHT_PUNCT_EXEMPT
        )
        if is_standalone_right:
            return False

    return True


def apply_pangu_spacing(text: str) -> str:
    """Insert Pangu spaces between adjacent CJK and ASCII alphanumeric boundaries.

    Mirrors `MixedTextFormatter.applyPanguSpacing` in Swift, preserving single-letter
    Chinese-English compounds (`U盘`, `B站`, `大V`) and connector tokens (`USB-C 接口`).
    """
    if len(text) < 2:
        return text
    has_ascii = any(ord(ch) < 0x80 for ch in text)
    has_non_ascii = any(ord(ch) >= 0x80 for ch in text)
    if not (has_ascii and has_non_ascii):
        return text

    out: list[str] = []
    n = len(text)
    for idx, ch in enumerate(text):
        if idx > 0:
            prev = text[idx - 1]
            prev2 = text[idx - 2] if idx >= 2 else None
            next2 = text[idx + 1] if idx + 1 < n else None
            is_leading_list_marker = False
            if _is_cjk(ch):
                if idx == 1 and prev == "-":
                    is_leading_list_marker = True
                elif idx >= 2 and prev == ".":
                    is_leading_list_marker = all(
                        ord(c) < 0x80 and c.isdigit() for c in text[: idx - 1]
                    )
            if is_leading_list_marker or _needs_pangu_space(prev2, prev, ch, next2):
                out.append(" ")
        out.append(ch)
    return "".join(out)


def _join_with_pangu(locked: str, piece: str) -> str:
    """Join locked prefix and candidate text using `CompositionSession.joinTexts` + Pangu spacing."""
    if not locked:
        return apply_pangu_spacing(piece)
    if not piece:
        return apply_pangu_spacing(locked)
    sep = " " if (_is_ascii_alnum(locked[-1]) and _is_ascii_alnum(piece[0])) else ""
    return apply_pangu_spacing(locked + sep + piece)


def _estimate_consumed_code_len(text: str) -> int:
    """Estimate double-pinyin keystrokes consumed by `text` (ASCII=1, non-ASCII=2)."""
    consumed = 0
    for ch in text:
        cp = ord(ch)
        if cp < 0x80:
            if not ch.isspace():
                consumed += 1
        elif cp != 0x3000:
            consumed += 2
    return consumed


def _unpack_candidate(item: Any) -> tuple[str, int | None]:
    """Unpack a candidate from `decode_fn` as `(text, explicit_consumed_code_len)`."""
    if isinstance(item, str):
        return item, None
    if isinstance(item, tuple) and len(item) >= 2:
        text = str(item[0])
        consumed = int(item[1]) if item[1] is not None else None
        return text, consumed
    if hasattr(item, "text"):
        text = str(item.text)
        raw_consumed = getattr(item, "consumed_code_length", None)
        if raw_consumed is None:
            raw_consumed = getattr(item, "consumedCodeLength", None)
        consumed = int(raw_consumed) if raw_consumed is not None else None
        return text, consumed
    return str(item), None


def _loose_norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if not ch.isspace())


def replay_clause_conservative(
    expected: str,
    raw_code: str,
    decode_fn: Callable[[str], Sequence[str | tuple[str, int]]],
    *,
    accept: Sequence[str] = (),
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> dict[str, Any]:
    """Reference conservative-user simulation mirroring `ConservativeUserSimulator.swift`.

    `decode_fn(remaining_code)` returns ordered candidate texts (page-flattened), or
    `(text, consumed_code_length)` tuples when exact consumed keystrokes are known.
    Action cost: key=1, page-1 rank-1=1, any other pick=2, each page flip=1,
    loose (case/space) match fix=+1, unreachable remainder=2*rem+1.
    """
    accepted = [expected] + [a for a in accept if a and a != expected]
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
        raw_candidates = list(decode_fn(remaining))
        candidates = [_unpack_candidate(item) for item in raw_candidates]
        if steps == 0:
            top1 = candidates[0][0] if candidates else remaining
            initial_top1_exact = top1 in accepted_set

        chosen_idx: int | None = None
        chosen_page = 0
        chosen_loose = False
        chosen_whole = False
        chosen_trial = ""
        chosen_consumed = 1

        for p in range(max_pages):
            start = p * page_size
            if start >= len(candidates):
                break
            end = min(start + page_size, len(candidates))

            loose_whole: tuple[int, str, int] | None = None
            # (idx, consumed_code_len, is_loose, trial_text)
            best_part: tuple[int, int, bool, str] | None = None

            for i in range(start, end):
                cand_text, explicit_consumed = candidates[i]
                if not cand_text:
                    continue
                consumed = (
                    explicit_consumed
                    if explicit_consumed is not None
                    else _estimate_consumed_code_len(cand_text)
                )
                trial = _join_with_pangu(locked, cand_text)
                if trial in accepted_set:
                    chosen_idx = i
                    chosen_page = p
                    chosen_loose = False
                    chosen_whole = True
                    chosen_trial = trial
                    chosen_consumed = consumed
                    break
                trial_loose = _loose_norm(trial)
                if trial_loose in loose_set:
                    if loose_whole is None:
                        loose_whole = (i, trial, consumed)
                    continue
                is_exact_prefix = any(a.startswith(trial) for a in accepted)
                is_loose_prefix = (
                    not is_exact_prefix
                    and bool(trial_loose)
                    and any(la.startswith(trial_loose) for la in loose_accepted)
                )
                if is_exact_prefix or is_loose_prefix:
                    is_loose = not is_exact_prefix
                    if best_part is None:
                        best_part = (i, consumed, is_loose, trial)
                    else:
                        _, cur_consumed, cur_loose, _ = best_part
                        better = (consumed > cur_consumed) or (
                            consumed == cur_consumed and cur_loose and not is_loose
                        )
                        if better:
                            best_part = (i, consumed, is_loose, trial)

            if chosen_idx is not None:
                break
            if loose_whole is not None:
                chosen_idx, chosen_trial, chosen_consumed = loose_whole
                chosen_page, chosen_loose, chosen_whole = p, True, True
                break
            if best_part is not None:
                chosen_idx, chosen_consumed, chosen_loose, chosen_trial = best_part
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
        locked = chosen_trial

        if chosen_whole:
            committed = True
            remaining = ""
            break
        step_consume = max(1, min(len(remaining), chosen_consumed))
        remaining = remaining[step_consume:]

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


def _clean_accept_list(raw_accept: Any, expected: str) -> list[str]:
    if not isinstance(raw_accept, list):
        return []
    out: list[str] = []
    seen = {expected}
    for item in raw_accept:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def prepare_rime_dataset(dataset_path: Path, out_path: Path) -> tuple[Path, int]:
    """Normalize document or flat JSONL into canonical clause rows for `rime_eval`.

    Preserves `doc_id`, `clause_index`, `new_doc`, `accept`, and `preceding_context`
    for both multi-clause document JSONL and single-clause flat JSONL.
    """
    lines = [ln for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        out_path.write_text("", encoding="utf-8")
        return out_path, 0

    out_rows: list[str] = []
    prev_doc_id: str | None = None
    for line_idx, raw in enumerate(lines):
        obj = json.loads(raw)
        if "clauses" in obj:
            doc_id = str(obj.get("doc_id") or obj.get("id") or f"doc_{line_idx}")
            preceding = str(obj.get("preceding_context") or "")
            emitted_in_doc = 0
            for idx, clause in enumerate(obj.get("clauses") or []):
                expected = clause.get("expected")
                raw_code = clause.get("raw_code")
                if not expected or not raw_code:
                    continue
                exp_str = str(expected)
                row = {
                    "id": f"{doc_id}#{idx}",
                    "doc_id": doc_id,
                    "clause_index": idx,
                    "new_doc": emitted_in_doc == 0,
                    "raw_code": str(raw_code),
                    "expected": exp_str,
                    "accept": _clean_accept_list(clause.get("accept"), exp_str),
                    "preceding_context": preceding,
                }
                out_rows.append(json.dumps(row, ensure_ascii=False))
                emitted_in_doc += 1
            if emitted_in_doc > 0:
                prev_doc_id = doc_id
        else:
            expected = obj.get("expected")
            raw_code = obj.get("raw_code")
            if not expected or not raw_code:
                continue
            exp_str = str(expected)
            row_id = str(obj.get("id") or obj.get("doc_id") or f"doc_{line_idx}")
            doc_id = str(obj.get("doc_id") or row_id)
            clause_index = int(obj.get("clause_index") or 0)
            explicit_new_doc = obj.get("new_doc")
            is_new_doc = (
                bool(explicit_new_doc)
                if isinstance(explicit_new_doc, bool)
                else (doc_id != prev_doc_id)
            )
            row = {
                "id": row_id,
                "doc_id": doc_id,
                "clause_index": clause_index,
                "new_doc": is_new_doc,
                "raw_code": str(raw_code),
                "expected": exp_str,
                "accept": _clean_accept_list(obj.get("accept"), exp_str),
                "preceding_context": str(obj.get("preceding_context") or ""),
            }
            out_rows.append(json.dumps(row, ensure_ascii=False))
            prev_doc_id = doc_id

    out_path.write_text("\n".join(out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
    return out_path, len(out_rows)


def normalize_rime_summary(
    raw: dict[str, Any],
    *,
    source: str,
    candidate_ea_per_100c: float | None = None,
) -> dict[str, Any]:
    """Normalize a `rime_eval` JSON summary into the `milestone.py` `rime_anchor` shape."""
    ea = raw.get("ea_per_100c")
    ea_val = round(float(ea), 4) if isinstance(ea, (int, float)) else None
    top1 = raw.get("one_shot_top1_rate")
    if top1 is None:
        top1 = raw.get("top1_accuracy")
    top1_val = round(float(top1), 6) if isinstance(top1, (int, float)) else None
    unr = raw.get("unreachable_rate")
    unr_val = round(float(unr), 6) if isinstance(unr, (int, float)) else None

    delta_ea: float | None = None
    rel_ratio: float | None = None
    if ea_val is not None and isinstance(candidate_ea_per_100c, (int, float)):
        delta_ea = round(float(candidate_ea_per_100c) - ea_val, 4)
        if ea_val > 0.0:
            rel_ratio = round(float(candidate_ea_per_100c) / ea_val, 4)

    out: dict[str, Any] = {
        "available": True,
        "source": source,
        "mode": raw.get("mode", "replay"),
        "schema": raw.get("schema"),
        "total_cases": raw.get("total_cases"),
        "documents": raw.get("documents"),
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
        "user_dict_isolated_per_doc": raw.get("user_dict_isolated_per_doc"),
        "clauses_with_preceding_context": raw.get("clauses_with_preceding_context"),
        "preceding_context_supported": bool(raw.get("preceding_context_supported", False)),
        "preceding_context_note": raw.get("preceding_context_note") or _PRECEDING_CONTEXT_NOTE,
        "delta_ea_vs_rime": delta_ea,
        "relative_cost_ratio": rel_ratio,
    }
    if candidate_ea_per_100c is not None:
        out["candidate_ea_per_100c"] = round(float(candidate_ea_per_100c), 4)
    return out


def load_rime_anchor_json(
    path: Path,
    *,
    candidate_ea_per_100c: float | None = None,
) -> dict[str, Any]:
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
    shared_dir: Path | None = None,
    user_dir: Path | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> list[str]:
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


def run_rime_anchor_eval(
    dataset_path: Path,
    *,
    rime_bin: Path = DEFAULT_RIME_BIN,
    schema: str = DEFAULT_RIME_SCHEMA,
    shared_dir: Path | None = None,
    user_dir: Path | None = None,
    page_size: int = DEFAULT_PAGE_SIZE,
    max_pages: int = DEFAULT_MAX_PAGES,
    candidate_ea_per_100c: float | None = None,
    run_cmd: Callable[[Sequence[str]], tuple[int, str, str]] | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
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

    exec_fn = run_cmd or (lambda cmd: run_subprocess_cmd(cmd, timeout=timeout))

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
