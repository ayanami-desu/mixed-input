import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from mixed_ml.eval.dataset import REPO_ROOT
from mixed_ml.eval.milestone import render_milestone_markdown, run_milestone
from mixed_ml.eval.rime_anchor import (
    apply_pangu_spacing,
    build_rime_command,
    load_rime_anchor_json,
    normalize_rime_summary,
    prepare_rime_dataset,
    replay_clause_conservative,
    run_rime_anchor_eval,
)
from mixed_ml.eval.runner import ReplayRunResult, RunnerConfig


class ConservativeReplayReferenceTests(unittest.TestCase):
    def test_one_shot_top1_and_first_page_costs(self):
        r1 = replay_clause_conservative("你好世界", "nihcuijp", lambda _: ["你好世界", "拟好"])
        self.assertEqual(r1["outcome"], "one_shot_top1")
        self.assertEqual(r1["extra_actions"], 0)

        r2 = replay_clause_conservative("你好世界", "nihcuijp", lambda _: ["拟好", "你好世界"])
        self.assertEqual(r2["outcome"], "one_shot_first_page")
        self.assertEqual(r2["extra_actions"], 1)  # digit pick = 2 vs ideal 1

    def test_paged_prefix_loose_and_unreachable(self):
        # Found on page 1 (index 8 -> page=1, idx_in_page=1 => +1 flip +2 pick = +2 extra)
        rp = replay_clause_conservative("测试句子", "ceuijuzi", lambda _: ["x"] * 8 + ["测试句子"])
        self.assertEqual(rp["outcome"], "paged")
        self.assertEqual(rp["extra_actions"], 2)

        # Prefix step across 2 decodes
        def _prefix_dec(rem):
            if rem == "ceuijuzi":
                return ["测试"]
            if rem == "juzi":
                return ["句子"]
            return []

        rpre = replay_clause_conservative("测试句子", "ceuijuzi", _prefix_dec)
        self.assertEqual(rpre["outcome"], "prefix_steps")
        self.assertEqual(rpre["steps"], 2)
        self.assertEqual(rpre["extra_actions"], 1)  # 8 + 1 + 1 = 10 vs ideal 9

        # Loose case/space match costs +1 fix-up
        rl = replay_clause_conservative("用 Swift", "ysswift", lambda _: ["用swift"])
        self.assertEqual(rl["outcome"], "one_shot_top1")
        self.assertEqual(rl["normalization_fixes"], 1)
        self.assertEqual(rl["extra_actions"], 1)

        # Unreachable penalty = 2 * rem + 1
        ru = replay_clause_conservative("测试", "ceui", lambda _: ["完全不同"])
        self.assertEqual(ru["outcome"], "unreachable")
        self.assertEqual(ru["extra_actions"], 2 * 4)  # (4 + 9) - 5 = 8


class RimeAnchorAdapterTests(unittest.TestCase):
    def _write_doc(self, path: Path):
        doc = {
            "doc_id": "d1",
            "domain": "tech",
            "clauses": [
                {"expected": "你好世界", "raw_code": "nihcuijp", "segments": ["你好", "世界"], "accept": []},
                {"expected": "测试代码", "raw_code": "ceuidm", "segments": ["测试", "代码"], "accept": []},
            ],
        }
        path.write_text(json.dumps(doc, ensure_ascii=False) + "\n", encoding="utf-8")

    def test_prepare_rime_dataset_flattens_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "docs.jsonl"
            out = root / "flat.jsonl"
            self._write_doc(src)
            ds_path, n = prepare_rime_dataset(src, out)
            self.assertEqual(ds_path, out)
            self.assertEqual(n, 2)
            rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in rows], ["d1#0", "d1#1"])

    def test_missing_binary_returns_unavailable_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "docs.jsonl"
            self._write_doc(ds)
            res = run_rime_anchor_eval(ds, rime_bin=root / "nonexistent_rime_eval")
            self.assertFalse(res["available"])
            self.assertIn("not executable", res["error"])

    def test_run_rime_anchor_eval_and_milestone_markdown_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / "docs.jsonl"
            self._write_doc(ds)
            captured = []

            def _fake_exec(cmd):
                captured.append(cmd)
                self.assertIn("--mode", cmd)
                self.assertEqual(cmd[cmd.index("--mode") + 1], "replay")
                sum_path = Path(cmd[cmd.index("--summary-json") + 1])
                sum_path.write_text(
                    json.dumps(
                        {
                            "mode": "replay",
                            "schema": "double_pinyin_flypy",
                            "total_cases": 2,
                            "target_chars": 8,
                            "extra_actions": 2,
                            "ea_per_100c": 25.0,
                            "one_shot_top1_rate": 0.5,
                            "first_page_rate": 0.5,
                            "unreachable_rate": 0.0,
                            "cn_target_cases": 2,
                            "cn_hijack_fp": 0,
                            "cn_hijack_fpr": 0.0,
                            "outcome_counts": {
                                "one_shot_top1": 1,
                                "one_shot_first_page": 0,
                                "prefix_steps": 1,
                                "paged": 0,
                                "unreachable": 0,
                            },
                            "p50_ms": 0.4,
                            "p95_ms": 1.1,
                            "p99_ms": 1.5,
                            "policy_page_size": 7,
                            "policy_max_pages": 3,
                        }
                    ),
                    encoding="utf-8",
                )
                return 0, "", ""

            anchor = run_rime_anchor_eval(
                ds,
                rime_bin=root / "rime_eval",
                candidate_ea_per_100c=10.0,
                run_cmd=_fake_exec,
            )
            self.assertEqual(len(captured), 1)
            self.assertTrue(anchor["available"])
            self.assertEqual(anchor["ea_per_100c"], 25.0)
            self.assertEqual(anchor["delta_ea_vs_rime"], -15.0)
            self.assertEqual(anchor["relative_cost_ratio"], 0.4)

            # Plug directly into milestone.run_milestone + render_milestone_markdown
            rows = [
                {
                    "doc_id": "d1",
                    "clause_index": 0,
                    "slice": "tech",
                    "category": "pure_chinese",
                    "expected": "你好世界",
                    "target_chars": 4,
                    "extra_actions": 0,
                    "outcome": "one_shot_top1",
                    "cn_target": True,
                    "cn_hijack_fp": False,
                    "normalization_fixes": 0,
                    "initial_top1_exact": True,
                    "initial_first_page": ["你好世界"],
                    "decodes": 1,
                    "decode_ms": 8.0,
                }
            ]
            fp = lambda cfg, path, *, profile, diagnostics=None: {
                "profile": profile,
                "git_commit": "abc123",
                "git_dirty": False,
                "environment": {},
                "config": {"workers": 1, "sealed": True},
                "assets_sha256": {},
                "dataset": {"path": str(path), "sha256": "same"},
                "diagnostics": diagnostics,
            }
            cfg = RunnerConfig(bench_bin=root / "b", lexicon_bin=root / "l", scheme=root / "s", models_dir=None)
            payload = run_milestone(
                holdout_path=ds,
                candidate_config=cfg,
                baseline_config=cfg,
                bootstrap_resamples=100,
                rime_summary=anchor,
                replay_fn=lambda p, c: ReplayRunResult(rows, 1.0, 1, None, {}),
                fingerprint_fn=fp,
            )
            md = render_milestone_markdown(payload)
            self.assertIn("External Anchor (Rime)", md)
            self.assertIn("Rime EA/100c: `25.0`", md)
            self.assertIn("MixedInput − Rime = `-25.00`", md)
            self.assertIn("Top-1: `0.5`", md)
            self.assertIn("Unreachable: `0.0`", md)

    def test_load_rime_anchor_json_and_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "legacy_rime.json"
            p.write_text(json.dumps({"mode": "single", "top1_accuracy": 0.44, "total_cases": 100}), encoding="utf-8")
            res = load_rime_anchor_json(p)
            self.assertTrue(res["available"])
            self.assertEqual(res["one_shot_top1_rate"], 0.44)
            self.assertIsNone(res["ea_per_100c"])

            missing = load_rime_anchor_json(root / "missing.json")
            self.assertFalse(missing["available"])

    def test_build_rime_command_includes_dirs_and_policy(self):
        cmd = build_rime_command(
            rime_bin=Path("/bin/rime_eval"),
            dataset_path=Path("/tmp/ds.jsonl"),
            out_jsonl=Path("/tmp/out.jsonl"),
            summary_json=Path("/tmp/sum.json"),
            shared_dir=Path("/tmp/shared"),
            user_dir=Path("/tmp/user"),
            page_size=7,
            max_pages=3,
        )
        self.assertIn("--shared", cmd)
        self.assertIn("--user", cmd)
        self.assertIn("--page-size", cmd)
        self.assertIn("--max-pages", cmd)

    def test_pangu_spacing_rules_and_multistep_mixed_assembly(self):
        self.assertEqual(apply_pangu_spacing("用Swift开发"), "用 Swift 开发")
        self.assertEqual(apply_pangu_spacing("U盘"), "U盘")
        self.assertEqual(apply_pangu_spacing("用U盘"), "用U盘")
        self.assertEqual(apply_pangu_spacing("B站"), "B站")
        self.assertEqual(apply_pangu_spacing("大V"), "大V")
        self.assertEqual(apply_pangu_spacing("他是大V。"), "他是大V。")
        self.assertEqual(apply_pangu_spacing("USB-C接口"), "USB-C 接口")
        self.assertEqual(apply_pangu_spacing("A/B测试"), "A/B 测试")
        self.assertEqual(apply_pangu_spacing("-你好"), "- 你好")
        self.assertEqual(apply_pangu_spacing("1.你好"), "1. 你好")

        # Multi-step mixed CN-EN assembly must NOT incur normalization_fixes
        # and must advance English by 1 key/char (not 2).
        seen_remaining: list[str] = []

        def _mixed_dec(rem: str):
            seen_remaining.append(rem)
            if rem == "ysswiftkffa":
                return ["用"]
            if rem == "swiftkffa":
                return ["Swift"]
            if rem == "kffa":
                return ["开发"]
            return []

        res = replay_clause_conservative("用 Swift 开发", "ysswiftkffa", _mixed_dec)
        self.assertEqual(seen_remaining, ["ysswiftkffa", "swiftkffa", "kffa"])
        self.assertEqual(res["outcome"], "prefix_steps")
        self.assertEqual(res["steps"], 3)
        self.assertEqual(res["normalization_fixes"], 0)
        self.assertEqual(res["actions"], len("ysswiftkffa") + 3)

        # Single-letter compound exemption in multi-step assembly (`用U盘`)
        def _compound_dec(rem: str):
            if rem == "ysUpj":
                return ["用"]
            if rem == "Upj":
                return ["U"]
            if rem == "pj":
                return ["盘"]
            return []

        rc = replay_clause_conservative("用U盘", "ysUpj", _compound_dec)
        self.assertEqual(rc["outcome"], "prefix_steps")
        self.assertEqual(rc["normalization_fixes"], 0)

    def test_prefix_tie_breaking_by_consumed_keystrokes_and_explicit_tuples(self):
        # "Swift" consumes 5 ASCII keys > "测试" consuming 4 keys (even though "测试" is 6 UTF-8 bytes)
        chosen_first: list[str] = []

        def _tie_dec(rem: str):
            chosen_first.append(rem)
            if rem == "swiftkffa":
                return ["测试", "Swift"]
            if rem == "kffa":
                return ["开发"]
            return []

        r = replay_clause_conservative("Swift 开发", "swiftkffa", _tie_dec, accept=["测试 开发"])
        self.assertEqual(chosen_first, ["swiftkffa", "kffa"])
        self.assertEqual(r["outcome"], "prefix_steps")
        self.assertEqual(r["steps"], 2)
        self.assertEqual(r["normalization_fixes"], 0)

        # Equal consumed keystrokes: exact prefix beats loose prefix
        def _exact_vs_loose(rem: str):
            if rem == "swiftkffa":
                return [("swift", 5), ("Swift", 5)]
            if rem == "kffa":
                return [("开发", 4)]
            return []

        r2 = replay_clause_conservative("Swift 开发", "swiftkffa", _exact_vs_loose)
        self.assertEqual(r2["normalization_fixes"], 0)
        self.assertEqual(r2["outcome"], "prefix_steps")

    def test_accept_alternatives_exact_loose_and_top1(self):
        r = replay_clause_conservative(
            "用 Swift 写代码",
            "ysswiftxpddma",
            lambda _: ["用 Swift 编写代码"],
            accept=["用 Swift 编写代码"],
        )
        self.assertEqual(r["outcome"], "one_shot_top1")
        self.assertTrue(r["initial_top1_exact"])
        self.assertEqual(r["normalization_fixes"], 0)
        self.assertEqual(r["extra_actions"], 0)

    def test_prepare_rime_dataset_preserves_metadata_for_doc_and_flat_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Multi-doc with multi-clause, accept, preceding_context
            doc_src = root / "multi_docs.jsonl"
            doc_src.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "doc_id": "d1",
                                "preceding_context": "前文上下文",
                                "clauses": [
                                    {"expected": "你好", "raw_code": "nihc", "accept": ["妳好", "你好"]},
                                    {"expected": "世界", "raw_code": "uijp", "accept": []},
                                ],
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "doc_id": "d2",
                                "clauses": [
                                    {"expected": "用 Swift", "raw_code": "ysswift", "accept": ["使用 Swift"]},
                                ],
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            doc_out = root / "multi_flat.jsonl"
            ds_path, n = prepare_rime_dataset(doc_src, doc_out)
            self.assertEqual(ds_path, doc_out)
            self.assertEqual(n, 3)
            rows = [json.loads(ln) for ln in doc_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["doc_id"] for r in rows], ["d1", "d1", "d2"])
            self.assertEqual([r["clause_index"] for r in rows], [0, 1, 0])
            self.assertEqual([r["new_doc"] for r in rows], [True, False, True])
            self.assertEqual(rows[0]["accept"], ["妳好"])
            self.assertEqual(rows[0]["preceding_context"], "前文上下文")
            self.assertEqual(rows[2]["accept"], ["使用 Swift"])

            # Single-clause flat JSONL
            flat_src = root / "flat_in.jsonl"
            flat_src.write_text(
                "\n".join(
                    [
                        json.dumps({"id": "s1", "raw_code": "nihc", "expected": "你好", "accept": ["妳好"]}, ensure_ascii=False),
                        json.dumps({"id": "s2", "doc_id": "g1", "raw_code": "uijp", "expected": "世界"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            flat_out = root / "flat_norm.jsonl"
            fds, fn = prepare_rime_dataset(flat_src, flat_out)
            self.assertEqual(fds, flat_out)
            self.assertEqual(fn, 2)
            frows = [json.loads(ln) for ln in flat_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["doc_id"] for r in frows], ["s1", "g1"])
            self.assertEqual([r["new_doc"] for r in frows], [True, True])
            self.assertEqual(frows[0]["accept"], ["妳好"])
            self.assertEqual(frows[1]["accept"], [])

    def test_normalize_rime_summary_includes_capability_metadata(self):
        norm = normalize_rime_summary(
            {
                "mode": "replay",
                "schema": "double_pinyin_flypy",
                "total_cases": 10,
                "documents": 4,
                "ea_per_100c": 20.0,
                "user_dict_isolated_per_doc": True,
                "clauses_with_preceding_context": 3,
                "preceding_context_supported": False,
            },
            source="rime_eval",
            candidate_ea_per_100c=10.0,
        )
        self.assertEqual(norm["documents"], 4)
        self.assertTrue(norm["user_dict_isolated_per_doc"])
        self.assertEqual(norm["clauses_with_preceding_context"], 3)
        self.assertFalse(norm["preceding_context_supported"])
        self.assertIn("preceding_context", norm["preceding_context_note"])


_MOCK_RIME_HEADER = r"""
#ifndef RIME_API_H_
#define RIME_API_H_
#include <stddef.h>
#include <stdint.h>
typedef uintptr_t RimeSessionId;
typedef int Bool;
#ifndef False
#define False 0
#endif
#ifndef True
#define True 1
#endif
#define RIME_STRUCT_INIT(Type, var) ((var).data_size = sizeof(Type) - sizeof((var).data_size))
#define RIME_STRUCT(Type, var) Type var = {0}; RIME_STRUCT_INIT(Type, var);
typedef struct rime_traits_t {
  int data_size;
  const char* shared_data_dir;
  const char* user_data_dir;
  const char* distribution_name;
  const char* distribution_code_name;
  const char* distribution_version;
  const char* app_name;
  const char** modules;
  int min_log_level;
  const char* log_dir;
  const char* prebuilt_data_dir;
  const char* staging_dir;
} RimeTraits;
typedef struct {
  int length;
  int cursor_pos;
  int sel_start;
  int sel_end;
  char* preedit;
} RimeComposition;
typedef struct rime_candidate_t {
  char* text;
  char* comment;
  void* reserved;
} RimeCandidate;
typedef struct {
  int page_size;
  int page_no;
  Bool is_last_page;
  int highlighted_candidate_index;
  int num_candidates;
  RimeCandidate* candidates;
  char* select_keys;
} RimeMenu;
typedef struct rime_commit_t {
  int data_size;
  char* text;
} RimeCommit;
typedef struct rime_context_t {
  int data_size;
  RimeComposition composition;
  RimeMenu menu;
  char* commit_text_preview;
  char** select_labels;
} RimeContext;
typedef struct rime_status_t {
  int data_size;
  char* schema_id;
} RimeStatus;
typedef struct rime_candidate_list_iterator_t {
  void* ptr;
  int index;
  RimeCandidate candidate;
} RimeCandidateListIterator;
typedef struct {
  void (*setup)(RimeTraits* traits);
  void (*initialize)(RimeTraits* traits);
  void (*finalize)(void);
  Bool (*start_maintenance)(Bool full_check);
  void (*join_maintenance_thread)(void);
  RimeSessionId (*create_session)(void);
  Bool (*destroy_session)(RimeSessionId sid);
  Bool (*select_schema)(RimeSessionId sid, const char* schema_id);
  Bool (*get_current_schema)(RimeSessionId sid, char* buf, size_t cap);
  Bool (*get_status)(RimeSessionId sid, RimeStatus* status);
  Bool (*free_status)(RimeStatus* status);
  void (*clear_composition)(RimeSessionId sid);
  Bool (*set_input)(RimeSessionId sid, const char* input);
  const char* (*get_input)(RimeSessionId sid);
  Bool (*get_context)(RimeSessionId sid, RimeContext* ctx);
  Bool (*free_context)(RimeContext* ctx);
  Bool (*select_candidate)(RimeSessionId sid, size_t index);
  Bool (*get_commit)(RimeSessionId sid, RimeCommit* commit);
  Bool (*free_commit)(RimeCommit* commit);
  Bool (*candidate_list_begin)(RimeSessionId sid, RimeCandidateListIterator* iter);
  Bool (*candidate_list_next)(RimeCandidateListIterator* iter);
  void (*candidate_list_end)(RimeCandidateListIterator* iter);
} RimeApi;
RimeApi* rime_get_api(void);
#endif
"""

_MOCK_RIME_IMPL = r"""
#include "rime_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_user_dir[1024] = "";
static char g_schema[128] = "double_pinyin_flypy";
static char g_input[1024] = "";
static char g_preedit[2048] = "";
static int g_sel_start = 0;
static char g_commit_text[2048] = "";
static int g_has_commit = 0;
static int g_step = 0;

static const char *g_cands[16];
static int g_ncands = 0;

static int has_learned_marker(void) {
  if (!g_user_dir[0]) return 0;
  char p[1200];
  snprintf(p, sizeof(p), "%s/learned.txt", g_user_dir);
  FILE *f = fopen(p, "r");
  if (!f) return 0;
  fclose(f);
  return 1;
}

static void write_learned_marker(void) {
  if (!g_user_dir[0]) return;
  char p[1200];
  snprintf(p, sizeof(p), "%s/learned.txt", g_user_dir);
  FILE *f = fopen(p, "w");
  if (f) {
    fputs("1\n", f);
    fclose(f);
  }
}

static void refresh_candidates(void) {
  g_ncands = 0;
  if (!strcmp(g_input, "ysswiftkffa")) {
    if (g_step == 0) {
      g_cands[g_ncands++] = "用";
      snprintf(g_preedit, sizeof(g_preedit), "%s", "ysswiftkffa");
      g_sel_start = 0;
    } else if (g_step == 1) {
      g_cands[g_ncands++] = "Swift";
      snprintf(g_preedit, sizeof(g_preedit), "%s", "用swiftkffa");
      g_sel_start = (int)strlen("用");
    } else if (g_step == 2) {
      g_cands[g_ncands++] = "开发";
      snprintf(g_preedit, sizeof(g_preedit), "%s", "用Swiftkffa");
      g_sel_start = (int)strlen("用Swift");
    }
  } else if (!strcmp(g_input, "failpick")) {
    g_cands[g_ncands++] = "测";
    snprintf(g_preedit, sizeof(g_preedit), "%s", "failpick");
    g_sel_start = 0;
  } else if (!strcmp(g_input, "noprog")) {
    g_cands[g_ncands++] = "测";
    snprintf(g_preedit, sizeof(g_preedit), "%s", "noprog");
    g_sel_start = 0;
  } else if (!strcmp(g_input, "tiecase")) {
    if (g_step == 0) {
      // "测试" is 6 UTF-8 bytes (4 keys); "Swift" is 5 bytes (5 keys).
      // Consumed-key ordering must pick "Swift" (index 1) over "测试" (index 0).
      g_cands[g_ncands++] = "测试";
      g_cands[g_ncands++] = "Swift";
      snprintf(g_preedit, sizeof(g_preedit), "%s", "tiecase");
      g_sel_start = 0;
    } else {
      g_cands[g_ncands++] = "开发";
      snprintf(g_preedit, sizeof(g_preedit), "%s", "Swiftca");
      g_sel_start = 5;
    }
  } else if (!strcmp(g_input, "altcode")) {
    g_cands[g_ncands++] = "备选答案";
    snprintf(g_preedit, sizeof(g_preedit), "%s", "altcode");
    g_sel_start = 0;
  } else if (!strcmp(g_input, "iso_train")) {
    g_cands[g_ncands++] = "已学习";
    snprintf(g_preedit, sizeof(g_preedit), "%s", "iso_train");
    g_sel_start = 0;
  } else if (!strcmp(g_input, "iso_probe")) {
    if (has_learned_marker()) {
      g_cands[g_ncands++] = "已学习";
      g_cands[g_ncands++] = "默认词";
    } else {
      g_cands[g_ncands++] = "默认词";
      g_cands[g_ncands++] = "已学习";
    }
    snprintf(g_preedit, sizeof(g_preedit), "%s", "iso_probe");
    g_sel_start = 0;
  } else if (!strcmp(g_input, "u_esc")) {
    g_cands[g_ncands++] = "你好😀";
    snprintf(g_preedit, sizeof(g_preedit), "%s", "u_esc");
    g_sel_start = 0;
  }
}

static void m_setup(RimeTraits* t) { (void)t; }
static void m_initialize(RimeTraits* t) {
  if (t && t->user_data_dir) snprintf(g_user_dir, sizeof(g_user_dir), "%s", t->user_data_dir);
}
static void m_finalize(void) {}
static Bool m_start_maint(Bool f) { (void)f; return True; }
static void m_join_maint(void) {}
static RimeSessionId m_create_session(void) { return 1; }
static Bool m_destroy_session(RimeSessionId s) { (void)s; return True; }
static Bool m_select_schema(RimeSessionId s, const char* sc) {
  (void)s;
  if (sc) snprintf(g_schema, sizeof(g_schema), "%s", sc);
  return True;
}
static Bool m_get_current_schema(RimeSessionId s, char* buf, size_t cap) {
  (void)s;
  snprintf(buf, cap, "%s", g_schema);
  return True;
}
static Bool m_get_status(RimeSessionId s, RimeStatus* st) {
  (void)s;
  if (st) st->schema_id = g_schema;
  return True;
}
static void m_free_status(RimeStatus* st) { (void)st; }
static Bool m_free_status_b(RimeStatus* st) { m_free_status(st); return True; }
static void m_clear(RimeSessionId s) {
  (void)s;
  g_input[0] = '\0';
  g_preedit[0] = '\0';
  g_sel_start = 0;
  g_commit_text[0] = '\0';
  g_has_commit = 0;
  g_step = 0;
  g_ncands = 0;
}
static Bool m_set_input(RimeSessionId s, const char* inp) {
  (void)s;
  snprintf(g_input, sizeof(g_input), "%s", inp ? inp : "");
  g_step = 0;
  g_has_commit = 0;
  refresh_candidates();
  return True;
}
static const char* m_get_input(RimeSessionId s) { (void)s; return g_input; }
static Bool m_get_context(RimeSessionId s, RimeContext* ctx) {
  (void)s;
  if (!ctx) return False;
  ctx->composition.preedit = g_preedit;
  ctx->composition.length = (int)strlen(g_preedit);
  ctx->composition.cursor_pos = ctx->composition.length;
  ctx->composition.sel_start = g_sel_start;
  ctx->composition.sel_end = ctx->composition.length;
  return True;
}
static Bool m_free_context(RimeContext* ctx) { (void)ctx; return True; }
static Bool m_select_candidate(RimeSessionId s, size_t idx) {
  (void)s;
  if (!strcmp(g_input, "failpick")) return False;
  if (!strcmp(g_input, "noprog")) return True; // succeeds but does not advance state
  if (!strcmp(g_input, "ysswiftkffa")) {
    g_step++;
    if (g_step >= 3) {
      snprintf(g_commit_text, sizeof(g_commit_text), "%s", "用 Swift 开发");
      g_has_commit = 1;
      g_input[0] = '\0';
    } else {
      refresh_candidates();
    }
    return True;
  }
  if (!strcmp(g_input, "tiecase")) {
    if (g_step == 0) {
      if (idx == 0) return False; // would fail if it wrongly picked "测试"
      g_step = 1;
      refresh_candidates();
      return True;
    }
    snprintf(g_commit_text, sizeof(g_commit_text), "%s", "Swift 开发");
    g_has_commit = 1;
    g_input[0] = '\0';
    return True;
  }
  if (!strcmp(g_input, "iso_train")) {
    write_learned_marker();
    snprintf(g_commit_text, sizeof(g_commit_text), "%s", "已学习");
    g_has_commit = 1;
    g_input[0] = '\0';
    return True;
  }
  if (idx < (size_t)g_ncands) {
    snprintf(g_commit_text, sizeof(g_commit_text), "%s", g_cands[idx]);
    g_has_commit = 1;
    g_input[0] = '\0';
    return True;
  }
  return False;
}
static Bool m_get_commit(RimeSessionId s, RimeCommit* c) {
  (void)s;
  if (!g_has_commit) return False;
  c->text = g_commit_text;
  g_has_commit = 0;
  return True;
}
static Bool m_free_commit(RimeCommit* c) { (void)c; return True; }
static Bool m_cand_begin(RimeSessionId s, RimeCandidateListIterator* it) {
  (void)s;
  it->index = -1;
  it->ptr = NULL;
  it->candidate.text = NULL;
  return True;
}
static Bool m_cand_next(RimeCandidateListIterator* it) {
  it->index++;
  if (it->index >= g_ncands) return False;
  it->candidate.text = (char*)g_cands[it->index];
  return True;
}
static void m_cand_end(RimeCandidateListIterator* it) { (void)it; }

static RimeApi g_api = {
  m_setup, m_initialize, m_finalize, m_start_maint, m_join_maint,
  m_create_session, m_destroy_session, m_select_schema, m_get_current_schema,
  m_get_status, m_free_status_b, m_clear, m_set_input, m_get_input,
  m_get_context, m_free_context, m_select_candidate, m_get_commit, m_free_commit,
  m_cand_begin, m_cand_next, m_cand_end
};

RimeApi* rime_get_api(void) { return &g_api; }
"""


class RimeEvalCDriverTests(unittest.TestCase):
    def _compile_mock_rime_eval(self, work_dir: Path) -> Path:
        cc = shutil.which("clang") or shutil.which("gcc")
        if not cc:
            self.skipTest("No C compiler available")
        (work_dir / "rime_api.h").write_text(_MOCK_RIME_HEADER, encoding="utf-8")
        mock_c = work_dir / "mock_rime.c"
        mock_c.write_text(_MOCK_RIME_IMPL, encoding="utf-8")
        bin_path = work_dir / "rime_eval_mock"
        src_c = REPO_ROOT / "ml" / "tools" / "rime_eval.c"
        proc = subprocess.run(
            [cc, "-O2", "-Wall", "-Wextra", "-Wno-comment", "-I", str(work_dir), "-o", str(bin_path), str(src_c), str(mock_c)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Compile failed:\n{proc.stderr}")
        return bin_path

    def test_c_driver_replay_semantics_isolation_and_json_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_path = self._compile_mock_rime_eval(root)
            ds = root / "cases.jsonl"
            out_jsonl = root / "out.jsonl"
            summary_json = root / "summary.json"

            # Raw JSONL lines exercising all 5 requirements:
            # 1. Mixed CN-EN multi-step Pangu auto-spacing (0 normalization_fixes)
            # 2. Selection failure without double-charging (actions = len + 2*len + 1)
            # 3. Non-progress without double-charging (actions = len + 2*len + 1)
            # 4. Prefix tie-breaking by consumed keystrokes ("Swift" beats "测试")
            # 5. `accept` alternative matching
            # 6. Per-doc user_data_dir isolation (doc_iso_1 learns -> clause 2 sees it; doc_iso_2 does not)
            # 7. Nested key substrings + \uXXXX + UTF-16 surrogate pair (\uD83D\uDE00 = 😀)
            lines = [
                json.dumps(
                    {
                        "id": "pangu#0",
                        "doc_id": "doc_pangu",
                        "new_doc": True,
                        "raw_code": "ysswiftkffa",
                        "expected": "用 Swift 开发",
                        "accept": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "fail#0",
                        "doc_id": "doc_fail",
                        "new_doc": True,
                        "raw_code": "failpick",
                        "expected": "测试一下",
                        "accept": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "noprog#0",
                        "doc_id": "doc_noprog",
                        "new_doc": True,
                        "raw_code": "noprog",
                        "expected": "测试一下",
                        "accept": [],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "tie#0",
                        "doc_id": "doc_tie",
                        "new_doc": True,
                        "raw_code": "tiecase",
                        "expected": "Swift 开发",
                        "accept": ["测试 开发"],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "alt#0",
                        "doc_id": "doc_alt",
                        "new_doc": True,
                        "raw_code": "altcode",
                        "expected": "标准答案",
                        "accept": ["备选答案"],
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "iso1#0",
                        "doc_id": "doc_iso_1",
                        "new_doc": True,
                        "raw_code": "iso_train",
                        "expected": "已学习",
                        "preceding_context": "前文",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "iso1#1",
                        "doc_id": "doc_iso_1",
                        "new_doc": False,
                        "raw_code": "iso_probe",
                        "expected": "已学习",
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "id": "iso2#0",
                        "doc_id": "doc_iso_2",
                        "new_doc": True,
                        "raw_code": "iso_probe",
                        "expected": "已学习",
                    },
                    ensure_ascii=False,
                ),
                # Raw JSON string with nested fake keys and \uXXXX + surrogate pair escapes
                (
                    '{"note": "\\"raw_code\\":\\"fake\\",\\"expected\\":\\"fake\\"", '
                    '"nested": {"raw_code": "wrong", "expected": "wrong"}, '
                    '"id": "json_esc#0", "doc_id": "doc_json", "new_doc": true, '
                    '"raw_code": "u_esc", "expected": "\\u4f60\\u597d\\uD83D\\uDE00"}'
                ),
            ]
            ds.write_text("\n".join(lines) + "\n", encoding="utf-8")

            proc = subprocess.run(
                [
                    str(bin_path),
                    "--mode", "replay",
                    "--dataset", str(ds),
                    "--output", str(out_jsonl),
                    "--summary-json", str(summary_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            rows = {r["id"]: r for r in (json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines())}
            summary = json.loads(summary_json.read_text(encoding="utf-8"))

            # 1. Pangu multi-step mixed assembly: 0 normalization fixes, 3 steps
            self.assertEqual(rows["pangu#0"]["outcome"], "prefix_steps")
            self.assertEqual(rows["pangu#0"]["steps"], 3)
            self.assertEqual(rows["pangu#0"]["normalization_fixes"], 0)
            self.assertEqual(rows["pangu#0"]["actions"], len("ysswiftkffa") + 3)

            # 2. Selection failure: NO double-charging
            self.assertEqual(rows["fail#0"]["outcome"], "unreachable")
            self.assertEqual(rows["fail#0"]["steps"], 0)
            self.assertEqual(rows["fail#0"]["normalization_fixes"], 0)
            self.assertEqual(rows["fail#0"]["actions"], len("failpick") + 2 * len("failpick") + 1)

            # 3. Non-progress: NO double-charging
            self.assertEqual(rows["noprog#0"]["outcome"], "unreachable")
            self.assertEqual(rows["noprog#0"]["steps"], 0)
            self.assertEqual(rows["noprog#0"]["normalization_fixes"], 0)
            self.assertEqual(rows["noprog#0"]["actions"], len("noprog") + 2 * len("noprog") + 1)

            # 4. Prefix tie-breaking picked "Swift" (rank 1 -> +2) then "开发" (rank 0 -> +1)
            self.assertEqual(rows["tie#0"]["outcome"], "prefix_steps")
            self.assertEqual(rows["tie#0"]["steps"], 2)
            self.assertEqual(rows["tie#0"]["normalization_fixes"], 0)
            self.assertEqual(rows["tie#0"]["actions"], len("tiecase") + 2 + 1)

            # 5. `accept` match
            self.assertEqual(rows["alt#0"]["outcome"], "one_shot_top1")
            self.assertTrue(rows["alt#0"]["initial_top1_exact"])
            self.assertEqual(rows["alt#0"]["extra_actions"], 0)

            # 6. Per-document isolation:
            #    doc_iso_1 clause 2 sees learned marker -> "已学习" is rank 0 (one_shot_top1)
            #    doc_iso_2 clause 1 has fresh user_data_dir -> "已学习" is rank 1 (one_shot_first_page)
            self.assertEqual(rows["iso1#1"]["outcome"], "one_shot_top1")
            self.assertEqual(rows["iso2#0"]["outcome"], "one_shot_first_page")

            # 7. Lexical JSON parser decoded nested/fake keys & \u4f60\u597d\uD83D\uDE00 cleanly
            self.assertEqual(rows["json_esc#0"]["outcome"], "one_shot_top1")
            self.assertTrue(rows["json_esc#0"]["initial_top1_exact"])
            self.assertEqual(rows["json_esc#0"]["target_chars"], 3)

            # Summary metadata checks
            self.assertEqual(summary["documents"], 8)
            self.assertTrue(summary["user_dict_isolated_per_doc"])
            self.assertEqual(summary["clauses_with_preceding_context"], 1)
            self.assertFalse(summary["preceding_context_supported"])


if __name__ == "__main__":
    unittest.main()
