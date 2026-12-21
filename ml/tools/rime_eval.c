// Headless librime driver: replay benchmark raw_code through a Rime schema
// in single-shot, sequential (oracle apostrophe-segmented), or streaming
// (prefix keystroke-by-keystroke) mode, emitting JSONL + optional summary JSON.
//
// Build:
//   clang -O2 -Wall -Wextra -o ml/build/rime_eval ml/tools/rime_eval.c \
//     -I/opt/homebrew/opt/librime/include -L/opt/homebrew/opt/librime/lib \
//     -lrime -Wl,-rpath,/opt/homebrew/opt/librime/lib
#include <rime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXLINE 8192
#define TOPN 5

typedef struct {
  double *data;
  size_t count;
  size_t cap;
} LatVec;

static void latvec_init(LatVec *v, size_t initial_cap) {
  v->cap = initial_cap ? initial_cap : 4096;
  v->count = 0;
  v->data = (double *)malloc(v->cap * sizeof(double));
  if (!v->data) {
    fprintf(stderr, "out of memory allocating LatVec\n");
    exit(1);
  }
}

static void latvec_push(LatVec *v, double val) {
  if (v->count >= v->cap) {
    size_t new_cap = v->cap * 2;
    double *p = (double *)realloc(v->data, new_cap * sizeof(double));
    if (!p) {
      fprintf(stderr, "out of memory growing LatVec\n");
      exit(1);
    }
    v->data = p;
    v->cap = new_cap;
  }
  v->data[v->count++] = val;
}

static void latvec_free(LatVec *v) {
  free(v->data);
  v->data = NULL;
  v->count = 0;
  v->cap = 0;
}

static int compare_latency(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double latvec_percentile(LatVec *v, double q, int already_sorted) {
  if (v->count == 0) return 0.0;
  if (!already_sorted) qsort(v->data, v->count, sizeof(double), compare_latency);
  size_t idx = (size_t)(q * (double)v->count);
  if (idx >= v->count) idx = v->count - 1;
  return v->data[idx];
}

static double elapsed_ms(struct timespec t0, struct timespec t1) {
  return (double)(t1.tv_sec - t0.tv_sec) * 1000.0 +
         (double)(t1.tv_nsec - t0.tv_nsec) / 1e6;
}

// Escape a UTF-8 string for JSON output.
static void json_escape(FILE *out, const char *s) {
  if (!s) return;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    switch (*p) {
      case '"': fputs("\\\"", out); break;
      case '\\': fputs("\\\\", out); break;
      case '\n': fputs("\\n", out); break;
      case '\r': fputs("\\r", out); break;
      case '\t': fputs("\\t", out); break;
      default:
        if (*p < 0x20) fprintf(out, "\\u%04x", *p);
        else fputc(*p, out);
    }
  }
}

// Minimal JSON field extractor for flat string fields: "key": "value"
static int json_get_string(const char *line, const char *key, char *dst, size_t cap) {
  char pat[64];
  snprintf(pat, sizeof(pat), "\"%s\"", key);
  const char *p = strstr(line, pat);
  if (!p) return 0;
  p += strlen(pat);
  while (*p == ' ' || *p == '\t' || *p == ':') p++;
  if (*p != '"') return 0;
  p++;
  size_t n = 0;
  while (*p && *p != '"' && n + 1 < cap) {
    if (*p == '\\' && p[1]) {
      p++;
      switch (*p) {
        case 'n': dst[n++] = '\n'; break;
        case 't': dst[n++] = '\t'; break;
        case 'r': dst[n++] = '\r'; break;
        case '"': dst[n++] = '"'; break;
        case '\\': dst[n++] = '\\'; break;
        case '/': dst[n++] = '/'; break;
        case 'u': {
          if (p[1] && p[2] && p[3] && p[4]) p += 4;
          dst[n++] = '?';
          break;
        }
        default: dst[n++] = *p; break;
      }
      p++;
    } else {
      dst[n++] = *p++;
    }
  }
  dst[n] = '\0';
  return 1;
}

static int contains_ascii_letter(const char *s) {
  if (!s) return 0;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) return 1;
  }
  return 0;
}

// Decode one UTF-8 codepoint; advances *ptr. Returns codepoint or 0xFFFFFFFF on invalid UTF-8.
static uint32_t next_utf8_cp(const unsigned char **ptr) {
  const unsigned char *p = *ptr;
  if (*p == 0) return 0;
  if (*p < 0x80) {
    *ptr = p + 1;
    return *p;
  }
  if ((*p & 0xE0) == 0xC0) {
    if ((p[1] & 0xC0) != 0x80) { *ptr = p + 1; return 0xFFFFFFFFu; }
    uint32_t cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
    if (cp < 0x80) { *ptr = p + 2; return 0xFFFFFFFFu; }
    *ptr = p + 2;
    return cp;
  }
  if ((*p & 0xF0) == 0xE0) {
    if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) { *ptr = p + 1; return 0xFFFFFFFFu; }
    uint32_t cp = ((uint32_t)(p[0] & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
    if (cp < 0x800) { *ptr = p + 3; return 0xFFFFFFFFu; }
    *ptr = p + 3;
    return cp;
  }
  if ((*p & 0xF8) == 0xF0) {
    if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) { *ptr = p + 1; return 0xFFFFFFFFu; }
    uint32_t cp = ((uint32_t)(p[0] & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
                  ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
    if (cp < 0x10000 || cp > 0x10FFFF) { *ptr = p + 4; return 0xFFFFFFFFu; }
    *ptr = p + 4;
    return cp;
  }
  *ptr = p + 1;
  return 0xFFFFFFFFu;
}

static size_t utf8_codepoint_len(const char *s) {
  if (!s) return 0;
  size_t n = 0;
  const unsigned char *p = (const unsigned char *)s;
  while (*p) {
    (void)next_utf8_cp(&p);
    n++;
  }
  return n;
}

// Check if the first `n_cp` UTF-8 codepoints of `a` and `b` are identical,
// and both `a` and `b` have at least `n_cp` codepoints.
static int utf8_prefix_equal(const char *a, const char *b, size_t n_cp) {
  const unsigned char *pa = (const unsigned char *)a;
  const unsigned char *pb = (const unsigned char *)b;
  for (size_t i = 0; i < n_cp; i++) {
    if (!*pa || !*pb) return 0;
    uint32_t ca = next_utf8_cp(&pa);
    uint32_t cb = next_utf8_cp(&pb);
    if (ca == 0xFFFFFFFFu || cb == 0xFFFFFFFFu || ca != cb) return 0;
  }
  return 1;
}

// Verify preedit contains only user-typed chars, separators (' ' / '\''),
// expanded pinyin letters (a-zA-Z), digits, or valid UTF-8 CJK composition.
static int check_preedit_fidelity(const char *preedit, const char *prefix, int comp_len) {
  if (!preedit || preedit[0] == '\0') {
    // If librime did not compose (e.g. raw ASCII passthrough), preedit may be empty.
    return comp_len == 0 ? 1 : 0;
  }
  const unsigned char *p = (const unsigned char *)preedit;
  while (*p) {
    uint32_t cp = next_utf8_cp(&p);
    if (cp == 0xFFFFFFFFu || cp == 0xFFFDu) return 0;
    if (cp < 0x20 || cp == 0x7F) return 0;
    if (cp < 0x80) {
      char ch = (char)cp;
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
          (ch >= '0' && ch <= '9') || ch == ' ' || ch == '\'') {
        continue;
      }
      // Allow any ASCII punctuation typed in prefix.
      if (prefix && strchr(prefix, ch) != NULL) continue;
      return 0;
    }
    // Valid CJK Unified Ideographs / Extensions / CJK punctuation from Rime composition
    if ((cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFF00 && cp <= 0xFFEF)) {
      continue;
    }
    return 0;
  }
  return 1;
}

static void print_usage(const char *prog) {
  fprintf(stderr,
          "usage: %s --dataset x.jsonl [--mode single|sequential|streaming|replay] "
          "[--schema id] [--shared dir] [--user dir] [--page-size n] [--max-pages n] "
          "[--top-k n] [--output f] [--summary-json f]\n",
          prog);
}

typedef enum { MODE_SINGLE = 0, MODE_SEQUENTIAL = 1, MODE_STREAMING = 2, MODE_REPLAY = 3 } EvalMode;

// Lowercase ASCII + strip ASCII/unicode spaces for conservative loose matching.
static void loose_normalize(const char *src, char *dst, size_t cap) {
  size_t n = 0;
  const unsigned char *p = (const unsigned char *)src;
  while (*p && n + 1 < cap) {
    if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
      p++;
      continue;
    }
    if (p[0] == 0xE3 && p[1] == 0x80 && p[2] == 0x80) {
      // UTF-8 full-width space U+3000
      p += 3;
      continue;
    }
    unsigned char ch = *p++;
    if (ch >= 'A' && ch <= 'Z') ch = (unsigned char)(ch - 'A' + 'a');
    dst[n++] = (char)ch;
  }
  dst[n] = '\0';
}

static int is_prefix_str(const char *full, const char *prefix) {
  size_t plen = strlen(prefix);
  return plen > 0 && strncmp(full, prefix, plen) == 0;
}

// Estimate remaining unconsumed raw_code length in librime replay.
// `rime->get_input(sid)` retains the full composition buffer until commit, so
// subtract the approximate raw keys consumed by `locked` (1 per non-space ASCII,
// 2 per CJK/non-ASCII codepoint in double pinyin). Returns 0 if input is empty.
static size_t estimate_remaining_code_len(const char *cur_input, const char *locked) {
  if (!cur_input || cur_input[0] == '\0') return 0;
  size_t input_len = strlen(cur_input);
  if (!locked || locked[0] == '\0') return input_len;
  size_t consumed = 0;
  const unsigned char *p = (const unsigned char *)locked;
  while (*p) {
    uint32_t cp = next_utf8_cp(&p);
    if (cp == 0xFFFFFFFFu) continue;
    if (cp < 0x80) {
      if (cp != ' ' && cp != '\t' && cp != '\n' && cp != '\r') consumed += 1;
    } else {
      consumed += 2;
    }
  }
  return (consumed < input_len) ? (input_len - consumed) : 1;
}

static void json_get_any_id(const char *line, char *dst, size_t cap) {
  if (!json_get_string(line, "id", dst, cap)) {
    json_get_string(line, "doc_id", dst, cap);
  }
}

#define MAX_REPLAY_CANDS 64
#define MAX_TEXT_BUF 2048

static int collect_rime_candidates(RimeApi *rime,
                                   RimeSessionId sid,
                                   char cands[][MAX_TEXT_BUF],
                                   int max_cands) {
  int n = 0;
  RimeCandidateListIterator iter = {0};
  if (!rime->candidate_list_begin(sid, &iter)) {
    return 0;
  }
  while (n < max_cands && rime->candidate_list_next(&iter)) {
    if (iter.candidate.text && iter.candidate.text[0] != '\0') {
      snprintf(cands[n], MAX_TEXT_BUF, "%s", iter.candidate.text);
      n++;
    } else {
      cands[n][0] = '\0';
      n++;
    }
  }
  rime->candidate_list_end(&iter);
  return n;
}

int main(int argc, char **argv) {
  const char *shared = "/tmp/rime-eval/shared";
  const char *user = "/tmp/rime-eval/user";
  const char *dataset = NULL;
  const char *schema = "double_pinyin_flypy";
  const char *out_path = NULL;
  const char *summary_path = NULL;
  const char *mode_str = "single";
  EvalMode mode = MODE_SINGLE;
  int page_size = 7;
  int max_pages = 3;
  int top_k_override = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      print_usage(argv[0]);
      return 0;
    } else if (!strcmp(argv[i], "--shared") && i + 1 < argc) {
      shared = argv[++i];
    } else if (!strcmp(argv[i], "--user") && i + 1 < argc) {
      user = argv[++i];
    } else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) {
      dataset = argv[++i];
    } else if (!strcmp(argv[i], "--schema") && i + 1 < argc) {
      schema = argv[++i];
    } else if (!strcmp(argv[i], "--output") && i + 1 < argc) {
      out_path = argv[++i];
    } else if (!strcmp(argv[i], "--summary-json") && i + 1 < argc) {
      summary_path = argv[++i];
    } else if (!strcmp(argv[i], "--page-size") && i + 1 < argc) {
      page_size = atoi(argv[++i]);
      if (page_size < 1) page_size = 1;
    } else if (!strcmp(argv[i], "--max-pages") && i + 1 < argc) {
      max_pages = atoi(argv[++i]);
      if (max_pages < 1) max_pages = 1;
    } else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) {
      top_k_override = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
      mode_str = argv[++i];
      if (!strcmp(mode_str, "single")) mode = MODE_SINGLE;
      else if (!strcmp(mode_str, "sequential")) mode = MODE_SEQUENTIAL;
      else if (!strcmp(mode_str, "streaming")) mode = MODE_STREAMING;
      else if (!strcmp(mode_str, "replay")) mode = MODE_REPLAY;
      else {
        fprintf(stderr, "unknown --mode: %s (expected single|sequential|streaming|replay)\n", mode_str);
        return 2;
      }
    }
  }
  int replay_top_k = top_k_override > 0 ? top_k_override : page_size * max_pages;
  if (replay_top_k < page_size * max_pages) replay_top_k = page_size * max_pages;
  if (replay_top_k > MAX_REPLAY_CANDS) replay_top_k = MAX_REPLAY_CANDS;
  if (!dataset) {
    print_usage(argv[0]);
    return 2;
  }

  RimeApi *rime = rime_get_api();
  RimeTraits traits;
  memset(&traits, 0, sizeof(traits));
  traits.data_size = sizeof(traits);
  traits.shared_data_dir = shared;
  traits.user_data_dir = user;
  traits.distribution_name = "RimeEval";
  traits.distribution_code_name = "rime-eval";
  traits.distribution_version = "1.0";
  traits.app_name = "rime.eval";
  const char *modules[] = {"default", "plugins", "lua", "octagram", "predict", NULL};
  traits.modules = modules;

  rime->setup(&traits);
  rime->initialize(&traits);
  RIME_STRUCT(RimeStatus, status);
  if (rime->get_status(0, &status)) {
    fprintf(stderr, "schema active: %s\n", status.schema_id ? status.schema_id : "(none)");
    rime->free_status(&status);
  }
  rime->start_maintenance(True);
  rime->join_maintenance_thread();

  RimeSessionId sid = rime->create_session();
  if (!sid) {
    fprintf(stderr, "failed to create session\n");
    return 1;
  }
  if (!rime->select_schema(sid, schema)) {
    fprintf(stderr, "failed to select schema: %s\n", schema);
    return 1;
  }
  char schema_buf[256] = "";
  rime->get_current_schema(sid, schema_buf, sizeof(schema_buf));
  fprintf(stderr, "session schema: %s\n", schema_buf);

  FILE *in = fopen(dataset, "r");
  if (!in) { perror("dataset"); return 1; }
  FILE *out = out_path ? fopen(out_path, "w") : stdout;
  if (!out) { perror("output"); fclose(in); return 1; }

  char line[MAXLINE];
  LatVec lat;
  latvec_init(&lat, 4096);
  LatVec case_lat;
  latvec_init(&case_lat, 512);

  int total = 0, exact_hits = 0, top5_hits = 0;
  int cn_target_total = 0, cn_hijack_fp = 0;

  // Streaming aggregates
  size_t total_keystrokes = 0;
  size_t preedit_ok_steps = 0;
  size_t preedit_ok_cases = 0;
  size_t total_stability_checks = 0;
  size_t total_flickers = 0;
  size_t total_even_to_odd_checks = 0;
  size_t total_even_to_odd_stable = 0;

  // Replay (conservative-user) aggregates
  size_t total_target_chars = 0;
  long long total_extra_actions = 0;
  int replay_one_shot_top1 = 0;
  int replay_one_shot_first_page = 0;
  int replay_prefix_steps = 0;
  int replay_paged = 0;
  int replay_unreachable = 0;
  int replay_norm_fixes = 0;

  while (fgets(line, sizeof(line), in)) {
    char id[256] = "", raw[1024] = "", expected[2048] = "";
    json_get_any_id(line, id, sizeof(id));
    if (!id[0]) continue;
    if (!json_get_string(line, "raw_code", raw, sizeof(raw))) continue;
    json_get_string(line, "expected", expected, sizeof(expected));

    int is_pure_cn = !contains_ascii_letter(expected);
    if (is_pure_cn) cn_target_total++;

    if (mode == MODE_REPLAY) {
      size_t code_len = strlen(raw);
      size_t target_chars = utf8_codepoint_len(expected);
      char exp_loose[MAX_TEXT_BUF];
      loose_normalize(expected, exp_loose, sizeof(exp_loose));

      rime->clear_composition(sid);
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      rime->set_input(sid, raw);

      long long actions = (long long)code_len;
      long long ideal = (long long)code_len + 1;
      int steps = 0;
      int max_page_used = 0;
      int norm_fixes = 0;
      int committed = 0;
      int first_rank = -1;
      int initial_top1_exact = 0;
      char initial_top1[MAX_TEXT_BUF] = "";
      char locked[MAX_TEXT_BUF] = "";
      int max_steps = (int)code_len + 2;

      char cands[MAX_REPLAY_CANDS][MAX_TEXT_BUF];

      while (steps < max_steps) {
        const char *cur_input = rime->get_input(sid);
        size_t prev_input_len = cur_input ? strlen(cur_input) : 0;
        if (prev_input_len == 0) {
          committed = (steps > 0);
          break;
        }
        size_t rem_len = estimate_remaining_code_len(cur_input, locked);
        RIME_STRUCT(RimeContext, before_ctx);
        char prev_preedit[MAX_TEXT_BUF] = "";
        int prev_sel_start = 0;
        if (rime->get_context(sid, &before_ctx)) {
          if (before_ctx.composition.preedit) {
            snprintf(prev_preedit, sizeof(prev_preedit), "%s", before_ctx.composition.preedit);
          }
          prev_sel_start = before_ctx.composition.sel_start;
          rime->free_context(&before_ctx);
        }

        int ncands = collect_rime_candidates(rime, sid, cands, replay_top_k);
        if (steps == 0) {
          if (ncands > 0 && cands[0][0]) {
            snprintf(initial_top1, sizeof(initial_top1), "%s", cands[0]);
          } else {
            snprintf(initial_top1, sizeof(initial_top1), "%s", raw);
          }
          initial_top1_exact = !strcmp(initial_top1, expected);
        }

        int chosen_idx = -1;
        int chosen_page = 0;
        int chosen_loose = 0;
        int chosen_whole = 0;
        char chosen_text[MAX_TEXT_BUF] = "";

        for (int p = 0; p < max_pages; p++) {
          int start = p * page_size;
          if (start >= ncands) break;
          int end = start + page_size;
          if (end > ncands) end = ncands;

          int loose_whole_idx = -1;
          char loose_whole_txt[MAX_TEXT_BUF] = "";
          int best_part_idx = -1;
          size_t best_part_len = 0;
          int best_part_loose = 0;
          char best_part_txt[MAX_TEXT_BUF] = "";

          for (int i = start; i < end; i++) {
            if (!cands[i][0]) continue;
            char trial[MAX_TEXT_BUF];
            snprintf(trial, sizeof(trial), "%s%s", locked, cands[i]);
            if (!strcmp(trial, expected)) {
              chosen_idx = i;
              chosen_page = p;
              chosen_loose = 0;
              chosen_whole = 1;
              snprintf(chosen_text, sizeof(chosen_text), "%s", trial);
              break;
            }
            char trial_loose[MAX_TEXT_BUF];
            loose_normalize(trial, trial_loose, sizeof(trial_loose));
            if (exp_loose[0] && !strcmp(trial_loose, exp_loose)) {
              if (loose_whole_idx < 0) {
                loose_whole_idx = i;
                snprintf(loose_whole_txt, sizeof(loose_whole_txt), "%s", trial);
              }
              continue;
            }
            if (is_prefix_str(expected, trial)) {
              size_t tlen = strlen(trial);
              if (best_part_idx < 0 || best_part_loose || tlen > best_part_len) {
                best_part_idx = i;
                best_part_len = tlen;
                best_part_loose = 0;
                snprintf(best_part_txt, sizeof(best_part_txt), "%s", trial);
              }
            } else if (exp_loose[0] && is_prefix_str(exp_loose, trial_loose)) {
              size_t tlen = strlen(trial_loose);
              if (best_part_idx < 0 || (best_part_loose && tlen > best_part_len)) {
                best_part_idx = i;
                best_part_len = tlen;
                best_part_loose = 1;
                snprintf(best_part_txt, sizeof(best_part_txt), "%s", trial);
              }
            }
          }

          if (chosen_idx >= 0) break;
          if (loose_whole_idx >= 0) {
            chosen_idx = loose_whole_idx;
            chosen_page = p;
            chosen_loose = 1;
            chosen_whole = 1;
            snprintf(chosen_text, sizeof(chosen_text), "%s", loose_whole_txt);
            break;
          }
          if (best_part_idx >= 0) {
            chosen_idx = best_part_idx;
            chosen_page = p;
            chosen_loose = best_part_loose;
            chosen_whole = 0;
            snprintf(chosen_text, sizeof(chosen_text), "%s", best_part_txt);
            break;
          }
        }

        if (chosen_idx < 0) {
          actions += 2LL * (long long)rem_len + 1;
          break;
        }

        int idx_in_page = chosen_idx - chosen_page * page_size;
        actions += chosen_page + ((chosen_page == 0 && idx_in_page == 0) ? 1 : 2);
        if (chosen_loose) {
          norm_fixes++;
          actions += 1;
        }
        if (steps == 0) first_rank = chosen_idx;
        if (chosen_page > max_page_used) max_page_used = chosen_page;
        steps++;

        if (!rime->select_candidate(sid, (size_t)chosen_idx)) {
          actions += 2LL * (long long)rem_len + 1;
          break;
        }

        RIME_STRUCT(RimeCommit, commit);
        if (rime->get_commit(sid, &commit)) {
          committed = 1;
          if (commit.text) snprintf(locked, sizeof(locked), "%s", commit.text);
          rime->free_commit(&commit);
          break;
        }

        // Guard against stuck sessions that neither commit nor advance composition.
        const char *next_input = rime->get_input(sid);
        size_t next_len = next_input ? strlen(next_input) : 0;
        RIME_STRUCT(RimeContext, after_ctx);
        char next_preedit[MAX_TEXT_BUF] = "";
        int next_sel_start = 0;
        if (rime->get_context(sid, &after_ctx)) {
          if (after_ctx.composition.preedit) {
            snprintf(next_preedit, sizeof(next_preedit), "%s", after_ctx.composition.preedit);
          }
          next_sel_start = after_ctx.composition.sel_start;
          rime->free_context(&after_ctx);
        }
        snprintf(locked, sizeof(locked), "%s", chosen_text);
        if (chosen_whole && next_len == 0) {
          committed = 1;
          break;
        }
        int progressed = (next_len < prev_input_len) ||
                         (next_sel_start > prev_sel_start) ||
                         (strcmp(next_preedit, prev_preedit) != 0);
        if (!progressed && !chosen_whole) {
          actions += 2LL * (long long)rem_len + 1;
          break;
        }
      }

      if (!committed && steps >= max_steps) {
        const char *cur_input = rime->get_input(sid);
        size_t rem_est = estimate_remaining_code_len(cur_input, locked);
        long long rem = rem_est > 0 ? (long long)rem_est : 1;
        actions += 2LL * rem + 1;
      }

      clock_gettime(CLOCK_MONOTONIC, &t1);
      double elapsed = elapsed_ms(t0, t1);
      rime->clear_composition(sid);

      const char *outcome = "unreachable";
      if (!committed) {
        replay_unreachable++;
        outcome = "unreachable";
      } else if (max_page_used > 0) {
        replay_paged++;
        outcome = "paged";
      } else if (steps == 1) {
        if (first_rank == 0) {
          replay_one_shot_top1++;
          outcome = "one_shot_top1";
        } else {
          replay_one_shot_first_page++;
          outcome = "one_shot_first_page";
        }
      } else {
        replay_prefix_steps++;
        outcome = "prefix_steps";
      }

      long long extra = actions - ideal;
      total++;
      total_target_chars += target_chars;
      total_extra_actions += extra;
      replay_norm_fixes += norm_fixes;
      if (initial_top1_exact) exact_hits++;
      if (committed && (max_page_used == 0 && steps == 1)) top5_hits++;
      if (is_pure_cn && contains_ascii_letter(initial_top1)) cn_hijack_fp++;

      latvec_push(&lat, elapsed);
      latvec_push(&case_lat, elapsed);

      fprintf(out, "{\"id\":\"");
      json_escape(out, id);
      fprintf(out,
              "\",\"code_length\":%zu,\"target_chars\":%zu,\"actions\":%lld,"
              "\"ideal_actions\":%lld,\"extra_actions\":%lld,\"outcome\":\"%s\","
              "\"steps\":%d,\"max_page\":%d,\"normalization_fixes\":%d,"
              "\"initial_top1_exact\":%s,\"cn_target\":%s,\"cn_hijack_fp\":%s,"
              "\"latency_ms\":%.3f}\n",
              code_len, target_chars, actions, ideal, extra, outcome,
              steps, max_page_used, norm_fixes,
              initial_top1_exact ? "true" : "false",
              is_pure_cn ? "true" : "false",
              (is_pure_cn && contains_ascii_letter(initial_top1)) ? "true" : "false",
              elapsed);
      continue;
    }

    if (mode == MODE_SEQUENTIAL) {
      rime->clear_composition(sid);
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);

      char buf[1024];
      snprintf(buf, sizeof(buf), "%s", raw);
      char top0[2048] = "";
      char *save = NULL;
      for (char *piece = strtok_r(buf, "'", &save); piece; piece = strtok_r(NULL, "'", &save)) {
        rime->clear_composition(sid);
        rime->set_input(sid, piece);
        RIME_STRUCT(RimeContext, sc);
        rime->get_context(sid, &sc);
        const char *t = (sc.composition.length > 0 && sc.menu.num_candidates > 0 && sc.menu.candidates[0].text)
                            ? sc.menu.candidates[0].text
                            : piece;
        if (top0[0]) strncat(top0, " ", sizeof(top0) - strlen(top0) - 1);
        strncat(top0, t, sizeof(top0) - strlen(top0) - 1);
        rime->free_context(&sc);
      }
      clock_gettime(CLOCK_MONOTONIC, &t1);
      double elapsed = elapsed_ms(t0, t1);
      rime->clear_composition(sid);

      latvec_push(&lat, elapsed);
      latvec_push(&case_lat, elapsed);
      total++;
      int is_exact = !strcmp(top0, expected);
      if (is_exact) {
        exact_hits++;
        top5_hits++;
      }
      if (is_pure_cn && contains_ascii_letter(top0)) cn_hijack_fp++;

      fprintf(out, "{\"id\":\"");
      json_escape(out, id);
      fprintf(out, "\",\"predicted\":\"");
      json_escape(out, top0);
      fprintf(out, "\",\"top_candidates\":[\"");
      json_escape(out, top0);
      fprintf(out, "\"],\"exact\":%s,\"latency_ms\":%.3f}\n",
              is_exact ? "true" : "false", elapsed);
      continue;
    }

    if (mode == MODE_STREAMING) {
      size_t raw_len = strlen(raw);
      char prefix[1024];
      char prev_top1[2048] = "";
      char final_top[TOPN][2048];
      int final_ntop = 0;
      char final_preedit[2048] = "";

      size_t case_preedit_ok = 0;
      size_t case_stab_checks = 0;
      size_t case_flickers = 0;
      size_t case_e2o_checks = 0;
      size_t case_e2o_stable = 0;
      double case_total_ms = 0.0;

      LatVec ks_case;
      latvec_init(&ks_case, raw_len ? raw_len : 16);

      for (size_t k = 1; k <= raw_len && k < sizeof(prefix); k++) {
        memcpy(prefix, raw, k);
        prefix[k] = '\0';

        rime->clear_composition(sid);
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        rime->set_input(sid, prefix);
        RIME_STRUCT(RimeContext, ctx);
        rime->get_context(sid, &ctx);
        clock_gettime(CLOCK_MONOTONIC, &t1);

        double ks_ms = elapsed_ms(t0, t1);
        case_total_ms += ks_ms;
        total_keystrokes++;
        latvec_push(&lat, ks_ms);
        latvec_push(&ks_case, ks_ms);

        int comp_len = ctx.composition.length;
        const char *pe = ctx.composition.preedit;
        int pe_ok = check_preedit_fidelity(pe, prefix, comp_len);
        if (pe_ok) {
          case_preedit_ok++;
          preedit_ok_steps++;
        }

        char curr_top1[2048];
        if (comp_len > 0 && ctx.menu.num_candidates > 0 && ctx.menu.candidates[0].text) {
          snprintf(curr_top1, sizeof(curr_top1), "%s", ctx.menu.candidates[0].text);
        } else {
          snprintf(curr_top1, sizeof(curr_top1), "%s", prefix);
        }

        if (k >= 3) {
          size_t target_cp = (k - 1) / 2;
          if (target_cp < 1) target_cp = 1;
          size_t prev_cp = utf8_codepoint_len(prev_top1);
          size_t cmp_cp = prev_cp < target_cp ? prev_cp : target_cp;
          int stable = (cmp_cp == 0) ? 1 : utf8_prefix_equal(prev_top1, curr_top1, cmp_cp);

          case_stab_checks++;
          total_stability_checks++;
          if (!stable) {
            case_flickers++;
            total_flickers++;
          }
          if (k % 2 == 1) {
            case_e2o_checks++;
            total_even_to_odd_checks++;
            if (stable) {
              case_e2o_stable++;
              total_even_to_odd_stable++;
            }
          }
        }

        if (k == raw_len) {
          final_ntop = 0;
          if (comp_len > 0) {
            for (int c = 0; c < ctx.menu.num_candidates && final_ntop < TOPN; c++) {
              snprintf(final_top[final_ntop], sizeof(final_top[final_ntop]), "%s",
                       ctx.menu.candidates[c].text ? ctx.menu.candidates[c].text : "");
              final_ntop++;
            }
          }
          if (final_ntop == 0) {
            snprintf(final_top[final_ntop++], sizeof(final_top[0]), "%s", prefix);
          }
          if (pe) snprintf(final_preedit, sizeof(final_preedit), "%s", pe);
        }

        snprintf(prev_top1, sizeof(prev_top1), "%s", curr_top1);
        rime->free_context(&ctx);
      }
      rime->clear_composition(sid);

      if (raw_len == 0) {
        snprintf(final_top[0], sizeof(final_top[0]), "%s", raw);
        final_ntop = 1;
      }

      latvec_push(&case_lat, case_total_ms);
      total++;
      int is_exact = !strcmp(final_top[0], expected);
      int in_top5 = 0;
      for (int c = 0; c < final_ntop; c++) {
        if (!strcmp(final_top[c], expected)) {
          in_top5 = 1;
          break;
        }
      }
      if (is_exact) exact_hits++;
      if (in_top5) top5_hits++;
      if (is_pure_cn && contains_ascii_letter(final_top[0])) cn_hijack_fp++;
      if (raw_len > 0 && case_preedit_ok == raw_len) preedit_ok_cases++;

      double case_pe_fid = raw_len ? (double)case_preedit_ok / (double)raw_len : 1.0;
      double case_stab = case_stab_checks
                             ? 1.0 - ((double)case_flickers / (double)case_stab_checks)
                             : 1.0;
      double case_e2o = case_e2o_checks
                            ? (double)case_e2o_stable / (double)case_e2o_checks
                            : 1.0;
      double case_ks_p50 = latvec_percentile(&ks_case, 0.50, 0);
      double case_ks_p95 = latvec_percentile(&ks_case, 0.95, 1);
      latvec_free(&ks_case);

      fprintf(out, "{\"id\":\"");
      json_escape(out, id);
      fprintf(out, "\"");
      if (final_preedit[0]) {
        fprintf(out, ",\"preedit\":\"");
        json_escape(out, final_preedit);
        fprintf(out, "\"");
      }
      fprintf(out, ",\"predicted\":\"");
      json_escape(out, final_top[0]);
      fprintf(out, "\",\"top_candidates\":[");
      for (int c = 0; c < final_ntop; c++) {
        if (c) fputc(',', out);
        fputc('"', out);
        json_escape(out, final_top[c]);
        fputc('"', out);
      }
      fprintf(out,
              "],\"exact\":%s,\"length\":%zu,\"preedit_ok\":%s,"
              "\"preedit_fidelity\":%.4f,\"stability_checks\":%zu,"
              "\"stability_flickers\":%zu,\"prefix_stability\":%.4f,"
              "\"even_to_odd_checks\":%zu,\"even_to_odd_stable\":%zu,"
              "\"even_to_odd_stability\":%.4f,\"case_keystroke_p50_ms\":%.3f,"
              "\"case_keystroke_p95_ms\":%.3f,\"latency_ms\":%.3f}\n",
              is_exact ? "true" : "false", raw_len,
              (raw_len > 0 && case_preedit_ok == raw_len) ? "true" : "false",
              case_pe_fid, case_stab_checks, case_flickers, case_stab,
              case_e2o_checks, case_e2o_stable, case_e2o,
              case_ks_p50, case_ks_p95, case_total_ms);
      continue;
    }

    // MODE_SINGLE: Reset any leftover composition, then set the full code at once.
    rime->clear_composition(sid);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rime->set_input(sid, raw);
    RIME_STRUCT(RimeContext, ctx);
    rime->get_context(sid, &ctx);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = elapsed_ms(t0, t1);

    char top[TOPN][2048];
    int ntop = 0;
    if (ctx.composition.length > 0) {
      for (int i = 0; i < ctx.menu.num_candidates && ntop < TOPN; i++) {
        snprintf(top[ntop], sizeof(top[ntop]), "%s",
                 ctx.menu.candidates[i].text ? ctx.menu.candidates[i].text : "");
        ntop++;
      }
    }
    if (ntop == 0) snprintf(top[ntop++], sizeof(top[0]), "%s", raw);

    latvec_push(&lat, elapsed);
    latvec_push(&case_lat, elapsed);
    total++;
    int is_exact = !strcmp(top[0], expected);
    int in_top5 = 0;
    for (int i = 0; i < ntop; i++) {
      if (!strcmp(top[i], expected)) {
        in_top5 = 1;
        break;
      }
    }
    if (is_exact) exact_hits++;
    if (in_top5) top5_hits++;
    if (is_pure_cn && contains_ascii_letter(top[0])) cn_hijack_fp++;

    fprintf(out, "{\"id\":\"");
    json_escape(out, id);
    fprintf(out, "\"");
    if (ctx.composition.preedit) {
      fprintf(out, ",\"preedit\":\"");
      json_escape(out, ctx.composition.preedit);
      fprintf(out, "\"");
    }
    fprintf(out, ",\"predicted\":\"");
    json_escape(out, top[0]);
    fprintf(out, "\",\"top_candidates\":[");
    for (int i = 0; i < ntop; i++) {
      if (i) fputc(',', out);
      fputc('"', out);
      json_escape(out, top[i]);
      fputc('"', out);
    }
    fprintf(out, "],\"exact\":%s,\"latency_ms\":%.3f}\n",
            is_exact ? "true" : "false", elapsed);
    rime->free_context(&ctx);
    rime->clear_composition(sid);
  }

  fclose(in);
  if (out != stdout) fclose(out);

  double p50 = latvec_percentile(&lat, 0.50, 0);
  double p95 = latvec_percentile(&lat, 0.95, 1);
  double p99 = latvec_percentile(&lat, 0.99, 1);
  double case_p50 = latvec_percentile(&case_lat, 0.50, 0);
  double case_p95 = latvec_percentile(&case_lat, 0.95, 1);

  double top1_acc = total ? (double)exact_hits / (double)total : 0.0;
  double top5_acc = total ? (double)top5_hits / (double)total : 0.0;
  double cn_fpr = cn_target_total ? (double)cn_hijack_fp / (double)cn_target_total : 0.0;

  double pe_fid = total_keystrokes ? (double)preedit_ok_steps / (double)total_keystrokes : 1.0;
  double flicker_rate = total_stability_checks
                            ? (double)total_flickers / (double)total_stability_checks
                            : 0.0;
  double prefix_stab = 1.0 - flicker_rate;
  double e2o_stab = total_even_to_odd_checks
                        ? (double)total_even_to_odd_stable / (double)total_even_to_odd_checks
                        : 1.0;

  double ea_per_100c = total_target_chars ? (100.0 * (double)total_extra_actions / (double)total_target_chars) : 0.0;
  double first_page_rate = total ? (double)(replay_one_shot_top1 + replay_one_shot_first_page) / (double)total : 0.0;
  double unreachable_rate = total ? (double)replay_unreachable / (double)total : 0.0;

  if (mode == MODE_REPLAY) {
    fprintf(stderr,
            "[rime_eval] mode=replay Cases: %d | EA/100c: %.3f | OneShotTop1: %d (%.1f%%) | "
            "FirstPage: %d (%.1f%%) | Unreachable: %d (%.1f%%) | CN-FPR: %d/%d (%.1f%%) | "
            "P50: %.3f ms | P95: %.3f ms\n",
            total, ea_per_100c,
            replay_one_shot_top1, total ? 100.0 * (double)replay_one_shot_top1 / (double)total : 0.0,
            replay_one_shot_top1 + replay_one_shot_first_page, 100.0 * first_page_rate,
            replay_unreachable, 100.0 * unreachable_rate,
            cn_hijack_fp, cn_target_total, 100.0 * cn_fpr,
            p50, p95);
  } else if (mode == MODE_STREAMING) {
    fprintf(stderr,
            "[rime_eval] mode=streaming Cases: %d | Keystrokes: %zu | Exact: %d/%d (%.1f%%) | "
            "PreeditFidelity: %.2f%% (%zu/%zu) | PrefixStability: %.2f%% (flicker %.2f%%, %zu/%zu) | "
            "Even2OddStability: %.2f%% (%zu/%zu) | KS P50: %.3f ms | P95: %.3f ms | P99: %.3f ms\n",
            total, total_keystrokes, exact_hits, total, 100.0 * top1_acc,
            100.0 * pe_fid, preedit_ok_steps, total_keystrokes,
            100.0 * prefix_stab, 100.0 * flicker_rate, total_flickers, total_stability_checks,
            100.0 * e2o_stab, total_even_to_odd_stable, total_even_to_odd_checks,
            p50, p95, p99);
  } else {
    fprintf(stderr,
            "[rime_eval] mode=%s Exact: %d/%d (%.1f%%) | Top5: %d/%d (%.1f%%) | "
            "CN-FPR: %d/%d (%.1f%%) | P50: %.3f ms | P95: %.3f ms | P99: %.3f ms\n",
            mode_str, exact_hits, total, 100.0 * top1_acc,
            top5_hits, total, 100.0 * top5_acc,
            cn_hijack_fp, cn_target_total, 100.0 * cn_fpr,
            p50, p95, p99);
  }

  if (summary_path) {
    FILE *sf = fopen(summary_path, "w");
    if (!sf) {
      perror("summary-json");
      latvec_free(&lat);
      latvec_free(&case_lat);
      rime->destroy_session(sid);
      rime->finalize();
      return 1;
    }
    fprintf(sf, "{\n");
    fprintf(sf, "  \"mode\": \""); json_escape(sf, mode_str); fprintf(sf, "\",\n");
    fprintf(sf, "  \"schema\": \""); json_escape(sf, schema_buf[0] ? schema_buf : schema); fprintf(sf, "\",\n");
    fprintf(sf, "  \"dataset\": \""); json_escape(sf, dataset); fprintf(sf, "\",\n");
    fprintf(sf, "  \"total_cases\": %d,\n", total);
    fprintf(sf, "  \"exact_hits\": %d,\n", exact_hits);
    fprintf(sf, "  \"top1_accuracy\": %.6f,\n", top1_acc);
    fprintf(sf, "  \"top5_hits\": %d,\n", top5_hits);
    fprintf(sf, "  \"top5_accuracy\": %.6f,\n", top5_acc);
    fprintf(sf, "  \"cn_target_cases\": %d,\n", cn_target_total);
    fprintf(sf, "  \"cn_hijack_fp\": %d,\n", cn_hijack_fp);
    fprintf(sf, "  \"cn_hijack_fpr\": %.6f,\n", cn_fpr);
    if (mode == MODE_REPLAY) {
      double os_top1_rate = total ? (double)replay_one_shot_top1 / (double)total : 0.0;
      fprintf(sf, "  \"target_chars\": %zu,\n", total_target_chars);
      fprintf(sf, "  \"extra_actions\": %lld,\n", total_extra_actions);
      fprintf(sf, "  \"ea_per_100c\": %.6f,\n", ea_per_100c);
      fprintf(sf, "  \"one_shot_top1_rate\": %.6f,\n", os_top1_rate);
      fprintf(sf, "  \"first_page_rate\": %.6f,\n", first_page_rate);
      fprintf(sf, "  \"unreachable_count\": %d,\n", replay_unreachable);
      fprintf(sf, "  \"unreachable_rate\": %.6f,\n", unreachable_rate);
      fprintf(sf, "  \"normalization_fixes\": %d,\n", replay_norm_fixes);
      fprintf(sf, "  \"policy_page_size\": %d,\n", page_size);
      fprintf(sf, "  \"policy_max_pages\": %d,\n", max_pages);
      fprintf(sf, "  \"outcome_counts\": {\"one_shot_top1\": %d, \"one_shot_first_page\": %d, \"prefix_steps\": %d, \"paged\": %d, \"unreachable\": %d},\n",
              replay_one_shot_top1, replay_one_shot_first_page, replay_prefix_steps, replay_paged, replay_unreachable);
    } else if (mode == MODE_STREAMING) {
      fprintf(sf, "  \"total_keystrokes\": %zu,\n", total_keystrokes);
      fprintf(sf, "  \"preedit_fidelity\": %.6f,\n", pe_fid);
      fprintf(sf, "  \"preedit_ok_steps\": %zu,\n", preedit_ok_steps);
      fprintf(sf, "  \"preedit_ok_cases\": %zu,\n", preedit_ok_cases);
      fprintf(sf, "  \"prefix_stability\": %.6f,\n", prefix_stab);
      fprintf(sf, "  \"flicker_rate\": %.6f,\n", flicker_rate);
      fprintf(sf, "  \"stability_checks\": %zu,\n", total_stability_checks);
      fprintf(sf, "  \"stability_flickers\": %zu,\n", total_flickers);
      fprintf(sf, "  \"even_to_odd_stability\": %.6f,\n", e2o_stab);
      fprintf(sf, "  \"even_to_odd_checks\": %zu,\n", total_even_to_odd_checks);
      fprintf(sf, "  \"even_to_odd_stable\": %zu,\n", total_even_to_odd_stable);
      fprintf(sf, "  \"keystroke_p50_ms\": %.4f,\n", p50);
      fprintf(sf, "  \"keystroke_p95_ms\": %.4f,\n", p95);
      fprintf(sf, "  \"keystroke_p99_ms\": %.4f,\n", p99);
      fprintf(sf, "  \"case_p50_ms\": %.4f,\n", case_p50);
      fprintf(sf, "  \"case_p95_ms\": %.4f,\n", case_p95);
    }
    fprintf(sf, "  \"p50_ms\": %.4f,\n", p50);
    fprintf(sf, "  \"p95_ms\": %.4f,\n", p95);
    fprintf(sf, "  \"p99_ms\": %.4f\n", p99);
    fprintf(sf, "}\n");
    fclose(sf);
  }

  latvec_free(&lat);
  latvec_free(&case_lat);
  rime->destroy_session(sid);
  rime->finalize();
  return 0;
}
