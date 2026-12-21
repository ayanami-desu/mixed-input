// Headless librime driver: replay benchmark raw_code through a Rime schema
// in single-shot, sequential (oracle apostrophe-segmented), or streaming
// (prefix keystroke-by-keystroke) mode, emitting JSONL + optional summary JSON.
//
// Build:
//   clang -O2 -Wall -Wextra -o ml/build/rime_eval ml/tools/rime_eval.c \
//     -I/opt/homebrew/opt/librime/include -L/opt/homebrew/opt/librime/lib \
//     -lrime -Wl,-rpath,/opt/homebrew/opt/librime/lib
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <dirent.h>
#include <errno.h>
#include <limits.h>
#include <rime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAXLINE 65536
#define TOPN 5
#define MAX_REPLAY_CANDS 64
#define MAX_TEXT_BUF 2048
#define MAX_ACCEPT 16
#define MAX_TARGETS (1 + MAX_ACCEPT)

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

typedef struct {
  char id[256];
  char doc_id[256];
  char raw_code[1024];
  char expected[MAX_TEXT_BUF];
  char preceding_context[MAX_TEXT_BUF];
  char accept[MAX_ACCEPT][MAX_TEXT_BUF];
  int accept_count;
  int has_raw_code;
  int has_new_doc;
  int new_doc;
} JsonRow;

static int hex_val(char ch) {
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
  if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
  return -1;
}

static int parse_hex4(const char *p, uint32_t *out) {
  uint32_t v = 0;
  for (int i = 0; i < 4; i++) {
    int d = hex_val(p[i]);
    if (d < 0) return 0;
    v = (v << 4) | (uint32_t)d;
  }
  *out = v;
  return 1;
}

static void utf8_append_cp(uint32_t cp, char *dst, size_t cap, size_t *pos) {
  if (!dst || cap == 0 || *pos + 1 >= cap) return;
  if (cp == 0) return;
  if (cp <= 0x7F) {
    dst[(*pos)++] = (char)cp;
  } else if (cp <= 0x7FF) {
    if (*pos + 2 >= cap) return;
    dst[(*pos)++] = (char)(0xC0 | (cp >> 6));
    dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
  } else if (cp <= 0xFFFF) {
    if (*pos + 3 >= cap) return;
    dst[(*pos)++] = (char)(0xE0 | (cp >> 12));
    dst[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
  } else if (cp <= 0x10FFFF) {
    if (*pos + 4 >= cap) return;
    dst[(*pos)++] = (char)(0xF0 | (cp >> 18));
    dst[(*pos)++] = (char)(0x80 | ((cp >> 12) & 0x3F));
    dst[(*pos)++] = (char)(0x80 | ((cp >> 6) & 0x3F));
    dst[(*pos)++] = (char)(0x80 | (cp & 0x3F));
  }
}

static void json_skip_ws(const char **pp) {
  const char *p = *pp;
  while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
  *pp = p;
}

// Parse a JSON string token into `dst` (or skip it if `dst == NULL`).
// Properly decodes all escapes including \uXXXX and UTF-16 surrogate pairs.
static int json_parse_string(const char **pp, char *dst, size_t cap) {
  const char *p = *pp;
  if (*p != '"') return 0;
  p++;
  size_t n = 0;
  while (*p && *p != '"') {
    if (*p == '\\') {
      p++;
      if (!*p) return 0;
      switch (*p) {
        case '"':
          if (dst && n + 1 < cap) dst[n++] = '"';
          p++;
          break;
        case '\\':
          if (dst && n + 1 < cap) dst[n++] = '\\';
          p++;
          break;
        case '/':
          if (dst && n + 1 < cap) dst[n++] = '/';
          p++;
          break;
        case 'b':
          if (dst && n + 1 < cap) dst[n++] = '\b';
          p++;
          break;
        case 'f':
          if (dst && n + 1 < cap) dst[n++] = '\f';
          p++;
          break;
        case 'n':
          if (dst && n + 1 < cap) dst[n++] = '\n';
          p++;
          break;
        case 'r':
          if (dst && n + 1 < cap) dst[n++] = '\r';
          p++;
          break;
        case 't':
          if (dst && n + 1 < cap) dst[n++] = '\t';
          p++;
          break;
        case 'u': {
          p++;
          uint32_t hi = 0;
          if (!parse_hex4(p, &hi)) {
            if (dst) utf8_append_cp(0xFFFDu, dst, cap, &n);
            break;
          }
          p += 4;
          uint32_t cp = hi;
          if (hi >= 0xD800u && hi <= 0xDBFFu) {
            uint32_t lo = 0;
            if (p[0] == '\\' && p[1] == 'u' && parse_hex4(p + 2, &lo) &&
                lo >= 0xDC00u && lo <= 0xDFFFu) {
              cp = 0x10000u + (((hi - 0xD800u) << 10) | (lo - 0xDC00u));
              p += 6;
            } else {
              cp = 0xFFFDu;
            }
          } else if (hi >= 0xDC00u && hi <= 0xDFFFu) {
            cp = 0xFFFDu;
          }
          if (dst) utf8_append_cp(cp, dst, cap, &n);
          break;
        }
        default:
          if (dst && n + 1 < cap) dst[n++] = *p;
          p++;
          break;
      }
    } else {
      if (dst && n + 1 < cap) dst[n++] = *p;
      p++;
    }
  }
  if (*p != '"') return 0;
  p++;
  if (dst && cap > 0) dst[n] = '\0';
  *pp = p;
  return 1;
}

static int json_skip_value(const char **pp, int depth) {
  if (depth > 64) return 0;
  json_skip_ws(pp);
  const char *p = *pp;
  if (!*p) return 0;
  if (*p == '"') {
    return json_parse_string(pp, NULL, 0);
  }
  if (*p == '{') {
    p++;
    *pp = p;
    json_skip_ws(pp);
    if (**pp == '}') {
      (*pp)++;
      return 1;
    }
    while (**pp) {
      json_skip_ws(pp);
      if (!json_parse_string(pp, NULL, 0)) return 0;
      json_skip_ws(pp);
      if (**pp != ':') return 0;
      (*pp)++;
      if (!json_skip_value(pp, depth + 1)) return 0;
      json_skip_ws(pp);
      if (**pp == ',') {
        (*pp)++;
        continue;
      }
      if (**pp == '}') {
        (*pp)++;
        return 1;
      }
      return 0;
    }
    return 0;
  }
  if (*p == '[') {
    p++;
    *pp = p;
    json_skip_ws(pp);
    if (**pp == ']') {
      (*pp)++;
      return 1;
    }
    while (**pp) {
      if (!json_skip_value(pp, depth + 1)) return 0;
      json_skip_ws(pp);
      if (**pp == ',') {
        (*pp)++;
        continue;
      }
      if (**pp == ']') {
        (*pp)++;
        return 1;
      }
      return 0;
    }
    return 0;
  }
  if (!strncmp(p, "true", 4)) {
    *pp = p + 4;
    return 1;
  }
  if (!strncmp(p, "false", 5)) {
    *pp = p + 5;
    return 1;
  }
  if (!strncmp(p, "null", 4)) {
    *pp = p + 4;
    return 1;
  }
  // Number
  if (*p == '-' || (*p >= '0' && *p <= '9')) {
    if (*p == '-') p++;
    while (*p >= '0' && *p <= '9') p++;
    if (*p == '.') {
      p++;
      while (*p >= '0' && *p <= '9') p++;
    }
    if (*p == 'e' || *p == 'E') {
      p++;
      if (*p == '+' || *p == '-') p++;
      while (*p >= '0' && *p <= '9') p++;
    }
    *pp = p;
    return 1;
  }
  return 0;
}

static int json_parse_string_array(const char **pp,
                                   char items[][MAX_TEXT_BUF],
                                   int max_items,
                                   int *out_count) {
  *out_count = 0;
  json_skip_ws(pp);
  if (**pp != '[') return 0;
  (*pp)++;
  json_skip_ws(pp);
  if (**pp == ']') {
    (*pp)++;
    return 1;
  }
  while (**pp) {
    json_skip_ws(pp);
    if (**pp == '"') {
      char buf[MAX_TEXT_BUF];
      if (!json_parse_string(pp, buf, sizeof(buf))) return 0;
      if (buf[0] != '\0' && *out_count < max_items) {
        snprintf(items[*out_count], MAX_TEXT_BUF, "%s", buf);
        (*out_count)++;
      }
    } else {
      if (!json_skip_value(pp, 1)) return 0;
    }
    json_skip_ws(pp);
    if (**pp == ',') {
      (*pp)++;
      continue;
    }
    if (**pp == ']') {
      (*pp)++;
      return 1;
    }
    return 0;
  }
  return 0;
}

// Parse a single top-level JSONL object line without matching keys inside nested objects or strings.
static int parse_jsonl_row(const char *line, JsonRow *row) {
  memset(row, 0, sizeof(*row));
  const char *p = line;
  json_skip_ws(&p);
  if (*p != '{') return 0;
  p++;
  json_skip_ws(&p);
  if (*p == '}') return 1;
  while (*p) {
    char key[128];
    json_skip_ws(&p);
    if (!json_parse_string(&p, key, sizeof(key))) return 0;
    json_skip_ws(&p);
    if (*p != ':') return 0;
    p++;
    json_skip_ws(&p);

    if (!strcmp(key, "id") && *p == '"') {
      if (!json_parse_string(&p, row->id, sizeof(row->id))) return 0;
    } else if (!strcmp(key, "doc_id") && *p == '"') {
      if (!json_parse_string(&p, row->doc_id, sizeof(row->doc_id))) return 0;
    } else if (!strcmp(key, "raw_code") && *p == '"') {
      if (!json_parse_string(&p, row->raw_code, sizeof(row->raw_code))) return 0;
      row->has_raw_code = 1;
    } else if (!strcmp(key, "expected") && *p == '"') {
      if (!json_parse_string(&p, row->expected, sizeof(row->expected))) return 0;
    } else if (!strcmp(key, "preceding_context") && *p == '"') {
      if (!json_parse_string(&p, row->preceding_context, sizeof(row->preceding_context))) return 0;
    } else if (!strcmp(key, "new_doc") && (!strncmp(p, "true", 4) || !strncmp(p, "false", 5))) {
      row->has_new_doc = 1;
      if (!strncmp(p, "true", 4)) {
        row->new_doc = 1;
        p += 4;
      } else {
        row->new_doc = 0;
        p += 5;
      }
    } else if (!strcmp(key, "accept") && *p == '[') {
      if (!json_parse_string_array(&p, row->accept, MAX_ACCEPT, &row->accept_count)) return 0;
    } else {
      if (!json_skip_value(&p, 0)) return 0;
    }

    json_skip_ws(&p);
    if (*p == ',') {
      p++;
      continue;
    }
    if (*p == '}') {
      p++;
      break;
    }
    return 0;
  }
  if (!row->id[0] && row->doc_id[0]) {
    snprintf(row->id, sizeof(row->id), "%s", row->doc_id);
  }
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

static int is_cjk_cp(uint32_t cp) {
  return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
         (cp >= 0x3400u && cp <= 0x4DBFu) ||
         (cp >= 0xF900u && cp <= 0xFAFFu);
}

static int is_ascii_alnum_cp(uint32_t cp) {
  return (cp >= '0' && cp <= '9') ||
         (cp >= 'A' && cp <= 'Z') ||
         (cp >= 'a' && cp <= 'z');
}

static int is_ascii_upper_cp(uint32_t cp) {
  return cp >= 'A' && cp <= 'Z';
}

static int is_single_letter_left_connector(uint32_t cp) {
  return cp == '-' || cp == '/' || cp == '_' || cp == '.' || cp == '+' || cp == '&';
}

static int is_single_letter_right_punct_exempt(uint32_t cp) {
  return cp == 0x3002u || cp == 0xFF0Cu || cp == 0xFF01u || cp == 0xFF1Fu ||
         cp == 0x3001u || cp == 0xFF1Bu || cp == 0xFF1Au || cp == 0xFF09u ||
         cp == 0x3011u || cp == 0x300Bu || cp == 0x201Du || cp == 0x2019u;
}

static int needs_pangu_space(uint32_t prev2, uint32_t left, uint32_t right, uint32_t next2) {
  int is_cjk_to_ascii = is_cjk_cp(left) && is_ascii_alnum_cp(right);
  int is_ascii_to_cjk = is_ascii_alnum_cp(left) && is_cjk_cp(right);
  if (!is_cjk_to_ascii && !is_ascii_to_cjk) return 0;

  if (is_ascii_to_cjk && is_ascii_upper_cp(left)) {
    int preceded = (prev2 != 0) &&
                   (is_ascii_alnum_cp(prev2) || is_single_letter_left_connector(prev2));
    if (!preceded) return 0;
  }

  if (is_cjk_to_ascii && is_ascii_upper_cp(right)) {
    int standalone_right = (next2 == 0) ||
                           is_cjk_cp(next2) ||
                           is_single_letter_right_punct_exempt(next2);
    if (standalone_right) return 0;
  }

  return 1;
}

// Mirror `MixedTextFormatter.applyPanguSpacing` from Swift.
static void apply_pangu_spacing(const char *src, char *dst, size_t cap) {
  if (!dst || cap == 0) return;
  if (!src || !src[0]) {
    dst[0] = '\0';
    return;
  }
  int has_ascii = 0, has_non_ascii = 0;
  for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
    if (*p < 0x80) has_ascii = 1;
    else has_non_ascii = 1;
    if (has_ascii && has_non_ascii) break;
  }
  if (!has_ascii || !has_non_ascii) {
    snprintf(dst, cap, "%s", src);
    return;
  }

  uint32_t cps[MAX_TEXT_BUF];
  size_t n_cp = 0;
  const unsigned char *p = (const unsigned char *)src;
  while (*p && n_cp < MAX_TEXT_BUF) {
    uint32_t cp = next_utf8_cp(&p);
    if (cp == 0xFFFFFFFFu) cp = 0xFFFDu;
    cps[n_cp++] = cp;
  }

  size_t out_pos = 0;
  for (size_t idx = 0; idx < n_cp; idx++) {
    uint32_t ch = cps[idx];
    if (idx > 0) {
      uint32_t prev = cps[idx - 1];
      uint32_t prev2 = (idx >= 2) ? cps[idx - 2] : 0;
      uint32_t next2 = (idx + 1 < n_cp) ? cps[idx + 1] : 0;
      int is_leading_list_marker = 0;
      if (is_cjk_cp(ch)) {
        if (idx == 1 && prev == '-') {
          is_leading_list_marker = 1;
        } else if (idx >= 2 && prev == '.') {
          int all_digits = 1;
          for (size_t k = 0; k < idx - 1; k++) {
            if (cps[k] < '0' || cps[k] > '9') {
              all_digits = 0;
              break;
            }
          }
          is_leading_list_marker = all_digits;
        }
      }
      if (is_leading_list_marker || needs_pangu_space(prev2, prev, ch, next2)) {
        utf8_append_cp(' ', dst, cap, &out_pos);
      }
    }
    utf8_append_cp(ch, dst, cap, &out_pos);
  }
  dst[out_pos] = '\0';
}

// Mirror `CompositionSession.joinTexts` + `MixedTextFormatter.applyPanguSpacing`.
static void join_with_pangu(const char *locked, const char *piece, char *dst, size_t cap) {
  if (!locked || !locked[0]) {
    apply_pangu_spacing(piece ? piece : "", dst, cap);
    return;
  }
  if (!piece || !piece[0]) {
    apply_pangu_spacing(locked, dst, cap);
    return;
  }
  uint32_t last_cp = 0;
  const unsigned char *pl = (const unsigned char *)locked;
  while (*pl) {
    uint32_t cp = next_utf8_cp(&pl);
    if (cp != 0xFFFFFFFFu) last_cp = cp;
  }
  const unsigned char *pp = (const unsigned char *)piece;
  uint32_t first_cp = next_utf8_cp(&pp);

  char joined[MAX_TEXT_BUF];
  size_t l_len = strlen(locked);
  size_t p_len = strlen(piece);
  int need_sp = is_ascii_alnum_cp(last_cp) && is_ascii_alnum_cp(first_cp);
  size_t pos = 0;
  if (l_len >= sizeof(joined)) l_len = sizeof(joined) - 1;
  memcpy(joined + pos, locked, l_len);
  pos += l_len;
  if (need_sp && pos + 1 < sizeof(joined)) {
    joined[pos++] = ' ';
  }
  if (pos + 1 < sizeof(joined)) {
    size_t avail = sizeof(joined) - 1 - pos;
    if (p_len > avail) p_len = avail;
    memcpy(joined + pos, piece, p_len);
    pos += p_len;
  }
  joined[pos] = '\0';
  apply_pangu_spacing(joined, dst, cap);
}

// Estimate double-pinyin keystrokes consumed by the first `nbytes` of `s`:
// 1 per non-space ASCII char, 2 per non-ASCII (non-U+3000) codepoint.
static size_t estimate_consumed_code_len_n(const char *s, size_t nbytes) {
  if (!s || nbytes == 0) return 0;
  size_t consumed = 0;
  const unsigned char *start = (const unsigned char *)s;
  const unsigned char *end = start + nbytes;
  const unsigned char *p = start;
  while (p < end && *p) {
    uint32_t cp = next_utf8_cp(&p);
    if (cp == 0xFFFFFFFFu) continue;
    if (cp < 0x80u) {
      if (cp != ' ' && cp != '\t' && cp != '\n' && cp != '\r') consumed += 1;
    } else if (cp != 0x3000u) {
      consumed += 2;
    }
  }
  return consumed;
}

static size_t estimate_consumed_code_len(const char *s) {
  return s ? estimate_consumed_code_len_n(s, strlen(s)) : 0;
}

// Fallback estimator when RimeContext.composition is unavailable.
static size_t estimate_remaining_code_len(const char *cur_input, const char *locked) {
  if (!cur_input || cur_input[0] == '\0') return 0;
  size_t input_len = strlen(cur_input);
  if (!locked || locked[0] == '\0') return input_len;
  size_t consumed = estimate_consumed_code_len(locked);
  return (consumed < input_len) ? (input_len - consumed) : 1;
}

// Prefer real unconsumed code length from RimeContext.composition (cur_input + sel_start/preedit),
// falling back to ASCII/non-ASCII estimation only when composition offsets are unavailable.
static size_t compute_remaining_code_len(const char *cur_input,
                                         const RimeComposition *comp,
                                         int has_comp,
                                         const char *locked) {
  if (!cur_input || cur_input[0] == '\0') return 0;
  size_t input_len = strlen(cur_input);
  if (has_comp && comp != NULL) {
    if (comp->sel_start <= 0) {
      return input_len;
    }
    size_t sel = (size_t)comp->sel_start;
    if (comp->preedit != NULL) {
      size_t pe_len = strlen(comp->preedit);
      if (sel <= pe_len) {
        const char *tail = comp->preedit + sel;
        size_t tail_len = pe_len - sel;
        if (tail_len > 0 && tail_len <= input_len &&
            strcmp(cur_input + (input_len - tail_len), tail) == 0) {
          return tail_len;
        }
        size_t consumed = estimate_consumed_code_len_n(comp->preedit, sel);
        return (consumed < input_len) ? (input_len - consumed) : 1;
      }
    }
    if (sel < input_len) {
      return input_len - sel;
    }
  }
  return estimate_remaining_code_len(cur_input, locked);
}

static int targets_match_exact(const char targets[][MAX_TEXT_BUF], int n_targets, const char *s) {
  for (int i = 0; i < n_targets; i++) {
    if (!strcmp(targets[i], s)) return 1;
  }
  return 0;
}

static int targets_match_prefix(const char targets[][MAX_TEXT_BUF], int n_targets, const char *prefix) {
  for (int i = 0; i < n_targets; i++) {
    if (is_prefix_str(targets[i], prefix)) return 1;
  }
  return 0;
}

// Helpers for per-document user_data_dir isolation in MODE_REPLAY.
typedef struct {
  int active;
  char root_dir[256];
  char config_dir[PATH_MAX];
  char build_dir[PATH_MAX];
  char cur_doc_dir[PATH_MAX];
  int doc_seq;
} ReplayIsoEnv;

static void copy_file_simple(const char *src, const char *dst) {
  FILE *in = fopen(src, "rb");
  if (!in) return;
  FILE *out = fopen(dst, "wb");
  if (!out) {
    fclose(in);
    return;
  }
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), in)) > 0) {
    (void)fwrite(buf, 1, n, out);
  }
  fclose(out);
  fclose(in);
}

static void copy_yaml_files(const char *src_dir, const char *dst_dir) {
  if (!src_dir || !dst_dir) return;
  DIR *d = opendir(src_dir);
  if (!d) return;
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    const char *name = ent->d_name;
    size_t len = strlen(name);
    if (len > 5 && !strcmp(name + len - 5, ".yaml")) {
      char sp[PATH_MAX], dp[PATH_MAX];
      int sn = snprintf(sp, sizeof(sp), "%s/%s", src_dir, name);
      int dn = snprintf(dp, sizeof(dp), "%s/%s", dst_dir, name);
      if (sn > 0 && (size_t)sn < sizeof(sp) && dn > 0 && (size_t)dn < sizeof(dp)) {
        copy_file_simple(sp, dp);
      }
    }
  }
  closedir(d);
}

static void remove_dir_recursive(const char *path) {
  if (!path || !path[0]) return;
  DIR *d = opendir(path);
  if (!d) {
    unlink(path);
    return;
  }
  struct dirent *ent;
  while ((ent = readdir(d)) != NULL) {
    if (!strcmp(ent->d_name, ".") || !strcmp(ent->d_name, "..")) continue;
    char child[PATH_MAX];
    int cn = snprintf(child, sizeof(child), "%s/%s", path, ent->d_name);
    if (cn <= 0 || (size_t)cn >= sizeof(child)) continue;
    struct stat st;
    if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
      remove_dir_recursive(child);
    } else {
      unlink(child);
    }
  }
  closedir(d);
  rmdir(path);
}

static void init_rime_traits(RimeTraits *traits,
                             const char *shared,
                             const char *user,
                             const char *prebuilt,
                             const char *staging,
                             const char **modules) {
  memset(traits, 0, sizeof(*traits));
  RIME_STRUCT_INIT(RimeTraits, *traits);
  traits->shared_data_dir = shared;
  traits->user_data_dir = user;
  traits->distribution_name = "RimeEval";
  traits->distribution_code_name = "rime-eval";
  traits->distribution_version = "1.0";
  traits->app_name = "rime.eval";
  traits->modules = modules;
  traits->min_log_level = 2;
  traits->log_dir = "";
  if (prebuilt && prebuilt[0]) {
    traits->prebuilt_data_dir = prebuilt;
    traits->staging_dir = (staging && staging[0]) ? staging : prebuilt;
  }
}

static int replay_open_doc_session(RimeApi *rime,
                                   ReplayIsoEnv *iso,
                                   const char *shared,
                                   const char *schema,
                                   const char **modules,
                                   RimeSessionId *out_sid) {
  if (iso->cur_doc_dir[0]) {
    remove_dir_recursive(iso->cur_doc_dir);
    iso->cur_doc_dir[0] = '\0';
  }
  int dn = snprintf(iso->cur_doc_dir, sizeof(iso->cur_doc_dir), "%s/doc_%d", iso->root_dir, iso->doc_seq++);
  if (dn <= 0 || (size_t)dn >= sizeof(iso->cur_doc_dir)) return 0;
  if (mkdir(iso->cur_doc_dir, 0700) != 0 && errno != EEXIST) return 0;
  copy_yaml_files(iso->config_dir, iso->cur_doc_dir);

  RimeTraits doc_traits;
  init_rime_traits(&doc_traits, shared, iso->cur_doc_dir, iso->build_dir, iso->build_dir, modules);
  rime->initialize(&doc_traits);
  RimeSessionId sid = rime->create_session();
  if (!sid) return 0;
  if (!rime->select_schema(sid, schema)) {
    rime->destroy_session(sid);
    return 0;
  }
  *out_sid = sid;
  return 1;
}

static void derive_doc_key(const JsonRow *row, char *dst, size_t cap) {
  if (row->doc_id[0]) {
    snprintf(dst, cap, "%s", row->doc_id);
    return;
  }
  const char *hash = strrchr(row->id, '#');
  if (hash && hash > row->id) {
    size_t n = (size_t)(hash - row->id);
    if (n >= cap) n = cap - 1;
    memcpy(dst, row->id, n);
    dst[n] = '\0';
    return;
  }
  snprintf(dst, cap, "%s", row->id);
}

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
  const char *modules[] = {"default", "plugins", "lua", "octagram", "predict", NULL};
  ReplayIsoEnv iso;
  memset(&iso, 0, sizeof(iso));
  RimeSessionId sid = 0;
  char schema_buf[256] = "";

  if (mode == MODE_REPLAY) {
    char tmpl[] = "/tmp/rime_eval_iso_XXXXXX";
    char *created = mkdtemp(tmpl);
    if (!created) {
      perror("mkdtemp");
      return 1;
    }
    snprintf(iso.root_dir, sizeof(iso.root_dir), "%s", created);
    snprintf(iso.config_dir, sizeof(iso.config_dir), "%s/config", iso.root_dir);
    snprintf(iso.build_dir, sizeof(iso.build_dir), "%s/build", iso.root_dir);
    char init_user[PATH_MAX];
    snprintf(init_user, sizeof(init_user), "%s/init_user", iso.root_dir);
    mkdir(iso.config_dir, 0700);
    mkdir(iso.build_dir, 0700);
    mkdir(init_user, 0700);
    copy_yaml_files(user, iso.config_dir);
    copy_yaml_files(iso.config_dir, init_user);
    iso.active = 1;

    RimeTraits init_traits;
    init_rime_traits(&init_traits, shared, init_user, iso.build_dir, iso.build_dir, modules);
    rime->setup(&init_traits);
    rime->initialize(&init_traits);
    rime->start_maintenance(True);
    rime->join_maintenance_thread();
    rime->finalize();
    remove_dir_recursive(init_user);

    if (!replay_open_doc_session(rime, &iso, shared, schema, modules, &sid)) {
      fprintf(stderr, "failed to initialize isolated replay session for schema: %s\n", schema);
      rime->finalize();
      remove_dir_recursive(iso.root_dir);
      return 1;
    }
    rime->get_current_schema(sid, schema_buf, sizeof(schema_buf));
    fprintf(stderr, "session schema: %s (per-doc isolated)\n", schema_buf);
  } else {
    RimeTraits traits;
    init_rime_traits(&traits, shared, user, NULL, NULL, modules);
    rime->setup(&traits);
    rime->initialize(&traits);
    RIME_STRUCT(RimeStatus, status);
    if (rime->get_status(0, &status)) {
      fprintf(stderr, "schema active: %s\n", status.schema_id ? status.schema_id : "(none)");
      rime->free_status(&status);
    }
    rime->start_maintenance(True);
    rime->join_maintenance_thread();

    sid = rime->create_session();
    if (!sid) {
      fprintf(stderr, "failed to create session\n");
      return 1;
    }
    if (!rime->select_schema(sid, schema)) {
      fprintf(stderr, "failed to select schema: %s\n", schema);
      return 1;
    }
    rime->get_current_schema(sid, schema_buf, sizeof(schema_buf));
    fprintf(stderr, "session schema: %s\n", schema_buf);
  }

  FILE *in = fopen(dataset, "r");
  if (!in) {
    perror("dataset");
    rime->destroy_session(sid);
    rime->finalize();
    if (iso.active) remove_dir_recursive(iso.root_dir);
    return 1;
  }
  FILE *out = out_path ? fopen(out_path, "w") : stdout;
  if (!out) {
    perror("output");
    fclose(in);
    rime->destroy_session(sid);
    rime->finalize();
    if (iso.active) remove_dir_recursive(iso.root_dir);
    return 1;
  }

  static char line[MAXLINE];
  static JsonRow row;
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
  int replay_documents = 0;
  int replay_clauses_with_preceding_context = 0;
  int has_seen_doc = 0;
  char current_doc_id[256] = "";

  while (fgets(line, sizeof(line), in)) {
    if (!parse_jsonl_row(line, &row)) continue;
    if (!row.id[0] || !row.has_raw_code) continue;
    const char *id = row.id;
    const char *raw = row.raw_code;
    const char *expected = row.expected;

    int is_pure_cn = !contains_ascii_letter(expected);
    if (is_pure_cn) cn_target_total++;

    if (mode == MODE_REPLAY) {
      char row_doc_key[256];
      derive_doc_key(&row, row_doc_key, sizeof(row_doc_key));
      if (!has_seen_doc) {
        has_seen_doc = 1;
        replay_documents = 1;
        snprintf(current_doc_id, sizeof(current_doc_id), "%s", row_doc_key);
      } else {
        int is_new_doc = (row.has_new_doc && row.new_doc) ||
                         (row_doc_key[0] != '\0' && strcmp(row_doc_key, current_doc_id) != 0);
        if (is_new_doc) {
          rime->destroy_session(sid);
          rime->finalize();
          sid = 0;
          if (!replay_open_doc_session(rime, &iso, shared, schema, modules, &sid)) {
            fprintf(stderr, "failed to reset replay session for doc: %s\n", row_doc_key);
            break;
          }
          replay_documents++;
          snprintf(current_doc_id, sizeof(current_doc_id), "%s", row_doc_key);
        }
      }
      if (row.preceding_context[0] != '\0') {
        replay_clauses_with_preceding_context++;
      }

      // Build target list: expected + deduplicated non-empty accept alternatives.
      static char targets[MAX_TARGETS][MAX_TEXT_BUF];
      static char targets_loose[MAX_TARGETS][MAX_TEXT_BUF];
      int n_targets = 0;
      snprintf(targets[n_targets], MAX_TEXT_BUF, "%s", expected);
      loose_normalize(targets[n_targets], targets_loose[n_targets], MAX_TEXT_BUF);
      n_targets++;
      for (int a = 0; a < row.accept_count && n_targets < MAX_TARGETS; a++) {
        if (!row.accept[a][0]) continue;
        if (targets_match_exact(targets, n_targets, row.accept[a])) continue;
        snprintf(targets[n_targets], MAX_TEXT_BUF, "%s", row.accept[a]);
        loose_normalize(targets[n_targets], targets_loose[n_targets], MAX_TEXT_BUF);
        n_targets++;
      }

      size_t code_len = strlen(raw);
      size_t target_chars = utf8_codepoint_len(expected);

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

      static char cands[MAX_REPLAY_CANDS][MAX_TEXT_BUF];

      while (steps < max_steps) {
        const char *cur_input = rime->get_input(sid);
        size_t prev_input_len = cur_input ? strlen(cur_input) : 0;
        if (prev_input_len == 0) {
          committed = (steps > 0);
          break;
        }
        RIME_STRUCT(RimeContext, before_ctx);
        char prev_preedit[MAX_TEXT_BUF] = "";
        int prev_sel_start = 0;
        int has_before_ctx = 0;
        size_t rem_len = 0;
        if (rime->get_context(sid, &before_ctx)) {
          has_before_ctx = 1;
          if (before_ctx.composition.preedit) {
            snprintf(prev_preedit, sizeof(prev_preedit), "%s", before_ctx.composition.preedit);
          }
          prev_sel_start = before_ctx.composition.sel_start;
          rem_len = compute_remaining_code_len(cur_input, &before_ctx.composition, 1, locked);
          rime->free_context(&before_ctx);
        } else {
          rem_len = compute_remaining_code_len(cur_input, NULL, 0, locked);
        }
        (void)has_before_ctx;

        int ncands = collect_rime_candidates(rime, sid, cands, replay_top_k);
        if (steps == 0) {
          if (ncands > 0 && cands[0][0]) {
            snprintf(initial_top1, sizeof(initial_top1), "%s", cands[0]);
          } else {
            snprintf(initial_top1, sizeof(initial_top1), "%s", raw);
          }
          initial_top1_exact = targets_match_exact(targets, n_targets, initial_top1);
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
          size_t best_part_consumed = 0;
          int best_part_loose = 0;
          char best_part_txt[MAX_TEXT_BUF] = "";

          for (int i = start; i < end; i++) {
            if (!cands[i][0]) continue;
            char trial[MAX_TEXT_BUF];
            join_with_pangu(locked, cands[i], trial, sizeof(trial));
            if (targets_match_exact(targets, n_targets, trial)) {
              chosen_idx = i;
              chosen_page = p;
              chosen_loose = 0;
              chosen_whole = 1;
              snprintf(chosen_text, sizeof(chosen_text), "%s", trial);
              break;
            }
            char trial_loose[MAX_TEXT_BUF];
            loose_normalize(trial, trial_loose, sizeof(trial_loose));
            if (trial_loose[0] && targets_match_exact(targets_loose, n_targets, trial_loose)) {
              if (loose_whole_idx < 0) {
                loose_whole_idx = i;
                snprintf(loose_whole_txt, sizeof(loose_whole_txt), "%s", trial);
              }
              continue;
            }
            int is_exact_prefix = targets_match_prefix(targets, n_targets, trial);
            int is_loose_prefix = !is_exact_prefix && trial_loose[0] &&
                                  targets_match_prefix(targets_loose, n_targets, trial_loose);
            if (is_exact_prefix || is_loose_prefix) {
              int is_loose = !is_exact_prefix;
              size_t consumed = estimate_consumed_code_len(cands[i]);
              int better = (best_part_idx < 0) ||
                           (consumed > best_part_consumed) ||
                           (consumed == best_part_consumed && best_part_loose && !is_loose);
              if (better) {
                best_part_idx = i;
                best_part_consumed = consumed;
                best_part_loose = is_loose;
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

        // Apply candidate selection BEFORE charging step actions so selection failure
        // or non-progress is never double-charged on top of the unreachable penalty.
        if (!rime->select_candidate(sid, (size_t)chosen_idx)) {
          actions += 2LL * (long long)rem_len + 1;
          break;
        }

        int idx_in_page = chosen_idx - chosen_page * page_size;
        long long step_actions = (long long)chosen_page +
                                 ((chosen_page == 0 && idx_in_page == 0) ? 1LL : 2LL) +
                                 (chosen_loose ? 1LL : 0LL);

        RIME_STRUCT(RimeCommit, commit);
        if (rime->get_commit(sid, &commit)) {
          actions += step_actions;
          if (chosen_loose) norm_fixes++;
          if (steps == 0) first_rank = chosen_idx;
          if (chosen_page > max_page_used) max_page_used = chosen_page;
          steps++;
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
        if (chosen_whole && next_len == 0) {
          actions += step_actions;
          if (chosen_loose) norm_fixes++;
          if (steps == 0) first_rank = chosen_idx;
          if (chosen_page > max_page_used) max_page_used = chosen_page;
          steps++;
          snprintf(locked, sizeof(locked), "%s", chosen_text);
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
        actions += step_actions;
        if (chosen_loose) norm_fixes++;
        if (steps == 0) first_rank = chosen_idx;
        if (chosen_page > max_page_used) max_page_used = chosen_page;
        steps++;
        snprintf(locked, sizeof(locked), "%s", chosen_text);
      }

      if (!committed && steps >= max_steps) {
        const char *cur_input = rime->get_input(sid);
        RIME_STRUCT(RimeContext, end_ctx);
        size_t rem_est = 0;
        if (rime->get_context(sid, &end_ctx)) {
          rem_est = compute_remaining_code_len(cur_input, &end_ctx.composition, 1, locked);
          rime->free_context(&end_ctx);
        } else {
          rem_est = compute_remaining_code_len(cur_input, NULL, 0, locked);
        }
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
      fprintf(sf, "  \"documents\": %d,\n", replay_documents);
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
      fprintf(sf, "  \"user_dict_isolated_per_doc\": true,\n");
      fprintf(sf, "  \"clauses_with_preceding_context\": %d,\n", replay_clauses_with_preceding_context);
      fprintf(sf, "  \"preceding_context_supported\": false,\n");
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
  if (sid) rime->destroy_session(sid);
  rime->finalize();
  if (iso.active) remove_dir_recursive(iso.root_dir);
  return 0;
}
