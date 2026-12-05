// Headless librime driver: replay benchmark raw_code through a Rime schema
// and emit top-N candidates per case as JSONL.
// Build: clang -O2 -o /tmp/rime_eval /tmp/rime_eval.c \
//   -I/opt/homebrew/opt/librime/include -L/opt/homebrew/opt/librime/lib \
//   -lrime -Wl,-rpath,/opt/homebrew/opt/librime/lib
#include <rime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXLINE 4096
#define TOPN 5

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
  while (*p == ' ' || *p == ':') p++;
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
          // Non-BMP/escaped input is not expected in raw_code; emit '?'.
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

static int compare_latency(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

int main(int argc, char **argv) {
  const char *shared = "/tmp/rime-eval/shared";
  const char *user = "/tmp/rime-eval/user";
  const char *dataset = NULL, *schema = "double_pinyin_flypy", *out_path = NULL;
  int sequential = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--shared") && i + 1 < argc) shared = argv[++i];
    else if (!strcmp(argv[i], "--user") && i + 1 < argc) user = argv[++i];
    else if (!strcmp(argv[i], "--dataset") && i + 1 < argc) dataset = argv[++i];
    else if (!strcmp(argv[i], "--schema") && i + 1 < argc) schema = argv[++i];
    else if (!strcmp(argv[i], "--output") && i + 1 < argc) out_path = argv[++i];
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) { sequential = !strcmp(argv[++i], "sequential"); }
  }
  if (!dataset) {
    fprintf(stderr, "usage: %s --dataset x.jsonl [--schema id] [--shared dir] [--user dir] [--output f]\n", argv[0]);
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
    printf("schema active: %s\n", status.schema_id ? status.schema_id : "(none)");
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
  printf("session schema: %s\n", schema_buf);

  FILE *in = fopen(dataset, "r");
  if (!in) { perror("dataset"); return 1; }
  FILE *out = out_path ? fopen(out_path, "w") : stdout;
  if (!out) { perror("output"); return 1; }

  char line[MAXLINE];
  double lat[4096];
  int nlat = 0, total = 0, exact_hits = 0;

  while (fgets(line, sizeof(line), in)) {
    char id[256] = "", raw[512] = "", expected[1024] = "";
    if (!json_get_string(line, "id", id, sizeof(id))) continue;
    if (!json_get_string(line, "raw_code", raw, sizeof(raw))) continue;
    json_get_string(line, "expected", expected, sizeof(expected));

    // Reset any leftover composition, then set the full code at once.
    rime->clear_composition(sid);
    double t0 = (double)clock() / CLOCKS_PER_SEC;
    char top[TOPN][1024];
    int ntop = 0;
    if (sequential) {
      // Split on apostrophe and commit each segment's top-1, as a Rime user does.
      char buf[1024];
      snprintf(buf, sizeof(buf), "%s", raw);
      top[0][0] = '\0';
      char *save = NULL;
      for (char *piece = strtok_r(buf, "'", &save); piece; piece = strtok_r(NULL, "'", &save)) {
        rime->clear_composition(sid);
        rime->set_input(sid, piece);
        RIME_STRUCT(RimeContext, sc);
        rime->get_context(sid, &sc);
        const char *t = (sc.menu.num_candidates > 0 && sc.menu.candidates[0].text) ? sc.menu.candidates[0].text : piece;
        if (top[0][0]) strncat(top[0], " ", sizeof(top[0]) - strlen(top[0]) - 1);
        strncat(top[0], t, sizeof(top[0]) - strlen(top[0]) - 1);
        rime->free_context(&sc);
      }
      ntop = 1;
      RIME_STRUCT(RimeContext, dummy);
      memset(&dummy, 0, sizeof(dummy));
      double elapsed0 = ((double)clock() / CLOCKS_PER_SEC - t0) * 1000.0;
      if (nlat < 4096) lat[nlat++] = elapsed0;
      total++;
      if (!strcmp(top[0], expected)) exact_hits++;
      fprintf(out, "{\"id\":\"");
      json_escape(out, id);
      fprintf(out, "\",\"predicted\":\"");
      json_escape(out, top[0]);
      fprintf(out, "\",\"top_candidates\":[\"");
      json_escape(out, top[0]);
      fprintf(out, "\"],\"latency_ms\":%.3f}\n", elapsed0);
      rime->clear_composition(sid);
      continue;
    }
    rime->set_input(sid, raw);
    RIME_STRUCT(RimeContext, ctx);
    rime->get_context(sid, &ctx);
    double elapsed = ((double)clock() / CLOCKS_PER_SEC - t0) * 1000.0;

    if (ctx.composition.length > 0) {
      for (int i = 0; i < ctx.menu.num_candidates && ntop < TOPN; i++) {
        snprintf(top[ntop], sizeof(top[ntop]), "%s", ctx.menu.candidates[i].text ? ctx.menu.candidates[i].text : "");
        ntop++;
      }
    }
    // If nothing composed, the code passed through as raw ASCII.
    if (ntop == 0) snprintf(top[ntop++], sizeof(top[0]), "%s", raw);

    if (nlat < 4096) lat[nlat++] = elapsed;
    total++;
    if (!strcmp(top[0], expected)) exact_hits++;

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
    fprintf(out, "],\"latency_ms\":%.3f}\n", elapsed);
    rime->free_context(&ctx);
    rime->clear_composition(sid);
  }

  fclose(in);
  if (out != stdout) fclose(out);

  qsort(lat, nlat, sizeof(double), compare_latency);
  double p50 = nlat ? lat[nlat / 2] : 0.0;
  double p95 = nlat ? lat[(int)(nlat * 0.95) < nlat ? (int)(nlat * 0.95) : nlat - 1] : 0.0;
  fprintf(stderr, "[rime_eval] Exact: %d/%d (%.1f%%) | P50: %.2f ms | P95: %.2f ms\n",
          exact_hits, total, total ? 100.0 * exact_hits / total : 0.0, p50, p95);

  rime->destroy_session(sid);
  rime->finalize();
  return 0;
}
