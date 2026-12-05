"""Derive 'ideal' delimited Xiaohe Shuangpin codes from benchmark expected text.

Reconstructs the code a perfect typist would produce, splitting Chinese runs by
pinyin syllable and English tokens verbatim, joined with apostrophes, to feed
the Rime baseline (`ml/tools/rime_eval.c`).

Usage: python ml/tools/make_oracle.py [input.jsonl] [output.jsonl]
Requires pypinyin.
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from mixed_ml.shuangpin import load_xiaohe
from pypinyin import lazy_pinyin, Style

scheme = load_xiaohe()
EN = re.compile(r'[A-Za-z][A-Za-z0-9._-]*')

def encode_seg(text):
    """Return flypy code for a segment of Chinese text, or None."""
    codes = []
    for ch in text:
        if not '\u4e00' <= ch <= '\u9fff':
            return None
        syl = lazy_pinyin(ch, style=Style.NORMAL, strict=False)[0]
        c = scheme.encode_syllable(syl)
        if c is None:
            return None
        codes.append(c)
    return ''.join(codes)

def oracle_code(expected):
    """Segment expected text into Chinese runs and English tokens, encode each."""
    parts = []
    pos = 0
    tokens = []
    for m in EN.finditer(expected):
        if m.start() > pos:
            tokens.append(('cn', expected[pos:m.start()]))
        tokens.append(('en', m.group()))
        pos = m.end()
    if pos < len(expected):
        tokens.append(('cn', expected[pos:]))
    ok = True
    for kind, txt in tokens:
        if kind == 'en':
            parts.append(txt.lower())
        else:
            # skip punctuation-only runs, encode Chinese runs
            cn = ''.join(c for c in txt if '\u4e00' <= c <= '\u9fff')
            if not cn:
                continue
            code = encode_seg(cn)
            if code is None:
                ok = False
                break
            parts.append(code)
    if not ok:
        return None
    return "'".join(parts)

src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'data' / 'benchmark_v1.jsonl'
dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('/tmp/bench_oracle.jsonl')
rows = [json.loads(l) for l in src.open()]
out, skipped = [], 0
for r in rows:
    code = oracle_code(r['expected'])
    if code is None:
        skipped += 1
        continue
    out.append({'id': r['id'], 'category': r.get('category'), 'raw_code': code,
                'expected': r['expected'], 'context': '', 'hotwords': []})
with dst.open('w') as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + '\n')
print(f'oracle cases: {len(out)}, skipped: {skipped}')
