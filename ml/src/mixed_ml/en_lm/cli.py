"""End-to-end training pipeline and CLI entrypoint for `en_lm.bin` (`MXENLM01`)."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from mixed_ml.en_lm.binary import verify_en_lm_bin, write_en_lm_bin
from mixed_ml.en_lm.char_lm import extract_shuangpin_weights_from_lexicon, train_char_ngram_lm
from mixed_ml.en_lm.vocab import (
    _iter_wordfreq_top_n,
    export_expanded_en_vocab,
    load_weighted_en_words_from_tsv,
    zipf_to_lexicon_weight,
)
from mixed_ml.en_lm.word_lm import (
    DEFAULT_CORPUS_CACHE_DIR,
    _iter_corpus_files,
    _iter_token_sequences_from_file,
    extract_corpus_word_weights,
    fetch_english_corpus,
    load_eval_exclusion_hashes,
    train_word_bigram_lm,
)

# ---------------------------------------------------------------------------
# End-to-end training pipeline & CLI
# ---------------------------------------------------------------------------


def train_and_pack_en_lm(
    *,
    output_path: Path,
    lexicon_bin_path: Optional[Path] = None,
    en_vocab_path: Optional[Path] = None,
    en_corpus_paths: Optional[Sequence[Path]] = None,
    train_jsonl_paths: Optional[Sequence[Path]] = None,
    fetch_corpus: bool = False,
    corpus_cache_dir: Path = DEFAULT_CORPUS_CACHE_DIR,
    fetch_target_mb: float = 60.0,
    en_char_max_entries: int = 400_000,
    sp_char_max_entries: int = 250_000,
    max_unigrams: int = 200_000,
    max_bigrams: int = 1_150_000,
    min_bigram_count: int = 2,
    wordfreq_top_n: int = 150_000,
    en_char_words_override: Optional[Iterable[Tuple[str, Union[int, float]]]] = None,
    sp_char_words_override: Optional[Iterable[Tuple[str, Union[int, float]]]] = None,
    eval_exclude_paths: Optional[Sequence[Path]] = None,
    enforce_zero_overlap: bool = True,
) -> Dict[str, Any]:
    """Train English char 5-gram, Shuangpin char 5-gram, and English word bigram LMs and write `en_lm.bin`."""
    corpus_list: List[Path] = list(en_corpus_paths or ())
    if fetch_corpus:
        fetched = fetch_english_corpus(
            cache_dir=corpus_cache_dir,
            target_mb=fetch_target_mb,
        )
        corpus_list.extend(fetched)

    exclude_hashes = (
        load_eval_exclusion_hashes(eval_exclude_paths) if enforce_zero_overlap else None
    )

    # 1. English 5-gram char LM (vocab TSV + running English/tech corpus slices merged)
    char_corpus_stats: Dict[str, int] = {}
    if en_char_words_override is not None:
        en_char_words: List[Tuple[str, Union[int, float]]] = list(en_char_words_override)
    else:
        merged_en_char: Dict[str, float] = {}
        if en_vocab_path is not None:
            for w, wt in load_weighted_en_words_from_tsv(en_vocab_path):
                merged_en_char[w] = merged_en_char.get(w, 0.0) + float(wt)
        else:
            try:
                added = 0
                for raw_w, z in _iter_wordfreq_top_n(wordfreq_top_n):
                    w = raw_w.strip().lower()
                    if 2 <= len(w) <= 24 and w.isascii() and w.isalpha():
                        w_int = max(1, int(round(math.log1p(zipf_to_lexicon_weight(z)))))
                        merged_en_char[w] = max(merged_en_char.get(w, 0.0), float(w_int))
                        added += 1
                        if added >= wordfreq_top_n:
                            break
            except RuntimeError:
                if not corpus_list and not train_jsonl_paths:
                    raise

        if corpus_list or train_jsonl_paths:
            corpus_char_words, char_corpus_stats = extract_corpus_word_weights(
                corpus_list,
                train_jsonl_paths=train_jsonl_paths,
                max_words=200_000,
                min_count=2,
                exclude_hashes=exclude_hashes,
            )
            for w, cw in corpus_char_words:
                # Blend corpus token log-frequency alongside dictionary Zipf weight
                merged_en_char[w] = merged_en_char.get(w, 0.0) + float(cw)

        en_char_words = [(w, wt) for w, wt in merged_en_char.items()]

    en_char_table = (
        train_char_ngram_lm(en_char_words, max_order=5, max_entries=en_char_max_entries)
        if en_char_words
        else {}
    )

    # 2. Shuangpin 5-gram char LM
    if sp_char_words_override is not None:
        sp_char_words: List[Tuple[str, Union[int, float]]] = list(sp_char_words_override)
    elif lexicon_bin_path is not None:
        sp_char_words = list(extract_shuangpin_weights_from_lexicon(lexicon_bin_path))
    else:
        sp_char_words = []

    sp_char_table = (
        train_char_ngram_lm(sp_char_words, max_order=5, max_entries=sp_char_max_entries)
        if sp_char_words
        else {}
    )

    # 3. English word-level bigram LM
    if corpus_list or train_jsonl_paths:
        word_bigram_table, wb_stats = train_word_bigram_lm(
            corpus_list,
            train_jsonl_paths=train_jsonl_paths,
            max_unigrams=max_unigrams,
            max_bigrams=max_bigrams,
            min_bigram_count=min_bigram_count,
            exclude_hashes=exclude_hashes,
            enforce_zero_overlap=enforce_zero_overlap,
        )
    else:
        word_bigram_table = {}
        wb_stats = {"files_processed": 0, "kept_unigrams": 0, "kept_bigrams": 0}

    write_stats = write_en_lm_bin(
        output_path=output_path,
        en_char_table=en_char_table,
        sp_char_table=sp_char_table,
        word_bigram_table=word_bigram_table,
    )
    verify_stats = verify_en_lm_bin(output_path)

    return {
        "write": write_stats,
        "char_corpus": char_corpus_stats,
        "word_bigram": wb_stats,
        "verify": verify_stats,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "General English vocabulary expander & MXENLM01 (en_lm.bin) "
            "bilingual 5-gram char + English word bigram LM trainer."
        )
    )
    parser.add_argument(
        "--export-vocab",
        type=Path,
        default=None,
        help="Export top-N wordfreq English vocabulary TSV (`canonical<TAB>weight`) to this path.",
    )
    parser.add_argument(
        "--vocab-top-n",
        type=int,
        default=150_000,
        help="Number of general English words to export from wordfreq (default: 150000).",
    )
    parser.add_argument(
        "--rime-en-dict",
        type=Path,
        action="append",
        default=[],
        help="Optional rime-ice en.dict.yaml / en_ext.dict.yaml paths to preserve authoritative casing.",
    )
    parser.add_argument(
        "--en-dict",
        type=Path,
        action="append",
        default=None,
        help=(
            "Optional TSV English dict paths to preserve authoritative casing "
            "(defaults to config/en_dicts/tech_supplement.txt if present)."
        ),
    )
    parser.add_argument(
        "--casing-corpus",
        type=Path,
        action="append",
        default=[],
        help="Optional English corpus file/dir (e.g. Wiki/WikiText) for mid-sentence proper-noun truecasing.",
    )
    parser.add_argument(
        "--train-en-lm",
        action="store_true",
        help="Train bilingual 5-gram char Kneser-Ney LM + word bigram LM and write en_lm.bin.",
    )
    parser.add_argument(
        "--lexicon-bin",
        type=Path,
        default=None,
        help="Path to compiled lexicon.bin used to extract Shuangpin codes and frequencies.",
    )
    parser.add_argument(
        "--en-vocab",
        type=Path,
        default=None,
        help="Optional exported English vocab TSV (`canonical<TAB>weight`) for char 5-gram training.",
    )
    parser.add_argument(
        "--en-corpus",
        type=Path,
        action="append",
        default=[],
        help="English text/JSONL corpus file or directory (repeatable).",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Optional training JSONL (e.g. ml/data/real_multisource_train.jsonl) for domain English bigrams.",
    )
    parser.add_argument(
        "--fetch-corpus",
        "--fetch-wiki-corpus",
        dest="fetch_corpus",
        action="store_true",
        help="Fetch open-source English Wikipedia / Wikitext corpus into ~/.cache/mixed-input/en_lm_corpus/.",
    )
    parser.add_argument(
        "--corpus-cache-dir",
        type=Path,
        default=DEFAULT_CORPUS_CACHE_DIR,
        help="Local cache directory for fetched English corpora (never committed to git).",
    )
    parser.add_argument(
        "--fetch-target-mb",
        type=float,
        default=60.0,
        help="Target uncompressed English corpus size in MB when --fetch-corpus is enabled (default: 60).",
    )
    parser.add_argument(
        "--en-char-max-entries",
        type=int,
        default=400_000,
        help="Maximum entries kept in enCharTable (default: 400000).",
    )
    parser.add_argument(
        "--sp-char-max-entries",
        type=int,
        default=250_000,
        help="Maximum entries kept in spCharTable (default: 250000).",
    )
    parser.add_argument(
        "--max-unigrams",
        type=int,
        default=200_000,
        help="Maximum word unigrams kept in wordBigramTable (default: 200000).",
    )
    parser.add_argument(
        "--max-bigrams",
        type=int,
        default=1_150_000,
        help="Maximum word bigrams kept in wordBigramTable (default: 1150000; ~25 MB table).",
    )
    parser.add_argument(
        "--min-bigram-count",
        type=int,
        default=2,
        help="Minimum raw bigram count required to enter wordBigramTable (default: 2).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for compiled en_lm.bin (`MXENLM01`).",
    )
    parser.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Verify an existing en_lm.bin file and print summary JSON.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    did_work = False

    if args.export_vocab is not None:
        casing_paths = list(args.casing_corpus) if args.casing_corpus else list(args.en_corpus)
        exclude_hashes = load_eval_exclusion_hashes() if casing_paths else None
        vocab_stats = export_expanded_en_vocab(
            output_path=args.export_vocab,
            top_n=args.vocab_top_n,
            rime_en_dicts=args.rime_en_dict,
            en_dicts=args.en_dict,
            casing_corpus_paths=casing_paths or None,
            exclude_hashes=exclude_hashes,
        )
        print(json.dumps({"export_vocab": vocab_stats}, ensure_ascii=False, indent=2))
        did_work = True

    if args.train_en_lm:
        if args.output is None:
            parser.error("--train-en-lm requires --output PATH")
        en_vocab_path = args.en_vocab or args.export_vocab
        train_stats = train_and_pack_en_lm(
            output_path=args.output,
            lexicon_bin_path=args.lexicon_bin,
            en_vocab_path=en_vocab_path,
            en_corpus_paths=args.en_corpus,
            train_jsonl_paths=args.train_jsonl,
            fetch_corpus=args.fetch_corpus,
            corpus_cache_dir=args.corpus_cache_dir,
            fetch_target_mb=args.fetch_target_mb,
            en_char_max_entries=args.en_char_max_entries,
            sp_char_max_entries=args.sp_char_max_entries,
            max_unigrams=args.max_unigrams,
            max_bigrams=args.max_bigrams,
            min_bigram_count=args.min_bigram_count,
            wordfreq_top_n=args.vocab_top_n,
        )
        print(json.dumps(train_stats, ensure_ascii=False, indent=2))
        did_work = True

    if args.verify is not None:
        report = verify_en_lm_bin(args.verify)
        print(json.dumps({"verify": report}, ensure_ascii=False, indent=2))
        did_work = True

    if not did_work:
        parser.print_help()


if __name__ == "__main__":
    main()
