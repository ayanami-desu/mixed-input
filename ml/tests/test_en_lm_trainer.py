"""Unit tests for `en_lm_trainer.py` (`MXENLM01` binary format, 5-gram char KN LM, word bigram LM, vocab expander)."""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_ml.en_lm_trainer import (
    ALL_CHAR_SYMS,
    HEADER_SIZE,
    MAGIC,
    MASK64,
    MAX_LOAD_FACTOR,
    PREDICTABLE_CHAR_SYMS,
    SLOT_SIZE,
    SYM_BOS,
    SYM_EOS,
    VERSION,
    EnLMBinaryReader,
    _char_key_first,
    _char_key_last,
    _char_key_prefix,
    _char_key_suffix,
    build_open_addressing_table,
    choose_table_capacity,
    collect_corpus_canonical_casing,
    decode_q8,
    encode_q8,
    export_expanded_en_vocab,
    extract_shuangpin_weights_from_lexicon,
    fnv1a64,
    load_eval_exclusion_hashes,
    lookup_word_bigram_from_bin,
    lookup_word_unigram_from_bin,
    main as cli_main,
    pack_char_ngram_key,
    pack_word_bigram_key,
    pack_word_unigram_key,
    score_char_word_from_bin,
    splitmix64,
    train_char_ngram_lm,
    train_word_bigram_lm,
    unpack_char_ngram_key,
    verify_en_lm_bin,
    write_en_lm_bin,
    zipf_to_lexicon_weight,
)
from mixed_ml.lexicon_compiler import compile_binary_lexicon, parse_english_tsv


class TestBinaryPrimitivesAndFormat(unittest.TestCase):
    def test_splitmix64_and_fnv1a64_reference_vectors(self) -> None:
        # Standard SplitMix64 reference vectors
        self.assertEqual(splitmix64(0), 0xE220A8397B1DCDAF)
        self.assertEqual(splitmix64(1), 0x910A2DEC89025CC1)
        self.assertEqual(splitmix64(MASK64), 0xE4D971771B652C20)

        # Standard 64-bit FNV-1a reference vectors
        self.assertEqual(fnv1a64(b""), 14695981039346656037)
        self.assertEqual(fnv1a64(b"a"), 0xAF63DC4C8601EC8C)
        self.assertEqual(fnv1a64(b"foobar"), 0x85944171F73967E8)

        # Unigram vs Bigram LSB disjointness and non-zero guarantees
        for w in ("the", "python", "a", "kubernetes"):
            uk = pack_word_unigram_key(w)
            self.assertNotEqual(uk, 0)
            self.assertEqual(uk & 1, 1)
            self.assertEqual(uk, pack_word_unigram_key(w.upper()))

        for w1, w2 in (("machine", "learning"), ("pull", "request"), ("in", "the")):
            bk = pack_word_bigram_key(w1, w2)
            self.assertNotEqual(bk, 0)
            self.assertEqual(bk & 1, 0)
            self.assertEqual(bk, pack_word_bigram_key(w1.upper(), w2.title()))

    def test_char_ngram_key_packing_and_bit_helpers(self) -> None:
        samples = [
            (1,),
            (26,),
            (SYM_BOS,),
            (SYM_EOS,),
            (SYM_BOS, 8),
            (8, 5, 12),
            (SYM_BOS, 16, 25, 20),
            (1, 2, 3, 4, SYM_EOS),
        ]
        for syms in samples:
            k = pack_char_ngram_key(syms)
            self.assertNotEqual(k, 0)
            # Explicit spec formula verification
            expected = len(syms)
            for idx, s in enumerate(syms):
                expected |= s << (4 + 5 * idx)
            self.assertEqual(k, expected)
            self.assertEqual(unpack_char_ngram_key(k), syms)
            self.assertEqual(_char_key_first(k), syms[0])
            self.assertEqual(_char_key_last(k), syms[-1])
            if len(syms) >= 2:
                self.assertEqual(unpack_char_ngram_key(_char_key_prefix(k)), syms[:-1])
                self.assertEqual(unpack_char_ngram_key(_char_key_suffix(k)), syms[1:])

        with self.assertRaises(ValueError):
            pack_char_ngram_key(())
        with self.assertRaises(ValueError):
            pack_char_ngram_key((1, 2, 3, 4, 5, 6))
        with self.assertRaises(ValueError):
            pack_char_ngram_key((0,))
        with self.assertRaises(ValueError):
            pack_char_ngram_key((29,))

    def test_q8_quantization_clamping_and_validation(self) -> None:
        self.assertEqual(encode_q8(0.0), 0)
        self.assertEqual(encode_q8(1.5), 384)
        self.assertEqual(decode_q8(384), 1.5)
        self.assertEqual(encode_q8(-1000.0), -32768)
        self.assertEqual(encode_q8(1000.0), 32767)
        with self.assertRaises(ValueError):
            encode_q8(float("nan"))
        with self.assertRaises(ValueError):
            encode_q8(float("inf"))

    def test_open_addressing_table_and_header_byte_layout(self) -> None:
        # Build a small valid char table (all 28 1-grams) + word bigram table
        uni_logp = -math.log(len(PREDICTABLE_CHAR_SYMS))
        en_char = {pack_char_ngram_key((s,)): (uni_logp, -0.25) for s in ALL_CHAR_SYMS}
        en_char[pack_char_ngram_key((SYM_BOS, 1))] = (-1.5, -0.5)

        wb_table = {
            pack_word_unigram_key("hello"): (-5.25, -0.75),
            pack_word_unigram_key("world"): (-6.0, -0.5),
            pack_word_bigram_key("hello", "world"): (3.5, 0.0),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_bin = Path(tmpdir) / "en_lm.bin"
            stats = write_en_lm_bin(out_bin, en_char, {}, wb_table)
            raw = out_bin.read_bytes()
            self.assertEqual(len(raw), stats["file_size_bytes"])

            # Verify exact 64-byte header fields
            magic, ver, flags, en_off, en_cap, sp_off, sp_cap, wb_off, wb_cap = (
                struct.unpack_from("<8sII6Q", raw, 0)
            )
            self.assertEqual(magic, MAGIC)
            self.assertEqual(ver, VERSION)
            self.assertEqual(flags, 0)
            self.assertEqual(en_off, HEADER_SIZE)
            self.assertEqual(en_off % 8, 0)
            self.assertEqual(sp_off % 8, 0)
            self.assertEqual(wb_off % 8, 0)
            self.assertEqual(en_cap, choose_table_capacity(len(en_char)))
            self.assertEqual(sp_cap, 0)
            self.assertEqual(wb_cap, choose_table_capacity(len(wb_table)))
            self.assertLessEqual(len(en_char) / en_cap, MAX_LOAD_FACTOR)
            self.assertLessEqual(len(wb_table) / wb_cap, MAX_LOAD_FACTOR)

            # Verify exact linear-probing slot placement for ("hello", "world")
            target_k = pack_word_bigram_key("hello", "world")
            idx = splitmix64(target_k) & (wb_cap - 1)
            found = False
            for _ in range(wb_cap):
                sk, vq, bq = struct.unpack_from("<Qhh", raw, wb_off + idx * SLOT_SIZE)
                if sk == target_k:
                    self.assertEqual(vq, encode_q8(3.5))
                    self.assertEqual(bq, 0)
                    found = True
                    break
                idx = (idx + 1) & (wb_cap - 1)
            self.assertTrue(found)

            # Reader & verifier roundtrip
            report = verify_en_lm_bin(out_bin)
            self.assertEqual(report["en_char_table"]["occupied"], len(en_char))
            self.assertEqual(report["sp_char_table"]["capacity"], 0)
            self.assertEqual(report["word_bigram_table"]["occupied"], len(wb_table))
            self.assertAlmostEqual(
                lookup_word_bigram_from_bin(out_bin, "Hello", "WORLD") or 0.0, 3.5, places=2
            )
            self.assertIsNone(lookup_word_bigram_from_bin(out_bin, "world", "hello"))
            uni_hit = lookup_word_unigram_from_bin(out_bin, "hello")
            self.assertIsNotNone(uni_hit)
            assert uni_hit is not None
            self.assertAlmostEqual(uni_hit[0], -5.25, places=2)
            self.assertAlmostEqual(uni_hit[1], -0.75, places=2)

            # Corrupt magic should fail verification
            bad_bin = Path(tmpdir) / "bad.bin"
            bad_bin.write_bytes(b"BADMAGIC" + raw[8:])
            with self.assertRaises(ValueError):
                verify_en_lm_bin(bad_bin)

            # Empty table returns empty bytes & 0 capacity
            empty_bytes, empty_cap = build_open_addressing_table({})
            self.assertEqual(empty_bytes, b"")
            self.assertEqual(empty_cap, 0)


class TestChar5GramAndBilingualLLR(unittest.TestCase):
    def _synthetic_english_words(self) -> list[tuple[str, int]]:
        words = [
            "the", "and", "that", "have", "for", "not", "with", "this", "from", "they",
            "would", "there", "their", "about", "which", "could", "other", "these", "first",
            "computer", "computing", "compiler", "compile", "component", "compose", "complex",
            "network", "networking", "protocol", "packet", "server", "service", "servlet",
            "system", "systematic", "architecture", "archive", "algorithm", "algebra",
            "international", "internal", "internet", "interface", "interpret", "interact",
            "schedule", "scheduler", "schema", "school", "science", "scientific", "script",
            "through", "thought", "though", "thousand", "thread", "threshold", "throttle",
            "strawberry", "stream", "streaming", "string", "structure", "storage", "strategy",
            "function", "functional", "foundation", "framework", "frequency", "feature",
            "keyboard", "kernel", "knowledge", "language", "latency", "library", "license",
            "machine", "learning", "memory", "message", "method", "metric", "migration",
            "monitor", "module", "modern", "model", "mobile", "motion", "mountain",
            "package", "parallel", "parameter", "parser", "partition", "pattern", "payload",
            "performance", "permission", "pipeline", "platform", "pointer", "policy", "process",
            "product", "profile", "program", "project", "promise", "property", "provider",
            "python", "quality", "query", "queue", "question", "request", "response",
            "runtime", "sandbox", "security", "segment", "selector", "sequence", "session",
            "software", "solution", "source", "standard", "statement", "station", "status",
            "support", "surface", "symbol", "syntax", "table", "target", "template",
            "testing", "texture", "timeout", "token", "toolchain", "traffic", "training",
            "transfer", "transform", "transport", "trigger", "typing", "unicode", "update",
            "upgrade", "upload", "utility", "validate", "value", "variable", "vector",
            "version", "virtual", "visible", "volume", "weather", "website", "weekend",
            "welcome", "window", "wireless", "worker", "workflow", "workspace", "writing",
        ]
        return [(w, 8) for w in words]

    def _synthetic_shuangpin_words(self) -> list[tuple[str, int]]:
        # Authentic Xiaohe Shuangpin 2-char-per-syllable codes for common Chinese phrases
        codes = [
            "womf", "kxyi", "jmtm", "vhgw", "uijm", "zidd", "buxy", "yijg", "ueme",
            "xizl", "mgtj", "rvhx", "jmji", "xxug", "gsvi", "wfti", "kflx", "xttd",
            "ufvh", "jjye", "fawl", "yiyx", "kqlu", "buju", "ugji", "vhlx", "jiuu",
            "xuyc", "mmyu", "hdui", "jibu", "rggu", "ygyi", "wwle", "tmxm", "qglk",
            "csuu", "bmbh", "dmll", "fuju", "gsuu", "hkhk", "jjjm", "kkmf", "llji",
            "mmll", "nmnm", "pgyi", "qqbu", "rrvh", "ssui", "ttji", "wwyi", "xxji",
            "yyji", "zzvh", "uiji", "viji", "ciji", "xiji", "diji", "tiji", "niji",
            "liji", "giji", "kiji", "hiji", "jiji", "qiji", "ziji", "biji", "piji",
            "womfde", "kxyima", "jmtmtq", "vhgwrm", "uijmbc", "ziddhc", "buxyyt",
            "yijgwl", "uemeyh", "xizlji", "rvhxji", "kflxrr", "xttdui", "fawluu",
            "yiyxvh", "jiuuhg", "xuycyi", "hduiuu", "wwlebv", "csuuhg", "gsuuji",
        ]
        return [(c, 10) for c in codes]

    def test_mkn_normalization_unpruned_and_pruned(self) -> None:
        words = self._synthetic_english_words()
        for max_entries in (50_000, 220):
            table = train_char_ngram_lm(words, max_order=5, max_entries=max_entries)
            self.assertLessEqual(len(table), max_entries)
            # All 28 1-grams must be present
            for sym in ALL_CHAR_SYMS:
                self.assertIn(pack_char_ngram_key((sym,)), table)

            with tempfile.TemporaryDirectory() as tmpdir:
                out_bin = Path(tmpdir) / f"en_{max_entries}.bin"
                write_en_lm_bin(out_bin, table, {}, {})
                report = verify_en_lm_bin(out_bin)
                self.assertAlmostEqual(report["en_char_table"]["unigram_prob_sum"], 1.0, delta=0.03)

                reader = EnLMBinaryReader(out_bin)
                # Verify conditional distributions sum to ~1.0 for contexts of order 1..4
                contexts = [
                    (SYM_BOS,),
                    (ord("t") - 96,),
                    (SYM_BOS, ord("c") - 96),
                    (ord("i") - 96, ord("n") - 96),
                    (ord("t") - 96, ord("i") - 96, ord("o") - 96),
                    (ord("c") - 96, ord("o") - 96, ord("m") - 96, ord("p") - 96),
                ]
                for ctx in contexts:
                    total_prob = sum(
                        math.exp(
                            reader._score_char_ngram_recursive(
                                reader.lookup_en_char_key, ctx + (sym,)
                            )
                        )
                        for sym in PREDICTABLE_CHAR_SYMS
                    )
                    self.assertAlmostEqual(
                        total_prob,
                        1.0,
                        delta=0.05,
                        msg=f"Conditional prob sum drifted for ctx={ctx} (max_entries={max_entries})",
                    )

    def test_bilingual_char_5gram_en_vs_sp_llr(self) -> None:
        en_table = train_char_ngram_lm(self._synthetic_english_words(), max_order=5, max_entries=20_000)
        sp_table = train_char_ngram_lm(self._synthetic_shuangpin_words(), max_order=5, max_entries=20_000)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_bin = Path(tmpdir) / "bilingual.bin"
            write_en_lm_bin(out_bin, en_table, sp_table, {})
            verify_en_lm_bin(out_bin)
            reader = EnLMBinaryReader(out_bin)

            # Unseen / held-out English words should have positive LLR (EN > SP)
            for en_word in ("international", "architecture", "strawberry", "workflow", "computer", "protocol"):
                en_ll = score_char_word_from_bin(reader, en_word, table="en")
                sp_ll = score_char_word_from_bin(reader, en_word, table="sp")
                self.assertTrue(math.isfinite(en_ll) and math.isfinite(sp_ll))
                self.assertGreater(
                    en_ll - sp_ll,
                    0.0,
                    f"Expected LLR > 0 for English word {en_word!r}, got {en_ll - sp_ll:.3f}",
                )
                self.assertGreater(reader.score_char_llr(en_word), 0.0)

            # Shuangpin code strings should have negative LLR (SP > EN)
            for sp_word in ("womf", "kxyi", "jmtm", "vhgw", "uijm", "zidd", "buxy", "yijg"):
                llr = reader.score_char_llr(sp_word)
                self.assertLess(
                    llr,
                    0.0,
                    f"Expected LLR < 0 for Shuangpin code {sp_word!r}, got {llr:.3f}",
                )

    def test_extract_shuangpin_weights_from_real_lexicon_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_8105 = tmp / "8105.dict.yaml"
            dict_8105.write_text(
                "---\nname: 8105\n...\n"
                "我\two\t5000000\n"
                "们\tmen\t4000000\n"
                "可\tke\t6000000\n"
                "以\tyi\t6000000\n"
                "今\tjin\t3000000\n"
                "天\ttian\t3000000\n",
                encoding="utf-8",
            )
            dict_base = tmp / "base.dict.yaml"
            dict_base.write_text(
                "---\nname: base\n...\n"
                "我们\two men\t800000\n"
                "可以\tke yi\t600000\n"
                "今天\tjin tian\t500000\n",
                encoding="utf-8",
            )
            lex_bin = tmp / "lexicon.bin"
            compile_binary_lexicon(
                output_bin=lex_bin,
                rime_dicts=[dict_8105, dict_base],
                cn_dicts=[],
                clean_noise=True,
            )
            sp_weights = dict(extract_shuangpin_weights_from_lexicon(lex_bin))
            # Xiaohe: wo men -> womf, ke yi -> keyi, jin tian -> jbtm
            self.assertIn("womf", sp_weights)
            self.assertIn("keyi", sp_weights)
            self.assertIn("jbtm", sp_weights)
            self.assertGreater(sp_weights["womf"], 5)


class TestWordBigramAndVocabExpander(unittest.TestCase):
    def test_word_bigram_training_and_delta_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            txt_path = tmp / "wiki_sample.txt"
            lines = [
                "Machine learning models process natural language in the united states.",
                "Open source software uses pull request reviews for code quality.",
                "Neural network training requires large datasets and machine learning pipelines.",
                "Every pull request must pass unit tests before merge into main branch.",
                "The united states software industry invests heavily in machine learning research.",
            ] * 30
            txt_path.write_text("\n".join(lines), encoding="utf-8")

            gz_path = tmp / "extra.txt.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                for _ in range(25):
                    fh.write("Pull request automation improves machine learning deployment.\n")

            train_jsonl = tmp / "real_multisource_train.jsonl"
            with train_jsonl.open("w", encoding="utf-8") as fh:
                for _ in range(20):
                    fh.write(
                        json.dumps(
                            {
                                "id": "tr_1",
                                "context": "提交一个 pull request 到仓库",
                                "expected": "用 return false 跳出循环",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            wb_table, stats = train_word_bigram_lm(
                [txt_path, gz_path],
                train_jsonl_paths=[train_jsonl],
                max_unigrams=5000,
                max_bigrams=5000,
                min_bigram_count=2,
            )
            self.assertGreater(stats["kept_unigrams"], 20)
            self.assertGreater(stats["kept_bigrams"], 20)

            out_bin = tmp / "en_lm.bin"
            write_en_lm_bin(out_bin, {}, {}, wb_table)
            verify_en_lm_bin(out_bin)

            for w1, w2 in (
                ("machine", "learning"),
                ("pull", "request"),
                ("united", "states"),
                ("return", "false"),
            ):
                delta = lookup_word_bigram_from_bin(out_bin, w1, w2)
                self.assertIsNotNone(delta, f"Missing bigram ({w1}, {w2})")
                assert delta is not None
                self.assertGreater(delta, 0.5, f"Expected strong positive delta for ({w1}, {w2})")
                self.assertLessEqual(delta, 6.0)
                self.assertGreaterEqual(delta, -4.0)

            # Unigram check
            uni = lookup_word_unigram_from_bin(out_bin, "machine")
            self.assertIsNotNone(uni)
            assert uni is not None
            self.assertLess(uni[0], 0.0)
            self.assertLessEqual(uni[1], 0.0)

            # Absent bigram returns None
            self.assertIsNone(lookup_word_bigram_from_bin(out_bin, "machine", "states"))

    def test_zero_leakage_guard_blocks_benchmark_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_file = tmp / "benchmark_all.jsonl"
            bad_file.write_text('{"expected": "hello world"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                train_word_bigram_lm([bad_file])

    def test_export_expanded_en_vocab_casing_and_compiler_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            en_yaml = tmp / "en.dict.yaml"
            en_yaml.write_text(
                "---\nname: en\n...\n"
                "GitHub\tgithub\t5000\n"
                "internet protocol\tip\t5000\n"
                "Api\tapi\t5000\n",
                encoding="utf-8",
            )
            en_ext_yaml = tmp / "en_ext.dict.yaml"
            en_ext_yaml.write_text(
                "---\nname: en_ext\n...\n"
                "API\tapi\t12000\n"
                "CUDA\tcuda\t12000\n",
                encoding="utf-8",
            )
            tech_tsv = tmp / "tech_supplement.txt"
            tech_tsv.write_text("PyTorch\t4500\nSQLite\t4500\n", encoding="utf-8")

            synthetic_wordfreq = [
                ("the", 7.7),
                ("system", 6.0),
                ("api", 5.2),
                ("pytorch", 4.6),
                ("cuda", 4.5),
                ("sqlite", 4.3),
                ("github", 5.1),
                ("ip", 5.0),
                ("algorithm", 4.2),
                # Noise / gibberish tokens that must be filtered out
                ("a", 7.5),
                ("zzzz", 3.0),
                ("aaaa", 3.5),
                ("xx", 3.2),
                ("bcdfgh", 2.5),
                ("café", 4.5),
                ("12345", 4.8),
                ("supercalifragilisticexpialidocious", 3.0),  # > 24 chars
            ]

            out_tsv = tmp / "expanded_en.tsv"
            stats = export_expanded_en_vocab(
                output_path=out_tsv,
                top_n=100,
                rime_en_dicts=[en_yaml, en_ext_yaml],
                en_dicts=[tech_tsv],
                word_zipf_iter=synthetic_wordfreq,
            )
            self.assertEqual(stats["exported_words"], 9)
            self.assertEqual(stats["preserved_authoritative_casing"], 5)

            parsed = {lk: (can, w) for lk, can, w, _ in parse_english_tsv(out_tsv)}
            self.assertEqual(parsed["pytorch"][0], "PyTorch")
            self.assertEqual(parsed["cuda"][0], "CUDA")
            self.assertEqual(parsed["api"][0], "API")  # en_ext overrides en.dict.yaml
            self.assertEqual(parsed["sqlite"][0], "SQLite")
            self.assertEqual(parsed["github"][0], "GitHub")
            self.assertEqual(parsed["ip"][0], "ip")  # verbose expansion does NOT overwrite
            self.assertGreater(parsed["the"][1], parsed["system"][1])
            self.assertGreater(parsed["system"][1], parsed["algorithm"][1])
            self.assertEqual(parsed["system"][1], zipf_to_lexicon_weight(6.0))
            for noise in ("a", "zzzz", "aaaa", "xx", "bcdfgh", "café", "12345"):
                self.assertNotIn(noise, parsed)

    def test_cli_end_to_end_train_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            dict_8105 = tmp / "8105.dict.yaml"
            dict_8105.write_text(
                "---\nname: 8105\n...\n我\two\t5000000\n们\tmen\t4000000\n",
                encoding="utf-8",
            )
            dict_base = tmp / "base.dict.yaml"
            dict_base.write_text(
                "---\nname: base\n...\n我们\two men\t800000\n",
                encoding="utf-8",
            )
            lex_bin = tmp / "lexicon.bin"
            compile_binary_lexicon(
                output_bin=lex_bin,
                rime_dicts=[dict_8105, dict_base],
                cn_dicts=[],
                clean_noise=True,
            )

            en_vocab = tmp / "en_vocab.tsv"
            en_vocab.write_text(
                "computer\t3000\nnetwork\t2500\nprotocol\t2000\nsystem\t5000\n",
                encoding="utf-8",
            )
            corpus = tmp / "corpus.txt"
            corpus.write_text(
                ("computer network protocol system design\n") * 15,
                encoding="utf-8",
            )
            out_bin = tmp / "en_lm.bin"

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                cli_main(
                    [
                        "--train-en-lm",
                        "--lexicon-bin",
                        str(lex_bin),
                        "--en-vocab",
                        str(en_vocab),
                        "--en-corpus",
                        str(corpus),
                        "--en-char-max-entries",
                        "5000",
                        "--sp-char-max-entries",
                        "5000",
                        "--max-unigrams",
                        "1000",
                        "--max-bigrams",
                        "1000",
                        "--output",
                        str(out_bin),
                        "--verify",
                        str(out_bin),
                    ]
                )
            self.assertIn('"en_char_table"', stdout_buf.getvalue())
            self.assertTrue(out_bin.exists())
            report = verify_en_lm_bin(out_bin)
            self.assertGreater(report["en_char_table"]["occupied"], 28)
            self.assertGreater(report["sp_char_table"]["occupied"], 28)
            self.assertGreater(report["word_bigram_table"]["occupied"], 5)

    def test_wiki_mid_sentence_truecasing_and_authoritative_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wiki = tmp / "wiki_sample.txt"
            # Sentence-initial "Model"/"System" must NOT be title-cased; mid-sentence proper nouns,
            # CamelCase, and acronyms SHOULD be canonicalized.
            lines = [
                "Model runs Bayesian inference on PostgreSQL and CUDA servers.",
                "System uses Bayesian prior with PostgreSQL and CUDA kernels.",
                "Model evaluates Gaussian distribution on PostgreSQL with CUDA.",
                "System checks Bayesian posterior in PostgreSQL via CUDA.",
                "Model compares Bayesian model and Gaussian model on PostgreSQL with CUDA.",
                "System applies Bayesian smoothing in PostgreSQL on CUDA.",
                "Model prefers pytorch over tensorflow inside PostgreSQL.",
            ]
            wiki.write_text("\n".join(lines) + "\n", encoding="utf-8")

            casing = collect_corpus_canonical_casing([wiki], min_count=4)
            self.assertEqual(casing.get("bayesian"), "Bayesian")
            self.assertEqual(casing.get("postgresql"), "PostgreSQL")
            self.assertEqual(casing.get("cuda"), "CUDA")
            self.assertNotIn("model", casing)
            self.assertNotIn("system", casing)

            # Authoritative tech_supplement overrides Wiki casing when present
            tech = tmp / "tech.txt"
            tech.write_text("PyTorch\t30000\n", encoding="utf-8")
            out_tsv = tmp / "vocab.tsv"
            stats = export_expanded_en_vocab(
                out_tsv,
                top_n=20,
                en_dicts=[tech],
                casing_corpus_paths=[wiki],
                word_zipf_iter=[
                    ("model", 5.5),
                    ("bayesian", 4.2),
                    ("postgresql", 4.1),
                    ("cuda", 4.0),
                    ("pytorch", 4.5),
                ],
            )
            parsed = {lk: can for lk, can, _, _ in parse_english_tsv(out_tsv)}
            self.assertEqual(parsed["model"], "model")
            self.assertEqual(parsed["bayesian"], "Bayesian")
            self.assertEqual(parsed["postgresql"], "PostgreSQL")
            self.assertEqual(parsed["cuda"], "CUDA")
            self.assertEqual(parsed["pytorch"], "PyTorch")
            self.assertEqual(stats["wiki_corpus_casing_applied"], 3)

    def test_sentence_hash_zero_overlap_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            eval_file = tmp / "benchmark_sealed_mock.jsonl"
            eval_file.write_text(
                json.dumps({"id": "s1", "expected": "secret benchmark alpha beta gamma"}) + "\n",
                encoding="utf-8",
            )
            train_file = tmp / "train_clean.jsonl"
            train_file.write_text(
                "\n".join(
                    [
                        json.dumps({"text": "Secret benchmark alpha beta gamma!"}),  # overlap -> must drop
                        json.dumps({"text": "clean training delta epsilon zeta"}),
                        json.dumps({"text": "clean training delta epsilon zeta"}),
                        json.dumps({"text": "clean training delta epsilon zeta"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            hashes = load_eval_exclusion_hashes([eval_file])
            self.assertEqual(len(hashes), 1)
            table, stats = train_word_bigram_lm(
                [train_file],
                max_unigrams=100,
                max_bigrams=100,
                min_bigram_count=1,
                exclude_hashes=hashes,
            )
            self.assertEqual(stats["eval_overlap_dropped"], 1)
            self.assertIn(pack_word_unigram_key("delta"), table)
            self.assertNotIn(pack_word_unigram_key("alpha"), table)


if __name__ == "__main__":
    unittest.main()
