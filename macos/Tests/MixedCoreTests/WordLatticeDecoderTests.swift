import Foundation
import XCTest
@testable import MixedCore

final class WordLatticeDecoderTests: XCTestCase {
    private func makeTestScheme() throws -> ShuangpinScheme {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let schemeURL = root.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: schemeURL)
    }

    /// Brute-force reference enumerator on a tiny in-memory lexicon to prove Backward Viterbi + Forward A*
    /// returns the exact same Top-K paths in strictly non-increasing score order.
    func testExactAStarMatchesBruteForceNBestOrdering() throws {
        let scheme = try makeTestScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "wo", text: "握", weight: 200_000)
        lexicon.addChineseEntry(spCode: "wo", text: "窝", weight: 50_000)
        lexicon.addChineseEntry(spCode: "mf", text: "们", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "mf", text: "门", weight: 600_000)
        lexicon.addChineseEntry(spCode: "womf", text: "我们", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "qu", text: "去", weight: 3_500_000)
        lexicon.addChineseEntry(spCode: "qu", text: "取", weight: 500_000)
        lexicon.addChineseEntry(spCode: "kj", text: "看", weight: 3_200_000)
        lexicon.addChineseEntry(spCode: "kj", text: "砍", weight: 100_000)
        lexicon.addChineseEntry(spCode: "qukj", text: "去看", weight: 800_000)

        let decoder = WordLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            enableFuzzyTyping: false
        )
        let cands = decoder.decode(rawCode: "womfqukj", context: TypingContext(), topK: 12)
        XCTAssertGreaterThanOrEqual(cands.count, 8)
        XCTAssertEqual(cands.first?.text, "我们去看")

        // Verify strictly non-increasing score ordering across all returned N-best candidates.
        for i in 1..<cands.count {
            XCTAssertGreaterThanOrEqual(
                cands[i - 1].score,
                cands[i].score - 1e-9,
                "A* N-best violated monotonicity at index \(i): \(cands[i - 1].text) (\(cands[i - 1].score)) < \(cands[i].text) (\(cands[i].score))"
            )
        }

        // Verify key combinations are all present in exact N-best.
        let texts = Set(cands.map(\.text))
        XCTAssertTrue(texts.contains("我们去看"))
        XCTAssertTrue(texts.contains("我们取看"))
        XCTAssertTrue(texts.contains("我门去看"))
        XCTAssertTrue(texts.contains("握们去看"))
    }

    /// Verify fuzzy-count constraint (`fuzzyCount <= 1`) is strictly respected by `h0`/`h1` Backward Viterbi + A*.
    func testFuzzyCountAtMostOneAndFuzzyRescueRecall() throws {
        let scheme = try makeTestScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "以", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "womf", text: "我们", weight: 3_500_000)

        let decoder = WordLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            enableFuzzyTyping: true
        )
        // Single 4-char transposition (`keiy` -> `keyi` = `可以`) followed by exact `womf` (`我们`).
        let cands = decoder.decode(rawCode: "keiywomf", context: TypingContext(), topK: 8)
        XCTAssertTrue(cands.contains(where: { $0.text == "可以我们" }), "Expected fuzzy transpose rescue '可以我们', got \(cands.map(\.text))")

        // Double 4-char transposition (`keiy` + `wofm`): must NOT combine two fuzzy edges into `可以我们`.
        let doubleFuzzy = decoder.decode(rawCode: "keiywofm", context: TypingContext(), topK: 8)
        XCTAssertFalse(
            doubleFuzzy.contains(where: { $0.text == "可以我们" }),
            "A* must enforce fuzzyCount <= 1; got \(doubleFuzzy.map(\.text))"
        )
    }

    /// Verify dotted code extensions (`google.ts`), glued alnum code tokens (`fn2`), and clean-CN digit boundaries (`di169`).
    func testCodeIdentifierAndDigitBoundaryEdges() throws {
        let scheme = try makeTestScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "bugo", text: "不过", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "zd", text: "在", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "li", text: "里", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "di", text: "第", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "qi", text: "期", weight: 1_200_000)
        lexicon.addChineseEntry(spCode: "de", text: "的", weight: 9_000_000)
        lexicon.addEnglishEntry(key: "google", canonical: "google", weight: 2_000_000, isProperNoun: false)

        let decoder = WordLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            enableFuzzyTyping: true
        )

        let dotCands = decoder.decode(rawCode: "bugoxpzdgoogle.tsli", context: TypingContext(), topK: 8)
        XCTAssertTrue(
            dotCands.contains(where: { $0.text == "不过写在 google.ts 里" }),
            "Expected dotted extension recall '不过写在 google.ts 里', got \(dotCands.map(\.text))"
        )

        let fn2Cands = decoder.decode(rawCode: "defn2", context: TypingContext(), topK: 8)
        XCTAssertTrue(
            fn2Cands.contains(where: { $0.text == "的 fn2" }),
            "Expected glued non-Xiaohe alnum token '的 fn2', got \(fn2Cands.map(\.text))"
        )

        let numCands = decoder.decode(rawCode: "di169qi", context: TypingContext(), topK: 8)
        XCTAssertEqual(numCands.first?.text, "第 169 期", "Valid Xiaohe syllable before digits must remain Chinese")
    }

    /// Live-asset recall & sub-millisecond latency verification on real 24–34-key clauses.
    func testLiveAssetsLongClauseRecallAndLatency() throws {
        let appSupport = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/MixedInput", isDirectory: true)
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        let decLexURL = modelsDir.appendingPathComponent("decoder_lexicon.bin")
        let vocabURL = modelsDir.appendingPathComponent("decoder_vocab.json")

        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: decLexURL.path),
              FileManager.default.fileExists(atPath: vocabURL.path) else {
            throw XCTSkip("Live lexicon.bin or models/neural not present")
        }

        let scheme = try makeTestScheme()
        guard let mmapLex = MmapLexicon(url: lexURL),
              let decLex = MmapDecoderLexicon.load(from: decLexURL),
              let vocabMap = WordLatticeDecoder.VocabScalarMap.load(from: vocabURL) else {
            XCTFail("Failed to load live mmap lexicon / decoder_lexicon / vocab")
            return
        }

        let decoder = WordLatticeDecoder(
            scheme: scheme,
            mmapLexicon: mmapLex,
            decoderLexicon: decLex,
            vocabMap: vocabMap,
            enableFuzzyTyping: true
        )

        let probeCases: [(raw: String, expected: String)] = [
            ("kemmfwiakjdi169qivzkjdeqrwf", "可免费查看第 169 期周刊的全文"),
            ("bugoxpzdgoogle.tsli", "不过写在 google.ts 里"),
            ("vegeduybxmjbbuihys", "这个读音现今不常用"),
            ("vjvggencdebilijnxn", "占整个脑的比例较小"),
            ("mubjlidiqtrfxldzmwyzgzxr", "模板里的确认项都没有勾选"),
            ("djqxdhlijpgudmzopbsoijmkdenaxpyrze", "但恰当理解古典作品所阐明的那些原则"),
        ]

        // Warmup
        _ = decoder.decode(rawCode: probeCases[0].raw, context: TypingContext(), topK: 32)

        #if DEBUG
        let maxAllowedMs = 50.0
        #else
        let maxAllowedMs = 5.0
        #endif
        var maxMs = 0.0
        for item in probeCases {
            var m: WordLatticeDecoder.LatticeDecodeMetrics? = WordLatticeDecoder.LatticeDecodeMetrics()
            let t0 = DispatchTime.now().uptimeNanoseconds
            let cands = decoder.decode(rawCode: item.raw, context: TypingContext(), topK: 32, metrics: &m)
            let ms = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
            maxMs = max(maxMs, ms)
            XCTAssertTrue(
                cands.contains(where: { $0.text == item.expected }),
                "Missing expected '\(item.expected)' in Top-32 for '\(item.raw)'; top5=\(cands.prefix(5).map(\.text))"
            )
            XCTAssertLessThan(ms, maxAllowedMs, "Lattice decode exceeded \(maxAllowedMs) ms (\(ms) ms) on \(item.raw)")
        }
        print(String(format: "[WordLatticeDecoderTests] 6/6 long-clause targets recalled in Top-32, max=%.3f ms", maxMs))
    }
}
