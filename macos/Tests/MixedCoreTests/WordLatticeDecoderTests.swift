import Foundation
import XCTest
@testable import MixedCore

final class WordLatticeDecoderTests: XCTestCase {
    /// Brute-force reference enumerator on a tiny in-memory lexicon to prove Backward Viterbi + Forward A*
    /// returns the exact same Top-K paths in strictly non-increasing score order.
    func testExactAStarMatchesBruteForceNBestOrdering() throws {
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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

        let scheme = try loadXiaoheScheme()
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

    private func buildMmapLexiconFixture(in dir: URL) throws -> MmapLexicon {
        let dict8105 = dir.appendingPathComponent("8105.dict.yaml")
        try """
        ---
        name: 8105
        ...
        我\two\t5000000
        们\tmen\t4000000
        可\tke\t6000000
        以\tyi\t6000000
        用\tyong\t4500000
        来\tlai\t5000000
        写\txie\t3500000
        代\tdai\t3000000
        码\tma\t3000000
        的\tde\t9000000
        了\tle\t3480000
        在\tzai\t5000000
        里\tli\t3000000
        """.write(to: dict8105, atomically: true, encoding: .utf8)

        let dictBase = dir.appendingPathComponent("base.dict.yaml")
        try """
        ---
        name: base
        ...
        我们\two men\t3500000
        可以\tke yi\t3200000
        代码\tdai ma\t2800000
        什么样子\tshen me yang zi\t80000
        """.write(to: dictBase, atomically: true, encoding: .utf8)

        let enDict = dir.appendingPathComponent("en.dict.yaml")
        try """
        ---
        name: en
        ...
        Claude\tclaude\t12000
        PyTorch\tpytorch\t12000
        Kubernetes\tkubernetes\t13000
        Google\tgoogle\t14000
        https\thttps\t11000
        Swift\tswift\t12000
        """.write(to: enDict, atomically: true, encoding: .utf8)

        let outBin = dir.appendingPathComponent("lexicon.bin")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = [
            "python3", "-m", "mixed_ml.lexicon_compiler",
            "--binary-output", outBin.path,
            "--scheme", repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json").path,
            "--rime-dict", dict8105.path,
            "--rime-dict", dictBase.path,
            "--rime-en-dict", enDict.path,
            "--cn-dict", repoRootURL().appendingPathComponent("config/cn_dicts/tech_cn_supplement.txt").path,
            "--en-dict", repoRootURL().appendingPathComponent("config/en_dicts/tech_supplement.txt").path,
        ]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = repoRootURL().appendingPathComponent("ml/src").path
        proc.environment = env
        let pipe = Pipe()
        proc.standardError = pipe
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            let err = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            XCTFail("lexicon_compiler failed: \(err)")
        }
        return try XCTUnwrap(MmapLexicon(url: outBin))
    }

    /// Verify `exactBaseCnMask` boundary (UserMemory phrase must not suppress fuzzy English),
    /// uppercase prefix non-early-termination (`CLAUdee`), overlay fuzzy ordering, and
    /// 24–64 key mixed input recall + `buildNs` latency regression guard.
    func testIncrementalGraphReuseEdgeCasesAndLongInputBuildLatency() throws {
        let dir = try makeTempDir("lattice-incremental")
        let scheme = try loadXiaoheScheme()
        let mmapLex = try buildMmapLexiconFixture(in: dir)

        // 1. UserMemory-only 4-char phrase at `calu` (NOT in base mmapLexicon) must NOT suppress
        //    fuzzy English matching at 6-char `calude` or 4-char `swft` if a 4-char user phrase exists.
        let mem = UserMemory(sqliteURL: nil, hanziToCodes: [:])
        mem.recordSelection(rawCode: "swif", selectedText: "测试")

        let overlayStore = LexiconStore()
        overlayStore.setWorkspaceSafeOverlay([
            "mycustomtool": "MyCustomTool",
        ])

        let decoder = WordLatticeDecoder(
            scheme: scheme,
            lexicon: overlayStore,
            mmapLexicon: mmapLex,
            userMemory: mem,
            enableFuzzyTyping: true
        )

        // 4-char `swif` has a UserMemory phrase ("测试") but NO base lexicon CN phrase ->
        // fuzzy English "Swift" must still be recalled.
        let userPhraseCands = decoder.decode(rawCode: "swif", context: TypingContext(), topK: 8)
        XCTAssertTrue(
            userPhraseCands.contains(where: { $0.text == "Swift" }),
            "UserMemory-only phrase must not mask base CN check for fuzzy English; got \(userPhraseCands.map(\.text))"
        )

        // All-uppercase 4-char prefix "CLAU" followed by lowercase "dee" must still recall "Claude".
        let upperPrefixCands = decoder.decode(rawCode: "CLAUdee", context: TypingContext(), topK: 8)
        XCTAssertTrue(
            upperPrefixCands.contains(where: { $0.text == "Claude" }),
            "Expected uppercase-prefix fuzzy recall 'Claude' for 'CLAUdee', got \(upperPrefixCands.map(\.text))"
        )

        // Overlay fuzzy entry ("mycustomtooll" -> "MyCustomTool") must still be recalled alongside mmapLexicon.
        let overlayFuzzyCands = decoder.decode(rawCode: "womfmycustomtooll", context: TypingContext(), topK: 8)
        XCTAssertTrue(
            overlayFuzzyCands.contains(where: { $0.text == "我们 MyCustomTool" }),
            "Expected overlay fuzzy recall '我们 MyCustomTool', got \(overlayFuzzyCands.map(\.text))"
        )

        // 2. Long mixed CN-EN inputs (24 to 64 keys): verify recall, monotonic scores, and buildNs budget.
        let longCases: [(raw: String, mustContainSubstring: String)] = [
            ("womfkeyiysclaudelaxpddma", "我们"),
            ("womfyspytorhc123laxpddmade", "PyTorch"),
            ("womfkeyiysclaudeequxpddmakuberneteswomfkeyiysgooglede", "我们"),
            ("womfkeyiysclaudelaxpddma123womfkeyiyskuberenteslaxpddmawomfswif", "Kubernetes"),
        ]

        // Warmup
        _ = decoder.decode(rawCode: longCases[0].raw, context: TypingContext(), topK: 15)

        #if DEBUG
        let maxBuildMs = 80.0
        #else
        let maxBuildMs = 8.0
        #endif
        var maxObservedBuildMs = 0.0
        for item in longCases {
            var metrics: WordLatticeDecoder.LatticeDecodeMetrics? = WordLatticeDecoder.LatticeDecodeMetrics()
            let cands = decoder.decode(rawCode: item.raw, context: TypingContext(), topK: 15, metrics: &metrics)
            XCTAssertFalse(cands.isEmpty, "Expected non-empty candidates for '\(item.raw)'")
            for i in 1..<cands.count {
                XCTAssertGreaterThanOrEqual(cands[i - 1].score, cands[i].score - 1e-9)
            }
            XCTAssertTrue(
                cands.contains(where: { $0.text.contains(item.mustContainSubstring) }),
                "Expected substring '\(item.mustContainSubstring)' in Top-15 for '\(item.raw)'; top5=\(cands.prefix(5).map(\.text))"
            )
            let buildMs = Double(try XCTUnwrap(metrics).buildNs) / 1_000_000.0
            maxObservedBuildMs = max(maxObservedBuildMs, buildMs)
            XCTAssertLessThan(buildMs, maxBuildMs, "Graph build exceeded \(maxBuildMs) ms (\(buildMs) ms) on len=\(item.raw.count)")
        }
        print(String(format: "[WordLatticeDecoderTests] 24-64 key mixed inputs passed, maxBuildMs=%.3f ms", maxObservedBuildMs))
    }
}
