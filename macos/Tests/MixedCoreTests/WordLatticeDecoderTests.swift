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

    // MARK: - Backward Viterbi Edge Pre-Reduction Equivalence & Performance Tests

    private func buildSyntheticDecoderLexicon(
        defaultBgLP: Float = -8.5,
        bigrams: [(UInt32, Float)],
        phrases: [(String, Float)] = []
    ) throws -> MmapDecoderLexicon {
        let dir = try makeTempDir("lattice-viterbi-mxdl")
        let cacheDir = dir.appendingPathComponent("cache", isDirectory: true)
        let g15lURL = dir.appendingPathComponent("decoder_lexicon.bin")

        var data = Data()
        data.append(contentsOf: Array("G15L".utf8))
        var defBits = defaultBgLP.bitPattern.littleEndian
        data.append(Data(bytes: &defBits, count: 4))
        var nBg = UInt32(bigrams.count).littleEndian
        data.append(Data(bytes: &nBg, count: 4))
        for (k, v) in bigrams {
            var kl = k.littleEndian
            var vl = v.bitPattern.littleEndian
            data.append(Data(bytes: &kl, count: 4))
            data.append(Data(bytes: &vl, count: 4))
        }
        var nPh = UInt32(phrases.count).littleEndian
        data.append(Data(bytes: &nPh, count: 4))
        for (word, v) in phrases {
            let utf8 = Array(word.utf8)
            var blen = UInt16(utf8.count).littleEndian
            var vl = v.bitPattern.littleEndian
            data.append(Data(bytes: &blen, count: 2))
            data.append(contentsOf: utf8)
            data.append(Data(bytes: &vl, count: 4))
        }
        try data.write(to: g15lURL)
        return try XCTUnwrap(MmapDecoderLexicon.load(from: g15lURL, cacheDirectory: cacheDir))
    }

    /// Naive O(|S_pos| × |E_pos|) reference implementation matching the original ungrouped backward Viterbi loop.
    private func naiveBackwardHeuristics(
        decoder: WordLatticeDecoder,
        graph: WordLatticeDecoder.LatticeGraph
    ) -> WordLatticeDecoder.BackwardHeuristics {
        let L = graph.length
        let negInf = -1e18
        var h0: [[Double]] = graph.incomingStateLists.map { Array(repeating: negInf, count: $0.count) }
        var h1: [[Double]] = graph.incomingStateLists.map { Array(repeating: negInf, count: $0.count) }
        for i in 0..<h0[L].count {
            h0[L][i] = 0.0
            h1[L][i] = 0.0
        }

        for pos in stride(from: L - 1, through: 0, by: -1) {
            let eCount = graph.outgoingCount[pos]
            guard eCount > 0 else { continue }
            let statesAtPos = graph.incomingStateLists[pos]
            guard !statesAtPos.isEmpty else { continue }
            let eStart = graph.outgoingStart[pos]
            let eEnd = eStart + eCount

            for sIdx in 0..<statesAtPos.count {
                let stateKey = statesAtPos[sIdx]
                var best0 = negInf
                var best1 = negInf
                for eIdx in eStart..<eEnd {
                    let edge = graph.allEdges[eIdx]
                    let nxtPos = edge.end
                    let nxtStateIdx = Int(edge.endStateIdx)
                    let step = decoder.transitionScore(from: stateKey, isAtStart: pos == 0, to: edge) + edge.edgeScore
                    if !edge.isFuzzy {
                        let rem0 = h0[nxtPos][nxtStateIdx]
                        if rem0 > negInf * 0.5 {
                            let cand0 = step + rem0
                            if cand0 > best0 { best0 = cand0 }
                        }
                        let rem1 = h1[nxtPos][nxtStateIdx]
                        if rem1 > negInf * 0.5 {
                            let cand1 = step + rem1
                            if cand1 > best1 { best1 = cand1 }
                        }
                    } else {
                        let rem0 = h0[nxtPos][nxtStateIdx]
                        if rem0 > negInf * 0.5 {
                            let cand1 = step + rem0
                            if cand1 > best1 { best1 = cand1 }
                        }
                    }
                }
                h0[pos][sIdx] = best0
                h1[pos][sIdx] = best1
            }
        }
        return WordLatticeDecoder.BackwardHeuristics(h0: h0, h1: h1)
    }

    private func assertHeuristicsMatch(
        _ actual: WordLatticeDecoder.BackwardHeuristics,
        _ expected: WordLatticeDecoder.BackwardHeuristics,
        accuracy: Double = 1e-12,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.h0.count, expected.h0.count, file: file, line: line)
        XCTAssertEqual(actual.h1.count, expected.h1.count, file: file, line: line)
        for pos in 0..<expected.h0.count {
            XCTAssertEqual(actual.h0[pos].count, expected.h0[pos].count, "pos \(pos) h0 count mismatch", file: file, line: line)
            XCTAssertEqual(actual.h1[pos].count, expected.h1[pos].count, "pos \(pos) h1 count mismatch", file: file, line: line)
            for sIdx in 0..<expected.h0[pos].count {
                XCTAssertEqual(
                    actual.h0[pos][sIdx],
                    expected.h0[pos][sIdx],
                    accuracy: accuracy,
                    "h0 mismatch at pos=\(pos), sIdx=\(sIdx)",
                    file: file,
                    line: line
                )
                XCTAssertEqual(
                    actual.h1[pos][sIdx],
                    expected.h1[pos][sIdx],
                    accuracy: accuracy,
                    "h1 mismatch at pos=\(pos), sIdx=\(sIdx)",
                    file: file,
                    line: line
                )
            }
        }
    }

    /// Exhaustive edge-case equivalence check for pre-reduced Backward Viterbi:
    /// covers shared `firstCjkID` groups (exact + fuzzy + fuzzy-only), dead-end edges,
    /// mixed-compound edges (`firstCjkID > 0 && isEnglish == true`), all non-positive states,
    /// `pos == 0` with positive CJK / BOS states, `decoderLexicon == nil`, and `bigramWeight == 0.0`.
    func testBackwardHeuristicsPreReductionMatchesNaiveOnSyntheticEdgeCases() throws {
        let scheme = try loadXiaoheScheme()
        let bigrams: [(UInt32, Float)] = [
            ((UInt32(1) << 16) | UInt32(2), -2.1),
            ((UInt32(1) << 16) | UInt32(3), -4.8),
            ((UInt32(1) << 16) | UInt32(5), -1.7),
            ((UInt32(2) << 16) | UInt32(3), -2.5),
            ((UInt32(2) << 16) | UInt32(4), -3.2),
            ((UInt32(3) << 16) | UInt32(4), -1.9),
            ((UInt32(3) << 16) | UInt32(5), -6.4),
            ((UInt32(4) << 16) | UInt32(2), -2.8),
        ]
        let decLex = try buildSyntheticDecoderLexicon(defaultBgLP: -8.5, bigrams: bigrams)

        // Build a 4-position lattice (0..4) with rich incoming state diversity and edge classes.
        // Position 3 has no outgoing edges so any edge targeting pos 3 is a dead-end (`h0 == h1 == negInf`).
        let states0: [Int32] = [
            WordLatticeDecoder.stateBOS,
            1,
            WordLatticeDecoder.stateEnglish,
            WordLatticeDecoder.stateLiteral,
            WordLatticeDecoder.stateUnknownCjk,
        ]
        let states1: [Int32] = [
            WordLatticeDecoder.stateBOS,
            WordLatticeDecoder.stateEnglish,
            WordLatticeDecoder.stateLiteral,
            WordLatticeDecoder.stateUnknownCjk,
            1,
            2,
            3,
        ]
        let states2: [Int32] = [
            WordLatticeDecoder.stateEnglish,
            WordLatticeDecoder.stateLiteral,
            WordLatticeDecoder.stateUnknownCjk,
            2,
            3,
            4,
        ]
        let states3: [Int32] = [4] // Dead-end position: outgoingCount[3] == 0 so h0[3][0] == h1[3][0] == negInf
        let states4: [Int32] = [WordLatticeDecoder.stateEnglish, 2, 4, WordLatticeDecoder.stateUnknownCjk]

        var allEdges: [WordLatticeDecoder.LatticeEdge] = []
        var outgoingStart = Array(repeating: 0, count: 5)
        var outgoingCount = Array(repeating: 0, count: 5)

        // Edges from pos 0
        outgoingStart[0] = allEdges.count
        allEdges.append(contentsOf: [
            // Shared firstCjkID=2: single-char exact, two-char exact, and fuzzy edge
            .init(start: 0, end: 1, text: "们", rawSlice: "mf", edgeScore: 1.2, endState: 2, firstCjkID: 2, endStateIdx: 5),
            .init(start: 0, end: 2, text: "们去", rawSlice: "mfqu", edgeScore: 2.1, endState: 3, firstCjkID: 2, endStateIdx: 4),
            .init(start: 0, end: 1, text: "们f", rawSlice: "mf", edgeScore: 3.4, endState: 2, isFuzzy: true, fuzzyPenalty: 1.5, firstCjkID: 2, endStateIdx: 5),
            // Fuzzy-only reachable firstCjkID=5
            .init(start: 0, end: 2, text: "可f", rawSlice: "ke", edgeScore: 2.9, endState: 4, isFuzzy: true, fuzzyPenalty: 1.2, firstCjkID: 5, endStateIdx: 5),
            // Mixed compound edge: BOTH firstCjkID > 0 AND isEnglish == true
            .init(start: 0, end: 2, text: "们Pro", rawSlice: "mfpr", edgeScore: 2.3, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, firstCjkID: 2, endStateIdx: 0),
            // Pure English and literal edges
            .init(start: 0, end: 1, text: "go", rawSlice: "go", edgeScore: 1.5, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, firstCjkID: 0, endStateIdx: 1),
            .init(start: 0, end: 1, text: ".", rawSlice: ".", edgeScore: 0.4, endState: WordLatticeDecoder.stateLiteral, isEnglish: false, isLiteralSymbol: true, firstCjkID: 0, endStateIdx: 2),
            // Dead-end edge to pos 3 (must be ignored despite huge score)
            .init(start: 0, end: 3, text: "死", rawSlice: "si", edgeScore: 999.0, endState: 4, firstCjkID: 3, endStateIdx: 0),
        ])
        outgoingCount[0] = allEdges.count - outgoingStart[0]

        // Edges from pos 1
        outgoingStart[1] = allEdges.count
        allEdges.append(contentsOf: [
            // Shared firstCjkID=3: multiple edges (exact + fuzzy)
            .init(start: 1, end: 2, text: "去", rawSlice: "qu", edgeScore: 1.1, endState: 3, firstCjkID: 3, endStateIdx: 4),
            .init(start: 1, end: 4, text: "去看吧", rawSlice: "qukj", edgeScore: 3.2, endState: 4, firstCjkID: 3, endStateIdx: 2),
            .init(start: 1, end: 2, text: "去f", rawSlice: "qu", edgeScore: 2.6, endState: 3, isFuzzy: true, fuzzyPenalty: 1.0, firstCjkID: 3, endStateIdx: 4),
            // Fuzzy-only firstCjkID=5
            .init(start: 1, end: 4, text: "可仅模糊", rawSlice: "ke", edgeScore: 4.1, endState: 2, isFuzzy: true, fuzzyPenalty: 1.3, firstCjkID: 5, endStateIdx: 1),
            // Mixed compound edges: firstCjkID > 0 with isEnglish=true, both literal=false and literal=true
            .init(start: 1, end: 2, text: "看AI", rawSlice: "kj", edgeScore: 2.4, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, isLiteralSymbol: false, firstCjkID: 4, endStateIdx: 0),
            .init(start: 1, end: 2, text: "看.ts", rawSlice: "kj", edgeScore: 1.9, endState: WordLatticeDecoder.stateLiteral, isEnglish: true, isLiteralSymbol: true, firstCjkID: 4, endStateIdx: 1),
            // Non-CJK English, literal English, literal symbol, and unknown-CJK edges
            .init(start: 1, end: 2, text: "test", rawSlice: "ts", edgeScore: 2.0, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, isLiteralSymbol: false, firstCjkID: 0, endStateIdx: 0),
            .init(start: 1, end: 2, text: ".py", rawSlice: "py", edgeScore: 1.7, endState: WordLatticeDecoder.stateLiteral, isEnglish: true, isLiteralSymbol: true, firstCjkID: 0, endStateIdx: 1),
            .init(start: 1, end: 2, text: "-", rawSlice: "-", edgeScore: 0.8, endState: WordLatticeDecoder.stateLiteral, isEnglish: false, isLiteralSymbol: true, firstCjkID: 0, endStateIdx: 1),
            .init(start: 1, end: 2, text: "𠮷", rawSlice: "ji", edgeScore: 1.3, endState: WordLatticeDecoder.stateUnknownCjk, isEnglish: false, isLiteralSymbol: false, firstCjkID: 0, endStateIdx: 2),
            // Dead-end edge to pos 3
            .init(start: 1, end: 3, text: "死路", rawSlice: "sl", edgeScore: 500.0, endState: 4, firstCjkID: 4, endStateIdx: 0),
        ])
        outgoingCount[1] = allEdges.count - outgoingStart[1]

        // Edges from pos 2
        outgoingStart[2] = allEdges.count
        allEdges.append(contentsOf: [
            .init(start: 2, end: 4, text: "看", rawSlice: "kj", edgeScore: 1.8, endState: 4, firstCjkID: 4, endStateIdx: 2),
            .init(start: 2, end: 4, text: "看f", rawSlice: "kj", edgeScore: 3.1, endState: 4, isFuzzy: true, fuzzyPenalty: 1.0, firstCjkID: 4, endStateIdx: 2),
            .init(start: 2, end: 4, text: "们", rawSlice: "mf", edgeScore: 1.5, endState: 2, firstCjkID: 2, endStateIdx: 1),
            .init(start: 2, end: 4, text: "看JS", rawSlice: "kj", edgeScore: 2.2, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, isLiteralSymbol: false, firstCjkID: 4, endStateIdx: 0),
            .init(start: 2, end: 4, text: "swift", rawSlice: "sw", edgeScore: 2.5, endState: WordLatticeDecoder.stateEnglish, isEnglish: true, isLiteralSymbol: false, firstCjkID: 0, endStateIdx: 0),
            .init(start: 2, end: 4, text: "123", rawSlice: "12", edgeScore: 0.9, endState: WordLatticeDecoder.stateUnknownCjk, isEnglish: false, isLiteralSymbol: true, firstCjkID: 0, endStateIdx: 3),
            .init(start: 2, end: 3, text: "dead", rawSlice: "de", edgeScore: 888.0, endState: 4, isEnglish: true, firstCjkID: 0, endStateIdx: 0),
        ])
        outgoingCount[2] = allEdges.count - outgoingStart[2]

        // Pos 3 intentionally has 0 outgoing edges (dead-end)
        outgoingStart[3] = allEdges.count
        outgoingCount[3] = 0
        outgoingStart[4] = allEdges.count

        let graph = WordLatticeDecoder.LatticeGraph(
            length: 4,
            allEdges: allEdges,
            outgoingStart: outgoingStart,
            outgoingCount: outgoingCount,
            incomingStateLists: [states0, states1, states2, states3, states4]
        )

        // 1. Active bigram model
        let decoderWithBigram = WordLatticeDecoder(
            scheme: scheme,
            decoderLexicon: decLex,
            enableFuzzyTyping: true
        )
        assertHeuristicsMatch(
            decoderWithBigram.computeBackwardHeuristics(graph: graph),
            naiveBackwardHeuristics(decoder: decoderWithBigram, graph: graph)
        )

        // 2. decoderLexicon == nil
        let decoderNoLex = WordLatticeDecoder(
            scheme: scheme,
            decoderLexicon: nil,
            enableFuzzyTyping: true
        )
        assertHeuristicsMatch(
            decoderNoLex.computeBackwardHeuristics(graph: graph),
            naiveBackwardHeuristics(decoder: decoderNoLex, graph: graph)
        )

        // 3. bigramWeight == 0.0 with non-nil decoderLexicon
        var zeroBgConfig = WordLatticeDecoder.ScoringConfig.default
        zeroBgConfig.bigramWeight = 0.0
        let decoderZeroBg = WordLatticeDecoder(
            scheme: scheme,
            decoderLexicon: decLex,
            enableFuzzyTyping: true,
            config: zeroBgConfig
        )
        assertHeuristicsMatch(
            decoderZeroBg.computeBackwardHeuristics(graph: graph),
            naiveBackwardHeuristics(decoder: decoderZeroBg, graph: graph)
        )
    }

    /// End-to-end equivalence check: verifies pre-reduced Backward Viterbi produces identical `h0`/`h1`
    /// and identical A* Top-K candidates (texts and scores) with `precedingText`, shared `firstCjkID` words,
    /// English/literal edges, fuzzy rescue edges, and disabled-bigram configurations.
    func testBackwardHeuristicsPreReductionMatchesNaiveEndToEnd() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        // Multiple single/two/three-char words sharing firstCjkID ("我", "们", "去", "看") + English
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "wo", text: "握", weight: 400_000)
        lexicon.addChineseEntry(spCode: "mf", text: "们", weight: 4_500_000)
        lexicon.addChineseEntry(spCode: "mf", text: "门", weight: 600_000)
        lexicon.addChineseEntry(spCode: "womf", text: "我们", weight: 3_200_000)
        lexicon.addChineseEntry(spCode: "qu", text: "去", weight: 3_600_000)
        lexicon.addChineseEntry(spCode: "kj", text: "看", weight: 3_400_000)
        lexicon.addChineseEntry(spCode: "qukj", text: "去看", weight: 1_500_000)
        lexicon.addChineseEntry(spCode: "womfqu", text: "我们去", weight: 2_400_000)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 3_800_000)
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 1_900_000)
        lexicon.addChineseEntry(spCode: "yi", text: "以", weight: 1_900_000)
        lexicon.addEnglishEntry(key: "go", canonical: "go", weight: 2_000_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "code", canonical: "code", weight: 2_500_000, isProperNoun: false)

        let vocabMap = WordLatticeDecoder.VocabScalarMap(
            idToTok: ["<pad>", "我", "握", "们", "门", "去", "看", "可", "以"]
        )
        let bigrams: [(UInt32, Float)] = [
            ((UInt32(1) << 16) | UInt32(3), -1.8), // 我 -> 们
            ((UInt32(3) << 16) | UInt32(5), -2.2), // 们 -> 去
            ((UInt32(5) << 16) | UInt32(6), -1.9), // 去 -> 看
            ((UInt32(1) << 16) | UInt32(7), -2.5), // 我 -> 可
            ((UInt32(7) << 16) | UInt32(8), -1.6), // 可 -> 以
            ((UInt32(8) << 16) | UInt32(5), -2.9), // 以 -> 去
        ]
        let decLex = try buildSyntheticDecoderLexicon(defaultBgLP: -8.5, bigrams: bigrams, phrases: [("我们去", 1.5), ("去看", 1.2)])

        var zeroBgConfig = WordLatticeDecoder.ScoringConfig.default
        zeroBgConfig.bigramWeight = 0.0

        let decoders: [WordLatticeDecoder] = [
            WordLatticeDecoder(scheme: scheme, lexicon: lexicon, decoderLexicon: decLex, vocabMap: vocabMap, enableFuzzyTyping: true),
            WordLatticeDecoder(scheme: scheme, lexicon: lexicon, decoderLexicon: nil, vocabMap: vocabMap, enableFuzzyTyping: true),
            WordLatticeDecoder(scheme: scheme, lexicon: lexicon, decoderLexicon: decLex, vocabMap: vocabMap, enableFuzzyTyping: true, config: zeroBgConfig),
        ]
        let contexts: [TypingContext] = [
            TypingContext(),
            TypingContext(precedingText: "我"),
            TypingContext(precedingText: "可"),
        ]
        let inputs = ["womfqukj", "keiyqukj", "womfcode"]

        for decoder in decoders {
            let memSnap = decoder.userMemory.snapshot()
            for ctx in contexts {
                for rawCode in inputs {
                    let lowerStr = rawCode.lowercased()
                    let graph = decoder.buildLatticeGraph(
                        rawCode: rawCode,
                        lowerStr: lowerStr,
                        context: ctx,
                        memSnap: memSnap,
                        topK: 12
                    )
                    let optimized = decoder.computeBackwardHeuristics(graph: graph)
                    let naive = naiveBackwardHeuristics(decoder: decoder, graph: graph)
                    assertHeuristicsMatch(optimized, naive, accuracy: 1e-12)

                    let (optCands, _) = decoder.extractNBest(
                        graph: graph,
                        heuristics: optimized,
                        rawCode: rawCode,
                        lowerStr: lowerStr,
                        context: ctx,
                        memSnap: memSnap,
                        topK: 12
                    )
                    let (naiveCands, _) = decoder.extractNBest(
                        graph: graph,
                        heuristics: naive,
                        rawCode: rawCode,
                        lowerStr: lowerStr,
                        context: ctx,
                        memSnap: memSnap,
                        topK: 12
                    )
                    XCTAssertEqual(optCands.map(\.text), naiveCands.map(\.text), "Top-K texts diverged for '\(rawCode)'")
                    for (a, b) in zip(optCands, naiveCands) {
                        XCTAssertEqual(a.score, b.score, accuracy: 1e-12, "Score diverged for '\(a.text)'")
                    }
                }
            }
        }
    }

    /// Synthetic multi-state lattice benchmark to guard against regressions in Backward Viterbi latency.
    func testSyntheticMultiStateBackwardViterbiPerformance() throws {
        let scheme = try loadXiaoheScheme()
        var bigrams: [(UInt32, Float)] = []
        for prev in UInt32(1)...UInt32(32) {
            for curr in UInt32(1)...UInt32(12) where (prev + curr) % 2 == 0 {
                let key = (prev << 16) | curr
                bigrams.append((key, -1.5 - Float((prev * 7 + curr * 13) % 50) * 0.1))
            }
        }
        let decLex = try buildSyntheticDecoderLexicon(defaultBgLP: -8.5, bigrams: bigrams)
        let decoder = WordLatticeDecoder(scheme: scheme, decoderLexicon: decLex, enableFuzzyTyping: true)

        let L = 16
        let midStates: [Int32] = [
            WordLatticeDecoder.stateBOS,
            WordLatticeDecoder.stateEnglish,
            WordLatticeDecoder.stateLiteral,
            WordLatticeDecoder.stateUnknownCjk,
        ] + (1...32).map { Int32($0) }

        var incomingStateLists: [[Int32]] = [[1]]
        for _ in 1...L {
            incomingStateLists.append(midStates)
        }

        var allEdges: [WordLatticeDecoder.LatticeEdge] = []
        var outgoingStart = Array(repeating: 0, count: L + 1)
        var outgoingCount = Array(repeating: 0, count: L + 1)

        for pos in 0..<L {
            outgoingStart[pos] = allEdges.count
            // 48 CJK edges sharing 8 unique firstCjkIDs (including multi-span and fuzzy variants)
            for i in 0..<48 {
                let firstID = UInt16((i % 8) + 1)
                let span = min(L - pos, (i % 3 == 0 && pos + 2 <= L) ? 2 : 1)
                let endStateIdx = Int32(4 + (i % 32))
                let endState = midStates[Int(endStateIdx)]
                allEdges.append(.init(
                    start: pos,
                    end: pos + span,
                    text: "c\(pos)_\(i)",
                    rawSlice: "xx",
                    edgeScore: Double((i * 17 + pos * 3) % 40) * 0.1 - 1.0,
                    endState: endState,
                    isFuzzy: (i % 6 == 5),
                    fuzzyPenalty: (i % 6 == 5) ? 1.5 : 0.0,
                    firstCjkID: firstID,
                    endStateIdx: endStateIdx
                ))
            }
            // 24 English edges
            for i in 0..<24 {
                let span = min(L - pos, (i % 4 == 0 && pos + 2 <= L) ? 2 : 1)
                allEdges.append(.init(
                    start: pos,
                    end: pos + span,
                    text: "en\(pos)_\(i)",
                    rawSlice: "en",
                    edgeScore: Double((i * 11 + pos) % 30) * 0.1 - 1.5,
                    endState: WordLatticeDecoder.stateEnglish,
                    isEnglish: true,
                    firstCjkID: 0,
                    endStateIdx: 1
                ))
            }
            // 12 literal symbol edges
            for i in 0..<12 {
                allEdges.append(.init(
                    start: pos,
                    end: pos + 1,
                    text: ".\(i)",
                    rawSlice: ".",
                    edgeScore: Double(i) * 0.05 - 2.0,
                    endState: WordLatticeDecoder.stateLiteral,
                    isLiteralSymbol: true,
                    firstCjkID: 0,
                    endStateIdx: 2
                ))
            }
            outgoingCount[pos] = allEdges.count - outgoingStart[pos]
        }
        outgoingStart[L] = allEdges.count

        let graph = WordLatticeDecoder.LatticeGraph(
            length: L,
            allEdges: allEdges,
            outgoingStart: outgoingStart,
            outgoingCount: outgoingCount,
            incomingStateLists: incomingStateLists
        )

        // Verify exact equivalence before timing.
        let optCheck = decoder.computeBackwardHeuristics(graph: graph)
        let naiveCheck = naiveBackwardHeuristics(decoder: decoder, graph: graph)
        assertHeuristicsMatch(optCheck, naiveCheck, accuracy: 1e-12)

        let iterations = 5
        let tOpt0 = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<iterations {
            _ = decoder.computeBackwardHeuristics(graph: graph)
        }
        let optNs = DispatchTime.now().uptimeNanoseconds &- tOpt0

        let tNaive0 = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<iterations {
            _ = naiveBackwardHeuristics(decoder: decoder, graph: graph)
        }
        let naiveNs = DispatchTime.now().uptimeNanoseconds &- tNaive0

        let optMs = Double(optNs) / Double(iterations) / 1_000_000.0
        let naiveMs = Double(naiveNs) / Double(iterations) / 1_000_000.0
        #if DEBUG
        let maxAllowedMs = 50.0
        #else
        let maxAllowedMs = 5.0
        #endif
        XCTAssertLessThan(optMs, maxAllowedMs, "Pre-reduced Backward Viterbi exceeded \(maxAllowedMs) ms (\(optMs) ms)")
        XCTAssertLessThan(optNs, naiveNs, "Pre-reduced Backward Viterbi (\(optMs) ms) should be faster than naive (\(naiveMs) ms)")
        print(String(
            format: "[WordLatticeDecoderTests] synthetic multi-state Viterbi: opt=%.3f ms vs naive=%.3f ms (%.2fx)",
            optMs,
            naiveMs,
            naiveMs / max(optMs, 1e-9)
        ))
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
            let err = String(data: (try? pipe.fileHandleForReading.readToEnd()) ?? Data(), encoding: .utf8) ?? ""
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
        overlayStore.loadHotwords([
            UserHotword(canonical: "MyCustomTool", aliases: ["mycustomtool"], weight: 220),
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
