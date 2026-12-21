import Foundation
import XCTest
@testable import MixedCore

final class PrefixInterleaveOptimizationTests: XCTestCase {
    private struct CandidateSnapshot: Equatable {
        let text: String
        let consumedCodeLength: Int
        let scoreBits: UInt64

        init(_ cand: Candidate) {
            self.text = cand.text
            self.consumedCodeLength = cand.consumedCodeLength
            self.scoreBits = cand.score.bitPattern
        }
    }

    /// Exact pre-optimization baseline implementation of `LexiconFallbackDecoder.interleavePrefixCandidates`
    /// for 100% A/A deterministic parity verification.
    private func referenceInterleavePrefixCandidates(
        decoder: LexiconFallbackDecoder,
        lattice: WordLatticeDecoder,
        rawCode: String,
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        guard rawCode.count >= 3, limit > 0 else {
            return Array(fullSpanCandidates.prefix(limit))
        }
        let memSnap = decoder.userMemory.snapshot()
        let lower = rawCode.lowercased()
        let lowerBytes = Array(lower.utf8)
        let usesSpineLayout = rawCode.count >= LexiconFallbackDecoder.spineLayoutMinCodeLength
        let isLongSentence = rawCode.count >= LexiconFallbackDecoder.longSentenceMinCodeLength

        var out: [Candidate] = []
        if rawCode.count == 4 {
            let verified4 = Set(lattice.lookupChineseMerged(code: lower, memSnap: memSnap, limit: max(limit, 64)).map(\.text))
            var synthCount = 0
            let maxSynth = verified4.isEmpty ? 6 : 3
            for cand in fullSpanCandidates {
                if out.count >= 48 { break }
                let isVerified = verified4.contains(cand.text)
                    || (cand.segments.count == 1 && cand.segments[0].isEnglish)
                if isVerified {
                    out.append(cand)
                } else if synthCount < maxSynth {
                    out.append(cand)
                    synthCount += 1
                }
            }
            if out.isEmpty {
                out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
            }
        } else if rawCode.count == 3 {
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
        } else if !isLongSentence {
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, LexiconFallbackDecoder.maxFullSpanCandidatesMedium)))
        } else {
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, LexiconFallbackDecoder.maxFullSpanCandidatesLong)))
        }
        var seen = Set(out.map(\.text))

        if usesSpineLayout, let top1 = fullSpanCandidates.first {
            let expected = LexiconFallbackDecoder.expectedTop1SpinePrefixes(
                from: top1,
                rawCode: rawCode,
                formatter: decoder.formatter
            )
            let spineCount = expected.count
            for (idx, exp) in expected.enumerated() where seen.insert(exp.text).inserted {
                let k = spineCount - 1 - idx
                out.append(Candidate(
                    text: exp.text,
                    rawCode: rawCode,
                    score: top1.score - 2.0 - Double(spineCount - 1 - k) * 0.5,
                    source: top1.source,
                    segments: [DecodedSegment(rawSlice: String(rawCode.prefix(exp.consumedCodeLength)), text: exp.text, isEnglish: false)],
                    consumedCodeLength: exp.consumedCodeLength,
                    fuzzyPenalty: top1.fuzzyPenalty
                ))
                if out.count >= limit { return Array(out.prefix(limit)) }
            }
        }

        var altPrefixes: [Candidate] = []
        func appendAlt(text: String, score: Double, slice: String, consumed: Int, isEnglish: Bool, isProperNoun: Bool = false) {
            guard seen.insert(text).inserted else { return }
            altPrefixes.append(Candidate(
                text: text,
                rawCode: rawCode,
                score: score,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: slice, text: text, isEnglish: isEnglish, isProperNoun: isProperNoun)],
                consumedCodeLength: consumed
            ))
        }

        let maxPrefLen = min(rawCode.count - 1, usesSpineLayout ? 8 : 4)
        var plen = maxPrefLen - (maxPrefLen % 2)
        if plen >= rawCode.count { plen -= 2 }
        while plen >= 2 {
            let slice = String(lower.prefix(plen))
            let perLenLimit = (plen == 2) ? max(24, limit) : (plen == 4 ? 6 : 3)
            for entry in lattice.lookupChineseMerged(code: slice, memSnap: memSnap, limit: perLenLimit) {
                appendAlt(text: entry.text, score: entry.score, slice: slice, consumed: plen, isEnglish: false)
            }
            plen -= 2
        }

        let maxEnLen = min(rawCode.count - 1, 16)
        if let mmap = decoder.mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.stepEnglishTrie(bytes: buf, startingAt: 0, maxLength: maxEnLen, minLength: 2) { elen, hit in
                    let entry = mmap.entry(from: hit)
                    appendAlt(text: entry.text, score: entry.score, slice: String(rawCode.prefix(elen)), consumed: elen, isEnglish: true, isProperNoun: entry.isProperNoun)
                }
            }
        }
        if let overlay = decoder.lexicon?.englishOverlaySnapshot(), overlay.hasEntries {
            lowerBytes.withUnsafeBufferPointer { buf in
                for elen in stride(from: maxEnLen, through: 2, by: -1) {
                    for entry in overlay.lookupExact(lowerBytes: buf, start: 0, end: elen).prefix(1) {
                        appendAlt(text: entry.text, score: entry.score, slice: String(rawCode.prefix(elen)), consumed: elen, isEnglish: entry.isEnglish, isProperNoun: entry.isProperNoun)
                    }
                }
            }
        }

        if usesSpineLayout {
            altPrefixes.sort {
                if $0.score != $1.score { return $0.score > $1.score }
                return $0.consumedCodeLength > $1.consumedCodeLength
            }
        } else {
            altPrefixes.sort {
                if $0.consumedCodeLength != $1.consumedCodeLength { return $0.consumedCodeLength > $1.consumedCodeLength }
                return $0.score > $1.score
            }
        }

        let remaining = limit - out.count
        if remaining > 0 {
            out.append(contentsOf: altPrefixes.prefix(remaining))
        }
        return out
    }

    private func assertAAParity(
        decoder: LexiconFallbackDecoder,
        lattice: WordLatticeDecoder,
        rawCode: String,
        fullSpanCandidates: [Candidate],
        limits: [Int],
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        for limit in limits {
            let actual = decoder.interleavePrefixCandidates(
                rawCode: rawCode,
                context: TypingContext(),
                fullSpanCandidates: fullSpanCandidates,
                limit: limit
            ).map(CandidateSnapshot.init)
            let expected = referenceInterleavePrefixCandidates(
                decoder: decoder,
                lattice: lattice,
                rawCode: rawCode,
                fullSpanCandidates: fullSpanCandidates,
                limit: limit
            ).map(CandidateSnapshot.init)
            XCTAssertEqual(
                actual,
                expected,
                "A/A mismatch for rawCode='\(rawCode)' limit=\(limit)",
                file: file,
                line: line
            )
        }
    }

    private func buildRichFixture() throws -> (ShuangpinScheme, LexiconStore, UserMemory) {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()

        // Dense 2-key single characters for `ui`, `wo`, `ni`, `mf`, `qu`, `kj`
        let uiChars = ["是", "时", "事", "实", "十", "世", "市", "使", "师", "始", "示", "室", "试", "式", "视", "士", "氏", "适", "释", "食", "石", "史", "诗", "施", "湿", "狮", "拾", "矢", "屎", "逝"]
        for (i, ch) in uiChars.enumerated() {
            lexicon.addChineseEntry(spCode: "ui", text: ch, weight: 9_000_000 - i * 250_000)
        }
        let woChars = ["我", "握", "窝", "卧", "沃", "蜗", "斡", "涡", "喔", "挝", "倭", "偓", "幄", "渥", "肟", "踒"]
        for (i, ch) in woChars.enumerated() {
            lexicon.addChineseEntry(spCode: "wo", text: ch, weight: 8_000_000 - i * 400_000)
        }
        for (i, ch) in ["你", "尼", "泥", "逆", "拟", "匿", "腻", "妮", "霓", "倪"].enumerated() {
            lexicon.addChineseEntry(spCode: "ni", text: ch, weight: 5_000_000 - i * 300_000)
        }
        for (i, ch) in ["们", "门", "闷", "扪"].enumerated() {
            lexicon.addChineseEntry(spCode: "mf", text: ch, weight: 4_000_000 - i * 500_000)
        }
        for (i, ch) in ["去", "取", "区", "曲", "趣"].enumerated() {
            lexicon.addChineseEntry(spCode: "qu", text: ch, weight: 3_500_000 - i * 400_000)
        }
        for (i, ch) in ["看", "砍", "刊", "堪"].enumerated() {
            lexicon.addChineseEntry(spCode: "kj", text: ch, weight: 3_200_000 - i * 400_000)
        }

        // 4-key words
        let uijiWords = ["实际", "世纪", "时机", "识记", "史记", "市级", "事迹", "试剂", "诗集", "十几", "市集", "史迹"]
        for (i, w) in uijiWords.enumerated() {
            lexicon.addChineseEntry(spCode: "uiji", text: w, weight: 800_000 - i * 30_000)
        }
        lexicon.addChineseEntry(spCode: "womf", text: "我们", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "womf", text: "握门", weight: 200_000)
        lexicon.addChineseEntry(spCode: "womfqu", text: "我们去", weight: 1_500_000)
        lexicon.addChineseEntry(spCode: "womfqukj", text: "我们去看", weight: 1_200_000)

        // Hotwords with cross-length alias collisions
        lexicon.loadHotwords([
            UserHotword(canonical: "PyTorch", aliases: ["py", "pyt", "pytorch"], weight: 200),
            UserHotword(canonical: "Python", aliases: ["pyth", "python"], weight: 180),
            UserHotword(canonical: "Kubernetes", aliases: ["k8s", "kube", "kubernetes"], weight: 190),
        ])

        let mem = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        mem.recordSelection(rawCode: "uiji", selectedText: "实绩", timestamp: 2000)
        mem.recordSelection(rawCode: "ui", selectedText: "室", timestamp: 2001)
        mem.recordSelection(rawCode: "ui", selectedText: "试", timestamp: 2005)
        mem.recordSelection(rawCode: "ui", selectedText: "逝", timestamp: 2010) // low-ranked single char boosted
        mem.forgetSelection(rawCode: "ui", selectedText: "时", isBuiltIn: true, timestamp: 2015)

        return (scheme, lexicon, mem)
    }

    // MARK: - 1. A/A Parity Across 3-Key, 4-Key, 5–8-Key, >=9-Key & UserMemory

    func testAAParityAcrossKeyLengthsAndUserMemory() throws {
        let (scheme, lexicon, mem) = try buildRichFixture()
        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)
        let lattice = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)

        let limits = [1, 3, 5, 10, 24, 64, 210]

        // 3-key odd code
        let full3 = [
            Candidate(text: "拟议", rawCode: "niy", score: -2.0, source: .lexicon, segments: [DecodedSegment(rawSlice: "niy", text: "拟议", isEnglish: false)], consumedCodeLength: 3),
            Candidate(text: "你有", rawCode: "niy", score: -2.5, source: .lexicon, segments: [DecodedSegment(rawSlice: "niy", text: "你有", isEnglish: false)], consumedCodeLength: 3),
        ]
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: "niy", fullSpanCandidates: full3, limits: limits)

        // 4-key dense code with verified words, user-learned phrase, and synthetic splices
        var full4: [Candidate] = []
        for (i, w) in ["实际", "假词A", "实绩", "假词B", "世纪", "假词C", "假词D", "时机", "试剂"].enumerated() {
            full4.append(Candidate(
                text: w,
                rawCode: "uiji",
                score: -1.0 - Double(i) * 0.2,
                source: .neuralDecoder,
                segments: [DecodedSegment(rawSlice: "uiji", text: w, isEnglish: false)],
                consumedCodeLength: 4
            ))
        }
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: "uiji", fullSpanCandidates: full4, limits: limits)

        // 6-key medium phrase (5–8 keys spine layout)
        let full6 = [
            Candidate(text: "我们去", rawCode: "womfqu", score: -1.5, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqu", text: "我们去", isEnglish: false)], consumedCodeLength: 6),
            Candidate(text: "我们取", rawCode: "womfqu", score: -2.2, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqu", text: "我们取", isEnglish: false)], consumedCodeLength: 6),
            Candidate(text: "握门去", rawCode: "womfqu", score: -3.0, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqu", text: "握门去", isEnglish: false)], consumedCodeLength: 6),
            Candidate(text: "我门去", rawCode: "womfqu", score: -3.5, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqu", text: "我门去", isEnglish: false)], consumedCodeLength: 6),
        ]
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: "womfqu", fullSpanCandidates: full6, limits: limits)

        // 10-key long sentence (>=9 keys Apple sentence layout)
        let full10 = [
            Candidate(text: "我们去看你", rawCode: "womfqukjni", score: -1.8, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqukjni", text: "我们去看你", isEnglish: false)], consumedCodeLength: 10),
            Candidate(text: "我们去看尼", rawCode: "womfqukjni", score: -2.9, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqukjni", text: "我们去看尼", isEnglish: false)], consumedCodeLength: 10),
        ]
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: "womfqukjni", fullSpanCandidates: full10, limits: limits)
    }

    // MARK: - 2. 4-Key Existence Fast Path & Overflow Fallback Parity

    func testFourKeyVerifiedTextsFastPathAndOverflowFallbackParity() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        // Populate 70 distinct 2-char Chinese entries under `uiji` to exercise both <= limit and > limit fallback
        let chars = Array("的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严")
        for i in 0..<70 {
            let word = String([chars[i], chars[i + 1]])
            lexicon.addChineseEntry(spCode: "uiji", text: word, weight: 900_000 - i * 5_000)
        }
        let mem = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        mem.recordSelection(rawCode: "uiji", selectedText: "实绩", timestamp: 5000)
        mem.recordSelection(rawCode: "uiji", selectedText: String([chars[65], chars[66]]), timestamp: 5005)
        mem.forgetSelection(rawCode: "uiji", selectedText: String([chars[0], chars[1]]), isBuiltIn: true, timestamp: 5010)

        let lattice = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)
        let snap = mem.snapshot()
        let lowerBytes = Array("uiji".utf8)

        // Overflow case: 70 lex entries + user phrase > limit (64) -> triggers fallback to lookupChineseMerged
        let fastOverflow = lattice.lookupVerifiedChineseTexts(code: "uiji", lowerBytes: lowerBytes, memSnap: snap, limit: 64)
        let refOverflow = Set(lattice.lookupChineseMerged(code: "uiji", memSnap: snap, limit: 64).map(\.text))
        XCTAssertEqual(fastOverflow, refOverflow, "Overflow fallback must match lookupChineseMerged truncation boundary 100%")
        XCTAssertEqual(fastOverflow.count, 64)

        // Non-overflow fast path: 71 total entries <= limit (210) -> skips applyUserFreqBoosts sorting
        let fastNormal = lattice.lookupVerifiedChineseTexts(code: "uiji", lowerBytes: lowerBytes, memSnap: snap, limit: 210)
        let refNormal = Set(lattice.lookupChineseMerged(code: "uiji", memSnap: snap, limit: 210).map(\.text))
        XCTAssertEqual(fastNormal, refNormal, "Fast path must match lookupChineseMerged 100% when rawCount <= limit")
        XCTAssertEqual(fastNormal.count, 71)
    }

    // MARK: - 3. Zone 3 Early Exit & `plen == 2` Bound with UserFreq & Forgotten Entries

    func testZone3EarlyExitAndPlen2BoundWithUserFreqRecencyTieBreak() throws {
        let (scheme, lexicon, mem) = try buildRichFixture()
        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)
        let lattice = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)

        // Zone 1 fills limit=3 on 4-key code -> Zone 3 must early-exit with identical output
        let full4 = [
            Candidate(text: "实际", rawCode: "uiji", score: -1.0, source: .lexicon, segments: [DecodedSegment(rawSlice: "uiji", text: "实际", isEnglish: false)], consumedCodeLength: 4),
            Candidate(text: "世纪", rawCode: "uiji", score: -1.2, source: .lexicon, segments: [DecodedSegment(rawSlice: "uiji", text: "世纪", isEnglish: false)], consumedCodeLength: 4),
            Candidate(text: "时机", rawCode: "uiji", score: -1.4, source: .lexicon, segments: [DecodedSegment(rawSlice: "uiji", text: "时机", isEnglish: false)], consumedCodeLength: 4),
            Candidate(text: "识记", rawCode: "uiji", score: -1.6, source: .lexicon, segments: [DecodedSegment(rawSlice: "uiji", text: "识记", isEnglish: false)], consumedCodeLength: 4),
        ]
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: "uiji", fullSpanCandidates: full4, limits: [1, 2, 3, 4, 8, 12, 16, 24])

        // Clean UserMemory (no freq/forgotten records) exercising pruned baseLimit == perLenLimit < 24
        let cleanMem = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        let cleanDecoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon, userMemory: cleanMem, enableFuzzyTyping: false)
        let cleanLattice = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: cleanMem, enableFuzzyTyping: false)
        assertAAParity(decoder: cleanDecoder, lattice: cleanLattice, rawCode: "uiji", fullSpanCandidates: full4, limits: [4, 6, 8, 10, 15, 24, 64])
    }

    // MARK: - 4. EnglishOverlaySnapshot.stepTrie Descending Alias Deduplication

    func testEnglishOverlayStepTrieDescendingAliasDeduplication() throws {
        let (scheme, lexicon, mem) = try buildRichFixture()
        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)
        let lattice = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)

        let raw = "pytorchmofa"
        let full = [
            Candidate(
                text: "PyTorch 魔法",
                rawCode: raw,
                score: -1.5,
                source: .lexicon,
                segments: [
                    DecodedSegment(rawSlice: "pytorch", text: "PyTorch", isEnglish: true, isProperNoun: true),
                    DecodedSegment(rawSlice: "mofa", text: "魔法", isEnglish: false),
                ],
                consumedCodeLength: raw.count
            ),
        ]
        // Also test when Zone 2 spine does NOT include PyTorch (so Zone 3 overlay handles deduplication)
        let fullUnaligned = [
            Candidate(
                text: "其他结果",
                rawCode: raw,
                score: -1.5,
                source: .neuralDecoder,
                segments: [DecodedSegment(rawSlice: raw, text: "其他结果", isEnglish: false)],
                consumedCodeLength: raw.count
            ),
        ]
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: raw, fullSpanCandidates: full, limits: [5, 10, 30, 210])
        assertAAParity(decoder: decoder, lattice: lattice, rawCode: raw, fullSpanCandidates: fullUnaligned, limits: [5, 10, 30, 210])

        let panel = decoder.interleavePrefixCandidates(rawCode: raw, context: TypingContext(), fullSpanCandidates: fullUnaligned, limit: 30)
        let pytorchMatches = panel.filter { $0.text == "PyTorch" }
        XCTAssertEqual(pytorchMatches.count, 1, "Cross-length hotword aliases must deduplicate to a single entry")
        XCTAssertEqual(pytorchMatches.first?.consumedCodeLength, 7, "Longest matching alias ('pytorch', len=7) must win over shorter aliases ('py', 'pyt')")
    }

    // MARK: - 5. Structural Regression Guards

    func testStructuralRegressionGuardsForPrefixInterleaveOptimizations() throws {
        let srcURL = repoRootURL().appendingPathComponent("macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift")
        let src = try String(contentsOf: srcURL, encoding: .utf8)

        XCTAssertTrue(
            src.contains("lookupVerifiedChineseTexts("),
            "4-key verification must use lightweight lookupVerifiedChineseTexts instead of full lookupChineseMerged sort"
        )
        XCTAssertTrue(
            src.contains("guard remaining > 0 else { return out }"),
            "Zone 3 must early-exit when remaining <= 0"
        )
        XCTAssertTrue(
            src.contains("overlay.stepTrie("),
            "EnglishWordOverlay prefix scan must use single-pass O(L) stepTrie"
        )
        XCTAssertFalse(
            src.contains("overlay.lookupExact("),
            "LexiconFallbackDecoder must not regress to O(L^2) overlay.lookupExact loop"
        )
    }

    // MARK: - 6. Reproducible Micro-Benchmark

    func testPrefixInterleaveMicroBenchmark() throws {
        let (scheme, lexicon, mem) = try buildRichFixture()
        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon, userMemory: mem, enableFuzzyTyping: false)

        let workloads: [(name: String, rawCode: String, full: [Candidate])] = [
            (
                "4-key",
                "uiji",
                ["实际", "世纪", "时机", "假词1", "假词2", "实绩"].enumerated().map { i, w in
                    Candidate(text: w, rawCode: "uiji", score: -1.0 - Double(i) * 0.2, source: .lexicon, segments: [DecodedSegment(rawSlice: "uiji", text: w, isEnglish: false)], consumedCodeLength: 4)
                }
            ),
            (
                "6-key",
                "womfqu",
                [Candidate(text: "我们去", rawCode: "womfqu", score: -1.5, source: .lexicon, segments: [DecodedSegment(rawSlice: "womfqu", text: "我们去", isEnglish: false)], consumedCodeLength: 6)]
            ),
            (
                "10-key-en-prefix",
                "pytorchmofa",
                [Candidate(text: "其他结果", rawCode: "pytorchmofa", score: -1.5, source: .neuralDecoder, segments: [DecodedSegment(rawSlice: "pytorchmofa", text: "其他结果", isEnglish: false)], consumedCodeLength: 11)]
            ),
        ]

        let iterations = 400
        for workload in workloads {
            // Warmup
            for _ in 0..<20 {
                _ = decoder.interleavePrefixCandidates(rawCode: workload.rawCode, context: TypingContext(), fullSpanCandidates: workload.full, limit: 210)
            }
            var samplesNs: [UInt64] = []
            samplesNs.reserveCapacity(iterations)
            for _ in 0..<iterations {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let out = decoder.interleavePrefixCandidates(rawCode: workload.rawCode, context: TypingContext(), fullSpanCandidates: workload.full, limit: 210)
                let dt = DispatchTime.now().uptimeNanoseconds &- t0
                XCTAssertFalse(out.isEmpty)
                samplesNs.append(dt)
            }
            samplesNs.sort()
            let p50Us = Double(samplesNs[iterations / 2]) / 1_000.0
            let p95Us = Double(samplesNs[Int(Double(iterations) * 0.95)]) / 1_000.0
            let p50Str = String(format: "%.2f", p50Us)
            let p95Str = String(format: "%.2f", p95Us)
            print("[PrefixInterleaveBench] \(workload.name) p50=\(p50Str) us  p95=\(p95Str) us")
        }
    }
}
