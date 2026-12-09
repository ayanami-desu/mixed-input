import Foundation
import XCTest
@testable import MixedCore

final class EnglishStatisticalLMTests: XCTestCase {
    private static let bos: UInt8 = EnglishStatisticalLM.symbolBOS
    private static let eos: UInt8 = EnglishStatisticalLM.symbolEOS

    private static func sym(_ ch: Character) -> UInt8 {
        guard let v = ch.asciiValue, v >= 97 && v <= 122 else {
            fatalError("Expected lowercase ASCII letter, got \(ch)")
        }
        return v - 96
    }

    private static func syms(_ s: String, addBOS: Bool = false, addEOS: Bool = false) -> [UInt8] {
        var out: [UInt8] = []
        if addBOS { out.append(bos) }
        for b in s.lowercased().utf8 {
            out.append(b - 96)
        }
        if addEOS { out.append(eos) }
        return out
    }

    private static func writeUInt64LE(_ value: UInt64, into data: inout Data, at offset: Int) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset..<(offset + 8), with: bytes)
        }
    }

    private static func writeUInt32LE(_ value: UInt32, into data: inout Data, at offset: Int) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { bytes in
            data.replaceSubrange(offset..<(offset + 4), with: bytes)
        }
    }

    // MARK: - 1. Header & Corrupt Binary Validation

    func testRejectsMalformedAndCorruptData() {
        // Empty and truncated headers
        XCTAssertNil(EnglishStatisticalLM(data: Data()))
        XCTAssertNil(EnglishStatisticalLM(data: Data(repeating: 0, count: 63)))

        let valid = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: [(Self.syms("a"), -2.0, -0.5)],
            spCharEntries: [(Self.syms("a"), -2.5, -0.5)],
            wordUnigrams: [("hello", -4.0, -0.25)],
            wordBigrams: [("hello", "world", 1.5)]
        )
        XCTAssertNotNil(EnglishStatisticalLM(data: valid))

        // Bad magic
        var badMagic = valid
        badMagic[7] = UInt8(ascii: "2") // "MXENLM02"
        XCTAssertNil(EnglishStatisticalLM(data: badMagic))

        // Bad version (0 and 2)
        var badVersion0 = valid
        Self.writeUInt32LE(0, into: &badVersion0, at: 8)
        XCTAssertNil(EnglishStatisticalLM(data: badVersion0))

        var badVersion2 = valid
        Self.writeUInt32LE(2, into: &badVersion2, at: 8)
        XCTAssertNil(EnglishStatisticalLM(data: badVersion2))

        // Non-power-of-two capacities in each of the 3 tables
        for capOffset in [24, 40, 56] {
            var badCap = valid
            Self.writeUInt64LE(3, into: &badCap, at: capOffset)
            XCTAssertNil(EnglishStatisticalLM(data: badCap), "Expected failure for non-power-of-2 capacity at offset \(capOffset)")
        }

        // Truncated payload
        let truncated = valid.prefix(valid.count - 1)
        XCTAssertNil(EnglishStatisticalLM(data: Data(truncated)))

        // Table offset overlapping header when capacity > 0
        var headerOverlap = valid
        Self.writeUInt64LE(32, into: &headerOverlap, at: 16)
        XCTAssertNil(EnglishStatisticalLM(data: headerOverlap))

        // Multiplication overflow in capacity * 12
        var mulOverflow = valid
        Self.writeUInt64LE(1 << 62, into: &mulOverflow, at: 24)
        XCTAssertNil(EnglishStatisticalLM(data: mulOverflow))

        // Addition overflow in offset + capacity * 12
        var addOverflow = valid
        Self.writeUInt64LE(UInt64.max - 8, into: &addOverflow, at: 16)
        Self.writeUInt64LE(2, into: &addOverflow, at: 24)
        XCTAssertNil(EnglishStatisticalLM(data: addOverflow))

        // Non-existent file URL
        let missingURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("missing-en-lm-\(UUID().uuidString).bin")
        XCTAssertNil(EnglishStatisticalLM(url: missingURL))
    }

    func testEmptyTablesHeaderLoadsCleanly() {
        let emptyBin = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: [],
            spCharEntries: [],
            wordUnigrams: [],
            wordBigrams: []
        )
        XCTAssertEqual(emptyBin.count, 64)

        guard let lm = EnglishStatisticalLM(data: emptyBin) else {
            XCTFail("Expected valid empty MXENLM01 header to load")
            return
        }
        XCTAssertEqual(lm.enCharTableCapacity, 0)
        XCTAssertEqual(lm.spCharTableCapacity, 0)
        XCTAssertEqual(lm.wordBigramTableCapacity, 0)
        XCTAssertFalse(lm.hasCharModel)
        XCTAssertFalse(lm.hasWordBigramModel)
        XCTAssertEqual(lm.scoreCharOOV("kubernetes"), .zero)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine", currWord: "learning"), 0.0)
    }

    // MARK: - 2. Zero-Copy mmap Disk Round-Trip

    func testMmapLoaderRoundTripFromDisk() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("en-stat-lm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let binData = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: [
                ([Self.bos, Self.sym("t")], -1.5, -0.25),
                ([Self.bos, Self.sym("t"), Self.sym("h")], -0.75, -0.125),
                ([Self.bos, Self.sym("t"), Self.sym("h"), Self.sym("e")], -0.5, -0.25),
                ([Self.bos, Self.sym("t"), Self.sym("h"), Self.sym("e"), Self.eos], -0.25, 0.0),
            ],
            spCharEntries: [
                ([Self.bos, Self.sym("t")], -2.5, -0.5),
                ([Self.sym("t"), Self.sym("h")], -4.0, -0.5),
                ([Self.sym("h"), Self.sym("e")], -1.5, -0.25),
                ([Self.sym("e"), Self.eos], -1.25, 0.0),
            ],
            wordUnigrams: [
                ("the", -2.25, -0.5),
                ("model", -5.5, -0.25),
            ],
            wordBigrams: [
                ("the", "model", 1.75),
                ("open", "source", 2.5),
            ]
        )

        let url = dir.appendingPathComponent("en_lm.bin")
        try binData.write(to: url)

        guard let memLM = EnglishStatisticalLM(data: binData),
              let mmapLM = EnglishStatisticalLM(url: url) else {
            XCTFail("Failed to load in-memory or mmap EnglishStatisticalLM")
            return
        }

        XCTAssertTrue(mmapLM.hasCharModel)
        XCTAssertTrue(mmapLM.hasWordBigramModel)
        XCTAssertEqual(mmapLM.enCharTableCapacity, memLM.enCharTableCapacity)
        XCTAssertEqual(mmapLM.spCharTableCapacity, memLM.spCharTableCapacity)
        XCTAssertEqual(mmapLM.wordBigramTableCapacity, memLM.wordBigramTableCapacity)

        XCTAssertEqual(mmapLM.scoreCharOOV("the"), memLM.scoreCharOOV("the"))
        XCTAssertEqual(
            mmapLM.wordBigramDelta(prevWord: "the", currWord: "model"),
            memLM.wordBigramDelta(prevWord: "the", currWord: "model")
        )
        XCTAssertEqual(mmapLM.wordBigramDelta(prevWord: "Open", currWord: "SOURCE"), 2.5, accuracy: 1e-6)
    }

    // MARK: - 3. Exact 5-gram Hit & Multi-Order Kneser-Ney Backoff Accumulation

    func testFiveGramExactMatchAndBackoffAccumulation() {
        // Test word: "abcd" -> seq = [BOS, a, b, c, d, EOS] (5 scored positions: pos = 1..5)
        // Use dyadic rationals (multiples of 1/256) so Q8.8 quantization is exact!
        let a = Self.sym("a")
        let b = Self.sym("b")
        let c = Self.sym("c")
        let d = Self.sym("d")

        let enEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = [
            // pos=1 ([BOS, a]): exact 2-gram hit -> -1.25
            ([Self.bos, a], -1.25, -0.5),

            // pos=2 ([BOS, a, b]): 3-gram miss -> bo([BOS, a]) = -0.5, then 2-gram [a, b] hit = -1.5 => -2.0
            ([a, b], -1.5, -0.25),

            // pos=3 ([BOS, a, b, c]):
            //   4-gram miss, history [BOS, a, b] unseen (+0.0)
            //   3-gram miss, history [a, b] bo = -0.25
            //   2-gram miss, history [b] bo = -0.75
            //   1-gram [c] hit = -2.5 => total -3.5
            ([b], -3.0, -0.75),
            ([c], -2.5, 0.0),

            // pos=4 ([BOS, a, b, c, d]): exact 5-gram hit -> -0.5
            ([Self.bos, a, b, c, d], -0.5, 0.0),

            // pos=5 ([a, b, c, d, EOS]):
            //   5-gram miss, history [a, b, c, d] bo = -0.125
            //   4-gram miss, history [b, c, d] unseen (+0.0)
            //   3-gram miss, history [c, d] bo = -0.375
            //   2-gram miss, history [d] bo = -0.5
            //   1-gram [EOS] unseen -> fallback -6.0 => total -7.0
            ([a, b, c, d], -1.0, -0.125),
            ([c, d], -1.0, -0.375),
            ([d], -2.0, -0.5),
        ]

        // Simple constant Shuangpin unigram table so spLogP is easy to verify:
        // Every symbol has 1-gram logP = -3.0 and zero backoff -> 5 positions * -3.0 = -15.0
        let spEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = [
            ([a], -3.0, 0.0),
            ([b], -3.0, 0.0),
            ([c], -3.0, 0.0),
            ([d], -3.0, 0.0),
            ([Self.eos], -3.0, 0.0),
        ]

        let data = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: enEntries,
            spCharEntries: spEntries,
            wordUnigrams: [],
            wordBigrams: []
        )
        guard let lm = EnglishStatisticalLM(data: data) else {
            XCTFail("Failed to initialize LM")
            return
        }

        let score = lm.scoreCharOOV("abcd")
        let expectedEnLogP = -1.25 + (-2.0) + (-3.5) + (-0.5) + (-7.0) // -14.25
        let expectedSpLogP = -15.0
        let expectedTotalLLR = expectedEnLogP - expectedSpLogP // +0.75

        XCTAssertEqual(score.enLogP, expectedEnLogP, accuracy: 1e-9)
        XCTAssertEqual(score.spLogP, expectedSpLogP, accuracy: 1e-9)
        XCTAssertEqual(score.avgEnLogP, expectedEnLogP / 5.0, accuracy: 1e-9)
        XCTAssertEqual(score.avgSpLogP, expectedSpLogP / 5.0, accuracy: 1e-9)
        XCTAssertEqual(score.totalLLR, expectedTotalLLR, accuracy: 1e-9)
        XCTAssertEqual(score.avgLLR, expectedTotalLLR / 5.0, accuracy: 1e-9)
    }

    // MARK: - 4. English Word vs Shuangpin String LLR Discrimination

    func testEnglishVsShuangpinLLRDiscrimination() {
        // Build a miniature 5-gram char LM contrasting English ("stream") vs Xiaohe Shuangpin ("nihk").
        var enEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = []
        var spEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = []

        // Baseline unigrams for all letters + EOS
        for s in UInt8(1)...UInt8(26) {
            enEntries.append(([s], -3.5, -0.25))
            spEntries.append(([s], -3.5, -0.25))
        }
        enEntries.append(([Self.eos], -2.5, 0.0))
        spEntries.append(([Self.eos], -2.5, 0.0))
        enEntries.append(([Self.bos], 0.0, -0.25))
        spEntries.append(([Self.bos], 0.0, -0.25))

        // Strong English n-grams for "stream"
        let enWordSeq = Self.syms("stream", addBOS: true, addEOS: true)
        for pos in 1..<enWordSeq.count {
            let start = max(0, pos - 4)
            let ngram = Array(enWordSeq[start...pos])
            enEntries.append((ngram, -0.5, 0.0))
            spEntries.append((ngram, -5.0, 0.0))
        }

        // Strong Shuangpin n-grams for "nihk" (你好)
        let spWordSeq = Self.syms("nihk", addBOS: true, addEOS: true)
        for pos in 1..<spWordSeq.count {
            let start = max(0, pos - 4)
            let ngram = Array(spWordSeq[start...pos])
            spEntries.append((ngram, -0.5, 0.0))
            enEntries.append((ngram, -5.0, 0.0))
        }

        let data = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: enEntries,
            spCharEntries: spEntries,
            wordUnigrams: [],
            wordBigrams: []
        )
        guard let lm = EnglishStatisticalLM(data: data) else {
            XCTFail("Failed to initialize LM")
            return
        }

        let enScore = lm.scoreCharOOV("stream")
        let spScore = lm.scoreCharOOV("nihk")

        XCTAssertGreaterThan(enScore.totalLLR, 0.0)
        XCTAssertGreaterThan(enScore.avgLLR, 0.0)
        XCTAssertGreaterThan(enScore.enLogP, enScore.spLogP)

        XCTAssertLessThan(spScore.totalLLR, 0.0)
        XCTAssertLessThan(spScore.avgLLR, 0.0)
        XCTAssertLessThan(spScore.enLogP, spScore.spLogP)

        // Case-insensitive folding on String overload
        XCTAssertEqual(lm.scoreCharOOV("Stream"), enScore)
        XCTAssertEqual(lm.scoreCharOOV("STREAM"), enScore)
    }

    // MARK: - 5. Case-Insensitive Word Bigram Delta & Unigram Coexistence

    func testWordBigramDeltaCaseInsensitiveAndUnseen() {
        let data = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: [],
            spCharEntries: [],
            wordUnigrams: [
                ("machine", -6.5, -1.25),
                ("learning", -6.0, -0.75),
                ("c++", -8.0, -0.5),
            ],
            wordBigrams: [
                ("Machine", "Learning", 3.25),
                ("pull", "request", 2.75),
                ("c++", "compiler", 2.125),
                ("foo", "bar", -1.5),
            ]
        )

        guard let lm = EnglishStatisticalLM(data: data) else {
            XCTFail("Failed to initialize word bigram LM")
            return
        }

        XCTAssertFalse(lm.hasCharModel)
        XCTAssertTrue(lm.hasWordBigramModel)

        // Exact case-insensitive hits
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine", currWord: "learning"), 3.25, accuracy: 1e-6)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "MACHINE", currWord: "LeArNiNg"), 3.25, accuracy: 1e-6)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "Pull", currWord: "Request"), 2.75, accuracy: 1e-6)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "C++", currWord: "COMPILER"), 2.125, accuracy: 1e-6)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "foo", currWord: "bar"), -1.5, accuracy: 1e-6)

        // Zero-allocation UnsafeBufferPointer<UInt8> overload
        let prevBytes: [UInt8] = Array("MaChInE".utf8)
        let currBytes: [UInt8] = Array("LEARNING".utf8)
        let byteDelta = prevBytes.withUnsafeBufferPointer { pb in
            currBytes.withUnsafeBufferPointer { cb in
                lm.wordBigramDelta(prevBytes: pb, currBytes: cb)
            }
        }
        XCTAssertEqual(byteDelta, 3.25, accuracy: 1e-6)

        // Unseen pairs return 0.0 (never negatively penalized even though "machine" has boQ = -1.25)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine", currWord: "compiler"), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "learning", currWord: "machine"), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "unknown", currWord: "token"), 0.0)

        // Empty / non-ASCII / tab injection return 0.0
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "", currWord: "learning"), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine", currWord: ""), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "机器", currWord: "learning"), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine", currWord: "学习"), 0.0)
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "machine\tlearning", currWord: "x"), 0.0)

        // Unigrams coexist cleanly in the same table without colliding with bigrams
        let u = lm.lookupWordUnigram("MACHINE")
        XCTAssertNotNil(u)
        XCTAssertEqual(u?.logProb ?? 0.0, -6.5, accuracy: 1e-6)
        XCTAssertEqual(u?.backoff ?? 0.0, -1.25, accuracy: 1e-6)
    }

    // MARK: - 6. Zero-Allocation Boundaries, Subslices, Long Strings & Hash Probing

    func testBoundaryCasesEmptyNonASCIIAndLongStrings() {
        var enEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = []
        var spEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)] = []
        for s in UInt8(1)...UInt8(26) {
            enEntries.append(([s], -2.0, -0.125))
            spEntries.append(([s], -3.0, -0.125))
        }
        enEntries.append(([Self.eos], -1.5, 0.0))
        spEntries.append(([Self.eos], -2.5, 0.0))
        enEntries.append(([Self.bos], 0.0, -0.125))
        spEntries.append(([Self.bos], 0.0, -0.125))

        let data = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: enEntries,
            spCharEntries: spEntries,
            wordUnigrams: [],
            wordBigrams: []
        )
        guard let lm = EnglishStatisticalLM(data: data) else {
            XCTFail("Failed to initialize LM")
            return
        }

        // Empty & non-ASCII strings
        XCTAssertEqual(lm.scoreCharOOV(""), .zero)
        XCTAssertEqual(lm.scoreCharOOV("你好"), .zero)
        XCTAssertEqual(lm.scoreCharOOV("café"), .zero)
        XCTAssertEqual(lm.scoreCharOOV("gpt4"), .zero)
        XCTAssertEqual(lm.scoreCharOOV("foo-bar"), .zero)

        // Invalid slice bounds
        let bufBytes: [UInt8] = Array("xxxabcdefyyy".utf8)
        bufBytes.withUnsafeBufferPointer { buf in
            XCTAssertEqual(lm.scoreCharOOV(lowerBytes: buf, start: 3, end: 3), .zero)
            XCTAssertEqual(lm.scoreCharOOV(lowerBytes: buf, start: 5, end: 3), .zero)
            XCTAssertEqual(lm.scoreCharOOV(lowerBytes: buf, start: -1, end: 4), .zero)
            XCTAssertEqual(lm.scoreCharOOV(lowerBytes: buf, start: 3, end: buf.count + 1), .zero)

            // Valid subslice matches String overload exactly
            let subScore = lm.scoreCharOOV(lowerBytes: buf, start: 3, end: 9)
            XCTAssertEqual(subScore, lm.scoreCharOOV("abcdef"))
            XCTAssertGreaterThan(subScore.avgLLR, 0.0)
        }

        // Long strings (24, 32, 80 chars) work without stack overflow or heap crash
        for length in [1, 24, 32, 80] {
            let longWord = String(repeating: "a", count: length)
            let s = lm.scoreCharOOV(longWord)
            XCTAssertTrue(s.enLogP.isFinite)
            XCTAssertTrue(s.spLogP.isFinite)
            XCTAssertTrue(s.avgLLR.isFinite)
            XCTAssertGreaterThan(s.totalLLR, 0.0)
            XCTAssertEqual(s.avgLLR, s.totalLLR / Double(length + 1), accuracy: 1e-9)
        }
    }

    func testHashCollisionProbingUnalignedSlotsAndGoldenHashes() {
        // Verify splitmix64 golden value for 0 (bit-exact against standard splitmix64)
        XCTAssertEqual(EnglishStatisticalLM.splitmix64(0), 0xE220_A839_7B1D_CDAF)
        XCTAssertEqual(EnglishStatisticalLM.splitmix64(1), 0x910A_2DEC_8902_5CC1)

        // Verify FNV-1a 64-bit golden unigram key for "a" (0xaf63dc4c8601ec8c | 1)
        let aBytes: [UInt8] = [UInt8(ascii: "a")]
        let aKey = aBytes.withUnsafeBufferPointer { EnglishStatisticalLM.wordUnigramKey(bytes: $0) }
        XCTAssertEqual(aKey, 0xAF63_DC4C_8601_EC8D)

        // Verify packCharNgramKey layout matches specification bit shifts: 4, 9, 14, 19, 24
        let packed5 = EnglishStatisticalLM.packCharNgramKey([27, 1, 2, 3, 28])
        let expected5: UInt64 = 5 | (27 << 4) | (1 << 9) | (2 << 14) | (3 << 19) | (28 << 24)
        XCTAssertEqual(packed5, expected5)

        // Insert 250 bigrams so linear probe chains and odd-indexed 12-byte unaligned slots are heavily exercised.
        var bigrams: [(prev: String, curr: String, delta: Double)] = []
        for i in 0..<250 {
            let delta = Double(i - 125) / 16.0 // exact Q8.8
            bigrams.append(("w\(i)", "n\(i)", delta))
        }
        let data = EnglishStatisticalLM.buildBinaryData(
            enCharEntries: [],
            spCharEntries: [],
            wordUnigrams: [],
            wordBigrams: bigrams
        )
        guard let lm = EnglishStatisticalLM(data: data) else {
            XCTFail("Failed to load 250-bigram table")
            return
        }

        XCTAssertGreaterThanOrEqual(lm.wordBigramTableCapacity, 512)
        for i in 0..<250 {
            let expected = Double(i - 125) / 16.0
            XCTAssertEqual(lm.wordBigramDelta(prevWord: "w\(i)", currWord: "n\(i)"), expected, accuracy: 1e-6)
        }
        XCTAssertEqual(lm.wordBigramDelta(prevWord: "w999", currWord: "n999"), 0.0)
    }
}
