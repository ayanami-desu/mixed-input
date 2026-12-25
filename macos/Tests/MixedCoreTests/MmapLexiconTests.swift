import Foundation
import XCTest
@testable import MixedCore

final class MmapLexiconTests: XCTestCase {
    private func buildBinaryFixture(in dir: URL) throws -> URL {
        let dict8105 = dir.appendingPathComponent("8105.dict.yaml")
        try """
        ---
        name: 8105
        ...
        了\tle\t3480000
        来\tlai\t14800000
        把\tba\t5000000
        吧\tba\t3000000
        可\tke\t6000000
        以\tyi\t6000000
        什\tshen\t3000000
        么\tme\t3000000
        样\tyang\t3000000
        子\tzi\t3000000
        """.write(to: dict8105, atomically: true, encoding: .utf8)

        let dictBase = dir.appendingPathComponent("base.dict.yaml")
        try """
        ---
        name: base
        ...
        可以\tke yi\t500000
        什么样子\tshen me yang zi\t80000
        阿巴敦重甲\ta ba dun zhong jia\t10
        """.write(to: dictBase, atomically: true, encoding: .utf8)

        let mixedTbl = dir.appendingPathComponent("cn_en_flypy.txt")
        try """
        U盘\tupj\t12000
        B站\tbvj\t12000
        T恤\ttxu\t12000
        """.write(to: mixedTbl, atomically: true, encoding: .utf8)

        let enDict = dir.appendingPathComponent("en.dict.yaml")
        try """
        ---
        name: en
        ...
        UI\tui\t5000
        key\tkey\t5000
        Mark\tmark\t3000
        Claude\tclaude\t12000
        PyTorch\tpytorch\t12000
        Kubernetes\tkubernetes\t13000
        InternationalizationFrameworkConfig\tinternationalizationframeworkconfig\t12000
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
            "--rime-mixed-table", mixedTbl.path,
            "--cn-dict", repoRootURL().appendingPathComponent("config/cn_dicts/tech_cn_supplement.txt").path,
            "--en-dict", repoRootURL().appendingPathComponent("config/en_dicts/tech_supplement.txt").path,
            "--hotwords", repoRootURL().appendingPathComponent("config/user_hotwords.example.yaml").path,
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
        return outBin
    }

    func testMmapLexiconLookupsFlagsAndCRC() throws {
        let dir = try makeTempDir("mmaplex")

        let binURL = try buildBinaryFixture(in: dir)
        let loadStart = DispatchTime.now().uptimeNanoseconds
        guard let lex = MmapLexicon(url: binURL) else {
            XCTFail("Failed to mmap lexicon.bin")
            return
        }
        let loadMs = Double(DispatchTime.now().uptimeNanoseconds - loadStart) / 1_000_000.0
        XCTAssertLessThan(loadMs, 2.0)
        XCTAssertTrue(lex.verifyChecksum())

        // Corrupt checksum fails verification
        var raw = try Data(contentsOf: binURL)
        raw[raw.count - 1] ^= 0xFF
        let badURL = dir.appendingPathComponent("bad.bin")
        try raw.write(to: badURL)
        XCTAssertNil(MmapLexicon(url: badURL, verifyChecksum: true))

        // Shuangpin 88B bitmap
        XCTAssertTrue(lex.isValidShuangpinPair(UInt8(ascii: "k"), UInt8(ascii: "e")))
        XCTAssertTrue(lex.isValidShuangpinPair(UInt8(ascii: "L"), UInt8(ascii: "E")))
        XCTAssertFalse(lex.isValidShuangpinPair(UInt8(ascii: "q"), UInt8(ascii: "z")))
        XCTAssertTrue(lex.isValidShuangpinInitial(UInt8(ascii: "l")))

        // Chinese lookup (String + [UInt8] + zero-alloc forEach)
        let keyi = lex.lookupChinese(spCode: "keyi", limit: 4)
        XCTAssertEqual(keyi.first?.text, "可以")
        XCTAssertEqual(lex.lookupChinese(bytes: Array("keyi".utf8), limit: 4).first?.text, "可以")

        var dvdrFlags: EntryFlags = []
        Array("dvdr".utf8).withUnsafeBufferPointer { buf in
            lex.forEachChinese(bytes: buf) { hit in
                if lex.decodeString(offset: hit.textOffset, length: hit.textLen) == "对端" {
                    dvdrFlags = hit.flags
                }
            }
        }
        XCTAssertTrue(dvdrFlags.contains(.isTech))

        // Particle flag & initial l -> 了
        XCTAssertEqual(lex.lookupChineseInitial(initial: "l", limit: 5).first?.text, "了")
        var baFlags: EntryFlags = []
        Array("ba".utf8).withUnsafeBufferPointer { buf in
            lex.forEachChinese(bytes: buf, limit: 4) { hit in
                if lex.decodeString(offset: hit.textOffset, length: hit.textLen) == "吧" { baFlags = hit.flags }
            }
        }
        XCTAssertTrue(baFlags.contains(.isParticle))

        // Odd prefix completion (3/5/7 codes)
        XCTAssertEqual(lex.lookupChineseOddPrefix(spPrefix: "ufmeyhz", exactCodeLength: 8).first?.text, "什么样子")
        XCTAssertEqual(lex.lookupChineseOddPrefix(bytes: Array("ziddl".utf8)).first?.text, "子代理")

        // English Trie stepping O(L) with early break + EntryFlags
        let stream = Array("claude2025".utf8)
        var stepped: [(Int, String, EntryFlags)] = []
        lex.stepEnglishTrie(bytes: stream, startingAt: 0, maxLength: 24) { len, hit in
            if hit.flags.contains(.isEnglish) {
                stepped.append((len, lex.decodeString(offset: hit.textOffset, length: hit.textLen), hit.flags))
            }
        }
        XCTAssertEqual(stepped.first?.0, 6)
        XCTAssertEqual(stepped.first?.1, "Claude")
        XCTAssertTrue(stepped.first?.2.contains(.isEnglish) == true)

        // Pre-encoded decoder flags
        var uiFlags: EntryFlags = []
        lex.stepEnglishTrie(bytes: Array("ui".utf8)) { _, hit in uiFlags = hit.flags }
        XCTAssertTrue(uiFlags.contains(.isHighConflict2))

        var keyFlags: EntryFlags = []
        lex.stepEnglishTrie(bytes: Array("key".utf8)) { _, hit in keyFlags = hit.flags }
        XCTAssertTrue(keyFlags.contains(.isKnownTech3))
        XCTAssertTrue(keyFlags.contains(.isAmbiguousTech3))

        var markFlags: EntryFlags = []
        lex.stepEnglishTrie(bytes: Array("mark".utf8)) { _, hit in markFlags = hit.flags }
        XCTAssertTrue(markFlags.contains(.isLowFreqTitleCase4))

        // Mixed CN-EN matches
        let mixedMatches = lex.lookupMixedCnEnMatches(in: Array("upjxx".utf8), startingAt: 0)
        XCTAssertEqual(mixedMatches.first?.length, 3)
        XCTAssertEqual(mixedMatches.first?.entries.first?.text, "U盘")
        XCTAssertEqual(lex.lookupMixedCnEn(code: "bvj").first?.text, "B站")

        // SymSpell 1-edit English fuzzy lookup (deletion, insertion, transposition, substitution)
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "claud").first?.entry.text, "Claude")
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "claudee").first?.entry.text, "Claude")
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "calude").first?.entry.text, "Claude")
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "claufe").first?.entry.text, "Claude")
        XCTAssertTrue(lex.lookupEnglishFuzzy(key: "claude").isEmpty) // exact match skips fuzzy
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "pytorhc").first?.entry.text, "PyTorch")
    }

    func testLiveBinaryLoadAndLookupLatencyIfPresent() throws {
        let liveURL = SettingsStore.appSupportDirectory.appendingPathComponent("lexicon.bin")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: liveURL.path),
            "Live lexicon.bin not installed"
        )
        let t0 = DispatchTime.now().uptimeNanoseconds
        guard let lex = MmapLexicon(url: liveURL) else {
            XCTFail("Failed to mmap \(liveURL.path)")
            return
        }
        let loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        XCTAssertLessThan(loadMs, 10.0, "Cold mmap load exceeded 10 ms: \(loadMs) ms")
        XCTAssertGreaterThan(lex.cnEntryCount, 300_000)
        XCTAssertEqual(lex.lookupChinese(spCode: "keyi", limit: 3).first?.text, "可以")
        XCTAssertEqual(lex.lookupChineseInitial(initial: "l", limit: 3).first?.text, "了")
        XCTAssertEqual(lex.lookupChineseOddPrefix(spPrefix: "ufmeyhz", exactCodeLength: 8).first?.text, "什么样子")
        XCTAssertEqual(lex.lookupMixedCnEn(code: "upj").first?.text, "U盘")
        XCTAssertTrue(lex.lookupEnglishFuzzy(key: "claud").contains(where: { $0.entry.text == "Claude" }))

        // Zero-alloc lookup microbenchmark (10,000 queries)
        let queries: [[UInt8]] = ["wo", "keyi", "ddma", "vihu", "ufme", "jijm", "dvdr", "ziddli"].map { Array($0.utf8) }
        var totalHits = 0
        let qStart = DispatchTime.now().uptimeNanoseconds
        for i in 0..<10_000 {
            let q = queries[i & 7]
            q.withUnsafeBufferPointer { buf in
                lex.forEachChinese(bytes: buf, limit: 6) { hit in totalHits &+= Int(hit.textLen) }
            }
        }
        let avgNs = Double(DispatchTime.now().uptimeNanoseconds - qStart) / 10_000.0
        XCTAssertGreaterThan(totalHits, 0)
        print(String(format: "[MmapLexiconPerf] coldLoad=%.3f ms, avgZeroAllocCnLookup=%.1f ns (cnEntries=%d)", loadMs, avgNs, lex.cnEntryCount))
        XCTAssertLessThan(avgNs, 2_000.0, "Expected sub-2us lookup (sub-us in release): \(avgNs) ns")
    }

    func testLongHotwordOverlayIdentifiersDoNotCrash() {
        let store = LexiconStore()
        // Regression test: identifiers of length 33..48 (e.g. UUIDs, long filenames) previously
        // triggered a closed-range crash `max(4, len - 1)...min(31, len + 1)` in EnglishOverlaySnapshot.
        store.loadHotwords([
            UserHotword(canonical: "081a65cb-2a53-42ff-9c63-65d44f49aa89", aliases: ["081a65cb-2a53-42ff-9c63-65d44f49aa89"], weight: 200),
            UserHotword(canonical: "media_1796908873352_e3ef2272.png", aliases: ["media_1796908873352_e3ef2272.png"], weight: 200),
            UserHotword(canonical: "MixedInputController_CommitAndFeedback_Long_48ch", aliases: ["mixedinputcontroller_commitandfeedback_long_48ch"], weight: 200),
            UserHotword(canonical: "PyTorch", aliases: ["pytorch"], weight: 200),
        ])
        let snap = store.englishOverlaySnapshot()
        XCTAssertTrue(snap.hasEntries)
        XCTAssertEqual(store.lookupEnglish(key: "081a65cb-2a53-42ff-9c63-65d44f49aa89", limit: 1).first?.text, "081a65cb-2a53-42ff-9c63-65d44f49aa89")
        XCTAssertEqual(store.lookupEnglish(key: "mixedinputcontroller_commitandfeedback_long_48ch", limit: 1).first?.text, "MixedInputController_CommitAndFeedback_Long_48ch")
    }

    func testIncrementalEnglishFuzzyStepMatchesPerLengthLookup() throws {
        let dir = try makeTempDir("mmaplex-fuzzy-step")
        let binURL = try buildBinaryFixture(in: dir)
        guard let lex = MmapLexicon(url: binURL) else {
            XCTFail("Failed to mmap lexicon.bin")
            return
        }

        let probeStrings: [String] = [
            "claud",
            "claudee",
            "calude",
            "claufe",
            "xclaude",
            "laude",
            "claude",
            "pytorhc",
            "kubernetess",
            "kuberentes",
            "kubernete",
            "xkubernetes",
            "CLAUde",
            "CLAUdee",
            "PYTOrhc",
            "HTTPs",
            "HTTPx",
            "claud.ts",
            "pytorhc123",
            "womfclaudeequkjpytorhcHTTPxkuberentes1234abcd",
            "keiycaludewomfpytorhckubernetessclaufexclaudevzkjkeyiufmeyhzabcd",
        ]

        let masks: [UInt32] = [
            .max,
            0b0101_0101_0101_0101_0, // odd lengths only
            0b1010_1010_1010_1010_0, // even lengths only
            (1 << 4) | (1 << 5) | (1 << 7) | (1 << 10) | (1 << 11),
        ]

        for probe in probeStrings {
            let rawBytes = Array(probe.utf8)
            let lowerBytes = Array(probe.lowercased().utf8)
            for mask in masks {
                for start in 0..<rawBytes.count {
                    let maxLen = min(rawBytes.count - start, 16)
                    guard maxLen >= 4 else { continue }

                    var steppedByLen: [Int: [(text: String, score: Double, penalty: Double)]] = [:]
                    rawBytes.withUnsafeBufferPointer { rBuf in
                        lowerBytes.withUnsafeBufferPointer { lBuf in
                            lex.stepEnglishFuzzyMatches(
                                rawBytes: rBuf,
                                lowerBytes: lBuf,
                                startingAt: start,
                                maxLength: maxLen,
                                minLength: 4,
                                eligibleLengthMask: mask,
                                limit: 2
                            ) { elen, hits in
                                steppedByLen[elen] = hits.map { ($0.entry.text, $0.entry.score, $0.penalty) }
                            }
                        }
                    }

                    var refByLen: [Int: [(text: String, score: Double, penalty: Double)]] = [:]
                    rawBytes.withUnsafeBufferPointer { rBuf in
                        lowerBytes.withUnsafeBufferPointer { lBuf in
                            for elen in 4...maxLen {
                                guard (mask & (UInt32(1) << UInt32(elen))) != 0 else { continue }
                                let hits = lex.lookupEnglishFuzzy(
                                    rawBytes: rBuf,
                                    lowerBytes: lBuf,
                                    start: start,
                                    end: start + elen,
                                    limit: 2
                                )
                                if !hits.isEmpty {
                                    refByLen[elen] = hits.map { ($0.entry.text, $0.entry.score, $0.penalty) }
                                }
                            }
                        }
                    }

                    XCTAssertEqual(
                        Set(steppedByLen.keys),
                        Set(refByLen.keys),
                        "Length key mismatch for probe='\(probe)' start=\(start) mask=\(mask)"
                    )
                    for (elen, expected) in refByLen {
                        let actual = steppedByLen[elen] ?? []
                        XCTAssertEqual(actual.count, expected.count, "Hit count mismatch for probe='\(probe)' start=\(start) len=\(elen)")
                        for (a, e) in zip(actual, expected) {
                            XCTAssertEqual(a.text, e.text, "Text mismatch for probe='\(probe)' start=\(start) len=\(elen)")
                            XCTAssertEqual(a.score, e.score, accuracy: 1e-9)
                            XCTAssertEqual(a.penalty, e.penalty, accuracy: 1e-9)
                        }
                    }
                }
            }
        }

        // Explicitly verify uppercase prefix ("CLAU" len=4 skipped, "CLAUdee" len=7 still matches "Claude").
        let upperProbe = "CLAUdee"
        let upperRaw = Array(upperProbe.utf8)
        let upperLower = Array(upperProbe.lowercased().utf8)
        var upperHits: [Int: [String]] = [:]
        upperRaw.withUnsafeBufferPointer { rBuf in
            upperLower.withUnsafeBufferPointer { lBuf in
                lex.stepEnglishFuzzyMatches(rawBytes: rBuf, lowerBytes: lBuf, startingAt: 0, maxLength: upperRaw.count, minLength: 4, limit: 2) { elen, hits in
                    upperHits[elen] = hits.map(\.entry.text)
                }
            }
        }
        XCTAssertNil(upperHits[4], "All-uppercase 4-char prefix 'CLAU' must be skipped")
        XCTAssertEqual(upperHits[5]?.first, "Claude", "5-char mixed-case 'CLAUd' must still match 'Claude'")
        XCTAssertEqual(upperHits[7]?.first, "Claude", "7-char mixed-case 'CLAUdee' must still match 'Claude'")
    }

    func testLookupEnglishFuzzyNormalizedSupportsQueriesLongerThan31Bytes() throws {
        let dir = try makeTempDir("mmaplex-fuzzy-long")
        let binURL = try buildBinaryFixture(in: dir)
        guard let lex = MmapLexicon(url: binURL) else {
            XCTFail("Failed to mmap lexicon.bin")
            return
        }

        let canonical = "InternationalizationFrameworkConfig"
        XCTAssertGreaterThan(canonical.utf8.count, 31)

        // Exact match (> 31 bytes) skips fuzzy and returns empty.
        XCTAssertTrue(lex.lookupEnglishFuzzy(key: "internationalizationframeworkconfig").isEmpty)
        // Missing last char (34 bytes -> un-deleted symUnits[qLen]).
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "internationalizationframeworkconfi").first?.entry.text, canonical)
        // Extra char at end (36 bytes -> delPos == qLen - 1 on enUnits).
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "internationalizationframeworkconfigx").first?.entry.text, canonical)
        // Extra char in middle (36 bytes -> stepDelete1Suffixes on enUnits).
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "internationxalizationframeworkconfig").first?.entry.text, canonical)
        // Substitution at last char (35 bytes -> delPos == qLen - 1 on symUnits).
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "internationalizationframeworkconfix").first?.entry.text, canonical)
        // Transposition in middle (35 bytes -> stepDelete1Suffixes on symUnits).
        XCTAssertEqual(lex.lookupEnglishFuzzy(key: "internationalizationframeworkconifg").first?.entry.text, canonical)
    }
}
