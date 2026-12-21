import Foundation
import XCTest
@testable import MixedCore

final class MmapNeuralAssetsTests: XCTestCase {
    private func buildSyntheticG15L(
        defaultBgLP: Float,
        bigrams: [(UInt32, Float)],
        phrases: [(String, Float)]
    ) -> Data {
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
        return data
    }

    func testMmapDecoderLexiconSyntheticParityAndCacheLifecycle() throws {
        let dir = try makeTempDir("mxdl-test")
        let cacheDir = dir.appendingPathComponent("cache", isDirectory: true)
        let g15lURL = dir.appendingPathComponent("decoder_lexicon.bin")

        // Include duplicate keys (last-write-wins), >8 distinct ending chars to exercise binary search,
        // overlapping suffix chains, and out-of-range lengths (1 and 8) that must be ignored.
        let bigrams: [(UInt32, Float)] = [
            (0x0001_0002, -3.5),
            (0x0001_0002, -2.25), // duplicate: last-write-wins
            (0x0010_0020, -5.0),
            (0x0123_0456, -1.125),
        ]
        var phrases: [(String, Float)] = [
            ("测试", 1.25),
            ("测试", 1.75), // duplicate: last-write-wins
            ("大测试", 2.5),
            ("超大测试", 3.5),
            ("七个字超级词组", 4.25),
            ("单", 9.0),             // len=1 ignored
            ("八个字超长词组忽略", 9.5), // len=9 ignored
        ]
        // Add 12 distinct ending characters to force binary search at root (>8 children).
        for (idx, suffixChar) in ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸", "子", "丑"].enumerated() {
            phrases.append(("前" + suffixChar, Float(idx) * 0.5 + 0.5))
        }

        let g15lData = buildSyntheticG15L(defaultBgLP: -8.5, bigrams: bigrams, phrases: phrases)
        try g15lData.write(to: g15lURL)

        // 1. Cold load compiles and writes `.mxdl` into cacheDir.
        let lex1 = try XCTUnwrap(MmapDecoderLexicon.load(from: g15lURL, cacheDirectory: cacheDir))
        XCTAssertEqual(lex1.defaultBgLP, -8.5, accuracy: 1e-6)
        XCTAssertEqual(lex1.bigramLogProb(for: 0x0001_0002), -2.25)
        XCTAssertEqual(lex1.bigramLogProb(for: 0x0010_0020), -5.0)
        XCTAssertEqual(lex1.bigramLogProb(for: 0x0123_0456), -1.125)
        XCTAssertNil(lex1.bigramLogProb(for: 0x0009_0009))

        XCTAssertEqual(lex1.longestSuffixBonus(of: "测试"), 1.75, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "小测试"), 1.75, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "大测试"), 2.5, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "超大测试"), 3.5, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "七个字超级词组"), 4.25, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "单"), 0.0, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "八个字超长词组忽略"), 0.0, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "前丑"), 6.0, accuracy: 1e-6)
        XCTAssertEqual(lex1.longestSuffixBonus(of: "前甲"), 0.5, accuracy: 1e-6)

        let cachedFiles = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
            .filter { $0.hasSuffix(".mxdl") }
        XCTAssertEqual(cachedFiles.count, 1)

        // 2. Warm load maps the cached file directly and returns identical results.
        let lex2 = try XCTUnwrap(MmapDecoderLexicon.load(from: g15lURL, cacheDirectory: cacheDir))
        XCTAssertEqual(lex2.bigramLogProb(for: 0x0001_0002), -2.25)
        XCTAssertEqual(lex2.longestSuffixBonus(of: "超大测试"), 3.5, accuracy: 1e-6)

        // 3. Corrupt cache file is rejected and automatically rebuilt cleanly.
        let cacheFileURL = cacheDir.appendingPathComponent(cachedFiles[0])
        try Data("CORRUPT".utf8).write(to: cacheFileURL)
        let lex3 = try XCTUnwrap(MmapDecoderLexicon.load(from: g15lURL, cacheDirectory: cacheDir))
        XCTAssertEqual(lex3.longestSuffixBonus(of: "大测试"), 2.5, accuracy: 1e-6)

        // 4. Source file mutation invalidates old cache and prunes stale file.
        let updatedData = buildSyntheticG15L(defaultBgLP: -7.0, bigrams: [(0x0001_0002, -1.0)], phrases: [("测试", 5.0)])
        try updatedData.write(to: g15lURL)
        let lex4 = try XCTUnwrap(MmapDecoderLexicon.load(from: g15lURL, cacheDirectory: cacheDir))
        XCTAssertEqual(lex4.defaultBgLP, -7.0, accuracy: 1e-6)
        XCTAssertEqual(lex4.bigramLogProb(for: 0x0001_0002), -1.0)
        XCTAssertEqual(lex4.longestSuffixBonus(of: "测试"), 5.0, accuracy: 1e-6)
        let remainingFiles = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
            .filter { $0.hasSuffix(".mxdl") }
        XCTAssertEqual(remainingFiles.count, 1)
    }

    func testByteLevelBPETokenizerMmapCacheAndParity() throws {
        let dir = try makeTempDir("mxbpe-test")
        let cacheDir = dir.appendingPathComponent("cache", isDirectory: true)
        let tokURL = dir.appendingPathComponent("rescorer_tokenizer.json")

        let jsonStr = """
        {
          "added_tokens": [
            {"id": 1, "content": "<｜hy_begin▁of▁sentence｜>"},
            {"id": 2, "content": "<｜hy_▁pad▁｜>"}
          ],
          "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
              {
                "type": "Split",
                "pattern": {"Regex": "[A-Za-z]+|[0-9]+|\\\\s+"},
                "behavior": "Isolated",
                "invert": false
              }
            ]
          },
          "model": {
            "vocab": {
              "a": 10,
              "b": 11,
              "c": 12,
              "ab": 13,
              "abc": 14,
              "bc": 15,
              "Ġ": 16
            },
            "merges": [
              ["a", "b"],
              "ab c",
              ["a", "b"],
              ["b", "c"]
            ]
          }
        }
        """
        try Data(jsonStr.utf8).write(to: tokURL)

        // Cold build -> writes `.mxbpe` cache.
        let tok1 = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL, cacheDirectory: cacheDir))
        XCTAssertEqual(tok1.bosTokenID, 1)
        XCTAssertEqual(tok1.padTokenID, 2)
        XCTAssertEqual(tok1.vocabSize, 9)
        XCTAssertEqual(tok1.encode("abc"), [14])
        XCTAssertEqual(tok1.encode("bc"), [15])
        XCTAssertEqual(tok1.encode("ab c"), [13, 16, 12])

        let cached = try FileManager.default.contentsOfDirectory(atPath: cacheDir.path)
            .filter { $0.hasSuffix(".mxbpe") }
        XCTAssertEqual(cached.count, 1)

        // Warm mmap load from `.mxbpe` cache matches bit-for-bit.
        let tok2 = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL, cacheDirectory: cacheDir))
        XCTAssertEqual(tok2.vocabSize, tok1.vocabSize)
        XCTAssertEqual(tok2.encode("abc"), [14])
        XCTAssertEqual(tok2.encode("bc"), [15])
        XCTAssertEqual(tok2.encode("ab c"), [13, 16, 12])

        // Direct mmap load of the `.mxbpe` file also works without JSON.
        let tokDirect = try XCTUnwrap(ByteLevelBPETokenizer(url: cacheDir.appendingPathComponent(cached[0])))
        XCTAssertEqual(tokDirect.encode("abc"), [14])
    }

    func testLiveProductionMmapDecoderLexiconBitExactParity() throws {
        let liveURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/MixedInput/models/neural/decoder_lexicon.bin")
        guard FileManager.default.fileExists(atPath: liveURL.path) else {
            throw XCTSkip("Live decoder_lexicon.bin not installed")
        }

        let mapped = try XCTUnwrap(MmapDecoderLexicon.load(from: liveURL))
        let rawData = try Data(contentsOf: liveURL, options: .mappedIfSafe)

        // Spot-check sampled bigrams and phrases directly against the raw G15L stream.
        rawData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var off = 4
            let defBg = Double(raw.loadUnaligned(fromByteOffset: off, as: Float32.self))
            XCTAssertEqual(mapped.defaultBgLP, defBg, accuracy: 1e-6)
            off += 4
            let nBg = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
            off += 4

            // Check 5,000 strided bigrams for bit-exact Float equality.
            let bgStride = max(1, nBg / 5000)
            for i in stride(from: 0, to: nBg, by: bgStride) {
                let entryOff = off + i * 8
                let k = raw.loadUnaligned(fromByteOffset: entryOff, as: UInt32.self)
                let v = raw.loadUnaligned(fromByteOffset: entryOff + 4, as: Float32.self)
                let got = mapped.bigramLogProb(for: k)
                XCTAssertEqual(got?.bitPattern, v.bitPattern, "Bigram mismatch at index \(i)")
            }
            off += nBg * 8

            let nPh = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
            off += 4
            var checkedPhrases = 0
            let phStride = max(1, nPh / 2000)
            for i in 0..<nPh {
                let blen = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt16.self))
                off += 2
                let slice = UnsafeBufferPointer(start: base.advanced(by: off).assumingMemoryBound(to: UInt8.self), count: blen)
                let word = String(decoding: slice, as: UTF8.self)
                off += blen
                let val = raw.loadUnaligned(fromByteOffset: off, as: Float32.self)
                off += 4
                if i % phStride == 0 {
                    let count = word.unicodeScalars.count
                    if count >= 2 && count <= 7 {
                        let got = mapped.longestSuffixBonus(of: word)
                        XCTAssertEqual(got, Double(val), accuracy: 1e-5, "Phrase mismatch for \(word)")
                        checkedPhrases += 1
                    }
                }
            }
            XCTAssertGreaterThan(checkedPhrases, 1000)
        }
    }

    private func buildSyntheticMultiStageTokenizerJSON() throws -> Data {
        var bs: [Int] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs = bs
        var n = 0
        let present = Set(bs)
        for b in 0..<256 {
            if !present.contains(b) {
                bs.append(b)
                cs.append(256 + n)
                n += 1
            }
        }
        var byteToStr = Array(repeating: "", count: 256)
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                byteToStr[b] = String(scalar)
            }
        }

        var vocab: [String: Int] = [:]
        var nextID = 10
        for b in 0..<256 {
            vocab[byteToStr[b]] = nextID
            nextID += 1
        }

        var merges: [[String]] = []
        func addMergeChain(_ text: String) {
            let syms = text.utf8.map { byteToStr[Int($0)] }
            guard syms.count >= 2 else { return }
            var cur = syms[0]
            for i in 1..<syms.count {
                let rhs = syms[i]
                let merged = cur + rhs
                if vocab[merged] == nil {
                    vocab[merged] = nextID
                    nextID += 1
                }
                merges.append([cur, rhs])
                cur = merged
            }
        }

        for word in [
            "testing", "test", "ing", "cache", "cached", "memory", "world",
            "'re", "'ve", "'ll", "'t", "  ", "123", "456",
            "你", "好", "世", "界", "测", "试", "系", "统", "缓", "存", "上", "文",
        ] {
            addMergeChain(word)
        }

        let payload: [String: Any] = [
            "added_tokens": [
                ["id": 1, "content": "<｜hy_begin▁of▁sentence｜>"],
                ["id": 2, "content": "<｜hy_▁pad▁｜>"],
            ],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    [
                        "type": "Split",
                        "pattern": [
                            "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                        ],
                        "behavior": "Isolated",
                        "invert": false,
                    ],
                    [
                        "type": "Split",
                        "pattern": [
                            "Regex": "\\p{Han}"
                        ],
                        "behavior": "Isolated",
                        "invert": false,
                    ],
                ],
            ],
            "model": [
                "vocab": vocab,
                "merges": merges,
            ],
        ]
        return try JSONSerialization.data(withJSONObject: payload, options: [])
    }

    private func makeMixedContext(targetChars: Int, suffix: String = "") -> String {
        guard targetChars > 0 else { return "" }
        let unit = "我在测试 MixedInput 2026 系统的 Prefix KV-Cache，we're verifying 123456 cache hits & boundary merges. "
        var out = ""
        while out.count < targetChars {
            out.append(unit)
        }
        let prefixLen = max(0, targetChars - suffix.count)
        return String(out.prefix(prefixLen)) + suffix
    }

    func testPreparedContextIncrementalEncodingSyntheticParity() throws {
        let dir = try makeTempDir("mxbpe-prepared-parity")
        let cacheDir = dir.appendingPathComponent("cache", isDirectory: true)
        let tokURL = dir.appendingPathComponent("rescorer_tokenizer.json")
        try buildSyntheticMultiStageTokenizerJSON().write(to: tokURL)

        let tok = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL, cacheDirectory: cacheDir))

        let pureCJK = String(repeating: "测试系统缓存上文", count: 6) // 48 chars, single stage-0 piece (<= 2 fallback)
        let contexts: [String] = [
            "",
            pureCJK,
            "we'",
            "hello   ",
            "test",
            "num 12",
            makeMixedContext(targetChars: 48, suffix: "   "),
            makeMixedContext(targetChars: 48, suffix: "we'"),
            makeMixedContext(targetChars: 48, suffix: "test"),
            makeMixedContext(targetChars: 192, suffix: "   "),
            makeMixedContext(targetChars: 192, suffix: "don'"),
            makeMixedContext(targetChars: 192, suffix: "cache"),
            makeMixedContext(targetChars: 192, suffix: " 12"),
            makeMixedContext(targetChars: 384, suffix: "   "),
            makeMixedContext(targetChars: 384, suffix: "test"),
            makeMixedContext(targetChars: 384, suffix: "\n上文"),
        ]

        let candidates: [String] = [
            "",
            "ing",
            "re",
            "t",
            "d",
            "34",
            " world",
            "   memory cache 没释放",
            "测试系统",
            "\n换行测试",
        ]

        // Pure continuous CJK has <= 2 stage-0 pieces and must safely fall back with empty stablePrefixIDs.
        let preparedCJK = tok.prepareContext(for: pureCJK)
        XCTAssertTrue(preparedCJK.stablePrefixIDs.isEmpty)
        XCTAssertEqual(preparedCJK.boundaryTail, pureCJK)
        XCTAssertEqual(preparedCJK.fullTokenIDs, tok.encode(pureCJK))

        // Multi-piece 192-char context must freeze a non-empty stable prefix and keep a short boundary tail.
        let sample192 = makeMixedContext(targetChars: 192, suffix: "   ")
        let prepared192 = tok.prepareContext(for: sample192)
        XCTAssertFalse(prepared192.stablePrefixIDs.isEmpty)
        XCTAssertLessThan(prepared192.boundaryTail.count, sample192.count)

        for ctx in contexts {
            let prepared = tok.prepareContext(for: ctx)
            XCTAssertEqual(prepared.fullTokenIDs, tok.encode(ctx), "fullTokenIDs mismatch for ctx len=\(ctx.count)")

            for cand in candidates {
                let expected = tok.encode(ctx + cand)
                let actual = tok.encode(candidate: cand, appendingTo: prepared)
                XCTAssertEqual(
                    actual,
                    expected,
                    "Incremental encode mismatch for ctx len=\(ctx.count), cand='\(cand)'"
                )

                let dropCounts = [
                    0,
                    1,
                    prepared.stablePrefixIDs.count,
                    prepared.stablePrefixIDs.count + 1,
                    expected.count + 5,
                ]
                for drop in dropCounts {
                    let expectedDropped = drop >= expected.count ? [] : Array(expected.dropFirst(drop))
                    let actualDropped = tok.encode(
                        candidate: cand,
                        appendingTo: prepared,
                        dropLeadingCount: drop
                    )
                    XCTAssertEqual(
                        actualDropped,
                        expectedDropped,
                        "dropLeadingCount=\(drop) mismatch for ctx len=\(ctx.count), cand='\(cand)'"
                    )
                }
            }
        }
    }

    func testLiveProductionTokenizerPreparedContextParity() throws {
        let liveTokURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/MixedInput/models/neural/rescorer_tokenizer.json")
        guard FileManager.default.fileExists(atPath: liveTokURL.path) else {
            throw XCTSkip("Live rescorer_tokenizer.json not installed")
        }

        let tok = try XCTUnwrap(ByteLevelBPETokenizer(url: liveTokURL))
        let contexts: [String] = [
            "",
            String(repeating: "今天天气不错", count: 8), // 48 chars pure CJK
            makeMixedContext(targetChars: 48, suffix: "   "),
            makeMixedContext(targetChars: 192, suffix: "we'"),
            makeMixedContext(targetChars: 192, suffix: "cache"),
            makeMixedContext(targetChars: 384, suffix: " 12"),
            makeMixedContext(targetChars: 384, suffix: "   "),
        ]
        let candidates: [String] = [
            "",
            "re",
            "d",
            "345",
            " memory cache 没释放",
            "美食坊",
            "把告警推到 Slack 频道",
            "\n继续测试",
        ]

        for ctx in contexts {
            let prepared = tok.prepareContext(for: ctx)
            XCTAssertEqual(prepared.fullTokenIDs, tok.encode(ctx))
            for cand in candidates {
                let expected = tok.encode(ctx + cand)
                let actual = tok.encode(candidate: cand, appendingTo: prepared)
                XCTAssertEqual(actual, expected, "Live tokenizer mismatch for ctx len=\(ctx.count), cand='\(cand)'")

                if expected.count > 4 {
                    let drop = min(expected.count - 1, max(1, prepared.stablePrefixIDs.count))
                    XCTAssertEqual(
                        tok.encode(candidate: cand, appendingTo: prepared, dropLeadingCount: drop),
                        Array(expected.dropFirst(drop))
                    )
                }
            }
        }
    }

    func testPreparedContextEncodingBenchmarkAndLockReduction() throws {
        let dir = try makeTempDir("mxbpe-prepared-bench")
        let cacheDir = dir.appendingPathComponent("cache", isDirectory: true)
        let tokURL = dir.appendingPathComponent("rescorer_tokenizer.json")
        try buildSyntheticMultiStageTokenizerJSON().write(to: tokURL)

        let candidates: [String] = [
            "memory cache 没释放",
            "memory cache 美食坊",
            "testing boundary merge",
            "cached prefix tokens",
            "系统缓存命中率",
            "上文预分词前缀",
            "123456 benchmark",
            "world 2026",
        ]

        for ctxLen in [192, 384] {
            let ctx = makeMixedContext(targetChars: ctxLen, suffix: "test")
            let iterations = 20

            // Baseline: full encode(ctx + cand) on each candidate with a fresh context per iteration.
            let baselineTok = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL, cacheDirectory: cacheDir))
            // Warm pieceCache so we measure steady-state keystroke hot path.
            for cand in candidates {
                _ = baselineTok.encode(ctx + cand)
            }
            let baseLocksBefore = baselineTok.cacheLockAcquisitionCount
            let baseStart = DispatchTime.now().uptimeNanoseconds
            var baselineSample: [[Int32]] = []
            for iter in 0..<iterations {
                let iterCtx = "\(iter) " + String(ctx.dropFirst(2))
                var batch: [[Int32]] = []
                batch.reserveCapacity(candidates.count)
                for cand in candidates {
                    batch.append(baselineTok.encode(iterCtx + cand))
                }
                if iter == iterations - 1 {
                    baselineSample = batch
                }
            }
            let baseElapsedUs = Double(DispatchTime.now().uptimeNanoseconds &- baseStart) / 1_000.0
            let baseLocksDelta = baselineTok.cacheLockAcquisitionCount - baseLocksBefore

            // Optimized: prepareContext once per context, then encode(candidate:appendingTo:) per candidate.
            let optTok = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL, cacheDirectory: cacheDir))
            let warmPrepared = optTok.prepareContext(for: ctx)
            for cand in candidates {
                _ = optTok.encode(candidate: cand, appendingTo: warmPrepared)
            }
            let optLocksBefore = optTok.cacheLockAcquisitionCount
            let optStart = DispatchTime.now().uptimeNanoseconds
            var optSample: [[Int32]] = []
            for iter in 0..<iterations {
                let iterCtx = "\(iter) " + String(ctx.dropFirst(2))
                let prepared = optTok.prepareContext(for: iterCtx)
                var batch: [[Int32]] = []
                batch.reserveCapacity(candidates.count)
                for cand in candidates {
                    batch.append(optTok.encode(candidate: cand, appendingTo: prepared))
                }
                if iter == iterations - 1 {
                    optSample = batch
                }
            }
            let optElapsedUs = Double(DispatchTime.now().uptimeNanoseconds &- optStart) / 1_000.0
            let optLocksDelta = optTok.cacheLockAcquisitionCount - optLocksBefore

            XCTAssertEqual(optSample, baselineSample, "Benchmark parity mismatch for ctxLen=\(ctxLen)")
            XCTAssertLessThan(
                optLocksDelta,
                baseLocksDelta,
                "PreparedContext incremental encoding must acquire cacheLock fewer times than full encode (ctxLen=\(ctxLen))"
            )

            print(
                "[Bench ctx=\(ctxLen), 8 cands x \(iterations)] " +
                "full=\(String(format: "%.1f", baseElapsedUs))us (locks=\(baseLocksDelta)) " +
                "vs prepared=\(String(format: "%.1f", optElapsedUs))us (locks=\(optLocksDelta))"
            )
        }
    }
}
