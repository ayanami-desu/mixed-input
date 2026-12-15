import Foundation
import XCTest
@testable import MixedCore

final class MmapNeuralAssetsTests: XCTestCase {
    private func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock {
            try? FileManager.default.removeItem(at: dir)
        }
        return dir
    }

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
        let dir = try makeTempDir(prefix: "mxdl-test")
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
        let dir = try makeTempDir(prefix: "mxbpe-test")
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
}
