import Foundation
import XCTest
@testable import MixedCore

final class MmapBinaryBoundsValidationTests: XCTestCase {
    // MARK: - Little-Endian Buffer Helpers

    private func writeU16(_ val: UInt16, at offset: Int, in data: inout Data) {
        var le = val.littleEndian
        data.replaceSubrange(offset..<(offset + 2), with: Data(bytes: &le, count: 2))
    }

    private func writeU32(_ val: UInt32, at offset: Int, in data: inout Data) {
        var le = val.littleEndian
        data.replaceSubrange(offset..<(offset + 4), with: Data(bytes: &le, count: 4))
    }

    private func writeI32(_ val: Int32, at offset: Int, in data: inout Data) {
        var le = val.littleEndian
        data.replaceSubrange(offset..<(offset + 4), with: Data(bytes: &le, count: 4))
    }

    private func writeU64(_ val: UInt64, at offset: Int, in data: inout Data) {
        var le = val.littleEndian
        data.replaceSubrange(offset..<(offset + 8), with: Data(bytes: &le, count: 8))
    }

    // MARK: - Shared Helper Tests

    func testMmapBinaryBoundsCheckedConversionsAndArithmetic() {
        XCTAssertEqual(MmapBinaryBounds.exactOffset(0), 0)
        XCTAssertEqual(MmapBinaryBounds.exactOffset(UInt64(Int.max)), Int.max)
        XCTAssertNil(MmapBinaryBounds.exactOffset(0x8000_0000_0000_0000))
        XCTAssertNil(MmapBinaryBounds.exactOffset(UInt64.max))

        XCTAssertEqual(MmapBinaryBounds.checkedByteRange(offset: 64, byteCount: 8, limit: 72), 72)
        XCTAssertNil(MmapBinaryBounds.checkedByteRange(offset: 64, byteCount: 8, limit: 71))
        XCTAssertNil(MmapBinaryBounds.checkedByteRange(offset: Int.max, byteCount: 1, limit: Int.max))
        XCTAssertNil(MmapBinaryBounds.checkedByteRange(offset: -1, byteCount: 4, limit: 16))
        XCTAssertFalse(MmapBinaryBounds.hasHeadroom(offset: 128, bytes: 8, limit: 128))
        XCTAssertTrue(MmapBinaryBounds.hasHeadroom(offset: 120, bytes: 8, limit: 128))

        XCTAssertEqual(MmapBinaryBounds.checkedSectionEnd(offset: 64, count: 10, elementSize: 8, limit: 144), 144)
        XCTAssertNil(MmapBinaryBounds.checkedSectionEnd(offset: 64, count: 10, elementSize: 8, limit: 143))
        XCTAssertNil(MmapBinaryBounds.checkedSectionEnd(offset: 64, count: Int(UInt32.max), elementSize: Int(UInt32.max), limit: Int.max))
        XCTAssertNil(MmapBinaryBounds.checkedSectionEnd(offset: Int.max - 4, count: 1, elementSize: 8, limit: Int.max))
    }

    // MARK: - MXDL01 (MmapDecoderLexicon)

    private func buildCraftedMXDL(
        bgCap: UInt32 = 0,
        nodeCount: UInt32,
        edgeCount: UInt32,
        edges: [(scalar: UInt32, targetNode: UInt32)],
        bgOffOverride: UInt64? = nil,
        nodesOffOverride: UInt64? = nil,
        edgesOffOverride: UInt64? = nil,
        declaredSizeOverride: UInt64? = nil
    ) -> Data {
        let headerSize = 96
        let bgOff = headerSize
        let nodesOff = bgOff
        let nodesBytes = Int(nodeCount) * 12
        let edgesOff = ((nodesOff + nodesBytes) + 7) & ~7
        let edgesBytes = Int(edgeCount) * 8
        let totalSize = ((edgesOff + edgesBytes) + 7) & ~7

        var data = Data(count: totalSize)
        writeU64(0x00_00_31_30_4C_44_58_4D, at: 0, in: &data) // "MXDL01\0\0"
        writeU32(1, at: 8, in: &data)                        // version
        writeU32(Float(-8.0).bitPattern, at: 16, in: &data)  // defaultBgLP
        writeU32(bgCap, at: 20, in: &data)
        writeU32(nodeCount, at: 24, in: &data)
        writeU32(edgeCount, at: 28, in: &data)
        writeU64(bgOffOverride ?? UInt64(bgOff), at: 32, in: &data)
        writeU64(nodesOffOverride ?? UInt64(nodesOff), at: 40, in: &data)
        writeU64(edgesOffOverride ?? UInt64(edgesOff), at: 48, in: &data)
        writeU64(declaredSizeOverride ?? UInt64(totalSize), at: 56, in: &data)

        if nodeCount > 0 {
            // Root node 0: childStart = 0, childCount = edges.count, bonus = NaN
            writeU32(0, at: nodesOff, in: &data)
            writeU32(UInt32(edges.count), at: nodesOff + 4, in: &data)
            writeU32(Float.nan.bitPattern, at: nodesOff + 8, in: &data)
        }
        for (i, e) in edges.enumerated() where i < Int(edgeCount) {
            let eOff = edgesOff + i * 8
            writeU32(e.scalar, at: eOff, in: &data)
            writeU32(e.targetNode, at: eOff + 4, in: &data)
        }
        return data
    }

    func testMmapDecoderLexiconRejectsOutOfRangeEdgeTargetInLinearAndBinarySearch() throws {
        let dir = try makeTempDir("mxdl-oob-edge")

        // 1. Linear scan branch (count <= 8): nodeCount = 1, edgeCount = 1, targetNode = 0xFFFF_FFFF.
        let linearURL = dir.appendingPathComponent("linear_oob.mxdl")
        let linearData = buildCraftedMXDL(
            nodeCount: 1,
            edgeCount: 1,
            edges: [(scalar: UInt32(UnicodeScalar("a").value), targetNode: 0xFFFF_FFFF)]
        )
        try linearData.write(to: linearURL)
        let linearLex = try XCTUnwrap(MmapDecoderLexicon.load(from: linearURL))
        XCTAssertEqual(linearLex.longestSuffixBonus(of: "aa"), 0.0)

        // 2. Binary search branch (count > 8): 10 sorted edges, 'a' -> 0xFFFF_FFFF and 'b' -> nodeCount (1).
        let binaryURL = dir.appendingPathComponent("binary_oob.mxdl")
        var edges: [(UInt32, UInt32)] = []
        for offset in 0..<10 {
            let scalar = UInt32(UnicodeScalar("a").value) + UInt32(offset)
            let target: UInt32 = (offset == 0) ? 0xFFFF_FFFF : 1
            edges.append((scalar, target))
        }
        let binaryData = buildCraftedMXDL(nodeCount: 1, edgeCount: 10, edges: edges)
        try binaryData.write(to: binaryURL)
        let binaryLex = try XCTUnwrap(MmapDecoderLexicon.load(from: binaryURL))
        XCTAssertEqual(binaryLex.longestSuffixBonus(of: "aa"), 0.0)
        XCTAssertEqual(binaryLex.longestSuffixBonus(of: "bb"), 0.0)
    }

    func testMmapDecoderLexiconRejectsBit63AndOverflowingHeaders() throws {
        let dir = try makeTempDir("mxdl-header-overflow")
        let highBit: UInt64 = 0x8000_0000_0000_0000

        let cases: [(String, Data)] = [
            ("bgOff_bit63", buildCraftedMXDL(nodeCount: 0, edgeCount: 0, edges: [], bgOffOverride: highBit)),
            ("nodesOff_bit63", buildCraftedMXDL(nodeCount: 0, edgeCount: 0, edges: [], nodesOffOverride: highBit)),
            ("edgesOff_bit63", buildCraftedMXDL(nodeCount: 0, edgeCount: 0, edges: [], edgesOffOverride: highBit)),
            ("declaredSize_bit63", buildCraftedMXDL(nodeCount: 0, edgeCount: 0, edges: [], declaredSizeOverride: highBit)),
            ("bgCap_overflow", buildCraftedMXDL(bgCap: 1 << 31, nodeCount: 0, edgeCount: 0, edges: [])),
            ("edgesOff_add_overflow", buildCraftedMXDL(nodeCount: 0, edgeCount: 1, edges: [], edgesOffOverride: UInt64(Int.max - 7))),
        ]

        for (name, payload) in cases {
            let url = dir.appendingPathComponent("\(name).mxdl")
            try payload.write(to: url)
            XCTAssertNil(MmapDecoderLexicon.load(from: url), "Expected nil for malformed MXDL01 case '\(name)'")
        }
    }

    // MARK: - MXLEX01 (MmapLexicon + MmapLexicon+Fuzzy)

    private func buildMinimalMXLEX(
        symBucketEntries: [UInt32],
        includeValidTestEntry: Bool = true
    ) -> Data {
        let blobText = Array("tesx".utf8)
        let enCnt = includeValidTestEntry ? 1 : 0
        let symDatN = 512
        let symBktN = symBucketEntries.count

        let o0 = 64                                            // ShuangpinBitmap (88B)
        let o1 = ((o0 + 88) + 7) & ~7                          // CnDAT (8B header, 0 units)
        let o2 = o1 + 8                                        // CnPool (0 entries)
        let o3 = o2                                            // CnInit (26 * 248 = 6448B)
        let o4 = ((o3 + 26 * (8 + 20 * 12)) + 7) & ~7          // CnOdd (8B header, 0 entries)
        let o5 = o4 + 8                                        // EnDAT (8B header, 0 units)
        let o6 = o5 + 8                                        // EnPool (enCnt * 12B)
        let o7 = ((o6 + enCnt * 12) + 7) & ~7                  // SymDAT + SymBkt
        let o8 = ((o7 + 8 + symDatN * 4 + symBktN * 4) + 7) & ~7 // StringBlob
        let totalSize = o8 + blobText.count

        var data = Data(count: totalSize)
        writeU64(0x00_31_30_58_45_4C_58_4D, at: 0, in: &data) // "MXLEX01\0"
        writeU32(1, at: 8, in: &data)                        // version
        writeU32(0, at: 12, in: &data)                       // crc32 (unchecked when verifyChecksum: false)
        writeU32(UInt32(totalSize), at: 16, in: &data)
        writeU32(0, at: 20, in: &data)                       // cnEntryCount
        writeU32(UInt32(enCnt), at: 24, in: &data)           // enEntryCount

        let offsets = [o0, o1, o2, o3, o4, o5, o6, o7, o8]
        for (i, off) in offsets.enumerated() {
            writeU32(UInt32(off), at: 28 + i * 4, in: &data)
        }

        // EnPool[0]: "tesx" (isEnglish)
        if includeValidTestEntry {
            writeU32(0, at: o6, in: &data)                   // textOffset
            writeU16(UInt16(blobText.count), at: o6 + 4, in: &data)
            writeU16(EntryFlags.isEnglish.rawValue, at: o6 + 6, in: &data)
            writeU16(UInt16(bitPattern: Int16(-1024)), at: o6 + 8, in: &data)
            data.replaceSubrange(o8..<(o8 + blobText.count), with: blobText)
        }

        // SymDAT header: symDatN, symBktN
        writeU32(UInt32(symDatN), at: o7, in: &data)
        writeU32(UInt32(symBktN), at: o7 + 4, in: &data)

        // Encode key "test" in SymDAT pointing to bucket slice [0, symBktN).
        let symDatOff = o7 + 8
        let symBktOff = symDatOff + symDatN * 4
        writeU32(0, at: symDatOff + 0 * 4, in: &data)                                      // root: offset 0 -> 't' at 0x74
        writeU32((0x111 << 10) | 0x74, at: symDatOff + 0x74 * 4, in: &data)                // 't' -> 'e' at 0x100
        writeU32((0x53 << 10) | 0x65, at: symDatOff + 0x100 * 4, in: &data)                // 'e' -> 's' at 0x120
        writeU32((0x14 << 10) | 0x73, at: symDatOff + 0x120 * 4, in: &data)                // 's' -> 't' at 0x140
        writeU32((0x20 << 10) | (1 << 8) | 0x74, at: symDatOff + 0x140 * 4, in: &data)     // 't' with leaf at 0x160
        let leafVal: UInt32 = 0x8000_0000 | (UInt32(symBktN) << 24) | 0
        writeU32(leafVal, at: symDatOff + 0x160 * 4, in: &data)

        for (i, idx) in symBucketEntries.enumerated() {
            writeU32(idx, at: symBktOff + i * 4, in: &data)
        }
        return data
    }

    func testMmapLexiconFuzzySkipsOutOfRangeSymSpellBucketIndices() throws {
        let dir = try makeTempDir("mxlex-oob-sym")

        // 1. Only out-of-range indices (0xFFFF_FFFF and enEntryCount == 1).
        let oobOnlyURL = dir.appendingPathComponent("oob_only.bin")
        try buildMinimalMXLEX(symBucketEntries: [0xFFFF_FFFF, 1], includeValidTestEntry: true).write(to: oobOnlyURL)
        let oobOnlyLex = try XCTUnwrap(MmapLexicon(url: oobOnlyURL))
        XCTAssertTrue(oobOnlyLex.lookupEnglishFuzzy(key: "test").isEmpty)

        var steppedHits: [(Int, [String])] = []
        let queryBytes = Array("test".utf8)
        queryBytes.withUnsafeBufferPointer { buf in
            oobOnlyLex.stepEnglishFuzzyMatches(rawBytes: buf, lowerBytes: buf, startingAt: 0, maxLength: 4, minLength: 4) { len, hits in
                steppedHits.append((len, hits.map(\.entry.text)))
            }
        }
        XCTAssertTrue(steppedHits.isEmpty)

        // 2. Mixed bucket: out-of-range 0xFFFF_FFFF + valid index 0 ("tesx") -> skips invalid, returns "tesx".
        let mixedURL = dir.appendingPathComponent("mixed_oob.bin")
        try buildMinimalMXLEX(symBucketEntries: [0xFFFF_FFFF, 1, 0], includeValidTestEntry: true).write(to: mixedURL)
        let mixedLex = try XCTUnwrap(MmapLexicon(url: mixedURL))
        XCTAssertEqual(mixedLex.lookupEnglishFuzzy(key: "test").first?.entry.text, "tesx")

        steppedHits.removeAll()
        queryBytes.withUnsafeBufferPointer { buf in
            mixedLex.stepEnglishFuzzyMatches(rawBytes: buf, lowerBytes: buf, startingAt: 0, maxLength: 4, minLength: 4) { len, hits in
                steppedHits.append((len, hits.map(\.entry.text)))
            }
        }
        XCTAssertEqual(steppedHits.first?.0, 4)
        XCTAssertEqual(steppedHits.first?.1, ["tesx"])
    }

    func testMmapLexiconRejectsSectionOffsetsWithout8ByteHeadroom() throws {
        let dir = try makeTempDir("mxlex-headroom")
        let baseData = buildMinimalMXLEX(symBucketEntries: [0], includeValidTestEntry: true)
        // Align file size to 8 bytes so `o[k] == fileSize` passes the `(o & 7) == 0` alignment check.
        let alignedSize = (baseData.count + 7) & ~7
        var aligned = Data(count: alignedSize)
        aligned.replaceSubrange(0..<baseData.count, with: baseData)
        writeU32(UInt32(alignedSize), at: 16, in: &aligned)

        // Setting o[1], o[4], o[5], or o[7] to `fileSize` previously read 4-8 bytes past EOF before bounds checks.
        for sectionIdx in [1, 4, 5, 7] {
            var bad = aligned
            writeU32(UInt32(alignedSize), at: 28 + sectionIdx * 4, in: &bad)
            let url = dir.appendingPathComponent("headroom_o\(sectionIdx).bin")
            try bad.write(to: url)
            XCTAssertNil(MmapLexicon(url: url), "Expected nil when o[\(sectionIdx)] == fileSize")
        }
    }

    // MARK: - MXBPE01 (ByteLevelBPETokenizer)

    private func buildCraftedMXBPE(
        vocabSize: UInt32 = 16,
        mergeCap: UInt32 = 0,
        regexCount: UInt32 = 1,
        byteOffOverride: UInt64? = nil,
        regexOffOverride: UInt64? = nil,
        mergeOffOverride: UInt64? = nil,
        declaredSizeOverride: UInt64? = nil
    ) -> Data {
        let headerSize = 96
        let byteTableSize = 256 * 4
        let byteOff = headerSize
        let regexOff = byteOff + byteTableSize
        let pattern = Array("[a-z]+".utf8)
        let mergeOff = ((regexOff + 4 + pattern.count) + 7) & ~7
        let totalSize = mergeOff

        var data = Data(count: totalSize)
        writeU64(0x00_31_30_45_50_42_58_4D, at: 0, in: &data) // "MXBPE01\0"
        writeU32(1, at: 8, in: &data)                        // version
        writeU32(vocabSize, at: 12, in: &data)
        writeI32(1, at: 16, in: &data)                       // bos
        writeI32(2, at: 20, in: &data)                       // pad
        writeU32(mergeCap, at: 24, in: &data)
        writeU32(regexCount, at: 28, in: &data)
        writeU64(byteOffOverride ?? UInt64(byteOff), at: 32, in: &data)
        writeU64(regexOffOverride ?? UInt64(regexOff), at: 40, in: &data)
        writeU64(mergeOffOverride ?? UInt64(mergeOff), at: 48, in: &data)
        writeU64(declaredSizeOverride ?? UInt64(totalSize), at: 56, in: &data)

        writeU32(UInt32(pattern.count), at: regexOff, in: &data)
        data.replaceSubrange((regexOff + 4)..<(regexOff + 4 + pattern.count), with: pattern)
        return data
    }

    func testByteLevelBPETokenizerRejectsBit63AndOverflowingHeaders() throws {
        let dir = try makeTempDir("mxbpe-header-overflow")
        let highBit: UInt64 = 0x8000_0000_0000_0000
        let zeroSHA = Array(repeating: UInt8(0), count: 32)

        // matchesHeader must return false without trapping when declaredSize has bit 63 set.
        let bit63Declared = buildCraftedMXBPE(declaredSizeOverride: highBit)
        XCTAssertFalse(ByteLevelBPETokenizer.matchesHeader(bit63Declared as NSData, expectedSourceSHA256: zeroSHA))

        let cases: [(String, Data)] = [
            ("byteOff_bit63", buildCraftedMXBPE(byteOffOverride: highBit)),
            ("regexOff_bit63", buildCraftedMXBPE(regexOffOverride: highBit)),
            ("mergeOff_bit63", buildCraftedMXBPE(mergeOffOverride: highBit)),
            ("declaredSize_bit63", bit63Declared),
            ("mergeCap_overflow", buildCraftedMXBPE(mergeCap: 1 << 31)),
            ("mergeOff_add_overflow", buildCraftedMXBPE(mergeCap: 1, mergeOffOverride: UInt64(Int.max - 7))),
            ("regexCount_huge", buildCraftedMXBPE(regexCount: 0xFFFF_FFFF)),
        ]

        for (name, payload) in cases {
            let url = dir.appendingPathComponent("\(name).mxbpe")
            try payload.write(to: url)
            XCTAssertNil(ByteLevelBPETokenizer(url: url), "Expected nil for malformed MXBPE01 case '\(name)'")
        }
    }

    // MARK: - MXEMB01 (MmapEmbeddingTable)

    private func buildCraftedMXEMB(
        vocab: UInt32,
        dim: UInt32,
        sOff: UInt64,
        wOff: UInt64,
        totalSize: Int = 128
    ) -> Data {
        var data = Data(count: max(64, totalSize))
        data.replaceSubrange(0..<8, with: Array("MXEMB01\0".utf8))
        writeU32(1, at: 8, in: &data)  // version
        writeU32(vocab, at: 12, in: &data)
        writeU32(dim, at: 16, in: &data)
        writeU32(1, at: 20, in: &data) // dtype
        writeU64(sOff, at: 24, in: &data)
        writeU64(wOff, at: 32, in: &data)
        return data
    }

    func testMmapEmbeddingTableValidAndMalformedHeaders() throws {
        let dir = try makeTempDir("mxemb-header-overflow")
        let highBit: UInt64 = 0x8000_0000_0000_0000

        // Valid minimal MXEMB01: vocab=4, dim=8, sOff=64, wOff=72, total=72+32=104.
        let validURL = dir.appendingPathComponent("valid.bin")
        try buildCraftedMXEMB(vocab: 4, dim: 8, sOff: 64, wOff: 72, totalSize: 104).write(to: validURL)
        let validTable = try XCTUnwrap(MmapEmbeddingTable(url: validURL))
        XCTAssertEqual(validTable.vocabSize, 4)
        XCTAssertEqual(validTable.hiddenDim, 8)

        let cases: [(String, Data)] = [
            ("sOff_bit63", buildCraftedMXEMB(vocab: 4, dim: 8, sOff: highBit, wOff: 72)),
            ("wOff_bit63", buildCraftedMXEMB(vocab: 4, dim: 8, sOff: 64, wOff: highBit)),
            ("vocab_dim_mul_overflow", buildCraftedMXEMB(vocab: 0xFFFF_FFFF, dim: 0xFFFF_FFFF, sOff: 64, wOff: 64 + 0xFFFF_FFFF * 2)),
            ("wOff_add_overflow", buildCraftedMXEMB(vocab: 4, dim: 8, sOff: 64, wOff: UInt64(Int.max - 8))),
            ("sOff_add_overflow", buildCraftedMXEMB(vocab: 4, dim: 8, sOff: UInt64(Int.max - 4), wOff: UInt64(Int.max))),
            ("truncated_weights", buildCraftedMXEMB(vocab: 4, dim: 8, sOff: 64, wOff: 72, totalSize: 103)),
        ]

        for (name, payload) in cases {
            let url = dir.appendingPathComponent("\(name).bin")
            try payload.write(to: url)
            XCTAssertNil(MmapEmbeddingTable(url: url), "Expected nil for malformed MXEMB01 case '\(name)'")
        }
    }
}
