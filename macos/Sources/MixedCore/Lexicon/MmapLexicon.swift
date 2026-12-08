import Foundation

/// Compile-time entry attribute flags packed into `UInt16` inside `lexicon.bin` (`Spec A`).
public struct EntryFlags: OptionSet, Sendable, Equatable {
    public let rawValue: UInt16
    public init(rawValue: UInt16) { self.rawValue = rawValue }
    public static let isProper = EntryFlags(rawValue: 1 << 0), isTech = EntryFlags(rawValue: 1 << 1)
    public static let isHighConflict2 = EntryFlags(rawValue: 1 << 2), isAmbiguousTech3 = EntryFlags(rawValue: 1 << 3)
    public static let isParticle = EntryFlags(rawValue: 1 << 4), isMixedCnEn = EntryFlags(rawValue: 1 << 5)
    public static let isLowFreqTitleCase4 = EntryFlags(rawValue: 1 << 6), isKnownTech3 = EntryFlags(rawValue: 1 << 7)
    public static let isFuzzyEligible = EntryFlags(rawValue: 1 << 8), isEnglish = EntryFlags(rawValue: 1 << 9)

    private static let classMap: [CrossLingualClass?] = [
        nil, .llm, .aiConcept, .programmingLang, .frameworkUI, .devOpsInfra, .databaseStorage, .genericTechEn, .genericProseEn,
    ]
    @inline(__always) public var classID: UInt8 { UInt8((rawValue >> 12) & 0xF) }
    public var crossLingualClass: CrossLingualClass? { Int(classID) < Self.classMap.count ? Self.classMap[Int(classID)] : nil }
}

/// Zero-allocation packed entry view inside `lexicon.bin`.
public struct PackedLexiconHit: Sendable, Equatable {
    public let textOffset: UInt32
    public let textLen: UInt16
    public let flags: EntryFlags
    public let scoreQ: Int16
    public static let scoreScale: Double = 1.0 / 1024.0
    @inline(__always) public var score: Double { Double(scoreQ) * Self.scoreScale }
    @inline(__always) public var weight: Double { max(1.0, exp(score + LexiconEntry.logNorm) - 1.0) }
}

/// Lock-free, zero-copy `mmap` reader for Spec A `lexicon.bin` (`MXLEX01\0`).
public final class MmapLexicon: @unchecked Sendable {
    private static let magic: UInt64 = 0x00_31_30_58_45_4C_58_4D, headerSize = 64, entrySize = 12, emptyIndex: UInt32 = 0xFFFF_FFFF

    private let mappedStorage: NSData
    private let basePtr: UnsafeRawPointer
    public let fileSize: Int, crc32: UInt32, cnEntryCount: Int, enEntryCount: Int
    private let spOff, cnDatOff, cnDatN, cnPoolOff, cnInitOff, cnOddKeysOff, cnOddTriplesOff, cnOddN: Int
    private let enDatOff, enDatN, enPoolOff, symDatOff, symDatN, symBktOff, symBktN, blobOff, blobLen: Int

    public init?(url: URL, verifyChecksum: Bool = false) {
        guard let nsData = try? NSData(contentsOf: url, options: .mappedIfSafe), nsData.length >= Self.headerSize else { return nil }
        let b = nsData.bytes
        let u32 = { (o: Int) in Int(Self.u32(b, o)) }
        guard UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 0, as: UInt64.self)) == Self.magic,
              u32(8) == 1, u32(16) == nsData.length else { return nil }
        let o = (0..<9).map { u32(28 + $0 * 4) }
        guard o.allSatisfy({ $0 >= Self.headerSize && $0 <= nsData.length && ($0 & 7) == 0 }) else { return nil }
        let cnCnt = u32(20), enCnt = u32(24), c = [u32(o[1]), u32(o[4]), u32(o[5]), u32(o[7]), u32(o[7] + 4)]
        guard o[0] + 88 <= o[1], o[1] + 8 + c[0] * 4 <= o[2],
              o[2] + cnCnt * Self.entrySize <= o[3], o[3] + 26 * (8 + 20 * Self.entrySize) <= o[4],
              o[4] + 8 + c[1] * 20 <= o[5], o[5] + 8 + c[2] * 4 <= o[6],
              o[6] + enCnt * Self.entrySize <= o[7], o[7] + 8 + c[3] * 4 + c[4] * 4 <= o[8] else { return nil }
        mappedStorage = nsData; basePtr = b; crc32 = Self.u32(b, 12); fileSize = nsData.length; cnEntryCount = cnCnt; enEntryCount = enCnt
        spOff = o[0]; cnDatOff = o[1] + 8; cnDatN = c[0]; cnPoolOff = o[2]; cnInitOff = o[3]
        cnOddKeysOff = o[4] + 8; cnOddTriplesOff = o[4] + 8 + c[1] * 8; cnOddN = c[1]
        enDatOff = o[5] + 8; enDatN = c[2]; enPoolOff = o[6]
        symDatOff = o[7] + 8; symDatN = c[3]; symBktOff = o[7] + 8 + c[3] * 4; symBktN = c[4]
        blobOff = o[8]; blobLen = nsData.length - o[8]
        if verifyChecksum && !self.verifyChecksum() { return nil }
    }

    public func verifyChecksum() -> Bool {
        guard fileSize >= Self.headerSize else { return false }
        let ptr = basePtr.assumingMemoryBound(to: UInt8.self).advanced(by: Self.headerSize)
        var crc: UInt32 = 0xFFFF_FFFF
        for i in 0..<(fileSize - Self.headerSize) { crc = (crc >> 8) ^ Self.crc32Table[Int((crc ^ UInt32(ptr[i])) & 0xFF)] }
        return withExtendedLifetime(mappedStorage) { (crc ^ 0xFFFF_FFFF) == crc32 }
    }

    @inline(__always) public func isValidShuangpinPair(_ c0: UInt8, _ c1: UInt8) -> Bool {
        let a = Self.lowerASCII(c0), b = Self.lowerASCII(c1)
        return a >= 97 && a <= 122 && b >= 97 && b <= 122 && bitmapBit(Int(a - 97) * 26 + Int(b - 97))
    }
    @inline(__always) public func isValidShuangpinInitial(_ c0: UInt8) -> Bool {
        let a = Self.lowerASCII(c0); return a >= 97 && a <= 122 && bitmapBit(676 + Int(a - 97))
    }
    @inline(__always) private func bitmapBit(_ bit: Int) -> Bool {
        withExtendedLifetime(mappedStorage) {
            (UInt64(littleEndian: basePtr.loadUnaligned(fromByteOffset: spOff + (bit >> 6) * 8, as: UInt64.self)) & (UInt64(1) << (bit & 63))) != 0
        }
    }

    @inline(__always)
    public func decodeString(offset: UInt32, length: UInt16) -> String {
        let off = Int(offset), len = Int(length)
        guard len > 0, off >= 0, off + len <= blobLen else { return "" }
        return withExtendedLifetime(mappedStorage) {
            String(decoding: UnsafeBufferPointer(start: basePtr.assumingMemoryBound(to: UInt8.self).advanced(by: blobOff + off), count: len), as: UTF8.self)
        }
    }

    @inline(__always) public func entry(from hit: PackedLexiconHit) -> LexiconEntry {
        LexiconEntry(text: decodeString(offset: hit.textOffset, length: hit.textLen), weight: hit.weight,
                     isEnglish: hit.flags.contains(.isEnglish), isProperNoun: hit.flags.contains(.isProper))
    }

    // MARK: - Chinese Lookups

    public func forEachChinese(bytes: UnsafeBufferPointer<UInt8>, limit: Int = 6, _ body: (PackedLexiconHit) -> Void) {
        guard limit > 0, !bytes.isEmpty,
              let val = Self.datExactLookupInUnits(basePtr.advanced(by: cnDatOff), unitCount: cnDatN, bytes: bytes) else { return }
        let poolOff = Int(val & 0x3F_FFFF), take = min(limit, min(Int((val >> 22) & 0x1FF), cnEntryCount - poolOff))
        guard take > 0 else { return }
        withExtendedLifetime(mappedStorage) {
            for i in 0..<take { body(Self.readEntry(base: basePtr, poolOffset: cnPoolOff, index: poolOff + i)) }
        }
    }

    @inline(__always)
    public func forEachChinese(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int, limit: Int = 6, _ body: (PackedLexiconHit) -> Void) {
        guard start >= 0, end > start, end <= lowerBytes.count else { return }
        forEachChinese(bytes: UnsafeBufferPointer(rebasing: lowerBytes[start..<end]), limit: limit, body)
    }

    /// Build a `[Character: Set<String>]` map of single-character Hanzi -> valid 2-byte Xiaohe codes
    /// from the 88-byte `ShuangpinBitmap` + `CnDAT` (~410 valid pairs, <1 ms).
    public func buildSingleCharPhoneticMap() -> [Character: Set<String>] {
        var map: [Character: Set<String>] = [:]
        map.reserveCapacity(6_500)
        var pair: [UInt8] = [0, 0]
        for c0 in UInt8(97)...UInt8(122) {
            pair[0] = c0
            for c1 in UInt8(97)...UInt8(122) {
                guard isValidShuangpinPair(c0, c1) else { continue }
                pair[1] = c1
                let code = String(bytes: pair, encoding: .ascii)!
                pair.withUnsafeBufferPointer { buf in
                    forEachChinese(bytes: buf, limit: 128) { hit in
                        let text = decodeString(offset: hit.textOffset, length: hit.textLen)
                        if text.count == 1, let ch = text.first {
                            map[ch, default: []].insert(code)
                        }
                    }
                }
            }
        }
        return map
    }

    public func lookupChinese(bytes: [UInt8], limit: Int = 6) -> [LexiconEntry] { bytes.withUnsafeBufferPointer { b in collect(limit) { forEachChinese(bytes: b, limit: limit, $0) } } }
    public func lookupChinese(spCode: String, limit: Int = 6) -> [LexiconEntry] { withLowerASCII(spCode) { b in collect(limit) { forEachChinese(bytes: b, limit: limit, $0) } } }

    public func forEachChineseInitial(byte: UInt8, limit: Int = 6, _ body: (PackedLexiconHit) -> Void) {
        let lower = Self.lowerASCII(byte); guard limit > 0, lower >= 97 && lower <= 122 else { return }
        let bucketOff = cnInitOff + Int(lower - 97) * (8 + 20 * Self.entrySize)
        withExtendedLifetime(mappedStorage) {
            let count = Int(Self.u32(basePtr, bucketOff))
            for i in 0..<min(limit, min(count, 20)) { body(Self.readEntry(base: basePtr, poolOffset: bucketOff + 8, index: i)) }
        }
    }

    public func lookupChineseInitial(initial: Character, limit: Int = 6) -> [LexiconEntry] {
        guard initial.isASCII, let v = initial.asciiValue else { return [] }
        return collect(min(limit, 20)) { forEachChineseInitial(byte: v, limit: limit, $0) }
    }

    public func forEachChineseOddPrefix(bytes: UnsafeBufferPointer<UInt8>, limit: Int = 3, _ body: (PackedLexiconHit) -> Void) {
        guard limit > 0, bytes.count == 3 || bytes.count == 5 || bytes.count == 7, cnOddN > 0 else { return }
        var acc: UInt64 = 0
        for rawB in bytes { let b = Self.lowerASCII(rawB); guard b >= 97 && b <= 122 else { return }; acc = (acc << 5) | UInt64(b - 96) }
        let target = (acc << 3) | UInt64(bytes.count)
        withExtendedLifetime(mappedStorage) {
            var lo = 0, hi = cnOddN - 1
            while lo <= hi {
                let mid = (lo + hi) >> 1
                let k = UInt64(littleEndian: basePtr.loadUnaligned(fromByteOffset: cnOddKeysOff + mid * 8, as: UInt64.self))
                if k == target {
                    for j in 0..<min(limit, 3) {
                        let idx = Self.u32(basePtr, cnOddTriplesOff + mid * 12 + j * 4)
                        if idx == Self.emptyIndex || Int(idx) >= cnEntryCount { break }
                        body(Self.readEntry(base: basePtr, poolOffset: cnPoolOff, index: Int(idx)))
                    }; return
                }
                if k < target { lo = mid + 1 } else { hi = mid - 1 }
            }
        }
    }

    public func lookupChineseOddPrefix(bytes: [UInt8], limit: Int = 3) -> [LexiconEntry] { bytes.withUnsafeBufferPointer { b in collect(min(limit, 3)) { forEachChineseOddPrefix(bytes: b, limit: limit, $0) } } }
    public func lookupChineseOddPrefix(spPrefix: String, exactCodeLength: Int, limit: Int = 3) -> [LexiconEntry] {
        guard spPrefix.utf8.count >= 3, exactCodeLength == spPrefix.utf8.count + 1 else { return [] }
        return withLowerASCII(spPrefix) { b in collect(min(limit, 3)) { forEachChineseOddPrefix(bytes: b, limit: limit, $0) } }
    }

    // MARK: - English & Mixed CN-EN Trie Stepping

    public func stepEnglishTrie(bytes: UnsafeBufferPointer<UInt8>, startingAt start: Int = 0, maxLength: Int = 24, minLength: Int = 1, _ body: (_ length: Int, _ hit: PackedLexiconHit) -> Void) {
        let end = min(bytes.count, start + maxLength); guard start < end, enDatN > 0 else { return }
        let minIdx = start + max(minLength, 1) - 1
        withExtendedLifetime(mappedStorage) {
            let units = basePtr.advanced(by: enDatOff)
            var unit = Self.u32(units, 0), pos = Self.daOffset(unit)
            for idx in start..<end {
                let b = Self.lowerASCII(bytes[idx]); guard b != 0 else { break }
                pos ^= UInt32(b); guard Int(pos) < enDatN else { break }
                unit = Self.u32(units, Int(pos) * 4); guard (unit & 0x8000_00FF) == UInt32(b) else { break }
                pos ^= Self.daOffset(unit)
                if idx >= minIdx && ((unit >> 8) & 1) == 1 && Int(pos) < enDatN {
                    let leaf = Self.u32(units, Int(pos) * 4)
                    if (leaf & 0x8000_0000) != 0 {
                        let val = leaf & 0x7FFF_FFFF, poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
                        for k in 0..<max(0, cnt) { body(idx - start + 1, Self.readEntry(base: basePtr, poolOffset: enPoolOff, index: poolOff + k)) }
                    }
                }
            }
        }
    }

    public func stepEnglishTrie(bytes: [UInt8], startingAt start: Int = 0, maxLength: Int = 24, _ body: (_ length: Int, _ hit: PackedLexiconHit) -> Void) {
        bytes.withUnsafeBufferPointer { stepEnglishTrie(bytes: $0, startingAt: start, maxLength: maxLength, body) }
    }

    @inline(__always)
    public func hasEnglishExact(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int) -> Bool {
        guard start >= 0, end > start, end <= lowerBytes.count,
              let val = datExactLookup(unitsOffset: enDatOff, unitCount: enDatN, bytes: UnsafeBufferPointer(rebasing: lowerBytes[start..<end])) else {
            return false
        }
        let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
        guard cnt > 0 else { return false }
        return withExtendedLifetime(mappedStorage) {
            for i in 0..<cnt {
                let hit = Self.readEntry(base: basePtr, poolOffset: enPoolOff, index: poolOff + i)
                if hit.flags.contains(.isEnglish) && !hit.flags.contains(.isMixedCnEn) { return true }
            }
            return false
        }
    }

    public func forEachEnglishExact(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int, limit: Int = 4, _ body: (PackedLexiconHit) -> Void) {
        guard limit > 0, start >= 0, end > start, end <= lowerBytes.count,
              let val = datExactLookup(unitsOffset: enDatOff, unitCount: enDatN, bytes: UnsafeBufferPointer(rebasing: lowerBytes[start..<end])) else {
            return
        }
        let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
        guard cnt > 0 else { return }
        withExtendedLifetime(mappedStorage) {
            var emitted = 0
            for i in 0..<cnt {
                let hit = Self.readEntry(base: basePtr, poolOffset: enPoolOff, index: poolOff + i)
                if hit.flags.contains(.isEnglish) && !hit.flags.contains(.isMixedCnEn) {
                    body(hit)
                    emitted += 1
                    if emitted >= limit { break }
                }
            }
        }
    }
    public func lookupEnglish(bytes: UnsafeBufferPointer<UInt8>, limit: Int = 4) -> [LexiconEntry] {
        guard limit > 0, !bytes.isEmpty, let val = datExactLookup(unitsOffset: enDatOff, unitCount: enDatN, bytes: bytes) else { return [] }
        return filterEnSlice(val: val, limit: limit) { $0.contains(.isEnglish) && !$0.contains(.isMixedCnEn) }
    }
    public func lookupEnglish(key: String, limit: Int = 4) -> [LexiconEntry] { withLowerASCII(key) { lookupEnglish(bytes: $0, limit: limit) } }
    public func lookupMixedCnEn(code: String, limit: Int = 4) -> [LexiconEntry] {
        withLowerASCII(code) { buf in
            guard limit > 0, let val = datExactLookup(unitsOffset: enDatOff, unitCount: enDatN, bytes: buf) else { return [] }
            return filterEnSlice(val: val, limit: limit) { $0.contains(.isMixedCnEn) }
        }
    }
    public func lookupMixedCnEnMatches(in lowerBytes: UnsafeBufferPointer<UInt8>, startingAt startIndex: Int, maxLength: Int = 12, limitPerLength: Int = 3) -> [(length: Int, entries: [LexiconEntry])] {
        guard limitPerLength > 0 else { return [] }
        var grouped: [(length: Int, entries: [LexiconEntry])] = []
        stepEnglishTrie(bytes: lowerBytes, startingAt: startIndex, maxLength: maxLength) { length, hit in
            guard hit.flags.contains(.isMixedCnEn) else { return }
            if let last = grouped.indices.last, grouped[last].length == length {
                if grouped[last].entries.count < limitPerLength { grouped[last].entries.append(entry(from: hit)) }
            } else { grouped.append((length, [entry(from: hit)])) }
        }
        return grouped
    }
    public func lookupMixedCnEnMatches(in lowerBytes: [UInt8], startingAt startIndex: Int, maxLength: Int = 12, limitPerLength: Int = 3) -> [(length: Int, entries: [LexiconEntry])] {
        lowerBytes.withUnsafeBufferPointer { lookupMixedCnEnMatches(in: $0, startingAt: startIndex, maxLength: maxLength, limitPerLength: limitPerLength) }
    }

    // MARK: - SymSpell Delete-1 Fuzzy Lookup

    public func lookupEnglishFuzzy(key: String, limit: Int = 3) -> [(entry: LexiconEntry, penalty: Double)] {
        guard limit > 0, key.count >= 4, !key.allSatisfy({ $0.isUppercase }),
              key.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) else { return [] }
        return withLowerASCII(key) { queryBuf in
            lookupEnglishFuzzyNormalized(lowerBuf: queryBuf, limit: limit)
        }
    }

    public func lookupEnglishFuzzy(rawBytes: UnsafeBufferPointer<UInt8>, lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int, limit: Int = 3) -> [(entry: LexiconEntry, penalty: Double)] {
        let len = end - start
        guard limit > 0, len >= 4, start >= 0, end <= rawBytes.count, end <= lowerBytes.count else { return [] }
        var allUpper = true
        for k in start..<end {
            let b = rawBytes[k]
            if b < 65 || b > 90 { allUpper = false }
            let ok = (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95 || b == 46
            if !ok { return [] }
        }
        guard !allUpper else { return [] }
        return lookupEnglishFuzzyNormalized(lowerBuf: UnsafeBufferPointer(rebasing: lowerBytes[start..<end]), limit: limit)
    }

    private func lookupEnglishFuzzyNormalized(lowerBuf queryBuf: UnsafeBufferPointer<UInt8>, limit: Int) -> [(entry: LexiconEntry, penalty: Double)] {
        let qLen = queryBuf.count
        guard qLen >= 4 else { return [] }
        return withExtendedLifetime(mappedStorage) {
            let base = basePtr
            let enUnits = base.advanced(by: enDatOff)
            if let exVal = Self.datExactLookupInUnits(enUnits, unitCount: enDatN, bytes: queryBuf) {
                let poolOff = Int(exVal & 0x3F_FFFF), cnt = min(Int((exVal >> 22) & 0x1FF), enEntryCount - poolOff)
                for i in 0..<max(0, cnt) {
                    let hit = Self.readEntry(base: base, poolOffset: enPoolOff, index: poolOff + i)
                    if hit.flags.contains(.isEnglish) && !hit.flags.contains(.isMixedCnEn) { return [] }
                }
            }
            let symUnits = base.advanced(by: symDatOff)
            var candidates: [UInt32] = []
            @inline(__always) func addIdx(_ idx: UInt32) {
                if !candidates.contains(idx) { candidates.append(idx) }
            }
            @inline(__always) func probeSym(_ delBuf: UnsafeBufferPointer<UInt8>) {
                guard let val = Self.datExactLookupInUnits(symUnits, unitCount: symDatN, bytes: delBuf) else { return }
                let bOff = Int(val & 0xFF_FFFF), cnt = min(Int((val >> 24) & 0x7F), symBktN - bOff)
                for i in 0..<max(0, cnt) { addIdx(Self.u32(base, symBktOff + (bOff + i) * 4)) }
            }
            probeSym(queryBuf)
            withUnsafeTemporaryAllocation(of: UInt8.self, capacity: qLen - 1) { sub in
                for delPos in 0..<qLen {
                    var outIdx = 0
                    for k in 0..<qLen where k != delPos { sub[outIdx] = queryBuf[k]; outIdx += 1 }
                    let subBuf = UnsafeBufferPointer(sub)
                    if let ex = Self.datExactLookupInUnits(enUnits, unitCount: enDatN, bytes: subBuf) {
                        let poolOff = Int(ex & 0x3F_FFFF), cnt = min(Int((ex >> 22) & 0x1FF), enEntryCount - poolOff)
                        for i in 0..<max(0, cnt) { addIdx(UInt32(poolOff + i)) }
                    }
                    probeSym(subBuf)
                }
            }
            guard !candidates.isEmpty else { return [] }
            var scored: [(hit: PackedLexiconHit, penalty: Double, total: Double)] = []
            scored.reserveCapacity(min(candidates.count, 8))
            let blobBase = base.assumingMemoryBound(to: UInt8.self).advanced(by: blobOff)
            for idx in candidates {
                let hit = Self.readEntry(base: base, poolOffset: enPoolOff, index: Int(idx))
                guard hit.flags.contains(.isEnglish), !hit.flags.contains(.isMixedCnEn) else { continue }
                let tOff = Int(hit.textOffset), tLen = Int(hit.textLen)
                guard tLen > 0, tOff + tLen <= blobLen, abs(qLen - tLen) <= 1,
                      let pen = Self.classifySingleEditPenalty(typed: queryBuf, intended: UnsafeBufferPointer(start: blobBase.advanced(by: tOff), count: tLen)) else { continue }
                scored.append((hit, pen, hit.score + pen))
            }
            guard !scored.isEmpty else { return [] }
            scored.sort {
                if abs($0.total - $1.total) > 1e-9 { return $0.total > $1.total }
                return decodeString(offset: $0.hit.textOffset, length: $0.hit.textLen) < decodeString(offset: $1.hit.textOffset, length: $1.hit.textLen)
            }
            return scored.prefix(limit).map { (entry(from: $0.hit), $0.penalty) }
        }
    }

    // MARK: - Helpers

    private func collect(_ limit: Int, _ body: ((PackedLexiconHit) -> Void) -> Void) -> [LexiconEntry] {
        var out: [LexiconEntry] = []; out.reserveCapacity(min(limit, 8)); body { out.append(entry(from: $0)) }; return out
    }

    private func filterEnSlice(val: UInt32, limit: Int, _ pred: (EntryFlags) -> Bool) -> [LexiconEntry] {
        let poolOff = Int(val & 0x3F_FFFF), cnt = min(Int((val >> 22) & 0x1FF), enEntryCount - poolOff)
        var out: [LexiconEntry] = []; out.reserveCapacity(min(limit, max(0, cnt)))
        withExtendedLifetime(mappedStorage) {
            for i in 0..<max(0, cnt) {
                let hit = Self.readEntry(base: basePtr, poolOffset: enPoolOff, index: poolOff + i)
                if pred(hit.flags) { out.append(entry(from: hit)); if out.count >= limit { break } }
            }
        }
        return out
    }

    @inline(__always)
    private static func datExactLookupInUnits(_ units: UnsafeRawPointer, unitCount: Int, bytes: UnsafeBufferPointer<UInt8>) -> UInt32? {
        guard unitCount > 0, !bytes.isEmpty else { return nil }
        var pos: UInt32 = 0, unit = u32(units, 0)
        for rawB in bytes {
            let b = lowerASCII(rawB); guard b != 0 else { return nil }
            let nextPos = pos ^ daOffset(unit) ^ UInt32(b); guard Int(nextPos) < unitCount else { return nil }
            unit = u32(units, Int(nextPos) * 4); guard (unit & 0x8000_00FF) == UInt32(b) else { return nil }
            pos = nextPos
        }
        guard ((unit >> 8) & 1) == 1 else { return nil }
        let leafPos = pos ^ daOffset(unit); guard Int(leafPos) < unitCount else { return nil }
        let leaf = u32(units, Int(leafPos) * 4)
        return (leaf & 0x8000_0000) != 0 ? (leaf & 0x7FFF_FFFF) : nil
    }

    @inline(__always)
    private func datExactLookup(unitsOffset: Int, unitCount: Int, bytes: UnsafeBufferPointer<UInt8>) -> UInt32? {
        guard unitCount > 0, !bytes.isEmpty else { return nil }
        return withExtendedLifetime(mappedStorage) {
            Self.datExactLookupInUnits(basePtr.advanced(by: unitsOffset), unitCount: unitCount, bytes: bytes)
        }
    }

    static func classifySingleEditPenalty(typed a: UnsafeBufferPointer<UInt8>, intended b: UnsafeBufferPointer<UInt8>) -> Double? {
        let n = a.count, m = b.count
        if n == m {
            var i = 0; while i < n && a[i] == lowerASCII(b[i]) { i += 1 }; if i == n { return nil }
            if i + 1 < n && a[i] == lowerASCII(b[i + 1]) && a[i + 1] == lowerASCII(b[i]) {
                var k = i + 2; while k < n && a[k] == lowerASCII(b[k]) { k += 1 }; if k == n { return -3.4 }
            }
            var k = i + 1; while k < n && a[k] == lowerASCII(b[k]) { k += 1 }
            return k == n ? KeyboardGeometry.substitutionPenalty(typed: Character(UnicodeScalar(a[i])), intended: Character(UnicodeScalar(lowerASCII(b[i])))) : nil
        }
        if n + 1 == m {
            var i = 0; while i < n && a[i] == lowerASCII(b[i]) { i += 1 }
            var k = i; while k < n && a[k] == lowerASCII(b[k + 1]) { k += 1 }; return (k == n) ? (i == n ? -3.6 : -4.1) : nil
        }
        if n == m + 1 {
            var i = 0; while i < m && a[i] == lowerASCII(b[i]) { i += 1 }
            var k = i; while k < m && a[k + 1] == lowerASCII(b[k]) { k += 1 }
            if k == m {
                let ex = Character(UnicodeScalar(a[i]))
                let adj = { (idx: Int) -> Bool in let c = Character(UnicodeScalar(a[idx])); return c == ex || KeyboardGeometry.isAdjacent(c, ex) }
                return ((i > 0 && adj(i - 1)) || (i + 1 < n && adj(i + 1))) ? -3.2 : -4.2
            }
        }
        return nil
    }

    @inline(__always) private static func readEntry(base: UnsafeRawPointer, poolOffset: Int, index: Int) -> PackedLexiconHit {
        let off = poolOffset + index * entrySize
        return PackedLexiconHit(textOffset: u32(base, off), textLen: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off + 4, as: UInt16.self)),
                                flags: EntryFlags(rawValue: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off + 6, as: UInt16.self))),
                                scoreQ: Int16(bitPattern: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off + 8, as: UInt16.self))))
    }

    private func withLowerASCII<R>(_ s: String, _ body: (UnsafeBufferPointer<UInt8>) -> R) -> R {
        withUnsafeTemporaryAllocation(of: UInt8.self, capacity: s.utf8.count) { buf in
            var i = 0; for b in s.utf8 { buf[i] = Self.lowerASCII(b); i += 1 }; return body(UnsafeBufferPointer(buf))
        }
    }

    @inline(__always) private static func u32(_ p: UnsafeRawPointer, _ off: Int) -> UInt32 { UInt32(littleEndian: p.loadUnaligned(fromByteOffset: off, as: UInt32.self)) }
    @inline(__always) private static func lowerASCII(_ b: UInt8) -> UInt8 { (b >= 65 && b <= 90) ? (b + 32) : b }
    @inline(__always) private static func daOffset(_ u: UInt32) -> UInt32 { (u >> 10) << ((u & (1 << 9)) >> 6) }
    private static let crc32Table: [UInt32] = (0..<256).map { i in
        var c = UInt32(i); for _ in 0..<8 { c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1) }; return c
    }
}
