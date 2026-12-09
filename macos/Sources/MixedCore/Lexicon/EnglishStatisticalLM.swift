import Foundation

/// Per-span character-level language model and English-vs-Shuangpin log-likelihood ratio (LLR) score.
public struct EnglishCharOOVScore: Sendable, Equatable {
    public let enLogP: Double
    public let spLogP: Double
    public let avgEnLogP: Double
    public let avgSpLogP: Double
    public let avgLLR: Double
    public let totalLLR: Double

    public static let zero = EnglishCharOOVScore(
        enLogP: 0.0,
        spLogP: 0.0,
        avgEnLogP: 0.0,
        avgSpLogP: 0.0,
        avgLLR: 0.0,
        totalLLR: 0.0
    )

    public init(
        enLogP: Double,
        spLogP: Double,
        avgEnLogP: Double,
        avgSpLogP: Double,
        avgLLR: Double,
        totalLLR: Double
    ) {
        self.enLogP = enLogP
        self.spLogP = spLogP
        self.avgEnLogP = avgEnLogP
        self.avgSpLogP = avgSpLogP
        self.avgLLR = avgLLR
        self.totalLLR = totalLLR
    }
}

/// Lock-free, zero-copy `mmap` reader for `en_lm.bin` (`MXENLM01`).
///
/// Binary layout (Little-Endian, 8-byte aligned table offsets):
/// - Header (`64` bytes):
///   - `0..<8`:   ASCII magic `"MXENLM01"`
///   - `8..<12`:  `version: UInt32` (`== 1`)
///   - `12..<16`: `flags: UInt32`
///   - `16..<24`: `enCharTableOffset: UInt64`
///   - `24..<32`: `enCharTableCapacity: UInt64` (power of 2, or `0` if absent)
///   - `32..<40`: `spCharTableOffset: UInt64`
///   - `40..<48`: `spCharTableCapacity: UInt64` (power of 2, or `0` if absent)
///   - `48..<56`: `wordBigramTableOffset: UInt64`
///   - `56..<64`: `wordBigramTableCapacity: UInt64` (power of 2, or `0` if absent)
/// - Tables: open-addressing hash tables of 12-byte slots (`key: UInt64`, `valQ: Int16`, `boQ: Int16`),
///   using `splitmix64(key) & (capacity - 1)` with linear probing (`key == 0` marks an empty slot).
///   All slot reads use `loadUnaligned` so odd-indexed 12-byte slots are ARM64-alignment-safe.
public final class EnglishStatisticalLM: @unchecked Sendable {
    /// ASCII `"MXENLM01"` encoded as Little-Endian `UInt64`.
    internal static let magic: UInt64 = 0x31_30_4D_4C_4E_45_58_4D
    internal static let formatVersion: UInt32 = 1
    internal static let headerSize: Int = 64
    internal static let slotSize: Int = 12
    internal static let symbolBOS: UInt8 = 27
    internal static let symbolEOS: UInt8 = 28
    internal static let unigramFallbackLogP: Double = -6.0

    private static let scale: Double = 256.0
    private static let invScale: Double = 1.0 / 256.0
    private static let fnvOffsetBasis: UInt64 = 14_695_981_039_346_656_037
    private static let fnvPrime: UInt64 = 1_099_511_628_211

    private let mappedStorage: NSData
    private let basePtr: UnsafeRawPointer
    private let enCharTableOffset: Int
    private let spCharTableOffset: Int
    private let wordBigramTableOffset: Int

    public let enCharTableCapacity: Int
    public let spCharTableCapacity: Int
    public let wordBigramTableCapacity: Int

    public var hasCharModel: Bool { enCharTableCapacity > 0 && spCharTableCapacity > 0 }
    public var hasWordBigramModel: Bool { wordBigramTableCapacity > 0 }

    /// Zero-copy mmap loader from `en_lm.bin` (`MXENLM01`).
    public convenience init?(url: URL) {
        guard let nsData = try? NSData(contentsOf: url, options: .mappedIfSafe) else {
            return nil
        }
        self.init(storage: nsData)
    }

    /// In-memory initializer from raw `Data` (for unit tests and validation).
    public convenience init?(data: Data) {
        self.init(storage: data as NSData)
    }

    private init?(storage: NSData) {
        let length = storage.length
        guard length >= Self.headerSize else { return nil }
        let base = storage.bytes

        let magicVal = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
        let versionVal = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
        guard magicVal == Self.magic, versionVal == Self.formatVersion else {
            return nil
        }

        let enOffU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
        let enCapU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 24, as: UInt64.self))
        let spOffU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 32, as: UInt64.self))
        let spCapU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 40, as: UInt64.self))
        let wbOffU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 48, as: UInt64.self))
        let wbCapU64 = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: 56, as: UInt64.self))

        guard let enDesc = Self.validateTable(offset: enOffU64, capacity: enCapU64, fileLength: length),
              let spDesc = Self.validateTable(offset: spOffU64, capacity: spCapU64, fileLength: length),
              let wbDesc = Self.validateTable(offset: wbOffU64, capacity: wbCapU64, fileLength: length) else {
            return nil
        }

        self.mappedStorage = storage
        self.basePtr = base
        self.enCharTableOffset = enDesc.offset
        self.enCharTableCapacity = enDesc.capacity
        self.spCharTableOffset = spDesc.offset
        self.spCharTableCapacity = spDesc.capacity
        self.wordBigramTableOffset = wbDesc.offset
        self.wordBigramTableCapacity = wbDesc.capacity
    }

    // MARK: - Character 5-gram OOV & Shuangpin LLR Scoring

    /// Zero-allocation 5-gram character LM + Shuangpin LLR scoring for ASCII byte slice `[start..<end]`.
    /// Uppercase ASCII letters are folded to lowercase on the fly. Returns `.zero` if the slice is
    /// empty, out of bounds, contains any non-ASCII-letter byte, or no character table is loaded.
    public func scoreCharOOV(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int) -> EnglishCharOOVScore {
        let len = end - start
        guard start >= 0, len > 0, end <= lowerBytes.count else {
            return .zero
        }
        let hasEn = enCharTableCapacity > 0
        let hasSp = spCharTableCapacity > 0
        guard hasEn || hasSp else {
            return .zero
        }

        // Validate that every byte in [start..<end] is an ASCII letter before probing tables.
        for i in start..<end {
            let lb = Self.lowerASCII(lowerBytes[i])
            if lb < 97 || lb > 122 {
                return .zero
            }
        }

        return withExtendedLifetime(mappedStorage) {
            var enLogP = 0.0
            var spLogP = 0.0

            // 5-symbol sliding window in registers (zero stack/heap buffers, works for any length).
            var s0: UInt64 = 0
            var s1: UInt64 = 0
            var s2: UInt64 = 0
            var s3: UInt64 = 0
            var s4: UInt64 = UInt64(Self.symbolBOS)

            let totalPositions = len + 1
            for pos in 1...totalPositions {
                s0 = s1
                s1 = s2
                s2 = s3
                s3 = s4
                if pos <= len {
                    let lb = Self.lowerASCII(lowerBytes[start &+ pos &- 1])
                    s4 = UInt64(lb &- 96)
                } else {
                    s4 = UInt64(Self.symbolEOS)
                }

                if hasEn {
                    enLogP += scoreCharPosition(
                        tableOffset: enCharTableOffset,
                        capacity: enCharTableCapacity,
                        pos: pos,
                        s0: s0, s1: s1, s2: s2, s3: s3, s4: s4
                    )
                }
                if hasSp {
                    spLogP += scoreCharPosition(
                        tableOffset: spCharTableOffset,
                        capacity: spCharTableCapacity,
                        pos: pos,
                        s0: s0, s1: s1, s2: s2, s3: s3, s4: s4
                    )
                }
            }

            let denom = Double(totalPositions)
            let avgEn = hasEn ? (enLogP / denom) : 0.0
            let avgSp = hasSp ? (spLogP / denom) : 0.0
            let totalLLR = (hasEn && hasSp) ? (enLogP - spLogP) : 0.0
            let avgLLR = (hasEn && hasSp) ? (avgEn - avgSp) : 0.0

            return EnglishCharOOVScore(
                enLogP: enLogP,
                spLogP: spLogP,
                avgEnLogP: avgEn,
                avgSpLogP: avgSp,
                avgLLR: avgLLR,
                totalLLR: totalLLR
            )
        }
    }

    /// Convenience String overload for `scoreCharOOV` (zero heap allocation for native Swift strings).
    public func scoreCharOOV(_ word: String) -> EnglishCharOOVScore {
        guard !word.isEmpty else { return .zero }
        var copy = word
        return copy.withUTF8 { buf in
            scoreCharOOV(lowerBytes: buf, start: 0, end: buf.count)
        }
    }

    // MARK: - Word-Level Bigram Delta

    /// Lookup conditional log-prob delta `logP(curr | prev) - logP(curr)` for two English words
    /// (case-insensitive ASCII).
    ///
    /// Miss semantics:
    /// - If the bigram `(prev, curr)` is present in `wordBigramTable`, returns `valQ / 256.0`.
    /// - If `wordBigramTable` is absent, either token is empty/non-ASCII (or contains `\t`),
    ///   or the word pair is unseen in the bigram table, returns `0.0` directly without
    ///   applying a negative unigram backoff penalty so valid uncovered word pairs are never
    ///   unfairly penalized.
    public func wordBigramDelta(prevWord: String, currWord: String) -> Double {
        guard hasWordBigramModel, !prevWord.isEmpty, !currWord.isEmpty else { return 0.0 }
        var p = prevWord
        var c = currWord
        return p.withUTF8 { prevBuf in
            c.withUTF8 { currBuf in
                wordBigramDelta(prevBytes: prevBuf, currBytes: currBuf)
            }
        }
    }

    /// Zero-allocation UTF-8 byte overload for `wordBigramDelta` (folds uppercase ASCII to lowercase on the fly).
    ///
    /// Returns `valQ / 256.0` on a bigram table hit, and `0.0` on any miss, absent table,
    /// empty slice, or non-ASCII / tab byte so unseen valid English pairs are never penalized.
    public func wordBigramDelta(
        prevBytes: UnsafeBufferPointer<UInt8>,
        currBytes: UnsafeBufferPointer<UInt8>
    ) -> Double {
        guard hasWordBigramModel,
              let key = Self.wordBigramKey(prevBytes: prevBytes, currBytes: currBytes) else {
            return 0.0
        }
        return withExtendedLifetime(mappedStorage) {
            guard let hit = lookupSlot(
                tableOffset: wordBigramTableOffset,
                capacity: wordBigramTableCapacity,
                key: key
            ) else {
                return 0.0
            }
            return Double(hit.valQ) * Self.invScale
        }
    }

    /// Internal lookup helper for word unigram entries stored in `wordBigramTable` (used by tests/diagnostics).
    internal func lookupWordUnigram(_ word: String) -> (logProb: Double, backoff: Double)? {
        guard hasWordBigramModel, !word.isEmpty else { return nil }
        var w = word
        return w.withUTF8 { buf in
            guard let key = Self.wordUnigramKey(bytes: buf) else { return nil }
            return withExtendedLifetime(mappedStorage) {
                guard let hit = lookupSlot(
                    tableOffset: wordBigramTableOffset,
                    capacity: wordBigramTableCapacity,
                    key: key
                ) else {
                    return nil
                }
                return (Double(hit.valQ) * Self.invScale, Double(hit.boQ) * Self.invScale)
            }
        }
    }

    // MARK: - Binary Serialization Helper (Tests & Validation)

    /// Helper to serialize an in-memory `MXENLM01` binary buffer (useful for unit tests).
    public static func buildBinaryData(
        enCharEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)],
        spCharEntries: [(symbols: [UInt8], logProb: Double, backoff: Double)],
        wordUnigrams: [(word: String, logProb: Double, backoff: Double)],
        wordBigrams: [(prev: String, curr: String, delta: Double)]
    ) -> Data {
        var enSlots: [(key: UInt64, valQ: Int16, boQ: Int16)] = []
        enSlots.reserveCapacity(enCharEntries.count)
        for entry in enCharEntries {
            let key = packCharNgramKey(entry.symbols)
            guard key != 0 else { continue }
            enSlots.append((key, quantizeQ8(entry.logProb), quantizeQ8(entry.backoff)))
        }

        var spSlots: [(key: UInt64, valQ: Int16, boQ: Int16)] = []
        spSlots.reserveCapacity(spCharEntries.count)
        for entry in spCharEntries {
            let key = packCharNgramKey(entry.symbols)
            guard key != 0 else { continue }
            spSlots.append((key, quantizeQ8(entry.logProb), quantizeQ8(entry.backoff)))
        }

        var wbSlots: [(key: UInt64, valQ: Int16, boQ: Int16)] = []
        wbSlots.reserveCapacity(wordUnigrams.count + wordBigrams.count)
        for u in wordUnigrams {
            var w = u.word
            let keyOpt: UInt64? = w.withUTF8 { wordUnigramKey(bytes: $0) }
            guard let key = keyOpt else { continue }
            wbSlots.append((key, quantizeQ8(u.logProb), quantizeQ8(u.backoff)))
        }
        for b in wordBigrams {
            var p = b.prev
            var c = b.curr
            let keyOpt: UInt64? = p.withUTF8 { pb in
                c.withUTF8 { cb in
                    wordBigramKey(prevBytes: pb, currBytes: cb)
                }
            }
            guard let key = keyOpt else { continue }
            wbSlots.append((key, quantizeQ8(b.delta), 0))
        }

        let enTable = buildHashTable(entries: enSlots)
        let spTable = buildHashTable(entries: spSlots)
        let wbTable = buildHashTable(entries: wbSlots)

        let enOff = alignUp8(headerSize)
        let spOff = alignUp8(enOff + enTable.capacity * slotSize)
        let wbOff = alignUp8(spOff + spTable.capacity * slotSize)
        let totalSize = wbOff + wbTable.capacity * slotSize

        var data = Data()
        data.reserveCapacity(totalSize)

        // Header (64 bytes)
        appendLE(magic, to: &data)
        appendLE(formatVersion, to: &data)
        appendLE(UInt32(0), to: &data) // flags
        appendLE(UInt64(enOff), to: &data)
        appendLE(UInt64(enTable.capacity), to: &data)
        appendLE(UInt64(spOff), to: &data)
        appendLE(UInt64(spTable.capacity), to: &data)
        appendLE(UInt64(wbOff), to: &data)
        appendLE(UInt64(wbTable.capacity), to: &data)

        // Tables (8-byte aligned)
        padTo(enOff, data: &data)
        appendTable(enTable.slots, to: &data)

        padTo(spOff, data: &data)
        appendTable(spTable.slots, to: &data)

        padTo(wbOff, data: &data)
        appendTable(wbTable.slots, to: &data)

        return data
    }

    // MARK: - Hashing & Key Encoding

    @inline(__always)
    internal static func splitmix64(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z &>> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z &>> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z &>> 31)
    }

    /// Pack 1..5 character symbols (`1..26` = `'a'..'z'`, `27` = `BOS`, `28` = `EOS`) into `UInt64`.
    /// Returns `0` for invalid order or out-of-range symbols.
    @inline(__always)
    internal static func packCharNgramKey(_ symbols: [UInt8]) -> UInt64 {
        let order = symbols.count
        guard order >= 1 && order <= 5 else { return 0 }
        var key = UInt64(order)
        for i in 0..<order {
            let s = symbols[i]
            guard s >= 1 && s <= symbolEOS else { return 0 }
            key |= UInt64(s) &<< UInt64(4 &+ 5 &* i)
        }
        return key
    }

    @inline(__always)
    internal static func wordUnigramKey(bytes: UnsafeBufferPointer<UInt8>) -> UInt64? {
        guard !bytes.isEmpty else { return nil }
        var h = fnvOffsetBasis
        for b in bytes {
            guard b > 0 && b < 128 && b != 0x09 else { return nil }
            h ^= UInt64(lowerASCII(b))
            h = h &* fnvPrime
        }
        return h | 1
    }

    @inline(__always)
    internal static func wordBigramKey(
        prevBytes: UnsafeBufferPointer<UInt8>,
        currBytes: UnsafeBufferPointer<UInt8>
    ) -> UInt64? {
        guard !prevBytes.isEmpty, !currBytes.isEmpty else { return nil }
        var h = fnvOffsetBasis
        for b in prevBytes {
            guard b > 0 && b < 128 && b != 0x09 else { return nil }
            h ^= UInt64(lowerASCII(b))
            h = h &* fnvPrime
        }
        h ^= UInt64(0x09) // "\t"
        h = h &* fnvPrime
        for b in currBytes {
            guard b > 0 && b < 128 && b != 0x09 else { return nil }
            h ^= UInt64(lowerASCII(b))
            h = h &* fnvPrime
        }
        let masked = h & ~UInt64(1)
        return (masked == 0) ? 2 : masked
    }

    // MARK: - Internal Hot-Path Helpers

    /// 5 -> 1 order Kneser-Ney backoff lookup at sequence position `pos` (1-based).
    /// Assumes `mappedStorage` lifetime is extended by caller.
    @inline(__always)
    private func scoreCharPosition(
        tableOffset: Int,
        capacity: Int,
        pos: Int,
        s0: UInt64,
        s1: UInt64,
        s2: UInt64,
        s3: UInt64,
        s4: UInt64
    ) -> Double {
        var accBo = 0.0

        if pos >= 4 {
            let k5 = 5 | (s0 &<< 4) | (s1 &<< 9) | (s2 &<< 14) | (s3 &<< 19) | (s4 &<< 24)
            if let hit = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: k5) {
                return accBo + Double(hit.valQ) * Self.invScale
            }
            let h4 = 4 | (s0 &<< 4) | (s1 &<< 9) | (s2 &<< 14) | (s3 &<< 19)
            if let ctx = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: h4) {
                accBo += Double(ctx.boQ) * Self.invScale
            }
        }

        if pos >= 3 {
            let k4 = 4 | (s1 &<< 4) | (s2 &<< 9) | (s3 &<< 14) | (s4 &<< 19)
            if let hit = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: k4) {
                return accBo + Double(hit.valQ) * Self.invScale
            }
            let h3 = 3 | (s1 &<< 4) | (s2 &<< 9) | (s3 &<< 14)
            if let ctx = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: h3) {
                accBo += Double(ctx.boQ) * Self.invScale
            }
        }

        if pos >= 2 {
            let k3 = 3 | (s2 &<< 4) | (s3 &<< 9) | (s4 &<< 14)
            if let hit = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: k3) {
                return accBo + Double(hit.valQ) * Self.invScale
            }
            let h2 = 2 | (s2 &<< 4) | (s3 &<< 9)
            if let ctx = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: h2) {
                accBo += Double(ctx.boQ) * Self.invScale
            }
        }

        // pos >= 1 is guaranteed by caller
        let k2 = 2 | (s3 &<< 4) | (s4 &<< 9)
        if let hit = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: k2) {
            return accBo + Double(hit.valQ) * Self.invScale
        }
        let h1 = 1 | (s3 &<< 4)
        if let ctx = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: h1) {
            accBo += Double(ctx.boQ) * Self.invScale
        }

        let k1 = 1 | (s4 &<< 4)
        if let hit = lookupSlot(tableOffset: tableOffset, capacity: capacity, key: k1) {
            return accBo + Double(hit.valQ) * Self.invScale
        }
        return accBo + Self.unigramFallbackLogP
    }

    /// Open-addressing linear-probing slot lookup (`key == 0` terminates probing, bounded to `capacity` steps).
    /// Assumes `mappedStorage` lifetime is extended by caller.
    @inline(__always)
    private func lookupSlot(
        tableOffset: Int,
        capacity: Int,
        key: UInt64
    ) -> (valQ: Int16, boQ: Int16)? {
        guard capacity > 0, key != 0 else { return nil }
        let maskU64 = UInt64(capacity &- 1)
        let maskInt = capacity &- 1
        var idx = Int(Self.splitmix64(key) & maskU64)
        let base = basePtr

        for _ in 0..<capacity {
            let off = tableOffset &+ idx &* Self.slotSize
            let slotKey = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt64.self))
            if slotKey == key {
                let valBits = UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off &+ 8, as: UInt16.self))
                let boBits = UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off &+ 10, as: UInt16.self))
                return (Int16(bitPattern: valBits), Int16(bitPattern: boBits))
            }
            if slotKey == 0 {
                return nil
            }
            idx = (idx &+ 1) & maskInt
        }
        return nil
    }

    @inline(__always)
    private static func lowerASCII(_ b: UInt8) -> UInt8 {
        (b >= 65 && b <= 90) ? (b &+ 32) : b
    }

    private static func validateTable(
        offset: UInt64,
        capacity: UInt64,
        fileLength: Int
    ) -> (offset: Int, capacity: Int)? {
        let fileLenU64 = UInt64(fileLength)
        if capacity == 0 {
            guard offset <= fileLenU64, offset <= UInt64(Int.max) else { return nil }
            return (Int(offset), 0)
        }
        guard (capacity & (capacity &- 1)) == 0 else { return nil }
        guard offset >= UInt64(headerSize) else { return nil }

        let (byteLen, mulOverflow) = capacity.multipliedReportingOverflow(by: UInt64(slotSize))
        guard !mulOverflow else { return nil }
        let (end, addOverflow) = offset.addingReportingOverflow(byteLen)
        guard !addOverflow, end <= fileLenU64 else { return nil }
        guard offset <= UInt64(Int.max), capacity <= UInt64(Int.max) else { return nil }

        return (Int(offset), Int(capacity))
    }

    // MARK: - Serialization Helpers

    private struct RawSlot {
        var key: UInt64 = 0
        var valQ: Int16 = 0
        var boQ: Int16 = 0
    }

    private static func buildHashTable(
        entries: [(key: UInt64, valQ: Int16, boQ: Int16)]
    ) -> (capacity: Int, slots: [RawSlot]) {
        guard !entries.isEmpty else { return (0, []) }
        // Deduplicate keys while preserving the last written value.
        var dedup: [UInt64: (valQ: Int16, boQ: Int16)] = [:]
        dedup.reserveCapacity(entries.count)
        for e in entries where e.key != 0 {
            dedup[e.key] = (e.valQ, e.boQ)
        }
        guard !dedup.isEmpty else { return (0, []) }

        // Size capacity to power of two with load factor <= 0.5 (min 4 so byte size is 8-byte aligned).
        var capacity = 4
        let targetMin = dedup.count * 2
        while capacity < targetMin {
            capacity <<= 1
        }

        var slots = Array(repeating: RawSlot(), count: capacity)
        let maskU64 = UInt64(capacity - 1)
        let maskInt = capacity - 1

        // Sort keys for deterministic binary output.
        for key in dedup.keys.sorted() {
            guard let payload = dedup[key] else { continue }
            var idx = Int(splitmix64(key) & maskU64)
            while slots[idx].key != 0 && slots[idx].key != key {
                idx = (idx + 1) & maskInt
            }
            slots[idx] = RawSlot(key: key, valQ: payload.valQ, boQ: payload.boQ)
        }
        return (capacity, slots)
    }

    @inline(__always)
    private static func quantizeQ8(_ value: Double) -> Int16 {
        guard value.isFinite else { return 0 }
        let scaled = (value * scale).rounded()
        if scaled >= Double(Int16.max) { return Int16.max }
        if scaled <= Double(Int16.min) { return Int16.min }
        return Int16(scaled)
    }

    @inline(__always)
    private static func alignUp8(_ value: Int) -> Int {
        (value + 7) & ~7
    }

    private static func padTo(_ offset: Int, data: inout Data) {
        if data.count < offset {
            data.append(contentsOf: repeatElement(UInt8(0), count: offset - data.count))
        }
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendTable(_ slots: [RawSlot], to data: inout Data) {
        for slot in slots {
            appendLE(slot.key, to: &data)
            appendLE(UInt16(bitPattern: slot.valQ), to: &data)
            appendLE(UInt16(bitPattern: slot.boQ), to: &data)
        }
    }
}
