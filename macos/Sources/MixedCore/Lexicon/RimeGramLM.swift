import Foundation

/// Pure-Swift, zero-copy `mmap` reader for standard Rime Octagram `.gram` binary language models
/// (e.g., `zh-hans-t-essay-bgw-compact.gram`, `zh-hans-t-essay-bgc-compact.gram`).
///
/// Binary layout (`librime-octagram` / `Rime::Grammar/1.0`):
/// - `[0..<32]`  : format ASCII C-string starting with `"Rime::Grammar/"`
/// - `[32..<36]` : `uint32_t db_checksum` (LE)
/// - `[36..<40]` : `uint32_t double_array_size` (number of Darts-clone `uint32_t` units)
/// - `[40..<44]` : `int32_t offset` (`OffsetPtr<char>` relative to byte offset 40)
/// - `[40+off..]` : Darts-clone Double-Array Trie (`double_array_size * 4` bytes)
public final class RimeGramLM: @unchecked Sendable {
    public struct Config: Sendable {
        public var collocationMaxLength: Int
        public var collocationMinLength: Int
        public var collocationPenalty: Double
        public var nonCollocationPenalty: Double
        public var weakCollocationPenalty: Double
        public var rearPenalty: Double
        public var recommendedCenter: Double

        public init(
            collocationMaxLength: Int = 5,
            collocationMinLength: Int = 3,
            collocationPenalty: Double = -12.0,
            nonCollocationPenalty: Double = -12.0,
            weakCollocationPenalty: Double = -24.0,
            rearPenalty: Double = -18.0,
            recommendedCenter: Double = 8.5
        ) {
            self.collocationMaxLength = collocationMaxLength
            self.collocationMinLength = collocationMinLength
            self.collocationPenalty = collocationPenalty
            self.nonCollocationPenalty = nonCollocationPenalty
            self.weakCollocationPenalty = weakCollocationPenalty
            self.rearPenalty = rearPenalty
            self.recommendedCenter = recommendedCenter
        }

        public static let wordGramDefault = Config(
            collocationMaxLength: 5,
            collocationMinLength: 3,
            recommendedCenter: 8.5
        )

        public static let charGramDefault = Config(
            collocationMaxLength: 4,
            collocationMinLength: 2,
            recommendedCenter: 11.5
        )
    }

    private static let kMaxEncodedUnicode = 8
    private static let kMaxResults = 8
    private static let kValueScale = 10_000.0
    private static let dollarBytes: [UInt8] = [0x24] // "$"

    private let mappedData: Data
    private let arrayOffset: Int
    private let unitCount: Int
    public let config: Config

    public init?(url: URL, config: Config? = nil) {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
              data.count >= 44 else {
            return nil
        }

        // Validate format prefix "Rime::Grammar/"
        let formatPrefix = Array("Rime::Grammar/".utf8)
        for i in 0..<formatPrefix.count {
            if data[i] != formatPrefix[i] {
                return nil
            }
        }

        let daSize = Int(Self.readUInt32LE(data, at: 36))
        let relOffset = Int(Self.readInt32LE(data, at: 40))
        let start = 40 + relOffset
        guard daSize > 0, start >= 44, start + daSize * 4 <= data.count else {
            return nil
        }

        self.mappedData = data
        self.arrayOffset = start
        self.unitCount = daSize
        if let config {
            self.config = config
        } else {
            let name = url.lastPathComponent.lowercased()
            let isCharOnly = name.contains("bgc") || daSize < 4_000_000
            self.config = isCharOnly ? .charGramDefault : .wordGramDefault
        }
    }

    /// Raw Octagram query matching `rime::Octagram::Query(context, word, is_rear)`.
    /// Returns a score >= `config.nonCollocationPenalty` (higher is better).
    public func query(context: String, word: String, isRear: Bool = false) -> Double {
        guard !context.isEmpty, !word.isEmpty else {
            return config.nonCollocationPenalty
        }

        let n = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        let encodedContext = EncodedContext(text: context, maxScalars: n)
        let encodedWord = EncodedWord(word: word, maxQueryScalars: n)
        guard !encodedContext.isEmpty, encodedWord.byteCount > 0 else {
            return config.nonCollocationPenalty
        }
        return queryEncoded(context: encodedContext, word: encodedWord, isRear: isRear)
    }

    /// Pre-encoded word token stored inline with zero heap allocations (up to 4 scalars / 24 bytes).
    public struct EncodedWord: Sendable {
        public let b0: UInt64
        public let b1: UInt64
        public let b2: UInt64
        public let byteCount: UInt8
        public let fullScalarCount: UInt8
        public let queryScalarCount: UInt8

        public init(word: String, maxQueryScalars: Int) {
            let maxQ = min(max(maxQueryScalars, 0), 4)
            var w0: UInt64 = 0
            var w1: UInt64 = 0
            var w2: UInt64 = 0
            var totalBytes = 0
            var totalScalars = 0
            var queryScalars = 0

            for scalar in word.unicodeScalars {
                totalScalars += 1
                if queryScalars < maxQ {
                    var encoded: UInt64 = 0
                    let len = RimeGramLM.encodeScalar(scalar.value, into: &encoded)
                    if totalBytes + len <= 24 {
                        for k in 0..<len {
                            let byteVal = (encoded &>> UInt64(k &<< 3)) & 0xFF
                            let pos = totalBytes + k
                            if pos < 8 {
                                w0 |= byteVal &<< UInt64(pos &<< 3)
                            } else if pos < 16 {
                                w1 |= byteVal &<< UInt64((pos - 8) &<< 3)
                            } else {
                                w2 |= byteVal &<< UInt64((pos - 16) &<< 3)
                            }
                        }
                        totalBytes += len
                        queryScalars += 1
                    }
                }
            }

            self.b0 = w0
            self.b1 = w1
            self.b2 = w2
            self.byteCount = UInt8(totalBytes)
            self.fullScalarCount = UInt8(min(totalScalars, 255))
            self.queryScalarCount = UInt8(queryScalars)
        }

        @inline(__always)
        func byte(at index: Int) -> UInt8 {
            if index < 8 {
                return UInt8((b0 &>> UInt64(index &<< 3)) & 0xFF)
            } else if index < 16 {
                return UInt8((b1 &>> UInt64((index - 8) &<< 3)) & 0xFF)
            } else {
                return UInt8((b2 &>> UInt64((index - 16) &<< 3)) & 0xFF)
            }
        }
    }

    /// Pure-value `UInt64` encoded trailing Chinese context (up to 4 CJK chars / 8 encoded bytes,
    /// zero heap allocations and zero ARC). Drops oldest leading scalars gracefully if rare >2B
    /// scalars exceed the 8-byte register budget.
    public struct EncodedContext: Sendable, Equatable, Hashable {
        public let packed: UInt64

        public static let empty = EncodedContext(packed: 0)

        @inline(__always)
        public init(packed: UInt64) {
            self.packed = packed
        }

        @inline(__always)
        public var isEmpty: Bool { packed == 0 }

        @inline(__always)
        public var scalarCount: Int {
            var c = packed
            var count = 0
            while c != 0 {
                let step = RimeGramLM.advanceEncodedByteCount(UInt8(c & 0xFF))
                c &>>= UInt64(step &<< 3)
                count += 1
            }
            return count
        }

        @inline(__always)
        public var byteCount: Int {
            packed == 0 ? 0 : (8 - (packed.leadingZeroBitCount &>> 3))
        }

        public init(text: String, maxScalars: Int = 4) {
            self = EncodedContext.empty.appending(text, maxScalars: maxScalars)
        }

        @inline(__always)
        public func appending(_ addedText: String, maxScalars: Int = 4) -> EncodedContext {
            let limit = min(max(maxScalars, 0), 4)
            guard limit > 0 else { return .empty }
            var p = packed
            var bCount = byteCount
            var sCount = scalarCount

            for scalar in addedText.unicodeScalars {
                var encoded: UInt64 = 0
                let len = RimeGramLM.encodeScalar(scalar.value, into: &encoded)
                if len > 8 { continue }
                while sCount >= limit || (bCount + len) > 8 {
                    if sCount == 0 { break }
                    let drop = RimeGramLM.advanceEncodedByteCount(UInt8(p & 0xFF))
                    p &>>= UInt64(drop &<< 3)
                    bCount -= drop
                    sCount -= 1
                }
                p |= encoded &<< UInt64(bCount &<< 3)
                bCount += len
                sCount += 1
            }
            return EncodedContext(packed: p)
        }
    }

    public func preencodeWord(_ word: String) -> EncodedWord {
        let n = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        return EncodedWord(word: word, maxQueryScalars: n)
    }

    /// Fast zero-allocation collocation bonus using `UInt64` context and inline `EncodedWord`.
    public func collocationBonus(context: EncodedContext, word: EncodedWord, isRear: Bool = false) -> Double {
        guard !context.isEmpty, word.byteCount > 0 else { return 0.0 }
        let raw = queryEncoded(context: context, word: word, isRear: isRear)
        return max(0.0, raw - config.nonCollocationPenalty)
    }

    /// Fast zero-allocation rear-only bonus (`word + "$"`).
    public func rearBonus(word: EncodedWord) -> Double {
        guard word.byteCount > 0, word.queryScalarCount == word.fullScalarCount else { return 0.0 }
        guard let value = firstDollarMatchValue(word: word) else { return 0.0 }
        let score = Self.scaleValue(value) + config.rearPenalty
        return max(0.0, score - config.nonCollocationPenalty)
    }

    /// Non-negative collocation log-probability bonus over the non-collocation baseline (`0.0` when unmatched).
    public func collocationBonus(context: String, word: String, isRear: Bool = false) -> Double {
        let raw = query(context: context, word: word, isRear: isRear)
        return max(0.0, raw - config.nonCollocationPenalty)
    }

    /// Rear-only end-of-sentence bonus (for checking `word + "$"` even at sentence start).
    public func rearBonus(word: String) -> Double {
        let n = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        let encodedWord = EncodedWord(word: word, maxQueryScalars: n)
        return rearBonus(word: encodedWord)
    }

    // MARK: - Darts-clone Double-Array Trie Lookup (Zero Heap Allocation)

    private func queryEncoded(context: EncodedContext, word: EncodedWord, isRear: Bool) -> Double {
        let maxCtx = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        var ctxPacked = context.packed
        var remainingCtxLen = context.scalarCount
        while remainingCtxLen > maxCtx && ctxPacked != 0 {
            let drop = Self.advanceEncodedByteCount(UInt8(ctxPacked & 0xFF))
            ctxPacked &>>= UInt64(drop &<< 3)
            remainingCtxLen -= 1
        }
        let initialPacked = ctxPacked
        let wordByteCount = Int(word.byteCount)

        return mappedData.withUnsafeBytes { rawBuf -> Double in
            guard let basePtr = rawBuf.baseAddress else { return config.nonCollocationPenalty }
            let units = basePtr.advanced(by: arrayOffset).assumingMemoryBound(to: UInt32.self)
            var result = config.nonCollocationPenalty

            while remainingCtxLen > 0 && ctxPacked != 0 {
                var nodePos: UInt32 = 0
                var unit = UInt32(littleEndian: units[0])
                var ctxOk = true

                var c = ctxPacked
                while c != 0 {
                    let b = UInt32(c & 0xFF)
                    let nextPos = nodePos ^ Self.daOffset(unit) ^ b
                    guard Int(nextPos) < unitCount else {
                        ctxOk = false
                        break
                    }
                    unit = UInt32(littleEndian: units[Int(nextPos)])
                    guard Self.daLabel(unit) == b else {
                        ctxOk = false
                        break
                    }
                    nodePos = nextPos
                    c &>>= 8
                }

                if ctxOk {
                    var matchCount = 0
                    var pos = nodePos ^ Self.daOffset(unit)
                    var curScalarEnd = Self.advanceEncodedByteCount(word.byte(at: 0))
                    var matchUnicodeLen = 0
                    for i in 0..<wordByteCount {
                        let b = word.byte(at: i)
                        let b32 = UInt32(b)
                        pos ^= b32
                        guard Int(pos) < unitCount else { break }
                        unit = UInt32(littleEndian: units[Int(pos)])
                        guard Self.daLabel(unit) == b32 else { break }
                        pos ^= Self.daOffset(unit)

                        if i + 1 == curScalarEnd {
                            matchUnicodeLen += 1
                            if i + 1 < wordByteCount {
                                curScalarEnd += Self.advanceEncodedByteCount(word.byte(at: i + 1))
                            }
                        }

                        if Self.daHasLeaf(unit) {
                            guard Int(pos) < unitCount else { break }
                            let leafUnit = UInt32(littleEndian: units[Int(pos)])
                            let value = Self.daValue(leafUnit)
                            let collocationLen = remainingCtxLen + matchUnicodeLen
                            let matchesWhole = (ctxPacked == initialPacked && (i + 1) == wordByteCount)
                            let penalty = (collocationLen >= config.collocationMinLength || matchesWhole)
                                ? config.collocationPenalty
                                : config.weakCollocationPenalty
                            let score = Self.scaleValue(value) + penalty
                            if score > result {
                                result = score
                            }
                            matchCount += 1
                            if matchCount >= Self.kMaxResults { break }
                        }
                    }
                }

                let step = Self.advanceEncodedByteCount(UInt8(ctxPacked & 0xFF))
                ctxPacked &>>= UInt64(step &<< 3)
                remainingCtxLen -= 1
            }

            if isRear && word.queryScalarCount == word.fullScalarCount {
                if let value = firstDollarMatchValueInUnits(units, word: word) {
                    let score = Self.scaleValue(value) + config.rearPenalty
                    if score > result {
                        result = score
                    }
                }
            }

            return result
        }
    }

    private func firstDollarMatchValue(word: EncodedWord) -> Int32? {
        mappedData.withUnsafeBytes { rawBuf -> Int32? in
            guard let basePtr = rawBuf.baseAddress else { return nil }
            let units = basePtr.advanced(by: arrayOffset).assumingMemoryBound(to: UInt32.self)
            return firstDollarMatchValueInUnits(units, word: word)
        }
    }

    @inline(__always)
    private func firstDollarMatchValueInUnits(_ units: UnsafePointer<UInt32>, word: EncodedWord) -> Int32? {
        let wordByteCount = Int(word.byteCount)
        guard wordByteCount > 0 else { return nil }
        var nodePos: UInt32 = 0
        var unit = UInt32(littleEndian: units[0])

        for i in 0..<wordByteCount {
            let b = UInt32(word.byte(at: i))
            let nextPos = nodePos ^ Self.daOffset(unit) ^ b
            guard Int(nextPos) < unitCount else { return nil }
            unit = UInt32(littleEndian: units[Int(nextPos)])
            guard Self.daLabel(unit) == b else { return nil }
            nodePos = nextPos
        }

        let pos = nodePos ^ Self.daOffset(unit) ^ 0x24 // "$"
        guard Int(pos) < unitCount else { return nil }
        unit = UInt32(littleEndian: units[Int(pos)])
        guard Self.daLabel(unit) == 0x24 else { return nil }
        let leafPos = pos ^ Self.daOffset(unit)
        if Self.daHasLeaf(unit) {
            guard Int(leafPos) < unitCount else { return nil }
            let leafUnit = UInt32(littleEndian: units[Int(leafPos)])
            return Self.daValue(leafUnit)
        }
        return nil
    }

    @inline(__always)
    private static func daHasLeaf(_ unit: UInt32) -> Bool {
        ((unit >> 8) & 1) == 1
    }

    @inline(__always)
    private static func daValue(_ unit: UInt32) -> Int32 {
        Int32(bitPattern: unit & 0x7FFF_FFFF)
    }

    @inline(__always)
    private static func daLabel(_ unit: UInt32) -> UInt32 {
        unit & 0x8000_00FF
    }

    @inline(__always)
    private static func daOffset(_ unit: UInt32) -> UInt32 {
        (unit >> 10) << ((unit & (1 << 9)) >> 6)
    }

    @inline(__always)
    private static func scaleValue(_ value: Int32) -> Double {
        value >= 0 ? Double(value) / kValueScale : -1.0
    }

    // MARK: - Rime Gram Compact Unicode Encoding (`gram_encoding.cc`)

    public static func encode(string: String) -> [UInt8] {
        encode(scalars: Array(string.unicodeScalars))
    }

    /// Encode a single Unicode scalar into LSB-first bytes inside `out`, returning byte count (1..5).
    @inline(__always)
    private static func encodeScalar(_ scalarValue: UInt32, into out: inout UInt64) -> Int {
        var u = scalarValue
        if u < 0x80 {
            out = UInt64(u == 0 ? 0xE0 : u)
            return 1
        } else if u >= 0x4000 && u < 0xA000 {
            if (u & 0xFF) == 0 {
                let b0: UInt64 = 0xE1
                let b1 = UInt64((u >> 8) + 0x40)
                out = b0 | (b1 &<< 8)
            } else {
                let b0 = UInt64((u >> 8) + 0x40)
                let b1 = UInt64(u & 0xFF)
                out = b0 | (b1 &<< 8)
            }
            return 2
        } else {
            var bits = 32
            while bits > 0 && (u & 0xFE00_0000) == 0 {
                bits -= 7
                u <<= 7
            }
            var bytesToEncode = (bits + 6) / 7
            var packed = UInt64(0xE0 | bytesToEncode)
            var shift: UInt64 = 8
            let total = 1 + bytesToEncode
            while bytesToEncode > 0 {
                bytesToEncode -= 1
                let b = UInt64(((u >> 25) & 0x7F) | 0x80)
                packed |= b &<< shift
                shift += 8
                u <<= 7
            }
            out = packed
            return total
        }
    }

    private static func encode(scalars: [UnicodeScalar]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(scalars.count * 2)
        for scalar in scalars {
            var packed: UInt64 = 0
            let len = encodeScalar(scalar.value, into: &packed)
            for k in 0..<len {
                out.append(UInt8((packed &>> UInt64(k &<< 3)) & 0xFF))
            }
        }
        return out
    }

    @inline(__always)
    private static func advanceEncodedByteCount(_ lead: UInt8) -> Int {
        if (lead & 0x80) == 0 {
            return 1
        } else if (lead & 0xF0) == 0xE0 {
            return Int(lead & 0x0F) + 1
        } else {
            return 2
        }
    }

    private static func encodedUnicodeLength(_ encoded: [UInt8], byteLength: Int) -> Int {
        var idx = 0
        var count = 0
        let end = min(byteLength, encoded.count)
        while idx < end {
            idx += advanceEncodedByteCount(encoded[idx])
            count += 1
        }
        return count
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    private static func readInt32LE(_ data: Data, at offset: Int) -> Int32 {
        Int32(bitPattern: readUInt32LE(data, at: offset))
    }
}
