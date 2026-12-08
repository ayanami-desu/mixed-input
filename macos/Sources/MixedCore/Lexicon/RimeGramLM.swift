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
        let contextScalars = Array(context.unicodeScalars.suffix(n))
        let wordAllScalars = Array(word.unicodeScalars)
        let wordScalars = Array(wordAllScalars.prefix(n))
        guard !contextScalars.isEmpty, !wordScalars.isEmpty else {
            return config.nonCollocationPenalty
        }

        let encodedContext = Self.encode(scalars: contextScalars)
        let encodedWord = Self.encode(scalars: wordScalars)

        var result = config.nonCollocationPenalty
        var ctxByteOffset = 0
        var remainingCtxLen = contextScalars.count

        while remainingCtxLen > 0 && ctxByteOffset < encodedContext.count {
            let ctxSlice = encodedContext[ctxByteOffset...]
            forEachMatch(contextBytes: ctxSlice, wordBytes: encodedWord) { byteLength, value in
                let matchUnicodeLen = Self.encodedUnicodeLength(encodedWord, byteLength: byteLength)
                let collocationLen = remainingCtxLen + matchUnicodeLen
                let matchesWhole = (ctxByteOffset == 0 && byteLength == encodedWord.count)
                let penalty = (collocationLen >= config.collocationMinLength || matchesWhole)
                    ? config.collocationPenalty
                    : config.weakCollocationPenalty
                let score = Self.scaleValue(value) + penalty
                if score > result {
                    result = score
                }
            }
            ctxByteOffset += Self.advanceEncodedByteCount(encodedContext[ctxByteOffset])
            remainingCtxLen -= 1
        }

        if isRear && wordScalars.count == wordAllScalars.count {
            if let value = firstMatchValue(contextBytes: encodedWord[...], wordBytes: Self.dollarBytes) {
                let score = Self.scaleValue(value) + config.rearPenalty
                if score > result {
                    result = score
                }
            }
        }

        return result
    }

    /// Pre-encoded word token for fast repeated inner-loop queries against multiple beam states.
    public struct EncodedWord: Sendable {
        public let bytes: [UInt8]
        public let fullScalarCount: Int
        public let queryScalarCount: Int

        public init(word: String, maxQueryScalars: Int) {
            let all = Array(word.unicodeScalars)
            self.fullScalarCount = all.count
            let prefixScalars = all.count <= maxQueryScalars ? all : Array(all.prefix(maxQueryScalars))
            self.queryScalarCount = prefixScalars.count
            self.bytes = RimeGramLM.encode(scalars: prefixScalars)
        }
    }

    /// Pre-encoded trailing Chinese context stored directly on Viterbi beam `PathState`.
    public struct EncodedContext: Sendable {
        public let bytes: [UInt8]
        public let scalarCount: Int

        public static let empty = EncodedContext(bytes: [], scalarCount: 0)

        public init(text: String, maxScalars: Int = 4) {
            let all = Array(text.unicodeScalars)
            let tail = all.count <= maxScalars ? all : Array(all.suffix(maxScalars))
            self.scalarCount = tail.count
            self.bytes = RimeGramLM.encode(scalars: tail)
        }

        private init(bytes: [UInt8], scalarCount: Int) {
            self.bytes = bytes
            self.scalarCount = scalarCount
        }

        public func appending(_ addedText: String, maxScalars: Int = 4) -> EncodedContext {
            let added = Array(addedText.unicodeScalars)
            if added.count >= maxScalars {
                let tail = Array(added.suffix(maxScalars))
                return EncodedContext(bytes: RimeGramLM.encode(scalars: tail), scalarCount: tail.count)
            }
            var combinedBytes = bytes
            var combinedCount = scalarCount
            let addedBytes = RimeGramLM.encode(scalars: added)
            combinedBytes.append(contentsOf: addedBytes)
            combinedCount += added.count
            var dropOffset = 0
            while combinedCount > maxScalars && dropOffset < combinedBytes.count {
                dropOffset += RimeGramLM.advanceEncodedByteCount(combinedBytes[dropOffset])
                combinedCount -= 1
            }
            if dropOffset > 0 {
                combinedBytes.removeFirst(dropOffset)
            }
            return EncodedContext(bytes: combinedBytes, scalarCount: combinedCount)
        }
    }

    public func preencodeWord(_ word: String) -> EncodedWord {
        let n = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        return EncodedWord(word: word, maxQueryScalars: n)
    }

    /// Fast zero-reencode collocation bonus using pre-encoded context and word buffers.
    public func collocationBonus(context: EncodedContext, word: EncodedWord, isRear: Bool = false) -> Double {
        guard context.scalarCount > 0, !word.bytes.isEmpty else { return 0.0 }
        let maxCtx = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        var ctxByteOffset = 0
        var remainingCtxLen = context.scalarCount
        while remainingCtxLen > maxCtx && ctxByteOffset < context.bytes.count {
            ctxByteOffset += Self.advanceEncodedByteCount(context.bytes[ctxByteOffset])
            remainingCtxLen -= 1
        }
        let initialOffset = ctxByteOffset

        var result = config.nonCollocationPenalty
        while remainingCtxLen > 0 && ctxByteOffset < context.bytes.count {
            let ctxSlice = context.bytes[ctxByteOffset...]
            forEachMatch(contextBytes: ctxSlice, wordBytes: word.bytes) { byteLength, value in
                let matchUnicodeLen = Self.encodedUnicodeLength(word.bytes, byteLength: byteLength)
                let collocationLen = remainingCtxLen + matchUnicodeLen
                let matchesWhole = (ctxByteOffset == initialOffset && byteLength == word.bytes.count)
                let penalty = (collocationLen >= config.collocationMinLength || matchesWhole)
                    ? config.collocationPenalty
                    : config.weakCollocationPenalty
                let score = Self.scaleValue(value) + penalty
                if score > result {
                    result = score
                }
            }
            ctxByteOffset += Self.advanceEncodedByteCount(context.bytes[ctxByteOffset])
            remainingCtxLen -= 1
        }

        if isRear && word.queryScalarCount == word.fullScalarCount {
            if let value = firstMatchValue(contextBytes: word.bytes[...], wordBytes: Self.dollarBytes) {
                let score = Self.scaleValue(value) + config.rearPenalty
                if score > result {
                    result = score
                }
            }
        }
        return max(0.0, result - config.nonCollocationPenalty)
    }

    /// Fast zero-reencode rear-only bonus (`word + "$"`).
    public func rearBonus(word: EncodedWord) -> Double {
        guard !word.bytes.isEmpty, word.queryScalarCount == word.fullScalarCount else { return 0.0 }
        guard let value = firstMatchValue(contextBytes: word.bytes[...], wordBytes: Self.dollarBytes) else { return 0.0 }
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
        let wordScalars = Array(word.unicodeScalars)
        let n = min(Self.kMaxEncodedUnicode, max(1, config.collocationMaxLength - 1))
        guard !wordScalars.isEmpty, wordScalars.count <= n else { return 0.0 }
        let encodedWord = Self.encode(scalars: wordScalars)
        guard let value = firstMatchValue(contextBytes: encodedWord[...], wordBytes: Self.dollarBytes) else { return 0.0 }
        let score = Self.scaleValue(value) + config.rearPenalty
        return max(0.0, score - config.nonCollocationPenalty)
    }

    // MARK: - Darts-clone Double-Array Trie Lookup (Zero Heap Allocation)

    private func forEachMatch(
        contextBytes: ArraySlice<UInt8>,
        wordBytes: [UInt8],
        _ body: (_ byteLength: Int, _ value: Int32) -> Void
    ) {
        guard !wordBytes.isEmpty else { return }

        mappedData.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return }
            let units = basePtr.advanced(by: arrayOffset).assumingMemoryBound(to: UInt32.self)

            var nodePos: UInt32 = 0
            var unit = UInt32(littleEndian: units[0])

            // 1. Traverse `contextBytes`
            for b in contextBytes {
                let nextPos = nodePos ^ Self.daOffset(unit) ^ UInt32(b)
                guard Int(nextPos) < unitCount else { return }
                unit = UInt32(littleEndian: units[Int(nextPos)])
                guard Self.daLabel(unit) == UInt32(b) else { return }
                nodePos = nextPos
            }

            // 2. Common-prefix search `wordBytes` from `nodePos` with zero heap allocations
            var matchCount = 0
            var pos = nodePos ^ Self.daOffset(unit)
            for i in 0..<wordBytes.count {
                let b = wordBytes[i]
                pos ^= UInt32(b)
                guard Int(pos) < unitCount else { break }
                unit = UInt32(littleEndian: units[Int(pos)])
                guard Self.daLabel(unit) == UInt32(b) else { break }
                pos ^= Self.daOffset(unit)
                if Self.daHasLeaf(unit) {
                    guard Int(pos) < unitCount else { break }
                    let leafUnit = UInt32(littleEndian: units[Int(pos)])
                    body(i + 1, Self.daValue(leafUnit))
                    matchCount += 1
                    if matchCount >= Self.kMaxResults { break }
                }
            }
        }
    }

    private func firstMatchValue(contextBytes: ArraySlice<UInt8>, wordBytes: [UInt8]) -> Int32? {
        guard !wordBytes.isEmpty else { return nil }

        return mappedData.withUnsafeBytes { rawBuf -> Int32? in
            guard let basePtr = rawBuf.baseAddress else { return nil }
            let units = basePtr.advanced(by: arrayOffset).assumingMemoryBound(to: UInt32.self)

            var nodePos: UInt32 = 0
            var unit = UInt32(littleEndian: units[0])

            for b in contextBytes {
                let nextPos = nodePos ^ Self.daOffset(unit) ^ UInt32(b)
                guard Int(nextPos) < unitCount else { return nil }
                unit = UInt32(littleEndian: units[Int(nextPos)])
                guard Self.daLabel(unit) == UInt32(b) else { return nil }
                nodePos = nextPos
            }

            var pos = nodePos ^ Self.daOffset(unit)
            for b in wordBytes {
                pos ^= UInt32(b)
                guard Int(pos) < unitCount else { return nil }
                unit = UInt32(littleEndian: units[Int(pos)])
                guard Self.daLabel(unit) == UInt32(b) else { return nil }
                pos ^= Self.daOffset(unit)
                if Self.daHasLeaf(unit) {
                    guard Int(pos) < unitCount else { return nil }
                    let leafUnit = UInt32(littleEndian: units[Int(pos)])
                    return Self.daValue(leafUnit)
                }
            }
            return nil
        }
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

    private static func encode(scalars: [UnicodeScalar]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(scalars.count * 2)
        for scalar in scalars {
            var u = scalar.value
            if u < 0x80 {
                out.append(u == 0 ? 0xE0 : UInt8(u))
            } else if u >= 0x4000 && u < 0xA000 {
                if (u & 0xFF) == 0 {
                    out.append(0xE1)
                    out.append(UInt8((u >> 8) + 0x40))
                } else {
                    out.append(UInt8((u >> 8) + 0x40))
                    out.append(UInt8(u & 0xFF))
                }
            } else {
                var bits = 32
                while bits > 0 && (u & 0xFE00_0000) == 0 {
                    bits -= 7
                    u <<= 7
                }
                var bytesToEncode = (bits + 6) / 7
                out.append(UInt8(0xE0 | bytesToEncode))
                while bytesToEncode > 0 {
                    bytesToEncode -= 1
                    out.append(UInt8(((u >> 25) & 0x7F) | 0x80))
                    u <<= 7
                }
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
