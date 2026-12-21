import Foundation

/// Pure-Swift, zero-dependency ByteLevel BPE tokenizer loaded from a HuggingFace
/// Hunyuan-0.5B `tokenizer.json` (`Sequence` of `Split(Isolated)` pre-tokenizer stages + GPT-2 byte table)
/// or directly from a zero-copy `mmap` binary cache (`MXBPE01`).
///
/// Uses an O(1) open-addressing `mmap` merge table (zero dirty heap for the ~120K BPE merges) and an
/// integer-ID doubly-linked list + binary min-heap (`O(N log N)`, zero String allocations inside the merge loop)
/// for bit-exact encoding.
public final class ByteLevelBPETokenizer: @unchecked Sendable {
    private static let magic: UInt64 = 0x00_31_30_45_50_42_58_4D // "MXBPE01\0" little-endian
    private static let formatVersion: UInt32 = 1
    private static let headerSize = 96
    private static let byteTableSize = 256 * 4
    private static let mergeSlotSize = 16
    private static let emptyPairKey: UInt64 = UInt64.max

    /// Pre-tokenized context split into an immutable stable prefix and a short trailing boundary tail
    /// so candidate suffixes can be encoded incrementally without re-tokenizing the full context.
    public struct PreparedContext: Sendable, Equatable {
        public let fullTokenIDs: [Int32]
        public let stablePrefixIDs: [Int32]
        public let boundaryTail: String

        public init(fullTokenIDs: [Int32], stablePrefixIDs: [Int32], boundaryTail: String) {
            self.fullTokenIDs = fullTokenIDs
            self.stablePrefixIDs = stablePrefixIDs
            self.boundaryTail = boundaryTail
        }
    }

    public let bosTokenID: Int32
    public let padTokenID: Int32
    public let vocabSize: Int

    private let mappedStorage: NSData
    private let basePtr: UnsafeRawPointer
    private let mergeTableOffset: Int
    private let mergeCapacity: Int
    private let byteToTokenID: [Int32]
    let splitStages: [NSRegularExpression]
    let cacheLock = NSLock()
    var pieceCache: [String: [Int32]] = [:]
    var fullStringCache: [String: [Int32]] = [:]
    var _cacheLockAcquisitions: UInt64 = 0

    var cacheLockAcquisitionCount: UInt64 {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return _cacheLockAcquisitions
    }

    private struct TokenizerFile: Decodable {
        struct AddedToken: Decodable {
            let id: Int32
            let content: String
        }
        struct Model: Decodable {
            let vocab: [String: Int32]
            let merges: [MergeItem]
        }
        enum MergeItem: Decodable {
            case pair(String, String)
            case joined(String)

            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let arr = try? container.decode([String].self), arr.count == 2 {
                    self = .pair(arr[0], arr[1])
                } else {
                    let s = try container.decode(String.self)
                    self = .joined(s)
                }
            }
        }
        struct PreTokenizerSpec: Decodable {
            struct PatternSpec: Decodable {
                let Regex: String?
            }
            let type: String?
            let pattern: PatternSpec?
            let behavior: String?
            let invert: Bool?
            let pretokenizers: [PreTokenizerSpec]?
        }
        let added_tokens: [AddedToken]?
        let pre_tokenizer: PreTokenizerSpec?
        let model: Model
    }

    public convenience init?(url: URL) {
        self.init(url: url, cacheDirectory: nil)
    }

    public convenience init?(url: URL, cacheDirectory: URL?) {
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }

        // Fast path: input file is already a prebuilt MXBPE01 mmap binary.
        if let directData = try? NSData(contentsOf: url, options: .mappedIfSafe),
           Self.hasValidMagic(directData) {
            self.init(mappedStorage: directData, expectedSourceSHA256: nil)
            return
        }

        guard let sourceData = try? NSData(contentsOf: url, options: .mappedIfSafe),
              sourceData.length > 0 else {
            return nil
        }
        let shaBytes = MmapDecoderLexicon.sha256Bytes(of: sourceData)
        let shaHexPrefix = MmapDecoderLexicon.hexPrefix(shaBytes, byteCount: 8)

        // 1. Optional prebuilt sidecar `<stem>.mxbpe` next to `rescorer_tokenizer.json`.
        let siblingURL = url.deletingPathExtension().appendingPathExtension("mxbpe")
        if let siblingData = try? NSData(contentsOf: siblingURL, options: .mappedIfSafe),
           Self.matchesHeader(siblingData, expectedSourceSHA256: shaBytes) {
            self.init(mappedStorage: siblingData, expectedSourceSHA256: shaBytes)
            return
        }

        // 2. SHA-256-keyed mmap cache in ~/Library/Caches/MixedInput/mmap_cache (or caller override).
        let cacheDir = MmapDecoderLexicon.resolveCacheDirectory(override: cacheDirectory)
        let cacheFileName = "rescorer_tokenizer_\(shaHexPrefix).mxbpe"
        let cacheURL = cacheDir.appendingPathComponent(cacheFileName)
        if let cachedData = try? NSData(contentsOf: cacheURL, options: .mappedIfSafe),
           Self.matchesHeader(cachedData, expectedSourceSHA256: shaBytes) {
            self.init(mappedStorage: cachedData, expectedSourceSHA256: shaBytes)
            return
        }

        // 3. Cache miss: parse JSON inside autoreleasepool, emit compact MXBPE01 binary, persist & mmap.
        let builtData: Data? = autoreleasepool {
            Self.buildMXBPEData(fromJSONData: sourceData, sourceSHA256: shaBytes)
        }
        guard let builtData else {
            return nil
        }

        if MmapDecoderLexicon.writeAtomically(builtData, to: cacheURL) {
            MmapDecoderLexicon.pruneStaleCacheFiles(in: cacheDir, prefix: "rescorer_tokenizer_", suffix: ".mxbpe", keeping: cacheFileName)
            if let mapped = try? NSData(contentsOf: cacheURL, options: .mappedIfSafe),
               Self.matchesHeader(mapped, expectedSourceSHA256: shaBytes) {
                self.init(mappedStorage: mapped, expectedSourceSHA256: shaBytes)
                return
            }
        }

        // Fallback if cache directory is read-only: wrap the compact flat buffer directly.
        self.init(mappedStorage: builtData as NSData, expectedSourceSHA256: shaBytes)
    }

    private init?(mappedStorage nsData: NSData, expectedSourceSHA256: [UInt8]?) {
        guard nsData.length >= Self.headerSize + Self.byteTableSize else { return nil }
        let b = nsData.bytes
        let magicVal = UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
        let ver = UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
        guard magicVal == Self.magic, ver == Self.formatVersion else { return nil }

        guard let vSize = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 12, as: UInt32.self))),
              let mCap = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 24, as: UInt32.self))),
              let rCount = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: 28, as: UInt32.self))),
              let byteOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 32, as: UInt64.self))),
              let regexOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 40, as: UInt64.self))),
              let mergeOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 48, as: UInt64.self))),
              let declaredSize = MmapBinaryBounds.exactOffset(UInt64(littleEndian: b.loadUnaligned(fromByteOffset: 56, as: UInt64.self))) else {
            return nil
        }
        let bosID = Int32(littleEndian: b.loadUnaligned(fromByteOffset: 16, as: Int32.self))
        let padID = Int32(littleEndian: b.loadUnaligned(fromByteOffset: 20, as: Int32.self))

        guard declaredSize == nsData.length,
              vSize > 0, rCount > 0,
              mCap == 0 || (mCap > 0 && (mCap & (mCap - 1)) == 0),
              byteOff >= Self.headerSize, (byteOff & 7) == 0,
              (regexOff & 7) == 0,
              mergeOff >= regexOff, (mergeOff & 7) == 0,
              MmapBinaryBounds.checkedByteRange(offset: byteOff, byteCount: Self.byteTableSize, limit: regexOff) != nil,
              MmapBinaryBounds.checkedSectionEnd(offset: mergeOff, count: mCap, elementSize: Self.mergeSlotSize, limit: nsData.length) != nil else {
            return nil
        }

        if let expected = expectedSourceSHA256 {
            guard expected.count == 32 else { return nil }
            let hashPtr = b.advanced(by: 64).assumingMemoryBound(to: UInt8.self)
            for i in 0..<32 where hashPtr[i] != expected[i] {
                return nil
            }
        }

        var byteIDs = Array(repeating: Int32(-1), count: 256)
        for i in 0..<256 {
            byteIDs[i] = Int32(littleEndian: b.loadUnaligned(fromByteOffset: byteOff + i * 4, as: Int32.self))
        }

        var parsedStages: [NSRegularExpression] = []
        parsedStages.reserveCapacity(min(rCount, (mergeOff - regexOff) / 4))
        var rCursor = regexOff
        let u8Ptr = b.assumingMemoryBound(to: UInt8.self)
        for _ in 0..<rCount {
            guard let lenEnd = MmapBinaryBounds.checkedByteRange(offset: rCursor, byteCount: 4, limit: mergeOff) else {
                return nil
            }
            guard let blen = MmapBinaryBounds.exactInt(UInt32(littleEndian: b.loadUnaligned(fromByteOffset: rCursor, as: UInt32.self))),
                  blen > 0,
                  let patEnd = MmapBinaryBounds.checkedByteRange(offset: lenEnd, byteCount: blen, limit: mergeOff) else {
                return nil
            }
            let pat = String(decoding: UnsafeBufferPointer(start: u8Ptr.advanced(by: lenEnd), count: blen), as: UTF8.self)
            rCursor = patEnd
            guard let compiled = try? NSRegularExpression(pattern: pat, options: []) else {
                return nil
            }
            parsedStages.append(compiled)
        }
        guard !parsedStages.isEmpty else { return nil }

        self.mappedStorage = nsData
        self.basePtr = b
        self.mergeTableOffset = mergeOff
        self.mergeCapacity = mCap
        self.vocabSize = vSize
        self.bosTokenID = bosID
        self.padTokenID = padID
        self.byteToTokenID = byteIDs
        self.splitStages = parsedStages
    }

    private static func hasValidMagic(_ nsData: NSData) -> Bool {
        guard nsData.length >= Self.headerSize else { return false }
        let m = UInt64(littleEndian: nsData.bytes.loadUnaligned(fromByteOffset: 0, as: UInt64.self))
        let v = UInt32(littleEndian: nsData.bytes.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
        return m == Self.magic && v == Self.formatVersion
    }

    static func matchesHeader(_ nsData: NSData, expectedSourceSHA256: [UInt8]) -> Bool {
        guard hasValidMagic(nsData), expectedSourceSHA256.count == 32 else { return false }
        guard let declaredSize = MmapBinaryBounds.exactOffset(
            UInt64(littleEndian: nsData.bytes.loadUnaligned(fromByteOffset: 56, as: UInt64.self))
        ), declaredSize == nsData.length else {
            return false
        }
        let hashPtr = nsData.bytes.advanced(by: 64).assumingMemoryBound(to: UInt8.self)
        for i in 0..<32 where hashPtr[i] != expectedSourceSHA256[i] {
            return false
        }
        return true
    }

    private static func nextPowerOfTwo(_ n: Int) -> Int {
        var p = 1
        while p < n { p <<= 1 }
        return p
    }

    private static func align8(_ x: Int) -> Int {
        (x + 7) & ~7
    }

    @inline(__always)
    private static func hash64(_ x: UInt64) -> UInt64 {
        var h = x
        h ^= h >> 30
        h &*= 0xbf58_476d_1ce4_e5b9
        h ^= h >> 27
        h &*= 0x94d0_49bb_1331_11eb
        h ^= h >> 31
        return h
    }

    @inline(__always)
    private static func pairKey(_ a: Int32, _ b: Int32) -> UInt64 {
        (UInt64(UInt32(bitPattern: a)) << 32) | UInt64(UInt32(bitPattern: b))
    }

    @inline(__always)
    private func lookupMerge(_ a: Int32, _ b: Int32) -> (rank: Int, mergedID: Int32)? {
        guard mergeCapacity > 0 else { return nil }
        let key = Self.pairKey(a, b)
        guard key != Self.emptyPairKey else { return nil }
        let mask = UInt64(mergeCapacity - 1)
        var slot = Int(Self.hash64(key) & mask)
        return withExtendedLifetime(mappedStorage) {
            let ptr = basePtr.advanced(by: mergeTableOffset)
            let maskInt = mergeCapacity - 1
            var probes = 0
            while probes < mergeCapacity {
                let off = slot << 4
                let k = UInt64(littleEndian: ptr.loadUnaligned(fromByteOffset: off, as: UInt64.self))
                if k == key {
                    let rank = Int(Int32(littleEndian: ptr.loadUnaligned(fromByteOffset: off + 8, as: Int32.self)))
                    let merged = Int32(littleEndian: ptr.loadUnaligned(fromByteOffset: off + 12, as: Int32.self))
                    return (rank, merged)
                }
                if k == Self.emptyPairKey {
                    return nil
                }
                slot = (slot + 1) & maskInt
                probes += 1
            }
            return nil
        }
    }

    private static func buildMXBPEData(fromJSONData nsData: NSData, sourceSHA256: [UInt8]) -> Data? {
        guard sourceSHA256.count == 32 else { return nil }
        let rawData = Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: nsData.bytes), count: nsData.length, deallocator: .none)
        guard let parsed = try? JSONDecoder().decode(TokenizerFile.self, from: rawData) else {
            return nil
        }

        var vocabMap = parsed.model.vocab
        var bos: Int32?
        var pad: Int32?
        if let added = parsed.added_tokens {
            for tok in added {
                vocabMap[tok.content] = tok.id
                if tok.content == "<｜hy_begin▁of▁sentence｜>" {
                    bos = tok.id
                } else if tok.content == "<｜hy_▁pad▁｜>" {
                    pad = tok.id
                }
            }
        }
        guard let bosID = bos, let padID = pad else {
            return nil
        }

        var byteIDs = Array(repeating: Int32(-1), count: 256)
        let byteToChar = Self.buildGPT2ByteToUnicodeTable()
        for b in 0..<256 {
            if let id = vocabMap[String(byteToChar[b])] {
                byteIDs[b] = id
            }
        }

        // Parse required HF Sequence of Split(Isolated) pre-tokenizer regex stages (Hunyuan-0.5B).
        var regexPatterns: [String] = []
        if let pt = parsed.pre_tokenizer, pt.type == "Sequence", let sub = pt.pretokenizers {
            for stage in sub {
                if stage.type == "Split",
                   (stage.behavior ?? "Isolated") == "Isolated",
                   !(stage.invert ?? false),
                   let rxPat = stage.pattern?.Regex,
                   (try? NSRegularExpression(pattern: rxPat, options: [])) != nil {
                    regexPatterns.append(rxPat)
                }
            }
        }
        guard !regexPatterns.isEmpty else {
            return nil
        }

        let mergeCap = parsed.model.merges.isEmpty ? 0 : nextPowerOfTwo(max(16, parsed.model.merges.count * 2))
        let mask = max(0, mergeCap - 1)
        var mKeys = Array(repeating: emptyPairKey, count: mergeCap)
        var mRanks = Array(repeating: Int32(0), count: mergeCap)
        var mIDs = Array(repeating: Int32(0), count: mergeCap)

        if mergeCap > 0 {
            for (idx, item) in parsed.model.merges.enumerated() {
                let a: String
                let b: String
                switch item {
                case .pair(let left, let right):
                    a = left
                    b = right
                case .joined(let s):
                    let parts = s.split(separator: " ", maxSplits: 1)
                    guard parts.count == 2 else { continue }
                    a = String(parts[0])
                    b = String(parts[1])
                }
                guard let ia = vocabMap[a], let ib = vocabMap[b], let im = vocabMap[a + b] else {
                    continue
                }
                let key = pairKey(ia, ib)
                guard key != emptyPairKey else { continue }
                var slot = Int(hash64(key) & UInt64(mask))
                while true {
                    let cur = mKeys[slot]
                    if cur == emptyPairKey {
                        mKeys[slot] = key
                        mRanks[slot] = Int32(idx)
                        mIDs[slot] = im
                        break
                    }
                    if cur == key {
                        // First-write-wins matches original `if merges[key] == nil`.
                        break
                    }
                    slot = (slot + 1) & mask
                }
            }
        }

        let regexUTF8 = regexPatterns.map { Array($0.utf8) }
        let regexSectionBytes = regexUTF8.reduce(0) { $0 + 4 + $1.count }

        let byteOff = align8(headerSize)
        let regexOff = align8(byteOff + byteTableSize)
        let mergeOff = align8(regexOff + regexSectionBytes)
        let totalSize = align8(mergeOff + mergeCap * mergeSlotSize)

        var out = Data(count: totalSize)
        out.withUnsafeMutableBytes { raw in
            guard let dst = raw.baseAddress else { return }

            @inline(__always)
            func storeU32(_ val: UInt32, at offset: Int) {
                var le = val.littleEndian
                memcpy(dst.advanced(by: offset), &le, 4)
            }
            @inline(__always)
            func storeI32(_ val: Int32, at offset: Int) {
                var le = val.littleEndian
                memcpy(dst.advanced(by: offset), &le, 4)
            }
            @inline(__always)
            func storeU64(_ val: UInt64, at offset: Int) {
                var le = val.littleEndian
                memcpy(dst.advanced(by: offset), &le, 8)
            }

            // Header (96 bytes)
            storeU64(magic, at: 0)
            storeU32(formatVersion, at: 8)
            storeU32(UInt32(vocabMap.count), at: 12)
            storeI32(bosID, at: 16)
            storeI32(padID, at: 20)
            storeU32(UInt32(mergeCap), at: 24)
            storeU32(UInt32(regexUTF8.count), at: 28)
            storeU64(UInt64(byteOff), at: 32)
            storeU64(UInt64(regexOff), at: 40)
            storeU64(UInt64(mergeOff), at: 48)
            storeU64(UInt64(totalSize), at: 56)
            sourceSHA256.withUnsafeBytes { hBuf in
                if let hBase = hBuf.baseAddress {
                    memcpy(dst.advanced(by: 64), hBase, 32)
                }
            }

            // Byte-to-token table
            for i in 0..<256 {
                storeI32(byteIDs[i], at: byteOff + i * 4)
            }

            // Regex patterns
            var cursor = regexOff
            for bytes in regexUTF8 {
                storeU32(UInt32(bytes.count), at: cursor)
                cursor += 4
                bytes.withUnsafeBytes { buf in
                    if let p = buf.baseAddress {
                        memcpy(dst.advanced(by: cursor), p, bytes.count)
                    }
                }
                cursor += bytes.count
            }

            // Merge hash table
            for i in 0..<mergeCap {
                let sOff = mergeOff + i * mergeSlotSize
                storeU64(mKeys[i], at: sOff)
                storeI32(mRanks[i], at: sOff + 8)
                storeI32(mIDs[i], at: sOff + 12)
            }
        }
        return out
    }

    /// Encode plain UTF-8 text into token IDs (without adding BOS/EOS).
    public func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if let hit = cachedFull(for: text) {
            return hit
        }

        let pieces = splitPieces([text], fromStage: 0)
        let result = encodePieces(pieces)
        storeCachedFull(result, for: text)
        return result
    }

    func encodePreToken(_ chunk: String) -> [Int32] {
        var vals: [Int32] = []
        vals.reserveCapacity(chunk.utf8.count)
        for byte in chunk.utf8 {
            let id = byteToTokenID[Int(byte)]
            if id >= 0 {
                vals.append(id)
            }
        }
        return applyBPEMerges(vals)
    }

    private func applyBPEMerges(_ initialVals: [Int32]) -> [Int32] {
        var vals = initialVals
        let n = vals.count
        if n <= 1 {
            return vals
        }

        // Doubly-linked index arrays + binary min-heap keyed by (rank, pos) for O(N log N) exact BPE.
        var prev = Array(repeating: -1, count: n)
        var next = Array(repeating: -1, count: n)
        var alive = Array(repeating: true, count: n)
        for i in 0..<n {
            prev[i] = i - 1
            next[i] = (i + 1 < n) ? (i + 1) : -1
        }

        var heap: [(rank: Int, pos: Int, merged: Int32)] = []
        heap.reserveCapacity(n * 2)

        @inline(__always)
        func pushHeap(_ item: (rank: Int, pos: Int, merged: Int32)) {
            heap.append(item)
            var i = heap.count - 1
            while i > 0 {
                let p = (i - 1) >> 1
                let a = heap[i]
                let b = heap[p]
                if a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos) {
                    heap.swapAt(i, p)
                    i = p
                } else {
                    break
                }
            }
        }

        @inline(__always)
        func popHeap() -> (rank: Int, pos: Int, merged: Int32) {
            let top = heap[0]
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var i = 0
                let count = heap.count
                while true {
                    let l = (i << 1) + 1
                    if l >= count { break }
                    var best = l
                    let r = l + 1
                    if r < count {
                        let hr = heap[r]
                        let hl = heap[l]
                        if hr.rank < hl.rank || (hr.rank == hl.rank && hr.pos < hl.pos) {
                            best = r
                        }
                    }
                    let hb = heap[best]
                    let hi = heap[i]
                    if hb.rank < hi.rank || (hb.rank == hi.rank && hb.pos < hi.pos) {
                        heap.swapAt(i, best)
                        i = best
                    } else {
                        break
                    }
                }
            }
            return top
        }

        for i in 0..<(n - 1) {
            if let hit = lookupMerge(vals[i], vals[i + 1]) {
                pushHeap((hit.rank, i, hit.mergedID))
            }
        }

        while !heap.isEmpty {
            let top = popHeap()
            let i = top.pos
            if !alive[i] { continue }
            let j = next[i]
            if j < 0 || !alive[j] { continue }
            guard let hit = lookupMerge(vals[i], vals[j]), hit.rank == top.rank else {
                continue
            }

            vals[i] = hit.mergedID
            alive[j] = false
            let nj = next[j]
            next[i] = nj
            if nj >= 0 {
                prev[nj] = i
            }

            let pi = prev[i]
            if pi >= 0 {
                if let hp = lookupMerge(vals[pi], vals[i]) {
                    pushHeap((hp.rank, pi, hp.mergedID))
                }
            }
            if nj >= 0 {
                if let hn = lookupMerge(vals[i], vals[nj]) {
                    pushHeap((hn.rank, i, hn.mergedID))
                }
            }
        }

        var ids: [Int32] = []
        ids.reserveCapacity(n)
        var cur = 0
        while cur >= 0 {
            if alive[cur] {
                ids.append(vals[cur])
            }
            cur = next[cur]
        }
        return ids
    }

    private static func buildGPT2ByteToUnicodeTable() -> [Character] {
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
        var table = Array(repeating: Character("\u{0000}"), count: 256)
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                table[b] = Character(scalar)
            }
        }
        return table
    }
}
