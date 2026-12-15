import Foundation

/// Pure-Swift, zero-dependency ByteLevel BPE tokenizer loaded directly from a HuggingFace
/// Hunyuan-0.5B `tokenizer.json` (`Sequence` of `Split(Isolated)` pre-tokenizer stages + GPT-2 byte table).
///
/// Uses an integer-ID doubly-linked list + binary min-heap (`O(N log N)`, zero String allocations
/// inside the BPE merge loop) for bit-exact encoding.
public final class ByteLevelBPETokenizer: @unchecked Sendable {
    public let bosTokenID: Int32
    public let padTokenID: Int32
    public let vocabSize: Int

    private struct MergeEntry {
        let rank: Int
        let mergedID: Int32
    }

    private let byteToTokenID: [Int32]
    private let pairMerge: [UInt64: MergeEntry]
    private let splitStages: [NSRegularExpression]
    private let cacheLock = NSLock()
    private var pieceCache: [String: [Int32]] = [:]
    private var fullStringCache: [String: [Int32]] = [:]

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

    public init?(url: URL) {
        guard let data = try? Data(contentsOf: url),
              let parsed = try? JSONDecoder().decode(TokenizerFile.self, from: data) else {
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

        var merges: [UInt64: MergeEntry] = [:]
        merges.reserveCapacity(parsed.model.merges.count)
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
            if let ia = vocabMap[a], let ib = vocabMap[b], let im = vocabMap[a + b] {
                let key = Self.pairKey(ia, ib)
                if merges[key] == nil {
                    merges[key] = MergeEntry(rank: idx, mergedID: im)
                }
            }
        }

        // Parse required HF Sequence of Split(Isolated) pre-tokenizer regex stages (Hunyuan-0.5B).
        var parsedStages: [NSRegularExpression] = []
        if let pt = parsed.pre_tokenizer, pt.type == "Sequence", let sub = pt.pretokenizers {
            for stage in sub {
                if stage.type == "Split",
                   (stage.behavior ?? "Isolated") == "Isolated",
                   !(stage.invert ?? false),
                   let rxPat = stage.pattern?.Regex,
                   let compiled = try? NSRegularExpression(pattern: rxPat, options: []) {
                    parsedStages.append(compiled)
                }
            }
        }
        guard !parsedStages.isEmpty else {
            return nil
        }

        self.vocabSize = vocabMap.count
        self.bosTokenID = bosID
        self.padTokenID = padID
        self.byteToTokenID = byteIDs
        self.pairMerge = merges
        self.splitStages = parsedStages
    }

    @inline(__always)
    private static func pairKey(_ a: Int32, _ b: Int32) -> UInt64 {
        (UInt64(UInt32(bitPattern: a)) << 32) | UInt64(UInt32(bitPattern: b))
    }

    /// Encode plain UTF-8 text into token IDs (without adding BOS/EOS).
    public func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if let hit = cachedFull(for: text) {
            return hit
        }

        var pieces: [String] = [text]
        for stageRegex in splitStages {
            var nextPieces: [String] = []
            nextPieces.reserveCapacity(pieces.count * 2)
            for piece in pieces {
                let nsPiece = piece as NSString
                let fullLen = nsPiece.length
                guard fullLen > 0 else { continue }
                let matches = stageRegex.matches(in: piece, options: [], range: NSRange(location: 0, length: fullLen))
                if matches.isEmpty {
                    nextPieces.append(piece)
                    continue
                }
                var cursor = 0
                for m in matches {
                    if m.range.location > cursor {
                        nextPieces.append(nsPiece.substring(with: NSRange(location: cursor, length: m.range.location - cursor)))
                    }
                    if m.range.length > 0 {
                        nextPieces.append(nsPiece.substring(with: m.range))
                    }
                    cursor = m.range.location + m.range.length
                }
                if cursor < fullLen {
                    nextPieces.append(nsPiece.substring(with: NSRange(location: cursor, length: fullLen - cursor)))
                }
            }
            pieces = nextPieces
        }
        var result: [Int32] = []
        result.reserveCapacity(pieces.count * 2)
        for chunk in pieces {
            if let cached = cachedIDs(for: chunk) {
                result.append(contentsOf: cached)
                continue
            }
            let ids = encodePreToken(chunk)
            storeCachedIDs(ids, for: chunk)
            result.append(contentsOf: ids)
        }
        storeCachedFull(result, for: text)
        return result
    }

    private func cachedFull(for key: String) -> [Int32]? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return fullStringCache[key]
    }

    private func storeCachedFull(_ ids: [Int32], for key: String) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if fullStringCache.count > 4096 {
            fullStringCache.removeAll(keepingCapacity: true)
        }
        fullStringCache[key] = ids
    }

    private func cachedIDs(for key: String) -> [Int32]? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return pieceCache[key]
    }

    private func storeCachedIDs(_ ids: [Int32], for key: String) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if pieceCache.count > 4096 {
            pieceCache.removeAll(keepingCapacity: true)
        }
        pieceCache[key] = ids
    }

    private func encodePreToken(_ chunk: String) -> [Int32] {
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
            if let hit = pairMerge[Self.pairKey(vals[i], vals[i + 1])] {
                pushHeap((hit.rank, i, hit.mergedID))
            }
        }

        while !heap.isEmpty {
            let top = popHeap()
            let i = top.pos
            if !alive[i] { continue }
            let j = next[i]
            if j < 0 || !alive[j] { continue }
            guard let hit = pairMerge[Self.pairKey(vals[i], vals[j])], hit.rank == top.rank else {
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
                if let hp = pairMerge[Self.pairKey(vals[pi], vals[i])] {
                    pushHeap((hp.rank, pi, hp.mergedID))
                }
            }
            if nj >= 0 {
                if let hn = pairMerge[Self.pairKey(vals[i], vals[nj])] {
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
