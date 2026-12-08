import Foundation

/// Pure-Swift, zero-dependency GPT-2 / MiniMind2 ByteLevel BPE tokenizer loaded directly from
/// a HuggingFace `tokenizer.json` file (~440 KB for 6,400-vocab MiniMind2-Small).
public final class ByteLevelBPETokenizer: @unchecked Sendable {
    public let bosTokenID: Int32
    public let eosTokenID: Int32
    public let vocabSize: Int

    private let vocab: [String: Int32]
    private let mergeRanks: [String: Int]
    private let byteToChar: [Character]
    private let preTokenRegex: NSRegularExpression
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
        let added_tokens: [AddedToken]?
        let model: Model
    }

    public init?(url: URL) {
        guard let data = try? Data(contentsOf: url),
              let parsed = try? JSONDecoder().decode(TokenizerFile.self, from: data) else {
            return nil
        }

        var vocabMap = parsed.model.vocab
        var bos: Int32 = 1
        var eos: Int32 = 2
        if let added = parsed.added_tokens {
            for tok in added {
                vocabMap[tok.content] = tok.id
                if tok.content == "<|im_start|>" || tok.content == "<s>" {
                    bos = tok.id
                } else if tok.content == "<|im_end|>" || tok.content == "</s>" {
                    eos = tok.id
                }
            }
        }

        var ranks: [String: Int] = [:]
        ranks.reserveCapacity(parsed.model.merges.count)
        for (idx, item) in parsed.model.merges.enumerated() {
            switch item {
            case .pair(let a, let b):
                ranks["\(a)\u{0000}\(b)"] = idx
            case .joined(let s):
                let parts = s.split(separator: " ", maxSplits: 1)
                if parts.count == 2 {
                    ranks["\(parts[0])\u{0000}\(parts[1])"] = idx
                }
            }
        }

        // Standard GPT-2 ByteLevel pre-tokenization pattern.
        let pattern = #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return nil
        }

        self.vocab = vocabMap
        self.vocabSize = vocabMap.count
        self.mergeRanks = ranks
        self.bosTokenID = bos
        self.eosTokenID = eos
        self.byteToChar = Self.buildGPT2ByteToUnicodeTable()
        self.preTokenRegex = regex
    }

    /// Encode plain UTF-8 text into token IDs (without adding BOS/EOS).
    public func encode(_ text: String) -> [Int32] {
        guard !text.isEmpty else { return [] }
        if let hit = cachedFull(for: text) {
            return hit
        }
        let nsText = text as NSString
        let matches = preTokenRegex.matches(in: text, options: [], range: NSRange(location: 0, length: nsText.length))
        var result: [Int32] = []
        result.reserveCapacity(matches.count * 2)

        for m in matches {
            let chunk = nsText.substring(with: m.range)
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
        if fullStringCache.count > 2048 {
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
        var word: [String] = []
        word.reserveCapacity(chunk.utf8.count)
        for byte in chunk.utf8 {
            word.append(String(byteToChar[Int(byte)]))
        }
        guard word.count > 1 else {
            if let first = word.first, let id = vocab[first] {
                return [id]
            }
            return []
        }

        while word.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i])\u{0000}\(word[i + 1])"
                if let r = mergeRanks[key], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 {
                break
            }
            let a = word[bestIdx]
            let b = word[bestIdx + 1]
            let merged = a + b
            var next: [String] = []
            next.reserveCapacity(word.count - 1)
            var i = 0
            while i < word.count {
                if i + 1 < word.count && word[i] == a && word[i + 1] == b {
                    next.append(merged)
                    i += 2
                } else {
                    next.append(word[i])
                    i += 1
                }
            }
            word = next
        }

        var ids: [Int32] = []
        ids.reserveCapacity(word.count)
        for sym in word {
            if let id = vocab[sym] {
                ids.append(id)
            }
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
