import Foundation

public enum EntryOrigin: UInt8, Sendable, Equatable {
    case dictionary = 0
    case userHotword = 1
    case workspaceSafe = 2
    case userPhrase = 3
}

public struct LexiconEntry: Sendable, Equatable {
    public let text: String
    /// Raw frequency weight (comparable across rime-ice single chars, multi-char words, English, and hotwords).
    public let weight: Double
    /// Negative log-probability score: `log(weight + 1) - logNorm`. Always negative so fewer whole words beat fragmented pieces.
    public let score: Double
    public let isEnglish: Bool
    public let isProperNoun: Bool
    public let origin: EntryOrigin

    public static let logNorm: Double = log(1_000_000_000.0) // ~20.723

    public init(
        text: String,
        weight: Double,
        isEnglish: Bool,
        isProperNoun: Bool = false,
        scoreOffset: Double = 0.0,
        origin: EntryOrigin = .dictionary
    ) {
        self.text = text
        self.weight = max(weight, 1.0)
        self.score = log(self.weight + 1.0) - Self.logNorm + scoreOffset
        self.isEnglish = isEnglish
        self.isProperNoun = isProperNoun
        self.origin = origin
    }
}

public struct UserHotword: Sendable, Equatable {
    public let canonical: String
    public let aliases: [String]
    public let weight: Int

    public init(canonical: String, aliases: [String] = [], weight: Int = 160) {
        self.canonical = canonical
        self.aliases = aliases
        self.weight = weight
    }
}

/// Immutable point-in-time snapshot of dynamic English hotwords, safe workspace tokens,
/// and optional in-memory English entries. Grabbed once per decode so the decoder performs
/// ZERO locks, ZERO String allocations on misses, and lock-free trie/fuzzy matching.
public final class EnglishOverlaySnapshot: @unchecked Sendable {
    public static let empty = EnglishOverlaySnapshot(version: 0, hotwords: [:], workspaceSafe: [:], extraEnglish: [:])

    private struct TrieNode {
        var edgeStart: Int32 = 0
        var edgeCount: Int16 = 0
        var bucketIdx: Int32 = -1
    }
    private struct TrieEdge {
        let byte: UInt8
        let child: Int32
    }

    public let version: UInt64
    public let hasEntries: Bool
    public let hasFuzzyEntries: Bool
    /// Lowercased ASCII tokens recognized as valid English from user hotwords (including mixed CN-EN hotwords) and workspace safe overlay.
    public let knownEnglishTokens: Set<String>
    /// Exact canonical casing strings from user hotwords (used to exempt custom casings like `KV-Cache`, `GPT-4o`, `vLLM`).
    public let canonicalHotwords: Set<String>

    private let trieNodes: [TrieNode]
    private let trieEdges: [TrieEdge]
    private let trieBuckets: [[LexiconEntry]]
    private let fuzzyLengthMask: UInt32
    private let fuzzyExactAndDel1: [UInt64: [LexiconEntry]]

    private static let fnvOffset: UInt64 = 14_695_981_039_346_656_037
    private static let fnvPrime: UInt64 = 1_099_511_628_211

    public init(
        version: UInt64 = 1,
        hotwords: [String: [LexiconEntry]],
        workspaceSafe: [String: LexiconEntry],
        extraEnglish: [String: [LexiconEntry]],
        knownEnglishTokens: Set<String> = [],
        canonicalHotwords: Set<String> = []
    ) {
        self.version = version
        self.hasEntries = !hotwords.isEmpty || !workspaceSafe.isEmpty || !extraEnglish.isEmpty
        self.knownEnglishTokens = knownEnglishTokens
        self.canonicalHotwords = canonicalHotwords
        guard self.hasEntries else {
            self.trieNodes = []; self.trieEdges = []; self.trieBuckets = []
            self.fuzzyLengthMask = 0; self.fuzzyExactAndDel1 = [:]; self.hasFuzzyEntries = false
            return
        }

        var merged: [String: [LexiconEntry]] = [:]
        merged.reserveCapacity(hotwords.count + workspaceSafe.count + extraEnglish.count)
        for (k, list) in extraEnglish { merged[k, default: []].append(contentsOf: list) }
        for (k, list) in hotwords { merged[k, default: []].append(contentsOf: list) }
        for (k, entry) in workspaceSafe { merged[k, default: []].append(entry) }

        final class BuilderNode {
            var children: [UInt8: Int] = [:]
            var bucketIdx: Int32 = -1
        }
        var bNodes: [BuilderNode] = [BuilderNode()]
        var buckets: [[LexiconEntry]] = []
        buckets.reserveCapacity(merged.count)

        var fMask: UInt32 = 0
        var fuzzyCandidatesByLower: [String: LexiconEntry] = [:]

        for (key, rawList) in merged {
            guard !key.isEmpty, key.utf8.allSatisfy({ $0 < 0x80 }) else { continue }
            let deduped = UserMemorySnapshot.deduplicateOverlayEntries(rawList, limit: 8)
            guard !deduped.isEmpty else { continue }

            let bIdx = Int32(buckets.count)
            buckets.append(deduped)
            var cur = 0
            for rawB in key.utf8 {
                let b = (rawB >= 65 && rawB <= 90) ? (rawB &+ 32) : rawB
                if let next = bNodes[cur].children[b] {
                    cur = next
                } else {
                    let next = bNodes.count
                    bNodes.append(BuilderNode())
                    bNodes[cur].children[b] = next
                    cur = next
                }
            }
            bNodes[cur].bucketIdx = bIdx

            for entry in deduped where entry.isEnglish && entry.text.utf8.count >= KeyboardGeometry.minEnglishFuzzyLength {
                let tUTF8 = entry.text.utf8
                if tUTF8.allSatisfy({ ($0 >= 65 && $0 <= 90) || ($0 >= 97 && $0 <= 122) || ($0 >= 48 && $0 <= 57) || $0 == 45 || $0 == 95 || $0 == 46 }) {
                    let lc = entry.text.lowercased()
                    if let prev = fuzzyCandidatesByLower[lc], prev.score >= entry.score { continue }
                    fuzzyCandidatesByLower[lc] = entry
                }
            }
        }

        var flatNodes: [TrieNode] = []
        flatNodes.reserveCapacity(bNodes.count)
        var flatEdges: [TrieEdge] = []
        for bn in bNodes {
            let start = Int32(flatEdges.count)
            for (b, child) in bn.children.sorted(by: { $0.key < $1.key }) {
                flatEdges.append(TrieEdge(byte: b, child: Int32(child)))
            }
            flatNodes.append(TrieNode(edgeStart: start, edgeCount: Int16(bn.children.count), bucketIdx: bn.bucketIdx))
        }

        var fuzzyMap: [UInt64: [LexiconEntry]] = [:]
        if !fuzzyCandidatesByLower.isEmpty {
            fuzzyMap.reserveCapacity(fuzzyCandidatesByLower.count * 6)
            for (lc, entry) in fuzzyCandidatesByLower {
                let bytes = Array(lc.utf8)
                let len = bytes.count
                let loLen = min(31, max(4, len - 1))
                let hiLen = min(31, len + 1)
                if loLen <= hiLen {
                    for l in loLen...hiLen { fMask |= (1 &<< UInt32(l)) }
                }
                fuzzyMap[Self.fnvHash(bytes: bytes, skipIdx: -1), default: []].append(entry)
                for delPos in 0..<len {
                    let h = Self.fnvHash(bytes: bytes, skipIdx: delPos)
                    var arr = fuzzyMap[h] ?? []
                    if !arr.contains(where: { $0.text == entry.text }) {
                        arr.append(entry)
                        fuzzyMap[h] = arr
                    }
                }
            }
        }

        self.trieNodes = flatNodes
        self.trieEdges = flatEdges
        self.trieBuckets = buckets
        self.fuzzyLengthMask = fMask
        self.fuzzyExactAndDel1 = fuzzyMap
        self.hasFuzzyEntries = !fuzzyMap.isEmpty
    }

    @inline(__always)
    private static func fnvHash(bytes: [UInt8], skipIdx: Int) -> UInt64 {
        var h = fnvOffset
        for idx in 0..<bytes.count where idx != skipIdx { h ^= UInt64(bytes[idx]); h &*= fnvPrime }
        return h
    }

    @inline(__always)
    private static func fnvHash(buf: UnsafeBufferPointer<UInt8>, start: Int, end: Int, skipIdx: Int) -> UInt64 {
        var h = fnvOffset
        for idx in start..<end where idx != skipIdx { h ^= UInt64(buf[idx]); h &*= fnvPrime }
        return h
    }

    @inline(__always)
    private func findChild(of nodeIdx: Int, byte: UInt8) -> Int {
        let node = trieNodes[nodeIdx]
        let count = Int(node.edgeCount)
        guard count > 0 else { return -1 }
        let start = Int(node.edgeStart), end = start + count
        if count <= 8 {
            for i in start..<end {
                let e = trieEdges[i]
                if e.byte == byte { return Int(e.child) }
                if e.byte > byte { return -1 }
            }
            return -1
        }
        var lo = start, hi = end - 1
        while lo <= hi {
            let mid = (lo + hi) >> 1
            let e = trieEdges[mid]
            if e.byte == byte { return Int(e.child) }
            if e.byte < byte { lo = mid + 1 } else { hi = mid - 1 }
        }
        return -1
    }

    /// Zero-allocation trie stepping over `bytes[start ..< min(count, start+maxLength)]`.
    public func stepTrie(
        bytes: UnsafeBufferPointer<UInt8>,
        startingAt start: Int = 0,
        maxLength: Int = 24,
        minLength: Int = 1,
        _ body: (_ length: Int, _ entries: [LexiconEntry]) -> Void
    ) {
        guard hasEntries, !trieNodes.isEmpty else { return }
        let end = min(bytes.count, start + maxLength)
        guard start < end else { return }
        let minIdx = start + max(minLength, 1) - 1
        var cur = 0
        for idx in start..<end {
            let rawB = bytes[idx]
            let b = (rawB >= 65 && rawB <= 90) ? (rawB &+ 32) : rawB
            let next = findChild(of: cur, byte: b)
            if next < 0 { break }
            cur = next
            if idx >= minIdx {
                let bIdx = trieNodes[cur].bucketIdx
                if bIdx >= 0 { body(idx - start + 1, trieBuckets[Int(bIdx)]) }
            }
        }
    }

    @inline(__always)
    public func hasExact(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int) -> Bool {
        guard hasEntries, !trieNodes.isEmpty, start >= 0, end > start, end <= lowerBytes.count else { return false }
        var cur = 0
        for idx in start..<end {
            let next = findChild(of: cur, byte: lowerBytes[idx])
            if next < 0 { return false }
            cur = next
        }
        return trieNodes[cur].bucketIdx >= 0
    }

    public func lookupExact(lowerBytes: UnsafeBufferPointer<UInt8>, start: Int, end: Int) -> [LexiconEntry] {
        guard hasEntries, !trieNodes.isEmpty, start >= 0, end > start, end <= lowerBytes.count else { return [] }
        var cur = 0
        for idx in start..<end {
            let next = findChild(of: cur, byte: lowerBytes[idx])
            if next < 0 { return [] }
            cur = next
        }
        let bIdx = trieNodes[cur].bucketIdx
        return bIdx >= 0 ? trieBuckets[Int(bIdx)] : []
    }

    /// Lock-free, zero-allocation-on-miss 1-edit fuzzy lookup over overlay hotwords, workspace tokens, and in-memory English entries.
    public func lookupFuzzy(
        rawBytes: UnsafeBufferPointer<UInt8>,
        lowerBytes: UnsafeBufferPointer<UInt8>,
        start: Int,
        end: Int,
        limit: Int = 2
    ) -> [(entry: LexiconEntry, penalty: Double)] {
        let len = end - start
        guard hasFuzzyEntries, limit > 0, len >= KeyboardGeometry.minEnglishFuzzyLength,
              (fuzzyLengthMask & (1 &<< UInt32(min(len, 31)))) != 0,
              start >= 0, end <= rawBytes.count, end <= lowerBytes.count else { return [] }
        var allUpper = true
        for k in start..<end {
            let b = rawBytes[k]
            if b < 65 || b > 90 { allUpper = false }
            let ok = (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95 || b == 46
            if !ok { return [] }
        }
        guard !allUpper, !hasExact(lowerBytes: lowerBytes, start: start, end: end) else { return [] }

        var candidates: [LexiconEntry] = []
        @inline(__always) func probe(_ h: UInt64) {
            guard let bucket = fuzzyExactAndDel1[h] else { return }
            for e in bucket where !candidates.contains(where: { $0.text == e.text }) { candidates.append(e) }
        }
        probe(Self.fnvHash(buf: lowerBytes, start: start, end: end, skipIdx: -1))
        for delPos in start..<end { probe(Self.fnvHash(buf: lowerBytes, start: start, end: end, skipIdx: delPos)) }
        guard !candidates.isEmpty else { return [] }

        let typedSlice = UnsafeBufferPointer(rebasing: lowerBytes[start..<end])
        var scored: [(entry: LexiconEntry, penalty: Double, total: Double)] = []
        scored.reserveCapacity(candidates.count)
        for cand in candidates {
            guard abs(len - cand.text.utf8.count) <= 1 else { continue }
            var cStr = cand.text
            if let pen = cStr.withUTF8({ MmapLexicon.classifySingleEditPenalty(typed: typedSlice, intended: $0) }) {
                scored.append((cand, pen, cand.score + pen))
            }
        }
        guard !scored.isEmpty else { return [] }
        scored.sort {
            if abs($0.total - $1.total) > 1e-9 { return $0.total > $1.total }
            return $0.entry.text < $1.entry.text
        }
        return scored.prefix(limit).map { ($0.entry, $0.penalty) }
    }
}

/// Pure in-memory dynamic overlay store for user hotwords, safe workspace identifiers,
/// and lightweight synthetic test lexicons (static production lexicon lives in `MmapLexicon`;
/// dynamic personal memory lives in `UserMemory`).
public final class LexiconStore: @unchecked Sendable {
    public struct WorkspaceLoadStats: Sendable, Equatable {
        public let total: Int
        public let injectedSafe: Int
        public let withheldColliding: Int
        public let ignored: Int
    }

    private let lock = NSLock()
    private var cnMemory: [String: [LexiconEntry]] = [:]
    private var cnInitialTopChars: [Character: [LexiconEntry]] = [:]
    private var mixedCnEnMemory: [String: [LexiconEntry]] = [:]
    private var enMemory: [String: [LexiconEntry]] = [:]
    private var loadedHotwords: [UserHotword] = []
    private var hotwordMemory: [String: [LexiconEntry]] = [:]
    private var cnHotwordMemory: [String: [LexiconEntry]] = [:]
    private var hotwordKnownEnglishTokens: Set<String> = []
    private var hotwordCanonicalStrings: Set<String> = []
    private var workspaceSafeOverlay: [String: LexiconEntry] = [:]
    private var hanziToCodes: [Character: Set<String>] = [:]
    private var overlaySnapshot: EnglishOverlaySnapshot = .empty
    private var overlaySnapshotVersion: UInt64 = 0
    private var _mutationVersion: UInt64 = 0

    public init() {}

    /// Monotonic version counter bumped on any in-memory entry, hotword, or workspace overlay mutation.
    public var mutationVersion: UInt64 {
        lock.withLock { _mutationVersion }
    }

    public func englishOverlaySnapshot() -> EnglishOverlaySnapshot {
        lock.withLock { overlaySnapshot }
    }

    public func phoneticMap() -> [Character: Set<String>] {
        lock.withLock { hanziToCodes }
    }

    /// Seed or merge a single-character Xiaohe phonetic map (e.g. from `MmapLexicon.buildSingleCharPhoneticMap()`)
    /// so Chinese and mixed CN-EN hotwords automatically derive Xiaohe trigger codes.
    public func setPhoneticMap(_ map: [Character: Set<String>]) {
        lock.withLock {
            for (ch, codes) in map {
                hanziToCodes[ch, default: []].formUnion(codes)
            }
            if !loadedHotwords.isEmpty {
                rebuildHotwordMemoryLocked()
            } else {
                _mutationVersion &+= 1
            }
        }
    }

    /// Derive Xiaohe Shuangpin + verbatim ASCII trigger codes for Chinese or mixed CN-EN hotwords
    /// (e.g. `小鹤双拼` -> `xcheulpb`, `Claude模型` -> `claudemoxk`).
    public static func deriveXiaoheTriggerCodes(
        for text: String,
        phoneticMap: [Character: Set<String>],
        maxCodes: Int = 12
    ) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, maxCodes > 0 else { return [] }

        var prefixes: [String] = [""]
        for ch in trimmed {
            if ch.isWhitespace { continue }
            if MixedTextFormatter.isCJK(ch) {
                guard let rawCodes = phoneticMap[ch], !rawCodes.isEmpty else {
                    return []
                }
                let sortedCodes = rawCodes.sorted()
                var next: [String] = []
                next.reserveCapacity(min(prefixes.count * sortedCodes.count, maxCodes))
                outer: for p in prefixes {
                    for code in sortedCodes {
                        next.append(p + code)
                        if next.count >= maxCodes { break outer }
                    }
                }
                prefixes = next
            } else if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".") {
                let lower = ch.lowercased()
                prefixes = prefixes.map { $0 + lower }
            } else {
                return []
            }
        }

        var seen: Set<String> = []
        return prefixes.filter { $0.count >= 2 && seen.insert($0).inserted }
    }

    /// Verify that a candidate string round-trips back to `rawCode` via the seeded single-char phonetic map.
    public func verifyPhoneticMatch(candidate: String, rawCode: String) -> Bool {
        UserMemory.verifyPhoneticMatch(candidate: candidate, rawCode: rawCode, hanziToCodes: phoneticMap())
    }

    /// Seed in-memory Chinese entries (for unit tests or synthetic lexicons).
    public func addChineseEntry(spCode: String, text: String, weight: Int = 100) {
        lock.withLock {
            let code = spCode.lowercased()
            let hasASCII = text.contains(where: { $0.isASCII && ($0.isLetter || $0.isNumber) })
            let entry = LexiconEntry(text: text, weight: Double(max(weight, 1)), isEnglish: false, isProperNoun: hasASCII)
            cnMemory[code, default: []].append(entry)
            if hasASCII || code.count % 2 == 1 {
                mixedCnEnMemory[code, default: []].append(entry)
            }
            if text.count == 1 && code.count == 2, let ch = text.first, let initCh = code.first {
                hanziToCodes[ch, default: []].insert(code)
                var list = cnInitialTopChars[initCh] ?? []
                let calW = (initCh == "l" && text == "了") ? max(entry.weight, 16_000_000.0) : entry.weight
                list.append(LexiconEntry(text: text, weight: calW, isEnglish: false))
                cnInitialTopChars[initCh] = UserMemorySnapshot.deduplicateOverlayEntries(list, limit: 20)
            }
            _mutationVersion &+= 1
        }
    }

    /// Seed in-memory English / proper noun entries.
    public func addEnglishEntry(key: String, canonical: String, weight: Int = 5000, isProperNoun: Bool = false) {
        lock.withLock {
            let entry = LexiconEntry(text: canonical, weight: Double(max(weight, 1)), isEnglish: true, isProperNoun: isProperNoun)
            enMemory[key.lowercased(), default: []].append(entry)
            rebuildOverlaySnapshotLocked()
        }
    }

    /// Atomically replace user hotwords in memory (supporting pure-English, pure-Chinese, and mixed CN-EN hotwords)
    /// so removed/edited hotwords take effect immediately on reload.
    public func loadHotwords(_ hotwords: [UserHotword]) {
        lock.withLock {
            loadedHotwords = hotwords
            rebuildHotwordMemoryLocked()
        }
    }

    private func rebuildHotwordMemoryLocked() {
        var nextHotwordMemory: [String: [LexiconEntry]] = [:]
        var nextCnHotwordMemory: [String: [LexiconEntry]] = [:]
        var nextKnownEn: Set<String> = []
        var nextCanonicals: Set<String> = []
        nextHotwordMemory.reserveCapacity(loadedHotwords.count * 2)

        for hw in loadedHotwords {
            let canonical = hw.canonical.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !canonical.isEmpty else { continue }
            let hasCJK = canonical.contains(where: MixedTextFormatter.isCJK)
            let hasASCIILetter = canonical.contains(where: { $0.isASCII && $0.isLetter })
            let isEnglishOnly = !hasCJK

            nextCanonicals.insert(canonical)
            if hasASCIILetter {
                for tok in Self.extractAsciiAlphaTokens(from: canonical) {
                    nextKnownEn.insert(tok.lowercased())
                    nextCanonicals.insert(tok)
                }
            }

            var triggerKeys = Set<String>()
            for alias in hw.aliases {
                let norm = alias.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if !norm.isEmpty && norm.utf8.allSatisfy({ $0 < 0x80 }) {
                    triggerKeys.insert(norm)
                }
            }
            if isEnglishOnly {
                let lowerCanon = canonical.lowercased()
                if lowerCanon.utf8.allSatisfy({ $0 < 0x80 }) {
                    triggerKeys.insert(lowerCanon)
                }
            } else {
                for derived in Self.deriveXiaoheTriggerCodes(for: canonical, phoneticMap: hanziToCodes) {
                    triggerKeys.insert(derived)
                }
            }

            let isTwoLetterEn = isEnglishOnly && triggerKeys.allSatisfy { $0.count <= 2 }
            let entryWeight = isTwoLetterEn
                ? Double(max(hw.weight * 400, 60_000))
                : Double(max(hw.weight * 800, 200_000))
            let entry = LexiconEntry(
                text: canonical,
                weight: entryWeight,
                isEnglish: isEnglishOnly,
                isProperNoun: true,
                origin: .userHotword
            )
            for k in triggerKeys {
                nextHotwordMemory[k, default: []].append(entry)
                if !isEnglishOnly {
                    nextCnHotwordMemory[k, default: []].append(entry)
                }
            }
        }

        hotwordMemory = nextHotwordMemory
        cnHotwordMemory = nextCnHotwordMemory
        hotwordKnownEnglishTokens = nextKnownEn
        hotwordCanonicalStrings = nextCanonicals
        rebuildOverlaySnapshotLocked()
    }

    private static func extractAsciiAlphaTokens(from text: String) -> [String] {
        var out: [String] = []
        var cur = ""
        for ch in text {
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_") {
                cur.append(ch)
            } else if !cur.isEmpty {
                let trimmed = cur.trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
                if trimmed.count >= 2 && trimmed.contains(where: { $0.isASCII && $0.isLetter }) {
                    out.append(trimmed)
                    for part in trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }) where part.count >= 2 {
                        out.append(String(part))
                    }
                }
                cur.removeAll(keepingCapacity: true)
            }
        }
        if !cur.isEmpty {
            let trimmed = cur.trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
            if trimmed.count >= 2 && trimmed.contains(where: { $0.isASCII && $0.isLetter }) {
                out.append(trimmed)
                for part in trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }) where part.count >= 2 {
                    out.append(String(part))
                }
            }
        }
        return out
    }

    /// Inject dynamic workspace identifiers into the in-memory English overlay with optional Xiaohe collision filtering.
    @discardableResult
    public func loadWorkspaceIdentifiers(
        _ identifiers: [String],
        scheme: ShuangpinScheme,
        enforceCollisionFilter: Bool = true,
        weight: Int = 60_000
    ) -> WorkspaceLoadStats {
        var injected = 0, withheld = 0, ignored = 0
        var entriesToInsert: [(String, LexiconEntry)] = []
        for raw in identifiers {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            switch WorkspaceIdentifierClassifier.classify(trimmed, scheme: scheme) {
            case .ignored:
                ignored += 1
            case .colliding:
                if enforceCollisionFilter {
                    withheld += 1
                } else {
                    injected += 1
                    let entry = LexiconEntry(text: trimmed, weight: Double(max(weight, 1)), isEnglish: true, isProperNoun: trimmed.contains(where: \.isUppercase))
                    entriesToInsert.append((trimmed.lowercased(), entry))
                }
            case .safe:
                injected += 1
                let hasUpper = trimmed.contains(where: \.isUppercase)
                var canonical = trimmed, isProper = hasUpper
                if !hasUpper, let first = lookupEnglish(key: trimmed, limit: 1).first, first.text.contains(where: \.isUppercase) {
                    canonical = first.text; isProper = true
                }
                entriesToInsert.append((trimmed.lowercased(), LexiconEntry(text: canonical, weight: Double(max(weight, 1)), isEnglish: true, isProperNoun: isProper)))
            }
        }
        lock.withLock {
            for (key, entry) in entriesToInsert { enMemory[key, default: []].append(entry) }
            if !entriesToInsert.isEmpty { rebuildOverlaySnapshotLocked() }
        }
        return WorkspaceLoadStats(total: identifiers.count, injectedSafe: injected, withheldColliding: withheld, ignored: ignored)
    }

    /// Atomically replace the transient safe workspace overlay (preserving existing canonical casing).
    /// Returns `true` if the overlay changed and triggered a snapshot rebuild, or `false` if unchanged.
    @discardableResult
    public func setWorkspaceSafeOverlay(_ safeTokens: [String: String], weight: Int = 60_000) -> Bool {
        var nextOverlay: [String: LexiconEntry] = [:]
        nextOverlay.reserveCapacity(safeTokens.count)
        let buildInput: OverlaySnapshotBuildInput? = lock.withLock {
            for (lowerKey, rawCanonical) in safeTokens {
                let hasUpper = rawCanonical.contains(where: \.isUppercase)
                var canonical = rawCanonical, isProper = hasUpper
                if !hasUpper,
                   let existing = hotwordMemory[lowerKey]?.first(where: { $0.text.contains(where: \.isUppercase) })
                    ?? enMemory[lowerKey]?.first(where: { $0.text.contains(where: \.isUppercase) }) {
                    canonical = existing.text; isProper = true
                }
                nextOverlay[lowerKey] = LexiconEntry(text: canonical, weight: Double(max(weight, 1)), isEnglish: true, isProperNoun: isProper, origin: .workspaceSafe)
            }
            guard nextOverlay != workspaceSafeOverlay else {
                return nil
            }
            workspaceSafeOverlay = nextOverlay
            return prepareOverlaySnapshotBuildLocked()
        }
        guard let buildInput else { return false }
        let builtSnapshot = Self.buildOverlaySnapshot(from: buildInput)
        lock.withLock {
            if overlaySnapshotVersion == builtSnapshot.version {
                overlaySnapshot = builtSnapshot
            }
        }
        return true
    }

    public func lookupChinese(spCode: String, limit: Int = 6) -> [LexiconEntry] {
        let key = spCode.lowercased()
        let entries = lock.withLock { (cnMemory[key] ?? []) + (cnHotwordMemory[key] ?? []) }
        return UserMemorySnapshot.deduplicateOverlayEntries(entries, limit: limit)
    }

    public func lookupChineseInitial(initial: Character, limit: Int = 6) -> [LexiconEntry] {
        guard initial.isASCII, let lowerInit = initial.lowercased().first else { return [] }
        let entries = lock.withLock { cnInitialTopChars[lowerInit] ?? [] }
        return Array(entries.prefix(limit))
    }

    public func lookupChinesePrefix(spPrefix: String, exactCodeLength: Int, limit: Int = 4) -> [LexiconEntry] {
        let lower = spPrefix.lowercased()
        guard lower.count >= 2, exactCodeLength == lower.count + 1,
              let lastScalar = lower.unicodeScalars.last,
              lastScalar.value >= 97 && lastScalar.value <= 122,
              let nextScalar = UnicodeScalar(lastScalar.value + 1) else { return [] }
        let upper = String(lower.dropLast()) + String(nextScalar)
        let results: [LexiconEntry] = lock.withLock {
            var out: [LexiconEntry] = []
            for (code, entries) in cnMemory where code.count == exactCodeLength && code >= lower && code < upper {
                out.append(contentsOf: entries)
            }
            for (code, entries) in cnHotwordMemory where code.count == exactCodeLength && code >= lower && code < upper {
                out.append(contentsOf: entries)
            }
            return out
        }
        return UserMemorySnapshot.deduplicateOverlayEntries(results, limit: limit)
    }

    public func lookupMixedCnEn(code: String, limit: Int = 4) -> [LexiconEntry] {
        let lower = code.lowercased()
        let entries = lock.withLock { (mixedCnEnMemory[lower] ?? []) + (cnHotwordMemory[lower] ?? []) }
        return UserMemorySnapshot.deduplicateOverlayEntries(entries, limit: limit)
    }

    public func lookupEnglish(key: String, limit: Int = 4) -> [LexiconEntry] {
        let lower = key.lowercased()
        let results: [LexiconEntry] = lock.withLock {
            var out = enMemory[lower] ?? []
            if let hw = hotwordMemory[lower] { out.append(contentsOf: hw.filter(\.isEnglish)) }
            if let ws = workspaceSafeOverlay[lower] { out.append(ws) }
            return out
        }
        return UserMemorySnapshot.deduplicateOverlayEntries(results, limit: limit)
    }

    private struct OverlaySnapshotBuildInput {
        let version: UInt64
        let hotwords: [String: [LexiconEntry]]
        let workspaceSafe: [String: LexiconEntry]
        let extraEnglish: [String: [LexiconEntry]]
        let hotwordKnownEnglishTokens: Set<String>
        let hotwordCanonicalStrings: Set<String>
    }

    private func prepareOverlaySnapshotBuildLocked() -> OverlaySnapshotBuildInput {
        overlaySnapshotVersion &+= 1
        _mutationVersion &+= 1
        return OverlaySnapshotBuildInput(
            version: overlaySnapshotVersion,
            hotwords: hotwordMemory,
            workspaceSafe: workspaceSafeOverlay,
            extraEnglish: enMemory,
            hotwordKnownEnglishTokens: hotwordKnownEnglishTokens,
            hotwordCanonicalStrings: hotwordCanonicalStrings
        )
    }

    private static func buildOverlaySnapshot(from input: OverlaySnapshotBuildInput) -> EnglishOverlaySnapshot {
        var knownEn = input.hotwordKnownEnglishTokens
        for (lowerKey, entry) in input.workspaceSafe {
            knownEn.insert(lowerKey)
            for tok in extractAsciiAlphaTokens(from: entry.text) {
                knownEn.insert(tok.lowercased())
            }
        }
        return EnglishOverlaySnapshot(
            version: input.version,
            hotwords: input.hotwords,
            workspaceSafe: input.workspaceSafe,
            extraEnglish: input.extraEnglish,
            knownEnglishTokens: knownEn,
            canonicalHotwords: input.hotwordCanonicalStrings
        )
    }

    private func rebuildOverlaySnapshotLocked() {
        let input = prepareOverlaySnapshotBuildLocked()
        overlaySnapshot = Self.buildOverlaySnapshot(from: input)
    }
}

/// Lightweight parser & serializer for `config/user_hotwords.example.yaml` (no external YAML dependency).
public enum UserHotwordsLoader {
    public static func load(from url: URL) throws -> [UserHotword] {
        parse(yaml: try String(contentsOf: url, encoding: .utf8))
    }

    public static func parse(yaml: String) -> [UserHotword] {
        var result: [UserHotword] = []
        var currentText: String?
        var currentAliases: [String] = []
        var currentWeight = 160

        func flush() {
            if let text = currentText, !text.isEmpty {
                result.append(UserHotword(canonical: text, aliases: currentAliases, weight: currentWeight))
            }
        }

        for rawLine in yaml.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if line.isEmpty || line.hasPrefix("#") { continue }
            if line.hasPrefix("- text:") {
                flush()
                currentText = line.dropFirst("- text:".count)
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
                currentAliases = []
                currentWeight = 160
            } else if line.hasPrefix("aliases:") {
                let rawList = line.dropFirst("aliases:".count)
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
                currentAliases = rawList
                    .split(separator: ",")
                    .map { $0.trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "\"'")) }
                    .filter { !$0.isEmpty }
            } else if line.hasPrefix("weight:") {
                currentWeight = Int(line.dropFirst("weight:".count).trimmingCharacters(in: .whitespaces)) ?? 160
            }
        }
        flush()
        return result
    }

    public static func serialize(hotwords: [UserHotword]) -> String {
        var lines: [String] = [
            "# MixedInput 用户自定义常用词（由图形界面自动维护，保存后立即生效）",
            "hotwords:",
        ]
        for hw in hotwords {
            let trimmedText = hw.canonical.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedText.isEmpty else { continue }
            lines.append("  - text: \(yamlQuoted(trimmedText))")
            let normalizedAliases = hw.aliases
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                .filter { !$0.isEmpty }
            if !normalizedAliases.isEmpty {
                lines.append("    aliases: [\(normalizedAliases.map(yamlQuoted).joined(separator: ", "))]")
            }
            lines.append("    weight: \(hw.weight)")
        }
        lines.append("")
        return lines.joined(separator: "\n")
    }

    private static func yamlQuoted(_ value: String) -> String {
        "\"\(value.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\""))\""
    }
}
