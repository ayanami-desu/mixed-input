import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

public struct LexiconEntry: Sendable, Equatable {
    public let text: String
    /// Raw frequency weight (comparable across rime-ice single chars, multi-char words, English, and hotwords).
    public let weight: Double
    /// Negative log-probability score: `log(weight + 1) - logNorm`. Always negative so fewer whole words beat fragmented pieces.
    public let score: Double
    public let isEnglish: Bool
    public let isProperNoun: Bool

    public static let logNorm: Double = log(1_000_000_000.0) // ~20.723

    public init(text: String, weight: Double, isEnglish: Bool, isProperNoun: Bool = false, scoreOffset: Double = 0.0) {
        self.text = text
        self.weight = max(weight, 1.0)
        self.score = log(self.weight + 1.0) - Self.logNorm + scoreOffset
        self.isEnglish = isEnglish
        self.isProperNoun = isProperNoun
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

/// Immutable point-in-time snapshot of dynamic English hotwords & Tier-1 workspace tokens
/// grabbed once per decode so the `MmapLexicon` fast path performs ZERO locks, ZERO String
/// allocations on misses, and lock-free trie/fuzzy matching.
public final class EnglishOverlaySnapshot: @unchecked Sendable {
    public static let empty = EnglishOverlaySnapshot(version: 0, hotwords: [:], workspaceTier1: [:], extraEnglish: [:])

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
    public let hotwords: [String: [LexiconEntry]]
    public let workspaceTier1: [String: LexiconEntry]
    public let extraEnglish: [String: [LexiconEntry]]
    public let hasEntries: Bool
    public let lengthMask: UInt32
    public let hasFuzzyEntries: Bool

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
        workspaceTier1: [String: LexiconEntry],
        extraEnglish: [String: [LexiconEntry]]
    ) {
        self.version = version
        self.hotwords = hotwords
        self.workspaceTier1 = workspaceTier1
        self.extraEnglish = extraEnglish
        self.hasEntries = !hotwords.isEmpty || !workspaceTier1.isEmpty || !extraEnglish.isEmpty

        if !self.hasEntries {
            self.lengthMask = 0
            self.trieNodes = []
            self.trieEdges = []
            self.trieBuckets = []
            self.fuzzyLengthMask = 0
            self.fuzzyExactAndDel1 = [:]
            self.hasFuzzyEntries = false
            return
        }

        // Merge & pre-deduplicate all overlay keys once on mutation (cold path)
        var merged: [String: [LexiconEntry]] = [:]
        merged.reserveCapacity(hotwords.count + workspaceTier1.count + extraEnglish.count)
        for (k, list) in extraEnglish { merged[k, default: []].append(contentsOf: list) }
        for (k, list) in hotwords { merged[k, default: []].append(contentsOf: list) }
        for (k, entry) in workspaceTier1 { merged[k, default: []].append(entry) }

        final class BuilderNode {
            var children: [UInt8: Int] = [:]
            var bucketIdx: Int32 = -1
        }
        var bNodes: [BuilderNode] = [BuilderNode()]
        var buckets: [[LexiconEntry]] = []
        buckets.reserveCapacity(merged.count)

        var mask: UInt32 = 0
        var fMask: UInt32 = 0
        var fuzzyCandidatesByLower: [String: LexiconEntry] = [:]

        for (key, rawList) in merged {
            guard !key.isEmpty, key.utf8.allSatisfy({ $0 < 0x80 }) else { continue }
            let deduped = UserMemorySnapshot.deduplicateOverlayEntries(rawList, limit: 8)
            guard !deduped.isEmpty else { continue }
            let keyLen = key.utf8.count
            mask |= (1 &<< UInt32(min(keyLen, 31)))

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

            for entry in deduped where entry.text.utf8.count >= KeyboardGeometry.minEnglishFuzzyLength {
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
            if !bn.children.isEmpty {
                for (b, child) in bn.children.sorted(by: { $0.key < $1.key }) {
                    flatEdges.append(TrieEdge(byte: b, child: Int32(child)))
                }
            }
            flatNodes.append(TrieNode(edgeStart: start, edgeCount: Int16(bn.children.count), bucketIdx: bn.bucketIdx))
        }

        var fuzzyMap: [UInt64: [LexiconEntry]] = [:]
        if !fuzzyCandidatesByLower.isEmpty {
            fuzzyMap.reserveCapacity(fuzzyCandidatesByLower.count * 6)
            for (lc, entry) in fuzzyCandidatesByLower {
                let bytes = Array(lc.utf8)
                let len = bytes.count
                for l in max(4, len - 1)...min(31, len + 1) { fMask |= (1 &<< UInt32(l)) }
                let fullHash = Self.fnvHash(bytes: bytes, skipIdx: -1)
                fuzzyMap[fullHash, default: []].append(entry)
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

        self.lengthMask = mask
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
        for idx in 0..<bytes.count where idx != skipIdx {
            h ^= UInt64(bytes[idx])
            h &*= fnvPrime
        }
        return h
    }

    @inline(__always)
    private static func fnvHash(buf: UnsafeBufferPointer<UInt8>, start: Int, end: Int, skipIdx: Int) -> UInt64 {
        var h = fnvOffset
        for idx in start..<end where idx != skipIdx {
            h ^= UInt64(buf[idx])
            h &*= fnvPrime
        }
        return h
    }

    @inline(__always)
    private func findChild(of nodeIdx: Int, byte: UInt8) -> Int {
        let node = trieNodes[nodeIdx]
        let count = Int(node.edgeCount)
        guard count > 0 else { return -1 }
        let start = Int(node.edgeStart)
        let end = start + count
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
                if bIdx >= 0 {
                    body(idx - start + 1, trieBuckets[Int(bIdx)])
                }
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

    /// Lock-free, zero-allocation-on-miss 1-edit fuzzy lookup over overlay hotwords & workspace tokens.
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
            for e in bucket where !candidates.contains(where: { $0.text == e.text }) {
                candidates.append(e)
            }
        }
        probe(Self.fnvHash(buf: lowerBytes, start: start, end: end, skipIdx: -1))
        for delPos in start..<end {
            probe(Self.fnvHash(buf: lowerBytes, start: start, end: end, skipIdx: delPos))
        }
        guard !candidates.isEmpty else { return [] }

        let typedSlice = UnsafeBufferPointer(rebasing: lowerBytes[start..<end])
        var scored: [(entry: LexiconEntry, penalty: Double, total: Double)] = []
        scored.reserveCapacity(candidates.count)
        for cand in candidates {
            let cLen = cand.text.utf8.count
            guard abs(len - cLen) <= 1 else { continue }
            var cStr = cand.text
            let pen: Double? = cStr.withUTF8 { intendedBuf in
                MmapLexicon.classifySingleEditPenalty(typed: typedSlice, intended: intendedBuf)
            }
            if let pen {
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

    @inline(__always)
    public func mayHaveKey(length: Int) -> Bool {
        hasEntries && (lengthMask & (1 &<< UInt32(min(max(length, 0), 31)))) != 0
    }

    public func lookup(lowerKey: String) -> [LexiconEntry] {
        var out = extraEnglish[lowerKey] ?? []
        if let hw = hotwords[lowerKey] { out.append(contentsOf: hw) }
        if let ws = workspaceTier1[lowerKey] { out.append(ws) }
        return out
    }
}

/// Fast L1 lexicon store backed by SQLite (compiled by `lexicon_compiler.py`) + in-memory hotwords.
/// Uses pre-compiled SQLite statements + mmap for sub-millisecond Viterbi lookups.
public final class LexiconStore: @unchecked Sendable {
    private var db: OpaquePointer?
    private var cnLookupStmt: OpaquePointer?
    private var cnPrefixLookupStmt: OpaquePointer?
    private var enLookupStmt: OpaquePointer?
    private var enPreloadedFromDB: Bool = false
    private var cnChar2PreloadedFromDB: Bool = false
    private let lock = NSLock()
    /// Backing in-memory `UserMemory` consolidating `user_freq`, `userPhraseMemory`, phonetic guard, and ranking.
    private let userMemory = UserMemory(sqliteURL: nil)

    // In-memory fallback / hotword cache
    private var cnMemory: [String: [LexiconEntry]] = [:]
    /// Preloaded 2-char Chinese single-character table (~8.8k rows across ~410 Xiaohe codes) for O(1) lookups.
    private var cnChar2Memory: [String: [LexiconEntry]] = [:]
    /// Bounded read-through cache of raw immutable SQLite `cn_entries` queries (including empty misses).
    private var cnSQLiteCache: [String: (limit: Int, entries: [LexiconEntry])] = [:]
    /// Bounded read-through cache of raw immutable SQLite `lookupChinesePrefix` queries.
    private var cnPrefixSQLiteCache: [String: (limit: Int, entries: [LexiconEntry])] = [:]
    private static let maxCnSQLiteCacheEntries = 16_384
    private static let maxCnPrefixSQLiteCacheEntries = 4_096
    private var cnInitialTopChars: [Character: [LexiconEntry]] = [:]
    /// Preloaded mixed CN-EN entries from `cn_entries` (e.g. `upj` -> `U盘`, `bvj` -> `B站`, `txu` -> `T恤`).
    private var mixedCnEnMemory: [String: [LexiconEntry]] = [:]
    private var enMemory: [String: [LexiconEntry]] = [:]
    /// User hotwords loaded from `hotwords.yaml` (stored separately so reloads atomically replace old entries).
    private var hotwordMemory: [String: [LexiconEntry]] = [:]
    /// Transient Tier-1 workspace tokens refreshed from `WorkspaceHotwordService` (separate from persistent lexicon).
    private var workspaceTier1Overlay: [String: LexiconEntry] = [:]
    private var hanziToCodes: [Character: Set<String>] = [:]
    private var cnCode2Set: Set<String> = []
    private var cnCode4Bitset: [UInt64] = []
    private var hotwordCanonicals: [String] = []
    private var englishFuzzyIndex: EnglishFuzzyIndex?
    private var overlaySnapshot: EnglishOverlaySnapshot = .empty
    private var overlaySnapshotVersion: UInt64 = 0
    private var _mutationVersion: UInt64 = 0

    /// Monotonic version counter bumped on any in-memory lexicon, hotword, or `user_freq` mutation.
    public var mutationVersion: UInt64 {
        lock.lock()
        let v = _mutationVersion
        lock.unlock()
        return v
    }

    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    public init(sqliteURL: URL? = nil) {
        if let url = sqliteURL {
            openDatabase(at: url)
        }
    }

    deinit {
        if let cnLookupStmt { sqlite3_finalize(cnLookupStmt) }
        if let cnPrefixLookupStmt { sqlite3_finalize(cnPrefixLookupStmt) }
        if let enLookupStmt { sqlite3_finalize(enLookupStmt) }
        if let db { sqlite3_close(db) }
    }

    private func openDatabase(at url: URL) {
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(url.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return
        }
        self.db = handle
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000; PRAGMA mmap_size = 268435456; PRAGMA cache_size = -16000;", nil, nil, nil)

        sqlite3_prepare_v2(
            handle,
            "SELECT text, weight FROM cn_entries WHERE sp_code = ? ORDER BY weight DESC LIMIT ?",
            -1,
            &cnLookupStmt,
            nil
        )
        sqlite3_prepare_v2(
            handle,
            "SELECT text, weight FROM cn_entries WHERE sp_code >= ? AND sp_code < ? AND length(sp_code) = ? ORDER BY weight DESC LIMIT ?",
            -1,
            &cnPrefixLookupStmt,
            nil
        )
        sqlite3_prepare_v2(
            handle,
            "SELECT canonical, weight, is_proper_noun FROM en_entries WHERE lower_key = ? ORDER BY weight DESC LIMIT ?",
            -1,
            &enLookupStmt,
            nil
        )

        // Preload single-character Hanzi -> Shuangpin code map (~8.8k rows across ~410 Xiaohe codes)
        // for O(1) phonetic verification, O(1) 2-char lookups, and O(1) trailing initial completion.
        var charStmt: OpaquePointer?
        var initialBestByChar: [Character: [String: Double]] = [:]
        if sqlite3_prepare_v2(handle, "SELECT text, sp_code, weight FROM cn_entries WHERE length(sp_code) = 2", -1, &charStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(charStmt) }
            cnChar2Memory.reserveCapacity(450)
            while sqlite3_step(charStmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(charStmt, 0),
                   let cCode = sqlite3_column_text(charStmt, 1) {
                    let s = String(cString: cText)
                    let code = String(cString: cCode).lowercased()
                    let w = Double(sqlite3_column_int64(charStmt, 2))
                    cnCode2Set.insert(code)
                    cnChar2Memory[code, default: []].append(LexiconEntry(text: s, weight: w, isEnglish: false))
                    if s.count == 1, let ch = s.first, let initCh = code.first {
                        hanziToCodes[ch, default: []].insert(code)
                        if let existing = initialBestByChar[initCh]?[s], existing >= w {
                            continue
                        }
                        initialBestByChar[initCh, default: [:]][s] = w
                    }
                }
            }
            for (code, entries) in cnChar2Memory {
                cnChar2Memory[code] = entries.sorted {
                    if $0.score != $1.score { return $0.score > $1.score }
                    return $0.text < $1.text
                }
            }
            cnChar2PreloadedFromDB = true
        }
        for (initCh, charWeights) in initialBestByChar {
            cnInitialTopChars[initCh] = charWeights
                .map {
                    LexiconEntry(
                        text: $0.key,
                        weight: Self.calibratedInitialWeight(initial: initCh, text: $0.key, weight: $0.value),
                        isEnglish: false
                    )
                }
                .sorted {
                    if $0.score != $1.score { return $0.score > $1.score }
                    return $0.text < $1.text
                }
                .prefix(20)
                .map { $0 }
        }

        // Preload 4-char Shuangpin code bitset (57 KB L1-cache-resident) so O(1) misses skip SQLite completely.
        var bitset = [UInt64](repeating: 0, count: (456_976 + 63) / 64)
        var code4Stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT DISTINCT sp_code FROM cn_entries WHERE length(sp_code) = 4", -1, &code4Stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(code4Stmt) }
            while sqlite3_step(code4Stmt) == SQLITE_ROW {
                if let cCode = sqlite3_column_text(code4Stmt, 0),
                   let idx = Self.fourCharCodeIndex(String(cString: cCode).lowercased()) {
                    bitset[idx >> 6] |= (UInt64(1) << (idx & 63))
                }
            }
            self.cnCode4Bitset = bitset
        }

        // Preload English/tech lexicon (~23.8k rows, ~3 MB RAM) into in-memory hash table so
        // MixedLatticeDecoder's O(n * maxEnLen) edge lookups hit O(1) memory instead of SQLite.
        var allEnStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT lower_key, canonical, weight, is_proper_noun FROM en_entries", -1, &allEnStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(allEnStmt) }
            enMemory.reserveCapacity(26_000)
            while sqlite3_step(allEnStmt) == SQLITE_ROW {
                if let cKey = sqlite3_column_text(allEnStmt, 0),
                   let cCan = sqlite3_column_text(allEnStmt, 1) {
                    let lowerKey = String(cString: cKey)
                    let canonical = String(cString: cCan)
                    let weight = Double(sqlite3_column_int64(allEnStmt, 2))
                    let proper = sqlite3_column_int(allEnStmt, 3) != 0
                    enMemory[lowerKey, default: []].append(
                        LexiconEntry(
                            text: canonical,
                            weight: weight,
                            isEnglish: true,
                            isProperNoun: proper
                        )
                    )
                }
            }
            enPreloadedFromDB = true
            englishFuzzyIndex = nil
        }

        // Preload mixed CN-EN entries (e.g. rime-ice `cn_en_flypy.txt`: `upj` -> `U盘`, `bvj` -> `B站`, `txu` -> `T恤`)
        // whose codes are odd-length or contain non-Shuangpin ASCII prefixes unreachable by standard even-pair lookup.
        var mixedStmt: OpaquePointer?
        if sqlite3_prepare_v2(
            handle,
            "SELECT sp_code, text, weight FROM cn_entries WHERE pinyin = sp_code AND (length(sp_code) % 2 = 1 OR text GLOB '*[A-Za-z0-9]*')",
            -1,
            &mixedStmt,
            nil
        ) == SQLITE_OK {
            defer { sqlite3_finalize(mixedStmt) }
            while sqlite3_step(mixedStmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(mixedStmt, 0),
                      let cText = sqlite3_column_text(mixedStmt, 1) else { continue }
                let code = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let hasASCII = text.contains(where: { $0.isASCII && ($0.isLetter || $0.isNumber) })
                guard hasASCII || code.count % 2 == 1 else { continue }
                let weight = Double(sqlite3_column_int64(mixedStmt, 2))
                mixedCnEnMemory[code, default: []].append(
                    LexiconEntry(text: text, weight: weight, isEnglish: false, isProperNoun: hasASCII)
                )
            }
        }

        // Sync phonetic map & persisted `user_freq` into backing `UserMemory` without altering `lexicon.sqlite`.
        userMemory.setPhoneticMap(hanziToCodes)
        userMemory.replaceUserFreqRows(readUserFreqRows(handle: handle))
    }

    private func readUserFreqRows(handle: OpaquePointer) -> [(rawCode: String, text: String, count: Int, lastUsedTs: Int64)] {
        var rows: [(rawCode: String, text: String, count: Int, lastUsedTs: Int64)] = []
        var userStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq", -1, &userStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(userStmt) }
            while sqlite3_step(userStmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(userStmt, 0),
                      let cText = sqlite3_column_text(userStmt, 1) else { continue }
                rows.append((String(cString: cCode).lowercased(), String(cString: cText), Int(sqlite3_column_int64(userStmt, 2)), sqlite3_column_int64(userStmt, 3)))
            }
        }
        return rows
    }

    /// Seed in-memory Chinese entries (useful for tests or lightweight bootstrap).
    public func addChineseEntry(spCode: String, text: String, weight: Int = 100) {
        lock.lock()
        defer { lock.unlock() }
        let code = spCode.lowercased()
        let hasASCII = text.contains(where: { $0.isASCII && ($0.isLetter || $0.isNumber) })
        let entry = LexiconEntry(text: text, weight: Double(max(weight, 1)), isEnglish: false, isProperNoun: hasASCII)
        cnMemory[code, default: []].append(entry)
        if hasASCII || code.count % 2 == 1 {
            mixedCnEnMemory[code, default: []].append(entry)
        }
        if text.count == 1 && code.count == 2, let ch = text.first, let initCh = code.first {
            hanziToCodes[ch, default: []].insert(code)
            userMemory.setPhoneticMap(hanziToCodes)
            var list = cnInitialTopChars[initCh] ?? []
            list.append(LexiconEntry(
                text: text,
                weight: Self.calibratedInitialWeight(initial: initCh, text: text, weight: entry.weight),
                isEnglish: false
            ))
            cnInitialTopChars[initCh] = UserMemorySnapshot.deduplicateOverlayEntries(list, limit: 20)
        }
        _mutationVersion &+= 1
    }

    /// Seed in-memory English / proper noun entries.
    public func addEnglishEntry(key: String, canonical: String, weight: Int = 5000, isProperNoun: Bool = false) {
        lock.lock()
        defer { lock.unlock() }
        let entry = LexiconEntry(
            text: canonical,
            weight: Double(max(weight, 1)),
            isEnglish: true,
            isProperNoun: isProperNoun
        )
        enMemory[key.lowercased(), default: []].append(entry)
        englishFuzzyIndex = nil
        rebuildOverlaySnapshotLocked()
    }

    public func englishOverlaySnapshot() -> EnglishOverlaySnapshot {
        lock.lock()
        let snap = overlaySnapshot
        lock.unlock()
        return snap
    }

    private func rebuildOverlaySnapshotLocked() {
        overlaySnapshotVersion &+= 1
        _mutationVersion &+= 1
        let extra = enPreloadedFromDB ? [:] : enMemory
        overlaySnapshot = EnglishOverlaySnapshot(
            version: overlaySnapshotVersion,
            hotwords: hotwordMemory,
            workspaceTier1: workspaceTier1Overlay,
            extraEnglish: extra
        )
    }

    /// Atomically replace user hotwords in memory so removed/edited hotwords take effect immediately on reload.
    public func loadHotwords(_ hotwords: [UserHotword]) {
        var nextHotwordMemory: [String: [LexiconEntry]] = [:]
        nextHotwordMemory.reserveCapacity(hotwords.count * 2)
        for hw in hotwords {
            let keys = Set([hw.canonical.lowercased()] + hw.aliases.map { $0.lowercased() })
            // Calibrate hotword weight above generic en_ext entries (which default to 12,000)
            let calibratedWeight = Double(max(hw.weight * 400, 60_000))
            let entry = LexiconEntry(
                text: hw.canonical,
                weight: calibratedWeight,
                isEnglish: true,
                isProperNoun: true
            )
            for k in keys {
                nextHotwordMemory[k, default: []].append(entry)
            }
        }
        lock.lock()
        hotwordCanonicals = hotwords.map(\.canonical)
        hotwordMemory = nextHotwordMemory
        englishFuzzyIndex = nil
        rebuildOverlaySnapshotLocked()
        lock.unlock()
    }

    /// Result summary when loading dynamic workspace identifiers into the in-memory lexicon.
    public struct WorkspaceLoadStats: Sendable, Equatable {
        public let total: Int
        public let injectedTier1: Int
        public let withheldTier2: Int
        public let ignored: Int
    }

    /// Inject dynamic workspace identifiers into the in-memory English lexicon.
    /// - When `enforceCollisionTiering` is `true` (default), only `.tier1Safe` tokens are promoted into
    ///   the lattice lexicon; `.tier2Colliding` short Xiaohe-colliding tokens are withheld to avoid
    ///   hijacking Chinese typing.
    /// - When `enforceCollisionTiering` is `false` (`naive` benchmark baseline), all non-ignored tokens
    ///   are injected directly so the false-positive regression suite can quantify collision risk.
    @discardableResult
    public func loadWorkspaceIdentifiers(
        _ identifiers: [String],
        scheme: ShuangpinScheme,
        enforceCollisionTiering: Bool = true,
        weight: Int = 60_000
    ) -> WorkspaceLoadStats {
        var injected = 0
        var withheld = 0
        var ignored = 0
        var entriesToInsert: [(String, LexiconEntry)] = []

        for raw in identifiers {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let tier = WorkspaceIdentifierClassifier.classify(trimmed, scheme: scheme)
            switch tier {
            case .ignored:
                ignored += 1
            case .tier2Colliding:
                if enforceCollisionTiering {
                    withheld += 1
                } else {
                    injected += 1
                    let entry = LexiconEntry(
                        text: trimmed,
                        weight: Double(max(weight, 1)),
                        isEnglish: true,
                        isProperNoun: trimmed.contains(where: \.isUppercase)
                    )
                    entriesToInsert.append((trimmed.lowercased(), entry))
                }
            case .tier1Safe:
                injected += 1
                // Preserve existing canonical proper-noun casing when a workspace token is all-lowercase
                // (e.g. lowercase `pytorch` in code must never downgrade `PyTorch` to `pytorch`).
                let hasUpper = trimmed.contains(where: \.isUppercase)
                var canonical = trimmed
                var isProper = hasUpper
                if !hasUpper {
                    let existing = lookupEnglish(key: trimmed, limit: 1)
                    if let first = existing.first, first.text.contains(where: \.isUppercase) {
                        canonical = first.text
                        isProper = true
                    }
                }
                let entry = LexiconEntry(
                    text: canonical,
                    weight: Double(max(weight, 1)),
                    isEnglish: true,
                    isProperNoun: isProper
                )
                entriesToInsert.append((trimmed.lowercased(), entry))
            }
        }

        lock.lock()
        for (key, entry) in entriesToInsert {
            enMemory[key, default: []].append(entry)
        }
        if !entriesToInsert.isEmpty {
            englishFuzzyIndex = nil
            rebuildOverlaySnapshotLocked()
        }
        lock.unlock()

        return WorkspaceLoadStats(
            total: identifiers.count,
            injectedTier1: injected,
            withheldTier2: withheld,
            ignored: ignored
        )
    }

    /// Return hotwords relevant to the current raw input code.
    public func matchingHotwords(for rawCode: String, limit: Int = 8) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let lower = rawCode.lowercased()
        var matched: [String] = []
        for canonical in hotwordCanonicals {
            if lower.contains(canonical.lowercased()) {
                matched.append(canonical)
                if matched.count >= limit { break }
            }
        }
        return matched
    }

    /// Lookup Chinese candidates by exact Shuangpin code.
    public func lookupChinese(spCode: String, limit: Int = 6) -> [LexiconEntry] {
        let key = spCode.lowercased()
        lock.lock()
        var results = cnMemory[key] ?? []
        let fetchLimit = max(limit, 12)
        if key.count == 2 && cnChar2PreloadedFromDB {
            if let preloaded = cnChar2Memory[key] {
                if preloaded.count <= fetchLimit {
                    results.append(contentsOf: preloaded)
                } else {
                    results.append(contentsOf: preloaded.prefix(fetchLimit))
                }
            }
        } else {
            let skipSQLiteLookup: Bool
            if key.count == 2 && !cnCode2Set.isEmpty {
                skipSQLiteLookup = !cnCode2Set.contains(key)
            } else if key.count == 4 && !cnCode4Bitset.isEmpty, let idx = Self.fourCharCodeIndex(key) {
                skipSQLiteLookup = (cnCode4Bitset[idx >> 6] & (UInt64(1) << (idx & 63))) == 0
            } else {
                skipSQLiteLookup = false
            }

            if !skipSQLiteLookup {
                let dbRows = queryChineseSQLiteLocked(key: key, fetchLimit: fetchLimit)
                if !dbRows.isEmpty {
                    results.append(contentsOf: dbRows)
                }
            }
        }
        lock.unlock()

        return userMemory.snapshot().applyUserFreqBoosts(results, rawCode: key, limit: limit, includeUserChinesePhrases: true)
    }

    /// Lookup preloaded mixed CN-EN entries (e.g. `upj` -> `U盘`, `bvj` -> `B站`, `txu` -> `T恤`) in O(1).
    public func lookupMixedCnEn(code: String, limit: Int = 4) -> [LexiconEntry] {
        let key = code.lowercased()
        lock.lock()
        let results = mixedCnEnMemory[key] ?? []
        lock.unlock()
        if results.isEmpty { return [] }
        return userMemory.snapshot().applyUserFreqBoosts(results, rawCode: key, limit: limit, includeUserChinesePhrases: false)
    }

    /// Single-lock lookup of all mixed CN-EN entries starting at `startIndex` in `lowerChars`.
    public func lookupMixedCnEnMatches(
        in lowerChars: [Character],
        startingAt startIndex: Int,
        maxLength: Int = 12,
        limitPerLength: Int = 3
    ) -> [(length: Int, entries: [LexiconEntry])] {
        let maxEnd = min(lowerChars.count, startIndex + maxLength)
        guard startIndex + 2 <= maxEnd else { return [] }
        lock.lock()
        if mixedCnEnMemory.isEmpty {
            lock.unlock()
            return []
        }
        var rawHits: [(key: String, length: Int, entries: [LexiconEntry])] = []
        var key = String(lowerChars[startIndex])
        key.reserveCapacity(maxEnd - startIndex)
        for j in (startIndex + 1)..<maxEnd {
            key.append(lowerChars[j])
            if let found = mixedCnEnMemory[key], !found.isEmpty {
                rawHits.append((key, j - startIndex + 1, found))
            }
        }
        lock.unlock()
        guard !rawHits.isEmpty else { return [] }
        let snap = userMemory.snapshot()
        return rawHits.map { hit in
            (hit.length, snap.applyUserFreqBoosts(hit.entries, rawCode: hit.key, limit: limitPerLength, includeUserChinesePhrases: false))
        }
    }

    /// Return the most recent explicitly selected Chinese candidate for `rawCode` when the user has
    /// actively chosen it over any competing English reading (e.g. `key` -> `可以`).
    public func preferredChineseUserSelection(for rawCode: String) -> (text: String, count: Int, lastUsedTs: Int64)? {
        userMemory.snapshot().preferredChineseUserSelection(for: rawCode)
    }

    /// Lookup top single-character Chinese candidates whose 2-letter Shuangpin code starts with `initial` (`a`..`z`).
    /// Served directly from the preloaded in-memory cache (`cnInitialTopChars`) in O(1).
    public func lookupChineseInitial(initial: Character, limit: Int = 6) -> [LexiconEntry] {
        guard initial.isASCII, let lowerInit = initial.lowercased().first else { return [] }
        lock.lock()
        let results = cnInitialTopChars[lowerInit] ?? []
        lock.unlock()
        return userMemory.snapshot().applyUserFreqBoosts(
            results,
            rawCode: String(lowerInit),
            limit: limit,
            isSingleInitialKey: true,
            includeUserChinesePhrases: false
        )
    }

    /// Lookup multi-character Chinese candidates whose Shuangpin code starts with `spPrefix` and has length `exactCodeLength`
    /// (used for trailing incomplete-syllable prefix completion, e.g. `ufmeyhz` -> `ufmeyhzi` `什么样子`).
    public func lookupChinesePrefix(spPrefix: String, exactCodeLength: Int, limit: Int = 4) -> [LexiconEntry] {
        let lower = spPrefix.lowercased()
        guard lower.count >= 2, exactCodeLength == lower.count + 1,
              let lastScalar = lower.unicodeScalars.last,
              lastScalar.value >= 97 && lastScalar.value <= 122,
              let nextScalar = UnicodeScalar(lastScalar.value + 1) else {
            return []
        }
        let upper = String(lower.dropLast()) + String(nextScalar)
        let snap = userMemory.snapshot()

        lock.lock()
        var results = snap.userPhrases(matchingPrefix: lower, exactCodeLength: exactCodeLength)
        for (code, entries) in cnMemory where code.count == exactCodeLength && code >= lower && code < upper {
            results.append(contentsOf: entries)
        }

        let fetchLimit = max(limit, 6)
        let prefixCacheKey = "\(lower):\(exactCodeLength)"
        if let cached = cnPrefixSQLiteCache[prefixCacheKey], cached.limit >= fetchLimit {
            results.append(contentsOf: cached.entries)
        } else if exactCodeLength == 4 && !cnCode4Bitset.isEmpty && cnLookupStmt != nil {
            // Probe the 57 KB L1-resident 4-char bitset across `a`..`z` instead of running a SQLite
            // range scan + temp B-tree sort over thousands of longer codes starting with `lower`.
            var merged: [LexiconEntry] = []
            let baseBytes = Array(lower.utf8)
            if baseBytes.count == 3 {
                let b0 = Int(baseBytes[0]) - 97
                let b1 = Int(baseBytes[1]) - 97
                let b2 = Int(baseBytes[2]) - 97
                if b0 >= 0 && b0 < 26 && b1 >= 0 && b1 < 26 && b2 >= 0 && b2 < 26 {
                    let prefixIdx = ((b0 * 26 + b1) * 26 + b2) * 26
                    for tail in 0..<26 {
                        let idx = prefixIdx + tail
                        if (cnCode4Bitset[idx >> 6] & (UInt64(1) << (idx & 63))) != 0 {
                            let fullCode = lower + String(UnicodeScalar(97 + tail)!)
                            let subRows = queryChineseSQLiteLocked(key: fullCode, fetchLimit: 4)
                            if !subRows.isEmpty {
                                merged.append(contentsOf: subRows)
                            }
                        }
                    }
                }
            }
            merged.sort {
                if $0.score != $1.score { return $0.score > $1.score }
                return $0.text < $1.text
            }
            let trimmed = merged.count > fetchLimit ? Array(merged.prefix(fetchLimit)) : merged
            if cnPrefixSQLiteCache.count >= Self.maxCnPrefixSQLiteCacheEntries {
                cnPrefixSQLiteCache.removeAll(keepingCapacity: true)
            }
            cnPrefixSQLiteCache[prefixCacheKey] = (limit: fetchLimit, entries: trimmed)
            results.append(contentsOf: trimmed)
        } else if let stmt = cnPrefixLookupStmt {
            var scanned: [LexiconEntry] = []
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = lower.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = upper.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            sqlite3_bind_int(stmt, 3, Int32(exactCodeLength))
            sqlite3_bind_int(stmt, 4, Int32(fetchLimit))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(stmt, 0) {
                    let text = String(cString: cText)
                    let weight = Double(sqlite3_column_int64(stmt, 1))
                    scanned.append(LexiconEntry(text: text, weight: weight, isEnglish: false))
                }
            }
            if cnPrefixSQLiteCache.count >= Self.maxCnPrefixSQLiteCacheEntries {
                cnPrefixSQLiteCache.removeAll(keepingCapacity: true)
            }
            cnPrefixSQLiteCache[prefixCacheKey] = (limit: fetchLimit, entries: scanned)
            results.append(contentsOf: scanned)
        }
        lock.unlock()

        if results.isEmpty { return [] }
        return snap.applyUserFreqBoosts(results, rawCode: lower, limit: limit, includeUserChinesePhrases: false)
    }

    private func queryChineseSQLiteLocked(key: String, fetchLimit: Int) -> [LexiconEntry] {
        if let cached = cnSQLiteCache[key], cached.limit >= fetchLimit {
            return cached.entries
        }
        guard let stmt = cnLookupStmt else { return [] }
        var rows: [LexiconEntry] = []
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = key.withCString { cStr in
            sqlite3_bind_text(stmt, 1, cStr, -1, Self.sqliteTransient)
        }
        sqlite3_bind_int(stmt, 2, Int32(fetchLimit))
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let cText = sqlite3_column_text(stmt, 0) {
                let text = String(cString: cText)
                let weight = Double(sqlite3_column_int64(stmt, 1))
                rows.append(LexiconEntry(text: text, weight: weight, isEnglish: false))
            }
        }
        if cnSQLiteCache.count >= Self.maxCnSQLiteCacheEntries {
            cnSQLiteCache.removeAll(keepingCapacity: true)
        }
        cnSQLiteCache[key] = (limit: fetchLimit, entries: rows)
        return rows
    }

    /// Atomically replace the transient Tier-1 workspace overlay (preserving existing canonical casing).
    public func setWorkspaceTier1Overlay(_ tier1Tokens: [String: String], weight: Int = 60_000) {
        var nextOverlay: [String: LexiconEntry] = [:]
        nextOverlay.reserveCapacity(tier1Tokens.count)

        lock.lock()
        for (lowerKey, rawCanonical) in tier1Tokens {
            let hasUpper = rawCanonical.contains(where: \.isUppercase)
            var canonical = rawCanonical
            var isProper = hasUpper
            if !hasUpper {
                if let existing = hotwordMemory[lowerKey]?.first(where: { $0.text.contains(where: \.isUppercase) })
                    ?? enMemory[lowerKey]?.first(where: { $0.text.contains(where: \.isUppercase) }) {
                    canonical = existing.text
                    isProper = true
                }
            }
            nextOverlay[lowerKey] = LexiconEntry(
                text: canonical,
                weight: Double(max(weight, 1)),
                isEnglish: true,
                isProperNoun: isProper
            )
        }
        workspaceTier1Overlay = nextOverlay
        englishFuzzyIndex = nil
        rebuildOverlaySnapshotLocked()
        lock.unlock()
    }

    /// Lookup English / proper noun candidates by lowercase key.
    public func lookupEnglish(key: String, limit: Int = 4) -> [LexiconEntry] {
        let lower = key.lowercased()
        lock.lock()
        var results = enMemory[lower] ?? []
        if let hotwordEntries = hotwordMemory[lower] {
            results.append(contentsOf: hotwordEntries)
        }
        if let overlayEntry = workspaceTier1Overlay[lower] {
            results.append(overlayEntry)
        }

        if !enPreloadedFromDB, let stmt = enLookupStmt {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = lower.withCString { cStr in
                sqlite3_bind_text(stmt, 1, cStr, -1, Self.sqliteTransient)
            }
            sqlite3_bind_int(stmt, 2, Int32(limit))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(stmt, 0) {
                    let canonical = String(cString: cText)
                    let weight = Double(sqlite3_column_int64(stmt, 1))
                    let proper = sqlite3_column_int(stmt, 2) != 0
                    results.append(
                        LexiconEntry(
                            text: canonical,
                            weight: weight,
                            isEnglish: true,
                            isProperNoun: proper
                        )
                    )
                }
            }
        }
        lock.unlock()

        if results.isEmpty { return [] }
        return userMemory.snapshot().applyUserFreqBoosts(results, rawCode: lower, limit: limit, includeUserChinesePhrases: false)
    }

    /// Sub-millisecond O(1) bucketed 1-edit fuzzy lookup over English lexicon + hotwords + Tier-1 overlay.
    /// Strictly restricted to lowercase/mixed tokens of length >= 4 that do not have an exact `lookupEnglish` match.
    public func lookupEnglishFuzzy(key: String, limit: Int = 3) -> [(entry: LexiconEntry, penalty: Double)] {
        guard limit > 0,
              key.count >= KeyboardGeometry.minEnglishFuzzyLength,
              !key.allSatisfy({ $0.isUppercase }),
              key.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) else {
            return []
        }

        let lower = key.lowercased()
        lock.lock()
        let hasExactInMemory = (enMemory[lower] != nil)
            || (hotwordMemory[lower] != nil)
            || (workspaceTier1Overlay[lower] != nil)
        if hasExactInMemory {
            lock.unlock()
            return []
        }
        let index = ensureEnglishFuzzyIndexLocked()
        lock.unlock()

        if !enPreloadedFromDB && !lookupEnglish(key: lower, limit: 1).isEmpty {
            return []
        }

        let matches = KeyboardGeometry.fuzzyEnglishMatches(
            for: key,
            in: index,
            maxEditDistance: 1,
            includeExact: false,
            limit: limit
        )
        return matches.compactMap { match in
            guard match.canonical.lowercased() != lower else { return nil }
            let entry = LexiconEntry(
                text: match.canonical,
                weight: match.weight,
                isEnglish: true,
                isProperNoun: match.isProperNoun
            )
            return (entry: entry, penalty: match.penalty)
        }
    }

    private func ensureEnglishFuzzyIndexLocked() -> EnglishFuzzyIndex {
        if let cached = englishFuzzyIndex {
            return cached
        }
        var items: [(canonical: String, weight: Double, isProperNoun: Bool)] = []
        items.reserveCapacity(enMemory.count + hotwordMemory.count + workspaceTier1Overlay.count)

        for entries in enMemory.values {
            for entry in entries where entry.text.count >= KeyboardGeometry.minEnglishFuzzyLength {
                items.append((canonical: entry.text, weight: entry.weight, isProperNoun: entry.isProperNoun))
            }
        }
        for entries in hotwordMemory.values {
            for entry in entries where entry.text.count >= KeyboardGeometry.minEnglishFuzzyLength {
                items.append((canonical: entry.text, weight: entry.weight, isProperNoun: entry.isProperNoun))
            }
        }
        for entry in workspaceTier1Overlay.values where entry.text.count >= KeyboardGeometry.minEnglishFuzzyLength {
            items.append((canonical: entry.text, weight: entry.weight, isProperNoun: entry.isProperNoun))
        }

        let built = EnglishFuzzyIndex(items: items)
        englishFuzzyIndex = built
        return built
    }

    /// Verify that a candidate string can round-trip back to the user's exact typed `rawCode`
    /// (allowing polyphones, whitespace, and optional hyphens) in <0.1ms.
    public func verifyPhoneticMatch(candidate: String, rawCode: String) -> Bool {
        userMemory.verifyPhoneticMatch(candidate: candidate, rawCode: rawCode)
    }

    /// Record a committed user selection to boost personalized frequency and learn custom phrases in future decodes.
    public func recordSelection(rawCode: String, selectedText: String) {
        recordSelection(rawCode: rawCode, selectedText: selectedText, timestamp: nil)
    }

    /// Record a committed user selection with an optional explicit unix timestamp (for deterministic recency tests).
    public func recordSelection(rawCode: String, selectedText: String, timestamp: Int64?) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        let nowTs = timestamp ?? Int64(Date().timeIntervalSince1970)
        userMemory.recordSelection(rawCode: key, selectedText: text, timestamp: nowTs)
        let persistedTs = userMemory.snapshot().userFreqBoost(rawCode: key, text: text)?.lastUsedTs ?? nowTs
        lock.lock()
        _mutationVersion &+= 1
        let dbHandle = db
        lock.unlock()

        guard let dbHandle else { return }
        let sql = """
        INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts)
        VALUES (?, ?, 1, ?)
        ON CONFLICT(raw_code, selected_text)
        DO UPDATE SET count = CASE WHEN count < 0 THEN 1 ELSE count + 1 END,
                      last_used_ts = excluded.last_used_ts;
        """
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(dbHandle, sql, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            _ = key.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            sqlite3_bind_int64(stmt, 3, persistedTs)
            sqlite3_step(stmt)
        }
    }

    /// Undo the most recent learning increment (e.g. when the user immediately backspaces away an accidental commit).
    public func revertSelection(rawCode: String, selectedText: String) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        guard (userMemory.snapshot().userFreqBoost(rawCode: key, text: text)?.count ?? 0) > 0 else { return }
        userMemory.revertSelection(rawCode: key, selectedText: text)
        let newCount = userMemory.snapshot().userFreqBoost(rawCode: key, text: text)?.count ?? 0
        lock.lock()
        _mutationVersion &+= 1
        let dbHandle = db
        lock.unlock()

        guard let dbHandle else { return }
        if newCount <= 0 {
            deleteUserFreqRow(dbHandle: dbHandle, rawCode: key, text: text)
        } else {
            let sql = "UPDATE user_freq SET count = ? WHERE raw_code = ? AND selected_text = ?;"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(dbHandle, sql, -1, &stmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(stmt) }
                sqlite3_bind_int64(stmt, 1, Int64(newCount))
                _ = key.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
                _ = text.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
                sqlite3_step(stmt)
            }
        }
    }

    /// Forget a user-learned word or explicitly demote a built-in candidate (`Shift+Delete` / `Control+Delete`).
    public func forgetSelection(rawCode: String, selectedText: String) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        let nowTs = Int64(Date().timeIntervalSince1970)
        let inUserPhrases = userMemory.snapshot().userPhrases(for: key).contains(where: { $0.text == text })
        lock.lock()
        let wasUserPhraseOnly = inUserPhrases
            && !(cnMemory[key]?.contains(where: { $0.text == text }) == true)
            && !(enMemory[key]?.contains(where: { $0.text.caseInsensitiveCompare(text) == .orderedSame }) == true)
            && !(mixedCnEnMemory[key]?.contains(where: { $0.text == text }) == true)
        let dbHandle = db
        var existsInSQLiteCN = !wasUserPhraseOnly
        if wasUserPhraseOnly, let dbHandle {
            var checkStmt: OpaquePointer?
            if sqlite3_prepare_v2(dbHandle, "SELECT 1 FROM cn_entries WHERE sp_code = ? AND text = ? LIMIT 1", -1, &checkStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(checkStmt) }
                _ = key.withCString { sqlite3_bind_text(checkStmt, 1, $0, -1, Self.sqliteTransient) }
                _ = text.withCString { sqlite3_bind_text(checkStmt, 2, $0, -1, Self.sqliteTransient) }
                existsInSQLiteCN = (sqlite3_step(checkStmt) == SQLITE_ROW)
            }
        }
        let shouldDeleteOnly = wasUserPhraseOnly && !existsInSQLiteCN
        _mutationVersion &+= 1
        lock.unlock()

        if shouldDeleteOnly {
            userMemory.deleteEntry(rawCode: key, text: text)
        } else {
            userMemory.forgetSelection(rawCode: key, selectedText: text, isBuiltIn: true, timestamp: nowTs)
        }

        guard let dbHandle else { return }
        if shouldDeleteOnly {
            deleteUserFreqRow(dbHandle: dbHandle, rawCode: key, text: text)
        } else {
            let sql = """
            INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts)
            VALUES (?, ?, -1, ?)
            ON CONFLICT(raw_code, selected_text)
            DO UPDATE SET count = -1, last_used_ts = excluded.last_used_ts;
            """
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(dbHandle, sql, -1, &stmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(stmt) }
                _ = key.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
                _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
                sqlite3_bind_int64(stmt, 3, nowTs)
                sqlite3_step(stmt)
            }
        }
    }

    public struct UserFrequencySnapshotEntry: Sendable, Equatable {
        public let rawCode: String
        public let text: String
        public let count: Int
        public let lastUsedTs: Int64
    }

    /// Return all persisted/in-memory user frequency & demotion entries sorted by most recently used.
    public func allUserFrequencyEntries() -> [UserFrequencySnapshotEntry] {
        userMemory.allUserFrequencyEntries().map {
            UserFrequencySnapshotEntry(rawCode: $0.rawCode, text: $0.text, count: $0.count, lastUsedTs: $0.lastUsedTs)
        }
    }

    /// Reload `user_freq` from SQLite into memory (e.g. after an external manager UI edits or clears records).
    public func reloadUserFrequencyFromDB() {
        lock.lock()
        guard let handle = db else { lock.unlock(); return }
        let rows = readUserFreqRows(handle: handle)
        _mutationVersion &+= 1
        lock.unlock()
        userMemory.replaceUserFreqRows(rows)
    }

    /// Clear all learned user frequencies, self-coined phrases, and demotion markers.
    public func clearAllUserFrequency() {
        userMemory.clearAll()
        lock.lock()
        _mutationVersion &+= 1
        let dbHandle = db
        lock.unlock()

        guard let dbHandle else { return }
        sqlite3_exec(dbHandle, "DELETE FROM user_freq;", nil, nil, nil)
    }

    private func deleteUserFreqRow(dbHandle: OpaquePointer, rawCode: String, text: String) {
        let sql = "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;"
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(dbHandle, sql, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            sqlite3_step(stmt)
        }
    }

    private static func fourCharCodeIndex(_ code: String) -> Int? {
        let utf8 = code.utf8
        guard utf8.count == 4 else { return nil }
        var idx = 0
        for b in utf8 {
            guard b >= 97 && b <= 122 else { return nil }
            idx = idx * 26 + Int(b - 97)
        }
        return idx
    }

    private static func calibratedInitialWeight(initial: Character, text: String, weight: Double) -> Double {
        // Rime-ice `8105` assigns `ld->来` (14.8M) >4x higher weight than high-frequency particle `le->了` (3.48M),
        // causing `l` and trailing-`l` odd-codes (`dvl->对来`) to misfire. Prioritize `了` for initial `l`.
        if initial == "l" && text == "了" {
            return max(weight, 16_000_000.0)
        }
        return weight
    }
}

/// Lightweight parser for `config/user_hotwords.example.yaml` (no external YAML dependency).
public enum UserHotwordsLoader {
    public static func load(from url: URL) throws -> [UserHotword] {
        let content = try String(contentsOf: url, encoding: .utf8)
        return parse(yaml: content)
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
                let rawWeight = line.dropFirst("weight:".count).trimmingCharacters(in: .whitespaces)
                currentWeight = Int(rawWeight) ?? 160
            }
        }
        flush()
        return result
    }

    /// Serialize user hotwords back to clean YAML for `~/.config/mixed-input/hotwords.yaml`.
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
                let aliasList = normalizedAliases.map(yamlQuoted).joined(separator: ", ")
                lines.append("    aliases: [\(aliasList)]")
            }
            lines.append("    weight: \(hw.weight)")
        }
        lines.append("")
        return lines.joined(separator: "\n")
    }

    private static func yamlQuoted(_ value: String) -> String {
        let escaped = value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }
}
