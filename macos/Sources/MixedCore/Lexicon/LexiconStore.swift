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

    private struct UserFreqRecord {
        var count: Int
        var lastUsedTs: Int64
    }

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
    /// User-coined multi-character Chinese phrases learned from `user_freq` (persisted across restarts).
    private var userPhraseMemory: [String: [LexiconEntry]] = [:]
    /// Transient Tier-1 workspace tokens refreshed from `WorkspaceHotwordService` (separate from persistent lexicon).
    private var workspaceTier1Overlay: [String: LexiconEntry] = [:]
    private var hanziToCodes: [Character: Set<String>] = [:]
    private var cnCode2Set: Set<String> = []
    private var cnCode4Bitset: [UInt64] = []
    private var userFreqBoost: [String: [String: UserFreqRecord]] = [:]
    private var hotwordCanonicals: [String] = []
    private var englishFuzzyIndex: EnglishFuzzyIndex?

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

        // Preload persisted user frequency & self-coined phrases from `user_freq` so corrections
        // (e.g. `l` -> `了`), user-demoted entries (`count < 0`), and custom phrases survive restarts immediately.
        var userStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq", -1, &userStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(userStmt) }
            while sqlite3_step(userStmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(userStmt, 0),
                      let cText = sqlite3_column_text(userStmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = Int(sqlite3_column_int64(userStmt, 2))
                let ts = sqlite3_column_int64(userStmt, 3)
                userFreqBoost[rawCode, default: [:]][text] = UserFreqRecord(count: count, lastUsedTs: ts)
                if count > 0 {
                    upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: count)
                }
            }
        }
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
            var list = cnInitialTopChars[initCh] ?? []
            let initialEntry = LexiconEntry(
                text: text,
                weight: Self.calibratedInitialWeight(initial: initCh, text: text, weight: entry.weight),
                isEnglish: false
            )
            list.append(initialEntry)
            cnInitialTopChars[initCh] = rankAndDeduplicate(list, userBoosts: [:], limit: 20)
        }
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
        if let userPhrases = userPhraseMemory[key] {
            results.append(contentsOf: userPhrases)
        }
        let boosts = userFreqBoost[key] ?? [:]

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
        // Ensure any user-boosted single/multi-char entry for this exact code is present even if ranked below SQLite LIMIT.
        if !boosts.isEmpty {
            let existingTexts = Set(results.map(\.text))
            for (text, rec) in boosts where rec.count > 0 && !existingTexts.contains(text) {
                if Self.isLearnableChineseEntry(rawCode: key, text: text),
                   passesPhoneticGuardLocked(rawCode: key, text: text) {
                    results.append(
                        LexiconEntry(
                            text: text,
                            weight: Self.calibratedUserPhraseWeight(count: rec.count, charCount: text.count),
                            isEnglish: false
                        )
                    )
                }
            }
        }
        lock.unlock()

        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
    }

    /// Lookup preloaded mixed CN-EN entries (e.g. `upj` -> `U盘`, `bvj` -> `B站`, `txu` -> `T恤`) in O(1).
    public func lookupMixedCnEn(code: String, limit: Int = 4) -> [LexiconEntry] {
        let key = code.lowercased()
        lock.lock()
        let results = mixedCnEnMemory[key] ?? []
        let boosts = results.isEmpty ? [:] : (userFreqBoost[key] ?? [:])
        lock.unlock()
        if results.isEmpty { return [] }
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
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
        var rawHits: [(length: Int, entries: [LexiconEntry], boosts: [String: UserFreqRecord])] = []
        var key = String(lowerChars[startIndex])
        key.reserveCapacity(maxEnd - startIndex)
        for j in (startIndex + 1)..<maxEnd {
            key.append(lowerChars[j])
            if let found = mixedCnEnMemory[key], !found.isEmpty {
                rawHits.append((j - startIndex + 1, found, userFreqBoost[key] ?? [:]))
            }
        }
        lock.unlock()
        return rawHits.map { hit in
            (hit.length, rankAndDeduplicate(hit.entries, userBoosts: hit.boosts, limit: limitPerLength))
        }
    }

    /// Return the most recent explicitly selected Chinese candidate for `rawCode` when the user has
    /// actively chosen it over any competing English reading (e.g. `key` -> `可以`).
    public func preferredChineseUserSelection(for rawCode: String) -> (text: String, count: Int, lastUsedTs: Int64)? {
        let key = rawCode.lowercased()
        lock.lock()
        let boosts = userFreqBoost[key] ?? [:]
        lock.unlock()
        guard !boosts.isEmpty else { return nil }

        var bestCN: (text: String, count: Int, lastUsedTs: Int64)?
        var bestNonCNTs: Int64 = -1
        for (text, rec) in boosts where rec.count > 0 {
            let isCN = text.contains(where: MixedTextFormatter.isCJK)
            if isCN {
                if let cur = bestCN {
                    if rec.lastUsedTs > cur.lastUsedTs || (rec.lastUsedTs == cur.lastUsedTs && rec.count > cur.count) {
                        bestCN = (text, rec.count, rec.lastUsedTs)
                    }
                } else {
                    bestCN = (text, rec.count, rec.lastUsedTs)
                }
            } else {
                bestNonCNTs = max(bestNonCNTs, rec.lastUsedTs)
            }
        }
        guard let cn = bestCN else { return nil }
        // Honor the Chinese selection whenever it is at least as recent as any non-Chinese selection for this code.
        if bestNonCNTs > cn.lastUsedTs { return nil }
        return cn
    }

    /// Lookup top single-character Chinese candidates whose 2-letter Shuangpin code starts with `initial` (`a`..`z`).
    /// Served directly from the preloaded in-memory cache (`cnInitialTopChars`) in O(1).
    public func lookupChineseInitial(initial: Character, limit: Int = 6) -> [LexiconEntry] {
        guard initial.isASCII, let lowerInit = initial.lowercased().first else { return [] }
        let key = String(lowerInit)
        lock.lock()
        var results = cnInitialTopChars[lowerInit] ?? []
        let boosts = userFreqBoost[key] ?? [:]
        if !boosts.isEmpty {
            let existingTexts = Set(results.map(\.text))
            for (text, rec) in boosts where rec.count > 0 && !existingTexts.contains(text) && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK) {
                results.append(
                    LexiconEntry(
                        text: text,
                        weight: Self.calibratedUserPhraseWeight(count: rec.count, charCount: 1),
                        isEnglish: false
                    )
                )
            }
        }
        lock.unlock()
        if results.isEmpty { return [] }
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit, isSingleInitialKey: true)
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

        lock.lock()
        var results: [LexiconEntry] = []
        for (code, entries) in cnMemory where code.count == exactCodeLength && code >= lower && code < upper {
            results.append(contentsOf: entries)
        }
        for (code, entries) in userPhraseMemory where code.count == exactCodeLength && code >= lower && code < upper {
            results.append(contentsOf: entries)
        }
        let boosts = userFreqBoost[lower] ?? [:]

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
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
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
        let boosts = userFreqBoost[lower] ?? [:]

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
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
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
        lock.lock()
        let codeMap = hanziToCodes
        lock.unlock()
        return Self.matchesPhoneticMap(candidate: candidate, rawCode: rawCode, codeMap: codeMap)
    }

    private static func matchesPhoneticMap(
        candidate: String,
        rawCode: String,
        codeMap: [Character: Set<String>]
    ) -> Bool {
        guard !candidate.isEmpty else { return false }
        let forbiddenPunct: Set<Character> = ["，", "。", "！", "？", "；", "：", "、", "“", "”", "‘", "’", "（", "）"]
        if candidate.contains(where: { forbiddenPunct.contains($0) }) {
            return false
        }

        let target = Array(rawCode.lowercased().filter { $0 != "-" })
        let targetLen = target.count

        var positions: Set<Int> = [0]
        for ch in candidate {
            if ch.isWhitespace || ch == "-" {
                continue
            }
            if MixedTextFormatter.isCJK(ch) {
                guard let validCodes = codeMap[ch], !validCodes.isEmpty else {
                    return false
                }
                var nextPositions: Set<Int> = []
                for pos in positions where pos + 2 <= targetLen {
                    let pair = String(target[pos..<(pos + 2)])
                    if validCodes.contains(pair) {
                        nextPositions.insert(pos + 2)
                    }
                }
                positions = nextPositions
            } else if ch.isASCII {
                let lowerCh = Character(ch.lowercased())
                var nextPositions: Set<Int> = []
                for pos in positions where pos < targetLen && target[pos] == lowerCh {
                    nextPositions.insert(pos + 1)
                }
                positions = nextPositions
            } else {
                return false
            }
            if positions.isEmpty {
                return false
            }
        }
        return positions.contains(targetLen)
    }

    /// Guard user-phrase learning against typo/fuzzy contamination (e.g. `keiy` -> `可以`):
    /// when every CJK character in `text` exists in `hanziToCodes`, require exact phonetic alignment
    /// before promoting `(rawCode, text)` into `userPhraseMemory`. If a rare/unseeded character is
    /// absent from `hanziToCodes`, allow learning gracefully.
    private func passesPhoneticGuardLocked(rawCode: String, text: String) -> Bool {
        guard !hanziToCodes.isEmpty else { return true }
        for ch in text where MixedTextFormatter.isCJK(ch) {
            if hanziToCodes[ch]?.isEmpty ?? true {
                return true
            }
        }
        return Self.matchesPhoneticMap(candidate: text, rawCode: rawCode, codeMap: hanziToCodes)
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
        lock.lock()
        var rec = userFreqBoost[key]?[text] ?? UserFreqRecord(count: 0, lastUsedTs: 0)
        rec.count = (rec.count < 0) ? 1 : (rec.count + 1)
        rec.lastUsedTs = max(rec.lastUsedTs + 1, nowTs)
        userFreqBoost[key, default: [:]][text] = rec
        upsertUserPhraseInMemoryLocked(rawCode: key, text: text, count: rec.count)
        let dbHandle = db
        let persistedTs = rec.lastUsedTs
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

        lock.lock()
        var remainingCount: Int?
        if var rec = userFreqBoost[key]?[text], rec.count > 0 {
            rec.count -= 1
            if rec.count <= 0 {
                userFreqBoost[key]?.removeValue(forKey: text)
                if userFreqBoost[key]?.isEmpty == true { userFreqBoost.removeValue(forKey: key) }
                removeUserPhraseInMemoryLocked(rawCode: key, text: text)
                remainingCount = 0
            } else {
                userFreqBoost[key]?[text] = rec
                upsertUserPhraseInMemoryLocked(rawCode: key, text: text, count: rec.count)
                remainingCount = rec.count
            }
        }
        let dbHandle = db
        lock.unlock()

        guard let dbHandle, let newCount = remainingCount else { return }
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
    /// - Pure user-coined phrases are removed cleanly.
    /// - Built-in lexicon candidates are marked suppressed (`count = -1`) so they immediately drop to the bottom
    ///   for `rawCode` until explicitly selected again.
    public func forgetSelection(rawCode: String, selectedText: String) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        let nowTs = Int64(Date().timeIntervalSince1970)
        lock.lock()
        let wasUserPhraseOnly = (userPhraseMemory[key]?.contains(where: { $0.text == text }) == true)
            && !(cnMemory[key]?.contains(where: { $0.text == text }) == true)
            && !(enMemory[key]?.contains(where: { $0.text.caseInsensitiveCompare(text) == .orderedSame }) == true)
            && !(mixedCnEnMemory[key]?.contains(where: { $0.text == text }) == true)
        removeUserPhraseInMemoryLocked(rawCode: key, text: text)

        let dbHandle = db
        let existsInSQLiteCN: Bool
        if wasUserPhraseOnly, let dbHandle {
            var checkStmt: OpaquePointer?
            var found = false
            if sqlite3_prepare_v2(dbHandle, "SELECT 1 FROM cn_entries WHERE sp_code = ? AND text = ? LIMIT 1", -1, &checkStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(checkStmt) }
                _ = key.withCString { sqlite3_bind_text(checkStmt, 1, $0, -1, Self.sqliteTransient) }
                _ = text.withCString { sqlite3_bind_text(checkStmt, 2, $0, -1, Self.sqliteTransient) }
                found = (sqlite3_step(checkStmt) == SQLITE_ROW)
            }
            existsInSQLiteCN = found
        } else {
            existsInSQLiteCN = !wasUserPhraseOnly
        }

        let shouldDeleteOnly = wasUserPhraseOnly && !existsInSQLiteCN
        if shouldDeleteOnly {
            userFreqBoost[key]?.removeValue(forKey: text)
            if userFreqBoost[key]?.isEmpty == true { userFreqBoost.removeValue(forKey: key) }
        } else {
            userFreqBoost[key, default: [:]][text] = UserFreqRecord(count: -1, lastUsedTs: nowTs)
        }
        lock.unlock()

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
        lock.lock()
        var out: [UserFrequencySnapshotEntry] = []
        for (code, map) in userFreqBoost {
            for (text, rec) in map {
                out.append(UserFrequencySnapshotEntry(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs))
            }
        }
        lock.unlock()
        out.sort {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if $0.count != $1.count { return $0.count > $1.count }
            return $0.rawCode < $1.rawCode
        }
        return out
    }

    /// Reload `user_freq` from SQLite into memory (e.g. after an external manager UI edits or clears records).
    public func reloadUserFrequencyFromDB() {
        lock.lock()
        defer { lock.unlock() }
        guard let handle = db else { return }

        var freshBoost: [String: [String: UserFreqRecord]] = [:]
        var userStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq", -1, &userStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(userStmt) }
            while sqlite3_step(userStmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(userStmt, 0),
                      let cText = sqlite3_column_text(userStmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = Int(sqlite3_column_int64(userStmt, 2))
                let ts = sqlite3_column_int64(userStmt, 3)
                freshBoost[rawCode, default: [:]][text] = UserFreqRecord(count: count, lastUsedTs: ts)
            }
        }

        userFreqBoost = freshBoost
        userPhraseMemory.removeAll()
        for (rawCode, map) in freshBoost {
            for (text, rec) in map where rec.count > 0 {
                upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
            }
        }
    }

    /// Clear all learned user frequencies, self-coined phrases, and demotion markers.
    public func clearAllUserFrequency() {
        lock.lock()
        userFreqBoost.removeAll()
        userPhraseMemory.removeAll()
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

    private func removeUserPhraseInMemoryLocked(rawCode: String, text: String) {
        guard var list = userPhraseMemory[rawCode] else { return }
        list.removeAll { $0.text == text }
        if list.isEmpty {
            userPhraseMemory.removeValue(forKey: rawCode)
        } else {
            userPhraseMemory[rawCode] = list
        }
    }

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
              passesPhoneticGuardLocked(rawCode: rawCode, text: text) else { return }
        let weight = Self.calibratedUserPhraseWeight(count: count, charCount: text.count)
        let entry = LexiconEntry(text: text, weight: weight, isEnglish: false)
        var list = userPhraseMemory[rawCode] ?? []
        if let idx = list.firstIndex(where: { $0.text == text }) {
            list[idx] = entry
        } else {
            list.append(entry)
        }
        userPhraseMemory[rawCode] = list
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

    private static func isLearnableChineseEntry(rawCode: String, text: String) -> Bool {
        guard !rawCode.isEmpty, rawCode.count <= 16, rawCode.count % 2 == 0,
              rawCode.allSatisfy({ $0.isASCII && $0.isLowercase }),
              text.count == rawCode.count / 2,
              text.allSatisfy(MixedTextFormatter.isCJK) else {
            return false
        }
        return true
    }

    private static func isLearnableUserChinesePhrase(rawCode: String, text: String) -> Bool {
        guard rawCode.count >= 4 else { return false }
        return isLearnableChineseEntry(rawCode: rawCode, text: text)
    }

    private static func calibratedInitialWeight(initial: Character, text: String, weight: Double) -> Double {
        // Rime-ice `8105` assigns `ld->来` (14.8M) >4x higher weight than high-frequency particle `le->了` (3.48M),
        // causing `l` and trailing-`l` odd-codes (`dvl->对来`) to misfire. Prioritize `了` for initial `l`.
        if initial == "l" && text == "了" {
            return max(weight, 16_000_000.0)
        }
        return weight
    }

    private static func calibratedUserPhraseWeight(count: Int, charCount: Int) -> Double {
        guard charCount >= 2 else { return 50_000.0 }
        let clampedCount = Double(max(1, min(count, 20)))
        return min(450_000.0 * (1.0 + 0.5 * (clampedCount - 1.0)), 80_000_000.0)
    }

    private func rankAndDeduplicate(
        _ entries: [LexiconEntry],
        userBoosts: [String: UserFreqRecord],
        limit: Int,
        isSingleInitialKey: Bool = false
    ) -> [LexiconEntry] {
        let maxBaseWeight = entries.map(\.weight).max() ?? 1.0
        let boostedTimestamps = entries.compactMap { userBoosts[$0.text]?.lastUsedTs }.filter { $0 > 0 }
        let minTs = boostedTimestamps.min() ?? 0
        let maxTs = boostedTimestamps.max() ?? 0
        let tsSpan = Double(max(maxTs - minTs, 1))

        // Deduplicate case-insensitively for English so canonical hotword casing (e.g. `FastAPI`) wins over `fastAPI`
        var bestByKey: [String: (entry: LexiconEntry, baseWeight: Double, isSingleCharCN: Bool, userCount: Int, lastUsedTs: Int64)] = [:]
        for entry in entries {
            let dedupKey = entry.isEnglish ? entry.text.lowercased() : entry.text
            let rec = userBoosts[entry.text]
            let isSingleCharChinese = !entry.isEnglish
                && entry.text.count == 1
                && entry.text.allSatisfy(MixedTextFormatter.isCJK)
            let boostedWeight: Double
            let scoreOffset: Double
            if let rec, rec.count > 0 {
                let recencyNorm = (maxTs > minTs && rec.lastUsedTs >= minTs)
                    ? Double(rec.lastUsedTs - minTs) / tsSpan
                    : 0.0
                if isSingleCharChinese && isSingleInitialKey {
                    // Single-initial 1-key shortcuts (e.g. `l` -> `了`/`来`): honor user corrections immediately
                    // while staying tightly bounded (<= 1.322x maxBaseWeight).
                    let countBoost = 0.015 * Double(min(rec.count, 8))
                    let recencyFactor = 1.0 + 0.12 * recencyNorm
                    let targetWeight = maxBaseWeight * (1.06 + countBoost) * recencyFactor
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                } else if isSingleCharChinese {
                    // Complete 2-key single-syllable Chinese (`ui`, `de`, `hv`, `ba`, `jq`, `vi`):
                    // boost proportionally to `entry.weight` (never anchoring to `maxBaseWeight`) with a
                    // count-differentiated ceiling <= 1.32x maxBaseWeight so:
                    // - rare homophones (`式`, `灰`, `得`, `旧`) rise toward #2/#3 without hijacking 10x+ defaults,
                    // - two boosted entries with different counts (`把` 23x vs `吧` 9x) never collapse onto the same cap.
                    let logCount = log(1.0 + Double(min(rec.count, 32)))
                    let countScale = 1.0 + 0.28 * logCount
                    let recencyFactor = 1.0 + 0.06 * recencyNorm
                    let targetWeight = entry.weight * countScale * recencyFactor
                    let dynamicCap = maxBaseWeight * (1.04 + 0.012 * Double(min(rec.count, 20))) * (1.0 + 0.03 * recencyNorm)
                    boostedWeight = min(max(entry.weight, targetWeight), min(dynamicCap, 900_000_000.0))
                } else {
                    // Promote multi-character words/phrases and English entries above competing defaults
                    // and fold recency into `entry.score` for deterministic downstream DP tie-breaking.
                    let recencyFactor = 1.0 + 0.08 * recencyNorm
                    let targetWeight = maxBaseWeight * (1.35 + 0.55 * Double(min(rec.count, 15))) * recencyFactor
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                }
                scoreOffset = 0.0
            } else if let rec, rec.count < 0 {
                // Explicitly forgotten/demoted by the user (`Shift+Delete` / `Control+Delete`): sink to bottom.
                boostedWeight = 1.0
                scoreOffset = -18.0
            } else {
                boostedWeight = entry.weight
                scoreOffset = 0.0
            }
            let boosted = LexiconEntry(
                text: entry.text,
                weight: boostedWeight,
                isEnglish: entry.isEnglish,
                isProperNoun: entry.isProperNoun,
                scoreOffset: scoreOffset
            )
            let candidateTuple = (
                entry: boosted,
                baseWeight: entry.weight,
                isSingleCharCN: isSingleCharChinese,
                userCount: rec?.count ?? 0,
                lastUsedTs: rec?.lastUsedTs ?? 0
            )
            if let existing = bestByKey[dedupKey] {
                if existing.entry.score > candidateTuple.entry.score { continue }
                if existing.entry.score == candidateTuple.entry.score && existing.lastUsedTs >= candidateTuple.lastUsedTs { continue }
            }
            bestByKey[dedupKey] = candidateTuple
        }
        return bestByKey.values
            .sorted { lhs, rhs in
                // When both candidates have equal explicit user counts (> 0), prefer the most recent user correction
                // for single-initial keys, multi-char phrases, or comparable-frequency homophones — never letting a
                // 1-time rare 2-char homophone (`灰`) jump ahead of a 10x+ base-weight default (`会`).
                if lhs.userCount > 0 && lhs.userCount == rhs.userCount && lhs.lastUsedTs != rhs.lastUsedTs {
                    let allowEqualCountRecency: Bool
                    if isSingleInitialKey || !(lhs.isSingleCharCN && rhs.isSingleCharCN) {
                        allowEqualCountRecency = true
                    } else {
                        let hi = max(lhs.baseWeight, rhs.baseWeight)
                        let lo = max(min(lhs.baseWeight, rhs.baseWeight), 1.0)
                        allowEqualCountRecency = (hi / lo) <= 2.5
                    }
                    if allowEqualCountRecency {
                        return lhs.lastUsedTs > rhs.lastUsedTs
                    }
                }
                // Ties must not fall back to Dictionary iteration order: Swift seeds its
                // hashing per process, so equal scores would make the top candidate change
                // from run to run (e.g. `HTTP` vs `Hypertext Transfer Protocol`).
                if lhs.entry.score != rhs.entry.score { return lhs.entry.score > rhs.entry.score }
                return lhs.entry.text < rhs.entry.text
            }
            .prefix(limit)
            .map(\.entry)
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
