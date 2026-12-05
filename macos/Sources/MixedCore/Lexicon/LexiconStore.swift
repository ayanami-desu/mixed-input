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

    public init(text: String, weight: Double, isEnglish: Bool, isProperNoun: Bool = false) {
        self.text = text
        self.weight = max(weight, 1.0)
        self.score = log(self.weight + 1.0) - Self.logNorm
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
    private let lock = NSLock()

    private struct UserFreqRecord {
        var count: Int
        var lastUsedTs: Int64
    }

    // In-memory fallback / hotword cache
    private var cnMemory: [String: [LexiconEntry]] = [:]
    private var cnInitialTopChars: [Character: [LexiconEntry]] = [:]
    private var enMemory: [String: [LexiconEntry]] = [:]
    /// User hotwords loaded from `hotwords.yaml` (stored separately so reloads atomically replace old entries).
    private var hotwordMemory: [String: [LexiconEntry]] = [:]
    /// User-coined multi-character Chinese phrases learned from `user_freq` (persisted across restarts).
    private var userPhraseMemory: [String: [LexiconEntry]] = [:]
    /// Transient Tier-1 workspace tokens refreshed from `WorkspaceHotwordService` (separate from persistent lexicon).
    private var workspaceTier1Overlay: [String: LexiconEntry] = [:]
    private var hanziToCodes: [Character: Set<String>] = [:]
    private var userFreqBoost: [String: [String: UserFreqRecord]] = [:]
    private var hotwordCanonicals: [String] = []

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
        sqlite3_exec(handle, "PRAGMA mmap_size = 268435456; PRAGMA cache_size = -16000;", nil, nil, nil)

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

        // Preload single-character Hanzi -> Shuangpin code map (~8.1k chars) for O(1) phonetic verification
        // and top single-char candidates per initial (`a`..`z`) for O(1) trailing initial completion.
        var charStmt: OpaquePointer?
        var initialBestByChar: [Character: [String: Double]] = [:]
        if sqlite3_prepare_v2(handle, "SELECT text, sp_code, weight FROM cn_entries WHERE length(sp_code) = 2", -1, &charStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(charStmt) }
            while sqlite3_step(charStmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(charStmt, 0),
                   let cCode = sqlite3_column_text(charStmt, 1) {
                    let s = String(cString: cText)
                    let code = String(cString: cCode).lowercased()
                    if s.count == 1, let ch = s.first, let initCh = code.first {
                        hanziToCodes[ch, default: []].insert(code)
                        let w = Double(sqlite3_column_int64(charStmt, 2))
                        if let existing = initialBestByChar[initCh]?[s], existing >= w {
                            continue
                        }
                        initialBestByChar[initCh, default: [:]][s] = w
                    }
                }
            }
        }
        for (initCh, charWeights) in initialBestByChar {
            cnInitialTopChars[initCh] = charWeights
                .map { LexiconEntry(text: $0.key, weight: $0.value, isEnglish: false) }
                .sorted {
                    if $0.score != $1.score { return $0.score > $1.score }
                    return $0.text < $1.text
                }
                .prefix(20)
                .map { $0 }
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
        }

        // Preload persisted user frequency & self-coined phrases from `user_freq` so corrections
        // (e.g. `l` -> `了`) and custom multi-char phrases survive restarts immediately.
        var userStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq", -1, &userStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(userStmt) }
            while sqlite3_step(userStmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(userStmt, 0),
                      let cText = sqlite3_column_text(userStmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = max(Int(sqlite3_column_int64(userStmt, 2)), 1)
                let ts = sqlite3_column_int64(userStmt, 3)
                userFreqBoost[rawCode, default: [:]][text] = UserFreqRecord(count: count, lastUsedTs: ts)
                upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: count)
            }
        }
    }

    /// Seed in-memory Chinese entries (useful for tests or lightweight bootstrap).
    public func addChineseEntry(spCode: String, text: String, weight: Int = 100) {
        lock.lock()
        defer { lock.unlock() }
        let code = spCode.lowercased()
        let entry = LexiconEntry(text: text, weight: Double(max(weight, 1)), isEnglish: false)
        cnMemory[code, default: []].append(entry)
        if text.count == 1 && code.count == 2, let ch = text.first, let initCh = code.first {
            hanziToCodes[ch, default: []].insert(code)
            var list = cnInitialTopChars[initCh] ?? []
            list.append(entry)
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

        if let stmt = cnLookupStmt {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = key.withCString { cStr in
                sqlite3_bind_text(stmt, 1, cStr, -1, Self.sqliteTransient)
            }
            sqlite3_bind_int(stmt, 2, Int32(max(limit, 12)))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(stmt, 0) {
                    let text = String(cString: cText)
                    let weight = Double(sqlite3_column_int64(stmt, 1))
                    results.append(LexiconEntry(text: text, weight: weight, isEnglish: false))
                }
            }
        }
        // Ensure any user-boosted single/multi-char entry for this exact code is present even if ranked below SQLite LIMIT.
        if !boosts.isEmpty {
            let existingTexts = Set(results.map(\.text))
            for (text, rec) in boosts where !existingTexts.contains(text) {
                if Self.isLearnableChineseEntry(rawCode: key, text: text) {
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
            for (text, rec) in boosts where !existingTexts.contains(text) && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK) {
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
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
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

        if let stmt = cnPrefixLookupStmt {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = lower.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = upper.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            sqlite3_bind_int(stmt, 3, Int32(exactCodeLength))
            sqlite3_bind_int(stmt, 4, Int32(limit))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let cText = sqlite3_column_text(stmt, 0) {
                    let text = String(cString: cText)
                    let weight = Double(sqlite3_column_int64(stmt, 1))
                    results.append(LexiconEntry(text: text, weight: weight, isEnglish: false))
                }
            }
        }
        lock.unlock()

        if results.isEmpty { return [] }
        return rankAndDeduplicate(results, userBoosts: boosts, limit: limit)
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

    /// Verify that a candidate string can round-trip back to the user's exact typed `rawCode`
    /// (allowing polyphones, whitespace, and optional hyphens) in <0.1ms.
    public func verifyPhoneticMatch(candidate: String, rawCode: String) -> Bool {
        guard !candidate.isEmpty else { return false }
        let forbiddenPunct: Set<Character> = ["，", "。", "！", "？", "；", "：", "、", "“", "”", "‘", "’", "（", "）"]
        if candidate.contains(where: { forbiddenPunct.contains($0) }) {
            return false
        }

        let target = Array(rawCode.lowercased().filter { $0 != "-" })
        let targetLen = target.count

        lock.lock()
        let codeMap = hanziToCodes
        lock.unlock()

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
        rec.count += 1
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
        DO UPDATE SET count = count + 1, last_used_ts = excluded.last_used_ts;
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

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text) else { return }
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

    private static func calibratedUserPhraseWeight(count: Int, charCount: Int) -> Double {
        let clampedCount = Double(max(1, min(count, 20)))
        let base: Double = (charCount >= 2) ? 450_000.0 : 50_000.0
        return min(base * (1.0 + 0.5 * (clampedCount - 1.0)), 80_000_000.0)
    }

    private func rankAndDeduplicate(_ entries: [LexiconEntry], userBoosts: [String: UserFreqRecord], limit: Int) -> [LexiconEntry] {
        let maxBaseWeight = entries.map(\.weight).max() ?? 1.0
        let boostedTimestamps = entries.compactMap { userBoosts[$0.text]?.lastUsedTs }.filter { $0 > 0 }
        let minTs = boostedTimestamps.min() ?? 0
        let maxTs = boostedTimestamps.max() ?? 0
        let tsSpan = Double(max(maxTs - minTs, 1))

        // Deduplicate case-insensitively for English so canonical hotword casing (e.g. `FastAPI`) wins over `fastAPI`
        var bestByKey: [String: (entry: LexiconEntry, userCount: Int, lastUsedTs: Int64)] = [:]
        for entry in entries {
            let dedupKey = entry.isEnglish ? entry.text.lowercased() : entry.text
            let rec = userBoosts[entry.text]
            let boostedWeight: Double
            if let rec, rec.count > 0 {
                // Promote any explicitly user-selected word/character immediately above the top base candidate
                // (e.g. correcting `l` from `来` 14.8M to `了` 3.48M takes effect on the very first correction),
                // and fold a monotonic recency factor (1.0...1.08) directly into `entry.score` so downstream
                // lattice DP sorting preserves recency even when counts tie.
                let recencyNorm = (maxTs > minTs && rec.lastUsedTs >= minTs)
                    ? Double(rec.lastUsedTs - minTs) / tsSpan
                    : 0.0
                let recencyFactor = 1.0 + 0.08 * recencyNorm
                let targetWeight = maxBaseWeight * (1.35 + 0.55 * Double(min(rec.count, 15))) * recencyFactor
                boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
            } else {
                boostedWeight = entry.weight
            }
            let boosted = LexiconEntry(
                text: entry.text,
                weight: boostedWeight,
                isEnglish: entry.isEnglish,
                isProperNoun: entry.isProperNoun
            )
            let candidateTuple = (entry: boosted, userCount: rec?.count ?? 0, lastUsedTs: rec?.lastUsedTs ?? 0)
            if let existing = bestByKey[dedupKey] {
                if existing.entry.score > candidateTuple.entry.score { continue }
                if existing.entry.score == candidateTuple.entry.score && existing.lastUsedTs >= candidateTuple.lastUsedTs { continue }
            }
            bestByKey[dedupKey] = candidateTuple
        }
        return bestByKey.values
            .sorted { lhs, rhs in
                // When both candidates have equal explicit user counts (> 0), prefer the most recent user correction
                // so correcting a frequently mis-typed default (e.g. `来` -> `了`) sticks immediately.
                if lhs.userCount > 0 && lhs.userCount == rhs.userCount && lhs.lastUsedTs != rhs.lastUsedTs {
                    return lhs.lastUsedTs > rhs.lastUsedTs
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
}
