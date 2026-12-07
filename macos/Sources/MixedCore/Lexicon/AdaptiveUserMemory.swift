import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

/// Snapshot entry for user-context margin memory inspection in the UI/menu or diagnostics.
public struct AdaptiveMemorySnapshotEntry: Sendable, Equatable {
    public let appScope: String
    public let prevToken: String
    public let rawCode: String
    public let text: String
    public let margin: Double
    public let count: Int
    public let lastUsedTs: Int64

    public init(
        appScope: String,
        prevToken: String,
        rawCode: String,
        text: String,
        margin: Double,
        count: Int,
        lastUsedTs: Int64
    ) {
        self.appScope = appScope
        self.prevToken = prevToken
        self.rawCode = rawCode
        self.text = text
        self.margin = margin
        self.count = count
        self.lastUsedTs = lastUsedTs
    }
}

/// Adaptive Online Learning store (Scheme #4):
/// 1. **Sliding Topic Cache LM (`CacheLM`)**: bounded window (default 500 tokens, `tau = 300s` 5-min exponential decay)
///    for recently committed words and observed workspace/conversation topics (CJK + English/tech tokens).
/// 2. **App-Scoped & Bigram-Context User Margin Memory (`user_context_margin` SQLite table)**:
///    isolates habits by `AppLanguagePrior` (`englishHeavy`, `chineseHeavy`, `balanced`) plus `prev_token` bigram
///    context and a bounded `"global"` fallback.
/// 3. **Implicit Negative Feedback (Clamped Perceptron Margin Update)**:
///    boosts `chosenText` (`+eta`) while mildly demoting `skippedTopTexts` (`-eta_neg`) with safe bounds so
///    built-in lexicon defaults are never permanently destroyed, and supports immediate backspace-undo rollback.
public final class AdaptiveUserMemory: @unchecked Sendable {
    public struct Config: Sendable, Equatable {
        public var cacheCapacity: Int
        public var cacheTauSeconds: TimeInterval
        public var positiveStepEta: Double
        public var negativeStepEta: Double
        public var maxPositiveMargin: Double
        public var minNegativeMargin: Double
        public var maxGlobalPositiveMargin: Double
        public var marginHalfLifeSeconds: TimeInterval
        public var appScopeWeight: Double
        public var bigramScopeWeight: Double
        public var globalScopeWeight: Double
        public var perTokenCacheWeight: Double
        public var maxCacheBonus: Double

        public init(
            cacheCapacity: Int = 500,
            cacheTauSeconds: TimeInterval = 300.0,
            positiveStepEta: Double = 1.0,
            negativeStepEta: Double = 0.45,
            maxPositiveMargin: Double = 6.0,
            minNegativeMargin: Double = -2.5,
            maxGlobalPositiveMargin: Double = 2.4,
            marginHalfLifeSeconds: TimeInterval = 7.0 * 24.0 * 3600.0,
            appScopeWeight: Double = 1.0,
            bigramScopeWeight: Double = 0.85,
            globalScopeWeight: Double = 0.20,
            perTokenCacheWeight: Double = 1.15,
            maxCacheBonus: Double = 2.4
        ) {
            self.cacheCapacity = max(1, cacheCapacity)
            self.cacheTauSeconds = max(1.0, cacheTauSeconds)
            self.positiveStepEta = positiveStepEta
            self.negativeStepEta = negativeStepEta
            self.maxPositiveMargin = maxPositiveMargin
            self.minNegativeMargin = minNegativeMargin
            self.maxGlobalPositiveMargin = maxGlobalPositiveMargin
            self.marginHalfLifeSeconds = max(60.0, marginHalfLifeSeconds)
            self.appScopeWeight = appScopeWeight
            self.bigramScopeWeight = bigramScopeWeight
            self.globalScopeWeight = globalScopeWeight
            self.perTokenCacheWeight = perTokenCacheWeight
            self.maxCacheBonus = maxCacheBonus
        }
    }

    private struct MarginKey: Hashable {
        let appScope: String
        let prevToken: String
        let rawCode: String
        let text: String
    }

    private struct MarginRecord {
        var margin: Double
        var count: Int
        var lastUsedTs: Int64
    }

    private struct TopicHit {
        let seq: UInt64
        let timestamp: TimeInterval
        let weight: Double
    }

    private struct TopicQueueItem {
        let seq: UInt64
        let key: String
    }

    private static let maxSingleCharUnconditionedAppMargin = 1.0
    private static let maxSingleCharUnconditionedGlobalMargin = 0.8
    private static let maxSingleCharUnconditionedCombinedBonus = 1.2
    private static let maxTwoCharSingleUnconditionedAppMargin = 0.30
    private static let maxTwoCharSingleUnconditionedGlobalMargin = 0.20
    private static let maxTwoCharSingleUnconditionedCombinedBonus = 0.35

    private static func isSingleCharChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count <= 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    private static func isTwoCharSingleChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count == 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    public static let globalScope = "global"

    public let config: Config

    private let lock = NSLock()
    private let dbLock = NSLock()
    private var db: OpaquePointer?
    private var _nowProvider: @Sendable () -> Date

    /// Clock source used whenever an explicit `now:` timestamp is not supplied (defaults to `Date()`).
    public var nowProvider: @Sendable () -> Date {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _nowProvider
        }
        set {
            lock.lock()
            _nowProvider = newValue
            lock.unlock()
        }
    }

    private func currentNow() -> Date {
        lock.lock()
        let provider = _nowProvider
        lock.unlock()
        return provider()
    }

    // In-memory index of `user_context_margin` for O(1) synchronous scoring
    private var marginMemory: [MarginKey: MarginRecord] = [:]
    /// Fast set of raw codes that have at least one stored margin entry (avoids lock/allocation in hot decoder loops).
    private var marginRawCodes: Set<String> = []

    // Sliding Topic Cache LM state
    private var topicIndex: [String: [TopicHit]] = [:]
    private var topicQueue: [TopicQueueItem] = []
    private var topicQueueHead: Int = 0
    private var activeTopicCount: Int = 0
    private var nextTopicSeq: UInt64 = 1

    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    private static let englishStopwords: Set<String> = [
        "in", "on", "at", "to", "of", "is", "it", "as", "or", "by", "be", "we", "he",
        "an", "am", "are", "was", "were", "the", "and", "for", "but", "not", "you",
        "all", "can", "had", "her", "his", "how", "its", "may", "new", "now", "old",
        "see", "way", "who", "did", "get", "let", "put", "say", "too", "use", "our",
        "out", "has", "she", "one", "from", "this", "that", "have", "will", "your",
        "they", "been", "more", "when", "some", "them", "than", "then", "into", "just",
        "like", "only", "over", "such", "make", "also", "very", "with", "what", "here",
    ]

    private static let chineseStopChars: Set<Character> = [
        "的", "了", "着", "过", "地", "得", "吗", "呢", "吧", "啊", "呀", "哦", "么",
        "在", "是", "有", "没", "不", "也", "都", "就", "还", "很", "太", "更", "最",
        "和", "与", "或", "但", "而", "并", "把", "被", "让", "给", "向", "从", "到",
        "对", "为", "以", "我", "你", "他", "她", "它", "们", "这", "那", "哪", "谁",
        "什", "怎", "几", "多", "少", "个", "只", "条", "件", "次", "种", "些",
    ]

    private static let clauseBreakers: Set<Character> = [
        "。", "！", "？", "，", "；", "：", "、", "（", "）", "“", "”", "‘", "’",
        ".", "!", "?", ",", ";", ":", "(", ")", "[", "]", "{", "}", "\"", "'",
        "/", "\\", "<", ">", "\n", "\r", "\t",
    ]

    public init(
        sqliteURL: URL? = nil,
        config: Config = Config(),
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.config = config
        self._nowProvider = nowProvider
        if let url = sqliteURL {
            openDatabase(at: url)
        }
    }

    deinit {
        dbLock.lock()
        if let db {
            sqlite3_close(db)
            self.db = nil
        }
        dbLock.unlock()
    }

    // MARK: - Scope & Token Helpers

    public static func scopeKey(for appPrior: AppLanguagePrior) -> String {
        switch appPrior {
        case .englishHeavy:
            return "englishHeavy"
        case .chineseHeavy:
            return "chineseHeavy"
        case .balanced:
            return "balanced"
        }
    }

    /// Extract the immediate preceding bigram token (`last 1-2 CJK chars` or `last English word`)
    /// before the cursor, stopping at punctuation or clause boundaries.
    public static func extractPrevToken(from precedingText: String) -> String {
        guard !precedingText.isEmpty else { return "" }
        let trimmed = precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = trimmed.last else { return "" }
        if clauseBreakers.contains(last) {
            return ""
        }

        if MixedTextFormatter.isCJK(last) {
            var cjkReversed: [Character] = []
            cjkReversed.reserveCapacity(2)
            for ch in trimmed.reversed() {
                if MixedTextFormatter.isCJK(ch) {
                    cjkReversed.append(ch)
                    if cjkReversed.count == 2 { break }
                } else {
                    break
                }
            }
            return String(cjkReversed.reversed())
        }

        if isEnglishTokenChar(last) {
            var asciiReversed: [Character] = []
            asciiReversed.reserveCapacity(24)
            for ch in trimmed.reversed() {
                if isEnglishTokenChar(ch) {
                    asciiReversed.append(ch)
                    if asciiReversed.count == 32 { break }
                } else {
                    break
                }
            }
            let word = String(asciiReversed.reversed()).lowercased()
            return word.contains(where: { $0.isLetter }) ? word : ""
        }

        return ""
    }

    // MARK: - Sliding Topic Cache LM (CacheLM)

    /// Extract meaningful CJK words/phrases and English/tech tokens from text and push into the
    /// bounded sliding topic window (`cacheCapacity` tokens, exponential decay `tau`).
    public func observeTopicText(_ text: String, now: Date? = nil) {
        let extracted = Self.extractTopicTokens(from: text)
        guard !extracted.isEmpty else { return }

        let nowTs = (now ?? currentNow()).timeIntervalSince1970
        lock.lock()
        pruneExpiredTopicsLocked(nowTs: nowTs)
        for token in extracted {
            appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: nowTs)
        }
        lock.unlock()
    }

    /// Compute smooth exponentially-decayed topic relevance bonus `sum(exp(-dt / tau))`
    /// (saturated & bounded to `[0, config.maxCacheBonus]`) for a candidate and its segments.
    public func cacheBonus(
        forCandidateText text: String,
        segments: [DecodedSegment] = [],
        now: Date? = nil
    ) -> Double {
        let queryKeys = Self.extractCandidateQueryKeys(text: text, segments: segments)
        guard !queryKeys.isEmpty else { return 0.0 }

        let nowTs = (now ?? currentNow()).timeIntervalSince1970
        let tau = config.cacheTauSeconds
        let maxAge = tau * 5.0

        lock.lock()
        var totalBonus = 0.0
        for key in queryKeys {
            guard let hits = topicIndex[key], !hits.isEmpty else { continue }
            var rawDecaySum = 0.0
            for hit in hits {
                let dt = max(0.0, nowTs - hit.timestamp)
                if dt <= maxAge {
                    rawDecaySum += hit.weight * exp(-dt / tau)
                }
            }
            if rawDecaySum > 0.0 {
                totalBonus += config.perTokenCacheWeight * (1.0 - exp(-rawDecaySum))
            }
        }
        lock.unlock()

        return min(totalBonus, config.maxCacheBonus)
    }

    /// Current number of active topic hits in the sliding window (primarily for diagnostics/tests).
    public func topicTokenCount(now: Date? = nil) -> Int {
        let nowTs = (now ?? currentNow()).timeIntervalSince1970
        lock.lock()
        pruneExpiredTopicsLocked(nowTs: nowTs)
        let count = activeTopicCount
        lock.unlock()
        return count
    }

    /// O(1) check whether any user context margin entries are currently stored.
    public var hasUserMargins: Bool {
        lock.lock()
        let empty = marginMemory.isEmpty
        lock.unlock()
        return !empty
    }

    /// O(1) CoW snapshot of raw codes that have active margin entries.
    public func marginRawCodesSnapshot() -> Set<String> {
        lock.lock()
        let snapshot = marginRawCodes
        lock.unlock()
        return snapshot
    }

    // MARK: - Context-Aware User Margin Memory & Implicit Negative Feedback

    /// Record a committed user selection with implicit negative feedback:
    /// - Boosts `chosenText` margin (`+eta`) in `(appScope, "")`, `(appScope, prevToken)`, and bounded `"global"`.
    /// - Mildly demotes `skippedTopTexts` (`-eta_neg`, clamped to `minNegativeMargin`) in `appScope` only so
    ///   cross-app system defaults are never permanently destroyed.
    /// - Updates the sliding topic cache immediately.
    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil
    ) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let chosen = chosenText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !chosen.isEmpty else { return }

        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)
        let effectiveNow = now ?? currentNow()
        let nowTs = Int64(effectiveNow.timeIntervalSince1970)
        let topicTimestamp = effectiveNow.timeIntervalSince1970

        var uniqueSkipped: [String] = []
        var seenSkipped: Set<String> = [chosen]
        for rawSkip in skippedTopTexts {
            let trimmed = rawSkip.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seenSkipped.insert(trimmed).inserted else { continue }
            uniqueSkipped.append(trimmed)
        }

        var keysToPersist: [(MarginKey, MarginRecord)] = []
        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let shouldUpdateUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        lock.lock()
        // 1. Boost chosen text in appScope, optional bigram scope, and bounded global scope.
        //    For single-character Chinese entries (rawCode <= 2), unconditioned updates are mistake-driven
        //    (only when higher-ranked candidates were skipped) and tightly capped — especially for complete
        //    2-char syllables (`ui`, `de`, `hv`, `ba`) where a 1-time rare pick must never poison defaults.
        if shouldUpdateUnconditioned {
            let appMax: Double
            if isTwoCharSingleCn {
                appMax = min(config.maxPositiveMargin, Self.maxTwoCharSingleUnconditionedAppMargin)
            } else if isSingleCharCn {
                appMax = min(config.maxPositiveMargin, Self.maxSingleCharUnconditionedAppMargin)
            } else {
                appMax = config.maxPositiveMargin
            }
            let appKey = MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen)
            let appRec = applyMarginDeltaLocked(
                for: appKey,
                delta: isTwoCharSingleCn ? min(config.positiveStepEta, 0.25) : config.positiveStepEta,
                countDelta: 1,
                maxMargin: appMax,
                nowTs: nowTs
            )
            keysToPersist.append((appKey, appRec))
        }

        if !prevToken.isEmpty {
            let bigramKey = MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen)
            let bigramRec = applyMarginDeltaLocked(
                for: bigramKey,
                delta: config.positiveStepEta,
                countDelta: 1,
                maxMargin: config.maxPositiveMargin,
                nowTs: nowTs
            )
            keysToPersist.append((bigramKey, bigramRec))
        }

        let isAppScopedShortEnAcronym = appPrior != .balanced
            && PostLatticeDisambiguator.highConflictShortAcronyms.contains(key)
            && !chosen.contains(where: MixedTextFormatter.isCJK)

        if !isAppScopedShortEnAcronym && shouldUpdateUnconditioned {
            let globalMax: Double
            if isTwoCharSingleCn {
                globalMax = min(config.maxGlobalPositiveMargin, Self.maxTwoCharSingleUnconditionedGlobalMargin)
            } else if isSingleCharCn {
                globalMax = min(config.maxGlobalPositiveMargin, Self.maxSingleCharUnconditionedGlobalMargin)
            } else {
                globalMax = config.maxGlobalPositiveMargin
            }
            let globalKey = MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen)
            let globalRec = applyMarginDeltaLocked(
                for: globalKey,
                delta: isTwoCharSingleCn ? min(config.positiveStepEta, 0.20) : config.positiveStepEta,
                countDelta: 1,
                maxMargin: globalMax,
                nowTs: nowTs
            )
            keysToPersist.append((globalKey, globalRec))
        }

        // 2. Mildly demote skipped candidates ranked above chosenText (app-scoped only).
        //    For complete 2-char single-character Chinese (`ui`, `de`, `hv`), never demote defaults
        //    unconditionally (`prevToken == ""`), so picking `式`/`得`/`灰` once never penalizes `是`/`的`/`会`
        //    across unrelated sentences; keep bigram-scoped demotions when `prevToken` is present.
        for skipped in uniqueSkipped {
            let skipIsTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: skipped)
            if !skipIsTwoCharSingleCn {
                let skipAppKey = MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped)
                let skipAppRec = applyMarginDeltaLocked(
                    for: skipAppKey,
                    delta: -config.negativeStepEta,
                    countDelta: 0,
                    maxMargin: config.maxPositiveMargin,
                    nowTs: nowTs
                )
                keysToPersist.append((skipAppKey, skipAppRec))
            }

            if !prevToken.isEmpty {
                let skipBigramKey = MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped)
                let skipBigramRec = applyMarginDeltaLocked(
                    for: skipBigramKey,
                    delta: -config.negativeStepEta,
                    countDelta: 0,
                    maxMargin: config.maxPositiveMargin,
                    nowTs: nowTs
                )
                keysToPersist.append((skipBigramKey, skipBigramRec))
            }
        }

        // 3. Immediately update Sliding Topic Cache LM with committed text (skip isolated 2-3 char
        //    high-conflict English acronyms so IDE selections of `TS`/`Go`/`UI` never bleed into WeChat).
        if !isAppScopedShortEnAcronym {
            let topicTokens = Self.extractTopicTokens(from: chosen)
            if !topicTokens.isEmpty {
                pruneExpiredTopicsLocked(nowTs: topicTimestamp)
                for token in topicTokens {
                    appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: topicTimestamp)
                }
            }
        }
        lock.unlock()

        persistUpserts(keysToPersist)
    }

    /// Roll back the most recent `recordSelectionWithFeedback` update (e.g., immediate Backspace undo).
    public func revertSelectionFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let chosen = chosenText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !chosen.isEmpty else { return }

        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)

        var uniqueSkipped: [String] = []
        var seenSkipped: Set<String> = [chosen]
        for rawSkip in skippedTopTexts {
            let trimmed = rawSkip.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seenSkipped.insert(trimmed).inserted else { continue }
            uniqueSkipped.append(trimmed)
        }

        var upserts: [(MarginKey, MarginRecord)] = []
        var deletes: [MarginKey] = []
        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let shouldRevertUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        lock.lock()
        if shouldRevertUnconditioned {
            revertMarginLocked(
                for: MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen),
                delta: -config.positiveStepEta,
                countDelta: -1,
                upserts: &upserts,
                deletes: &deletes
            )
        }
        if !prevToken.isEmpty {
            revertMarginLocked(
                for: MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen),
                delta: -config.positiveStepEta,
                countDelta: -1,
                upserts: &upserts,
                deletes: &deletes
            )
        }
        if shouldRevertUnconditioned {
            revertMarginLocked(
                for: MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen),
                delta: -config.positiveStepEta,
                countDelta: -1,
                upserts: &upserts,
                deletes: &deletes
            )
        }

        for skipped in uniqueSkipped {
            revertMarginLocked(
                for: MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped),
                delta: config.negativeStepEta,
                countDelta: 0,
                upserts: &upserts,
                deletes: &deletes
            )
            if !prevToken.isEmpty {
                revertMarginLocked(
                    for: MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped),
                    delta: config.negativeStepEta,
                    countDelta: 0,
                    upserts: &upserts,
                    deletes: &deletes
                )
            }
        }
        lock.unlock()

        persistUpserts(upserts)
        persistDeletes(deletes)
    }

    /// Remove learned margin entries for `(rawCode, text)`.
    /// When `appPrior` is `nil`, removes across all scopes (including `"global"`) and removes matching topic entries.
    public func forget(rawCode: String, text: String, appPrior: AppLanguagePrior? = nil) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !target.isEmpty else { return }

        let targetScope = appPrior.map { Self.scopeKey(for: $0) }

        lock.lock()
        marginMemory = marginMemory.filter { entryKey, _ in
            guard entryKey.rawCode == key && entryKey.text == target else { return true }
            if let targetScope {
                return entryKey.appScope != targetScope
            }
            return false
        }
        marginRawCodes = Set(marginMemory.keys.map(\.rawCode))
        if targetScope == nil {
            let topicKeys = Self.extractTopicTokens(from: target).map(\.key)
            for topicKey in topicKeys {
                if let removed = topicIndex.removeValue(forKey: topicKey) {
                    activeTopicCount = max(0, activeTopicCount - removed.count)
                }
            }
        }
        lock.unlock()

        dbLock.lock()
        defer { dbLock.unlock() }
        guard let db else { return }
        if let targetScope {
            let sql = "DELETE FROM user_context_margin WHERE app_scope = ? AND raw_code = ? AND text = ?;"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(stmt) }
                _ = targetScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
                _ = key.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
                _ = target.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
                sqlite3_step(stmt)
            }
        } else {
            let sql = "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;"
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(stmt) }
                _ = key.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
                _ = target.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
                sqlite3_step(stmt)
            }
        }
    }

    /// Clear all learned user context margins and topic cache entries.
    public func clearAll() {
        lock.lock()
        marginMemory.removeAll()
        marginRawCodes.removeAll()
        topicIndex.removeAll()
        topicQueue.removeAll()
        topicQueueHead = 0
        activeTopicCount = 0
        lock.unlock()

        dbLock.lock()
        if let db {
            sqlite3_exec(db, "DELETE FROM user_context_margin;", nil, nil, nil)
        }
        dbLock.unlock()
    }

    /// Compute combined context-aware user margin bonus combining app-scoped, bigram-scoped,
    /// and bounded global fallback margins with smooth exponential recency weighting.
    public func contextMarginBonus(
        rawCode: String,
        text: String,
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil,
        bigramOnly: Bool = false
    ) -> Double {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !target.isEmpty else { return 0.0 }

        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)
        let nowTs = (now ?? currentNow()).timeIntervalSince1970

        lock.lock()
        let appRec = bigramOnly
            ? nil
            : marginMemory[MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: target)]
        let bigramRec = prevToken.isEmpty
            ? nil
            : marginMemory[MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: target)]
        let globalRec = bigramOnly
            ? nil
            : marginMemory[MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: target)]
        lock.unlock()

        var unconditionedBonus = 0.0
        if let appRec {
            unconditionedBonus += config.appScopeWeight * appRec.margin * recencyDecay(lastUsedTs: appRec.lastUsedTs, nowTs: nowTs)
        }
        if let globalRec {
            unconditionedBonus += config.globalScopeWeight * globalRec.margin * recencyDecay(lastUsedTs: globalRec.lastUsedTs, nowTs: nowTs)
        }
        if Self.isTwoCharSingleChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(max(0.0, unconditionedBonus), Self.maxTwoCharSingleUnconditionedCombinedBonus)
        } else if unconditionedBonus > 0.0 && Self.isSingleCharChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(unconditionedBonus, Self.maxSingleCharUnconditionedCombinedBonus)
        }

        var bonus = unconditionedBonus
        if let bigramRec {
            bonus += config.bigramScopeWeight * bigramRec.margin * recencyDecay(lastUsedTs: bigramRec.lastUsedTs, nowTs: nowTs)
        }
        return bonus
    }

    /// Return all persisted/in-memory margin entries sorted by recency and magnitude for menu inspection.
    public func snapshotEntries() -> [AdaptiveMemorySnapshotEntry] {
        lock.lock()
        var out: [AdaptiveMemorySnapshotEntry] = []
        out.reserveCapacity(marginMemory.count)
        for (key, rec) in marginMemory {
            out.append(
                AdaptiveMemorySnapshotEntry(
                    appScope: key.appScope,
                    prevToken: key.prevToken,
                    rawCode: key.rawCode,
                    text: key.text,
                    margin: rec.margin,
                    count: rec.count,
                    lastUsedTs: rec.lastUsedTs
                )
            )
        }
        lock.unlock()

        out.sort { lhs, rhs in
            if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
            if abs(lhs.margin) != abs(rhs.margin) { return abs(lhs.margin) > abs(rhs.margin) }
            if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
            if lhs.appScope != rhs.appScope { return lhs.appScope < rhs.appScope }
            return lhs.text < rhs.text
        }
        return out
    }

    // MARK: - Private Margin & Cache Mechanics

    private func recencyDecay(lastUsedTs: Int64, nowTs: TimeInterval) -> Double {
        let dt = max(0.0, nowTs - Double(lastUsedTs))
        return exp(-dt / config.marginHalfLifeSeconds)
    }

    private func applyMarginDeltaLocked(
        for key: MarginKey,
        delta: Double,
        countDelta: Int,
        maxMargin: Double,
        nowTs: Int64
    ) -> MarginRecord {
        var rec = marginMemory[key] ?? MarginRecord(margin: 0.0, count: 0, lastUsedTs: 0)
        let updatedMargin = min(maxMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.margin = updatedMargin
        rec.count = max(0, rec.count + countDelta)
        rec.lastUsedTs = max(rec.lastUsedTs, nowTs)
        marginMemory[key] = rec
        marginRawCodes.insert(key.rawCode)
        return rec
    }

    private func revertMarginLocked(
        for key: MarginKey,
        delta: Double,
        countDelta: Int,
        upserts: inout [(MarginKey, MarginRecord)],
        deletes: inout [MarginKey]
    ) {
        guard var rec = marginMemory[key] else { return }
        rec.margin = min(config.maxPositiveMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        if rec.count == 0 && abs(rec.margin) < 1e-6 {
            marginMemory.removeValue(forKey: key)
            if !marginMemory.keys.contains(where: { $0.rawCode == key.rawCode }) {
                marginRawCodes.remove(key.rawCode)
            }
            deletes.append(key)
        } else {
            marginMemory[key] = rec
            upserts.append((key, rec))
        }
    }

    private func appendTopicTokenLocked(key: String, weight: Double, timestamp: TimeInterval) {
        let seq = nextTopicSeq
        nextTopicSeq &+= 1
        topicQueue.append(TopicQueueItem(seq: seq, key: key))
        topicIndex[key, default: []].append(TopicHit(seq: seq, timestamp: timestamp, weight: weight))
        activeTopicCount += 1

        while activeTopicCount > config.cacheCapacity && topicQueueHead < topicQueue.count {
            let evicted = topicQueue[topicQueueHead]
            topicQueueHead += 1
            removeTopicHitLocked(key: evicted.key, seq: evicted.seq)
        }

        if topicQueueHead > 256 && topicQueueHead * 2 >= topicQueue.count {
            topicQueue.removeFirst(topicQueueHead)
            topicQueueHead = 0
        }
    }

    private func removeTopicHitLocked(key: String, seq: UInt64) {
        guard var list = topicIndex[key] else { return }
        let before = list.count
        list.removeAll { $0.seq == seq }
        let removed = before - list.count
        if removed > 0 {
            activeTopicCount = max(0, activeTopicCount - removed)
        }
        if list.isEmpty {
            topicIndex.removeValue(forKey: key)
        } else {
            topicIndex[key] = list
        }
    }

    private func pruneExpiredTopicsLocked(nowTs: TimeInterval) {
        let cutoff = nowTs - config.cacheTauSeconds * 5.0
        while topicQueueHead < topicQueue.count {
            let head = topicQueue[topicQueueHead]
            guard let firstHit = topicIndex[head.key]?.first else {
                topicQueueHead += 1
                continue
            }
            if firstHit.seq > head.seq {
                // Already removed earlier (e.g. via `forget`)
                topicQueueHead += 1
                continue
            }
            if firstHit.timestamp < cutoff {
                topicQueueHead += 1
                removeTopicHitLocked(key: head.key, seq: head.seq)
            } else {
                break
            }
        }
        if topicQueueHead > 256 && topicQueueHead * 2 >= topicQueue.count {
            topicQueue.removeFirst(topicQueueHead)
            topicQueueHead = 0
        }
    }

    // MARK: - Token Extraction

    private struct ExtractedToken {
        let key: String
        let weight: Double
    }

    private static func isEnglishTokenChar(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "-")
    }

    private static func extractTopicTokens(from text: String) -> [ExtractedToken] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text)
        let n = chars.count
        var out: [ExtractedToken] = []
        var i = 0

        while i < n {
            let ch = chars[i]

            // 1. Mixed CN-EN single-letter compounds like `U盘`, `B站`, `T恤`
            if ch.isASCII && ch.isLetter && (i + 1 < n) && MixedTextFormatter.isCJK(chars[i + 1]) {
                var end = i + 2
                while end < n && MixedTextFormatter.isCJK(chars[end]) && (end - i) < 4 {
                    end += 1
                }
                let compound = String(chars[i..<end])
                out.append(ExtractedToken(key: compound.lowercased(), weight: 1.0))
                i = end
                continue
            }

            // 2. English / tech / identifier runs
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                var end = i + 1
                while end < n && (isEnglishTokenChar(chars[end]) || (chars[end] == "." && end + 1 < n && (chars[end + 1].isLetter || chars[end + 1].isNumber))) {
                    end += 1
                }
                let rawToken = String(chars[i..<end]).trimmingCharacters(in: CharacterSet(charactersIn: ".-_"))
                if rawToken.count >= 2 && rawToken.contains(where: { $0.isLetter }) {
                    let lower = rawToken.lowercased()
                    if !englishStopwords.contains(lower) {
                        out.append(ExtractedToken(key: lower, weight: 1.0))
                        for sub in extractEnglishSubtokens(from: rawToken) where sub != lower && !englishStopwords.contains(sub) {
                            out.append(ExtractedToken(key: sub, weight: 0.6))
                        }
                    }
                }
                i = end
                continue
            }

            // 3. CJK spans (split on stop-chars like `的`/`是`/`在`)
            if MixedTextFormatter.isCJK(ch) && !chineseStopChars.contains(ch) {
                var end = i + 1
                while end < n && MixedTextFormatter.isCJK(chars[end]) && !chineseStopChars.contains(chars[end]) {
                    end += 1
                }
                let len = end - i
                if len >= 2 && len <= 4 {
                    out.append(ExtractedToken(key: String(chars[i..<end]), weight: 1.0))
                } else if len > 4 {
                    // Long unbroken CJK clause: add sliding 2-char and 3-char phrases at reduced weight
                    for start in i..<(end - 1) {
                        out.append(ExtractedToken(key: String(chars[start..<(start + 2)]), weight: 0.35))
                        if start + 2 < end {
                            out.append(ExtractedToken(key: String(chars[start..<(start + 3)]), weight: 0.45))
                        }
                    }
                }
                i = end
                continue
            }

            i += 1
        }

        return out
    }

    private static func extractEnglishSubtokens(from raw: String) -> [String] {
        var subtokens: [String] = []
        let parts = raw.split { $0 == "_" || $0 == "-" || $0 == "." }
        for part in parts {
            let chars = Array(part)
            guard chars.count >= 2 else { continue }
            var start = 0
            for idx in 1..<chars.count {
                let prev = chars[idx - 1]
                let cur = chars[idx]
                let isCamelBoundary = (prev.isLowercase && cur.isUppercase)
                    || (prev.isUppercase && cur.isUppercase && idx + 1 < chars.count && chars[idx + 1].isLowercase)
                if isCamelBoundary {
                    let slice = String(chars[start..<idx]).lowercased()
                    if slice.count >= 2 && slice.contains(where: { $0.isLetter }) {
                        subtokens.append(slice)
                    }
                    start = idx
                }
            }
            let tail = String(chars[start..<chars.count]).lowercased()
            if tail.count >= 2 && tail.contains(where: { $0.isLetter }) {
                subtokens.append(tail)
            }
        }
        return Array(Set(subtokens))
    }

    private static func extractCandidateQueryKeys(text: String, segments: [DecodedSegment]) -> [String] {
        var seen: Set<String> = []
        var keys: [String] = []

        func addKey(_ raw: String) {
            let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard normalized.count >= 2, seen.insert(normalized).inserted else { return }
            keys.append(normalized)
        }

        if segments.isEmpty {
            for token in extractTopicTokens(from: text) {
                addKey(token.key)
            }
            return keys
        }

        for seg in segments {
            if seg.isEnglish {
                addKey(seg.text)
            } else if seg.text.count >= 2 {
                addKey(seg.text)
            }
        }

        // Also match merged adjacent CJK segments (up to 4 chars) so `"候选" + "窗"` hits `"候选窗"`
        var idx = 0
        while idx < segments.count {
            if !segments[idx].isEnglish {
                var merged = segments[idx].text
                var next = idx + 1
                while next < segments.count && !segments[next].isEnglish && merged.count < 4 {
                    merged += segments[next].text
                    if merged.count >= 2 && merged.count <= 4 {
                        addKey(merged)
                    }
                    next += 1
                }
            }
            idx += 1
        }

        return keys
    }

    // MARK: - SQLite Persistence

    private func openDatabase(at url: URL) {
        if url.isFileURL {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        }

        dbLock.lock()
        defer { dbLock.unlock() }

        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(url.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return
        }
        self.db = handle

        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        let createSQL = """
        CREATE TABLE IF NOT EXISTS user_context_margin (
            app_scope TEXT NOT NULL,
            prev_token TEXT NOT NULL,
            raw_code TEXT NOT NULL,
            text TEXT NOT NULL,
            margin REAL NOT NULL,
            count INTEGER NOT NULL,
            last_used_ts INTEGER NOT NULL,
            PRIMARY KEY (app_scope, prev_token, raw_code, text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_context_margin_code ON user_context_margin (raw_code);
        """
        sqlite3_exec(handle, createSQL, nil, nil, nil)

        var loaded: [MarginKey: MarginRecord] = [:]
        var stmt: OpaquePointer?
        let loadSQL = "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;"
        if sqlite3_prepare_v2(handle, loadSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let cScope = sqlite3_column_text(stmt, 0),
                      let cPrev = sqlite3_column_text(stmt, 1),
                      let cCode = sqlite3_column_text(stmt, 2),
                      let cText = sqlite3_column_text(stmt, 3) else {
                    continue
                }
                let key = MarginKey(
                    appScope: String(cString: cScope),
                    prevToken: String(cString: cPrev),
                    rawCode: String(cString: cCode).lowercased(),
                    text: String(cString: cText)
                )
                let margin = sqlite3_column_double(stmt, 4)
                let count = Int(sqlite3_column_int64(stmt, 5))
                let ts = sqlite3_column_int64(stmt, 6)
                loaded[key] = MarginRecord(margin: margin, count: count, lastUsedTs: ts)
            }
        }

        lock.lock()
        marginMemory = loaded
        marginRawCodes = Set(loaded.keys.map(\.rawCode))
        lock.unlock()
    }

    /// Reload persisted context margins from SQLite (e.g. after an external manager UI deletes or clears records).
    public func reloadFromDB() {
        dbLock.lock()
        defer { dbLock.unlock() }
        guard let handle = db else { return }

        var loaded: [MarginKey: MarginRecord] = [:]
        var stmt: OpaquePointer?
        let loadSQL = "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;"
        if sqlite3_prepare_v2(handle, loadSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let cScope = sqlite3_column_text(stmt, 0),
                      let cPrev = sqlite3_column_text(stmt, 1),
                      let cCode = sqlite3_column_text(stmt, 2),
                      let cText = sqlite3_column_text(stmt, 3) else {
                    continue
                }
                let key = MarginKey(
                    appScope: String(cString: cScope),
                    prevToken: String(cString: cPrev),
                    rawCode: String(cString: cCode).lowercased(),
                    text: String(cString: cText)
                )
                let margin = sqlite3_column_double(stmt, 4)
                let count = Int(sqlite3_column_int64(stmt, 5))
                let ts = sqlite3_column_int64(stmt, 6)
                loaded[key] = MarginRecord(margin: margin, count: count, lastUsedTs: ts)
            }
        }

        lock.lock()
        marginMemory = loaded
        marginRawCodes = Set(loaded.keys.map(\.rawCode))
        lock.unlock()
    }

    private func persistUpserts(_ items: [(MarginKey, MarginRecord)]) {
        guard !items.isEmpty else { return }
        dbLock.lock()
        defer { dbLock.unlock() }
        guard let db else { return }

        let sql = """
        INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(app_scope, prev_token, raw_code, text)
        DO UPDATE SET margin = excluded.margin,
                      count = excluded.count,
                      last_used_ts = excluded.last_used_ts;
        """
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
        defer { sqlite3_finalize(stmt) }

        let useTxn = items.count > 1
        if useTxn {
            sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
        }
        for (key, rec) in items {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = key.appScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = key.prevToken.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            _ = key.rawCode.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
            _ = key.text.withCString { sqlite3_bind_text(stmt, 4, $0, -1, Self.sqliteTransient) }
            sqlite3_bind_double(stmt, 5, rec.margin)
            sqlite3_bind_int64(stmt, 6, Int64(rec.count))
            sqlite3_bind_int64(stmt, 7, rec.lastUsedTs)
            sqlite3_step(stmt)
        }
        if useTxn {
            sqlite3_exec(db, "COMMIT;", nil, nil, nil)
        }
    }

    private func persistDeletes(_ keys: [MarginKey]) {
        guard !keys.isEmpty else { return }
        dbLock.lock()
        defer { dbLock.unlock() }
        guard let db else { return }

        let sql = "DELETE FROM user_context_margin WHERE app_scope = ? AND prev_token = ? AND raw_code = ? AND text = ?;"
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
        defer { sqlite3_finalize(stmt) }

        let useTxn = keys.count > 1
        if useTxn {
            sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
        }
        for key in keys {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = key.appScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
            _ = key.prevToken.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
            _ = key.rawCode.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
            _ = key.text.withCString { sqlite3_bind_text(stmt, 4, $0, -1, Self.sqliteTransient) }
            sqlite3_step(stmt)
        }
        if useTxn {
            sqlite3_exec(db, "COMMIT;", nil, nil, nil)
        }
    }
}
