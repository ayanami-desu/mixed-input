import Foundation
#if canImport(os)
import os
#endif

// MARK: - Unified UserMemory Store

/// Unified dynamic personal memory store consolidating `user_freq`, `userPhraseMemory`,
/// `user_context_margin`, `user_forgotten`, and the sliding topic cache LM into one single-connection
/// WAL `user.sqlite` store with background batched persistence and lock-free immutable read snapshots.
public final class UserMemory: @unchecked Sendable {
    public typealias PhoneticCodeLookup = @Sendable (Character) -> Set<String>?

    public struct Config: Sendable, Equatable {
        public var cacheCapacity: Int
        public var cacheTauSeconds, positiveStepEta, negativeStepEta: Double
        public var maxPositiveMargin, minNegativeMargin, maxGlobalPositiveMargin: Double
        public var marginHalfLifeSeconds, appScopeWeight, bigramScopeWeight, globalScopeWeight: Double
        public var perTokenCacheWeight, maxCacheBonus: Double

        public init(
            cacheCapacity: Int = 500, cacheTauSeconds: TimeInterval = 300.0,
            positiveStepEta: Double = 1.0, negativeStepEta: Double = 0.45,
            maxPositiveMargin: Double = 6.0, minNegativeMargin: Double = -2.5, maxGlobalPositiveMargin: Double = 2.4,
            marginHalfLifeSeconds: TimeInterval = 7.0 * 24.0 * 3600.0,
            appScopeWeight: Double = 1.0, bigramScopeWeight: Double = 0.85, globalScopeWeight: Double = 0.20,
            perTokenCacheWeight: Double = 1.15, maxCacheBonus: Double = 2.4
        ) {
            self.cacheCapacity = max(1, cacheCapacity); self.cacheTauSeconds = max(1.0, cacheTauSeconds)
            self.positiveStepEta = positiveStepEta; self.negativeStepEta = negativeStepEta
            self.maxPositiveMargin = maxPositiveMargin; self.minNegativeMargin = minNegativeMargin
            self.maxGlobalPositiveMargin = maxGlobalPositiveMargin
            self.marginHalfLifeSeconds = max(60.0, marginHalfLifeSeconds)
            self.appScopeWeight = appScopeWeight; self.bigramScopeWeight = bigramScopeWeight
            self.globalScopeWeight = globalScopeWeight; self.perTokenCacheWeight = perTokenCacheWeight
            self.maxCacheBonus = maxCacheBonus
        }
    }

    struct PhoneticValidator: @unchecked Sendable {
        let hanziToCodes: [Character: Set<String>]
        let lookup: PhoneticCodeLookup?
        private static let forbiddenPunct: Set<Character> = ["，", "。", "！", "？", "；", "：", "、", "“", "”", "‘", "’", "（", "）"]

        func codes(for ch: Character) -> Set<String>? {
            if let found = lookup?(ch), !found.isEmpty { return found }
            if let mapped = hanziToCodes[ch], !mapped.isEmpty { return mapped }
            return nil
        }

        func verifyMatch(candidate: String, rawCode: String) -> Bool {
            guard !candidate.isEmpty, !candidate.contains(where: { Self.forbiddenPunct.contains($0) }) else { return false }
            let target = Array(rawCode.lowercased().filter { $0 != "-" })
            let targetLen = target.count
            var positions: Set<Int> = [0]
            for ch in candidate {
                if ch.isWhitespace || ch == "-" { continue }
                var nextPositions: Set<Int> = []
                if MixedTextFormatter.isCJK(ch) {
                    guard let validCodes = codes(for: ch), !validCodes.isEmpty else { return false }
                    for pos in positions where pos + 2 <= targetLen && validCodes.contains(String(target[pos..<(pos + 2)])) {
                        nextPositions.insert(pos + 2)
                    }
                } else if ch.isASCII {
                    let lowerCh = Character(ch.lowercased())
                    for pos in positions where pos < targetLen && target[pos] == lowerCh {
                        nextPositions.insert(pos + 1)
                    }
                } else {
                    return false
                }
                positions = nextPositions
                if positions.isEmpty { return false }
            }
            return positions.contains(targetLen)
        }

        func passesGuard(rawCode: String, text: String) -> Bool {
            if lookup == nil && hanziToCodes.isEmpty { return true }
            for ch in text where MixedTextFormatter.isCJK(ch) {
                if codes(for: ch) == nil { return true }
            }
            return verifyMatch(candidate: text, rawCode: rawCode)
        }
    }

    public static let globalScope = "global"
    public static let defaultCompactionThreshold = 256
    private static let maxSingleCharUnconditionedAppMargin = 1.0
    private static let maxSingleCharUnconditionedGlobalMargin = 0.8
    static let maxSingleCharUnconditionedCombinedBonus = 1.2
    private static let maxTwoCharSingleUnconditionedAppMargin = 0.30
    private static let maxTwoCharSingleUnconditionedGlobalMargin = 0.20
    static let maxTwoCharSingleUnconditionedCombinedBonus = 0.35

    private struct TopicQueueItem { let seq: UInt64; let key: String }

    public let config: Config
    public let sqliteURL: URL?

    #if canImport(os)
    private let snapshotLock: OSAllocatedUnfairLock<UserMemorySnapshot>
    #else
    private let snapshotFallbackLock = NSLock()
    private var _snapshot: UserMemorySnapshot
    #endif

    private let mutationLock = NSLock()
    private var baseLayer: UserMemoryBaseLayer
    private var deltaLayer = UserMemoryDeltaLayer()
    private let compactionThreshold: Int
    private var freqCodeCount: Int = 0
    private var phraseCodeCount: Int = 0
    private var marginCodeCount: Int = 0
    private var forgottenCount: Int = 0
    private var userCodeLengthCounts = [Int](repeating: 0, count: 32)
    private var marginCodeLengthCounts = [Int](repeating: 0, count: 32)
    private var userCodeLengthMask: UInt32 = 0
    private var marginCodeLengthMask: UInt32 = 0
    private var topicIndex: [String: [UserMemorySnapshot.TopicHit]] = [:]
    private var topicQueue: [TopicQueueItem] = []
    private var topicQueueHead: Int = 0
    private var activeTopicCount: Int = 0
    private var nextTopicSeq: UInt64 = 1
    private var snapshotVersion: UInt64 = 1
    private var phoneticValidator: PhoneticValidator
    private var _nowProvider: @Sendable () -> Date
    private let persistence: SQLitePersistenceEngine?

    public var nowProvider: @Sendable () -> Date {
        get { mutationLock.withLock { _nowProvider } }
        set {
            mutationLock.withLock {
                _nowProvider = newValue
                publishSnapshotLocked()
            }
        }
    }

    public init(
        sqliteURL: URL? = nil,
        config: Config = Config(),
        hanziToCodes: [Character: Set<String>] = [:],
        phoneticLookup: PhoneticCodeLookup? = nil,
        nowProvider: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.config = config
        self.sqliteURL = sqliteURL
        self.compactionThreshold = Self.defaultCompactionThreshold
        self._nowProvider = nowProvider
        let validator = PhoneticValidator(hanziToCodes: hanziToCodes, lookup: phoneticLookup)
        self.phoneticValidator = validator

        let engine = sqliteURL.flatMap { SQLitePersistenceEngine(url: $0) }
        self.persistence = engine

        let loaded = engine?.loadAllSync() ?? SQLitePersistenceEngine.LoadedData()
        let initialBase = Self.buildBaseLayer(from: loaded, validator: validator)
        self.baseLayer = initialBase
        let initialStats = Self.computeStats(from: initialBase)
        self.freqCodeCount = initialStats.freqCodeCount
        self.phraseCodeCount = initialStats.phraseCodeCount
        self.marginCodeCount = initialStats.marginCodeCount
        self.forgottenCount = initialStats.forgottenCount
        self.userCodeLengthCounts = initialStats.userCodeLengthCounts
        self.marginCodeLengthCounts = initialStats.marginCodeLengthCounts
        self.userCodeLengthMask = initialStats.userCodeLengthMask
        self.marginCodeLengthMask = initialStats.marginCodeLengthMask

        let snap = UserMemorySnapshot(
            version: 1,
            config: config,
            base: initialBase,
            delta: UserMemoryDeltaLayer(),
            hasUserMargins: initialStats.marginCodeCount > 0,
            hasForgotten: initialStats.forgottenCount > 0,
            hasUserFreqOrPhrases: initialStats.freqCodeCount > 0 || initialStats.phraseCodeCount > 0,
            userCodeLengthMask: initialStats.userCodeLengthMask,
            marginCodeLengthMask: initialStats.marginCodeLengthMask,
            topicIndex: [:],
            activeTopicCount: 0,
            phoneticValidator: validator,
            nowProvider: nowProvider
        )
        #if canImport(os)
        self.snapshotLock = OSAllocatedUnfairLock(initialState: snap)
        #else
        self._snapshot = snap
        #endif
    }

    deinit {
        persistence?.shutdownSync()
    }

    /// Lock-free-fast immutable snapshot grab (called once per keystroke at `decode()` entry).
    public func snapshot() -> UserMemorySnapshot {
        #if canImport(os)
        snapshotLock.withLock { $0 }
        #else
        snapshotFallbackLock.withLock { _snapshot }
        #endif
    }

    // MARK: - Phonetic Validator Configuration

    public func setPhoneticMap(_ map: [Character: Set<String>]) {
        updateValidator { PhoneticValidator(hanziToCodes: map, lookup: $0.lookup) }
    }

    public func setPhoneticLookup(_ lookup: PhoneticCodeLookup?) {
        updateValidator { PhoneticValidator(hanziToCodes: $0.hanziToCodes, lookup: lookup) }
    }

    private func updateValidator(_ transform: (PhoneticValidator) -> PhoneticValidator) {
        mutationLock.withLock {
            phoneticValidator = transform(phoneticValidator)
            compactDeltaLocked()
            let rebuiltPhrases = Self.buildUserPhrases(
                from: baseLayer.userFreqByCode,
                forgotten: baseLayer.forgottenTimestamps,
                validator: phoneticValidator
            )
            baseLayer = UserMemoryBaseLayer(
                userFreqByCode: baseLayer.userFreqByCode,
                userPhrasesByCode: rebuiltPhrases,
                marginsByCode: baseLayer.marginsByCode,
                forgottenTimestamps: baseLayer.forgottenTimestamps
            )
            rebuildCountersFromBaseLocked()
            publishSnapshotLocked()
        }
    }

    public func verifyPhoneticMatch(candidate: String, rawCode: String) -> Bool {
        mutationLock.withLock { phoneticValidator }.verifyMatch(candidate: candidate, rawCode: rawCode)
    }

    public static func verifyPhoneticMatch(candidate: String, rawCode: String, hanziToCodes: [Character: Set<String>]) -> Bool {
        PhoneticValidator(hanziToCodes: hanziToCodes, lookup: nil).verifyMatch(candidate: candidate, rawCode: rawCode)
    }

    // MARK: - Learning, Feedback & Undo Mutations (Zero Main-Thread Disk I/O)

    public func recordSelection(rawCode: String, selectedText: String, timestamp: Int64? = nil) {
        guard let (key, text) = Self.normalizedPair(rawCode, selectedText) else { return }
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            let nowTs = timestamp ?? Int64(_nowProvider().timeIntervalSince1970)
            applyUserFreqSelectionLocked(rawCode: key, text: text, timestamp: nowTs, ops: &ops)
            maybeCompactDeltaLocked()
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        guard let (key, text) = Self.normalizedPair(rawCode, selectedText) else { return }
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            revertUserFreqSelectionLocked(rawCode: key, text: text, ops: &ops)
            if !ops.isEmpty {
                maybeCompactDeltaLocked()
                publishSnapshotLocked()
            }
        }
        persistence?.enqueue(ops)
    }

    /// Record a committed selection with implicit negative feedback, bigram/app-scope isolation,
    /// single-char anti-poisoning guards, and immediate sliding topic cache update.
    private struct FeedbackPlan {
        let key: String
        let chosen: String
        let appScope: String
        let prevToken: String
        let uniqueSkipped: [String]
        let isScopedShortEnAcronym: Bool
        let shouldUpdateUnconditioned: Bool
        let appMax: Double
        let appStep: Double
        let globalMax: Double
        let globalStep: Double
    }

    private func makeFeedbackPlan(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) -> FeedbackPlan? {
        guard let (key, chosen) = Self.normalizedPair(rawCode, chosenText) else { return nil }
        let uniqueSkipped = Self.deduplicatedSkipped(skippedTopTexts, excluding: chosen)
        let isScoped = Self.isAppScopedSelection(rawCode: key, text: chosen, skippedTexts: uniqueSkipped, appPrior: appPrior)
        let isSingle = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingle = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let appMax = isTwoCharSingle ? min(config.maxPositiveMargin, Self.maxTwoCharSingleUnconditionedAppMargin)
            : (isSingle ? min(config.maxPositiveMargin, Self.maxSingleCharUnconditionedAppMargin) : config.maxPositiveMargin)
        let appStep = isTwoCharSingle
            ? min(config.positiveStepEta, 0.25)
            : (isScoped && !uniqueSkipped.isEmpty ? min(appMax, config.positiveStepEta * 1.5) : config.positiveStepEta)
        let globalMax = isTwoCharSingle ? min(config.maxGlobalPositiveMargin, Self.maxTwoCharSingleUnconditionedGlobalMargin)
            : (isSingle ? min(config.maxGlobalPositiveMargin, Self.maxSingleCharUnconditionedGlobalMargin) : config.maxGlobalPositiveMargin)
        let globalStep = isTwoCharSingle ? min(config.positiveStepEta, 0.20) : config.positiveStepEta
        return FeedbackPlan(
            key: key,
            chosen: chosen,
            appScope: Self.scopeKey(for: appPrior),
            prevToken: Self.extractPrevToken(from: precedingText),
            uniqueSkipped: uniqueSkipped,
            isScopedShortEnAcronym: isScoped,
            shouldUpdateUnconditioned: !isSingle || !uniqueSkipped.isEmpty,
            appMax: appMax,
            appStep: appStep,
            globalMax: globalMax,
            globalStep: globalStep
        )
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil
    ) {
        recordSelectionsWithFeedback(
            [
                SelectionFeedbackItem(
                    rawCode: rawCode,
                    chosenText: chosenText,
                    skippedTopTexts: skippedTopTexts,
                    precedingText: precedingText,
                    appPrior: appPrior
                )
            ],
            now: now
        )
    }

    /// Record a batch of committed selections under a single `mutationLock` acquisition and single snapshot publish.
    public func recordSelectionsWithFeedback(
        _ selections: [SelectionFeedbackItem],
        now: Date? = nil
    ) {
        guard !selections.isEmpty else { return }
        let plans = selections.compactMap {
            makeFeedbackPlan(
                rawCode: $0.rawCode,
                chosenText: $0.chosenText,
                skippedTopTexts: $0.skippedTopTexts,
                precedingText: $0.precedingText,
                appPrior: $0.appPrior
            )
        }
        guard !plans.isEmpty else { return }

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            let effectiveNow = now ?? _nowProvider()
            let nowTs = Int64(effectiveNow.timeIntervalSince1970)
            let topicTs = effectiveNow.timeIntervalSince1970
            for plan in plans {
                applyFeedbackPlanLocked(plan, nowTs: nowTs, topicTs: topicTs, ops: &ops)
            }
            maybeCompactDeltaLocked()
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    /// Roll back the most recent `recordSelectionWithFeedback` increment (e.g., immediate Backspace undo).
    public func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        revertSelectionsWithFeedback([
            SelectionFeedbackItem(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
        ])
    }

    /// Roll back a batch of committed selections under a single `mutationLock` acquisition and single snapshot publish.
    public func revertSelectionsWithFeedback(_ selections: [SelectionFeedbackItem]) {
        guard !selections.isEmpty else { return }
        let plans = selections.compactMap {
            makeFeedbackPlan(
                rawCode: $0.rawCode,
                chosenText: $0.chosenText,
                skippedTopTexts: $0.skippedTopTexts,
                precedingText: $0.precedingText,
                appPrior: $0.appPrior
            )
        }
        guard !plans.isEmpty else { return }

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            for plan in plans {
                revertFeedbackPlanLocked(plan, ops: &ops)
            }
            maybeCompactDeltaLocked()
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    /// Forget a user-learned word or explicitly demote a built-in / multi-segment composed candidate.
    /// Persists `(rawCode, text)` into `user_forgotten` so both single-entry lexicon lookups AND
    /// multi-segment DP combinations (`sess_17`) stay demoted across restarts until selected again.
    public func forgetSelection(
        rawCode: String,
        selectedText: String,
        isBuiltIn: Bool = false,
        appPrior: AppLanguagePrior? = nil,
        timestamp: Int64? = nil
    ) {
        guard let (key, text) = Self.normalizedPair(rawCode, selectedText) else { return }
        let targetScope = appPrior.map { Self.scopeKey(for: $0) }
        var ops: [SQLitePersistenceEngine.WriteOp] = []

        mutationLock.withLock {
            let nowTs = timestamp ?? Int64(_nowProvider().timeIntervalSince1970)
            removeUserPhraseInMemoryLocked(rawCode: key, text: text)

            if targetScope == nil {
                var freqBucket = currentFreqBucketLocked(for: key)
                if isBuiltIn {
                    let demoted = UserFreqRecord(count: -1, lastUsedTs: nowTs, category: UserMemoryCategory.classify(text))
                    freqBucket[text] = demoted
                    setFreqBucketLocked(freqBucket, for: key)
                    ops.append(.upsertUserFreq(rawCode: key, text: text, record: demoted))
                } else if freqBucket.removeValue(forKey: text) != nil {
                    setFreqBucketLocked(freqBucket, for: key)
                    ops.append(.deleteUserFreq(rawCode: key, text: text))
                }
                setForgottenLocked(nowTs, for: UserMemorySnapshot.ForgottenKey(rawCode: key, text: text))
                ops.append(.upsertForgotten(rawCode: key, text: text, forgottenTs: nowTs))
            }

            var marginBucket = currentMarginBucketLocked(for: key)
            let beforeCount = marginBucket.count
            var clearedNegativeKeys: [UserMemorySnapshot.MarginKey] = []
            if beforeCount > 0 {
                marginBucket = marginBucket.filter { entryKey, rec in
                    let scopeMatches = targetScope.map { entryKey.appScope == $0 } ?? true
                    guard scopeMatches else { return true }
                    if entryKey.text == text { return false }
                    // Also clear negative suppression margins on competing candidates for the same `rawCode`
                    // (e.g. `sess_17`: forgetting a wrongly selected phrase restores the skipped default).
                    if rec.margin < 0.0 {
                        clearedNegativeKeys.append(entryKey)
                        return false
                    }
                    return true
                }
                if marginBucket.count != beforeCount {
                    setMarginBucketLocked(marginBucket, for: key)
                }
            }

            if let targetScope {
                ops.append(.deleteMarginsByScopeCodeText(appScope: targetScope, rawCode: key, text: text))
            } else {
                ops.append(.deleteMarginsByCodeText(rawCode: key, text: text))
                for topicKey in Self.extractTopicTokens(from: text).map(\.key) {
                    if let removed = topicIndex.removeValue(forKey: topicKey) {
                        activeTopicCount = max(0, activeTopicCount - removed.count)
                    }
                }
            }
            for negKey in clearedNegativeKeys {
                ops.append(.deleteMargin(negKey))
            }
            maybeCompactDeltaLocked()
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    /// Delete or restore an entry across `user_freq`, `user_context_margin`, and `user_forgotten`.
    public func deleteEntry(rawCode: String, text: String) {
        guard let (key, target) = Self.normalizedPair(rawCode, text) else { return }
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            removeUserPhraseInMemoryLocked(rawCode: key, text: target)
            var freqBucket = currentFreqBucketLocked(for: key)
            if freqBucket.removeValue(forKey: target) != nil {
                setFreqBucketLocked(freqBucket, for: key)
            }
            setForgottenLocked(nil, for: UserMemorySnapshot.ForgottenKey(rawCode: key, text: target))
            var marginBucket = currentMarginBucketLocked(for: key)
            let beforeCount = marginBucket.count
            if beforeCount > 0 {
                marginBucket = marginBucket.filter { $0.key.text != target }
                if marginBucket.count != beforeCount {
                    setMarginBucketLocked(marginBucket, for: key)
                }
            }
            ops.append(contentsOf: [
                .deleteUserFreq(rawCode: key, text: target),
                .deleteForgotten(rawCode: key, text: target),
                .deleteMarginsByCodeText(rawCode: key, text: target),
            ])
            maybeCompactDeltaLocked()
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    public func observeTopicText(_ text: String, now: Date? = nil) {
        let extracted = Self.extractTopicTokens(from: text)
        guard !extracted.isEmpty else { return }
        mutationLock.withLock {
            let nowTs = (now ?? _nowProvider()).timeIntervalSince1970
            pruneExpiredTopicsLocked(nowTs: nowTs)
            for token in extracted { appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: nowTs) }
            publishSnapshotLocked()
        }
    }

    public func topicTokenCount(now: Date? = nil) -> Int {
        mutationLock.withLock {
            let nowTs = (now ?? _nowProvider()).timeIntervalSince1970
            let before = activeTopicCount
            pruneExpiredTopicsLocked(nowTs: nowTs)
            if activeTopicCount != before { publishSnapshotLocked() }
            return activeTopicCount
        }
    }

    public var hasUserMargins: Bool { snapshot().hasUserMargins }
    public func allUserFrequencyEntries() -> [UserMemoryFrequencyEntry] { snapshot().allUserFrequencyEntries() }
    public func snapshotMarginEntries() -> [UserMemoryMarginEntry] { snapshot().allMarginEntries() }

    public func clearAll() {
        mutationLock.withLock {
            baseLayer = UserMemoryBaseLayer()
            deltaLayer = UserMemoryDeltaLayer()
            rebuildCountersFromBaseLocked()
            topicIndex.removeAll()
            topicQueue.removeAll(); topicQueueHead = 0; activeTopicCount = 0
            publishSnapshotLocked()
        }
        persistence?.enqueue([.clearAll])
    }

    public func flushSync() { persistence?.flushSync() }

    public func reloadFromDB() {
        guard let persistence else { return }
        persistence.flushSync()
        applyLoadedData(persistence.loadAllSync())
    }

    /// Force delta compaction into a fresh immutable base layer (internal helper for deterministic tests).
    internal func compactDeltaNow() {
        mutationLock.withLock {
            compactDeltaLocked()
            publishSnapshotLocked()
        }
    }

    // MARK: - Private Storage, Compaction & Length-Mask Helpers (Must hold `mutationLock`)

    private struct BaseLayerStats {
        var freqCodeCount = 0
        var phraseCodeCount = 0
        var marginCodeCount = 0
        var forgottenCount = 0
        var userCodeLengthCounts = [Int](repeating: 0, count: 32)
        var marginCodeLengthCounts = [Int](repeating: 0, count: 32)
        var userCodeLengthMask: UInt32 = 0
        var marginCodeLengthMask: UInt32 = 0
    }

    private static func buildBaseLayer(
        from loaded: SQLitePersistenceEngine.LoadedData,
        validator: PhoneticValidator
    ) -> UserMemoryBaseLayer {
        var freq: [String: [String: UserFreqRecord]] = [:]
        freq.reserveCapacity(loaded.freq.count)
        for (code, map) in loaded.freq where !map.isEmpty {
            freq[code] = map
        }
        var marginsByCode: [String: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]] = [:]
        for (key, rec) in loaded.margins {
            marginsByCode[key.rawCode, default: [:]][key] = rec
        }
        let phrases = buildUserPhrases(from: freq, forgotten: loaded.forgotten, validator: validator)
        return UserMemoryBaseLayer(
            userFreqByCode: freq,
            userPhrasesByCode: phrases,
            marginsByCode: marginsByCode,
            forgottenTimestamps: loaded.forgotten
        )
    }

    private static func computeStats(from base: UserMemoryBaseLayer) -> BaseLayerStats {
        var stats = BaseLayerStats()
        stats.freqCodeCount = base.userFreqByCode.count
        stats.phraseCodeCount = base.userPhrasesByCode.count
        stats.marginCodeCount = base.marginsByCode.count
        stats.forgottenCount = base.forgottenTimestamps.count

        for code in base.userFreqByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for code in base.userPhrasesByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for k in base.forgottenTimestamps.keys {
            let b = min(k.rawCode.utf8.count, 31)
            if stats.userCodeLengthCounts[b] == 0 { stats.userCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.userCodeLengthCounts[b] += 1
        }
        for code in base.marginsByCode.keys {
            let b = min(code.utf8.count, 31)
            if stats.marginCodeLengthCounts[b] == 0 { stats.marginCodeLengthMask |= (1 &<< UInt32(b)) }
            stats.marginCodeLengthCounts[b] += 1
        }
        return stats
    }

    private func rebuildCountersFromBaseLocked() {
        let stats = Self.computeStats(from: baseLayer)
        freqCodeCount = stats.freqCodeCount
        phraseCodeCount = stats.phraseCodeCount
        marginCodeCount = stats.marginCodeCount
        forgottenCount = stats.forgottenCount
        userCodeLengthCounts = stats.userCodeLengthCounts
        marginCodeLengthCounts = stats.marginCodeLengthCounts
        userCodeLengthMask = stats.userCodeLengthMask
        marginCodeLengthMask = stats.marginCodeLengthMask
    }

    @inline(__always)
    private func incrementUserCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        if userCodeLengthCounts[b] == 0 { userCodeLengthMask |= (1 &<< UInt32(b)) }
        userCodeLengthCounts[b] += 1
    }

    @inline(__always)
    private func decrementUserCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        let next = max(0, userCodeLengthCounts[b] - 1)
        userCodeLengthCounts[b] = next
        if next == 0 { userCodeLengthMask &= ~(1 &<< UInt32(b)) }
    }

    @inline(__always)
    private func incrementMarginCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        if marginCodeLengthCounts[b] == 0 { marginCodeLengthMask |= (1 &<< UInt32(b)) }
        marginCodeLengthCounts[b] += 1
    }

    @inline(__always)
    private func decrementMarginCodeLengthLocked(_ code: String) {
        let b = min(code.utf8.count, 31)
        let next = max(0, marginCodeLengthCounts[b] - 1)
        marginCodeLengthCounts[b] = next
        if next == 0 { marginCodeLengthMask &= ~(1 &<< UInt32(b)) }
    }

    private func currentFreqBucketLocked(for rawCode: String) -> [String: UserFreqRecord] {
        switch deltaLayer.freqByCode[rawCode] {
        case .value(let map): return map
        case .tombstone: return [:]
        case nil: return baseLayer.userFreqByCode[rawCode] ?? [:]
        }
    }

    private func setFreqBucketLocked(_ map: [String: UserFreqRecord], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.freqByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.userFreqByCode[rawCode] != nil
        }
        let isPresent = !map.isEmpty
        if isPresent {
            deltaLayer.freqByCode[rawCode] = .value(map)
        } else if baseLayer.userFreqByCode[rawCode] != nil {
            deltaLayer.freqByCode[rawCode] = .tombstone
        } else {
            deltaLayer.freqByCode.removeValue(forKey: rawCode)
        }
        if !wasPresent && isPresent {
            freqCodeCount += 1
            incrementUserCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            freqCodeCount = max(0, freqCodeCount - 1)
            decrementUserCodeLengthLocked(rawCode)
        }
    }

    private func currentPhraseBucketLocked(for rawCode: String) -> [LexiconEntry] {
        switch deltaLayer.phrasesByCode[rawCode] {
        case .value(let list): return list
        case .tombstone: return []
        case nil: return baseLayer.userPhrasesByCode[rawCode] ?? []
        }
    }

    private func setPhraseBucketLocked(_ list: [LexiconEntry], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.phrasesByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.userPhrasesByCode[rawCode] != nil
        }
        let isPresent = !list.isEmpty
        if isPresent {
            deltaLayer.phrasesByCode[rawCode] = .value(list)
        } else if baseLayer.userPhrasesByCode[rawCode] != nil {
            deltaLayer.phrasesByCode[rawCode] = .tombstone
        } else {
            deltaLayer.phrasesByCode.removeValue(forKey: rawCode)
        }
        if !wasPresent && isPresent {
            phraseCodeCount += 1
            incrementUserCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            phraseCodeCount = max(0, phraseCodeCount - 1)
            decrementUserCodeLengthLocked(rawCode)
        }
    }

    private func currentMarginBucketLocked(for rawCode: String) -> [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] {
        switch deltaLayer.marginsByCode[rawCode] {
        case .value(let map): return map
        case .tombstone: return [:]
        case nil: return baseLayer.marginsByCode[rawCode] ?? [:]
        }
    }

    private func setMarginBucketLocked(_ map: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord], for rawCode: String) {
        let wasPresent: Bool = switch deltaLayer.marginsByCode[rawCode] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.marginsByCode[rawCode] != nil
        }
        let isPresent = !map.isEmpty
        if isPresent {
            deltaLayer.marginsByCode[rawCode] = .value(map)
        } else if baseLayer.marginsByCode[rawCode] != nil {
            deltaLayer.marginsByCode[rawCode] = .tombstone
        } else {
            deltaLayer.marginsByCode.removeValue(forKey: rawCode)
        }
        if !wasPresent && isPresent {
            marginCodeCount += 1
            incrementMarginCodeLengthLocked(rawCode)
        } else if wasPresent && !isPresent {
            marginCodeCount = max(0, marginCodeCount - 1)
            decrementMarginCodeLengthLocked(rawCode)
        }
    }

    @discardableResult
    private func setForgottenLocked(_ ts: Int64?, for key: UserMemorySnapshot.ForgottenKey) -> Bool {
        let wasPresent: Bool = switch deltaLayer.forgotten[key] {
        case .value: true
        case .tombstone: false
        case nil: baseLayer.forgottenTimestamps[key] != nil
        }
        let isPresent = (ts != nil)
        if let ts {
            deltaLayer.forgotten[key] = .value(ts)
        } else if baseLayer.forgottenTimestamps[key] != nil {
            deltaLayer.forgotten[key] = .tombstone
        } else {
            deltaLayer.forgotten.removeValue(forKey: key)
        }
        if !wasPresent && isPresent {
            forgottenCount += 1
            incrementUserCodeLengthLocked(key.rawCode)
        } else if wasPresent && !isPresent {
            forgottenCount = max(0, forgottenCount - 1)
            decrementUserCodeLengthLocked(key.rawCode)
        }
        return wasPresent
    }

    private func maybeCompactDeltaLocked() {
        if deltaLayer.dirtyKeyCount >= compactionThreshold {
            compactDeltaLocked()
        }
    }

    private func compactDeltaLocked() {
        guard !deltaLayer.isEmpty else { return }

        var nextFreq = baseLayer.userFreqByCode
        for (code, entry) in deltaLayer.freqByCode {
            switch entry {
            case .value(let map): nextFreq[code] = map
            case .tombstone: nextFreq.removeValue(forKey: code)
            }
        }

        var nextPhrases = baseLayer.userPhrasesByCode
        for (code, entry) in deltaLayer.phrasesByCode {
            switch entry {
            case .value(let list): nextPhrases[code] = list
            case .tombstone: nextPhrases.removeValue(forKey: code)
            }
        }

        var nextMargins = baseLayer.marginsByCode
        for (code, entry) in deltaLayer.marginsByCode {
            switch entry {
            case .value(let map): nextMargins[code] = map
            case .tombstone: nextMargins.removeValue(forKey: code)
            }
        }

        var nextForgotten = baseLayer.forgottenTimestamps
        for (key, entry) in deltaLayer.forgotten {
            switch entry {
            case .value(let ts): nextForgotten[key] = ts
            case .tombstone: nextForgotten.removeValue(forKey: key)
            }
        }

        baseLayer = UserMemoryBaseLayer(
            userFreqByCode: nextFreq,
            userPhrasesByCode: nextPhrases,
            marginsByCode: nextMargins,
            forgottenTimestamps: nextForgotten
        )
        deltaLayer = UserMemoryDeltaLayer()
    }

    // MARK: - Private Mutation Helpers (Must hold `mutationLock`)

    private func applyLoadedData(_ loaded: SQLitePersistenceEngine.LoadedData) {
        mutationLock.withLock {
            baseLayer = Self.buildBaseLayer(from: loaded, validator: phoneticValidator)
            deltaLayer = UserMemoryDeltaLayer()
            rebuildCountersFromBaseLocked()
            publishSnapshotLocked()
        }
    }

    private func publishSnapshotLocked() {
        snapshotVersion &+= 1
        let next = UserMemorySnapshot(
            version: snapshotVersion,
            config: config,
            base: baseLayer,
            delta: deltaLayer,
            hasUserMargins: marginCodeCount > 0,
            hasForgotten: forgottenCount > 0,
            hasUserFreqOrPhrases: freqCodeCount > 0 || phraseCodeCount > 0,
            userCodeLengthMask: userCodeLengthMask,
            marginCodeLengthMask: marginCodeLengthMask,
            topicIndex: topicIndex,
            activeTopicCount: activeTopicCount,
            phoneticValidator: phoneticValidator,
            nowProvider: _nowProvider
        )
        #if canImport(os)
        snapshotLock.withLock { $0 = next }
        #else
        snapshotFallbackLock.withLock { _snapshot = next }
        #endif
    }

    private func applyFeedbackPlanLocked(
        _ plan: FeedbackPlan,
        nowTs: Int64,
        topicTs: TimeInterval,
        ops: inout [SQLitePersistenceEngine.WriteOp]
    ) {
        if !plan.isScopedShortEnAcronym {
            applyUserFreqSelectionLocked(rawCode: plan.key, text: plan.chosen, timestamp: nowTs, ops: &ops)
        }
        if plan.shouldUpdateUnconditioned {
            let appKey = UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: "", rawCode: plan.key, text: plan.chosen)
            ops.append(.upsertMargin(appKey, applyMarginDeltaLocked(for: appKey, delta: plan.appStep, countDelta: 1, maxMargin: plan.appMax, nowTs: nowTs)))
        }
        if !plan.prevToken.isEmpty {
            let bigramKey = UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: plan.prevToken, rawCode: plan.key, text: plan.chosen)
            ops.append(.upsertMargin(bigramKey, applyMarginDeltaLocked(for: bigramKey, delta: config.positiveStepEta, countDelta: 1, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
        }
        if !plan.isScopedShortEnAcronym && plan.shouldUpdateUnconditioned {
            let globalKey = UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: plan.key, text: plan.chosen)
            ops.append(.upsertMargin(globalKey, applyMarginDeltaLocked(for: globalKey, delta: plan.globalStep, countDelta: 1, maxMargin: plan.globalMax, nowTs: nowTs)))
        }
        for skipped in plan.uniqueSkipped {
            if !Self.isTwoCharSingleChineseCode(rawCode: plan.key, text: skipped) {
                let skipAppKey = UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: "", rawCode: plan.key, text: skipped)
                ops.append(.upsertMargin(skipAppKey, applyMarginDeltaLocked(for: skipAppKey, delta: -config.negativeStepEta, countDelta: 0, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
            }
            if !plan.prevToken.isEmpty {
                let skipBigramKey = UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: plan.prevToken, rawCode: plan.key, text: skipped)
                ops.append(.upsertMargin(skipBigramKey, applyMarginDeltaLocked(for: skipBigramKey, delta: -config.negativeStepEta, countDelta: 0, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
            }
        }
        if !plan.isScopedShortEnAcronym {
            let topicTokens = Self.extractTopicTokens(from: plan.chosen)
            if !topicTokens.isEmpty {
                pruneExpiredTopicsLocked(nowTs: topicTs)
                for token in topicTokens { appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: topicTs) }
            }
        }
    }

    private func revertFeedbackPlanLocked(
        _ plan: FeedbackPlan,
        ops: inout [SQLitePersistenceEngine.WriteOp]
    ) {
        if !plan.isScopedShortEnAcronym { revertUserFreqSelectionLocked(rawCode: plan.key, text: plan.chosen, ops: &ops) }
        if plan.shouldUpdateUnconditioned {
            revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: "", rawCode: plan.key, text: plan.chosen), delta: -plan.appStep, countDelta: -1, ops: &ops)
        }
        if !plan.prevToken.isEmpty {
            revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: plan.prevToken, rawCode: plan.key, text: plan.chosen), delta: -config.positiveStepEta, countDelta: -1, ops: &ops)
        }
        if !plan.isScopedShortEnAcronym && plan.shouldUpdateUnconditioned {
            revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: plan.key, text: plan.chosen), delta: -plan.globalStep, countDelta: -1, ops: &ops)
        }
        for skipped in plan.uniqueSkipped {
            if !Self.isTwoCharSingleChineseCode(rawCode: plan.key, text: skipped) {
                revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: "", rawCode: plan.key, text: skipped), delta: config.negativeStepEta, countDelta: 0, ops: &ops)
            }
            if !plan.prevToken.isEmpty {
                revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: plan.appScope, prevToken: plan.prevToken, rawCode: plan.key, text: skipped), delta: config.negativeStepEta, countDelta: 0, ops: &ops)
            }
        }
        if !plan.isScopedShortEnAcronym {
            for token in Self.extractTopicTokens(from: plan.chosen) {
                removeLatestTopicTokenLocked(key: token.key)
            }
        }
    }

    private func applyUserFreqSelectionLocked(rawCode: String, text: String, timestamp: Int64, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        let category = UserMemoryCategory.classify(text)
        var bucket = currentFreqBucketLocked(for: rawCode)
        var rec = bucket[text] ?? UserFreqRecord(count: 0, lastUsedTs: 0, category: category)
        rec.count = (rec.count < 0) ? 1 : (rec.count + 1)
        rec.lastUsedTs = max(rec.lastUsedTs + 1, timestamp)
        rec.category = category
        bucket[text] = rec
        setFreqBucketLocked(bucket, for: rawCode)
        ops.append(.upsertUserFreq(rawCode: rawCode, text: text, record: rec))

        if setForgottenLocked(nil, for: UserMemorySnapshot.ForgottenKey(rawCode: rawCode, text: text)) {
            ops.append(.deleteForgotten(rawCode: rawCode, text: text))
        }
        upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
    }

    private func revertUserFreqSelectionLocked(rawCode: String, text: String, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        var bucket = currentFreqBucketLocked(for: rawCode)
        guard var rec = bucket[text], rec.count > 0 else { return }
        rec.count -= 1
        if rec.count <= 0 {
            bucket.removeValue(forKey: text)
            setFreqBucketLocked(bucket, for: rawCode)
            removeUserPhraseInMemoryLocked(rawCode: rawCode, text: text)
            ops.append(.deleteUserFreq(rawCode: rawCode, text: text))
        } else {
            bucket[text] = rec
            setFreqBucketLocked(bucket, for: rawCode)
            upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
            ops.append(.upsertUserFreq(rawCode: rawCode, text: text, record: rec))
        }
    }

    private func removeUserPhraseInMemoryLocked(rawCode: String, text: String) {
        var list = currentPhraseBucketLocked(for: rawCode)
        guard !list.isEmpty else { return }
        let before = list.count
        list.removeAll { $0.text == text }
        if list.count != before {
            setPhraseBucketLocked(list, for: rawCode)
        }
    }

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
              phoneticValidator.passesGuard(rawCode: rawCode, text: text) else { return }
        let entry = LexiconEntry(text: text, weight: Self.calibratedUserPhraseWeight(count: count, charCount: text.count), isEnglish: false)
        var list = currentPhraseBucketLocked(for: rawCode)
        if let idx = list.firstIndex(where: { $0.text == text }) { list[idx] = entry } else { list.append(entry) }
        setPhraseBucketLocked(list, for: rawCode)
    }

    private static func buildUserPhrases(
        from freq: [String: [String: UserFreqRecord]],
        forgotten: [UserMemorySnapshot.ForgottenKey: Int64],
        validator: PhoneticValidator
    ) -> [String: [LexiconEntry]] {
        var out: [String: [LexiconEntry]] = [:]
        for (rawCode, map) in freq {
            for (text, rec) in map where rec.count > 0 {
                guard forgotten[UserMemorySnapshot.ForgottenKey(rawCode: rawCode, text: text)] == nil,
                      isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
                      validator.passesGuard(rawCode: rawCode, text: text) else { continue }
                out[rawCode, default: []].append(LexiconEntry(text: text, weight: calibratedUserPhraseWeight(count: rec.count, charCount: text.count), isEnglish: false))
            }
        }
        return out
    }

    private func applyMarginDeltaLocked(for key: UserMemorySnapshot.MarginKey, delta: Double, countDelta: Int, maxMargin: Double, nowTs: Int64) -> UserMemorySnapshot.MarginRecord {
        var bucket = currentMarginBucketLocked(for: key.rawCode)
        var rec = bucket[key] ?? UserMemorySnapshot.MarginRecord(margin: 0.0, count: 0, lastUsedTs: 0)
        rec.margin = min(maxMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        rec.lastUsedTs = max(rec.lastUsedTs, nowTs)
        bucket[key] = rec
        setMarginBucketLocked(bucket, for: key.rawCode)
        return rec
    }

    private func revertMarginLocked(for key: UserMemorySnapshot.MarginKey, delta: Double, countDelta: Int, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        var bucket = currentMarginBucketLocked(for: key.rawCode)
        guard var rec = bucket[key] else { return }
        rec.margin = min(config.maxPositiveMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        if rec.count == 0 && abs(rec.margin) < 1e-6 {
            bucket.removeValue(forKey: key)
            setMarginBucketLocked(bucket, for: key.rawCode)
            ops.append(.deleteMargin(key))
        } else {
            bucket[key] = rec
            setMarginBucketLocked(bucket, for: key.rawCode)
            ops.append(.upsertMargin(key, rec))
        }
    }

    private func appendTopicTokenLocked(key: String, weight: Double, timestamp: TimeInterval) {
        let seq = nextTopicSeq
        nextTopicSeq &+= 1
        topicQueue.append(TopicQueueItem(seq: seq, key: key))
        topicIndex[key, default: []].append(UserMemorySnapshot.TopicHit(seq: seq, timestamp: timestamp, weight: weight))
        activeTopicCount += 1
        while activeTopicCount > config.cacheCapacity && topicQueueHead < topicQueue.count {
            let evicted = topicQueue[topicQueueHead]; topicQueueHead += 1
            removeTopicHitLocked(key: evicted.key, seq: evicted.seq)
        }
        compactTopicQueueIfNeededLocked()
    }

    private func removeTopicHitLocked(key: String, seq: UInt64) {
        guard var list = topicIndex[key] else { return }
        let before = list.count
        list.removeAll { $0.seq == seq }
        activeTopicCount = max(0, activeTopicCount - (before - list.count))
        topicIndex[key] = list.isEmpty ? nil : list
    }

    private func removeLatestTopicTokenLocked(key: String) {
        guard var list = topicIndex[key], !list.isEmpty else { return }
        list.removeLast()
        activeTopicCount = max(0, activeTopicCount - 1)
        topicIndex[key] = list.isEmpty ? nil : list
    }

    private func pruneExpiredTopicsLocked(nowTs: TimeInterval) {
        let cutoff = nowTs - config.cacheTauSeconds * 5.0
        while topicQueueHead < topicQueue.count {
            let head = topicQueue[topicQueueHead]
            guard let firstHit = topicIndex[head.key]?.first, firstHit.seq <= head.seq else {
                topicQueueHead += 1; continue
            }
            if firstHit.timestamp < cutoff {
                topicQueueHead += 1
                removeTopicHitLocked(key: head.key, seq: head.seq)
            } else { break }
        }
        compactTopicQueueIfNeededLocked()
    }

    private func compactTopicQueueIfNeededLocked() {
        if topicQueueHead > 256 && topicQueueHead * 2 >= topicQueue.count {
            topicQueue.removeFirst(topicQueueHead)
            topicQueueHead = 0
        }
    }
}
