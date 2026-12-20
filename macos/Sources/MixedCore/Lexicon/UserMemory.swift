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
    private var userFreqByCode: [String: [String: UserFreqRecord]] = [:]
    private var userPhrasesByCode: [String: [LexiconEntry]] = [:]
    private var userPhraseCodesByPrefix: [String: [String]] = [:]
    private var margins: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] = [:]
    private var marginRawCodes: Set<String> = []
    private var forgottenTimestamps: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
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
        self._nowProvider = nowProvider
        let validator = PhoneticValidator(hanziToCodes: hanziToCodes, lookup: phoneticLookup)
        self.phoneticValidator = validator

        let engine = sqliteURL.flatMap { SQLitePersistenceEngine(url: $0) }
        self.persistence = engine

        let loaded = engine?.loadAllSync() ?? SQLitePersistenceEngine.LoadedData()
        self.userFreqByCode = loaded.freq
        self.margins = loaded.margins
        self.marginRawCodes = Set(loaded.margins.keys.map(\.rawCode))
        self.forgottenTimestamps = loaded.forgotten
        self.userPhrasesByCode = Self.buildUserPhrases(from: loaded.freq, forgotten: loaded.forgotten, validator: validator)
        self.userPhraseCodesByPrefix = UserMemorySnapshot.buildUserPhraseCodesByPrefix(from: userPhrasesByCode)

        let snap = UserMemorySnapshot(
            version: 1,
            config: config,
            userFreqByCode: userFreqByCode,
            userPhrasesByCode: userPhrasesByCode,
            userPhraseCodesByPrefix: userPhraseCodesByPrefix,
            margins: margins,
            marginRawCodes: marginRawCodes,
            forgottenTimestamps: forgottenTimestamps,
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
            userPhrasesByCode = Self.buildUserPhrases(from: userFreqByCode, forgotten: forgottenTimestamps, validator: phoneticValidator)
            userPhraseCodesByPrefix = UserMemorySnapshot.buildUserPhraseCodesByPrefix(from: userPhrasesByCode)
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
            publishSnapshotLocked()
        }
        persistence?.enqueue(ops)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        guard let (key, text) = Self.normalizedPair(rawCode, selectedText) else { return }
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            revertUserFreqSelectionLocked(rawCode: key, text: text, ops: &ops)
            if !ops.isEmpty { publishSnapshotLocked() }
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
        guard let plan = makeFeedbackPlan(
            rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts,
            precedingText: precedingText, appPrior: appPrior
        ) else { return }

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            let effectiveNow = now ?? _nowProvider()
            let nowTs = Int64(effectiveNow.timeIntervalSince1970)
            let topicTs = effectiveNow.timeIntervalSince1970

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
        guard let plan = makeFeedbackPlan(
            rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts,
            precedingText: precedingText, appPrior: appPrior
        ) else { return }

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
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
                if isBuiltIn {
                    let demoted = UserFreqRecord(count: -1, lastUsedTs: nowTs, category: UserMemoryCategory.classify(text))
                    userFreqByCode[key, default: [:]][text] = demoted
                    ops.append(.upsertUserFreq(rawCode: key, text: text, record: demoted))
                } else if userFreqByCode[key]?.removeValue(forKey: text) != nil {
                    if userFreqByCode[key]?.isEmpty == true { userFreqByCode.removeValue(forKey: key) }
                    ops.append(.deleteUserFreq(rawCode: key, text: text))
                }
                forgottenTimestamps[UserMemorySnapshot.ForgottenKey(rawCode: key, text: text)] = nowTs
                ops.append(.upsertForgotten(rawCode: key, text: text, forgottenTs: nowTs))
            }

            let beforeCount = margins.count
            var clearedNegativeKeys: [UserMemorySnapshot.MarginKey] = []
            margins = margins.filter { entryKey, rec in
                guard entryKey.rawCode == key else { return true }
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
            if margins.count != beforeCount { marginRawCodes = Set(margins.keys.map(\.rawCode)) }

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
            if userFreqByCode[key]?.removeValue(forKey: target) != nil, userFreqByCode[key]?.isEmpty == true {
                userFreqByCode.removeValue(forKey: key)
            }
            forgottenTimestamps.removeValue(forKey: UserMemorySnapshot.ForgottenKey(rawCode: key, text: target))
            let beforeCount = margins.count
            margins = margins.filter { !($0.key.rawCode == key && $0.key.text == target) }
            if margins.count != beforeCount { marginRawCodes = Set(margins.keys.map(\.rawCode)) }
            ops.append(contentsOf: [
                .deleteUserFreq(rawCode: key, text: target),
                .deleteForgotten(rawCode: key, text: target),
                .deleteMarginsByCodeText(rawCode: key, text: target),
            ])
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
            userFreqByCode.removeAll(); userPhrasesByCode.removeAll(); userPhraseCodesByPrefix.removeAll()
            margins.removeAll(); marginRawCodes.removeAll()
            forgottenTimestamps.removeAll(); topicIndex.removeAll()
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

    // MARK: - Private Mutation Helpers (Must hold `mutationLock`)

    private func applyLoadedData(_ loaded: SQLitePersistenceEngine.LoadedData) {
        mutationLock.withLock {
            userFreqByCode = loaded.freq
            margins = loaded.margins
            marginRawCodes = Set(loaded.margins.keys.map(\.rawCode))
            forgottenTimestamps = loaded.forgotten
            userPhrasesByCode = Self.buildUserPhrases(from: loaded.freq, forgotten: loaded.forgotten, validator: phoneticValidator)
            userPhraseCodesByPrefix = UserMemorySnapshot.buildUserPhraseCodesByPrefix(from: userPhrasesByCode)
            publishSnapshotLocked()
        }
    }

    private func publishSnapshotLocked() {
        snapshotVersion &+= 1
        let next = UserMemorySnapshot(
            version: snapshotVersion,
            config: config,
            userFreqByCode: userFreqByCode,
            userPhrasesByCode: userPhrasesByCode,
            userPhraseCodesByPrefix: userPhraseCodesByPrefix,
            margins: margins,
            marginRawCodes: marginRawCodes,
            forgottenTimestamps: forgottenTimestamps,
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

    private func applyUserFreqSelectionLocked(rawCode: String, text: String, timestamp: Int64, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        let category = UserMemoryCategory.classify(text)
        var rec = userFreqByCode[rawCode]?[text] ?? UserFreqRecord(count: 0, lastUsedTs: 0, category: category)
        rec.count = (rec.count < 0) ? 1 : (rec.count + 1)
        rec.lastUsedTs = max(rec.lastUsedTs + 1, timestamp)
        rec.category = category
        userFreqByCode[rawCode, default: [:]][text] = rec
        ops.append(.upsertUserFreq(rawCode: rawCode, text: text, record: rec))

        if forgottenTimestamps.removeValue(forKey: UserMemorySnapshot.ForgottenKey(rawCode: rawCode, text: text)) != nil {
            ops.append(.deleteForgotten(rawCode: rawCode, text: text))
        }
        upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
    }

    private func revertUserFreqSelectionLocked(rawCode: String, text: String, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        guard var rec = userFreqByCode[rawCode]?[text], rec.count > 0 else { return }
        rec.count -= 1
        if rec.count <= 0 {
            userFreqByCode[rawCode]?.removeValue(forKey: text)
            if userFreqByCode[rawCode]?.isEmpty == true { userFreqByCode.removeValue(forKey: rawCode) }
            removeUserPhraseInMemoryLocked(rawCode: rawCode, text: text)
            ops.append(.deleteUserFreq(rawCode: rawCode, text: text))
        } else {
            userFreqByCode[rawCode]?[text] = rec
            upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
            ops.append(.upsertUserFreq(rawCode: rawCode, text: text, record: rec))
        }
    }

    private func removeUserPhraseInMemoryLocked(rawCode: String, text: String) {
        guard var list = userPhrasesByCode[rawCode] else { return }
        list.removeAll { $0.text == text }
        if list.isEmpty {
            userPhrasesByCode.removeValue(forKey: rawCode)
            if rawCode.count >= 2 {
                let prefix = String(rawCode.dropLast())
                if var codes = userPhraseCodesByPrefix[prefix] {
                    codes.removeAll { $0 == rawCode }
                    userPhraseCodesByPrefix[prefix] = codes.isEmpty ? nil : codes
                }
            }
        } else {
            userPhrasesByCode[rawCode] = list
        }
    }

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
              phoneticValidator.passesGuard(rawCode: rawCode, text: text) else { return }
        let entry = LexiconEntry(text: text, weight: Self.calibratedUserPhraseWeight(count: count, charCount: text.count), isEnglish: false)
        let isNewCode: Bool
        if var list = userPhrasesByCode[rawCode] {
            isNewCode = false
            if let idx = list.firstIndex(where: { $0.text == text }) { list[idx] = entry } else { list.append(entry) }
            userPhrasesByCode[rawCode] = list
        } else {
            isNewCode = true
            userPhrasesByCode[rawCode] = [entry]
        }
        if isNewCode && rawCode.count >= 2 {
            let prefix = String(rawCode.dropLast())
            var codes = userPhraseCodesByPrefix[prefix] ?? []
            if !codes.contains(rawCode) {
                codes.append(rawCode)
                userPhraseCodesByPrefix[prefix] = codes
            }
        }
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
        var rec = margins[key] ?? UserMemorySnapshot.MarginRecord(margin: 0.0, count: 0, lastUsedTs: 0)
        rec.margin = min(maxMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        rec.lastUsedTs = max(rec.lastUsedTs, nowTs)
        margins[key] = rec
        marginRawCodes.insert(key.rawCode)
        return rec
    }

    private func revertMarginLocked(for key: UserMemorySnapshot.MarginKey, delta: Double, countDelta: Int, ops: inout [SQLitePersistenceEngine.WriteOp]) {
        guard var rec = margins[key] else { return }
        rec.margin = min(config.maxPositiveMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        if rec.count == 0 && abs(rec.margin) < 1e-6 {
            margins.removeValue(forKey: key)
            if !margins.keys.contains(where: { $0.rawCode == key.rawCode }) { marginRawCodes.remove(key.rawCode) }
            ops.append(.deleteMargin(key))
        } else {
            margins[key] = rec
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
