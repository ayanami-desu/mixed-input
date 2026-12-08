import Foundation
#if canImport(os)
import os
#endif
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Category & Value Types

/// Fine-grained category stored as `INTEGER` in `user_freq.category` so `PersonalLexiconQuery`
/// can filter and aggregate in pure SQL without SQLite C-callback UDFs.
public enum UserMemoryCategory: Int32, Sendable, CaseIterable, Codable {
    case chinesePhrase = 0
    case englishWord = 1
    case mixed = 2
    case singleChar = 3

    public static func classify(_ text: String) -> UserMemoryCategory {
        var hasCJK = false
        var hasASCII = false
        var charCount = 0
        for ch in text {
            charCount += 1
            if MixedTextFormatter.isCJK(ch) {
                hasCJK = true
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                hasASCII = true
            }
            if hasCJK && hasASCII {
                return .mixed
            }
        }
        if hasCJK {
            return charCount == 1 ? .singleChar : .chinesePhrase
        }
        if hasASCII {
            return .englishWord
        }
        return charCount == 1 ? .singleChar : .chinesePhrase
    }

    public var languageCategory: UserWordLanguageCategory {
        switch self {
        case .chinesePhrase, .singleChar:
            return .chinese
        case .englishWord:
            return .english
        case .mixed:
            return .mixed
        }
    }
}

public struct UserFreqRecord: Sendable, Equatable {
    public var count: Int
    public var lastUsedTs: Int64
    public var category: UserMemoryCategory

    public init(count: Int, lastUsedTs: Int64, category: UserMemoryCategory) {
        self.count = count
        self.lastUsedTs = lastUsedTs
        self.category = category
    }
}

public struct UserMemoryForgottenEntry: Sendable, Equatable {
    public let rawCode: String
    public let text: String
    public let forgottenTs: Int64

    public init(rawCode: String, text: String, forgottenTs: Int64) {
        self.rawCode = rawCode
        self.text = text
        self.forgottenTs = forgottenTs
    }
}

public struct UserMemoryMigrationResult: Sendable, Equatable {
    public let migratedFreqRows: Int
    public let migratedMarginRows: Int
    public let skippedBecauseNotEmpty: Bool
    public let legacyNotFound: Bool

    public init(
        migratedFreqRows: Int,
        migratedMarginRows: Int,
        skippedBecauseNotEmpty: Bool = false,
        legacyNotFound: Bool = false
    ) {
        self.migratedFreqRows = migratedFreqRows
        self.migratedMarginRows = migratedMarginRows
        self.skippedBecauseNotEmpty = skippedBecauseNotEmpty
        self.legacyNotFound = legacyNotFound
    }
}

// MARK: - Immutable Read Snapshot

/// Immutable point-in-time snapshot of all dynamic user memory (`user_freq`, `userPhraseMemory`,
/// `user_context_margin`, `user_forgotten`, and sliding topic cache).
///
/// `MixedLatticeDecoder` grabs one snapshot reference per keystroke via `userMemory.snapshot()`
/// and performs ZERO locks across the entire lattice + rerank pass.
public final class UserMemorySnapshot: @unchecked Sendable {
    public struct MarginKey: Hashable, Sendable {
        public let appScope: String
        public let prevToken: String
        public let rawCode: String
        public let text: String

        public init(appScope: String, prevToken: String, rawCode: String, text: String) {
            self.appScope = appScope
            self.prevToken = prevToken
            self.rawCode = rawCode
            self.text = text
        }
    }

    public struct MarginRecord: Sendable, Equatable {
        public var margin: Double
        public var count: Int
        public var lastUsedTs: Int64

        public init(margin: Double, count: Int, lastUsedTs: Int64) {
            self.margin = margin
            self.count = count
            self.lastUsedTs = lastUsedTs
        }
    }

    public struct ForgottenKey: Hashable, Sendable {
        public let rawCode: String
        public let text: String

        public init(rawCode: String, text: String) {
            self.rawCode = rawCode
            self.text = text
        }
    }

    public struct TopicHit: Sendable, Equatable {
        public let seq: UInt64
        public let timestamp: TimeInterval
        public let weight: Double

        public init(seq: UInt64, timestamp: TimeInterval, weight: Double) {
            self.seq = seq
            self.timestamp = timestamp
            self.weight = weight
        }
    }

    public let config: UserMemory.Config
    public let marginRawCodes: Set<String>
    public let hasUserMargins: Bool
    public let hasActiveTopics: Bool
    public let activeTopicCount: Int

    fileprivate let userFreqByCode: [String: [String: UserFreqRecord]]
    fileprivate let userPhrasesByCode: [String: [LexiconEntry]]
    fileprivate let margins: [MarginKey: MarginRecord]
    fileprivate let forgottenTimestamps: [ForgottenKey: Int64]
    fileprivate let topicIndex: [String: [TopicHit]]
    fileprivate let phoneticValidator: UserMemory.PhoneticValidator
    fileprivate let nowProvider: @Sendable () -> Date

    public static let forgottenScorePenalty: Double = -18.0

    fileprivate init(
        config: UserMemory.Config,
        userFreqByCode: [String: [String: UserFreqRecord]],
        userPhrasesByCode: [String: [LexiconEntry]],
        margins: [MarginKey: MarginRecord],
        marginRawCodes: Set<String>,
        forgottenTimestamps: [ForgottenKey: Int64],
        topicIndex: [String: [TopicHit]],
        activeTopicCount: Int,
        phoneticValidator: UserMemory.PhoneticValidator,
        nowProvider: @escaping @Sendable () -> Date
    ) {
        self.config = config
        self.userFreqByCode = userFreqByCode
        self.userPhrasesByCode = userPhrasesByCode
        self.margins = margins
        self.marginRawCodes = marginRawCodes
        self.hasUserMargins = !margins.isEmpty
        self.forgottenTimestamps = forgottenTimestamps
        self.topicIndex = topicIndex
        self.activeTopicCount = activeTopicCount
        self.hasActiveTopics = activeTopicCount > 0 && !topicIndex.isEmpty
        self.phoneticValidator = phoneticValidator
        self.nowProvider = nowProvider
    }

    // MARK: Fast O(1) Lookup APIs (Zero Locks)

    public func userFreqBoost(rawCode: String, text: String) -> UserFreqRecord? {
        let key = rawCode.lowercased()
        return userFreqByCode[key]?[text]
    }

    public func userFreqBoosts(for rawCode: String) -> [String: UserFreqRecord] {
        userFreqByCode[rawCode.lowercased()] ?? [:]
    }

    public func userPhrases(for rawCode: String) -> [LexiconEntry] {
        let key = rawCode.lowercased()
        guard let phrases = userPhrasesByCode[key], !phrases.isEmpty else { return [] }
        if forgottenTimestamps.isEmpty { return phrases }
        return phrases.filter { !isForgottenNormalized(rawCode: key, text: $0.text) }
    }

    public func userPhrases(matchingPrefix spPrefix: String, exactCodeLength: Int) -> [LexiconEntry] {
        let lower = spPrefix.lowercased()
        guard lower.count >= 2,
              exactCodeLength == lower.count + 1,
              let lastScalar = lower.unicodeScalars.last,
              lastScalar.value >= 97 && lastScalar.value <= 122,
              let nextScalar = UnicodeScalar(lastScalar.value + 1) else {
            return []
        }
        let upper = String(lower.dropLast()) + String(nextScalar)
        var out: [LexiconEntry] = []
        for (code, entries) in userPhrasesByCode where code.count == exactCodeLength && code >= lower && code < upper {
            for entry in entries where !isForgottenNormalized(rawCode: code, text: entry.text) {
                out.append(entry)
            }
        }
        return out
    }

    /// Return the most recent explicitly selected Chinese candidate for `rawCode` when the user has
    /// actively chosen it over any competing English reading (e.g. `key` -> `可以`).
    public func preferredChineseUserSelection(for rawCode: String) -> (text: String, count: Int, lastUsedTs: Int64)? {
        let key = rawCode.lowercased()
        guard let boosts = userFreqByCode[key], !boosts.isEmpty else { return nil }

        var bestCN: (text: String, count: Int, lastUsedTs: Int64)?
        var bestNonCNTs: Int64 = -1
        for (text, rec) in boosts where rec.count > 0 {
            if isForgottenNormalized(rawCode: key, text: text) { continue }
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
        guard let cn = bestCN, bestNonCNTs <= cn.lastUsedTs else { return nil }
        return cn
    }

    public func isForgotten(rawCode: String, text: String) -> Bool {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !target.isEmpty else { return false }
        return isForgottenNormalized(rawCode: key, text: target)
    }

    public func forgottenPenalty(rawCode: String, text: String) -> Double {
        isForgotten(rawCode: rawCode, text: text) ? Self.forgottenScorePenalty : 0.0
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
        guard hasUserMargins else { return 0.0 }
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !target.isEmpty else { return 0.0 }
        if isForgottenNormalized(rawCode: key, text: target) { return 0.0 }
        guard marginRawCodes.contains(key) else { return 0.0 }

        let appScope = UserMemory.scopeKey(for: appPrior)
        let prevToken = UserMemory.extractPrevToken(from: precedingText)
        let nowTs = (now ?? nowProvider()).timeIntervalSince1970

        let appRec = bigramOnly
            ? nil
            : margins[MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: target)]
        let bigramRec = prevToken.isEmpty
            ? nil
            : margins[MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: target)]
        let globalRec = bigramOnly
            ? nil
            : margins[MarginKey(appScope: UserMemory.globalScope, prevToken: "", rawCode: key, text: target)]

        if appRec == nil && bigramRec == nil && globalRec == nil {
            return 0.0
        }

        var unconditionedBonus = 0.0
        if let appRec {
            unconditionedBonus += config.appScopeWeight * appRec.margin * recencyDecay(lastUsedTs: appRec.lastUsedTs, nowTs: nowTs)
        }
        if let globalRec {
            unconditionedBonus += config.globalScopeWeight * globalRec.margin * recencyDecay(lastUsedTs: globalRec.lastUsedTs, nowTs: nowTs)
        }
        if UserMemory.isTwoCharSingleChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(max(0.0, unconditionedBonus), UserMemory.maxTwoCharSingleUnconditionedCombinedBonus)
        } else if unconditionedBonus > 0.0 && UserMemory.isSingleCharChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(unconditionedBonus, UserMemory.maxSingleCharUnconditionedCombinedBonus)
        }

        var bonus = unconditionedBonus
        if let bigramRec {
            bonus += config.bigramScopeWeight * bigramRec.margin * recencyDecay(lastUsedTs: bigramRec.lastUsedTs, nowTs: nowTs)
        }
        return bonus
    }

    /// Compute smooth exponentially-decayed topic relevance bonus for a candidate and its segments.
    public func cacheBonus(
        forCandidateText text: String,
        segments: [DecodedSegment] = [],
        now: Date? = nil
    ) -> Double {
        guard hasActiveTopics else { return 0.0 }
        let queryKeys = UserMemory.extractCandidateQueryKeys(text: text, segments: segments)
        guard !queryKeys.isEmpty else { return 0.0 }

        let nowTs = (now ?? nowProvider()).timeIntervalSince1970
        let tau = config.cacheTauSeconds
        let maxAge = tau * 5.0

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
        return min(totalBonus, config.maxCacheBonus)
    }

    /// Apply user frequency boosts, learned user phrases, and forgotten/demoted penalties to a raw
    /// candidate list (preserving all single-char anti-poisoning and tie-breaking invariants).
    public func applyUserFreqBoosts(
        _ baseEntries: [LexiconEntry],
        rawCode: String,
        limit: Int,
        isSingleInitialKey: Bool = false
    ) -> [LexiconEntry] {
        guard limit > 0 else { return [] }
        let key = rawCode.lowercased()
        let boosts = userFreqByCode[key] ?? [:]
        let phrases = userPhrasesByCode[key] ?? []

        var results = baseEntries
        if !phrases.isEmpty {
            results.append(contentsOf: phrases)
        }
        if !boosts.isEmpty {
            let existingTexts = Set(results.map(\.text))
            for (text, rec) in boosts where rec.count > 0 && !existingTexts.contains(text) {
                if isSingleInitialKey {
                    if text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK) {
                        results.append(
                            LexiconEntry(
                                text: text,
                                weight: UserMemory.calibratedUserPhraseWeight(count: rec.count, charCount: 1),
                                isEnglish: false
                            )
                        )
                    }
                } else if UserMemory.isLearnableChineseEntry(rawCode: key, text: text),
                          phoneticValidator.passesGuard(rawCode: key, text: text) {
                    results.append(
                        LexiconEntry(
                            text: text,
                            weight: UserMemory.calibratedUserPhraseWeight(count: rec.count, charCount: text.count),
                            isEnglish: false
                        )
                    )
                }
            }
        }

        if results.isEmpty { return [] }

        let maxBaseWeight = results.map(\.weight).max() ?? 1.0
        let boostedTimestamps = results.compactMap { boosts[$0.text]?.lastUsedTs }.filter { $0 > 0 }
        let minTs = boostedTimestamps.min() ?? 0
        let maxTs = boostedTimestamps.max() ?? 0
        let tsSpan = Double(max(maxTs - minTs, 1))

        var bestByKey: [String: (entry: LexiconEntry, baseWeight: Double, isSingleCharCN: Bool, userCount: Int, lastUsedTs: Int64)] = [:]
        bestByKey.reserveCapacity(results.count)

        for entry in results {
            let dedupKey = entry.isEnglish ? entry.text.lowercased() : entry.text
            let rec = boosts[entry.text]
            let forgotten = isForgottenNormalized(rawCode: key, text: entry.text)
            let isSingleCharChinese = !entry.isEnglish
                && entry.text.count == 1
                && entry.text.allSatisfy(MixedTextFormatter.isCJK)

            let boostedWeight: Double
            let scoreOffset: Double
            if forgotten || (rec?.count ?? 0) < 0 {
                boostedWeight = 1.0
                scoreOffset = Self.forgottenScorePenalty
            } else if let rec, rec.count > 0 {
                let recencyNorm = (maxTs > minTs && rec.lastUsedTs >= minTs)
                    ? Double(rec.lastUsedTs - minTs) / tsSpan
                    : 0.0
                if isSingleCharChinese && isSingleInitialKey {
                    let countBoost = 0.015 * Double(min(rec.count, 8))
                    let recencyFactor = 1.0 + 0.12 * recencyNorm
                    let targetWeight = maxBaseWeight * (1.06 + countBoost) * recencyFactor
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                } else if isSingleCharChinese {
                    let logCount = log(1.0 + Double(min(rec.count, 32)))
                    let countScale = 1.0 + 0.28 * logCount
                    let recencyFactor = 1.0 + 0.06 * recencyNorm
                    let targetWeight = entry.weight * countScale * recencyFactor
                    let dynamicCap = maxBaseWeight * (1.04 + 0.012 * Double(min(rec.count, 20))) * (1.0 + 0.03 * recencyNorm)
                    boostedWeight = min(max(entry.weight, targetWeight), min(dynamicCap, 900_000_000.0))
                } else {
                    let recencyFactor = 1.0 + 0.08 * recencyNorm
                    let targetWeight = maxBaseWeight * (1.35 + 0.55 * Double(min(rec.count, 15))) * recencyFactor
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                }
                scoreOffset = 0.0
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
            let tuple = (
                entry: boosted,
                baseWeight: entry.weight,
                isSingleCharCN: isSingleCharChinese,
                userCount: forgotten ? -1 : (rec?.count ?? 0),
                lastUsedTs: rec?.lastUsedTs ?? 0
            )
            if let existing = bestByKey[dedupKey] {
                if existing.entry.score > tuple.entry.score { continue }
                if existing.entry.score == tuple.entry.score && existing.lastUsedTs >= tuple.lastUsedTs { continue }
            }
            bestByKey[dedupKey] = tuple
        }

        return bestByKey.values
            .sorted { lhs, rhs in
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
                if lhs.entry.score != rhs.entry.score { return lhs.entry.score > rhs.entry.score }
                return lhs.entry.text < rhs.entry.text
            }
            .prefix(limit)
            .map(\.entry)
    }

    // MARK: Inspection Helpers

    public func allUserFrequencyEntries() -> [LexiconStore.UserFrequencySnapshotEntry] {
        var out: [LexiconStore.UserFrequencySnapshotEntry] = []
        for (code, map) in userFreqByCode {
            for (text, rec) in map {
                out.append(LexiconStore.UserFrequencySnapshotEntry(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs))
            }
        }
        out.sort {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if $0.count != $1.count { return $0.count > $1.count }
            return $0.rawCode < $1.rawCode
        }
        return out
    }

    public func allUserWordRecords() -> [UserWordRecord] {
        var out: [UserWordRecord] = []
        for (code, map) in userFreqByCode {
            for (text, rec) in map {
                out.append(
                    UserWordRecord(
                        rawCode: code,
                        text: text,
                        count: rec.count,
                        lastUsedTs: rec.lastUsedTs,
                        category: rec.category.languageCategory
                    )
                )
            }
        }
        return out
    }

    public func allMarginEntries() -> [AdaptiveMemorySnapshotEntry] {
        var out: [AdaptiveMemorySnapshotEntry] = []
        out.reserveCapacity(margins.count)
        for (key, rec) in margins {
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
        out.sort { lhs, rhs in
            if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
            if abs(lhs.margin) != abs(rhs.margin) { return abs(lhs.margin) > abs(rhs.margin) }
            if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
            if lhs.appScope != rhs.appScope { return lhs.appScope < rhs.appScope }
            return lhs.text < rhs.text
        }
        return out
    }

    public func allForgottenEntries() -> [UserMemoryForgottenEntry] {
        forgottenTimestamps.map { UserMemoryForgottenEntry(rawCode: $0.key.rawCode, text: $0.key.text, forgottenTs: $0.value) }
            .sorted {
                if $0.forgottenTs != $1.forgottenTs { return $0.forgottenTs > $1.forgottenTs }
                if $0.rawCode != $1.rawCode { return $0.rawCode < $1.rawCode }
                return $0.text < $1.text
            }
    }

    // MARK: Private Helpers

    @inline(__always)
    private func isForgottenNormalized(rawCode: String, text: String) -> Bool {
        if forgottenTimestamps[ForgottenKey(rawCode: rawCode, text: text)] != nil {
            return true
        }
        if let rec = userFreqByCode[rawCode]?[text], rec.count < 0 {
            return true
        }
        return false
    }

    @inline(__always)
    private func recencyDecay(lastUsedTs: Int64, nowTs: TimeInterval) -> Double {
        let dt = max(0.0, nowTs - Double(lastUsedTs))
        return exp(-dt / config.marginHalfLifeSeconds)
    }
}

// MARK: - Unified UserMemory Store

/// Unified dynamic personal memory store consolidating:
/// - `user_freq` + `userPhraseMemory` (with phonetic anti-contamination guard)
/// - `user_context_margin` (app-scoped + bigram + bounded global margins, single-char anti-poisoning)
/// - `user_forgotten` (persistent demotion for both single entries and multi-segment DP combinations)
/// - Sliding topic cache LM (`CacheLM`)
///
/// Backed by a single WAL-mode `user.sqlite` connection with precompiled `sqlite3_stmt`s executed on
/// a background serial `DispatchQueue` in batched transactions (zero main-thread disk I/O), and exposed
/// to decoders via lock-free-fast immutable `UserMemorySnapshot` references.
public final class UserMemory: @unchecked Sendable {
    public typealias PhoneticCodeLookup = @Sendable (Character) -> Set<String>?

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

    struct PhoneticValidator: @unchecked Sendable {
        let hanziToCodes: [Character: Set<String>]
        let lookup: PhoneticCodeLookup?

        private static let forbiddenPunct: Set<Character> = [
            "，", "。", "！", "？", "；", "：", "、", "“", "”", "‘", "’", "（", "）",
        ]

        func codes(for ch: Character) -> Set<String>? {
            if let lookup, let found = lookup(ch), !found.isEmpty {
                return found
            }
            if let mapped = hanziToCodes[ch], !mapped.isEmpty {
                return mapped
            }
            return nil
        }

        func verifyMatch(candidate: String, rawCode: String) -> Bool {
            guard !candidate.isEmpty else { return false }
            if candidate.contains(where: { Self.forbiddenPunct.contains($0) }) {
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
                    guard let validCodes = codes(for: ch), !validCodes.isEmpty else {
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

        func passesGuard(rawCode: String, text: String) -> Bool {
            if lookup == nil && hanziToCodes.isEmpty {
                return true
            }
            for ch in text where MixedTextFormatter.isCJK(ch) {
                if codes(for: ch) == nil {
                    return true
                }
            }
            return verifyMatch(candidate: text, rawCode: rawCode)
        }
    }

    public static let globalScope = "global"

    fileprivate static let maxSingleCharUnconditionedAppMargin = 1.0
    fileprivate static let maxSingleCharUnconditionedGlobalMargin = 0.8
    fileprivate static let maxSingleCharUnconditionedCombinedBonus = 1.2
    fileprivate static let maxTwoCharSingleUnconditionedAppMargin = 0.30
    fileprivate static let maxTwoCharSingleUnconditionedGlobalMargin = 0.20
    fileprivate static let maxTwoCharSingleUnconditionedCombinedBonus = 0.35

    private struct TopicQueueItem {
        let seq: UInt64
        let key: String
    }

    public let config: Config
    public let sqliteURL: URL?

    // Protects only the current immutable snapshot reference for lock-free-fast keystroke reads.
    #if canImport(os)
    private let snapshotLock: OSAllocatedUnfairLock<UserMemorySnapshot>
    #else
    private let snapshotFallbackLock = NSLock()
    private var _snapshot: UserMemorySnapshot
    #endif

    // Serializes in-memory mutations before publishing a fresh immutable snapshot.
    private let mutationLock = NSLock()

    // Mutable backing state (only accessed under `mutationLock`).
    private var userFreqByCode: [String: [String: UserFreqRecord]] = [:]
    private var userPhrasesByCode: [String: [LexiconEntry]] = [:]
    private var margins: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] = [:]
    private var marginRawCodes: Set<String> = []
    private var forgottenTimestamps: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
    private var topicIndex: [String: [UserMemorySnapshot.TopicHit]] = [:]
    private var topicQueue: [TopicQueueItem] = []
    private var topicQueueHead: Int = 0
    private var activeTopicCount: Int = 0
    private var nextTopicSeq: UInt64 = 1
    private var phoneticValidator: PhoneticValidator
    private var _nowProvider: @Sendable () -> Date

    // Background persistence engine (nil when purely in-memory).
    private let persistence: SQLitePersistenceEngine?

    public var nowProvider: @Sendable () -> Date {
        get {
            mutationLock.lock()
            defer { mutationLock.unlock() }
            return _nowProvider
        }
        set {
            mutationLock.lock()
            _nowProvider = newValue
            publishSnapshotLocked()
            mutationLock.unlock()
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

        let initialFreq: [String: [String: UserFreqRecord]]
        let initialMargins: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord]
        let initialForgotten: [UserMemorySnapshot.ForgottenKey: Int64]
        if let engine {
            let loaded = engine.loadAllSync()
            initialFreq = loaded.freq
            initialMargins = loaded.margins
            initialForgotten = loaded.forgotten
        } else {
            initialFreq = [:]
            initialMargins = [:]
            initialForgotten = [:]
        }

        self.userFreqByCode = initialFreq
        self.margins = initialMargins
        self.marginRawCodes = Set(initialMargins.keys.map(\.rawCode))
        self.forgottenTimestamps = initialForgotten
        self.userPhrasesByCode = Self.buildUserPhrases(
            from: initialFreq,
            forgotten: initialForgotten,
            validator: validator
        )

        let snap = UserMemorySnapshot(
            config: config,
            userFreqByCode: self.userFreqByCode,
            userPhrasesByCode: self.userPhrasesByCode,
            margins: self.margins,
            marginRawCodes: self.marginRawCodes,
            forgottenTimestamps: self.forgottenTimestamps,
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
        snapshotFallbackLock.lock()
        let snap = _snapshot
        snapshotFallbackLock.unlock()
        return snap
        #endif
    }

    // MARK: - Phonetic Validator Configuration

    public func setPhoneticMap(_ map: [Character: Set<String>]) {
        mutationLock.lock()
        phoneticValidator = PhoneticValidator(hanziToCodes: map, lookup: phoneticValidator.lookup)
        userPhrasesByCode = Self.buildUserPhrases(
            from: userFreqByCode,
            forgotten: forgottenTimestamps,
            validator: phoneticValidator
        )
        publishSnapshotLocked()
        mutationLock.unlock()
    }

    public func setPhoneticLookup(_ lookup: PhoneticCodeLookup?) {
        mutationLock.lock()
        phoneticValidator = PhoneticValidator(hanziToCodes: phoneticValidator.hanziToCodes, lookup: lookup)
        userPhrasesByCode = Self.buildUserPhrases(
            from: userFreqByCode,
            forgotten: forgottenTimestamps,
            validator: phoneticValidator
        )
        publishSnapshotLocked()
        mutationLock.unlock()
    }

    public func verifyPhoneticMatch(candidate: String, rawCode: String) -> Bool {
        mutationLock.lock()
        let validator = phoneticValidator
        mutationLock.unlock()
        return validator.verifyMatch(candidate: candidate, rawCode: rawCode)
    }

    public static func verifyPhoneticMatch(
        candidate: String,
        rawCode: String,
        hanziToCodes: [Character: Set<String>]
    ) -> Bool {
        PhoneticValidator(hanziToCodes: hanziToCodes, lookup: nil)
            .verifyMatch(candidate: candidate, rawCode: rawCode)
    }

    // MARK: - Learning, Feedback & Undo Mutations (Zero Main-Thread Disk I/O)

    public func recordSelection(rawCode: String, selectedText: String, timestamp: Int64? = nil) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        mutationLock.lock()
        let nowTs = timestamp ?? Int64(_nowProvider().timeIntervalSince1970)
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        applyUserFreqSelectionLocked(rawCode: key, text: text, timestamp: nowTs, ops: &ops)
        publishSnapshotLocked()
        mutationLock.unlock()

        persistence?.enqueue(ops)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        mutationLock.lock()
        var ops: [SQLitePersistenceEngine.WriteOp] = []
        revertUserFreqSelectionLocked(rawCode: key, text: text, ops: &ops)
        if !ops.isEmpty {
            publishSnapshotLocked()
        }
        mutationLock.unlock()

        persistence?.enqueue(ops)
    }

    /// Record a committed selection with implicit negative feedback, bigram/app-scope isolation,
    /// single-char anti-poisoning guards, and immediate sliding topic cache update.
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
        let isScopedShortEnAcronym = appPrior != .balanced
            && CandidateReranker.highConflictShortAcronyms.contains(key)
            && !chosen.contains(where: MixedTextFormatter.isCJK)

        var uniqueSkipped: [String] = []
        var seenSkipped: Set<String> = [chosen]
        for rawSkip in skippedTopTexts {
            let trimmed = rawSkip.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seenSkipped.insert(trimmed).inserted else { continue }
            uniqueSkipped.append(trimmed)
        }

        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let shouldUpdateUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.lock()
        let effectiveNow = now ?? _nowProvider()
        let nowTs = Int64(effectiveNow.timeIntervalSince1970)
        let topicTs = effectiveNow.timeIntervalSince1970

        if !isScopedShortEnAcronym {
            applyUserFreqSelectionLocked(rawCode: key, text: chosen, timestamp: nowTs, ops: &ops)
        }

        if shouldUpdateUnconditioned {
            let appMax: Double
            if isTwoCharSingleCn {
                appMax = min(config.maxPositiveMargin, Self.maxTwoCharSingleUnconditionedAppMargin)
            } else if isSingleCharCn {
                appMax = min(config.maxPositiveMargin, Self.maxSingleCharUnconditionedAppMargin)
            } else {
                appMax = config.maxPositiveMargin
            }
            let appKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen)
            let appRec = applyMarginDeltaLocked(
                for: appKey,
                delta: isTwoCharSingleCn ? min(config.positiveStepEta, 0.25) : config.positiveStepEta,
                countDelta: 1,
                maxMargin: appMax,
                nowTs: nowTs
            )
            ops.append(.upsertMargin(appKey, appRec))
        }

        if !prevToken.isEmpty {
            let bigramKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen)
            let bigramRec = applyMarginDeltaLocked(
                for: bigramKey,
                delta: config.positiveStepEta,
                countDelta: 1,
                maxMargin: config.maxPositiveMargin,
                nowTs: nowTs
            )
            ops.append(.upsertMargin(bigramKey, bigramRec))
        }

        if !isScopedShortEnAcronym && shouldUpdateUnconditioned {
            let globalMax: Double
            if isTwoCharSingleCn {
                globalMax = min(config.maxGlobalPositiveMargin, Self.maxTwoCharSingleUnconditionedGlobalMargin)
            } else if isSingleCharCn {
                globalMax = min(config.maxGlobalPositiveMargin, Self.maxSingleCharUnconditionedGlobalMargin)
            } else {
                globalMax = config.maxGlobalPositiveMargin
            }
            let globalKey = UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen)
            let globalRec = applyMarginDeltaLocked(
                for: globalKey,
                delta: isTwoCharSingleCn ? min(config.positiveStepEta, 0.20) : config.positiveStepEta,
                countDelta: 1,
                maxMargin: globalMax,
                nowTs: nowTs
            )
            ops.append(.upsertMargin(globalKey, globalRec))
        }

        for skipped in uniqueSkipped {
            let skipIsTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: skipped)
            if !skipIsTwoCharSingleCn {
                let skipAppKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped)
                let skipAppRec = applyMarginDeltaLocked(
                    for: skipAppKey,
                    delta: -config.negativeStepEta,
                    countDelta: 0,
                    maxMargin: config.maxPositiveMargin,
                    nowTs: nowTs
                )
                ops.append(.upsertMargin(skipAppKey, skipAppRec))
            }
            if !prevToken.isEmpty {
                let skipBigramKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped)
                let skipBigramRec = applyMarginDeltaLocked(
                    for: skipBigramKey,
                    delta: -config.negativeStepEta,
                    countDelta: 0,
                    maxMargin: config.maxPositiveMargin,
                    nowTs: nowTs
                )
                ops.append(.upsertMargin(skipBigramKey, skipBigramRec))
            }
        }

        if !isScopedShortEnAcronym {
            let topicTokens = Self.extractTopicTokens(from: chosen)
            if !topicTokens.isEmpty {
                pruneExpiredTopicsLocked(nowTs: topicTs)
                for token in topicTokens {
                    appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: topicTs)
                }
            }
        }

        publishSnapshotLocked()
        mutationLock.unlock()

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
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let chosen = chosenText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !chosen.isEmpty else { return }

        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)
        let isScopedShortEnAcronym = appPrior != .balanced
            && CandidateReranker.highConflictShortAcronyms.contains(key)
            && !chosen.contains(where: MixedTextFormatter.isCJK)

        var uniqueSkipped: [String] = []
        var seenSkipped: Set<String> = [chosen]
        for rawSkip in skippedTopTexts {
            let trimmed = rawSkip.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seenSkipped.insert(trimmed).inserted else { continue }
            uniqueSkipped.append(trimmed)
        }

        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let shouldRevertUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.lock()

        if !isScopedShortEnAcronym {
            revertUserFreqSelectionLocked(rawCode: key, text: chosen, ops: &ops)
        }

        if shouldRevertUnconditioned {
            let appStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.25) : config.positiveStepEta
            revertMarginLocked(
                for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen),
                delta: -appStep,
                countDelta: -1,
                ops: &ops
            )
        }
        if !prevToken.isEmpty {
            revertMarginLocked(
                for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen),
                delta: -config.positiveStepEta,
                countDelta: -1,
                ops: &ops
            )
        }
        if !isScopedShortEnAcronym && shouldRevertUnconditioned {
            let globalStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.20) : config.positiveStepEta
            revertMarginLocked(
                for: UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen),
                delta: -globalStep,
                countDelta: -1,
                ops: &ops
            )
        }

        for skipped in uniqueSkipped {
            let skipIsTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: skipped)
            if !skipIsTwoCharSingleCn {
                revertMarginLocked(
                    for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped),
                    delta: config.negativeStepEta,
                    countDelta: 0,
                    ops: &ops
                )
            }
            if !prevToken.isEmpty {
                revertMarginLocked(
                    for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped),
                    delta: config.negativeStepEta,
                    countDelta: 0,
                    ops: &ops
                )
            }
        }

        publishSnapshotLocked()
        mutationLock.unlock()

        persistence?.enqueue(ops)
    }

    /// Forget a user-learned word or explicitly demote a built-in / multi-segment composed candidate
    /// (`Shift+Delete` / `Control+Delete`).
    ///
    /// Persists `(rawCode, text)` into `user_forgotten` so both single-entry lexicon lookups AND
    /// multi-segment DP combinations (`sess_17`) stay demoted across restarts until explicitly selected again.
    public func forgetSelection(
        rawCode: String,
        selectedText: String,
        isBuiltIn: Bool = false,
        appPrior: AppLanguagePrior? = nil,
        timestamp: Int64? = nil
    ) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let text = selectedText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !text.isEmpty else { return }

        let targetScope = appPrior.map { Self.scopeKey(for: $0) }
        var ops: [SQLitePersistenceEngine.WriteOp] = []

        mutationLock.lock()
        let nowTs = timestamp ?? Int64(_nowProvider().timeIntervalSince1970)
        removeUserPhraseInMemoryLocked(rawCode: key, text: text)

        if targetScope == nil {
            if isBuiltIn {
                let category = UserMemoryCategory.classify(text)
                let demoted = UserFreqRecord(count: -1, lastUsedTs: nowTs, category: category)
                userFreqByCode[key, default: [:]][text] = demoted
                ops.append(.upsertUserFreq(rawCode: key, text: text, record: demoted))
            } else {
                if userFreqByCode[key]?.removeValue(forKey: text) != nil {
                    if userFreqByCode[key]?.isEmpty == true {
                        userFreqByCode.removeValue(forKey: key)
                    }
                    ops.append(.deleteUserFreq(rawCode: key, text: text))
                }
            }

            let fKey = UserMemorySnapshot.ForgottenKey(rawCode: key, text: text)
            forgottenTimestamps[fKey] = nowTs
            ops.append(.upsertForgotten(rawCode: key, text: text, forgottenTs: nowTs))
        }

        // Remove matching context margins (and topic tokens when forgetting globally).
        let beforeCount = margins.count
        margins = margins.filter { entryKey, _ in
            guard entryKey.rawCode == key && entryKey.text == text else { return true }
            if let targetScope {
                return entryKey.appScope != targetScope
            }
            return false
        }
        if margins.count != beforeCount {
            marginRawCodes = Set(margins.keys.map(\.rawCode))
        }
        if let targetScope {
            ops.append(.deleteMarginsByScopeCodeText(appScope: targetScope, rawCode: key, text: text))
        } else {
            ops.append(.deleteMarginsByCodeText(rawCode: key, text: text))
            let topicKeys = Self.extractTopicTokens(from: text).map(\.key)
            for topicKey in topicKeys {
                if let removed = topicIndex.removeValue(forKey: topicKey) {
                    activeTopicCount = max(0, activeTopicCount - removed.count)
                }
            }
        }

        publishSnapshotLocked()
        mutationLock.unlock()

        persistence?.enqueue(ops)
    }

    /// Delete or restore an entry across `user_freq`, `user_context_margin`, and `user_forgotten`
    /// (used by `MixedInputManager` personal lexicon management).
    public func deleteEntry(rawCode: String, text: String) {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !target.isEmpty else { return }

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.lock()
        removeUserPhraseInMemoryLocked(rawCode: key, text: target)
        if userFreqByCode[key]?.removeValue(forKey: target) != nil {
            if userFreqByCode[key]?.isEmpty == true {
                userFreqByCode.removeValue(forKey: key)
            }
        }
        ops.append(.deleteUserFreq(rawCode: key, text: target))

        let fKey = UserMemorySnapshot.ForgottenKey(rawCode: key, text: target)
        forgottenTimestamps.removeValue(forKey: fKey)
        ops.append(.deleteForgotten(rawCode: key, text: target))

        let beforeCount = margins.count
        margins = margins.filter { !($0.key.rawCode == key && $0.key.text == target) }
        if margins.count != beforeCount {
            marginRawCodes = Set(margins.keys.map(\.rawCode))
        }
        ops.append(.deleteMarginsByCodeText(rawCode: key, text: target))

        publishSnapshotLocked()
        mutationLock.unlock()

        persistence?.enqueue(ops)
    }

    /// Extract meaningful CJK words/phrases and English/tech tokens from text and push into the
    /// bounded sliding topic window (`cacheCapacity` tokens, exponential decay `tau`).
    public func observeTopicText(_ text: String, now: Date? = nil) {
        let extracted = Self.extractTopicTokens(from: text)
        guard !extracted.isEmpty else { return }

        mutationLock.lock()
        let nowTs = (now ?? _nowProvider()).timeIntervalSince1970
        pruneExpiredTopicsLocked(nowTs: nowTs)
        for token in extracted {
            appendTopicTokenLocked(key: token.key, weight: token.weight, timestamp: nowTs)
        }
        publishSnapshotLocked()
        mutationLock.unlock()
    }

    public func topicTokenCount(now: Date? = nil) -> Int {
        mutationLock.lock()
        let nowTs = (now ?? _nowProvider()).timeIntervalSince1970
        let before = activeTopicCount
        pruneExpiredTopicsLocked(nowTs: nowTs)
        let count = activeTopicCount
        if count != before {
            publishSnapshotLocked()
        }
        mutationLock.unlock()
        return count
    }

    public var hasUserMargins: Bool {
        snapshot().hasUserMargins
    }

    public func marginRawCodesSnapshot() -> Set<String> {
        snapshot().marginRawCodes
    }

    public func allUserFrequencyEntries() -> [LexiconStore.UserFrequencySnapshotEntry] {
        snapshot().allUserFrequencyEntries()
    }

    public func snapshotMarginEntries() -> [AdaptiveMemorySnapshotEntry] {
        snapshot().allMarginEntries()
    }

    public func clearAll() {
        mutationLock.lock()
        userFreqByCode.removeAll()
        userPhrasesByCode.removeAll()
        margins.removeAll()
        marginRawCodes.removeAll()
        forgottenTimestamps.removeAll()
        topicIndex.removeAll()
        topicQueue.removeAll()
        topicQueueHead = 0
        activeTopicCount = 0
        publishSnapshotLocked()
        mutationLock.unlock()

        persistence?.enqueue([.clearAll])
    }

    /// Synchronously drain and commit all pending background SQLite writes.
    public func flushSync() {
        persistence?.flushSync()
    }

    /// Reload persisted state from `user.sqlite` after external edits (flushing pending writes first).
    public func reloadFromDB() {
        guard let persistence else { return }
        persistence.flushSync()
        let loaded = persistence.loadAllSync()

        mutationLock.lock()
        userFreqByCode = loaded.freq
        margins = loaded.margins
        marginRawCodes = Set(loaded.margins.keys.map(\.rawCode))
        forgottenTimestamps = loaded.forgotten
        userPhrasesByCode = Self.buildUserPhrases(
            from: loaded.freq,
            forgotten: loaded.forgotten,
            validator: phoneticValidator
        )
        publishSnapshotLocked()
        mutationLock.unlock()
    }

    /// Idempotently copy `user_freq` and `user_context_margin` from a legacy `lexicon.sqlite`
    /// into `user.sqlite` when `user.sqlite` is empty/new.
    @discardableResult
    public func migrateFromLegacySQLite(legacyURL: URL) -> UserMemoryMigrationResult {
        guard let persistence else {
            return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
        }
        guard FileManager.default.fileExists(atPath: legacyURL.path) else {
            return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
        }

        persistence.flushSync()
        let result = persistence.migrateFromLegacySync(legacyURL: legacyURL)
        if result.migratedFreqRows > 0 || result.migratedMarginRows > 0 {
            let loaded = persistence.loadAllSync()
            mutationLock.lock()
            userFreqByCode = loaded.freq
            margins = loaded.margins
            marginRawCodes = Set(loaded.margins.keys.map(\.rawCode))
            forgottenTimestamps = loaded.forgotten
            userPhrasesByCode = Self.buildUserPhrases(
                from: loaded.freq,
                forgotten: loaded.forgotten,
                validator: phoneticValidator
            )
            publishSnapshotLocked()
            mutationLock.unlock()
        }
        return result
    }

    // MARK: - Private Mutation Helpers (Must hold `mutationLock`)

    private func publishSnapshotLocked() {
        let next = UserMemorySnapshot(
            config: config,
            userFreqByCode: userFreqByCode,
            userPhrasesByCode: userPhrasesByCode,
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
        snapshotFallbackLock.lock()
        _snapshot = next
        snapshotFallbackLock.unlock()
        #endif
    }

    private func applyUserFreqSelectionLocked(
        rawCode: String,
        text: String,
        timestamp: Int64,
        ops: inout [SQLitePersistenceEngine.WriteOp]
    ) {
        let category = UserMemoryCategory.classify(text)
        var rec = userFreqByCode[rawCode]?[text] ?? UserFreqRecord(count: 0, lastUsedTs: 0, category: category)
        rec.count = (rec.count < 0) ? 1 : (rec.count + 1)
        rec.lastUsedTs = max(rec.lastUsedTs + 1, timestamp)
        rec.category = category
        userFreqByCode[rawCode, default: [:]][text] = rec
        ops.append(.upsertUserFreq(rawCode: rawCode, text: text, record: rec))

        let fKey = UserMemorySnapshot.ForgottenKey(rawCode: rawCode, text: text)
        if forgottenTimestamps.removeValue(forKey: fKey) != nil {
            ops.append(.deleteForgotten(rawCode: rawCode, text: text))
        }
        upsertUserPhraseInMemoryLocked(rawCode: rawCode, text: text, count: rec.count)
    }

    private func revertUserFreqSelectionLocked(
        rawCode: String,
        text: String,
        ops: inout [SQLitePersistenceEngine.WriteOp]
    ) {
        guard var rec = userFreqByCode[rawCode]?[text], rec.count > 0 else { return }
        rec.count -= 1
        if rec.count <= 0 {
            userFreqByCode[rawCode]?.removeValue(forKey: text)
            if userFreqByCode[rawCode]?.isEmpty == true {
                userFreqByCode.removeValue(forKey: rawCode)
            }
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
        } else {
            userPhrasesByCode[rawCode] = list
        }
    }

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
              phoneticValidator.passesGuard(rawCode: rawCode, text: text) else {
            return
        }
        let weight = Self.calibratedUserPhraseWeight(count: count, charCount: text.count)
        let entry = LexiconEntry(text: text, weight: weight, isEnglish: false)
        var list = userPhrasesByCode[rawCode] ?? []
        if let idx = list.firstIndex(where: { $0.text == text }) {
            list[idx] = entry
        } else {
            list.append(entry)
        }
        userPhrasesByCode[rawCode] = list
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
                      validator.passesGuard(rawCode: rawCode, text: text) else {
                    continue
                }
                let weight = calibratedUserPhraseWeight(count: rec.count, charCount: text.count)
                out[rawCode, default: []].append(LexiconEntry(text: text, weight: weight, isEnglish: false))
            }
        }
        return out
    }

    private func applyMarginDeltaLocked(
        for key: UserMemorySnapshot.MarginKey,
        delta: Double,
        countDelta: Int,
        maxMargin: Double,
        nowTs: Int64
    ) -> UserMemorySnapshot.MarginRecord {
        var rec = margins[key] ?? UserMemorySnapshot.MarginRecord(margin: 0.0, count: 0, lastUsedTs: 0)
        rec.margin = min(maxMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        rec.lastUsedTs = max(rec.lastUsedTs, nowTs)
        margins[key] = rec
        marginRawCodes.insert(key.rawCode)
        return rec
    }

    private func revertMarginLocked(
        for key: UserMemorySnapshot.MarginKey,
        delta: Double,
        countDelta: Int,
        ops: inout [SQLitePersistenceEngine.WriteOp]
    ) {
        guard var rec = margins[key] else { return }
        rec.margin = min(config.maxPositiveMargin, max(config.minNegativeMargin, rec.margin + delta))
        rec.count = max(0, rec.count + countDelta)
        if rec.count == 0 && abs(rec.margin) < 1e-6 {
            margins.removeValue(forKey: key)
            if !margins.keys.contains(where: { $0.rawCode == key.rawCode }) {
                marginRawCodes.remove(key.rawCode)
            }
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

    // MARK: - Shared Classification & Token Helpers

    public static func scopeKey(for appPrior: AppLanguagePrior) -> String {
        switch appPrior {
        case .englishHeavy: return "englishHeavy"
        case .chineseHeavy: return "chineseHeavy"
        case .balanced: return "balanced"
        }
    }

    static func isSingleCharChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count <= 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isTwoCharSingleChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count == 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isLearnableChineseEntry(rawCode: String, text: String) -> Bool {
        guard !rawCode.isEmpty, rawCode.count <= 16, rawCode.count % 2 == 0,
              rawCode.allSatisfy({ $0.isASCII && $0.isLowercase }),
              text.count == rawCode.count / 2,
              text.allSatisfy(MixedTextFormatter.isCJK) else {
            return false
        }
        return true
    }

    static func isLearnableUserChinesePhrase(rawCode: String, text: String) -> Bool {
        rawCode.count >= 4 && isLearnableChineseEntry(rawCode: rawCode, text: text)
    }

    static func calibratedUserPhraseWeight(count: Int, charCount: Int) -> Double {
        guard charCount >= 2 else { return 50_000.0 }
        let clampedCount = Double(max(1, min(count, 20)))
        return min(450_000.0 * (1.0 + 0.5 * (clampedCount - 1.0)), 80_000_000.0)
    }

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

    private static func isEnglishTokenChar(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "-")
    }

    public static func extractPrevToken(from precedingText: String) -> String {
        guard !precedingText.isEmpty else { return "" }
        let trimmed = precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = trimmed.last, !clauseBreakers.contains(last) else { return "" }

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

    private struct ExtractedToken {
        let key: String
        let weight: Double
    }

    private static func extractTopicTokens(from text: String) -> [ExtractedToken] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text)
        let n = chars.count
        var out: [ExtractedToken] = []
        var i = 0

        while i < n {
            let ch = chars[i]
            if ch.isASCII && ch.isLetter && (i + 1 < n) && MixedTextFormatter.isCJK(chars[i + 1]) {
                var end = i + 2
                while end < n && MixedTextFormatter.isCJK(chars[end]) && (end - i) < 4 {
                    end += 1
                }
                out.append(ExtractedToken(key: String(chars[i..<end]).lowercased(), weight: 1.0))
                i = end
                continue
            }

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

            if MixedTextFormatter.isCJK(ch) && !chineseStopChars.contains(ch) {
                var end = i + 1
                while end < n && MixedTextFormatter.isCJK(chars[end]) && !chineseStopChars.contains(chars[end]) {
                    end += 1
                }
                let len = end - i
                if len >= 2 && len <= 4 {
                    out.append(ExtractedToken(key: String(chars[i..<end]), weight: 1.0))
                } else if len > 4 {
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

    static func extractCandidateQueryKeys(text: String, segments: [DecodedSegment]) -> [String] {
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
            if seg.isEnglish || seg.text.count >= 2 {
                addKey(seg.text)
            }
        }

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
}

// MARK: - Single-Connection WAL Background Persistence Engine

private final class SQLitePersistenceEngine: @unchecked Sendable {
    enum WriteOp {
        case upsertUserFreq(rawCode: String, text: String, record: UserFreqRecord)
        case deleteUserFreq(rawCode: String, text: String)
        case upsertMargin(UserMemorySnapshot.MarginKey, UserMemorySnapshot.MarginRecord)
        case deleteMargin(UserMemorySnapshot.MarginKey)
        case deleteMarginsByCodeText(rawCode: String, text: String)
        case deleteMarginsByScopeCodeText(appScope: String, rawCode: String, text: String)
        case upsertForgotten(rawCode: String, text: String, forgottenTs: Int64)
        case deleteForgotten(rawCode: String, text: String)
        case clearAll
    }

    struct LoadedData {
        var freq: [String: [String: UserFreqRecord]] = [:]
        var margins: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] = [:]
        var forgotten: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
    }

    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    private let queue = DispatchQueue(label: "io.mixedinput.usermemory.sqlite", qos: .utility)
    private let pendingLock = NSLock()
    private var pendingOps: [WriteOp] = []
    private var flushScheduled = false
    private var isClosed = false

    private var db: OpaquePointer?
    private var upsertUserFreqStmt: OpaquePointer?
    private var deleteUserFreqStmt: OpaquePointer?
    private var upsertMarginStmt: OpaquePointer?
    private var deleteMarginStmt: OpaquePointer?
    private var deleteMarginsByCodeTextStmt: OpaquePointer?
    private var deleteMarginsByScopeCodeTextStmt: OpaquePointer?
    private var upsertForgottenStmt: OpaquePointer?
    private var deleteForgottenStmt: OpaquePointer?

    init?(url: URL) {
        if url.isFileURL {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        }

        var openedDB: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(url.path, &openedDB, flags, nil) == SQLITE_OK, let openedDB else {
            if let openedDB { sqlite3_close(openedDB) }
            return nil
        }
        self.db = openedDB

        let pragmas = """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA busy_timeout = 2000;
        PRAGMA temp_store = MEMORY;
        """
        sqlite3_exec(openedDB, pragmas, nil, nil, nil)

        let schemaSQL = """
        CREATE TABLE IF NOT EXISTS user_freq (
            raw_code TEXT NOT NULL,
            selected_text TEXT NOT NULL,
            count INTEGER NOT NULL DEFAULT 1,
            last_used_ts INTEGER NOT NULL DEFAULT 0,
            category INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (raw_code, selected_text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent
            ON user_freq (category, last_used_ts DESC);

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
        CREATE INDEX IF NOT EXISTS idx_user_context_margin_code
            ON user_context_margin (raw_code);

        CREATE TABLE IF NOT EXISTS user_forgotten (
            raw_code TEXT NOT NULL,
            text TEXT NOT NULL,
            forgotten_ts INTEGER NOT NULL,
            PRIMARY KEY (raw_code, text)
        );
        """
        sqlite3_exec(openedDB, schemaSQL, nil, nil, nil)

        // Ensure `category` column exists if opening an older `user.sqlite`.
        ensureCategoryColumn(db: openedDB)
        prepareStatements(db: openedDB)
    }

    private func ensureCategoryColumn(db: OpaquePointer) {
        var pragmaStmt: OpaquePointer?
        var hasCategory = false
        if sqlite3_prepare_v2(db, "PRAGMA table_info(user_freq);", -1, &pragmaStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(pragmaStmt) }
            while sqlite3_step(pragmaStmt) == SQLITE_ROW {
                if let cName = sqlite3_column_text(pragmaStmt, 1), String(cString: cName) == "category" {
                    hasCategory = true
                    break
                }
            }
        }
        if !hasCategory {
            sqlite3_exec(db, "ALTER TABLE user_freq ADD COLUMN category INTEGER NOT NULL DEFAULT 0;", nil, nil, nil)
            sqlite3_exec(db, "CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent ON user_freq (category, last_used_ts DESC);", nil, nil, nil)
        }
    }

    private func prepareStatements(db: OpaquePointer) {
        sqlite3_prepare_v2(
            db,
            """
            INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(raw_code, selected_text)
            DO UPDATE SET count = excluded.count,
                          last_used_ts = excluded.last_used_ts,
                          category = excluded.category;
            """,
            -1,
            &upsertUserFreqStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;",
            -1,
            &deleteUserFreqStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            """
            INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(app_scope, prev_token, raw_code, text)
            DO UPDATE SET margin = excluded.margin,
                          count = excluded.count,
                          last_used_ts = excluded.last_used_ts;
            """,
            -1,
            &upsertMarginStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            "DELETE FROM user_context_margin WHERE app_scope = ? AND prev_token = ? AND raw_code = ? AND text = ?;",
            -1,
            &deleteMarginStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;",
            -1,
            &deleteMarginsByCodeTextStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            "DELETE FROM user_context_margin WHERE app_scope = ? AND raw_code = ? AND text = ?;",
            -1,
            &deleteMarginsByScopeCodeTextStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            """
            INSERT INTO user_forgotten (raw_code, text, forgotten_ts)
            VALUES (?, ?, ?)
            ON CONFLICT(raw_code, text)
            DO UPDATE SET forgotten_ts = excluded.forgotten_ts;
            """,
            -1,
            &upsertForgottenStmt,
            nil
        )
        sqlite3_prepare_v2(
            db,
            "DELETE FROM user_forgotten WHERE raw_code = ? AND text = ?;",
            -1,
            &deleteForgottenStmt,
            nil
        )
    }

    func loadAllSync() -> LoadedData {
        queue.sync {
            guard let db else { return LoadedData() }
            var out = LoadedData()

            var freqStmt: OpaquePointer?
            if sqlite3_prepare_v2(db, "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq;", -1, &freqStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(freqStmt) }
                while sqlite3_step(freqStmt) == SQLITE_ROW {
                    guard let cCode = sqlite3_column_text(freqStmt, 0),
                          let cText = sqlite3_column_text(freqStmt, 1) else { continue }
                    let rawCode = String(cString: cCode).lowercased()
                    let text = String(cString: cText)
                    let count = Int(sqlite3_column_int64(freqStmt, 2))
                    let ts = sqlite3_column_int64(freqStmt, 3)
                    let catRaw = sqlite3_column_int(freqStmt, 4)
                    let category = UserMemoryCategory(rawValue: catRaw) ?? UserMemoryCategory.classify(text)
                    out.freq[rawCode, default: [:]][text] = UserFreqRecord(count: count, lastUsedTs: ts, category: category)
                }
            }

            var marginStmt: OpaquePointer?
            if sqlite3_prepare_v2(db, "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;", -1, &marginStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(marginStmt) }
                while sqlite3_step(marginStmt) == SQLITE_ROW {
                    guard let cScope = sqlite3_column_text(marginStmt, 0),
                          let cPrev = sqlite3_column_text(marginStmt, 1),
                          let cCode = sqlite3_column_text(marginStmt, 2),
                          let cText = sqlite3_column_text(marginStmt, 3) else { continue }
                    let key = UserMemorySnapshot.MarginKey(
                        appScope: String(cString: cScope),
                        prevToken: String(cString: cPrev),
                        rawCode: String(cString: cCode).lowercased(),
                        text: String(cString: cText)
                    )
                    let margin = sqlite3_column_double(marginStmt, 4)
                    let count = Int(sqlite3_column_int64(marginStmt, 5))
                    let ts = sqlite3_column_int64(marginStmt, 6)
                    out.margins[key] = UserMemorySnapshot.MarginRecord(margin: margin, count: count, lastUsedTs: ts)
                }
            }

            var forgottenStmt: OpaquePointer?
            if sqlite3_prepare_v2(db, "SELECT raw_code, text, forgotten_ts FROM user_forgotten;", -1, &forgottenStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(forgottenStmt) }
                while sqlite3_step(forgottenStmt) == SQLITE_ROW {
                    guard let cCode = sqlite3_column_text(forgottenStmt, 0),
                          let cText = sqlite3_column_text(forgottenStmt, 1) else { continue }
                    let key = UserMemorySnapshot.ForgottenKey(
                        rawCode: String(cString: cCode).lowercased(),
                        text: String(cString: cText)
                    )
                    out.forgotten[key] = sqlite3_column_int64(forgottenStmt, 2)
                }
            }

            return out
        }
    }

    func enqueue(_ ops: [WriteOp]) {
        guard !ops.isEmpty else { return }
        pendingLock.lock()
        guard !isClosed else {
            pendingLock.unlock()
            return
        }
        pendingOps.append(contentsOf: ops)
        let shouldSchedule = !flushScheduled
        if shouldSchedule {
            flushScheduled = true
        }
        pendingLock.unlock()

        if shouldSchedule {
            queue.async { [weak self] in
                self?.drainAndCommitOnQueue()
            }
        }
    }

    func flushSync() {
        queue.sync {
            drainAndCommitOnQueue()
        }
    }

    func shutdownSync() {
        pendingLock.lock()
        isClosed = true
        pendingLock.unlock()

        queue.sync {
            drainAndCommitOnQueue()
            finalizeStatements()
            if let db {
                sqlite3_close(db)
                self.db = nil
            }
        }
    }

    func migrateFromLegacySync(legacyURL: URL) -> UserMemoryMigrationResult {
        queue.sync {
            guard let db else {
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0)
            }

            // Skip migration if `user.sqlite` already contains any rows.
            if tableHasRows(db: db, table: "user_freq")
                || tableHasRows(db: db, table: "user_context_margin")
                || tableHasRows(db: db, table: "user_forgotten") {
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, skippedBecauseNotEmpty: true)
            }

            var legacyDB: OpaquePointer?
            guard sqlite3_open_v2(legacyURL.path, &legacyDB, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let legacyDB else {
                if let legacyDB { sqlite3_close(legacyDB) }
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
            }
            defer { sqlite3_close(legacyDB) }
            sqlite3_exec(legacyDB, "PRAGMA busy_timeout = 2000;", nil, nil, nil)

            var freqRows: [(rawCode: String, text: String, rec: UserFreqRecord)] = []
            var freqStmt: OpaquePointer?
            if sqlite3_prepare_v2(legacyDB, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq;", -1, &freqStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(freqStmt) }
                while sqlite3_step(freqStmt) == SQLITE_ROW {
                    guard let cCode = sqlite3_column_text(freqStmt, 0),
                          let cText = sqlite3_column_text(freqStmt, 1) else { continue }
                    let rawCode = String(cString: cCode).lowercased()
                    let text = String(cString: cText)
                    let count = Int(sqlite3_column_int64(freqStmt, 2))
                    let ts = sqlite3_column_int64(freqStmt, 3)
                    let category = UserMemoryCategory.classify(text)
                    freqRows.append((rawCode, text, UserFreqRecord(count: count, lastUsedTs: ts, category: category)))
                }
            }

            var marginRows: [(UserMemorySnapshot.MarginKey, UserMemorySnapshot.MarginRecord)] = []
            var marginStmt: OpaquePointer?
            if sqlite3_prepare_v2(
                legacyDB,
                "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;",
                -1,
                &marginStmt,
                nil
            ) == SQLITE_OK {
                defer { sqlite3_finalize(marginStmt) }
                while sqlite3_step(marginStmt) == SQLITE_ROW {
                    guard let cScope = sqlite3_column_text(marginStmt, 0),
                          let cPrev = sqlite3_column_text(marginStmt, 1),
                          let cCode = sqlite3_column_text(marginStmt, 2),
                          let cText = sqlite3_column_text(marginStmt, 3) else { continue }
                    let key = UserMemorySnapshot.MarginKey(
                        appScope: String(cString: cScope),
                        prevToken: String(cString: cPrev),
                        rawCode: String(cString: cCode).lowercased(),
                        text: String(cString: cText)
                    )
                    let margin = sqlite3_column_double(marginStmt, 4)
                    let count = Int(sqlite3_column_int64(marginStmt, 5))
                    let ts = sqlite3_column_int64(marginStmt, 6)
                    marginRows.append((key, UserMemorySnapshot.MarginRecord(margin: margin, count: count, lastUsedTs: ts)))
                }
            }

            guard !freqRows.isEmpty || !marginRows.isEmpty else {
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0)
            }

            sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
            for row in freqRows {
                execUpsertUserFreq(rawCode: row.rawCode, text: row.text, record: row.rec)
            }
            for row in marginRows {
                execUpsertMargin(row.0, row.1)
            }
            sqlite3_exec(db, "COMMIT;", nil, nil, nil)

            return UserMemoryMigrationResult(migratedFreqRows: freqRows.count, migratedMarginRows: marginRows.count)
        }
    }

    private func tableHasRows(db: OpaquePointer, table: String) -> Bool {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT 1 FROM \(table) LIMIT 1;", -1, &stmt, nil) == SQLITE_OK else {
            return false
        }
        defer { sqlite3_finalize(stmt) }
        return sqlite3_step(stmt) == SQLITE_ROW
    }

    private func drainAndCommitOnQueue() {
        pendingLock.lock()
        flushScheduled = false
        guard !pendingOps.isEmpty else {
            pendingLock.unlock()
            return
        }
        var batch = pendingOps
        pendingOps.removeAll(keepingCapacity: true)
        pendingLock.unlock()

        guard let db else { return }

        // If `clearAll` appears in the batch, drop all earlier operations before the last `clearAll`.
        if let lastClearIdx = batch.lastIndex(where: { if case .clearAll = $0 { return true }; return false }) {
            let tail = Array(batch[(lastClearIdx + 1)...])
            batch = [.clearAll] + tail
        }

        sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
        for op in batch {
            switch op {
            case let .upsertUserFreq(rawCode, text, record):
                execUpsertUserFreq(rawCode: rawCode, text: text, record: record)
            case let .deleteUserFreq(rawCode, text):
                execDeleteUserFreq(rawCode: rawCode, text: text)
            case let .upsertMargin(key, record):
                execUpsertMargin(key, record)
            case let .deleteMargin(key):
                execDeleteMargin(key)
            case let .deleteMarginsByCodeText(rawCode, text):
                execDeleteMarginsByCodeText(rawCode: rawCode, text: text)
            case let .deleteMarginsByScopeCodeText(appScope, rawCode, text):
                execDeleteMarginsByScopeCodeText(appScope: appScope, rawCode: rawCode, text: text)
            case let .upsertForgotten(rawCode, text, forgottenTs):
                execUpsertForgotten(rawCode: rawCode, text: text, forgottenTs: forgottenTs)
            case let .deleteForgotten(rawCode, text):
                execDeleteForgotten(rawCode: rawCode, text: text)
            case .clearAll:
                sqlite3_exec(db, "DELETE FROM user_freq; DELETE FROM user_context_margin; DELETE FROM user_forgotten;", nil, nil, nil)
            }
        }
        sqlite3_exec(db, "COMMIT;", nil, nil, nil)
    }

    private func execUpsertUserFreq(rawCode: String, text: String, record: UserFreqRecord) {
        guard let stmt = upsertUserFreqStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        sqlite3_bind_int64(stmt, 3, Int64(record.count))
        sqlite3_bind_int64(stmt, 4, record.lastUsedTs)
        sqlite3_bind_int(stmt, 5, record.category.rawValue)
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execDeleteUserFreq(rawCode: String, text: String) {
        guard let stmt = deleteUserFreqStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execUpsertMargin(_ key: UserMemorySnapshot.MarginKey, _ record: UserMemorySnapshot.MarginRecord) {
        guard let stmt = upsertMarginStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = key.appScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = key.prevToken.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        _ = key.rawCode.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
        _ = key.text.withCString { sqlite3_bind_text(stmt, 4, $0, -1, Self.sqliteTransient) }
        sqlite3_bind_double(stmt, 5, record.margin)
        sqlite3_bind_int64(stmt, 6, Int64(record.count))
        sqlite3_bind_int64(stmt, 7, record.lastUsedTs)
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execDeleteMargin(_ key: UserMemorySnapshot.MarginKey) {
        guard let stmt = deleteMarginStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = key.appScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = key.prevToken.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        _ = key.rawCode.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
        _ = key.text.withCString { sqlite3_bind_text(stmt, 4, $0, -1, Self.sqliteTransient) }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execDeleteMarginsByCodeText(rawCode: String, text: String) {
        guard let stmt = deleteMarginsByCodeTextStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execDeleteMarginsByScopeCodeText(appScope: String, rawCode: String, text: String) {
        guard let stmt = deleteMarginsByScopeCodeTextStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = appScope.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 3, $0, -1, Self.sqliteTransient) }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execUpsertForgotten(rawCode: String, text: String, forgottenTs: Int64) {
        guard let stmt = upsertForgottenStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        sqlite3_bind_int64(stmt, 3, forgottenTs)
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func execDeleteForgotten(rawCode: String, text: String) {
        guard let stmt = deleteForgottenStmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        _ = rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
        _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }

    private func finalizeStatements() {
        let stmts = [
            upsertUserFreqStmt,
            deleteUserFreqStmt,
            upsertMarginStmt,
            deleteMarginStmt,
            deleteMarginsByCodeTextStmt,
            deleteMarginsByScopeCodeTextStmt,
            upsertForgottenStmt,
            deleteForgottenStmt,
        ]
        for stmt in stmts {
            if let stmt { sqlite3_finalize(stmt) }
        }
        upsertUserFreqStmt = nil
        deleteUserFreqStmt = nil
        upsertMarginStmt = nil
        deleteMarginStmt = nil
        deleteMarginsByCodeTextStmt = nil
        deleteMarginsByScopeCodeTextStmt = nil
        upsertForgottenStmt = nil
        deleteForgottenStmt = nil
    }
}

// MARK: - Category-Indexed PersonalLexiconQuery (Zero UDFs)

/// Clean category-indexed summary & pagination APIs for `MixedInputManager` and tests.
/// Operates either in-memory on `UserMemorySnapshot` or directly against `user.sqlite` using
/// the indexed `category INTEGER` column with ZERO SQLite C-callback UDFs.
public enum PersonalLexiconQuery {
    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    // MARK: Snapshot Queries (Zero Disk I/O)

    public static func fetchSummary(from snapshot: UserMemorySnapshot, topLimit: Int = 10) -> UserLexiconSummary {
        let records = snapshot.allUserWordRecords()
        var totalWordCount = 0
        var activeWordCount = 0
        var demotedWordCount = 0
        var totalSelections = 0
        var maxWordCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var activeRecords: [UserWordRecord] = []

        for record in records {
            totalWordCount += 1
            if record.isDemoted {
                demotedWordCount += 1
                continue
            }
            activeWordCount += 1
            totalSelections += record.count
            if record.count > maxWordCount {
                maxWordCount = record.count
            }
            languageCounts[record.category, default: 0] += 1
            if record.count > 0 {
                activeRecords.append(record)
            }
        }

        let topWords = TopWordBarLayout.buildEntries(from: activeRecords, limit: topLimit)
        return UserLexiconSummary(
            totalWordCount: totalWordCount,
            activeWordCount: activeWordCount,
            demotedWordCount: demotedWordCount,
            totalSelections: totalSelections,
            maxWordCount: maxWordCount,
            contextMemoryCount: snapshot.allMarginEntries().count,
            languageCounts: languageCounts,
            topWords: topWords
        )
    }

    public static func fetchPage(
        from snapshot: UserMemorySnapshot,
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50
    ) -> PageResult<UserWordRecord> {
        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = snapshot.allUserWordRecords().filter { item in
            switch filter {
            case .all:
                break
            case .chinese:
                if item.isDemoted || item.category != .chinese { return false }
            case .english:
                if item.isDemoted || item.category != .english { return false }
            case .mixed:
                if item.isDemoted || item.category != .mixed { return false }
            case .demoted:
                if !item.isDemoted { return false }
            }
            if !trimmedQuery.isEmpty {
                return item.text.lowercased().contains(trimmedQuery) || item.rawCode.contains(trimmedQuery)
            }
            return true
        }.sorted { lhs, rhs in
            switch sort {
            case .frequency:
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                if lhs.text != rhs.text { return lhs.text < rhs.text }
                return lhs.rawCode < rhs.rawCode
            case .recent:
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                if lhs.text != rhs.text { return lhs.text < rhs.text }
                return lhs.rawCode < rhs.rawCode
            case .code:
                if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs.text < rhs.text
            }
        }
        return Paginator.slice(filtered, pageIndex: pageIndex, pageSize: pageSize)
    }

    // MARK: Category-Indexed SQL Queries (Zero UDFs)

    public static func fetchSummary(fromDatabaseAt dbURL: URL, topLimit: Int = 10) -> UserLexiconSummary {
        guard FileManager.default.fileExists(atPath: dbURL.path) else {
            return .empty
        }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return .empty
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return fetchSummary(handle: handle, topLimit: topLimit)
    }

    public static func fetchSummary(handle: OpaquePointer, topLimit: Int = 10) -> UserLexiconSummary {
        var totalWordCount = 0
        var activeWordCount = 0
        var demotedWordCount = 0
        var totalSelections = 0
        var maxWordCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]

        var aggStmt: OpaquePointer?
        let aggSQL = """
        SELECT category,
               SUM(CASE WHEN count < 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN count >= 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN count >= 0 THEN count ELSE 0 END),
               MAX(CASE WHEN count >= 0 THEN count ELSE 0 END)
        FROM user_freq
        GROUP BY category;
        """
        if sqlite3_prepare_v2(handle, aggSQL, -1, &aggStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(aggStmt) }
            while sqlite3_step(aggStmt) == SQLITE_ROW {
                let catRaw = sqlite3_column_int(aggStmt, 0)
                let demoted = Int(sqlite3_column_int64(aggStmt, 1))
                let active = Int(sqlite3_column_int64(aggStmt, 2))
                let selections = Int(sqlite3_column_int64(aggStmt, 3))
                let maxCnt = Int(sqlite3_column_int64(aggStmt, 4))

                demotedWordCount += demoted
                activeWordCount += active
                totalWordCount += demoted + active
                totalSelections += selections
                if maxCnt > maxWordCount {
                    maxWordCount = maxCnt
                }
                let langCat = (UserMemoryCategory(rawValue: catRaw) ?? .chinesePhrase).languageCategory
                if active > 0 {
                    languageCounts[langCat, default: 0] += active
                }
            }
        }

        var topRecords: [UserWordRecord] = []
        if topLimit > 0 {
            var topStmt: OpaquePointer?
            let topSQL = """
            SELECT raw_code, selected_text, count, last_used_ts, category
            FROM user_freq
            WHERE count > 0
            ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC
            LIMIT ?;
            """
            if sqlite3_prepare_v2(handle, topSQL, -1, &topStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(topStmt) }
                sqlite3_bind_int64(topStmt, 1, Int64(topLimit))
                while sqlite3_step(topStmt) == SQLITE_ROW {
                    guard let cCode = sqlite3_column_text(topStmt, 0),
                          let cText = sqlite3_column_text(topStmt, 1) else { continue }
                    let rawCode = String(cString: cCode).lowercased()
                    let text = String(cString: cText)
                    let count = Int(sqlite3_column_int64(topStmt, 2))
                    let ts = sqlite3_column_int64(topStmt, 3)
                    let catRaw = sqlite3_column_int(topStmt, 4)
                    let langCat = (UserMemoryCategory(rawValue: catRaw) ?? UserMemoryCategory.classify(text)).languageCategory
                    topRecords.append(
                        UserWordRecord(
                            rawCode: rawCode,
                            text: text,
                            count: count,
                            lastUsedTs: ts,
                            category: langCat
                        )
                    )
                }
            }
        }

        var marginCount = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_context_margin;", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if sqlite3_step(countStmt) == SQLITE_ROW {
                marginCount = Int(sqlite3_column_int64(countStmt, 0))
            }
        }

        let topWords = TopWordBarLayout.buildEntries(from: topRecords, limit: topLimit)
        return UserLexiconSummary(
            totalWordCount: totalWordCount,
            activeWordCount: activeWordCount,
            demotedWordCount: demotedWordCount,
            totalSelections: totalSelections,
            maxWordCount: maxWordCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: topWords
        )
    }

    public static func fetchPage(
        fromDatabaseAt dbURL: URL,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        guard FileManager.default.fileExists(atPath: dbURL.path) else {
            let safeSize = max(1, pageSize)
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            let safeSize = max(1, pageSize)
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return fetchPage(
            handle: handle,
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: pageSize
        )
    }

    public static func fetchPage(
        handle: OpaquePointer,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let whereClause = buildWhereClause(filter: filter, hasQuery: !trimmedQuery.isEmpty)

        var totalItems = 0
        var countStmt: OpaquePointer?
        let countSQL = "SELECT COUNT(*) FROM user_freq WHERE \(whereClause);"
        if sqlite3_prepare_v2(handle, countSQL, -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if !trimmedQuery.isEmpty {
                _ = trimmedQuery.withCString { sqlite3_bind_text(countStmt, 1, $0, -1, sqliteTransient) }
                _ = trimmedQuery.withCString { sqlite3_bind_text(countStmt, 2, $0, -1, sqliteTransient) }
            }
            if sqlite3_step(countStmt) == SQLITE_ROW {
                totalItems = Int(sqlite3_column_int64(countStmt, 0))
            }
        }

        let (clampedPage, safeSize, totalPages) = Paginator.clampPageIndex(
            pageIndex,
            totalItems: totalItems,
            pageSize: pageSize
        )
        guard totalItems > 0 else {
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }

        let offset = clampedPage * safeSize
        let orderClause = buildOrderClause(sort: sort)
        let pageSQL = """
        SELECT raw_code, selected_text, count, last_used_ts, category
        FROM user_freq
        WHERE \(whereClause)
        ORDER BY \(orderClause)
        LIMIT ? OFFSET ?;
        """

        var items: [UserWordRecord] = []
        items.reserveCapacity(safeSize)

        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, pageSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            var bindIdx: Int32 = 1
            if !trimmedQuery.isEmpty {
                _ = trimmedQuery.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }
                bindIdx += 1
                _ = trimmedQuery.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }
                bindIdx += 1
            }
            sqlite3_bind_int64(stmt, bindIdx, Int64(safeSize))
            bindIdx += 1
            sqlite3_bind_int64(stmt, bindIdx, Int64(offset))

            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(stmt, 0),
                      let cText = sqlite3_column_text(stmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = Int(sqlite3_column_int64(stmt, 2))
                let ts = sqlite3_column_int64(stmt, 3)
                let catRaw = sqlite3_column_int(stmt, 4)
                let langCat = (UserMemoryCategory(rawValue: catRaw) ?? UserMemoryCategory.classify(text)).languageCategory
                items.append(
                    UserWordRecord(
                        rawCode: rawCode,
                        text: text,
                        count: count,
                        lastUsedTs: ts,
                        category: langCat
                    )
                )
            }
        }

        return PageResult(
            items: items,
            pageIndex: clampedPage,
            pageSize: safeSize,
            totalItems: totalItems,
            totalPages: totalPages
        )
    }

    private static func buildWhereClause(filter: UserWordFilterScope, hasQuery: Bool) -> String {
        var parts: [String] = []
        switch filter {
        case .all:
            parts.append("1 = 1")
        case .chinese:
            parts.append("count >= 0 AND category IN (0, 3)")
        case .english:
            parts.append("count >= 0 AND category = 1")
        case .mixed:
            parts.append("count >= 0 AND category = 2")
        case .demoted:
            parts.append("count < 0")
        }
        if hasQuery {
            parts.append("(INSTR(LOWER(selected_text), ?) > 0 OR INSTR(LOWER(raw_code), ?) > 0)")
        }
        return parts.joined(separator: " AND ")
    }

    private static func buildOrderClause(sort: UserWordSortMode) -> String {
        switch sort {
        case .frequency:
            return "count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .recent:
            return "last_used_ts DESC, count DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .code:
            return "LOWER(raw_code) ASC, count DESC, selected_text ASC"
        }
    }
}
