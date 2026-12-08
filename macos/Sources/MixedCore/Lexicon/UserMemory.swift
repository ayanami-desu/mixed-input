import Foundation
#if canImport(os)
import os
#endif
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Value Types & Standalone Snapshot Models

/// Fine-grained category stored as `INTEGER` in `user_freq.category` so `PersonalLexiconQuery`
/// can filter and aggregate in pure SQL without SQLite C-callback UDFs.
public enum UserMemoryCategory: Int32, Sendable, CaseIterable, Codable {
    case chinesePhrase = 0
    case englishWord = 1
    case mixed = 2
    case singleChar = 3

    public static func classify(_ text: String) -> UserMemoryCategory {
        var hasCJK = false, hasASCII = false, count = 0
        for ch in text {
            count += 1
            if MixedTextFormatter.isCJK(ch) { hasCJK = true }
            else if ch.isASCII && (ch.isLetter || ch.isNumber) { hasASCII = true }
            if hasCJK && hasASCII { return .mixed }
        }
        if hasCJK { return count == 1 ? .singleChar : .chinesePhrase }
        return hasASCII ? .englishWord : (count == 1 ? .singleChar : .chinesePhrase)
    }

    public var languageCategory: UserWordLanguageCategory {
        switch self {
        case .chinesePhrase, .singleChar: return .chinese
        case .englishWord: return .english
        case .mixed: return .mixed
        }
    }
}

public struct UserFreqRecord: Sendable, Equatable {
    public var count: Int
    public var lastUsedTs: Int64
    public var category: UserMemoryCategory
    public init(count: Int, lastUsedTs: Int64, category: UserMemoryCategory) {
        self.count = count; self.lastUsedTs = lastUsedTs; self.category = category
    }
}

public struct UserMemoryFrequencyEntry: Sendable, Equatable {
    public let rawCode, text: String
    public let count: Int
    public let lastUsedTs: Int64
    public let category: UserMemoryCategory
    public init(rawCode: String, text: String, count: Int, lastUsedTs: Int64, category: UserMemoryCategory) {
        self.rawCode = rawCode; self.text = text; self.count = count; self.lastUsedTs = lastUsedTs; self.category = category
    }
}

public struct UserMemoryMarginEntry: Sendable, Equatable {
    public let appScope, prevToken, rawCode, text: String
    public let margin: Double
    public let count: Int
    public let lastUsedTs: Int64
    public init(appScope: String, prevToken: String, rawCode: String, text: String, margin: Double, count: Int, lastUsedTs: Int64) {
        self.appScope = appScope; self.prevToken = prevToken; self.rawCode = rawCode; self.text = text
        self.margin = margin; self.count = count; self.lastUsedTs = lastUsedTs
    }
}

public struct UserMemoryForgottenEntry: Sendable, Equatable {
    public let rawCode, text: String
    public let forgottenTs: Int64
    public init(rawCode: String, text: String, forgottenTs: Int64) {
        self.rawCode = rawCode; self.text = text; self.forgottenTs = forgottenTs
    }
}

public struct UserMemoryMigrationResult: Sendable, Equatable {
    public let migratedFreqRows, migratedMarginRows: Int
    public let skippedBecauseNotEmpty, legacyNotFound: Bool
    public init(migratedFreqRows: Int, migratedMarginRows: Int, skippedBecauseNotEmpty: Bool = false, legacyNotFound: Bool = false) {
        self.migratedFreqRows = migratedFreqRows; self.migratedMarginRows = migratedMarginRows
        self.skippedBecauseNotEmpty = skippedBecauseNotEmpty; self.legacyNotFound = legacyNotFound
    }
}

// MARK: - Immutable Read Snapshot

/// Immutable point-in-time snapshot of all dynamic user memory (`user_freq`, `userPhraseMemory`,
/// `user_context_margin`, `user_forgotten`, and sliding topic cache).
/// `MixedLatticeDecoder` grabs one snapshot reference per keystroke via `userMemory.snapshot()`
/// and performs ZERO locks across the entire lattice + rerank pass.
public final class UserMemorySnapshot: @unchecked Sendable {
    public struct MarginKey: Hashable, Sendable {
        public let appScope, prevToken, rawCode, text: String
        public init(appScope: String, prevToken: String, rawCode: String, text: String) {
            self.appScope = appScope; self.prevToken = prevToken; self.rawCode = rawCode; self.text = text
        }
    }

    public struct MarginRecord: Sendable, Equatable {
        public var margin: Double
        public var count: Int
        public var lastUsedTs: Int64
        public init(margin: Double, count: Int, lastUsedTs: Int64) {
            self.margin = margin; self.count = count; self.lastUsedTs = lastUsedTs
        }
    }

    public struct ForgottenKey: Hashable, Sendable {
        public let rawCode, text: String
        public init(rawCode: String, text: String) { self.rawCode = rawCode; self.text = text }
    }

    public struct TopicHit: Sendable, Equatable {
        public let seq: UInt64
        public let timestamp: TimeInterval
        public let weight: Double
        public init(seq: UInt64, timestamp: TimeInterval, weight: Double) {
            self.seq = seq; self.timestamp = timestamp; self.weight = weight
        }
    }

    public static let forgottenScorePenalty: Double = -18.0

    public let version: UInt64
    public let config: UserMemory.Config
    public let marginRawCodes: Set<String>
    public let hasUserMargins: Bool
    public let hasActiveTopics: Bool
    public let activeTopicCount: Int
    public let hasForgotten: Bool
    public let hasUserFreqOrPhrases: Bool
    public let userCodeLengthMask: UInt32
    public let marginCodeLengthMask: UInt32

    public var isEmpty: Bool {
        !hasUserFreqOrPhrases && !hasUserMargins && !hasForgotten && !hasActiveTopics
    }

    @inline(__always)
    public func mayHaveUserCode(length: Int) -> Bool {
        (hasUserFreqOrPhrases || hasForgotten) && (userCodeLengthMask & (1 &<< UInt32(min(max(length, 0), 31)))) != 0
    }

    @inline(__always)
    public func mayHaveMarginCode(length: Int) -> Bool {
        hasUserMargins && (marginCodeLengthMask & (1 &<< UInt32(min(max(length, 0), 31)))) != 0
    }

    fileprivate let userFreqByCode: [String: [String: UserFreqRecord]]
    fileprivate let userPhrasesByCode: [String: [LexiconEntry]]
    fileprivate let margins: [MarginKey: MarginRecord]
    fileprivate let forgottenTimestamps: [ForgottenKey: Int64]
    fileprivate let topicIndex: [String: [TopicHit]]
    fileprivate let phoneticValidator: UserMemory.PhoneticValidator
    fileprivate let nowProvider: @Sendable () -> Date

    fileprivate init(
        version: UInt64,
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
        self.version = version
        self.config = config
        self.userFreqByCode = userFreqByCode
        self.userPhrasesByCode = userPhrasesByCode
        self.margins = margins
        self.marginRawCodes = marginRawCodes
        self.hasUserMargins = !margins.isEmpty
        self.forgottenTimestamps = forgottenTimestamps
        self.hasForgotten = !forgottenTimestamps.isEmpty
        self.hasUserFreqOrPhrases = !userFreqByCode.isEmpty || !userPhrasesByCode.isEmpty
        var uMask: UInt32 = 0
        for code in userFreqByCode.keys { uMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        for code in userPhrasesByCode.keys { uMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        for k in forgottenTimestamps.keys { uMask |= (1 &<< UInt32(min(k.rawCode.utf8.count, 31))) }
        self.userCodeLengthMask = uMask
        var mMask: UInt32 = 0
        for code in marginRawCodes { mMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        self.marginCodeLengthMask = mMask
        self.topicIndex = topicIndex
        self.activeTopicCount = activeTopicCount
        self.hasActiveTopics = activeTopicCount > 0 && !topicIndex.isEmpty
        self.phoneticValidator = phoneticValidator
        self.nowProvider = nowProvider
    }

    // MARK: Fast O(1) Lookup APIs (Zero Locks)

    public func userFreqBoost(rawCode: String, text: String) -> UserFreqRecord? {
        userFreqByCode[rawCode.lowercased()]?[text]
    }

    public func userFreqBoosts(for rawCode: String) -> [String: UserFreqRecord] {
        userFreqByCode[rawCode.lowercased()] ?? [:]
    }

    public func userPhrases(for rawCode: String) -> [LexiconEntry] {
        let key = rawCode.lowercased()
        guard let phrases = userPhrasesByCode[key], !phrases.isEmpty else { return [] }
        return forgottenTimestamps.isEmpty ? phrases : phrases.filter { !isForgottenNormalized(rawCode: key, text: $0.text) }
    }

    public func userPhrases(matchingPrefix spPrefix: String, exactCodeLength: Int) -> [LexiconEntry] {
        let lower = spPrefix.lowercased()
        guard lower.count >= 2, exactCodeLength == lower.count + 1,
              let lastScalar = lower.unicodeScalars.last,
              lastScalar.value >= 97 && lastScalar.value <= 122,
              let nextScalar = UnicodeScalar(lastScalar.value + 1) else { return [] }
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
        for (text, rec) in boosts where rec.count > 0 && !isForgottenNormalized(rawCode: key, text: text) {
            if text.contains(where: MixedTextFormatter.isCJK) {
                if bestCN == nil || rec.lastUsedTs > bestCN!.lastUsedTs || (rec.lastUsedTs == bestCN!.lastUsedTs && rec.count > bestCN!.count) {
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
        return !key.isEmpty && !target.isEmpty && isForgottenNormalized(rawCode: key, text: target)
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
        guard !key.isEmpty, !target.isEmpty, marginRawCodes.contains(key),
              !isForgottenNormalized(rawCode: key, text: target) else { return 0.0 }

        let appScope = UserMemory.scopeKey(for: appPrior)
        let prevToken = UserMemory.extractPrevToken(from: precedingText)
        let nowTs = (now ?? nowProvider()).timeIntervalSince1970

        let appRec = bigramOnly ? nil : margins[MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: target)]
        let bigramRec = prevToken.isEmpty ? nil : margins[MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: target)]
        let globalRec = bigramOnly ? nil : margins[MarginKey(appScope: UserMemory.globalScope, prevToken: "", rawCode: key, text: target)]
        if appRec == nil && bigramRec == nil && globalRec == nil { return 0.0 }

        var unconditionedBonus = 0.0
        if let appRec { unconditionedBonus += config.appScopeWeight * appRec.margin * recencyDecay(lastUsedTs: appRec.lastUsedTs, nowTs: nowTs) }
        if let globalRec { unconditionedBonus += config.globalScopeWeight * globalRec.margin * recencyDecay(lastUsedTs: globalRec.lastUsedTs, nowTs: nowTs) }

        if UserMemory.isTwoCharSingleChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(max(0.0, unconditionedBonus), UserMemory.maxTwoCharSingleUnconditionedCombinedBonus)
        } else if unconditionedBonus > 0.0 && UserMemory.isSingleCharChineseCode(rawCode: key, text: target) {
            unconditionedBonus = min(unconditionedBonus, UserMemory.maxSingleCharUnconditionedCombinedBonus)
        }

        var bonus = unconditionedBonus
        if let bigramRec { bonus += config.bigramScopeWeight * bigramRec.margin * recencyDecay(lastUsedTs: bigramRec.lastUsedTs, nowTs: nowTs) }
        return bonus
    }

    /// Compute smooth exponentially-decayed topic relevance bonus for a candidate and its segments.
    public func cacheBonus(forCandidateText text: String, segments: [DecodedSegment] = [], now: Date? = nil) -> Double {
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
                if dt <= maxAge { rawDecaySum += hit.weight * exp(-dt / tau) }
            }
            if rawDecaySum > 0.0 {
                totalBonus += config.perTokenCacheWeight * (1.0 - exp(-rawDecaySum))
            }
        }
        return min(totalBonus, config.maxCacheBonus)
    }

    /// Apply user frequency boosts, optional learned Chinese user phrases (`includeUserChinesePhrases`),
    /// and forgotten/demoted penalties to a raw candidate list.
    /// Set `includeUserChinesePhrases = false` for English and mixed CN-EN lookups so user-coined
    /// Chinese phrases never pollute English/Mixed candidates and empty `baseEntries` returns `[]`.
    public func applyUserFreqBoosts(
        _ baseEntries: [LexiconEntry],
        rawCode: String,
        limit: Int,
        isSingleInitialKey: Bool = false,
        includeUserChinesePhrases: Bool = true
    ) -> [LexiconEntry] {
        guard limit > 0 else { return [] }
        if !includeUserChinesePhrases && !isSingleInitialKey && baseEntries.isEmpty { return [] }

        let key = rawCode.lowercased()
        let boosts = userFreqByCode[key] ?? [:]
        var results = baseEntries

        if includeUserChinesePhrases || isSingleInitialKey {
            if includeUserChinesePhrases, let phrases = userPhrasesByCode[key], !phrases.isEmpty {
                results.append(contentsOf: phrases)
            }
            if !boosts.isEmpty {
                let existingTexts = Set(results.map(\.text))
                for (text, rec) in boosts where rec.count > 0 && !existingTexts.contains(text) {
                    if isSingleInitialKey {
                        if text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK) {
                            results.append(LexiconEntry(text: text, weight: UserMemory.calibratedUserPhraseWeight(count: rec.count, charCount: 1), isEnglish: false))
                        }
                    } else if includeUserChinesePhrases,
                              UserMemory.isLearnableChineseEntry(rawCode: key, text: text),
                              phoneticValidator.passesGuard(rawCode: key, text: text) {
                        results.append(LexiconEntry(text: text, weight: UserMemory.calibratedUserPhraseWeight(count: rec.count, charCount: text.count), isEnglish: false))
                    }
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
            let isSingleCharCN = !entry.isEnglish && entry.text.count == 1 && entry.text.allSatisfy(MixedTextFormatter.isCJK)

            let boostedWeight: Double
            let scoreOffset: Double
            if forgotten || (rec?.count ?? 0) < 0 {
                boostedWeight = 1.0
                scoreOffset = Self.forgottenScorePenalty
            } else if let rec, rec.count > 0 {
                let recencyNorm = (maxTs > minTs && rec.lastUsedTs >= minTs) ? Double(rec.lastUsedTs - minTs) / tsSpan : 0.0
                if isSingleCharCN && isSingleInitialKey {
                    let targetWeight = maxBaseWeight * (1.06 + 0.015 * Double(min(rec.count, 8))) * (1.0 + 0.12 * recencyNorm)
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                } else if isSingleCharCN {
                    let targetWeight = entry.weight * (1.0 + 0.28 * log(1.0 + Double(min(rec.count, 32)))) * (1.0 + 0.06 * recencyNorm)
                    let dynamicCap = maxBaseWeight * (1.04 + 0.012 * Double(min(rec.count, 20))) * (1.0 + 0.03 * recencyNorm)
                    boostedWeight = min(max(entry.weight, targetWeight), min(dynamicCap, 900_000_000.0))
                } else {
                    let targetWeight = maxBaseWeight * (1.35 + 0.55 * Double(min(rec.count, 15))) * (1.0 + 0.08 * recencyNorm)
                    boostedWeight = min(max(entry.weight, targetWeight), 900_000_000.0)
                }
                scoreOffset = 0.0
            } else {
                boostedWeight = entry.weight
                scoreOffset = 0.0
            }

            let tuple = (
                entry: LexiconEntry(text: entry.text, weight: boostedWeight, isEnglish: entry.isEnglish, isProperNoun: entry.isProperNoun, scoreOffset: scoreOffset),
                baseWeight: entry.weight,
                isSingleCharCN: isSingleCharCN,
                userCount: forgotten ? -1 : (rec?.count ?? 0),
                lastUsedTs: rec?.lastUsedTs ?? 0
            )
            if let existing = bestByKey[dedupKey] {
                if existing.entry.score > tuple.entry.score { continue }
                if existing.entry.score == tuple.entry.score && existing.lastUsedTs >= tuple.lastUsedTs { continue }
            }
            bestByKey[dedupKey] = tuple
        }

        return bestByKey.values.sorted { lhs, rhs in
            if lhs.userCount > 0 && lhs.userCount == rhs.userCount && lhs.lastUsedTs != rhs.lastUsedTs {
                let allowEqualCountRecency: Bool
                if isSingleInitialKey || !(lhs.isSingleCharCN && rhs.isSingleCharCN) {
                    allowEqualCountRecency = true
                } else {
                    let hi = max(lhs.baseWeight, rhs.baseWeight)
                    let lo = max(min(lhs.baseWeight, rhs.baseWeight), 1.0)
                    allowEqualCountRecency = (hi / lo) <= 2.5
                }
                if allowEqualCountRecency { return lhs.lastUsedTs > rhs.lastUsedTs }
            }
            if lhs.entry.score != rhs.entry.score { return lhs.entry.score > rhs.entry.score }
            return lhs.entry.text < rhs.entry.text
        }.prefix(limit).map(\.entry)
    }

    public static func deduplicateOverlayEntries(_ entries: [LexiconEntry], limit: Int) -> [LexiconEntry] {
        guard limit > 0, !entries.isEmpty else { return [] }
        var bestByKey: [String: LexiconEntry] = [:]
        bestByKey.reserveCapacity(entries.count)
        for entry in entries {
            let key = entry.isEnglish ? entry.text.lowercased() : entry.text
            if let existing = bestByKey[key], existing.score >= entry.score { continue }
            bestByKey[key] = entry
        }
        return bestByKey.values.sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.text < $1.text
        }.prefix(limit).map { $0 }
    }

    // MARK: Inspection Helpers

    public func allUserFrequencyEntries() -> [UserMemoryFrequencyEntry] {
        var out: [UserMemoryFrequencyEntry] = []
        for (code, map) in userFreqByCode {
            for (text, rec) in map {
                out.append(UserMemoryFrequencyEntry(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category))
            }
        }
        return out.sorted {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if $0.count != $1.count { return $0.count > $1.count }
            return $0.rawCode < $1.rawCode
        }
    }

    public func allUserWordRecords() -> [UserWordRecord] {
        userFreqByCode.flatMap { code, map in
            map.map { text, rec in
                UserWordRecord(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category.languageCategory)
            }
        }
    }

    public func allMarginEntries() -> [UserMemoryMarginEntry] {
        margins.map { key, rec in
            UserMemoryMarginEntry(appScope: key.appScope, prevToken: key.prevToken, rawCode: key.rawCode, text: key.text, margin: rec.margin, count: rec.count, lastUsedTs: rec.lastUsedTs)
        }.sorted {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if abs($0.margin) != abs($1.margin) { return abs($0.margin) > abs($1.margin) }
            if $0.rawCode != $1.rawCode { return $0.rawCode < $1.rawCode }
            if $0.appScope != $1.appScope { return $0.appScope < $1.appScope }
            return $0.text < $1.text
        }
    }

    public func allForgottenEntries() -> [UserMemoryForgottenEntry] {
        forgottenTimestamps.map { UserMemoryForgottenEntry(rawCode: $0.key.rawCode, text: $0.key.text, forgottenTs: $0.value) }.sorted {
            if $0.forgottenTs != $1.forgottenTs { return $0.forgottenTs > $1.forgottenTs }
            if $0.rawCode != $1.rawCode { return $0.rawCode < $1.rawCode }
            return $0.text < $1.text
        }
    }

    @inline(__always)
    private func isForgottenNormalized(rawCode: String, text: String) -> Bool {
        if forgottenTimestamps[ForgottenKey(rawCode: rawCode, text: text)] != nil { return true }
        return (userFreqByCode[rawCode]?[text]?.count ?? 0) < 0
    }

    @inline(__always)
    private func recencyDecay(lastUsedTs: Int64, nowTs: TimeInterval) -> Double {
        exp(-max(0.0, nowTs - Double(lastUsedTs)) / config.marginHalfLifeSeconds)
    }
}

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
    fileprivate static let maxSingleCharUnconditionedAppMargin = 1.0
    fileprivate static let maxSingleCharUnconditionedGlobalMargin = 0.8
    fileprivate static let maxSingleCharUnconditionedCombinedBonus = 1.2
    fileprivate static let maxTwoCharSingleUnconditionedAppMargin = 0.30
    fileprivate static let maxTwoCharSingleUnconditionedGlobalMargin = 0.20
    fileprivate static let maxTwoCharSingleUnconditionedCombinedBonus = 0.35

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

        let snap = UserMemorySnapshot(
            version: 1,
            config: config,
            userFreqByCode: userFreqByCode,
            userPhrasesByCode: userPhrasesByCode,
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
    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil
    ) {
        recordSelectionWithFeedbackInternal(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior,
            now: now,
            updateUserFreq: true
        )
    }

    func recordMarginAndTopicFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced,
        now: Date? = nil
    ) {
        recordSelectionWithFeedbackInternal(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior,
            now: now,
            updateUserFreq: false
        )
    }

    private func recordSelectionWithFeedbackInternal(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior,
        now: Date?,
        updateUserFreq: Bool
    ) {
        guard let (key, chosen) = Self.normalizedPair(rawCode, chosenText) else { return }
        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)
        let isScopedShortEnAcronym = Self.isAppScopedShortEnAcronym(rawCode: key, text: chosen, appPrior: appPrior)
        let uniqueSkipped = Self.deduplicatedSkipped(skippedTopTexts, excluding: chosen)

        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let shouldUpdateUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            let effectiveNow = now ?? _nowProvider()
            let nowTs = Int64(effectiveNow.timeIntervalSince1970)
            let topicTs = effectiveNow.timeIntervalSince1970

            if updateUserFreq && !isScopedShortEnAcronym {
                applyUserFreqSelectionLocked(rawCode: key, text: chosen, timestamp: nowTs, ops: &ops)
            }

            if shouldUpdateUnconditioned {
                let appMax = isTwoCharSingleCn ? min(config.maxPositiveMargin, Self.maxTwoCharSingleUnconditionedAppMargin)
                    : (isSingleCharCn ? min(config.maxPositiveMargin, Self.maxSingleCharUnconditionedAppMargin) : config.maxPositiveMargin)
                let appStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.25) : config.positiveStepEta
                let appKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen)
                ops.append(.upsertMargin(appKey, applyMarginDeltaLocked(for: appKey, delta: appStep, countDelta: 1, maxMargin: appMax, nowTs: nowTs)))
            }
            if !prevToken.isEmpty {
                let bigramKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen)
                ops.append(.upsertMargin(bigramKey, applyMarginDeltaLocked(for: bigramKey, delta: config.positiveStepEta, countDelta: 1, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
            }
            if !isScopedShortEnAcronym && shouldUpdateUnconditioned {
                let globalMax = isTwoCharSingleCn ? min(config.maxGlobalPositiveMargin, Self.maxTwoCharSingleUnconditionedGlobalMargin)
                    : (isSingleCharCn ? min(config.maxGlobalPositiveMargin, Self.maxSingleCharUnconditionedGlobalMargin) : config.maxGlobalPositiveMargin)
                let globalStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.20) : config.positiveStepEta
                let globalKey = UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen)
                ops.append(.upsertMargin(globalKey, applyMarginDeltaLocked(for: globalKey, delta: globalStep, countDelta: 1, maxMargin: globalMax, nowTs: nowTs)))
            }

            for skipped in uniqueSkipped {
                if !Self.isTwoCharSingleChineseCode(rawCode: key, text: skipped) {
                    let skipAppKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped)
                    ops.append(.upsertMargin(skipAppKey, applyMarginDeltaLocked(for: skipAppKey, delta: -config.negativeStepEta, countDelta: 0, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
                }
                if !prevToken.isEmpty {
                    let skipBigramKey = UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped)
                    ops.append(.upsertMargin(skipBigramKey, applyMarginDeltaLocked(for: skipBigramKey, delta: -config.negativeStepEta, countDelta: 0, maxMargin: config.maxPositiveMargin, nowTs: nowTs)))
                }
            }

            if !isScopedShortEnAcronym {
                let topicTokens = Self.extractTopicTokens(from: chosen)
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
        revertSelectionWithFeedbackInternal(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior,
            updateUserFreq: true
        )
    }

    func revertMarginAndTopicFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        revertSelectionWithFeedbackInternal(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior,
            updateUserFreq: false
        )
    }

    private func revertSelectionWithFeedbackInternal(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior,
        updateUserFreq: Bool
    ) {
        guard let (key, chosen) = Self.normalizedPair(rawCode, chosenText) else { return }
        let appScope = Self.scopeKey(for: appPrior)
        let prevToken = Self.extractPrevToken(from: precedingText)
        let isScopedShortEnAcronym = Self.isAppScopedShortEnAcronym(rawCode: key, text: chosen, appPrior: appPrior)
        let uniqueSkipped = Self.deduplicatedSkipped(skippedTopTexts, excluding: chosen)

        let isSingleCharCn = Self.isSingleCharChineseCode(rawCode: key, text: chosen)
        let isTwoCharSingleCn = Self.isTwoCharSingleChineseCode(rawCode: key, text: chosen)
        let shouldRevertUnconditioned = !isSingleCharCn || !uniqueSkipped.isEmpty

        var ops: [SQLitePersistenceEngine.WriteOp] = []
        mutationLock.withLock {
            if updateUserFreq && !isScopedShortEnAcronym { revertUserFreqSelectionLocked(rawCode: key, text: chosen, ops: &ops) }
            if shouldRevertUnconditioned {
                let appStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.25) : config.positiveStepEta
                revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: chosen), delta: -appStep, countDelta: -1, ops: &ops)
            }
            if !prevToken.isEmpty {
                revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: chosen), delta: -config.positiveStepEta, countDelta: -1, ops: &ops)
            }
            if !isScopedShortEnAcronym && shouldRevertUnconditioned {
                let globalStep = isTwoCharSingleCn ? min(config.positiveStepEta, 0.20) : config.positiveStepEta
                revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: Self.globalScope, prevToken: "", rawCode: key, text: chosen), delta: -globalStep, countDelta: -1, ops: &ops)
            }
            for skipped in uniqueSkipped {
                if !Self.isTwoCharSingleChineseCode(rawCode: key, text: skipped) {
                    revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: skipped), delta: config.negativeStepEta, countDelta: 0, ops: &ops)
                }
                if !prevToken.isEmpty {
                    revertMarginLocked(for: UserMemorySnapshot.MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: skipped), delta: config.negativeStepEta, countDelta: 0, ops: &ops)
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
        forgetSelectionInternal(rawCode: rawCode, selectedText: selectedText, isBuiltIn: isBuiltIn, appPrior: appPrior, timestamp: timestamp, updateUserFreqAndForgotten: true)
    }

    func forgetMarginsOnly(rawCode: String, text: String, appPrior: AppLanguagePrior? = nil) {
        forgetSelectionInternal(rawCode: rawCode, selectedText: text, isBuiltIn: false, appPrior: appPrior, timestamp: nil, updateUserFreqAndForgotten: false)
    }

    private func forgetSelectionInternal(
        rawCode: String,
        selectedText: String,
        isBuiltIn: Bool,
        appPrior: AppLanguagePrior?,
        timestamp: Int64?,
        updateUserFreqAndForgotten: Bool
    ) {
        guard let (key, text) = Self.normalizedPair(rawCode, selectedText) else { return }
        let targetScope = appPrior.map { Self.scopeKey(for: $0) }
        var ops: [SQLitePersistenceEngine.WriteOp] = []

        mutationLock.withLock {
            let nowTs = timestamp ?? Int64(_nowProvider().timeIntervalSince1970)
            if updateUserFreqAndForgotten {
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
    public func marginRawCodesSnapshot() -> Set<String> { snapshot().marginRawCodes }
    public func allUserFrequencyEntries() -> [UserMemoryFrequencyEntry] { snapshot().allUserFrequencyEntries() }
    public func snapshotMarginEntries() -> [UserMemoryMarginEntry] { snapshot().allMarginEntries() }

    public func clearAll() {
        mutationLock.withLock {
            userFreqByCode.removeAll(); userPhrasesByCode.removeAll()
            margins.removeAll(); marginRawCodes.removeAll()
            forgottenTimestamps.removeAll(); topicIndex.removeAll()
            topicQueue.removeAll(); topicQueueHead = 0; activeTopicCount = 0
            publishSnapshotLocked()
        }
        persistence?.enqueue([.clearAll])
    }

    public func flushSync() { persistence?.flushSync() }

    /// Replace in-memory `user_freq` rows directly (used by legacy `LexiconStore` delegation without altering `lexicon.sqlite`).
    func replaceUserFreqRows(_ rows: [(rawCode: String, text: String, count: Int, lastUsedTs: Int64)]) {
        mutationLock.withLock {
            var fresh: [String: [String: UserFreqRecord]] = [:]
            var freshForgotten: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
            for row in rows {
                let code = row.rawCode.lowercased()
                let rec = UserFreqRecord(count: row.count, lastUsedTs: row.lastUsedTs, category: UserMemoryCategory.classify(row.text))
                fresh[code, default: [:]][row.text] = rec
                if row.count < 0 {
                    freshForgotten[UserMemorySnapshot.ForgottenKey(rawCode: code, text: row.text)] = row.lastUsedTs
                }
            }
            userFreqByCode = fresh
            forgottenTimestamps = freshForgotten
            userPhrasesByCode = Self.buildUserPhrases(from: fresh, forgotten: freshForgotten, validator: phoneticValidator)
            publishSnapshotLocked()
        }
    }

    public func reloadFromDB() {
        guard let persistence else { return }
        persistence.flushSync()
        applyLoadedData(persistence.loadAllSync())
    }

    /// Idempotently copy `user_freq` and `user_context_margin` from a legacy `lexicon.sqlite`
    /// into `user.sqlite` when `user.sqlite` is empty/new.
    @discardableResult
    public func migrateFromLegacySQLite(legacyURL: URL) -> UserMemoryMigrationResult {
        guard let persistence, FileManager.default.fileExists(atPath: legacyURL.path) else {
            return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
        }
        persistence.flushSync()
        let result = persistence.migrateFromLegacySync(legacyURL: legacyURL)
        if result.migratedFreqRows > 0 || result.migratedMarginRows > 0 {
            applyLoadedData(persistence.loadAllSync())
        }
        return result
    }

    // MARK: - Private Mutation Helpers (Must hold `mutationLock`)

    private func applyLoadedData(_ loaded: SQLitePersistenceEngine.LoadedData) {
        mutationLock.withLock {
            userFreqByCode = loaded.freq
            margins = loaded.margins
            marginRawCodes = Set(loaded.margins.keys.map(\.rawCode))
            forgottenTimestamps = loaded.forgotten
            userPhrasesByCode = Self.buildUserPhrases(from: loaded.freq, forgotten: loaded.forgotten, validator: phoneticValidator)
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
        userPhrasesByCode[rawCode] = list.isEmpty ? nil : list
    }

    private func upsertUserPhraseInMemoryLocked(rawCode: String, text: String, count: Int) {
        guard Self.isLearnableUserChinesePhrase(rawCode: rawCode, text: text),
              phoneticValidator.passesGuard(rawCode: rawCode, text: text) else { return }
        let entry = LexiconEntry(text: text, weight: Self.calibratedUserPhraseWeight(count: count, charCount: text.count), isEnglish: false)
        var list = userPhrasesByCode[rawCode] ?? []
        if let idx = list.firstIndex(where: { $0.text == text }) { list[idx] = entry } else { list.append(entry) }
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

    // MARK: - Shared Classification & Token Helpers

    public static func scopeKey(for appPrior: AppLanguagePrior) -> String {
        switch appPrior {
        case .englishHeavy: return "englishHeavy"
        case .chineseHeavy: return "chineseHeavy"
        case .balanced: return "balanced"
        }
    }

    private static func normalizedPair(_ rawCode: String, _ text: String) -> (String, String)? {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return (key.isEmpty || target.isEmpty) ? nil : (key, target)
    }

    private static func deduplicatedSkipped(_ rawList: [String], excluding chosen: String) -> [String] {
        var seen: Set<String> = [chosen]
        return rawList.compactMap { raw in
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            return (!trimmed.isEmpty && seen.insert(trimmed).inserted) ? trimmed : nil
        }
    }

    private static func isAppScopedShortEnAcronym(rawCode: String, text: String, appPrior: AppLanguagePrior) -> Bool {
        appPrior != .balanced
            && CandidateReranker.highConflictShortAcronyms.contains(rawCode)
            && !text.contains(where: MixedTextFormatter.isCJK)
    }

    static func isSingleCharChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count <= 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isTwoCharSingleChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count == 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isLearnableChineseEntry(rawCode: String, text: String) -> Bool {
        !rawCode.isEmpty && rawCode.count <= 16 && rawCode.count % 2 == 0
            && rawCode.allSatisfy { $0.isASCII && $0.isLowercase }
            && text.count == rawCode.count / 2 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isLearnableUserChinesePhrase(rawCode: String, text: String) -> Bool {
        rawCode.count >= 4 && isLearnableChineseEntry(rawCode: rawCode, text: text)
    }

    static func calibratedUserPhraseWeight(count: Int, charCount: Int) -> Double {
        guard charCount >= 2 else { return 50_000.0 }
        return min(450_000.0 * (1.0 + 0.5 * Double(max(1, min(count, 20)) - 1)), 80_000_000.0)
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
            var rev: [Character] = []
            for ch in trimmed.reversed() {
                guard MixedTextFormatter.isCJK(ch) else { break }
                rev.append(ch)
                if rev.count == 2 { break }
            }
            return String(rev.reversed())
        }
        if isEnglishTokenChar(last) {
            var rev: [Character] = []
            for ch in trimmed.reversed() {
                guard isEnglishTokenChar(ch) else { break }
                rev.append(ch)
                if rev.count == 32 { break }
            }
            let word = String(rev.reversed()).lowercased()
            return word.contains(where: { $0.isLetter }) ? word : ""
        }
        return ""
    }

    private struct ExtractedToken { let key: String; let weight: Double }

    private static func extractTopicTokens(from text: String) -> [ExtractedToken] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text), n = chars.count
        var out: [ExtractedToken] = [], i = 0

        while i < n {
            let ch = chars[i]
            if ch.isASCII && ch.isLetter && (i + 1 < n) && MixedTextFormatter.isCJK(chars[i + 1]) {
                var end = i + 2
                while end < n && MixedTextFormatter.isCJK(chars[end]) && (end - i) < 4 { end += 1 }
                out.append(ExtractedToken(key: String(chars[i..<end]).lowercased(), weight: 1.0))
                i = end; continue
            }
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                var end = i + 1
                while end < n && (isEnglishTokenChar(chars[end]) || (chars[end] == "." && end + 1 < n && (chars[end + 1].isLetter || chars[end + 1].isNumber))) {
                    end += 1
                }
                let raw = String(chars[i..<end]).trimmingCharacters(in: CharacterSet(charactersIn: ".-_"))
                if raw.count >= 2 && raw.contains(where: { $0.isLetter }) {
                    let lower = raw.lowercased()
                    if !englishStopwords.contains(lower) {
                        out.append(ExtractedToken(key: lower, weight: 1.0))
                        for sub in extractEnglishSubtokens(from: raw) where sub != lower && !englishStopwords.contains(sub) {
                            out.append(ExtractedToken(key: sub, weight: 0.6))
                        }
                    }
                }
                i = end; continue
            }
            if MixedTextFormatter.isCJK(ch) && !chineseStopChars.contains(ch) {
                var end = i + 1
                while end < n && MixedTextFormatter.isCJK(chars[end]) && !chineseStopChars.contains(chars[end]) { end += 1 }
                let len = end - i
                if len >= 2 && len <= 4 {
                    out.append(ExtractedToken(key: String(chars[i..<end]), weight: 1.0))
                } else if len > 4 {
                    for start in i..<(end - 1) {
                        out.append(ExtractedToken(key: String(chars[start..<(start + 2)]), weight: 0.35))
                        if start + 2 < end { out.append(ExtractedToken(key: String(chars[start..<(start + 3)]), weight: 0.45)) }
                    }
                }
                i = end; continue
            }
            i += 1
        }
        return out
    }

    private static func extractEnglishSubtokens(from raw: String) -> [String] {
        var subtokens: [String] = []
        for part in raw.split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == "." }) {
            let chars = Array(part)
            guard chars.count >= 2 else { continue }
            var start = 0
            for idx in 1..<chars.count {
                let prev = chars[idx - 1], cur = chars[idx]
                if (prev.isLowercase && cur.isUppercase) || (prev.isUppercase && cur.isUppercase && idx + 1 < chars.count && chars[idx + 1].isLowercase) {
                    let slice = String(chars[start..<idx]).lowercased()
                    if slice.count >= 2 && slice.contains(where: { $0.isLetter }) { subtokens.append(slice) }
                    start = idx
                }
            }
            let tail = String(chars[start..<chars.count]).lowercased()
            if tail.count >= 2 && tail.contains(where: { $0.isLetter }) { subtokens.append(tail) }
        }
        return Array(Set(subtokens))
    }

    static func extractCandidateQueryKeys(text: String, segments: [DecodedSegment]) -> [String] {
        var seen: Set<String> = [], keys: [String] = []
        func addKey(_ raw: String) {
            let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if normalized.count >= 2 && seen.insert(normalized).inserted { keys.append(normalized) }
        }
        if segments.isEmpty {
            for token in extractTopicTokens(from: text) { addKey(token.key) }
            return keys
        }
        for seg in segments where seg.isEnglish || seg.text.count >= 2 { addKey(seg.text) }
        for idx in 0..<segments.count where !segments[idx].isEnglish {
            var merged = segments[idx].text
            var next = idx + 1
            while next < segments.count && !segments[next].isEnglish && merged.count < 4 {
                merged += segments[next].text
                if merged.count >= 2 && merged.count <= 4 { addKey(merged) }
                next += 1
            }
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

    private enum SQLParam { case text(String), int(Int32), int64(Int64), double(Double) }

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
        guard sqlite3_open_v2(url.path, &openedDB, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nil) == SQLITE_OK, let openedDB else {
            if let openedDB { sqlite3_close(openedDB) }
            return nil
        }
        self.db = openedDB
        sqlite3_exec(openedDB, "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA busy_timeout = 2000; PRAGMA temp_store = MEMORY;", nil, nil, nil)
        sqlite3_exec(openedDB, """
        CREATE TABLE IF NOT EXISTS user_freq (
            raw_code TEXT NOT NULL, selected_text TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1,
            last_used_ts INTEGER NOT NULL DEFAULT 0, category INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (raw_code, selected_text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent ON user_freq (category, last_used_ts DESC);
        CREATE TABLE IF NOT EXISTS user_context_margin (
            app_scope TEXT NOT NULL, prev_token TEXT NOT NULL, raw_code TEXT NOT NULL, text TEXT NOT NULL,
            margin REAL NOT NULL, count INTEGER NOT NULL, last_used_ts INTEGER NOT NULL,
            PRIMARY KEY (app_scope, prev_token, raw_code, text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_context_margin_code ON user_context_margin (raw_code);
        CREATE TABLE IF NOT EXISTS user_forgotten (
            raw_code TEXT NOT NULL, text TEXT NOT NULL, forgotten_ts INTEGER NOT NULL, PRIMARY KEY (raw_code, text)
        );
        """, nil, nil, nil)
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
                    hasCategory = true; break
                }
            }
        }
        if !hasCategory {
            sqlite3_exec(db, "ALTER TABLE user_freq ADD COLUMN category INTEGER NOT NULL DEFAULT 0;", nil, nil, nil)
            sqlite3_exec(db, "CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent ON user_freq (category, last_used_ts DESC);", nil, nil, nil)
        }
    }

    private func prepareStatements(db: OpaquePointer) {
        sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?) ON CONFLICT(raw_code, selected_text) DO UPDATE SET count = excluded.count, last_used_ts = excluded.last_used_ts, category = excluded.category;", -1, &upsertUserFreqStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;", -1, &deleteUserFreqStmt, nil)
        sqlite3_prepare_v2(db, "INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(app_scope, prev_token, raw_code, text) DO UPDATE SET margin = excluded.margin, count = excluded.count, last_used_ts = excluded.last_used_ts;", -1, &upsertMarginStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE app_scope = ? AND prev_token = ? AND raw_code = ? AND text = ?;", -1, &deleteMarginStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;", -1, &deleteMarginsByCodeTextStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE app_scope = ? AND raw_code = ? AND text = ?;", -1, &deleteMarginsByScopeCodeTextStmt, nil)
        sqlite3_prepare_v2(db, "INSERT INTO user_forgotten (raw_code, text, forgotten_ts) VALUES (?, ?, ?) ON CONFLICT(raw_code, text) DO UPDATE SET forgotten_ts = excluded.forgotten_ts;", -1, &upsertForgottenStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_forgotten WHERE raw_code = ? AND text = ?;", -1, &deleteForgottenStmt, nil)
    }

    func loadAllSync() -> LoadedData {
        queue.sync {
            guard let db else { return LoadedData() }
            var out = LoadedData()
            queryRows(db: db, sql: "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                let text = String(cString: c1)
                let cat = UserMemoryCategory(rawValue: sqlite3_column_int(stmt, 4)) ?? UserMemoryCategory.classify(text)
                out.freq[String(cString: c0).lowercased(), default: [:]][text] = UserFreqRecord(count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: cat)
            }
            queryRows(db: db, sql: "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1),
                      let c2 = sqlite3_column_text(stmt, 2), let c3 = sqlite3_column_text(stmt, 3) else { return }
                let key = UserMemorySnapshot.MarginKey(appScope: String(cString: c0), prevToken: String(cString: c1), rawCode: String(cString: c2).lowercased(), text: String(cString: c3))
                out.margins[key] = UserMemorySnapshot.MarginRecord(margin: sqlite3_column_double(stmt, 4), count: Int(sqlite3_column_int64(stmt, 5)), lastUsedTs: sqlite3_column_int64(stmt, 6))
            }
            queryRows(db: db, sql: "SELECT raw_code, text, forgotten_ts FROM user_forgotten;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                out.forgotten[UserMemorySnapshot.ForgottenKey(rawCode: String(cString: c0).lowercased(), text: String(cString: c1))] = sqlite3_column_int64(stmt, 2)
            }
            return out
        }
    }

    func enqueue(_ ops: [WriteOp]) {
        guard !ops.isEmpty else { return }
        let shouldSchedule: Bool = pendingLock.withLock {
            guard !isClosed else { return false }
            pendingOps.append(contentsOf: ops)
            if !flushScheduled { flushScheduled = true; return true }
            return false
        }
        if shouldSchedule {
            queue.async { [weak self] in self?.drainAndCommitOnQueue() }
        }
    }

    func flushSync() { queue.sync { drainAndCommitOnQueue() } }

    func shutdownSync() {
        pendingLock.withLock { isClosed = true }
        queue.sync {
            drainAndCommitOnQueue()
            for stmt in [upsertUserFreqStmt, deleteUserFreqStmt, upsertMarginStmt, deleteMarginStmt,
                         deleteMarginsByCodeTextStmt, deleteMarginsByScopeCodeTextStmt, upsertForgottenStmt, deleteForgottenStmt] {
                if let stmt { sqlite3_finalize(stmt) }
            }
            upsertUserFreqStmt = nil; deleteUserFreqStmt = nil; upsertMarginStmt = nil; deleteMarginStmt = nil
            deleteMarginsByCodeTextStmt = nil; deleteMarginsByScopeCodeTextStmt = nil; upsertForgottenStmt = nil; deleteForgottenStmt = nil
            if let db { sqlite3_close(db); self.db = nil }
        }
    }

    func migrateFromLegacySync(legacyURL: URL) -> UserMemoryMigrationResult {
        queue.sync {
            guard let db else { return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0) }
            if tableHasRows(db: db, table: "user_freq") || tableHasRows(db: db, table: "user_context_margin") || tableHasRows(db: db, table: "user_forgotten") {
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, skippedBecauseNotEmpty: true)
            }
            var legacyDB: OpaquePointer?
            guard sqlite3_open_v2(legacyURL.path, &legacyDB, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let legacyDB else {
                if let legacyDB { sqlite3_close(legacyDB) }
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
            }
            defer { sqlite3_close(legacyDB) }
            sqlite3_exec(legacyDB, "PRAGMA busy_timeout = 2000;", nil, nil, nil)

            var freqRows: [(String, String, UserFreqRecord)] = []
            queryRows(db: legacyDB, sql: "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                let text = String(cString: c1)
                freqRows.append((String(cString: c0).lowercased(), text, UserFreqRecord(count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: UserMemoryCategory.classify(text))))
            }
            var marginRows: [(UserMemorySnapshot.MarginKey, UserMemorySnapshot.MarginRecord)] = []
            queryRows(db: legacyDB, sql: "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1),
                      let c2 = sqlite3_column_text(stmt, 2), let c3 = sqlite3_column_text(stmt, 3) else { return }
                let key = UserMemorySnapshot.MarginKey(appScope: String(cString: c0), prevToken: String(cString: c1), rawCode: String(cString: c2).lowercased(), text: String(cString: c3))
                marginRows.append((key, UserMemorySnapshot.MarginRecord(margin: sqlite3_column_double(stmt, 4), count: Int(sqlite3_column_int64(stmt, 5)), lastUsedTs: sqlite3_column_int64(stmt, 6))))
            }
            guard !freqRows.isEmpty || !marginRows.isEmpty else { return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0) }

            sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
            for (code, text, rec) in freqRows { exec(upsertUserFreqStmt, [.text(code), .text(text), .int64(Int64(rec.count)), .int64(rec.lastUsedTs), .int(rec.category.rawValue)]) }
            for (key, rec) in marginRows { exec(upsertMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text), .double(rec.margin), .int64(Int64(rec.count)), .int64(rec.lastUsedTs)]) }
            sqlite3_exec(db, "COMMIT;", nil, nil, nil)
            return UserMemoryMigrationResult(migratedFreqRows: freqRows.count, migratedMarginRows: marginRows.count)
        }
    }

    private func queryRows(db: OpaquePointer, sql: String, body: (OpaquePointer) -> Void) {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
        defer { sqlite3_finalize(stmt) }
        while sqlite3_step(stmt) == SQLITE_ROW { body(stmt) }
    }

    private func tableHasRows(db: OpaquePointer, table: String) -> Bool {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT 1 FROM \(table) LIMIT 1;", -1, &stmt, nil) == SQLITE_OK else { return false }
        defer { sqlite3_finalize(stmt) }
        return sqlite3_step(stmt) == SQLITE_ROW
    }

    private func drainAndCommitOnQueue() {
        var batch: [WriteOp] = pendingLock.withLock {
            flushScheduled = false
            guard !pendingOps.isEmpty else { return [] }
            let drained = pendingOps
            pendingOps.removeAll(keepingCapacity: true)
            return drained
        }
        guard !batch.isEmpty, let db else { return }

        if let lastClearIdx = batch.lastIndex(where: { if case .clearAll = $0 { return true }; return false }) {
            batch = [.clearAll] + Array(batch[(lastClearIdx + 1)...])
        }

        sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
        for op in batch {
            switch op {
            case let .upsertUserFreq(code, text, rec):
                exec(upsertUserFreqStmt, [.text(code), .text(text), .int64(Int64(rec.count)), .int64(rec.lastUsedTs), .int(rec.category.rawValue)])
            case let .deleteUserFreq(code, text):
                exec(deleteUserFreqStmt, [.text(code), .text(text)])
            case let .upsertMargin(key, rec):
                exec(upsertMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text), .double(rec.margin), .int64(Int64(rec.count)), .int64(rec.lastUsedTs)])
            case let .deleteMargin(key):
                exec(deleteMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text)])
            case let .deleteMarginsByCodeText(code, text):
                exec(deleteMarginsByCodeTextStmt, [.text(code), .text(text)])
            case let .deleteMarginsByScopeCodeText(scope, code, text):
                exec(deleteMarginsByScopeCodeTextStmt, [.text(scope), .text(code), .text(text)])
            case let .upsertForgotten(code, text, ts):
                exec(upsertForgottenStmt, [.text(code), .text(text), .int64(ts)])
            case let .deleteForgotten(code, text):
                exec(deleteForgottenStmt, [.text(code), .text(text)])
            case .clearAll:
                sqlite3_exec(db, "DELETE FROM user_freq; DELETE FROM user_context_margin; DELETE FROM user_forgotten;", nil, nil, nil)
            }
        }
        sqlite3_exec(db, "COMMIT;", nil, nil, nil)
    }

    private func exec(_ stmt: OpaquePointer?, _ params: [SQLParam]) {
        guard let stmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        for (idx, param) in params.enumerated() {
            let bindIdx = Int32(idx + 1)
            switch param {
            case let .text(s): _ = s.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, Self.sqliteTransient) }
            case let .int(v): sqlite3_bind_int(stmt, bindIdx, v)
            case let .int64(v): sqlite3_bind_int64(stmt, bindIdx, v)
            case let .double(v): sqlite3_bind_double(stmt, bindIdx, v)
            }
        }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }
}

// MARK: - Category-Indexed PersonalLexiconQuery (Zero UDFs)

/// Clean category-indexed summary & pagination APIs for `MixedInputManager` and tests.
/// Operates either in-memory on `UserMemorySnapshot` or directly against `user.sqlite` using
/// the indexed `category INTEGER` column with ZERO SQLite C-callback UDFs.
public enum PersonalLexiconQuery {
    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    public static func fetchSummary(from snapshot: UserMemorySnapshot, topLimit: Int = 10) -> UserLexiconSummary {
        summarize(records: snapshot.allUserWordRecords(), marginCount: snapshot.allMarginEntries().count, topLimit: topLimit)
    }

    public static func fetchPage(
        from snapshot: UserMemorySnapshot,
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50
    ) -> PageResult<UserWordRecord> {
        paginate(records: snapshot.allUserWordRecords(), query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
    }

    private static func summarize(records: [UserWordRecord], marginCount: Int, topLimit: Int) -> UserLexiconSummary {
        var total = 0, active = 0, demoted = 0, selections = 0, maxCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var activeRecords: [UserWordRecord] = []
        for record in records {
            total += 1
            if record.isDemoted { demoted += 1; continue }
            active += 1; selections += record.count; maxCount = max(maxCount, record.count)
            languageCounts[record.category, default: 0] += 1
            if record.count > 0 { activeRecords.append(record) }
        }
        return UserLexiconSummary(
            totalWordCount: total,
            activeWordCount: active,
            demotedWordCount: demoted,
            totalSelections: selections,
            maxWordCount: maxCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: TopWordBarLayout.buildEntries(from: activeRecords, limit: topLimit)
        )
    }

    private static func paginate(
        records: [UserWordRecord],
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = records.filter { item in
            switch filter {
            case .all: break
            case .chinese: if item.isDemoted || item.category != .chinese { return false }
            case .english: if item.isDemoted || item.category != .english { return false }
            case .mixed: if item.isDemoted || item.category != .mixed { return false }
            case .demoted: if !item.isDemoted { return false }
            }
            return q.isEmpty || item.text.lowercased().contains(q) || item.rawCode.contains(q)
        }.sorted { lhs, rhs in
            switch sort {
            case .frequency:
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                return lhs.text != rhs.text ? lhs.text < rhs.text : lhs.rawCode < rhs.rawCode
            case .recent:
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs.text != rhs.text ? lhs.text < rhs.text : lhs.rawCode < rhs.rawCode
            case .code:
                if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs.text < rhs.text
            }
        }
        return Paginator.slice(filtered, pageIndex: pageIndex, pageSize: pageSize)
    }

    public static func fetchSummary(fromDatabaseAt dbURL: URL, topLimit: Int = 10) -> UserLexiconSummary {
        withReadOnlyDB(at: dbURL) { fetchSummary(handle: $0, topLimit: topLimit) } ?? .empty
    }

    public static func fetchSummary(handle: OpaquePointer, topLimit: Int = 10) -> UserLexiconSummary {
        guard hasCategoryColumn(handle: handle) else {
            return fetchLegacySummary(handle: handle, topLimit: topLimit)
        }
        var total = 0, active = 0, demoted = 0, selections = 0, maxCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var aggStmt: OpaquePointer?
        let aggSQL = """
        SELECT category, SUM(CASE WHEN count < 0 THEN 1 ELSE 0 END), SUM(CASE WHEN count >= 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN count >= 0 THEN count ELSE 0 END), MAX(CASE WHEN count >= 0 THEN count ELSE 0 END)
        FROM user_freq GROUP BY category;
        """
        if sqlite3_prepare_v2(handle, aggSQL, -1, &aggStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(aggStmt) }
            while sqlite3_step(aggStmt) == SQLITE_ROW {
                let catRaw = sqlite3_column_int(aggStmt, 0)
                let d = Int(sqlite3_column_int64(aggStmt, 1)), a = Int(sqlite3_column_int64(aggStmt, 2))
                demoted += d; active += a; total += d + a
                selections += Int(sqlite3_column_int64(aggStmt, 3))
                maxCount = max(maxCount, Int(sqlite3_column_int64(aggStmt, 4)))
                if a > 0 {
                    let langCat = (UserMemoryCategory(rawValue: catRaw) ?? .chinesePhrase).languageCategory
                    languageCounts[langCat, default: 0] += a
                }
            }
        }

        var topRecords: [UserWordRecord] = []
        if topLimit > 0 {
            var topStmt: OpaquePointer?
            let topSQL = "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE count > 0 ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT ?;"
            if sqlite3_prepare_v2(handle, topSQL, -1, &topStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(topStmt) }
                sqlite3_bind_int64(topStmt, 1, Int64(topLimit))
                while sqlite3_step(topStmt) == SQLITE_ROW {
                    if let rec = readUserWordRecord(stmt: topStmt) { topRecords.append(rec) }
                }
            }
        }

        var marginCount = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_context_margin;", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if sqlite3_step(countStmt) == SQLITE_ROW { marginCount = Int(sqlite3_column_int64(countStmt, 0)) }
        }

        return UserLexiconSummary(
            totalWordCount: total,
            activeWordCount: active,
            demotedWordCount: demoted,
            totalSelections: selections,
            maxWordCount: maxCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: TopWordBarLayout.buildEntries(from: topRecords, limit: topLimit)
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
        withReadOnlyDB(at: dbURL) {
            fetchPage(handle: $0, query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
        } ?? PageResult(items: [], pageIndex: 0, pageSize: max(1, pageSize), totalItems: 0, totalPages: 1)
    }

    public static func fetchPage(
        handle: OpaquePointer,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        guard hasCategoryColumn(handle: handle) else {
            return fetchLegacyPage(handle: handle, query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
        }
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let whereClause = buildWhereClause(filter: filter, hasQuery: !q.isEmpty)

        var totalItems = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_freq WHERE \(whereClause);", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if !q.isEmpty {
                _ = q.withCString { sqlite3_bind_text(countStmt, 1, $0, -1, sqliteTransient) }
                _ = q.withCString { sqlite3_bind_text(countStmt, 2, $0, -1, sqliteTransient) }
            }
            if sqlite3_step(countStmt) == SQLITE_ROW { totalItems = Int(sqlite3_column_int64(countStmt, 0)) }
        }

        let (clampedPage, safeSize, totalPages) = Paginator.clampPageIndex(pageIndex, totalItems: totalItems, pageSize: pageSize)
        guard totalItems > 0 else { return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1) }

        let pageSQL = "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE \(whereClause) ORDER BY \(buildOrderClause(sort: sort)) LIMIT ? OFFSET ?;"
        var items: [UserWordRecord] = []
        items.reserveCapacity(safeSize)
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, pageSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            var bindIdx: Int32 = 1
            if !q.isEmpty {
                _ = q.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }; bindIdx += 1
                _ = q.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }; bindIdx += 1
            }
            sqlite3_bind_int64(stmt, bindIdx, Int64(safeSize)); bindIdx += 1
            sqlite3_bind_int64(stmt, bindIdx, Int64(clampedPage * safeSize))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let rec = readUserWordRecord(stmt: stmt) { items.append(rec) }
            }
        }
        return PageResult(items: items, pageIndex: clampedPage, pageSize: safeSize, totalItems: totalItems, totalPages: totalPages)
    }

    private static func withReadOnlyDB<T>(at dbURL: URL, body: (OpaquePointer) -> T) -> T? {
        guard FileManager.default.fileExists(atPath: dbURL.path) else { return nil }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return nil
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return body(handle)
    }

    private static func readUserWordRecord(stmt: OpaquePointer?) -> UserWordRecord? {
        guard let stmt, let cCode = sqlite3_column_text(stmt, 0), let cText = sqlite3_column_text(stmt, 1) else { return nil }
        let text = String(cString: cText)
        let cat = (UserMemoryCategory(rawValue: sqlite3_column_int(stmt, 4)) ?? UserMemoryCategory.classify(text)).languageCategory
        return UserWordRecord(rawCode: String(cString: cCode).lowercased(), text: text, count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: cat)
    }

    private static func buildWhereClause(filter: UserWordFilterScope, hasQuery: Bool) -> String {
        let filterCond: String
        switch filter {
        case .all: filterCond = "1 = 1"
        case .chinese: filterCond = "count >= 0 AND category IN (0, 3)"
        case .english: filterCond = "count >= 0 AND category = 1"
        case .mixed: filterCond = "count >= 0 AND category = 2"
        case .demoted: filterCond = "count < 0"
        }
        return hasQuery ? "\(filterCond) AND (INSTR(LOWER(selected_text), ?) > 0 OR INSTR(LOWER(raw_code), ?) > 0)" : filterCond
    }

    private static func buildOrderClause(sort: UserWordSortMode) -> String {
        switch sort {
        case .frequency: return "count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .recent: return "last_used_ts DESC, count DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .code: return "LOWER(raw_code) ASC, count DESC, selected_text ASC"
        }
    }

    private static func hasCategoryColumn(handle: OpaquePointer) -> Bool {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(handle, "PRAGMA table_info(user_freq);", -1, &stmt, nil) == SQLITE_OK else { return false }
        defer { sqlite3_finalize(stmt) }
        while sqlite3_step(stmt) == SQLITE_ROW {
            if let cName = sqlite3_column_text(stmt, 1), String(cString: cName) == "category" { return true }
        }
        return false
    }

    private static func fetchLegacySummary(handle: OpaquePointer, topLimit: Int) -> UserLexiconSummary {
        var marginCount = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_context_margin;", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if sqlite3_step(countStmt) == SQLITE_ROW { marginCount = Int(sqlite3_column_int64(countStmt, 0)) }
        }
        return summarize(records: readLegacyRecords(handle: handle), marginCount: marginCount, topLimit: topLimit)
    }

    private static func fetchLegacyPage(handle: OpaquePointer, query: String, filter: UserWordFilterScope, sort: UserWordSortMode, pageIndex: Int, pageSize: Int) -> PageResult<UserWordRecord> {
        paginate(records: readLegacyRecords(handle: handle), query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
    }

    private static func readLegacyRecords(handle: OpaquePointer) -> [UserWordRecord] {
        var records: [UserWordRecord] = []
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq;", -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { continue }
                records.append(UserWordRecord(rawCode: String(cString: c0).lowercased(), text: String(cString: c1), count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3)))
            }
        }
        return records
    }
}
