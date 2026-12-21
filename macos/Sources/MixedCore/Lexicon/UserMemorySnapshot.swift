import Foundation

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

// MARK: - Immutable Read Snapshot

/// Immutable point-in-time snapshot of all dynamic user memory (`user_freq`, `userPhraseMemory`,
/// `user_context_margin`, `user_forgotten`, and sliding topic cache).
/// Decoders (`NeuralEngine` / `LexiconFallbackDecoder`) grab one snapshot reference per keystroke via `userMemory.snapshot()`
/// and perform ZERO locks across the entire decode pass.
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
    public let hasUserMargins: Bool
    public let hasActiveTopics: Bool
    public let activeTopicCount: Int
    public let hasForgotten: Bool
    public let hasUserFreqOrPhrases: Bool
    public let userCodeLengthMask: UInt32
    public let marginCodeLengthMask: UInt32

    public var marginRawCodes: Set<String> {
        guard hasUserMargins else { return [] }
        var out = Set<String>(minimumCapacity: base.marginsByCode.count + delta.marginsByCode.count)
        for code in base.marginsByCode.keys where delta.marginsByCode[code] == nil {
            out.insert(code)
        }
        for (code, entry) in delta.marginsByCode {
            if case .value = entry { out.insert(code) }
        }
        return out
    }

    public var isEmpty: Bool {
        !hasUserFreqOrPhrases && !hasUserMargins && !hasForgotten && !hasActiveTopics
    }

    @inline(__always)
    public func mayHaveMarginCode(length: Int) -> Bool {
        hasUserMargins && (marginCodeLengthMask & (1 &<< UInt32(min(max(length, 0), 31)))) != 0
    }

    /// O(1) lock-free membership check for whether any margin record exists for `rawCode`.
    @inline(__always)
    public func hasMargin(forRawCode rawCode: String) -> Bool {
        guard hasUserMargins else { return false }
        let key = rawCode.lowercased()
        switch delta.marginsByCode[key] {
        case .value: return true
        case .tombstone: return false
        case nil: return base.marginsByCode[key] != nil
        }
    }

    internal let base: UserMemoryBaseLayer
    internal let delta: UserMemoryDeltaLayer
    private let topicIndex: [String: [TopicHit]]
    private let phoneticValidator: UserMemory.PhoneticValidator
    private let nowProvider: @Sendable () -> Date

    internal static func buildUserPhraseCodesByPrefix(from userPhrasesByCode: [String: [LexiconEntry]]) -> [String: [String]] {
        guard !userPhrasesByCode.isEmpty else { return [:] }
        var index: [String: [String]] = [:]
        index.reserveCapacity(userPhrasesByCode.count)
        for (code, entries) in userPhrasesByCode where !entries.isEmpty && code.count >= 2 {
            let prefix = String(code.dropLast())
            index[prefix, default: []].append(code)
        }
        return index
    }

    internal init(
        version: UInt64,
        config: UserMemory.Config,
        base: UserMemoryBaseLayer,
        delta: UserMemoryDeltaLayer,
        hasUserMargins: Bool,
        hasForgotten: Bool,
        hasUserFreqOrPhrases: Bool,
        userCodeLengthMask: UInt32,
        marginCodeLengthMask: UInt32,
        topicIndex: [String: [TopicHit]],
        activeTopicCount: Int,
        phoneticValidator: UserMemory.PhoneticValidator,
        nowProvider: @escaping @Sendable () -> Date
    ) {
        self.version = version
        self.config = config
        self.base = base
        self.delta = delta
        self.hasUserMargins = hasUserMargins
        self.hasForgotten = hasForgotten
        self.hasUserFreqOrPhrases = hasUserFreqOrPhrases
        self.userCodeLengthMask = userCodeLengthMask
        self.marginCodeLengthMask = marginCodeLengthMask
        self.topicIndex = topicIndex
        self.activeTopicCount = activeTopicCount
        self.hasActiveTopics = activeTopicCount > 0 && !topicIndex.isEmpty
        self.phoneticValidator = phoneticValidator
        self.nowProvider = nowProvider
    }

    // MARK: Fast O(1) Lookup APIs (Zero Locks)

    @inline(__always)
    private func resolvedFreqMap(forNormalizedCode key: String) -> [String: UserFreqRecord]? {
        switch delta.freqByCode[key] {
        case .value(let map): return map
        case .tombstone: return nil
        case nil: return base.userFreqByCode[key]
        }
    }

    @inline(__always)
    private func resolvedPhrases(forNormalizedCode key: String) -> [LexiconEntry]? {
        switch delta.phrasesByCode[key] {
        case .value(let list): return list
        case .tombstone: return nil
        case nil: return base.userPhrasesByCode[key]
        }
    }

    @inline(__always)
    private func resolvedMargins(forNormalizedCode key: String) -> [MarginKey: MarginRecord]? {
        switch delta.marginsByCode[key] {
        case .value(let map): return map
        case .tombstone: return nil
        case nil: return base.marginsByCode[key]
        }
    }

    public func userFreqBoost(rawCode: String, text: String) -> UserFreqRecord? {
        resolvedFreqMap(forNormalizedCode: rawCode.lowercased())?[text]
    }

    public func userFreqBoosts(for rawCode: String) -> [String: UserFreqRecord] {
        resolvedFreqMap(forNormalizedCode: rawCode.lowercased()) ?? [:]
    }

    public func userPhrases(for rawCode: String) -> [LexiconEntry] {
        let key = rawCode.lowercased()
        guard let phrases = resolvedPhrases(forNormalizedCode: key), !phrases.isEmpty else { return [] }
        return hasForgotten ? phrases.filter { !isForgottenNormalized(rawCode: key, text: $0.text) } : phrases
    }

    /// Collects user-learned Chinese phrase and positive-frequency texts for a normalized (lowercased) `rawCode`
    /// matching `applyUserFreqBoosts(..., isSingleInitialKey: false, includeUserChinesePhrases: true)` without
    /// constructing `LexiconEntry` weights or sorting.
    ///
    /// Inserts discovered texts into `texts`, increments `totalEntryCount` by the raw entry count that
    /// `applyUserFreqBoosts` would append, and returns `false` if any phrase has `isEnglish == true`
    /// (requiring fallback to `applyUserFreqBoosts` for case-insensitive English deduplication).
    @discardableResult
    public func collectChineseCandidateTexts(
        forNormalizedCode key: String,
        into texts: inout Set<String>,
        totalEntryCount: inout Int
    ) -> Bool {
        guard hasUserFreqOrPhrases else { return true }
        if let phrases = resolvedPhrases(forNormalizedCode: key), !phrases.isEmpty {
            for entry in phrases {
                if entry.isEnglish { return false }
                totalEntryCount += 1
                texts.insert(entry.text)
            }
        }
        if let boosts = resolvedFreqMap(forNormalizedCode: key), !boosts.isEmpty {
            for (text, rec) in boosts where rec.count > 0 && !texts.contains(text) {
                if UserMemory.isLearnableChineseEntry(rawCode: key, text: text),
                   phoneticValidator.passesGuard(rawCode: key, text: text) {
                    totalEntryCount += 1
                    texts.insert(text)
                }
            }
        }
        return true
    }

    /// Returns the number of positive-frequency user records (`count > 0`) for a normalized (lowercased) `rawCode`,
    /// along with whether any frequency/forgotten record exists that could affect base-entry ranking or recency bounds.
    @inline(__always)
    internal func userFreqBoundaryInfo(forNormalizedCode key: String) -> (positiveCount: Int, hasAnyRecord: Bool) {
        let map = hasUserFreqOrPhrases ? resolvedFreqMap(forNormalizedCode: key) : nil
        guard let map, !map.isEmpty else {
            return (0, hasForgotten)
        }
        var positive = 0
        for rec in map.values where rec.count > 0 {
            positive += 1
        }
        return (positive, true)
    }

    public func userPhrases(matchingPrefix spPrefix: String, exactCodeLength: Int) -> [LexiconEntry] {
        guard hasUserFreqOrPhrases else { return [] }
        let lower = spPrefix.lowercased()
        guard lower.count >= 2, exactCodeLength == lower.count + 1,
              let lastScalar = lower.unicodeScalars.last,
              lastScalar.value >= 97 && lastScalar.value <= 122,
              (userCodeLengthMask & (1 &<< UInt32(min(exactCodeLength, 31)))) != 0 else { return [] }
        let baseCodes = base.userPhraseCodesByPrefix[lower]
        let deltaCodes = delta.phraseCodesByPrefix[lower]
        guard (baseCodes?.isEmpty == false) || (deltaCodes?.isEmpty == false) else { return [] }

        var out: [LexiconEntry] = []
        out.reserveCapacity((baseCodes?.count ?? 0) + (deltaCodes?.count ?? 0))
        if let baseCodes {
            for code in baseCodes where delta.phrasesByCode[code] == nil && code.count == exactCodeLength {
                guard let entries = base.userPhrasesByCode[code], !entries.isEmpty else { continue }
                if !hasForgotten {
                    out.append(contentsOf: entries)
                } else {
                    for entry in entries where !isForgottenNormalized(rawCode: code, text: entry.text) {
                        out.append(entry)
                    }
                }
            }
        }
        if let deltaCodes {
            for code in deltaCodes where code.count == exactCodeLength {
                guard case .value(let entries) = delta.phrasesByCode[code], !entries.isEmpty else { continue }
                if !hasForgotten {
                    out.append(contentsOf: entries)
                } else {
                    for entry in entries where !isForgottenNormalized(rawCode: code, text: entry.text) {
                        out.append(entry)
                    }
                }
            }
        }
        return out
    }

    /// Return the most recent explicitly selected Chinese candidate for `rawCode` when the user has
    /// actively chosen it over any competing English reading (e.g. `key` -> `可以`).
    public func preferredChineseUserSelection(for rawCode: String) -> (text: String, count: Int, lastUsedTs: Int64)? {
        let key = rawCode.lowercased()
        guard let boosts = resolvedFreqMap(forNormalizedCode: key), !boosts.isEmpty else { return nil }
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
        guard !key.isEmpty, !target.isEmpty,
              let codeMargins = resolvedMargins(forNormalizedCode: key),
              !isForgottenNormalized(rawCode: key, text: target) else { return 0.0 }

        let appScope = UserMemory.scopeKey(for: appPrior)
        let prevToken = UserMemory.extractPrevToken(from: precedingText)
        let nowTs = (now ?? nowProvider()).timeIntervalSince1970

        let appRec = bigramOnly ? nil : codeMargins[MarginKey(appScope: appScope, prevToken: "", rawCode: key, text: target)]
        let bigramRec = prevToken.isEmpty ? nil : codeMargins[MarginKey(appScope: appScope, prevToken: prevToken, rawCode: key, text: target)]
        let globalRec = bigramOnly ? nil : codeMargins[MarginKey(appScope: UserMemory.globalScope, prevToken: "", rawCode: key, text: target)]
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
        let boosts = resolvedFreqMap(forNormalizedCode: key) ?? [:]
        var results = baseEntries

        if includeUserChinesePhrases || isSingleInitialKey {
            if includeUserChinesePhrases, let phrases = resolvedPhrases(forNormalizedCode: key), !phrases.isEmpty {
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
        for (code, map) in base.userFreqByCode where delta.freqByCode[code] == nil {
            for (text, rec) in map {
                out.append(UserMemoryFrequencyEntry(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category))
            }
        }
        for (code, entry) in delta.freqByCode {
            guard case .value(let map) = entry else { continue }
            for (text, rec) in map {
                out.append(UserMemoryFrequencyEntry(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category))
            }
        }
        return out.sorted {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if $0.count != $1.count { return $0.count > $1.count }
            if $0.rawCode != $1.rawCode { return $0.rawCode < $1.rawCode }
            return $0.text < $1.text
        }
    }

    public func allUserWordRecords() -> [UserWordRecord] {
        var out: [UserWordRecord] = []
        for (code, map) in base.userFreqByCode where delta.freqByCode[code] == nil {
            for (text, rec) in map {
                out.append(UserWordRecord(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category.languageCategory))
            }
        }
        for (code, entry) in delta.freqByCode {
            guard case .value(let map) = entry else { continue }
            for (text, rec) in map {
                out.append(UserWordRecord(rawCode: code, text: text, count: rec.count, lastUsedTs: rec.lastUsedTs, category: rec.category.languageCategory))
            }
        }
        return out
    }

    public func allMarginEntries() -> [UserMemoryMarginEntry] {
        var out: [UserMemoryMarginEntry] = []
        for (code, map) in base.marginsByCode where delta.marginsByCode[code] == nil {
            for (key, rec) in map {
                out.append(UserMemoryMarginEntry(appScope: key.appScope, prevToken: key.prevToken, rawCode: key.rawCode, text: key.text, margin: rec.margin, count: rec.count, lastUsedTs: rec.lastUsedTs))
            }
        }
        for (_, entry) in delta.marginsByCode {
            guard case .value(let map) = entry else { continue }
            for (key, rec) in map {
                out.append(UserMemoryMarginEntry(appScope: key.appScope, prevToken: key.prevToken, rawCode: key.rawCode, text: key.text, margin: rec.margin, count: rec.count, lastUsedTs: rec.lastUsedTs))
            }
        }
        return out.sorted {
            if $0.lastUsedTs != $1.lastUsedTs { return $0.lastUsedTs > $1.lastUsedTs }
            if abs($0.margin) != abs($1.margin) { return abs($0.margin) > abs($1.margin) }
            if $0.rawCode != $1.rawCode { return $0.rawCode < $1.rawCode }
            if $0.appScope != $1.appScope { return $0.appScope < $1.appScope }
            if $0.text != $1.text { return $0.text < $1.text }
            return $0.prevToken < $1.prevToken
        }
    }

    /// Recompute length masks from scratch across the effective merged tables (used by tests to verify incremental mask parity).
    internal func recomputeLengthMasksFromTables() -> (userMask: UInt32, marginMask: UInt32) {
        var uMask: UInt32 = 0
        for code in base.userFreqByCode.keys where delta.freqByCode[code] == nil {
            uMask |= (1 &<< UInt32(min(code.utf8.count, 31)))
        }
        for (code, entry) in delta.freqByCode {
            if case .value = entry { uMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        }
        for code in base.userPhrasesByCode.keys where delta.phrasesByCode[code] == nil {
            uMask |= (1 &<< UInt32(min(code.utf8.count, 31)))
        }
        for (code, entry) in delta.phrasesByCode {
            if case .value = entry { uMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        }
        for k in base.forgottenTimestamps.keys where delta.forgotten[k] == nil {
            uMask |= (1 &<< UInt32(min(k.rawCode.utf8.count, 31)))
        }
        for (k, entry) in delta.forgotten {
            if case .value = entry { uMask |= (1 &<< UInt32(min(k.rawCode.utf8.count, 31))) }
        }

        var mMask: UInt32 = 0
        for code in base.marginsByCode.keys where delta.marginsByCode[code] == nil {
            mMask |= (1 &<< UInt32(min(code.utf8.count, 31)))
        }
        for (code, entry) in delta.marginsByCode {
            if case .value = entry { mMask |= (1 &<< UInt32(min(code.utf8.count, 31))) }
        }
        return (uMask, mMask)
    }

    @inline(__always)
    private func isForgottenNormalized(rawCode: String, text: String) -> Bool {
        if hasForgotten {
            let fKey = ForgottenKey(rawCode: rawCode, text: text)
            switch delta.forgotten[fKey] {
            case .value: return true
            case .tombstone: break
            case nil:
                if base.forgottenTimestamps[fKey] != nil { return true }
            }
        }
        return (resolvedFreqMap(forNormalizedCode: rawCode)?[text]?.count ?? 0) < 0
    }

    @inline(__always)
    private func recencyDecay(lastUsedTs: Int64, nowTs: TimeInterval) -> Double {
        exp(-max(0.0, nowTs - Double(lastUsedTs)) / config.marginHalfLifeSeconds)
    }
}
