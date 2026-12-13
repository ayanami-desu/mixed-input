import Foundation

/// Ranked candidate entry ready for deterministic 5-tier sorting.
struct RankedCandidateEntry {
    let cand: Candidate
    let tier: Int
    let finalScore: Double
    let forgotten: Bool
    let incompleteTail: Bool
    let origIdx: Int
}

/// Hard safety guards, Stage-2 high-confidence early-exit gate, 5-tier candidate hierarchy,
/// and 1-edit adjacent-key arbitration isolated from ranking score arithmetic.
enum SafetyPolicy {
    static let cnHijackPenalty: Double = -100.0
    static let forgottenPenalty: Double = -50.0
    static let editAutoMargin: Double = 7.5
    static let editSuggestMargin: Double = 1.5

    /// Hard CN-Hijack Guard: blocks unexempted English readings when Stage-1's top non-forgotten
    /// hypothesis is pure Chinese and English lags beyond `cnHijackMargin`.
    static func isCnHijackBlocked(
        isRescored: Bool,
        isEarlyExitHead: Bool = false,
        top1IsPureCn: Bool,
        fc: NeuralEngine.FsaCandidate,
        decoderEnMargin: Double,
        stage1DecoderScore: Double? = nil,
        bestCnDecoder: Double? = nil,
        cnHijackMargin: Double,
        isUserHotword: Bool,
        isWorkspaceSafe: Bool,
        userMargin: Double,
        topicCache: Double,
        appPrior: AppLanguagePrior,
        isKnownCleanEn: Bool,
        precedingEndsWithCJK: Bool = false
    ) -> Bool {
        let stage1Generated = (stage1DecoderScore != nil)
        let effectiveMargin: Double
        if let realScore = stage1DecoderScore, let bestCn = bestCnDecoder {
            effectiveMargin = realScore - bestCn
        } else if let bestCn = bestCnDecoder {
            effectiveMargin = min(decoderEnMargin, fc.decoderScore - bestCn)
        } else {
            effectiveMargin = decoderEnMargin
        }
        guard isRescored || isEarlyExitHead, top1IsPureCn, fc.hasEn, effectiveMargin < cnHijackMargin else {
            return false
        }
        let englishHeavyExempt = appPrior == .englishHeavy
            && isKnownCleanEn
            && !(fc.cnRatio == 0.0 && fc.nSpaces > 0)
            && (!precedingEndsWithCJK || (stage1Generated && effectiveMargin >= -2.5))
        let exempt = fc.bypassHijackGuard
            || isUserHotword
            || isWorkspaceSafe
            || userMargin > 0.4
            || (topicCache > 0.4 && fc.cnRatio == 0.0)
            || englishHeavyExempt
        return !exempt
    }

    /// Explicit 5-tier candidate quality hierarchy:
    ///   0 = explicit user memory / exact user hotword
    ///   1 = Stage-2 neural-rescored head (or verified 2-key neural head when rescorer skipped)
    ///   2 = exact single-entry verified lexicon full-span words/chars
    ///   3 = unrescored synthetic FSA / multi-segment fallback tail / CN-hijack-blocked
    ///   4 = incomplete tail / forgotten
    static func classifyTier(
        forgotten: Bool,
        isIncomplete: Bool,
        isExactUserHotword: Bool,
        userMargin: Double,
        isRescored: Bool,
        isEarlyExitHead: Bool,
        score: Double,
        isTwoKey: Bool,
        isVerifiedLex: Bool,
        isKnownCleanEn: Bool,
        isUserHotword: Bool,
        isWorkspaceSafe: Bool,
        isTypoRescue: Bool,
        topicCache: Double,
        hasUserBoost: Bool,
        rawCodeLength: Int,
        cnRatio: Double,
        top1IsPureCn: Bool = false,
        topWasForgotten: Bool = false,
        appPrior: AppLanguagePrior = .balanced,
        isRescorerRejectedHybrid: Bool = false
    ) -> Int {
        if forgotten || isIncomplete {
            return 4
        }
        if isExactUserHotword && userMargin >= 0.0 {
            return 0
        }
        let isPureKnownEn = (cnRatio == 0.0 && isKnownCleanEn)
        let isPureCnRescued = (cnRatio == 1.0 && !topWasForgotten && (top1IsPureCn || appPrior == .chineseHeavy))
        let isUnverifiedShortSplice = rawCodeLength <= 4
            && !isVerifiedLex
            && !isPureKnownEn
            && !isPureCnRescued
            && !isUserHotword
            && !isWorkspaceSafe
            && !isTypoRescue
            && userMargin <= 0.0
            && topicCache <= 0.0
            && !hasUserBoost
        if isRescored || isEarlyExitHead {
            if score < -80.0 {
                return 3
            }
            if isRescorerRejectedHybrid {
                return 2
            }
            return isUnverifiedShortSplice ? 2 : 1
        }
        if isTwoKey {
            return (isVerifiedLex || isKnownCleanEn || isUserHotword) ? 1 : 3
        }
        return isVerifiedLex ? 2 : 3
    }

    /// Arbitrate deferred `nEdits > 0` adjacent-key candidates strictly against finalized clean Tier-1 top score.
    static func arbitrateDeferredEdits(
        _ deferredEdits: [(cand: Candidate, lmGain: Double, origIdx: Int)],
        againstClean scored: [RankedCandidateEntry],
        rawCodeLength: Int,
        verifiedLexiconFullSpan: Set<String>,
        hasUnknownEn: (String) -> Bool
    ) -> [RankedCandidateEntry] {
        guard !deferredEdits.isEmpty else { return [] }
        let bestCleanEntry = scored
            .filter { !$0.forgotten && !$0.incompleteTail && $0.tier <= 1 }
            .max { $0.finalScore < $1.finalScore }
        let bestCleanScore = bestCleanEntry?.finalScore ?? 0.0
        let bestCleanIsVerifiedShort = (rawCodeLength <= 8)
            && (bestCleanEntry.map { verifiedLexiconFullSpan.contains($0.cand.text) } ?? false)
        let bestCleanHasOovEn = bestCleanEntry.map { hasUnknownEn($0.cand.text) } ?? false

        let sortedDeferred = deferredEdits.sorted { $0.lmGain > $1.lmGain }
        var out: [RankedCandidateEntry] = []
        out.reserveCapacity(sortedDeferred.count)
        for (rankIdx, item) in sortedDeferred.enumerated() {
            let effectiveMargin = bestCleanHasOovEn ? 0.5 : editAutoMargin
            let allowTop1 = (rawCodeLength >= 6 || bestCleanHasOovEn)
                && !bestCleanIsVerifiedShort
                && item.lmGain >= effectiveMargin
            let finalScore: Double = allowTop1
                ? (bestCleanScore + (item.lmGain - effectiveMargin) + 0.02)
                : (bestCleanScore - 0.05 - Double(rankIdx) * 0.04)
            let updatedCand = Candidate(
                text: item.cand.text,
                rawCode: item.cand.rawCode,
                score: finalScore,
                source: .neuralRescorer,
                segments: item.cand.segments,
                consumedCodeLength: item.cand.consumedCodeLength
            )
            out.append(RankedCandidateEntry(
                cand: updatedCand,
                tier: 1,
                finalScore: finalScore,
                forgotten: false,
                incompleteTail: false,
                origIdx: item.origIdx
            ))
        }
        return out
    }

    static func sortRankedEntries(_ entries: inout [RankedCandidateEntry]) {
        entries.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.incompleteTail != $1.incompleteTail { return !$0.incompleteTail }
            if $0.tier != $1.tier { return $0.tier < $1.tier }
            if $0.finalScore != $1.finalScore { return $0.finalScore > $1.finalScore }
            return $0.origIdx < $1.origIdx
        }
    }

    /// Append remaining full-span dictionary candidates (Tier 2/3) and explicit 1-shot user-memorized
    /// phrases (Tier 0) while preserving forgotten-candidate and negative-margin guards.
    static func appendFallbackAndUserMemoryTail(
        to scored: inout [RankedCandidateEntry],
        fallbackFullSpan: [Candidate],
        userBoosts: [String: UserFreqRecord],
        verifiedLexiconFullSpan: Set<String>,
        hasFullSpanCandidate: Bool,
        rawCode: String,
        rawLower: String,
        memSnap: UserMemorySnapshot,
        userContextMargin: (_ rawCode: String, _ text: String, _ segments: [DecodedSegment]) -> Double
    ) {
        let hasForgotten = memSnap.hasForgotten
        let hasUserMargins = memSnap.hasUserMargins
        var existingTexts = Set(scored.map { $0.cand.text })
        let tailBaseScore = (scored.map(\.finalScore).min() ?? 0.0) - 0.5

        for (fbIdx, fb) in fallbackFullSpan.enumerated() where existingTexts.insert(fb.text).inserted {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text)
            let isIncomplete = hasFullSpanCandidate && fb.consumedCodeLength < rawCode.count
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fb.text)
            let isExactHW = !fb.isPartial && fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
            let fbMargin = (!forgotten && hasUserMargins) ? userContextMargin(rawLower, fb.text, fb.segments) : 0.0
            let tier: Int
            let fbScore: Double
            if forgotten || isIncomplete {
                tier = 4
                fbScore = (tailBaseScore - Double(fbIdx) * 0.15) - (forgotten ? 50.0 : 0.0)
            } else if isExactHW && fbMargin >= 0.0 {
                tier = 0
                fbScore = (scored.map(\.finalScore).max() ?? 0.0) + 1.5
            } else if isVerifiedLex {
                tier = 2
                fbScore = fb.score
            } else {
                tier = 3
                fbScore = tailBaseScore - Double(fbIdx) * 0.15
            }
            scored.append(RankedCandidateEntry(cand: fb, tier: tier, finalScore: fbScore, forgotten: forgotten, incompleteTail: isIncomplete, origIdx: 1000 + fbIdx))
        }

        for (uText, uRec) in userBoosts where uRec.count > 0 && !existingTexts.contains(uText) {
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: uText) { continue }
            let uSegs = NeuralEngine.buildSegments(text: uText, rawCode: rawCode)
            let uMargin = hasUserMargins ? userContextMargin(rawLower, uText, uSegs) : 0.0
            if uMargin < 0.0 { continue }
            let topScore = scored.map(\.finalScore).max() ?? 0.0
            let uScore = topScore + 2.0 + log1p(Double(uRec.count))
            let cand = Candidate(text: uText, rawCode: rawCode, score: uScore, source: .lexicon, segments: uSegs, consumedCodeLength: rawCode.count)
            scored.append(RankedCandidateEntry(cand: cand, tier: 0, finalScore: uScore, forgotten: false, incompleteTail: false, origIdx: -1))
            existingTexts.insert(uText)
        }
    }

    /// Stage-2 high-confidence early-exit gate: skip the second ANE call only when Stage-1 already
    /// has a decisive margin with zero structural or cross-script ambiguity.
    static func shouldSkipRescorerHighConfidence(
        pool: ArraySlice<NeuralEngine.FsaCandidate>,
        rawCode: String,
        context: TypingContext,
        enableTypoRescue: Bool,
        hasForgotten: Bool,
        hasUserMargins: Bool,
        hasActiveTopics: Bool,
        memSnap: UserMemorySnapshot,
        rawLower: String,
        verifiedLexiconFullSpan: Set<String>,
        fallbackHotwordByText: [String: CandidateHotwordFlags],
        hasUnknownEn: (String) -> Bool
    ) -> Bool {
        let baseMargin = 3.5

        if pool.count < 2 { return false }
        if hasUserMargins && memSnap.marginRawCodes.contains(rawLower) { return false }
        if hasActiveTopics && rawCode.count <= 6 { return false }

        let top0 = pool[pool.startIndex]
        if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: top0.text) { return false }
        if top0.nEdits > 0 || top0.isTypoRescue { return false }
        if top0.hasEn && hasUnknownEn(top0.text) { return false }

        let top0Lower = top0.text.lowercased()
        let top0IsVerifiedShort = (rawCode.count <= 8) && verifiedLexiconFullSpan.contains(top0.text)
        var runnerUpScore = -1e9
        var crossScriptRunnerUp = -1e9

        for fc in pool.dropFirst() {
            if fc.isTypoRescue { return false }
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text) { continue }

            if fc.nEdits > 0 {
                if rawCode.count >= 6 && !top0IsVerifiedShort && fc.decoderScore >= top0.decoderScore - 4.5 {
                    return false
                }
                continue
            }

            let hw = fallbackHotwordByText[fc.text]
            if fc.isUserHotword || fc.isWorkspaceSafe || (hw?.isUserHotword ?? false) || (hw?.isWorkspaceSafe ?? false) {
                return false
            }

            if fc.text.lowercased() == top0Lower {
                return false
            }

            if fc.decoderScore > runnerUpScore {
                runnerUpScore = fc.decoderScore
            }
            if fc.hasEn != top0.hasEn && fc.decoderScore > crossScriptRunnerUp {
                crossScriptRunnerUp = fc.decoderScore
            }
        }

        guard !enableTypoRescue else { return false }
        if crossScriptRunnerUp > -1e8 {
            return false
        }
        guard runnerUpScore > -1e8 else { return true }
        let margin = top0.decoderScore - runnerUpScore

        var requiredMargin = baseMargin
        if !context.precedingText.isEmpty {
            requiredMargin += 1.2
            if rawCode.count == 2 {
                requiredMargin += 1.0
            }
        }
        return margin >= requiredMargin
    }
}
