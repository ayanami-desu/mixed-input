import Foundation

/// Explicit, documented personalization and app-prior additive deltas (kept outside model weights).
enum Personalization {
    static let exactHotwordBoost: Double = 8.5
    static let partialHotwordBoost: Double = 3.2
    static let workspaceSafeBoost: Double = 2.2
    static let workspaceCollidingAsciiBoost: Double = 1.5
    static let userMarginScale: Double = 5.2
    static let topicCacheScale: Double = 6.5

    static func appPriorDelta(
        for p: PooledCandidate,
        rawCodeLength: Int,
        context: TypingContext,
        precedingEndsWithCJK: Bool
    ) -> Double {
        let hasExplicitEnEvidence = !precedingEndsWithCJK
            || p.user.margin > 0.0
            || p.user.topicCache > 0.0
            || p.user.isUserHotword
            || p.user.isWorkspaceSafe
        let isKnownCleanEn = p.hasEn && !p.hasUnknownEn

        switch context.appPrior {
        case .englishHeavy:
            guard isKnownCleanEn else { return 0.0 }
            if p.cnRatio == 0.0 && p.nSpaces == 0 && rawCodeLength <= 6 {
                return hasExplicitEnEvidence ? 2.1 : 0.0
            }
            return p.cnRatio > 0.0 ? 1.15 : 0.0
        case .chineseHeavy:
            if !p.hasEn { return 0.9 }
            if rawCodeLength <= 5 && p.user.margin <= 0.0 && !p.user.isUserHotword {
                return -1.2
            }
            return 0.0
        case .balanced:
            return 0.0
        }
    }

    static func fixedDelta(for p: PooledCandidate, context: TypingContext) -> Double {
        guard !p.user.forgotten && p.edits == 0 else { return 0.0 }
        var delta = 0.0
        if p.user.margin != 0.0 {
            delta += p.user.margin * userMarginScale
        }
        if p.user.topicCache > 0.0 {
            delta += p.user.topicCache * topicCacheScale
        }
        if p.user.freqCount > 0 && p.user.margin >= 0.0 {
            delta += (p.user.margin > 0.0)
                ? (1.5 + log1p(Double(p.user.freqCount)) * 1.0)
                : (5.5 + log1p(Double(p.user.freqCount)) * 2.2)
        }
        if p.user.margin >= 0.0 {
            if p.user.isExactUserHotword {
                delta += exactHotwordBoost
            } else if p.user.isUserHotword {
                delta += partialHotwordBoost
            } else if p.user.isWorkspaceSafe {
                delta += workspaceSafeBoost
            }
            if !context.workspaceCollidingTokens.isEmpty && p.hasEn && context.precedingText.last?.isASCII == true {
                if p.segments.contains(where: { $0.isEnglish && context.workspaceCollidingTokens.contains($0.text.lowercased()) }) {
                    delta += workspaceCollidingAsciiBoost
                }
            }
        }
        return delta
    }
}

/// Stage 3 of the clean pipeline: zero-fit log-probability sum (`s1 + s2`) + explicit
/// personalization + exactly 3 hard rules (R1 buckets, R2 cap-below-bestCN language gate, R3 edit gate).
enum CandidateRanker {
    /// Maximum Stage-1 log-prob lag below `s1Best` for unalignable (`s1 == nil`) or deeply trailing proposals.
    static let s1MaxLag: Double = 7.5
    static let oovEnPenalty: Double = -3.2
    static let editAutoMargin: Double = 7.5
    static let editSuggestMargin: Double = 1.5
    static let gateCapEpsilon: Double = 0.05

    struct ScoredEntry: Sendable {
        let proposal: PooledCandidate
        /// Explicit 4-bucket hierarchy (R1):
        ///   0 = exact user hotword / 1-shot positive user memory
        ///   1 = Stage-2 rescored (or early-exit selected head / verified 2-key)
        ///   2 = unscored clean full-span tail
        ///   3 = forgotten or incomplete tail
        var bucket: Int
        var score: Double
        let effS1: Double
        let oovPenalty: Double
        var safetyDelta: Double
        let origIdx: Int
        let isRescored: Bool
        let isEarlyExitHead: Bool
    }

    static func rank(
        proposals: [PooledCandidate],
        selectedSet: Set<Int>,
        rescorerRan: Bool,
        skippedEarlyExit: Bool,
        rawCode: String,
        context: TypingContext,
        calibrator: CalibratorConfig,
        featureRecords: UnsafeMutablePointer<[CandidateFeatureRecord]>? = nil
    ) -> [ScoredEntry] {
        guard !proposals.isEmpty else { return [] }

        let precedingEndsWithCJK = context.precedingText.last.map(MixedTextFormatter.isCJK) ?? false
        let rawHasExplicitShift = rawCode.contains(where: { $0.isASCII && $0.isUppercase })
        let hasFullSpan = proposals.contains(where: { !$0.user.forgotten && $0.consumed >= rawCode.count })
        let isTwoKey = (rawCode.count == 2)

        // Stage-1 anchor: best clean non-forgotten full-span proposal with honest `s1`.
        let bestStage1Clean: PooledCandidate? = proposals
            .filter { !$0.user.forgotten && $0.edits == 0 && (!hasFullSpan || $0.consumed >= rawCode.count) && $0.s1 != nil }
            .max { ($0.s1 ?? -1e9) < ($1.s1 ?? -1e9) }
        let s1Best = bestStage1Clean?.s1 ?? 0.0
        let top1IsPureCn = (bestStage1Clean?.isPureCn == true)
        let bestCnS1: Double? = proposals
            .filter { !$0.user.forgotten && $0.edits == 0 && $0.isPureCn && $0.s1 != nil }
            .compactMap(\.s1)
            .max()

        var bestCleanS2: Double = -1e9
        for p in proposals where !p.user.forgotten && p.edits == 0 {
            if let s2 = p.s2, s2 > bestCleanS2 { bestCleanS2 = s2 }
        }

        // First pass: score every clean proposal with the single unified linear formula.
        var entries: [ScoredEntry] = []
        entries.reserveCapacity(proposals.count)
        var editCandidates: [(idx: Int, proposal: PooledCandidate, lmGain: Double)] = []

        for (idx, p) in proposals.enumerated() {
            let isIncomplete = hasFullSpan && p.consumed < rawCode.count
            let isRescored = (p.s2 != nil)
            let isEarlyExitHead = (skippedEarlyExit && selectedSet.contains(idx))
            let isNeuralSubEdit = (p.edits > 0 && p.origin.contains(.beam))
            let isFallbackFuzzy = (p.edits > 0 && !p.origin.contains(.beam))

            if isNeuralSubEdit {
                if !p.user.forgotten && !isIncomplete, let s2 = p.s2, bestCleanS2 > -1e8 {
                    let lmGain = s2 - bestCleanS2
                    editCandidates.append((idx, p, lmGain))
                }
                continue
            }

            let effS1: Double = {
                if let s1 = p.s1 {
                    return max(s1, s1Best - s1MaxLag)
                }
                // Fallback fuzzy rescues (e.g. transpose/EN typo) cannot align keystroke-for-keystroke;
                // anchor them slightly below `s1Best` so Hunyuan Stage-2 decides cleanly.
                return isFallbackFuzzy ? (s1Best - 1.2) : (s1Best - s1MaxLag)
            }()
            let isKnownCleanEn = p.hasEn && !p.hasUnknownEn
            let oovPenalty: Double = (p.hasEn && p.hasUnknownEn && !p.user.isUserHotword && !p.user.isWorkspaceSafe && !rawHasExplicitShift) ? oovEnPenalty : 0.0

            let appDelta = Personalization.appPriorDelta(
                for: p,
                rawCodeLength: rawCode.count,
                context: context,
                precedingEndsWithCJK: precedingEndsWithCJK
            )
            let fixedPers = Personalization.fixedDelta(for: p, context: context)
            let persTotal = fixedPers + appDelta

            let baseScore: Double
            if let s2 = p.s2 {
                baseScore = effS1 + s2 + oovPenalty
            } else if isEarlyExitHead {
                baseScore = effS1 + oovPenalty
            } else {
                // Unscored tail (bucket 2) or 2-key empty-context fast path: honest Stage-1 score only.
                baseScore = effS1
            }

            let score = baseScore + persTotal

            // R1: 4 explicit sorting buckets.
            // Only exact user hotwords occupy bucket 0; learned user frequency/margins compete cleanly
            // via Personalization inside bucket 1 so app-scoped isolation (`englishHeavy` vs `chineseHeavy`) works.
            let isExplicitPersonal = !p.user.forgotten && !isIncomplete && p.user.margin >= 0.0 && p.user.isExactUserHotword
            let bucket: Int
            if p.user.forgotten || isIncomplete {
                bucket = 3
            } else if isExplicitPersonal {
                bucket = 0
            } else if isRescored || isEarlyExitHead {
                bucket = 1
            } else if !rescorerRan && isTwoKey && (p.isVerifiedLex || isKnownCleanEn || p.user.isUserHotword) {
                bucket = 1
            } else {
                bucket = 2
            }

            entries.append(ScoredEntry(
                proposal: p,
                bucket: bucket,
                score: score,
                effS1: effS1,
                oovPenalty: oovPenalty,
                safetyDelta: 0.0,
                origIdx: idx,
                isRescored: isRescored,
                isEarlyExitHead: isEarlyExitHead
            ))
        }

        // R2: Language Gate — when Stage-1's best clean proposal is pure CN, cap unexempted
        // lagging English candidates right below `bestCn` (preserving EN at #2 instead of `-100` nuking).
        if top1IsPureCn,
           let refCnS1 = bestCnS1,
           let bestScoredCn = entries
               .filter({ $0.bucket <= 1 && $0.proposal.isPureCn })
               .max(by: { $0.score < $1.score })
        {
            for i in entries.indices where entries[i].proposal.hasEn && entries[i].bucket <= 1 {
                let p = entries[i].proposal
                let isKnownCleanEn = !p.hasUnknownEn
                let s1Gap = (p.s1 ?? (refCnS1 - s1MaxLag)) - refCnS1
                guard s1Gap < calibrator.cnHijackMargin || p.hasUnknownEn else { continue }

                let explicitEnEvidence = hasExplicitEnEvidence(
                    proposal: p,
                    isKnownCleanEn: isKnownCleanEn,
                    rawHasExplicitShift: rawHasExplicitShift,
                    appPrior: context.appPrior,
                    precedingEndsWithCJK: precedingEndsWithCJK,
                    s1Gap: s1Gap
                )
                if !explicitEnEvidence {
                    if entries[i].score >= bestScoredCn.score {
                        let target = bestScoredCn.score - gateCapEpsilon
                        entries[i].safetyDelta = target - entries[i].score
                        entries[i].score = target
                    }
                    if entries[i].bucket < bestScoredCn.bucket {
                        entries[i].bucket = bestScoredCn.bucket
                    }
                }
            }
        }

        // R3: Edit Gate — fuzzy/1-edit proposals promote above clean Top-1 only with decisive LM gain.
        if !editCandidates.isEmpty {
            let bestCleanEntry = entries
                .filter { $0.bucket <= 1 }
                .max { $0.score < $1.score }
            let bestCleanScore = bestCleanEntry?.score ?? 0.0
            let bestCleanHasOov = bestCleanEntry?.proposal.hasUnknownEn ?? false
            let bestCleanIsVerifiedShort = rawCode.count <= 8 && (bestCleanEntry?.proposal.isVerifiedLex ?? false)

            let sortedEdits = editCandidates.sorted { $0.lmGain > $1.lmGain }
            for (rankIdx, item) in sortedEdits.enumerated() {
                guard bestCleanHasOov || item.lmGain >= editSuggestMargin else { continue }
                let threshold = bestCleanHasOov ? 0.5 : editAutoMargin
                let allowTop1 = (rawCode.count >= 6 || bestCleanHasOov)
                    && !bestCleanIsVerifiedShort
                    && item.lmGain >= threshold
                let finalScore = allowTop1
                    ? (bestCleanScore + (item.lmGain - threshold) + 0.02)
                    : (bestCleanScore - gateCapEpsilon - Double(rankIdx) * 0.04)
                entries.append(ScoredEntry(
                    proposal: item.proposal,
                    bucket: 1,
                    score: finalScore,
                    effS1: item.proposal.s1 ?? (s1Best - s1MaxLag),
                    oovPenalty: 0.0,
                    safetyDelta: 0.0,
                    origIdx: item.idx,
                    isRescored: true,
                    isEarlyExitHead: false
                ))
            }
        }

        // Deterministic sort by (bucket ascending, score descending, origIdx ascending).
        entries.sort {
            if $0.bucket != $1.bucket { return $0.bucket < $1.bucket }
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.origIdx < $1.origIdx
        }

        // Optional feature dump for offline calibration / diagnostics (zero train/serve skew).
        if let featureRecords {
            for e in entries {
                let p = e.proposal
                let isNeuralSubEdit = (p.edits > 0 && p.origin.contains(.beam))
                let modeName: String
                if isNeuralSubEdit {
                    modeName = "deferred_edit"
                } else if e.isRescored {
                    modeName = "rescored"
                } else if e.isEarlyExitHead {
                    modeName = "early_exit"
                } else {
                    modeName = "tail"
                }
                let s1Margin: Double? = bestCnS1.flatMap { cn in p.s1.map { $0 - cn } }
                let appDelta = Personalization.appPriorDelta(
                    for: p,
                    rawCodeLength: rawCode.count,
                    context: context,
                    precedingEndsWithCJK: precedingEndsWithCJK
                )
                let fixedPers = Personalization.fixedDelta(for: p, context: context) + e.oovPenalty
                featureRecords.pointee.append(CandidateFeatureRecord(
                    text: p.text,
                    resolvedText: p.text,
                    tier: e.bucket,
                    origIdx: e.origIdx,
                    forgotten: p.user.forgotten,
                    incompleteTail: hasFullSpan && p.consumed < rawCode.count,
                    scoreMode: modeName,
                    emptyCtxUnigramActive: false,
                    p1Score: e.effS1,
                    p2Score: p.s2 ?? 0.0,
                    lexScore: p.beamLexScore,
                    lexiconPrior: p.lexLogP,
                    hasEn: p.hasEn,
                    nSwitches: p.nSwitches,
                    nSpaces: p.nSpaces,
                    charLen: p.text.count,
                    cnRatio: p.cnRatio,
                    languagePrior: 0.5,
                    isVerifiedLex: p.isVerifiedLex,
                    isKnownCleanEn: p.hasEn && !p.hasUnknownEn,
                    precedingEndsWithCJK: precedingEndsWithCJK,
                    appPriorDelta: appDelta,
                    fixedPersonalizationDelta: fixedPers,
                    safetyPenalty: e.safetyDelta,
                    unverifiedSplicePenaltyActive: false,
                    cjkShortEnNeutralizeActive: false,
                    cjkShortEnLenDelta: 0,
                    stage1EnMargin: s1Margin,
                    currentFinalScore: e.score
                ))
            }
        }

        return entries
    }

    /// Unified explicit English evidence check used by R2 Language Gate.
    static func hasExplicitEnEvidence(
        proposal p: PooledCandidate,
        isKnownCleanEn: Bool,
        rawHasExplicitShift: Bool,
        appPrior: AppLanguagePrior,
        precedingEndsWithCJK: Bool,
        s1Gap: Double
    ) -> Bool {
        if rawHasExplicitShift || p.user.isUserHotword || p.user.isWorkspaceSafe {
            return true
        }
        if p.user.margin > 0.4 || (p.user.topicCache > 0.4 && p.cnRatio == 0.0) {
            return true
        }
        let isPureMultiWordEn = (p.cnRatio == 0.0 && p.nSpaces > 0)
        if isKnownCleanEn && !isPureMultiWordEn {
            if InputTokenRules.hasEvenAlignedInvalidShuangpinTwoKeyEnToken(p.text) {
                return true
            }
            if appPrior == .englishHeavy && (!precedingEndsWithCJK || (p.origin.contains(.beam) && s1Gap >= -2.5)) {
                return true
            }
        }
        return false
    }
}
