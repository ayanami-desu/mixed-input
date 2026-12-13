import Foundation

/// Explicit, observable ranking feature vector extracted for each candidate before final sorting.
public struct CandidateFeatures: Sendable, Equatable {
    public enum CalibratedScoreMode: Sendable, Equatable {
        case rescored
        case unrescoredWithRescorer(rescorerMin: Double)
        case earlyExitHead
        case decoderOnly
    }

    public let decoderScore: Double
    public let rescorerScore: Double?
    public let lexScore: Double
    public let lexiconPrior: Double?
    public let hasEn: Bool
    public let nSwitches: Int
    public let nSpaces: Int
    public let textLength: Int
    public let cnRatio: Double
    public let userMargin: Double
    public let topicCache: Double
    public let userFreqBoost: Double
    public let appPriorDelta: Double
    public let hotwordBoost: Double
    public let workspaceBoost: Double
    public let typoPenalty: Double
    public let languagePrior: Double

    public init(
        decoderScore: Double,
        rescorerScore: Double?,
        lexScore: Double,
        lexiconPrior: Double? = nil,
        hasEn: Bool,
        nSwitches: Int,
        nSpaces: Int,
        textLength: Int,
        cnRatio: Double,
        userMargin: Double,
        topicCache: Double,
        userFreqBoost: Double,
        appPriorDelta: Double,
        hotwordBoost: Double,
        workspaceBoost: Double,
        typoPenalty: Double,
        languagePrior: Double = 0.5
    ) {
        self.decoderScore = decoderScore
        self.rescorerScore = rescorerScore
        self.lexScore = lexScore
        self.lexiconPrior = lexiconPrior
        self.hasEn = hasEn
        self.nSwitches = nSwitches
        self.nSpaces = nSpaces
        self.textLength = textLength
        self.cnRatio = cnRatio
        self.userMargin = userMargin
        self.topicCache = topicCache
        self.userFreqBoost = userFreqBoost
        self.appPriorDelta = appPriorDelta
        self.hotwordBoost = hotwordBoost
        self.workspaceBoost = workspaceBoost
        self.typoPenalty = typoPenalty
        self.languagePrior = languagePrior
    }

    /// Extract observable ranking features from a merged FSA candidate and contextual signals.
    static func extract(
        fc: NeuralEngine.FsaCandidate,
        rescorerScore: Double?,
        lexiconPrior: Double?,
        segments: [DecodedSegment],
        rawCode: String,
        context: TypingContext,
        isKnownCleanEn: Bool,
        isUserHotword: Bool,
        isExactUserHotword: Bool,
        isWorkspaceSafe: Bool,
        enableTypoRescue: Bool,
        forgotten: Bool,
        userMargin: Double,
        topicCache: Double,
        userBoostCount: Int,
        languagePrior: Double = 0.5
    ) -> CandidateFeatures {
        let typoPenalty: Double = (enableTypoRescue && fc.hasEn && !isKnownCleanEn && !isUserHotword && !isWorkspaceSafe) ? 3.2 : 0.0

        let precedingEndsWithCJK = context.precedingText.last.map(MixedTextFormatter.isCJK) ?? false
        let hasExplicitEnEvidence = !precedingEndsWithCJK
            || userMargin > 0.0
            || topicCache > 0.0
            || isUserHotword
            || isWorkspaceSafe

        var appPriorDelta = 0.0
        if context.appPrior == .englishHeavy {
            if isKnownCleanEn {
                if fc.cnRatio == 0.0 && fc.nSpaces == 0 && rawCode.count <= 6 {
                    appPriorDelta = hasExplicitEnEvidence ? 2.1 : 0.0
                } else if fc.cnRatio > 0.0 {
                    appPriorDelta = 1.15
                }
            }
        } else if context.appPrior == .chineseHeavy {
            if !fc.hasEn {
                appPriorDelta = 0.9
            } else if rawCode.count <= 5 && userMargin <= 0.0 && !isUserHotword {
                appPriorDelta = -1.2
            }
        }

        var hotwordBoost = 0.0
        var workspaceBoost = 0.0
        if !forgotten {
            if isExactUserHotword && userMargin >= 0.0 {
                hotwordBoost = 8.5
            } else if isUserHotword && userMargin >= 0.0 {
                hotwordBoost = 3.2
            } else if isWorkspaceSafe && userMargin >= 0.0 {
                workspaceBoost = 2.2
            }
            if !context.workspaceCollidingTokens.isEmpty && fc.hasEn
                && context.precedingText.last?.isASCII == true
            {
                if segments.contains(where: { $0.isEnglish && context.workspaceCollidingTokens.contains($0.text.lowercased()) }) {
                    workspaceBoost += 1.5
                }
            }
        }

        var userFreqBoost = 0.0
        if !forgotten && userBoostCount > 0 && userMargin >= 0.0 {
            userFreqBoost = (userMargin > 0.0)
                ? (1.5 + log1p(Double(userBoostCount)) * 1.0)
                : (5.5 + log1p(Double(userBoostCount)) * 2.2)
        }

        return CandidateFeatures(
            decoderScore: fc.decoderScore,
            rescorerScore: rescorerScore,
            lexScore: fc.lexScore,
            lexiconPrior: lexiconPrior,
            hasEn: fc.hasEn,
            nSwitches: fc.nSwitches,
            nSpaces: fc.nSpaces,
            textLength: fc.text.count,
            cnRatio: fc.cnRatio,
            userMargin: userMargin,
            topicCache: topicCache,
            userFreqBoost: userFreqBoost,
            appPriorDelta: appPriorDelta,
            hotwordBoost: hotwordBoost,
            workspaceBoost: workspaceBoost,
            typoPenalty: typoPenalty,
            languagePrior: languagePrior
        )
    }

    /// Compute calibrated linear combination of Stage-1, Stage-2, structural, and (when empty-context
    /// 4-key Chinese unigram calibration applies) MmapLexicon corpus unigram features.
    public func calibratedBaseScore(
        weights w: [Double],
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false
    ) -> Double {
        let structural = w[3] * (hasEn ? 1.0 : 0.0)
            + w[4] * Double(nSwitches)
            + w[5] * Double(nSpaces)
            + w[6] * Double(textLength)
            + w[7] * cnRatio

        switch mode {
        case .rescored:
            let resLP = rescorerScore ?? 0.0
            if emptyContextUnigramActive, let lexPrior = lexiconPrior {
                // With empty preceding context (<bos> only), Gemma-3 measures sentence-starter likelihood
                // rather than standalone word frequency. Blend down <bos> weight and anchor to MmapLexicon prior.
                return w[0] * decoderScore
                    + (0.20 * w[1]) * resLP
                    + w[2] * lexScore
                    + 0.70 * lexPrior
                    + structural
            }
            return w[0] * decoderScore
                + w[1] * resLP
                + w[2] * lexScore
                + structural
        case .unrescoredWithRescorer(let rescorerMin):
            return w[0] * decoderScore + w[1] * (rescorerMin - 4.0) + w[2] * lexScore
        case .earlyExitHead:
            return w[0] * decoderScore + w[2] * lexScore + structural
        case .decoderOnly:
            return decoderScore
        }
    }

    /// Compute additive personalization, app-prior, hotword, and typo delta.
    public func personalizationAndPriorDelta() -> Double {
        let marginDelta = (userMargin != 0.0) ? (userMargin * 5.2) : 0.0
        let topicDelta = (topicCache > 0.0) ? (topicCache * 6.5) : 0.0
        return marginDelta
            + topicDelta
            + userFreqBoost
            + appPriorDelta
            + hotwordBoost
            + workspaceBoost
            - typoPenalty
    }

    /// Compute final observable candidate score including calibrated base, personalization, and safety penalty.
    public func totalScore(
        weights: [Double],
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false,
        safetyPenalty: Double = 0.0
    ) -> Double {
        calibratedBaseScore(weights: weights, mode: mode, emptyContextUnigramActive: emptyContextUnigramActive)
            + personalizationAndPriorDelta()
            + safetyPenalty
    }
}

/// Pure, unit-testable pool ranker that extracts `CandidateFeatures`, evaluates `SafetyPolicy`
/// guards and 5-tier classification, arbitrates 1-edit sub-beams, and appends tail candidates.
enum CandidateRanker {
    static func rank(
        mergedFsa: [NeuralEngine.FsaCandidate],
        mergeResult: CandidateMergeResult,
        rescorerScores: [Double]?,
        skippedRescorerHighConfidence: Bool,
        fallbackFullSpan: [Candidate],
        rawCode: String,
        rawLower: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        calWeights: [Double],
        cnHijackMargin: Double,
        rescorerBudget: Int,
        hasUnknownEn: (String) -> Bool,
        userContextMargin: (_ rawCode: String, _ text: String, _ segments: [DecodedSegment]) -> Double
    ) -> [RankedCandidateEntry] {
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasActiveTopics = memSnap.hasActiveTopics
        let hasUserMargins = memSnap.hasUserMargins
        let emptyContext = context.precedingText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let precedingEndsWithCJK = context.precedingText.last.map(MixedTextFormatter.isCJK) ?? false

        let rescorerCount = rescorerScores?.count ?? 0
        let rescorerMin = rescorerScores?.min() ?? 0.0
        let isTwoKey = (rawCode.count == 2)

        var bestCleanLM: Double = -1e9
        var bestPureCnLM: Double = -1e9
        var bestPureCnNeuralScore: Double = -1e9
        var bestPureCnCharLen: Int = 0
        if let rScores = rescorerScores {
            for i in 0..<min(mergedFsa.count, rScores.count) where mergedFsa[i].nEdits == 0 {
                let fc = mergedFsa[i]
                if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text) { continue }
                if rScores[i] > bestCleanLM { bestCleanLM = rScores[i] }
                if !fc.hasEn && fc.cnRatio == 1.0 {
                    if rScores[i] > bestPureCnLM { bestPureCnLM = rScores[i] }
                    let neuralJoint = calWeights[0] * fc.decoderScore + calWeights[1] * rScores[i]
                    if neuralJoint > bestPureCnNeuralScore {
                        bestPureCnNeuralScore = neuralJoint
                        bestPureCnCharLen = fc.text.count
                    }
                }
            }
        }

        var scored: [RankedCandidateEntry] = []
        scored.reserveCapacity(mergedFsa.count + fallbackFullSpan.count + 4)
        var deferredEdits: [(cand: Candidate, lmGain: Double, origIdx: Int)] = []

        for (idx, fc) in mergedFsa.enumerated() {
            let segs = NeuralEngine.buildSegments(text: fc.text, rawCode: rawCode)
            let isKnownCleanEn = fc.hasEn && !hasUnknownEn(fc.text)
            let isVerifiedLex = mergeResult.verifiedLexiconFullSpan.contains(fc.text)
            let isRescored = (rescorerScores != nil && idx < rescorerCount)
            let isEarlyExitHead = (skippedRescorerHighConfidence && idx < rescorerBudget)
            let hwFlags = mergeResult.fallbackHotwordByText[fc.text]
            let isUserHotword = fc.isUserHotword || (hwFlags?.isUserHotword ?? false)
            let isExactUserHotword = fc.isExactUserHotword || (hwFlags?.isExactUserHotword ?? false)
            let isWorkspaceSafe = fc.isWorkspaceSafe || (hwFlags?.isWorkspaceSafe ?? false)

            if fc.nEdits > 0 {
                if let rScores = rescorerScores, idx < rescorerCount, bestCleanLM > -1e8 {
                    let lmGain = rScores[idx] - bestCleanLM
                    if lmGain >= SafetyPolicy.editSuggestMargin {
                        let cand = Candidate(text: fc.text, rawCode: rawCode, score: lmGain, source: .neuralRescorer, segments: segs, consumedCodeLength: fc.consumedCodeLength)
                        deferredEdits.append((cand, lmGain, idx))
                    }
                }
                continue
            }

            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text)
            let marginScore = (!forgotten && hasUserMargins) ? userContextMargin(rawLower, fc.text, segs) : 0.0
            let fullCodeMargin = (!forgotten && hasUserMargins)
                ? memSnap.contextMarginBonus(
                    rawCode: rawLower,
                    text: fc.text,
                    precedingText: context.precedingText,
                    appPrior: context.appPrior
                )
                : 0.0
            let cacheScore = (!forgotten && hasActiveTopics) ? memSnap.cacheBonus(forCandidateText: fc.text, segments: segs) : 0.0
            let boostCount = (!forgotten ? userBoosts[fc.text]?.count : nil) ?? 0
            let hasMultiLetterEnSeg = segs.contains(where: { $0.isEnglish && $0.text.count >= 2 })

            let isUnverifiedHybridAnyApp = isRescored
                && fc.hasEn
                && fc.cnRatio > 0.0
                && hasMultiLetterEnSeg
                && !isVerifiedLex
                && !isUserHotword
                && !isWorkspaceSafe
                && !fc.isTypoRescue
                && fullCodeMargin <= 0.0
                && boostCount == 0
            let isUnverifiedHybrid = isUnverifiedHybridAnyApp && context.appPrior != .englishHeavy
            let isUnverifiedMultiWordEnSplice = isRescored
                && fc.hasEn
                && fc.cnRatio == 0.0
                && fc.nSpaces > 0
                && !rawCode.contains(" ")
                && !isVerifiedLex
                && !isUserHotword
                && !isWorkspaceSafe
                && !fc.isTypoRescue
                && fullCodeMargin <= 0.0
                && boostCount == 0
            let spliceLmLag: Double = {
                guard (isUnverifiedHybridAnyApp || isUnverifiedMultiWordEnSplice),
                      bestPureCnLM > -1e8,
                      let rScore = rescorerScores?[idx] else { return 0.0 }
                return bestPureCnLM - rScore
            }()
            let suppressPollutedSpliceSignals = (isUnverifiedHybridAnyApp || isUnverifiedMultiWordEnSplice) && spliceLmLag >= 4.0
            let effectiveTopicCache = suppressPollutedSpliceSignals ? 0.0 : cacheScore
            let effectiveMarginScore = suppressPollutedSpliceSignals ? fullCodeMargin : marginScore

            let features = CandidateFeatures.extract(
                fc: fc,
                rescorerScore: isRescored ? rescorerScores?[idx] : nil,
                lexiconPrior: mergeResult.lexiconPriorByText[fc.text],
                segments: segs,
                rawCode: rawCode,
                context: context,
                isKnownCleanEn: isKnownCleanEn,
                isUserHotword: isUserHotword,
                isExactUserHotword: isExactUserHotword,
                isWorkspaceSafe: isWorkspaceSafe,
                enableTypoRescue: mergeResult.enableTypoRescue,
                forgotten: forgotten,
                userMargin: effectiveMarginScore,
                topicCache: effectiveTopicCache,
                userBoostCount: max(0, boostCount),
                languagePrior: mergeResult.languageIntent.englishProbability
            )

            let scoreMode: CandidateFeatures.CalibratedScoreMode
            if isRescored {
                scoreMode = .rescored
            } else if rescorerScores != nil {
                scoreMode = .unrescoredWithRescorer(rescorerMin: rescorerMin)
            } else if isEarlyExitHead {
                scoreMode = .earlyExitHead
            } else {
                scoreMode = .decoderOnly
            }

            var safetyPenalty = 0.0
            if SafetyPolicy.isCnHijackBlocked(
                isRescored: isRescored,
                isEarlyExitHead: isEarlyExitHead,
                top1IsPureCn: mergeResult.top1IsPureCn,
                fc: fc,
                decoderEnMargin: mergeResult.decoderEnMargin,
                stage1DecoderScore: mergeResult.stage1DecoderScoreByText[fc.text],
                bestCnDecoder: mergeResult.bestCnDecoder,
                cnHijackMargin: cnHijackMargin,
                isUserHotword: isUserHotword,
                isWorkspaceSafe: isWorkspaceSafe,
                userMargin: effectiveMarginScore,
                topicCache: effectiveTopicCache,
                appPrior: context.appPrior,
                isKnownCleanEn: isKnownCleanEn,
                precedingEndsWithCJK: precedingEndsWithCJK
            ) {
                safetyPenalty += SafetyPolicy.cnHijackPenalty
            }
            if forgotten { safetyPenalty += SafetyPolicy.forgottenPenalty }

            let emptyContextUnigramActive = emptyContext && rawCode.count == 4 && !fc.hasEn && isVerifiedLex
            if (isUnverifiedHybrid || isUnverifiedMultiWordEnSplice) && effectiveTopicCache <= 0.0 && effectiveMarginScore <= 0.0 && spliceLmLag >= 1.35 {
                safetyPenalty -= calWeights[3]
            }
            if isRescored,
               fc.hasEn,
               fc.cnRatio == 0.0,
               rawCode.count <= 4,
               precedingEndsWithCJK,
               !isUserHotword,
               !isWorkspaceSafe,
               effectiveMarginScore <= 0.0,
               effectiveTopicCache <= 0.0,
               boostCount == 0,
               bestPureCnLM > -1e8,
               bestPureCnNeuralScore > -1e8,
               let rScore = rescorerScores?[idx],
               (bestPureCnLM - rScore) >= 0.5
            {
                let enNeuralJoint = calWeights[0] * fc.decoderScore + calWeights[1] * rScore
                if enNeuralJoint < bestPureCnNeuralScore {
                    let lenBias = calWeights[6] * Double(max(0, fc.text.count - bestPureCnCharLen))
                    safetyPenalty -= max(0.0, calWeights[3] - calWeights[7] + lenBias)
                }
            }
            let score = features.totalScore(
                weights: calWeights,
                mode: scoreMode,
                emptyContextUnigramActive: emptyContextUnigramActive,
                safetyPenalty: safetyPenalty
            )

            let cand = Candidate(
                text: fc.text,
                rawCode: rawCode,
                score: score,
                source: isRescored ? .neuralRescorer : .neuralDecoder,
                segments: segs,
                consumedCodeLength: fc.consumedCodeLength
            )
            let isIncomplete = mergeResult.hasFullSpanCandidate && fc.consumedCodeLength < rawCode.count
            let isRescorerRejectedHybrid = (isUnverifiedHybridAnyApp && spliceLmLag >= 5.5)
                || (isUnverifiedMultiWordEnSplice && spliceLmLag >= 5.0)
            let tier = SafetyPolicy.classifyTier(
                forgotten: forgotten,
                isIncomplete: isIncomplete,
                isExactUserHotword: isExactUserHotword,
                userMargin: effectiveMarginScore,
                isRescored: isRescored,
                isEarlyExitHead: isEarlyExitHead,
                score: score,
                isTwoKey: isTwoKey,
                isVerifiedLex: isVerifiedLex,
                isKnownCleanEn: isKnownCleanEn,
                isUserHotword: isUserHotword,
                isWorkspaceSafe: isWorkspaceSafe,
                isTypoRescue: fc.isTypoRescue,
                topicCache: effectiveTopicCache,
                hasUserBoost: boostCount > 0,
                rawCodeLength: rawCode.count,
                cnRatio: fc.cnRatio,
                top1IsPureCn: mergeResult.top1IsPureCn,
                topWasForgotten: mergeResult.topWasForgotten,
                appPrior: context.appPrior,
                isRescorerRejectedHybrid: isRescorerRejectedHybrid
            )
            scored.append(RankedCandidateEntry(cand: cand, tier: tier, finalScore: score, forgotten: forgotten, incompleteTail: isIncomplete, origIdx: idx))
        }

        if !deferredEdits.isEmpty {
            scored.append(contentsOf: SafetyPolicy.arbitrateDeferredEdits(
                deferredEdits,
                againstClean: scored,
                rawCodeLength: rawCode.count,
                verifiedLexiconFullSpan: mergeResult.verifiedLexiconFullSpan,
                hasUnknownEn: hasUnknownEn
            ))
        }

        SafetyPolicy.appendFallbackAndUserMemoryTail(
            to: &scored,
            fallbackFullSpan: fallbackFullSpan,
            userBoosts: userBoosts,
            verifiedLexiconFullSpan: mergeResult.verifiedLexiconFullSpan,
            hasFullSpanCandidate: mergeResult.hasFullSpanCandidate,
            rawCode: rawCode,
            rawLower: rawLower,
            memSnap: memSnap,
            userContextMargin: userContextMargin
        )
        return scored
    }
}
