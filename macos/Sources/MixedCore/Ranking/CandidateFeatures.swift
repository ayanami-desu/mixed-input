import Foundation

/// Named, versioned ranking calibrator weights loaded from `calibrator.json`.
/// Backward-compatible with legacy 8-weight `calibrator.json` files: absent optional fields
/// default to current production behavior so existing bundles decode identically.
public struct CalibratorConfig: Codable, Sendable, Equatable {
    public static let defaultWeights: [Double] = [0.767, 0.223, 0.035, 1.098, 0.111, 0.080, 0.030, -0.775]
    public static let defaultCnHijackMargin: Double = -2.0
    public static let defaultEmptyCtxRescorerScale: Double = 0.20
    public static let defaultEmptyCtxLexPriorWeight: Double = 0.70
    public static let defaultAppPriorScale: Double = 1.0

    public let weights: [Double]
    public let cnHijackMargin: Double
    /// Weight on `(languagePrior - 0.5) * (hasEn ? 1.0 : 0.0)`.
    public let langPriorEnWeight: Double
    /// Weight on `(languagePrior - 0.5) * (1.0 - cnRatio)`.
    public let langPriorNonCnWeight: Double
    /// Weight on `isVerifiedLex ? 1.0 : 0.0`.
    public let verifiedLexWeight: Double
    /// Weight on `isKnownCleanEn ? 1.0 : 0.0`.
    public let knownCleanEnWeight: Double
    /// Weight on `(precedingEndsWithCJK && hasEn) ? 1.0 : 0.0`.
    public let cjkCtxEnWeight: Double
    /// Scale applied to Gemma-3 rescorer LP during empty-context 4-key CN unigram blend.
    public let emptyCtxRescorerScale: Double
    /// Weight applied to MmapLexicon unigram prior during empty-context 4-key CN blend.
    public let emptyCtxLexPriorWeight: Double
    /// Scale applied to `appPriorDelta`.
    public let appPriorScale: Double

    public init(
        weights: [Double] = CalibratorConfig.defaultWeights,
        cnHijackMargin: Double = CalibratorConfig.defaultCnHijackMargin,
        langPriorEnWeight: Double = 0.0,
        langPriorNonCnWeight: Double = 0.0,
        verifiedLexWeight: Double = 0.0,
        knownCleanEnWeight: Double = 0.0,
        cjkCtxEnWeight: Double = 0.0,
        emptyCtxRescorerScale: Double = CalibratorConfig.defaultEmptyCtxRescorerScale,
        emptyCtxLexPriorWeight: Double = CalibratorConfig.defaultEmptyCtxLexPriorWeight,
        appPriorScale: Double = CalibratorConfig.defaultAppPriorScale
    ) {
        self.weights = weights
        self.cnHijackMargin = cnHijackMargin
        self.langPriorEnWeight = langPriorEnWeight
        self.langPriorNonCnWeight = langPriorNonCnWeight
        self.verifiedLexWeight = verifiedLexWeight
        self.knownCleanEnWeight = knownCleanEnWeight
        self.cjkCtxEnWeight = cjkCtxEnWeight
        self.emptyCtxRescorerScale = emptyCtxRescorerScale
        self.emptyCtxLexPriorWeight = emptyCtxLexPriorWeight
        self.appPriorScale = appPriorScale
    }

    private enum CodingKeys: String, CodingKey {
        case weights
        case cn_hijack_margin
        case extra_weights
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let w = try c.decode([Double].self, forKey: .weights)
        guard w.count == 8 else {
            throw DecodingError.dataCorruptedError(
                forKey: .weights,
                in: c,
                debugDescription: "Expected exactly 8 base calibrator weights, got \(w.count)"
            )
        }
        self.weights = w
        self.cnHijackMargin = try c.decode(Double.self, forKey: .cn_hijack_margin)
        let extra = try c.decodeIfPresent([String: Double].self, forKey: .extra_weights) ?? [:]
        self.langPriorEnWeight = extra["lang_prior_en"] ?? 0.0
        self.langPriorNonCnWeight = extra["lang_prior_non_cn"] ?? 0.0
        self.verifiedLexWeight = extra["verified_lex"] ?? 0.0
        self.knownCleanEnWeight = extra["known_clean_en"] ?? 0.0
        self.cjkCtxEnWeight = extra["cjk_ctx_en"] ?? 0.0
        self.emptyCtxRescorerScale = extra["empty_ctx_rescorer_scale"] ?? Self.defaultEmptyCtxRescorerScale
        self.emptyCtxLexPriorWeight = extra["empty_ctx_lex_prior_weight"] ?? Self.defaultEmptyCtxLexPriorWeight
        self.appPriorScale = extra["app_prior_scale"] ?? Self.defaultAppPriorScale
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(weights, forKey: .weights)
        try c.encode(cnHijackMargin, forKey: .cn_hijack_margin)
        let extra: [String: Double] = [
            "lang_prior_en": langPriorEnWeight,
            "lang_prior_non_cn": langPriorNonCnWeight,
            "verified_lex": verifiedLexWeight,
            "known_clean_en": knownCleanEnWeight,
            "cjk_ctx_en": cjkCtxEnWeight,
            "empty_ctx_rescorer_scale": emptyCtxRescorerScale,
            "empty_ctx_lex_prior_weight": emptyCtxLexPriorWeight,
            "app_prior_scale": appPriorScale,
        ]
        try c.encode(extra, forKey: .extra_weights)
    }
}

/// Serializable per-candidate feature snapshot exported on demand for offline ranker calibration
/// (zero overhead on production decode path).
public struct CandidateFeatureRecord: Codable, Sendable, Equatable {
    public let text: String
    public var resolvedText: String
    public let tier: Int
    public let origIdx: Int
    public let forgotten: Bool
    public let incompleteTail: Bool
    public let scoreMode: String
    public let emptyCtxUnigramActive: Bool
    public let p1Score: Double
    public let p2Score: Double
    public let lexScore: Double
    public let lexiconPrior: Double?
    public let hasEn: Bool
    public let nSwitches: Int
    public let nSpaces: Int
    public let charLen: Int
    public let cnRatio: Double
    public let languagePrior: Double
    public let isVerifiedLex: Bool
    public let isKnownCleanEn: Bool
    public let precedingEndsWithCJK: Bool
    public let appPriorDelta: Double
    public let fixedPersonalizationDelta: Double
    public let safetyPenalty: Double
    public let unverifiedSplicePenaltyActive: Bool
    public let cjkShortEnNeutralizeActive: Bool
    public let cjkShortEnLenDelta: Int
    public let stage1EnMargin: Double?
    public let currentFinalScore: Double
}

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
    public let isVerifiedLex: Bool
    public let isKnownCleanEn: Bool
    public let precedingEndsWithCJK: Bool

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
        languagePrior: Double = 0.5,
        isVerifiedLex: Bool = false,
        isKnownCleanEn: Bool = false,
        precedingEndsWithCJK: Bool = false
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
        self.isVerifiedLex = isVerifiedLex
        self.isKnownCleanEn = isKnownCleanEn
        self.precedingEndsWithCJK = precedingEndsWithCJK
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
        isVerifiedLex: Bool = false,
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
            languagePrior: languagePrior,
            isVerifiedLex: isVerifiedLex,
            isKnownCleanEn: isKnownCleanEn,
            precedingEndsWithCJK: precedingEndsWithCJK
        )
    }

    /// Compute calibrated linear combination of Stage-1, Stage-2, structural, and observable extra features.
    public func calibratedBaseScore(
        calibrator: CalibratorConfig,
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false
    ) -> Double {
        let w = calibrator.weights
        let langCentered = languagePrior - 0.5
        let structural = w[3] * (hasEn ? 1.0 : 0.0)
            + w[4] * Double(nSwitches)
            + w[5] * Double(nSpaces)
            + w[6] * Double(textLength)
            + w[7] * cnRatio
            + calibrator.langPriorEnWeight * (hasEn ? langCentered : 0.0)
            + calibrator.langPriorNonCnWeight * ((1.0 - cnRatio) * langCentered)
            + calibrator.verifiedLexWeight * (isVerifiedLex ? 1.0 : 0.0)
            + calibrator.knownCleanEnWeight * (isKnownCleanEn ? 1.0 : 0.0)
            + calibrator.cjkCtxEnWeight * ((precedingEndsWithCJK && hasEn) ? 1.0 : 0.0)

        switch mode {
        case .rescored:
            let resLP = rescorerScore ?? 0.0
            if emptyContextUnigramActive, let lexPrior = lexiconPrior {
                // With empty preceding context (<bos> only), Gemma-3 measures sentence-starter likelihood
                // rather than standalone word frequency. Blend down <bos> weight and anchor to MmapLexicon prior.
                return w[0] * decoderScore
                    + (calibrator.emptyCtxRescorerScale * w[1]) * resLP
                    + w[2] * lexScore
                    + calibrator.emptyCtxLexPriorWeight * lexPrior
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

    /// Compute calibrated linear combination using legacy 8-weight array.
    public func calibratedBaseScore(
        weights w: [Double],
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false
    ) -> Double {
        calibratedBaseScore(
            calibrator: CalibratorConfig(weights: w),
            mode: mode,
            emptyContextUnigramActive: emptyContextUnigramActive
        )
    }

    /// Compute additive personalization, hotword, and typo delta excluding `appPriorDelta`.
    public func fixedPersonalizationDelta() -> Double {
        let marginDelta = (userMargin != 0.0) ? (userMargin * 5.2) : 0.0
        let topicDelta = (topicCache > 0.0) ? (topicCache * 6.5) : 0.0
        return marginDelta
            + topicDelta
            + userFreqBoost
            + hotwordBoost
            + workspaceBoost
            - typoPenalty
    }

    /// Compute additive personalization, app-prior, hotword, and typo delta.
    public func personalizationAndPriorDelta(appPriorScale: Double = 1.0) -> Double {
        fixedPersonalizationDelta() + appPriorDelta * appPriorScale
    }

    /// Compute final observable candidate score using `CalibratorConfig`.
    public func totalScore(
        calibrator: CalibratorConfig,
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false,
        safetyPenalty: Double = 0.0
    ) -> Double {
        calibratedBaseScore(calibrator: calibrator, mode: mode, emptyContextUnigramActive: emptyContextUnigramActive)
            + personalizationAndPriorDelta(appPriorScale: calibrator.appPriorScale)
            + safetyPenalty
    }

    /// Compute final observable candidate score using legacy 8-weight array.
    public func totalScore(
        weights: [Double],
        mode: CalibratedScoreMode,
        emptyContextUnigramActive: Bool = false,
        safetyPenalty: Double = 0.0
    ) -> Double {
        totalScore(
            calibrator: CalibratorConfig(weights: weights),
            mode: mode,
            emptyContextUnigramActive: emptyContextUnigramActive,
            safetyPenalty: safetyPenalty
        )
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
        calibrator: CalibratorConfig,
        rescorerBudget: Int,
        hasUnknownEn: (String) -> Bool,
        userContextMargin: (_ rawCode: String, _ text: String, _ segments: [DecodedSegment]) -> Double,
        featureRecords: UnsafeMutablePointer<[CandidateFeatureRecord]>? = nil
    ) -> [RankedCandidateEntry] {
        let calWeights = calibrator.weights
        let cnHijackMargin = calibrator.cnHijackMargin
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
                isVerifiedLex: isVerifiedLex,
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
            var unverifiedSplicePenaltyActive = false
            if (isUnverifiedHybrid || isUnverifiedMultiWordEnSplice) && effectiveTopicCache <= 0.0 && effectiveMarginScore <= 0.0 && spliceLmLag >= 1.35 {
                safetyPenalty -= calWeights[3]
                unverifiedSplicePenaltyActive = true
            }
            var cjkShortEnNeutralizeActive = false
            var cjkShortEnLenDelta = 0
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
                    cjkShortEnNeutralizeActive = true
                    cjkShortEnLenDelta = max(0, fc.text.count - bestPureCnCharLen)
                    let lenBias = calWeights[6] * Double(cjkShortEnLenDelta)
                    safetyPenalty -= max(0.0, calWeights[3] - calWeights[7] + lenBias)
                }
            }
            let score = features.totalScore(
                calibrator: calibrator,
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
            if let featureRecords {
                let modeName: String
                let effectiveP2: Double
                switch scoreMode {
                case .rescored:
                    modeName = "rescored"
                    effectiveP2 = rescorerScores?[idx] ?? 0.0
                case .unrescoredWithRescorer(let rMin):
                    modeName = "unrescored"
                    effectiveP2 = rMin - 4.0
                case .earlyExitHead:
                    modeName = "early_exit"
                    effectiveP2 = 0.0
                case .decoderOnly:
                    modeName = "decoder_only"
                    effectiveP2 = 0.0
                }
                let s1Margin: Double? = {
                    guard mergeResult.bestCnDecoder > -1e8 else { return nil }
                    if let real = mergeResult.stage1DecoderScoreByText[fc.text] {
                        return real - mergeResult.bestCnDecoder
                    }
                    return min(mergeResult.decoderEnMargin, fc.decoderScore - mergeResult.bestCnDecoder)
                }()
                featureRecords.pointee.append(CandidateFeatureRecord(
                    text: fc.text,
                    resolvedText: fc.text,
                    tier: tier,
                    origIdx: idx,
                    forgotten: forgotten,
                    incompleteTail: isIncomplete,
                    scoreMode: modeName,
                    emptyCtxUnigramActive: emptyContextUnigramActive && features.lexiconPrior != nil,
                    p1Score: features.decoderScore,
                    p2Score: effectiveP2,
                    lexScore: features.lexScore,
                    lexiconPrior: features.lexiconPrior,
                    hasEn: features.hasEn,
                    nSwitches: features.nSwitches,
                    nSpaces: features.nSpaces,
                    charLen: features.textLength,
                    cnRatio: features.cnRatio,
                    languagePrior: features.languagePrior,
                    isVerifiedLex: features.isVerifiedLex,
                    isKnownCleanEn: features.isKnownCleanEn,
                    precedingEndsWithCJK: features.precedingEndsWithCJK,
                    appPriorDelta: features.appPriorDelta,
                    fixedPersonalizationDelta: features.fixedPersonalizationDelta(),
                    safetyPenalty: safetyPenalty,
                    unverifiedSplicePenaltyActive: unverifiedSplicePenaltyActive,
                    cjkShortEnNeutralizeActive: cjkShortEnNeutralizeActive,
                    cjkShortEnLenDelta: cjkShortEnLenDelta,
                    stage1EnMargin: s1Margin,
                    currentFinalScore: score
                ))
            }
        }

        let preTailCount = scored.count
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
        if let featureRecords, scored.count > preTailCount {
            for entry in scored[preTailCount...] {
                let text = entry.cand.text
                let hasEn = text.contains(where: { $0.isASCII && $0.isLetter })
                let cjkCount = text.filter(MixedTextFormatter.isCJK).count
                featureRecords.pointee.append(CandidateFeatureRecord(
                    text: text,
                    resolvedText: text,
                    tier: entry.tier,
                    origIdx: entry.origIdx,
                    forgotten: entry.forgotten,
                    incompleteTail: entry.incompleteTail,
                    scoreMode: entry.cand.source == .neuralRescorer ? "deferred_edit" : "tail",
                    emptyCtxUnigramActive: false,
                    p1Score: 0.0,
                    p2Score: 0.0,
                    lexScore: 0.0,
                    lexiconPrior: nil,
                    hasEn: hasEn,
                    nSwitches: 0,
                    nSpaces: text.filter { $0 == " " }.count,
                    charLen: text.count,
                    cnRatio: Double(cjkCount) / Double(max(1, text.count)),
                    languagePrior: mergeResult.languageIntent.englishProbability,
                    isVerifiedLex: mergeResult.verifiedLexiconFullSpan.contains(text),
                    isKnownCleanEn: hasEn && !hasUnknownEn(text),
                    precedingEndsWithCJK: precedingEndsWithCJK,
                    appPriorDelta: 0.0,
                    fixedPersonalizationDelta: 0.0,
                    safetyPenalty: 0.0,
                    unverifiedSplicePenaltyActive: false,
                    cjkShortEnNeutralizeActive: false,
                    cjkShortEnLenDelta: 0,
                    stage1EnMargin: nil,
                    currentFinalScore: entry.finalScore
                ))
            }
        }
        return scored
    }
}
