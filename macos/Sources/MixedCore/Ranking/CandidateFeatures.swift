import Foundation

/// Named, strict v2 ranking calibrator configuration loaded from `calibrator.json`.
/// Requires all 8 base weights, `cn_hijack_margin`, and the full `extra_weights` block;
/// legacy v1 files missing `extra_weights` or any required key fail decoding explicitly.
public struct CalibratorConfig: Codable, Sendable, Equatable {
    public static let defaultWeights: [Double] = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    public static let defaultCnHijackMargin: Double = -1.0
    public static let defaultEmptyCtxRescorerScale: Double = 1.0
    public static let defaultEmptyCtxLexPriorWeight: Double = 0.0
    public static let defaultAppPriorScale: Double = 1.0

    public let weights: [Double]
    public let cnHijackMargin: Double
    public let langPriorEnWeight: Double
    public let langPriorNonCnWeight: Double
    public let verifiedLexWeight: Double
    public let knownCleanEnWeight: Double
    public let cjkCtxEnWeight: Double
    public let emptyCtxRescorerScale: Double
    public let emptyCtxLexPriorWeight: Double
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

    private struct ExtraWeightsPayload: Codable {
        let lang_prior_en: Double
        let lang_prior_non_cn: Double
        let verified_lex: Double
        let known_clean_en: Double
        let cjk_ctx_en: Double
        let empty_ctx_rescorer_scale: Double
        let empty_ctx_lex_prior_weight: Double
        let app_prior_scale: Double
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
        let extra = try c.decode(ExtraWeightsPayload.self, forKey: .extra_weights)
        self.langPriorEnWeight = extra.lang_prior_en
        self.langPriorNonCnWeight = extra.lang_prior_non_cn
        self.verifiedLexWeight = extra.verified_lex
        self.knownCleanEnWeight = extra.known_clean_en
        self.cjkCtxEnWeight = extra.cjk_ctx_en
        self.emptyCtxRescorerScale = extra.empty_ctx_rescorer_scale
        self.emptyCtxLexPriorWeight = extra.empty_ctx_lex_prior_weight
        self.appPriorScale = extra.app_prior_scale
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(weights, forKey: .weights)
        try c.encode(cnHijackMargin, forKey: .cn_hijack_margin)
        let extra = ExtraWeightsPayload(
            lang_prior_en: langPriorEnWeight,
            lang_prior_non_cn: langPriorNonCnWeight,
            verified_lex: verifiedLexWeight,
            known_clean_en: knownCleanEnWeight,
            cjk_ctx_en: cjkCtxEnWeight,
            empty_ctx_rescorer_scale: emptyCtxRescorerScale,
            empty_ctx_lex_prior_weight: emptyCtxLexPriorWeight,
            app_prior_scale: appPriorScale
        )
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
