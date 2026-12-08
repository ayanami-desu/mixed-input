import Foundation

/// Unified edge + transition feature vector for log-linear lattice path scoring and offline weight training.
public struct LatticeFeatureVector: Sendable, Codable, Equatable {
    public static let featureNames: [String] = [
        "lexicon_log_prob",
        "segment_penalty",
        "multi_char_length_bonus",
        "single_char_cn_penalty",
        "incomplete_initial_penalty",
        "incomplete_phrase_penalty",
        "incomplete_prefix_freq_curve",
        "mixed_cn_en_bonus",
        "fuzzy_spatial_penalty",
        "fuzzy_chinese_sub_bias",
        "fuzzy_chinese_transpose_bias",
        "fuzzy_english_bias",
        "english_uppercase_bonus",
        "english_tech_char_bonus",
        "english_proper_noun_bonus",
        "short_en_context_delta",
        "cross_lang_switch_penalty",
        "cross_lang_switch_en_heavy_penalty",
        "english_continuity_bonus",
        "short_en_in_long_en_path_bonus",
        "particle_after_english_relief",
        "rime_gram_delta",
        "class_lm_delta",
        "cache_lm_delta",
        "user_margin_delta",
    ]

    public var lexiconLogProb: Double
    public var segmentPenalty: Double
    public var multiCharLengthBonus: Double
    public var singleCharCnPenalty: Double
    public var incompleteInitialPenalty: Double
    public var incompletePhrasePenalty: Double
    public var incompletePrefixFreqCurve: Double
    public var mixedCnEnBonus: Double
    public var fuzzySpatialPenalty: Double
    public var fuzzyChineseSubBias: Double
    public var fuzzyChineseTransposeBias: Double
    public var fuzzyEnglishBias: Double
    public var englishUppercaseBonus: Double
    public var englishTechCharBonus: Double
    public var englishProperNounBonus: Double
    public var shortEnContextDelta: Double
    public var crossLangSwitchPenalty: Double
    public var crossLangSwitchEnHeavyPenalty: Double
    public var englishContinuityBonus: Double
    public var shortEnInLongEnPathBonus: Double
    public var particleAfterEnglishRelief: Double
    public var rimeGramDelta: Double
    public var classLMDelta: Double
    public var cacheLMDelta: Double
    public var userMarginDelta: Double

    public init(
        lexiconLogProb: Double = 0.0,
        segmentPenalty: Double = 1.0,
        multiCharLengthBonus: Double = 0.0,
        singleCharCnPenalty: Double = 0.0,
        incompleteInitialPenalty: Double = 0.0,
        incompletePhrasePenalty: Double = 0.0,
        incompletePrefixFreqCurve: Double = 0.0,
        mixedCnEnBonus: Double = 0.0,
        fuzzySpatialPenalty: Double = 0.0,
        fuzzyChineseSubBias: Double = 0.0,
        fuzzyChineseTransposeBias: Double = 0.0,
        fuzzyEnglishBias: Double = 0.0,
        englishUppercaseBonus: Double = 0.0,
        englishTechCharBonus: Double = 0.0,
        englishProperNounBonus: Double = 0.0,
        shortEnContextDelta: Double = 0.0,
        crossLangSwitchPenalty: Double = 0.0,
        crossLangSwitchEnHeavyPenalty: Double = 0.0,
        englishContinuityBonus: Double = 0.0,
        shortEnInLongEnPathBonus: Double = 0.0,
        particleAfterEnglishRelief: Double = 0.0,
        rimeGramDelta: Double = 0.0,
        classLMDelta: Double = 0.0,
        cacheLMDelta: Double = 0.0,
        userMarginDelta: Double = 0.0
    ) {
        self.lexiconLogProb = lexiconLogProb
        self.segmentPenalty = segmentPenalty
        self.multiCharLengthBonus = multiCharLengthBonus
        self.singleCharCnPenalty = singleCharCnPenalty
        self.incompleteInitialPenalty = incompleteInitialPenalty
        self.incompletePhrasePenalty = incompletePhrasePenalty
        self.incompletePrefixFreqCurve = incompletePrefixFreqCurve
        self.mixedCnEnBonus = mixedCnEnBonus
        self.fuzzySpatialPenalty = fuzzySpatialPenalty
        self.fuzzyChineseSubBias = fuzzyChineseSubBias
        self.fuzzyChineseTransposeBias = fuzzyChineseTransposeBias
        self.fuzzyEnglishBias = fuzzyEnglishBias
        self.englishUppercaseBonus = englishUppercaseBonus
        self.englishTechCharBonus = englishTechCharBonus
        self.englishProperNounBonus = englishProperNounBonus
        self.shortEnContextDelta = shortEnContextDelta
        self.crossLangSwitchPenalty = crossLangSwitchPenalty
        self.crossLangSwitchEnHeavyPenalty = crossLangSwitchEnHeavyPenalty
        self.englishContinuityBonus = englishContinuityBonus
        self.shortEnInLongEnPathBonus = shortEnInLongEnPathBonus
        self.particleAfterEnglishRelief = particleAfterEnglishRelief
        self.rimeGramDelta = rimeGramDelta
        self.classLMDelta = classLMDelta
        self.cacheLMDelta = cacheLMDelta
        self.userMarginDelta = userMarginDelta
    }

    /// Smooth `[0, 1]` frequency & completion-ratio curve for trailing incomplete Xiaohe prefixes.
    /// Avoids hard frequency cliffs while keeping complete English words strictly ahead of rare prefixes.
    public static func incompletePrefixCurveValue(
        lexiconScore: Double,
        prefixCodeLength: Int,
        targetCodeLength: Int
    ) -> Double {
        let normFreq = 1.0 / (1.0 + exp(-(lexiconScore + 11.5) / 2.2))
        let coverage = targetCodeLength > 0
            ? min(1.0, max(0.0, Double(prefixCodeLength) / Double(targetCodeLength)))
            : 0.5
        return normFreq * (0.65 + 0.35 * coverage)
    }

    public func toArray() -> [Double] {
        [
            lexiconLogProb,
            segmentPenalty,
            multiCharLengthBonus,
            singleCharCnPenalty,
            incompleteInitialPenalty,
            incompletePhrasePenalty,
            incompletePrefixFreqCurve,
            mixedCnEnBonus,
            fuzzySpatialPenalty,
            fuzzyChineseSubBias,
            fuzzyChineseTransposeBias,
            fuzzyEnglishBias,
            englishUppercaseBonus,
            englishTechCharBonus,
            englishProperNounBonus,
            shortEnContextDelta,
            crossLangSwitchPenalty,
            crossLangSwitchEnHeavyPenalty,
            englishContinuityBonus,
            shortEnInLongEnPathBonus,
            particleAfterEnglishRelief,
            rimeGramDelta,
            classLMDelta,
            cacheLMDelta,
            userMarginDelta,
        ]
    }

    public mutating func add(_ other: LatticeFeatureVector) {
        lexiconLogProb += other.lexiconLogProb
        segmentPenalty += other.segmentPenalty
        multiCharLengthBonus += other.multiCharLengthBonus
        singleCharCnPenalty += other.singleCharCnPenalty
        incompleteInitialPenalty += other.incompleteInitialPenalty
        incompletePhrasePenalty += other.incompletePhrasePenalty
        incompletePrefixFreqCurve += other.incompletePrefixFreqCurve
        mixedCnEnBonus += other.mixedCnEnBonus
        fuzzySpatialPenalty += other.fuzzySpatialPenalty
        fuzzyChineseSubBias += other.fuzzyChineseSubBias
        fuzzyChineseTransposeBias += other.fuzzyChineseTransposeBias
        fuzzyEnglishBias += other.fuzzyEnglishBias
        englishUppercaseBonus += other.englishUppercaseBonus
        englishTechCharBonus += other.englishTechCharBonus
        englishProperNounBonus += other.englishProperNounBonus
        shortEnContextDelta += other.shortEnContextDelta
        crossLangSwitchPenalty += other.crossLangSwitchPenalty
        crossLangSwitchEnHeavyPenalty += other.crossLangSwitchEnHeavyPenalty
        englishContinuityBonus += other.englishContinuityBonus
        shortEnInLongEnPathBonus += other.shortEnInLongEnPathBonus
        particleAfterEnglishRelief += other.particleAfterEnglishRelief
        rimeGramDelta += other.rimeGramDelta
        classLMDelta += other.classLMDelta
        cacheLMDelta += other.cacheLMDelta
        userMarginDelta += other.userMarginDelta
    }

    public func adding(_ other: LatticeFeatureVector) -> LatticeFeatureVector {
        LatticeFeatureVector(
            lexiconLogProb: lexiconLogProb + other.lexiconLogProb,
            segmentPenalty: segmentPenalty + other.segmentPenalty,
            multiCharLengthBonus: multiCharLengthBonus + other.multiCharLengthBonus,
            singleCharCnPenalty: singleCharCnPenalty + other.singleCharCnPenalty,
            incompleteInitialPenalty: incompleteInitialPenalty + other.incompleteInitialPenalty,
            incompletePhrasePenalty: incompletePhrasePenalty + other.incompletePhrasePenalty,
            incompletePrefixFreqCurve: incompletePrefixFreqCurve + other.incompletePrefixFreqCurve,
            mixedCnEnBonus: mixedCnEnBonus + other.mixedCnEnBonus,
            fuzzySpatialPenalty: fuzzySpatialPenalty + other.fuzzySpatialPenalty,
            fuzzyChineseSubBias: fuzzyChineseSubBias + other.fuzzyChineseSubBias,
            fuzzyChineseTransposeBias: fuzzyChineseTransposeBias + other.fuzzyChineseTransposeBias,
            fuzzyEnglishBias: fuzzyEnglishBias + other.fuzzyEnglishBias,
            englishUppercaseBonus: englishUppercaseBonus + other.englishUppercaseBonus,
            englishTechCharBonus: englishTechCharBonus + other.englishTechCharBonus,
            englishProperNounBonus: englishProperNounBonus + other.englishProperNounBonus,
            shortEnContextDelta: shortEnContextDelta + other.shortEnContextDelta,
            crossLangSwitchPenalty: crossLangSwitchPenalty + other.crossLangSwitchPenalty,
            crossLangSwitchEnHeavyPenalty: crossLangSwitchEnHeavyPenalty + other.crossLangSwitchEnHeavyPenalty,
            englishContinuityBonus: englishContinuityBonus + other.englishContinuityBonus,
            shortEnInLongEnPathBonus: shortEnInLongEnPathBonus + other.shortEnInLongEnPathBonus,
            particleAfterEnglishRelief: particleAfterEnglishRelief + other.particleAfterEnglishRelief,
            rimeGramDelta: rimeGramDelta + other.rimeGramDelta,
            classLMDelta: classLMDelta + other.classLMDelta,
            cacheLMDelta: cacheLMDelta + other.cacheLMDelta,
            userMarginDelta: userMarginDelta + other.userMarginDelta
        )
    }

    public func toDictionary() -> [String: Double] {
        Dictionary(uniqueKeysWithValues: zip(Self.featureNames, toArray()))
    }
}

/// Calibrated log-linear weights unifying all lattice edge and transition scoring
/// (`.default` matches v1 equilibrium while adding smooth fuzzy, ClassLM, CacheLM, and user-margin weights).
public struct LogLinearLatticeWeights: Sendable, Codable, Equatable {
    public var version: Int
    public var lexiconLogProb: Double
    public var segmentPenalty: Double
    public var multiCharLengthBonus: Double
    public var singleCharCnPenalty: Double
    public var incompleteInitialPenalty: Double
    public var incompletePhrasePenalty: Double
    public var incompletePrefixFreqCurve: Double
    public var mixedCnEnBonus: Double
    public var fuzzySpatialPenalty: Double
    public var fuzzyChineseSubBias: Double
    public var fuzzyChineseTransposeBias: Double
    public var fuzzyEnglishBias: Double
    public var englishUppercaseBonus: Double
    public var englishTechCharBonus: Double
    public var englishProperNounBonus: Double
    public var shortEnContextDelta: Double
    public var crossLangSwitchPenalty: Double
    public var crossLangSwitchEnHeavyPenalty: Double
    public var englishContinuityBonus: Double
    public var shortEnInLongEnPathBonus: Double
    public var particleAfterEnglishRelief: Double
    public var rimeGramWeight: Double
    public var classLMWeight: Double
    public var cacheLMWeight: Double
    public var userMarginWeight: Double

    private enum CodingKeys: String, CodingKey {
        case version
        case lexiconLogProb = "lexicon_log_prob"
        case segmentPenalty = "segment_penalty"
        case multiCharLengthBonus = "multi_char_length_bonus"
        case singleCharCnPenalty = "single_char_cn_penalty"
        case incompleteInitialPenalty = "incomplete_initial_penalty"
        case incompletePhrasePenalty = "incomplete_phrase_penalty"
        case incompletePrefixFreqCurve = "incomplete_prefix_freq_curve"
        case mixedCnEnBonus = "mixed_cn_en_bonus"
        case fuzzySpatialPenalty = "fuzzy_spatial_penalty"
        case fuzzyChineseSubBias = "fuzzy_chinese_sub_bias"
        case fuzzyChineseTransposeBias = "fuzzy_chinese_transpose_bias"
        case fuzzyEnglishBias = "fuzzy_english_bias"
        case englishUppercaseBonus = "english_uppercase_bonus"
        case englishTechCharBonus = "english_tech_char_bonus"
        case englishProperNounBonus = "english_proper_noun_bonus"
        case shortEnContextDelta = "short_en_context_delta"
        case crossLangSwitchPenalty = "cross_lang_switch_penalty"
        case crossLangSwitchEnHeavyPenalty = "cross_lang_switch_en_heavy_penalty"
        case englishContinuityBonus = "english_continuity_bonus"
        case shortEnInLongEnPathBonus = "short_en_in_long_en_path_bonus"
        case particleAfterEnglishRelief = "particle_after_english_relief"
        case rimeGramWeight = "rime_gram_weight"
        case classLMWeight = "class_lm_weight"
        case cacheLMWeight = "cache_lm_weight"
        case userMarginWeight = "user_margin_weight"
    }

    public init(
        version: Int = 1,
        lexiconLogProb: Double = 1.00,
        segmentPenalty: Double = -2.20,
        multiCharLengthBonus: Double = 1.40,
        singleCharCnPenalty: Double = -3.00,
        incompleteInitialPenalty: Double = -8.50,
        incompletePhrasePenalty: Double = -10.50,
        incompletePrefixFreqCurve: Double = 1.20,
        mixedCnEnBonus: Double = 2.50,
        fuzzySpatialPenalty: Double = 1.00,
        fuzzyChineseSubBias: Double = -1.20,
        fuzzyChineseTransposeBias: Double = -4.80,
        fuzzyEnglishBias: Double = -1.00,
        englishUppercaseBonus: Double = 4.00,
        englishTechCharBonus: Double = 3.50,
        englishProperNounBonus: Double = 1.20,
        shortEnContextDelta: Double = 1.00,
        crossLangSwitchPenalty: Double = -0.80,
        crossLangSwitchEnHeavyPenalty: Double = -0.30,
        englishContinuityBonus: Double = 1.60,
        shortEnInLongEnPathBonus: Double = 3.00,
        particleAfterEnglishRelief: Double = 4.50,
        rimeGramWeight: Double = 0.80,
        classLMWeight: Double = 1.00,
        cacheLMWeight: Double = 1.00,
        userMarginWeight: Double = 1.00
    ) {
        self.version = version
        self.lexiconLogProb = lexiconLogProb
        self.segmentPenalty = segmentPenalty
        self.multiCharLengthBonus = multiCharLengthBonus
        self.singleCharCnPenalty = singleCharCnPenalty
        self.incompleteInitialPenalty = incompleteInitialPenalty
        self.incompletePhrasePenalty = incompletePhrasePenalty
        self.incompletePrefixFreqCurve = incompletePrefixFreqCurve
        self.mixedCnEnBonus = mixedCnEnBonus
        self.fuzzySpatialPenalty = fuzzySpatialPenalty
        self.fuzzyChineseSubBias = fuzzyChineseSubBias
        self.fuzzyChineseTransposeBias = fuzzyChineseTransposeBias
        self.fuzzyEnglishBias = fuzzyEnglishBias
        self.englishUppercaseBonus = englishUppercaseBonus
        self.englishTechCharBonus = englishTechCharBonus
        self.englishProperNounBonus = englishProperNounBonus
        self.shortEnContextDelta = shortEnContextDelta
        self.crossLangSwitchPenalty = crossLangSwitchPenalty
        self.crossLangSwitchEnHeavyPenalty = crossLangSwitchEnHeavyPenalty
        self.englishContinuityBonus = englishContinuityBonus
        self.shortEnInLongEnPathBonus = shortEnInLongEnPathBonus
        self.particleAfterEnglishRelief = particleAfterEnglishRelief
        self.rimeGramWeight = rimeGramWeight
        self.classLMWeight = classLMWeight
        self.cacheLMWeight = cacheLMWeight
        self.userMarginWeight = userMarginWeight
    }

    public static let `default` = LogLinearLatticeWeights()

    /// Compute the log-linear dot product `w · f` in O(1) with zero allocations.
    public func score(_ features: LatticeFeatureVector) -> Double {
        var total = 0.0
        total += lexiconLogProb * features.lexiconLogProb
        total += segmentPenalty * features.segmentPenalty
        total += multiCharLengthBonus * features.multiCharLengthBonus
        total += singleCharCnPenalty * features.singleCharCnPenalty
        total += incompleteInitialPenalty * features.incompleteInitialPenalty
        total += incompletePhrasePenalty * features.incompletePhrasePenalty
        total += incompletePrefixFreqCurve * features.incompletePrefixFreqCurve
        total += mixedCnEnBonus * features.mixedCnEnBonus
        total += fuzzySpatialPenalty * features.fuzzySpatialPenalty
        total += fuzzyChineseSubBias * features.fuzzyChineseSubBias
        total += fuzzyChineseTransposeBias * features.fuzzyChineseTransposeBias
        total += fuzzyEnglishBias * features.fuzzyEnglishBias
        total += englishUppercaseBonus * features.englishUppercaseBonus
        total += englishTechCharBonus * features.englishTechCharBonus
        total += englishProperNounBonus * features.englishProperNounBonus
        total += shortEnContextDelta * features.shortEnContextDelta
        total += crossLangSwitchPenalty * features.crossLangSwitchPenalty
        total += crossLangSwitchEnHeavyPenalty * features.crossLangSwitchEnHeavyPenalty
        total += englishContinuityBonus * features.englishContinuityBonus
        total += shortEnInLongEnPathBonus * features.shortEnInLongEnPathBonus
        total += particleAfterEnglishRelief * features.particleAfterEnglishRelief
        total += rimeGramWeight * features.rimeGramDelta
        total += classLMWeight * features.classLMDelta
        total += cacheLMWeight * features.cacheLMDelta
        total += userMarginWeight * features.userMarginDelta
        return total
    }

    /// Return weights ordered identically to `LatticeFeatureVector.featureNames`.
    public func weightsVector() -> [Double] {
        [
            lexiconLogProb,
            segmentPenalty,
            multiCharLengthBonus,
            singleCharCnPenalty,
            incompleteInitialPenalty,
            incompletePhrasePenalty,
            incompletePrefixFreqCurve,
            mixedCnEnBonus,
            fuzzySpatialPenalty,
            fuzzyChineseSubBias,
            fuzzyChineseTransposeBias,
            fuzzyEnglishBias,
            englishUppercaseBonus,
            englishTechCharBonus,
            englishProperNounBonus,
            shortEnContextDelta,
            crossLangSwitchPenalty,
            crossLangSwitchEnHeavyPenalty,
            englishContinuityBonus,
            shortEnInLongEnPathBonus,
            particleAfterEnglishRelief,
            rimeGramWeight,
            classLMWeight,
            cacheLMWeight,
            userMarginWeight,
        ]
    }

    public static func load(from url: URL) throws -> LogLinearLatticeWeights {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(LogLinearLatticeWeights.self, from: data)
    }

    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }
}
