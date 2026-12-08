import Foundation

/// Additional v2 candidate-level signals supplied to `NeuralPairwiseReranker`
/// (alongside the 14 existing `PostLatticeDisambiguator` features).
public struct RerankerSignals: Sendable, Equatable {
    /// Optional explicit override for `CrossLingualClassLM` score (computed automatically if `nil`).
    public var classLMScore: Double?
    /// Session/topic cache LM log-probability delta (`0.0` when inactive).
    public var cacheLMScore: Double
    /// Personalized user selection / frequency margin (`0.0` when no history).
    public var userContextMargin: Double
    /// Non-negative spatial/edit fuzzy penalty magnitude (`0.0` for exact match).
    public var fuzzyPenalty: Double
    /// Optional override indicating preceding English proper noun presence (computed automatically if `nil`).
    public var prevEnglishProperNoun: Double?
    /// Optional override for intra-clause language consistency (computed automatically if `nil`).
    public var clauseConsistency: Double?

    public init(
        classLMScore: Double? = nil,
        cacheLMScore: Double = 0.0,
        userContextMargin: Double = 0.0,
        fuzzyPenalty: Double = 0.0,
        prevEnglishProperNoun: Double? = nil,
        clauseConsistency: Double? = nil
    ) {
        self.classLMScore = classLMScore
        self.cacheLMScore = cacheLMScore
        self.userContextMargin = userContextMargin
        self.fuzzyPenalty = fuzzyPenalty
        self.prevEnglishProperNoun = prevEnglishProperNoun
        self.clauseConsistency = clauseConsistency
    }
}

/// Ultra-lightweight (<64 KB JSON, <0.1 ms pure-Swift inference) 2-layer MLP with residual linear skip connection:
/// `score(x) = wLinear · x + (w2 · ReLU(W1 · x + b1) + b2)`.
///
/// Starting with `wLinear` anchored to `PostLatticeDisambiguator` weights and `w2 = 0` ensures performance
/// starts strictly at or above the v1 linear disambiguator and never hallucinates or alters candidate text.
public struct RerankerModel: Sendable, Codable, Equatable {
    public static let featureCount = 20

    public static let defaultFeatureNames: [String] = PostLatticeDisambiguator.featureNames + [
        "class_lm_score",
        "cache_lm_score",
        "user_context_margin",
        "fuzzy_penalty",
        "prev_english_proper_noun",
        "clause_consistency",
    ]

    public let version: Int
    public let inputDim: Int
    public let hiddenDim: Int
    public let wLinear: [Double]
    public let w1: [[Double]]
    public let b1: [Double]
    public let w2: [Double]
    public let b2: Double
    public let featureNames: [String]?

    public init(
        version: Int = 2,
        inputDim: Int = RerankerModel.featureCount,
        hiddenDim: Int = 16,
        wLinear: [Double],
        w1: [[Double]],
        b1: [Double],
        w2: [Double],
        b2: Double = 0.0,
        featureNames: [String]? = RerankerModel.defaultFeatureNames
    ) {
        self.version = version
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.wLinear = wLinear
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.featureNames = featureNames
    }

    public static let `default`: RerankerModel = {
        let dim = featureCount
        let linear: [Double] = [
            1.0,     // f0: lattice_margin
            -1.3434, // f1: cn_unmatched_ratio
            0.3717,  // f2: cn_avg_bonus
            -2.457,  // f3: has_short_tech_en
            2.7359,  // f4: short_en_x_sent_tech
            2.0875,  // f5: short_en_x_prev_tech
            -2.2,    // f6: short_en_x_sent_prose
            -1.6,    // f7: short_en_x_prev_prose
            1.1715,  // f8: short_en_x_other_en
            1.6,     // f9: short_en_x_workspace_tier2
            0.9,     // f10: short_en_x_app_en_heavy
            -1.0,    // f11: short_en_x_app_cn_heavy
            1.2797,  // f12: tech_cn_in_tech_ctx
            -0.4786, // f13: single_char_cn_ratio
            0.65,    // f14: class_lm_score
            3.50,    // f15: cache_lm_score
            1.35,    // f16: user_context_margin
            -1.00,   // f17: fuzzy_penalty
            0.55,    // f18: prev_english_proper_noun
            0.70,    // f19: clause_consistency
        ]
        // Empirical held-out A/B tests show pure linear weights (hiddenDim = 0) generalize
        // better than a 16-unit ReLU MLP over these sparse features; optional MLP layers remain
        // supported for JSON backward compatibility.
        return RerankerModel(
            version: 2,
            inputDim: dim,
            hiddenDim: 0,
            wLinear: linear,
            w1: [],
            b1: [],
            w2: [],
            b2: 0.0,
            featureNames: defaultFeatureNames
        )
    }()

    public static func load(from url: URL) throws -> RerankerModel {
        let data = try Data(contentsOf: url)
        let model = try JSONDecoder().decode(RerankerModel.self, from: data)
        guard model.inputDim > 0,
              model.hiddenDim >= 0,
              model.wLinear.count == model.inputDim,
              model.w1.count == model.hiddenDim,
              model.b1.count == model.hiddenDim,
              model.w2.count == model.hiddenDim,
              model.w1.allSatisfy({ $0.count == model.inputDim }) else {
            throw NSError(
                domain: "RerankerModel",
                code: -1,
                userInfo: [
                    NSLocalizedDescriptionKey: "Invalid RerankerModel dimensions (inputDim=\(model.inputDim), hiddenDim=\(model.hiddenDim))",
                ]
            )
        }
        return model
    }

    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }

    /// Evaluate `wLinear · x + (w2 · ReLU(W1 · x + b1) + b2)` in pure Swift with zero heap allocations.
    public func score(features: [Double]) -> Double {
        let n = min(features.count, min(inputDim, wLinear.count))
        var linear = 0.0
        for i in 0..<n {
            linear += wLinear[i] * features[i]
        }

        let hCount = min(hiddenDim, min(w1.count, min(b1.count, w2.count)))
        if hCount == 0 {
            return linear + b2
        }
        var mlp = b2
        for h in 0..<hCount {
            let weight = w2[h]
            if weight == 0.0 { continue }
            var act = b1[h]
            let row = w1[h]
            let rowN = min(n, row.count)
            for i in 0..<rowN {
                act += row[i] * features[i]
            }
            if act > 0.0 {
                mlp += weight * act
            }
        }
        return linear + mlp
    }

    /// Rerank an existing candidate list using an arbitrary feature extractor (never invents or mutates text).
    public func rerank(
        candidates: [Candidate],
        featureExtractor: (Candidate) -> [Double],
        limit: Int
    ) -> [Candidate] {
        guard limit > 0, !candidates.isEmpty else { return [] }
        guard candidates.count > 1 else { return Array(candidates.prefix(limit)) }

        var scored: [(candidate: Candidate, score: Double)] = []
        scored.reserveCapacity(candidates.count)

        for cand in candidates {
            let feats = featureExtractor(cand)
            let s = score(features: feats)
            let updated = Candidate(
                text: cand.text,
                rawCode: cand.rawCode,
                score: s,
                source: .disambiguator,
                segments: cand.segments,
                consumedCodeLength: cand.consumedCodeLength,
                fuzzyPenalty: cand.fuzzyPenalty
            )
            scored.append((updated, s))
        }

        scored.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.candidate.text < $1.candidate.text
        }
        return scored.prefix(limit).map(\.candidate)
    }
}

/// High-level 20-dimensional neural pairwise reranker combining `PostLatticeDisambiguator`,
/// `CrossLingualClassLM`, and v2 cache/user/fuzzy/clause signals.
public final class NeuralPairwiseReranker: Sendable {
    public let model: RerankerModel
    public let baseDisambiguator: PostLatticeDisambiguator
    public let classLM: CrossLingualClassLM

    public init(
        model: RerankerModel = .default,
        baseDisambiguator: PostLatticeDisambiguator = PostLatticeDisambiguator(),
        classLM: CrossLingualClassLM = .default
    ) {
        self.model = model
        self.baseDisambiguator = baseDisambiguator
        self.classLM = classLM
    }

    /// Extract the full 20-dimensional feature vector for a single candidate.
    public func extractFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        signals: RerankerSignals = RerankerSignals()
    ) -> [Double] {
        var feats = baseDisambiguator.extractFeatures(
            candidate: candidate,
            bestLatticeScore: bestLatticeScore,
            context: context
        )
        feats.reserveCapacity(RerankerModel.featureCount)

        let classScore = signals.classLMScore
            ?? classLM.crossBoundaryBonus(precedingText: context.precedingText, segments: candidate.segments)
        let prevProper = signals.prevEnglishProperNoun
            ?? computePrevEnglishProperNoun(candidate: candidate, context: context)
        let clauseScore = signals.clauseConsistency
            ?? computeClauseConsistency(candidate: candidate, context: context)

        feats.append(classScore)                   // f14: class_lm_score
        feats.append(signals.cacheLMScore)         // f15: cache_lm_score
        feats.append(signals.userContextMargin)    // f16: user_context_margin
        feats.append(signals.fuzzyPenalty)         // f17: fuzzy_penalty
        feats.append(prevProper)                   // f18: prev_english_proper_noun
        feats.append(clauseScore)                  // f19: clause_consistency
        return feats
    }

    /// Rerank candidates with the 20-dimensional `RerankerModel`.
    public func rerank(
        candidates: [Candidate],
        context: TypingContext,
        signalsProvider: ((Candidate) -> RerankerSignals)? = nil,
        limit: Int
    ) -> [Candidate] {
        guard limit > 0, !candidates.isEmpty else { return [] }
        guard candidates.count > 1 else { return Array(candidates.prefix(limit)) }

        let bestLattice = candidates.first?.score ?? 0.0
        return model.rerank(
            candidates: candidates,
            featureExtractor: { cand in
                let sig = signalsProvider?(cand) ?? RerankerSignals()
                return self.extractFeatures(
                    candidate: cand,
                    bestLatticeScore: bestLattice,
                    context: context,
                    signals: sig
                )
            },
            limit: limit
        )
    }

    private func computePrevEnglishProperNoun(candidate: Candidate, context: TypingContext) -> Double {
        let prevClasses = classLM.precedingClasses(in: context.precedingText)
        let hasPrevClass = !prevClasses.isEmpty
        guard hasPrevClass || MixedLatticeDecoder.hasPrecedingTechEnglishToken(String(context.precedingText.suffix(36))) else {
            return 0.0
        }
        // Only activate for candidates that contain an English token so linear weights remain pairwise discriminative.
        let candHasEn = candidate.segments.contains(where: \.isEnglish)
        return candHasEn ? 1.0 : 0.0
    }

    private func computeClauseConsistency(candidate: Candidate, context: TypingContext) -> Double {
        let segs = candidate.segments
        guard !segs.isEmpty else { return 0.0 }

        var switches = 0
        var enCount = 0
        var cnCount = 0
        var shortLowerEnCount = 0

        for (idx, seg) in segs.enumerated() {
            if idx > 0 && segs[idx - 1].isEnglish != seg.isEnglish {
                switches += 1
            }
            if seg.isEnglish {
                enCount += 1
                if seg.rawSlice.count <= 3 && !seg.rawSlice.contains(where: \.isUppercase) {
                    shortLowerEnCount += 1
                }
            } else {
                cnCount += 1
            }
        }

        // Pure Chinese or pure English path with zero switches is consistent by default.
        if switches == 0 {
            return (enCount == 0 && context.appPrior == .chineseHeavy) ? 0.5 : 0.25
        }

        // Excessive back-and-forth language switches within a single candidate indicate fragmented decoding.
        if switches >= 3 {
            return -0.5 * Double(switches - 2)
        }

        // In a pure Chinese clause without tech signals, a lone short lowercase English hijack breaks consistency.
        if cnCount > 0 && shortLowerEnCount > 0 && context.appPrior != .englishHeavy {
            let prevClasses = classLM.precedingClasses(in: context.precedingText)
            if prevClasses.isEmpty {
                return -0.4
            }
        }
        return 0.2
    }
}
