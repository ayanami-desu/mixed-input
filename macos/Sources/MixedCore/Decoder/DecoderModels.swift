import Foundation

public struct DecodedSegment: Sendable, Equatable, Codable {
    public let rawSlice: String
    public let text: String
    public let isEnglish: Bool
    public let isProperNoun: Bool

    public init(rawSlice: String, text: String, isEnglish: Bool, isProperNoun: Bool = false) {
        self.rawSlice = rawSlice
        self.text = text
        self.isEnglish = isEnglish
        self.isProperNoun = isProperNoun
    }
}

public enum CandidateSource: String, Sendable, Equatable, Codable {
    case l1Lexicon
    case disambiguator
}

/// Pre-accumulated L1 lattice diagnostics carried onto `Candidate` so `CandidateReranker`
/// consumes intra-sentence `.gram`, `ClassLM`, `CacheLM`, and `UserMemory` signals
/// directly without repeating any trie or dictionary lookups.
public struct CandidateLatticeStats: Sendable {
    public let hasGramStats: Bool
    public let cnTransitions: Int
    public let cnUnmatched: Int
    public let cnBonusSum: Double
    public let classBonus: Double?
    public let cacheBonus: Double?
    public let userContextMargin: Double?

    public init(
        hasGramStats: Bool,
        cnTransitions: Int,
        cnUnmatched: Int,
        cnBonusSum: Double,
        classBonus: Double? = nil,
        cacheBonus: Double? = nil,
        userContextMargin: Double? = nil
    ) {
        self.hasGramStats = hasGramStats
        self.cnTransitions = cnTransitions
        self.cnUnmatched = cnUnmatched
        self.cnBonusSum = cnBonusSum
        self.classBonus = classBonus
        self.cacheBonus = cacheBonus
        self.userContextMargin = userContextMargin
    }
}

public struct Candidate: Sendable, Equatable, Codable {
    public let text: String
    public let rawCode: String
    public let score: Double
    public let source: CandidateSource
    public let segments: [DecodedSegment]
    /// Number of leading characters of `rawCode` consumed by this candidate.
    /// Full-sentence candidates consume `rawCode.count`; prefix candidates consume a shorter prefix.
    public let consumedCodeLength: Int
    /// Non-negative spatial/edit fuzzy penalty magnitude (`0.0` for exact matches).
    public let fuzzyPenalty: Double
    /// Optional L1-computed diagnostics forwarded to `CandidateReranker` (omitted from Codable/Equatable).
    public let latticeStats: CandidateLatticeStats?

    public var isPartial: Bool {
        consumedCodeLength < rawCode.count
    }

    enum CodingKeys: String, CodingKey {
        case text, rawCode, score, source, segments, consumedCodeLength, fuzzyPenalty
    }

    public init(
        text: String,
        rawCode: String,
        score: Double,
        source: CandidateSource,
        segments: [DecodedSegment] = [],
        consumedCodeLength: Int? = nil,
        fuzzyPenalty: Double = 0.0,
        latticeStats: CandidateLatticeStats? = nil
    ) {
        self.text = text
        self.rawCode = rawCode
        self.score = score
        self.source = source
        self.segments = segments
        self.consumedCodeLength = consumedCodeLength ?? rawCode.count
        self.fuzzyPenalty = fuzzyPenalty
        self.latticeStats = latticeStats
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.text = try container.decode(String.self, forKey: .text)
        self.rawCode = try container.decode(String.self, forKey: .rawCode)
        self.score = try container.decode(Double.self, forKey: .score)
        self.source = try container.decode(CandidateSource.self, forKey: .source)
        self.segments = try container.decode([DecodedSegment].self, forKey: .segments)
        self.consumedCodeLength = try container.decode(Int.self, forKey: .consumedCodeLength)
        self.fuzzyPenalty = try container.decode(Double.self, forKey: .fuzzyPenalty)
        self.latticeStats = nil
    }

    public static func == (lhs: Candidate, rhs: Candidate) -> Bool {
        lhs.text == rhs.text
            && lhs.rawCode == rhs.rawCode
            && lhs.score == rhs.score
            && lhs.source == rhs.source
            && lhs.segments == rhs.segments
            && lhs.consumedCodeLength == rhs.consumedCodeLength
            && lhs.fuzzyPenalty == rhs.fuzzyPenalty
    }
}

public struct DecodedCandidateWithFeatures: Sendable, Equatable {
    public let candidate: Candidate
    public let features: LatticeFeatureVector
    /// Sum of non-parameterized constant edge/transition offsets so
    /// `latticeWeights.score(features) + fixedOffset == candidate.score` holds identically.
    public let fixedOffset: Double

    public init(candidate: Candidate, features: LatticeFeatureVector, fixedOffset: Double) {
        self.candidate = candidate
        self.features = features
        self.fixedOffset = fixedOffset
    }
}
