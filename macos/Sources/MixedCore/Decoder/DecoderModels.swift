import Foundation

public struct DecodedSegment: Sendable, Equatable, Codable {
    public let rawSlice: String
    public let text: String
    public let isEnglish: Bool
    public let isProperNoun: Bool
    public let isUserHotword: Bool
    public let isWorkspaceSafe: Bool

    public init(
        rawSlice: String,
        text: String,
        isEnglish: Bool,
        isProperNoun: Bool = false,
        isUserHotword: Bool = false,
        isWorkspaceSafe: Bool = false
    ) {
        self.rawSlice = rawSlice
        self.text = text
        self.isEnglish = isEnglish
        self.isProperNoun = isProperNoun
        self.isUserHotword = isUserHotword
        self.isWorkspaceSafe = isWorkspaceSafe
    }

    private enum CodingKeys: String, CodingKey {
        case rawSlice, text, isEnglish, isProperNoun, isUserHotword, isWorkspaceSafe
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.rawSlice = try c.decode(String.self, forKey: .rawSlice)
        self.text = try c.decode(String.self, forKey: .text)
        self.isEnglish = try c.decode(Bool.self, forKey: .isEnglish)
        self.isProperNoun = try c.decodeIfPresent(Bool.self, forKey: .isProperNoun) ?? false
        self.isUserHotword = try c.decodeIfPresent(Bool.self, forKey: .isUserHotword) ?? false
        self.isWorkspaceSafe = try c.decodeIfPresent(Bool.self, forKey: .isWorkspaceSafe) ?? false
    }
}

public enum CandidateSource: String, Sendable, Equatable, Codable {
    case lexicon
    case neuralDecoder
    case neuralRescorer
    case emoji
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
    /// Spatial/edit fuzzy penalty (`0.0` for exact matches; negative when fuzzy repair was applied).
    public let fuzzyPenalty: Double

    public var isPartial: Bool {
        consumedCodeLength < rawCode.count
    }

    public var isEmoji: Bool {
        source == .emoji
    }

    public var hasUserHotword: Bool {
        segments.contains(where: \.isUserHotword)
    }

    public var hasWorkspaceSafe: Bool {
        segments.contains(where: \.isWorkspaceSafe)
    }

    public init(
        text: String,
        rawCode: String,
        score: Double,
        source: CandidateSource,
        segments: [DecodedSegment] = [],
        consumedCodeLength: Int? = nil,
        fuzzyPenalty: Double = 0.0
    ) {
        self.text = text
        self.rawCode = rawCode
        self.score = score
        self.source = source
        self.segments = segments
        self.consumedCodeLength = consumedCodeLength ?? rawCode.count
        self.fuzzyPenalty = fuzzyPenalty
    }
}
