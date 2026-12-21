import Foundation

/// Compact snapshot of a single candidate at one stage of the decoding pipeline.
public struct StageCandidateSnapshot: Codable, Sendable, Equatable {
    public let text: String
    public let score: Double
    public let source: String
    public let nEdits: Int
    public let tier: Int?
    public let rescorerScore: Double?
    public let consumedCodeLength: Int?

    public init(
        text: String,
        score: Double,
        source: String,
        nEdits: Int = 0,
        tier: Int? = nil,
        rescorerScore: Double? = nil,
        consumedCodeLength: Int? = nil
    ) {
        self.text = text
        self.score = score
        self.source = source
        self.nEdits = nEdits
        self.tier = tier
        self.rescorerScore = rescorerScore
        self.consumedCodeLength = consumedCodeLength
    }
}

/// Snapshot of candidates captured at a named pipeline stage.
public struct DecodeStageSnapshot: Codable, Sendable, Equatable {
    public let stage: String
    public let totalCount: Int
    public let candidates: [StageCandidateSnapshot]
}

/// Lifecycle position of an expected target string at one stage.
public struct TargetStagePosition: Codable, Sendable, Equatable {
    public let stage: String
    public let exactRank: Int?
    public let ciRank: Int?
    public let matchedText: String?
    public let score: Double?
    public let rescorerScore: Double?
    public let tier: Int?
}

/// Diagnoses where a target candidate succeeded, lost rank, or was dropped across the full pipeline.
public struct TargetLifecycleAnalysis: Codable, Sendable, Equatable {
    public let expected: String
    public let finalTop1: String
    public let outcome: String
    public let inRescorerBudgetExact: Bool
    public let inRescorerBudgetCI: Bool
    public let stages: [TargetStagePosition]
}

/// Full per-query diagnostic trace captured on demand (zero overhead in production decode path).
public struct DecodeTrace: Codable, Sendable, Equatable {
    public var rawCode: String
    public var precedingContext: String
    public var rescorerBudget: Int
    public var rescorerRan: Bool
    public var skippedEarlyExit: Bool
    public var stages: [DecodeStageSnapshot]

    private enum CodingKeys: String, CodingKey {
        case rawCode
        case precedingContext
        case rescorerBudget
        case rescorerRan
        case skippedEarlyExit
        case stages
    }

    public init(
        rawCode: String = "",
        precedingContext: String = "",
        rescorerBudget: Int = 8,
        rescorerRan: Bool = false,
        skippedEarlyExit: Bool = false,
        stages: [DecodeStageSnapshot] = []
    ) {
        self.rawCode = rawCode
        self.precedingContext = precedingContext
        self.rescorerBudget = rescorerBudget
        self.rescorerRan = rescorerRan
        self.skippedEarlyExit = skippedEarlyExit
        self.stages = stages
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.rawCode = try container.decode(String.self, forKey: .rawCode)
        self.precedingContext = try container.decode(String.self, forKey: .precedingContext)
        self.rescorerBudget = try container.decode(Int.self, forKey: .rescorerBudget)
        self.rescorerRan = try container.decodeIfPresent(Bool.self, forKey: .rescorerRan) ?? false
        self.skippedEarlyExit = try container.decodeIfPresent(Bool.self, forKey: .skippedEarlyExit) ?? false
        self.stages = try container.decode([DecodeStageSnapshot].self, forKey: .stages)
    }

    public mutating func record(stage: String, candidates: [StageCandidateSnapshot], cap: Int = 20) {
        let clipped = candidates.count > cap ? Array(candidates.prefix(cap)) : candidates
        stages.append(DecodeStageSnapshot(stage: stage, totalCount: candidates.count, candidates: clipped))
    }

    public func analyze(expected: String) -> TargetLifecycleAnalysis {
        let expLower = expected.lowercased()
        var stagePositions: [TargetStagePosition] = []
        stagePositions.reserveCapacity(stages.count)

        var posByStage: [String: TargetStagePosition] = [:]
        var inBudgetExact = false
        var inBudgetCI = false

        for snap in stages {
            var exactRank: Int? = nil
            var ciRank: Int? = nil
            var matched: StageCandidateSnapshot? = nil

            for (idx, cand) in snap.candidates.enumerated() {
                if exactRank == nil && cand.text == expected {
                    exactRank = idx
                    matched = cand
                }
                if ciRank == nil && cand.text.lowercased() == expLower {
                    ciRank = idx
                    if matched == nil { matched = cand }
                }
                if exactRank != nil && ciRank != nil { break }
            }

            if snap.stage == "mergedPool" {
                if let er = exactRank, er < rescorerBudget, snap.candidates[er].source != "tail" {
                    inBudgetExact = true
                }
                if let cr = ciRank, cr < rescorerBudget, snap.candidates[cr].source != "tail" {
                    inBudgetCI = true
                }
            }

            let pos = TargetStagePosition(
                stage: snap.stage,
                exactRank: exactRank,
                ciRank: ciRank,
                matchedText: matched?.text,
                score: matched?.score,
                rescorerScore: matched?.rescorerScore,
                tier: matched?.tier
            )
            stagePositions.append(pos)
            posByStage[snap.stage] = pos
        }

        let finalSnap = stages.last
        let finalTop1 = finalSnap?.candidates.first?.text ?? ""
        let finalPos = posByStage["final"]
        let rawBeamPos = posByStage["rawBeam"]
        let sanitizedPos = posByStage["sanitized"]
        let fallbackPos = posByStage["fallback"]
        let postRankPos = posByStage["postRanked"]
        let casingPos = posByStage["casingResolved"]

        let outcome: String
        if finalTop1 == expected {
            outcome = "top1_exact"
        } else if finalTop1.lowercased() == expLower {
            outcome = "casing_only_at_top1"
        } else if rawBeamPos?.ciRank == nil && sanitizedPos?.ciRank == nil && fallbackPos?.ciRank == nil {
            outcome = "never_recalled"
        } else if rawBeamPos?.ciRank != nil && sanitizedPos?.ciRank == nil && fallbackPos?.ciRank == nil {
            outcome = "dropped_at_sanitize"
        } else if !inBudgetCI && (sanitizedPos?.ciRank != nil || fallbackPos?.ciRank != nil) {
            outcome = "dropped_at_merge_budget"
        } else if postRankPos?.ciRank == 0 || casingPos?.ciRank == 0, finalPos?.ciRank != 0 {
            outcome = "dropped_at_prefix_interleave"
        } else if let finalCI = finalPos?.ciRank, finalCI > 0 && finalCI < 5 {
            outcome = "ranked_2_to_5"
        } else if let finalCI = finalPos?.ciRank, finalCI >= 5 {
            outcome = "ranked_beyond_5"
        } else if inBudgetCI {
            if skippedEarlyExit {
                outcome = "early_exit_missed"
            } else if !(rescorerRan || posByStage["rescored"] != nil) {
                outcome = "rescorer_not_run"
            } else {
                outcome = "demoted_after_rescorer"
            }
        } else {
            outcome = "lost_in_pipeline"
        }

        return TargetLifecycleAnalysis(
            expected: expected,
            finalTop1: finalTop1,
            outcome: outcome,
            inRescorerBudgetExact: inBudgetExact,
            inRescorerBudgetCI: inBudgetCI,
            stages: stagePositions
        )
    }
}
