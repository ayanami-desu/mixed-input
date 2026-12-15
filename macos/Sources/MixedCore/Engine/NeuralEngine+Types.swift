import Foundation

extension NeuralEngine {
    struct VocabFile: Decodable {
        let id_to_tok: [String]
        let sp_to_ids: [String: [Int]]
        let init_to_ids: [String: [Int]]
        let soft_neighbors: [String: [String]]
    }

    /// Fixed-capacity inline ring of the last up to 7 CJK Unicode scalar values (zero heap allocation on BeamHyp copy).
    struct TailScalars {
        var count: UInt8 = 0
        var s0: UInt32 = 0
        var s1: UInt32 = 0
        var s2: UInt32 = 0
        var s3: UInt32 = 0
        var s4: UInt32 = 0
        var s5: UInt32 = 0
        var s6: UInt32 = 0

        @inline(__always)
        mutating func append(_ scalar: UInt32) {
            switch count {
            case 0: s0 = scalar; count = 1
            case 1: s1 = scalar; count = 2
            case 2: s2 = scalar; count = 3
            case 3: s3 = scalar; count = 4
            case 4: s4 = scalar; count = 5
            case 5: s5 = scalar; count = 6
            case 6: s6 = scalar; count = 7
            default:
                s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = scalar
            }
        }

        @inline(__always)
        func reversedAt(_ offsetFromEnd: Int) -> UInt32 {
            let idx = Int(count) - 1 - offsetFromEnd
            switch idx {
            case 0: return s0
            case 1: return s1
            case 2: return s2
            case 3: return s3
            case 4: return s4
            case 5: return s5
            default: return s6
            }
        }
    }

    struct SoftNeighborEntry {
        let nbKey: UInt16
        let geoPenalty: Double
    }

    struct BeamHyp {
        var score: Double
        var text: String
        var inCnCont: Bool
        var pendingInit: UInt8
        var lastCjkID: Int
        var tailCjk: TailScalars
        var hasEn: Bool
        var nSwitches: Int
        var nSpaces: Int
        var lexScore: Double
        var lastScript: Int // 0=none, 1=CN, 2=EN
        var nEdits: UInt8 = 0
    }

    struct FsaCandidate {
        let text: String
        let decoderScore: Double
        let lexScore: Double
        let hasEn: Bool
        let nSwitches: Int
        let nSpaces: Int
        let cnRatio: Double
        let consumedCodeLength: Int
        let isTypoRescue: Bool
        let bypassHijackGuard: Bool
        let isUserHotword: Bool
        let isExactUserHotword: Bool
        let isWorkspaceSafe: Bool
        let nEdits: UInt8

        init(
            text: String,
            decoderScore: Double,
            lexScore: Double,
            hasEn: Bool,
            nSwitches: Int,
            nSpaces: Int,
            cnRatio: Double,
            consumedCodeLength: Int,
            isTypoRescue: Bool = false,
            bypassHijackGuard: Bool = false,
            isUserHotword: Bool = false,
            isExactUserHotword: Bool = false,
            isWorkspaceSafe: Bool = false,
            nEdits: UInt8 = 0
        ) {
            self.text = text
            self.decoderScore = decoderScore
            self.lexScore = lexScore
            self.hasEn = hasEn
            self.nSwitches = nSwitches
            self.nSpaces = nSpaces
            self.cnRatio = cnRatio
            self.consumedCodeLength = consumedCodeLength
            self.isTypoRescue = isTypoRescue
            self.bypassHijackGuard = bypassHijackGuard
            self.isUserHotword = isUserHotword
            self.isExactUserHotword = isExactUserHotword
            self.isWorkspaceSafe = isWorkspaceSafe
            self.nEdits = nEdits
        }
    }
}
