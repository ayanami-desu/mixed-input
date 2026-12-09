import Foundation

// MARK: - Flat Arena & Incremental Prefix Cache

internal struct LatticeEdge {
    let rawStart: UInt16
    let rawLen: UInt16
    let text: String
    let isEnglish: Bool
    let isProperNoun: Bool
}

internal struct LatticeNode {
    var score: Double
    var lmCtx: UInt64
    var bridgedCnCtx: UInt64
    var surfaceHash: UInt64
    var parentIdx: Int32
    var edgeIdx: Int32
    var fuzzyPenalty: Double
    var classBonus: Double
    var gramBonusSum: Double
    var segmentUserMargin: Double
    var gramTransitions: UInt16
    var gramUnmatched: UInt16
    var flags: UInt8
    var featIdx: Int32

    static let flagHasEnglish: UInt8      = 1 << 0
    static let flagLastFuzzy: UInt8       = 1 << 1
    static let flagLastIsEnglish: UInt8   = 1 << 2
    static let flagLastWordLike: UInt8    = 1 << 3
    static let flagLastRawGe3: UInt8      = 1 << 4
    static let flagPriorLongEn: UInt8     = 1 << 5
    static let flagHasSeg: UInt8          = 1 << 6

    @inline(__always) var hasEnglishSegment: Bool { (flags & Self.flagHasEnglish) != 0 }
    @inline(__always) var lastSegmentWasFuzzy: Bool { (flags & Self.flagLastFuzzy) != 0 }
    @inline(__always) var lastIsEnglish: Bool { (flags & Self.flagLastIsEnglish) != 0 }
    @inline(__always) var lastWordLike: Bool { (flags & Self.flagLastWordLike) != 0 }
    @inline(__always) var lastRawLenGe3: Bool { (flags & Self.flagLastRawGe3) != 0 }
    @inline(__always) var hasPriorLongEnInPath: Bool { (flags & Self.flagPriorLongEn) != 0 }
    @inline(__always) var hasSegments: Bool { (flags & Self.flagHasSeg) != 0 }
}

internal struct FeatureEntry {
    var features: LatticeFeatureVector
    var fixedOffset: Double
}

internal struct IncrementalLatticeCache {
    var isValid: Bool = false
    var rawCode: String = ""
    var rawBytes: [UInt8] = []
    var lowerBytes: [UInt8] = []
    var validLowerPairAt: [Bool] = []
    var weakSyllableCache: [Bool?] = []
    var exact4CharCache: [Bool?] = []

    var precedingText: String = ""
    var cachedClassSummary: CrossLingualClassLM.PrecedingContextSummary? = nil
    var cachedHasPrevTechSignal: Bool = false
    var cachedPrevTrailingCJK2: String = ""
    var cachedPrevTrailingEnglishLower: String = ""
    var cachedInitialEncodedCN: UInt64 = 0
    var cachedInitialBridgedCN: UInt64 = 0
    var appPrior: AppLanguagePrior = .balanced
    var workspaceTier2Tokens: Set<String> = []
    var beamWidth: Int = 0
    var userSnapVersion: UInt64 = 0
    var overlaySnapVersion: UInt64 = 0
    var pureEndPeeksNextByte: Bool = false
    var pureEndWasEmpty: Bool = false
    var exactEnMaskAtEnd: UInt32 = 0

    var nodeArena: ContiguousArray<LatticeNode> = []
    var edgeArena: ContiguousArray<LatticeEdge> = []
    var scratchBucket: [LatticeNode] = []
    var seenHashScratch: [UInt64] = []
    var edgeIdxScratch: [Int32] = []
    /// Pure mid-sentence DP node ranges `0..<rawBytes.count` (NO `isRear`, NO incomplete-prefix edges).
    var pureDpRanges: [Range<Int>] = []
    /// Arena watermarks after each `pureDpRanges[k]` so truncation on backspace / middle-edit is O(1).
    var pureNodeEndAt: [Int] = []
    var pureEdgeEndAt: [Int] = []
    /// Cached `lookupChinese` prefix lists for `interleavePrefixCandidates` (`len = 2, 4, 6, 8`),
    /// valid for the current `rawBytes` prefix up to `len` until invalidated.
    var prefixLookupCache: [Int: (limit: Int, entries: [LexiconEntry])] = [:]

    mutating func invalidate() {
        isValid = false
        rawCode = ""
        rawBytes.removeAll(keepingCapacity: true)
        lowerBytes.removeAll(keepingCapacity: true)
        validLowerPairAt.removeAll(keepingCapacity: true)
        weakSyllableCache.removeAll(keepingCapacity: true)
        exact4CharCache.removeAll(keepingCapacity: true)
        precedingText = ""
        cachedClassSummary = nil
        cachedHasPrevTechSignal = false
        cachedPrevTrailingCJK2 = ""
        cachedPrevTrailingEnglishLower = ""
        cachedInitialEncodedCN = 0
        cachedInitialBridgedCN = 0
        userSnapVersion = 0
        overlaySnapVersion = 0
        pureEndPeeksNextByte = false
        pureEndWasEmpty = false
        exactEnMaskAtEnd = 0
        nodeArena.removeAll(keepingCapacity: true)
        edgeArena.removeAll(keepingCapacity: true)
        pureDpRanges.removeAll(keepingCapacity: true)
        pureNodeEndAt.removeAll(keepingCapacity: true)
        pureEdgeEndAt.removeAll(keepingCapacity: true)
        prefixLookupCache.removeAll(keepingCapacity: true)
    }
}

/// Immutable per-decode environment passed by value into `extendArena`.
internal struct DecodePassEnv {
    let context: TypingContext
    let rawBytes: [UInt8]
    let lowerBytes: [UInt8]
    let beamWidth: Int
    let effectiveGramWeight: Double
    let precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary?
    let prevTrailingCJK2: String
    let prevTrailingEnglishLower: String
    let activeMarginCodes: Set<String>
    let userSnap: UserMemorySnapshot?
    let hasPrevTechSignal: Bool
    let isMultiSyllableInput: Bool
}
