import Foundation
#if canImport(os)
import os
#endif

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
/// consumes intra-sentence `.gram`, `ClassLM`, `CacheLM`, and `AdaptiveUserMemory` signals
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

// MARK: - Flat Arena & Incremental Prefix Cache

private struct LatticeEdge {
    let rawStart: UInt16
    let rawLen: UInt16
    let text: String
    let isEnglish: Bool
    let isProperNoun: Bool
}

private struct LatticeNode {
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

private struct FeatureEntry {
    var features: LatticeFeatureVector
    var fixedOffset: Double
}

private struct IncrementalLatticeCache {
    var isValid: Bool = false
    var rawCode: String = ""
    var rawBytes: [UInt8] = []
    var lowerBytes: [UInt8] = []
    var lowerChars: [Character] = []
    var validLowerPairAt: [Bool] = []
    var weakSyllableCache: [Bool?] = []
    var exact4CharCache: [Bool?] = []

    var precedingText: String = ""
    var cachedClassSummary: CrossLingualClassLM.PrecedingContextSummary? = nil
    var cachedHasPrevTechSignal: Bool = false
    var cachedPrevTrailingCJK2: String = ""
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
        lowerChars.removeAll(keepingCapacity: true)
        validLowerPairAt.removeAll(keepingCapacity: true)
        weakSyllableCache.removeAll(keepingCapacity: true)
        exact4CharCache.removeAll(keepingCapacity: true)
        precedingText = ""
        cachedClassSummary = nil
        cachedHasPrevTechSignal = false
        cachedPrevTrailingCJK2 = ""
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
private struct DecodePassEnv {
    let context: TypingContext
    let rawBytes: [UInt8]
    let lowerBytes: [UInt8]
    let beamWidth: Int
    let effectiveGramWeight: Double
    let precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary?
    let prevTrailingCJK2: String
    let activeMarginCodes: Set<String>
    let userSnap: UserMemorySnapshot?
    let hasPrevTechSignal: Bool
    let isMultiSyllableInput: Bool
}

/// L1 ultra-fast (<1ms) Mixed Lattice DAG Decoder for Xiaohe Shuangpin + English + Hotwords.
/// Uses flat `ContiguousArray` node/edge arenas, `[UInt8]` ASCII byte loops, `UInt64` RimeGramLM
/// contexts, and `IncrementalLatticeCache` so keystroke appends/backspaces reuse `dp[0..<k]`.
public final class MixedLatticeDecoder: @unchecked Sendable {
    private let scheme: ShuangpinScheme
    private let lexicon: LexiconStore?
    private let mmapLexicon: MmapLexicon?
    private let userMemory: UserMemory?
    private let formatter: MixedTextFormatter
    private let gramLM: RimeGramLM?
    private let gramWeight: Double
    private let charGramLM: RimeGramLM?
    private let charGramWeight: Double
    private let beamWidthOverride: Int?
    private let enableBeamDeduplication: Bool
    private let latticeWeights: LogLinearLatticeWeights
    private let classLM: CrossLingualClassLM?
    private let enableFuzzyTyping: Bool

    #if canImport(os)
    private let cacheLock = OSAllocatedUnfairLock(initialState: IncrementalLatticeCache())
    #else
    private let cacheLock = NSLock()
    private var _cache = IncrementalLatticeCache()
    #endif

    private static let highConflictShortTokens: Set<String> = [
        "ui", "ts", "go", "ai", "js", "os", "pr",
        "db", "ml", "pm", "ux", "ci", "cd", "qa",
        "kv", "vm", "io", "ip", "id",
    ]
    private static let highFreqTechThreeLetterTokens: Set<String> = [
        "bug", "api", "git", "log", "tcp", "dns", "sql", "llm", "gpu", "cpu", "ssh",
        "key", "get", "set", "dev", "run", "map", "fix", "max", "min", "pip", "npm",
        "hot", "wrk", "mlx", "ios", "ram", "rom", "ssd", "hdd", "css", "dom",
        "cli", "cmd", "esc", "sdk", "ide", "url", "uri", "app", "env", "var", "err",
        "req", "res", "ctx", "cfg", "arg", "int", "str", "obj", "val", "ptr", "ref",
        "len", "idx", "sum", "avg", "add", "del", "put", "pop", "new", "old", "out",
        "top", "end", "tab", "tag", "nav", "btn", "img", "txt", "msg", "src", "bin",
        "lib", "tmp", "doc", "pkg", "usr", "foo", "bar", "baz", "tls", "ssl", "cdn",
        "vpn", "nat", "ack", "syn", "fin", "rpc", "ipc", "jwt", "dto", "pid", "uid",
        "tid", "tty", "pty", "eof", "nan", "inf", "ops", "sre", "rag", "ocr", "nlp",
        "vlm", "moe", "npu", "tts", "asr", "ssr", "csr", "pwa", "koa", "zed", "sku",
        "kyc", "amd", "arm", "x86", "mac", "vim", "zsh", "awk", "sed", "lua", "php",
        "gcc", "gdb", "asm", "elf", "pdf", "csv", "xml", "svg", "png", "jpg", "gif",
        "zip", "tar", "iso", "md5", "sha", "utf", "rfc", "gui", "usb", "nfc", "gps",
        "led", "lcd", "fps", "hdr", "rgb", "hex", "gpt", "bot", "aws", "gcp", "waf",
        "slb", "qps", "tps", "sla", "slo", "mvc", "orm", "svn", "pod", "jar", "war",
        "apk", "dmg", "exe", "bat", "yml", "jsx", "tsx", "vue", "mcp", "tun", "sso",
        "rss", "aur", "gpg", "wal", "oom", "udp", "lru", "pro", "web", "gib", "kib",
        "mib", "nas", "gpl", "mit", "zig", "nio", "pin", "row", "for", "cut", "dna",
        "rna", "com", "org", "net",
    ]
    /// 3-letter words that are common in tech AND everyday English/Chinese-chat overlap:
    /// keep them Top-1 in `balanced`/`englishHeavy` (and tech contexts), but yield to high-freq
    /// 4-code Chinese prefixes in `chineseHeavy` prose contexts when no tech signal is present.
    private static let ambiguousTechThreeLetterWordsInChineseHeavy: Set<String> = [
        "key", "run", "map", "get", "set", "hot", "max", "min",
        "add", "put", "pop", "new", "old", "out", "top", "end",
        "cut", "pin", "row", "for",
    ]
    private static let knownTLDs: Set<String> = [
        "com", "org", "io", "dev", "net", "cn", "ai", "co",
        "md", "py", "js", "ts", "json", "yaml", "yml", "swift", "cpp", "sqlite", "txt",
    ]

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        gramLM: RimeGramLM? = nil,
        gramWeight: Double = 0.8,
        charGramLM: RimeGramLM? = nil,
        charGramWeight: Double = 0.0,
        beamWidthOverride: Int? = nil,
        enableBeamDeduplication: Bool = true,
        latticeWeights: LogLinearLatticeWeights = .default,
        classLM: CrossLingualClassLM? = .default,
        adaptiveMemory: AdaptiveUserMemory? = nil,
        enableFuzzyTyping: Bool = true
    ) {
        self.scheme = scheme
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = userMemory ?? adaptiveMemory?.backing
        self.formatter = formatter
        self.gramLM = gramLM
        self.gramWeight = gramWeight
        self.charGramLM = charGramLM
        self.charGramWeight = charGramWeight
        self.beamWidthOverride = beamWidthOverride
        self.enableBeamDeduplication = enableBeamDeduplication
        self.latticeWeights = latticeWeights
        self.classLM = classLM
        self.enableFuzzyTyping = enableFuzzyTyping
    }

    /// Invalidate incremental prefix cache (called on lexicon/user-memory mutations).
    public func invalidateCache() {
        #if canImport(os)
        cacheLock.withLock { $0.invalidate() }
        #else
        cacheLock.lock()
        _cache.invalidate()
        cacheLock.unlock()
        #endif
    }

    public func decode(
        rawCode: String,
        context: TypingContext = TypingContext(),
        topK: Int = 5
    ) -> [Candidate] {
        decodeInternal(rawCode: rawCode, context: context, topK: topK, trackFeatures: false).map(\.candidate)
    }

    /// Decode and return each ranked candidate paired with its exact 25-dimensional `LatticeFeatureVector`
    /// and constant `fixedOffset` for offline `train_lattice_weights.py` calibration.
    /// Zero overhead on the live `decode(...)` hot path because feature accumulation is disabled there.
    public func decodeWithFeatures(
        rawCode: String,
        context: TypingContext = TypingContext(),
        topK: Int = 5
    ) -> [DecodedCandidateWithFeatures] {
        decodeInternal(rawCode: rawCode, context: context, topK: topK, trackFeatures: true)
    }

    private func computeBeamWidth(topK: Int) -> Int {
        if let override = beamWidthOverride, override > 0 {
            return override
        } else if topK > 15 {
            return min(max(topK + 5, 24), 50)
        } else {
            return min(max(topK * 2, 10), 12)
        }
    }

    private func decodeInternal(
        rawCode: String,
        context: TypingContext,
        topK: Int,
        trackFeatures: Bool
    ) -> [DecodedCandidateWithFeatures] {
        guard !rawCode.isEmpty else { return [] }
        guard rawCode.utf8.allSatisfy({ $0 < 0x80 }) else {
            let fallback = Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -999.0,
                source: .l1Lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)]
            )
            return [
                DecodedCandidateWithFeatures(
                    candidate: fallback,
                    features: LatticeFeatureVector(segmentPenalty: 0.0),
                    fixedOffset: -999.0
                ),
            ]
        }

        if trackFeatures {
            var localCache = IncrementalLatticeCache()
            return runDecode(
                rawCode: rawCode,
                context: context,
                topK: topK,
                trackFeatures: true,
                cache: &localCache
            )
        }

        #if canImport(os)
        return cacheLock.withLock { cache in
            runDecode(
                rawCode: rawCode,
                context: context,
                topK: topK,
                trackFeatures: false,
                cache: &cache
            )
        }
        #else
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return runDecode(
            rawCode: rawCode,
            context: context,
            topK: topK,
            trackFeatures: false,
            cache: &_cache
        )
        #endif
    }

    private func runDecode(
        rawCode: String,
        context: TypingContext,
        topK: Int,
        trackFeatures: Bool,
        cache: inout IncrementalLatticeCache
    ) -> [DecodedCandidateWithFeatures] {
        let rawBytes = Array(rawCode.utf8)
        let n = rawBytes.count
        let beamWidth = computeBeamWidth(topK: topK)

        let effectiveGramWeight = (gramWeight != 0.8) ? gramWeight : latticeWeights.rimeGramWeight
        let lexWeight = latticeWeights.lexiconLogProb
        let segmentBasePenalty = latticeWeights.segmentPenalty
        let singleCharPenalty = (gramLM != nil)
            ? latticeWeights.singleCharCnPenalty
            : (latticeWeights.singleCharCnPenalty == -3.0 ? -4.5 : latticeWeights.singleCharCnPenalty)
        let singleCharFallbackDelta = singleCharPenalty - latticeWeights.singleCharCnPenalty

        let userSnap = userMemory?.snapshot()
        let overlaySnap = lexicon?.englishOverlaySnapshot()

        let samePrecedingText = (cache.isValid || !cache.precedingText.isEmpty) && cache.precedingText == context.precedingText
        let precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary?
        let hasPrevTechSignal: Bool
        let prevTrailingCJK2: String
        let initialEncodedCN: UInt64
        let initialBridgedCN: UInt64
        if samePrecedingText {
            precedingClassSummary = cache.cachedClassSummary
            hasPrevTechSignal = cache.cachedHasPrevTechSignal
            prevTrailingCJK2 = cache.cachedPrevTrailingCJK2
            initialEncodedCN = cache.cachedInitialEncodedCN
            initialBridgedCN = cache.cachedInitialBridgedCN
        } else {
            precedingClassSummary = classLM?.summarizePrecedingContext(context.precedingText)
            let prevWindowForBonus = String(context.precedingText.suffix(36))
            hasPrevTechSignal = !prevWindowForBonus.isEmpty && (
                Self.hasPrecedingTechEnglishToken(prevWindowForBonus)
                    || Self.techContextHints.contains(where: { prevWindowForBonus.contains($0) })
            )
            prevTrailingCJK2 = Self.trailingCJK(of: context.precedingText, maxCount: 2)
            let initialTrailingCN = Self.trailingCJK(of: context.precedingText, maxCount: 4)
            initialEncodedCN = (gramLM != nil && !initialTrailingCN.isEmpty)
                ? RimeGramLM.EncodedContext(text: initialTrailingCN, maxScalars: 4).packed
                : 0
            if gramLM != nil && initialTrailingCN.isEmpty {
                let bridgedTrailing = Self.trailingCJKBeforeEnglish(of: context.precedingText, maxCount: 4)
                initialBridgedCN = bridgedTrailing.isEmpty
                    ? 0
                    : RimeGramLM.EncodedContext(text: bridgedTrailing, maxScalars: 4).packed
            } else {
                initialBridgedCN = 0
            }
            cache.cachedClassSummary = precedingClassSummary
            cache.cachedHasPrevTechSignal = hasPrevTechSignal
            cache.cachedPrevTrailingCJK2 = prevTrailingCJK2
            cache.cachedInitialEncodedCN = initialEncodedCN
            cache.cachedInitialBridgedCN = initialBridgedCN
        }
        let hasPrecedingClass = precedingClassSummary?.hasClasses ?? false
        let hasActiveTopicCache = userSnap?.hasActiveTopics ?? false
        let activeMarginCodes: Set<String> = (latticeWeights.userMarginWeight != 0.0)
            ? (userSnap?.marginRawCodes ?? [])
            : []
        let hasActiveUserMargins = !activeMarginCodes.isEmpty
        let userSnapVersion = userSnap?.version ?? 0
        let overlaySnapVersion = (overlaySnap?.version ?? 0) ^ ((lexicon?.mutationVersion ?? 0) &* 0x9E37_79B9_7F4A_7C15)

        // Check how much of the pure mid-sentence DP cache can be reused
        let oldN = cache.rawBytes.count
        var keepCount = 0
        var commonPrefixLen = 0
        if cache.isValid
            && !trackFeatures
            && samePrecedingText
            && cache.appPrior == context.appPrior
            && cache.workspaceTier2Tokens == context.workspaceTier2Tokens
            && beamWidth <= cache.beamWidth
            && cache.userSnapVersion == userSnapVersion
            && cache.overlaySnapVersion == overlaySnapVersion
            && (oldN <= 1) == (n <= 1)
            && (!hasActiveUserMargins || (oldN <= 2) == (n <= 2))
        {
            let maxCommon = min(oldN, n)
            while commonPrefixLen < maxCommon && cache.rawBytes[commonPrefixLen] == rawBytes[commonPrefixLen] {
                commonPrefixLen += 1
            }
            if commonPrefixLen == oldN && n > oldN && !cache.pureEndPeeksNextByte && cache.pureDpRanges.count == oldN + 1 {
                let canKeepEnd: Bool
                if !cache.pureEndWasEmpty {
                    canKeepEnd = true
                } else if oldN >= 1 && scheme.isValidExactLowerPair(rawBytes[oldN - 1], rawBytes[oldN]) {
                    if let mmapLexicon {
                        var found = false
                        let b0 = rawBytes[oldN - 1], b1 = rawBytes[oldN]
                        withUnsafeBytes(of: (b0, b1)) { raw in
                            let buf = raw.bindMemory(to: UInt8.self)
                            mmapLexicon.forEachChinese(lowerBytes: buf, start: 0, end: 2, limit: 1) { _ in found = true }
                        }
                        canKeepEnd = found
                    } else if let lexicon {
                        let pair = String(decoding: rawBytes[(oldN - 1)...oldN], as: UTF8.self)
                        canKeepEnd = !lexicon.lookupChinese(spCode: pair, limit: 1).isEmpty
                    } else {
                        canKeepEnd = false
                    }
                } else {
                    canKeepEnd = false
                }
                // Pure append where previous end position did not peek past `oldN`: reuse `0...oldN`!
                keepCount = canKeepEnd ? (oldN + 1) : oldN
            } else if commonPrefixLen == n && n == oldN && cache.pureDpRanges.count == n + 1 {
                keepCount = n + 1
            } else {
                keepCount = min(commonPrefixLen, cache.pureDpRanges.count)
            }
        }
        if !cache.prefixLookupCache.isEmpty {
            let validLen = cache.isValid && !trackFeatures ? commonPrefixLen : 0
            cache.prefixLookupCache = cache.prefixLookupCache.filter { $0.key <= validLen }
        }

        // Reuse buffers in `cache` to avoid per-keystroke heap allocations
        cache.lowerBytes.removeAll(keepingCapacity: true)
        cache.lowerBytes.reserveCapacity(n)
        for idx in 0..<n {
            let b = rawBytes[idx]
            cache.lowerBytes.append((b >= 65 && b <= 90) ? (b &+ 32) : b)
        }

        let keepBytePrefix = (keepCount > 0) ? min(commonPrefixLen, keepCount) : 0
        if mmapLexicon == nil {
            let reuseChars = min(keepBytePrefix, cache.lowerChars.count)
            if reuseChars > 0 {
                if cache.lowerChars.count > reuseChars {
                    cache.lowerChars.removeSubrange(reuseChars..<cache.lowerChars.count)
                }
                cache.lowerChars.reserveCapacity(n)
                for idx in reuseChars..<n {
                    cache.lowerChars.append(Character(UnicodeScalar(cache.lowerBytes[idx])))
                }
            } else {
                cache.lowerChars.removeAll(keepingCapacity: true)
                cache.lowerChars.reserveCapacity(n)
                for idx in 0..<n {
                    cache.lowerChars.append(Character(UnicodeScalar(cache.lowerBytes[idx])))
                }
            }
        }

        if n >= 2 {
            let reusePairs = min(max(0, keepBytePrefix - 1), cache.validLowerPairAt.count)
            if cache.validLowerPairAt.count > reusePairs {
                cache.validLowerPairAt.removeSubrange(reusePairs..<cache.validLowerPairAt.count)
            }
            cache.validLowerPairAt.reserveCapacity(n - 1)
            for idx in reusePairs..<(n - 1) {
                cache.validLowerPairAt.append(scheme.isValidExactLowerPair(rawBytes[idx], rawBytes[idx + 1]))
            }
        } else {
            cache.validLowerPairAt.removeAll(keepingCapacity: true)
        }

        var weakSyllableCache: [Bool?] = []
        swap(&weakSyllableCache, &cache.weakSyllableCache)
        let keepWeak = keepBytePrefix >= 2 ? min(keepBytePrefix - 1, weakSyllableCache.count) : 0
        if weakSyllableCache.count > keepWeak {
            weakSyllableCache.removeSubrange(keepWeak..<weakSyllableCache.count)
        }
        weakSyllableCache.reserveCapacity(n)
        while weakSyllableCache.count < n { weakSyllableCache.append(nil) }

        var exact4CharCache: [Bool?] = []
        swap(&exact4CharCache, &cache.exact4CharCache)
        let keepExact4 = keepBytePrefix >= 4 ? min(keepBytePrefix - 3, exact4CharCache.count) : 0
        if exact4CharCache.count > keepExact4 {
            exact4CharCache.removeSubrange(keepExact4..<exact4CharCache.count)
        }
        exact4CharCache.reserveCapacity(n)
        while exact4CharCache.count < n { exact4CharCache.append(nil) }

        let lowerBytes = cache.lowerBytes
        let lowerChars = cache.lowerChars
        let validLowerPairAt = cache.validLowerPairAt

        var featureArena: ContiguousArray<FeatureEntry> = []

        if keepCount > 0 {
            let nodeEnd = cache.pureNodeEndAt[keepCount - 1]
            let edgeEnd = cache.pureEdgeEndAt[keepCount - 1]
            if nodeEnd < cache.nodeArena.count {
                cache.nodeArena.removeSubrange(nodeEnd..<cache.nodeArena.count)
            }
            if edgeEnd < cache.edgeArena.count {
                cache.edgeArena.removeSubrange(edgeEnd..<cache.edgeArena.count)
            }
            if keepCount < cache.pureDpRanges.count {
                cache.pureDpRanges.removeSubrange(keepCount..<cache.pureDpRanges.count)
                cache.pureNodeEndAt.removeSubrange(keepCount..<cache.pureNodeEndAt.count)
                cache.pureEdgeEndAt.removeSubrange(keepCount..<cache.pureEdgeEndAt.count)
            }
        } else {
            cache.nodeArena.removeAll(keepingCapacity: true)
            cache.edgeArena.removeAll(keepingCapacity: true)
            cache.pureDpRanges.removeAll(keepingCapacity: true)
            cache.pureNodeEndAt.removeAll(keepingCapacity: true)
            cache.pureEdgeEndAt.removeAll(keepingCapacity: true)

            var rootFeatIdx: Int32 = -1
            if trackFeatures {
                rootFeatIdx = 0
                featureArena.append(FeatureEntry(features: LatticeFeatureVector(segmentPenalty: 0.0), fixedOffset: 0.0))
            }
            cache.nodeArena.append(
                LatticeNode(
                    score: 0.0,
                    lmCtx: initialEncodedCN,
                    bridgedCnCtx: initialBridgedCN,
                    surfaceHash: Self.fnvOffsetBasis,
                    parentIdx: -1,
                    edgeIdx: -1,
                    fuzzyPenalty: 0.0,
                    classBonus: 0.0,
                    gramBonusSum: 0.0,
                    segmentUserMargin: 0.0,
                    gramTransitions: 0,
                    gramUnmatched: 0,
                    flags: 0,
                    featIdx: rootFeatIdx
                )
            )
            cache.pureDpRanges.append(0..<1)
            cache.pureNodeEndAt.append(1)
            cache.pureEdgeEndAt.append(0)
            keepCount = 1
        }

        cache.rawCode = rawCode
        cache.rawBytes = rawBytes
        cache.precedingText = context.precedingText
        cache.appPrior = context.appPrior
        cache.workspaceTier2Tokens = context.workspaceTier2Tokens
        if keepCount <= 1 || beamWidth > cache.beamWidth {
            cache.beamWidth = beamWidth
        }
        cache.userSnapVersion = userSnapVersion
        cache.overlaySnapVersion = overlaySnapVersion

        let env = DecodePassEnv(
            context: context,
            rawBytes: rawBytes,
            lowerBytes: lowerBytes,
            beamWidth: beamWidth,
            effectiveGramWeight: effectiveGramWeight,
            precedingClassSummary: precedingClassSummary,
            prevTrailingCJK2: prevTrailingCJK2,
            activeMarginCodes: activeMarginCodes,
            userSnap: userSnap,
            hasPrevTechSignal: hasPrevTechSignal,
            isMultiSyllableInput: n > 2
        )

        // Helpers operating over `rawBytes` / `lowerBytes` (MmapLexicon + UserMemorySnapshot zero-lock fast path)
        func asciiSliceString(_ start: Int, _ end: Int) -> String {
            String(decoding: rawBytes[start..<end], as: UTF8.self)
        }
        func lowerSliceString(_ start: Int, _ end: Int) -> String {
            String(decoding: lowerBytes[start..<end], as: UTF8.self)
        }

        func forEachChineseHit(start: Int, end: Int, limit: Int, _ body: (_ text: String, _ weight: Double, _ score: Double) -> Void) {
            let len = end - start
            if let mmapLexicon {
                let checkUser = userSnap?.mayHaveUserCode(length: len) ?? false
                if checkUser, let userSnap {
                    let slice = lowerSliceString(start, end)
                    if !userSnap.userFreqBoosts(for: slice).isEmpty || !userSnap.userPhrases(for: slice).isEmpty || userSnap.hasForgotten {
                        var base: [LexiconEntry] = []
                        let fetchLim = max(limit, 12)
                        base.reserveCapacity(fetchLim)
                        lowerBytes.withUnsafeBufferPointer { buf in
                            mmapLexicon.forEachChinese(lowerBytes: buf, start: start, end: end, limit: fetchLim) { hit in
                                base.append(mmapLexicon.entry(from: hit))
                            }
                        }
                        for entry in userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: limit) {
                            body(entry.text, entry.weight, entry.score)
                        }
                        return
                    }
                }
                lowerBytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.forEachChinese(lowerBytes: buf, start: start, end: end, limit: limit) { hit in
                        body(mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen), hit.weight, hit.score)
                    }
                }
                return
            }
            guard let lexicon else { return }
            for entry in lexicon.lookupChinese(spCode: lowerSliceString(start, end), limit: limit) {
                body(entry.text, entry.weight, entry.score)
            }
        }

        func hasChineseEntry(start: Int, end: Int) -> Bool {
            var found = false
            forEachChineseHit(start: start, end: end, limit: 1) { _, _, _ in found = true }
            return found
        }

        func lookupChineseEntries(spCode: String, limit: Int) -> [LexiconEntry] {
            if let mmapLexicon {
                var base: [LexiconEntry] = []
                let checkUser = userSnap?.mayHaveUserCode(length: spCode.utf8.count) ?? false
                let fetchLim = checkUser ? max(limit, 12) : limit
                base.reserveCapacity(min(fetchLim, 12))
                let lower = spCode.lowercased()
                Array(lower.utf8).withUnsafeBufferPointer { buf in
                    mmapLexicon.forEachChinese(bytes: buf, limit: fetchLim) { hit in
                        base.append(mmapLexicon.entry(from: hit))
                    }
                }
                if checkUser, let userSnap {
                    return userSnap.applyUserFreqBoosts(base, rawCode: lower, limit: limit)
                }
                return base
            }
            return lexicon?.lookupChinese(spCode: spCode, limit: limit) ?? []
        }

        func lookupEnglishEntries(start: Int, end: Int, limit: Int) -> [LexiconEntry] {
            let len = end - start
            if let mmapLexicon {
                var entries: [LexiconEntry] = []
                let checkUser = userSnap?.mayHaveUserCode(length: len) ?? false
                let overlayHits: [LexiconEntry] = (overlaySnap?.hasEntries == true)
                    ? lowerBytes.withUnsafeBufferPointer { overlaySnap!.lookupExact(lowerBytes: $0, start: start, end: end) }
                    : []
                let hasOverlay = !overlayHits.isEmpty
                lowerBytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.forEachEnglishExact(lowerBytes: buf, start: start, end: end, limit: (hasOverlay || checkUser) ? max(limit, 6) : limit) { hit in
                        entries.append(mmapLexicon.entry(from: hit))
                    }
                }
                if hasOverlay { entries.append(contentsOf: overlayHits) }
                if checkUser, let userSnap {
                    return userSnap.applyUserFreqBoosts(entries, rawCode: lowerSliceString(start, end), limit: limit, includeUserChinesePhrases: false)
                }
                if hasOverlay && entries.count > 1 {
                    return UserMemorySnapshot.deduplicateOverlayEntries(entries, limit: limit)
                }
                return Array(entries.prefix(limit))
            }
            return lexicon?.lookupEnglish(key: asciiSliceString(start, end), limit: limit) ?? []
        }

        func hasEnglishEntry(start: Int, end: Int) -> Bool {
            if let mmapLexicon {
                return lowerBytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.hasEnglishExact(lowerBytes: buf, start: start, end: end)
                        || (overlaySnap?.hasExact(lowerBytes: buf, start: start, end: end) ?? false)
                }
            }
            return !(lexicon?.lookupEnglish(key: asciiSliceString(start, end), limit: 1).isEmpty ?? true)
        }

        func hasEnglishEntryKey(_ key: String) -> Bool {
            if let mmapLexicon {
                let bytes = Array(key.lowercased().utf8)
                return bytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.hasEnglishExact(lowerBytes: buf, start: 0, end: bytes.count)
                        || (overlaySnap?.hasExact(lowerBytes: buf, start: 0, end: bytes.count) ?? false)
                }
            }
            return !(lexicon?.lookupEnglish(key: key, limit: 1).isEmpty ?? true)
        }

        func isSyllableWeakOrInvalid(at startIdx: Int) -> Bool {
            guard startIdx + 2 <= n else { return false }
            if let cached = weakSyllableCache[startIdx] {
                return cached
            }
            let weak: Bool
            if !validLowerPairAt[startIdx] {
                weak = true
            } else {
                var topWeight = 0.0
                forEachChineseHit(start: startIdx, end: startIdx + 2, limit: 1) { _, w, _ in
                    topWeight = w
                }
                weak = topWeight < 5_000.0
            }
            weakSyllableCache[startIdx] = weak
            return weak
        }
        func isExact4CharPhrase(at startIdx: Int) -> Bool {
            guard startIdx + 4 <= n else { return false }
            if let cached = exact4CharCache[startIdx] {
                return cached
            }
            let hit: Bool
            if validLowerPairAt[startIdx] && validLowerPairAt[startIdx + 2] {
                hit = hasChineseEntry(start: startIdx, end: startIdx + 4)
            } else {
                hit = false
            }
            exact4CharCache[startIdx] = hit
            return hit
        }

        struct RawTrieMatch {
            let start: Int
            let hit: PackedLexiconHit
        }
        struct RawOverlayMatch {
            let start: Int
            let entries: [LexiconEntry]
        }
        let incrementalSingleStep = (mmapLexicon != nil && keepCount >= n - 1 && !trackFeatures)
        var enMatchesByEnd: [[RawTrieMatch]] = (mmapLexicon != nil && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []
        var mixedMatchesByEnd: [[RawTrieMatch]] = (mmapLexicon != nil && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []
        let hasOverlayTrie = (mmapLexicon != nil && overlaySnap?.hasEntries == true)
        var overlayMatchesByEnd: [[RawOverlayMatch]] = (hasOverlayTrie && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []
        var enMatchesAtPrev: [RawTrieMatch] = []
        var mixedMatchesAtPrev: [RawTrieMatch] = []
        var overlayMatchesAtPrev: [RawOverlayMatch] = []
        var enMatchesAtN: [RawTrieMatch] = []
        var mixedMatchesAtN: [RawTrieMatch] = []
        var overlayMatchesAtN: [RawOverlayMatch] = []

        let maxCnCodeLen = 16
        let maxEnLen = 24

        if let mmapLexicon, keepCount <= n {
            let needPrevMatches = incrementalSingleStep && keepCount < n
            let prevPos = n - 1
            lowerBytes.withUnsafeBufferPointer { buf in
                let startBegin = incrementalSingleStep ? max(0, (needPrevMatches ? prevPos : n) - maxEnLen) : 0
                for s in startBegin..<n {
                    let maxL = min(maxEnLen, n - s)
                    let minL = incrementalSingleStep ? (needPrevMatches ? max(1, prevPos - s) : (n - s)) : max(1, keepCount - s)
                    if minL <= maxL {
                        mmapLexicon.stepEnglishTrie(bytes: buf, startingAt: s, maxLength: maxL, minLength: minL) { len, hit in
                            let endPos = s + len
                            if incrementalSingleStep {
                                if endPos == n {
                                    if hit.flags.contains(.isMixedCnEn) {
                                        mixedMatchesAtN.append(RawTrieMatch(start: s, hit: hit))
                                    } else if hit.flags.contains(.isEnglish) {
                                        enMatchesAtN.append(RawTrieMatch(start: s, hit: hit))
                                    }
                                } else if needPrevMatches && endPos == prevPos {
                                    if hit.flags.contains(.isMixedCnEn) {
                                        mixedMatchesAtPrev.append(RawTrieMatch(start: s, hit: hit))
                                    } else if hit.flags.contains(.isEnglish) {
                                        enMatchesAtPrev.append(RawTrieMatch(start: s, hit: hit))
                                    }
                                }
                            } else {
                                if hit.flags.contains(.isMixedCnEn) {
                                    mixedMatchesByEnd[endPos].append(RawTrieMatch(start: s, hit: hit))
                                } else if hit.flags.contains(.isEnglish) {
                                    enMatchesByEnd[endPos].append(RawTrieMatch(start: s, hit: hit))
                                }
                            }
                        }
                        if hasOverlayTrie, let overlaySnap {
                            overlaySnap.stepTrie(bytes: buf, startingAt: s, maxLength: maxL, minLength: minL) { len, entries in
                                let endPos = s + len
                                if incrementalSingleStep {
                                    if endPos == n {
                                        overlayMatchesAtN.append(RawOverlayMatch(start: s, entries: entries))
                                    } else if needPrevMatches && endPos == prevPos {
                                        overlayMatchesAtPrev.append(RawOverlayMatch(start: s, entries: entries))
                                    }
                                } else {
                                    overlayMatchesByEnd[endPos].append(RawOverlayMatch(start: s, entries: entries))
                                }
                            }
                        }
                    }
                }
            }
        }

        // Precompute mixed CN-EN hits per start index lazily only when requested (legacy fallback path)
        var mixedHitsByStart: [Int: [(length: Int, entries: [LexiconEntry])]] = [:]
        func mixedHits(startingAt i: Int) -> [(length: Int, entries: [LexiconEntry])] {
            if let cached = mixedHitsByStart[i] { return cached }
            let hits = lexicon?.lookupMixedCnEnMatches(in: lowerChars, startingAt: i, maxLength: 12, limitPerLength: 3) ?? []
            mixedHitsByStart[i] = hits
            return hits
        }

        // Reused scratch bucket for building one target position `targetJ` (avoids per-keystroke heap alloc)
        var bucket: [LatticeNode] = []
        swap(&bucket, &cache.scratchBucket)
        if bucket.capacity < beamWidth * 2 { bucket.reserveCapacity(beamWidth * 2) }
        defer {
            bucket.removeAll(keepingCapacity: true)
            swap(&bucket, &cache.scratchBucket)
        }

        // Trailing incomplete Xiaohe syllable prefix completion (cursor-end only; shared by both cached and feature-tracking modes).
        func expandIncompleteTail(exactEnMask: UInt32) {
            guard let lastByte = rawBytes.last, scheme.isValidInitialByte(lastByte) else { return }
            let minI = max(0, n - 7)
            var bestBucketBefore1b = -Double.infinity
            for node in bucket where node.score > bestBucketBefore1b {
                bestBucketBefore1b = node.score
            }
            var i = n - 1
            while i >= minI {
                let remaining = n - i
                if remaining >= 3 && !validLowerPairAt[i] { break }
                if remaining % 2 == 1 {
                    let precededByTechSep = i > 0 && (rawBytes[i - 1] == 46 || rawBytes[i - 1] == 58 || rawBytes[i - 1] == 95 || rawBytes[i - 1] == 45)
                    let prevRange = cache.pureDpRanges[i]
                    if !precededByTechSep && !prevRange.isEmpty {
                        let maxPrevScore = cache.nodeArena[prevRange.lowerBound].score
                        let isKnownEnWordMid = (remaining >= 3 && i > 0 && (exactEnMask & (1 &<< UInt32(remaining))) != 0)
                        let skipMidLong = (remaining >= 5 && i > 0)
                        let offBeam = (remaining >= 3 && bestBucketBefore1b > -Double.infinity && maxPrevScore < bestBucketBefore1b + 4.0 && i > 0)
                        if !isKnownEnWordMid && !skipMidLong && !offBeam {
                            var hasUpper = false
                            for k in i..<n where rawBytes[k] >= 65 && rawBytes[k] <= 90 { hasUpper = true; break }
                            if !hasUpper {
                                if remaining == 1 {
                                    let initLimit = (n == 1) ? min(max(topK, 10), 20) : 6
                                    let entries: [LexiconEntry]
                                    if let mmapLexicon {
                                        if let userSnap, userSnap.mayHaveUserCode(length: 1) {
                                            let initStr = lowerSliceString(n - 1, n)
                                            if !userSnap.userFreqBoosts(for: initStr).isEmpty || userSnap.hasForgotten {
                                                var base: [LexiconEntry] = []
                                                mmapLexicon.forEachChineseInitial(byte: lastByte, limit: max(initLimit, 12)) {
                                                    base.append(mmapLexicon.entry(from: $0))
                                                }
                                                entries = userSnap.applyUserFreqBoosts(base, rawCode: initStr, limit: initLimit, isSingleInitialKey: true)
                                            } else {
                                                entries = mmapLexicon.lookupChineseInitial(initial: Character(UnicodeScalar(lastByte)), limit: initLimit)
                                            }
                                        } else {
                                            entries = mmapLexicon.lookupChineseInitial(initial: Character(UnicodeScalar(lastByte)), limit: initLimit)
                                        }
                                    } else {
                                        entries = lexicon?.lookupChineseInitial(initial: Character(UnicodeScalar(lastByte)), limit: initLimit) ?? []
                                    }
                                    for entry in entries {
                                        let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                            lexiconScore: entry.score,
                                            prefixCodeLength: 1,
                                            targetCodeLength: 2
                                        )
                                        let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty
                                            + latticeWeights.incompleteInitialPenalty + curveBonus
                                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                                            ? LatticeFeatureVector(
                                                lexiconLogProb: entry.score,
                                                segmentPenalty: 1.0,
                                                singleCharCnPenalty: 1.0,
                                                incompleteInitialPenalty: 1.0,
                                                incompletePrefixFreqCurve: curveVal
                                            )
                                            : nil
                                        extendArena(
                                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                            rawStart: i, rawLen: 1, text: entry.text, isEnglish: false, isProperNoun: false,
                                            edgeScore: edgeScore, isRear: true, encodedWord: gramLM?.preencodeWord(entry.text),
                                            knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                            edgeFeatures: edgeFeat, edgeFixedOffset: singleCharFallbackDelta, featureArena: &featureArena
                                        )
                                    }
                                } else {
                                    let tailSlice = asciiSliceString(i, n)
                                    var entries: [LexiconEntry]
                                    let preferredUserCN: (text: String, count: Int, lastUsedTs: Int64)?
                                    if let mmapLexicon {
                                        var base: [LexiconEntry] = []
                                        lowerBytes.withUnsafeBufferPointer { buf in
                                            mmapLexicon.forEachChineseOddPrefix(bytes: UnsafeBufferPointer(rebasing: buf[i..<n]), limit: 3) {
                                                base.append(mmapLexicon.entry(from: $0))
                                            }
                                        }
                                        if let userSnap {
                                            let userPrefixed = userSnap.userPhrases(matchingPrefix: tailSlice, exactCodeLength: remaining + 1)
                                            if !userPrefixed.isEmpty { base.append(contentsOf: userPrefixed) }
                                            entries = (userSnap.hasUserFreqOrPhrases || userSnap.hasForgotten)
                                                ? userSnap.applyUserFreqBoosts(base, rawCode: tailSlice, limit: 3)
                                                : Array(base.prefix(3))
                                            preferredUserCN = !hasPrevTechSignal ? userSnap.preferredChineseUserSelection(for: tailSlice) : nil
                                        } else {
                                            entries = base
                                            preferredUserCN = nil
                                        }
                                    } else {
                                        entries = lexicon?.lookupChinesePrefix(
                                            spPrefix: tailSlice,
                                            exactCodeLength: remaining + 1,
                                            limit: 3
                                        ) ?? []
                                        preferredUserCN = !hasPrevTechSignal
                                            ? lexicon?.preferredChineseUserSelection(for: tailSlice)
                                            : nil
                                    }
                                    if let pref = preferredUserCN, !entries.contains(where: { $0.text == pref.text }) {
                                        entries.insert(LexiconEntry(text: pref.text, weight: 2_000_000.0, isEnglish: false), at: 0)
                                    }
                                    let charCount = (remaining + 1) / 2
                                    let multiCharBonus = Double(charCount - 1) * latticeWeights.multiCharLengthBonus
                                    for entry in entries {
                                        let isPreferredByUser = (preferredUserCN?.text == entry.text)
                                        let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                            lexiconScore: entry.score,
                                            prefixCodeLength: remaining,
                                            targetCodeLength: remaining + 1
                                        )
                                        let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                                        let incompletePhrasePenalty = isPreferredByUser
                                            ? 2.0
                                            : (latticeWeights.incompletePhrasePenalty + curveBonus)
                                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + multiCharBonus + incompletePhrasePenalty
                                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                                            ? LatticeFeatureVector(
                                                lexiconLogProb: entry.score,
                                                segmentPenalty: 1.0,
                                                multiCharLengthBonus: Double(charCount - 1),
                                                incompletePhrasePenalty: isPreferredByUser ? 0.0 : 1.0,
                                                incompletePrefixFreqCurve: isPreferredByUser ? 0.0 : curveVal
                                            )
                                            : nil
                                        extendArena(
                                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                            rawStart: i, rawLen: remaining, text: entry.text, isEnglish: false, isProperNoun: false,
                                            edgeScore: edgeScore, isRear: true, encodedWord: gramLM?.preencodeWord(entry.text),
                                            knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                            edgeFeatures: edgeFeat, edgeFixedOffset: isPreferredByUser ? 2.0 : 0.0, featureArena: &featureArena
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
                i -= 2
            }
        }

        // Single-character OOV escape edge when no edge landed at `targetJ`,
        // skipping valid Chinese syllable starts (`validLowerPairAt[targetJ - 1]`) so
        // split syllables like `v + ifh5` can never undercut real Chinese `vi + fh + 5`.
        func appendSingleCharOOV(targetJ: Int) {
            let prevIdxForOOV = targetJ - 1
            let suppressForValidCnPair: Bool
            if targetJ < n && validLowerPairAt[prevIdxForOOV] {
                suppressForValidCnPair = hasChineseEntry(start: prevIdxForOOV, end: targetJ + 1)
            } else {
                suppressForValidCnPair = false
            }
            let prevRangeOOV = cache.pureDpRanges[prevIdxForOOV]
            if !suppressForValidCnPair && !prevRangeOOV.isEmpty {
                let single = asciiSliceString(prevIdxForOOV, targetJ)
                extendArena(
                    cache: &cache, prevRange: prevRangeOOV, into: &bucket, env: env,
                    rawStart: prevIdxForOOV, rawLen: 1, text: single, isEnglish: true, isProperNoun: false,
                    edgeScore: -24.0,
                    edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 0.0) : nil,
                    edgeFixedOffset: -24.0, featureArena: &featureArena
                )
            }
        }

        // Expand incoming edges landing at `targetJ` (`1...n`).
        // Returns `(peeksNextByte, wasEmpty, exactEnMask)` so pure `dp[n]` can be cached safely for next keystroke.
        @discardableResult
        func expandIncoming(targetJ: Int, isEndOfInput: Bool) -> (peeksNextByte: Bool, wasEmpty: Bool, exactEnMask: UInt32) {
            bucket.removeAll(keepingCapacity: true)
            let isRear = isEndOfInput
            var peekedNextByte = false

            // 1. Chinese Xiaohe Shuangpin edges (even lengths 2, 4, ..., 16) ending at `targetJ`
            if targetJ >= 2 && validLowerPairAt[targetJ - 2] {
                var len = 2
                while len <= maxCnCodeLen && targetJ - len >= 0 {
                    let i = targetJ - len
                    if !validLowerPairAt[i] {
                        break
                    }
                    let prevRange = cache.pureDpRanges[i]
                    if !prevRange.isEmpty {
                        let charCount = len / 2
                        let isFullSpan = (isEndOfInput && i == 0 && len == n)
                        let lookupLimit: Int = isFullSpan ? max(topK, 20) : (charCount == 1 ? 8 : 6)
                        let isBaPair = (isRear && charCount == 1 && lowerBytes[i] == 98 && lowerBytes[i + 1] == 97) // "ba"
                        var firstWeight = 0.0
                        var hitCount = 0
                        forEachChineseHit(start: i, end: targetJ, limit: lookupLimit) { text, weight, score in
                            if hitCount == 0 { firstWeight = weight }
                            hitCount += 1
                            let singleCharAdjustment: Double
                            let multiCharFeatureVal: Double
                            if charCount == 1 {
                                singleCharAdjustment = singleCharPenalty
                                multiCharFeatureVal = 0.0
                            } else {
                                let logW = log10(max(weight, 10.0))
                                let minFactor: Double = (charCount >= 4) ? 0.60 : 0.20
                                let weightFactor = min(1.0, max(minFactor, (logW - 1.5) / 3.0))
                                multiCharFeatureVal = Double(charCount - 1) * weightFactor
                                singleCharAdjustment = multiCharFeatureVal * latticeWeights.multiCharLengthBonus
                            }
                            let baClauseFinalDelta: Double
                            if isBaPair {
                                baClauseFinalDelta = Self.clauseFinalBaAdjustment(
                                    charText: text,
                                    rawInputLength: n,
                                    precedingText: context.precedingText,
                                    precedingInComposition: i > 0 ? asciiSliceString(0, i) : ""
                                )
                            } else if isRear && charCount >= 3 && text.hasSuffix("把") {
                                baClauseFinalDelta = -1.6
                            } else {
                                baClauseFinalDelta = 0.0
                            }
                            let edgeScore = lexWeight * score + segmentBasePenalty + singleCharAdjustment + baClauseFinalDelta
                            let edgeFeat: LatticeFeatureVector? = trackFeatures
                                ? LatticeFeatureVector(
                                    lexiconLogProb: score,
                                    segmentPenalty: 1.0,
                                    multiCharLengthBonus: multiCharFeatureVal,
                                    singleCharCnPenalty: charCount == 1 ? 1.0 : 0.0
                                )
                                : nil
                            let edgeFixed = baClauseFinalDelta + (charCount == 1 ? singleCharFallbackDelta : 0.0)
                            let encodedWord = gramLM?.preencodeWord(text)
                            extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: len, text: text, isEnglish: false, isProperNoun: false,
                                edgeScore: edgeScore, isRear: isRear, encodedWord: encodedWord,
                                knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                edgeFeatures: edgeFeat, edgeFixedOffset: edgeFixed, featureArena: &featureArena
                            )
                        }
                        if len == 2 {
                            weakSyllableCache[i] = (hitCount == 0) || firstWeight < 5_000.0
                        } else if len == 4 {
                            exact4CharCache[i] = (hitCount > 0)
                        }
                    }
                    len += 2
                }
            }

            // 1c. Preloaded mixed CN-EN lexicon edges (e.g. `upj` -> `U盘`, `bvj` -> `B站`)
            func emitMixedCnEn(prevRange: Range<Int>, rawStart i: Int, rawLen needLen: Int, text: String, score: Double, isProper: Bool) {
                let multiFactor = Double(max(text.count - 1, 1))
                let multiBonus = multiFactor * latticeWeights.multiCharLengthBonus + latticeWeights.mixedCnEnBonus
                let edgeScore = lexWeight * score + segmentBasePenalty + multiBonus
                let edgeFeat: LatticeFeatureVector? = trackFeatures
                    ? LatticeFeatureVector(lexiconLogProb: score, segmentPenalty: 1.0, multiCharLengthBonus: multiFactor, mixedCnEnBonus: 1.0)
                    : nil
                extendArena(
                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                    rawStart: i, rawLen: needLen, text: text, isEnglish: false, isProperNoun: isProper,
                    edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(text),
                    edgeFeatures: edgeFeat, featureArena: &featureArena
                )
            }

            if let mmapLexicon {
                let mHits = incrementalSingleStep ? (targetJ == n ? mixedMatchesAtN : mixedMatchesAtPrev) : mixedMatchesByEnd[targetJ]
                if !mHits.isEmpty {
                    var idx = 0
                    while idx < mHits.count {
                        let i = mHits[idx].start
                        let needLen = targetJ - i
                        let prevRange = cache.pureDpRanges[i]
                        var nextIdx = idx + 1
                        while nextIdx < mHits.count && mHits[nextIdx].start == i { nextIdx += 1 }
                        if !prevRange.isEmpty {
                            let checkUser = userSnap?.mayHaveUserCode(length: needLen) ?? false
                            if checkUser, let userSnap {
                                let slice = lowerSliceString(i, targetJ)
                                if !userSnap.userFreqBoosts(for: slice).isEmpty || userSnap.hasForgotten {
                                    var base: [LexiconEntry] = []
                                    for k in idx..<nextIdx { base.append(mmapLexicon.entry(from: mHits[k].hit)) }
                                    for entry in userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: 3, includeUserChinesePhrases: false) {
                                        emitMixedCnEn(prevRange: prevRange, rawStart: i, rawLen: needLen, text: entry.text, score: entry.score, isProper: entry.isProperNoun)
                                    }
                                    idx = nextIdx
                                    continue
                                }
                            }
                            for k in idx..<min(nextIdx, idx + 3) {
                                let hit = mHits[k].hit
                                let text = mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                                emitMixedCnEn(prevRange: prevRange, rawStart: i, rawLen: needLen, text: text, score: hit.score, isProper: hit.flags.contains(.isProper))
                            }
                        }
                        idx = nextIdx
                    }
                }
            } else {
                let minMixedI = max(0, targetJ - 12)
                if targetJ - minMixedI >= 2 {
                    for i in minMixedI...(targetJ - 2) {
                        let prevRange = cache.pureDpRanges[i]
                        guard !prevRange.isEmpty else { continue }
                        let needLen = targetJ - i
                        for hit in mixedHits(startingAt: i) where hit.length == needLen {
                            for entry in hit.entries {
                                emitMixedCnEn(prevRange: prevRange, rawStart: i, rawLen: needLen, text: entry.text, score: entry.score, isProper: entry.isProperNoun)
                            }
                        }
                    }
                }
            }

            // 2. English / Proper-Noun / Tech-Token edges ending at `targetJ`
            func emitEnglishCandidate(
                prevRange: Range<Int>,
                rawStart i: Int,
                sliceLen: Int,
                text: String,
                entryScore: Double,
                isProper: Bool,
                hasUpper: Bool,
                hasTechChar: Bool,
                isKnownTech3: Bool,
                isLowFreqTitleCase4: Bool,
                isHighConflict2: Bool,
                isAmbiguousTech3: Bool,
                lowerSlice: String
            ) {
                var adjust = 0.0
                var fixedAdjust = 0.0
                var properNounFeat = 0.0
                var shortBiasFeat = 0.0
                if hasUpper { adjust += latticeWeights.englishUppercaseBonus }
                if hasTechChar { adjust += latticeWeights.englishTechCharBonus }
                if isProper
                    && sliceLen >= 3
                    && (hasUpper || sliceLen >= 4 || isKnownTech3)
                    && !(isLowFreqTitleCase4 && context.appPrior != .englishHeavy && !hasPrevTechSignal) {
                    adjust += latticeWeights.englishProperNounBonus
                    properNounFeat = 1.0
                }
                if isLowFreqTitleCase4 {
                    switch context.appPrior {
                    case .englishHeavy: break
                    case .balanced:
                        if !hasPrevTechSignal { adjust += -11.0; fixedAdjust += -11.0 }
                    case .chineseHeavy:
                        let d = hasPrevTechSignal ? -5.0 : -12.0
                        adjust += d; fixedAdjust += d
                    }
                }
                if sliceLen == 2 && !hasUpper {
                    shortBiasFeat = shortTokenContextBias(
                        context: context,
                        isKnownTechAcronym: isHighConflict2,
                        tokenLower: lowerSlice
                    )
                    adjust += latticeWeights.shortEnContextDelta * shortBiasFeat
                } else if sliceLen == 3 && !hasUpper && !hasTechChar && !isKnownTech3 {
                    switch context.appPrior {
                    case .englishHeavy: break
                    case .balanced:
                        let d = hasPrevTechSignal ? -2.5 : -7.5
                        adjust += d; fixedAdjust += d
                    case .chineseHeavy:
                        let d = hasPrevTechSignal ? -4.0 : -8.5
                        adjust += d; fixedAdjust += d
                    }
                } else if sliceLen == 3 && !hasUpper && !hasTechChar
                            && context.appPrior == .chineseHeavy
                            && !hasPrevTechSignal
                            && isAmbiguousTech3 {
                    adjust += -4.0; fixedAdjust += -4.0
                }
                let edgeScore = lexWeight * entryScore + segmentBasePenalty + adjust
                let edgeFeat: LatticeFeatureVector? = trackFeatures
                    ? LatticeFeatureVector(
                        lexiconLogProb: entryScore,
                        segmentPenalty: 1.0,
                        englishUppercaseBonus: hasUpper ? 1.0 : 0.0,
                        englishTechCharBonus: hasTechChar ? 1.0 : 0.0,
                        englishProperNounBonus: properNounFeat,
                        shortEnContextDelta: shortBiasFeat
                    )
                    : nil
                extendArena(
                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                    rawStart: i, rawLen: sliceLen, text: text, isEnglish: true,
                    isProperNoun: isProper || hasUpper, edgeScore: edgeScore,
                    edgeFeatures: edgeFeat, edgeFixedOffset: fixedAdjust, featureArena: &featureArena
                )
            }

            let minEnI = max(0, targetJ - maxEnLen)
            var hasUpper = false
            var hasTechChar = false
            var allDigits = true
            var allASCIILetters = true
            var allUpperLetters = true
            var enSpanInfo: [(start: Int, hasUpper: Bool, hasTechChar: Bool, allASCIILetters: Bool, allUpper: Bool, isCamel: Bool, exactEmpty: Bool)] = []
            var exactEnStartsMask: UInt32 = 0 // bit k set if exact English word spans [targetJ - k ..< targetJ] for k <= 31

            let enHitsForJ = (mmapLexicon != nil) ? (incrementalSingleStep ? (targetJ == n ? enMatchesAtN : enMatchesAtPrev) : enMatchesByEnd[targetJ]) : []
            var enHitCursor = enHitsForJ.count - 1
            let overlayHitsForJ = hasOverlayTrie ? (incrementalSingleStep ? (targetJ == n ? overlayMatchesAtN : overlayMatchesAtPrev) : overlayMatchesByEnd[targetJ]) : []
            var overlayHitCursor = overlayHitsForJ.count - 1

            var i = targetJ - 1
            while i >= minEnI {
                let b = rawBytes[i]
                let isDigit = (b >= 48 && b <= 57)
                let isUpper = (b >= 65 && b <= 90)
                let isLower = (b >= 97 && b <= 122)
                let isAlpha = isUpper || isLower
                let isSep = (b == 46 || b == 45 || b == 95 || b == 58) // . - _ :

                if !isDigit && !isAlpha && !isSep {
                    break
                }
                if isUpper { hasUpper = true } else { allUpperLetters = false }
                if isDigit || isSep { hasTechChar = true; allASCIILetters = false }
                if !isDigit { allDigits = false }
                if !isAlpha { allASCIILetters = false }

                let sliceLen = targetJ - i
                let prevRange = cache.pureDpRanges[i]
                while enHitCursor >= 0 && enHitsForJ[enHitCursor].start > i { enHitCursor -= 1 }
                let enHitEndIdx = enHitCursor
                while enHitCursor >= 0 && enHitsForJ[enHitCursor].start == i { enHitCursor -= 1 }
                let enHitStartIdx = enHitCursor + 1
                let hasMmapEnHits = (enHitStartIdx <= enHitEndIdx)

                while overlayHitCursor >= 0 && overlayHitsForJ[overlayHitCursor].start > i { overlayHitCursor -= 1 }
                let overlayMatchIdx = (overlayHitCursor >= 0 && overlayHitsForJ[overlayHitCursor].start == i) ? overlayHitCursor : -1
                if overlayMatchIdx >= 0 { overlayHitCursor -= 1 }
                let hasOverlayHits = (overlayMatchIdx >= 0)

                if !prevRange.isEmpty {
                    // Standalone maximal integer run (`5`, `2026`)
                    if allDigits,
                       (i == 0 || !Self.isASCIIDigit(rawBytes[i - 1])),
                       (targetJ == n || !Self.isASCIIDigit(rawBytes[targetJ])) {
                        let slice = asciiSliceString(i, targetJ)
                        extendArena(
                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                            rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: false,
                            edgeScore: -8.5 + segmentBasePenalty,
                            edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                            edgeFixedOffset: -8.5, featureArena: &featureArena
                        )
                        i -= 1
                        continue
                    }

                    if sliceLen == 1 && n > 1 {
                        i -= 1
                        continue
                    }

                    // Atomic URL / domain / filename / version
                    if hasTechChar {
                        let slice = asciiSliceString(i, targetJ)
                        if let atomicScore = atomicDomainOrVersionScore(slice, hasEnglish: hasEnglishEntryKey) {
                            let displayText = (sliceLen == 9 && lowerSliceString(i, targetJ) == "readme.md") ? "README.md" : slice
                            extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: sliceLen, text: displayText, isEnglish: true, isProperNoun: false,
                                edgeScore: atomicScore + segmentBasePenalty,
                                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                                edgeFixedOffset: atomicScore, featureArena: &featureArena
                            )
                            i -= 1
                            continue
                        }
                    }

                    let isCamelOrAcronym = hasUpper && isExplicitCamelOrAcronymRun(bytes: rawBytes, start: i, end: targetJ, hasEnglish: hasEnglishEntry)
                    if isCamelOrAcronym {
                        let slice = asciiSliceString(i, targetJ)
                        extendArena(
                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                            rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: true,
                            edgeScore: -8.2 + segmentBasePenalty,
                            edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                            edgeFixedOffset: -8.2, featureArena: &featureArena
                        )
                    }

                    let checkUserEn = userSnap?.mayHaveUserCode(length: sliceLen) ?? false
                    var spanHasExactEn = false

                    if let mmapLexicon, !hasOverlayHits, !checkUserEn {
                        if hasMmapEnHits {
                            spanHasExactEn = true
                            if sliceLen < 32 { exactEnStartsMask |= (1 &<< UInt32(sliceLen)) }
                            let needLowerStr = (sliceLen == 2 && !hasUpper) || ((sliceLen == 3 || sliceLen == 4) && !context.workspaceTier2Tokens.isEmpty)
                            let lowerSlice = needLowerStr ? lowerSliceString(i, targetJ) : ""
                            let hitEnd = min(enHitEndIdx, enHitStartIdx + 1)
                            for k in enHitStartIdx...hitEnd {
                                let hit = enHitsForJ[k].hit
                                let isKnownTech3 = (sliceLen == 3) && (
                                    hit.flags.contains(.isKnownTech3) || context.workspaceTier2Tokens.contains(lowerSlice)
                                )
                                let isLowFreqTitleCase4 = (sliceLen == 4 && !hasUpper && !hasTechChar)
                                    && hit.flags.contains(.isLowFreqTitleCase4)
                                    && !context.workspaceTier2Tokens.contains(lowerSlice)
                                    && (i + 3 < n && validLowerPairAt[i] && validLowerPairAt[i + 2])
                                let text = hasUpper
                                    ? asciiSliceString(i, targetJ)
                                    : mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                                emitEnglishCandidate(
                                    prevRange: prevRange, rawStart: i, sliceLen: sliceLen, text: text,
                                    entryScore: hit.score, isProper: hit.flags.contains(.isProper),
                                    hasUpper: hasUpper, hasTechChar: hasTechChar,
                                    isKnownTech3: isKnownTech3, isLowFreqTitleCase4: isLowFreqTitleCase4,
                                    isHighConflict2: hit.flags.contains(.isHighConflict2),
                                    isAmbiguousTech3: hit.flags.contains(.isAmbiguousTech3),
                                    lowerSlice: lowerSlice
                                )
                            }
                        }
                    } else {
                        let enEntries: [LexiconEntry]
                        var cachedSlice: String?
                        var cachedLower: String?
                        if let mmapLexicon {
                            var combined: [LexiconEntry] = []
                            if hasMmapEnHits {
                                let takeEnd = min(enHitEndIdx, enHitStartIdx + 5)
                                for k in enHitStartIdx...takeEnd { combined.append(mmapLexicon.entry(from: enHitsForJ[k].hit)) }
                            }
                            if hasOverlayHits {
                                combined.append(contentsOf: overlayHitsForJ[overlayMatchIdx].entries)
                            }
                            if combined.isEmpty {
                                enEntries = []
                            } else if checkUserEn, let userSnap {
                                let lower = lowerSliceString(i, targetJ)
                                cachedLower = lower
                                enEntries = userSnap.applyUserFreqBoosts(combined, rawCode: lower, limit: 2, includeUserChinesePhrases: false)
                            } else {
                                enEntries = UserMemorySnapshot.deduplicateOverlayEntries(combined, limit: 2)
                            }
                        } else {
                            let s = asciiSliceString(i, targetJ)
                            cachedSlice = s
                            enEntries = lexicon?.lookupEnglish(key: s, limit: 2) ?? []
                        }

                        if !enEntries.isEmpty {
                            spanHasExactEn = true
                            if sliceLen < 32 { exactEnStartsMask |= (1 &<< UInt32(sliceLen)) }
                            let lowerSlice = cachedLower ?? lowerSliceString(i, targetJ)
                            let sliceStr = hasUpper ? (cachedSlice ?? asciiSliceString(i, targetJ)) : ""
                            for entry in enEntries {
                                let isKnownTech3 = (sliceLen == 3) && (
                                    Self.highFreqTechThreeLetterTokens.contains(lowerSlice)
                                        || context.workspaceTier2Tokens.contains(lowerSlice)
                                        || entry.weight >= 30_000.0
                                )
                                let isLowFreqTitleCase4: Bool
                                if sliceLen == 4 && !hasUpper && !hasTechChar
                                    && entry.isProperNoun
                                    && entry.weight <= 5_000.0
                                    && !context.workspaceTier2Tokens.contains(lowerSlice)
                                    && (i + 3 < n && validLowerPairAt[i] && validLowerPairAt[i + 2]) {
                                    let upperCount = entry.text.filter(\.isUppercase).count
                                    isLowFreqTitleCase4 = (upperCount == 1 && entry.text.first?.isUppercase == true)
                                } else {
                                    isLowFreqTitleCase4 = false
                                }
                                emitEnglishCandidate(
                                    prevRange: prevRange, rawStart: i, sliceLen: sliceLen,
                                    text: hasUpper ? sliceStr : entry.text,
                                    entryScore: entry.score, isProper: entry.isProperNoun,
                                    hasUpper: hasUpper, hasTechChar: hasTechChar,
                                    isKnownTech3: isKnownTech3, isLowFreqTitleCase4: isLowFreqTitleCase4,
                                    isHighConflict2: Self.highConflictShortTokens.contains(lowerSlice),
                                    isAmbiguousTech3: Self.ambiguousTechThreeLetterWordsInChineseHeavy.contains(lowerSlice),
                                    lowerSlice: lowerSlice
                                )
                            }
                        }
                    }

                    if !spanHasExactEn {
                        if enableFuzzyTyping && !isCamelOrAcronym && !hasTechChar
                            && sliceLen >= KeyboardGeometry.minEnglishFuzzyLength
                            && sliceLen <= 12
                            && !allUpperLetters
                            && allASCIILetters {
                            enSpanInfo.append((i, hasUpper, hasTechChar, allASCIILetters, allUpperLetters, isCamelOrAcronym, true))
                        }
                        if hasTechChar, let alnum = attachedEnglishNumericCandidate(bytes: rawBytes, start: i, end: targetJ, lookupEnglish: lookupEnglishEntries) {
                            extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: sliceLen, text: alnum.text, isEnglish: true, isProperNoun: alnum.isProperNoun,
                                edgeScore: alnum.score + segmentBasePenalty,
                                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                                edgeFixedOffset: alnum.score, featureArena: &featureArena
                            )
                            i -= 1
                            continue
                        }
                        if sliceLen >= 2 && sliceLen <= 12 && isCompactOOVTechToken(bytes: rawBytes, start: i, end: targetJ) {
                            let slice = asciiSliceString(i, targetJ)
                            let isUpperAlnumCode = Self.isASCIIUpper(rawBytes[i]) && hasTechChar && Self.containsASCIIDigit(rawBytes, start: i, end: targetJ)
                            let edgeScore = isUpperAlnumCode ? (-8.2 + segmentBasePenalty) : (-11.0 - Double(sliceLen) * 2.2)
                            extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: hasUpper,
                                edgeScore: edgeScore,
                                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: isUpperAlnumCode ? 1.0 : 0.0) : nil,
                                edgeFixedOffset: isUpperAlnumCode ? -8.2 : (-11.0 - Double(sliceLen) * 2.2),
                                featureArena: &featureArena
                            )
                        }
                    }
                }
                i -= 1
            }

            if isEndOfInput {
                expandIncompleteTail(exactEnMask: exactEnStartsMask)
            }

            // Helper: single-pass exact-English length summary at `startIdx` (computed only when fuzzy fires)
            func exactEnSummary(at startIdx: Int) -> (has4Plus: Bool, maxLen: Int, lensMask: UInt32) {
                peekedNextByte = true
                let endMax = min(n, startIdx + maxEnLen)
                var validEnd = startIdx
                while validEnd < endMax {
                    let b = rawBytes[validEnd]
                    let ok = (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b == 46 || b == 45 || b == 95 || b == 58
                    if !ok { break }
                    validEnd += 1
                }
                let spanLimit = validEnd - startIdx
                guard spanLimit > 0 else { return (false, 0, 0) }
                var mask: UInt32 = 0
                var maxLen = 0
                if let mmapLexicon {
                    lowerBytes.withUnsafeBufferPointer { buf in
                        mmapLexicon.stepEnglishTrie(bytes: buf, startingAt: startIdx, maxLength: spanLimit) { l, hit in
                            guard hit.flags.contains(.isEnglish), !hit.flags.contains(.isMixedCnEn) else { return }
                            if l == 1 && n > 1 { return }
                            if l < 32 { mask |= (1 &<< UInt32(l)) }
                            if l > maxLen { maxLen = l }
                        }
                        if hasOverlayTrie, let overlaySnap {
                            overlaySnap.stepTrie(bytes: buf, startingAt: startIdx, maxLength: spanLimit) { l, _ in
                                if l == 1 && n > 1 { return }
                                if l < 32 { mask |= (1 &<< UInt32(l)) }
                                if l > maxLen { maxLen = l }
                            }
                        }
                    }
                } else {
                    for e in (startIdx + 1)...validEnd {
                        let l = e - startIdx
                        if l == 1 && n > 1 { continue }
                        if hasEnglishEntry(start: startIdx, end: e) {
                            if l < 32 { mask |= (1 &<< UInt32(l)) }
                            if l > maxLen { maxLen = l }
                        }
                    }
                }
                return (maxLen >= 4, maxLen, mask)
            }

            var bestExactScoreAtTarget = -Double.infinity
            if enableFuzzyTyping {
                for node in bucket where node.score > bestExactScoreAtTarget {
                    bestExactScoreAtTarget = node.score
                }
            }

            // 2b. Evaluate queued English 1-edit fuzzy spans ending at `targetJ`
            if enableFuzzyTyping && !enSpanInfo.isEmpty {
                for span in enSpanInfo {
                    let i = span.start
                    let sliceLen = targetJ - i
                    let prevRange = cache.pureDpRanges[i]
                    let maxPrevAtI = cache.nodeArena[prevRange.lowerBound].score
                    if bucket.count >= beamWidth && bestExactScoreAtTarget > -Double.infinity && maxPrevAtI < bestExactScoreAtTarget - 16.0 {
                        continue
                    }
                    var hasNonFuzzyAtI = false
                    for nodeIdx in prevRange {
                        if !cache.nodeArena[nodeIdx].lastSegmentWasFuzzy && cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                            hasNonFuzzyAtI = true
                            break
                        }
                    }
                    guard hasNonFuzzyAtI else { continue }
                    guard !isExact4CharPhrase(at: i) else { continue }

                    // Conservative lazy fuzzy gating: skip 4-byte English fuzzy if `i..<i+4` is already
                    // two strong Chinese syllables (`>= 5000`); never skip >= 5-byte typos (`pytohn`, `reids`).
                    let twoCharWeak = isSyllableWeakOrInvalid(at: i)
                    if sliceLen == 4 && !twoCharWeak && i + 4 <= n && !isSyllableWeakOrInvalid(at: i + 2) {
                        continue
                    }

                    guard !isAllValidShuangpinPairs(bytes: rawBytes, start: i, end: targetJ),
                          !isInsideValidShuangpinRun(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasChineseEntry) else {
                        continue
                    }

                    let fuzzyHits: [(entry: LexiconEntry, penalty: Double)]
                    if let mmapLexicon {
                        let mHits = rawBytes.withUnsafeBufferPointer { rBuf in
                            lowerBytes.withUnsafeBufferPointer { lBuf in
                                mmapLexicon.lookupEnglishFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: i, end: targetJ, limit: 2)
                            }
                        }
                        if !mHits.isEmpty {
                            fuzzyHits = mHits
                        } else if let overlaySnap, overlaySnap.hasFuzzyEntries {
                            fuzzyHits = rawBytes.withUnsafeBufferPointer { rBuf in
                                lowerBytes.withUnsafeBufferPointer { lBuf in
                                    overlaySnap.lookupFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: i, end: targetJ, limit: 2)
                                }
                            }
                        } else {
                            fuzzyHits = []
                        }
                    } else {
                        fuzzyHits = lexicon?.lookupEnglishFuzzy(key: asciiSliceString(i, targetJ), limit: 2) ?? []
                    }
                    guard !fuzzyHits.isEmpty else { continue }

                    let enSummary = exactEnSummary(at: i)
                    if enSummary.maxLen >= 5 && sliceLen <= enSummary.maxLen + 1 { continue }
                    if sliceLen >= 4 && sliceLen + 1 < 32 && (enSummary.lensMask & (1 &<< UInt32(sliceLen + 1))) != 0 { continue }
                    if sliceLen >= 5 && canSplitIntoChinesePrefixAndExactEnglish(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasChineseEntry, hasEnglish: hasEnglishEntry) {
                        continue
                    }

                    let hasExactEnPrefixAndCnSuffix = (sliceLen >= 5) && canSplitIntoExactEnglishPrefixAndChinese(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasChineseEntry, hasEnglish: hasEnglishEntry)
                    let lowerSlice = lowerSliceString(i, targetJ)
                    for hit in fuzzyHits {
                        let lowerCan = hit.entry.text.lowercased()
                        if sliceLen < n && (lowerSlice.dropFirst() == lowerCan || lowerSlice.dropLast() == lowerCan) {
                            continue
                        }
                        if hasExactEnPrefixAndCnSuffix && (hit.entry.text.count != sliceLen || !hit.entry.isProperNoun) {
                            continue
                        }
                        if sliceLen >= 5 && hit.entry.text.count < sliceLen && hasEnglishEntry(start: i + 1, end: targetJ) {
                            continue
                        }
                        if sliceLen == 4 && !hit.entry.isProperNoun && hit.entry.weight < 12_000 {
                            continue
                        }
                        let fuzzyMag = abs(hit.penalty)
                        let fuzzyCost = latticeWeights.fuzzySpatialPenalty * hit.penalty + latticeWeights.fuzzyEnglishBias - 0.8
                        let edgeScore = lexWeight * hit.entry.score + segmentBasePenalty + fuzzyCost
                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                            ? LatticeFeatureVector(
                                lexiconLogProb: hit.entry.score,
                                segmentPenalty: 1.0,
                                fuzzySpatialPenalty: hit.penalty,
                                fuzzyEnglishBias: 1.0
                            )
                            : nil
                        extendArena(
                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                            rawStart: i, rawLen: sliceLen, text: hit.entry.text, isEnglish: true, isProperNoun: hit.entry.isProperNoun,
                            edgeScore: edgeScore, edgeFuzzyPenalty: fuzzyMag,
                            edgeFeatures: edgeFeat, edgeFixedOffset: -0.8, featureArena: &featureArena
                        )
                        peekedNextByte = true
                    }
                }
            }

            // 1a-fuzzy. Bounded Xiaohe Shuangpin transposition & adjacent-key substitution ending at `targetJ`
            if enableFuzzyTyping {
                // 4-char span fuzzy (`i = targetJ - 4`)
                if targetJ >= 4 {
                    let i = targetJ - 4
                    let prevRange = cache.pureDpRanges[i]
                    let maxPrevAtI = prevRange.isEmpty ? -Double.infinity : cache.nodeArena[prevRange.lowerBound].score
                    if !prevRange.isEmpty,
                       (bestExactScoreAtTarget == -Double.infinity || maxPrevAtI >= bestExactScoreAtTarget - 14.0),
                       Self.isAllASCIILower(rawBytes, start: i, end: targetJ),
                       !isExact4CharPhrase(at: i) {
                        var hasNonFuzzyAtI = false
                        for nodeIdx in prevRange where cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                            hasNonFuzzyAtI = true; break
                        }
                        let p1Weak = isSyllableWeakOrInvalid(at: i)
                        let p2Weak = p1Weak ? false : isSyllableWeakOrInvalid(at: i + 2)
                        let bothStrongValidSyllables = !p1Weak && !p2Weak
                        let p1Valid = validLowerPairAt[i]
                        let p2Valid = validLowerPairAt[i + 2]
                        let needsTrans = !bothStrongValidSyllables
                        let candSub1 = p1Weak && p2Valid
                        let candSub2 = !p1Weak && p2Weak && p1Valid

                        if hasNonFuzzyAtI && (needsTrans || candSub1 || candSub2) {
                            let p1 = (candSub1 || candSub2) ? asciiSliceString(i, i + 2) : ""
                            let p2 = (candSub1 || candSub2) ? asciiSliceString(i + 2, targetJ) : ""
                            let needsSub1 = candSub1 && !Self.highConflictShortTokens.contains(p1)
                            let needsSub2 = candSub2 && !Self.highConflictShortTokens.contains(p2)
                            if needsTrans || needsSub1 || needsSub2 {
                                let enSummary = exactEnSummary(at: i)
                                if !enSummary.has4Plus {
                                    if needsTrans {
                                        let slice4 = asciiSliceString(i, targetJ)
                                        for trans in KeyboardGeometry.fuzzyShuangpinTranspositions(for: slice4, scheme: scheme, hasExactPhraseMatch: false) {
                                            let fuzzyMag = abs(trans.penalty)
                                            let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6)
                                            for entry in lookupChineseEntries(spCode: trans.code, limit: 3) {
                                                let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                                let edgeFeat: LatticeFeatureVector? = trackFeatures
                                                    ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, multiCharLengthBonus: 1.0, fuzzyChineseTransposeBias: 1.0)
                                                    : nil
                                                extendArena(
                                                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                                    rawStart: i, rawLen: 4, text: entry.text, isEnglish: false, isProperNoun: false,
                                                    edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                                    edgeFuzzyPenalty: fuzzyMag, knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                                    edgeFeatures: edgeFeat, edgeFixedOffset: trans.penalty + 4.6, featureArena: &featureArena
                                                )
                                            }
                                        }
                                    }

                                    if needsSub1 || needsSub2 {
                                        var subCandidates: [(code: String, penalty: Double)] = []
                                        if needsSub1 {
                                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: p1, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 6) {
                                                subCandidates.append((sub.code + p2, sub.penalty))
                                            }
                                        }
                                        if needsSub2 {
                                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: p2, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 6) {
                                                subCandidates.append((p1 + sub.code, sub.penalty))
                                            }
                                        }
                                        for sub in subCandidates {
                                            let fuzzyMag = abs(sub.penalty)
                                            let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty + latticeWeights.fuzzyChineseSubBias
                                            for entry in lookupChineseEntries(spCode: sub.code, limit: 3) {
                                                let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                                let edgeFeat: LatticeFeatureVector? = trackFeatures
                                                    ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, multiCharLengthBonus: 1.0, fuzzySpatialPenalty: sub.penalty, fuzzyChineseSubBias: 1.0)
                                                    : nil
                                                extendArena(
                                                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                                    rawStart: i, rawLen: 4, text: entry.text, isEnglish: false, isProperNoun: false,
                                                    edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                                    edgeFuzzyPenalty: fuzzyMag, knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                                    edgeFeatures: edgeFeat, featureArena: &featureArena
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 2-char single-syllable fuzzy (`i = targetJ - 2`) ONLY when exact decode fails or is very weak
                if targetJ >= 2 {
                    let i = targetJ - 2
                    let prevRange = cache.pureDpRanges[i]
                    let maxPrevAtI = prevRange.isEmpty ? -Double.infinity : cache.nodeArena[prevRange.lowerBound].score
                    if !prevRange.isEmpty,
                       (bestExactScoreAtTarget == -Double.infinity || maxPrevAtI >= bestExactScoreAtTarget - 12.0),
                       Self.isAllASCIILower(rawBytes, start: i, end: targetJ),
                       isSyllableWeakOrInvalid(at: i) {
                        var hasNonFuzzyAtI = false
                        for nodeIdx in prevRange where cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                            hasNonFuzzyAtI = true; break
                        }
                        if hasNonFuzzyAtI && !isExact4CharPhrase(at: i) && !exactEnSummary(at: i).has4Plus {
                            let pair = asciiSliceString(i, targetJ)
                            if !validLowerPairAt[i] {
                                for trans in KeyboardGeometry.fuzzyShuangpinTranspositions(for: pair, scheme: scheme, allowExactTwoCharCode: false) {
                                    let fuzzyMag = abs(trans.penalty)
                                    let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6) - 1.5
                                    for entry in lookupChineseEntries(spCode: trans.code, limit: 2) {
                                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                                            ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, singleCharCnPenalty: 1.0, fuzzyChineseTransposeBias: 1.0)
                                            : nil
                                        extendArena(
                                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                            rawStart: i, rawLen: 2, text: entry.text, isEnglish: false, isProperNoun: false,
                                            edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                            edgeFuzzyPenalty: fuzzyMag, knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                            edgeFeatures: edgeFeat, edgeFixedOffset: (trans.penalty + 4.6) - 1.5 + singleCharFallbackDelta,
                                            featureArena: &featureArena
                                        )
                                    }
                                }
                            }

                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: pair, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 4) {
                                let fuzzyMag = abs(sub.penalty)
                                let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty + latticeWeights.fuzzyChineseSubBias - 1.8
                                for entry in lookupChineseEntries(spCode: sub.code, limit: 2) {
                                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, singleCharCnPenalty: 1.0, fuzzySpatialPenalty: sub.penalty, fuzzyChineseSubBias: 1.0)
                                        : nil
                                    extendArena(
                                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                        rawStart: i, rawLen: 2, text: entry.text, isEnglish: false, isProperNoun: false,
                                        edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                        edgeFuzzyPenalty: fuzzyMag, knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                        edgeFeatures: edgeFeat, edgeFixedOffset: -1.8 + singleCharFallbackDelta, featureArena: &featureArena
                                    )
                                }
                            }
                        }
                    }
                }
            }

            // 3. OOV single-character escape edge when no edge landed at `targetJ`
            //    (deferred past `expandIncompleteTail` when `targetJ == n` in cached pure-DP mode).
            let wasEmptyBeforeOOV = bucket.isEmpty
            if wasEmptyBeforeOOV && (isEndOfInput || targetJ < n) {
                appendSingleCharOOV(targetJ: targetJ)
            }

            if bucket.count > beamWidth || (enableBeamDeduplication && bucket.count > 1) {
                pruneBucket(&bucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
            }
            let peeksNextByte = peekedNextByte || Self.isASCIIDigit(rawBytes[targetJ - 1])
            return (peeksNextByte, wasEmptyBeforeOOV, exactEnStartsMask)
        }

        if trackFeatures {
            if keepCount < n {
                for targetJ in keepCount..<n {
                    _ = expandIncoming(targetJ: targetJ, isEndOfInput: false)
                    let startIdx = cache.nodeArena.count
                    cache.nodeArena.append(contentsOf: bucket)
                    let endIdx = cache.nodeArena.count
                    cache.pureDpRanges.append(startIdx..<endIdx)
                    cache.pureNodeEndAt.append(endIdx)
                    cache.pureEdgeEndAt.append(cache.edgeArena.count)
                }
            }
            _ = expandIncoming(targetJ: n, isEndOfInput: true)
            swap(&weakSyllableCache, &cache.weakSyllableCache)
            swap(&exact4CharCache, &cache.exact4CharCache)
            cache.isValid = false
        } else {
            // Build and cache ALL pure mid-sentence DP buckets `keepCount ... n` so the next keystroke
            // append runs `expandIncoming` ONCE instead of TWICE (saves ~50% of per-keystroke DP work!).
            if keepCount <= n {
                for targetJ in keepCount...n {
                    let res = expandIncoming(targetJ: targetJ, isEndOfInput: false)
                    let startIdx = cache.nodeArena.count
                    cache.nodeArena.append(contentsOf: bucket)
                    let endIdx = cache.nodeArena.count
                    cache.pureDpRanges.append(startIdx..<endIdx)
                    cache.pureNodeEndAt.append(endIdx)
                    cache.pureEdgeEndAt.append(cache.edgeArena.count)
                    if targetJ == n {
                        cache.pureEndPeeksNextByte = res.peeksNextByte
                        cache.pureEndWasEmpty = res.wasEmpty
                        cache.exactEnMaskAtEnd = res.exactEnMask
                    }
                }
            }
            // Construct end-of-input bucket from cached `pureDpRanges[n]` without mutating the cached slice.
            bucket.removeAll(keepingCapacity: true)
            let endRange = cache.pureDpRanges[n]
            bucket.append(contentsOf: cache.nodeArena[endRange])

            // Overflow single full-span Chinese hits beyond pure lookupLimit (e.g. `n == 2, topK == 63`)
            if n <= maxCnCodeLen && (n & 1) == 0 && validLowerPairAt[0] {
                let charCount = n / 2
                let pureLimit = (charCount == 1) ? 8 : 6
                let fullLimit = max(topK, 20)
                if fullLimit > pureLimit {
                    let prevRange0 = cache.pureDpRanges[0]
                    var seenIdx = 0
                    forEachChineseHit(start: 0, end: n, limit: fullLimit) { text, weight, score in
                        defer { seenIdx += 1 }
                        guard seenIdx >= pureLimit else { return }
                        let singleCharAdjustment: Double
                        if charCount == 1 {
                            singleCharAdjustment = singleCharPenalty
                        } else {
                            let logW = log10(max(weight, 10.0))
                            let minFactor: Double = (charCount >= 4) ? 0.60 : 0.20
                            let weightFactor = min(1.0, max(minFactor, (logW - 1.5) / 3.0))
                            singleCharAdjustment = Double(charCount - 1) * weightFactor * latticeWeights.multiCharLengthBonus
                        }
                        let edgeScore = lexWeight * score + segmentBasePenalty + singleCharAdjustment
                        extendArena(
                            cache: &cache, prevRange: prevRange0, into: &bucket, env: env,
                            rawStart: 0, rawLen: n, text: text, isEnglish: false, isProperNoun: false,
                            edgeScore: edgeScore, isRear: false, encodedWord: gramLM?.preencodeWord(text),
                            knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                            featureArena: &featureArena
                        )
                    }
                }
            }

            // Lightweight end-of-input `ba` + `.gram` `isRear` adjustment over the <= beamWidth surviving nodes.
            let lmCenter: Double = gramLM?.config.recommendedCenter ?? 8.5
            let lmMaxBonus: Double = 1.8
            let lmMinPenalty: Double = -5.5
            var bucketModified = false
            var lastRearEdgeIdx: Int32 = -1
            var lastRearEncWord = RimeGramLM.EncodedWord(word: "", maxQueryScalars: 1)
            var lastRearVal = 0.0
            var lastRearAllowed = false
            for idx in 0..<bucket.count {
                let node = bucket[idx]
                guard node.edgeIdx >= 0 else { continue }
                let edge = cache.edgeArena[Int(node.edgeIdx)]
                guard !edge.isEnglish else { continue }
                let rStart = Int(edge.rawStart), rLen = Int(edge.rawLen)
                if rLen == 2 && lowerBytes[rStart] == 98 && lowerBytes[rStart + 1] == 97 {
                    let baDelta = Self.clauseFinalBaAdjustment(
                        charText: edge.text,
                        rawInputLength: n,
                        precedingText: context.precedingText,
                        precedingInComposition: rStart > 0 ? asciiSliceString(0, rStart) : ""
                    )
                    if baDelta != 0.0 { bucket[idx].score += baDelta; bucketModified = true }
                } else if rLen >= 6 && edge.text.hasSuffix("把") {
                    bucket[idx].score += -1.6
                    bucketModified = true
                }
                if let gramLM, effectiveGramWeight > 0 {
                    if node.edgeIdx != lastRearEdgeIdx {
                        lastRearEdgeIdx = node.edgeIdx
                        lastRearEncWord = gramLM.preencodeWord(edge.text)
                        lastRearAllowed = lastRearEncWord.fullScalarCount >= 2 || edge.text == "了" || edge.text == "吧" || edge.text == "吗" || edge.text == "呢" || edge.text == "啊"
                        lastRearVal = gramLM.rearBonus(word: lastRearEncWord)
                    }
                    guard lastRearVal > 0 else { continue }
                    let encWord = lastRearEncWord
                    let rearVal = lastRearVal
                    let prevNode = (node.parentIdx >= 0) ? cache.nodeArena[Int(node.parentIdx)] : nil
                    let prevLmCtx = prevNode?.lmCtx ?? 0
                    if prevLmCtx == 0 {
                        bucket[idx].score += max(-2.0, min(lmMaxBonus, (rearVal - 13.0) * 0.6)) * effectiveGramWeight
                        bucketModified = true
                    } else if lastRearAllowed {
                        let rawNoRear = gramLM.collocationBonus(context: RimeGramLM.EncodedContext(packed: prevLmCtx), word: encWord, isRear: false)
                        if rearVal > rawNoRear {
                            let oldLmDelta: Double
                            if rawNoRear > 0 {
                                oldLmDelta = max(lmMinPenalty, min(lmMaxBonus, rawNoRear - lmCenter))
                            } else if prevNode?.hasSegments == true, let charGramLM, charGramWeight > 0 {
                                let encChar = (encWord.fullScalarCount <= 3) ? encWord : charGramLM.preencodeWord(edge.text)
                                let charRaw = charGramLM.collocationBonus(context: RimeGramLM.EncodedContext(packed: prevLmCtx), word: encChar, isRear: false)
                                oldLmDelta = (charRaw > 0) ? min(-1.5, lmMinPenalty + max(0.0, min(3.0, (charRaw - 6.0) * charGramWeight))) : lmMinPenalty
                            } else {
                                oldLmDelta = lmMinPenalty
                            }
                            let newLmDelta = max(lmMinPenalty, min(lmMaxBonus, rearVal - lmCenter))
                            bucket[idx].score += (newLmDelta - oldLmDelta) * effectiveGramWeight
                            if prevNode?.hasSegments == true {
                                if rawNoRear <= 0.0 && bucket[idx].gramUnmatched > 0 {
                                    bucket[idx].gramUnmatched &-= 1
                                    bucket[idx].gramBonusSum += rearVal
                                } else {
                                    bucket[idx].gramBonusSum += (rearVal - rawNoRear)
                                }
                            }
                            bucketModified = true
                        }
                    }
                }
            }

            let countBeforeTail = bucket.count
            expandIncompleteTail(exactEnMask: cache.exactEnMaskAtEnd)
            if bucket.isEmpty {
                appendSingleCharOOV(targetJ: n)
            }
            if bucketModified || bucket.count != countBeforeTail {
                if bucket.count > beamWidth || (enableBeamDeduplication && bucket.count > 1) {
                    pruneBucket(&bucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
                }
            }
            swap(&weakSyllableCache, &cache.weakSyllableCache)
            swap(&exact4CharCache, &cache.exact4CharCache)
            cache.isValid = true
        }
        defer {
            if !trackFeatures, let savedEdgeEnd = cache.pureEdgeEndAt.last, cache.edgeArena.count > savedEdgeEnd {
                cache.edgeArena.removeSubrange(savedEdgeEnd..<cache.edgeArena.count)
            }
        }

        // Apply final path-level ClassLM, topic CacheLM & multi-segment phrase user-margin bonuses before ranking dp[n].
        let hasGramStats = (gramLM == nil || effectiveGramWeight > 0)
        let needsClassFinish = (classLM != nil && latticeWeights.classLMWeight != 0.0)
        let rawCodeLower = lowerSliceString(0, n)
        let hasFullRawMarginCode = hasActiveUserMargins && activeMarginCodes.contains(rawCodeLower)

        struct MaterializedEndPath {
            var node: LatticeNode
            var segments: [DecodedSegment]
            var surfaceText: String
            var formattedText: String
            var cacheBonus: Double
            var fullMargin: Double
        }

        let hasExactCacheStats = (userSnap == nil || !hasActiveTopicCache || latticeWeights.cacheLMWeight != 0.0)
        let hasExactMarginStats = (userSnap == nil || !hasActiveUserMargins || latticeWeights.userMarginWeight != 0.0)

        var endRecords: [MaterializedEndPath] = []
        endRecords.reserveCapacity(bucket.count)

        for node in bucket {
            var updated = node
            var segs: [DecodedSegment]?
            var surface: String?
            var formatted: String?

            if needsClassFinish, let classLM, let summary = precedingClassSummary,
               latticeWeights.classLMWeight != 0.0,
               (hasPrecedingClass || updated.hasEnglishSegment) {
                let s = Self.materializeSegments(node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes, scratch: &cache.edgeIdxScratch)
                segs = s
                let fullClassBonus = classLM.crossBoundaryBonus(precedingSummary: summary, segments: s)
                let classDelta = fullClassBonus - updated.classBonus
                updated.score += classDelta * latticeWeights.classLMWeight
                updated.classBonus = fullClassBonus
                if trackFeatures && updated.featIdx >= 0 {
                    featureArena[Int(updated.featIdx)].features.classLMDelta += classDelta
                }
            }

            var updatedCacheBonus = 0.0
            var updatedFullUserMargin = 0.0
            if let userSnap {
                if hasActiveTopicCache && latticeWeights.cacheLMWeight != 0.0 {
                    let s = segs ?? Self.materializeSegments(node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes, scratch: &cache.edgeIdxScratch)
                    segs = s
                    let surf = surface ?? Self.joinSegments(s)
                    surface = surf
                    let cacheRaw = userSnap.cacheBonus(forCandidateText: surf, segments: s)
                    updatedCacheBonus = cacheRaw
                    updated.score += cacheRaw * latticeWeights.cacheLMWeight
                    if trackFeatures && updated.featIdx >= 0 {
                        featureArena[Int(updated.featIdx)].features.cacheLMDelta += cacheRaw
                    }
                }
                if hasFullRawMarginCode && latticeWeights.userMarginWeight != 0.0 {
                    let s = segs ?? Self.materializeSegments(node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes, scratch: &cache.edgeIdxScratch)
                    segs = s
                    if s.count > 1 {
                        let surf = surface ?? Self.joinSegments(s)
                        surface = surf
                        let fmt = formatter.applyPanguSpacing(surf)
                        formatted = fmt
                        var marginRaw = userSnap.contextMarginBonus(
                            rawCode: rawCode,
                            text: fmt,
                            precedingText: context.precedingText,
                            appPrior: context.appPrior
                        )
                        if marginRaw == 0.0 && fmt != surf {
                            marginRaw = userSnap.contextMarginBonus(
                                rawCode: rawCode,
                                text: surf,
                                precedingText: context.precedingText,
                                appPrior: context.appPrior
                            )
                        }
                        updatedFullUserMargin = marginRaw
                        updated.score += marginRaw * latticeWeights.userMarginWeight
                        if trackFeatures && updated.featIdx >= 0 {
                            featureArena[Int(updated.featIdx)].features.userMarginDelta += marginRaw
                        }
                    }
                }
            }

            let finalSegs = segs ?? Self.materializeSegments(node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes, scratch: &cache.edgeIdxScratch)
            let finalSurf = surface ?? (finalSegs.count == 1 ? finalSegs[0].text : Self.joinSegments(finalSegs))
            let finalFmt = formatted ?? formatter.applyPanguSpacing(finalSurf)
            if let userSnap, userSnap.hasForgotten, finalSegs.count > 1 {
                var pen = userSnap.forgottenPenalty(rawCode: rawCodeLower, text: finalFmt)
                if pen == 0.0 && finalFmt != finalSurf {
                    pen = userSnap.forgottenPenalty(rawCode: rawCodeLower, text: finalSurf)
                }
                if pen != 0.0 {
                    updated.score += pen
                    if trackFeatures && updated.featIdx >= 0 {
                        featureArena[Int(updated.featIdx)].fixedOffset += pen
                    }
                }
            }
            endRecords.append(
                MaterializedEndPath(
                    node: updated,
                    segments: finalSegs,
                    surfaceText: finalSurf,
                    formattedText: finalFmt,
                    cacheBonus: updatedCacheBonus,
                    fullMargin: updatedFullUserMargin
                )
            )
        }

        endRecords.sort {
            if $0.node.score != $1.node.score { return $0.node.score > $1.node.score }
            return $0.surfaceText < $1.surfaceText
        }

        var seen: Set<String> = []
        var candidates: [DecodedCandidateWithFeatures] = []
        candidates.reserveCapacity(min(topK, endRecords.count))
        for rec in endRecords {
            let formatted = rec.formattedText
            if seen.insert(formatted).inserted {
                let segs = rec.segments
                let node = rec.node
                let resolvedUserMargin: Double?
                if !hasExactMarginStats {
                    resolvedUserMargin = nil
                } else if !hasActiveUserMargins {
                    resolvedUserMargin = 0.0
                } else if segs.count <= 1 {
                    resolvedUserMargin = node.segmentUserMargin
                } else {
                    resolvedUserMargin = (rec.fullMargin != 0.0) ? rec.fullMargin : node.segmentUserMargin
                }
                let stats = CandidateLatticeStats(
                    hasGramStats: hasGramStats,
                    cnTransitions: Int(node.gramTransitions),
                    cnUnmatched: Int(node.gramUnmatched),
                    cnBonusSum: node.gramBonusSum,
                    classBonus: needsClassFinish ? node.classBonus : nil,
                    cacheBonus: hasExactCacheStats ? (hasActiveTopicCache ? rec.cacheBonus : 0.0) : nil,
                    userContextMargin: resolvedUserMargin
                )
                let cand = Candidate(
                    text: formatted,
                    rawCode: rawCode,
                    score: node.score,
                    source: .l1Lexicon,
                    segments: segs,
                    fuzzyPenalty: node.fuzzyPenalty,
                    latticeStats: stats
                )
                let featEntry = (trackFeatures && node.featIdx >= 0)
                    ? featureArena[Int(node.featIdx)]
                    : FeatureEntry(features: LatticeFeatureVector(segmentPenalty: 0.0), fixedOffset: 0.0)
                candidates.append(
                    DecodedCandidateWithFeatures(
                        candidate: cand,
                        features: featEntry.features,
                        fixedOffset: featEntry.fixedOffset
                    )
                )
                if candidates.count >= topK { break }
            }
        }

        if seen.insert(rawCode).inserted && candidates.count < topK {
            let fallback = Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -999.0,
                source: .l1Lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)]
            )
            candidates.append(
                DecodedCandidateWithFeatures(
                    candidate: fallback,
                    features: LatticeFeatureVector(segmentPenalty: 0.0),
                    fixedOffset: -999.0
                )
            )
        }
        return candidates
    }

    // MARK: - Zero-Recursion Prefix Interleaving

    /// Interleave prefix (partial-span) candidates after the top full-span decodes by reading
    /// already-computed `dp[len]` directly from `IncrementalLatticeCache` (zero recursive `decode()`).
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext = TypingContext(),
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        let rawBytes = Array(rawCode.utf8)
        let n = rawBytes.count
        guard n >= 3, limit > 1, rawBytes.allSatisfy({ $0 < 0x80 }) else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        struct PrefixKey: Hashable {
            let len: Int
            let text: String
        }

        let realFull = fullSpanCandidates.filter { !($0.text == rawCode && $0.score <= -900.0) }
        let rawFallback = fullSpanCandidates.first { $0.text == rawCode && $0.score <= -900.0 }

        var prefixCandidates: [Candidate] = []
        prefixCandidates.reserveCapacity(min(limit + 8, 24))
        var seenPrefix: Set<PrefixKey> = []
        let headFullTexts = Set(realFull.prefix(n >= 5 ? 2 : 10).map(\.text))

        func appendPrefix(_ cand: Candidate) {
            guard cand.consumedCodeLength > 0, cand.consumedCodeLength < n else { return }
            guard seenPrefix.insert(PrefixKey(len: cand.consumedCodeLength, text: cand.text)).inserted else { return }
            if headFullTexts.contains(cand.text) { return }
            prefixCandidates.append(cand)
        }

        // 1. Leading English/tech token from Top-1 full-span decode
        if let firstSeg = realFull.first?.segments.first,
           firstSeg.isEnglish,
           firstSeg.rawSlice.count >= 2,
           firstSeg.rawSlice.count < n {
            appendPrefix(
                Candidate(
                    text: firstSeg.text,
                    rawCode: rawCode,
                    score: -10.0,
                    source: .l1Lexicon,
                    segments: [firstSeg],
                    consumedCodeLength: firstSeg.rawSlice.count
                )
            )
        }

        // Batch all prefix cache reads & compositional dp[len] extraction under ONE lock acquisition.
        let maxPrefixLen = (n >= 5) ? min((n - 1) - ((n - 1) % 2), 8) : 0
        var validMultiLens: [Int] = []
        if maxPrefixLen >= 4 {
            var len = maxPrefixLen
            while len >= 4 {
                var hasUpper = false
                for k in 0..<len where rawBytes[k] >= 65 && rawBytes[k] <= 90 {
                    hasUpper = true; break
                }
                if !hasUpper && isAllValidShuangpinPairs(bytes: rawBytes, start: 0, end: len) {
                    validMultiLens.append(len)
                }
                len -= 2
            }
        }
        let hasFirstPair = scheme.isValidExactLowerPair(rawBytes[0], rawBytes[1])
        let leadingFullCount = (n <= 4) ? min(realFull.count, 8) : min(realFull.count, 2)
        let neededPrefixBudget = max(0, limit - leadingFullCount)
        let singleCharLimit = min(max(neededPrefixBudget + headFullTexts.count + 2, 12), max(limit, 30))

        let userSnap = (mmapLexicon != nil) ? userMemory?.snapshot() : nil
        func fetchPrefixChinese(len: Int, neededLimit: Int) -> [LexiconEntry] {
            if let mmapLexicon {
                let checkUser = userSnap?.mayHaveUserCode(length: len) ?? false
                let fetchLim = checkUser ? max(neededLimit, 12) : neededLimit
                var base: [LexiconEntry] = []
                base.reserveCapacity(min(fetchLim, 16))
                rawBytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.forEachChinese(lowerBytes: buf, start: 0, end: len, limit: fetchLim) { hit in
                        base.append(mmapLexicon.entry(from: hit))
                    }
                }
                if checkUser, let userSnap {
                    let slice = String(decoding: rawBytes[0..<len], as: UTF8.self).lowercased()
                    return userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: neededLimit)
                }
                return base
            }
            let slice = String(decoding: rawBytes[0..<len], as: UTF8.self)
            return lexicon?.lookupChinese(spCode: slice, limit: neededLimit) ?? []
        }

        var exactByLen: [Int: [LexiconEntry]] = [:]
        var singleChars: [LexiconEntry] = []
        var needCompositionalCheckLens: [Int] = []
        var cachedCompositional: [Int: (text: String, score: Double, segments: [DecodedSegment])] = [:]
        var cacheMatchesFullInput = false

        let readCache: (inout IncrementalLatticeCache) -> Void = { c in
            let matchesPrefix = { (len: Int, cachedBytes: [UInt8]) -> Bool in
                guard cachedBytes.count >= len else { return false }
                for k in 0..<len where cachedBytes[k] != rawBytes[k] { return false }
                return true
            }
            if c.isValid {
                for len in validMultiLens {
                    let perLenCap = (len == 4) ? 3 : 2
                    if matchesPrefix(len, c.rawBytes), let hit = c.prefixLookupCache[len], hit.limit >= perLenCap {
                        exactByLen[len] = hit.entries.count > perLenCap ? Array(hit.entries.prefix(perLenCap)) : hit.entries
                    }
                }
                if hasFirstPair && matchesPrefix(2, c.rawBytes), let hit = c.prefixLookupCache[2], hit.limit >= singleCharLimit {
                    singleChars = hit.entries.count > singleCharLimit ? Array(hit.entries.prefix(singleCharLimit)) : hit.entries
                }
            }
            cacheMatchesFullInput = c.isValid
                && c.rawBytes == rawBytes
                && c.precedingText == context.precedingText
                && c.appPrior == context.appPrior
                && c.workspaceTier2Tokens == context.workspaceTier2Tokens
                && c.pureDpRanges.count >= n
        }

        #if canImport(os)
        cacheLock.withLock { readCache(&$0) }
        #else
        cacheLock.lock(); readCache(&_cache); cacheLock.unlock()
        #endif

        var newlyFetched: [(len: Int, limit: Int, entries: [LexiconEntry])] = []
        for len in validMultiLens {
            let entries: [LexiconEntry]
            if let hit = exactByLen[len] {
                entries = hit
            } else {
                let perLenCap = (len == 4) ? 3 : 2
                entries = fetchPrefixChinese(len: len, neededLimit: perLenCap)
                exactByLen[len] = entries
                newlyFetched.append((len, perLenCap, entries))
            }
            if len <= 6 && entries.isEmpty {
                needCompositionalCheckLens.append(len)
            }
        }
        if hasFirstPair && singleChars.isEmpty {
            singleChars = fetchPrefixChinese(len: 2, neededLimit: singleCharLimit)
            newlyFetched.append((2, singleCharLimit, singleChars))
        }

        if !needCompositionalCheckLens.isEmpty && !cacheMatchesFullInput {
            _ = decode(rawCode: rawCode, context: context, topK: max(limit, 10))
            cacheMatchesFullInput = true
        }

        if !newlyFetched.isEmpty || !needCompositionalCheckLens.isEmpty {
            let updateAndExtract = { (c: inout IncrementalLatticeCache) in
                if c.isValid {
                    for item in newlyFetched where c.rawBytes.count >= item.len {
                        var ok = true
                        for k in 0..<item.len where c.rawBytes[k] != rawBytes[k] { ok = false; break }
                        if ok { c.prefixLookupCache[item.len] = (limit: item.limit, entries: item.entries) }
                    }
                }
                if !needCompositionalCheckLens.isEmpty && c.isValid && c.rawBytes == rawBytes && c.pureDpRanges.count >= n {
                    for targetLen in needCompositionalCheckLens where targetLen < c.pureDpRanges.count {
                        let range = c.pureDpRanges[targetLen]
                        guard let firstIdx = range.first else { continue }
                        let bestNode = c.nodeArena[firstIdx]
                        let segs = Self.materializeSegments(node: bestNode, nodeArena: c.nodeArena, edgeArena: c.edgeArena, rawBytes: rawBytes)
                        let text = self.formatter.applyPanguSpacing(Self.joinSegments(segs))
                        cachedCompositional[targetLen] = (text, bestNode.score, segs)
                    }
                }
            }
            #if canImport(os)
            cacheLock.withLock { updateAndExtract(&$0) }
            #else
            cacheLock.lock(); updateAndExtract(&_cache); cacheLock.unlock()
            #endif
        }

        var multiCharPrefixCount = 0
        for len in validMultiLens where multiCharPrefixCount < 6 {
            if let exact = exactByLen[len] {
                let perLenCap = (len == 4) ? 3 : 2
                let slice = String(decoding: rawBytes[0..<len], as: UTF8.self)
                var addedAtThisLen = 0
                for entry in exact where addedAtThisLen < perLenCap && multiCharPrefixCount < 6 {
                    let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false)
                    let beforeCount = prefixCandidates.count
                    appendPrefix(
                        Candidate(
                            text: entry.text,
                            rawCode: rawCode,
                            score: entry.score,
                            source: .l1Lexicon,
                            segments: [seg],
                            consumedCodeLength: len
                        )
                    )
                    if prefixCandidates.count > beforeCount {
                        addedAtThisLen += 1
                        multiCharPrefixCount += 1
                    }
                }
                if len <= 6 && addedAtThisLen == 0 && multiCharPrefixCount < 6,
                   let bestPrefix = cachedCompositional[len],
                   bestPrefix.text != slice {
                    let beforeCount = prefixCandidates.count
                    appendPrefix(
                        Candidate(
                            text: bestPrefix.text,
                            rawCode: rawCode,
                            score: bestPrefix.score,
                            source: .l1Lexicon,
                            segments: bestPrefix.segments,
                            consumedCodeLength: len
                        )
                    )
                    if prefixCandidates.count > beforeCount {
                        multiCharPrefixCount += 1
                    }
                }
            }
        }

        // 3. First-syllable single-character candidates (`rawBytes[0..<2]`)
        if hasFirstPair {
            let firstPair = String(decoding: rawBytes[0..<2], as: UTF8.self)
            for entry in singleChars {
                if prefixCandidates.count >= neededPrefixBudget + 2 { break }
                if headFullTexts.contains(entry.text) { continue }
                let seg = DecodedSegment(rawSlice: firstPair, text: entry.text, isEnglish: false)
                prefixCandidates.append(
                    Candidate(
                        text: entry.text,
                        rawCode: rawCode,
                        score: entry.score,
                        source: .l1Lexicon,
                        segments: [seg],
                        consumedCodeLength: 2
                    )
                )
            }
        }

        guard !prefixCandidates.isEmpty else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Items 2+ are already strictly ordered by descending `consumedCodeLength` (`8 -> 6 -> 4 -> 2`);
        // only item 0 (optional leading English segment) may need insertion into its sorted slot.
        if prefixCandidates.count > 1 && prefixCandidates[0].consumedCodeLength < prefixCandidates[1].consumedCodeLength {
            let firstEn = prefixCandidates.removeFirst()
            var insertIdx = 0
            while insertIdx < prefixCandidates.count && prefixCandidates[insertIdx].consumedCodeLength >= firstEn.consumedCodeLength {
                insertIdx += 1
            }
            prefixCandidates.insert(firstEn, at: insertIdx)
        }

        var combined: [Candidate] = []
        combined.reserveCapacity(limit)

        for cand in realFull.prefix(leadingFullCount) {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        for cand in prefixCandidates {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        if combined.count < limit && prefixCandidates.isEmpty, let rawFallback {
            combined.append(rawFallback)
        }
        return combined
    }

    // MARK: - Arena Extend & Materialization

    private static let fnvOffsetBasis: UInt64 = 14_695_981_039_346_656_037
    private static let fnvPrime: UInt64 = 1_099_511_628_211

    @inline(__always)
    private static func isASCIIDigit(_ b: UInt8) -> Bool { b >= 48 && b <= 57 }

    @inline(__always)
    private static func isASCIIUpper(_ b: UInt8) -> Bool { b >= 65 && b <= 90 }

    @inline(__always)
    private static func isAllASCIILower(_ bytes: [UInt8], start: Int, end: Int) -> Bool {
        for k in start..<end {
            let b = bytes[k]
            if b < 97 || b > 122 { return false }
        }
        return true
    }

    @inline(__always)
    private static func containsASCIIDigit(_ bytes: [UInt8], start: Int, end: Int) -> Bool {
        for k in start..<end {
            if bytes[k] >= 48 && bytes[k] <= 57 { return true }
        }
        return false
    }

    @inline(__always)
    private static func isEdgeWordLike(_ text: String) -> Bool {
        if text.count >= 2 { return true }
        for b in text.utf8 {
            if b < 48 || b > 57 { return false }
        }
        return !text.isEmpty
    }

    private func extendArena(
        cache: inout IncrementalLatticeCache,
        prevRange: Range<Int>,
        into nextBucket: inout [LatticeNode],
        env: DecodePassEnv,
        rawStart: Int,
        rawLen: Int,
        text: String,
        isEnglish: Bool,
        isProperNoun: Bool,
        edgeScore: Double,
        isRear: Bool = false,
        encodedWord: RimeGramLM.EncodedWord? = nil,
        edgeFuzzyPenalty: Double = 0.0,
        knownAllCJK: Bool = false,
        isMultiSyllableInput: Bool = false,
        edgeFeatures: LatticeFeatureVector? = nil,
        edgeFixedOffset: Double = 0.0,
        featureArena: inout ContiguousArray<FeatureEntry>
    ) {
        guard !prevRange.isEmpty else { return }

        let context = env.context
        let rawBytes = env.rawBytes
        let lowerBytes = env.lowerBytes
        let beamWidth = env.beamWidth
        let effectiveGramWeight = env.effectiveGramWeight
        let precedingClassSummary = env.precedingClassSummary
        let prevTrailingCJK2 = env.prevTrailingCJK2
        let activeMarginCodes = env.activeMarginCodes
        let userSnap = env.userSnap
        let hasPrevTechSignal = env.hasPrevTechSignal

        let isEnglishHeavyPrior = (context.appPrior == .englishHeavy)
        let switchPenalty: Double = isEnglishHeavyPrior
            ? latticeWeights.crossLangSwitchEnHeavyPenalty
            : latticeWeights.crossLangSwitchPenalty
        let enContinuityBonus: Double = latticeWeights.englishContinuityBonus
        let gramOverrideDelta = effectiveGramWeight - latticeWeights.rimeGramWeight
        let lmCenter: Double = gramLM?.config.recommendedCenter ?? 8.5
        let lmMaxBonus: Double = 1.8
        let lmMinPenalty: Double = -5.5

        let isShortTechEnSeg: Bool
        if isEnglish && rawLen == 2 && !(rawBytes[rawStart] >= 65 && rawBytes[rawStart] <= 90) && !(rawBytes[rawStart + 1] >= 65 && rawBytes[rawStart + 1] <= 90) {
            let lower2 = String(decoding: lowerBytes[rawStart..<(rawStart + 2)], as: UTF8.self)
            isShortTechEnSeg = Self.highConflictShortTokens.contains(lower2)
        } else {
            isShortTechEnSeg = false
        }
        let isSingleCnEdge = !isEnglish && (rawLen == 2 || (rawLen == 1 && isRear))
        let isTrailingCnParticle = isSingleCnEdge
            && text.count == 1
            && Self.trailingChineseParticlesAfterEnglish.contains(text)
        let isPostEnglishSyntaxCue = isSingleCnEdge
            && text.count == 1
            && (text == "写" || text == "做" || text == "跑"
                || text == "层" || text == "里" || text == "上" || text == "中")
        let needsPriorLongEnCheck = isShortTechEnSeg || isTrailingCnParticle || isPostEnglishSyntaxCue

        var checkUserMargin = false
        if let userSnap, userSnap.mayHaveMarginCode(length: rawLen), latticeWeights.userMarginWeight != 0.0 {
            let edgeRawLower = String(decoding: lowerBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
            checkUserMargin = activeMarginCodes.contains(edgeRawLower)
        }

        let isWordLike = isEnglish ? Self.isEdgeWordLike(text) : false
        let isAllCJK = !isEnglish && (knownAllCJK || text.allSatisfy(MixedTextFormatter.isCJK))
        let cjkResetCtx: UInt64
        if isEnglish || isAllCJK {
            cjkResetCtx = 0
        } else {
            let cjkSuffix = Self.trailingCJK(of: text, maxCount: 4)
            cjkResetCtx = cjkSuffix.isEmpty ? 0 : RimeGramLM.EncodedContext(text: cjkSuffix, maxScalars: 4).packed
        }
        let allowRear: Bool
        if let encodedWord {
            allowRear = isRear && (
                encodedWord.fullScalarCount >= 2
                    || text == "了" || text == "吧"
                    || text == "吗" || text == "呢" || text == "啊"
            )
        } else {
            allowRear = false
        }

        let edgeIdx = Int32(cache.edgeArena.count)
        cache.edgeArena.append(
            LatticeEdge(
                rawStart: UInt16(rawStart),
                rawLen: UInt16(rawLen),
                text: text,
                isEnglish: isEnglish,
                isProperNoun: isProperNoun
            )
        )

        let maxPrevCount = min(prevRange.count, beamWidth)
        let prevEnd = prevRange.lowerBound + maxPrevCount
        let isLongEnEdge = isEnglish && text.count >= 3
        let isRawLenGe3 = rawLen >= 3

        var newFlags: UInt8 = LatticeNode.flagHasSeg
        if isEnglish { newFlags |= LatticeNode.flagLastIsEnglish | LatticeNode.flagHasEnglish }
        if isWordLike { newFlags |= LatticeNode.flagLastWordLike }
        if isRawLenGe3 { newFlags |= LatticeNode.flagLastRawGe3 }
        if edgeFuzzyPenalty > 0.0 { newFlags |= LatticeNode.flagLastFuzzy }

        var lazyEncodedCharWord: RimeGramLM.EncodedWord? = nil
        var computedCharWord = false
        // 4-slot register-only cache for `prev.lmCtx` -> `(rawBonus, lmDelta)` deduplicating both word & char `.gram` queries
        var ctxK0: UInt64 = 0, ctxR0: Double = 0.0, ctxD0: Double = 0.0
        var ctxK1: UInt64 = 0, ctxR1: Double = 0.0, ctxD1: Double = 0.0
        var ctxK2: UInt64 = 0, ctxR2: Double = 0.0, ctxD2: Double = 0.0
        var ctxK3: UInt64 = 0, ctxR3: Double = 0.0, ctxD3: Double = 0.0
        var ctxWriteSlot = 0
        var lastBridgedCtx: UInt64 = 0, lastBridgedBonus: Double = 0.0
        var cachedRearVal: Double = -1.0

        for prevIdx in prevRange.lowerBound..<prevEnd {
            let prev = cache.nodeArena[prevIdx]
            var transition = 0.0
            var nextFixedOffset = edgeFixedOffset
            var nextFeatIdx: Int32 = -1
            var nextFeat: LatticeFeatureVector? = nil
            if edgeFeatures != nil && prev.featIdx >= 0 {
                let prevEntry = featureArena[Int(prev.featIdx)]
                var f = prevEntry.features
                f.add(edgeFeatures!)
                nextFeat = f
                nextFixedOffset += prevEntry.fixedOffset
            }

            if prev.hasSegments {
                if prev.lastIsEnglish != isEnglish {
                    transition = switchPenalty
                    if nextFeat != nil {
                        if isEnglishHeavyPrior {
                            nextFeat!.crossLangSwitchEnHeavyPenalty += 1.0
                        } else {
                            nextFeat!.crossLangSwitchPenalty += 1.0
                        }
                    }
                } else if prev.lastIsEnglish && isEnglish
                            && prev.lastRawLenGe3 && isRawLenGe3
                            && edgeFuzzyPenalty == 0.0 && !prev.lastSegmentWasFuzzy {
                    let longEnBonus = rawLen >= 4 ? 6.2 : 0.0
                    transition = enContinuityBonus + longEnBonus
                    if nextFeat != nil {
                        nextFeat!.englishContinuityBonus += 1.0
                        nextFixedOffset += longEnBonus
                    }
                }
            }

            if needsPriorLongEnCheck {
                let hasPriorLongEnInPath = prev.hasPriorLongEnInPath
                if isShortTechEnSeg && hasPriorLongEnInPath {
                    transition += latticeWeights.shortEnInLongEnPathBonus
                    if nextFeat != nil {
                        nextFeat!.shortEnInLongEnPathBonus += 1.0
                    }
                }
                if isTrailingCnParticle && prev.hasSegments && prev.lastIsEnglish
                    && (hasPriorLongEnInPath || hasPrevTechSignal || context.appPrior == .englishHeavy) {
                    transition += latticeWeights.particleAfterEnglishRelief
                    if nextFeat != nil {
                        nextFeat!.particleAfterEnglishRelief += 1.0
                    }
                }
                if isPostEnglishSyntaxCue && prev.hasSegments && prev.lastIsEnglish {
                    let lastEdge = cache.edgeArena[Int(prev.edgeIdx)]
                    let prevBeforeEnText: String? = {
                        if prev.parentIdx >= 0 {
                            let gp = cache.nodeArena[Int(prev.parentIdx)]
                            if gp.edgeIdx >= 0 {
                                let gpEdge = cache.edgeArena[Int(gp.edgeIdx)]
                                return gpEdge.isEnglish ? nil : gpEdge.text
                            }
                        }
                        return prevTrailingCJK2.isEmpty ? nil : prevTrailingCJK2
                    }()
                    if let leftCN = prevBeforeEnText {
                        if leftCN.hasSuffix("用") && (text == "写" || text == "做" || text == "跑") {
                            transition += 2.8
                            nextFixedOffset += 2.8
                        } else if leftCN.hasSuffix("在") && (text == "里" || text == "上" || text == "中") {
                            transition += 3.6
                            nextFixedOffset += 3.6
                        }
                    }
                    if text == "层" && (lastEdge.isProperNoun || lastEdge.text.count >= 2) {
                        transition += 1.6
                        nextFixedOffset += 1.6
                    }
                }
            }

            var nextLmCtx: UInt64 = 0
            var nextBridgedCnCtx: UInt64 = 0
            var nextGramTransitions = prev.gramTransitions
            var nextGramUnmatched = prev.gramUnmatched
            var nextGramBonusSum = prev.gramBonusSum
            if isEnglish {
                // Bridged-EN: retain decayed left Chinese context across English segments (zero alloc)
                nextBridgedCnCtx = (prev.lmCtx != 0) ? prev.lmCtx : prev.bridgedCnCtx
            } else {
                if let gramLM, let encodedWord, effectiveGramWeight > 0 {
                    if prev.lmCtx != 0 {
                        let pCtx = prev.lmCtx
                        let rawBonus: Double
                        let lmDelta: Double
                        if prev.hasSegments && pCtx == ctxK0 {
                            rawBonus = ctxR0; lmDelta = ctxD0
                        } else if prev.hasSegments && pCtx == ctxK1 {
                            rawBonus = ctxR1; lmDelta = ctxD1
                        } else if prev.hasSegments && pCtx == ctxK2 {
                            rawBonus = ctxR2; lmDelta = ctxD2
                        } else if prev.hasSegments && pCtx == ctxK3 {
                            rawBonus = ctxR3; lmDelta = ctxD3
                        } else {
                            rawBonus = gramLM.collocationBonus(
                                context: RimeGramLM.EncodedContext(packed: pCtx),
                                word: encodedWord,
                                isRear: allowRear
                            )
                            if rawBonus > 0 {
                                lmDelta = max(lmMinPenalty, min(lmMaxBonus, rawBonus - lmCenter))
                            } else if prev.hasSegments, let charGramLM, charGramWeight > 0 {
                                let encChar: RimeGramLM.EncodedWord
                                if encodedWord.fullScalarCount <= 3 {
                                    encChar = encodedWord
                                } else {
                                    if !computedCharWord {
                                        lazyEncodedCharWord = charGramLM.preencodeWord(text)
                                        computedCharWord = true
                                    }
                                    encChar = lazyEncodedCharWord!
                                }
                                let charRaw = charGramLM.collocationBonus(
                                    context: RimeGramLM.EncodedContext(packed: pCtx),
                                    word: encChar,
                                    isRear: false
                                )
                                if charRaw > 0 {
                                    let relief = max(0.0, min(3.0, (charRaw - 6.0) * charGramWeight))
                                    lmDelta = min(-1.5, lmMinPenalty + relief)
                                } else {
                                    lmDelta = lmMinPenalty
                                }
                            } else {
                                lmDelta = lmMinPenalty
                            }
                            if prev.hasSegments {
                                switch ctxWriteSlot & 3 {
                                case 0: ctxK0 = pCtx; ctxR0 = rawBonus; ctxD0 = lmDelta
                                case 1: ctxK1 = pCtx; ctxR1 = rawBonus; ctxD1 = lmDelta
                                case 2: ctxK2 = pCtx; ctxR2 = rawBonus; ctxD2 = lmDelta
                                default: ctxK3 = pCtx; ctxR3 = rawBonus; ctxD3 = lmDelta
                                }
                                ctxWriteSlot &+= 1
                            }
                        }
                        if prev.hasSegments {
                            nextGramTransitions &+= 1
                            if rawBonus <= 0.0 {
                                nextGramUnmatched &+= 1
                            } else {
                                nextGramBonusSum += rawBonus
                            }
                        }
                        transition += lmDelta * effectiveGramWeight
                        if nextFeat != nil {
                            nextFeat!.rimeGramDelta += lmDelta
                            if gramOverrideDelta != 0.0 {
                                nextFixedOffset += lmDelta * gramOverrideDelta
                            }
                        }
                    } else if prev.bridgedCnCtx != 0 {
                        // Bridged-EN: query decayed CN -> (EN) -> CN collocation (bonus only, no miss penalty)
                        let bCtx = prev.bridgedCnCtx
                        let rawBonus: Double
                        if bCtx == lastBridgedCtx {
                            rawBonus = lastBridgedBonus
                        } else {
                            let queried = gramLM.collocationBonus(
                                context: RimeGramLM.EncodedContext(packed: bCtx),
                                word: encodedWord,
                                isRear: allowRear
                            )
                            lastBridgedCtx = bCtx
                            lastBridgedBonus = queried
                            rawBonus = queried
                        }
                        if rawBonus > 0.0 {
                            let bridgedDecay = 0.45
                            let bridgedDelta = max(0.0, min(lmMaxBonus, rawBonus - (lmCenter - 2.0))) * bridgedDecay
                            if bridgedDelta > 0.0 {
                                if prev.hasSegments {
                                    nextGramBonusSum += rawBonus * bridgedDecay
                                }
                                transition += bridgedDelta * effectiveGramWeight
                                if nextFeat != nil {
                                    nextFeat!.rimeGramDelta += bridgedDelta
                                    if gramOverrideDelta != 0.0 {
                                        nextFixedOffset += bridgedDelta * gramOverrideDelta
                                    }
                                }
                            }
                        }
                        if isRear {
                            if cachedRearVal < 0.0 { cachedRearVal = gramLM.rearBonus(word: encodedWord) }
                            if cachedRearVal > 0 {
                                let rearDelta = max(-2.0, min(lmMaxBonus, (cachedRearVal - 13.0) * 0.6))
                                transition += rearDelta * effectiveGramWeight
                                if nextFeat != nil {
                                    nextFeat!.rimeGramDelta += rearDelta
                                    if gramOverrideDelta != 0.0 {
                                        nextFixedOffset += rearDelta * gramOverrideDelta
                                    }
                                }
                            }
                        }
                    } else if isRear {
                        if cachedRearVal < 0.0 { cachedRearVal = gramLM.rearBonus(word: encodedWord) }
                        if cachedRearVal > 0 {
                            let rearDelta = max(-2.0, min(lmMaxBonus, (cachedRearVal - 13.0) * 0.6))
                            transition += rearDelta * effectiveGramWeight
                            if nextFeat != nil {
                                nextFeat!.rimeGramDelta += rearDelta
                                if gramOverrideDelta != 0.0 {
                                    nextFixedOffset += rearDelta * gramOverrideDelta
                                }
                            }
                        }
                    }
                    if isAllCJK {
                        nextLmCtx = RimeGramLM.EncodedContext(packed: prev.lmCtx).appending(text, maxScalars: 4).packed
                    } else {
                        nextLmCtx = cjkResetCtx
                    }
                }
            }

            var nextClassBonus = prev.classBonus
            if isShortTechEnSeg, let classLM, let summary = precedingClassSummary, latticeWeights.classLMWeight != 0.0 {
                var segs = prev.hasSegments
                    ? Self.materializeSegments(node: prev, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes)
                    : []
                let slice = String(decoding: rawBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
                segs.append(DecodedSegment(rawSlice: slice, text: text, isEnglish: isEnglish, isProperNoun: isProperNoun))
                nextClassBonus = classLM.crossBoundaryBonus(precedingSummary: summary, segments: segs)
                let classStepDelta = nextClassBonus - prev.classBonus
                transition += classStepDelta * latticeWeights.classLMWeight
                if nextFeat != nil {
                    nextFeat!.classLMDelta += classStepDelta
                }
            }

            var nextSegmentUserMargin = prev.segmentUserMargin
            if checkUserMargin, let userSnap {
                let segPrevText: String
                if !prev.hasSegments {
                    segPrevText = context.precedingText
                } else {
                    let prevSegs = Self.materializeSegments(node: prev, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes)
                    segPrevText = context.precedingText + Self.joinSegments(prevSegs)
                }
                let requireBigramOnly = isMultiSyllableInput && !isEnglish && rawLen <= 2
                let edgeRaw = String(decoding: rawBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
                let margin = userSnap.contextMarginBonus(
                    rawCode: edgeRaw,
                    text: text,
                    precedingText: segPrevText,
                    appPrior: context.appPrior,
                    bigramOnly: requireBigramOnly
                )
                nextSegmentUserMargin += margin
                transition += margin * latticeWeights.userMarginWeight
                if nextFeat != nil {
                    nextFeat!.userMarginDelta += margin
                }
            }

            var h = prev.surfaceHash
            if prev.hasSegments && prev.lastIsEnglish && isEnglish && prev.lastWordLike && isWordLike {
                h ^= 0x20
                h &*= Self.fnvPrime
            }
            for b in text.utf8 {
                h ^= UInt64(b)
                h &*= Self.fnvPrime
            }

            var nodeFlags = newFlags
            if prev.hasEnglishSegment { nodeFlags |= LatticeNode.flagHasEnglish }
            if prev.hasPriorLongEnInPath || isLongEnEdge { nodeFlags |= LatticeNode.flagPriorLongEn }

            if let f = nextFeat {
                nextFeatIdx = Int32(featureArena.count)
                featureArena.append(FeatureEntry(features: f, fixedOffset: nextFixedOffset))
            }

            nextBucket.append(
                LatticeNode(
                    score: prev.score + edgeScore + transition,
                    lmCtx: nextLmCtx,
                    bridgedCnCtx: nextBridgedCnCtx,
                    surfaceHash: h,
                    parentIdx: Int32(prevIdx),
                    edgeIdx: edgeIdx,
                    fuzzyPenalty: prev.fuzzyPenalty + edgeFuzzyPenalty,
                    classBonus: nextClassBonus,
                    gramBonusSum: nextGramBonusSum,
                    segmentUserMargin: nextSegmentUserMargin,
                    gramTransitions: nextGramTransitions,
                    gramUnmatched: nextGramUnmatched,
                    flags: nodeFlags,
                    featIdx: nextFeatIdx
                )
            )
        }

        if nextBucket.count > beamWidth * 4 {
            pruneBucket(&nextBucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
        }
    }

    private func pruneBucket(_ bucket: inout [LatticeNode], maxCount: Int, seenScratch: inout [UInt64]) {
        bucket.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.surfaceHash != $1.surfaceHash { return $0.surfaceHash < $1.surfaceHash }
            if $0.parentIdx != $1.parentIdx { return $0.parentIdx < $1.parentIdx }
            return $0.edgeIdx < $1.edgeIdx
        }
        if enableBeamDeduplication {
            if maxCount <= 24 {
                seenScratch.removeAll(keepingCapacity: true)
                var writeIdx = 0
                for readIdx in 0..<bucket.count {
                    let h = bucket[readIdx].surfaceHash
                    var dup = false
                    for s in seenScratch where s == h { dup = true; break }
                    if !dup {
                        seenScratch.append(h)
                        if writeIdx != readIdx { bucket[writeIdx] = bucket[readIdx] }
                        writeIdx += 1
                        if writeIdx >= maxCount { break }
                    }
                }
                if bucket.count > writeIdx {
                    bucket.removeLast(bucket.count - writeIdx)
                }
            } else {
                var seen: Set<UInt64> = []
                seen.reserveCapacity(min(bucket.count, maxCount))
                var writeIdx = 0
                for readIdx in 0..<bucket.count {
                    if seen.insert(bucket[readIdx].surfaceHash).inserted {
                        if writeIdx != readIdx { bucket[writeIdx] = bucket[readIdx] }
                        writeIdx += 1
                        if writeIdx >= maxCount { break }
                    }
                }
                if bucket.count > writeIdx {
                    bucket.removeLast(bucket.count - writeIdx)
                }
            }
        } else if bucket.count > maxCount {
            bucket.removeLast(bucket.count - maxCount)
        }
    }

    private static func materializeSegments(
        node: LatticeNode,
        nodeArena: ContiguousArray<LatticeNode>,
        edgeArena: ContiguousArray<LatticeEdge>,
        rawBytes: [UInt8]
    ) -> [DecodedSegment] {
        var scratch: [Int32] = []
        scratch.reserveCapacity(10)
        return materializeSegments(node: node, nodeArena: nodeArena, edgeArena: edgeArena, rawBytes: rawBytes, scratch: &scratch)
    }

    private static func materializeSegments(
        node: LatticeNode,
        nodeArena: ContiguousArray<LatticeNode>,
        edgeArena: ContiguousArray<LatticeEdge>,
        rawBytes: [UInt8],
        scratch edgeIndices: inout [Int32]
    ) -> [DecodedSegment] {
        guard node.edgeIdx >= 0 else { return [] }
        edgeIndices.removeAll(keepingCapacity: true)
        var curEdge = node.edgeIdx
        var curParent = node.parentIdx
        while curEdge >= 0 {
            edgeIndices.append(curEdge)
            if curParent < 0 { break }
            let p = nodeArena[Int(curParent)]
            curEdge = p.edgeIdx
            curParent = p.parentIdx
        }
        var segs: [DecodedSegment] = []
        segs.reserveCapacity(edgeIndices.count)
        for idx in edgeIndices.reversed() {
            let e = edgeArena[Int(idx)]
            let start = Int(e.rawStart)
            let end = start + Int(e.rawLen)
            let slice = String(decoding: rawBytes[start..<end], as: UTF8.self)
            segs.append(DecodedSegment(rawSlice: slice, text: e.text, isEnglish: e.isEnglish, isProperNoun: e.isProperNoun))
        }
        return segs
    }

    /// Join adjacent segments, inserting a space between two distinct English/numeric tokens.
    private static func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        out.reserveCapacity(segments.count * 6)
        var prev: DecodedSegment?
        for seg in segments {
            if let p = prev, p.isEnglish && seg.isEnglish {
                let pWordLike = p.text.count >= 2 || p.text.allSatisfy({ $0.isASCII && $0.isNumber })
                let sWordLike = seg.text.count >= 2 || seg.text.allSatisfy({ $0.isASCII && $0.isNumber })
                if pWordLike && sWordLike {
                    out.append(" ")
                }
            }
            out.append(seg.text)
            prev = seg
        }
        return out
    }

    // MARK: - Byte-Level Validation & Heuristics (Zero String Allocation)

    @inline(__always)
    private func isAllValidShuangpinPairs(bytes: [UInt8], start: Int, end: Int) -> Bool {
        let len = end - start
        guard len > 0 && (len & 1) == 0 else { return false }
        var idx = start
        while idx < end {
            if !scheme.isValidPairASCII(bytes[idx], bytes[idx + 1]) {
                return false
            }
            idx += 2
        }
        return true
    }

    private func isInsideValidShuangpinRun(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool) -> Bool {
        let sliceLen = end - start
        if sliceLen >= 6 {
            let evenLen = sliceLen - (sliceLen & 1)
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: start + evenLen) {
                return true
            }
        } else if sliceLen == 5 && end + 1 <= bytes.count {
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: end + 1) {
                if hasChinese(start, start + 4) {
                    return true
                }
            }
        }
        return false
    }

    private func canSplitIntoChinesePrefixAndExactEnglish(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool, hasEnglish: (Int, Int) -> Bool) -> Bool {
        let len = end - start
        guard len >= 5 else { return false }
        var cnLen = 2
        while cnLen <= len - 2 {
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: start + cnLen) {
                if hasChinese(start, start + cnLen) && hasEnglish(start + cnLen, end) {
                    return true
                }
            }
            cnLen += 2
        }
        return false
    }

    private func canSplitIntoExactEnglishPrefixAndChinese(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool, hasEnglish: (Int, Int) -> Bool) -> Bool {
        let len = end - start
        guard len >= 5 else { return false }
        var suffixCnLen = 2
        while suffixCnLen <= len - 2 {
            let split = end - suffixCnLen
            if isAllValidShuangpinPairs(bytes: bytes, start: split, end: end) {
                if hasChinese(split, end) && hasEnglish(start, split) {
                    return true
                }
            }
            suffixCnLen += 2
        }
        return false
    }

    private static let baPrepositionCueSuffixes: [String] = [
        "决定", "打算", "准备", "想要", "希望", "建议", "同意", "试图", "尝试", "愿意",
        "应该", "可以", "能够", "必须", "需要", "不要", "不能", "不用", "不会", "最好",
        "干脆", "顺便", "顺手", "直接", "然后", "接着", "马上", "立刻", "能否", "怎么",
        "为什么", "帮我", "替我", "给我", "让我", "叫我",
    ]
    private static let baPrepositionSingleCharCues: Set<Character> = [
        "先", "再", "就", "要", "想", "请", "别", "帮", "给", "让", "去", "来",
        "我", "你", "他", "她", "它", "们", "也", "都", "又", "还", "只", "才",
        "一", "两", "三", "四", "五", "几", "这", "那", "每", "半", "大", "小",
    ]
    private static let baClauseBreakers: Set<Character> = [
        "，", "。", "！", "？", "；", "：", "、", "（", "）", "“", "”", "‘", "’",
        ",", ".", "!", "?", ";", ":", "(", ")", "[", "]", "{", "}", "\"", "'", "\n", "\r", "\t",
    ]

    private static func clauseFinalBaAdjustment(
        charText: String,
        rawInputLength: Int,
        precedingText: String,
        precedingInComposition: String
    ) -> Double {
        guard charText == "吧" || charText == "把" else { return 0.0 }

        if rawInputLength >= 4 && !precedingInComposition.isEmpty {
            return (charText == "吧") ? 1.1 : -0.6
        }

        let trimmed = precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = trimmed.last, !baClauseBreakers.contains(last) else {
            return (charText == "把") ? 0.8 : -0.8
        }
        if baPrepositionSingleCharCues.contains(last) {
            return 0.0
        }
        for cue in baPrepositionCueSuffixes where trimmed.hasSuffix(cue) {
            return 0.0
        }
        return (charText == "吧") ? 0.9 : -0.4
    }

    private func attachedEnglishNumericCandidate(
        bytes: [UInt8],
        start: Int,
        end: Int,
        lookupEnglish: (Int, Int, Int) -> [LexiconEntry]
    ) -> (text: String, score: Double, isProperNoun: Bool)? {
        let len = end - start
        guard len >= 3, len <= 20 else { return nil }
        let b0 = bytes[start]
        guard (b0 >= 65 && b0 <= 90) || (b0 >= 97 && b0 <= 122) else { return nil }

        var split = start
        while split < end {
            let b = bytes[split]
            if (b >= 65 && b <= 90) || (b >= 97 && b <= 122) {
                split += 1
            } else {
                break
            }
        }
        let alphaLen = split - start
        guard alphaLen >= 2 && split < end else { return nil }

        let suffixStart = (bytes[split] == 45) ? (split + 1) : split // '-'
        guard suffixStart < end else { return nil }
        var dotCount = 0
        var prevWasDot = true
        for k in suffixStart..<end {
            let b = bytes[k]
            if b == 46 { // '.'
                if prevWasDot || dotCount >= 2 { return nil }
                dotCount += 1
                prevWasDot = true
            } else if b >= 48 && b <= 57 {
                prevWasDot = false
            } else {
                return nil
            }
        }
        if prevWasDot { return nil }

        let alphaPrefix = String(decoding: bytes[start..<split], as: UTF8.self)
        let suffix = String(decoding: bytes[split..<end], as: UTF8.self)
        let entries = lookupEnglish(start, split, 6)
        guard let topEntry = entries.first else { return nil }

        let alphaLower = alphaPrefix.lowercased()
        let entry: LexiconEntry
        let baseCanonical: String
        if let exact = entries.first(where: { $0.text.lowercased() == alphaLower }) {
            entry = exact
            baseCanonical = exact.text
        } else if let cleanAlias = entries.first(where: { !$0.text.contains(where: \.isNumber) && !$0.text.contains(" ") }) {
            entry = cleanAlias
            baseCanonical = cleanAlias.text
        } else if let numberedAlias = entries.first(where: { $0.text.lowercased().hasPrefix(alphaLower) }) {
            entry = numberedAlias
            baseCanonical = String(numberedAlias.text.prefix(alphaPrefix.count))
        } else {
            return nil
        }

        var prefixHasUpper = false
        var prefixAllUpper = true
        for k in start..<split {
            if bytes[k] >= 65 && bytes[k] <= 90 { prefixHasUpper = true } else { prefixAllUpper = false }
        }
        if !prefixHasUpper && (alphaLen & 1) == 0 && isAllValidShuangpinPairs(bytes: bytes, start: start, end: split) {
            let isClearTechBrandOrVersion = entry.isProperNoun && (alphaLen >= 4 || dotCount >= 1)
            if !isClearTechBrandOrVersion {
                return nil
            }
        }

        let formattedPrefix: String
        if prefixAllUpper && alphaLen >= 2 {
            formattedPrefix = alphaPrefix
        } else if prefixHasUpper {
            formattedPrefix = alphaPrefix
        } else {
            formattedPrefix = baseCanonical
        }
        let baseScore = max(entry.score, topEntry.score)
        return (formattedPrefix + suffix, baseScore - 0.35, entry.isProperNoun || prefixHasUpper)
    }

    private func isCompactOOVTechToken(bytes: [UInt8], start: Int, end: Int) -> Bool {
        let len = end - start
        guard len > 0 else { return false }
        let first = bytes[start]
        if first >= 65 && first <= 90 {
            for k in start..<end {
                let b = bytes[k]
                let ok = (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95
                if !ok { return false }
            }
            return true
        }
        if len <= 6, (first >= 97 && first <= 122) {
            var hasDigit = false
            for k in start..<end {
                let b = bytes[k]
                if b == 46 || b == 45 { return false }
                if b >= 48 && b <= 57 {
                    hasDigit = true
                } else if !((b >= 65 && b <= 90) || (b >= 97 && b <= 122)) {
                    return false
                }
            }
            guard hasDigit else { return false }
            var runStart = -1
            for k in start..<end {
                let b = bytes[k]
                let isLetter = (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
                if isLetter {
                    if runStart < 0 { runStart = k }
                } else if runStart >= 0 {
                    if (k - runStart) >= 2 && isAllValidShuangpinPairs(bytes: bytes, start: runStart, end: k) {
                        return false
                    }
                    runStart = -1
                }
            }
            if runStart >= 0 && (end - runStart) >= 2 && isAllValidShuangpinPairs(bytes: bytes, start: runStart, end: end) {
                return false
            }
            return true
        }
        return false
    }

    private func isExplicitCamelOrAcronymRun(bytes: [UInt8], start: Int, end: Int, hasEnglish: (Int, Int) -> Bool) -> Bool {
        let len = end - start
        guard len >= 3, len <= 22, Self.isASCIIUpper(bytes[start]) else { return false }
        if start > 0 && Self.isASCIIUpper(bytes[start - 1]) { return false }
        var upperCount = 0
        var digitCount = 0
        var lastUpperIdx = start
        for k in start..<end {
            let b = bytes[k]
            if b >= 65 && b <= 90 {
                upperCount += 1
                lastUpperIdx = k
            } else if b >= 48 && b <= 57 {
                digitCount += 1
            } else if !(b >= 97 && b <= 122) {
                return false
            }
        }
        guard upperCount >= 2 || (upperCount >= 1 && digitCount >= 1) else { return false }
        let tailLowerCount = (end - lastUpperIdx) - 1
        if tailLowerCount > 0 && !hasEnglish(lastUpperIdx, end) {
            return false
        }
        return true
    }

    private func atomicDomainOrVersionScore(_ slice: String, hasEnglish: (String) -> Bool) -> Double? {
        if slice.contains(":") {
            let parts = slice.split(separator: ":", omittingEmptySubsequences: false)
            if parts.count == 2,
               !parts[0].isEmpty,
               parts[1].allSatisfy({ $0.isASCII && $0.isNumber }),
               (2...5).contains(parts[1].count),
               hasEnglish(String(parts[0])) {
                return -8.5
            }
            return nil
        }

        let parts = slice.split(separator: ".", omittingEmptySubsequences: false)
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return nil }

        if parts.count == 2 && parts[1].allSatisfy({ $0.isASCII && $0.isNumber }) {
            let p0 = parts[0]
            if p0.allSatisfy({ $0.isASCII && $0.isNumber }) { return -8.5 }
            if (p0.first == "v" || p0.first == "V"), p0.dropFirst().allSatisfy({ $0.isASCII && $0.isNumber }), p0.count >= 2 {
                return -8.5
            }
        }

        guard let last = parts.last, Self.knownTLDs.contains(last.lowercased()) else { return nil }
        let stemParts = parts.dropLast()
        guard stemParts.allSatisfy({ part in
            part.count >= 2 && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }) else { return nil }

        let allKnown = stemParts.allSatisfy { hasEnglish(String($0)) }
        if allKnown {
            return -8.0
        }
        if stemParts.count == 1, let first = stemParts.first, first.count <= 6 {
            return -9.2 - Double(max(0, 5 - first.count)) * 0.4
        }
        return nil
    }

    private func shortTokenContextBias(
        context: TypingContext,
        isKnownTechAcronym: Bool = true,
        tokenLower: String = ""
    ) -> Double {
        if !isKnownTechAcronym {
            return (context.appPrior == .englishHeavy) ? -1.5 : -4.5
        }

        let appBias: Double
        switch context.appPrior {
        case .englishHeavy: appBias = 2.0
        case .chineseHeavy: appBias = -2.2
        case .balanced: appBias = -0.2
        }

        let workspaceBoost: Double = (!tokenLower.isEmpty && context.workspaceTier2Tokens.contains(tokenLower)) ? 1.8 : 0.0

        guard !context.precedingText.isEmpty else { return appBias + workspaceBoost }
        let window = String(context.precedingText.suffix(36))
        let cnTech = Self.techContextHints.reduce(0) { $0 + (window.contains($1) ? 1 : 0) }
        let enTech = Self.hasPrecedingTechEnglishToken(window) ? 1 : 0
        let tech = cnTech + enTech
        let prose = Self.proseContextHints.reduce(0) { $0 + (window.contains($1) ? 1 : 0) }

        return appBias + workspaceBoost + Double(min(tech, 3)) * 2.0 - Double(min(prose, 3)) * 2.0
    }

    private static let trailingChineseParticlesAfterEnglish: Set<String> = [
        "了", "的", "吧", "吗", "啊", "呢", "里", "上", "中", "和",
    ]

    /// Detect English proper nouns / tech acronyms in preceding text (e.g. `Claude`, `Python`, `LLM`, `GPT-4o`).
    static func hasPrecedingTechEnglishToken(_ text: String) -> Bool {
        var token = ""
        func isTechToken(_ tok: String) -> Bool {
            guard tok.count >= 2 else { return false }
            let hasDigitOrSep = tok.contains(where: { $0.isNumber || $0 == "-" || $0 == "_" || $0 == "." })
            if hasDigitOrSep && tok.contains(where: \.isLetter) { return true }
            if tok.count >= 2 && tok.allSatisfy({ $0.isASCII && $0.isUppercase }) { return true }
            if tok.count >= 3, let first = tok.first, first.isUppercase, tok.contains(where: \.isLowercase) {
                return true
            }
            return false
        }
        for ch in text {
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".") {
                token.append(ch)
            } else if !token.isEmpty {
                if isTechToken(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        return !token.isEmpty && isTechToken(token)
    }

    private static let techContextHints: [String] = [
        "前端", "后端", "全栈", "服务端", "客户端", "接口", "组件", "框架", "编译", "部署",
        "测试", "代码", "函数", "变量", "类型", "仓库", "流水线", "设计稿", "重构", "上线",
        "版本", "内存", "进程", "线程", "缓存", "数据库", "索引", "算法", "模型", "推理",
        "训练", "参数", "权重", "脚本", "日志", "报错", "调试", "迁移", "构建", "合并",
        "分支", "提交", "需求", "评审", "产品", "运营", "视觉", "交互", "页面", "渲染",
    ]

    private static let proseContextHints: [String] = [
        "你觉得", "我觉得", "我们对", "他说", "她说", "老师", "同学", "朋友", "家人",
        "吃饭", "睡觉", "天气", "周末", "电影", "旅游", "生病", "医院", "孩子", "放学",
        "时间", "决定", "约定", "会议", "同意", "商量", "打算", "心情", "感觉",
    ]

    private static func trailingCJK(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if MixedTextFormatter.isCJK(ch) {
                chars.append(ch)
                if chars.count >= maxCount { break }
            } else if !chars.isEmpty {
                break
            } else if baClauseBreakers.contains(ch) {
                break
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                break
            }
        }
        return String(chars.reversed())
    }

    /// Extract trailing CJK characters immediately preceding trailing English/numeric token(s) in the same clause
    /// (for `Bridged-EN` cross-commit context continuity, e.g. `"把接口改造成 GraphQL "` -> `"接口改造"`).
    private static func trailingCJKBeforeEnglish(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var seenEnglish = false
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if chars.isEmpty {
                if ch.isWhitespace { continue }
                if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == "." || ch == "+") {
                    seenEnglish = true
                    continue
                }
                if MixedTextFormatter.isCJK(ch) {
                    guard seenEnglish else { return "" }
                    chars.append(ch)
                    if chars.count >= maxCount { break }
                    continue
                }
                return ""
            } else {
                if MixedTextFormatter.isCJK(ch) {
                    chars.append(ch)
                    if chars.count >= maxCount { break }
                } else {
                    break
                }
            }
        }
        return seenEnglish ? String(chars.reversed()) : ""
    }
}
