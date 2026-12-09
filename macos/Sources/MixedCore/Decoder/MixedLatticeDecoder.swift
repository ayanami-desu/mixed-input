import Foundation
#if canImport(os)
import os
#endif

/// L1 ultra-fast (<1ms) Mixed Lattice DAG Decoder for Xiaohe Shuangpin + English + Hotwords.
/// Uses flat `ContiguousArray` node/edge arenas, `[UInt8]` ASCII byte loops, `UInt64` RimeGramLM
/// contexts, and `IncrementalLatticeCache` so keystroke appends/backspaces reuse `dp[0..<k]`.
public final class MixedLatticeDecoder: @unchecked Sendable {
    internal let scheme: ShuangpinScheme
    internal let lexicon: LexiconStore?
    internal let mmapLexicon: MmapLexicon?
    internal let userMemory: UserMemory?
    internal let formatter: MixedTextFormatter
    internal let gramLM: RimeGramLM?
    internal let gramWeight: Double
    private let beamWidthOverride: Int?
    internal let enableBeamDeduplication: Bool
    internal let latticeWeights: LogLinearLatticeWeights
    internal let classLM: CrossLingualClassLM?
    internal let enableFuzzyTyping: Bool
    internal let englishLM: EnglishStatisticalLM?

    #if canImport(os)
    private let cacheLock = OSAllocatedUnfairLock(initialState: IncrementalLatticeCache())
    #else
    private let cacheLock = NSLock()
    private var _cache = IncrementalLatticeCache()
    #endif

    /// Compact 3-letter tech fallback for in-memory `LexiconStore` overlays;
    /// production `MmapLexicon` reads `EntryFlags.isKnownTech3` directly from `lexicon.bin`.
    internal static let overlayTechThreeLetterTokens: Set<String> = [
        "bug", "api", "git", "log", "tcp", "dns", "sql", "llm", "gpu", "cpu", "ssh",
        "cli", "sdk", "ide", "url", "app", "dev", "run", "get", "set", "fix", "map", "key", "pip", "npm",
    ]
    internal static let trailingChineseParticlesAfterEnglish: Set<String> = [
        "了", "的", "吧", "吗", "啊", "呢", "里", "上", "中", "和",
    ]
    internal static let clauseBreakers: Set<Character> = [
        "，", "。", "！", "？", "；", "：", "、", "（", "）", "“", "”", "‘", "’",
        ",", ".", "!", "?", ";", ":", "(", ")", "[", "]", "{", "}", "\"", "'", "\n", "\r", "\t",
    ]

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        gramLM: RimeGramLM? = nil,
        gramWeight: Double = 0.8,
        beamWidthOverride: Int? = nil,
        enableBeamDeduplication: Bool = true,
        latticeWeights: LogLinearLatticeWeights = .default,
        classLM: CrossLingualClassLM? = .default,
        enableFuzzyTyping: Bool = true,
        englishLM: EnglishStatisticalLM? = nil
    ) {
        self.scheme = scheme
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = userMemory
        self.formatter = formatter
        self.gramLM = gramLM
        self.gramWeight = gramWeight
        self.beamWidthOverride = beamWidthOverride
        self.enableBeamDeduplication = enableBeamDeduplication
        self.latticeWeights = latticeWeights
        self.classLM = classLM
        self.enableFuzzyTyping = enableFuzzyTyping
        self.englishLM = englishLM
    }

    @inline(__always)
    internal func withCacheLock<T>(_ body: (inout IncrementalLatticeCache) -> T) -> T {
        #if canImport(os)
        return cacheLock.withLockUnchecked(body)
        #else
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return body(&_cache)
        #endif
    }

    /// Invalidate incremental prefix cache (called on lexicon/user-memory mutations).
    public func invalidateCache() {
        withCacheLock { $0.invalidate() }
    }

    public func decode(
        rawCode: String,
        context: TypingContext = TypingContext(),
        topK: Int = 5
    ) -> [Candidate] {
        decodeInternal(rawCode: rawCode, context: context, topK: topK, trackFeatures: false).map(\.candidate)
    }

    /// Decode and return each ranked candidate paired with its exact 28-dimensional `LatticeFeatureVector`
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

        return withCacheLock { cache in
            runDecode(
                rawCode: rawCode,
                context: context,
                topK: topK,
                trackFeatures: false,
                cache: &cache
            )
        }
    }

    private func runDecode(
        rawCode: String,
        context: TypingContext,
        topK: Int,
        trackFeatures: Bool,
        cache: inout IncrementalLatticeCache
    ) -> [DecodedCandidateWithFeatures] {
        var pass = LatticeDecodePass(
            decoder: self,
            rawCode: rawCode,
            context: context,
            topK: topK,
            beamWidth: computeBeamWidth(topK: topK),
            trackFeatures: trackFeatures,
            cache: &cache
        )
        defer { pass.restoreScratchBucket(to: &cache) }

        pass.preScanEnglishAndMixedTries()
        pass.runDP(cache: &cache)
        defer {
            if !trackFeatures, let savedEdgeEnd = cache.pureEdgeEndAt.last, cache.edgeArena.count > savedEdgeEnd {
                cache.edgeArena.removeSubrange(savedEdgeEnd..<cache.edgeArena.count)
            }
        }

        return pass.materializeCandidates(cache: &cache)
    }
}
