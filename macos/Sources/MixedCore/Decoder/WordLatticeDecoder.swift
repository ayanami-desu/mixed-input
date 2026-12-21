import Foundation

/// Exact Word-Level Lattice + First-Order Markov Backward Viterbi + Forward A* N-Best Decoder.
///
/// Replaces unidirectional unigram beam search with deterministic, exact full-span recall:
/// 1. Builds a word-level DAG over `0...L` (`WordLatticeDecoder+GraphBuilder.swift`) using `MmapLexicon`,
///    `LexiconStore` overlay, `KeyboardGeometry`, and `UserMemory`.
/// 2. Integrates path-length-invariant centered character bigrams from `MmapDecoderLexicon` inside
///    multi-character Chinese edges and across CN->CN edge boundaries (including preceding context at pos 0).
/// 3. Computes exact remaining optimal path scores `(h0, h1)` via Backward Viterbi and extracts exact Top-N
///    full-span candidates via parent-pointer Forward A* (`WordLatticeDecoder+Search.swift`).
public final class WordLatticeDecoder: @unchecked Sendable {
    /// Configurable weights and recall caps for the word-level lattice and A* search.
    public struct ScoringConfig: Sendable, Equatable {
        public var bigramWeight: Double
        public var bigramNeutralOffset: Double
        public var suffixBonusWeight: Double
        public var multiCharWordBonus: Double
        public var cnSegmentPenalty: Double
        public var scriptSwitchPenalty: Double
        public var validSyllableFuzzyPenalty: Double
        public var cnSingleCharLimit: Int
        public var cnTwoCharLimit: Int
        public var cnThreeCharLimit: Int
        public var cnLongWordLimit: Int
        public var maxAStarPops: Int

        public static let `default` = ScoringConfig()

        public init(
            bigramWeight: Double = 0.75,
            bigramNeutralOffset: Double = 2.3,
            suffixBonusWeight: Double = 0.15,
            multiCharWordBonus: Double = 1.45,
            cnSegmentPenalty: Double = -0.55,
            scriptSwitchPenalty: Double = -0.35,
            validSyllableFuzzyPenalty: Double = -2.2,
            cnSingleCharLimit: Int = 16,
            cnTwoCharLimit: Int = 8,
            cnThreeCharLimit: Int = 6,
            cnLongWordLimit: Int = 5,
            maxAStarPops: Int = 3072
        ) {
            self.bigramWeight = bigramWeight
            self.bigramNeutralOffset = bigramNeutralOffset
            self.suffixBonusWeight = suffixBonusWeight
            self.multiCharWordBonus = multiCharWordBonus
            self.cnSegmentPenalty = cnSegmentPenalty
            self.scriptSwitchPenalty = scriptSwitchPenalty
            self.validSyllableFuzzyPenalty = validSyllableFuzzyPenalty
            self.cnSingleCharLimit = cnSingleCharLimit
            self.cnTwoCharLimit = cnTwoCharLimit
            self.cnThreeCharLimit = cnThreeCharLimit
            self.cnLongWordLimit = cnLongWordLimit
            self.maxAStarPops = maxAStarPops
        }
    }

    /// Compact O(1) Unicode scalar -> decoder vocab ID lookup table (128 KB BMP LUT + supplementary map).
    public struct VocabScalarMap: Sendable {
        private let bmpLUT: [UInt16]
        private let supplementary: [UInt32: UInt16]

        public static let empty = VocabScalarMap(bmpLUT: [], supplementary: [:])

        public init(bmpLUT: [UInt16], supplementary: [UInt32: UInt16]) {
            self.bmpLUT = bmpLUT
            self.supplementary = supplementary
        }

        public init(idToTok: [String]) {
            var lut = Array(repeating: UInt16(0), count: 65_536)
            var extra: [UInt32: UInt16] = [:]
            for (idx, tok) in idToTok.enumerated() {
                guard idx > 0, idx <= Int(UInt16.max), tok.count == 1, let sc = tok.unicodeScalars.first else {
                    continue
                }
                let val = sc.value
                if val < 65_536 {
                    lut[Int(val)] = UInt16(idx)
                } else {
                    extra[val] = UInt16(idx)
                }
            }
            self.bmpLUT = lut
            self.supplementary = extra
        }

        public static func load(from vocabJSONURL: URL) -> VocabScalarMap? {
            struct VocabSchema: Decodable { let id_to_tok: [String] }
            guard let data = try? Data(contentsOf: vocabJSONURL),
                  let parsed = try? JSONDecoder().decode(VocabSchema.self, from: data) else {
                return nil
            }
            return VocabScalarMap(idToTok: parsed.id_to_tok)
        }

        @inline(__always)
        public func vocabID(for scalar: UInt32) -> UInt16 {
            if scalar < 65_536 {
                return bmpLUT.isEmpty ? 0 : bmpLUT[Int(scalar)]
            }
            return supplementary[scalar] ?? 0
        }

        @inline(__always)
        public func vocabID(for char: Character) -> UInt16 {
            guard let sc = char.unicodeScalars.first else { return 0 }
            return vocabID(for: sc.value)
        }
    }

    /// Lightweight per-call performance diagnostics for latency and graph-size verification.
    public struct LatticeDecodeMetrics: Sendable {
        public var edgeCount: Int
        public var stateCount: Int
        public var aStarPops: Int
        public var buildNs: UInt64
        public var viterbiNs: UInt64
        public var aStarNs: UInt64

        public init(
            edgeCount: Int = 0,
            stateCount: Int = 0,
            aStarPops: Int = 0,
            buildNs: UInt64 = 0,
            viterbiNs: UInt64 = 0,
            aStarNs: UInt64 = 0
        ) {
            self.edgeCount = edgeCount
            self.stateCount = stateCount
            self.aStarPops = aStarPops
            self.buildNs = buildNs
            self.viterbiNs = viterbiNs
            self.aStarNs = aStarNs
        }
    }

    public let scheme: ShuangpinScheme
    public let lexicon: LexiconStore?
    public let mmapLexicon: MmapLexicon?
    public let userMemory: UserMemory
    public let decoderLexicon: MmapDecoderLexicon?
    public let vocabMap: VocabScalarMap
    public let formatter: MixedTextFormatter
    public let enableFuzzyTyping: Bool
    public let config: ScoringConfig

    let defaultBgLP: Double

    // Compact Markov boundary state keys:
    //   0         = BOS (neutral start without CJK preceding context)
    //   1...65535 = previous edge ended with CJK character having this vocab ID
    //   -1        = previous edge was an English word
    //   -2        = previous edge was a literal symbol / digit / punctuation
    //   -3        = previous edge ended with a CJK character absent from `vocabMap`
    static let stateBOS: Int32 = 0
    static let stateEnglish: Int32 = -1
    static let stateLiteral: Int32 = -2
    static let stateUnknownCjk: Int32 = -3

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        decoderLexicon: MmapDecoderLexicon? = nil,
        vocabMap: VocabScalarMap = .empty,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        enableFuzzyTyping: Bool = true,
        config: ScoringConfig = .default
    ) {
        self.scheme = scheme
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = userMemory ?? UserMemory(sqliteURL: nil, hanziToCodes: lexicon?.phoneticMap() ?? [:])
        self.decoderLexicon = decoderLexicon
        self.vocabMap = vocabMap
        self.formatter = formatter
        self.enableFuzzyTyping = enableFuzzyTyping
        self.config = config
        self.defaultBgLP = decoderLexicon?.defaultBgLP ?? -8.5
    }

    public func decode(rawCode: String, context: TypingContext, topK: Int = 15) -> [Candidate] {
        var ignoredMetrics: LatticeDecodeMetrics? = nil
        return decode(rawCode: rawCode, context: context, topK: topK, metrics: &ignoredMetrics)
    }

    public func decode(
        rawCode: String,
        context: TypingContext,
        topK: Int = 15,
        metrics: inout LatticeDecodeMetrics?
    ) -> [Candidate] {
        guard !rawCode.isEmpty, topK > 0 else { return [] }
        if InputTokenRules.isExplicitAllUppercaseAscii(rawCode) {
            return [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )]
        }

        let memSnap = userMemory.snapshot()
        if rawCode.count == 1 {
            return decodeSingleKey(rawCode: rawCode, memSnap: memSnap, topK: topK)
        }

        let recordTiming = (metrics != nil)
        let tBuild0 = recordTiming ? DispatchTime.now().uptimeNanoseconds : 0
        let lowerStr = rawCode.lowercased()
        let graph = buildLatticeGraph(rawCode: rawCode, lowerStr: lowerStr, context: context, memSnap: memSnap, topK: topK)

        let tVit0 = recordTiming ? DispatchTime.now().uptimeNanoseconds : 0
        let heuristics = computeBackwardHeuristics(graph: graph)

        let tAStar0 = recordTiming ? DispatchTime.now().uptimeNanoseconds : 0
        let (candidates, pops) = extractNBest(
            graph: graph,
            heuristics: heuristics,
            rawCode: rawCode,
            lowerStr: lowerStr,
            context: context,
            memSnap: memSnap,
            topK: topK
        )

        if recordTiming {
            let tEnd = DispatchTime.now().uptimeNanoseconds
            metrics = LatticeDecodeMetrics(
                edgeCount: graph.allEdges.count,
                stateCount: graph.incomingStateLists.reduce(0) { $0 + $1.count },
                aStarPops: pops,
                buildNs: tVit0 &- tBuild0,
                viterbiNs: tAStar0 &- tVit0,
                aStarNs: tEnd &- tAStar0
            )
        }
        return candidates
    }

    // MARK: - Single-Key Fast Path & Shared Lexicon Helpers

    private func decodeSingleKey(rawCode: String, memSnap: UserMemorySnapshot, topK: Int) -> [Candidate] {
        guard let firstChar = rawCode.first else { return [] }
        if firstChar.isASCII && firstChar.isUppercase {
            return [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: 1
            )]
        }
        guard let ch = rawCode.lowercased().first else { return [] }
        let entries = lookupChineseInitialMerged(initial: ch, memSnap: memSnap, limit: max(topK, 10))
        var out: [Candidate] = []
        out.reserveCapacity(entries.count + 1)
        var seen = Set<String>()
        for entry in entries where seen.insert(entry.text).inserted {
            out.append(Candidate(
                text: entry.text,
                rawCode: rawCode,
                score: entry.score,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: entry.text, isEnglish: false)],
                consumedCodeLength: 1
            ))
        }
        if seen.insert(rawCode).inserted {
            out.append(Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: 1
            ))
        }
        return Array(out.prefix(topK))
    }

    func lookupChineseMerged(code: String, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        lookupChineseMerged(code: code, memSnap: memSnap, baseLimit: limit, limit: limit)
    }

    func lookupChineseMerged(code: String, memSnap: UserMemorySnapshot, baseLimit: Int, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChinese(spCode: code, limit: baseLimit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChinese(spCode: code, limit: baseLimit))
        }
        return memSnap.applyUserFreqBoosts(combined, rawCode: code, limit: limit, isSingleInitialKey: false, includeUserChinesePhrases: true)
    }

    /// Lightweight existence-set lookup equivalent to `Set(lookupChineseMerged(code: code, memSnap: memSnap, limit: limit).map(\.text))`.
    /// Skips `LexiconEntry` construction, weight recalibration, `bestByKey` hashing, and full sorting whenever the
    /// pre-dedup entry count does not exceed `limit` (and no English-flagged entry requires case-insensitive dedup);
    /// otherwise falls back to `lookupChineseMerged` for 100% truncation-boundary parity.
    func lookupVerifiedChineseTexts(
        code: String,
        lowerBytes: [UInt8],
        memSnap: UserMemorySnapshot,
        limit: Int
    ) -> Set<String> {
        guard limit > 0 else { return [] }
        let key = code.utf8.contains(where: { $0 >= 65 && $0 <= 90 }) ? code.lowercased() : code
        var texts = Set<String>()
        var rawCount = 0
        var needsFallback = false

        if let mmap = mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.forEachChinese(lowerBytes: buf, start: 0, end: lowerBytes.count, limit: limit) { hit in
                    rawCount += 1
                    if hit.flags.contains(.isEnglish) {
                        needsFallback = true
                        return
                    }
                    if !needsFallback && rawCount <= limit {
                        texts.insert(mmap.decodeString(offset: hit.textOffset, length: hit.textLen))
                    }
                }
            }
        }
        if !needsFallback, let lex = lexicon {
            let lexEntries = lex.lookupChinese(spCode: key, limit: limit)
            rawCount += lexEntries.count
            if rawCount > limit {
                needsFallback = true
            } else {
                for entry in lexEntries {
                    if entry.isEnglish {
                        needsFallback = true
                        break
                    }
                    texts.insert(entry.text)
                }
            }
        }
        if !needsFallback {
            let pureChinese = memSnap.collectChineseCandidateTexts(
                forNormalizedCode: key,
                into: &texts,
                totalEntryCount: &rawCount
            )
            if !pureChinese || rawCount > limit {
                needsFallback = true
            }
        }
        if needsFallback {
            return Set(lookupChineseMerged(code: key, memSnap: memSnap, limit: limit).map(\.text))
        }
        return texts
    }

    func lookupChineseMergedWithBaseHit(
        lowerBytes: [UInt8],
        start: Int,
        len: Int,
        code: String,
        memSnap: UserMemorySnapshot,
        limit: Int
    ) -> (entries: [LexiconEntry], hasBaseHit: Bool) {
        var combined: [LexiconEntry] = []
        if let mmap = mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.forEachChinese(lowerBytes: buf, start: start, end: start + len, limit: limit) { hit in
                    combined.append(mmap.entry(from: hit))
                }
            }
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChinese(spCode: code, limit: limit))
        }
        let hasBaseHit = !combined.isEmpty
        let merged = memSnap.applyUserFreqBoosts(combined, rawCode: code, limit: limit, isSingleInitialKey: false, includeUserChinesePhrases: true)
        return (merged, hasBaseHit)
    }

    func lookupChineseOddMerged(prefix: String, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        let exactLen = prefix.count + 1
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChineseOddPrefix(spPrefix: prefix, exactCodeLength: exactLen, limit: limit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChinesePrefix(spPrefix: prefix, exactCodeLength: exactLen, limit: limit))
        }
        combined.append(contentsOf: memSnap.userPhrases(matchingPrefix: prefix, exactCodeLength: exactLen))
        return UserMemorySnapshot.deduplicateOverlayEntries(combined, limit: limit)
    }

    func lookupChineseInitialMerged(initial: Character, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChineseInitial(initial: initial, limit: limit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChineseInitial(initial: initial, limit: limit))
        }
        return memSnap.applyUserFreqBoosts(combined, rawCode: String(initial), limit: limit, isSingleInitialKey: true, includeUserChinesePhrases: false)
    }

    func hasExactTwoKeyEnglish(
        lowerBytes: [UInt8],
        start: Int,
        sp2: String,
        overlaySnap: EnglishOverlaySnapshot?
    ) -> Bool {
        if let mmap = mmapLexicon {
            var found = false
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.forEachEnglishExact(lowerBytes: buf, start: start, end: start + 2, limit: 1) { _ in found = true }
            }
            if found { return true }
        }
        if let overlaySnap, overlaySnap.hasEntries {
            let hasOverlayEn = lowerBytes.withUnsafeBufferPointer { buf in
                overlaySnap.lookupExact(lowerBytes: buf, start: start, end: start + 2).contains(where: \.isEnglish)
            }
            if hasOverlayEn { return true }
        }
        return lexicon.map { !$0.lookupEnglish(key: sp2, limit: 1).isEmpty } ?? false
    }

    @inline(__always)
    func asciiSlice(_ bytes: [UInt8], pos: Int, len: Int) -> String {
        String(decoding: bytes[pos..<(pos + len)], as: UTF8.self)
    }

    func preserveExplicitUppercase(rawSlice: String, canonical: String) -> String {
        if rawSlice.contains(where: \.isUppercase) && canonical.lowercased() == rawSlice.lowercased() {
            return rawSlice
        }
        return canonical
    }

    func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        for (i, seg) in segments.enumerated() {
            if i > 0, let last = out.last, let first = seg.text.first {
                let lastIsAsciiAlnum = MixedTextFormatter.isASCIIAlphaNum(last)
                let firstIsAsciiLetter = first.isASCII && first.isLetter
                if lastIsAsciiAlnum && firstIsAsciiLetter {
                    out.append(" ")
                }
            }
            out.append(seg.text)
        }
        return formatter.applyPanguSpacing(out)
    }
}
