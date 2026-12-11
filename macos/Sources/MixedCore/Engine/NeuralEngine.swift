import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// End-to-end Streaming Neural IME Engine (Neural Decoder ANE + Bigram-Coupled 4-State FSA + Neural Rescorer ANE).
///
/// Conforms to `InputEngine` as a drop-in neural decoder, reusing `NeuralRescorer`
/// for Stage 2 rescoring and `UserMemory` / `LexiconEngine` for 1-shot user adaptation and >64-char fallback.
public final class NeuralEngine: InputEngine, @unchecked Sendable {
    private static let maxCtx = 40
    private static let maxKeys = 64
    private static let encLen = 105
    private static let padID: Int32 = 0
    private static let sepID: Int32 = 3
    private static let unkID: Int32 = 4

    private static let modeCnCont = 0
    private static let modeCnEmit = 1
    private static let modeEnLower = 2
    private static let modeEnUpper = 3
    private static let modeCnPunct = 4
    private static let modeSkip = 5

    private static let asciiToCnPunct: [UInt8: String] = [
        UInt8(ascii: ","): "，",
        UInt8(ascii: "."): "。",
        UInt8(ascii: "!"): "！",
        UInt8(ascii: "?"): "？",
        UInt8(ascii: ";"): "；",
        UInt8(ascii: ":"): "：",
        UInt8(ascii: "("): "（",
        UInt8(ascii: ")"): "）",
        UInt8(ascii: "\\"): "、",
    ]

    private struct VocabFile: Decodable {
        let id_to_tok: [String]
        let sp_to_ids: [String: [Int]]
        let init_to_ids: [String: [Int]]
        let soft_neighbors: [String: [String]]
    }

    private struct CalibratorFile: Decodable {
        let weights: [Double]
        let cn_hijack_margin: Double
    }

    /// Fixed-capacity inline ring of the last up to 7 CJK Unicode scalar values (zero heap allocation on BeamHyp copy).
    private struct TailScalars {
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

    /// Reversed Unicode-scalar Trie for O(1–2) zero-allocation suffix phrase bonus matching (lengths 2..7).
    private final class ReversedPhraseTrie: @unchecked Sendable {
        struct Node {
            var children: [UInt32: Int] = [:]
            var bonus: Float = .nan
        }
        private var nodes: [Node]

        init(phrases: [String: Float]) {
            var arr: [Node] = [Node()]
            arr.reserveCapacity(max(16, phrases.count * 2))
            for (word, val) in phrases {
                let scalars = word.unicodeScalars.map(\.value)
                guard scalars.count >= 2 && scalars.count <= 7 else { continue }
                var cur = 0
                for sc in scalars.reversed() {
                    if let nxt = arr[cur].children[sc] {
                        cur = nxt
                    } else {
                        let nxt = arr.count
                        arr.append(Node())
                        arr[cur].children[sc] = nxt
                        cur = nxt
                    }
                }
                arr[cur].bonus = val
            }
            self.nodes = arr
        }

        @inline(__always)
        func longestSuffixBonus(_ tail: TailScalars) -> Double {
            let n = Int(tail.count)
            guard n >= 2 else { return 0.0 }
            var cur = 0
            var best: Double = 0.0
            for off in 0..<n {
                guard let nxt = nodes[cur].children[tail.reversedAt(off)] else { break }
                cur = nxt
                if off >= 1 {
                    let b = nodes[cur].bonus
                    if !b.isNaN {
                        best = Double(b)
                    }
                }
            }
            return best
        }
    }

    private struct SoftNeighborEntry {
        let nbKey: UInt16
        let geoPenalty: Double
    }

    private struct BeamHyp {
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
    }

    private struct FsaCandidate {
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
            bypassHijackGuard: Bool = false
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
        }
    }

    public let fallback: LexiconEngine
    public let userMemory: UserMemory
    public let rescorer: NeuralRescorer?

    private let idToTok: [String]
    private let idToFirstScalar: [UInt32]
    private let tokToID: [Character: Int32]
    private let spToIDsByKey: [UInt16: [Int]]
    private let initToIDs: [UInt8: [Int]]
    private let softNeighborsByKey: [UInt16: [SoftNeighborEntry]]
    private let vocabSize: Int

    private let defaultBgLP: Double
    private let bigramLP: [UInt32: Float]
    private let phraseTrie: ReversedPhraseTrie

    private let calWeights: [Double]
    private let cnHijackMargin: Double
    private let parallelFallbackQueue = DispatchQueue(label: "io.mixedinput.neural.fallback", qos: .userInteractive)

    #if canImport(CoreML)
    private let decoderModel: MLModel
    private let encIDsArray: MLMultiArray
    private let shiftIDsArray: MLMultiArray
    private let padBiasArray: MLMultiArray
    private let inputProvider: MLDictionaryFeatureProvider
    private let predictLock = NSLock()
    #endif

    public init?(modelDirectory: URL, fallback: LexiconEngine, userMemory: UserMemory) {
        #if canImport(CoreML)
        let decoderURL = modelDirectory.appendingPathComponent("decoder.mlmodelc")
        let vocabURL = modelDirectory.appendingPathComponent("decoder_vocab.json")
        let lexURL = modelDirectory.appendingPathComponent("decoder_lexicon.bin")
        let calURL = modelDirectory.appendingPathComponent("calibrator.json")

        guard FileManager.default.fileExists(atPath: decoderURL.path),
              let vocabData = try? Data(contentsOf: vocabURL),
              let vocabFile = try? JSONDecoder().decode(VocabFile.self, from: vocabData) else {
            return nil
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        guard let loadedDecoder = try? MLModel(contentsOf: decoderURL, configuration: cfg) else {
            return nil
        }

        guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let shArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.encLen)], dataType: .float32),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [
                  "enc_ids": MLFeatureValue(multiArray: encArr),
                  "shift_ids": MLFeatureValue(multiArray: shArr),
                  "pad_bias": MLFeatureValue(multiArray: pbArr),
              ]) else {
            return nil
        }

        var charMap: [Character: Int32] = [:]
        charMap.reserveCapacity(vocabFile.id_to_tok.count)
        var firstScalars = Array(repeating: UInt32(0), count: vocabFile.id_to_tok.count)
        for (idx, tok) in vocabFile.id_to_tok.enumerated() {
            if let sc = tok.unicodeScalars.first {
                firstScalars[idx] = sc.value
            }
            if tok.count == 1, let ch = tok.first {
                charMap[ch] = Int32(idx)
            }
        }
        var initMap: [UInt8: [Int]] = [:]
        for (k, v) in vocabFile.init_to_ids {
            if let b = k.utf8.first {
                initMap[b] = v
            }
        }
        @inline(__always)
        func spKey(_ s: String) -> UInt16? {
            let u = Array(s.utf8)
            guard u.count == 2 else { return nil }
            return (UInt16(u[0]) << 8) | UInt16(u[1])
        }
        var spByKey: [UInt16: [Int]] = [:]
        spByKey.reserveCapacity(vocabFile.sp_to_ids.count)
        for (k, v) in vocabFile.sp_to_ids {
            if let key = spKey(k) { spByKey[key] = v }
        }
        var softByKey: [UInt16: [SoftNeighborEntry]] = [:]
        softByKey.reserveCapacity(vocabFile.soft_neighbors.count)
        for (k, nbs) in vocabFile.soft_neighbors {
            guard let key = spKey(k) else { continue }
            let spChars = Array(k)
            var entries: [SoftNeighborEntry] = []
            entries.reserveCapacity(nbs.count)
            for nb in nbs {
                guard let nbK = spKey(nb) else { continue }
                let nbChars = Array(nb)
                var geoPenalty = -3.2
                if spChars.count == 2 && nbChars.count == 2 {
                    geoPenalty = KeyboardGeometry.substitutionPenalty(typed: spChars[0], intended: nbChars[0])
                        + KeyboardGeometry.substitutionPenalty(typed: spChars[1], intended: nbChars[1])
                }
                entries.append(SoftNeighborEntry(nbKey: nbK, geoPenalty: geoPenalty))
            }
            softByKey[key] = entries
        }

        let (defBg, bgDict, phDict) = Self.loadLexiconBinary(url: lexURL)
        let calFile = (try? Data(contentsOf: calURL)).flatMap { try? JSONDecoder().decode(CalibratorFile.self, from: $0) }

        self.fallback = fallback
        self.userMemory = userMemory
        self.decoderModel = loadedDecoder
        self.encIDsArray = encArr
        self.shiftIDsArray = shArr
        self.padBiasArray = pbArr
        self.inputProvider = provider

        self.idToTok = vocabFile.id_to_tok
        self.idToFirstScalar = firstScalars
        self.tokToID = charMap
        self.spToIDsByKey = spByKey
        self.initToIDs = initMap
        self.softNeighborsByKey = softByKey
        self.vocabSize = vocabFile.id_to_tok.count

        self.defaultBgLP = defBg
        self.bigramLP = bgDict
        self.phraseTrie = ReversedPhraseTrie(phrases: phDict)

        if let calFile, calFile.weights.count == 8 {
            self.calWeights = calFile.weights
            self.cnHijackMargin = calFile.cn_hijack_margin
        } else {
            self.calWeights = [0.767, 0.223, 0.035, 1.098, 0.111, 0.080, 0.030, -0.775]
            self.cnHijackMargin = -2.0
        }

        let rescorerModelURL = modelDirectory.appendingPathComponent("rescorer.mlmodelc")
        let rescorerTokenizerURL = modelDirectory.appendingPathComponent("rescorer_tokenizer.json")
        self.rescorer = NeuralRescorer(modelURL: rescorerModelURL, tokenizerURL: rescorerTokenizerURL)

        warmup()
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private init?(sharing base: NeuralEngine, fallback: LexiconEngine, userMemory: UserMemory) {
        guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let shArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.encLen)], dataType: .float32),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [
                  "enc_ids": MLFeatureValue(multiArray: encArr),
                  "shift_ids": MLFeatureValue(multiArray: shArr),
                  "pad_bias": MLFeatureValue(multiArray: pbArr),
              ]) else {
            return nil
        }
        self.fallback = fallback
        self.userMemory = userMemory
        self.rescorer = base.rescorer
        self.idToTok = base.idToTok
        self.idToFirstScalar = base.idToFirstScalar
        self.tokToID = base.tokToID
        self.spToIDsByKey = base.spToIDsByKey
        self.initToIDs = base.initToIDs
        self.softNeighborsByKey = base.softNeighborsByKey
        self.vocabSize = base.vocabSize
        self.defaultBgLP = base.defaultBgLP
        self.bigramLP = base.bigramLP
        self.phraseTrie = base.phraseTrie
        self.calWeights = base.calWeights
        self.cnHijackMargin = base.cnHijackMargin
        self.decoderModel = base.decoderModel
        self.encIDsArray = encArr
        self.shiftIDsArray = shArr
        self.padBiasArray = pbArr
        self.inputProvider = provider
    }
    #endif

    /// Lightweight thread-safe rebind sharing loaded CoreML weights/vocab/lexicon with a fresh fallback and UserMemory.
    public func rebinding(fallback: LexiconEngine, userMemory: UserMemory) -> NeuralEngine {
        #if canImport(CoreML)
        return NeuralEngine(sharing: self, fallback: fallback, userMemory: userMemory) ?? self
        #else
        return self
        #endif
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15, includePrefixes: Bool) -> [Candidate] {
        #if canImport(CoreML)
        guard !rawCode.isEmpty, rawCode.count <= Self.maxKeys else {
            return fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }

        // Fast-path single keystroke (`L == 1`): use frequency-ranked MmapLexicon + UserMemory from fallback,
        // and optionally apply context-aware rescoring when preceding text is present.
        if rawCode.count == 1 {
            return decodeSingleKey(rawCode: rawCode, context: context, limit: limit)
        }

        // Overlap lightweight LexiconFallbackDecoder (~0.15-0.47ms) with Stage 1 ANE inference (~2.46ms)
        // so fallback decode incurs zero wall-clock latency on the critical path.
        final class FallbackBox: @unchecked Sendable {
            var result: [Candidate] = []
        }
        let fbBox = FallbackBox()
        let fbGroup = DispatchGroup()
        // For 2-key single syllables and 4-key 2-char words, let fallback fetch the full paging `limit`
        // (zero-copy MmapLexicon slice takes <0.02 ms) so deep homophone pages never truncate at 24.
        let fbLimit = (rawCode.count <= 4) ? max(limit, 24) : min(max(limit, 16), 24)
        fbGroup.enter()
        parallelFallbackQueue.async { [fallback] in
            fbBox.result = fallback.decode(
                rawCode: rawCode,
                context: context,
                limit: fbLimit,
                includePrefixes: false
            )
            fbGroup.leave()
        }

        let rawFsaCands = runDecoderAndFSA(rawCode: rawCode, context: context.precedingText, beamSize: 20)
        fbGroup.wait()

        guard !rawFsaCands.isEmpty else {
            return fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }

        // Layer 1: Filter malformed mixed-case English permutations (e.g. `JsON`, `HTtP`, `ShADCN`)
        // and deduplicate case-variants (at most 2 valid casing forms per lowercased hypothesis)
        // so neither Stage 2 rescoring slots nor full-span display slots are wasted on casing spam.
        let fsaCands = sanitizeAndDeduplicateFsaCandidates(rawFsaCands, rawCode: rawCode)
        let fallbackFullSpan = fbBox.result

        // Build exact single-entry verified lexicon set (e.g. all 136 single chars for `yi`,
        // all 30 real 2-char words for `uiji`, exact 2-letter EN words like `UI`/`AI`/`Go`).
        var verifiedLexiconFullSpan = Set<String>()
        verifiedLexiconFullSpan.reserveCapacity(fallbackFullSpan.count)
        for fb in fallbackFullSpan where !fb.isPartial
            && fb.consumedCodeLength >= rawCode.count
            && fb.segments.count == 1
            && fb.fuzzyPenalty >= -0.01
            && !fb.text.isEmpty
            && fb.text != rawCode
        {
            verifiedLexiconFullSpan.insert(fb.text)
        }

        var unknownEnCache: [String: Bool] = [:]
        @inline(__always)
        func cachedHasUnknownEn(_ text: String) -> Bool {
            if let hit = unknownEnCache[text] { return hit }
            let val = hasUnknownEnglishToken(text)
            unknownEnCache[text] = val
            return val
        }

        let memSnap = userMemory.snapshot()
        let rawLower = rawCode.lowercased()
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasActiveTopics = memSnap.hasActiveTopics
        let hasUserMargins = memSnap.hasUserMargins
        let isOddLong = (rawCode.count >= 3 && rawCode.count % 2 == 1)

        // Compute Stage 1 EN vs CN margin for Hard CN-Hijack Guard
        let bestCnDecoder = fsaCands.first(where: { !$0.hasEn })?.decoderScore ?? -1e9
        let bestEnDecoder = fsaCands.first(where: { $0.hasEn })?.decoderScore ?? -1e9
        let decoderEnMargin = bestEnDecoder - bestCnDecoder
        let top1IsPureCn = !fsaCands[0].hasEn
        let top1HasOovEn = fsaCands[0].hasEn && cachedHasUnknownEn(fsaCands[0].text)
        let top1LowConfidence = (fsaCands[0].decoderScore / Double(max(1, rawCode.count))) < -2.2
        // High-precision fuzzy trigger: LexiconEngine's fallback only ranks a fuzzy repair at #1 when
        // no clean exact parse exists (0% false positive on clean_cn_fuzzy_guard).
        let fallbackTopIsFuzzy = (fallbackFullSpan.first?.fuzzyPenalty ?? 0.0) < -0.01
        let hasFallbackFuzzy = fallbackTopIsFuzzy || fallbackFullSpan.prefix(4).contains(where: { $0.fuzzyPenalty < -0.01 })
        let hasCleanFallbackForOov = top1HasOovEn && fallbackFullSpan.prefix(4).contains(where: {
            !$0.isPartial && !cachedHasUnknownEn($0.text)
        })
        let enableTypoRescue = fallbackTopIsFuzzy || (hasFallbackFuzzy && (top1HasOovEn || top1LowConfidence)) || hasCleanFallbackForOov

        // Build rescorer candidate pool: keep decoder Top-4/5 intact while promoting or injecting high-value
        // fallback candidates into the rescorer batch (batchSize=8).
        // CRITICAL: if a candidate already exists later in `fsaCands`, preserve its TRUE `decoderScore`
        // (never overwrite it with a synthetic floor or `-1e9` sentinel!).
        var existingFsaByText: [String: FsaCandidate] = [:]
        existingFsaByText.reserveCapacity(fsaCands.count)
        for fc in fsaCands {
            if existingFsaByText[fc.text] == nil { existingFsaByText[fc.text] = fc }
        }

        var mergedFsa = fsaCands
        let isDenseFourKey = (rawCode.count == 4 && verifiedLexiconFullSpan.count >= 3 && !enableTypoRescue)
        let headKeep = isDenseFourKey
            ? min(3, fsaCands.count)
            : (enableTypoRescue ? min(4, fsaCands.count) : min(5, fsaCands.count))
        var headSeen = Set(fsaCands.prefix(headKeep).map(\.text))
        var injected: [FsaCandidate] = []
        let rescorerBudget = rescorer?.batchSize ?? 8
        let maxInject = isDenseFourKey
            ? min(5, max(2, rescorerBudget - headKeep))
            : min(4, max(2, rescorerBudget - headKeep))

        func safeAnchor(forHasEn fbHasEn: Bool, fallbackOffset: Double) -> Double {
            let matching = fbHasEn ? bestEnDecoder : bestCnDecoder
            if matching > -1e8 { return matching - fallbackOffset }
            return fsaCands[0].decoderScore - fallbackOffset
        }

        func makeInjectedFsa(
            from fb: Candidate,
            decoderScore: Double,
            lexScore: Double,
            isTypoRescue: Bool = false,
            bypassHijackGuard: Bool = false
        ) -> FsaCandidate {
            if let existing = existingFsaByText[fb.text] {
                return FsaCandidate(
                    text: existing.text,
                    decoderScore: max(existing.decoderScore, decoderScore),
                    lexScore: existing.lexScore,
                    hasEn: existing.hasEn,
                    nSwitches: existing.nSwitches,
                    nSpaces: existing.nSpaces,
                    cnRatio: existing.cnRatio,
                    consumedCodeLength: existing.consumedCodeLength,
                    isTypoRescue: isTypoRescue || existing.isTypoRescue,
                    bypassHijackGuard: bypassHijackGuard || existing.bypassHijackGuard
                )
            }
            let cjkCount = fb.text.filter(MixedTextFormatter.isCJK).count
            let cnRatio = Double(cjkCount) / Double(max(1, fb.text.count))
            let hasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
            var switches = 0
            var lastScr = 0
            for ch in fb.text {
                if MixedTextFormatter.isCJK(ch) {
                    if lastScr == 2 { switches += 1 }
                    lastScr = 1
                } else if ch.isASCII && ch.isLetter {
                    if lastScr == 1 { switches += 1 }
                    lastScr = 2
                }
            }
            let nSpaces = fb.text.filter { $0 == " " }.count
            return FsaCandidate(
                text: fb.text,
                decoderScore: decoderScore,
                lexScore: lexScore,
                hasEn: hasEn,
                nSwitches: switches,
                nSpaces: nSpaces,
                cnRatio: cnRatio,
                consumedCodeLength: fb.consumedCodeLength,
                isTypoRescue: isTypoRescue,
                bypassHijackGuard: bypassHijackGuard
            )
        }

        // Priority 1: Typo / transpose / English SymSpell rescues when decoder emitted OOV gibberish
        // or LexiconEngine itself chose a fuzzy repair at #1
        if enableTypoRescue {
            var typoCount = 0
            for fb in fallbackFullSpan.prefix(6) where !fb.isPartial {
                guard !cachedHasUnknownEn(fb.text) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let fuzzyAdj = fb.fuzzyPenalty < -0.01 ? (0.10 * max(fb.fuzzyPenalty, -6.0)) : 0.0
                let baseDecoderScore = fsaCands[0].decoderScore - (top1HasOovEn ? 0.25 : 0.55) + fuzzyAdj - Double(typoCount) * 0.20
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: baseDecoderScore,
                    lexScore: 0.6,
                    isTypoRescue: true,
                    bypassHijackGuard: true
                ))
                typoCount += 1
                if typoCount >= 3 || injected.count >= maxInject { break }
            }
        }

        // Priority 2: User-memory / TopicCache / englishHeavy short-EN hits missing from decoder head
        if injected.count < maxInject {
            let headMaxCache: Double = hasActiveTopics
                ? (fsaCands.prefix(headKeep).map {
                    memSnap.cacheBonus(forCandidateText: $0.text, segments: Self.buildSegments(text: $0.text, rawCode: rawCode))
                }.max() ?? 0.0)
                : 0.0
            for (fbRank, fb) in fallbackFullSpan.prefix(10).enumerated() where !fb.isPartial {
                guard injected.count < maxInject else { break }
                let fbSegs = fb.segments.isEmpty ? Self.buildSegments(text: fb.text, rawCode: rawCode) : fb.segments
                let uMargin = hasUserMargins
                    ? userContextMargin(rawCode: rawLower, candidateText: fb.text, segments: fbSegs, context: context, snapshot: memSnap)
                    : 0.0
                let tCache = hasActiveTopics
                    ? memSnap.cacheBonus(forCandidateText: fb.text, segments: fbSegs)
                    : 0.0
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                let isEnHeavyMatch = context.appPrior == .englishHeavy
                    && rawCode.count <= 6
                    && fbHasEn
                    && !cachedHasUnknownEn(fb.text)
                let hasUserFreq = userBoosts[fb.text] != nil
                let isBetterTopicHit = tCache > 0.25 && (tCache > headMaxCache + 0.05 || fbRank < 3)

                if uMargin > 0.25 || isBetterTopicHit || isEnHeavyMatch || hasUserFreq {
                    guard headSeen.insert(fb.text).inserted else { continue }
                    let refDecoderScore = safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.55)
                    injected.append(makeInjectedFsa(
                        from: fb,
                        decoderScore: refDecoderScore - Double(injected.count) * 0.15,
                        lexScore: 0.5,
                        isTypoRescue: false,
                        bypassHijackGuard: true
                    ))
                }
            }
        }

        // Priority 3: Odd-length full-span CJK prefix words from MmapLexicon (e.g. dvl -> 对了, soy -> 所有/所以, ann -> 按钮)
        if isOddLong && rawCode.count <= 9 && injected.count < maxInject {
            let cnAnchor = safeAnchor(forHasEn: false, fallbackOffset: 0.25)
            var oddCount = 0
            for fb in fallbackFullSpan.prefix(8) where !fb.isPartial && fb.consumedCodeLength == rawCode.count {
                guard fb.text.contains(where: MixedTextFormatter.isCJK) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: cnAnchor - Double(oddCount) * 0.18,
                    lexScore: 0.7,
                    isTypoRescue: false,
                    bypassHijackGuard: false
                ))
                oddCount += 1
                if oddCount >= 2 || injected.count >= maxInject { break }
            }
        }

        // Priority 4: Standard high-frequency full-span CJK/Mixed dictionary backup (e.g. 实际 / 世纪 / 时机 / PyTorch 训练)
        if injected.count < maxInject && rawCode.count >= 2 {
            let maxBackup = isDenseFourKey ? (maxInject - injected.count) : 2
            var backupCount = 0
            for fb in fallbackFullSpan where !fb.isPartial && fb.text.contains(where: MixedTextFormatter.isCJK) {
                if isDenseFourKey && !verifiedLexiconFullSpan.contains(fb.text) { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                let matchingScores = fsaCands.prefix(6).filter { $0.hasEn == fbHasEn }.map(\.decoderScore)
                let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.0)) - 0.75
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: decoderFloor - Double(backupCount) * 0.25,
                    lexScore: 0.5,
                    isTypoRescue: false,
                    bypassHijackGuard: false
                ))
                backupCount += 1
                if backupCount >= maxBackup || injected.count >= maxInject { break }
            }
        }

        if !injected.isEmpty {
            let injectedSet = Set(injected.map(\.text))
            mergedFsa.removeAll { injectedSet.contains($0.text) }
            let insertPos = min(headKeep, mergedFsa.count)
            mergedFsa.insert(contentsOf: injected, at: insertPos)
        }

        // First-principles key consumption: if full-span candidates consuming all `L` keys exist,
        // keep them ahead of suspended `L-1` tail candidates so the rescorer devotes all batch slots to
        // comparing complete hypotheses and never drops the user's last keystroke.
        let hasFullSpanCandidate = mergedFsa.contains(where: { $0.consumedCodeLength >= rawCode.count })
            || fallbackFullSpan.contains(where: { !$0.isPartial && $0.consumedCodeLength >= rawCode.count })
        if hasFullSpanCandidate {
            let fullCands = mergedFsa.filter { $0.consumedCodeLength >= rawCode.count }
            let partialCands = mergedFsa.filter { $0.consumedCodeLength < rawCode.count }
            if !fullCands.isEmpty && !partialCands.isEmpty {
                mergedFsa = fullCands + partialCands
            }
        }

        // Stage 2 ANE Rescoring (NeuralRescorer) for >=3 keystrokes, or 2-key single-char when preceding context exists
        var rescorerScores: [Double]? = nil
        let allowRescorer = rawCode.count >= 3 || (rawCode.count == 2 && !context.precedingText.isEmpty)
        if let rescorer, allowRescorer, mergedFsa.count >= 2 {
            let scoreN = min(mergedFsa.count, rescorer.batchSize)
            rescorerScores = rescorer.scoreCandidates(
                context: context.precedingText,
                candidates: mergedFsa.prefix(scoreN).map(\.text)
            )
        }

        let w = calWeights
        // Layer 2: Explicit 5-tier candidate quality hierarchy so verified dictionary words
        // strictly outrank unrescored synthetic FSA splices without fragile score-offset hacks:
        //   0 = explicit user memory
        //   1 = Stage-2 neural-rescored head (or verified 2-key neural head when rescorer skipped)
        //   2 = exact single-entry verified lexicon full-span words/chars
        //   3 = unrescored synthetic FSA / multi-segment fallback tail
        //   4 = incomplete tail / forgotten
        var scored: [(cand: Candidate, tier: Int, finalScore: Double, forgotten: Bool, incompleteTail: Bool, origIdx: Int)] = []
        scored.reserveCapacity(mergedFsa.count + fallbackFullSpan.count + 4)

        let rescorerCount = rescorerScores?.count ?? 0
        let rescorerMin = rescorerScores?.min() ?? 0.0
        let isTwoKey = (rawCode.count == 2)

        for (idx, fc) in mergedFsa.enumerated() {
            let segs = Self.buildSegments(text: fc.text, rawCode: rawCode)
            let isKnownCleanEn = fc.hasEn && !cachedHasUnknownEn(fc.text)
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fc.text)
            let isRescored = (rescorerScores != nil && idx < rescorerCount)

            var score: Double
            if let rScores = rescorerScores, idx < rescorerCount {
                let rescorerLP = rScores[idx]
                score = w[0] * fc.decoderScore
                    + w[1] * rescorerLP
                    + w[2] * fc.lexScore
                    + w[3] * (fc.hasEn ? 1.0 : 0.0)
                    + w[4] * Double(fc.nSwitches)
                    + w[5] * Double(fc.nSpaces)
                    + w[6] * Double(fc.text.count)
                    + w[7] * fc.cnRatio
            } else if rescorerScores != nil {
                score = w[0] * fc.decoderScore + w[1] * (rescorerMin - 4.0) + w[2] * fc.lexScore
            } else {
                score = fc.decoderScore
            }

            // OOV gibberish penalty ONLY when fallback actually produced a clean fuzzy/CJK rescue
            if enableTypoRescue && fc.hasEn && !isKnownCleanEn {
                score -= 3.2
            }

            // UserMemory context margin (app-scoped + bigram + global + negative skipped feedback)
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text)
            let marginScore = (!forgotten && hasUserMargins)
                ? userContextMargin(rawCode: rawLower, candidateText: fc.text, segments: segs, context: context, snapshot: memSnap)
                : 0.0
            let cacheScore = (!forgotten && hasActiveTopics)
                ? memSnap.cacheBonus(forCandidateText: fc.text, segments: segs)
                : 0.0

            // Hard CN-Hijack Guard (with explicit exemptions for user-preferred / topic-cached / englishHeavy / typo-rescued EN)
            if rescorerScores != nil, idx < rescorerCount, top1IsPureCn, fc.hasEn, decoderEnMargin < cnHijackMargin {
                let exempt = fc.bypassHijackGuard
                    || marginScore > 0.4
                    || cacheScore > 0.4
                    || (context.appPrior == .englishHeavy && isKnownCleanEn)
                if !exempt {
                    score -= 100.0
                }
            }

            // App language prior soft bias (gentle when no memory, strong enough to disambiguate short tokens like UI/TS/Go/code)
            if context.appPrior == .englishHeavy {
                if isKnownCleanEn {
                    let isPureShortEn = (fc.cnRatio == 0.0 && rawCode.count <= 6)
                    score += isPureShortEn ? 2.1 : 1.15
                }
            } else if context.appPrior == .chineseHeavy {
                if !fc.hasEn {
                    score += 0.9
                } else if rawCode.count <= 5 && marginScore <= 0.0 {
                    score -= 1.2
                }
            }

            // Apply UserMemory signals cleanly without letting global userFreq override negative feedback or app isolation
            if !forgotten {
                if marginScore != 0.0 {
                    score += marginScore * 3.5
                }
                if cacheScore > 0.0 {
                    score += cacheScore * 4.8
                }
                if let boostRec = userBoosts[fc.text], boostRec.count > 0 {
                    if marginScore >= 0.0 {
                        let baseFreqBoost = (marginScore > 0.0)
                            ? (1.5 + log1p(Double(boostRec.count)) * 1.0)
                            : (5.5 + log1p(Double(boostRec.count)) * 2.2)
                        score += baseFreqBoost
                    }
                }
            } else {
                score -= 50.0
            }

            let cand = Candidate(
                text: fc.text,
                rawCode: rawCode,
                score: score,
                source: isRescored ? .neuralRescorer : .neuralDecoder,
                segments: segs,
                consumedCodeLength: fc.consumedCodeLength
            )
            let isIncomplete = hasFullSpanCandidate && fc.consumedCodeLength < rawCode.count
            let tier: Int
            if forgotten || isIncomplete {
                tier = 4
            } else if isRescored {
                // Keep Stage-2 rescored candidates in Tier 1 (except hijack-guarded EN penalized by -100)
                tier = (score < -80.0) ? 3 : 1
            } else if isTwoKey {
                // On 2-key single syllables without rescorer, verified chars/EN stay in Tier 1; synthetic junk drops to Tier 3.
                tier = (isVerifiedLex || isKnownCleanEn) ? 1 : 3
            } else if isVerifiedLex {
                tier = 2
            } else {
                tier = 3
            }
            scored.append((cand, tier, score, forgotten, isIncomplete, idx))
        }

        // Append remaining full-span dictionary candidates for rich paging BEFORE single-char prefixes:
        // Verified exact dictionary entries enter Tier 2 (strictly ahead of unrescored synthetic FSA splices in Tier 3),
        // preserving their corpus frequency + UserMemory order (`fb.score`).
        var existingTexts = Set(scored.map { $0.cand.text })
        let tailBaseScore = (scored.map(\.finalScore).min() ?? 0.0) - 0.5
        for (fbIdx, fb) in fallbackFullSpan.enumerated() where existingTexts.insert(fb.text).inserted {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text)
            let isIncomplete = hasFullSpanCandidate && fb.consumedCodeLength < rawCode.count
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fb.text)
            let tier: Int
            let fbScore: Double
            if forgotten || isIncomplete {
                tier = 4
                fbScore = (tailBaseScore - Double(fbIdx) * 0.15) - (forgotten ? 50.0 : 0.0)
            } else if isVerifiedLex {
                tier = 2
                fbScore = fb.score
            } else {
                tier = 3
                fbScore = tailBaseScore - Double(fbIdx) * 0.15
            }
            scored.append((fb, tier, fbScore, forgotten, isIncomplete, 1000 + fbIdx))
        }

        // Inject explicit 1-shot user-memorized phrase (or app-scoped positive margin entry) if not already present
        var seenTexts = Set(scored.map { $0.cand.text })
        for (uText, uRec) in userBoosts where uRec.count > 0 && !seenTexts.contains(uText) {
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: uText) { continue }
            let topScore = scored.map(\.finalScore).max() ?? 0.0
            let uScore = topScore + 2.0 + log1p(Double(uRec.count))
            let cand = Candidate(
                text: uText,
                rawCode: rawCode,
                score: uScore,
                source: .lexicon,
                segments: Self.buildSegments(text: uText, rawCode: rawCode),
                consumedCodeLength: rawCode.count
            )
            scored.append((cand, 0, uScore, false, false, -1))
            seenTexts.insert(uText)
        }

        scored.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.incompleteTail != $1.incompleteTail { return !$0.incompleteTail }
            if $0.tier != $1.tier { return $0.tier < $1.tier }
            if $0.finalScore != $1.finalScore { return $0.finalScore > $1.finalScore }
            return $0.origIdx < $1.origIdx
        }

        let result = Array(scored.prefix(limit).map(\.cand))

        // Preserve partial-prefix & deep single-char homophone paging UX when typing 3+ key inputs in IMKit
        if includePrefixes, rawCode.count >= 3 {
            let prefixFallback = fallback.decoder.interleavePrefixCandidates(
                rawCode: rawCode,
                context: context,
                fullSpanCandidates: result,
                limit: limit
            )
            return prefixFallback
        }

        return result
        #else
        return fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        #endif
    }

    #if canImport(CoreML)
    private func decodeSingleKey(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
        let base = fallback.decode(rawCode: rawCode, context: context, limit: max(limit, 12), includePrefixes: false)
        guard base.count >= 2 else { return Array(base.prefix(limit)) }

        let trimmedCtx = context.precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedCtx.isEmpty, let rescorer else {
            return Array(base.prefix(limit))
        }

        // Only rescore single-char CJK candidates with the neural rescorer when context exists, while strictly respecting
        // explicit user memory preferences so 1-shot single-key corrections are never overridden.
        let memSnap = userMemory.snapshot()
        let rawLower = rawCode.lowercased()
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasUserPref = !userBoosts.isEmpty || memSnap.mayHaveMarginCode(length: 1)
        if hasUserPref {
            return Array(base.prefix(limit))
        }

        let scoreN = min(base.count, rescorer.batchSize)
        guard let lmScores = rescorer.scoreCandidates(
            context: trimmedCtx,
            candidates: base.prefix(scoreN).map(\.text)
        ), lmScores.count == scoreN, let maxLM = lmScores.max() else {
            return Array(base.prefix(limit))
        }

        let baseTop = base[0].score
        var rescored: [(cand: Candidate, score: Double, forgotten: Bool, idx: Int)] = []
        rescored.reserveCapacity(base.count)
        for (i, c) in base.enumerated() {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: c.text)
            let priorNorm = c.score - baseTop // <= 0
            let isAsciiSingle = (c.text.count == 1 && (c.text.first?.isASCII ?? false))
            var combined: Double
            if i < scoreN {
                let lmDelta = lmScores[i] - maxLM
                // Blend corpus frequency prior with neural context probability (suppress raw single ASCII letter in CN ctx)
                combined = 0.55 * priorNorm + 0.55 * lmDelta - (isAsciiSingle ? 2.5 : 0.0)
            } else {
                combined = priorNorm - 6.0
            }
            if forgotten { combined -= 50.0 }
            rescored.append((c, combined, forgotten, i))
        }
        rescored.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.idx < $1.idx
        }
        return Array(rescored.prefix(limit).map(\.cand))
    }

    /// Layer 1 helper: reject malformed mixed-case English permutations (e.g. `JsON`, `jSON`, `HTtP`, `ShADCN`)
    /// while preserving all-lower, TitleCase, ALL-CAPS, explicit user Shift typing, and exact canonical lexicon spellings
    /// (e.g. `PyTorch`, `SwiftUI`, `JavaScript`, `macOS`, `iOS`, `ShadCN`).
    private func hasMalformedEnglishCasing(_ text: String, rawCode: String) -> Bool {
        func isValidTokenCasing(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            var allLower = true
            var allUpper = true
            var isTitle = true
            for (idx, ch) in w.enumerated() {
                if ch.isUppercase {
                    allLower = false
                    if idx > 0 { isTitle = false }
                } else if ch.isLowercase {
                    allUpper = false
                    if idx == 0 { isTitle = false }
                } else {
                    allLower = false
                    allUpper = false
                    isTitle = false
                }
            }
            if allLower || allUpper || isTitle { return true }
            if rawCode.contains(w) { return true }
            let lower = w.lowercased()
            if let mmap = fallback.mmapLexicon {
                for e in mmap.lookupEnglish(key: lower, limit: 6) where e.text == w {
                    return true
                }
            }
            if let lex = fallback.lexicon {
                for e in lex.lookupEnglish(key: lower, limit: 6) where e.text == w {
                    return true
                }
            }
            // Allow valid PascalCase/camelCase compounds of 2+ known words (e.g. SwiftUI -> Swift + UI, CoreML -> Core + ML)
            // while rejecting malformed 1-2 char splits like `jSON`, `HtTP`, `ShAdCN`.
            var parts: [String] = []
            var cur = ""
            var prevWasLower = false
            for ch in w {
                if ch.isUppercase && prevWasLower && !cur.isEmpty {
                    parts.append(cur)
                    cur = String(ch)
                } else {
                    cur.append(ch)
                }
                prevWasLower = ch.isLowercase
            }
            if !cur.isEmpty { parts.append(cur) }
            if parts.count >= 2 && parts[0].count >= 3 && parts.enumerated().allSatisfy({ idx, p in
                let pAllLower = p.allSatisfy(\.isLowercase)
                let pAllUpper = p.allSatisfy(\.isUppercase)
                let pTitle = p.first?.isUppercase == true && p.dropFirst().allSatisfy(\.isLowercase)
                guard pAllLower || pAllUpper || pTitle else { return false }
                let pl = p.lowercased()
                let isKnownEn = !(fallback.mmapLexicon?.lookupEnglish(key: pl, limit: 1).isEmpty ?? true)
                    || !(fallback.lexicon?.lookupEnglish(key: pl, limit: 1).isEmpty ?? true)
                if idx > 0 && p.count == 2 && pAllUpper && isKnownEn {
                    return true
                }
                return p.count >= 3 && isKnownEn
            }) {
                return true
            }
            return false
        }

        var token = ""
        for ch in text {
            if ch.isASCII && ch.isLetter {
                token.append(ch)
            } else if !token.isEmpty {
                if !isValidTokenCasing(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        if !token.isEmpty && !isValidTokenCasing(token) { return true }
        return false
    }

    /// Filter malformed mixed-case English beams and cap case-variants of the same lowercased hypothesis
    /// at 2 forms so Stage 2 rescorer slots & display slots evaluate distinct semantic hypotheses.
    private func sanitizeAndDeduplicateFsaCandidates(_ cands: [FsaCandidate], rawCode: String) -> [FsaCandidate] {
        var cleaned: [FsaCandidate] = []
        cleaned.reserveCapacity(cands.count)
        var caseGroupCounts: [String: Int] = [:]
        for fc in cands {
            if fc.hasEn && hasMalformedEnglishCasing(fc.text, rawCode: rawCode) {
                continue
            }
            // Reject dangling `CJK + single isolated ASCII letter` tails (e.g. `对L`, `按N`, `按n` on all-lowercase odd codes)
            // unless the user explicitly typed uppercase in `rawCode`.
            if fc.hasEn && !rawCode.contains(where: \.isUppercase)
                && fc.text.contains(where: MixedTextFormatter.isCJK)
                && Self.endsWithIsolatedSingleAsciiLetter(fc.text)
            {
                continue
            }
            let key = fc.hasEn ? fc.text.lowercased() : fc.text
            let count = caseGroupCounts[key, default: 0]
            if fc.hasEn && count >= 2 {
                continue
            }
            caseGroupCounts[key] = count + 1
            cleaned.append(fc)
        }
        return cleaned.isEmpty ? cands : cleaned
    }

    /// Returns true if `text` ends with a single isolated ASCII letter (e.g. `"y"`, `"L"`, `"B "`),
    /// preventing FSA tail 1-key jianpin from creating garbage hybrid fragments like `y成`, `L 下`, `B个`.
    private static func endsWithIsolatedSingleAsciiLetter(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        var asciiRun = 0
        for ch in trimmed.reversed() {
            if ch.isASCII && ch.isLetter {
                asciiRun += 1
            } else {
                break
            }
        }
        return asciiRun == 1
    }

    /// Check whether `text` contains any multi-character ASCII alphabetic token unknown to English lexicons/hotwords.
    private func hasUnknownEnglishToken(_ text: String) -> Bool {
        var token = ""
        func isKnownWord(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            let lower = w.lowercased()
            if let mmap = fallback.mmapLexicon, !mmap.lookupEnglish(key: lower, limit: 1).isEmpty {
                return true
            }
            if let lex = fallback.lexicon, !lex.lookupEnglish(key: lower, limit: 1).isEmpty {
                return true
            }
            // Allow common camelCase / PascalCase compounds when split parts are known (e.g. SwiftUI -> swift + ui)
            if w.contains(where: \.isUppercase) && w.contains(where: \.isLowercase) {
                var parts: [String] = []
                var cur = ""
                var prevWasLower = false
                for ch in w {
                    if ch.isUppercase && prevWasLower && !cur.isEmpty {
                        parts.append(cur.lowercased())
                        cur = String(ch)
                    } else {
                        cur.append(ch)
                    }
                    prevWasLower = ch.isLowercase
                }
                if !cur.isEmpty { parts.append(cur.lowercased()) }
                if parts.count >= 2 && parts.allSatisfy({ p in
                    p.count <= 2
                        || !(fallback.mmapLexicon?.lookupEnglish(key: p, limit: 1).isEmpty ?? true)
                        || !(fallback.lexicon?.lookupEnglish(key: p, limit: 1).isEmpty ?? true)
                }) {
                    return true
                }
            }
            return false
        }

        for ch in text {
            if ch.isASCII && ch.isLetter {
                token.append(ch)
            } else if !token.isEmpty {
                if !isKnownWord(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        if !token.isEmpty && !isKnownWord(token) { return true }
        return false
    }

    private func userContextMargin(
        rawCode: String,
        candidateText: String,
        segments: [DecodedSegment],
        context: TypingContext,
        snapshot: UserMemorySnapshot
    ) -> Double {
        let fullMargin = snapshot.contextMarginBonus(
            rawCode: rawCode,
            text: candidateText,
            precedingText: context.precedingText,
            appPrior: context.appPrior
        )
        if fullMargin != 0.0 || segments.count <= 1 { return fullMargin }
        var segMargin = 0.0
        var prefix = context.precedingText
        let isMultiSyllable = rawCode.count > 2
        for seg in segments {
            let requireBigramOnly = isMultiSyllable && !seg.isEnglish && seg.rawSlice.count <= 2
            segMargin += snapshot.contextMarginBonus(
                rawCode: seg.rawSlice,
                text: seg.text,
                precedingText: prefix,
                appPrior: context.appPrior,
                bigramOnly: requireBigramOnly
            )
            prefix = String((prefix + seg.text).suffix(64))
        }
        return segMargin
    }
    #endif

    public func recordSelection(rawCode: String, selectedText: String) {
        fallback.recordSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        fallback.revertSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        fallback.forgetSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        fallback.recordSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        fallback.revertSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func observeTopicText(_ text: String) {
        fallback.observeTopicText(text)
    }

    // MARK: - Stage 1 Neural Decoder ANE Forward + Zero-Centered Bigram-Coupled 4-State FSA

    #if canImport(CoreML)
    private func runDecoderAndFSA(rawCode: String, context: String, beamSize: Int) -> [FsaCandidate] {
        let rawChars = Array(rawCode.prefix(Self.maxKeys))
        let L = rawChars.count
        let ctxChars = Array(context.suffix(Self.maxCtx))
        let ctxPad = Self.maxCtx - ctxChars.count

        predictLock.lock()

        let encPtr = encIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: Self.encLen)
        let shPtr = shiftIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: Self.encLen)
        let pbPtr = padBiasArray.dataPointer.bindMemory(to: Float32.self, capacity: Self.encLen)

        for i in 0..<Self.maxCtx {
            if i < ctxPad {
                encPtr[i] = Self.padID
                pbPtr[i] = -10000.0
            } else {
                let ch = ctxChars[i - ctxPad]
                encPtr[i] = tokToID[ch] ?? Self.unkID
                pbPtr[i] = 0.0
            }
            shPtr[i] = 0
        }
        encPtr[Self.maxCtx] = Self.sepID
        shPtr[Self.maxCtx] = 0
        pbPtr[Self.maxCtx] = 0.0

        var lowerBytes = [UInt8]()
        lowerBytes.reserveCapacity(L)
        for i in 0..<Self.maxKeys {
            let slot = Self.maxCtx + 1 + i
            if i < L {
                let ch = rawChars[i]
                let isUpper = ch.isASCII && ch.isUppercase
                let lowCh = isUpper ? Character(ch.lowercased()) : ch
                encPtr[slot] = tokToID[lowCh] ?? Self.unkID
                shPtr[slot] = isUpper ? 1 : 0
                pbPtr[slot] = 0.0
                lowerBytes.append(lowCh.asciiValue ?? UInt8(ascii: "?"))
            } else {
                encPtr[slot] = Self.padID
                shPtr[slot] = 0
                pbPtr[slot] = -10000.0
            }
        }

        let copied: (modeBuf: [Float32], spaceBuf: [Float32], cnIsFP16: Bool, cnFP16Buf: [Float16], cnFP32Buf: [Float32])? = autoreleasepool {
            guard let out = try? decoderModel.prediction(from: inputProvider),
                  let modeArr = out.featureValue(for: "mode_logp")?.multiArrayValue,
                  let spaceArr = out.featureValue(for: "space_logp")?.multiArrayValue,
                  let cnArr = out.featureValue(for: "cn_delta")?.multiArrayValue else {
                return nil
            }

            // Copy only active [L, ...] slices and immediately release CoreML E5 IOSurface buffers
            let modePtr = modeArr.dataPointer.bindMemory(to: Float32.self, capacity: Self.maxKeys * 6)
            let spacePtr = spaceArr.dataPointer.bindMemory(to: Float32.self, capacity: Self.maxKeys * 2)
            let modeBuf = Array(UnsafeBufferPointer(start: modePtr, count: L * 6))
            let spaceBuf = Array(UnsafeBufferPointer(start: spacePtr, count: L * 2))

            let cnIsFP16 = (cnArr.dataType == .float16)
            let cnFP16Buf: [Float16]
            let cnFP32Buf: [Float32]
            if cnIsFP16 {
                let ptr = cnArr.dataPointer.bindMemory(to: Float16.self, capacity: Self.maxKeys * vocabSize)
                cnFP16Buf = Array(UnsafeBufferPointer(start: ptr, count: L * vocabSize))
                cnFP32Buf = []
            } else {
                let ptr = cnArr.dataPointer.bindMemory(to: Float32.self, capacity: Self.maxKeys * vocabSize)
                cnFP16Buf = []
                cnFP32Buf = Array(UnsafeBufferPointer(start: ptr, count: L * vocabSize))
            }
            return (modeBuf, spaceBuf, cnIsFP16, cnFP16Buf, cnFP32Buf)
        }
        predictLock.unlock()

        guard let copied else { return [] }
        let modeBuf = copied.modeBuf
        let spaceBuf = copied.spaceBuf
        let cnIsFP16 = copied.cnIsFP16
        let cnFP16Buf = copied.cnFP16Buf
        let cnFP32Buf = copied.cnFP32Buf

        @inline(__always)
        func cnDelta(_ t: Int, _ tid: Int) -> Double {
            let idx = t * vocabSize + tid
            return cnIsFP16 ? Double(cnFP16Buf[idx]) : Double(cnFP32Buf[idx])
        }

        return fsaBeamDecode(
            lowerBytes: lowerBytes,
            modeBuf: modeBuf,
            spaceBuf: spaceBuf,
            cnDelta: cnDelta,
            beamSize: beamSize
        )
    }

    private func fsaBeamDecode(
        lowerBytes: [UInt8],
        modeBuf: [Float32],
        spaceBuf: [Float32],
        cnDelta: (Int, Int) -> Double,
        beamSize: Int
    ) -> [FsaCandidate] {
        let L = lowerBytes.count
        let perSylTopK = (L <= 2) ? 16 : (L <= 4 ? 8 : 6)
        let lexBgWeight = 0.18
        let lexPhWeight = 0.45
        let tailJianpinPenalty = -0.45

        var beams: [BeamHyp] = [
            BeamHyp(
                score: 0.0, text: "", inCnCont: false, pendingInit: 0,
                lastCjkID: 0, tailCjk: TailScalars(), hasEn: false, nSwitches: 0,
                nSpaces: 0, lexScore: 0.0, lastScript: 0
            )
        ]

        // Reusable per-step cache of top-K CN candidates keyed by `(pendingInit << 8) | bCh`.
        // All ~20 beams at step `t` typically share 1-2 spKeys, avoiding 20x redundant sorting!
        var stepCnCache: [UInt16: [(Int, Double)]] = [:]
        stepCnCache.reserveCapacity(8)

        for t in 0..<L {
            let bCh = lowerBytes[t]
            let isLast = (t == L - 1)
            let isAlpha = (bCh >= UInt8(ascii: "a") && bCh <= UInt8(ascii: "z"))
            let mBase = t * 6
            let sBase = t * 2

            let mCnCont = Double(modeBuf[mBase + Self.modeCnCont])
            let mCnEmit = Double(modeBuf[mBase + Self.modeCnEmit])
            let mEnLower = Double(modeBuf[mBase + Self.modeEnLower])
            let mEnUpper = Double(modeBuf[mBase + Self.modeEnUpper])
            let mCnPunct = Double(modeBuf[mBase + Self.modeCnPunct])
            let mSkip = Double(modeBuf[mBase + Self.modeSkip])

            let spOptions: [(Int, Double)]
            if t == 0 {
                spOptions = [(0, 0.0)]
            } else {
                let sp0 = Double(spaceBuf[sBase])
                let sp1 = Double(spaceBuf[sBase + 1])
                if abs(sp0 - sp1) < 2.5 {
                    spOptions = [(0, sp0), (1, sp1)]
                } else if sp0 >= sp1 {
                    spOptions = [(0, sp0)]
                } else {
                    spOptions = [(1, sp1)]
                }
            }

            stepCnCache.removeAll(keepingCapacity: true)
            var nextBeams: [BeamHyp] = []
            nextBeams.reserveCapacity(beams.count * 8)

            for b in beams {
                if b.inCnCont {
                    let key: UInt16 = (UInt16(b.pendingInit) << 8) | UInt16(bCh)
                    let candCjk: [(Int, Double)]
                    if let cached = stepCnCache[key] {
                        candCjk = cached
                    } else {
                        var built: [(Int, Double)] = []
                        built.reserveCapacity(perSylTopK + 3)
                        if let exactIDs = spToIDsByKey[key], !exactIDs.isEmpty {
                            // O(M) top-K insertion without allocating/sorting full homophone array
                            for tid in exactIDs {
                                let sc = cnDelta(t, tid)
                                if built.count < perSylTopK {
                                    built.append((tid, sc))
                                    var idx = built.count - 1
                                    while idx > 0 && built[idx].1 > built[idx - 1].1 {
                                        built.swapAt(idx, idx - 1)
                                        idx -= 1
                                    }
                                } else if sc > built[perSylTopK - 1].1 {
                                    built[perSylTopK - 1] = (tid, sc)
                                    var idx = perSylTopK - 1
                                    while idx > 0 && built[idx].1 > built[idx - 1].1 {
                                        built.swapAt(idx, idx - 1)
                                        idx -= 1
                                    }
                                }
                            }
                        }
                        if built.count < 3 || (built.first.map { $0.1 < -2.5 } ?? true) {
                            var seen = Set(built.map(\.0))
                            var softTop: [(Int, Double)] = []
                            softTop.reserveCapacity(3)
                            if let nbs = softNeighborsByKey[key] {
                                for nb in nbs {
                                    if let nbIDs = spToIDsByKey[nb.nbKey] {
                                        for tid in nbIDs where seen.insert(tid).inserted {
                                            let sc = cnDelta(t, tid) + nb.geoPenalty
                                            if softTop.count < 3 {
                                                softTop.append((tid, sc))
                                                var idx = softTop.count - 1
                                                while idx > 0 && softTop[idx].1 > softTop[idx - 1].1 {
                                                    softTop.swapAt(idx, idx - 1)
                                                    idx -= 1
                                                }
                                            } else if sc > softTop[2].1 {
                                                softTop[2] = (tid, sc)
                                                var idx = 2
                                                while idx > 0 && softTop[idx].1 > softTop[idx - 1].1 {
                                                    softTop.swapAt(idx, idx - 1)
                                                    idx -= 1
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            built.append(contentsOf: softTop)
                        }
                        stepCnCache[key] = built
                        candCjk = built
                    }

                    let emitBase = b.score + mCnEmit
                    for (tid, deltaLP) in candCjk {
                        let hanzi = idToTok[tid]
                        var newTail = b.tailCjk
                        let sc = idToFirstScalar[tid]
                        if sc != 0 {
                            newTail.append(sc)
                        }
                        let bgS = b.lastCjkID > 0 ? bigramLift(b.lastCjkID, tid) : 0.0
                        let phS = phraseTrie.longestSuffixBonus(newTail)
                        let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                        nextBeams.append(BeamHyp(
                            score: emitBase + deltaLP + stepLex,
                            text: b.text + hanzi,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: tid,
                            tailCjk: newTail,
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: b.nSpaces,
                            lexScore: b.lexScore + stepLex,
                            lastScript: 1
                        ))
                    }
                    continue
                }

                for (spFlag, spLP) in spOptions {
                    let addSpace = (spFlag == 1 && !b.text.isEmpty)
                    let prefixText = addSpace ? (b.text + " ") : b.text
                    let nextSpaces = b.nSpaces + (addSpace ? 1 : 0)

                    // 1. CN_CONT (never insert space between adjacent CN characters!)
                    if isAlpha, let initIDs = initToIDs[bCh], !(spFlag == 1 && b.lastScript == 1) {
                        let sw = b.nSwitches + (b.lastScript == 2 ? 1 : 0)
                        nextBeams.append(BeamHyp(
                            score: b.score + mCnCont + spLP,
                            text: prefixText,
                            inCnCont: true,
                            pendingInit: bCh,
                            lastCjkID: spFlag == 0 ? b.lastCjkID : 0,
                            tailCjk: spFlag == 0 ? b.tailCjk : TailScalars(),
                            hasEn: b.hasEn,
                            nSwitches: sw,
                            nSpaces: nextSpaces,
                            lexScore: b.lexScore,
                            lastScript: 1
                        ))

                        // 1b. Tail 1-key jianpin CN_EMIT (odd-length prefixes like dvl -> 对了, nihkw -> 你好我).
                        // Neural decoder's cn_delta is only supervised on even CN_EMIT steps, so score trailing 1-key
                        // completions using lexicon bigram/phrase continuity + corpus frequency rank instead of noisy cn_delta.
                        if isLast {
                            let jpBase = b.score + mCnCont + spLP + tailJianpinPenalty
                            if b.lastCjkID > 0 {
                                var scoredTail: [(tid: Int, stepLex: Double, sortScore: Double, newTail: TailScalars)] = []
                                scoredTail.reserveCapacity(16)
                                let maxScan = min(initIDs.count, 160)
                                for rank in 0..<maxScan {
                                    let tid = initIDs[rank]
                                    let sc = idToFirstScalar[tid]
                                    guard sc != 0 else { continue }
                                    var newTail = b.tailCjk
                                    newTail.append(sc)
                                    let bgS = bigramLift(b.lastCjkID, tid)
                                    let phS = phraseTrie.longestSuffixBonus(newTail)
                                    let hasLexSupport = (phS > 0.0 || bgS >= 0.6)
                                    if !hasLexSupport && rank >= 2 { continue }
                                    let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                                    let freqPrior = -0.28 * log1p(Double(rank))
                                    let supportPenalty = hasLexSupport ? 0.0 : -1.8
                                    let sortScore = stepLex + freqPrior + supportPenalty
                                    scoredTail.append((tid, stepLex, sortScore, newTail))
                                }
                                scoredTail.sort { $0.sortScore > $1.sortScore }
                                for item in scoredTail.prefix(4) {
                                    let hanzi = idToTok[item.tid]
                                    nextBeams.append(BeamHyp(
                                        score: jpBase + item.sortScore,
                                        text: prefixText + hanzi,
                                        inCnCont: false,
                                        pendingInit: 0,
                                        lastCjkID: item.tid,
                                        tailCjk: item.newTail,
                                        hasEn: b.hasEn,
                                        nSwitches: sw,
                                        nSpaces: nextSpaces,
                                        lexScore: b.lexScore + item.stepLex,
                                        lastScript: 1
                                    ))
                                }
                            } else if !Self.endsWithIsolatedSingleAsciiLetter(b.text) {
                                // Leading single-key or first Chinese initial right after a valid English/punct span (e.g. "PyTorch x"):
                                // forbid after an isolated 1-letter ASCII fragment (`y`, `L`, `B`) to eliminate `y成`/`L 下`/`B个` junk.
                                let maxChars = (L == 1) ? 8 : 3
                                let initChar = Character(UnicodeScalar(bCh))
                                let lexInitials = fallback.mmapLexicon?.lookupChineseInitial(initial: initChar, limit: maxChars) ?? []
                                if !lexInitials.isEmpty {
                                    for (rank, entry) in lexInitials.enumerated() {
                                        guard let ch = entry.text.first, let sc = entry.text.unicodeScalars.first?.value else { continue }
                                        let tid = Int(tokToID[ch] ?? 0)
                                        let freqPrior = -0.25 * log1p(Double(rank))
                                        var ts = TailScalars()
                                        ts.append(sc)
                                        nextBeams.append(BeamHyp(
                                            score: (L == 1 ? (b.score + mCnCont + spLP - 0.10) : jpBase) + freqPrior,
                                            text: prefixText + entry.text,
                                            inCnCont: false,
                                            pendingInit: 0,
                                            lastCjkID: tid,
                                            tailCjk: ts,
                                            hasEn: b.hasEn,
                                            nSwitches: sw,
                                            nSpaces: nextSpaces,
                                            lexScore: b.lexScore,
                                            lastScript: 1
                                        ))
                                    }
                                } else {
                                    for rank in 0..<min(initIDs.count, maxChars) {
                                        let tid = initIDs[rank]
                                        let hanzi = idToTok[tid]
                                        let sc = idToFirstScalar[tid]
                                        guard sc != 0 else { continue }
                                        let freqPrior = -0.25 * log1p(Double(rank))
                                        var ts = TailScalars()
                                        ts.append(sc)
                                        nextBeams.append(BeamHyp(
                                            score: (L == 1 ? (b.score + mCnCont + spLP - 0.10) : jpBase) + freqPrior,
                                            text: prefixText + hanzi,
                                            inCnCont: false,
                                            pendingInit: 0,
                                            lastCjkID: tid,
                                            tailCjk: ts,
                                            hasEn: b.hasEn,
                                            nSwitches: sw,
                                            nSpaces: nextSpaces,
                                            lexScore: b.lexScore,
                                            lastScript: 1
                                        ))
                                    }
                                }
                            }
                        }
                    }

                    // 2. EN_LOWER (exact hard copy)
                    let swEn = b.nSwitches + (b.lastScript == 1 ? 1 : 0)
                    let lowChar = String(UnicodeScalar(bCh))
                    nextBeams.append(BeamHyp(
                        score: b.score + mEnLower + spLP,
                        text: prefixText + lowChar,
                        inCnCont: false,
                        pendingInit: 0,
                        lastCjkID: 0,
                        tailCjk: TailScalars(),
                        hasEn: true,
                        nSwitches: swEn,
                        nSpaces: nextSpaces,
                        lexScore: b.lexScore,
                        lastScript: 2
                    ))

                    // 3. EN_UPPER (exact hard copy uppercase)
                    if isAlpha, mEnUpper > -5.0 {
                        let upChar = String(UnicodeScalar(bCh - 32))
                        nextBeams.append(BeamHyp(
                            score: b.score + mEnUpper + spLP,
                            text: prefixText + upChar,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: 0,
                            tailCjk: TailScalars(),
                            hasEn: true,
                            nSwitches: swEn,
                            nSpaces: nextSpaces,
                            lexScore: b.lexScore,
                            lastScript: 2
                        ))
                    }

                    // 4. CN_PUNCT
                    if let cnP = Self.asciiToCnPunct[bCh], mCnPunct > -4.5 {
                        nextBeams.append(BeamHyp(
                            score: b.score + mCnPunct + spLP,
                            text: prefixText + cnP,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: 0,
                            tailCjk: TailScalars(),
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: nextSpaces,
                            lexScore: b.lexScore,
                            lastScript: 1
                        ))
                    }

                    // 5. SKIP
                    if mSkip > -2.5 {
                        nextBeams.append(BeamHyp(
                            score: b.score + mSkip,
                            text: b.text,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: b.lastCjkID,
                            tailCjk: b.tailCjk,
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: b.nSpaces,
                            lexScore: b.lexScore,
                            lastScript: b.lastScript
                        ))
                    }
                }
            }

            if nextBeams.isEmpty { break }

            // Deduplicate by (text, inCnCont, pendingInit)
            struct BeamKey: Hashable {
                let text: String
                let inCnCont: Bool
                let pendingInit: UInt8
            }
            var bestMap: [BeamKey: BeamHyp] = [:]
            bestMap.reserveCapacity(nextBeams.count)
            for h in nextBeams {
                let k = BeamKey(text: h.text, inCnCont: h.inCnCont, pendingInit: h.pendingInit)
                if let prev = bestMap[k] {
                    if h.score > prev.score { bestMap[k] = h }
                } else {
                    bestMap[k] = h
                }
            }

            let sortedAll = bestMap.values.sorted { $0.score > $1.score }
            var selected: [BeamHyp] = []
            selected.reserveCapacity(beamSize)
            var used = Set<BeamKey>()

            func appendUnique(_ h: BeamHyp) {
                let k = BeamKey(text: h.text, inCnCont: h.inCnCont, pendingInit: h.pendingInit)
                if used.insert(k).inserted { selected.append(h) }
            }

            // Mode-stratified beam reservation (at least 8 pure-CN + 4 EN/Mixed)
            var cnQ = 0
            for h in sortedAll where !h.hasEn {
                appendUnique(h)
                cnQ += 1
                if cnQ >= 8 { break }
            }
            var enQ = 0
            for h in sortedAll where h.hasEn {
                appendUnique(h)
                enQ += 1
                if enQ >= 4 { break }
            }
            for h in sortedAll {
                if selected.count >= beamSize { break }
                appendUnique(h)
            }
            beams = selected
        }

        // Final text merge
        var finalMap: [String: BeamHyp] = [:]
        for b in beams {
            let txt = b.text.trimmingCharacters(in: .whitespaces)
            guard !txt.isEmpty else { continue }
            if let prev = finalMap[txt] {
                if b.score > prev.score { finalMap[txt] = b }
            } else {
                finalMap[txt] = b
            }
        }

        return finalMap.values.sorted { $0.score > $1.score }.prefix(beamSize).map { b in
            let txt = b.text.trimmingCharacters(in: .whitespaces)
            let cjkCount = txt.filter(MixedTextFormatter.isCJK).count
            let cnRatio = Double(cjkCount) / Double(max(1, txt.count))
            // A beam ending in `inCnCont` has an uncommitted trailing initial key, so it consumes `L - 1` keys.
            let consumed = (b.inCnCont && L > 1) ? (L - 1) : L
            return FsaCandidate(
                text: txt,
                decoderScore: b.score,
                lexScore: b.lexScore,
                hasEn: b.hasEn,
                nSwitches: b.nSwitches,
                nSpaces: b.nSpaces,
                cnRatio: cnRatio,
                consumedCodeLength: consumed
            )
        }
    }

    @inline(__always)
    private func bigramLift(_ prevID: Int, _ currID: Int) -> Double {
        let key = (UInt32(prevID) << 16) | UInt32(currID)
        guard let lp = bigramLP[key] else { return 0.0 }
        return max(0.0, Double(lp) - defaultBgLP)
    }

    private func warmup() {
        _ = runDecoderAndFSA(rawCode: "nihk", context: "", beamSize: 4)
    }
    #endif

    // MARK: - Helpers

    private static func buildSegments(text: String, rawCode: String) -> [DecodedSegment] {
        var segs: [DecodedSegment] = []
        var cur = ""
        var curIsEn: Bool? = nil
        for ch in text {
            if ch == " " {
                if !cur.isEmpty, let isEn = curIsEn {
                    segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: isEn))
                    cur = ""
                    curIsEn = nil
                }
                continue
            }
            let isEn = ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "." || ch == "_" || ch == ":")
            if let prev = curIsEn, prev != isEn {
                segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: prev))
                cur = String(ch)
                curIsEn = isEn
            } else {
                cur.append(ch)
                curIsEn = isEn
            }
        }
        if !cur.isEmpty, let isEn = curIsEn {
            segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: isEn))
        }
        return segs.isEmpty ? [DecodedSegment(rawSlice: rawCode, text: text, isEnglish: false)] : segs
    }

    private static func loadLexiconBinary(url: URL) -> (Double, [UInt32: Float], [String: Float]) {
        guard let data = try? Data(contentsOf: url), data.count >= 12 else {
            return (-8.5, [:], [:])
        }
        return data.withUnsafeBytes { raw -> (Double, [UInt32: Float], [String: Float]) in
            // Prebuilt decoder_lexicon.bin on disk uses the "G15L" binary format magic header.
            guard let base = raw.baseAddress,
                  raw[0] == UInt8(ascii: "G"), raw[1] == UInt8(ascii: "1"),
                  raw[2] == UInt8(ascii: "5"), raw[3] == UInt8(ascii: "L") else {
                return (-8.5, [:], [:])
            }
            var off = 4
            let defBg = Double(raw.loadUnaligned(fromByteOffset: off, as: Float32.self))
            off += 4
            let nBg = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
            off += 4

            var bgMap: [UInt32: Float] = [:]
            bgMap.reserveCapacity(nBg)
            for _ in 0..<nBg {
                guard off + 8 <= raw.count else { break }
                let k = raw.loadUnaligned(fromByteOffset: off, as: UInt32.self)
                let v = raw.loadUnaligned(fromByteOffset: off + 4, as: Float32.self)
                bgMap[k] = v
                off += 8
            }

            var phMap: [String: Float] = [:]
            if off + 4 <= raw.count {
                let nPh = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                off += 4
                phMap.reserveCapacity(nPh)
                for _ in 0..<nPh {
                    guard off + 2 <= raw.count else { break }
                    let blen = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt16.self))
                    off += 2
                    guard off + blen + 4 <= raw.count else { break }
                    let slice = UnsafeBufferPointer(start: base.advanced(by: off).assumingMemoryBound(to: UInt8.self), count: blen)
                    let word = String(decoding: slice, as: UTF8.self)
                    off += blen
                    let val = raw.loadUnaligned(fromByteOffset: off, as: Float32.self)
                    off += 4
                    phMap[word] = val
                }
            }
            return (defBg, bgMap, phMap)
        }
    }
}
