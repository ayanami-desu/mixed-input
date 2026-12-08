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

/// L1 ultra-fast (<5ms) Mixed Lattice DAG Decoder for Xiaohe Shuangpin + English + Hotwords.
/// Uses proper negative log-probability scoring so multi-character Chinese words and whole English
/// tokens naturally outrank fragmented single-character/subword splits.
public final class MixedLatticeDecoder: Sendable {
    private let scheme: ShuangpinScheme
    private let lexicon: LexiconStore
    private let formatter: MixedTextFormatter
    private let gramLM: RimeGramLM?
    private let gramWeight: Double
    private let charGramLM: RimeGramLM?
    private let charGramWeight: Double
    private let beamWidthOverride: Int?
    private let enableBeamDeduplication: Bool
    private let latticeWeights: LogLinearLatticeWeights
    private let classLM: CrossLingualClassLM?
    private let adaptiveMemory: AdaptiveUserMemory?
    private let enableFuzzyTyping: Bool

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
        lexicon: LexiconStore,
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
        self.formatter = formatter
        self.gramLM = gramLM
        self.gramWeight = gramWeight
        self.charGramLM = charGramLM
        self.charGramWeight = charGramWeight
        self.beamWidthOverride = beamWidthOverride
        self.enableBeamDeduplication = enableBeamDeduplication
        self.latticeWeights = latticeWeights
        self.classLM = classLM
        self.adaptiveMemory = adaptiveMemory
        self.enableFuzzyTyping = enableFuzzyTyping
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

    private func decodeInternal(
        rawCode: String,
        context: TypingContext,
        topK: Int,
        trackFeatures: Bool
    ) -> [DecodedCandidateWithFeatures] {
        guard !rawCode.isEmpty else { return [] }
        let chars = Array(rawCode)
        let lowerChars = Array(rawCode.lowercased())
        let n = chars.count

        let beamWidth: Int
        if let override = beamWidthOverride, override > 0 {
            beamWidth = override
        } else if topK > 15 {
            beamWidth = min(max(topK + 5, 24), 50)
        } else {
            beamWidth = (gramLM != nil) ? max(min(topK * 2, 16), 12) : max(min(topK * 2, 14), 10)
        }
        var dp: [[PathState]] = Array(repeating: [], count: n + 1)
        let initialTrailingCN = Self.trailingCJK(of: context.precedingText, maxCount: 4)
        let initialEncodedCN = (gramLM != nil && !initialTrailingCN.isEmpty)
            ? RimeGramLM.EncodedContext(text: initialTrailingCN, maxScalars: 4)
            : .empty
        dp[0] = [
            PathState(
                score: 0.0,
                segments: [],
                surfaceText: "",
                trailingChinese: initialEncodedCN,
                fuzzyPenalty: 0.0,
                classBonus: 0.0,
                hasEnglishSegment: false,
                lastSegmentWasFuzzy: false,
                gramTransitions: 0,
                gramUnmatched: 0,
                gramBonusSum: 0.0,
                segmentUserMargin: 0.0,
                cacheBonus: 0.0,
                fullUserMargin: 0.0,
                features: trackFeatures ? LatticeFeatureVector(segmentPenalty: 0.0) : nil,
                fixedOffset: 0.0
            )
        ]

        let maxCnCodeLen = 16 // up to 8 Chinese characters per lexicon word
        let maxEnLen = 24

        let effectiveGramWeight = (gramWeight != 0.8) ? gramWeight : latticeWeights.rimeGramWeight
        let lexWeight = latticeWeights.lexiconLogProb
        let segmentBasePenalty = latticeWeights.segmentPenalty
        let singleCharPenalty = (gramLM != nil)
            ? latticeWeights.singleCharCnPenalty
            : (latticeWeights.singleCharCnPenalty == -3.0 ? -4.5 : latticeWeights.singleCharCnPenalty)
        let singleCharFallbackDelta = singleCharPenalty - latticeWeights.singleCharCnPenalty
        let precedingClassSummary = classLM?.summarizePrecedingContext(context.precedingText)
        let hasPrecedingClass = precedingClassSummary?.hasClasses ?? false
        let hasActiveTopicCache = (adaptiveMemory?.topicTokenCount() ?? 0) > 0
        let activeMarginCodes: Set<String> = (latticeWeights.userMarginWeight != 0.0)
            ? (adaptiveMemory?.marginRawCodesSnapshot() ?? [])
            : []
        let hasActiveUserMargins = !activeMarginCodes.isEmpty
        let rawCodeLower = rawCode.lowercased()
        let prevWindowForBonus = String(context.precedingText.suffix(36))
        let hasPrevTechSignal = !prevWindowForBonus.isEmpty && (
            Self.hasPrecedingTechEnglishToken(prevWindowForBonus)
                || Self.techContextHints.contains(where: { prevWindowForBonus.contains($0) })
        )
        // Precompute per-index 2-char lowercase Shuangpin validity once per decode to avoid
        // repeated String/Array allocations inside the O(n * maxCnCodeLen) lattice inner loop.
        var validLowerPairAt: [Bool] = []
        if n >= 2 {
            validLowerPairAt = Array(repeating: false, count: n - 1)
            for idx in 0..<(n - 1) {
                if !chars[idx].isUppercase && !chars[idx + 1].isUppercase {
                    let pair = String(lowerChars[idx..<(idx + 2)])
                    validLowerPairAt[idx] = (scheme.decodeCode(pair) != nil)
                }
            }
        }
        // Cache weak-syllable checks across the sentence so 4-char substitution never repeats lookups.
        var weakSyllableCache: [Bool?] = Array(repeating: nil, count: n)
        func isSyllableWeakOrInvalid(at startIdx: Int) -> Bool {
            guard startIdx + 2 <= n else { return false }
            if let cached = weakSyllableCache[startIdx] {
                return cached
            }
            let weak: Bool
            if !validLowerPairAt[startIdx] {
                weak = true
            } else {
                let pair = String(lowerChars[startIdx..<(startIdx + 2)])
                let topWeight = lexicon.lookupChinese(spCode: pair, limit: 1).first?.weight ?? 0.0
                weak = topWeight < 5_000.0
            }
            weakSyllableCache[startIdx] = weak
            return weak
        }

        for i in 0..<n {
            guard !dp[i].isEmpty else { continue }
            if dp[i].count > beamWidth || (enableBeamDeduplication && dp[i].count > 1) {
                pruneBeam(&dp[i], maxCount: beamWidth)
            }
            var addedOutgoing = false
            var exact4CharPhraseHit = false
            var twoCharEntriesEmptyOrWeak = false

            // 1. Chinese Xiaohe Shuangpin edges (even lengths 2, 4, ..., 16)
            var len = 2
            while len <= maxCnCodeLen && i + len <= n {
                if validLowerPairAt[i + len - 2] {
                    let slice = String(chars[i..<(i + len)])
                    let charCount = len / 2
                    let isFullSpan = (i == 0 && len == n)
                    let lookupLimit: Int
                    if isFullSpan {
                        lookupLimit = max(topK, 20)
                    } else {
                        lookupLimit = (charCount == 1 ? 8 : 6)
                    }
                    let entries = lexicon.lookupChinese(spCode: slice, limit: lookupLimit)
                    if len == 2 {
                        let weak = entries.isEmpty || (entries.first?.weight ?? 0.0) < 5_000.0
                        twoCharEntriesEmptyOrWeak = weak
                        weakSyllableCache[i] = weak
                    } else if len == 4 && !entries.isEmpty {
                        exact4CharPhraseHit = true
                    }
                    // Penalize isolated single-character Chinese edges relative to multi-char words,
                    // and scale multi-char length bonus by lexicon weight so obscure low-weight phrases
                    // (e.g. w=10..100 web crawl noise) never hijack high-frequency compositional splits
                    // (`索引+要`, `没+释放`) while normal vocabulary (w >= 32k) keeps the full bonus.
                    let isRear = (i + len == n)
                    for entry in entries {
                        let singleCharAdjustment: Double
                        let multiCharFeatureVal: Double
                        if charCount == 1 {
                            singleCharAdjustment = singleCharPenalty
                            multiCharFeatureVal = 0.0
                        } else {
                            let logW = log10(max(entry.weight, 10.0))
                            let minFactor: Double = (charCount >= 4) ? 0.60 : 0.20
                            let weightFactor = min(1.0, max(minFactor, (logW - 1.5) / 3.0))
                            multiCharFeatureVal = Double(charCount - 1) * weightFactor
                            singleCharAdjustment = multiCharFeatureVal * latticeWeights.multiCharLengthBonus
                        }
                        let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false)
                        let baClauseFinalDelta: Double
                        if isRear && charCount == 1 && slice.lowercased() == "ba" {
                            baClauseFinalDelta = Self.clauseFinalBaAdjustment(
                                charText: entry.text,
                                rawInputLength: n,
                                precedingText: context.precedingText,
                                precedingInComposition: i > 0 ? String(chars[0..<i]) : ""
                            )
                        } else if isRear && charCount >= 3 && entry.text.hasSuffix("把") {
                            // Truncated 3+ char Tencent n-grams ending in prepositional `把` (e.g. `还是把`, `就是把`)
                            // should yield at utterance end to compositional `还是 + 吧`.
                            baClauseFinalDelta = -1.6
                        } else {
                            baClauseFinalDelta = 0.0
                        }
                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharAdjustment + baClauseFinalDelta
                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                            ? LatticeFeatureVector(
                                lexiconLogProb: entry.score,
                                segmentPenalty: 1.0,
                                multiCharLengthBonus: multiCharFeatureVal,
                                singleCharCnPenalty: charCount == 1 ? 1.0 : 0.0
                            )
                            : nil
                        let edgeFixed = baClauseFinalDelta + (charCount == 1 ? singleCharFallbackDelta : 0.0)
                        let encodedWord = gramLM?.preencodeWord(entry.text)
                        let encodedCharWord = (charGramLM != nil && charGramWeight > 0)
                            ? charGramLM?.preencodeWord(entry.text)
                            : nil
                        extend(
                            from: dp[i],
                            into: &dp[i + len],
                            segment: seg,
                            edgeScore: edgeScore,
                            context: context,
                            beamWidth: beamWidth,
                            isRear: isRear,
                            encodedWord: encodedWord,
                            encodedCharWord: encodedCharWord,
                            effectiveGramWeight: effectiveGramWeight,
                            precedingClassSummary: precedingClassSummary,
                            activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                            isMultiSyllableInput: n > 2,
                            edgeFeatures: edgeFeat,
                            edgeFixedOffset: edgeFixed
                        )
                        addedOutgoing = true
                    }
                } else {
                    if len == 2 {
                        twoCharEntriesEmptyOrWeak = true
                        weakSyllableCache[i] = true
                    }
                    break
                }
                len += 2
            }

            // 1b. Trailing incomplete Xiaohe syllable prefix completion (cursor-end only, odd remaining length).
            // Eliminates jarring `什么样 z` / `你 h` flashes on every odd keystroke while keeping complete
            // odd-length English words (`key`, `bug`, `get`, `redis`, `debug`, `token`) strictly ahead.
            let remaining = n - i
            let precededByTechSep = i > 0 && (chars[i - 1] == "." || chars[i - 1] == ":" || chars[i - 1] == "_" || chars[i - 1] == "-")
            if !precededByTechSep,
               remaining % 2 == 1,
               remaining <= maxCnCodeLen - 1,
               let lastCh = chars.last,
               lastCh.isASCII && lastCh.isLowercase && scheme.isValidInitialPrefix(lastCh) {
                let tailSlice = String(chars[i..<n])
                if !tailSlice.contains(where: { $0.isUppercase }) {
                    if remaining == 1 {
                        let initLimit = (n == 1) ? min(max(topK, 10), 20) : 6
                        let entries = lexicon.lookupChineseInitial(initial: lastCh, limit: initLimit)
                        for entry in entries {
                            let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                lexiconScore: entry.score,
                                prefixCodeLength: 1,
                                targetCodeLength: 2
                            )
                            let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                            let seg = DecodedSegment(rawSlice: tailSlice, text: entry.text, isEnglish: false)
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
                            let encodedWord = gramLM?.preencodeWord(entry.text)
                            extend(
                                from: dp[i],
                                into: &dp[n],
                                segment: seg,
                                edgeScore: edgeScore,
                                context: context,
                                beamWidth: beamWidth,
                                isRear: true,
                                encodedWord: encodedWord,
                                effectiveGramWeight: effectiveGramWeight,
                                precedingClassSummary: precedingClassSummary,
                                activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                isMultiSyllableInput: n > 2,
                                edgeFeatures: edgeFeat,
                                edgeFixedOffset: singleCharFallbackDelta
                            )
                            addedOutgoing = true
                        }
                    } else {
                        let prefixPairs = String(chars[i..<(n - 1)])
                        if isAllValidShuangpinPairs(prefixPairs) {
                            var entries = lexicon.lookupChinesePrefix(
                                spPrefix: tailSlice,
                                exactCodeLength: remaining + 1,
                                limit: 3
                            )
                            let preferredUserCN = !hasPrevTechSignal
                                ? lexicon.preferredChineseUserSelection(for: tailSlice)
                                : nil
                            if let pref = preferredUserCN, !entries.contains(where: { $0.text == pref.text }) {
                                entries.insert(
                                    LexiconEntry(
                                        text: pref.text,
                                        weight: 2_000_000.0,
                                        isEnglish: false
                                    ),
                                    at: 0
                                )
                            }
                            let charCount = (remaining + 1) / 2
                            let multiCharBonus = Double(charCount - 1) * latticeWeights.multiCharLengthBonus
                            for entry in entries {
                                let isPreferredByUser = (preferredUserCN?.text == entry.text)
                                let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                    lexiconScore: entry.score,
                                    prefixCodeLength: tailSlice.count,
                                    targetCodeLength: remaining + 1
                                )
                                let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                                let incompletePhrasePenalty = isPreferredByUser
                                    ? 2.0
                                    : (latticeWeights.incompletePhrasePenalty + curveBonus)
                                let seg = DecodedSegment(rawSlice: tailSlice, text: entry.text, isEnglish: false)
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
                                let encodedWord = gramLM?.preencodeWord(entry.text)
                                extend(
                                    from: dp[i],
                                    into: &dp[n],
                                    segment: seg,
                                    edgeScore: edgeScore,
                                    context: context,
                                    beamWidth: beamWidth,
                                    isRear: true,
                                    encodedWord: encodedWord,
                                    effectiveGramWeight: effectiveGramWeight,
                                    precedingClassSummary: precedingClassSummary,
                                    activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                    isMultiSyllableInput: n > 2,
                                    edgeFeatures: edgeFeat,
                                    edgeFixedOffset: isPreferredByUser ? 2.0 : 0.0
                                )
                                addedOutgoing = true
                            }
                        }
                    }
                }
            }

            // 1c. Preloaded mixed CN-EN lexicon edges (e.g. `upj` -> `U盘`, `bvj` -> `B站`, `txu` -> `T恤`)
            let mixedHits = lexicon.lookupMixedCnEnMatches(in: lowerChars, startingAt: i, maxLength: 12, limitPerLength: 3)
            for hit in mixedHits {
                let j = i + hit.length
                let slice = String(chars[i..<j])
                for entry in hit.entries {
                    let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false, isProperNoun: entry.isProperNoun)
                    let multiFactor = Double(max(entry.text.count - 1, 1))
                    let multiBonus = multiFactor * latticeWeights.multiCharLengthBonus
                        + latticeWeights.mixedCnEnBonus
                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + multiBonus
                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                        ? LatticeFeatureVector(
                            lexiconLogProb: entry.score,
                            segmentPenalty: 1.0,
                            multiCharLengthBonus: multiFactor,
                            mixedCnEnBonus: 1.0
                        )
                        : nil
                    let encodedWord = gramLM?.preencodeWord(entry.text)
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: edgeScore,
                        context: context,
                        beamWidth: beamWidth,
                        isRear: (j == n),
                        encodedWord: encodedWord,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: edgeFeat
                    )
                    addedOutgoing = true
                }
            }

            // 2. English / Proper-Noun / Tech-Token edges (run before fuzzy Chinese so exact English words
            //    at `i` can short-circuit redundant Shuangpin fuzzy lookups and boundary-stealing English fuzz).
            let maxEnd = min(n, i + maxEnLen)
            var exactEnLens: Set<Int> = []
            var fuzzyCandidates: [(end: Int, slice: String)] = []
            for j in (i + 1)...maxEnd {
                let slice = String(chars[i..<j])
                let sliceLen = j - i
                let hasUpper = slice.contains(where: { $0.isUppercase })
                let hasTechChar = slice.contains(where: { $0.isNumber || $0 == "." || $0 == "-" || $0 == "_" })

                // Standalone maximal integer run (e.g. `5` in `只放 5 percent 流量`, `2026`)
                if slice.allSatisfy({ $0.isASCII && $0.isNumber }),
                   (i == 0 || !chars[i - 1].isNumber),
                   (j == n || !chars[j].isNumber) {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: false)
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: -8.5 + segmentBasePenalty,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: -8.5
                    )
                    addedOutgoing = true
                    continue
                }

                // Skip 1-letter English tokens unless the entire input is length 1
                if sliceLen == 1 && n > 1 { continue }

                // Atomic URL / domain / filename / version pattern (e.g. `github.com`, `docs.python.org`, `v2.0`, `localhost:8080`)
                if hasTechChar, let atomicScore = atomicDomainOrVersionScore(slice) {
                    let displayText = (slice.lowercased() == "readme.md") ? "README.md" : slice
                    let seg = DecodedSegment(rawSlice: slice, text: displayText, isEnglish: true, isProperNoun: false)
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: atomicScore + segmentBasePenalty,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: atomicScore
                    )
                    addedOutgoing = true
                    continue
                }

                // Strong CamelCase / PascalCase signal: if user explicitly typed mixed uppercase (e.g. `MetalKit`, `NSXPCConnection`),
                // preserve the exact typed identifier as an atomic edge so it doesn't get split into `metal` + `kit`.
                let isCamelOrAcronym = hasUpper && isExplicitCamelOrAcronymRun(chars: chars, start: i, end: j)
                if isCamelOrAcronym {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: true)
                    let edgeScore = -8.2 + segmentBasePenalty
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: edgeScore,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: -8.2
                    )
                    addedOutgoing = true
                }

                // Dictionary / hotword lookup
                let enEntries = lexicon.lookupEnglish(key: slice, limit: 2)
                if !enEntries.isEmpty {
                    exactEnLens.insert(sliceLen)
                }
                for entry in enEntries {
                    let lowerSlice = slice.lowercased()
                    let isKnownTech3 = (sliceLen == 3) && (
                        Self.highFreqTechThreeLetterTokens.contains(lowerSlice)
                            || context.workspaceTier2Tokens.contains(lowerSlice)
                            || entry.weight >= 30_000.0
                    )
                    let seg = DecodedSegment(
                        rawSlice: slice,
                        text: hasUpper ? slice : entry.text,
                        isEnglish: true,
                        isProperNoun: entry.isProperNoun || hasUpper
                    )
                    let isLowFreqTitleCaseFourLetterCollidingCN: Bool
                    if sliceLen == 4 && !hasUpper && !hasTechChar
                        && entry.isProperNoun
                        && entry.weight <= 5_000.0
                        && !context.workspaceTier2Tokens.contains(lowerSlice)
                        && (i + 3 < n && validLowerPairAt[i] && validLowerPairAt[i + 2]) {
                        let upperCount = entry.text.filter(\.isUppercase).count
                        isLowFreqTitleCaseFourLetterCollidingCN = (upperCount == 1 && entry.text.first?.isUppercase == true)
                    } else {
                        isLowFreqTitleCaseFourLetterCollidingCN = false
                    }
                    var adjust = 0.0
                    var fixedAdjust = 0.0
                    var properNounFeat = 0.0
                    var shortBiasFeat = 0.0
                    if hasUpper { adjust += latticeWeights.englishUppercaseBonus }
                    if hasTechChar { adjust += latticeWeights.englishTechCharBonus }
                    if entry.isProperNoun
                        && sliceLen >= 3
                        && (hasUpper || sliceLen >= 4 || isKnownTech3)
                        && !(isLowFreqTitleCaseFourLetterCollidingCN && context.appPrior != .englishHeavy && !hasPrevTechSignal) {
                        adjust += latticeWeights.englishProperNounBonus
                        properNounFeat = 1.0
                    }
                    if isLowFreqTitleCaseFourLetterCollidingCN {
                        switch context.appPrior {
                        case .englishHeavy:
                            break
                        case .balanced:
                            if !hasPrevTechSignal { adjust += -11.0; fixedAdjust += -11.0 }
                        case .chineseHeavy:
                            let d = hasPrevTechSignal ? -5.0 : -12.0
                            adjust += d
                            fixedAdjust += d
                        }
                    }
                    if sliceLen == 2 && !hasUpper {
                        if Self.highConflictShortTokens.contains(lowerSlice) {
                            shortBiasFeat = shortTokenContextBias(context: context, isKnownTechAcronym: true, tokenLower: lowerSlice)
                            adjust += latticeWeights.shortEnContextDelta * shortBiasFeat
                        } else {
                            // Non-tech 2-letter lowercase words (`he`, `cs`, `to`, `in`, `is`) should not
                            // easily hijack Chinese syllables without explicit English/uppercase context.
                            shortBiasFeat = shortTokenContextBias(context: context, isKnownTechAcronym: false, tokenLower: lowerSlice)
                            adjust += latticeWeights.shortEnContextDelta * shortBiasFeat
                        }
                    } else if sliceLen == 3 && !hasUpper && !hasTechChar && !isKnownTech3 {
                        // Low-frequency / non-tech lowercase 3-letter English tokens (`soy`, `ann`, `tcl`, `nil`)
                        // must yield to high-frequency 4-code Chinese incomplete prefixes (`所有`, `按钮`, `讨论`, `你来`)
                        // in balanced/chineseHeavy modes while still working in englishHeavy or uppercase.
                        switch context.appPrior {
                        case .englishHeavy:
                            break
                        case .balanced:
                            let d = hasPrevTechSignal ? -2.5 : -7.5
                            adjust += d
                            fixedAdjust += d
                        case .chineseHeavy:
                            let d = hasPrevTechSignal ? -4.0 : -8.5
                            adjust += d
                            fixedAdjust += d
                        }
                    } else if sliceLen == 3 && !hasUpper && !hasTechChar
                                && context.appPrior == .chineseHeavy
                                && !hasPrevTechSignal
                                && Self.ambiguousTechThreeLetterWordsInChineseHeavy.contains(lowerSlice) {
                        adjust += -4.0
                        fixedAdjust += -4.0
                    }
                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + adjust
                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                        ? LatticeFeatureVector(
                            lexiconLogProb: entry.score,
                            segmentPenalty: 1.0,
                            englishUppercaseBonus: hasUpper ? 1.0 : 0.0,
                            englishTechCharBonus: hasTechChar ? 1.0 : 0.0,
                            englishProperNounBonus: properNounFeat,
                            shortEnContextDelta: shortBiasFeat
                        )
                        : nil
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: edgeScore,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: edgeFeat,
                        edgeFixedOffset: fixedAdjust
                    )
                    addedOutgoing = true
                }

                // Queue eligible spans for English 1-edit fuzzy matching (evaluated after exact lengths are known
                // so strict prefixes/extensions of exact English words like `githu`/`githubc` are never fuzzed).
                if enableFuzzyTyping,
                   enEntries.isEmpty,
                   !isCamelOrAcronym,
                   !hasTechChar,
                   sliceLen >= KeyboardGeometry.minEnglishFuzzyLength,
                   sliceLen <= 12,
                   !slice.allSatisfy({ $0.isUppercase }),
                   slice.allSatisfy({ $0.isASCII && $0.isLetter }),
                   !isAllValidShuangpinPairs(slice),
                   !isInsideValidShuangpinRun(chars: chars, start: i, end: j) {
                    fuzzyCandidates.append((end: j, slice: slice))
                }

                // Known English word + attached digit/version suffix (`python3` -> `Python3`, `qwen2.5` -> `Qwen2.5`,
                // `claude4` -> `Claude4`, `sqlite3` -> `SQLite3`, `http2` -> `HTTP2`, `gpt-4` -> `GPT-4`).
                // Emitted as one tight English token so `joinSegments` does not insert an unwanted space before the digit.
                if enEntries.isEmpty,
                   hasTechChar,
                   let alnum = attachedEnglishNumericCandidate(slice) {
                    let seg = DecodedSegment(rawSlice: slice, text: alnum.text, isEnglish: true, isProperNoun: alnum.isProperNoun)
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: alnum.score + segmentBasePenalty,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: alnum.score
                    )
                    addedOutgoing = true
                    continue
                }

                // Fallback raw English token ONLY for compact OOV uppercase/digit tech tokens
                // (length-penalized so it can never swallow surrounding Chinese Shuangpin!)
                if enEntries.isEmpty && sliceLen >= 2 && sliceLen <= 12 && isCompactOOVTechToken(slice) {
                    let seg = DecodedSegment(rawSlice: slice, text: slice, isEnglish: true, isProperNoun: hasUpper)
                    let isUpperAlnumCode = (slice.first?.isUppercase == true) && slice.contains(where: \.isNumber)
                    let edgeScore = isUpperAlnumCode
                        ? (-8.2 + segmentBasePenalty)
                        : (-11.0 - Double(sliceLen) * 2.2)
                    extend(
                        from: dp[i],
                        into: &dp[j],
                        segment: seg,
                        edgeScore: edgeScore,
                        context: context,
                        beamWidth: beamWidth,
                        effectiveGramWeight: effectiveGramWeight,
                        precedingClassSummary: precedingClassSummary,
                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: isUpperAlnumCode ? 1.0 : 0.0) : nil,
                        edgeFixedOffset: isUpperAlnumCode ? -8.2 : (-11.0 - Double(sliceLen) * 2.2)
                    )
                    addedOutgoing = true
                }
            }

            let hasExactEn4PlusAtI = exactEnLens.contains(where: { $0 >= 4 })
            let maxExactEnLenAtI = exactEnLens.max() ?? 0
            let hasNonFuzzyAtI = dp[i].contains(where: { $0.fuzzyPenalty == 0.0 })

            // Evaluate queued English 1-edit fuzzy spans (`pytohn -> Python`, `claud -> Claude`, `dockre -> Docker`, `typescirpt -> TypeScript`)
            if !fuzzyCandidates.isEmpty && !exact4CharPhraseHit && hasNonFuzzyAtI {
                for cand in fuzzyCandidates {
                    let j = cand.end
                    let slice = cand.slice
                    let sliceLen = j - i
                    // Never fuzz a span that is near or shorter than an exact 5+ char English word at `i`
                    // (e.g. `githu`/`githubc` around exact `github`), while still allowing much longer typos
                    // such as `typescirpt` (len 10) even though `types` (len 5) is an exact word.
                    if maxExactEnLenAtI >= 5 && sliceLen <= maxExactEnLenAtI + 1 {
                        continue
                    }
                    // Never fuzz a span that is just 1 char shorter than an exact English word at `i` (e.g. `githu` before `github`)
                    if sliceLen >= 4 && exactEnLens.contains(sliceLen + 1) {
                        continue
                    }
                    // Never allow 1-edit English fuzzy matching to swallow across a clean CN|EN boundary
                    // (e.g. `bagit` in `bagitchku` = `ba(把)` + `git`, must never be fuzzed into `bait`).
                    if sliceLen >= 5 && canSplitIntoChinesePrefixAndExactEnglish(slice) {
                        continue
                    }
                    let hasExactEnPrefixAndCnSuffix = (sliceLen >= 5) && canSplitIntoExactEnglishPrefixAndChinese(slice)
                    let lowerSlice = slice.lowercased()
                    let fuzzyHits = lexicon.lookupEnglishFuzzy(key: slice, limit: 2)
                    for hit in fuzzyHits {
                        let lowerCan = hit.entry.text.lowercased()
                        if sliceLen < n && (lowerSlice.dropFirst() == lowerCan || lowerSlice.dropLast() == lowerCan) {
                            continue
                        }
                        if hasExactEnPrefixAndCnSuffix && (hit.entry.text.count != sliceLen || !hit.entry.isProperNoun) {
                            continue
                        }
                        if sliceLen >= 5 && hit.entry.text.count < sliceLen
                            && !lexicon.lookupEnglish(key: String(chars[(i + 1)..<j]), limit: 1).isEmpty {
                            continue
                        }
                        if sliceLen == 4 && !hit.entry.isProperNoun && hit.entry.weight < 12_000 {
                            continue
                        }
                        let fuzzyMag = abs(hit.penalty)
                        let fuzzyCost = latticeWeights.fuzzySpatialPenalty * hit.penalty
                            + latticeWeights.fuzzyEnglishBias - 0.8
                        let seg = DecodedSegment(
                            rawSlice: slice,
                            text: hit.entry.text,
                            isEnglish: true,
                            isProperNoun: hit.entry.isProperNoun
                        )
                        let edgeScore = lexWeight * hit.entry.score + segmentBasePenalty + fuzzyCost
                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                            ? LatticeFeatureVector(
                                lexiconLogProb: hit.entry.score,
                                segmentPenalty: 1.0,
                                fuzzySpatialPenalty: hit.penalty,
                                fuzzyEnglishBias: 1.0
                            )
                            : nil
                        extend(
                            from: dp[i],
                            into: &dp[j],
                            segment: seg,
                            edgeScore: edgeScore,
                            context: context,
                            beamWidth: beamWidth,
                            effectiveGramWeight: effectiveGramWeight,
                            precedingClassSummary: precedingClassSummary,
                            activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                            edgeFuzzyPenalty: fuzzyMag,
                            edgeFeatures: edgeFeat,
                            edgeFixedOffset: -0.8
                        )
                        addedOutgoing = true
                    }
                }
            }

            // 1a-fuzzy. Bounded Xiaohe Shuangpin transposition & adjacent-key substitution edges
            if enableFuzzyTyping && !hasExactEn4PlusAtI && hasNonFuzzyAtI {
                // 4-char span transposition (`keiy -> keyi`) & bounded adjacent-key substitution (`zvwl -> zvql`)
                if i + 4 <= n {
                    let slice4 = String(chars[i..<(i + 4)])
                    if !exact4CharPhraseHit && slice4.allSatisfy({ $0.isASCII && $0.isLowercase }) {
                        let p1 = String(chars[i..<(i + 2)])
                        let p2 = String(chars[(i + 2)..<(i + 4)])
                        let p1Valid = scheme.decodeCode(p1) != nil
                        let p2Valid = scheme.decodeCode(p2) != nil
                        let p1Weak = !p1Valid || twoCharEntriesEmptyOrWeak
                        let p2Weak = !p2Valid || (p1Weak ? false : isSyllableWeakOrInvalid(at: i + 2))
                        let bothStrongValidSyllables = !p1Weak && !p2Weak

                        if !bothStrongValidSyllables {
                            let transpositions = KeyboardGeometry.fuzzyShuangpinTranspositions(
                                for: slice4,
                                scheme: scheme,
                                hasExactPhraseMatch: false
                            )
                            for trans in transpositions {
                                let entries = lexicon.lookupChinese(spCode: trans.code, limit: 3)
                                let fuzzyMag = abs(trans.penalty)
                                let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6)
                                for entry in entries {
                                    let seg = DecodedSegment(rawSlice: slice4, text: entry.text, isEnglish: false)
                                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(
                                            lexiconLogProb: entry.score,
                                            segmentPenalty: 1.0,
                                            multiCharLengthBonus: 1.0,
                                            fuzzyChineseTransposeBias: 1.0
                                        )
                                        : nil
                                    let encodedWord = gramLM?.preencodeWord(entry.text)
                                    extend(
                                        from: dp[i],
                                        into: &dp[i + 4],
                                        segment: seg,
                                        edgeScore: edgeScore,
                                        context: context,
                                        beamWidth: beamWidth,
                                        isRear: (i + 4 == n),
                                        encodedWord: encodedWord,
                                        effectiveGramWeight: effectiveGramWeight,
                                        precedingClassSummary: precedingClassSummary,
                                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                        edgeFuzzyPenalty: fuzzyMag,
                                        isMultiSyllableInput: n > 2,
                                        edgeFeatures: edgeFeat,
                                        edgeFixedOffset: trans.penalty + 4.6
                                    )
                                    addedOutgoing = true
                                }
                            }
                        }

                        // 4-char adjacent-key substitution: only fire when one 2-char half fails exact Shuangpin
                        // or produces weak single-char fallback while the other half is valid Shuangpin.
                        // Never mutate known 2-letter tech acronyms (`db`, `pr`, `ui`, `ts`, `go`, `ai`, ...) into Chinese.
                        var subCandidates: [(code: String, penalty: Double)] = []
                        if p1Weak && p2Valid && !Self.highConflictShortTokens.contains(p1) {
                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(
                                for: p1,
                                scheme: scheme,
                                maxNeighborsPerPosition: 4,
                                maxResults: 6
                            ) {
                                subCandidates.append((sub.code + p2, sub.penalty))
                            }
                        }
                        if p2Weak && p1Valid && !Self.highConflictShortTokens.contains(p2) {
                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(
                                for: p2,
                                scheme: scheme,
                                maxNeighborsPerPosition: 4,
                                maxResults: 6
                            ) {
                                subCandidates.append((p1 + sub.code, sub.penalty))
                            }
                        }
                        for sub in subCandidates {
                            let entries = lexicon.lookupChinese(spCode: sub.code, limit: 3)
                            let fuzzyMag = abs(sub.penalty)
                            let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty
                                + latticeWeights.fuzzyChineseSubBias
                            for entry in entries {
                                let seg = DecodedSegment(rawSlice: slice4, text: entry.text, isEnglish: false)
                                let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                let edgeFeat: LatticeFeatureVector? = trackFeatures
                                    ? LatticeFeatureVector(
                                        lexiconLogProb: entry.score,
                                        segmentPenalty: 1.0,
                                        multiCharLengthBonus: 1.0,
                                        fuzzySpatialPenalty: sub.penalty,
                                        fuzzyChineseSubBias: 1.0
                                    )
                                    : nil
                                let encodedWord = gramLM?.preencodeWord(entry.text)
                                extend(
                                    from: dp[i],
                                    into: &dp[i + 4],
                                    segment: seg,
                                    edgeScore: edgeScore,
                                    context: context,
                                    beamWidth: beamWidth,
                                    isRear: (i + 4 == n),
                                    encodedWord: encodedWord,
                                    effectiveGramWeight: effectiveGramWeight,
                                    precedingClassSummary: precedingClassSummary,
                                    activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                    edgeFuzzyPenalty: fuzzyMag,
                                    isMultiSyllableInput: n > 2,
                                    edgeFeatures: edgeFeat
                                )
                                addedOutgoing = true
                            }
                        }
                    }
                }

                // 2-char single-syllable adjacent-key substitution / transposition ONLY when exact decode fails or is very weak
                if i + 2 <= n && twoCharEntriesEmptyOrWeak {
                    let pair = String(chars[i..<(i + 2)])
                    if pair.allSatisfy({ $0.isASCII && $0.isLowercase }) {
                        if scheme.decodeCode(pair) == nil {
                            let twoTrans = KeyboardGeometry.fuzzyShuangpinTranspositions(
                                for: pair,
                                scheme: scheme,
                                allowExactTwoCharCode: false
                            )
                            for trans in twoTrans {
                                let entries = lexicon.lookupChinese(spCode: trans.code, limit: 2)
                                let fuzzyMag = abs(trans.penalty)
                                let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6) - 1.5
                                for entry in entries {
                                    let seg = DecodedSegment(rawSlice: pair, text: entry.text, isEnglish: false)
                                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(
                                            lexiconLogProb: entry.score,
                                            segmentPenalty: 1.0,
                                            singleCharCnPenalty: 1.0,
                                            fuzzyChineseTransposeBias: 1.0
                                        )
                                        : nil
                                    let encodedWord = gramLM?.preencodeWord(entry.text)
                                    extend(
                                        from: dp[i],
                                        into: &dp[i + 2],
                                        segment: seg,
                                        edgeScore: edgeScore,
                                        context: context,
                                        beamWidth: beamWidth,
                                        isRear: (i + 2 == n),
                                        encodedWord: encodedWord,
                                        effectiveGramWeight: effectiveGramWeight,
                                        precedingClassSummary: precedingClassSummary,
                                        activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                        edgeFuzzyPenalty: fuzzyMag,
                                        isMultiSyllableInput: n > 2,
                                        edgeFeatures: edgeFeat,
                                        edgeFixedOffset: (trans.penalty + 4.6) - 1.5 + singleCharFallbackDelta
                                    )
                                    addedOutgoing = true
                                }
                            }
                        }

                        let twoSubs = KeyboardGeometry.fuzzyShuangpinSubstitutions(
                            for: pair,
                            scheme: scheme,
                            maxNeighborsPerPosition: 4,
                            maxResults: 4
                        )
                        for sub in twoSubs {
                            let entries = lexicon.lookupChinese(spCode: sub.code, limit: 2)
                            let fuzzyMag = abs(sub.penalty)
                            let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty
                                + latticeWeights.fuzzyChineseSubBias - 1.8
                            for entry in entries {
                                let seg = DecodedSegment(rawSlice: pair, text: entry.text, isEnglish: false)
                                let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                                let edgeFeat: LatticeFeatureVector? = trackFeatures
                                    ? LatticeFeatureVector(
                                        lexiconLogProb: entry.score,
                                        segmentPenalty: 1.0,
                                        singleCharCnPenalty: 1.0,
                                        fuzzySpatialPenalty: sub.penalty,
                                        fuzzyChineseSubBias: 1.0
                                    )
                                    : nil
                                let encodedWord = gramLM?.preencodeWord(entry.text)
                                extend(
                                    from: dp[i],
                                    into: &dp[i + 2],
                                    segment: seg,
                                    edgeScore: edgeScore,
                                    context: context,
                                    beamWidth: beamWidth,
                                    isRear: (i + 2 == n),
                                    encodedWord: encodedWord,
                                    effectiveGramWeight: effectiveGramWeight,
                                    precedingClassSummary: precedingClassSummary,
                                    activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                                    edgeFuzzyPenalty: fuzzyMag,
                                    isMultiSyllableInput: n > 2,
                                    edgeFeatures: edgeFeat,
                                    edgeFixedOffset: -1.8 + singleCharFallbackDelta
                                )
                                addedOutgoing = true
                            }
                        }
                    }
                }
            }

            // 3. OOV single-character escape edge so an unknown letter/symbol never collapses the whole sentence DP
            if !addedOutgoing {
                let single = String(chars[i])
                let seg = DecodedSegment(rawSlice: single, text: single, isEnglish: true)
                extend(
                    from: dp[i],
                    into: &dp[i + 1],
                    segment: seg,
                    edgeScore: -24.0,
                    context: context,
                    beamWidth: beamWidth,
                    effectiveGramWeight: effectiveGramWeight,
                    precedingClassSummary: precedingClassSummary,
                    activeMarginCodes: activeMarginCodes, hasPrevTechSignal: hasPrevTechSignal,
                    edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 0.0) : nil,
                    edgeFixedOffset: -24.0
                )
            }
        }

        // Apply final path-level ClassLM, topic CacheLM & multi-segment phrase user-margin bonuses before ranking dp[n].
        let hasGramStats = (gramLM == nil || effectiveGramWeight > 0)
        let needsClassFinish = (classLM != nil && latticeWeights.classLMWeight != 0.0)
        let hasFullRawMarginCode = hasActiveUserMargins && activeMarginCodes.contains(rawCodeLower)
        let needsMemoryFinish = (adaptiveMemory != nil && (hasActiveTopicCache || (hasFullRawMarginCode && latticeWeights.userMarginWeight != 0.0)))
        let finalStates: [PathState]
        if needsClassFinish || needsMemoryFinish {
            finalStates = dp[n].map { path in
                var delta = 0.0
                var updatedClassBonus = path.classBonus
                var updatedCacheBonus = path.cacheBonus
                var updatedFullUserMargin = path.fullUserMargin
                var updatedFeatures = path.features
                if let classLM, let summary = precedingClassSummary,
                   latticeWeights.classLMWeight != 0.0,
                   (hasPrecedingClass || path.hasEnglishSegment) {
                    let fullClassBonus = classLM.crossBoundaryBonus(
                        precedingSummary: summary,
                        segments: path.segments
                    )
                    let classDelta = fullClassBonus - path.classBonus
                    delta += classDelta * latticeWeights.classLMWeight
                    updatedClassBonus = fullClassBonus
                    if updatedFeatures != nil {
                        updatedFeatures!.classLMDelta += classDelta
                    }
                }
                if let adaptiveMemory {
                    if hasActiveTopicCache && latticeWeights.cacheLMWeight != 0.0 {
                        let cacheRaw = adaptiveMemory.cacheBonus(forCandidateText: path.surfaceText, segments: path.segments)
                        updatedCacheBonus = cacheRaw
                        delta += cacheRaw * latticeWeights.cacheLMWeight
                        if updatedFeatures != nil {
                            updatedFeatures!.cacheLMDelta += cacheRaw
                        }
                    }
                    if hasFullRawMarginCode && path.segments.count > 1 && latticeWeights.userMarginWeight != 0.0 {
                        let formattedText = formatter.applyPanguSpacing(path.surfaceText)
                        var marginRaw = adaptiveMemory.contextMarginBonus(
                            rawCode: rawCode,
                            text: formattedText,
                            precedingText: context.precedingText,
                            appPrior: context.appPrior
                        )
                        if marginRaw == 0.0 && formattedText != path.surfaceText {
                            marginRaw = adaptiveMemory.contextMarginBonus(
                                rawCode: rawCode,
                                text: path.surfaceText,
                                precedingText: context.precedingText,
                                appPrior: context.appPrior
                            )
                        }
                        updatedFullUserMargin = marginRaw
                        delta += marginRaw * latticeWeights.userMarginWeight
                        if updatedFeatures != nil {
                            updatedFeatures!.userMarginDelta += marginRaw
                        }
                    }
                }
                if delta == 0.0 && updatedClassBonus == path.classBonus && updatedCacheBonus == path.cacheBonus && updatedFullUserMargin == path.fullUserMargin {
                    return path
                }
                return PathState(
                    score: path.score + delta,
                    segments: path.segments,
                    surfaceText: path.surfaceText,
                    trailingChinese: path.trailingChinese,
                    fuzzyPenalty: path.fuzzyPenalty,
                    classBonus: updatedClassBonus,
                    hasEnglishSegment: path.hasEnglishSegment,
                    lastSegmentWasFuzzy: path.lastSegmentWasFuzzy,
                    gramTransitions: path.gramTransitions,
                    gramUnmatched: path.gramUnmatched,
                    gramBonusSum: path.gramBonusSum,
                    segmentUserMargin: path.segmentUserMargin,
                    cacheBonus: updatedCacheBonus,
                    fullUserMargin: updatedFullUserMargin,
                    features: updatedFeatures,
                    fixedOffset: path.fixedOffset
                )
            }
        } else {
            finalStates = dp[n]
        }

        // Convert top paths into formatted Candidates.
        // Ties break on the joined text so the output never depends on insertion order.
        var seen: Set<String> = []
        var candidates: [DecodedCandidateWithFeatures] = []
        let ranked = finalStates.sorted {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.surfaceText < $1.surfaceText
        }
        let hasExactCacheStats = (adaptiveMemory == nil || !hasActiveTopicCache || latticeWeights.cacheLMWeight != 0.0)
        let hasExactMarginStats = (adaptiveMemory == nil || !hasActiveUserMargins || latticeWeights.userMarginWeight != 0.0)
        for path in ranked {
            let formatted = formatter.applyPanguSpacing(path.surfaceText)
            if seen.insert(formatted).inserted {
                let resolvedUserMargin: Double?
                if !hasExactMarginStats {
                    resolvedUserMargin = nil
                } else if !hasActiveUserMargins {
                    resolvedUserMargin = 0.0
                } else if path.segments.count <= 1 {
                    resolvedUserMargin = path.segmentUserMargin
                } else {
                    resolvedUserMargin = (path.fullUserMargin != 0.0) ? path.fullUserMargin : path.segmentUserMargin
                }
                let stats = CandidateLatticeStats(
                    hasGramStats: hasGramStats,
                    cnTransitions: path.gramTransitions,
                    cnUnmatched: path.gramUnmatched,
                    cnBonusSum: path.gramBonusSum,
                    classBonus: needsClassFinish ? path.classBonus : nil,
                    cacheBonus: hasExactCacheStats ? (hasActiveTopicCache ? path.cacheBonus : 0.0) : nil,
                    userContextMargin: resolvedUserMargin
                )
                let cand = Candidate(
                    text: formatted,
                    rawCode: rawCode,
                    score: path.score,
                    source: .l1Lexicon,
                    segments: path.segments,
                    fuzzyPenalty: path.fuzzyPenalty,
                    latticeStats: stats
                )
                candidates.append(
                    DecodedCandidateWithFeatures(
                        candidate: cand,
                        features: path.features ?? LatticeFeatureVector(segmentPenalty: 0.0),
                        fixedOffset: path.fixedOffset
                    )
                )
                if candidates.count >= topK { break }
            }
        }

        // Always keep raw ASCII input as last-resort fallback candidate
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

    /// Interleave prefix (partial-span) candidates after the top full-span decodes so users typing long
    /// Shuangpin strings (e.g. `zduuruihcizu`) can always select word-by-word or character-by-character
    /// (`在` / `在输入` -> `输入` -> `长词组`) just like Apple Pinyin / Rime, while keeping Top-1/Top-2 full
    /// sentences immediately selectable on Page 1.
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext = TypingContext(),
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        let chars = Array(rawCode)
        let n = chars.count
        guard n >= 3, limit > 1 else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Separate the raw ASCII fallback from real decoded full-span candidates so prefixes appear before raw ASCII.
        let realFull = fullSpanCandidates.filter { !($0.text == rawCode && $0.score <= -900.0) }
        let rawFallback = fullSpanCandidates.first { $0.text == rawCode && $0.score <= -900.0 }

        var prefixCandidates: [Candidate] = []
        var seenPrefix: Set<String> = []
        let headFullTexts = Set(realFull.prefix(n >= 5 ? 2 : 10).map(\.text))

        func appendPrefix(_ cand: Candidate) {
            guard cand.consumedCodeLength > 0, cand.consumedCodeLength < n else { return }
            let key = "\(cand.consumedCodeLength)\u{0}\(cand.text)"
            guard seenPrefix.insert(key).inserted else { return }
            // Avoid cluttering with a prefix whose surface text duplicates a top full-span candidate
            if headFullTexts.contains(cand.text) { return }
            prefixCandidates.append(cand)
        }

        // 1. If Top-1 full-span candidate begins with an English/tech token, offer it as a prefix candidate.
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

        // 2. Multi-character Chinese prefixes in strictly decreasing code length (e.g. 8 -> 6 -> 4).
        // Keep each length concise so shorter prefixes and single chars remain easy to reach, while never
        // dropping longer full sentences back in after shorter candidates.
        if n >= 5 {
            var multiCharPrefixCount = 0
            let maxPrefixLen = min((n - 1) - ((n - 1) % 2), 8)
            var len = maxPrefixLen
            while len >= 4 && multiCharPrefixCount < 6 {
                let slice = String(chars[0..<len])
                if !slice.contains(where: \.isUppercase), isAllValidShuangpinPairs(slice) {
                    let perLenCap = (len == 4) ? 3 : 2
                    var addedAtThisLen = 0
                    // Exact lexicon/user-phrase match first
                    let exact = lexicon.lookupChinese(spCode: slice, limit: perLenCap)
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
                    // Also include Top-1 compositional prefix decode (e.g. `zduuru` -> `在输入`) when no exact match filled it
                    if len <= 6 && addedAtThisLen == 0 && multiCharPrefixCount < 6 {
                        if let bestPrefix = decode(rawCode: slice, context: context, topK: 1).first,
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
                len -= 2
            }
        }

        // 3. First-syllable single-character candidates (`chars[0..<2]`, e.g. `mo` -> `魔`, `磨`, `摸`, ...).
        // Placed strictly after all longer phrases so candidate lengths decrease monotonically all the way to the end.
        if n >= 3 {
            let firstPair = String(chars[0..<2])
            if !firstPair.contains(where: \.isUppercase), isAllValidShuangpinPairs(firstPair) {
                let singleChars = lexicon.lookupChinese(spCode: firstPair, limit: max(limit, 30))
                for entry in singleChars {
                    let seg = DecodedSegment(rawSlice: firstPair, text: entry.text, isEnglish: false)
                    appendPrefix(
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
        }

        guard !prefixCandidates.isEmpty else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Stable sort prefixes strictly by descending `consumedCodeLength` (preserving score order within each length).
        let sortedPrefixes = prefixCandidates
            .enumerated()
            .sorted { lhs, rhs in
                if lhs.element.consumedCodeLength != rhs.element.consumedCodeLength {
                    return lhs.element.consumedCodeLength > rhs.element.consumedCodeLength
                }
                return lhs.offset < rhs.offset
            }
            .map(\.element)

        // Assemble final list strictly in non-increasing `consumedCodeLength` order:
        // - Top full-span decodes first (`n == 4`: up to 8 full 2-char words; `n >= 5`: top 2 full sentences),
        // - Followed strictly by decreasing-length prefixes down to single characters.
        // Never re-append full-span sentences after shorter prefixes/single chars!
        let leadingFullCount = (n <= 4) ? min(realFull.count, 8) : min(realFull.count, 2)
        var combined: [Candidate] = []
        combined.reserveCapacity(limit)

        for cand in realFull.prefix(leadingFullCount) {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        for cand in sortedPrefixes {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        // Only if the entire prefix list is empty/non-Chinese (e.g. pure English/URL) do we keep remaining full/raw fallback.
        if combined.count < limit && sortedPrefixes.isEmpty, let rawFallback {
            combined.append(rawFallback)
        }
        return combined
    }

    /// Join adjacent segments, inserting a space between two distinct English/numeric tokens
    /// (e.g. `git` + `status` -> `git status`, `5` + `percent` -> `5 percent`, `debug` + `k8s` -> `debug k8s`).
    private func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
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

    private func isInsideValidShuangpinRun(chars: [Character], start: Int, end: Int) -> Bool {
        let sliceLen = end - start
        if sliceLen >= 6 {
            let evenLen = sliceLen - (sliceLen % 2)
            if isAllValidShuangpinPairs(String(chars[start..<(start + evenLen)])) {
                return true
            }
        } else if sliceLen == 5 && end + 1 <= chars.count {
            if isAllValidShuangpinPairs(String(chars[start..<(end + 1)])) {
                let firstFour = String(chars[start..<(start + 4)])
                if !lexicon.lookupChinese(spCode: firstFour, limit: 1).isEmpty {
                    return true
                }
            }
        }
        return false
    }

    private func isAllValidShuangpinPairs(_ slice: String) -> Bool {
        let chars = Array(slice.lowercased())
        guard chars.count % 2 == 0 else { return false }
        var idx = 0
        while idx < chars.count {
            let pair = String(chars[idx..<(idx + 2)])
            if scheme.decodeCode(pair) == nil {
                return false
            }
            idx += 2
        }
        return true
    }

    /// Returns `true` if `slice` (length >= 5) can be cleanly partitioned into a valid Chinese Shuangpin
    /// prefix + an exact English lexicon word (e.g. `ba` + `git` in `bagit`).
    /// Guards 1-edit English fuzzy matching from swallowing across CN|EN boundaries (`bagit -> bait`).
    private func canSplitIntoChinesePrefixAndExactEnglish(_ slice: String) -> Bool {
        let chars = Array(slice.lowercased())
        let len = chars.count
        guard len >= 5 else { return false }

        var cnLen = 2
        while cnLen <= len - 2 {
            let cnPrefix = String(chars[0..<cnLen])
            let enSuffix = String(chars[cnLen..<len])
            if isAllValidShuangpinPairs(cnPrefix),
               !lexicon.lookupChinese(spCode: cnPrefix, limit: 1).isEmpty,
               !lexicon.lookupEnglish(key: enSuffix, limit: 1).isEmpty {
                return true
            }
            cnLen += 2
        }
        return false
    }

    /// Returns `true` if `slice` (length >= 5) can be partitioned into an exact English prefix + valid
    /// Chinese Shuangpin suffix (e.g. `dock` + `re`, `rei` + `ds`). Used to block insertion/deletion
    /// boundary swallowing while still allowing same-length proper-noun typos (`dockre -> Docker`, `reids -> Redis`).
    private func canSplitIntoExactEnglishPrefixAndChinese(_ slice: String) -> Bool {
        let chars = Array(slice.lowercased())
        let len = chars.count
        guard len >= 5 else { return false }

        var suffixCnLen = 2
        while suffixCnLen <= len - 2 {
            let enPrefix = String(chars[0..<(len - suffixCnLen)])
            let cnSuffix = String(chars[(len - suffixCnLen)..<len])
            if isAllValidShuangpinPairs(cnSuffix),
               !lexicon.lookupChinese(spCode: cnSuffix, limit: 1).isEmpty,
               !lexicon.lookupEnglish(key: enPrefix, limit: 1).isEmpty {
                return true
            }
            suffixCnLen += 2
        }
        return false
    }

    /// Pre-verbal / modal / conjunction / subject / quantifier cues that naturally precede prepositional `把`
    /// (e.g. `我决定` + `ba` -> `把`, `然后` + `ba` -> `把`, `一把`), so standalone `ba` after them should NOT
    /// be biased toward clause-final modal particle `吧`.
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

    /// In Chinese grammar, prepositional `把` almost never terminates a completed clause (`清理吧`, `收尾吧`,
    /// `还是吧`, `那就这样吧`), whereas `吧` is a canonical sentence-final modal particle.
    /// Applies a mild clause-final prior ONLY when isolated single-char `ba` is at the end (`isRear == true`)
    /// after a completed predicate/NP, while preserving clause-initial `把`, mid-sentence `把这个`, and
    /// `把`-introducing pre-verbal contexts (`我决定` + `ba` -> `把`).
    private static func clauseFinalBaAdjustment(
        charText: String,
        rawInputLength: Int,
        precedingText: String,
        precedingInComposition: String
    ) -> Double {
        guard charText == "吧" || charText == "把" else { return 0.0 }

        if rawInputLength >= 4 && !precedingInComposition.isEmpty {
            // Multi-syllable utterance ending in isolated single-char `ba` (e.g. `hduiba` -> `还是吧`,
            // `qkliba` -> `清理吧`, `veyhba` -> `这样吧`). Multi-char noun/quantifier words (`一把`, `火把`)
            // are matched as 2-char lexicon entries and never hit this single-char path.
            return (charText == "吧") ? 1.1 : -0.6
        }

        // Standalone 2-char `ba`: inspect immediate preceding text before cursor.
        let trimmed = precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = trimmed.last, !baClauseBreakers.contains(last) else {
            // At clause start (`""` or right after `，`/`。`/`；`/etc.), a new clause starts with
            // prepositional `把` rather than sentence-final modal particle `吧` (also prevents
            // `trailingCJK` across a comma from pulling `备份 + 吧`).
            return (charText == "把") ? 0.8 : -0.8
        }
        // If preceded by a pre-verbal/subject/modal/quantifier cue (`我决定`, `然后`, `先`, `不要`, `一`),
        // let base lexicon + RimeGramLM decide naturally (`把` wins).
        if baPrepositionSingleCharCues.contains(last) {
            return 0.0
        }
        for cue in baPrepositionCueSuffixes where trimmed.hasSuffix(cue) {
            return 0.0
        }
        return (charText == "吧") ? 0.9 : -0.4
    }

    /// Match `<known English word><numeric/version suffix>` such as `python3`, `claude4`, `sqlite3`,
    /// `qwen2.5`, `react19`, `http2`, `gpt-4`, preserving canonical casing from the English lexicon
    /// without swallowing lowercase Xiaohe Shuangpin prefixes adjacent to numbers (`nm10`, `zd50`, `le3`).
    private func attachedEnglishNumericCandidate(_ slice: String) -> (text: String, score: Double, isProperNoun: Bool)? {
        guard slice.count >= 3, slice.count <= 20,
              let first = slice.first, first.isASCII && first.isLetter else {
            return nil
        }
        var splitIdx = slice.startIndex
        while splitIdx < slice.endIndex && slice[splitIdx].isASCII && slice[splitIdx].isLetter {
            splitIdx = slice.index(after: splitIdx)
        }
        guard splitIdx > slice.startIndex && splitIdx < slice.endIndex else { return nil }

        let alphaPrefix = String(slice[..<splitIdx])
        let suffix = String(slice[splitIdx...])
        guard alphaPrefix.count >= 2 else { return nil }

        // Suffix must be digits (`3`, `19`, `256`), dotted version (`2.5`, `3.12`), or hyphen+digits (`-4`, `-3.5`).
        let suffixBody = suffix.hasPrefix("-") ? String(suffix.dropFirst()) : suffix
        guard !suffixBody.isEmpty else { return nil }
        let verParts = suffixBody.split(separator: ".", omittingEmptySubsequences: false)
        guard (1...3).contains(verParts.count),
              verParts.allSatisfy({ !$0.isEmpty && $0.allSatisfy({ $0.isASCII && $0.isNumber }) }) else {
            return nil
        }

        let entries = lexicon.lookupEnglish(key: alphaPrefix, limit: 6)
        guard let topEntry = entries.first else {
            return nil
        }

        let alphaLower = alphaPrefix.lowercased()
        // Prefer an exact spelling match (`qwen` -> `Qwen` rather than alias `qwen` -> `Qwen3`),
        // and never append a digit suffix onto an alias whose canonical text already contains digits
        // (which would otherwise produce `Qwen32` for `qwen2`).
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

        let prefixHasUpper = alphaPrefix.contains(where: \.isUppercase)
        // Guard lowercase pure-Shuangpin syllables (`nm10` -> `年 10`, `zd50` -> `在 50`, `le3` -> `了 3`,
        // `mdge2` -> `买个 2`) while allowing 4+ char proper-noun tech brands (`cuda12`, `vite6`, `deno2`)
        // and dotted versions (`go1.22`).
        if !prefixHasUpper && alphaPrefix.count % 2 == 0 && isAllValidShuangpinPairs(alphaPrefix) {
            let isClearTechBrandOrVersion = entry.isProperNoun && (alphaPrefix.count >= 4 || verParts.count >= 2)
            if !isClearTechBrandOrVersion {
                return nil
            }
        }

        let formattedPrefix: String
        if alphaPrefix.allSatisfy(\.isUppercase) && alphaPrefix.count >= 2 {
            formattedPrefix = alphaPrefix
        } else if prefixHasUpper {
            formattedPrefix = alphaPrefix
        } else {
            formattedPrefix = baseCanonical
        }
        // Score slightly above a 2-segment split (`alphaPrefix` + `suffix`) so the tight glued form wins.
        let baseScore = max(entry.score, topEntry.score)
        return (formattedPrefix + suffix, baseScore - 0.35, entry.isProperNoun || prefixHasUpper)
    }

    private func isCompactOOVTechToken(_ slice: String) -> Bool {
        guard let first = slice.first, first.isASCII else { return false }
        // Starts with uppercase letter (e.g. `CamelCase`, `ACRONYM`) or contains digit near start (e.g. `k8s`, `v2`)
        if first.isUppercase && slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }) {
            return true
        }
        if slice.count <= 6, first.isLetter, slice.contains(where: \.isNumber),
           slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "." || $0 == "-") }) {
            // Do not swallow lowercase Xiaohe Chinese runs adjacent to digits
            // (e.g. `nm10yt` = `年 10 月`, `zd50yr` = `在 50 元`, `le3bm` = `了 3 遍`, `yt4.5` = `约 4.5`, `xu4-5` = `续 4-5`).
            // Legitimate compact tech tokens (`k8s`, `i18n`, `v2`, `m4`, `x86`, `mp4`, `utf8`, `sha256`)
            // never contain a >=2-char valid Xiaohe Shuangpin letter run.
            if slice.contains(".") || slice.contains("-") {
                return false
            }
            var letterRun = ""
            for ch in slice {
                if ch.isLetter {
                    letterRun.append(ch)
                } else if !letterRun.isEmpty {
                    if letterRun.count >= 2 && isAllValidShuangpinPairs(letterRun) {
                        return false
                    }
                    letterRun.removeAll(keepingCapacity: true)
                }
            }
            if letterRun.count >= 2 && isAllValidShuangpinPairs(letterRun) {
                return false
            }
            return true
        }
        return false
    }

    private func isExplicitCamelOrAcronymRun(chars: [Character], start: Int, end: Int) -> Bool {
        let len = end - start
        guard len >= 3, len <= 22, chars[start].isUppercase else { return false }
        // Must not start immediately after another uppercase letter of the same run
        if start > 0 && chars[start - 1].isUppercase { return false }
        let slice = chars[start..<end]
        guard slice.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) else { return false }
        let upperCount = slice.filter(\.isUppercase).count
        let digitCount = slice.filter(\.isNumber).count
        // Require at least 2 uppercase letters (e.g. `MetalKit`, `NSXPCConnection`, `WebRTC`) or Upper+Digit (`OAuth2`)
        guard upperCount >= 2 || (upperCount >= 1 && digitCount >= 1) else { return false }
        // Avoid swallowing trailing lowercase Chinese Shuangpin after an acronym/CamelCase tail
        if let lastUpperIdx = slice.lastIndex(where: \.isUppercase) {
            let tailLowerCount = slice.distance(from: lastUpperIdx, to: slice.endIndex) - 1
            if tailLowerCount > 0 {
                // The final CamelCase word starts at `lastUpperIdx` (e.g. `Connection` in `NSXPCConnection`, `Element` in `AXUIElement`, `Kit` in `MetalKit`)
                let tailWord = String(slice[lastUpperIdx..<slice.endIndex])
                if lexicon.lookupEnglish(key: tailWord, limit: 1).isEmpty {
                    // Reject swallowing trailing lowercase letters (like `xp` after `SwiftUI`) unless it's a valid English tail word
                    return false
                }
            }
        }
        return true
    }

    private func atomicDomainOrVersionScore(_ slice: String) -> Double? {
        // Host:port like `localhost:8080`
        if slice.contains(":") {
            let parts = slice.split(separator: ":", omittingEmptySubsequences: false)
            if parts.count == 2,
               !parts[0].isEmpty,
               parts[1].allSatisfy({ $0.isASCII && $0.isNumber }),
               (2...5).contains(parts[1].count),
               !lexicon.lookupEnglish(key: String(parts[0]), limit: 1).isEmpty {
                return -8.5
            }
            return nil
        }

        let parts = slice.split(separator: ".", omittingEmptySubsequences: false)
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return nil }

        // Version like `v2.0`, `v1.15`, or decimal `3.14`
        if parts.count == 2 && parts[1].allSatisfy({ $0.isASCII && $0.isNumber }) {
            let p0 = parts[0]
            if p0.allSatisfy({ $0.isASCII && $0.isNumber }) { return -8.5 }
            if (p0.first == "v" || p0.first == "V"), p0.dropFirst().allSatisfy({ $0.isASCII && $0.isNumber }), p0.count >= 2 {
                return -8.5
            }
        }

        // Domain or filename like `github.com`, `docs.python.org`, `README.md`, `main.py`, `xiaohe.json`
        guard let last = parts.last, Self.knownTLDs.contains(last.lowercased()) else { return nil }
        let stemParts = parts.dropLast()
        guard stemParts.allSatisfy({ part in
            part.count >= 2 && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }) else { return nil }

        // Only reward strongly if EVERY stem part is a known English/hotword (prevents swallowing Chinese like `jmiagithub.com`!)
        let allKnown = stemParts.allSatisfy { !lexicon.lookupEnglish(key: String($0), limit: 1).isEmpty }
        if allKnown {
            return -8.0
        }
        // Allow short OOV stems (e.g. `xiaohe.json`, `arxiv.org`, `llama.cpp`) ONLY when stem is compact (<=6 chars)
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
            // Suppress generic 2-letter English words (`he`, `cs`, `in`, `to`, `is`) from hijacking Chinese
            return (context.appPrior == .englishHeavy) ? -1.5 : -4.5
        }

        // App prior is the coarse signal: terminals/IDE lean English, chat apps lean Chinese.
        // Keep known 2-letter tech acronyms close enough in the beam so PostLatticeDisambiguator
        // can inspect full-sentence bidirectional context (both left and right of the short code).
        let appBias: Double
        switch context.appPrior {
        case .englishHeavy: appBias = 2.0
        case .chineseHeavy: appBias = -2.2
        case .balanced: appBias = -0.2
        }

        let workspaceBoost: Double = (!tokenLower.isEmpty && context.workspaceTier2Tokens.contains(tokenLower)) ? 1.8 : 0.0

        // The preceding sentence is a strong signal. A short code like `ui`/`go`/`ts`/`ai`
        // is ambiguous on its own, but "前端"/"服务端" or a proper English/tech noun like "Claude" right before it settles the intent.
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

    /// Words that mark a software-engineering context. Matched as substrings against the
    /// preceding text, so both `前端` and `移动端前端` count.
    private static let techContextHints: [String] = [
        "前端", "后端", "全栈", "服务端", "客户端", "接口", "组件", "框架", "编译", "部署",
        "测试", "代码", "函数", "变量", "类型", "仓库", "流水线", "设计稿", "重构", "上线",
        "版本", "内存", "进程", "线程", "缓存", "数据库", "索引", "算法", "模型", "推理",
        "训练", "参数", "权重", "脚本", "日志", "报错", "调试", "迁移", "构建", "合并",
        "分支", "提交", "需求", "评审", "产品", "运营", "视觉", "交互", "页面", "渲染",
    ]

    /// Words that mark everyday conversation. Used to suppress the English reading of a
    /// short code when the sentence is plainly not about engineering.
    private static let proseContextHints: [String] = [
        "你觉得", "我觉得", "我们对", "他说", "她说", "老师", "同学", "朋友", "家人",
        "吃饭", "睡觉", "天气", "周末", "电影", "旅游", "生病", "医院", "孩子", "放学",
        "时间", "决定", "约定", "会议", "同意", "商量", "打算", "心情", "感觉",
    ]

    private func extend(
        from prevStates: [PathState],
        into nextBucket: inout [PathState],
        segment: DecodedSegment,
        edgeScore: Double,
        context: TypingContext,
        beamWidth: Int,
        isRear: Bool = false,
        encodedWord: RimeGramLM.EncodedWord? = nil,
        encodedCharWord: RimeGramLM.EncodedWord? = nil,
        effectiveGramWeight: Double = 0.8,
        precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary? = nil,
        activeMarginCodes: Set<String> = [],
        hasPrevTechSignal: Bool = false,
        edgeFuzzyPenalty: Double = 0.0,
        isMultiSyllableInput: Bool = false,
        edgeFeatures: LatticeFeatureVector? = nil,
        edgeFixedOffset: Double = 0.0
    ) {
        let isEnglishHeavyPrior = (context.appPrior == .englishHeavy)
        let switchPenalty: Double = isEnglishHeavyPrior
            ? latticeWeights.crossLangSwitchEnHeavyPenalty
            : latticeWeights.crossLangSwitchPenalty
        // Strictly smaller than |segmentBasePenalty| (2.2) and requires length >= 3 on both sides
        // so 2-letter tokens (`he`/`cs`) never hijack Chinese `和`/`从`, while multi-word English
        // phrases (`dark mode`, `error code`, `code review`, `make build`) stay contiguous.
        let enContinuityBonus: Double = latticeWeights.englishContinuityBonus
        let gramOverrideDelta = effectiveGramWeight - latticeWeights.rimeGramWeight
        // Center Rime `.gram` scaleValue around the model's typical valid collocation median:
        // - Zero mean shift preserves the calibrated CN-vs-EN equilibrium (no English hijack drift).
        // - Upper clamp (+1.8) stays strictly below |segmentBasePenalty| (2.2) so over-segmentation
        //   into single chars can never earn net positive transition score.
        let lmCenter: Double = gramLM?.config.recommendedCenter ?? 8.5
        let lmMaxBonus: Double = 1.8
        let lmMinPenalty: Double = -5.5
        let isShortTechEnSeg = segment.isEnglish
            && segment.rawSlice.count == 2
            && !segment.rawSlice.contains(where: \.isUppercase)
            && Self.highConflictShortTokens.contains(segment.rawSlice.lowercased())
        let isTrailingCnParticle = !segment.isEnglish
            && segment.text.count == 1
            && Self.trailingChineseParticlesAfterEnglish.contains(segment.text)
        let isPostEnglishSyntaxCue = !segment.isEnglish
            && segment.text.count == 1
            && (segment.text == "写" || segment.text == "做" || segment.text == "跑"
                || segment.text == "层" || segment.text == "里" || segment.text == "上" || segment.text == "中")
        let needsPriorLongEnCheck = isShortTechEnSeg || isTrailingCnParticle || isPostEnglishSyntaxCue
        let checkUserMargin = !activeMarginCodes.isEmpty
            && adaptiveMemory != nil
            && latticeWeights.userMarginWeight != 0.0
            && activeMarginCodes.contains(segment.rawSlice.lowercased())

        for prev in prevStates {
            var transition = 0.0
            var nextFeatures: LatticeFeatureVector? = nil
            var nextFixedOffset = prev.fixedOffset + edgeFixedOffset
            if var prevFeat = prev.features, let edgeFeat = edgeFeatures {
                prevFeat.add(edgeFeat)
                nextFeatures = prevFeat
            }
            if let lastSeg = prev.segments.last {
                if lastSeg.isEnglish != segment.isEnglish {
                    transition = switchPenalty
                    if nextFeatures != nil {
                        if isEnglishHeavyPrior {
                            nextFeatures!.crossLangSwitchEnHeavyPenalty += 1.0
                        } else {
                            nextFeatures!.crossLangSwitchPenalty += 1.0
                        }
                    }
                } else if lastSeg.isEnglish && segment.isEnglish
                            && lastSeg.rawSlice.count >= 3 && segment.rawSlice.count >= 3
                            && edgeFuzzyPenalty == 0.0 && !prev.lastSegmentWasFuzzy {
                    // Protect multi-word English continuations (`error code`, `dark mode`, `source code`)
                    // against 2-char Chinese Shuangpin homophones (`错的`, `磨的`) that carry 10x–40x higher
                    // base dictionary weights than `en.dict.yaml`'s flat 5000. Check `rawSlice.count` so
                    // 2-letter abbreviation expansions (e.g. `cs -> Counter-Strike`) never trigger continuity.
                    let longEnBonus = segment.rawSlice.count >= 4 ? 6.2 : 0.0
                    transition = enContinuityBonus + longEnBonus
                    if nextFeatures != nil {
                        nextFeatures!.englishContinuityBonus += 1.0
                        nextFixedOffset += longEnBonus
                    }
                }
            }

            if needsPriorLongEnCheck {
                let hasPriorLongEnInPath = prev.segments.contains(where: { $0.isEnglish && $0.text.count >= 3 })
                // Keep short tech acronyms alive in the beam when the same sentence already contains an English/tech noun (e.g. `Claude ... AI`).
                if isShortTechEnSeg && hasPriorLongEnInPath {
                    transition += latticeWeights.shortEnInLongEnPathBonus
                    if nextFeatures != nil {
                        nextFeatures!.shortEnInLongEnPathBonus += 1.0
                    }
                }
                // Relax stacked single-char + switch penalties when a short Chinese particle (`了`/`的`/`吧`/`吗`)
                // follows an English token in an English/tech context (e.g. `Claude 已经是最强的 AI 了`).
                if isTrailingCnParticle,
                   let lastSeg = prev.segments.last,
                   lastSeg.isEnglish,
                   (hasPriorLongEnInPath || hasPrevTechSignal || context.appPrior == .englishHeavy) {
                    transition += latticeWeights.particleAfterEnglishRelief
                    if nextFeatures != nil {
                        nextFeatures!.particleAfterEnglishRelief += 1.0
                    }
                }
                // Cross-EN discontinuous Chinese syntactic frames (`在 <EN> 里/上/中`, `用 <EN> 写/做/跑`, `<TECH_EN> 层`):
                // English tokens reset `RimeGramLM.trailingChinese`, so restore high-frequency Chinese frames across `<EN>`.
                if isPostEnglishSyntaxCue,
                   let lastSeg = prev.segments.last,
                   lastSeg.isEnglish {
                    let prevBeforeEnText: String? = {
                        if prev.segments.count >= 2 {
                            let beforeEn = prev.segments[prev.segments.count - 2]
                            return beforeEn.isEnglish ? nil : beforeEn.text
                        }
                        let trimmedPrev = Self.trailingCJK(of: context.precedingText, maxCount: 2)
                        return trimmedPrev.isEmpty ? nil : trimmedPrev
                    }()
                    if let leftCN = prevBeforeEnText {
                        if leftCN.hasSuffix("用") && (segment.text == "写" || segment.text == "做" || segment.text == "跑") {
                            transition += 2.8
                            nextFixedOffset += 2.8
                        } else if leftCN.hasSuffix("在") && (segment.text == "里" || segment.text == "上" || segment.text == "中") {
                            transition += 3.6
                            nextFixedOffset += 3.6
                        }
                    }
                    if segment.text == "层" && (lastSeg.isProperNoun || lastSeg.text.count >= 2) {
                        transition += 1.6
                        nextFixedOffset += 1.6
                    }
                }
            }

            var nextTrailingCN: RimeGramLM.EncodedContext = .empty
            var nextGramTransitions = prev.gramTransitions
            var nextGramUnmatched = prev.gramUnmatched
            var nextGramBonusSum = prev.gramBonusSum
            if !segment.isEnglish {
                if let gramLM, let encodedWord, effectiveGramWeight > 0 {
                    if prev.trailingChinese.scalarCount > 0 {
                        // Only apply end-of-sentence `word + "$"` rear fallback when `word` is multi-char
                        // or a true sentence-final particle (`了`/`吧`/`吗`/`呢`/`啊`); for ordinary single
                        // chars (`力$`, `度$`, `该$`, `起$`), `bgw`'s rear score aggregates every multi-char
                        // word ending in that char (`能力$`, `速度$`, `应该$`) and would falsely outscore real
                        // context collocations (`盘里`, `群里`, `好读`, `忘了改`).
                        let allowRear = isRear && (
                            encodedWord.fullScalarCount >= 2
                                || segment.text == "了" || segment.text == "吧"
                                || segment.text == "吗" || segment.text == "呢" || segment.text == "啊"
                        )
                        let rawBonus = gramLM.collocationBonus(
                            context: prev.trailingChinese,
                            word: encodedWord,
                            isRear: allowRear
                        )
                        if !prev.segments.isEmpty {
                            nextGramTransitions += 1
                            if rawBonus <= 0.0 {
                                nextGramUnmatched += 1
                            } else {
                                nextGramBonusSum += rawBonus
                            }
                        }
                        let lmDelta: Double
                        if rawBonus > 0 {
                            lmDelta = max(lmMinPenalty, min(lmMaxBonus, rawBonus - lmCenter))
                        } else if !prev.segments.isEmpty, let charGramLM, let encodedCharWord, charGramWeight > 0 {
                            let charRaw = charGramLM.collocationBonus(
                                context: prev.trailingChinese,
                                word: encodedCharWord,
                                isRear: false
                            )
                            if charRaw > 0 {
                                // Intra-composition char-bigram fallback when word-level bgw misses:
                                // gently lifts plausible Chinese transitions above zero-evidence noise
                                // while staying strictly below genuine bgw collocations and never bridging
                                // across preceding-text clause boundaries.
                                let relief = max(0.0, min(3.0, (charRaw - 6.0) * charGramWeight))
                                lmDelta = min(-1.5, lmMinPenalty + relief)
                            } else {
                                lmDelta = lmMinPenalty
                            }
                        } else {
                            lmDelta = lmMinPenalty
                        }
                        transition += lmDelta * effectiveGramWeight
                        if nextFeatures != nil {
                            nextFeatures!.rimeGramDelta += lmDelta
                            if gramOverrideDelta != 0.0 {
                                nextFixedOffset += lmDelta * gramOverrideDelta
                            }
                        }
                    } else if isRear {
                        let rear = gramLM.rearBonus(word: encodedWord)
                        if rear > 0 {
                            let rearDelta = max(-2.0, min(lmMaxBonus, (rear - 13.0) * 0.6))
                            transition += rearDelta * effectiveGramWeight
                            if nextFeatures != nil {
                                nextFeatures!.rimeGramDelta += rearDelta
                                if gramOverrideDelta != 0.0 {
                                    nextFixedOffset += rearDelta * gramOverrideDelta
                                }
                            }
                        }
                    }
                    // For mixed CN-EN lexicon segments (e.g. `U盘`, `QQ群`, `B站`), keep only the trailing
                    // CJK suffix (`盘`, `群`, `站`) so `RimeGramLM` does not prepend ASCII characters that break
                    // whole-context bigram lookup (`盘里`, `群里`) and fall back to rear-only `力$`.
                    if segment.text.allSatisfy(MixedTextFormatter.isCJK) {
                        nextTrailingCN = prev.trailingChinese.appending(segment.text, maxScalars: 4)
                    } else {
                        let cjkSuffix = Self.trailingCJK(of: segment.text, maxCount: 4)
                        nextTrailingCN = cjkSuffix.isEmpty ? .empty : RimeGramLM.EncodedContext(text: cjkSuffix, maxScalars: 4)
                    }
                }
            }

            let nextSegments = prev.segments + [segment]
            let nextHasEnglish = prev.hasEnglishSegment || segment.isEnglish
            var nextClassBonus = prev.classBonus
            if let classLM, let summary = precedingClassSummary, latticeWeights.classLMWeight != 0.0, isShortTechEnSeg {
                nextClassBonus = classLM.crossBoundaryBonus(
                    precedingSummary: summary,
                    segments: nextSegments
                )
                let classStepDelta = nextClassBonus - prev.classBonus
                transition += classStepDelta * latticeWeights.classLMWeight
                if nextFeatures != nil {
                    nextFeatures!.classLMDelta += classStepDelta
                }
            }

            var nextSegmentUserMargin = prev.segmentUserMargin
            if checkUserMargin, let adaptiveMemory {
                let segPrevText = prev.segments.isEmpty
                    ? context.precedingText
                    : (context.precedingText + prev.surfaceText)
                let requireBigramOnly = isMultiSyllableInput
                    && !segment.isEnglish
                    && segment.rawSlice.count <= 2
                let margin = adaptiveMemory.contextMarginBonus(
                    rawCode: segment.rawSlice,
                    text: segment.text,
                    precedingText: segPrevText,
                    appPrior: context.appPrior,
                    bigramOnly: requireBigramOnly
                )
                nextSegmentUserMargin += margin
                transition += margin * latticeWeights.userMarginWeight
                if nextFeatures != nil {
                    nextFeatures!.userMarginDelta += margin
                }
            }

            let nextScore = prev.score + edgeScore + transition
            let nextSurfaceText: String
            if let lastSeg = prev.segments.last, lastSeg.isEnglish && segment.isEnglish {
                let pWordLike = lastSeg.text.count >= 2 || lastSeg.text.allSatisfy({ $0.isASCII && $0.isNumber })
                let sWordLike = segment.text.count >= 2 || segment.text.allSatisfy({ $0.isASCII && $0.isNumber })
                nextSurfaceText = (pWordLike && sWordLike)
                    ? (prev.surfaceText + " " + segment.text)
                    : (prev.surfaceText + segment.text)
            } else {
                nextSurfaceText = prev.surfaceText + segment.text
            }
            nextBucket.append(
                PathState(
                    score: nextScore,
                    segments: nextSegments,
                    surfaceText: nextSurfaceText,
                    trailingChinese: nextTrailingCN,
                    fuzzyPenalty: prev.fuzzyPenalty + edgeFuzzyPenalty,
                    classBonus: nextClassBonus,
                    hasEnglishSegment: nextHasEnglish,
                    lastSegmentWasFuzzy: (edgeFuzzyPenalty > 0.0),
                    gramTransitions: nextGramTransitions,
                    gramUnmatched: nextGramUnmatched,
                    gramBonusSum: nextGramBonusSum,
                    segmentUserMargin: nextSegmentUserMargin,
                    cacheBonus: prev.cacheBonus,
                    fullUserMargin: prev.fullUserMargin,
                    features: nextFeatures,
                    fixedOffset: nextFixedOffset
                )
            )
        }
        if nextBucket.count > beamWidth * 2 {
            pruneBeam(&nextBucket, maxCount: beamWidth)
        }
    }

    private func pruneBeam(_ bucket: inout [PathState], maxCount: Int) {
        bucket.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.surfaceText < $1.surfaceText
        }
        if enableBeamDeduplication {
            var seen: Set<String> = []
            seen.reserveCapacity(min(bucket.count, maxCount))
            var unique: [PathState] = []
            unique.reserveCapacity(min(bucket.count, maxCount))
            for state in bucket {
                if seen.insert(state.surfaceText).inserted {
                    unique.append(state)
                    if unique.count >= maxCount { break }
                }
            }
            bucket = unique
        } else if bucket.count > maxCount {
            bucket.removeLast(bucket.count - maxCount)
        }
    }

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
                // Do not bridge Chinese n-gram context across clause/sentence punctuation (`，`, `。`, `；`, etc.).
                break
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                // Preceding text ends in an English/numeric token, so Chinese n-gram context does not cross it.
                break
            }
        }
        return String(chars.reversed())
    }
}

private struct PathState {
    let score: Double
    let segments: [DecodedSegment]
    let surfaceText: String
    let trailingChinese: RimeGramLM.EncodedContext
    let fuzzyPenalty: Double
    let classBonus: Double
    let hasEnglishSegment: Bool
    let lastSegmentWasFuzzy: Bool
    let gramTransitions: Int
    let gramUnmatched: Int
    let gramBonusSum: Double
    let segmentUserMargin: Double
    let cacheBonus: Double
    let fullUserMargin: Double
    let features: LatticeFeatureVector?
    let fixedOffset: Double
}
