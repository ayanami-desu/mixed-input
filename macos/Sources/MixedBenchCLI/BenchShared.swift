import Foundation
import MixedCore

// MARK: - Shared Bench Types & Helpers

enum BenchMode: String {
    case `static`
    case streaming
    case session
    case formatting
    case paragraph
    case interaction
}

struct BenchPriorSelection: Codable {
    let raw_code: String
    let chosen: String
    let skipped: [String]?
}

struct BenchInputCase: Codable {
    let id: String
    let category: String?
    let context: String?
    let raw_code: String
    let expected: String
    let app_prior: String?
    let topic_history: [String]?
    let prior_user_selection: BenchPriorSelection?
}

struct BenchPredictionOutput: Codable {
    let id: String
    let category: String
    let predicted: String
    let top_candidates: [String]
    let latency_ms: Double
    let exact: Bool
    let case_insensitive_exact: Bool
    let cer_edits: Int
    let cn_hijack_fp: Bool
}

struct CategoryStats {
    var total = 0
    var top1 = 0
    var caseInsensitiveTop1 = 0
    var top5 = 0
    var cerEdits = 0
    var cerRefChars = 0
    var cnTargetTotal = 0
    var cnHijackFP = 0
    var totalKeystrokes = 0
    var totalExpectedChars = 0
    var prefixReachHits = 0
    var prefixReachTotal = 0
}

enum BenchDecodeProfileKind: String, Codable, Sendable {
    case production
    case raw
}

struct BenchDecodeProfile: Sendable, Equatable {
    static let defaultProductionLimit = 210

    let kind: BenchDecodeProfileKind
    let candidateLimit: Int
    let includePrefixes: Bool
    let includeEmoji: Bool

    static func resolve(
        kind: BenchDecodeProfileKind = .production,
        candidateLimitOverride: Int? = nil,
        hasEmojiLexicon: Bool = false
    ) -> BenchDecodeProfile {
        let limit = max(1, candidateLimitOverride ?? Self.defaultProductionLimit)
        let includePrefixes = (kind == .production)
        return BenchDecodeProfile(
            kind: kind,
            candidateLimit: limit,
            includePrefixes: includePrefixes,
            includeEmoji: hasEmojiLexicon
        )
    }

    func withCandidateLimit(_ limit: Int) -> BenchDecodeProfile {
        BenchDecodeProfile(
            kind: kind,
            candidateLimit: max(1, limit),
            includePrefixes: includePrefixes,
            includeEmoji: includeEmoji
        )
    }
}

struct BenchDecodeResult {
    let candidates: [Candidate]
    let timings: DecodeStageTimings
    let trace: DecodeTrace?
}

func decodeWithBenchProfile(
    engine: any InputEngine,
    rawCode: String,
    context: TypingContext,
    profile: BenchDecodeProfile,
    emojiLexicon: EmojiLexicon? = nil,
    captureTrace: Bool = false
) -> BenchDecodeResult {
    let rawCandidates: [Candidate]
    let stageTimings: DecodeStageTimings
    var decodeTrace: DecodeTrace? = nil

    if let neuralEngine = engine as? NeuralEngine {
        if captureTrace {
            let res = neuralEngine.decodeWithTrace(
                rawCode: rawCode,
                context: context,
                limit: profile.candidateLimit,
                includePrefixes: profile.includePrefixes
            )
            rawCandidates = res.candidates
            stageTimings = res.timings
            decodeTrace = res.trace
        } else {
            (rawCandidates, stageTimings) = neuralEngine.decodeWithTimings(
                rawCode: rawCode,
                context: context,
                limit: profile.candidateLimit,
                includePrefixes: profile.includePrefixes
            )
        }
    } else if let lexiconEngine = engine as? LexiconEngine {
        (rawCandidates, stageTimings) = lexiconEngine.decodeWithTimings(
            rawCode: rawCode,
            context: context,
            limit: profile.candidateLimit,
            includePrefixes: profile.includePrefixes
        )
    } else {
        rawCandidates = engine.decode(
            rawCode: rawCode,
            context: context,
            limit: profile.candidateLimit,
            includePrefixes: profile.includePrefixes
        )
        stageTimings = DecodeStageTimings()
    }

    let finalCandidates: [Candidate]
    if profile.includeEmoji,
       !rawCandidates.isEmpty,
       let emojiLexicon,
       !emojiLexicon.isEmpty {
        finalCandidates = EmojiCandidateExpander.expand(
            candidates: rawCandidates,
            rawCode: rawCode,
            lexicon: emojiLexicon
        )
    } else {
        finalCandidates = rawCandidates
    }

    return BenchDecodeResult(
        candidates: finalCandidates,
        timings: stageTimings,
        trace: decodeTrace
    )
}

struct BenchCLIOptions {
    let lexiconBinPath: String?
    let schemePath: String?
    let datasetPath: String
    let modelsDirPath: String?
    let disableRescorer: Bool
    let decodeProfile: BenchDecodeProfileKind
    let candidateLimitOverride: Int?
    let emojiLexiconPath: String?
    let topK: Int
    let streamLimitOverride: Int?
    let gapMs: Int
    let stress: Bool
    let stressThreads: Int
    let hotwordsPath: String?
    let workspaceNoisePath: String?
    let noiseMode: String
    let enableFuzzyTyping: Bool
    let enableNeuralFuzzy: Bool
    let strictAssets: Bool
    let verboseFP: Bool
    let sealed: Bool
    let outputPath: String?
    let summaryJSONPath: String?
    let traceJSONPath: String?
}

struct EngineDiagnostics: Codable {
    let engine_kind: String
    let decode_profile: String
    let candidate_limit: Int
    let include_prefixes: Bool
    let include_emoji: Bool
    let enable_lexicon_fuzzy: Bool
    let enable_neural_fuzzy: Bool
    let strict_assets: Bool
    let lexicon_binary_loaded: Bool?
    let rescorer_loaded: Bool?
    let rescorer_buckets: [String]
    let per_case_hotwords_applied: Bool
}

struct NeuralStageTimingsSummary: Codable {
    let stage1_ane_p50_us: Double
    let stage1_ane_p95_us: Double
    let stage1_beam_p50_us: Double
    let stage1_beam_p95_us: Double
    let fallback_wait_p50_us: Double
    let sanitize_merge_p50_us: Double
    let rescorer_p50_us: Double
    let rescorer_p95_us: Double
    let post_rank_p50_us: Double
    let post_rank_p95_us: Double
    let prefix_p50_us: Double
    let prefix_p95_us: Double
}

final class NeuralStageTimingsCollector {
    private var stage1AneUs: [Double] = []
    private var stage1BeamUs: [Double] = []
    private var fallbackWaitUs: [Double] = []
    private var sanitizeMergeUs: [Double] = []
    private var rescorerUs: [Double] = []
    private var postRankUs: [Double] = []
    private var prefixUs: [Double] = []

    func append(_ timings: DecodeStageTimings) {
        stage1AneUs.append(Double(timings.stage1AneNs) / 1_000.0)
        stage1BeamUs.append(Double(timings.stage1BeamNs) / 1_000.0)
        fallbackWaitUs.append(Double(timings.fallbackWaitNs) / 1_000.0)
        sanitizeMergeUs.append(Double(timings.sanitizeMergeNs) / 1_000.0)
        rescorerUs.append(Double(timings.rescorerNs) / 1_000.0)
        postRankUs.append(Double(timings.postRankNs) / 1_000.0)
        prefixUs.append(Double(timings.prefixNs) / 1_000.0)
    }

    func summarize() -> NeuralStageTimingsSummary? {
        guard !stage1AneUs.isEmpty else { return nil }
        let s1Ane = stage1AneUs.sorted()
        let s1Beam = stage1BeamUs.sorted()
        let fbWait = fallbackWaitUs.sorted()
        let san = sanitizeMergeUs.sorted()
        let res = rescorerUs.sorted()
        let post = postRankUs.sorted()
        let pref = prefixUs.sorted()
        return NeuralStageTimingsSummary(
            stage1_ane_p50_us: roundTo(percentile(s1Ane, 0.50), decimals: 2),
            stage1_ane_p95_us: roundTo(percentile(s1Ane, 0.95), decimals: 2),
            stage1_beam_p50_us: roundTo(percentile(s1Beam, 0.50), decimals: 2),
            stage1_beam_p95_us: roundTo(percentile(s1Beam, 0.95), decimals: 2),
            fallback_wait_p50_us: roundTo(percentile(fbWait, 0.50), decimals: 2),
            sanitize_merge_p50_us: roundTo(percentile(san, 0.50), decimals: 2),
            rescorer_p50_us: roundTo(percentile(res, 0.50), decimals: 2),
            rescorer_p95_us: roundTo(percentile(res, 0.95), decimals: 2),
            post_rank_p50_us: roundTo(percentile(post, 0.50), decimals: 2),
            post_rank_p95_us: roundTo(percentile(post, 0.95), decimals: 2),
            prefix_p50_us: roundTo(percentile(pref, 0.50), decimals: 2),
            prefix_p95_us: roundTo(percentile(pref, 0.95), decimals: 2)
        )
    }
}

func characterEditDistance(_ a: String, _ b: String) -> Int {
    if a == b { return 0 }
    let lhs = Array(a)
    let rhs = Array(b)
    if lhs.isEmpty { return rhs.count }
    if rhs.isEmpty { return lhs.count }

    let (short, long) = lhs.count <= rhs.count ? (lhs, rhs) : (rhs, lhs)
    let m = short.count
    var prev = Array(0...m)
    var curr = Array(repeating: 0, count: m + 1)

    for i in 1...long.count {
        let longChar = long[i - 1]
        curr[0] = i
        for j in 1...m {
            let cost = (longChar == short[j - 1]) ? 0 : 1
            let del = prev[j] + 1
            let ins = curr[j - 1] + 1
            let sub = prev[j - 1] + cost
            curr[j] = min(del, min(ins, sub))
        }
        swap(&prev, &curr)
    }
    return prev[m]
}

func containsASCIILetter(_ text: String) -> Bool {
    text.contains(where: { $0.isASCII && $0.isLetter })
}

func parseAppPrior(_ raw: String?) -> AppLanguagePrior {
    switch raw {
    case "englishHeavy": return .englishHeavy
    case "chineseHeavy": return .chineseHeavy
    default: return .balanced
    }
}

func percentile(_ sorted: [Double], _ q: Double) -> Double {
    guard !sorted.isEmpty else { return 0.0 }
    let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count) * q)))
    return sorted[idx]
}

struct LatencyStats {
    let p50: Double
    let p95: Double
    let p99: Double
    let max: Double

    init(_ samples: [Double]) {
        let s = samples.sorted()
        self.p50 = percentile(s, 0.50)
        self.p95 = percentile(s, 0.95)
        self.p99 = percentile(s, 0.99)
        self.max = s.last ?? 0.0
    }
}

func roundTo(_ value: Double, decimals: Int) -> Double {
    let factor = pow(10.0, Double(decimals))
    return (value * factor).rounded() / factor
}

func writeJSONSummary<T: Encodable>(_ summary: T, to path: String) throws {
    let url = URL(fileURLWithPath: path)
    let parent = url.deletingLastPathComponent()
    if !parent.path.isEmpty {
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(summary)
    var outData = data
    outData.append(0x0A)
    try outData.write(to: url, options: .atomic)
}

struct BenchEngineConfig {
    let scheme: ShuangpinScheme
    let hotwords: [UserHotword]
    let workspaceIdentifiers: [String]
    let workspaceCollidingTokens: Set<String>
    let noiseMode: String
    let modelsDirPath: String?
    let disableRescorer: Bool
    let decodeProfile: BenchDecodeProfile
    let emojiLexicon: EmojiLexicon?
    let enableFuzzyTyping: Bool
    let enableNeuralFuzzy: Bool
    let strictAssets: Bool

    static func load(from opts: BenchCLIOptions, schemePath: String) throws -> BenchEngineConfig {
        let scheme = try ShuangpinScheme.load(from: URL(fileURLWithPath: schemePath))

        var hotwords: [UserHotword] = []
        if let hwPath = opts.hotwordsPath {
            hotwords = try UserHotwordsLoader.load(from: URL(fileURLWithPath: hwPath))
        }

        var emojiLexicon: EmojiLexicon? = nil
        if let emojiPath = opts.emojiLexiconPath {
            let loaded = try EmojiLexicon.load(from: URL(fileURLWithPath: emojiPath))
            emojiLexicon = loaded
            fputs("[MixedBenchCLI] Loaded EmojiLexicon from \(emojiPath) (entries=\(loaded.count))\n", stderr)
        }

        let decodeProfile = BenchDecodeProfile.resolve(
            kind: opts.decodeProfile,
            candidateLimitOverride: opts.candidateLimitOverride,
            hasEmojiLexicon: emojiLexicon != nil
        )

        var identifiers: [String] = []
        var collidingTokens: Set<String> = []
        if let noisePath = opts.workspaceNoisePath {
            guard opts.noiseMode == "filtered" || opts.noiseMode == "naive" else {
                fputs("Error: --noise-mode must be 'filtered' or 'naive'\n", stderr)
                exit(2)
            }
            let noiseRaw = try String(contentsOfFile: noisePath, encoding: .utf8)
            identifiers = noiseRaw
                .components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty && !$0.hasPrefix("#") }
            if opts.noiseMode == "filtered" {
                for id in identifiers {
                    if WorkspaceIdentifierClassifier.classify(id, scheme: scheme) == .colliding {
                        collidingTokens.insert(id.lowercased())
                    }
                }
            }
        }

        return BenchEngineConfig(
            scheme: scheme,
            hotwords: hotwords,
            workspaceIdentifiers: identifiers,
            workspaceCollidingTokens: collidingTokens,
            noiseMode: opts.noiseMode,
            modelsDirPath: opts.modelsDirPath,
            disableRescorer: opts.disableRescorer,
            decodeProfile: decodeProfile,
            emojiLexicon: emojiLexicon,
            enableFuzzyTyping: opts.enableFuzzyTyping,
            enableNeuralFuzzy: opts.enableNeuralFuzzy,
            strictAssets: opts.strictAssets
        )
    }

    func makeLexicon(phoneticMap: [Character: Set<String>]? = nil, logNoiseStats: Bool = false) -> LexiconStore {
        let lexicon = LexiconStore()
        if let phoneticMap {
            lexicon.setPhoneticMap(phoneticMap)
        }
        if !hotwords.isEmpty {
            lexicon.loadHotwords(hotwords)
        }
        if !workspaceIdentifiers.isEmpty {
            let stats = lexicon.loadWorkspaceIdentifiers(
                workspaceIdentifiers,
                scheme: scheme,
                enforceCollisionFilter: (noiseMode == "filtered")
            )
            if logNoiseStats {
                fputs(
                    "[MixedBenchCLI] Workspace noise (\(noiseMode)): total=\(stats.total) injected=\(stats.injectedSafe) withheld_colliding=\(stats.withheldColliding) ignored=\(stats.ignored)\n",
                    stderr
                )
            }
        }
        return lexicon
    }

    func loadMmapLexicon(from path: String) -> MmapLexicon {
        let t0 = DispatchTime.now().uptimeNanoseconds
        guard let mapped = MmapLexicon(url: URL(fileURLWithPath: path)) else {
            fputs("Error: failed to load lexicon.bin at \(path)\n", stderr)
            exit(1)
        }
        let loadMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
        fputs(
            String(
                format: "[MixedBenchCLI] MmapLexicon coldLoad=%.3f ms (cnEntries=%d, enEntries=%d, size=%.2f MB)\n",
                loadMs, mapped.cnEntryCount, mapped.enEntryCount, Double(mapped.fileSize) / (1024.0 * 1024.0)
            ),
            stderr
        )
        return mapped
    }

    func makeInputEngine(
        lexicon: LexiconStore,
        mmapLexicon: MmapLexicon,
        userMemory: UserMemory,
        sharedNeuralTemplate: NeuralEngine? = nil
    ) -> (engine: any InputEngine, base: LexiconEngine, neural: NeuralEngine?) {
        let base = makeEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)
        guard let modelsDirPath else {
            return (base, base, nil)
        }
        if let tmpl = sharedNeuralTemplate {
            let rebound = tmpl.rebinding(
                fallback: base,
                userMemory: userMemory,
                enableSubEditBeam: enableNeuralFuzzy
            )
            return (rebound, base, rebound)
        }
        guard let neural = NeuralEngine(
            modelDirectory: URL(fileURLWithPath: modelsDirPath, isDirectory: true),
            fallback: base,
            userMemory: userMemory,
            enableSubEditBeam: enableNeuralFuzzy,
            strictAssets: strictAssets,
            loadRescorer: !disableRescorer
        ) else {
            fputs("Error: failed to load NeuralEngine from \(modelsDirPath) (strictAssets=\(strictAssets))\n", stderr)
            exit(1)
        }
        fputs(
            "[MixedBenchCLI] Loaded NeuralEngine from \(modelsDirPath) (lexBin=\(neural.loadedLexiconBinary), decoderBuckets=\(neural.decoderBuckets), rescorerBuckets=\(neural.rescorerBuckets), lexFuzzy=\(enableFuzzyTyping), neuralFuzzy=\(enableNeuralFuzzy))\n",
            stderr
        )
        return (neural, base, neural)
    }

    func decode(
        engine: any InputEngine,
        rawCode: String,
        context: TypingContext,
        profileOverride: BenchDecodeProfile? = nil,
        captureTrace: Bool = false
    ) -> BenchDecodeResult {
        decodeWithBenchProfile(
            engine: engine,
            rawCode: rawCode,
            context: context,
            profile: profileOverride ?? decodeProfile,
            emojiLexicon: emojiLexicon,
            captureTrace: captureTrace
        )
    }

    func makeDiagnostics(
        neural: NeuralEngine?,
        profileOverride: BenchDecodeProfile? = nil
    ) -> EngineDiagnostics {
        let activeProfile = profileOverride ?? decodeProfile
        return EngineDiagnostics(
            engine_kind: neural != nil ? "neural" : "lexicon",
            decode_profile: activeProfile.kind.rawValue,
            candidate_limit: activeProfile.candidateLimit,
            include_prefixes: activeProfile.includePrefixes,
            include_emoji: activeProfile.includeEmoji,
            enable_lexicon_fuzzy: enableFuzzyTyping,
            enable_neural_fuzzy: neural != nil ? enableNeuralFuzzy : false,
            strict_assets: strictAssets,
            lexicon_binary_loaded: neural?.loadedLexiconBinary,
            rescorer_loaded: neural.map { $0.rescorer != nil },
            rescorer_buckets: neural?.rescorerBuckets ?? [],
            per_case_hotwords_applied: false
        )
    }

    func makeEngine(
        lexicon: LexiconStore,
        mmapLexicon: MmapLexicon,
        userMemory: UserMemory
    ) -> LexiconEngine {
        if lexicon.phoneticMap().isEmpty {
            lexicon.setPhoneticMap(mmapLexicon.buildSingleCharPhoneticMap())
        }
        return LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            enableFuzzyTyping: enableFuzzyTyping
        )
    }
}

func applyCaseMemorySetup(
    testCase: BenchInputCase,
    preceding: String,
    appPrior: AppLanguagePrior,
    userMemory: UserMemory,
    memoryDirty: inout Bool
) {
    if memoryDirty {
        userMemory.clearAll()
        memoryDirty = false
    }
    if let topics = testCase.topic_history, !topics.isEmpty {
        for topic in topics {
            userMemory.observeTopicText(topic)
        }
        memoryDirty = true
    }
    if let priorSel = testCase.prior_user_selection {
        userMemory.recordSelectionWithFeedback(
            rawCode: priorSel.raw_code,
            chosenText: priorSel.chosen,
            skippedTopTexts: priorSel.skipped ?? [],
            precedingText: preceding,
            appPrior: appPrior
        )
        memoryDirty = true
    }
}
