import Foundation
import MixedCore

// MARK: - Shared Bench Types & Helpers

enum BenchMode: String {
    case `static`
    case streaming
    case session
    case formatting
    case paragraph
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
    let hotwords: [String]?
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

struct BenchFeatureCandidate: Codable {
    let text: String
    let is_gold: Bool
    let is_cn_hijack: Bool
    let features: [Double]
    let fixed_offset: Double?

    init(
        text: String,
        is_gold: Bool,
        is_cn_hijack: Bool,
        features: [Double],
        fixed_offset: Double? = nil
    ) {
        self.text = text
        self.is_gold = is_gold
        self.is_cn_hijack = is_cn_hijack
        self.features = features
        self.fixed_offset = fixed_offset
    }
}

struct BenchFeatureRow: Codable {
    let id: String
    let category: String
    let expected: String
    let is_pure_cn_target: Bool
    let candidates: [BenchFeatureCandidate]
}

struct BenchCLIOptions {
    let mode: BenchMode
    let lexiconBinPath: String?
    let schemePath: String?
    let datasetPath: String
    let gramPath: String?
    let gramWeight: Double
    let enLMPath: String?
    let neuralLMPath: String?
    let neuralLMTokenizerPath: String?
    let neuralLMWeight: Double
    let beamWidthOverride: Int?
    let enableBeamDeduplication: Bool
    let topK: Int
    let classLMPath: String?
    let latticeWeightsPath: String?
    let rerankerPath: String?
    let hotwordsPath: String?
    let workspaceNoisePath: String?
    let noiseMode: String
    let disableDisambiguator: Bool
    let enableFuzzyTyping: Bool
    let dumpV2FeaturesPath: String?
    let dumpLatticeFeaturesPath: String?
    let verboseFP: Bool
    let sealed: Bool
    let outputPath: String?
    let summaryJSONPath: String?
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
    if q <= 0.5 && abs(q - 0.5) < 1e-9 {
        return sorted[sorted.count / 2]
    }
    let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count) * q)))
    return sorted[idx]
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

func resolveOptionalConfigURL(explicitPath: String?, fileName: String, schemePath: String) -> URL? {
    if let explicitPath {
        return URL(fileURLWithPath: explicitPath)
    }
    let cwdURL = URL(fileURLWithPath: "config/\(fileName)")
    if FileManager.default.fileExists(atPath: cwdURL.path) {
        return cwdURL
    }
    let parentURL = URL(fileURLWithPath: "../config/\(fileName)")
    if FileManager.default.fileExists(atPath: parentURL.path) {
        return parentURL
    }
    let schemeConfigURL = URL(fileURLWithPath: schemePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent(fileName)
    if FileManager.default.fileExists(atPath: schemeConfigURL.path) {
        return schemeConfigURL
    }
    return nil
}

struct BenchEngineConfig {
    let scheme: ShuangpinScheme
    let hotwords: [UserHotword]
    let workspaceIdentifiers: [String]
    let workspaceTier2Tokens: Set<String>
    let noiseMode: String
    let gramLM: RimeGramLM?
    let gramWeight: Double
    let englishLM: EnglishStatisticalLM?
    let neuralLM: CoreMLNeuralLM?
    let neuralLMWeight: Double
    let beamWidthOverride: Int?
    let enableBeamDeduplication: Bool
    let classLM: CrossLingualClassLM
    let latticeWeights: LogLinearLatticeWeights
    let rerankerModel: RerankerModel?
    let enableFuzzyTyping: Bool

    static func load(from opts: BenchCLIOptions, schemePath: String) throws -> BenchEngineConfig {
        let scheme = try ShuangpinScheme.load(from: URL(fileURLWithPath: schemePath))

        var hotwords: [UserHotword] = []
        if let hwPath = opts.hotwordsPath {
            hotwords = try UserHotwordsLoader.load(from: URL(fileURLWithPath: hwPath))
        }

        var identifiers: [String] = []
        var tier2Tokens: Set<String> = []
        if let noisePath = opts.workspaceNoisePath {
            guard opts.noiseMode == "tiered" || opts.noiseMode == "naive" else {
                fputs("Error: --noise-mode must be 'tiered' or 'naive'\n", stderr)
                exit(2)
            }
            let noiseRaw = try String(contentsOfFile: noisePath, encoding: .utf8)
            identifiers = noiseRaw
                .components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty && !$0.hasPrefix("#") }
            if opts.noiseMode == "tiered" {
                for id in identifiers {
                    if WorkspaceIdentifierClassifier.classify(id, scheme: scheme) == .tier2Colliding {
                        tier2Tokens.insert(id.lowercased())
                    }
                }
            }
        }

        var gramLM: RimeGramLM?
        if let gramPath = opts.gramPath {
            let gramURL = URL(fileURLWithPath: gramPath)
            guard let loaded = RimeGramLM(url: gramURL) else {
                fputs("Error: failed to load Rime .gram model at \(gramPath)\n", stderr)
                exit(1)
            }
            gramLM = loaded
        }

        var englishLM: EnglishStatisticalLM?
        if let enLMPath = opts.enLMPath {
            let enLMURL = URL(fileURLWithPath: enLMPath)
            guard let loaded = EnglishStatisticalLM(url: enLMURL) else {
                fputs("Error: failed to load EnglishStatisticalLM at \(enLMPath)\n", stderr)
                exit(1)
            }
            englishLM = loaded
        }

        var neuralLM: CoreMLNeuralLM?
        if let neuralPath = opts.neuralLMPath {
            let modelURL = URL(fileURLWithPath: neuralPath)
            let tokURL: URL
            if let explicitTok = opts.neuralLMTokenizerPath {
                tokURL = URL(fileURLWithPath: explicitTok)
            } else {
                tokURL = modelURL.deletingLastPathComponent().appendingPathComponent("neural_lm_tokenizer.json")
            }
            guard let loaded = CoreMLNeuralLM(modelURL: modelURL, tokenizerURL: tokURL) else {
                fputs("Error: failed to load CoreML neural LM at \(neuralPath) (tokenizer: \(tokURL.path))\n", stderr)
                exit(1)
            }
            neuralLM = loaded
        }

        let classLM: CrossLingualClassLM
        if let classLMURL = resolveOptionalConfigURL(explicitPath: opts.classLMPath, fileName: "class_lm.json", schemePath: schemePath) {
            classLM = try CrossLingualClassLM.load(from: classLMURL)
        } else {
            classLM = .default
        }

        let latticeWeights: LogLinearLatticeWeights
        if let lwURL = resolveOptionalConfigURL(explicitPath: opts.latticeWeightsPath, fileName: "lattice_weights.json", schemePath: schemePath) {
            latticeWeights = try LogLinearLatticeWeights.load(from: lwURL)
        } else {
            latticeWeights = .default
        }

        let rerankerModel: RerankerModel?
        if opts.disableDisambiguator {
            rerankerModel = nil
        } else if let rerankerURL = resolveOptionalConfigURL(explicitPath: opts.rerankerPath, fileName: "reranker_weights.json", schemePath: schemePath) {
            rerankerModel = try RerankerModel.load(from: rerankerURL)
        } else {
            rerankerModel = .default
        }

        return BenchEngineConfig(
            scheme: scheme,
            hotwords: hotwords,
            workspaceIdentifiers: identifiers,
            workspaceTier2Tokens: tier2Tokens,
            noiseMode: opts.noiseMode,
            gramLM: gramLM,
            gramWeight: opts.gramWeight,
            englishLM: englishLM,
            neuralLM: neuralLM,
            neuralLMWeight: opts.neuralLMWeight,
            beamWidthOverride: opts.beamWidthOverride,
            enableBeamDeduplication: opts.enableBeamDeduplication,
            classLM: classLM,
            latticeWeights: latticeWeights,
            rerankerModel: rerankerModel,
            enableFuzzyTyping: opts.enableFuzzyTyping
        )
    }

    func makeLexicon(logNoiseStats: Bool = false) -> LexiconStore {
        let lexicon = LexiconStore()
        if !hotwords.isEmpty {
            lexicon.loadHotwords(hotwords)
        }
        if !workspaceIdentifiers.isEmpty {
            let stats = lexicon.loadWorkspaceIdentifiers(
                workspaceIdentifiers,
                scheme: scheme,
                enforceCollisionTiering: (noiseMode == "tiered")
            )
            if logNoiseStats {
                fputs(
                    "[MixedBenchCLI] Workspace noise (\(noiseMode)): total=\(stats.total) injected=\(stats.injectedTier1) withheld_tier2=\(stats.withheldTier2) ignored=\(stats.ignored)\n",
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

    func makeEngine(
        lexicon: LexiconStore,
        mmapLexicon: MmapLexicon,
        userMemory: UserMemory
    ) -> MixedEngine {
        MixedEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            gramLM: gramLM,
            gramWeight: gramWeight,
            beamWidthOverride: beamWidthOverride,
            enableBeamDeduplication: enableBeamDeduplication,
            latticeWeights: latticeWeights,
            classLM: classLM,
            rerankerModel: rerankerModel,
            neuralLM: neuralLM,
            neuralLMWeight: neuralLM != nil ? neuralLMWeight : 0.0,
            enableFuzzyTyping: enableFuzzyTyping,
            englishLM: englishLM
        )
    }
}

func applyCaseMemorySetup(
    testCase: BenchInputCase,
    preceding: String,
    appPrior: AppLanguagePrior,
    userMemory: UserMemory,
    decoder: MixedLatticeDecoder,
    memoryDirty: inout Bool
) {
    var mutated = false
    if memoryDirty {
        userMemory.clearAll()
        memoryDirty = false
        mutated = true
    }
    if let topics = testCase.topic_history, !topics.isEmpty {
        for topic in topics {
            userMemory.observeTopicText(topic)
        }
        memoryDirty = true
        mutated = true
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
        mutated = true
    }
    if mutated {
        decoder.invalidateCache()
    }
}
