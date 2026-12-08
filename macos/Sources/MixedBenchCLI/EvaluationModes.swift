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
            enableFuzzyTyping: enableFuzzyTyping
        )
    }
}

private func applyCaseMemorySetup(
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

// MARK: - Mode 1: Static

private struct StaticCategorySummary: Codable {
    let total: Int
    let top1: Int
    let case_insensitive_top1: Int
    let top5: Int
    let cer_edits: Int
    let cer_ref_chars: Int
    let cer: Double
    let cn_target_total: Int
    let cn_hijack_fp: Int
    let kspc: Double
    let prefix_reach_hits: Int
    let prefix_reach_total: Int
}

private struct StaticModeSummary: Codable {
    let mode: String
    let total: Int
    let top1: Int
    let case_insensitive_top1: Int
    let top5: Int
    let cer: Double
    let cer_edits: Int
    let cer_ref_chars: Int
    let cn_target_total: Int
    let cn_hijack_fp: Int
    let p50_ms: Double
    let p95_ms: Double
    let p99_ms: Double
    let p50_us: Double
    let p95_us: Double
    let p99_us: Double
    let stage_dp_p50_us: Double
    let stage_rerank_p50_us: Double
    let kspc: Double
    let prefix_reach_hits: Int
    let prefix_reach_total: Int
    let categories: [String: StaticCategorySummary]
}

private func simulateKSPCAndPrefixReach(
    rawCode: String,
    expected: String,
    context: TypingContext,
    engine: MixedEngine,
    formatter: MixedTextFormatter
) -> (keystrokes: Int, prefixReach7: Bool?) {
    let cands63 = engine.decode(rawCode: rawCode, context: context, limit: 63, includePrefixes: true)

    var prefixReach7: Bool? = nil
    if rawCode.count >= 4 {
        let full7 = engine.decode(rawCode: rawCode, context: context, limit: 7, includePrefixes: false)
        var reached = full7.contains(where: { $0.text == expected })
        if !reached {
            for cand in cands63.prefix(7) {
                var trial = CompositionSession()
                for ch in rawCode { trial.append(ch) }
                switch trial.select(candidate: cand, formatter: formatter) {
                case .committed(let result):
                    if result.text == expected { reached = true }
                case .partialLocked(let locked, _):
                    if !locked.isEmpty && expected.hasPrefix(locked) { reached = true }
                }
                if reached { break }
            }
        }
        prefixReach7 = reached
    }

    if let exactIdx = cands63.firstIndex(where: { !$0.isPartial && $0.text == expected }) {
        let selKeys = (exactIdx < 7) ? 1 : (2 + (exactIdx / 7))
        return (rawCode.count + selKeys, prefixReach7)
    }

    // Greedily select the longest matching prefix candidate step-by-step using CompositionSession.
    var session = CompositionSession()
    for ch in rawCode { session.append(ch) }
    var selectionKeys = 0
    var reachedFull = false
    let maxSteps = rawCode.count + 2
    var step = 0

    while session.isComposing && step < maxSteps {
        step += 1
        let lockedPrefix = session.lockedText(formatter: formatter)
        let stepCtx = context.appendingPrecedingText(lockedPrefix)
        let stepCands = (step == 1)
            ? cands63
            : engine.decode(rawCode: session.remainingRawCode, context: stepCtx, limit: 63, includePrefixes: true)

        var committedMatch: (rank: Int, session: CompositionSession)? = nil
        var bestPartial: (consumed: Int, rank: Int, session: CompositionSession)? = nil

        for (rank, cand) in stepCands.enumerated() {
            var trial = session
            switch trial.select(candidate: cand, formatter: formatter) {
            case .committed(let result):
                if result.text == expected {
                    committedMatch = (rank, trial)
                }
            case .partialLocked(let locked, _):
                if !locked.isEmpty && expected.hasPrefix(locked) {
                    if let cur = bestPartial {
                        if cand.consumedCodeLength > cur.consumed
                            || (cand.consumedCodeLength == cur.consumed && rank < cur.rank) {
                            bestPartial = (cand.consumedCodeLength, rank, trial)
                        }
                    } else {
                        bestPartial = (cand.consumedCodeLength, rank, trial)
                    }
                }
            }
            if committedMatch != nil { break }
        }

        if let hit = committedMatch {
            selectionKeys += (hit.rank < 7) ? 1 : (2 + (hit.rank / 7))
            session = hit.session
            reachedFull = true
            break
        } else if let part = bestPartial {
            selectionKeys += (part.rank < 7) ? 1 : (2 + (part.rank / 7))
            session = part.session
        } else {
            break
        }
    }

    let keystrokes = reachedFull ? (rawCode.count + selectionKeys) : (rawCode.count + expected.count)
    return (keystrokes, prefixReach7)
}

func runStaticMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let userMemory = UserMemory(sqliteURL: nil, hanziToCodes: mmapLexicon.buildSingleCharPhoneticMap())
    let engine = config.makeEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)

    let v2Reranker = CandidateReranker(
        model: config.rerankerModel ?? .default,
        gramLM: config.gramLM,
        classLM: config.classLM
    )
    var v2FeatureRows: [String] = []
    var latticeFeatureRows: [String] = []

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()
    let formatter = MixedTextFormatter()

    var outputs: [String] = []
    var latencies: [Double] = []
    var dpUsSamples: [Double] = []
    var rerankUsSamples: [Double] = []
    var exactHits = 0
    var caseInsensitiveHits = 0
    var top5Hits = 0
    var totalCEREdits = 0
    var totalCERRefChars = 0
    var total = 0
    var cnTargetTotal = 0
    var cnHijackFP = 0
    var totalKeystrokes = 0
    var totalExpectedChars = 0
    var prefixReachHits = 0
    var prefixReachTotal = 0
    var fpSamples: [(id: String, expected: String, predicted: String)] = []
    var byCategory: [String: CategoryStats] = [:]
    var memoryDirty = false

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let testCase = try jsonDecoder.decode(BenchInputCase.self, from: data)
        let category = testCase.category ?? "uncategorized"
        let appPrior = parseAppPrior(testCase.app_prior)
        let preceding = testCase.context ?? ""

        applyCaseMemorySetup(
            testCase: testCase,
            preceding: preceding,
            appPrior: appPrior,
            userMemory: userMemory,
            decoder: engine.decoder,
            memoryDirty: &memoryDirty
        )

        let ctx = TypingContext(
            precedingText: preceding,
            appPrior: appPrior,
            workspaceTier2Tokens: config.workspaceTier2Tokens
        )

        if !opts.sealed && opts.dumpLatticeFeaturesPath != nil {
            let decodedWithFeats = engine.decoder.decodeWithFeatures(rawCode: testCase.raw_code, context: ctx, topK: 12)
            let isPureCN = !containsASCIILetter(testCase.expected)
            let latCands = decodedWithFeats.map { item in
                BenchFeatureCandidate(
                    text: item.candidate.text,
                    is_gold: item.candidate.text == testCase.expected,
                    is_cn_hijack: isPureCN && containsASCIILetter(item.candidate.text),
                    features: item.features.toArray(),
                    fixed_offset: item.fixedOffset
                )
            }
            let row = BenchFeatureRow(
                id: testCase.id,
                category: category,
                expected: testCase.expected,
                is_pure_cn_target: isPureCN,
                candidates: latCands
            )
            if let encodedRow = try? jsonEncoder.encode(row),
               let rowStr = String(data: encodedRow, encoding: .utf8) {
                latticeFeatureRows.append(rowStr)
            }
        }

        if !opts.sealed && opts.dumpV2FeaturesPath != nil {
            let rawLattice = engine.decoder.decode(rawCode: testCase.raw_code, context: ctx, topK: 12)
            let bestLattice = rawLattice.first?.score ?? 0.0
            let isPureCN = !containsASCIILetter(testCase.expected)
            let memSnap = userMemory.snapshot()
            let v2FeatCands = rawLattice.map { cand in
                let sig = RerankerSignals(
                    cacheLMScore: memSnap.cacheBonus(forCandidateText: cand.text, segments: cand.segments),
                    userContextMargin: memSnap.contextMarginBonus(
                        rawCode: testCase.raw_code,
                        text: cand.text,
                        precedingText: preceding,
                        appPrior: appPrior
                    ),
                    fuzzyPenalty: cand.fuzzyPenalty
                )
                return BenchFeatureCandidate(
                    text: cand.text,
                    is_gold: cand.text == testCase.expected,
                    is_cn_hijack: isPureCN && containsASCIILetter(cand.text),
                    features: v2Reranker.extractFeatures(
                        candidate: cand,
                        bestLatticeScore: bestLattice,
                        context: ctx,
                        signals: sig
                    )
                )
            }
            let row = BenchFeatureRow(
                id: testCase.id,
                category: category,
                expected: testCase.expected,
                is_pure_cn_target: isPureCN,
                candidates: v2FeatCands
            )
            if let encodedRow = try? jsonEncoder.encode(row),
               let rowStr = String(data: encodedRow, encoding: .utf8) {
                v2FeatureRows.append(rowStr)
            }
        }

        let t0 = DispatchTime.now().uptimeNanoseconds
        let (cands, stageTimings) = engine.decodeWithTimings(rawCode: testCase.raw_code, context: ctx, limit: max(5, opts.topK))
        let t1 = DispatchTime.now().uptimeNanoseconds
        let elapsedMs = Double(t1 &- t0) / 1_000_000.0
        latencies.append(elapsedMs)
        dpUsSamples.append(Double(stageTimings.dpNs) / 1_000.0)
        rerankUsSamples.append(Double(stageTimings.rerankNs) / 1_000.0)

        let topText = cands.first?.text ?? ""
        let topTexts = cands.map(\.text)
        let isExact = (topText == testCase.expected)
        let isCaseInsensitiveExact = (topText.lowercased() == testCase.expected.lowercased())
        let inTop5 = topTexts.prefix(5).contains(testCase.expected)
        let editDist = characterEditDistance(topText, testCase.expected)
        let refChars = testCase.expected.count

        let isPureChineseTarget = !containsASCIILetter(testCase.expected)
        let isHijackFP = isPureChineseTarget && containsASCIILetter(topText)

        let (caseKeys, reach7) = simulateKSPCAndPrefixReach(
            rawCode: testCase.raw_code,
            expected: testCase.expected,
            context: ctx,
            engine: engine,
            formatter: formatter
        )

        total += 1
        if isExact { exactHits += 1 }
        if isCaseInsensitiveExact { caseInsensitiveHits += 1 }
        if inTop5 { top5Hits += 1 }
        totalCEREdits += editDist
        totalCERRefChars += refChars
        if isPureChineseTarget {
            cnTargetTotal += 1
            if isHijackFP {
                cnHijackFP += 1
                if !opts.sealed {
                    fpSamples.append((testCase.id, testCase.expected, topText))
                }
            }
        }
        totalKeystrokes += caseKeys
        totalExpectedChars += testCase.expected.count
        if let r = reach7 {
            prefixReachTotal += 1
            if r { prefixReachHits += 1 }
        }

        var cat = byCategory[category, default: CategoryStats()]
        cat.total += 1
        if isExact { cat.top1 += 1 }
        if isCaseInsensitiveExact { cat.caseInsensitiveTop1 += 1 }
        if inTop5 { cat.top5 += 1 }
        cat.cerEdits += editDist
        cat.cerRefChars += refChars
        if isPureChineseTarget {
            cat.cnTargetTotal += 1
            if isHijackFP { cat.cnHijackFP += 1 }
        }
        cat.totalKeystrokes += caseKeys
        cat.totalExpectedChars += testCase.expected.count
        if let r = reach7 {
            cat.prefixReachTotal += 1
            if r { cat.prefixReachHits += 1 }
        }
        byCategory[category] = cat

        if !opts.sealed {
            let record = BenchPredictionOutput(
                id: testCase.id,
                category: category,
                predicted: topText,
                top_candidates: topTexts,
                latency_ms: roundTo(elapsedMs, decimals: 2),
                exact: isExact,
                case_insensitive_exact: isCaseInsensitiveExact,
                cer_edits: editDist,
                cn_hijack_fp: isHijackFP
            )
            let encoded = try jsonEncoder.encode(record)
            if let jsonLine = String(data: encoded, encoding: .utf8) {
                outputs.append(jsonLine)
            }
        }
    }

    if !opts.sealed, let dumpV2FeaturesPath = opts.dumpV2FeaturesPath {
        try (v2FeatureRows.joined(separator: "\n") + "\n").write(toFile: dumpV2FeaturesPath, atomically: true, encoding: .utf8)
    }
    if !opts.sealed, let dumpLatticeFeaturesPath = opts.dumpLatticeFeaturesPath {
        try (latticeFeatureRows.joined(separator: "\n") + "\n").write(toFile: dumpLatticeFeaturesPath, atomically: true, encoding: .utf8)
    }

    if !opts.sealed {
        if let outPath = opts.outputPath {
            try (outputs.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
        } else if !opts.verboseFP {
            print(outputs.joined(separator: "\n"))
        }
    }

    let sortedLat = latencies.sorted()
    let p50 = percentile(sortedLat, 0.50)
    let p95 = percentile(sortedLat, 0.95)
    let p99 = percentile(sortedLat, 0.99)
    let p50Us = p50 * 1_000.0
    let p95Us = p95 * 1_000.0
    let p99Us = p99 * 1_000.0
    let dpP50Us = percentile(dpUsSamples.sorted(), 0.50)
    let rerankP50Us = percentile(rerankUsSamples.sorted(), 0.50)
    let top1Pct = total > 0 ? (Double(exactHits) * 100.0 / Double(total)) : 0.0
    let ciTop1Pct = total > 0 ? (Double(caseInsensitiveHits) * 100.0 / Double(total)) : 0.0
    let top5Pct = total > 0 ? (Double(top5Hits) * 100.0 / Double(total)) : 0.0
    let cer = totalCERRefChars > 0 ? (Double(totalCEREdits) / Double(totalCERRefChars)) : 0.0
    let cerPct = cer * 100.0
    let fpPct = cnTargetTotal > 0 ? (Double(cnHijackFP) * 100.0 / Double(cnTargetTotal)) : 0.0
    let kspc = totalExpectedChars > 0 ? (Double(totalKeystrokes) / Double(totalExpectedChars)) : 0.0
    let reachPct = prefixReachTotal > 0 ? (Double(prefixReachHits) * 100.0 / Double(prefixReachTotal)) : 0.0

    fputs(
        String(
            format: "[MixedBenchCLI] Top1: %d/%d (%.1f%%) | CI-Top1: %d/%d (%.1f%%) | Top5: %d/%d (%.1f%%) | CER: %.2f%% (%d/%d) | CN-Hijack FPR: %d/%d (%.1f%%) | P50: %.3f ms (%.1f us) | P95: %.3f ms (%.1f us) | P99: %.3f ms (%.1f us) | Stages P50: dp=%.1f us, rerank=%.1f us\n",
            exactHits, total, top1Pct,
            caseInsensitiveHits, total, ciTop1Pct,
            top5Hits, total, top5Pct,
            cerPct, totalCEREdits, totalCERRefChars,
            cnHijackFP, cnTargetTotal, fpPct,
            p50, p50Us, p95, p95Us, p99, p99Us, dpP50Us, rerankP50Us
        ),
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] KSPC: %.3f | PrefixReach@7: %d/%d (%.1f%%)\n",
            kspc,
            prefixReachHits,
            prefixReachTotal,
            reachPct
        ),
        stderr
    )

    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let catCERPct = s.cerRefChars > 0 ? (Double(s.cerEdits) * 100.0 / Double(s.cerRefChars)) : 0.0
        let fpNote = s.cnTargetTotal > 0 ? " | CN-FP: \(s.cnHijackFP)/\(s.cnTargetTotal)" : ""
        fputs("  - \(key): top1 \(s.top1)/\(s.total), ci_top1 \(s.caseInsensitiveTop1)/\(s.total), top5 \(s.top5)/\(s.total), cer \(String(format: "%.2f", catCERPct))%\(fpNote)\n", stderr)
    }

    if !opts.sealed && opts.verboseFP && !fpSamples.isEmpty {
        fputs("[MixedBenchCLI] CN-Hijack FP samples (\(fpSamples.count)):\n", stderr)
        for item in fpSamples.prefix(15) {
            fputs("  * \(item.id): expected=\(item.expected) got=\(item.predicted)\n", stderr)
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let catSummary = byCategory.mapValues { s in
            let catCER = s.cerRefChars > 0 ? Double(s.cerEdits) / Double(s.cerRefChars) : 0.0
            return StaticCategorySummary(
                total: s.total,
                top1: s.top1,
                case_insensitive_top1: s.caseInsensitiveTop1,
                top5: s.top5,
                cer_edits: s.cerEdits,
                cer_ref_chars: s.cerRefChars,
                cer: roundTo(catCER, decimals: 6),
                cn_target_total: s.cnTargetTotal,
                cn_hijack_fp: s.cnHijackFP,
                kspc: roundTo(s.totalExpectedChars > 0 ? Double(s.totalKeystrokes) / Double(s.totalExpectedChars) : 0.0, decimals: 4),
                prefix_reach_hits: s.prefixReachHits,
                prefix_reach_total: s.prefixReachTotal
            )
        }
        let summary = StaticModeSummary(
            mode: "static",
            total: total,
            top1: exactHits,
            case_insensitive_top1: caseInsensitiveHits,
            top5: top5Hits,
            cer: roundTo(cer, decimals: 6),
            cer_edits: totalCEREdits,
            cer_ref_chars: totalCERRefChars,
            cn_target_total: cnTargetTotal,
            cn_hijack_fp: cnHijackFP,
            p50_ms: roundTo(p50, decimals: 4),
            p95_ms: roundTo(p95, decimals: 4),
            p99_ms: roundTo(p99, decimals: 4),
            p50_us: roundTo(p50Us, decimals: 2),
            p95_us: roundTo(p95Us, decimals: 2),
            p99_us: roundTo(p99Us, decimals: 2),
            stage_dp_p50_us: roundTo(dpP50Us, decimals: 2),
            stage_rerank_p50_us: roundTo(rerankP50Us, decimals: 2),
            kspc: roundTo(kspc, decimals: 4),
            prefix_reach_hits: prefixReachHits,
            prefix_reach_total: prefixReachTotal,
            categories: catSummary
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}

// MARK: - Mode 2: Streaming

private struct StreamingFlickerEvent: Codable {
    let id: String
    let category: String
    let k: Int
    let prefix: String
    let prev_top1: String
    let curr_top1: String
    let stable_len: Int
    let case_flickers: Int
    let case_transitions: Int
}

private struct StreamingCaseOutput: Codable {
    let id: String
    let category: String
    let raw_code: String
    let expected: String
    let keystrokes: Int
    let preedit_fidelity_hits: Int
    let stability_hits: Int
    let stability_total: Int
    let even_to_odd_hits: Int
    let even_to_odd_total: Int
    let monotonic_hits: Int
    let max_latency_ms: Double
}

private struct StreamingSummary: Codable {
    let mode: String
    let total_cases: Int
    let total_keystrokes: Int
    let preedit_fidelity: Double
    let preedit_fidelity_hits: Int
    let prefix_stability: Double
    let flicker_rate: Double
    let stability_hits: Int
    let stability_total: Int
    let even_to_odd_stability: Double
    let even_to_odd_hits: Int
    let even_to_odd_total: Int
    let candidate_monotonicity: Double
    let monotonic_hits: Int
    let keystroke_p50_ms: Double
    let keystroke_p95_ms: Double
    let keystroke_p99_ms: Double
    let keystroke_p50_us: Double
    let keystroke_p95_us: Double
    let keystroke_p99_us: Double
    let stage_dp_p50_us: Double
    let stage_rerank_p50_us: Double
    let stage_prefix_p50_us: Double
    let worst_flickers: [StreamingFlickerEvent]
}

func runStreamingMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let userMemory = UserMemory(sqliteURL: nil, hanziToCodes: mmapLexicon.buildSingleCharPhoneticMap())
    let engine = config.makeEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()

    var totalCases = 0
    var totalKeystrokes = 0
    var preeditFidelityHits = 0
    var stabilityHits = 0
    var stabilityTotal = 0
    var evenToOddHits = 0
    var evenToOddTotal = 0
    var monotonicHits = 0
    var allLatencies: [Double] = []
    var dpUsSamples: [Double] = []
    var rerankUsSamples: [Double] = []
    var prefixUsSamples: [Double] = []
    var caseOutputs: [String] = []
    var caseFlickers: [(flickers: Int, transitions: Int, firstEvent: StreamingFlickerEvent)] = []
    var memoryDirty = false

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let testCase = try jsonDecoder.decode(BenchInputCase.self, from: data)
        let category = testCase.category ?? "uncategorized"
        let appPrior = parseAppPrior(testCase.app_prior)
        let preceding = testCase.context ?? ""

        applyCaseMemorySetup(
            testCase: testCase,
            preceding: preceding,
            appPrior: appPrior,
            userMemory: userMemory,
            decoder: engine.decoder,
            memoryDirty: &memoryDirty
        )

        let ctx = TypingContext(
            precedingText: preceding,
            appPrior: appPrior,
            workspaceTier2Tokens: config.workspaceTier2Tokens
        )

        totalCases += 1
        let chars = Array(testCase.raw_code)
        var prevTopText = ""
        var casePreeditHits = 0
        var caseStabHits = 0
        var caseStabTotal = 0
        var caseEvenOddHits = 0
        var caseEvenOddTotal = 0
        var caseMonoHits = 0
        var caseMaxLat = 0.0
        var caseFlickerCount = 0
        var firstFlickerInCase: StreamingFlickerEvent?

        for k in 1...max(0, chars.count) {
            guard k <= chars.count else { break }
            let prefix = String(chars[0..<k])
            let t0 = DispatchTime.now().uptimeNanoseconds
            let (cands, stageTimings) = engine.decodeWithTimings(rawCode: prefix, context: ctx, limit: 63, includePrefixes: true)
            let t1 = DispatchTime.now().uptimeNanoseconds
            let elapsedMs = Double(t1 &- t0) / 1_000_000.0
            allLatencies.append(elapsedMs)
            dpUsSamples.append(Double(stageTimings.dpNs) / 1_000.0)
            rerankUsSamples.append(Double(stageTimings.rerankNs) / 1_000.0)
            prefixUsSamples.append(Double(stageTimings.prefixNs) / 1_000.0)
            if elapsedMs > caseMaxLat { caseMaxLat = elapsedMs }

            let top1 = cands.first
            let currTopText = top1?.text ?? ""
            let preedit = PreeditFormatter.format(rawCode: prefix, candidate: top1)

            totalKeystrokes += 1
            if preedit.replacingOccurrences(of: "'", with: "") == prefix {
                preeditFidelityHits += 1
                casePreeditHits += 1
            }

            // Candidate monotonicity (ignoring raw ASCII fallback at end).
            let checkCands: [Candidate]
            if cands.count > 1, let last = cands.last, last.text == prefix && last.score <= -900.0 {
                checkCands = Array(cands.dropLast())
            } else {
                checkCands = cands
            }
            var isMonotonic = true
            if checkCands.count >= 2 {
                for idx in 1..<checkCands.count {
                    if checkCands[idx].consumedCodeLength > checkCands[idx - 1].consumedCodeLength {
                        isMonotonic = false
                        break
                    }
                }
            }
            if isMonotonic {
                monotonicHits += 1
                caseMonoHits += 1
            }

            if k >= 3 {
                let stableLen = max(1, (k - 1) / 2)
                let prevChars = Array(prevTopText.filter { !$0.isWhitespace })
                let currChars = Array(currTopText.filter { !$0.isWhitespace })
                let reqLen = min(stableLen, prevChars.count)
                let isStable = reqLen > 0
                    && currChars.count >= reqLen
                    && prevChars.prefix(reqLen) == currChars.prefix(reqLen)

                stabilityTotal += 1
                caseStabTotal += 1
                if isStable {
                    stabilityHits += 1
                    caseStabHits += 1
                } else {
                    caseFlickerCount += 1
                    if firstFlickerInCase == nil {
                        firstFlickerInCase = StreamingFlickerEvent(
                            id: testCase.id,
                            category: category,
                            k: k,
                            prefix: prefix,
                            prev_top1: prevTopText,
                            curr_top1: currTopText,
                            stable_len: stableLen,
                            case_flickers: 0,
                            case_transitions: 0
                        )
                    }
                }

                if k % 2 == 1 {
                    evenToOddTotal += 1
                    caseEvenOddTotal += 1
                    if isStable {
                        evenToOddHits += 1
                        caseEvenOddHits += 1
                    }
                }
            }

            prevTopText = currTopText
        }

        if let firstEv = firstFlickerInCase, caseFlickerCount > 0 {
            let finalEv = StreamingFlickerEvent(
                id: firstEv.id,
                category: firstEv.category,
                k: firstEv.k,
                prefix: firstEv.prefix,
                prev_top1: firstEv.prev_top1,
                curr_top1: firstEv.curr_top1,
                stable_len: firstEv.stable_len,
                case_flickers: caseFlickerCount,
                case_transitions: caseStabTotal
            )
            caseFlickers.append((caseFlickerCount, caseStabTotal, finalEv))
        }

        if !opts.sealed && opts.outputPath != nil {
            let row = StreamingCaseOutput(
                id: testCase.id,
                category: category,
                raw_code: testCase.raw_code,
                expected: testCase.expected,
                keystrokes: chars.count,
                preedit_fidelity_hits: casePreeditHits,
                stability_hits: caseStabHits,
                stability_total: caseStabTotal,
                even_to_odd_hits: caseEvenOddHits,
                even_to_odd_total: caseEvenOddTotal,
                monotonic_hits: caseMonoHits,
                max_latency_ms: roundTo(caseMaxLat, decimals: 3)
            )
            if let data = try? jsonEncoder.encode(row), let str = String(data: data, encoding: .utf8) {
                caseOutputs.append(str)
            }
        }
    }

    if !opts.sealed, let outPath = opts.outputPath {
        let content = caseOutputs.isEmpty ? "" : (caseOutputs.joined(separator: "\n") + "\n")
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let sortedLat = allLatencies.sorted()
    let p50 = percentile(sortedLat, 0.50)
    let p95 = percentile(sortedLat, 0.95)
    let p99 = percentile(sortedLat, 0.99)
    let p50Us = p50 * 1_000.0
    let p95Us = p95 * 1_000.0
    let p99Us = p99 * 1_000.0
    let dpP50Us = percentile(dpUsSamples.sorted(), 0.50)
    let rerankP50Us = percentile(rerankUsSamples.sorted(), 0.50)
    let prefixP50Us = percentile(prefixUsSamples.sorted(), 0.50)

    let fidelity = totalKeystrokes > 0 ? Double(preeditFidelityHits) / Double(totalKeystrokes) : 1.0
    let stability = stabilityTotal > 0 ? Double(stabilityHits) / Double(stabilityTotal) : 1.0
    let flickerRate = 1.0 - stability
    let evenOddStability = evenToOddTotal > 0 ? Double(evenToOddHits) / Double(evenToOddTotal) : 1.0
    let monotonicity = totalKeystrokes > 0 ? Double(monotonicHits) / Double(totalKeystrokes) : 1.0

    let worst8 = caseFlickers
        .sorted { lhs, rhs in
            if lhs.flickers != rhs.flickers { return lhs.flickers > rhs.flickers }
            return lhs.firstEvent.id < rhs.firstEvent.id
        }
        .prefix(8)
        .map(\.firstEvent)

    fputs(
        String(
            format: "[MixedBenchCLI] Streaming: cases=%d keystrokes=%d | PreeditFidelity: %.2f%% (%d/%d) | PrefixStability: %.2f%% (Even->Odd: %.2f%%) | Monotonicity: %.2f%% | P50: %.3f ms (%.1f us) | P95: %.3f ms (%.1f us) | P99: %.3f ms (%.1f us) | Stages P50: dp=%.1f us, rerank=%.1f us, prefix=%.1f us\n",
            totalCases, totalKeystrokes,
            fidelity * 100.0, preeditFidelityHits, totalKeystrokes,
            stability * 100.0, evenOddStability * 100.0,
            monotonicity * 100.0,
            p50, p50Us, p95, p95Us, p99, p99Us, dpP50Us, rerankP50Us, prefixP50Us
        ),
        stderr
    )

    if !opts.sealed && !worst8.isEmpty {
        fputs("[MixedBenchCLI] Worst flickering examples (top \(worst8.count)):\n", stderr)
        for ev in worst8 {
            fputs(
                "  * \(ev.id) [\(ev.category)] flickers=\(ev.case_flickers)/\(ev.case_transitions) @k=\(ev.k) prefix=\"\(ev.prefix)\": \"\(ev.prev_top1)\" -> \"\(ev.curr_top1)\" (stableLen=\(ev.stable_len))\n",
                stderr
            )
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let summary = StreamingSummary(
            mode: "streaming",
            total_cases: totalCases,
            total_keystrokes: totalKeystrokes,
            preedit_fidelity: roundTo(fidelity, decimals: 6),
            preedit_fidelity_hits: preeditFidelityHits,
            prefix_stability: roundTo(stability, decimals: 6),
            flicker_rate: roundTo(flickerRate, decimals: 6),
            stability_hits: stabilityHits,
            stability_total: stabilityTotal,
            even_to_odd_stability: roundTo(evenOddStability, decimals: 6),
            even_to_odd_hits: evenToOddHits,
            even_to_odd_total: evenToOddTotal,
            candidate_monotonicity: roundTo(monotonicity, decimals: 6),
            monotonic_hits: monotonicHits,
            keystroke_p50_ms: roundTo(p50, decimals: 4),
            keystroke_p95_ms: roundTo(p95, decimals: 4),
            keystroke_p99_ms: roundTo(p99, decimals: 4),
            keystroke_p50_us: roundTo(p50Us, decimals: 2),
            keystroke_p95_us: roundTo(p95Us, decimals: 2),
            keystroke_p99_us: roundTo(p99Us, decimals: 2),
            stage_dp_p50_us: roundTo(dpP50Us, decimals: 2),
            stage_rerank_p50_us: roundTo(rerankP50Us, decimals: 2),
            stage_prefix_p50_us: roundTo(prefixP50Us, decimals: 2),
            worst_flickers: opts.sealed ? [] : Array(worst8)
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}

// MARK: - Mode 3: Session

private struct SessionStep: Codable {
    let action: String
    let raw_code: String?
    let context: String?
    let app_prior: String?
    let expect_top1: String?
    let expect_in_top5: String?
    let expect_not_top1: String?
    let chosen: String?
    let skipped: [String]?
    let text: String?
    let delta_seconds: Double?
    let seconds: Double?
}

private struct SessionScenario: Codable {
    let id: String
    let category: String?
    let steps: [SessionStep]
}

private struct SessionFailureDetail: Codable {
    let id: String
    let category: String
    let step_index: Int
    let detail: String
}

private struct SessionCategorySummary: Codable {
    let total: Int
    let passed: Int
    let pass_rate: Double
}

private struct SessionSummary: Codable {
    let mode: String
    let total: Int
    let passed: Int
    let pass_rate: Double
    let assertions_total: Int
    let assertions_passed: Int
    let categories: [String: SessionCategorySummary]
    let failures: [SessionFailureDetail]
}

private final class SimulatedClock: @unchecked Sendable {
    private let lock = NSLock()
    private var current: Date

    init(initial: Date = Date(timeIntervalSince1970: 1_700_000_000)) {
        self.current = initial
    }

    var now: Date {
        lock.lock()
        defer { lock.unlock() }
        return current
    }

    func advance(by seconds: TimeInterval) {
        lock.lock()
        current = current.addingTimeInterval(seconds)
        lock.unlock()
    }
}

func runSessionMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()

    let tempDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("mixedbench-session-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let sharedMmap = config.loadMmapLexicon(from: lexiconBinPath)
    let sharedPhoneticMap = sharedMmap.buildSingleCharPhoneticMap()

    var totalScenarios = 0
    var passedScenarios = 0
    var assertionsTotal = 0
    var assertionsPassed = 0
    var byCategory: [String: (total: Int, passed: Int)] = [:]
    var failures: [SessionFailureDetail] = []
    var outputRows: [String] = []
    let jsonEncoder = JSONEncoder()

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let scenario = try jsonDecoder.decode(SessionScenario.self, from: data)
        let category = scenario.category ?? "uncategorized"
        totalScenarios += 1

        let scenarioDBURL = tempDir.appendingPathComponent("scen_\(totalScenarios).sqlite")
        try? FileManager.default.removeItem(at: scenarioDBURL)
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-wal")
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-shm")

        let clock = SimulatedClock()
        var userMem: UserMemory?
        var engine: MixedEngine?

        func bootEngine(logNoise: Bool) {
            let lex = config.makeLexicon(logNoiseStats: logNoise)
            let um = UserMemory(sqliteURL: scenarioDBURL, hanziToCodes: sharedPhoneticMap, nowProvider: { clock.now })
            userMem = um
            engine = config.makeEngine(lexicon: lex, mmapLexicon: sharedMmap, userMemory: um)
        }

        bootEngine(logNoise: totalScenarios == 1)

        var scenarioPassed = true
        var firstFailure: SessionFailureDetail?

        for (stepIdx, step) in scenario.steps.enumerated() {
            switch step.action {
            case "decode":
                guard let eng = engine else { continue }
                let rawCode = step.raw_code ?? ""
                let ctx = TypingContext(
                    precedingText: step.context ?? "",
                    appPrior: parseAppPrior(step.app_prior),
                    workspaceTier2Tokens: config.workspaceTier2Tokens
                )
                let cands = eng.decode(rawCode: rawCode, context: ctx, limit: 15)
                let top1 = cands.first?.text ?? ""
                let top5 = Array(cands.prefix(5).map(\.text))

                func failStep(_ msg: String) {
                    scenarioPassed = false
                    if firstFailure == nil {
                        firstFailure = SessionFailureDetail(
                            id: scenario.id,
                            category: category,
                            step_index: stepIdx,
                            detail: msg
                        )
                    }
                }

                if let expTop1 = step.expect_top1 {
                    assertionsTotal += 1
                    if top1 == expTop1 {
                        assertionsPassed += 1
                    } else {
                        failStep("decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected top1='\(expTop1)', got '\(top1)' (top5=\(top5))")
                    }
                }
                if let expInTop5 = step.expect_in_top5 {
                    assertionsTotal += 1
                    if top5.contains(expInTop5) {
                        assertionsPassed += 1
                    } else {
                        failStep("decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected '\(expInTop5)' in top5, got \(top5)")
                    }
                }
                if let expNotTop1 = step.expect_not_top1 {
                    assertionsTotal += 1
                    if top1 != expNotTop1 {
                        assertionsPassed += 1
                    } else {
                        failStep("decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected top1 != '\(expNotTop1)', got '\(top1)'")
                    }
                }

            case "select":
                guard let eng = engine else { continue }
                let rawCode = step.raw_code ?? ""
                let chosen = step.chosen ?? ""
                eng.recordSelectionWithFeedback(
                    rawCode: rawCode,
                    chosenText: chosen,
                    skippedTopTexts: step.skipped ?? [],
                    precedingText: step.context ?? "",
                    appPrior: parseAppPrior(step.app_prior)
                )

            case "revert":
                guard let eng = engine else { continue }
                let rawCode = step.raw_code ?? ""
                let chosen = step.chosen ?? ""
                eng.revertSelectionWithFeedback(
                    rawCode: rawCode,
                    chosenText: chosen,
                    skippedTopTexts: step.skipped ?? [],
                    precedingText: step.context ?? "",
                    appPrior: parseAppPrior(step.app_prior)
                )

            case "forget":
                guard let eng = engine else { continue }
                let rawCode = step.raw_code ?? ""
                let targetText = step.text ?? step.chosen ?? ""
                eng.forgetSelection(rawCode: rawCode, selectedText: targetText)

            case "observe_topic":
                let text = step.text ?? ""
                let ts = clock.now.addingTimeInterval(step.delta_seconds ?? 0.0)
                userMem?.observeTopicText(text, now: ts)

            case "advance_time":
                clock.advance(by: step.seconds ?? 0.0)

            case "restart":
                userMem?.flushSync()
                engine = nil
                userMem = nil
                bootEngine(logNoise: false)

            default:
                scenarioPassed = false
                if firstFailure == nil {
                    firstFailure = SessionFailureDetail(
                        id: scenario.id,
                        category: category,
                        step_index: stepIdx,
                        detail: "Unknown session action '\(step.action)'"
                    )
                }
            }
        }

        // Release SQLite handles before cleaning up scenario file.
        userMem?.flushSync()
        engine = nil
        userMem = nil
        try? FileManager.default.removeItem(at: scenarioDBURL)
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-wal")
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-shm")

        var catStat = byCategory[category, default: (0, 0)]
        catStat.total += 1
        if scenarioPassed {
            passedScenarios += 1
            catStat.passed += 1
        } else if let failure = firstFailure {
            failures.append(failure)
        }
        byCategory[category] = catStat

        if !opts.sealed && opts.outputPath != nil {
            let row: [String: String] = [
                "id": scenario.id,
                "category": category,
                "passed": scenarioPassed ? "true" : "false",
                "detail": firstFailure?.detail ?? "",
            ]
            if let encoded = try? jsonEncoder.encode(row), let str = String(data: encoded, encoding: .utf8) {
                outputRows.append(str)
            }
        }
    }

    if !opts.sealed, let outPath = opts.outputPath {
        let content = outputRows.isEmpty ? "" : (outputRows.joined(separator: "\n") + "\n")
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let passRate = totalScenarios > 0 ? Double(passedScenarios) / Double(totalScenarios) : 1.0
    fputs(
        String(
            format: "[MixedBenchCLI] Session: %d/%d (%.1f%%) | Assertions: %d/%d\n",
            passedScenarios, totalScenarios, passRate * 100.0,
            assertionsPassed, assertionsTotal
        ),
        stderr
    )
    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let pct = s.total > 0 ? Double(s.passed) * 100.0 / Double(s.total) : 100.0
        fputs("  - \(key): \(s.passed)/\(s.total) (\(String(format: "%.1f", pct))%)\n", stderr)
    }
    if !opts.sealed && !failures.isEmpty {
        fputs("[MixedBenchCLI] Session failures (\(failures.count)):\n", stderr)
        for f in failures.prefix(15) {
            fputs("  * \(f.id) [\(f.category)] step=\(f.step_index): \(f.detail)\n", stderr)
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let catSummaries = byCategory.mapValues { s in
            SessionCategorySummary(
                total: s.total,
                passed: s.passed,
                pass_rate: roundTo(s.total > 0 ? Double(s.passed) / Double(s.total) : 1.0, decimals: 6)
            )
        }
        let summary = SessionSummary(
            mode: "session",
            total: totalScenarios,
            passed: passedScenarios,
            pass_rate: roundTo(passRate, decimals: 6),
            assertions_total: assertionsTotal,
            assertions_passed: assertionsPassed,
            categories: catSummaries,
            failures: opts.sealed ? [] : failures
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}

// MARK: - Mode 4: Formatting

private struct FormattingCase: Codable {
    let id: String
    let category: String?
    let kind: String
    let key: String?
    let keys: [String]?
    let delays: [Double]?
    let preceding: String?
    let active_raw: String?
    let app_prior: String?
    let text: String?
    let candidate: String?
    let pending_auto_space: Bool?
    let expected: String?
    let expected_final: String?
}

private struct FormattingFailure: Codable {
    let id: String
    let category: String
    let kind: String
    let expected: String
    let actual: String
}

private struct FormattingCategorySummary: Codable {
    let total: Int
    let passed: Int
    let pass_rate: Double
}

private struct FormattingSummary: Codable {
    let mode: String
    let total: Int
    let passed: Int
    let pass_rate: Double
    let categories: [String: FormattingCategorySummary]
    let failures: [FormattingFailure]
}

private func removeTrailingUTF16(_ str: String, count: Int) -> String {
    guard count > 0 else { return str }
    var utf16 = Array(str.utf16)
    let drop = min(count, utf16.count)
    utf16.removeLast(drop)
    return String(decoding: utf16, as: UTF16.self)
}

func runFormattingMode(opts: BenchCLIOptions) throws {
    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()
    let formatter = MixedTextFormatter()

    var total = 0
    var passed = 0
    var byCategory: [String: (total: Int, passed: Int)] = [:]
    var failures: [FormattingFailure] = []
    var outputRows: [String] = []

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let item = try jsonDecoder.decode(FormattingCase.self, from: data)
        let category = item.category ?? item.kind
        let appPrior = parseAppPrior(item.app_prior)

        var expectedStr = item.expected ?? ""
        var actualStr = ""

        switch item.kind {
        case "punctuation":
            expectedStr = item.expected ?? ""
            if let keyStr = item.key, let ch = keyStr.first, keyStr.count == 1 {
                actualStr = formatter.formatPunctuation(
                    ch,
                    precedingText: item.preceding ?? "",
                    activeRawCode: item.active_raw ?? "",
                    appPrior: appPrior
                )
            } else {
                actualStr = "<invalid-key>"
            }

        case "tap_flip":
            expectedStr = item.expected_final ?? item.expected ?? ""
            let keys = item.keys ?? []
            let delays = item.delays ?? []
            let initialPreceding = item.preceding ?? ""
            var flipState = PunctuationFlipState()
            var quoteState = PairedQuoteState()
            var committedSuffix = ""

            for (idx, keyStr) in keys.enumerated() {
                guard let ch = keyStr.first, keyStr.count == 1 else { continue }
                let now = (idx < delays.count) ? delays[idx] : (delays.last ?? 0.0)
                if let flip = flipState.tryFlip(key: ch, now: now) {
                    committedSuffix = removeTrailingUTF16(committedSuffix, count: flip.deleteCount) + flip.replacement
                } else {
                    let punct = formatter.formatPunctuation(
                        ch,
                        precedingText: initialPreceding + committedSuffix,
                        activeRawCode: item.active_raw ?? "",
                        quoteState: &quoteState,
                        appPrior: appPrior
                    )
                    committedSuffix += punct
                    flipState.record(key: ch, emitted: punct, timestamp: now)
                }
            }
            actualStr = committedSuffix

        case "pangu":
            expectedStr = item.expected ?? ""
            actualStr = formatter.applyPanguSpacing(item.text ?? "")

        case "commit":
            expectedStr = item.expected ?? ""
            actualStr = formatter.formatForCommit(
                candidateText: item.candidate ?? "",
                precedingText: item.preceding ?? "",
                pendingEnglishAutoSpace: item.pending_auto_space ?? false
            )

        case "clause_state":
            expectedStr = item.expected ?? ""
            actualStr = ClauseLanguageAnalyzer.inferState(
                precedingText: item.preceding ?? "",
                activeRawCode: item.active_raw ?? "",
                appPrior: appPrior
            ).rawValue

        default:
            actualStr = "<unknown-kind:\(item.kind)>"
        }

        let ok = (actualStr == expectedStr)
        total += 1
        var catStat = byCategory[category, default: (0, 0)]
        catStat.total += 1
        if ok {
            passed += 1
            catStat.passed += 1
        } else {
            failures.append(
                FormattingFailure(
                    id: item.id,
                    category: category,
                    kind: item.kind,
                    expected: expectedStr,
                    actual: actualStr
                )
            )
        }
        byCategory[category] = catStat

        if !opts.sealed && opts.outputPath != nil {
            let row: [String: String] = [
                "id": item.id,
                "category": category,
                "kind": item.kind,
                "expected": expectedStr,
                "actual": actualStr,
                "passed": ok ? "true" : "false",
            ]
            if let encoded = try? jsonEncoder.encode(row), let str = String(data: encoded, encoding: .utf8) {
                outputRows.append(str)
            }
        }
    }

    if !opts.sealed, let outPath = opts.outputPath {
        let content = outputRows.isEmpty ? "" : (outputRows.joined(separator: "\n") + "\n")
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let passRate = total > 0 ? Double(passed) / Double(total) : 1.0
    fputs(
        String(format: "[MixedBenchCLI] Formatting: %d/%d (%.1f%%)\n", passed, total, passRate * 100.0),
        stderr
    )
    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let pct = s.total > 0 ? Double(s.passed) * 100.0 / Double(s.total) : 100.0
        fputs("  - \(key): \(s.passed)/\(s.total) (\(String(format: "%.1f", pct))%)\n", stderr)
    }
    if !opts.sealed && !failures.isEmpty {
        fputs("[MixedBenchCLI] Formatting failures (\(failures.count)):\n", stderr)
        for f in failures.prefix(20) {
            fputs("  * \(f.id) [\(f.category)/\(f.kind)]: expected=\(f.expected.debugDescription) got=\(f.actual.debugDescription)\n", stderr)
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let catSummaries = byCategory.mapValues { s in
            FormattingCategorySummary(
                total: s.total,
                passed: s.passed,
                pass_rate: roundTo(s.total > 0 ? Double(s.passed) / Double(s.total) : 1.0, decimals: 6)
            )
        }
        let summary = FormattingSummary(
            mode: "formatting",
            total: total,
            passed: passed,
            pass_rate: roundTo(passRate, decimals: 6),
            categories: catSummaries,
            failures: opts.sealed ? [] : failures
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}

// MARK: - Mode 5: Paragraph (Multi-Turn Sequential Context)

private struct ParagraphSentenceInput: Codable {
    let raw_code: String
    let expected: String
}

private struct ParagraphInputCase: Codable {
    let id: String
    let source: String?
    let domain: String?
    let app_prior: String?
    let sentences: [ParagraphSentenceInput]
}

private struct ParagraphSentenceOutput: Codable {
    let paragraph_id: String
    let sentence_index: Int
    let domain: String
    let expected: String
    let real_predicted: String
    let oracle_predicted: String
    let real_exact: Bool
    let real_ci_exact: Bool
    let oracle_exact: Bool
    let oracle_ci_exact: Bool
    let real_cer_edits: Int
    let oracle_cer_edits: Int
    let latency_ms: Double
}

private struct ParagraphDomainStats {
    var paragraphs = 0
    var sentences = 0
    var realTop1 = 0
    var realCITop1 = 0
    var realCEREdits = 0
    var oracleTop1 = 0
    var oracleCEREdits = 0
    var cerRefChars = 0
}

private struct ParagraphDomainSummary: Codable {
    let paragraphs: Int
    let sentences: Int
    let real_top1: Int
    let real_ci_top1: Int
    let real_cer: Double
    let oracle_top1: Int
    let oracle_cer: Double
}

private struct ParagraphModeSummary: Codable {
    let mode: String
    let total_paragraphs: Int
    let total_sentences: Int
    let real_top1: Int
    let real_ci_top1: Int
    let real_top5: Int
    let real_cer_edits: Int
    let real_cer_ref_chars: Int
    let real_cer: Double
    let oracle_top1: Int
    let oracle_ci_top1: Int
    let oracle_top5: Int
    let oracle_cer_edits: Int
    let oracle_cer_ref_chars: Int
    let oracle_cer: Double
    let first_sentence_total: Int
    let first_sentence_real_top1: Int
    let followup_sentence_total: Int
    let followup_sentence_real_top1: Int
    let followup_sentence_oracle_top1: Int
    let p50_ms: Double
    let p95_ms: Double
    let p99_ms: Double
    let by_domain: [String: ParagraphDomainSummary]
}

func runParagraphMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let sharedPhoneticMap = mmapLexicon.buildSingleCharPhoneticMap()

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()

    var totalParagraphs = 0
    var totalSentences = 0
    var realTop1 = 0
    var realCITop1 = 0
    var realTop5 = 0
    var realCEREdits = 0
    var realCERRefChars = 0
    var oracleTop1 = 0
    var oracleCITop1 = 0
    var oracleTop5 = 0
    var oracleCEREdits = 0
    var oracleCERRefChars = 0
    var firstSentenceTotal = 0
    var firstSentenceRealTop1 = 0
    var followupSentenceTotal = 0
    var followupSentenceRealTop1 = 0
    var followupSentenceOracleTop1 = 0
    var realLatencies: [Double] = []
    var byDomain: [String: ParagraphDomainStats] = [:]
    var outputRows: [String] = []

    let decodeLimit = max(5, opts.topK)

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let paragraph = try jsonDecoder.decode(ParagraphInputCase.self, from: data)
        guard !paragraph.sentences.isEmpty else { continue }

        let domain = paragraph.domain ?? "general"
        let appPrior = parseAppPrior(paragraph.app_prior)
        totalParagraphs += 1

        var domainStats = byDomain[domain, default: ParagraphDomainStats()]
        domainStats.paragraphs += 1

        // Two fully isolated chains per paragraph (fresh in-memory UserMemory + invalidated decoder cache).
        let realMemory = UserMemory(sqliteURL: nil, hanziToCodes: sharedPhoneticMap)
        let realEngine = config.makeEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: realMemory)
        realEngine.decoder.invalidateCache()

        let oracleMemory = UserMemory(sqliteURL: nil, hanziToCodes: sharedPhoneticMap)
        let oracleEngine = config.makeEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: oracleMemory)
        oracleEngine.decoder.invalidateCache()

        var realPreceding = ""
        var oraclePreceding = ""

        for (sentIdx, sent) in paragraph.sentences.enumerated() {
            let realCtx = TypingContext(
                precedingText: realPreceding,
                appPrior: appPrior,
                workspaceTier2Tokens: config.workspaceTier2Tokens
            )
            let t0 = DispatchTime.now().uptimeNanoseconds
            let realCands = realEngine.decode(rawCode: sent.raw_code, context: realCtx, limit: decodeLimit)
            let t1 = DispatchTime.now().uptimeNanoseconds
            let elapsedMs = Double(t1 &- t0) / 1_000_000.0
            realLatencies.append(elapsedMs)

            let realPredicted = realCands.first?.text ?? ""
            let realTopTexts = realCands.map(\.text)
            let isRealExact = (realPredicted == sent.expected)
            let isRealCIExact = (realPredicted.lowercased() == sent.expected.lowercased())
            let isRealInTop5 = realTopTexts.prefix(5).contains(sent.expected)
            let realEdits = characterEditDistance(realPredicted, sent.expected)

            let oracleCtx = TypingContext(
                precedingText: oraclePreceding,
                appPrior: appPrior,
                workspaceTier2Tokens: config.workspaceTier2Tokens
            )
            let oracleCands = oracleEngine.decode(rawCode: sent.raw_code, context: oracleCtx, limit: decodeLimit)
            let oraclePredicted = oracleCands.first?.text ?? ""
            let oracleTopTexts = oracleCands.map(\.text)
            let isOracleExact = (oraclePredicted == sent.expected)
            let isOracleCIExact = (oraclePredicted.lowercased() == sent.expected.lowercased())
            let isOracleInTop5 = oracleTopTexts.prefix(5).contains(sent.expected)
            let oracleEdits = characterEditDistance(oraclePredicted, sent.expected)

            let refChars = sent.expected.count

            totalSentences += 1
            if isRealExact { realTop1 += 1 }
            if isRealCIExact { realCITop1 += 1 }
            if isRealInTop5 { realTop5 += 1 }
            realCEREdits += realEdits
            realCERRefChars += refChars

            if isOracleExact { oracleTop1 += 1 }
            if isOracleCIExact { oracleCITop1 += 1 }
            if isOracleInTop5 { oracleTop5 += 1 }
            oracleCEREdits += oracleEdits
            oracleCERRefChars += refChars

            if sentIdx == 0 {
                firstSentenceTotal += 1
                if isRealExact { firstSentenceRealTop1 += 1 }
            } else {
                followupSentenceTotal += 1
                if isRealExact { followupSentenceRealTop1 += 1 }
                if isOracleExact { followupSentenceOracleTop1 += 1 }
            }

            domainStats.sentences += 1
            if isRealExact { domainStats.realTop1 += 1 }
            if isRealCIExact { domainStats.realCITop1 += 1 }
            domainStats.realCEREdits += realEdits
            if isOracleExact { domainStats.oracleTop1 += 1 }
            domainStats.oracleCEREdits += oracleEdits
            domainStats.cerRefChars += refChars

            if !opts.sealed && opts.outputPath != nil {
                let row = ParagraphSentenceOutput(
                    paragraph_id: paragraph.id,
                    sentence_index: sentIdx,
                    domain: domain,
                    expected: sent.expected,
                    real_predicted: realPredicted,
                    oracle_predicted: oraclePredicted,
                    real_exact: isRealExact,
                    real_ci_exact: isRealCIExact,
                    oracle_exact: isOracleExact,
                    oracle_ci_exact: isOracleCIExact,
                    real_cer_edits: realEdits,
                    oracle_cer_edits: oracleEdits,
                    latency_ms: roundTo(elapsedMs, decimals: 2)
                )
                if let encoded = try? jsonEncoder.encode(row), let str = String(data: encoded, encoding: .utf8) {
                    outputRows.append(str)
                }
            }

            // Advance rolling context (trailing 64 chars) & TopicCache for each chain.
            realPreceding = String((realPreceding + realPredicted).suffix(64))
            realEngine.observeTopicText(realPredicted)

            oraclePreceding = String((oraclePreceding + sent.expected).suffix(64))
            oracleEngine.observeTopicText(sent.expected)
        }

        byDomain[domain] = domainStats
    }

    if !opts.sealed, let outPath = opts.outputPath {
        let content = outputRows.isEmpty ? "" : (outputRows.joined(separator: "\n") + "\n")
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let sortedLat = realLatencies.sorted()
    let p50 = percentile(sortedLat, 0.50)
    let p95 = percentile(sortedLat, 0.95)
    let p99 = percentile(sortedLat, 0.99)

    let realCER = realCERRefChars > 0 ? Double(realCEREdits) / Double(realCERRefChars) : 0.0
    let oracleCER = oracleCERRefChars > 0 ? Double(oracleCEREdits) / Double(oracleCERRefChars) : 0.0
    let realTop1Pct = totalSentences > 0 ? Double(realTop1) * 100.0 / Double(totalSentences) : 0.0
    let realCIPct = totalSentences > 0 ? Double(realCITop1) * 100.0 / Double(totalSentences) : 0.0
    let realTop5Pct = totalSentences > 0 ? Double(realTop5) * 100.0 / Double(totalSentences) : 0.0
    let oracleTop1Pct = totalSentences > 0 ? Double(oracleTop1) * 100.0 / Double(totalSentences) : 0.0
    let oracleCIPct = totalSentences > 0 ? Double(oracleCITop1) * 100.0 / Double(totalSentences) : 0.0
    let oracleTop5Pct = totalSentences > 0 ? Double(oracleTop5) * 100.0 / Double(totalSentences) : 0.0
    let firstPct = firstSentenceTotal > 0 ? Double(firstSentenceRealTop1) * 100.0 / Double(firstSentenceTotal) : 0.0
    let followRealPct = followupSentenceTotal > 0 ? Double(followupSentenceRealTop1) * 100.0 / Double(followupSentenceTotal) : 0.0
    let followOraclePct = followupSentenceTotal > 0 ? Double(followupSentenceOracleTop1) * 100.0 / Double(followupSentenceTotal) : 0.0

    fputs(
        String(
            format: "[MixedBenchCLI] Paragraph (%d paras, %d sents) | Real Top1: %d/%d (%.1f%%) CI-Top1: %d/%d (%.1f%%) Top5: %d/%d (%.1f%%) CER: %.2f%% | Oracle Top1: %d/%d (%.1f%%) CI-Top1: %d/%d (%.1f%%) Top5: %d/%d (%.1f%%) CER: %.2f%% | P50: %.3f ms P95: %.3f ms P99: %.3f ms\n",
            totalParagraphs, totalSentences,
            realTop1, totalSentences, realTop1Pct,
            realCITop1, totalSentences, realCIPct,
            realTop5, totalSentences, realTop5Pct,
            realCER * 100.0,
            oracleTop1, totalSentences, oracleTop1Pct,
            oracleCITop1, totalSentences, oracleCIPct,
            oracleTop5, totalSentences, oracleTop5Pct,
            oracleCER * 100.0,
            p50, p95, p99
        ),
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] Paragraph Context: First-Sent Real Top1: %d/%d (%.1f%%) | Follow-Up Real Top1: %d/%d (%.1f%%) | Follow-Up Oracle Top1: %d/%d (%.1f%%)\n",
            firstSentenceRealTop1, firstSentenceTotal, firstPct,
            followupSentenceRealTop1, followupSentenceTotal, followRealPct,
            followupSentenceOracleTop1, followupSentenceTotal, followOraclePct
        ),
        stderr
    )

    for key in byDomain.keys.sorted() {
        let s = byDomain[key]!
        let dRealCER = s.cerRefChars > 0 ? Double(s.realCEREdits) * 100.0 / Double(s.cerRefChars) : 0.0
        let dOracleCER = s.cerRefChars > 0 ? Double(s.oracleCEREdits) * 100.0 / Double(s.cerRefChars) : 0.0
        fputs(
            "  - \(key): \(s.paragraphs) paras, \(s.sentences) sents | real_top1 \(s.realTop1)/\(s.sentences), real_ci \(s.realCITop1)/\(s.sentences), real_cer \(String(format: "%.2f", dRealCER))% | oracle_top1 \(s.oracleTop1)/\(s.sentences), oracle_cer \(String(format: "%.2f", dOracleCER))%\n",
            stderr
        )
    }

    if let summaryPath = opts.summaryJSONPath {
        let domainSummaries = byDomain.mapValues { s in
            let dRealCER = s.cerRefChars > 0 ? Double(s.realCEREdits) / Double(s.cerRefChars) : 0.0
            let dOracleCER = s.cerRefChars > 0 ? Double(s.oracleCEREdits) / Double(s.cerRefChars) : 0.0
            return ParagraphDomainSummary(
                paragraphs: s.paragraphs,
                sentences: s.sentences,
                real_top1: s.realTop1,
                real_ci_top1: s.realCITop1,
                real_cer: roundTo(dRealCER, decimals: 6),
                oracle_top1: s.oracleTop1,
                oracle_cer: roundTo(dOracleCER, decimals: 6)
            )
        }
        let summary = ParagraphModeSummary(
            mode: "paragraph",
            total_paragraphs: totalParagraphs,
            total_sentences: totalSentences,
            real_top1: realTop1,
            real_ci_top1: realCITop1,
            real_top5: realTop5,
            real_cer_edits: realCEREdits,
            real_cer_ref_chars: realCERRefChars,
            real_cer: roundTo(realCER, decimals: 6),
            oracle_top1: oracleTop1,
            oracle_ci_top1: oracleCITop1,
            oracle_top5: oracleTop5,
            oracle_cer_edits: oracleCEREdits,
            oracle_cer_ref_chars: oracleCERRefChars,
            oracle_cer: roundTo(oracleCER, decimals: 6),
            first_sentence_total: firstSentenceTotal,
            first_sentence_real_top1: firstSentenceRealTop1,
            followup_sentence_total: followupSentenceTotal,
            followup_sentence_real_top1: followupSentenceRealTop1,
            followup_sentence_oracle_top1: followupSentenceOracleTop1,
            p50_ms: roundTo(p50, decimals: 4),
            p95_ms: roundTo(p95, decimals: 4),
            p99_ms: roundTo(p99, decimals: 4),
            by_domain: domainSummaries
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
