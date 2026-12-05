import Foundation
import MixedCore

struct BenchInputCase: Codable {
    let id: String
    let category: String?
    let context: String?
    let hotwords: [String]?
    let raw_code: String
    let expected: String
}

struct BenchPredictionOutput: Codable {
    let id: String
    let category: String
    let predicted: String
    let top_candidates: [String]
    let latency_ms: Double
    let exact: Bool
    let cn_hijack_fp: Bool
}

struct CategoryStats {
    var total = 0
    var top1 = 0
    var top5 = 0
    var cnTargetTotal = 0
    var cnHijackFP = 0
}

struct BenchFeatureCandidate: Codable {
    let text: String
    let is_gold: Bool
    let is_cn_hijack: Bool
    let features: [Double]
}

struct BenchFeatureRow: Codable {
    let id: String
    let category: String
    let expected: String
    let is_pure_cn_target: Bool
    let candidates: [BenchFeatureCandidate]
}

func containsASCIILetter(_ text: String) -> Bool {
    text.contains(where: { $0.isASCII && $0.isLetter })
}

func run() throws {
    let args = CommandLine.arguments
    func argValue(_ flag: String) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }
    let verboseFP = args.contains("--verbose-fp")
    let disableDisambiguator = args.contains("--no-disambiguator")

    guard let dbPath = argValue("--db"),
          let schemePath = argValue("--scheme"),
          let datasetPath = argValue("--dataset") else {
        fputs(
            "Usage: mixed-bench --db <lexicon.sqlite> --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
                + "[--gram <model.gram>] [--gram-weight <double>] [--weights <weights.json>] [--no-disambiguator] "
                + "[--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] "
                + "[--noise-mode <tiered|naive>] [--dump-features <features.jsonl>] [--verbose-fp] [--output <predictions.jsonl>]\n",
            stderr
        )
        exit(2)
    }

    let scheme = try ShuangpinScheme.load(from: URL(fileURLWithPath: schemePath))
    let lexicon = LexiconStore(sqliteURL: URL(fileURLWithPath: dbPath))
    if let hwPath = argValue("--hotwords") {
        let hotwords = try UserHotwordsLoader.load(from: URL(fileURLWithPath: hwPath))
        lexicon.loadHotwords(hotwords)
    }

    let noiseMode = (argValue("--noise-mode") ?? "tiered").lowercased()
    var workspaceTier2Tokens: Set<String> = []
    if let noisePath = argValue("--workspace-noise") {
        guard noiseMode == "tiered" || noiseMode == "naive" else {
            fputs("Error: --noise-mode must be 'tiered' or 'naive'\n", stderr)
            exit(2)
        }
        let noiseRaw = try String(contentsOfFile: noisePath, encoding: .utf8)
        let identifiers = noiseRaw
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") }
        let stats = lexicon.loadWorkspaceIdentifiers(
            identifiers,
            scheme: scheme,
            enforceCollisionTiering: (noiseMode == "tiered")
        )
        if noiseMode == "tiered" {
            for id in identifiers {
                if WorkspaceIdentifierClassifier.classify(id, scheme: scheme) == .tier2Colliding {
                    workspaceTier2Tokens.insert(id.lowercased())
                }
            }
        }
        fputs(
            "[MixedBenchCLI] Workspace noise (\(noiseMode)): total=\(stats.total) injected=\(stats.injectedTier1) withheld_tier2=\(stats.withheldTier2) ignored=\(stats.ignored)\n",
            stderr
        )
    }

    var gramLM: RimeGramLM?
    if let gramPath = argValue("--gram") {
        let gramURL = URL(fileURLWithPath: gramPath)
        guard let loaded = RimeGramLM(url: gramURL) else {
            fputs("Error: failed to load Rime .gram model at \(gramPath)\n", stderr)
            exit(1)
        }
        gramLM = loaded
    }
    let gramWeight = argValue("--gram-weight").flatMap(Double.init) ?? 0.8

    var weights: DisambiguatorWeights? = disableDisambiguator ? nil : .default
    if !disableDisambiguator, let weightsPath = argValue("--weights") {
        weights = try DisambiguatorWeights.load(from: URL(fileURLWithPath: weightsPath))
    }

    let engine = MixedEngine(
        scheme: scheme,
        lexicon: lexicon,
        gramLM: gramLM,
        gramWeight: gramWeight,
        disambiguatorWeights: weights
    )
    let featureExtractor = PostLatticeDisambiguator(weights: weights ?? .default, gramLM: gramLM)
    let dumpFeaturesPath = argValue("--dump-features")
    var featureRows: [String] = []

    let rawText = try String(contentsOfFile: datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()

    var outputs: [String] = []
    var latencies: [Double] = []
    var exactHits = 0
    var top5Hits = 0
    var total = 0
    var cnTargetTotal = 0
    var cnHijackFP = 0
    var fpSamples: [(id: String, expected: String, predicted: String)] = []
    var byCategory: [String: CategoryStats] = [:]

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let testCase = try jsonDecoder.decode(BenchInputCase.self, from: data)
        let category = testCase.category ?? "uncategorized"
        let ctx = TypingContext(
            precedingText: testCase.context ?? "",
            workspaceTier2Tokens: workspaceTier2Tokens
        )

        if dumpFeaturesPath != nil {
            let rawLattice = engine.decoder.decode(rawCode: testCase.raw_code, context: ctx, topK: 12)
            let bestLattice = rawLattice.first?.score ?? 0.0
            let isPureCN = !containsASCIILetter(testCase.expected)
            let featCands = rawLattice.map { cand in
                BenchFeatureCandidate(
                    text: cand.text,
                    is_gold: cand.text == testCase.expected,
                    is_cn_hijack: isPureCN && containsASCIILetter(cand.text),
                    features: featureExtractor.extractFeatures(candidate: cand, bestLatticeScore: bestLattice, context: ctx)
                )
            }
            let row = BenchFeatureRow(
                id: testCase.id,
                category: category,
                expected: testCase.expected,
                is_pure_cn_target: isPureCN,
                candidates: featCands
            )
            if let encodedRow = try? jsonEncoder.encode(row),
               let rowStr = String(data: encodedRow, encoding: .utf8) {
                featureRows.append(rowStr)
            }
        }

        let start = Date()
        let cands = engine.decode(rawCode: testCase.raw_code, context: ctx, limit: 5)
        let elapsedMs = Date().timeIntervalSince(start) * 1000.0
        latencies.append(elapsedMs)

        let topText = cands.first?.text ?? ""
        let topTexts = cands.map(\.text)
        let isExact = (topText == testCase.expected)
        let inTop5 = topTexts.contains(testCase.expected)

        let isPureChineseTarget = !containsASCIILetter(testCase.expected)
        let isHijackFP = isPureChineseTarget && containsASCIILetter(topText)

        total += 1
        if isExact { exactHits += 1 }
        if inTop5 { top5Hits += 1 }
        if isPureChineseTarget {
            cnTargetTotal += 1
            if isHijackFP {
                cnHijackFP += 1
                fpSamples.append((testCase.id, testCase.expected, topText))
            }
        }

        var cat = byCategory[category, default: CategoryStats()]
        cat.total += 1
        if isExact { cat.top1 += 1 }
        if inTop5 { cat.top5 += 1 }
        if isPureChineseTarget {
            cat.cnTargetTotal += 1
            if isHijackFP { cat.cnHijackFP += 1 }
        }
        byCategory[category] = cat

        let record = BenchPredictionOutput(
            id: testCase.id,
            category: category,
            predicted: topText,
            top_candidates: topTexts,
            latency_ms: (elapsedMs * 100).rounded() / 100,
            exact: isExact,
            cn_hijack_fp: isHijackFP
        )
        let encoded = try jsonEncoder.encode(record)
        if let jsonLine = String(data: encoded, encoding: .utf8) {
            outputs.append(jsonLine)
        }
    }

    if let dumpFeaturesPath {
        try (featureRows.joined(separator: "\n") + "\n").write(toFile: dumpFeaturesPath, atomically: true, encoding: .utf8)
    }

    if let outPath = argValue("--output") {
        try (outputs.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
    } else if !verboseFP {
        print(outputs.joined(separator: "\n"))
    }

    let sortedLat = latencies.sorted()
    let p50 = sortedLat.isEmpty ? 0.0 : sortedLat[sortedLat.count / 2]
    let p95 = sortedLat.isEmpty ? 0.0 : sortedLat[min(sortedLat.count - 1, Int(Double(sortedLat.count) * 0.95))]
    let top1Pct = total > 0 ? (Double(exactHits) * 100.0 / Double(total)) : 0.0
    let top5Pct = total > 0 ? (Double(top5Hits) * 100.0 / Double(total)) : 0.0
    let fpPct = cnTargetTotal > 0 ? (Double(cnHijackFP) * 100.0 / Double(cnTargetTotal)) : 0.0

    fputs(
        String(
            format: "[MixedBenchCLI] Top1: %d/%d (%.1f%%) | Top5: %d/%d (%.1f%%) | CN-Hijack FPR: %d/%d (%.1f%%) | P50: %.2f ms | P95: %.2f ms\n",
            exactHits, total, top1Pct,
            top5Hits, total, top5Pct,
            cnHijackFP, cnTargetTotal, fpPct,
            p50, p95
        ),
        stderr
    )

    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let fpNote = s.cnTargetTotal > 0 ? " | CN-FP: \(s.cnHijackFP)/\(s.cnTargetTotal)" : ""
        fputs("  - \(key): top1 \(s.top1)/\(s.total), top5 \(s.top5)/\(s.total)\(fpNote)\n", stderr)
    }

    if verboseFP && !fpSamples.isEmpty {
        fputs("[MixedBenchCLI] CN-Hijack FP samples (\(fpSamples.count)):\n", stderr)
        for item in fpSamples.prefix(15) {
            fputs("  * \(item.id): expected=\(item.expected) got=\(item.predicted)\n", stderr)
        }
    }
}

do {
    try run()
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
