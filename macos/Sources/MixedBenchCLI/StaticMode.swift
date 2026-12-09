import Foundation
import MixedCore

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
