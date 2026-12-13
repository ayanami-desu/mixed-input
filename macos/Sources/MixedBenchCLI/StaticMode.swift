import Foundation
import MixedCore

// MARK: - Mode 1: Static

private struct StaticCategorySummary: Codable {
    let total: Int
    let top1: Int
    let case_insensitive_top1: Int
    let top5: Int
    let first_page_hits: Int
    let first_page_success_rate: Double
    let reachable_at_1_hits: Int
    let reachable_at_1: Double
    let reachable_at_2_hits: Int
    let reachable_at_2: Double
    let reachable_at_3_hits: Int
    let reachable_at_3: Double
    let total_extra_actions: Int
    let mean_extra_actions: Double
    let catastrophic_errors: Int
    let catastrophic_error_rate: Double
    let cer_edits: Int
    let cer_ref_chars: Int
    let cer: Double
    let cn_target_total: Int
    let cn_hijack_fp: Int
    let kspc: Double
    let prefix_reach_hits: Int
    let prefix_reach_total: Int
}

private struct TraceCaseReport: Codable {
    let id: String
    let category: String
    let raw_code: String
    let expected: String
    let analysis: TargetLifecycleAnalysis
}

private struct TraceReportSummary: Codable {
    let total_cases: Int
    let outcome_counts: [String: Int]
    let stage_recall_exact: [String: Int]
    let stage_recall_ci: [String: Int]
    let in_rescorer_budget_exact: Int
    let in_rescorer_budget_ci: Int
    let error_cases: [TraceCaseReport]
}

private struct FeatureDumpCase: Codable {
    let id: String
    let category: String
    let raw_code: String
    let expected: String
    let app_prior: String
    let preceding_ends_with_cjk: Bool
    let is_pure_cn_target: Bool
    let candidates: [CandidateFeatureRecord]
}

private struct StaticModeSummary: Codable {
    let mode: String
    let total: Int
    let top1: Int
    let case_insensitive_top1: Int
    let top5: Int
    let first_page_hits: Int
    let first_page_success_rate: Double
    let reachable_at_1_hits: Int
    let reachable_at_1: Double
    let reachable_at_2_hits: Int
    let reachable_at_2: Double
    let reachable_at_3_hits: Int
    let reachable_at_3: Double
    let total_extra_actions: Int
    let mean_extra_actions: Double
    let catastrophic_errors: Int
    let catastrophic_error_rate: Double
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
    let neural_stage_timings: NeuralStageTimingsSummary?
    let candidate_limit: Int
    let engine_diagnostics: EngineDiagnostics
    let kspc: Double
    let prefix_reach_hits: Int
    let prefix_reach_total: Int
    let categories: [String: StaticCategorySummary]
}

private struct ActionCostMetrics {
    let keystrokes: Int
    let prefixReach7: Bool?
    let firstPageHit: Bool
    let reachableAt1: Bool
    let reachableAt2: Bool
    let reachableAt3: Bool
    let extraActions: Int
    let catastrophicError: Bool
}

private struct ExtendedCategoryStats {
    var firstPageHits = 0
    var reachableAt1Hits = 0
    var reachableAt2Hits = 0
    var reachableAt3Hits = 0
    var totalExtraActions = 0
    var catastrophicErrors = 0
}

private func simulateKSPCAndActionCost(
    rawCode: String,
    expected: String,
    fullCands: [Candidate],
    context: TypingContext,
    engine: any InputEngine,
    formatter: MixedTextFormatter
) -> ActionCostMetrics {
    let fullTexts = fullCands.map(\.text)
    let exactRank = fullTexts.firstIndex(of: expected)
    let firstPageHit = exactRank.map { $0 < 7 } ?? false
    let r1 = (exactRank == 0)
    let r2 = exactRank.map { $0 < 2 } ?? false

    let cands63 = engine.decode(rawCode: rawCode, context: context, limit: 63, includePrefixes: true)

    var prefixRecoverable7 = firstPageHit
    if !prefixRecoverable7 {
        for cand in cands63.prefix(7) {
            var trial = CompositionSession()
            for ch in rawCode { trial.append(ch) }
            switch trial.select(candidate: cand, formatter: formatter) {
            case .committed(let result):
                if result.text == expected { prefixRecoverable7 = true }
            case .partialLocked(let locked, _):
                if !locked.isEmpty && expected.hasPrefix(locked) { prefixRecoverable7 = true }
            }
            if prefixRecoverable7 { break }
        }
    }
    let prefixReach7: Bool? = (rawCode.count >= 4) ? prefixRecoverable7 : nil
    let catastrophicError = !prefixRecoverable7

    if let rank = exactRank {
        let extra: Int
        if rank == 0 {
            extra = 0
        } else if rank < 7 {
            extra = 1
        } else {
            extra = 1 + (rank / 7)
        }
        return ActionCostMetrics(
            keystrokes: rawCode.count + ((rank < 7) ? 1 : (2 + (rank / 7))),
            prefixReach7: prefixReach7,
            firstPageHit: firstPageHit,
            reachableAt1: r1,
            reachableAt2: r2,
            reachableAt3: rank < 3,
            extraActions: extra,
            catastrophicError: catastrophicError
        )
    }

    if let exactIdx = cands63.firstIndex(where: { !$0.isPartial && $0.text == expected }) {
        let selKeys = (exactIdx < 7) ? 1 : (2 + (exactIdx / 7))
        let extra = (exactIdx == 0) ? 0 : ((exactIdx < 7) ? 1 : (1 + (exactIdx / 7)))
        return ActionCostMetrics(
            keystrokes: rawCode.count + selKeys,
            prefixReach7: prefixReach7,
            firstPageHit: firstPageHit,
            reachableAt1: r1,
            reachableAt2: r2,
            reachableAt3: exactIdx < 3,
            extraActions: extra,
            catastrophicError: catastrophicError
        )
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
    let extraActions = reachedFull ? max(2, selectionKeys) : max(4, expected.count)
    let r3 = reachedFull && selectionKeys <= 2
    return ActionCostMetrics(
        keystrokes: keystrokes,
        prefixReach7: prefixReach7,
        firstPageHit: firstPageHit,
        reachableAt1: r1,
        reachableAt2: r2,
        reachableAt3: r3,
        extraActions: extraActions,
        catastrophicError: catastrophicError
    )
}

func runStaticMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let userMemory = UserMemory(sqliteURL: nil, hanziToCodes: mmapLexicon.buildSingleCharPhoneticMap())
    let built = config.makeInputEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)
    let activeEngine = built.engine
    let engine = built.base

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()
    let formatter = MixedTextFormatter()

    var outputs: [String] = []
    var latencies: [Double] = []
    var dpUsSamples: [Double] = []
    let neuralStageCollector = NeuralStageTimingsCollector()
    let decodeLimit = max(14, opts.topK)
    let enableTrace = (!opts.sealed && opts.traceJSONPath != nil)
    let enableFeatureDump = (!opts.sealed && opts.dumpFeaturesPath != nil)
    var featureDumpLines: [String] = []
    var traceOutcomeCounts: [String: Int] = [:]
    var traceStageRecallExact: [String: Int] = [:]
    var traceStageRecallCI: [String: Int] = [:]
    var traceInBudgetExact = 0
    var traceInBudgetCI = 0
    var traceErrorCases: [TraceCaseReport] = []
    var exactHits = 0
    var caseInsensitiveHits = 0
    var top5Hits = 0
    var firstPageHits = 0
    var reachableAt1Hits = 0
    var reachableAt2Hits = 0
    var reachableAt3Hits = 0
    var totalExtraActions = 0
    var catastrophicErrors = 0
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
    var extByCategory: [String: ExtendedCategoryStats] = [:]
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
            workspaceCollidingTokens: config.workspaceCollidingTokens
        )

        let t0 = DispatchTime.now().uptimeNanoseconds
        let cands: [Candidate]
        let stageTimings: DecodeStageTimings
        var caseTrace: DecodeTrace? = nil
        var caseFeatures: [CandidateFeatureRecord]? = nil
        if let neuralEngine = activeEngine as? NeuralEngine {
            if enableFeatureDump {
                let res = neuralEngine.decodeWithFeatures(
                    rawCode: testCase.raw_code,
                    context: ctx,
                    limit: decodeLimit,
                    captureTrace: enableTrace
                )
                cands = res.candidates
                stageTimings = res.timings
                caseTrace = res.trace
                caseFeatures = res.features
            } else if enableTrace {
                let res = neuralEngine.decodeWithTrace(rawCode: testCase.raw_code, context: ctx, limit: decodeLimit)
                cands = res.candidates
                stageTimings = res.timings
                caseTrace = res.trace
            } else {
                (cands, stageTimings) = neuralEngine.decodeWithTimings(rawCode: testCase.raw_code, context: ctx, limit: decodeLimit)
            }
            neuralStageCollector.append(stageTimings)
        } else if let lexiconEngine = activeEngine as? LexiconEngine {
            (cands, stageTimings) = lexiconEngine.decodeWithTimings(rawCode: testCase.raw_code, context: ctx, limit: decodeLimit)
        } else {
            cands = activeEngine.decode(rawCode: testCase.raw_code, context: ctx, limit: decodeLimit)
            stageTimings = DecodeStageTimings()
        }
        let t1 = DispatchTime.now().uptimeNanoseconds

        if let tr = caseTrace {
            let analysis = tr.analyze(expected: testCase.expected)
            traceOutcomeCounts[analysis.outcome, default: 0] += 1
            if analysis.inRescorerBudgetExact { traceInBudgetExact += 1 }
            if analysis.inRescorerBudgetCI { traceInBudgetCI += 1 }
            for st in analysis.stages {
                if st.exactRank != nil { traceStageRecallExact[st.stage, default: 0] += 1 }
                if st.ciRank != nil { traceStageRecallCI[st.stage, default: 0] += 1 }
            }
            if analysis.outcome != "top1_exact" {
                traceErrorCases.append(TraceCaseReport(
                    id: testCase.id,
                    category: category,
                    raw_code: testCase.raw_code,
                    expected: testCase.expected,
                    analysis: analysis
                ))
            }
        }
        let elapsedMs = Double(t1 &- t0) / 1_000_000.0
        latencies.append(elapsedMs)
        dpUsSamples.append(Double(stageTimings.dpNs) / 1_000.0)

        let topText = cands.first?.text ?? ""
        let topTexts = cands.map(\.text)
        let isExact = (topText == testCase.expected)
        let isCaseInsensitiveExact = (topText.lowercased() == testCase.expected.lowercased())
        let inTop5 = topTexts.prefix(5).contains(testCase.expected)
        let editDist = characterEditDistance(topText, testCase.expected)
        let refChars = testCase.expected.count

        let isPureChineseTarget = !containsASCIILetter(testCase.expected)
        let isHijackFP = isPureChineseTarget && containsASCIILetter(topText)

        let actionCost = simulateKSPCAndActionCost(
            rawCode: testCase.raw_code,
            expected: testCase.expected,
            fullCands: cands,
            context: ctx,
            engine: activeEngine,
            formatter: formatter
        )
        let caseKeys = actionCost.keystrokes
        let reach7 = actionCost.prefixReach7

        total += 1
        if isExact { exactHits += 1 }
        if isCaseInsensitiveExact { caseInsensitiveHits += 1 }
        if inTop5 { top5Hits += 1 }
        if actionCost.firstPageHit { firstPageHits += 1 }
        if actionCost.reachableAt1 { reachableAt1Hits += 1 }
        if actionCost.reachableAt2 { reachableAt2Hits += 1 }
        if actionCost.reachableAt3 { reachableAt3Hits += 1 }
        totalExtraActions += actionCost.extraActions
        if actionCost.catastrophicError { catastrophicErrors += 1 }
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

        var extCat = extByCategory[category, default: ExtendedCategoryStats()]
        if actionCost.firstPageHit { extCat.firstPageHits += 1 }
        if actionCost.reachableAt1 { extCat.reachableAt1Hits += 1 }
        if actionCost.reachableAt2 { extCat.reachableAt2Hits += 1 }
        if actionCost.reachableAt3 { extCat.reachableAt3Hits += 1 }
        extCat.totalExtraActions += actionCost.extraActions
        if actionCost.catastrophicError { extCat.catastrophicErrors += 1 }
        extByCategory[category] = extCat

        if enableFeatureDump, let feats = caseFeatures, !feats.isEmpty {
            let dumpRec = FeatureDumpCase(
                id: testCase.id,
                category: category,
                raw_code: testCase.raw_code,
                expected: testCase.expected,
                app_prior: testCase.app_prior ?? "balanced",
                preceding_ends_with_cjk: preceding.last.map(MixedTextFormatter.isCJK) ?? false,
                is_pure_cn_target: isPureChineseTarget,
                candidates: feats
            )
            let encoded = try jsonEncoder.encode(dumpRec)
            if let lineStr = String(data: encoded, encoding: .utf8) {
                featureDumpLines.append(lineStr)
            }
        }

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
    let neuralStages = neuralStageCollector.summarize()
    let diagnostics = config.makeDiagnostics(neural: built.neural)
    let top1Pct = total > 0 ? (Double(exactHits) * 100.0 / Double(total)) : 0.0
    let ciTop1Pct = total > 0 ? (Double(caseInsensitiveHits) * 100.0 / Double(total)) : 0.0
    let top5Pct = total > 0 ? (Double(top5Hits) * 100.0 / Double(total)) : 0.0
    let cer = totalCERRefChars > 0 ? (Double(totalCEREdits) / Double(totalCERRefChars)) : 0.0
    let cerPct = cer * 100.0
    let fpPct = cnTargetTotal > 0 ? (Double(cnHijackFP) * 100.0 / Double(cnTargetTotal)) : 0.0
    let kspc = totalExpectedChars > 0 ? (Double(totalKeystrokes) / Double(totalExpectedChars)) : 0.0
    let reachPct = prefixReachTotal > 0 ? (Double(prefixReachHits) * 100.0 / Double(prefixReachTotal)) : 0.0
    let firstPageRate = total > 0 ? Double(firstPageHits) / Double(total) : 0.0
    let r1Rate = total > 0 ? Double(reachableAt1Hits) / Double(total) : 0.0
    let r2Rate = total > 0 ? Double(reachableAt2Hits) / Double(total) : 0.0
    let r3Rate = total > 0 ? Double(reachableAt3Hits) / Double(total) : 0.0
    let meanExtraActions = total > 0 ? Double(totalExtraActions) / Double(total) : 0.0
    let catastrophicRate = total > 0 ? Double(catastrophicErrors) / Double(total) : 0.0

    fputs(
        String(
            format: "[MixedBenchCLI] Top1: %d/%d (%.1f%%) | CI-Top1: %d/%d (%.1f%%) | Top5: %d/%d (%.1f%%) | CER: %.2f%% (%d/%d) | CN-Hijack FPR: %d/%d (%.1f%%) | P50: %.3f ms (%.1f us) | P95: %.3f ms (%.1f us) | P99: %.3f ms (%.1f us) | Stages P50: dp=%.1f us\n",
            exactHits, total, top1Pct,
            caseInsensitiveHits, total, ciTop1Pct,
            top5Hits, total, top5Pct,
            cerPct, totalCEREdits, totalCERRefChars,
            cnHijackFP, cnTargetTotal, fpPct,
            p50, p50Us, p95, p95Us, p99, p99Us, dpP50Us
        ),
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] KSPC: %.3f | PrefixReach@7: %d/%d (%.1f%%) | FirstPage@7: %d/%d (%.1f%%) | Reachable@1/2/3: %.1f%%/%.1f%%/%.1f%% | MeanExtraActions: %.3f | CatastrophicErr: %d/%d (%.1f%%)\n",
            kspc,
            prefixReachHits,
            prefixReachTotal,
            reachPct,
            firstPageHits,
            total,
            firstPageRate * 100.0,
            r1Rate * 100.0,
            r2Rate * 100.0,
            r3Rate * 100.0,
            meanExtraActions,
            catastrophicErrors,
            total,
            catastrophicRate * 100.0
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

    if enableTrace, let tracePath = opts.traceJSONPath {
        fputs("[MixedBenchCLI] Candidate Lifecycle Funnel (total=\(total)):\n", stderr)
        for st in ["rawBeam", "sanitized", "fallback", "mergedPool", "rescored", "postRanked", "casingResolved", "final"] {
            let ex = traceStageRecallExact[st] ?? 0
            let ci = traceStageRecallCI[st] ?? 0
            fputs("  - stage \(st): exact=\(ex)/\(total), ci=\(ci)/\(total)\n", stderr)
        }
        fputs("  - in_rescorer_budget: exact=\(traceInBudgetExact)/\(total), ci=\(traceInBudgetCI)/\(total)\n", stderr)
        for key in traceOutcomeCounts.keys.sorted() {
            fputs("  - outcome \(key): \(traceOutcomeCounts[key]!)\n", stderr)
        }
        let traceReport = TraceReportSummary(
            total_cases: total,
            outcome_counts: traceOutcomeCounts,
            stage_recall_exact: traceStageRecallExact,
            stage_recall_ci: traceStageRecallCI,
            in_rescorer_budget_exact: traceInBudgetExact,
            in_rescorer_budget_ci: traceInBudgetCI,
            error_cases: traceErrorCases
        )
        try writeJSONSummary(traceReport, to: tracePath)
    }

    if enableFeatureDump, let dumpPath = opts.dumpFeaturesPath {
        let url = URL(fileURLWithPath: dumpPath)
        let parent = url.deletingLastPathComponent()
        if !parent.path.isEmpty {
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        }
        try (featureDumpLines.joined(separator: "\n") + "\n").write(toFile: dumpPath, atomically: true, encoding: .utf8)
        fputs("[MixedBenchCLI] Dumped \(featureDumpLines.count) query feature records to \(dumpPath)\n", stderr)
    }

    if let summaryPath = opts.summaryJSONPath {
        var catSummary: [String: StaticCategorySummary] = [:]
        for (catKey, s) in byCategory {
            let ext = extByCategory[catKey, default: ExtendedCategoryStats()]
            let catCER = s.cerRefChars > 0 ? Double(s.cerEdits) / Double(s.cerRefChars) : 0.0
            let catDen = Double(max(1, s.total))
            catSummary[catKey] = StaticCategorySummary(
                total: s.total,
                top1: s.top1,
                case_insensitive_top1: s.caseInsensitiveTop1,
                top5: s.top5,
                first_page_hits: ext.firstPageHits,
                first_page_success_rate: roundTo(s.total > 0 ? Double(ext.firstPageHits) / catDen : 0.0, decimals: 6),
                reachable_at_1_hits: ext.reachableAt1Hits,
                reachable_at_1: roundTo(s.total > 0 ? Double(ext.reachableAt1Hits) / catDen : 0.0, decimals: 6),
                reachable_at_2_hits: ext.reachableAt2Hits,
                reachable_at_2: roundTo(s.total > 0 ? Double(ext.reachableAt2Hits) / catDen : 0.0, decimals: 6),
                reachable_at_3_hits: ext.reachableAt3Hits,
                reachable_at_3: roundTo(s.total > 0 ? Double(ext.reachableAt3Hits) / catDen : 0.0, decimals: 6),
                total_extra_actions: ext.totalExtraActions,
                mean_extra_actions: roundTo(s.total > 0 ? Double(ext.totalExtraActions) / catDen : 0.0, decimals: 4),
                catastrophic_errors: ext.catastrophicErrors,
                catastrophic_error_rate: roundTo(s.total > 0 ? Double(ext.catastrophicErrors) / catDen : 0.0, decimals: 6),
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
            first_page_hits: firstPageHits,
            first_page_success_rate: roundTo(firstPageRate, decimals: 6),
            reachable_at_1_hits: reachableAt1Hits,
            reachable_at_1: roundTo(r1Rate, decimals: 6),
            reachable_at_2_hits: reachableAt2Hits,
            reachable_at_2: roundTo(r2Rate, decimals: 6),
            reachable_at_3_hits: reachableAt3Hits,
            reachable_at_3: roundTo(r3Rate, decimals: 6),
            total_extra_actions: totalExtraActions,
            mean_extra_actions: roundTo(meanExtraActions, decimals: 4),
            catastrophic_errors: catastrophicErrors,
            catastrophic_error_rate: roundTo(catastrophicRate, decimals: 6),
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
            neural_stage_timings: neuralStages,
            candidate_limit: decodeLimit,
            engine_diagnostics: diagnostics,
            kspc: roundTo(kspc, decimals: 4),
            prefix_reach_hits: prefixReachHits,
            prefix_reach_total: prefixReachTotal,
            categories: catSummary
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
