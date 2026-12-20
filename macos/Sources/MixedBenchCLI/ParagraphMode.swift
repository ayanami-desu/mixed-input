import Foundation
import MixedCore

// MARK: - Mode 5: Paragraph (Multi-Turn Sequential Context)

private struct ParagraphSentenceInput: Codable {
    let raw_code: String
    let expected: String
}

private struct ParagraphInputCase: Codable {
    let id: String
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
    var realKeystrokes = 0
    var oracleTop1 = 0
    var oracleCEREdits = 0
    var oracleKeystrokes = 0
    var cerRefChars = 0
}

private struct ParagraphDomainSummary: Codable {
    let paragraphs: Int
    let sentences: Int
    let real_top1: Int
    let real_ci_top1: Int
    let real_cer: Double
    let real_kspc: Double
    let oracle_top1: Int
    let oracle_cer: Double
    let oracle_kspc: Double
}

private struct ParagraphLanguageStats {
    var sentences = 0
    var realTop1 = 0
    var realCITop1 = 0
    var realTop5 = 0
    var realCEREdits = 0
    var realKeystrokes = 0
    var realFirstPageHits = 0
    var realTotalExtraActions = 0
    var realCatastrophicErrors = 0
    var oracleTop1 = 0
    var oracleCITop1 = 0
    var oracleTop5 = 0
    var oracleCEREdits = 0
    var oracleKeystrokes = 0
    var oracleFirstPageHits = 0
    var oracleTotalExtraActions = 0
    var oracleCatastrophicErrors = 0
    var cerRefChars = 0
}

private struct ParagraphLanguageSliceSummary: Codable {
    let sentences: Int
    let real_top1: Int
    let real_ci_top1: Int
    let real_top5: Int
    let real_cer_edits: Int
    let real_cer_ref_chars: Int
    let real_cer: Double
    let real_kspc: Double
    let real_first_page_success_rate: Double
    let real_mean_extra_actions: Double
    let real_catastrophic_error_rate: Double
    let oracle_top1: Int
    let oracle_ci_top1: Int
    let oracle_top5: Int
    let oracle_cer_edits: Int
    let oracle_cer_ref_chars: Int
    let oracle_cer: Double
    let oracle_kspc: Double
    let oracle_first_page_success_rate: Double
    let oracle_mean_extra_actions: Double
    let oracle_catastrophic_error_rate: Double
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
    let real_kspc: Double
    let real_first_page_hits: Int
    let real_first_page_success_rate: Double
    let real_reachable_at_1: Double
    let real_reachable_at_2: Double
    let real_reachable_at_3: Double
    let real_total_extra_actions: Int
    let real_mean_extra_actions: Double
    let real_catastrophic_errors: Int
    let real_catastrophic_error_rate: Double
    let oracle_top1: Int
    let oracle_ci_top1: Int
    let oracle_top5: Int
    let oracle_cer_edits: Int
    let oracle_cer_ref_chars: Int
    let oracle_cer: Double
    let oracle_kspc: Double
    let oracle_first_page_hits: Int
    let oracle_first_page_success_rate: Double
    let oracle_reachable_at_1: Double
    let oracle_reachable_at_2: Double
    let oracle_reachable_at_3: Double
    let oracle_total_extra_actions: Int
    let oracle_mean_extra_actions: Double
    let oracle_catastrophic_errors: Int
    let oracle_catastrophic_error_rate: Double
    let first_sentence_total: Int
    let first_sentence_real_top1: Int
    let followup_sentence_total: Int
    let followup_sentence_real_top1: Int
    let followup_sentence_oracle_top1: Int
    let p50_ms: Double
    let p95_ms: Double
    let p99_ms: Double
    let by_domain: [String: ParagraphDomainSummary]
    let by_language: [String: ParagraphLanguageSliceSummary]
}

func runParagraphMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let sharedPhoneticMap = mmapLexicon.buildSingleCharPhoneticMap()

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()
    let formatter = MixedTextFormatter()

    var totalParagraphs = 0
    var totalSentences = 0
    var realTop1 = 0
    var realCITop1 = 0
    var realTop5 = 0
    var realCEREdits = 0
    var realCERRefChars = 0
    var realTotalKeystrokes = 0
    var realFirstPageHits = 0
    var realReachableAt1Hits = 0
    var realReachableAt2Hits = 0
    var realReachableAt3Hits = 0
    var realTotalExtraActions = 0
    var realCatastrophicErrors = 0
    var oracleTop1 = 0
    var oracleCITop1 = 0
    var oracleTop5 = 0
    var oracleCEREdits = 0
    var oracleCERRefChars = 0
    var oracleTotalKeystrokes = 0
    var oracleFirstPageHits = 0
    var oracleReachableAt1Hits = 0
    var oracleReachableAt2Hits = 0
    var oracleReachableAt3Hits = 0
    var oracleTotalExtraActions = 0
    var oracleCatastrophicErrors = 0
    var firstSentenceTotal = 0
    var firstSentenceRealTop1 = 0
    var followupSentenceTotal = 0
    var followupSentenceRealTop1 = 0
    var followupSentenceOracleTop1 = 0
    var realLatencies: [Double] = []
    var byDomain: [String: ParagraphDomainStats] = [:]
    var byLanguage: [String: ParagraphLanguageStats] = [:]
    for langKey in languageSliceOrder {
        byLanguage[langKey] = ParagraphLanguageStats()
    }
    var outputRows: [String] = []

    let decodeLimit = max(5, opts.topK)
    var sharedNeuralTemplate: NeuralEngine? = nil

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
        let realBuilt = config.makeInputEngine(
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: realMemory,
            sharedNeuralTemplate: sharedNeuralTemplate
        )
        if sharedNeuralTemplate == nil { sharedNeuralTemplate = realBuilt.neural }
        let realEngine = realBuilt.engine

        let oracleMemory = UserMemory(sqliteURL: nil, hanziToCodes: sharedPhoneticMap)
        let oracleBuilt = config.makeInputEngine(
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: oracleMemory,
            sharedNeuralTemplate: sharedNeuralTemplate
        )
        let oracleEngine = oracleBuilt.engine

        var realPreceding = ""
        var oraclePreceding = ""

        for (sentIdx, sent) in paragraph.sentences.enumerated() {
            let realCtx = TypingContext(
                precedingText: realPreceding,
                appPrior: appPrior,
                workspaceCollidingTokens: config.workspaceCollidingTokens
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
                workspaceCollidingTokens: config.workspaceCollidingTokens
            )
            let oracleCands = oracleEngine.decode(rawCode: sent.raw_code, context: oracleCtx, limit: decodeLimit)
            let oraclePredicted = oracleCands.first?.text ?? ""
            let oracleTopTexts = oracleCands.map(\.text)
            let isOracleExact = (oraclePredicted == sent.expected)
            let isOracleCIExact = (oraclePredicted.lowercased() == sent.expected.lowercased())
            let isOracleInTop5 = oracleTopTexts.prefix(5).contains(sent.expected)
            let oracleEdits = characterEditDistance(oraclePredicted, sent.expected)

            let realActionCost = simulateKSPCAndActionCost(
                rawCode: sent.raw_code,
                expected: sent.expected,
                context: realCtx,
                engine: realEngine,
                formatter: formatter
            )
            let oracleActionCost = simulateKSPCAndActionCost(
                rawCode: sent.raw_code,
                expected: sent.expected,
                context: oracleCtx,
                engine: oracleEngine,
                formatter: formatter
            )

            let refChars = sent.expected.count
            let langSlice = classifyTargetLanguage(sent.expected)

            totalSentences += 1
            if isRealExact { realTop1 += 1 }
            if isRealCIExact { realCITop1 += 1 }
            if isRealInTop5 { realTop5 += 1 }
            realCEREdits += realEdits
            realCERRefChars += refChars
            realTotalKeystrokes += realActionCost.keystrokes
            if realActionCost.firstPageHit { realFirstPageHits += 1 }
            if realActionCost.reachableAt1 { realReachableAt1Hits += 1 }
            if realActionCost.reachableAt2 { realReachableAt2Hits += 1 }
            if realActionCost.reachableAt3 { realReachableAt3Hits += 1 }
            realTotalExtraActions += realActionCost.extraActions
            if realActionCost.catastrophicError { realCatastrophicErrors += 1 }

            if isOracleExact { oracleTop1 += 1 }
            if isOracleCIExact { oracleCITop1 += 1 }
            if isOracleInTop5 { oracleTop5 += 1 }
            oracleCEREdits += oracleEdits
            oracleCERRefChars += refChars
            oracleTotalKeystrokes += oracleActionCost.keystrokes
            if oracleActionCost.firstPageHit { oracleFirstPageHits += 1 }
            if oracleActionCost.reachableAt1 { oracleReachableAt1Hits += 1 }
            if oracleActionCost.reachableAt2 { oracleReachableAt2Hits += 1 }
            if oracleActionCost.reachableAt3 { oracleReachableAt3Hits += 1 }
            oracleTotalExtraActions += oracleActionCost.extraActions
            if oracleActionCost.catastrophicError { oracleCatastrophicErrors += 1 }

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
            domainStats.realKeystrokes += realActionCost.keystrokes
            if isOracleExact { domainStats.oracleTop1 += 1 }
            domainStats.oracleCEREdits += oracleEdits
            domainStats.oracleKeystrokes += oracleActionCost.keystrokes
            domainStats.cerRefChars += refChars

            var langStats = byLanguage[langSlice, default: ParagraphLanguageStats()]
            langStats.sentences += 1
            if isRealExact { langStats.realTop1 += 1 }
            if isRealCIExact { langStats.realCITop1 += 1 }
            if isRealInTop5 { langStats.realTop5 += 1 }
            langStats.realCEREdits += realEdits
            langStats.realKeystrokes += realActionCost.keystrokes
            if realActionCost.firstPageHit { langStats.realFirstPageHits += 1 }
            langStats.realTotalExtraActions += realActionCost.extraActions
            if realActionCost.catastrophicError { langStats.realCatastrophicErrors += 1 }
            if isOracleExact { langStats.oracleTop1 += 1 }
            if isOracleCIExact { langStats.oracleCITop1 += 1 }
            if isOracleInTop5 { langStats.oracleTop5 += 1 }
            langStats.oracleCEREdits += oracleEdits
            langStats.oracleKeystrokes += oracleActionCost.keystrokes
            if oracleActionCost.firstPageHit { langStats.oracleFirstPageHits += 1 }
            langStats.oracleTotalExtraActions += oracleActionCost.extraActions
            if oracleActionCost.catastrophicError { langStats.oracleCatastrophicErrors += 1 }
            langStats.cerRefChars += refChars
            byLanguage[langSlice] = langStats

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

            // Advance rolling context & TopicCache for each chain.
            realPreceding = String((realPreceding + realPredicted).suffix(ContextProvider.defaultMaxPrecedingLength))
            realEngine.observeTopicText(realPredicted)
            realEngine.prewarmContext(realPreceding)

            oraclePreceding = String((oraclePreceding + sent.expected).suffix(ContextProvider.defaultMaxPrecedingLength))
            oracleEngine.observeTopicText(sent.expected)
            oracleEngine.prewarmContext(oraclePreceding)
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
    let realKSPC = realCERRefChars > 0 ? Double(realTotalKeystrokes) / Double(realCERRefChars) : 0.0
    let oracleKSPC = oracleCERRefChars > 0 ? Double(oracleTotalKeystrokes) / Double(oracleCERRefChars) : 0.0
    let sentDen = Double(max(1, totalSentences))
    let realFirstPageRate = totalSentences > 0 ? Double(realFirstPageHits) / sentDen : 0.0
    let realR1Rate = totalSentences > 0 ? Double(realReachableAt1Hits) / sentDen : 0.0
    let realR2Rate = totalSentences > 0 ? Double(realReachableAt2Hits) / sentDen : 0.0
    let realR3Rate = totalSentences > 0 ? Double(realReachableAt3Hits) / sentDen : 0.0
    let realMeanExtra = totalSentences > 0 ? Double(realTotalExtraActions) / sentDen : 0.0
    let realCatastrophicRate = totalSentences > 0 ? Double(realCatastrophicErrors) / sentDen : 0.0
    let oracleFirstPageRate = totalSentences > 0 ? Double(oracleFirstPageHits) / sentDen : 0.0
    let oracleR1Rate = totalSentences > 0 ? Double(oracleReachableAt1Hits) / sentDen : 0.0
    let oracleR2Rate = totalSentences > 0 ? Double(oracleReachableAt2Hits) / sentDen : 0.0
    let oracleR3Rate = totalSentences > 0 ? Double(oracleReachableAt3Hits) / sentDen : 0.0
    let oracleMeanExtra = totalSentences > 0 ? Double(oracleTotalExtraActions) / sentDen : 0.0
    let oracleCatastrophicRate = totalSentences > 0 ? Double(oracleCatastrophicErrors) / sentDen : 0.0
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
            format: "[MixedBenchCLI] Paragraph (%d paras, %d sents) | Real Top1: %d/%d (%.1f%%) CI-Top1: %d/%d (%.1f%%) Top5: %d/%d (%.1f%%) CER: %.2f%% KSPC: %.3f | Oracle Top1: %d/%d (%.1f%%) CI-Top1: %d/%d (%.1f%%) Top5: %d/%d (%.1f%%) CER: %.2f%% KSPC: %.3f | P50: %.3f ms P95: %.3f ms P99: %.3f ms\n",
            totalParagraphs, totalSentences,
            realTop1, totalSentences, realTop1Pct,
            realCITop1, totalSentences, realCIPct,
            realTop5, totalSentences, realTop5Pct,
            realCER * 100.0, realKSPC,
            oracleTop1, totalSentences, oracleTop1Pct,
            oracleCITop1, totalSentences, oracleCIPct,
            oracleTop5, totalSentences, oracleTop5Pct,
            oracleCER * 100.0, oracleKSPC,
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

    for langKey in languageSliceOrder {
        let s = byLanguage[langKey, default: ParagraphLanguageStats()]
        let lRealCER = s.cerRefChars > 0 ? Double(s.realCEREdits) * 100.0 / Double(s.cerRefChars) : 0.0
        let lRealKSPC = s.cerRefChars > 0 ? Double(s.realKeystrokes) / Double(s.cerRefChars) : 0.0
        let lOracleCER = s.cerRefChars > 0 ? Double(s.oracleCEREdits) * 100.0 / Double(s.cerRefChars) : 0.0
        let lOracleKSPC = s.cerRefChars > 0 ? Double(s.oracleKeystrokes) / Double(s.cerRefChars) : 0.0
        fputs(
            "  [lang:\(langKey)]: \(s.sentences) sents | real_top1 \(s.realTop1)/\(s.sentences), real_cer \(String(format: "%.2f", lRealCER))%, real_kspc \(String(format: "%.3f", lRealKSPC)) | oracle_top1 \(s.oracleTop1)/\(s.sentences), oracle_cer \(String(format: "%.2f", lOracleCER))%, oracle_kspc \(String(format: "%.3f", lOracleKSPC))\n",
            stderr
        )
    }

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
            let dRealKSPC = s.cerRefChars > 0 ? Double(s.realKeystrokes) / Double(s.cerRefChars) : 0.0
            let dOracleKSPC = s.cerRefChars > 0 ? Double(s.oracleKeystrokes) / Double(s.cerRefChars) : 0.0
            return ParagraphDomainSummary(
                paragraphs: s.paragraphs,
                sentences: s.sentences,
                real_top1: s.realTop1,
                real_ci_top1: s.realCITop1,
                real_cer: roundTo(dRealCER, decimals: 6),
                real_kspc: roundTo(dRealKSPC, decimals: 4),
                oracle_top1: s.oracleTop1,
                oracle_cer: roundTo(dOracleCER, decimals: 6),
                oracle_kspc: roundTo(dOracleKSPC, decimals: 4)
            )
        }
        var langSummaries: [String: ParagraphLanguageSliceSummary] = [:]
        for langKey in languageSliceOrder {
            let s = byLanguage[langKey, default: ParagraphLanguageStats()]
            let den = Double(max(1, s.sentences))
            let lRealCER = s.cerRefChars > 0 ? Double(s.realCEREdits) / Double(s.cerRefChars) : 0.0
            let lOracleCER = s.cerRefChars > 0 ? Double(s.oracleCEREdits) / Double(s.cerRefChars) : 0.0
            let lRealKSPC = s.cerRefChars > 0 ? Double(s.realKeystrokes) / Double(s.cerRefChars) : 0.0
            let lOracleKSPC = s.cerRefChars > 0 ? Double(s.oracleKeystrokes) / Double(s.cerRefChars) : 0.0
            langSummaries[langKey] = ParagraphLanguageSliceSummary(
                sentences: s.sentences,
                real_top1: s.realTop1,
                real_ci_top1: s.realCITop1,
                real_top5: s.realTop5,
                real_cer_edits: s.realCEREdits,
                real_cer_ref_chars: s.cerRefChars,
                real_cer: roundTo(lRealCER, decimals: 6),
                real_kspc: roundTo(lRealKSPC, decimals: 4),
                real_first_page_success_rate: roundTo(s.sentences > 0 ? Double(s.realFirstPageHits) / den : 0.0, decimals: 6),
                real_mean_extra_actions: roundTo(s.sentences > 0 ? Double(s.realTotalExtraActions) / den : 0.0, decimals: 4),
                real_catastrophic_error_rate: roundTo(s.sentences > 0 ? Double(s.realCatastrophicErrors) / den : 0.0, decimals: 6),
                oracle_top1: s.oracleTop1,
                oracle_ci_top1: s.oracleCITop1,
                oracle_top5: s.oracleTop5,
                oracle_cer_edits: s.oracleCEREdits,
                oracle_cer_ref_chars: s.cerRefChars,
                oracle_cer: roundTo(lOracleCER, decimals: 6),
                oracle_kspc: roundTo(lOracleKSPC, decimals: 4),
                oracle_first_page_success_rate: roundTo(s.sentences > 0 ? Double(s.oracleFirstPageHits) / den : 0.0, decimals: 6),
                oracle_mean_extra_actions: roundTo(s.sentences > 0 ? Double(s.oracleTotalExtraActions) / den : 0.0, decimals: 4),
                oracle_catastrophic_error_rate: roundTo(s.sentences > 0 ? Double(s.oracleCatastrophicErrors) / den : 0.0, decimals: 6)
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
            real_kspc: roundTo(realKSPC, decimals: 4),
            real_first_page_hits: realFirstPageHits,
            real_first_page_success_rate: roundTo(realFirstPageRate, decimals: 6),
            real_reachable_at_1: roundTo(realR1Rate, decimals: 6),
            real_reachable_at_2: roundTo(realR2Rate, decimals: 6),
            real_reachable_at_3: roundTo(realR3Rate, decimals: 6),
            real_total_extra_actions: realTotalExtraActions,
            real_mean_extra_actions: roundTo(realMeanExtra, decimals: 4),
            real_catastrophic_errors: realCatastrophicErrors,
            real_catastrophic_error_rate: roundTo(realCatastrophicRate, decimals: 6),
            oracle_top1: oracleTop1,
            oracle_ci_top1: oracleCITop1,
            oracle_top5: oracleTop5,
            oracle_cer_edits: oracleCEREdits,
            oracle_cer_ref_chars: oracleCERRefChars,
            oracle_cer: roundTo(oracleCER, decimals: 6),
            oracle_kspc: roundTo(oracleKSPC, decimals: 4),
            oracle_first_page_hits: oracleFirstPageHits,
            oracle_first_page_success_rate: roundTo(oracleFirstPageRate, decimals: 6),
            oracle_reachable_at_1: roundTo(oracleR1Rate, decimals: 6),
            oracle_reachable_at_2: roundTo(oracleR2Rate, decimals: 6),
            oracle_reachable_at_3: roundTo(oracleR3Rate, decimals: 6),
            oracle_total_extra_actions: oracleTotalExtraActions,
            oracle_mean_extra_actions: roundTo(oracleMeanExtra, decimals: 4),
            oracle_catastrophic_errors: oracleCatastrophicErrors,
            oracle_catastrophic_error_rate: roundTo(oracleCatastrophicRate, decimals: 6),
            first_sentence_total: firstSentenceTotal,
            first_sentence_real_top1: firstSentenceRealTop1,
            followup_sentence_total: followupSentenceTotal,
            followup_sentence_real_top1: followupSentenceRealTop1,
            followup_sentence_oracle_top1: followupSentenceOracleTop1,
            p50_ms: roundTo(p50, decimals: 4),
            p95_ms: roundTo(p95, decimals: 4),
            p99_ms: roundTo(p99, decimals: 4),
            by_domain: domainSummaries,
            by_language: langSummaries
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
