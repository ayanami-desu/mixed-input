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
    let decode_profile: String
    let candidate_limit: Int
    let include_prefixes: Bool
    let include_emoji: Bool
    let engine_diagnostics: EngineDiagnostics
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

    let decodeProfile = config.decodeProfile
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
            let realCands = config.decode(
                engine: realEngine,
                rawCode: sent.raw_code,
                context: realCtx,
                profileOverride: decodeProfile
            ).candidates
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
            let oracleCands = config.decode(
                engine: oracleEngine,
                rawCode: sent.raw_code,
                context: oracleCtx,
                profileOverride: decodeProfile
            ).candidates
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
            decode_profile: decodeProfile.kind.rawValue,
            candidate_limit: decodeProfile.candidateLimit,
            include_prefixes: decodeProfile.includePrefixes,
            include_emoji: decodeProfile.includeEmoji,
            engine_diagnostics: config.makeDiagnostics(neural: sharedNeuralTemplate, profileOverride: decodeProfile),
            by_domain: domainSummaries
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
