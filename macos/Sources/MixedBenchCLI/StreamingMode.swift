import Foundation
import MixedCore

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
    let correct_to_correct: Int
    let error_to_correct: Int
    let correct_to_error: Int
    let error_to_other_error: Int
    let error_to_same_error: Int
    let harmful_flicker_rate: Double
    let distance_weighted_flicker: Double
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
    let correct_to_correct: Int
    let error_to_correct: Int
    let correct_to_error: Int
    let error_to_other_error: Int
    let error_to_same_error: Int
    let harmful_flicker_rate: Double
    let distance_weighted_flicker: Double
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
    let stage_prefix_p50_us: Double
    let neural_stage_timings: NeuralStageTimingsSummary?
    let candidate_limit: Int
    let engine_diagnostics: EngineDiagnostics
    let worst_flickers: [StreamingFlickerEvent]
}

private func isStreamingPrefixAligned(_ prefixChars: [Character], expectedChars: [Character]) -> Bool {
    guard !prefixChars.isEmpty, prefixChars.count <= expectedChars.count else { return false }
    return String(prefixChars).lowercased() == String(expectedChars.prefix(prefixChars.count)).lowercased()
}

func runStreamingMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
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

    var totalCases = 0
    var totalKeystrokes = 0
    var preeditFidelityHits = 0
    var stabilityHits = 0
    var stabilityTotal = 0
    var correctToCorrect = 0
    var errorToCorrect = 0
    var correctToError = 0
    var errorToOtherError = 0
    var errorToSameError = 0
    var distanceWeightedFlickerSum = 0.0
    var evenToOddHits = 0
    var evenToOddTotal = 0
    var monotonicHits = 0
    var allLatencies: [Double] = []
    var dpUsSamples: [Double] = []
    var prefixUsSamples: [Double] = []
    let neuralStageCollector = NeuralStageTimingsCollector()
    let streamLimit = max(7, opts.streamLimit)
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
            workspaceCollidingTokens: config.workspaceCollidingTokens
        )

        totalCases += 1
        let chars = Array(testCase.raw_code)
        let expectedChars = Array(testCase.expected.filter { !$0.isWhitespace })
        var prevTopText = ""
        var casePreeditHits = 0
        var caseStabHits = 0
        var caseStabTotal = 0
        var caseC2C = 0
        var caseE2C = 0
        var caseC2E = 0
        var caseE2OE = 0
        var caseE2SE = 0
        var caseDistWeightedFlickerSum = 0.0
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
            let cands: [Candidate]
            let stageTimings: DecodeStageTimings
            if let neuralEngine = activeEngine as? NeuralEngine {
                (cands, stageTimings) = neuralEngine.decodeWithTimings(rawCode: prefix, context: ctx, limit: streamLimit, includePrefixes: true)
                neuralStageCollector.append(stageTimings)
            } else if let lexiconEngine = activeEngine as? LexiconEngine {
                (cands, stageTimings) = lexiconEngine.decodeWithTimings(rawCode: prefix, context: ctx, limit: streamLimit, includePrefixes: true)
            } else {
                cands = activeEngine.decode(rawCode: prefix, context: ctx, limit: streamLimit, includePrefixes: true)
                stageTimings = DecodeStageTimings()
            }
            let t1 = DispatchTime.now().uptimeNanoseconds
            let elapsedMs = Double(t1 &- t0) / 1_000_000.0
            allLatencies.append(elapsedMs)
            dpUsSamples.append(Double(stageTimings.dpNs) / 1_000.0)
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

            // Candidate zone monotonicity (ignoring raw ASCII fallback at end):
            // (a) Full-span candidates must stay contiguous at the front and never reappear after a partial prefix.
            // (b) Short codes (<= 4 keys) preserve strictly non-increasing consumedCodeLength throughout.
            let checkCands: [Candidate]
            if cands.count > 1, let last = cands.last, last.text == prefix && last.score <= -900.0 {
                checkCands = Array(cands.dropLast())
            } else {
                checkCands = cands
            }
            var isMonotonic = true
            if checkCands.count >= 2 {
                var seenPartial = false
                for cand in checkCands {
                    if cand.consumedCodeLength < prefix.count {
                        seenPartial = true
                    } else if seenPartial {
                        isMonotonic = false
                        break
                    }
                }
                if isMonotonic && prefix.count <= 4 {
                    for idx in 1..<checkCands.count {
                        if checkCands[idx].consumedCodeLength > checkCands[idx - 1].consumedCodeLength {
                            isMonotonic = false
                            break
                        }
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

                let prevAligned = isStreamingPrefixAligned(prevChars, expectedChars: expectedChars)
                let currAligned = isStreamingPrefixAligned(currChars, expectedChars: expectedChars)
                let commonCount = min(prevChars.count, currChars.count)
                var firstDiffPos = commonCount
                for idx in 0..<commonCount {
                    if prevChars[idx] != currChars[idx] {
                        firstDiffPos = idx
                        break
                    }
                }
                let existingPrefixChanged = (firstDiffPos < prevChars.count)

                if prevAligned && currAligned {
                    correctToCorrect += 1
                    caseC2C += 1
                } else if !prevAligned && currAligned {
                    errorToCorrect += 1
                    caseE2C += 1
                } else if prevAligned && !currAligned {
                    correctToError += 1
                    caseC2E += 1
                    let prefixLen = max(1, prevChars.count)
                    let weight = 1.0 + Double(max(0, prefixLen - firstDiffPos)) / Double(prefixLen)
                    distanceWeightedFlickerSum += weight
                    caseDistWeightedFlickerSum += weight
                } else if existingPrefixChanged {
                    errorToOtherError += 1
                    caseE2OE += 1
                    let prefixLen = max(1, prevChars.count)
                    let weight = 1.0 + Double(max(0, prefixLen - firstDiffPos)) / Double(prefixLen)
                    distanceWeightedFlickerSum += weight
                    caseDistWeightedFlickerSum += weight
                } else {
                    errorToSameError += 1
                    caseE2SE += 1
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
            let caseHarmfulRate = caseStabTotal > 0 ? Double(caseC2E + caseE2OE) / Double(caseStabTotal) : 0.0
            let caseDistRate = caseStabTotal > 0 ? caseDistWeightedFlickerSum / Double(caseStabTotal) : 0.0
            let row = StreamingCaseOutput(
                id: testCase.id,
                category: category,
                raw_code: testCase.raw_code,
                expected: testCase.expected,
                keystrokes: chars.count,
                preedit_fidelity_hits: casePreeditHits,
                stability_hits: caseStabHits,
                stability_total: caseStabTotal,
                correct_to_correct: caseC2C,
                error_to_correct: caseE2C,
                correct_to_error: caseC2E,
                error_to_other_error: caseE2OE,
                error_to_same_error: caseE2SE,
                harmful_flicker_rate: roundTo(caseHarmfulRate, decimals: 6),
                distance_weighted_flicker: roundTo(caseDistRate, decimals: 6),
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
    let prefixP50Us = percentile(prefixUsSamples.sorted(), 0.50)
    let neuralStages = neuralStageCollector.summarize()
    let diagnostics = config.makeDiagnostics(neural: built.neural)

    let fidelity = totalKeystrokes > 0 ? Double(preeditFidelityHits) / Double(totalKeystrokes) : 1.0
    let stability = stabilityTotal > 0 ? Double(stabilityHits) / Double(stabilityTotal) : 1.0
    let flickerRate = 1.0 - stability
    let harmfulFlickerRate = stabilityTotal > 0 ? Double(correctToError + errorToOtherError) / Double(stabilityTotal) : 0.0
    let distanceWeightedFlicker = stabilityTotal > 0 ? distanceWeightedFlickerSum / Double(stabilityTotal) : 0.0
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
            format: "[MixedBenchCLI] Streaming (limit=%d): cases=%d keystrokes=%d | PreeditFidelity: %.2f%% (%d/%d) | PrefixStability: %.2f%% (Even->Odd: %.2f%%) | Monotonicity: %.2f%% | P50: %.3f ms (%.1f us) | P95: %.3f ms (%.1f us) | P99: %.3f ms (%.1f us) | Stages P50: dp=%.1f us, prefix=%.1f us\n",
            streamLimit, totalCases, totalKeystrokes,
            fidelity * 100.0, preeditFidelityHits, totalKeystrokes,
            stability * 100.0, evenOddStability * 100.0,
            monotonicity * 100.0,
            p50, p50Us, p95, p95Us, p99, p99Us, dpP50Us, prefixP50Us
        ),
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] 4-Class Stability (%d transitions): C->C=%d | E->C=%d (beneficial) | C->E=%d | E->OtherE=%d | E->SameE=%d | HarmfulFlicker: %.2f%% | DistWeightedFlicker: %.4f\n",
            stabilityTotal, correctToCorrect, errorToCorrect, correctToError, errorToOtherError, errorToSameError,
            harmfulFlickerRate * 100.0, distanceWeightedFlicker
        ),
        stderr
    )
    if let ns = neuralStages {
        fputs(
            String(
                format: "[MixedBenchCLI] Neural Stages P50/P95 (us): s1_ane=%.1f/%.1f | s1_beam=%.1f/%.1f | fb_wait=%.1f | san_merge=%.1f | rescorer=%.1f/%.1f | post=%.1f/%.1f | prefix=%.1f/%.1f\n",
                ns.stage1_ane_p50_us, ns.stage1_ane_p95_us,
                ns.stage1_beam_p50_us, ns.stage1_beam_p95_us,
                ns.fallback_wait_p50_us, ns.sanitize_merge_p50_us,
                ns.rescorer_p50_us, ns.rescorer_p95_us,
                ns.post_rank_p50_us, ns.post_rank_p95_us,
                ns.prefix_p50_us, ns.prefix_p95_us
            ),
            stderr
        )
    }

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
            correct_to_correct: correctToCorrect,
            error_to_correct: errorToCorrect,
            correct_to_error: correctToError,
            error_to_other_error: errorToOtherError,
            error_to_same_error: errorToSameError,
            harmful_flicker_rate: roundTo(harmfulFlickerRate, decimals: 6),
            distance_weighted_flicker: roundTo(distanceWeightedFlicker, decimals: 6),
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
            stage_prefix_p50_us: roundTo(prefixP50Us, decimals: 2),
            neural_stage_timings: neuralStages,
            candidate_limit: streamLimit,
            engine_diagnostics: diagnostics,
            worst_flickers: opts.sealed ? [] : Array(worst8)
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
