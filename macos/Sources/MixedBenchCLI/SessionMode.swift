import Foundation
import MixedCore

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
    var sharedNeuralTemplate: NeuralEngine? = nil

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
        var engine: (any InputEngine)?

        func bootEngine(logNoise: Bool) {
            let lex = config.makeLexicon(logNoiseStats: logNoise)
            let um = UserMemory(sqliteURL: scenarioDBURL, hanziToCodes: sharedPhoneticMap, nowProvider: { clock.now })
            userMem = um
            let built = config.makeInputEngine(
                lexicon: lex,
                mmapLexicon: sharedMmap,
                userMemory: um,
                sharedNeuralTemplate: sharedNeuralTemplate
            )
            if sharedNeuralTemplate == nil {
                sharedNeuralTemplate = built.neural
            }
            engine = built.engine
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
                    workspaceCollidingTokens: config.workspaceCollidingTokens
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
