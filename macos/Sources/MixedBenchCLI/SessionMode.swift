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
    let phase: String
    let detail: String
}

private struct SessionCategorySummary: Codable {
    let total: Int
    let passed: Int
    let pass_rate: Double
    let learning_total: Int
    let learning_passed: Int
    let learning_pass_rate: Double
    let already_correct_only: Int
}

private struct SessionDimensionSummary: Codable {
    let scenarios_total: Int
    let scenarios_passed: Int
    let scenario_pass_rate: Double
    let assertions_total: Int
    let assertions_passed: Int
    let assertion_pass_rate: Double
    let already_correct_count: Int
    let effective_scenarios_total: Int
    let effective_scenarios_passed: Int
    let effective_scenario_pass_rate: Double
}

private struct SessionSummary: Codable {
    let mode: String
    let total: Int
    let passed: Int
    let pass_rate: Double
    let assertions_total: Int
    let assertions_passed: Int
    let initial_assertions_total: Int
    let initial_assertions_passed: Int
    let initial_already_correct_assertions: Int
    let initial_mismatch_assertions: Int
    let post_mutation_assertions_total: Int
    let post_mutation_assertions_passed: Int
    let post_mutation_real_failures: Int
    let post_decay_baseline_artifacts: Int
    let learning_scenarios_total: Int
    let learning_scenarios_passed: Int
    let learning_pass_rate: Double
    let effective_learning_scenarios_total: Int
    let effective_learning_scenarios_passed: Int
    let effective_learning_pass_rate: Double
    let already_correct_only_scenarios: Int
    let categories: [String: SessionCategorySummary]
    let dimensions: [String: SessionDimensionSummary]
    let failures: [SessionFailureDetail]
    let post_mutation_failures: [SessionFailureDetail]
    let all_failures: [SessionFailureDetail]
    let decode_profile: String
    let candidate_limit: Int
    let include_prefixes: Bool
    let include_emoji: Bool
    let engine_diagnostics: EngineDiagnostics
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

private struct MutableDimensionStats {
    var scenariosTotal = 0
    var scenariosPassed = 0
    var assertionsTotal = 0
    var assertionsPassed = 0
    var alreadyCorrectCount = 0
    var effectiveScenariosTotal = 0
    var effectiveScenariosPassed = 0

    func freeze() -> SessionDimensionSummary {
        SessionDimensionSummary(
            scenarios_total: scenariosTotal,
            scenarios_passed: scenariosPassed,
            scenario_pass_rate: roundTo(scenariosTotal > 0 ? Double(scenariosPassed) / Double(scenariosTotal) : 1.0, decimals: 6),
            assertions_total: assertionsTotal,
            assertions_passed: assertionsPassed,
            assertion_pass_rate: roundTo(assertionsTotal > 0 ? Double(assertionsPassed) / Double(assertionsTotal) : 1.0, decimals: 6),
            already_correct_count: alreadyCorrectCount,
            effective_scenarios_total: effectiveScenariosTotal,
            effective_scenarios_passed: effectiveScenariosPassed,
            effective_scenario_pass_rate: roundTo(
                effectiveScenariosTotal > 0 ? Double(effectiveScenariosPassed) / Double(effectiveScenariosTotal) : 1.0,
                decimals: 6
            )
        )
    }
}

private struct MutableCategoryStats {
    var total = 0
    var passed = 0
    var learningTotal = 0
    var learningPassed = 0
    var alreadyCorrectOnly = 0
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
    let decodeProfile = config.decodeProfile
    var sharedNeuralTemplate: NeuralEngine? = nil

    var totalScenarios = 0
    var passedScenarios = 0
    var assertionsTotal = 0
    var assertionsPassed = 0

    var initialAssertionsTotal = 0
    var initialAssertionsPassed = 0
    var initialAlreadyCorrectAssertions = 0
    var initialMismatchAssertions = 0
    var postMutationAssertionsTotal = 0
    var postMutationAssertionsPassed = 0
    var postMutationRealFailures = 0
    var postDecayBaselineArtifacts = 0

    var learningScenariosTotal = 0
    var learningScenariosPassed = 0
    var effectiveLearningScenariosTotal = 0
    var effectiveLearningScenariosPassed = 0
    var alreadyCorrectOnlyScenarios = 0

    var byCategory: [String: MutableCategoryStats] = [:]
    var dimStats: [String: MutableDimensionStats] = [
        "initial_ranking": MutableDimensionStats(),
        "correction_success": MutableDimensionStats(),
        "retention": MutableDimensionStats(),
        "forget_undo": MutableDimensionStats(),
        "collateral_damage": MutableDimensionStats(),
    ]

    var failures: [SessionFailureDetail] = []
    var postMutationFailures: [SessionFailureDetail] = []
    var allFailures: [SessionFailureDetail] = []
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

        // Pre-scan scenario targets from subsequent select steps so we can accurately identify
        // pre-mutation steps where the base model already ranks the post-learning target at #1.
        var futureSelectTargetsByCode: [String: Set<String>] = [:]
        for st in scenario.steps where st.action == "select" {
            if let code = st.raw_code, let chosen = st.chosen, !chosen.isEmpty {
                futureSelectTargetsByCode[code, default: []].insert(chosen)
            }
        }

        var scenarioPassed = true
        var firstFailure: SessionFailureDetail?
        var scenarioFailures: [SessionFailureDetail] = []
        var hasMutated = false
        var hasAdvancedTime = false
        var mutatedCodes: Set<String> = []
        var baselineAlreadyTop1ByCode: [String: Set<String>] = [:]
        var scenarioHasInitialCheck = false
        var scenarioInitialPassed = true
        var scenarioHasInitialAlreadyCorrect = false
        var scenarioHasPostMutationCheck = false
        var scenarioPostMutationRealFail = false
        var scenarioHasCollateralCheck = false
        var scenarioCollateralFailed = false
        var scenarioCollateralAssertionsTotal = 0
        var scenarioCollateralAssertionsPassed = 0
        var scenarioPrimaryDimAssertionsTotal = 0
        var scenarioPrimaryDimAssertionsPassed = 0

        let primaryLearningDim: String?
        switch category {
        case "one_shot_correction":
            primaryLearningDim = "correction_success"
        case "persistence", "topic_cache":
            primaryLearningDim = "retention"
        case "forget_demote", "backspace_undo":
            primaryLearningDim = "forget_undo"
        case "app_isolation":
            primaryLearningDim = "collateral_damage"
        default:
            primaryLearningDim = nil
        }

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
                let cands = config.decode(
                    engine: eng,
                    rawCode: rawCode,
                    context: ctx,
                    profileOverride: decodeProfile
                ).candidates
                let top1 = cands.first?.text ?? ""
                let top5 = Array(cands.prefix(5).map(\.text))

                let isPostMutation = hasMutated
                let isCollateralStep = isPostMutation && (
                    category == "app_isolation"
                        || (!mutatedCodes.isEmpty && !mutatedCodes.contains(rawCode) && category == "persistence")
                )

                func recordAssertion(passed: Bool, phaseOnFail: String, detailOnFail: String) {
                    assertionsTotal += 1
                    if passed { assertionsPassed += 1 }

                    if !isPostMutation {
                        scenarioHasInitialCheck = true
                        initialAssertionsTotal += 1
                        dimStats["initial_ranking"]!.assertionsTotal += 1
                        if passed {
                            initialAssertionsPassed += 1
                            dimStats["initial_ranking"]!.assertionsPassed += 1
                        } else {
                            scenarioInitialPassed = false
                            if phaseOnFail == "initial_already_correct" {
                                initialAlreadyCorrectAssertions += 1
                                dimStats["initial_ranking"]!.alreadyCorrectCount += 1
                                scenarioHasInitialAlreadyCorrect = true
                            } else {
                                initialMismatchAssertions += 1
                            }
                        }
                    } else {
                        scenarioHasPostMutationCheck = true
                        postMutationAssertionsTotal += 1
                        let isArtifact = (!passed && phaseOnFail == "post_decay_baseline_already_top1")
                        let countsAsRealPass = passed || isArtifact
                        if isCollateralStep {
                            scenarioHasCollateralCheck = true
                            scenarioCollateralAssertionsTotal += 1
                            if countsAsRealPass {
                                scenarioCollateralAssertionsPassed += 1
                            } else {
                                scenarioCollateralFailed = true
                            }
                        } else if primaryLearningDim != nil {
                            scenarioPrimaryDimAssertionsTotal += 1
                            if countsAsRealPass {
                                scenarioPrimaryDimAssertionsPassed += 1
                            }
                        }
                        if passed {
                            postMutationAssertionsPassed += 1
                        } else if isArtifact {
                            postDecayBaselineArtifacts += 1
                        } else {
                            postMutationRealFailures += 1
                            scenarioPostMutationRealFail = true
                        }
                    }

                    if !passed {
                        scenarioPassed = false
                        let detail = SessionFailureDetail(
                            id: scenario.id,
                            category: category,
                            step_index: stepIdx,
                            phase: phaseOnFail,
                            detail: detailOnFail
                        )
                        if firstFailure == nil { firstFailure = detail }
                        scenarioFailures.append(detail)
                        allFailures.append(detail)
                        if phaseOnFail == "post_mutation" {
                            postMutationFailures.append(detail)
                        }
                    }
                }

                if let expTop1 = step.expect_top1 {
                    let ok = (top1 == expTop1)
                    let phase: String
                    if ok {
                        phase = isPostMutation ? "post_mutation" : "initial"
                    } else if !isPostMutation {
                        let isTargetAlreadyTop1 = (futureSelectTargetsByCode[rawCode]?.contains(top1) == true)
                            || (step.expect_in_top5 == top1)
                        phase = isTargetAlreadyTop1 ? "initial_already_correct" : "initial_mismatch"
                    } else {
                        phase = "post_mutation"
                    }
                    recordAssertion(
                        passed: ok,
                        phaseOnFail: phase,
                        detailOnFail: "decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected top1='\(expTop1)', got '\(top1)' (top5=\(top5))"
                    )
                }
                if let expInTop5 = step.expect_in_top5 {
                    let ok = top5.contains(expInTop5)
                    let phase = isPostMutation ? "post_mutation" : "initial_mismatch"
                    recordAssertion(
                        passed: ok,
                        phaseOnFail: phase,
                        detailOnFail: "decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected '\(expInTop5)' in top5, got \(top5)"
                    )
                }
                if let expNotTop1 = step.expect_not_top1 {
                    let ok = (top1 != expNotTop1)
                    let phase: String
                    if ok {
                        phase = isPostMutation ? "post_mutation" : "initial"
                    } else if !isPostMutation {
                        baselineAlreadyTop1ByCode[rawCode, default: []].insert(top1)
                        phase = "initial_already_correct"
                    } else if hasAdvancedTime && (baselineAlreadyTop1ByCode[rawCode]?.contains(top1) == true) {
                        phase = "post_decay_baseline_already_top1"
                    } else {
                        phase = "post_mutation"
                    }
                    recordAssertion(
                        passed: ok,
                        phaseOnFail: phase,
                        detailOnFail: "decode('\(rawCode)', prior=\(step.app_prior ?? "balanced")): expected top1 != '\(expNotTop1)', got '\(top1)'"
                    )
                }

            case "select":
                guard let eng = engine else { continue }
                hasMutated = true
                let rawCode = step.raw_code ?? ""
                mutatedCodes.insert(rawCode)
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
                hasMutated = true
                let rawCode = step.raw_code ?? ""
                mutatedCodes.insert(rawCode)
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
                hasMutated = true
                let rawCode = step.raw_code ?? ""
                mutatedCodes.insert(rawCode)
                let targetText = step.text ?? step.chosen ?? ""
                eng.forgetSelection(rawCode: rawCode, selectedText: targetText)

            case "observe_topic":
                hasMutated = true
                let text = step.text ?? ""
                let ts = clock.now.addingTimeInterval(step.delta_seconds ?? 0.0)
                userMem?.observeTopicText(text, now: ts)

            case "advance_time":
                hasAdvancedTime = true
                clock.advance(by: step.seconds ?? 0.0)

            case "restart":
                userMem?.flushSync()
                engine = nil
                userMem = nil
                bootEngine(logNoise: false)

            default:
                scenarioPassed = false
                scenarioPostMutationRealFail = true
                let detail = SessionFailureDetail(
                    id: scenario.id,
                    category: category,
                    step_index: stepIdx,
                    phase: "post_mutation",
                    detail: "Unknown session action '\(step.action)'"
                )
                if firstFailure == nil { firstFailure = detail }
                scenarioFailures.append(detail)
                allFailures.append(detail)
                postMutationFailures.append(detail)
            }
        }

        // Release SQLite handles before cleaning up scenario file.
        userMem?.flushSync()
        engine = nil
        userMem = nil
        try? FileManager.default.removeItem(at: scenarioDBURL)
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-wal")
        try? FileManager.default.removeItem(atPath: scenarioDBURL.path + "-shm")

        let failedOnlyBecauseAlreadyCorrect = !scenarioPassed
            && !scenarioFailures.isEmpty
            && scenarioFailures.allSatisfy {
                $0.phase == "initial_already_correct" || $0.phase == "post_decay_baseline_already_top1"
            }

        if failedOnlyBecauseAlreadyCorrect {
            alreadyCorrectOnlyScenarios += 1
        }

        if scenarioHasInitialCheck {
            dimStats["initial_ranking"]!.scenariosTotal += 1
            if scenarioInitialPassed {
                dimStats["initial_ranking"]!.scenariosPassed += 1
            }
            if !scenarioHasInitialAlreadyCorrect {
                dimStats["initial_ranking"]!.effectiveScenariosTotal += 1
                if scenarioInitialPassed {
                    dimStats["initial_ranking"]!.effectiveScenariosPassed += 1
                }
            }
        }

        var catStat = byCategory[category, default: MutableCategoryStats()]
        catStat.total += 1
        if scenarioPassed {
            passedScenarios += 1
            catStat.passed += 1
        } else if let failure = firstFailure {
            failures.append(failure)
        }
        if failedOnlyBecauseAlreadyCorrect {
            catStat.alreadyCorrectOnly += 1
        }

        if scenarioHasPostMutationCheck {
            learningScenariosTotal += 1
            catStat.learningTotal += 1
            let learningOk = !scenarioPostMutationRealFail
            if learningOk {
                learningScenariosPassed += 1
                catStat.learningPassed += 1
            }
            if !scenarioHasInitialAlreadyCorrect {
                effectiveLearningScenariosTotal += 1
                if learningOk {
                    effectiveLearningScenariosPassed += 1
                }
            }

            if let dim = primaryLearningDim, dim != "collateral_damage", scenarioPrimaryDimAssertionsTotal > 0 {
                let dimPassed = (scenarioPrimaryDimAssertionsPassed == scenarioPrimaryDimAssertionsTotal)
                dimStats[dim]!.scenariosTotal += 1
                dimStats[dim]!.assertionsTotal += scenarioPrimaryDimAssertionsTotal
                dimStats[dim]!.assertionsPassed += scenarioPrimaryDimAssertionsPassed
                if dimPassed {
                    dimStats[dim]!.scenariosPassed += 1
                }
                if scenarioHasInitialAlreadyCorrect {
                    dimStats[dim]!.alreadyCorrectCount += 1
                } else {
                    dimStats[dim]!.effectiveScenariosTotal += 1
                    if dimPassed {
                        dimStats[dim]!.effectiveScenariosPassed += 1
                    }
                }
            }
            if scenarioHasCollateralCheck {
                dimStats["collateral_damage"]!.scenariosTotal += 1
                dimStats["collateral_damage"]!.assertionsTotal += scenarioCollateralAssertionsTotal
                dimStats["collateral_damage"]!.assertionsPassed += scenarioCollateralAssertionsPassed
                dimStats["collateral_damage"]!.effectiveScenariosTotal += 1
                if !scenarioCollateralFailed {
                    dimStats["collateral_damage"]!.scenariosPassed += 1
                    dimStats["collateral_damage"]!.effectiveScenariosPassed += 1
                }
            }
        }
        byCategory[category] = catStat

        if !opts.sealed && opts.outputPath != nil {
            let row: [String: String] = [
                "id": scenario.id,
                "category": category,
                "passed": scenarioPassed ? "true" : "false",
                "learning_passed": (!scenarioPostMutationRealFail) ? "true" : "false",
                "already_correct_only": failedOnlyBecauseAlreadyCorrect ? "true" : "false",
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
    let learningPassRate = learningScenariosTotal > 0 ? Double(learningScenariosPassed) / Double(learningScenariosTotal) : 1.0
    let effectiveLearningPassRate = effectiveLearningScenariosTotal > 0
        ? Double(effectiveLearningScenariosPassed) / Double(effectiveLearningScenariosTotal)
        : 1.0
    let diagnostics = config.makeDiagnostics(neural: sharedNeuralTemplate, profileOverride: decodeProfile)

    fputs(
        String(
            format: "[MixedBenchCLI] Session: Legacy %d/%d (%.1f%%) | Learning %d/%d (%.1f%%) | Effective Learning %d/%d (%.1f%%) | Already-Correct-Only: %d | Post-Mutation Real Failures: %d\n",
            passedScenarios, totalScenarios, passRate * 100.0,
            learningScenariosPassed, learningScenariosTotal, learningPassRate * 100.0,
            effectiveLearningScenariosPassed, effectiveLearningScenariosTotal, effectiveLearningPassRate * 100.0,
            alreadyCorrectOnlyScenarios,
            postMutationRealFailures
        ),
        stderr
    )
    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let pct = s.total > 0 ? Double(s.passed) * 100.0 / Double(s.total) : 100.0
        let lpct = s.learningTotal > 0 ? Double(s.learningPassed) * 100.0 / Double(s.learningTotal) : 100.0
        fputs(
            "  - \(key): legacy \(s.passed)/\(s.total) (\(String(format: "%.1f", pct))%) | learning \(s.learningPassed)/\(s.learningTotal) (\(String(format: "%.1f", lpct))%) | already_correct_only=\(s.alreadyCorrectOnly)\n",
            stderr
        )
    }
    if !opts.sealed && !postMutationFailures.isEmpty {
        fputs("[MixedBenchCLI] Post-Mutation REAL Failures (\(postMutationFailures.count)):\n", stderr)
        for f in postMutationFailures.prefix(20) {
            fputs("  * \(f.id) [\(f.category)] step=\(f.step_index) (\(f.phase)): \(f.detail)\n", stderr)
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let catSummaries = byCategory.mapValues { s in
            SessionCategorySummary(
                total: s.total,
                passed: s.passed,
                pass_rate: roundTo(s.total > 0 ? Double(s.passed) / Double(s.total) : 1.0, decimals: 6),
                learning_total: s.learningTotal,
                learning_passed: s.learningPassed,
                learning_pass_rate: roundTo(s.learningTotal > 0 ? Double(s.learningPassed) / Double(s.learningTotal) : 1.0, decimals: 6),
                already_correct_only: s.alreadyCorrectOnly
            )
        }
        let dimSummaries = dimStats.mapValues { $0.freeze() }
        let summary = SessionSummary(
            mode: "session",
            total: totalScenarios,
            passed: passedScenarios,
            pass_rate: roundTo(passRate, decimals: 6),
            assertions_total: assertionsTotal,
            assertions_passed: assertionsPassed,
            initial_assertions_total: initialAssertionsTotal,
            initial_assertions_passed: initialAssertionsPassed,
            initial_already_correct_assertions: initialAlreadyCorrectAssertions,
            initial_mismatch_assertions: initialMismatchAssertions,
            post_mutation_assertions_total: postMutationAssertionsTotal,
            post_mutation_assertions_passed: postMutationAssertionsPassed,
            post_mutation_real_failures: postMutationRealFailures,
            post_decay_baseline_artifacts: postDecayBaselineArtifacts,
            learning_scenarios_total: learningScenariosTotal,
            learning_scenarios_passed: learningScenariosPassed,
            learning_pass_rate: roundTo(learningPassRate, decimals: 6),
            effective_learning_scenarios_total: effectiveLearningScenariosTotal,
            effective_learning_scenarios_passed: effectiveLearningScenariosPassed,
            effective_learning_pass_rate: roundTo(effectiveLearningPassRate, decimals: 6),
            already_correct_only_scenarios: alreadyCorrectOnlyScenarios,
            categories: catSummaries,
            dimensions: dimSummaries,
            failures: opts.sealed ? [] : failures,
            post_mutation_failures: opts.sealed ? [] : postMutationFailures,
            all_failures: opts.sealed ? [] : allFailures,
            decode_profile: decodeProfile.kind.rawValue,
            candidate_limit: decodeProfile.candidateLimit,
            include_prefixes: decodeProfile.includePrefixes,
            include_emoji: decodeProfile.includeEmoji,
            engine_diagnostics: diagnostics
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
