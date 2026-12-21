import Foundation
import MixedCore

// MARK: - Replay Mode (conservative-user document replay)

private struct ReplayClauseDoc: Codable {
    let expected: String
    let raw_code: String
    let category: String?
    let segments: [String]?
    let accept: [String]?
}

private struct ReplayDocumentInput: Codable {
    let doc_id: String
    let origin_dataset: String?
    let slice: String?
    let domain: String?
    let app_prior: String?
    let preceding_context: String?
    let setup: ReplaySetup?
    let clauses: [ReplayClauseDoc]
}

private struct ReplaySetup: Codable {
    let topic_history: [String]?
    let prior_user_selection: BenchPriorSelection?
}

private struct ReplayClauseOutputRow: Codable {
    let doc_id: String
    let clause_index: Int
    let slice: String
    let category: String
    let expected: String?
    let code_length: Int
    let target_chars: Int
    let actions: Int
    let ideal_actions: Int
    let extra_actions: Int
    let outcome: String
    let steps: Int
    let max_page: Int
    let unreachable_code_length: Int
    let normalization_fixes: Int
    let word_fallback_count: Int
    let initial_top1_exact: Bool
    let cn_target: Bool
    let cn_hijack_fp: Bool
    let decodes: Int
    let decode_ms: Double
    let initial_first_page: [String]?
    let step_trace: [ReplayStep]?
}

private struct ReplayModeSummary: Codable {
    let mode: String
    let documents: Int
    let clauses: Int
    let target_chars: Int
    let extra_actions: Int
    let ea_per_100c: Double
    let outcome_counts: [String: Int]
    let word_fallback_clauses: Int
    let cn_targets: Int
    let cn_hijack_fp: Int
    let decodes: Int
    let decode_p50_ms: Double
    let decode_p95_ms: Double
    let wall_seconds: Double
    let policy_page_size: Int
    let policy_max_pages: Int
    let diagnostics: EngineDiagnostics
}

/// Deterministic virtual clock for `UserMemory` timestamps so recency tie-breaks never depend on wall time.
private final class ReplayVirtualClock: @unchecked Sendable {
    private let lock = NSLock()
    private let epoch: TimeInterval
    private var offset: TimeInterval = 0

    init(epoch: TimeInterval) { self.epoch = epoch }

    func now() -> Date { lock.withLock { Date(timeIntervalSince1970: epoch + offset) } }
    func advance(_ seconds: TimeInterval) { lock.withLock { offset += seconds } }
    func reset() { lock.withLock { offset = 0 } }
}

func runReplayMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    let tStart = DispatchTime.now().uptimeNanoseconds
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let clock = ReplayVirtualClock(epoch: 1_798_761_600) // 2027-01-01T00:00:00Z, fixed
    let userMemory = UserMemory(
        sqliteURL: nil,
        hanziToCodes: mmapLexicon.buildSingleCharPhoneticMap(),
        nowProvider: { clock.now() }
    )
    let built = config.makeInputEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)
    let engine = built.engine
    let policy = ConservativeUserPolicy(pageSize: 7, maxPages: 3, decodeLimit: 210)
    let replaySettings = AppSettingsSnapshot(
        enableFrictionLogging: false,
        enableEmojiSuggestions: false
    )
    let sessionHost = InputSessionHost(
        settings: replaySettings,
        engineProvider: { engine },
        workspaceCollidingProvider: { config.workspaceCollidingTokens },
        onCommittedWorkspaceText: { text in engine.observeTopicText(text) },
        frictionLogger: nil,
        usageDailyLogger: nil,
        nowProvider: { clock.now().timeIntervalSinceReferenceDate },
        synchronousReplayMode: true
    )
    let simulator = ConservativeUserSimulator(sessionHost: sessionHost, policy: policy)
    simulator.afterClause = { clock.advance(3.0) }

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let decoder = JSONDecoder()
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]

    var outputLines: [String] = []
    var documents = 0
    var clauses = 0
    var targetChars = 0
    var extraActions = 0
    var outcomeCounts: [String: Int] = [:]
    var wordFallbackClauses = 0
    var cnTargets = 0
    var cnHijack = 0
    var decodes = 0
    var decodeSamples: [Double] = []

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let doc = try decoder.decode(ReplayDocumentInput.self, from: data)
        guard !doc.clauses.isEmpty else { continue }

        // Fresh, deterministic memory state per document.
        userMemory.clearAll()
        clock.reset()
        let appPrior = parseAppPrior(doc.app_prior)
        let preceding = doc.preceding_context ?? ""
        if let topics = doc.setup?.topic_history {
            for topic in topics { userMemory.observeTopicText(topic) }
        }
        if let prior = doc.setup?.prior_user_selection {
            userMemory.recordSelectionWithFeedback(
                rawCode: prior.raw_code,
                chosenText: prior.chosen,
                skippedTopTexts: prior.skipped ?? [],
                precedingText: preceding,
                appPrior: appPrior
            )
        }
        clock.advance(3.0)

        let baseContext = TypingContext(
            precedingText: preceding,
            appPrior: appPrior,
            workspaceCollidingTokens: config.workspaceCollidingTokens
        )
        let inputs = doc.clauses.map {
            ReplayClauseInput(
                expected: $0.expected,
                rawCode: $0.raw_code,
                segments: $0.segments,
                accept: $0.accept ?? []
            )
        }
        let results = simulator.replayDocument(inputs, baseContext: baseContext)

        documents += 1
        for (idx, r) in results.enumerated() {
            let clauseDoc = doc.clauses[idx]
            let isCnTarget = !containsASCIILetter(r.expected)
            let top1 = r.initialFirstPage.first ?? ""
            let isHijack = isCnTarget && containsASCIILetter(top1)
            var acceptedSet: Set<String> = [r.expected]
            if let extraAccept = clauseDoc.accept {
                acceptedSet.formUnion(extraAccept)
            }
            let isTop1Exact = acceptedSet.contains(top1)
            clauses += 1
            targetChars += r.targetChars
            extraActions += r.extraActions
            outcomeCounts[r.outcome.rawValue, default: 0] += 1
            if r.wordFallbackCount > 0 { wordFallbackClauses += 1 }
            if isCnTarget { cnTargets += 1 }
            if isHijack { cnHijack += 1 }
            decodes += r.decodes
            decodeSamples.append(r.decodes > 0 ? r.decodeMs / Double(r.decodes) : 0)

            if opts.outputPath != nil {
                let row = ReplayClauseOutputRow(
                    doc_id: doc.doc_id,
                    clause_index: idx,
                    slice: doc.slice ?? "",
                    category: clauseDoc.category ?? "uncategorized",
                    expected: opts.sealed ? nil : r.expected,
                    code_length: r.codeLength,
                    target_chars: r.targetChars,
                    actions: r.actions,
                    ideal_actions: r.idealActions,
                    extra_actions: r.extraActions,
                    outcome: r.outcome.rawValue,
                    steps: r.steps.count,
                    max_page: r.steps.map(\.page).max() ?? 0,
                    unreachable_code_length: r.unreachableCodeLength,
                    normalization_fixes: r.normalizationFixes,
                    word_fallback_count: r.wordFallbackCount,
                    initial_top1_exact: isTop1Exact,
                    cn_target: isCnTarget,
                    cn_hijack_fp: isHijack,
                    decodes: r.decodes,
                    decode_ms: roundTo(r.decodeMs, decimals: 3),
                    initial_first_page: opts.sealed ? nil : r.initialFirstPage,
                    step_trace: opts.sealed ? nil : r.steps
                )
                let encoded = try encoder.encode(row)
                outputLines.append(String(decoding: encoded, as: UTF8.self))
            }
        }
    }

    if let outPath = opts.outputPath {
        let content = outputLines.isEmpty ? "" : outputLines.joined(separator: "\n") + "\n"
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let wall = Double(DispatchTime.now().uptimeNanoseconds &- tStart) / 1_000_000_000.0
    let eaPer100 = targetChars > 0 ? 100.0 * Double(extraActions) / Double(targetChars) : 0.0
    let sortedDecode = decodeSamples.sorted()
    fputs(
        String(
            format: "[MixedBenchCLI] Replay (%d docs, %d clauses) | EA/100c: %.3f | CN-hijack: %d/%d | decodes: %d | wall: %.1fs\n",
            documents, clauses, eaPer100, cnHijack, cnTargets, decodes, wall
        ),
        stderr
    )
    for key in outcomeCounts.keys.sorted() {
        fputs("  - \(key): \(outcomeCounts[key]!)\n", stderr)
    }

    if let summaryPath = opts.summaryJSONPath {
        let summary = ReplayModeSummary(
            mode: "replay",
            documents: documents,
            clauses: clauses,
            target_chars: targetChars,
            extra_actions: extraActions,
            ea_per_100c: roundTo(eaPer100, decimals: 6),
            outcome_counts: outcomeCounts,
            word_fallback_clauses: wordFallbackClauses,
            cn_targets: cnTargets,
            cn_hijack_fp: cnHijack,
            decodes: decodes,
            decode_p50_ms: roundTo(percentile(sortedDecode, 0.50), decimals: 3),
            decode_p95_ms: roundTo(percentile(sortedDecode, 0.95), decimals: 3),
            wall_seconds: roundTo(wall, decimals: 2),
            policy_page_size: policy.pageSize,
            policy_max_pages: policy.maxPages,
            diagnostics: config.makeDiagnostics(neural: built.neural)
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
