import Foundation

/// Deterministic conservative-user policy for offline evaluation (`docs/EVALUATION_DESIGN.md` §3).
public struct ConservativeUserPolicy: Sendable, Equatable {
    /// Candidates visible per page (matches the 7-slot candidate window page).
    public var pageSize: Int
    /// Pages the user is willing to inspect (page 1 + `maxPages - 1` flips).
    public var maxPages: Int
    /// Decode limit, identical to `InputSessionHost` panel decodes.
    public var decodeLimit: Int

    public init(pageSize: Int = 7, maxPages: Int = 3, decodeLimit: Int = 210) {
        self.pageSize = max(1, pageSize)
        self.maxPages = max(1, maxPages)
        self.decodeLimit = max(self.pageSize * self.maxPages, decodeLimit)
    }
}

public struct ReplayClauseInput: Sendable, Equatable {
    public let expected: String
    public let rawCode: String
    /// Additional acceptable committed texts (the user accepts any of them as correct).
    public let accept: [String]

    public init(expected: String, rawCode: String, accept: [String] = []) {
        self.expected = expected
        self.rawCode = rawCode
        self.accept = accept
    }
}

public enum ReplayClauseOutcome: String, Sendable, Codable, Equatable {
    /// Whole clause committed with Space on the first decode.
    case oneShotTop1 = "one_shot_top1"
    /// Whole clause committed from page 1 at rank 2-`pageSize`.
    case oneShotFirstPage = "one_shot_first_page"
    /// Assembled from several correct-prefix selections, all on page 1.
    case prefixSteps = "prefix_steps"
    /// At least one selection required flipping pages.
    case paged
    /// No acceptable full or prefix candidate within `maxPages`; the remainder is retyped elsewhere.
    case unreachable
}

public struct ReplayStep: Sendable, Codable, Equatable {
    /// 0-based rank in the decoded candidate list.
    public let rank: Int
    /// 0-based page index (`rank / pageSize`).
    public let page: Int
    public let consumedCodeLength: Int
    public let text: String
    public let committedClause: Bool
}

public struct ReplayClauseResult: Sendable, Codable, Equatable {
    public let expected: String
    public let codeLength: Int
    public let targetChars: Int
    public let actions: Int
    public let idealActions: Int
    public let extraActions: Int
    public let outcome: ReplayClauseOutcome
    public let steps: [ReplayStep]
    /// First page of the initial whole-code decode (diagnostics only).
    public let initialFirstPage: [String]
    public let decodes: Int
    public let decodeMs: Double
    /// Text inserted into the document (formatted for commit); equals the target modulo spacing.
    public let committedOutput: String
    /// Code keys left when the clause became unreachable (`0` otherwise).
    public let unreachableCodeLength: Int
    /// Selections that matched only after case-folding / whitespace removal (each costs one extra action).
    public let normalizationFixes: Int
}

/// Offline replay of a conservative user that never commits wrong text.
///
/// Per clause: type the full code; scan page 1 for an acceptable whole-clause candidate (Space for rank 1,
/// otherwise digit), else take the longest acceptable prefix candidate on page 1 and continue with the
/// remainder; only when page 1 has neither, flip up to `maxPages - 1` pages; otherwise the remainder is
/// unreachable. Decode inputs, partial locking, commit formatting and `UserMemory` feedback mirror
/// `InputSessionHost` (`buildDecodeInputsLocked`, `selectCandidateLocked`, `finalizeCommitResultLocked`),
/// but decodes run synchronously so results never depend on wall-clock budgets.
///
/// Action cost model: each code key = 1; Space on rank 1 = 1; any other selection = 2 (scan + digit);
/// each page flip = 1; a casing / spacing-only match costs 1 extra (fix-up); an unreachable remainder costs
/// `2 * remainingKeys + 1` (delete + retype + commit). `idealActions = codeLength + 1`.
public final class ConservativeUserSimulator {
    public let engine: any InputEngine
    public let formatter: MixedTextFormatter
    public let policy: ConservativeUserPolicy
    /// Invoked after every clause (e.g. to advance a virtual `UserMemory` clock deterministically).
    public var afterClause: (() -> Void)?

    public init(engine: any InputEngine, formatter: MixedTextFormatter = MixedTextFormatter(), policy: ConservativeUserPolicy = ConservativeUserPolicy()) {
        self.engine = engine
        self.formatter = formatter
        self.policy = policy
    }

    /// Replay a document clause by clause; the preceding context grows with each committed output.
    public func replayDocument(_ clauses: [ReplayClauseInput], baseContext: TypingContext) -> [ReplayClauseResult] {
        var context = baseContext
        var pendingEnglishAutoSpace = false
        var results: [ReplayClauseResult] = []
        results.reserveCapacity(clauses.count)
        for clause in clauses {
            let (result, nextAutoSpace) = replayClause(clause, context: context, pendingEnglishAutoSpace: pendingEnglishAutoSpace)
            results.append(result)
            context = context.appendingPrecedingText(result.committedOutput)
            pendingEnglishAutoSpace = nextAutoSpace
            afterClause?()
        }
        return results
    }

    private struct Choice {
        let index: Int
        let page: Int
        let needsNormalizationFix: Bool
    }

    enum MatchKind { case exact, loose, none }

    /// Exact matching plus a loose form (case-folded, whitespace-free) for casing / spacing-only differences,
    /// which the user fixes with one extra action instead of treating the clause as unreachable.
    struct MatchTargets {
        let exact: [String]
        let exactSet: Set<String>
        let loose: [String]
        let looseSet: Set<String>

        init(accepted: [String]) {
            exact = accepted
            exactSet = Set(accepted)
            loose = accepted.map(Self.looseForm)
            looseSet = Set(loose)
        }

        static func looseForm(_ s: String) -> String {
            String(s.lowercased().filter { !$0.isWhitespace })
        }

        func matchWhole(_ text: String) -> MatchKind {
            if exactSet.contains(text) { return .exact }
            return looseSet.contains(Self.looseForm(text)) ? .loose : .none
        }

        func matchPrefix(_ locked: String) -> MatchKind {
            if exact.contains(where: { $0.hasPrefix(locked) }) { return .exact }
            let l = Self.looseForm(locked)
            return loose.contains(where: { $0.hasPrefix(l) }) ? .loose : .none
        }
    }

    public func replayClause(
        _ clause: ReplayClauseInput,
        context: TypingContext,
        pendingEnglishAutoSpace: Bool
    ) -> (result: ReplayClauseResult, pendingEnglishAutoSpace: Bool) {
        let accepted = [clause.expected] + clause.accept.filter { $0 != clause.expected }
        let targets = MatchTargets(accepted: accepted)
        let code = clause.rawCode

        var session = CompositionSession()
        for ch in code { session.append(ch) }

        var actions = code.count
        var steps: [ReplayStep] = []
        var initialFirstPage: [String] = []
        var decodes = 0
        var decodeNs: UInt64 = 0
        var pendingPartialSkipped: [String: [String]] = [:]
        var finalStepSkipped: [String] = []
        var finalStepRawCode = ""
        var finalStepText = ""
        var commitResult: CompositionCommitResult?
        var unreachableKeys = 0
        var normalizationFixes = 0

        let maxSteps = code.count + 2
        while session.isComposing, steps.count < maxSteps {
            let remaining = session.remainingRawCode
            let stepContext = context.appendingPrecedingText(session.lockedText(formatter: formatter))
            let t0 = DispatchTime.now().uptimeNanoseconds
            let candidates = engine.decode(rawCode: remaining, context: stepContext, limit: policy.decodeLimit, includePrefixes: true)
            decodeNs &+= DispatchTime.now().uptimeNanoseconds &- t0
            decodes += 1
            if steps.isEmpty {
                initialFirstPage = candidates.prefix(policy.pageSize).map(\.text)
            }

            guard let choice = findChoice(in: candidates, session: session, targets: targets) else {
                unreachableKeys = remaining.count
                actions += 2 * remaining.count + 1
                break
            }

            actions += choice.page + ((choice.page == 0 && choice.index == 0) ? 1 : 2)
            if choice.needsNormalizationFix {
                normalizationFixes += 1
                actions += 1
            }
            let chosen = candidates[choice.index]
            let skipped = chosen.isEmoji
                ? []
                : InputSessionHost.skippedSameSpanTexts(in: candidates, before: choice.index, consumedCodeLength: chosen.consumedCodeLength)
            let consumedLen = max(1, min(chosen.consumedCodeLength, remaining.count))
            let stepRawCode = String(remaining.prefix(consumedLen)).lowercased()
            let isUnmodifiedTop1SpinePrefix = chosen.isPartial && (
                candidates.first.map { !$0.isPartial && !$0.isEmoji && $0.text.hasPrefix(chosen.text) } ?? false
            )

            switch session.select(candidate: chosen, isExplicitChoice: !isUnmodifiedTop1SpinePrefix, formatter: formatter) {
            case .partialLocked:
                if !chosen.isEmoji, !skipped.isEmpty {
                    pendingPartialSkipped[Self.feedbackKey(stepRawCode, chosen.text)] = skipped
                }
                steps.append(ReplayStep(rank: choice.index, page: choice.page, consumedCodeLength: consumedLen, text: chosen.text, committedClause: false))
            case .committed(let result):
                commitResult = result
                finalStepSkipped = skipped
                finalStepRawCode = stepRawCode
                finalStepText = chosen.text
                steps.append(ReplayStep(rank: choice.index, page: choice.page, consumedCodeLength: consumedLen, text: chosen.text, committedClause: true))
            }
        }

        // A clause that neither committed nor hit the unreachable branch (step cap) is unreachable too.
        if commitResult == nil, unreachableKeys == 0 {
            unreachableKeys = max(1, session.remainingRawCode.count)
            actions += 2 * unreachableKeys + 1
        }

        let committedText: String
        let nextAutoSpace: Bool
        if let result = commitResult {
            // A casing / spacing fix leaves the target text in the document.
            committedText = normalizationFixes > 0 ? clause.expected : result.text
            recordLearning(
                result,
                context: context,
                pendingPartialSkipped: pendingPartialSkipped,
                finalStepSkipped: finalStepSkipped,
                finalStepRawCode: finalStepRawCode,
                finalStepText: finalStepText
            )
            nextAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(result.text)
        } else {
            // The conservative user finishes the clause some other way; the document still contains the target.
            committedText = clause.expected
            nextAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(clause.expected)
        }
        let committedOutput = formatter.formatForCommit(
            candidateText: committedText,
            precedingText: context.precedingText,
            pendingEnglishAutoSpace: pendingEnglishAutoSpace
        )
        engine.observeTopicText(committedOutput)

        let ideal = code.count + 1
        let outcome: ReplayClauseOutcome
        if commitResult == nil {
            outcome = .unreachable
        } else if steps.contains(where: { $0.page > 0 }) {
            outcome = .paged
        } else if steps.count == 1 {
            outcome = steps[0].rank == 0 ? .oneShotTop1 : .oneShotFirstPage
        } else {
            outcome = .prefixSteps
        }

        let result = ReplayClauseResult(
            expected: clause.expected,
            codeLength: code.count,
            targetChars: clause.expected.count,
            actions: actions,
            idealActions: ideal,
            extraActions: actions - ideal,
            outcome: outcome,
            steps: steps,
            initialFirstPage: initialFirstPage,
            decodes: decodes,
            decodeMs: Double(decodeNs) / 1_000_000.0,
            committedOutput: committedOutput,
            unreachableCodeLength: commitResult == nil ? unreachableKeys : 0,
            normalizationFixes: normalizationFixes
        )
        return (result, nextAutoSpace)
    }

    /// Scan pages in order; on the first page holding any acceptable option, prefer an exact whole-clause
    /// match, then a casing/spacing-only whole-clause match, then the longest acceptable prefix (exact
    /// prefixes win ties); lowest rank breaks remaining ties.
    private func findChoice(
        in candidates: [Candidate],
        session: CompositionSession,
        targets: MatchTargets
    ) -> Choice? {
        for page in 0..<policy.maxPages {
            let start = page * policy.pageSize
            guard start < candidates.count else { return nil }
            let end = min(start + policy.pageSize, candidates.count)
            var looseWhole: Int?
            var bestPartial: (index: Int, consumed: Int, loose: Bool)?
            for i in start..<end {
                let cand = candidates[i]
                if cand.isEmoji { continue }
                var trial = session
                switch trial.select(candidate: cand, formatter: formatter) {
                case .committed(let result):
                    switch targets.matchWhole(result.text) {
                    case .exact: return Choice(index: i, page: page, needsNormalizationFix: false)
                    case .loose: if looseWhole == nil { looseWhole = i }
                    case .none: break
                    }
                case .partialLocked(let lockedText, _):
                    guard !lockedText.isEmpty else { continue }
                    let kind = targets.matchPrefix(lockedText)
                    guard kind != .none else { continue }
                    let isLoose = (kind == .loose)
                    if let cur = bestPartial {
                        let better = cand.consumedCodeLength > cur.consumed
                            || (cand.consumedCodeLength == cur.consumed && cur.loose && !isLoose)
                        if better { bestPartial = (i, cand.consumedCodeLength, isLoose) }
                    } else {
                        bestPartial = (i, cand.consumedCodeLength, isLoose)
                    }
                }
            }
            if let i = looseWhole {
                return Choice(index: i, page: page, needsNormalizationFix: true)
            }
            if let partial = bestPartial {
                return Choice(index: partial.index, page: page, needsNormalizationFix: partial.loose)
            }
        }
        return nil
    }

    private func recordLearning(
        _ result: CompositionCommitResult,
        context: TypingContext,
        pendingPartialSkipped: [String: [String]],
        finalStepSkipped: [String],
        finalStepRawCode: String,
        finalStepText: String
    ) {
        for (idx, learned) in result.learnedSelections.enumerated() {
            var skipped = pendingPartialSkipped[Self.feedbackKey(learned.rawCode, learned.text)] ?? []
            let canApplyFinalStepSkipped = (!result.wasIncremental && idx == 0)
                || (learned.rawCode == finalStepRawCode && learned.text == finalStepText)
            if skipped.isEmpty, !finalStepSkipped.isEmpty, canApplyFinalStepSkipped {
                skipped = finalStepSkipped
            }
            engine.recordSelectionWithFeedback(
                rawCode: learned.rawCode,
                chosenText: learned.text,
                skippedTopTexts: skipped,
                precedingText: context.precedingText,
                appPrior: context.appPrior
            )
        }
    }

    private static func feedbackKey(_ rawCode: String, _ text: String) -> String {
        "\(rawCode)\u{0}\(text)"
    }
}
