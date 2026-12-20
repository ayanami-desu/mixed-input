import Foundation

/// Per-case static KSPC and user action-cost simulation result.
public struct ActionCostMetrics: Sendable, Equatable {
    public let keystrokes: Int
    public let prefixReach7: Bool?
    public let firstPageHit: Bool
    public let reachableAt1: Bool
    public let reachableAt2: Bool
    public let reachableAt3: Bool
    public let extraActions: Int
    public let catastrophicError: Bool

    public init(
        keystrokes: Int,
        prefixReach7: Bool?,
        firstPageHit: Bool,
        reachableAt1: Bool,
        reachableAt2: Bool,
        reachableAt3: Bool,
        extraActions: Int,
        catastrophicError: Bool
    ) {
        self.keystrokes = keystrokes
        self.prefixReach7 = prefixReach7
        self.firstPageHit = firstPageHit
        self.reachableAt1 = reachableAt1
        self.reachableAt2 = reachableAt2
        self.reachableAt3 = reachableAt3
        self.extraActions = extraActions
        self.catastrophicError = catastrophicError
    }
}

/// Pure static action-cost and KSPC simulator shared between `MixedBenchCLI` and `MixedCoreTests`.
public enum StaticActionCostSimulator {
    /// Default candidate panel page size (7 items per page).
    public static let defaultPageSize = 7

    /// Schema version for static KSPC and action-cost metrics in archived summaries.
    /// v2 fixes off-page selection keystrokes (`1 + rank / pageSize`), defines `reachableAt1/2/3`
    /// strictly by total selection action count (`1`, `<= 2`, `<= 3`), and uses a clear-and-retype
    /// fallback cost model (`rawCode.count + 1 + 3 * cjkChars + asciiChars`).
    public static let metricSchemaVersion = 2

    /// Number of selection keystrokes required to pick a candidate at 0-based `rank`:
    /// `rank / pageSize` page turns plus 1 selection key (Space or digit).
    public static func selectionKeystrokes(forRank rank: Int, pageSize: Int = defaultPageSize) -> Int {
        precondition(pageSize > 0, "pageSize must be positive")
        let clampedRank = max(0, rank)
        return 1 + (clampedRank / pageSize)
    }

    /// Action-budget reachability flags strictly defined by total selection action count
    /// (`1`, `<= 2`, and `<= 3` selection actions) when the target is reached.
    public static func reachability(reached: Bool, selectionActions: Int) -> (at1: Bool, at2: Bool, at3: Bool) {
        guard reached, selectionActions > 0 else {
            return (false, false, false)
        }
        return (
            at1: selectionActions <= 1,
            at2: selectionActions <= 2,
            at3: selectionActions <= 3
        )
    }

    /// Clear-and-retype keystroke cost when neither exact selection nor greedy prefix recovery succeeds:
    /// `rawCode.count` (already typed) + `1` (Escape to clear buffer) + per-character retype cost
    /// (`3` keys per CJK character: 2 Shuangpin keys + 1 selection key; `1` key per ASCII/other character).
    public static func unrecoveredFallbackKeystrokes(rawCode: String, expected: String) -> Int {
        let bufferClearKeys = 1
        var retypeKeys = 0
        for ch in expected {
            if MixedTextFormatter.isCJK(ch) {
                retypeKeys += 3
            } else {
                retypeKeys += 1
            }
        }
        return rawCode.count + bufferClearKeys + retypeKeys
    }

    /// Simulates static KSPC and user action cost for one test case using an `InputEngine`.
    public static func simulate(
        rawCode: String,
        expected: String,
        context: TypingContext,
        engine: any InputEngine,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        pageSize: Int = defaultPageSize
    ) -> ActionCostMetrics {
        simulate(
            rawCode: rawCode,
            expected: expected,
            context: context,
            formatter: formatter,
            pageSize: pageSize
        ) { code, ctx, limit in
            engine.decode(rawCode: code, context: ctx, limit: limit, includePrefixes: true)
        }
    }

    /// Pure closure-backed simulator for deterministic unit testing of every branch.
    public static func simulate(
        rawCode: String,
        expected: String,
        context: TypingContext = TypingContext(),
        formatter: MixedTextFormatter = MixedTextFormatter(),
        pageSize: Int = defaultPageSize,
        decodeCandidates: (_ rawCode: String, _ context: TypingContext, _ limit: Int) -> [Candidate]
    ) -> ActionCostMetrics {
        precondition(pageSize > 0, "pageSize must be positive")
        let cands63 = decodeCandidates(rawCode, context, 63)
        let panelExactRank = cands63.firstIndex(where: { !$0.isPartial && $0.text == expected })
        let firstPageHit = panelExactRank.map { $0 < pageSize } ?? false

        var prefixRecoverable7 = firstPageHit
        if !prefixRecoverable7 {
            for cand in cands63.prefix(pageSize) {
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

        if let exactIdx = panelExactRank {
            let selKeys = selectionKeystrokes(forRank: exactIdx, pageSize: pageSize)
            let extra = (exactIdx == 0) ? 0 : selKeys
            let reach = reachability(reached: true, selectionActions: selKeys)
            return ActionCostMetrics(
                keystrokes: rawCode.count + selKeys,
                prefixReach7: prefixReach7,
                firstPageHit: firstPageHit,
                reachableAt1: reach.at1,
                reachableAt2: reach.at2,
                reachableAt3: reach.at3,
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
                : decodeCandidates(session.remainingRawCode, stepCtx, 63)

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
                selectionKeys += selectionKeystrokes(forRank: hit.rank, pageSize: pageSize)
                session = hit.session
                reachedFull = true
                break
            } else if let part = bestPartial {
                selectionKeys += selectionKeystrokes(forRank: part.rank, pageSize: pageSize)
                session = part.session
            } else {
                break
            }
        }

        let keystrokes = reachedFull
            ? (rawCode.count + selectionKeys)
            : unrecoveredFallbackKeystrokes(rawCode: rawCode, expected: expected)
        let extraActions = reachedFull ? max(2, selectionKeys) : max(4, expected.count)
        let reach = reachability(reached: reachedFull, selectionActions: selectionKeys)
        return ActionCostMetrics(
            keystrokes: keystrokes,
            prefixReach7: prefixReach7,
            firstPageHit: firstPageHit,
            reachableAt1: reach.at1,
            reachableAt2: reach.at2,
            reachableAt3: reach.at3,
            extraActions: extraActions,
            catastrophicError: catastrophicError
        )
    }
}
