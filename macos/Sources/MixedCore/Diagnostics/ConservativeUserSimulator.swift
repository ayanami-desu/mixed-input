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
    /// Gold word/token segmentation aligned with `rawCode` for word-by-word fallback (`docs/EVALUATION_DESIGN.md` §3.1).
    public let segments: [String]?
    /// Additional acceptable committed texts (the user accepts any of them as correct).
    public let accept: [String]

    public init(expected: String, rawCode: String, segments: [String]? = nil, accept: [String] = []) {
        self.expected = expected
        self.rawCode = rawCode
        self.segments = segments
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
    /// At least one selection required flipping pages (single-word or legacy unsegmented clauses).
    case paged
    /// Whole-clause and prefix scans failed on page 1; completed via segment-by-segment fallback.
    case wordFallback = "word_fallback"
    /// No acceptable candidate found (whole remainder if unsegmented, or >= 1 unreachable word in fallback).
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
    /// Code keys left when the clause or fallback word(s) became unreachable (`0` otherwise).
    public let unreachableCodeLength: Int
    /// Total casing-run and whitespace fix-up actions applied on loose matches.
    public let normalizationFixes: Int
    /// Number of times word-by-word fallback was triggered on this clause (`0` or `1`).
    public let wordFallbackCount: Int

    public init(
        expected: String,
        codeLength: Int,
        targetChars: Int,
        actions: Int,
        idealActions: Int,
        extraActions: Int,
        outcome: ReplayClauseOutcome,
        steps: [ReplayStep],
        initialFirstPage: [String],
        decodes: Int,
        decodeMs: Double,
        committedOutput: String,
        unreachableCodeLength: Int,
        normalizationFixes: Int,
        wordFallbackCount: Int = 0
    ) {
        self.expected = expected
        self.codeLength = codeLength
        self.targetChars = targetChars
        self.actions = actions
        self.idealActions = idealActions
        self.extraActions = extraActions
        self.outcome = outcome
        self.steps = steps
        self.initialFirstPage = initialFirstPage
        self.decodes = decodes
        self.decodeMs = decodeMs
        self.committedOutput = committedOutput
        self.unreachableCodeLength = unreachableCodeLength
        self.normalizationFixes = normalizationFixes
        self.wordFallbackCount = wordFallbackCount
    }
}

/// Offline replay of a conservative user that never commits wrong text.
///
/// Drives the real `InputSessionHost` state machine in deterministic synchronous replay mode
/// (`replayBeginComposition`, `replayPreviewCandidate`, `replaySelectCandidate`, `replayCancelComposition`,
/// `replayCommitExternalText`) so decode inputs, partial locking, commit formatting, and `UserMemory`
/// learning feedback share a single source of truth with online `MixedInputEngine.xpc`.
///
/// Per clause (`docs/EVALUATION_DESIGN.md` §3.1):
/// 1. Type the full code; scan page 1 for an acceptable whole-clause candidate (Space for rank 1,
///    otherwise digit).
/// 2. Else take the longest acceptable prefix candidate on page 1 and continue with the remainder.
/// 3. If page 1 has neither and gold `segments` (>= 2) are provided, delete the remaining code and
///    retype each remaining segment word-by-word (scanning up to `policy.maxPages`, i.e., page 1 + 2 flips).
///    If a word still misses, charge a fixed penalty equal to that word's code length and continue.
/// 4. If `segments` is omitted/empty (legacy fixture), safely fall back to scanning up to `policy.maxPages`
///    and charging `2 * remainingKeys + 1` if still unreachable.
public final class ConservativeUserSimulator {
    public let sessionHost: InputSessionHost
    public let policy: ConservativeUserPolicy
    /// Invoked after every clause (e.g. to advance a virtual `UserMemory` clock deterministically).
    public var afterClause: (() -> Void)?
    private var nextSessionSequence: UInt64 = 0

    public init(sessionHost: InputSessionHost, policy: ConservativeUserPolicy = ConservativeUserPolicy()) {
        self.sessionHost = sessionHost
        self.policy = policy
    }

    /// Convenience initializer wrapping `engine` in a deterministic synchronous-replay `InputSessionHost`.
    public convenience init(
        engine: any InputEngine,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        policy: ConservativeUserPolicy = ConservativeUserPolicy(),
        nowProvider: @escaping @Sendable () -> TimeInterval = { 0 }
    ) {
        let settings = AppSettingsSnapshot(
            enablePanguSpacing: formatter.settings.enablePanguSpacing,
            enableSmartAutoSpace: formatter.settings.enableSmartAutoSpace,
            enableContextPunctuation: formatter.settings.enableContextPunctuation,
            enableFuzzyTyping: true,
            enableFrictionLogging: false,
            enableEmojiSuggestions: false
        )
        let host = InputSessionHost(
            settings: settings,
            engineProvider: { engine },
            onCommittedWorkspaceText: { text in engine.observeTopicText(text) },
            frictionLogger: nil,
            usageDailyLogger: nil,
            nowProvider: nowProvider,
            synchronousReplayMode: true
        )
        self.init(sessionHost: host, policy: policy)
    }

    private func makeSessionID() -> String {
        nextSessionSequence &+= 1
        return "replay-session-\(nextSessionSequence)"
    }

    /// Replay a document clause by clause inside an isolated `InputSessionHost` session;
    /// the preceding context grows with each committed output.
    public func replayDocument(_ clauses: [ReplayClauseInput], baseContext: TypingContext) -> [ReplayClauseResult] {
        let sessionID = makeSessionID()
        sessionHost.notifyLifecycle(SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: 1))
        defer {
            sessionHost.notifyLifecycle(SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: 1))
        }

        var context = baseContext
        var results: [ReplayClauseResult] = []
        results.reserveCapacity(clauses.count)
        for clause in clauses {
            let pendingAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
            let (result, nextAutoSpace) = replayClauseInternal(
                clause,
                sessionID: sessionID,
                context: context,
                pendingEnglishAutoSpace: pendingAutoSpace
            )
            results.append(result)
            context = context.appendingPrecedingText(result.committedOutput)
            sessionHost.replaySetPendingEnglishAutoSpace(sessionID: sessionID, value: nextAutoSpace)
            afterClause?()
        }
        return results
    }

    private struct Choice {
        let index: Int
        let page: Int
        let totalFixCost: Int
    }

    enum MatchKind: Equatable {
        case exact
        case loose(cost: Int)
        case none

        var isLoose: Bool {
            if case .loose = self { return true }
            return false
        }

        var fixCost: Int {
            switch self {
            case .exact: return 0
            case .loose(let cost): return cost
            case .none: return Int.max
            }
        }
    }

    /// Exact matching plus proportional loose-match cost (actual case-difference runs + whitespace edits).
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
            let l = Self.looseForm(text)
            guard looseSet.contains(l) else { return .none }
            var bestCost = Int.max
            for (idx, target) in exact.enumerated() where loose[idx] == l {
                bestCost = min(bestCost, ConservativeUserSimulator.normalizationFixCost(candidate: text, target: target))
            }
            return .loose(cost: max(1, bestCost == Int.max ? 1 : bestCost))
        }

        func matchPrefix(_ locked: String) -> MatchKind {
            if exact.contains(where: { $0.hasPrefix(locked) }) { return .exact }
            let l = Self.looseForm(locked)
            guard !l.isEmpty else { return .none }
            var bestCost = Int.max
            for (idx, target) in exact.enumerated() where loose[idx].hasPrefix(l) {
                let targetPrefix = Self.prefixMatchingNonWhitespaceCount(of: target, count: l.count)
                bestCost = min(bestCost, ConservativeUserSimulator.normalizationFixCost(candidate: locked, target: targetPrefix))
            }
            return bestCost == Int.max ? .none : .loose(cost: max(1, bestCost))
        }

        private static func prefixMatchingNonWhitespaceCount(of target: String, count: Int) -> String {
            guard count > 0 else { return "" }
            var seen = 0
            var endIdx = target.startIndex
            while endIdx < target.endIndex {
                let ch = target[endIdx]
                if !ch.isWhitespace {
                    seen += 1
                }
                endIdx = target.index(after: endIdx)
                if seen >= count {
                    break
                }
            }
            return String(target[..<endIdx])
        }
    }

    /// Count actual case-difference runs plus whitespace insertions/deletions between `candidate`
    /// and `target` (when both share the same case-folded, whitespace-stripped form).
    public static func normalizationFixCost(candidate: String, target: String) -> Int {
        if candidate == target { return 0 }
        let candChars = Array(candidate)
        let targChars = Array(target)

        func splitNonWSAndGaps(_ chars: [Character]) -> (nonWS: [Character], gaps: [Bool]) {
            var nonWS: [Character] = []
            nonWS.reserveCapacity(chars.count)
            var gaps: [Bool] = []
            gaps.reserveCapacity(chars.count + 1)
            var sawWS = false
            for ch in chars {
                if ch.isWhitespace {
                    sawWS = true
                } else {
                    gaps.append(sawWS)
                    nonWS.append(ch)
                    sawWS = false
                }
            }
            gaps.append(sawWS)
            return (nonWS, gaps)
        }

        let (cNonWS, cGaps) = splitNonWSAndGaps(candChars)
        let (tNonWS, tGaps) = splitNonWSAndGaps(targChars)
        guard cNonWS.count == tNonWS.count else {
            return max(1, abs(candChars.count - targChars.count))
        }

        var caseDiffRuns = 0
        var inCaseDiff = false
        for i in 0..<cNonWS.count {
            if cNonWS[i] != tNonWS[i] {
                if !inCaseDiff {
                    caseDiffRuns += 1
                    inCaseDiff = true
                }
            } else {
                inCaseDiff = false
            }
        }

        var spaceDiffs = 0
        for i in 0..<cGaps.count {
            if cGaps[i] != tGaps[i] {
                spaceDiffs += 1
            }
        }

        return max(1, caseDiffRuns + spaceDiffs)
    }

    /// Deterministically align `segments` to contiguous slices of `rawCode`.
    static func alignSegmentsToRawCode(segments: [String], rawCode: String) -> [(segment: String, rawCode: String)] {
        guard !segments.isEmpty else { return [] }
        let codeChars = Array(rawCode)
        var pos = 0
        var aligned: [(segment: String, rawCode: String)] = []
        aligned.reserveCapacity(segments.count)

        for (segIdx, seg) in segments.enumerated() {
            let startPos = pos
            if segIdx == segments.count - 1 {
                pos = codeChars.count
            } else {
                for ch in seg {
                    if ch.isWhitespace { continue }
                    if MixedTextFormatter.isCJK(ch) {
                        pos += min(2, codeChars.count - pos)
                    } else if ch.isASCII {
                        if pos < codeChars.count,
                           String(codeChars[pos]).lowercased() == String(ch).lowercased() {
                            pos += 1
                        }
                    }
                }
            }
            let slice = startPos < pos ? String(codeChars[startPos..<pos]) : ""
            aligned.append((segment: seg, rawCode: slice))
        }
        return aligned
    }

    private static func dropLeadingText(_ segment: String, consumedCodeKeys: Int) -> String {
        var remainingKeys = consumedCodeKeys
        var idx = segment.startIndex
        while idx < segment.endIndex && remainingKeys > 0 {
            let ch = segment[idx]
            if !ch.isWhitespace {
                remainingKeys -= MixedTextFormatter.isCJK(ch) ? 2 : 1
            }
            idx = segment.index(after: idx)
        }
        return String(segment[idx...])
    }

    private static func remainingAlignedSegments(
        from aligned: [(segment: String, rawCode: String)],
        afterConsuming consumedCodeLen: Int
    ) -> [(segment: String, rawCode: String)] {
        var skipped = 0
        var result: [(segment: String, rawCode: String)] = []
        for item in aligned {
            let len = item.rawCode.count
            if skipped + len <= consumedCodeLen {
                skipped += len
                continue
            }
            if skipped < consumedCodeLen {
                let dropKeys = consumedCodeLen - skipped
                let remCode = String(item.rawCode.dropFirst(dropKeys))
                let remText = dropLeadingText(item.segment, consumedCodeKeys: dropKeys)
                if !remCode.isEmpty {
                    result.append((segment: remText.isEmpty ? item.segment : remText, rawCode: remCode))
                }
                skipped = consumedCodeLen
            } else if !item.rawCode.isEmpty {
                result.append(item)
            }
        }
        return result
    }

    public func replayClause(
        _ clause: ReplayClauseInput,
        context: TypingContext,
        pendingEnglishAutoSpace: Bool
    ) -> (result: ReplayClauseResult, pendingEnglishAutoSpace: Bool) {
        let sessionID = makeSessionID()
        sessionHost.notifyLifecycle(SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: 1))
        defer {
            sessionHost.notifyLifecycle(SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: 1))
        }
        return replayClauseInternal(
            clause,
            sessionID: sessionID,
            context: context,
            pendingEnglishAutoSpace: pendingEnglishAutoSpace
        )
    }

    private func replayClauseInternal(
        _ clause: ReplayClauseInput,
        sessionID: String,
        context: TypingContext,
        pendingEnglishAutoSpace: Bool
    ) -> (result: ReplayClauseResult, pendingEnglishAutoSpace: Bool) {
        sessionHost.replaySetPendingEnglishAutoSpace(sessionID: sessionID, value: pendingEnglishAutoSpace)

        let accepted = [clause.expected] + clause.accept.filter { $0 != clause.expected }
        let targets = MatchTargets(accepted: accepted)
        let code = clause.rawCode
        let validSegments = (clause.segments ?? []).filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let canWordFallback = validSegments.count >= 2
        let wholePassMaxPages = canWordFallback ? 1 : policy.maxPages

        var actions = code.count
        var steps: [ReplayStep] = []
        var initialFirstPage: [String] = []
        var decodes = 0
        var decodeNs: UInt64 = 0
        var committedOutputFromHost: String?
        var nextAutoSpace = pendingEnglishAutoSpace
        var unreachableKeys = 0
        var normalizationFixes = 0
        var accumulatedNormFixes = 0
        var wordFallbackCount = 0

        let initialSnap = sessionHost.replayBeginComposition(
            sessionID: sessionID,
            rawCode: code,
            context: context,
            decodeLimit: policy.decodeLimit
        )
        decodeNs &+= initialSnap.decodeNs
        decodes += 1
        initialFirstPage = initialSnap.candidates.prefix(policy.pageSize).map(\.text)

        var currentCandidates = initialSnap.candidates
        var currentLockedText = initialSnap.lockedText
        var currentRemaining = initialSnap.remainingRawCode
        var isComposing = initialSnap.isComposing
        var needsWordFallback = false

        let maxSteps = code.count + 2
        while isComposing, steps.count < maxSteps {
            guard let choice = findChoice(
                in: currentCandidates,
                sessionID: sessionID,
                targets: targets,
                maxPages: wholePassMaxPages
            ) else {
                if canWordFallback {
                    needsWordFallback = true
                } else {
                    unreachableKeys = currentRemaining.count
                    actions += 2 * currentRemaining.count + 1
                    sessionHost.replayCancelComposition(sessionID: sessionID)
                }
                break
            }

            actions += choice.page + ((choice.page == 0 && choice.index == 0) ? 1 : 2)
            let incrementalFix = max(0, choice.totalFixCost - accumulatedNormFixes)
            if incrementalFix > 0 {
                normalizationFixes += incrementalFix
                actions += incrementalFix
                accumulatedNormFixes = max(accumulatedNormFixes, choice.totalFixCost)
            }

            let chosen = currentCandidates[choice.index]
            let consumedLen = max(1, min(chosen.consumedCodeLength, currentRemaining.count))
            let selSnap = sessionHost.replaySelectCandidate(
                sessionID: sessionID,
                at: choice.index,
                context: context,
                decodeLimit: policy.decodeLimit
            )
            if selSnap.didDecode {
                decodeNs &+= selSnap.decodeNs
                decodes += 1
            }
            steps.append(
                ReplayStep(
                    rank: choice.index,
                    page: choice.page,
                    consumedCodeLength: consumedLen,
                    text: chosen.text,
                    committedClause: selSnap.committed
                )
            )
            nextAutoSpace = selSnap.pendingEnglishAutoSpace
            if selSnap.committed {
                committedOutputFromHost = selSnap.committedOutput ?? ""
                isComposing = false
                currentRemaining = ""
            } else {
                currentCandidates = selSnap.nextCandidates
                currentLockedText = selSnap.lockedText
                currentRemaining = selSnap.remainingRawCode
                isComposing = !currentRemaining.isEmpty
            }
        }

        // Step 4 & 5: Word-by-word fallback when whole-clause & prefix scans fail on page 1.
        var fallbackCommittedOutput: String?
        if needsWordFallback {
            wordFallbackCount = 1
            // Delete remaining raw code before retyping word-by-word.
            actions += currentRemaining.count
            sessionHost.replayCancelComposition(sessionID: sessionID)

            let consumedSoFar = max(0, code.count - currentRemaining.count)
            let aligned = Self.alignSegmentsToRawCode(segments: validSegments, rawCode: code)
            let remSegments = Self.remainingAlignedSegments(from: aligned, afterConsuming: consumedSoFar)

            var runningOutput = ""
            var runningContext = context
            if !currentLockedText.isEmpty {
                let lockedFormatted = sessionHost.replayCommitExternalText(
                    sessionID: sessionID,
                    text: currentLockedText,
                    context: runningContext,
                    pendingEnglishAutoSpaceOverride: pendingEnglishAutoSpace,
                    notifyWorkspace: true
                )
                runningOutput += lockedFormatted
                runningContext = runningContext.appendingPrecedingText(lockedFormatted)
                nextAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
            }

            for (segIdx, item) in remSegments.enumerated() {
                let wordText = item.segment
                let wordCode = item.rawCode
                let isLastWord = (segIdx == remSegments.count - 1)
                let wordTargets = MatchTargets(accepted: [wordText])

                actions += wordCode.count
                let wordSnap = sessionHost.replayBeginComposition(
                    sessionID: sessionID,
                    rawCode: wordCode,
                    context: runningContext,
                    decodeLimit: policy.decodeLimit
                )
                decodeNs &+= wordSnap.decodeNs
                decodes += 1

                var wordCandidates = wordSnap.candidates
                var wordRemaining = wordSnap.remainingRawCode
                var wordComposing = wordSnap.isComposing
                var wordCommitted = false
                var wordCommittedText = ""
                var wordNormFixes = 0
                var wordAccumFix = 0
                var wordSteps = 0
                let wordMaxSteps = wordCode.count + 2

                while wordComposing, wordSteps < wordMaxSteps {
                    guard let choice = findChoice(
                        in: wordCandidates,
                        sessionID: sessionID,
                        targets: wordTargets,
                        maxPages: policy.maxPages
                    ) else {
                        break
                    }
                    actions += choice.page + ((choice.page == 0 && choice.index == 0) ? 1 : 2)
                    let incFix = max(0, choice.totalFixCost - wordAccumFix)
                    if incFix > 0 {
                        normalizationFixes += incFix
                        wordNormFixes += incFix
                        actions += incFix
                        wordAccumFix = max(wordAccumFix, choice.totalFixCost)
                    }

                    let chosen = wordCandidates[choice.index]
                    let consumedLen = max(1, min(chosen.consumedCodeLength, wordRemaining.count))
                    let selSnap = sessionHost.replaySelectCandidate(
                        sessionID: sessionID,
                        at: choice.index,
                        context: runningContext,
                        decodeLimit: policy.decodeLimit
                    )
                    if selSnap.didDecode {
                        decodeNs &+= selSnap.decodeNs
                        decodes += 1
                    }
                    wordSteps += 1
                    steps.append(
                        ReplayStep(
                            rank: choice.index,
                            page: choice.page,
                            consumedCodeLength: consumedLen,
                            text: chosen.text,
                            committedClause: selSnap.committed && isLastWord
                        )
                    )
                    nextAutoSpace = selSnap.pendingEnglishAutoSpace
                    if selSnap.committed {
                        wordCommitted = true
                        if wordNormFixes > 0 {
                            wordCommittedText = sessionHost.replayCommitExternalText(
                                sessionID: sessionID,
                                text: wordText,
                                context: runningContext,
                                notifyWorkspace: false
                            )
                            nextAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
                        } else {
                            wordCommittedText = selSnap.committedOutput ?? ""
                        }
                        wordComposing = false
                    } else {
                        wordCandidates = selSnap.nextCandidates
                        wordRemaining = selSnap.remainingRawCode
                        wordComposing = !wordRemaining.isEmpty
                    }
                }

                if wordCommitted {
                    runningOutput += wordCommittedText
                    runningContext = runningContext.appendingPrecedingText(wordCommittedText)
                } else {
                    // Step 5: Word unreachable after up to 2 page flips -> charge word code length and skip.
                    let failKeys = max(1, wordCode.count)
                    unreachableKeys += failKeys
                    actions += failKeys
                    sessionHost.replayCancelComposition(sessionID: sessionID)
                    let fallbackWordOut = sessionHost.replayCommitExternalText(
                        sessionID: sessionID,
                        text: wordText,
                        context: runningContext,
                        notifyWorkspace: true
                    )
                    nextAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
                    runningOutput += fallbackWordOut
                    runningContext = runningContext.appendingPrecedingText(fallbackWordOut)
                }
            }
            fallbackCommittedOutput = runningOutput
        } else if committedOutputFromHost == nil, unreachableKeys == 0 {
            // Step cap hit without committing or entering word fallback.
            unreachableKeys = max(1, currentRemaining.count)
            actions += 2 * unreachableKeys + 1
            sessionHost.replayCancelComposition(sessionID: sessionID)
        }

        let committedOutput: String
        if let fbOut = fallbackCommittedOutput {
            committedOutput = fbOut
        } else if let hostOut = committedOutputFromHost {
            if normalizationFixes > 0 {
                // Fixed casing/spacing leaves the target text in the document (formatted by InputSessionHost).
                committedOutput = sessionHost.replayCommitExternalText(
                    sessionID: sessionID,
                    text: clause.expected,
                    context: context,
                    pendingEnglishAutoSpaceOverride: pendingEnglishAutoSpace,
                    notifyWorkspace: false
                )
                nextAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
            } else {
                committedOutput = hostOut
            }
        } else {
            // Unreachable legacy clause: conservative user finishes it elsewhere; document contains target.
            committedOutput = sessionHost.replayCommitExternalText(
                sessionID: sessionID,
                text: clause.expected,
                context: context,
                pendingEnglishAutoSpaceOverride: pendingEnglishAutoSpace,
                notifyWorkspace: true
            )
            nextAutoSpace = sessionHost.replayPendingEnglishAutoSpace(sessionID: sessionID)
        }

        let ideal = code.count + 1
        let outcome: ReplayClauseOutcome
        if unreachableKeys > 0 {
            outcome = .unreachable
        } else if wordFallbackCount > 0 {
            outcome = .wordFallback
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
            unreachableCodeLength: unreachableKeys,
            normalizationFixes: normalizationFixes,
            wordFallbackCount: wordFallbackCount
        )
        return (result, nextAutoSpace)
    }

    /// Scan pages in order up to `maxPages`; on the first page holding any acceptable option, prefer
    /// an exact whole-clause match, then a lowest-cost casing/spacing-only whole-clause match, then the
    /// longest acceptable prefix (exact prefixes and lower fix-cost win ties); lowest rank breaks ties.
    private func findChoice(
        in candidates: [Candidate],
        sessionID: String,
        targets: MatchTargets,
        maxPages: Int
    ) -> Choice? {
        let effectivePages = max(1, maxPages)
        for page in 0..<effectivePages {
            let start = page * policy.pageSize
            guard start < candidates.count else { return nil }
            let end = min(start + policy.pageSize, candidates.count)
            var bestLooseWhole: (index: Int, cost: Int)?
            var bestPartial: (index: Int, consumed: Int, cost: Int)?
            for i in start..<end {
                guard let preview = sessionHost.replayPreviewCandidate(sessionID: sessionID, at: i) else { continue }
                if preview.isCommit {
                    switch targets.matchWhole(preview.assembledText) {
                    case .exact:
                        return Choice(index: i, page: page, totalFixCost: 0)
                    case .loose(let cost):
                        if bestLooseWhole == nil || cost < bestLooseWhole!.cost {
                            bestLooseWhole = (i, cost)
                        }
                    case .none:
                        break
                    }
                } else {
                    guard !preview.assembledText.isEmpty else { continue }
                    let kind = targets.matchPrefix(preview.assembledText)
                    guard kind != .none else { continue }
                    let cost = kind.fixCost
                    if let cur = bestPartial {
                        let better = preview.consumedCodeLength > cur.consumed
                            || (preview.consumedCodeLength == cur.consumed && cost < cur.cost)
                        if better { bestPartial = (i, preview.consumedCodeLength, cost) }
                    } else {
                        bestPartial = (i, preview.consumedCodeLength, cost)
                    }
                }
            }
            if let loose = bestLooseWhole {
                return Choice(index: loose.index, page: page, totalFixCost: loose.cost)
            }
            if let partial = bestPartial {
                return Choice(index: partial.index, page: page, totalFixCost: partial.cost)
            }
        }
        return nil
    }
}
