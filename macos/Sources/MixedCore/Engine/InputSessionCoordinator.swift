import Foundation
import os
#if os(macOS)
import Darwin
#endif

// MARK: - Candidate Presentation State

public struct CandidatePresentationState: Sendable, Equatable {
    public var candidates: [Candidate] = []
    public var selectedIndex: Int = 0
    public var isExpanded: Bool = false
    /// Exact `activeDecodeCode` that produced `candidates` (prevents stale equal-length panel reuse on timeout).
    public var decodedRawCode: String = ""
    /// True when `candidates` came from a barrier-timeout CPU fallback and must never pollute `UserMemory`.
    public var isFallbackOnly: Bool = false
    /// Monotonic revision incremented whenever `candidates` is replaced (`set` or `reset`).
    public var candidateRevision: UInt64 = 0

    public init() {}

    public var activeCandidate: Candidate? {
        selectedIndex < candidates.count ? candidates[selectedIndex] : nil
    }

    public mutating func reset() {
        candidates = []
        selectedIndex = 0
        isExpanded = false
        decodedRawCode = ""
        isFallbackOnly = false
        candidateRevision &+= 1
    }

    public mutating func set(
        _ newCandidates: [Candidate],
        decodedRawCode: String = "",
        selectedIndex: Int = 0,
        isFallbackOnly: Bool = false
    ) {
        self.candidates = newCandidates
        self.decodedRawCode = decodedRawCode
        self.selectedIndex = newCandidates.isEmpty ? 0 : min(max(0, selectedIndex), newCandidates.count - 1)
        self.isExpanded = false
        self.isFallbackOnly = isFallbackOnly
        self.candidateRevision &+= 1
    }

    public mutating func applyMove(to newIndex: Int, pageSize: Int, firstRowSize: Int? = nil) -> Bool {
        let row0Size = CandidateRowPagination.clampedFirstRowSize(firstRowSize, pageSize: pageSize)
        let shouldExpand: Bool
        if newIndex >= row0Size && candidates.count > row0Size {
            shouldExpand = true
        } else if newIndex < row0Size {
            shouldExpand = false
        } else {
            shouldExpand = isExpanded
        }
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    public mutating func applyPaginate(to newIndex: Int, pageSize: Int, firstRowSize: Int? = nil) -> Bool {
        let row0Size = CandidateRowPagination.clampedFirstRowSize(firstRowSize, pageSize: pageSize)
        let shouldExpand = (newIndex >= row0Size && candidates.count > row0Size)
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    public mutating func applySetExpanded(_ expanded: Bool, to newIndex: Int, pageSize: Int, firstRowSize: Int? = nil) -> Bool {
        let row0Size = CandidateRowPagination.clampedFirstRowSize(firstRowSize, pageSize: pageSize)
        let effectiveExpanded = expanded && candidates.count > row0Size
        guard effectiveExpanded != isExpanded || newIndex != selectedIndex else { return false }
        isExpanded = effectiveExpanded
        selectedIndex = newIndex
        return true
    }

    public mutating func toggleExpanded(pageSize: Int, firstRowSize: Int? = nil) -> Bool {
        let row0Size = CandidateRowPagination.clampedFirstRowSize(firstRowSize, pageSize: pageSize)
        guard candidates.count > row0Size else { return false }
        isExpanded.toggle()
        if !isExpanded {
            selectedIndex = min(selectedIndex, row0Size - 1)
        }
        return true
    }
}

// MARK: - Deterministic Synchronous Replay Snapshots

public struct ReplayDecodeSnapshot: Sendable {
    public let candidates: [Candidate]
    public let lockedText: String
    public let remainingRawCode: String
    public let decodeNs: UInt64
    public let isComposing: Bool

    public init(
        candidates: [Candidate],
        lockedText: String,
        remainingRawCode: String,
        decodeNs: UInt64,
        isComposing: Bool
    ) {
        self.candidates = candidates
        self.lockedText = lockedText
        self.remainingRawCode = remainingRawCode
        self.decodeNs = decodeNs
        self.isComposing = isComposing
    }
}

public struct ReplayCandidatePreview: Sendable, Equatable {
    public let isCommit: Bool
    public let assembledText: String
    public let consumedCodeLength: Int

    public init(isCommit: Bool, assembledText: String, consumedCodeLength: Int) {
        self.isCommit = isCommit
        self.assembledText = assembledText
        self.consumedCodeLength = consumedCodeLength
    }
}

public struct ReplaySelectionSnapshot: Sendable {
    public let committed: Bool
    public let committedOutput: String?
    public let nextCandidates: [Candidate]
    public let lockedText: String
    public let remainingRawCode: String
    public let decodeNs: UInt64
    public let didDecode: Bool
    public let pendingEnglishAutoSpace: Bool

    public init(
        committed: Bool,
        committedOutput: String?,
        nextCandidates: [Candidate],
        lockedText: String,
        remainingRawCode: String,
        decodeNs: UInt64,
        didDecode: Bool,
        pendingEnglishAutoSpace: Bool
    ) {
        self.committed = committed
        self.committedOutput = committedOutput
        self.nextCandidates = nextCandidates
        self.lockedText = lockedText
        self.remainingRawCode = remainingRawCode
        self.decodeNs = decodeNs
        self.didDecode = didDecode
        self.pendingEnglishAutoSpace = pendingEnglishAutoSpace
    }
}

// MARK: - Out-of-Process Input Session Host

/// Pure, UI-independent state machine host for all IMK sessions.
/// Runs inside `MixedInputEngine.xpc` (and directly in unit tests) so every interaction rule —
/// key routing, backspace priority, partial selection, pagination, punctuation/spacing formatting,
/// learning undo, and friction logging — can be hot-updated via
/// `hot_update_engine.sh` without restarting the thin `MixedInputApp` IMK shell.
public final class InputSessionHost: @unchecked Sendable {
    struct FeedbackRecord: Sendable {
        let rawCode: String
        let chosenText: String
        let skippedTopTexts: [String]
    }

    enum DeferredLearningAction: Sendable {
        case recordSelections(
            records: [FeedbackRecord],
            precedingText: String,
            appPrior: AppLanguagePrior
        )
        case revertSelections(
            records: [FeedbackRecord],
            precedingText: String,
            appPrior: AppLanguagePrior
        )
        case forgetSelection(
            rawCode: String,
            selectedText: String,
            fallbackEngine: (any InputEngine)?
        )
        case prewarmContext(precedingText: String)
    }

    struct LearnedCommitState {
        let records: [FeedbackRecord]
        let precedingText: String
        let appPrior: AppLanguagePrior
        let committedLength: Int
        var deletedChars: Int
        let timestamp: TimeInterval
    }

    struct PrefixDecodeCacheKey: Hashable {
        let rawCode: String
        let precedingText: String
        let appPrior: AppLanguagePrior
        let workspaceCollidingTokens: Set<String>
        let limit: Int
        let includePrefixes: Bool
        let cacheVersion: EngineCacheVersion
    }

    final class DecodeJob: @unchecked Sendable {
        let id: UInt64
        let engineEpoch: UInt64
        let sessionID: String
        let generation: UInt64
        let sequence: UInt64
        let decodeCode: String
        let context: TypingContext
        let collectTimings: Bool

        private let jobLock = NSLock()
        private let group = DispatchGroup()
        private var finished = false
        private var superseded = false
        private var decodedCandidates: [Candidate] = []
        private var stageTimings = DecodeStageTimings()
        private var decodeNs: UInt64 = 0
        private var completionHandlers: [@Sendable () -> Void] = []

        init(
            id: UInt64,
            engineEpoch: UInt64,
            sessionID: String,
            generation: UInt64,
            sequence: UInt64,
            decodeCode: String,
            context: TypingContext,
            collectTimings: Bool
        ) {
            self.id = id
            self.engineEpoch = engineEpoch
            self.sessionID = sessionID
            self.generation = generation
            self.sequence = sequence
            self.decodeCode = decodeCode
            self.context = context
            self.collectTimings = collectTimings
            self.group.enter()
        }

        var isSuperseded: Bool {
            jobLock.withLock { superseded }
        }

        func markSuperseded() {
            let handlers: [@Sendable () -> Void]
            let shouldLeave: Bool
            jobLock.lock()
            superseded = true
            if !finished {
                finished = true
                handlers = completionHandlers
                completionHandlers.removeAll()
                shouldLeave = true
            } else {
                handlers = []
                shouldLeave = false
            }
            jobLock.unlock()
            if shouldLeave {
                group.leave()
            }
            if !handlers.isEmpty {
                DispatchQueue.global(qos: .userInteractive).async {
                    for h in handlers { h() }
                }
            }
        }

        func complete(
            candidates: [Candidate],
            stageTimings: DecodeStageTimings,
            decodeNs: UInt64
        ) {
            let handlers: [@Sendable () -> Void]
            let shouldLeave: Bool
            jobLock.lock()
            if !finished {
                decodedCandidates = candidates
                self.stageTimings = stageTimings
                self.decodeNs = decodeNs
                finished = true
                handlers = completionHandlers
                completionHandlers.removeAll()
                shouldLeave = true
            } else {
                handlers = []
                shouldLeave = false
            }
            jobLock.unlock()
            if shouldLeave {
                group.leave()
            }
            for h in handlers { h() }
        }

        func wait(timeoutSeconds: TimeInterval) -> Bool {
            group.wait(timeout: .now() + timeoutSeconds) == .success
        }

        func notifyWhenFinished(_ handler: @escaping @Sendable () -> Void) {
            jobLock.lock()
            if finished {
                jobLock.unlock()
                handler()
                return
            }
            completionHandlers.append(handler)
            jobLock.unlock()
        }

        func snapshotResult() -> (
            superseded: Bool,
            candidates: [Candidate],
            stageTimings: DecodeStageTimings,
            decodeNs: UInt64
        ) {
            jobLock.withLock {
                (superseded, decodedCandidates, stageTimings, decodeNs)
            }
        }
    }

    struct KeyModifierClassification: Sendable, Equatable {
        let hasShift: Bool
        let hasControl: Bool
        let hasOption: Bool
        let hasCommand: Bool
        let hasCapsLock: Bool
        let optionLiteralDigit: Character?
        var allowOptionDigit: Bool { optionLiteralDigit != nil }
        let allowOptionOppositePunct: Bool
        let hasBlockedMods: Bool

        init(event: ShellKeyEvent, isComposing: Bool) {
            let hasShift = event.modifiers.contains(.shift)
            let hasControl = event.modifiers.contains(.control)
            let hasOption = event.modifiers.contains(.option)
            let hasCommand = event.modifiers.contains(.command)
            let hasCapsLock = event.modifiers.contains(.capsLock)

            let optionLiteralDigit: Character?
            if isComposing && hasOption && !hasCommand && !hasControl && !hasShift {
                optionLiteralDigit = CompositionKeyRouter.literalDigit(
                    keyCode: event.keyCode,
                    charactersIgnoringModifiers: event.charactersIgnoringModifiers
                )
            } else {
                optionLiteralDigit = nil
            }

            let allowOptionDigit = optionLiteralDigit != nil
            let allowOptionOppositePunct = hasOption
                && !hasCommand
                && !hasControl
                && (isComposing || !hasCapsLock)
                && !allowOptionDigit
                && CompositionKeyRouter.oppositeWidthPunctuation(
                    keyCode: event.keyCode,
                    hasShift: hasShift,
                    charactersIgnoringModifiers: event.charactersIgnoringModifiers
                ) != nil

            let hasBlockedMods = hasCommand
                || hasControl
                || (hasOption && !allowOptionDigit && !allowOptionOppositePunct)

            self.hasShift = hasShift
            self.hasControl = hasControl
            self.hasOption = hasOption
            self.hasCommand = hasCommand
            self.hasCapsLock = hasCapsLock
            self.optionLiteralDigit = optionLiteralDigit
            self.allowOptionOppositePunct = allowOptionOppositePunct
            self.hasBlockedMods = hasBlockedMods
        }
    }

    enum FastAllowlistAction {
        case appendRawChar(Character)
        case backspace
        case clearComposition
        case passThrough
    }

    enum PostMutationSyncDecodeKind {
        case refreshCandidates(fallbackContext: TypingContext?)
        case commitAll(
            fallbackContext: TypingContext?,
            trailingPunctuation: Character?,
            invertPunctuationWidth: Bool = false
        )
    }

    enum DeliveredPanelCoverage: Equatable {
        case none
        case slice(Range<Int>)
        case full
    }

    struct SessionState {
        var session = CompositionSession()
        var normalPanel = CandidatePresentationState()
        var pendingEnglishAutoSpace: Bool = false
        var quoteState = PairedQuoteState()
        var pendingPartialSkippedFeedback: [String: [String]] = [:]
        var prefixDecodeCache: [PrefixDecodeCacheKey: [Candidate]] = [:]
        var lastLearnedCommit: LearnedCommitState?
        var lastCommittedForTelemetry: (timestamp: TimeInterval, context: TypingContext, backspaceRecorded: Bool)?
        var recentUndoneCommit: (rawCode: String, text: String, timestamp: TimeInterval)?
        var lastCommitTop5: [String] = []
        var lastCommitChosenRank: Int = 0
        var sessionBaseContext: TypingContext?
        var lastActiveTime: TimeInterval = 0
        var generation: UInt64 = 0
        var lastSequence: UInt64 = 0
        var latestDecodeSequence: UInt64 = 0
        var latestRenderedSequence: UInt64 = 0
        var hasUnpresentedPanelUpdate: Bool = false
        var pendingDecodeJob: DecodeJob?
        var lastCompletedDecodeSequence: UInt64 = 0
        var lastCompletedDecodeTimings: EngineHandleTimings?
        var lastDeliveredCandidateRevision: UInt64 = 0
        var lastDeliveredCoverage: DeliveredPanelCoverage = .none
        var lastPageSize: Int = 7
        var lastFirstRowSize: Int? = nil
    }

    struct ResponseBuilder {
        var consumed: Bool = false
        var commits: [CommitTextAction] = []
        var markedText: MarkedTextUpdate?
        var candidatePanel: CandidatePanelUpdate?
        var contextBufferCommands: [SessionBufferCommand] = []
        var resetCursorRect: Bool = false
        var decodeNs: UInt64 = 0
        var stageTimings: DecodeStageTimings = DecodeStageTimings()
        var candidateCount: Int = 0
        var cacheHit: Bool = false
        var candidatesPending: Bool = false
        var panelVersion: UInt64 = 0
        var barrierWaited: Bool = false
        var barrierWaitNs: UInt64 = 0
        var barrierTimedOut: Bool = false
        var deferredLearningActions: [DeferredLearningAction] = []
    }

    public enum DecodeLengthBucket: String, CaseIterable, Hashable, Sendable {
        case len1 = "1"
        case len2 = "2"
        case len3to4 = "3-4"
        case len5to8 = "5-8"
        case len9to16 = "9-16"
        case len17Plus = "17+"

        public static func bucket(forLength length: Int) -> DecodeLengthBucket {
            switch length {
            case ...1: return .len1
            case 2: return .len2
            case 3...4: return .len3to4
            case 5...8: return .len5to8
            case 9...16: return .len9to16
            default: return .len17Plus
            }
        }
    }

    public struct AdaptiveDecodeBucketStats: Sendable, Equatable {
        public var ewmaDecodeMs: Double
        public var sampleCount: Int

        public init(ewmaDecodeMs: Double, sampleCount: Int) {
            self.ewmaDecodeMs = ewmaDecodeMs
            self.sampleCount = sampleCount
        }
    }

    static let fastSyncWaitBudgetSeconds: TimeInterval = 0.004
    static let adaptiveSyncWaitThresholdMs: Double = 3.0
    static let adaptiveSyncWaitWarmupSamples: Int = 2
    static let adaptiveSyncWaitEWMAAlpha: Double = 0.3
    static let panelBarrierTimeoutSeconds: TimeInterval = 0.120
    static let commitBarrierTimeoutSeconds: TimeInterval = 0.016
    static let specialNonLetterKeyCodes: Set<UInt16> = [
        51, 117, 53, 49, 36, 123, 124, 126, 125, 48, 116, 121, 24, 69, 27, 78
    ]

    let lock = NSLock()
    let decodeQueue = DispatchQueue(label: "io.mixedinput.engine.decode", qos: .userInteractive)
    let learningQueue = DispatchQueue(label: "io.mixedinput.engine.learning", qos: .userInitiated)
    var sessions: [String: SessionState] = [:]
    var activeGenerationBySession: [String: UInt64] = [:]
    var adaptiveDecodeStatsByBucket: [DecodeLengthBucket: AdaptiveDecodeBucketStats] = [:]
    var nextJobID: UInt64 = 0
    var engineEpoch: UInt64 = 0
    var lastKnownEngine: (any InputEngine)?
    var settings: AppSettingsSnapshot

    let engineProvider: @Sendable () -> (any InputEngine)?
    let emojiLexiconProvider: @Sendable () -> EmojiLexicon?
    let workspaceCollidingProvider: @Sendable () -> Set<String>
    let onCommittedWorkspaceText: @Sendable (String) -> Void
    let onRefreshWorkspace: @Sendable () -> Void
    let frictionLogger: FrictionLogger?
    let usageDailyLogger: UsageDailyLogger?
    let nowProvider: @Sendable () -> TimeInterval
    let maxSessions: Int
    let barrierTimeoutSeconds: TimeInterval
    let synchronousReplayMode: Bool

    public init(
        settings: AppSettingsSnapshot = AppSettingsSnapshot(),
        engineProvider: @escaping @Sendable () -> (any InputEngine)?,
        emojiLexiconProvider: @escaping @Sendable () -> EmojiLexicon? = { nil },
        workspaceCollidingProvider: @escaping @Sendable () -> Set<String> = { [] },
        onCommittedWorkspaceText: @escaping @Sendable (String) -> Void = { _ in },
        onRefreshWorkspace: @escaping @Sendable () -> Void = {},
        frictionLogger: FrictionLogger? = nil,
        usageDailyLogger: UsageDailyLogger? = nil,
        nowProvider: @escaping @Sendable () -> TimeInterval = { Date().timeIntervalSinceReferenceDate },
        maxSessions: Int = 64,
        panelBarrierTimeoutSeconds: TimeInterval? = nil,
        synchronousReplayMode: Bool = false
    ) {
        self.settings = settings
        self.engineProvider = engineProvider
        self.emojiLexiconProvider = emojiLexiconProvider
        self.workspaceCollidingProvider = workspaceCollidingProvider
        self.onCommittedWorkspaceText = onCommittedWorkspaceText
        self.onRefreshWorkspace = onRefreshWorkspace
        self.frictionLogger = frictionLogger
        self.usageDailyLogger = usageDailyLogger
        self.nowProvider = nowProvider
        self.maxSessions = max(4, maxSessions)
        self.barrierTimeoutSeconds = max(0.001, panelBarrierTimeoutSeconds ?? Self.panelBarrierTimeoutSeconds)
        self.synchronousReplayMode = synchronousReplayMode
    }

    public func updateSettings(_ newSettings: AppSettingsSnapshot) {
        lock.withLock {
            let emojiSettingChanged = (settings.enableEmojiSuggestions != newSettings.enableEmojiSuggestions)
            settings = newSettings
            if emojiSettingChanged {
                for key in sessions.keys {
                    sessions[key]?.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
            }
        }
    }

    public func invalidateCache() {
        lock.withLock {
            engineEpoch &+= 1
            lastKnownEngine = nil
            adaptiveDecodeStatsByBucket.removeAll(keepingCapacity: true)
            for key in sessions.keys {
                sessions[key]?.pendingDecodeJob?.markSuperseded()
                sessions[key]?.pendingDecodeJob = nil
                sessions[key]?.prefixDecodeCache.removeAll(keepingCapacity: true)
            }
        }
    }

    public func adaptiveSyncWaitBudgetSeconds(forCodeLength length: Int) -> TimeInterval {
        lock.withLock {
            adaptiveSyncWaitBudgetSecondsLocked(forCodeLength: length)
        }
    }

    public func adaptiveDecodeBucketStats(for bucket: DecodeLengthBucket) -> AdaptiveDecodeBucketStats? {
        lock.withLock {
            adaptiveDecodeStatsByBucket[bucket]
        }
    }

    // MARK: - Public Event Entrypoints

    public func handleKeyEvent(_ event: ShellKeyEvent) -> ShellActionResponse {
        let spState = InteractionSignposts.begin("EngineHandleKeyEvent", generation: event.generation, sequence: event.sequence)
        let tStart = DispatchTime.now().uptimeNanoseconds

        lock.lock()
        let tLocked = DispatchTime.now().uptimeNanoseconds

        guard var state = resolveVersionedSessionLocked(
            id: event.sessionID,
            generation: event.generation,
            sequence: event.sequence
        ) else {
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_dropped")
            return .staleDropped(generation: event.generation, sequence: event.sequence)
        }

        guard event.kind == .keyDown else {
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "ignored")
            return .passThrough(isComposing: state.session.isComposing)
        }

        state.lastPageSize = max(1, event.pageSize)
        state.lastFirstRowSize = event.firstRowSize

        // Fast allowlist path (append letter/raw char, plain Backspace, Esc, pass-through with blocked mods)
        if let fastAction = classifyFastAllowlist(event: event, state: state) {
            return handleFastAllowlistLocked(
                fastAction: fastAction,
                event: event,
                state: &state,
                spState: spState,
                tStart: tStart,
                tLocked: tLocked
            )
        }

        // Deterministic barrier (Invariant I4/I5): any key outside fast allowlist must wait for
        // the session's in-flight DecodeJob before running CompositionKeyRouter.route(...).
        var barrierWaited = false
        var barrierWaitNs: UInt64 = 0
        var barrierTimedOut = false
        let pendingJobToWait = state.session.isComposing ? state.pendingDecodeJob : nil
        if let job = pendingJobToWait {
            saveSessionLocked(state, id: event.sessionID)
            lock.unlock()

            let bwSp = InteractionSignposts.begin(
                InteractionSignposts.Name.barrierWait,
                generation: event.generation,
                sequence: event.sequence
            )
            let tWait0 = DispatchTime.now().uptimeNanoseconds
            let finished = job.wait(timeoutSeconds: self.barrierTimeoutSeconds)
            barrierWaitNs = DispatchTime.now().uptimeNanoseconds &- tWait0
            barrierWaited = true
            barrierTimedOut = !finished
            InteractionSignposts.end(
                InteractionSignposts.Name.barrierWait,
                bwSp,
                detail: String(
                    format: "waited_ms=%.2f timed_out=%d",
                    Double(barrierWaitNs) / 1_000_000.0,
                    barrierTimedOut ? 1 : 0
                )
            )

            lock.lock()
            guard var refreshedState = sessions[event.sessionID],
                  refreshedState.generation == event.generation,
                  (event.sequence == 0 || refreshedState.lastSequence == event.sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_barrier")
                return .staleDropped(generation: event.generation, sequence: event.sequence)
            }
            if barrierTimedOut {
                guard let fallbackState = applyBarrierTimeoutFallbackResolvingLock(
                    sessionID: event.sessionID,
                    generation: event.generation,
                    sequence: event.sequence,
                    state: refreshedState,
                    timedOutJob: job,
                    fallbackContext: event.context,
                    signpostName: "EngineHandleKeyEvent",
                    spState: spState
                ) else {
                    return .staleDropped(generation: event.generation, sequence: event.sequence)
                }
                refreshedState = fallbackState
            }
            state = refreshedState
        }

        var builder = ResponseBuilder()
        builder.barrierWaited = barrierWaited
        builder.barrierWaitNs = barrierWaitNs
        builder.barrierTimedOut = barrierTimedOut

        let mods = KeyModifierClassification(event: event, isComposing: state.session.isComposing)
        let pageSize = max(1, event.pageSize)
        let firstRowSize = CandidateRowPagination.clampedFirstRowSize(event.firstRowSize, pageSize: pageSize)

        let topCandidateIsEnglish = state.normalPanel.candidates.first.map {
            !$0.text.contains(where: MixedTextFormatter.isCJK)
        } ?? false
        let tailSegment = state.normalPanel.candidates.first?.segments.last
        let tailSegmentIsEnglish = tailSegment?.isEnglish ?? false
        let charBeforeCursor = state.session.charBeforeCursor
        let tailCharIsTechOrDigit = charBeforeCursor.map {
            $0.isNumber || $0 == "-" || $0 == "." || $0 == "_" || $0 == ":"
        } ?? false
        let hasEnglishTailInTop3 = state.normalPanel.candidates.prefix(3).contains {
            guard let lastSeg = $0.segments.last else { return false }
            return lastSeg.isEnglish && lastSeg.rawSlice.count >= 2
        }
        let allowHyphenInToken = state.session.isComposing
            && !state.normalPanel.isExpanded
            && state.normalPanel.selectedIndex < firstRowSize
            && charBeforeCursor != nil
            && charBeforeCursor != "-"
            && (topCandidateIsEnglish || tailSegmentIsEnglish || tailCharIsTechOrDigit || hasEnglishTailInTop3)

        let action = CompositionKeyRouter.route(
            keyCode: event.keyCode,
            characters: event.characters,
            hasCommandControlOption: mods.hasBlockedMods,
            isComposing: state.session.isComposing,
            rawBufferLastChar: charBeforeCursor,
            candidateCount: state.normalPanel.candidates.count,
            selectedIndex: state.normalPanel.selectedIndex,
            pageSize: pageSize,
            firstRowSize: firstRowSize,
            isCapsLockOn: mods.hasCapsLock,
            isExpanded: state.normalPanel.isExpanded,
            hasShift: mods.hasShift,
            hasControl: mods.hasControl,
            hasOption: mods.hasOption,
            charactersIgnoringModifiers: event.charactersIgnoringModifiers,
            allowHyphenInToken: allowHyphenInToken,
            isCursorAtEnd: state.session.cursorOffset >= state.session.remainingRawCode.count
        )

        var pendingSyncDecode: PostMutationSyncDecodeKind?

        switch action {
        case .passThrough:
            applyPassThroughLocked(event: event, state: &state, builder: &builder)

        case .deleteHighlightedCandidate:
            if forgetHighlightedCandidateLocked(state: &state, fallbackContext: event.context, builder: &builder) {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .backspace:
            state.pendingEnglishAutoSpace = false
            state.lastLearnedCommit = nil
            let previousLockedCount = state.session.lockedSegments.count
            let previousLastLocked = state.session.lockedSegments.last
            if state.session.backspace() {
                if state.session.lockedSegments.count < previousLockedCount,
                   let unlockedSegment = previousLastLocked {
                    state.pendingPartialSkippedFeedback.removeValue(
                        forKey: feedbackKey(rawCode: unlockedSegment.rawCode, text: unlockedSegment.text)
                    )
                }
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .forwardDelete:
            state.pendingEnglishAutoSpace = false
            state.lastLearnedCommit = nil
            if state.session.forwardDelete() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .moveCursorLeft:
            if state.session.moveCursorLeft() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .moveCursorRight:
            if state.session.moveCursorRight() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .clearComposition:
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true

        case .commitSelected:
            if let syncKind = selectCandidateLocked(
                at: state.normalPanel.selectedIndex,
                state: &state,
                fallbackContext: event.context,
                builder: &builder,
                sequence: event.sequence
            ) {
                pendingSyncDecode = syncKind
            }
            builder.consumed = true

        case .commitRawBuffer:
            let result = state.session.commitRawAll(formatter: currentFormatterLocked())
            finalizeCommitResultLocked(result, state: &state, fallbackContext: event.context, recordLearning: false, builder: &builder)
            markPanelRenderedLocked(state: &state, builder: &builder, sequence: event.sequence)
            builder.consumed = true

        case .moveSelection(let newIndex):
            refreshPanelIfNeededLocked(
                changed: state.normalPanel.applyMove(to: newIndex, pageSize: pageSize, firstRowSize: firstRowSize),
                barrierWaited: barrierWaited, sequence: event.sequence, state: &state, builder: &builder
            )
            builder.consumed = true

        case .paginate(let newIndex):
            let changed = state.normalPanel.applyPaginate(to: newIndex, pageSize: pageSize, firstRowSize: firstRowSize)
            if changed {
                let ctx = state.sessionBaseContext ?? event.context ?? TypingContext()
                usageDailyLogger?.recordPageFlip(context: ctx)
            }
            refreshPanelIfNeededLocked(
                changed: changed,
                barrierWaited: barrierWaited, sequence: event.sequence, state: &state, builder: &builder
            )
            builder.consumed = true

        case .setExpanded(let expanded, let newIndex):
            let wasExpanded = state.normalPanel.isExpanded
            let changed = state.normalPanel.applySetExpanded(expanded, to: newIndex, pageSize: pageSize, firstRowSize: firstRowSize)
            if !wasExpanded && expanded && changed {
                let ctx = state.sessionBaseContext ?? event.context ?? TypingContext()
                usageDailyLogger?.recordPageFlip(context: ctx)
            }
            refreshPanelIfNeededLocked(
                changed: changed,
                barrierWaited: barrierWaited, sequence: event.sequence, state: &state, builder: &builder
            )
            builder.consumed = true

        case .selectCandidate(let index):
            if let syncKind = selectCandidateLocked(
                at: index,
                state: &state,
                fallbackContext: event.context,
                builder: &builder,
                sequence: event.sequence
            ) {
                pendingSyncDecode = syncKind
            }
            builder.consumed = true

        case .appendRawChar(let ch):
            state.lastLearnedCommit = nil
            if state.sessionBaseContext == nil, let ctx = event.context {
                state.sessionBaseContext = ctx
            }
            state.session.append(ch)
            pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            builder.consumed = true

        case .handlePunctuation(let ch), .handleOppositePunctuation(let ch):
            let invertWidth: Bool = if case .handleOppositePunctuation = action { true } else { false }
            state.lastLearnedCommit = nil
            if state.session.isComposing,
               state.session.activeDecodeCode.count < state.session.remainingRawCode.count,
               !state.session.remainingRawCode.isEmpty {
                pendingSyncDecode = .commitAll(
                    fallbackContext: event.context,
                    trailingPunctuation: ch,
                    invertPunctuationWidth: invertWidth
                )
                builder.consumed = true
            } else {
                completePunctuationLocked(
                    ch: ch,
                    invertWidth: invertWidth,
                    fallbackContext: event.context,
                    state: &state,
                    builder: &builder,
                    sequence: event.sequence
                )
            }
        }

        if let pendingSyncDecode {
            return completeSyncDecodeOutsideLock(
                kind: pendingSyncDecode,
                sessionID: event.sessionID,
                generation: event.generation,
                sequence: event.sequence,
                collectTimings: event.collectTimings,
                state: &state,
                builder: &builder,
                spState: spState,
                tStart: tStart,
                tLocked: tLocked
            )
        }

        return finishKeyEventLocked(
            sessionID: event.sessionID,
            generation: event.generation,
            sequence: event.sequence,
            collectTimings: event.collectTimings,
            state: state,
            builder: builder,
            spState: spState,
            tStart: tStart,
            tLocked: tLocked,
            signpostDetail: "consumed=\(builder.consumed) cands=\(builder.candidateCount)"
        )
    }

    private func refreshPanelIfNeededLocked(
        changed: Bool,
        barrierWaited: Bool,
        sequence: UInt64,
        state: inout SessionState,
        builder: inout ResponseBuilder
    ) {
        guard changed || barrierWaited || state.hasUnpresentedPanelUpdate else { return }
        markPanelRenderedLocked(state: &state, builder: &builder, sequence: sequence)
        presentActivePanelLocked(state: &state, builder: &builder)
        state.hasUnpresentedPanelUpdate = false
    }

    public func awaitCandidatesAsync(
        _ request: AwaitCandidatesRequest,
        completion: @escaping @Sendable (ShellActionResponse) -> Void
    ) {
        lock.lock()
        let currentGen = activeGenerationBySession[request.sessionID] ?? 0
        guard var state = sessions[request.sessionID],
              (request.generation == 0 || (request.generation == currentGen && state.generation == request.generation)),
              state.session.isComposing,
              state.latestDecodeSequence == request.sequence else {
            lock.unlock()
            completion(.staleDropped(generation: request.generation, sequence: request.sequence))
            return
        }

        if let pending = state.pendingDecodeJob, pending.sequence == request.sequence {
            lock.unlock()
            pending.notifyWhenFinished { [weak self] in
                guard let self else {
                    completion(.staleDropped(generation: request.generation, sequence: request.sequence))
                    return
                }
                completion(self.buildAwaitCandidatesResponse(for: request))
            }
            return
        }

        guard state.latestRenderedSequence == request.sequence else {
            lock.unlock()
            completion(.staleDropped(generation: request.generation, sequence: request.sequence))
            return
        }
        let response = buildAwaitCandidatesResponseLocked(state: &state, request: request)
        saveSessionLocked(state, id: request.sessionID)
        lock.unlock()
        completion(response)
    }

    public func awaitCandidates(_ request: AwaitCandidatesRequest, timeout: TimeInterval = 0.25) -> ShellActionResponse {
        final class Box: @unchecked Sendable {
            private let lock = NSLock()
            private let sem = DispatchSemaphore(value: 0)
            private var value: ShellActionResponse?
            func set(_ v: ShellActionResponse) {
                lock.withLock { value = v }
                sem.signal()
            }
            func wait(timeout: TimeInterval) -> ShellActionResponse? {
                _ = sem.wait(timeout: .now() + timeout)
                return lock.withLock { value }
            }
        }
        let box = Box()
        awaitCandidatesAsync(request) { resp in
            box.set(resp)
        }
        return box.wait(timeout: timeout) ?? .staleDropped(generation: request.generation, sequence: request.sequence)
    }

    public func handleSessionCommand(_ request: SessionCommandRequest) -> ShellActionResponse {
        let spState = InteractionSignposts.begin("EngineHandleCommand", generation: request.generation, sequence: request.sequence)
        lock.lock()

        guard var state = resolveVersionedSessionLocked(
            id: request.sessionID,
            generation: request.generation,
            sequence: request.sequence
        ) else {
            lock.unlock()
            InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_dropped")
            return .staleDropped(generation: request.generation, sequence: request.sequence)
        }

        if case .toggleExpanded(let pageSize) = request.command {
            state.lastPageSize = max(1, pageSize)
        }
        if let firstRowSize = request.firstRowSize {
            state.lastFirstRowSize = firstRowSize
        }

        // Invariant I5: verify expectedPanelVersion on mouse clicks before waiting/committing.
        if case .selectCandidate = request.command,
           let expected = request.expectedPanelVersion,
           (state.pendingDecodeJob != nil || expected != state.latestRenderedSequence) {
            let pendingSeq = state.pendingDecodeJob?.sequence ?? 0
            let renderedSeq = state.latestRenderedSequence
            let isComposing = state.session.isComposing
            let hasPending = state.pendingDecodeJob != nil
            saveSessionLocked(state, id: request.sessionID)
            lock.unlock()
            InteractionSignposts.emitEvent(
                "StaleClickIgnored",
                detail: "expected=\(expected) rendered=\(renderedSeq) pending=\(pendingSeq)"
            )
            InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_click_ignored")
            return ShellActionResponse(
                consumed: false,
                isComposing: isComposing,
                generation: request.generation,
                sequence: request.sequence,
                droppedStale: false,
                candidatesPending: hasPending,
                panelVersion: renderedSeq
            )
        }

        // Invariant I4/I7: wait on deterministic barrier (16ms for commitComposition, 120ms for others)
        let barrierTimeout: TimeInterval = {
            if case .commitComposition = request.command { return Self.commitBarrierTimeoutSeconds }
            return self.barrierTimeoutSeconds
        }()

        var barrierWaited = false
        var barrierTimedOut = false
        if state.session.isComposing, let pendingJob = state.pendingDecodeJob {
            barrierWaited = true
            saveSessionLocked(state, id: request.sessionID)
            lock.unlock()

            let bwSp = InteractionSignposts.begin(
                InteractionSignposts.Name.barrierWait,
                generation: request.generation,
                sequence: request.sequence
            )
            let tWait0 = DispatchTime.now().uptimeNanoseconds
            let finished = pendingJob.wait(timeoutSeconds: barrierTimeout)
            let waitNs = DispatchTime.now().uptimeNanoseconds &- tWait0
            barrierTimedOut = !finished
            InteractionSignposts.end(
                InteractionSignposts.Name.barrierWait,
                bwSp,
                detail: String(
                    format: "waited_ms=%.2f timed_out=%d",
                    Double(waitNs) / 1_000_000.0,
                    barrierTimedOut ? 1 : 0
                )
            )

            lock.lock()
            guard var refreshedState = sessions[request.sessionID],
                  refreshedState.generation == request.generation,
                  (request.sequence == 0 || refreshedState.lastSequence == request.sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_barrier")
                return .staleDropped(generation: request.generation, sequence: request.sequence)
            }
            if barrierTimedOut {
                guard let fallbackState = applyBarrierTimeoutFallbackResolvingLock(
                    sessionID: request.sessionID,
                    generation: request.generation,
                    sequence: request.sequence,
                    state: refreshedState,
                    timedOutJob: pendingJob,
                    fallbackContext: request.context,
                    signpostName: "EngineHandleCommand",
                    spState: spState
                ) else {
                    return .staleDropped(generation: request.generation, sequence: request.sequence)
                }
                refreshedState = fallbackState
            }
            state = refreshedState
        }

        var builder = ResponseBuilder()
        var pendingSyncDecode: PostMutationSyncDecodeKind?

        switch request.command {
        case .selectCandidate(let index):
            if let syncKind = selectCandidateLocked(
                at: index,
                state: &state,
                fallbackContext: request.context,
                builder: &builder,
                sequence: request.sequence
            ) {
                pendingSyncDecode = syncKind
            }
            builder.consumed = true

        case .toggleExpanded(let pageSize):
            let wasExpanded = state.normalPanel.isExpanded
            let changed = state.normalPanel.toggleExpanded(pageSize: max(1, pageSize), firstRowSize: request.firstRowSize)
            if !wasExpanded && state.normalPanel.isExpanded && changed {
                let ctx = state.sessionBaseContext ?? request.context ?? TypingContext()
                usageDailyLogger?.recordPageFlip(context: ctx)
            }
            refreshPanelIfNeededLocked(
                changed: changed,
                barrierWaited: barrierWaited, sequence: request.sequence, state: &state, builder: &builder
            )
            builder.consumed = true

        case .commitComposition:
            if state.session.isComposing {
                if !barrierTimedOut,
                   state.session.activeDecodeCode.count < state.session.remainingRawCode.count,
                   !state.session.remainingRawCode.isEmpty {
                    pendingSyncDecode = .commitAll(
                        fallbackContext: request.context,
                        trailingPunctuation: nil
                    )
                } else {
                    _ = commitAllCompositionLocked(
                        state: &state,
                        fallbackContext: request.context,
                        builder: &builder,
                        fullSpanOverride: nil,
                        sequence: request.sequence
                    )
                }
            }
            state.pendingEnglishAutoSpace = false
            builder.consumed = true
        }

        if let pendingSyncDecode {
            return completeSyncDecodeForCommandOutsideLock(
                kind: pendingSyncDecode,
                sessionID: request.sessionID,
                generation: request.generation,
                sequence: request.sequence,
                state: &state,
                builder: &builder,
                spState: spState
            )
        }

        saveSessionLocked(state, id: request.sessionID)
        let response = makeResponse(
            from: builder,
            state: state,
            generation: request.generation,
            sequence: request.sequence
        )
        let deferredLearning = builder.deferredLearningActions
        lock.unlock()
        dispatchDeferredLearningActions(deferredLearning)
        InteractionSignposts.end("EngineHandleCommand", spState, detail: "ok")
        return response
    }

    public func notifyLifecycle(_ notification: SessionLifecycleNotification) {
        let shouldRefreshWorkspace: Bool = lock.withLock {
            let currentGen = activeGenerationBySession[notification.sessionID] ?? 0
            if notification.generation > 0 && notification.generation < currentGen {
                // Reject out-of-order stale lifecycle notification from an older session generation.
                InteractionSignposts.emitEvent(
                    "EngineStaleLifecycleDropped",
                    detail: "kind=\(notification.kind.rawValue) gen=\(notification.generation) active=\(currentGen)"
                )
                return false
            }
            let effectiveGen = max(currentGen, notification.generation)
            if effectiveGen > currentGen {
                activeGenerationBySession[notification.sessionID] = effectiveGen
            }

            switch notification.kind {
            case .activate:
                if notification.generation > currentGen {
                    sessions[notification.sessionID]?.pendingDecodeJob?.markSuperseded()
                    sessions.removeValue(forKey: notification.sessionID)
                }
                var state = fetchSessionLocked(id: notification.sessionID)
                state.pendingDecodeJob?.markSuperseded()
                state.pendingDecodeJob = nil
                state.generation = effectiveGen
                state.lastSequence = 0
                state.latestDecodeSequence = 0
                state.latestRenderedSequence = 0
                state.sessionBaseContext = nil
                state.lastDeliveredCandidateRevision = 0
                state.lastDeliveredCoverage = .none
                saveSessionLocked(state, id: notification.sessionID)
                return true

            case .deactivate, .reset:
                sessions[notification.sessionID]?.pendingDecodeJob?.markSuperseded()
                sessions.removeValue(forKey: notification.sessionID)
                return false
            }
        }
        if shouldRefreshWorkspace {
            onRefreshWorkspace()
        }
    }

}
