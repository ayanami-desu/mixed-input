import Foundation

// MARK: - Declarative Wire Types Between Ultra-Thin IMK Shell & Out-of-Process Engine

public struct KeyEventModifiers: OptionSet, Sendable, Equatable, Codable {
    public let rawValue: UInt16

    public init(rawValue: UInt16) {
        self.rawValue = rawValue
    }

    public static let shift    = KeyEventModifiers(rawValue: 1 << 0)
    public static let control  = KeyEventModifiers(rawValue: 1 << 1)
    public static let option   = KeyEventModifiers(rawValue: 1 << 2)
    public static let command  = KeyEventModifiers(rawValue: 1 << 3)
    public static let capsLock = KeyEventModifiers(rawValue: 1 << 4)
    public static let function = KeyEventModifiers(rawValue: 1 << 5)
}

public enum ShellEventKind: String, Sendable, Equatable, Codable {
    case keyDown
}

public struct RequestIdentity: Sendable, Equatable, Codable {
    public let sessionID: String
    public let generation: UInt64
    public let sequence: UInt64

    public init(sessionID: String, generation: UInt64, sequence: UInt64) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
    }
}

public struct EngineHandleTimings: Sendable, Equatable, Codable {
    public let totalUs: Double
    public let lockWaitUs: Double
    public let decodeUs: Double
    public let stage1AneUs: Double
    public let stage1BeamUs: Double
    public let rescorerUs: Double
    public let postRankUs: Double
    public let prefixUs: Double
    public let candidateCount: Int
    public let cacheHit: Bool
    public let rescorerBucket: String?
    public let rescorerPrefixTokens: Int?
    public let rescorerUsedNodes: Int?
    public let rescorerUsedEdges: Int?
    public let rescorerChunkCount: Int?

    public init(
        totalUs: Double,
        lockWaitUs: Double,
        decodeUs: Double,
        stage1AneUs: Double = 0,
        stage1BeamUs: Double = 0,
        rescorerUs: Double = 0,
        postRankUs: Double = 0,
        prefixUs: Double = 0,
        candidateCount: Int = 0,
        cacheHit: Bool = false,
        rescorerBucket: String? = nil,
        rescorerPrefixTokens: Int? = nil,
        rescorerUsedNodes: Int? = nil,
        rescorerUsedEdges: Int? = nil,
        rescorerChunkCount: Int? = nil
    ) {
        self.totalUs = totalUs
        self.lockWaitUs = lockWaitUs
        self.decodeUs = decodeUs
        self.stage1AneUs = stage1AneUs
        self.stage1BeamUs = stage1BeamUs
        self.rescorerUs = rescorerUs
        self.postRankUs = postRankUs
        self.prefixUs = prefixUs
        self.candidateCount = candidateCount
        self.cacheHit = cacheHit
        self.rescorerBucket = rescorerBucket
        self.rescorerPrefixTokens = rescorerPrefixTokens
        self.rescorerUsedNodes = rescorerUsedNodes
        self.rescorerUsedEdges = rescorerUsedEdges
        self.rescorerChunkCount = rescorerChunkCount
    }

    private enum CodingKeys: String, CodingKey {
        case totalUs, lockWaitUs, decodeUs, stage1AneUs, stage1BeamUs, rescorerUs, postRankUs, prefixUs, candidateCount, cacheHit
        case rescorerBucket, rescorerPrefixTokens, rescorerUsedNodes, rescorerUsedEdges, rescorerChunkCount
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        totalUs = try c.decode(Double.self, forKey: .totalUs)
        lockWaitUs = try c.decode(Double.self, forKey: .lockWaitUs)
        decodeUs = try c.decode(Double.self, forKey: .decodeUs)
        stage1AneUs = try c.decodeIfPresent(Double.self, forKey: .stage1AneUs) ?? 0
        stage1BeamUs = try c.decodeIfPresent(Double.self, forKey: .stage1BeamUs) ?? 0
        rescorerUs = try c.decodeIfPresent(Double.self, forKey: .rescorerUs) ?? 0
        postRankUs = try c.decodeIfPresent(Double.self, forKey: .postRankUs) ?? 0
        prefixUs = try c.decodeIfPresent(Double.self, forKey: .prefixUs) ?? 0
        candidateCount = try c.decodeIfPresent(Int.self, forKey: .candidateCount) ?? 0
        cacheHit = try c.decodeIfPresent(Bool.self, forKey: .cacheHit) ?? false
        rescorerBucket = try c.decodeIfPresent(String.self, forKey: .rescorerBucket)
        rescorerPrefixTokens = try c.decodeIfPresent(Int.self, forKey: .rescorerPrefixTokens)
        rescorerUsedNodes = try c.decodeIfPresent(Int.self, forKey: .rescorerUsedNodes)
        rescorerUsedEdges = try c.decodeIfPresent(Int.self, forKey: .rescorerUsedEdges)
        rescorerChunkCount = try c.decodeIfPresent(Int.self, forKey: .rescorerChunkCount)
    }
}

public struct ShellKeyEvent: Sendable, Equatable, Codable {
    public let sessionID: String
    public let generation: UInt64
    public let sequence: UInt64
    public let kind: ShellEventKind
    public let keyCode: UInt16
    public let characters: String
    public let charactersIgnoringModifiers: String
    public let modifiers: KeyEventModifiers
    public let timestamp: TimeInterval
    public let pageSize: Int
    /// Context captured by the IMK shell on first keystroke of a composition or on punctuation.
    /// Omitted on keystrokes 2..N of an active composition to avoid redundant IMK/AX IPC.
    public let context: TypingContext?
    /// Current IMK `selectedRange()` when available (used solely for punctuation double-tap flip safety).
    public let selectionLocation: Int?
    public let selectionLength: Int?
    /// When true, `InputSessionHost` attaches per-stage microsecond timings to `ShellActionResponse.engineTimings`.
    public let collectTimings: Bool

    public init(
        sessionID: String,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        kind: ShellEventKind,
        keyCode: UInt16,
        characters: String = "",
        charactersIgnoringModifiers: String = "",
        modifiers: KeyEventModifiers = [],
        timestamp: TimeInterval = 0,
        pageSize: Int = 7,
        context: TypingContext? = nil,
        selectionLocation: Int? = nil,
        selectionLength: Int? = nil,
        collectTimings: Bool = false
    ) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
        self.kind = kind
        self.keyCode = keyCode
        self.characters = characters
        self.charactersIgnoringModifiers = charactersIgnoringModifiers
        self.modifiers = modifiers
        self.timestamp = timestamp
        self.pageSize = pageSize
        self.context = context
        self.selectionLocation = selectionLocation
        self.selectionLength = selectionLength
        self.collectTimings = collectTimings
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, kind, keyCode, characters, charactersIgnoringModifiers
        case modifiers, timestamp, pageSize, context, selectionLocation, selectionLength, collectTimings
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
        kind = try c.decode(ShellEventKind.self, forKey: .kind)
        keyCode = try c.decode(UInt16.self, forKey: .keyCode)
        characters = try c.decode(String.self, forKey: .characters)
        charactersIgnoringModifiers = try c.decode(String.self, forKey: .charactersIgnoringModifiers)
        modifiers = try c.decode(KeyEventModifiers.self, forKey: .modifiers)
        timestamp = try c.decode(TimeInterval.self, forKey: .timestamp)
        pageSize = try c.decode(Int.self, forKey: .pageSize)
        context = try c.decodeIfPresent(TypingContext.self, forKey: .context)
        selectionLocation = try c.decodeIfPresent(Int.self, forKey: .selectionLocation)
        selectionLength = try c.decodeIfPresent(Int.self, forKey: .selectionLength)
        collectTimings = try c.decodeIfPresent(Bool.self, forKey: .collectTimings) ?? false
    }
}

public enum SessionCommandKind: Sendable, Equatable, Codable {
    case selectCandidate(index: Int)
    case toggleExpanded(pageSize: Int)
    case commitComposition
}

public struct SessionCommandRequest: Sendable, Equatable, Codable {
    public let sessionID: String
    public let generation: UInt64
    public let sequence: UInt64
    public let command: SessionCommandKind
    public let context: TypingContext?

    public init(
        sessionID: String,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        command: SessionCommandKind,
        context: TypingContext? = nil
    ) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
        self.command = command
        self.context = context
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, command, context
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
        command = try c.decode(SessionCommandKind.self, forKey: .command)
        context = try c.decodeIfPresent(TypingContext.self, forKey: .context)
    }
}

public enum SessionLifecycleKind: String, Sendable, Equatable, Codable {
    case activate
    case deactivate
    case reset
}

public struct SessionLifecycleNotification: Sendable, Equatable, Codable {
    public let sessionID: String
    public let generation: UInt64
    public let kind: SessionLifecycleKind

    public init(sessionID: String, kind: SessionLifecycleKind, generation: UInt64 = 0) {
        self.sessionID = sessionID
        self.generation = generation
        self.kind = kind
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, kind
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        kind = try c.decode(SessionLifecycleKind.self, forKey: .kind)
    }
}

public struct MarkedTextUpdate: Sendable, Equatable, Codable {
    public let text: String
    public let utf16CursorLocation: Int
    public let isEditingMidString: Bool

    public static let empty = MarkedTextUpdate(text: "", utf16CursorLocation: 0, isEditingMidString: false)

    public init(text: String, utf16CursorLocation: Int, isEditingMidString: Bool) {
        self.text = text
        self.utf16CursorLocation = utf16CursorLocation
        self.isEditingMidString = isEditingMidString
    }
}

public struct CandidatePanelUpdate: Sendable, Equatable, Codable {
    public let visible: Bool
    /// Display strings only (`CandidateWindowController` needs no decoding metadata).
    public let candidates: [String]
    public let selectedIndex: Int
    public let isExpanded: Bool

    public static let hidden = CandidatePanelUpdate(visible: false, candidates: [], selectedIndex: 0, isExpanded: false)

    public init(visible: Bool, candidates: [String], selectedIndex: Int, isExpanded: Bool) {
        self.visible = visible
        self.candidates = candidates
        self.selectedIndex = selectedIndex
        self.isExpanded = isExpanded
    }
}

public struct CommitTextAction: Sendable, Equatable, Codable {
    public let text: String
    /// Non-zero only for punctuation double-tap flip (replaces `replaceBackwardCount` chars before caret).
    public let replaceBackwardCount: Int

    public init(text: String, replaceBackwardCount: Int = 0) {
        self.text = text
        self.replaceBackwardCount = replaceBackwardCount
    }
}

public enum SessionBufferCommand: Sendable, Equatable, Codable {
    case clear
    case deleteLast(Int)
    case append(String)
}

public struct ShellActionResponse: Sendable, Equatable, Codable {
    public let consumed: Bool
    public let isComposing: Bool
    public let commits: [CommitTextAction]
    public let markedText: MarkedTextUpdate?
    public let candidatePanel: CandidatePanelUpdate?
    public let contextBufferCommands: [SessionBufferCommand]
    public let resetCursorRect: Bool
    public let generation: UInt64
    public let sequence: UInt64
    public let droppedStale: Bool
    public let engineTimings: EngineHandleTimings?

    public init(
        consumed: Bool,
        isComposing: Bool,
        commits: [CommitTextAction] = [],
        markedText: MarkedTextUpdate? = nil,
        candidatePanel: CandidatePanelUpdate? = nil,
        contextBufferCommands: [SessionBufferCommand] = [],
        resetCursorRect: Bool = false,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        droppedStale: Bool = false,
        engineTimings: EngineHandleTimings? = nil
    ) {
        self.consumed = consumed
        self.isComposing = isComposing
        self.commits = commits
        self.markedText = markedText
        self.candidatePanel = candidatePanel
        self.contextBufferCommands = contextBufferCommands
        self.resetCursorRect = resetCursorRect
        self.generation = generation
        self.sequence = sequence
        self.droppedStale = droppedStale
        self.engineTimings = engineTimings
    }

    private enum CodingKeys: String, CodingKey {
        case consumed, isComposing, commits, markedText, candidatePanel, contextBufferCommands
        case resetCursorRect, generation, sequence, droppedStale, engineTimings
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        consumed = try c.decode(Bool.self, forKey: .consumed)
        isComposing = try c.decode(Bool.self, forKey: .isComposing)
        commits = try c.decode([CommitTextAction].self, forKey: .commits)
        markedText = try c.decodeIfPresent(MarkedTextUpdate.self, forKey: .markedText)
        candidatePanel = try c.decodeIfPresent(CandidatePanelUpdate.self, forKey: .candidatePanel)
        contextBufferCommands = try c.decode([SessionBufferCommand].self, forKey: .contextBufferCommands)
        resetCursorRect = try c.decode(Bool.self, forKey: .resetCursorRect)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
        droppedStale = try c.decodeIfPresent(Bool.self, forKey: .droppedStale) ?? false
        engineTimings = try c.decodeIfPresent(EngineHandleTimings.self, forKey: .engineTimings)
    }

    public static func passThrough(isComposing: Bool = false) -> ShellActionResponse {
        ShellActionResponse(consumed: false, isComposing: isComposing)
    }

    public static func staleDropped(generation: UInt64, sequence: UInt64) -> ShellActionResponse {
        ShellActionResponse(
            consumed: false,
            isComposing: false,
            generation: generation,
            sequence: sequence,
            droppedStale: true
        )
    }
}

// MARK: - Candidate Presentation State

public struct CandidatePresentationState: Sendable, Equatable {
    public var candidates: [Candidate] = []
    public var selectedIndex: Int = 0
    public var isExpanded: Bool = false

    public init() {}

    public var activeCandidate: Candidate? {
        selectedIndex < candidates.count ? candidates[selectedIndex] : nil
    }

    public mutating func reset() {
        candidates = []
        selectedIndex = 0
        isExpanded = false
    }

    public mutating func set(_ newCandidates: [Candidate], selectedIndex: Int = 0) {
        self.candidates = newCandidates
        self.selectedIndex = newCandidates.isEmpty ? 0 : min(max(0, selectedIndex), newCandidates.count - 1)
        self.isExpanded = false
    }

    public mutating func applyMove(to newIndex: Int, pageSize: Int) -> Bool {
        let shouldExpand: Bool
        if newIndex >= pageSize && candidates.count > pageSize {
            shouldExpand = true
        } else if newIndex < pageSize {
            shouldExpand = false
        } else {
            shouldExpand = isExpanded
        }
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    public mutating func applyPaginate(to newIndex: Int, pageSize: Int) -> Bool {
        let shouldExpand = (newIndex >= pageSize && candidates.count > pageSize)
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    public mutating func applySetExpanded(_ expanded: Bool, to newIndex: Int, pageSize: Int) -> Bool {
        let effectiveExpanded = expanded && candidates.count > pageSize
        guard effectiveExpanded != isExpanded || newIndex != selectedIndex else { return false }
        isExpanded = effectiveExpanded
        selectedIndex = newIndex
        return true
    }

    public mutating func toggleExpanded(pageSize: Int) -> Bool {
        guard candidates.count > pageSize else { return false }
        isExpanded.toggle()
        if !isExpanded {
            selectedIndex = min(selectedIndex, pageSize - 1)
        }
        return true
    }
}

// MARK: - Out-of-Process Input Session Host

/// Pure, UI-independent state machine host for all IMK sessions.
/// Runs inside `MixedInputEngine.xpc` (and directly in unit tests) so every interaction rule —
/// key routing, backspace priority, partial selection, pagination, punctuation/spacing formatting,
/// learning undo, and friction logging — can be hot-updated via
/// `hot_update_engine.sh` without restarting the thin `MixedInputApp` IMK shell.
public final class InputSessionHost: @unchecked Sendable {
    private struct FeedbackRecord {
        let rawCode: String
        let chosenText: String
        let skippedTopTexts: [String]
    }

    private struct LearnedCommitState {
        let records: [FeedbackRecord]
        let precedingText: String
        let appPrior: AppLanguagePrior
        let committedLength: Int
        var deletedChars: Int
        let timestamp: TimeInterval
    }

    private struct PrefixDecodeCacheKey: Hashable {
        let rawCode: String
        let precedingText: String
        let appPrior: AppLanguagePrior
        let workspaceCollidingTokens: Set<String>
        let limit: Int
        let includePrefixes: Bool
        let cacheVersion: EngineCacheVersion
    }

    private struct SessionState {
        var session = CompositionSession()
        var normalPanel = CandidatePresentationState()
        var pendingEnglishAutoSpace: Bool = false
        var quoteState = PairedQuoteState()
        var punctuationFlipState = PunctuationFlipState()
        var pendingPartialSkippedFeedback: [String: [String]] = [:]
        var prefixDecodeCache: [PrefixDecodeCacheKey: [Candidate]] = [:]
        var lastLearnedCommit: LearnedCommitState?
        var recentUndoneCommit: (rawCode: String, text: String, timestamp: TimeInterval)?
        var lastCommitTop5: [String] = []
        var lastCommitChosenRank: Int = 0
        var sessionBaseContext: TypingContext?
        var lastActiveTime: TimeInterval = 0
        var generation: UInt64 = 0
        var lastSequence: UInt64 = 0
    }

    private struct ResponseBuilder {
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
    }

    private let lock = NSLock()
    private var sessions: [String: SessionState] = [:]
    private var activeGenerationBySession: [String: UInt64] = [:]
    private var settings: AppSettingsSnapshot

    private let engineProvider: @Sendable () -> (any InputEngine)?
    private let workspaceCollidingProvider: @Sendable () -> Set<String>
    private let onCommittedWorkspaceText: @Sendable (String) -> Void
    private let onRefreshWorkspace: @Sendable () -> Void
    private let frictionLogger: FrictionLogger?
    private let nowProvider: @Sendable () -> TimeInterval
    private let maxSessions: Int

    public init(
        settings: AppSettingsSnapshot = AppSettingsSnapshot(),
        engineProvider: @escaping @Sendable () -> (any InputEngine)?,
        workspaceCollidingProvider: @escaping @Sendable () -> Set<String> = { [] },
        onCommittedWorkspaceText: @escaping @Sendable (String) -> Void = { _ in },
        onRefreshWorkspace: @escaping @Sendable () -> Void = {},
        frictionLogger: FrictionLogger? = nil,
        nowProvider: @escaping @Sendable () -> TimeInterval = { Date().timeIntervalSinceReferenceDate },
        maxSessions: Int = 64
    ) {
        self.settings = settings
        self.engineProvider = engineProvider
        self.workspaceCollidingProvider = workspaceCollidingProvider
        self.onCommittedWorkspaceText = onCommittedWorkspaceText
        self.onRefreshWorkspace = onRefreshWorkspace
        self.frictionLogger = frictionLogger
        self.nowProvider = nowProvider
        self.maxSessions = max(4, maxSessions)
    }

    public func updateSettings(_ newSettings: AppSettingsSnapshot) {
        lock.withLock {
            settings = newSettings
        }
    }

    // MARK: - Public Event Entrypoints

    public func handleKeyEvent(_ event: ShellKeyEvent) -> ShellActionResponse {
        let spState = InteractionSignposts.begin("EngineHandleKeyEvent", generation: event.generation, sequence: event.sequence)
        let tStart = event.collectTimings ? DispatchTime.now().uptimeNanoseconds : 0
        lock.lock()
        let tLocked = event.collectTimings ? DispatchTime.now().uptimeNanoseconds : 0
        defer { lock.unlock() }

        guard var state = resolveVersionedSessionLocked(
            id: event.sessionID,
            generation: event.generation,
            sequence: event.sequence
        ) else {
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_dropped")
            return .staleDropped(generation: event.generation, sequence: event.sequence)
        }
        var builder = ResponseBuilder()

        switch event.kind {
        case .keyDown:
            let hasShift = event.modifiers.contains(.shift)
            let hasControl = event.modifiers.contains(.control)
            let hasOption = event.modifiers.contains(.option)
            let hasCommand = event.modifiers.contains(.command)
            let hasCapsLock = event.modifiers.contains(.capsLock)

            let allowOptionDigit = state.session.isComposing
                && hasOption
                && !hasCommand
                && !hasControl
                && !hasShift
                && CompositionKeyRouter.literalDigit(
                    keyCode: event.keyCode,
                    charactersIgnoringModifiers: event.charactersIgnoringModifiers
                ) != nil
            let hasBlockedMods = hasCommand
                || hasControl
                || (hasOption && !allowOptionDigit)
            let pageSize = max(1, event.pageSize)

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
                && state.normalPanel.selectedIndex < pageSize
                && charBeforeCursor != nil
                && charBeforeCursor != "-"
                && (topCandidateIsEnglish || tailSegmentIsEnglish || tailCharIsTechOrDigit || hasEnglishTailInTop3)

            let action = CompositionKeyRouter.route(
                keyCode: event.keyCode,
                characters: event.characters,
                hasCommandControlOption: hasBlockedMods,
                isComposing: state.session.isComposing,
                rawBufferLastChar: charBeforeCursor,
                candidateCount: state.normalPanel.candidates.count,
                selectedIndex: state.normalPanel.selectedIndex,
                pageSize: pageSize,
                isCapsLockOn: hasCapsLock,
                isExpanded: state.normalPanel.isExpanded,
                hasShift: hasShift,
                hasControl: hasControl,
                hasOption: hasOption,
                charactersIgnoringModifiers: event.charactersIgnoringModifiers,
                allowHyphenInToken: allowHyphenInToken,
                isCursorAtEnd: state.session.cursorOffset >= state.session.remainingRawCode.count
            )

            switch action {
            case .passThrough:
                // Symmetric Pangu spacing for idle ASCII digits typed directly after CJK
                // (e.g. `大概` + `5` + `分钟` -> `大概 5 分钟`, not `大概5 分钟`).
                if !state.session.isComposing,
                   settings.enablePanguSpacing,
                   !hasShift, !hasCommand, !hasControl, !hasOption, !hasCapsLock,
                   event.characters.count == 1,
                   let digit = event.characters.first,
                   digit.isASCII && digit.isNumber,
                   let preceding = event.context?.precedingText,
                   !preceding.isEmpty {
                    let formatted = currentFormatterLocked().formatForCommit(
                        candidateText: String(digit),
                        precedingText: preceding,
                        pendingEnglishAutoSpace: false
                    )
                    if formatted != String(digit) {
                        state.punctuationFlipState.reset()
                        state.pendingEnglishAutoSpace = false
                        state.lastLearnedCommit = nil
                        builder.commits.append(CommitTextAction(text: formatted))
                        builder.contextBufferCommands.append(.append(formatted))
                        builder.consumed = true
                        break
                    }
                }
                state.punctuationFlipState.reset()
                let effect = CompositionKeyRouter.passThroughEffect(
                    keyCode: event.keyCode,
                    characters: event.characters,
                    hasCommand: hasCommand,
                    hasControl: hasControl,
                    hasOption: hasOption
                )
                if effect.clearsPendingEnglishAutoSpace {
                    state.pendingEnglishAutoSpace = false
                }
                if effect.triggersBackspaceUndo {
                    handlePostCommitBackspaceUndoLocked(state: &state)
                } else {
                    state.lastLearnedCommit = nil
                }
                if effect.resetsQuoteState {
                    state.quoteState.reset()
                }
                switch effect.sessionBufferUpdate {
                case .none:
                    break
                case .clear:
                    builder.contextBufferCommands.append(.clear)
                case .deleteLast(let count):
                    builder.contextBufferCommands.append(.deleteLast(count))
                case .append(let text):
                    builder.contextBufferCommands.append(.append(text))
                }
                builder.consumed = false

            case .deleteHighlightedCandidate:
                state.punctuationFlipState.reset()
                forgetHighlightedCandidateLocked(state: &state, fallbackContext: event.context, builder: &builder)
                builder.consumed = true

            case .backspace:
                state.punctuationFlipState.reset()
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
                    refreshCandidatesLocked(state: &state, fallbackContext: event.context, builder: &builder)
                }
                builder.consumed = true

            case .forwardDelete:
                state.punctuationFlipState.reset()
                state.pendingEnglishAutoSpace = false
                state.lastLearnedCommit = nil
                if state.session.forwardDelete() {
                    refreshCandidatesLocked(state: &state, fallbackContext: event.context, builder: &builder)
                }
                builder.consumed = true

            case .moveCursorLeft:
                state.punctuationFlipState.reset()
                if state.session.moveCursorLeft() {
                    refreshCandidatesLocked(state: &state, fallbackContext: event.context, builder: &builder)
                }
                builder.consumed = true

            case .moveCursorRight:
                state.punctuationFlipState.reset()
                if state.session.moveCursorRight() {
                    refreshCandidatesLocked(state: &state, fallbackContext: event.context, builder: &builder)
                }
                builder.consumed = true

            case .clearComposition:
                state.punctuationFlipState.reset()
                clearCompositionLocked(state: &state, builder: &builder)
                builder.consumed = true

            case .commitSelected:
                state.punctuationFlipState.reset()
                selectCandidateLocked(at: state.normalPanel.selectedIndex, state: &state, fallbackContext: event.context, builder: &builder)
                builder.consumed = true

            case .commitRawBuffer:
                state.punctuationFlipState.reset()
                let result = state.session.commitRawAll(formatter: currentFormatterLocked())
                finalizeCommitResultLocked(result, state: &state, fallbackContext: event.context, recordLearning: false, builder: &builder)
                builder.consumed = true

            case .moveSelection(let newIndex):
                state.punctuationFlipState.reset()
                if state.normalPanel.applyMove(to: newIndex, pageSize: pageSize) {
                    presentActivePanelLocked(state: state, builder: &builder)
                }
                builder.consumed = true

            case .paginate(let newIndex):
                state.punctuationFlipState.reset()
                if state.normalPanel.applyPaginate(to: newIndex, pageSize: pageSize) {
                    presentActivePanelLocked(state: state, builder: &builder)
                }
                builder.consumed = true

            case .setExpanded(let expanded, let newIndex):
                state.punctuationFlipState.reset()
                if state.normalPanel.applySetExpanded(expanded, to: newIndex, pageSize: pageSize) {
                    presentActivePanelLocked(state: state, builder: &builder)
                }
                builder.consumed = true

            case .selectCandidate(let index):
                state.punctuationFlipState.reset()
                selectCandidateLocked(at: index, state: &state, fallbackContext: event.context, builder: &builder)
                builder.consumed = true

            case .appendRawChar(let ch):
                state.punctuationFlipState.reset()
                state.lastLearnedCommit = nil
                if state.sessionBaseContext == nil, let ctx = event.context {
                    state.sessionBaseContext = ctx
                }
                state.session.append(ch)
                refreshCandidatesLocked(state: &state, fallbackContext: event.context, builder: &builder)
                builder.consumed = true

            case .handlePunctuation(let ch):
                state.lastLearnedCommit = nil
                let wasComposing = state.session.isComposing
                var postCommitContext = event.context ?? state.sessionBaseContext ?? TypingContext()
                if wasComposing {
                    let baseCtx = state.sessionBaseContext ?? event.context ?? TypingContext()
                    let committedOutput = commitAllCompositionLocked(
                        state: &state,
                        fallbackContext: event.context,
                        builder: &builder
                    )
                    postCommitContext = baseCtx.appendingPrecedingText(committedOutput)
                    state.punctuationFlipState.reset()
                }
                state.pendingEnglishAutoSpace = false

                if settings.enablePunctuationTapFlip,
                   !wasComposing,
                   let flip = state.punctuationFlipState.tryFlip(key: ch, now: event.timestamp),
                   let selLoc = event.selectionLocation,
                   let selLen = event.selectionLength,
                   selLen == 0,
                   selLoc >= flip.deleteCount {
                    builder.commits.append(CommitTextAction(text: flip.replacement, replaceBackwardCount: flip.deleteCount))
                    builder.contextBufferCommands.append(.deleteLast(flip.deleteCount))
                    builder.contextBufferCommands.append(.append(flip.replacement))
                    if settings.enableFrictionLogging {
                        frictionLogger?.log(
                            type: .punctuationFlip,
                            context: postCommitContext,
                            rawCode: String(ch),
                            chosenText: flip.replacement
                        )
                    }
                    builder.consumed = true
                    saveSessionLocked(state, id: event.sessionID)
                    return makeResponse(from: builder, state: state)
                }

                let punct = currentFormatterLocked().formatPunctuation(
                    ch,
                    precedingText: postCommitContext.precedingText,
                    quoteState: &state.quoteState,
                    appPrior: postCommitContext.appPrior
                )
                builder.commits.append(CommitTextAction(text: punct))
                builder.contextBufferCommands.append(.append(punct))
                if settings.enablePunctuationTapFlip {
                    state.punctuationFlipState.record(key: ch, emitted: punct, timestamp: event.timestamp)
                } else {
                    state.punctuationFlipState.reset()
                }
                builder.consumed = true
            }

            saveSessionLocked(state, id: event.sessionID)
            let timings: EngineHandleTimings?
            if event.collectTimings {
                let tEnd = DispatchTime.now().uptimeNanoseconds
                timings = EngineHandleTimings(
                    totalUs: Double(tEnd &- tStart) / 1_000.0,
                    lockWaitUs: Double(tLocked &- tStart) / 1_000.0,
                    decodeUs: Double(builder.decodeNs) / 1_000.0,
                    stage1AneUs: Double(builder.stageTimings.stage1AneNs) / 1_000.0,
                    stage1BeamUs: Double(builder.stageTimings.stage1BeamNs) / 1_000.0,
                    rescorerUs: Double(builder.stageTimings.rescorerNs) / 1_000.0,
                    postRankUs: Double(builder.stageTimings.postRankNs) / 1_000.0,
                    prefixUs: Double(builder.stageTimings.prefixNs) / 1_000.0,
                    candidateCount: builder.candidateCount,
                    cacheHit: builder.cacheHit,
                    rescorerBucket: builder.stageTimings.rescorerStats?.bucketName,
                    rescorerPrefixTokens: builder.stageTimings.rescorerStats?.prefixTokens,
                    rescorerUsedNodes: builder.stageTimings.rescorerStats?.usedNodes,
                    rescorerUsedEdges: builder.stageTimings.rescorerStats?.usedEdges,
                    rescorerChunkCount: builder.stageTimings.rescorerStats?.chunkCount
                )
            } else {
                timings = nil
            }
            InteractionSignposts.end(
                "EngineHandleKeyEvent",
                spState,
                detail: "consumed=\(builder.consumed) cands=\(builder.candidateCount)"
            )
            return makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
        }
    }

    public func handleSessionCommand(_ request: SessionCommandRequest) -> ShellActionResponse {
        let spState = InteractionSignposts.begin("EngineHandleCommand", generation: request.generation, sequence: request.sequence)
        lock.lock()
        defer { lock.unlock() }

        guard var state = resolveVersionedSessionLocked(
            id: request.sessionID,
            generation: request.generation,
            sequence: request.sequence
        ) else {
            InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_dropped")
            return .staleDropped(generation: request.generation, sequence: request.sequence)
        }
        var builder = ResponseBuilder()

        switch request.command {
        case .selectCandidate(let index):
            state.punctuationFlipState.reset()
            selectCandidateLocked(at: index, state: &state, fallbackContext: request.context, builder: &builder)
            builder.consumed = true

        case .toggleExpanded(let pageSize):
            if state.normalPanel.toggleExpanded(pageSize: max(1, pageSize)) {
                presentActivePanelLocked(state: state, builder: &builder)
            }
            builder.consumed = true

        case .commitComposition:
            state.punctuationFlipState.reset()
            if state.session.isComposing {
                _ = commitAllCompositionLocked(state: &state, fallbackContext: request.context, builder: &builder)
            }
            state.pendingEnglishAutoSpace = false
            builder.consumed = true
        }

        saveSessionLocked(state, id: request.sessionID)
        InteractionSignposts.end("EngineHandleCommand", spState, detail: "ok")
        return makeResponse(
            from: builder,
            state: state,
            generation: request.generation,
            sequence: request.sequence
        )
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
                    sessions.removeValue(forKey: notification.sessionID)
                }
                var state = fetchSessionLocked(id: notification.sessionID)
                state.generation = effectiveGen
                state.lastSequence = 0
                state.sessionBaseContext = nil
                state.punctuationFlipState.reset()
                saveSessionLocked(state, id: notification.sessionID)
                return true

            case .deactivate, .reset:
                sessions.removeValue(forKey: notification.sessionID)
                return false
            }
        }
        if shouldRefreshWorkspace {
            onRefreshWorkspace()
        }
    }

    // MARK: - Internal Helpers (Caller Holds `lock`)

    private func resolveVersionedSessionLocked(
        id: String,
        generation: UInt64,
        sequence: UInt64
    ) -> SessionState? {
        if generation > 0 {
            let currentGen = activeGenerationBySession[id] ?? 0
            if generation < currentGen {
                return nil
            }
            if generation > currentGen {
                activeGenerationBySession[id] = generation
                sessions.removeValue(forKey: id)
                var fresh = SessionState()
                fresh.generation = generation
                fresh.lastSequence = sequence
                fresh.lastActiveTime = nowProvider()
                return fresh
            }
            var existing = fetchSessionLocked(id: id)
            existing.generation = generation
            if sequence > 0 && sequence <= existing.lastSequence {
                return nil
            }
            if sequence > 0 {
                existing.lastSequence = sequence
            }
            return existing
        }
        return fetchSessionLocked(id: id)
    }

    private func fetchSessionLocked(id: String) -> SessionState {
        if var existing = sessions[id] {
            existing.lastActiveTime = nowProvider()
            return existing
        }
        var fresh = SessionState()
        fresh.lastActiveTime = nowProvider()
        return fresh
    }

    private func saveSessionLocked(_ state: SessionState, id: String) {
        var updated = state
        updated.lastActiveTime = nowProvider()
        sessions[id] = updated
        if sessions.count > maxSessions {
            // Evict oldest non-composing session first; fall back to absolute oldest if all are composing.
            let candidateToEvict = sessions
                .filter { $0.key != id && !$0.value.session.isComposing }
                .min(by: { $0.value.lastActiveTime < $1.value.lastActiveTime })
                ?? sessions
                    .filter { $0.key != id }
                    .min(by: { $0.value.lastActiveTime < $1.value.lastActiveTime })
            if let victim = candidateToEvict?.key {
                sessions.removeValue(forKey: victim)
                activeGenerationBySession.removeValue(forKey: victim)
            }
        }
    }

    private func currentFormatterLocked() -> MixedTextFormatter {
        MixedTextFormatter(settings: settings.formattingSettings)
    }

    private func makeResponse(
        from builder: ResponseBuilder,
        state: SessionState,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        engineTimings: EngineHandleTimings? = nil
    ) -> ShellActionResponse {
        ShellActionResponse(
            consumed: builder.consumed,
            isComposing: state.session.isComposing,
            commits: builder.commits,
            markedText: builder.markedText,
            candidatePanel: builder.candidatePanel,
            contextBufferCommands: builder.contextBufferCommands,
            resetCursorRect: builder.resetCursorRect,
            generation: generation,
            sequence: sequence,
            droppedStale: false,
            engineTimings: engineTimings
        )
    }

    private func refreshCandidatesLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder
    ) {
        if !state.session.isComposing {
            clearCompositionLocked(state: &state, builder: &builder)
            return
        }

        let formatter = currentFormatterLocked()
        let lockedPrefix = state.session.lockedText(formatter: formatter)
        let baseCtx: TypingContext
        if let cached = state.sessionBaseContext {
            baseCtx = cached
        } else {
            let captured = fallbackContext ?? TypingContext()
            state.sessionBaseContext = captured
            baseCtx = captured
        }
        var ctx = baseCtx.appendingPrecedingText(lockedPrefix)
        if ctx.workspaceCollidingTokens.isEmpty {
            let colliding = workspaceCollidingProvider()
            if !colliding.isEmpty {
                ctx = ctx.withWorkspaceColliding(colliding)
            }
        }

        let decodeCode = state.session.activeDecodeCode
        let decoded: [Candidate]
        let decSp = InteractionSignposts.begin("EngineDecode", generation: state.generation, sequence: state.lastSequence)
        let tDec0 = DispatchTime.now().uptimeNanoseconds
        var hitCache = false
        if let engine = engineProvider() {
            let cacheKey: PrefixDecodeCacheKey? = engine.cacheVersion.map { ver in
                PrefixDecodeCacheKey(
                    rawCode: decodeCode,
                    precedingText: ctx.precedingText,
                    appPrior: ctx.appPrior,
                    workspaceCollidingTokens: ctx.workspaceCollidingTokens,
                    limit: 210,
                    includePrefixes: true,
                    cacheVersion: ver
                )
            }
            if let cacheKey, let cached = state.prefixDecodeCache[cacheKey] {
                decoded = cached
                hitCache = true
            } else {
                if let neural = engine as? NeuralEngine {
                    let rescorerGenBefore = neural.rescorer?.lastCallStats?.generation ?? 0
                    let (cands, st) = neural.decodeWithTimings(
                        rawCode: decodeCode,
                        context: ctx,
                        limit: 210,
                        includePrefixes: true
                    )
                    var capturedTimings = st
                    if let postStats = neural.rescorer?.lastCallStats, postStats.generation != rescorerGenBefore {
                        capturedTimings.rescorerStats = postStats
                    }
                    decoded = cands
                    builder.stageTimings = capturedTimings
                } else if let lex = engine as? LexiconEngine {
                    let (cands, st) = lex.decodeWithTimings(
                        rawCode: decodeCode,
                        context: ctx,
                        limit: 210,
                        includePrefixes: true
                    )
                    decoded = cands
                    builder.stageTimings = st
                } else {
                    decoded = engine.decode(
                        rawCode: decodeCode,
                        context: ctx,
                        limit: 210,
                        includePrefixes: true
                    )
                }
                if let cacheKey {
                    if state.prefixDecodeCache.count >= 64 {
                        state.prefixDecodeCache.removeAll(keepingCapacity: true)
                    }
                    state.prefixDecodeCache[cacheKey] = decoded
                }
            }
        } else {
            decoded = Self.fallbackCandidates(rawCode: decodeCode)
        }
        builder.decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0
        builder.candidateCount = decoded.count
        builder.cacheHit = hitCache
        let st = builder.stageTimings
        let s1aMs = Double(st.stage1AneNs) / 1_000_000.0
        let s1bMs = Double(st.stage1BeamNs) / 1_000_000.0
        let fbwMs = Double(st.fallbackWaitNs) / 1_000_000.0
        let rescMs = Double(st.rescorerNs) / 1_000_000.0
        let prkMs = Double(st.postRankNs) / 1_000_000.0
        let pfxMs = Double(st.prefixNs) / 1_000_000.0
        #if os(macOS)
        let qosRaw = qos_class_self().rawValue
        #else
        let qosRaw: UInt32 = 0
        #endif
        var decDetail = String(
            format: "len=%d cands=%d cache_hit=%d s1a=%.1f s1b=%.1f fbw=%.1f resc=%.1f prk=%.1f pfx=%.1f qos=0x%x",
            decodeCode.count, decoded.count, hitCache ? 1 : 0, s1aMs, s1bMs, fbwMs, rescMs, prkMs, pfxMs, qosRaw
        )
        if let rs = st.rescorerStats {
            decDetail += " bucket=\(rs.bucketName)(\(rs.bucketSeqLen):\(rs.bucketMaxEdges)) P=\(rs.prefixTokens) nodes=\(rs.usedNodes) edges=\(rs.usedEdges) chunks=\(rs.chunkCount)"
        }
        InteractionSignposts.end("EngineDecode", decSp, detail: decDetail)
        state.normalPanel.set(decoded)
        presentActivePanelLocked(state: state, builder: &builder)
    }

    private func makeMarkedTextUpdateLocked(state: SessionState) -> MarkedTextUpdate {
        let lockedPrefix = state.session.lockedText(formatter: currentFormatterLocked())
        let preedit = PreeditFormatter.formatWithCursor(
            lockedPrefix: lockedPrefix,
            remainingRawCode: state.session.remainingRawCode,
            cursorOffset: state.session.cursorOffset,
            candidate: state.normalPanel.activeCandidate
        )
        let isEditingMidString = state.session.cursorOffset < state.session.remainingRawCode.count
        return MarkedTextUpdate(
            text: preedit.text,
            utf16CursorLocation: preedit.utf16CursorLocation,
            isEditingMidString: isEditingMidString
        )
    }

    private func presentActivePanelLocked(
        state: SessionState,
        builder: inout ResponseBuilder
    ) {
        builder.markedText = makeMarkedTextUpdateLocked(state: state)
        let texts = state.normalPanel.candidates.map(\.text)
        builder.candidatePanel = CandidatePanelUpdate(
            visible: !texts.isEmpty,
            candidates: texts,
            selectedIndex: state.normalPanel.selectedIndex,
            isExpanded: state.normalPanel.isExpanded
        )
    }

    private func selectCandidateLocked(
        at index: Int,
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder
    ) {
        let formatter = currentFormatterLocked()
        guard index < state.normalPanel.candidates.count else {
            let result = state.session.commitRawAll(formatter: formatter)
            finalizeCommitResultLocked(result, state: &state, fallbackContext: fallbackContext, recordLearning: false, builder: &builder)
            return
        }
        let chosen = state.normalPanel.candidates[index]
        let skippedTopTexts = skippedSameSpanTexts(in: state.normalPanel, before: index, consumedCodeLength: chosen.consumedCodeLength)
        let consumedLen = max(1, min(chosen.consumedCodeLength, state.session.remainingRawCode.count))
        let stepRawCode = String(state.session.remainingRawCode.prefix(consumedLen)).lowercased()
        state.lastCommitTop5 = Array(state.normalPanel.candidates.prefix(5).map(\.text))
        state.lastCommitChosenRank = index

        switch state.session.select(candidate: chosen, formatter: formatter) {
        case .partialLocked:
            if !skippedTopTexts.isEmpty {
                state.pendingPartialSkippedFeedback[feedbackKey(rawCode: stepRawCode, text: chosen.text)] = skippedTopTexts
            }
            refreshCandidatesLocked(state: &state, fallbackContext: fallbackContext, builder: &builder)
        case .committed(let result):
            finalizeCommitResultLocked(
                result,
                state: &state,
                fallbackContext: fallbackContext,
                recordLearning: true,
                finalStepSkipped: skippedTopTexts,
                finalStepRawCode: stepRawCode,
                finalStepText: chosen.text,
                builder: &builder
            )
        }
    }

    @discardableResult
    private func commitAllCompositionLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder
    ) -> String {
        let isViewingPrefixOnly = state.session.activeDecodeCode.count < state.session.remainingRawCode.count
        var highlighted = isViewingPrefixOnly ? nil : state.normalPanel.activeCandidate
        var fullSpanFallback = isViewingPrefixOnly
            ? nil
            : state.normalPanel.candidates.first(where: { !$0.isPartial && $0.consumedCodeLength >= state.session.remainingRawCode.count })

        if isViewingPrefixOnly, !state.session.remainingRawCode.isEmpty {
            let formatter = currentFormatterLocked()
            let lockedPrefix = state.session.lockedText(formatter: formatter)
            let baseCtx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
            var ctx = baseCtx.appendingPrecedingText(lockedPrefix)
            if ctx.workspaceCollidingTokens.isEmpty {
                let colliding = workspaceCollidingProvider()
                if !colliding.isEmpty {
                    ctx = ctx.withWorkspaceColliding(colliding)
                }
            }
            if let engine = engineProvider() {
                let fullDecoded: [Candidate]
                if let ver = engine.cacheVersion,
                   let cached = state.prefixDecodeCache[
                       PrefixDecodeCacheKey(
                           rawCode: state.session.remainingRawCode,
                           precedingText: ctx.precedingText,
                           appPrior: ctx.appPrior,
                           workspaceCollidingTokens: ctx.workspaceCollidingTokens,
                           limit: 210,
                           includePrefixes: true,
                           cacheVersion: ver
                       )
                   ] {
                    fullDecoded = cached
                } else {
                    fullDecoded = engine.decode(
                        rawCode: state.session.remainingRawCode,
                        context: ctx,
                        limit: 5,
                        includePrefixes: false
                    )
                }
                fullSpanFallback = fullDecoded.first(where: { !$0.isPartial && $0.consumedCodeLength >= state.session.remainingRawCode.count })
                highlighted = fullSpanFallback
            }
        }

        let usedHighlighted = !isViewingPrefixOnly
            && highlighted != nil
            && !(highlighted?.isPartial ?? true)
            && (highlighted?.consumedCodeLength ?? 0) >= state.session.remainingRawCode.count
        let skippedTopTexts = (usedHighlighted && state.normalPanel.selectedIndex > 0)
            ? highlighted.map {
                skippedSameSpanTexts(
                    in: state.normalPanel,
                    before: state.normalPanel.selectedIndex,
                    consumedCodeLength: $0.consumedCodeLength
                )
            } ?? []
            : []
        let stepRawCode = state.session.remainingRawCode.lowercased()
        let stepText = usedHighlighted ? (highlighted?.text ?? "") : (fullSpanFallback?.text ?? "")

        let result = state.session.commitAll(
            highlighted: highlighted,
            fullSpanFallback: fullSpanFallback,
            formatter: currentFormatterLocked()
        )
        return finalizeCommitResultLocked(
            result,
            state: &state,
            fallbackContext: fallbackContext,
            recordLearning: true,
            finalStepSkipped: skippedTopTexts,
            finalStepRawCode: stepRawCode,
            finalStepText: stepText,
            builder: &builder
        )
    }

    @discardableResult
    private func finalizeCommitResultLocked(
        _ result: CompositionCommitResult,
        state: inout SessionState,
        fallbackContext: TypingContext?,
        recordLearning: Bool,
        finalStepSkipped: [String] = [],
        finalStepRawCode: String = "",
        finalStepText: String = "",
        builder: inout ResponseBuilder
    ) -> String {
        let ctx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
        let finalOutput = currentFormatterLocked().formatForCommit(
            candidateText: result.text,
            precedingText: ctx.precedingText,
            pendingEnglishAutoSpace: state.pendingEnglishAutoSpace
        )

        builder.commits.append(CommitTextAction(text: finalOutput))
        builder.contextBufferCommands.append(.append(finalOutput))
        onCommittedWorkspaceText(finalOutput)

        if recordLearning && !result.learnedSelections.isEmpty {
            var feedbackRecords: [FeedbackRecord] = []
            feedbackRecords.reserveCapacity(result.learnedSelections.count)
            let engine = engineProvider()

            for (idx, learned) in result.learnedSelections.enumerated() {
                let key = feedbackKey(rawCode: learned.rawCode, text: learned.text)
                var skipped = state.pendingPartialSkippedFeedback[key] ?? []
                let canApplyFinalStepSkipped = (!result.wasIncremental && idx == 0)
                    || (learned.rawCode == finalStepRawCode && learned.text == finalStepText)
                if skipped.isEmpty,
                   !finalStepSkipped.isEmpty,
                   canApplyFinalStepSkipped {
                    skipped = finalStepSkipped
                }
                engine?.recordSelectionWithFeedback(
                    rawCode: learned.rawCode,
                    chosenText: learned.text,
                    skippedTopTexts: skipped,
                    precedingText: ctx.precedingText,
                    appPrior: ctx.appPrior
                )
                feedbackRecords.append(
                    FeedbackRecord(rawCode: learned.rawCode, chosenText: learned.text, skippedTopTexts: skipped)
                )
            }

            let nowTs = nowProvider()
            state.lastLearnedCommit = LearnedCommitState(
                records: feedbackRecords,
                precedingText: ctx.precedingText,
                appPrior: ctx.appPrior,
                committedLength: max(result.text.count, 1),
                deletedChars: 0,
                timestamp: nowTs
            )

            if settings.enableFrictionLogging,
               let primary = result.learnedSelections.first {
                if let undone = state.recentUndoneCommit, nowTs - undone.timestamp <= 8.0 {
                    frictionLogger?.log(
                        type: .backspaceRetype,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank,
                        wrongRawCode: undone.rawCode,
                        wrongText: undone.text
                    )
                    state.recentUndoneCommit = nil
                } else if result.wasIncremental {
                    frictionLogger?.log(
                        type: .multiStepCompose,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank
                    )
                } else if state.lastCommitChosenRank > 0 {
                    frictionLogger?.log(
                        type: .nonTop1Select,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank
                    )
                }
            }
        } else {
            state.lastLearnedCommit = nil
        }

        state.pendingEnglishAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(result.text)
        clearCompositionLocked(state: &state, builder: &builder)
        return finalOutput
    }

    private func handlePostCommitBackspaceUndoLocked(state: inout SessionState) {
        guard var pending = state.lastLearnedCommit else { return }
        let now = nowProvider()
        guard now - pending.timestamp <= 4.0 else {
            state.lastLearnedCommit = nil
            return
        }
        pending.deletedChars += 1
        if pending.deletedChars >= pending.committedLength {
            let engine = engineProvider()
            for record in pending.records {
                engine?.revertSelectionWithFeedback(
                    rawCode: record.rawCode,
                    chosenText: record.chosenText,
                    skippedTopTexts: record.skippedTopTexts,
                    precedingText: pending.precedingText,
                    appPrior: pending.appPrior
                )
            }
            if let first = pending.records.first {
                state.recentUndoneCommit = (rawCode: first.rawCode, text: first.chosenText, timestamp: now)
            }
            state.lastLearnedCommit = nil
        } else {
            state.lastLearnedCommit = pending
        }
    }

    private func forgetHighlightedCandidateLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder
    ) {
        guard state.session.isComposing, let chosen = state.normalPanel.activeCandidate else { return }
        let consumedLen = min(max(chosen.consumedCodeLength, 1), state.session.remainingRawCode.count)
        let rawSlice = String(state.session.remainingRawCode.prefix(consumedLen))
        if settings.enableFrictionLogging {
            let lockedPrefix = state.session.lockedText(formatter: currentFormatterLocked())
            let ctx = (state.sessionBaseContext ?? fallbackContext ?? TypingContext()).appendingPrecedingText(lockedPrefix)
            frictionLogger?.log(
                type: .forgetCandidate,
                context: ctx,
                rawCode: rawSlice,
                topCandidates: Array(state.normalPanel.candidates.prefix(5).map(\.text)),
                chosenText: chosen.text,
                chosenRank: state.normalPanel.selectedIndex
            )
        }
        engineProvider()?.forgetSelection(rawCode: rawSlice, selectedText: chosen.text)
        state.prefixDecodeCache.removeAll(keepingCapacity: true)
        refreshCandidatesLocked(state: &state, fallbackContext: fallbackContext, builder: &builder)
    }

    private func clearCompositionLocked(state: inout SessionState, builder: inout ResponseBuilder) {
        state.session.clear()
        state.sessionBaseContext = nil
        state.normalPanel.reset()
        state.pendingPartialSkippedFeedback.removeAll()
        state.prefixDecodeCache.removeAll(keepingCapacity: true)
        builder.markedText = .empty
        builder.candidatePanel = .hidden
        builder.resetCursorRect = true
    }

    private func skippedSameSpanTexts(
        in panel: CandidatePresentationState,
        before index: Int,
        consumedCodeLength: Int
    ) -> [String] {
        guard index > 0 else { return [] }
        return Array(
            panel.candidates.prefix(index)
                .filter { $0.consumedCodeLength == consumedCodeLength }
                .prefix(2)
                .map(\.text)
        )
    }

    private func feedbackKey(rawCode: String, text: String) -> String {
        "\(rawCode.lowercased())\u{0}\(text)"
    }

    private static func fallbackCandidates(rawCode: String) -> [Candidate] {
        guard !rawCode.isEmpty else { return [] }
        return [
            Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 0.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )
        ]
    }
}
