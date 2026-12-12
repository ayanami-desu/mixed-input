import Foundation
import os
#if os(macOS)
import Darwin
#endif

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
    public let barrierWaited: Bool
    public let barrierWaitUs: Double
    public let barrierTimedOut: Bool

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
        rescorerChunkCount: Int? = nil,
        barrierWaited: Bool = false,
        barrierWaitUs: Double = 0,
        barrierTimedOut: Bool = false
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
        self.barrierWaited = barrierWaited
        self.barrierWaitUs = barrierWaitUs
        self.barrierTimedOut = barrierTimedOut
    }

    private enum CodingKeys: String, CodingKey {
        case totalUs, lockWaitUs, decodeUs, stage1AneUs, stage1BeamUs, rescorerUs, postRankUs, prefixUs, candidateCount, cacheHit
        case rescorerBucket, rescorerPrefixTokens, rescorerUsedNodes, rescorerUsedEdges, rescorerChunkCount
        case barrierWaited, barrierWaitUs, barrierTimedOut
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
        barrierWaited = try c.decodeIfPresent(Bool.self, forKey: .barrierWaited) ?? false
        barrierWaitUs = try c.decodeIfPresent(Double.self, forKey: .barrierWaitUs) ?? 0
        barrierTimedOut = try c.decodeIfPresent(Bool.self, forKey: .barrierTimedOut) ?? false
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

public struct AwaitCandidatesRequest: Sendable, Equatable, Codable {
    public let sessionID: String
    public let generation: UInt64
    public let sequence: UInt64
    public let collectTimings: Bool

    public init(
        sessionID: String,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        collectTimings: Bool = false
    ) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
        self.collectTimings = collectTimings
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, collectTimings
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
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
    public let expectedPanelVersion: UInt64?

    public init(
        sessionID: String,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        command: SessionCommandKind,
        context: TypingContext? = nil,
        expectedPanelVersion: UInt64? = nil
    ) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
        self.command = command
        self.context = context
        self.expectedPanelVersion = expectedPanelVersion
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, command, context, expectedPanelVersion
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
        command = try c.decode(SessionCommandKind.self, forKey: .command)
        context = try c.decodeIfPresent(TypingContext.self, forKey: .context)
        expectedPanelVersion = try c.decodeIfPresent(UInt64.self, forKey: .expectedPanelVersion)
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
    public let candidatesPending: Bool
    public let panelVersion: UInt64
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
        candidatesPending: Bool = false,
        panelVersion: UInt64 = 0,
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
        self.candidatesPending = candidatesPending
        self.panelVersion = panelVersion
        self.engineTimings = engineTimings
    }

    private enum CodingKeys: String, CodingKey {
        case consumed, isComposing, commits, markedText, candidatePanel, contextBufferCommands
        case resetCursorRect, generation, sequence, droppedStale, candidatesPending, panelVersion, engineTimings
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
        candidatesPending = try c.decodeIfPresent(Bool.self, forKey: .candidatesPending) ?? false
        panelVersion = try c.decodeIfPresent(UInt64.self, forKey: .panelVersion) ?? 0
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
            droppedStale: true,
            candidatesPending: false,
            panelVersion: 0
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

    private final class DecodeJob: @unchecked Sendable {
        let id: UInt64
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
            sessionID: String,
            generation: UInt64,
            sequence: UInt64,
            decodeCode: String,
            context: TypingContext,
            collectTimings: Bool
        ) {
            self.id = id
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

    private enum FastAllowlistAction {
        case appendRawChar(Character)
        case backspace
        case clearComposition
        case passThrough
    }

    private enum PostMutationSyncDecodeKind {
        case refreshCandidates(fallbackContext: TypingContext?)
        case commitAll(fallbackContext: TypingContext?, trailingPunctuation: Character?, timestamp: TimeInterval)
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
        var latestDecodeSequence: UInt64 = 0
        var latestRenderedSequence: UInt64 = 0
        var pendingDecodeJob: DecodeJob?
        var lastCompletedDecodeSequence: UInt64 = 0
        var lastCompletedDecodeTimings: EngineHandleTimings?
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
        var candidatesPending: Bool = false
        var panelVersion: UInt64 = 0
        var barrierWaited: Bool = false
        var barrierWaitNs: UInt64 = 0
        var barrierTimedOut: Bool = false
    }

    private static let fastSyncWaitBudgetSeconds: TimeInterval = 0.004
    private static let panelBarrierTimeoutSeconds: TimeInterval = 0.120
    private static let commitBarrierTimeoutSeconds: TimeInterval = 0.016
    private static let specialNonLetterKeyCodes: Set<UInt16> = [
        51, 117, 53, 49, 36, 123, 124, 126, 125, 48, 116, 121, 24, 69, 27, 78
    ]

    private let lock = NSLock()
    private let decodeQueue = DispatchQueue(label: "io.mixedinput.engine.decode", qos: .userInteractive)
    private var sessions: [String: SessionState] = [:]
    private var activeGenerationBySession: [String: UInt64] = [:]
    private var nextJobID: UInt64 = 0
    private var lastKnownEngine: (any InputEngine)?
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

    public func invalidateCache() {
        lock.withLock {
            lastKnownEngine = nil
            for key in sessions.keys {
                sessions[key]?.prefixDecodeCache.removeAll(keepingCapacity: true)
            }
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
            let finished = job.wait(timeoutSeconds: Self.panelBarrierTimeoutSeconds)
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
                applyBarrierTimeoutFallbackLocked(
                    state: &refreshedState,
                    timedOutJob: job,
                    fallbackContext: event.context
                )
            }
            state = refreshedState
        }

        var builder = ResponseBuilder()
        builder.barrierWaited = barrierWaited
        builder.barrierWaitNs = barrierWaitNs
        builder.barrierTimedOut = barrierTimedOut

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

        var pendingSyncDecode: PostMutationSyncDecodeKind?

        switch action {
        case .passThrough:
            applyPassThroughLocked(event: event, state: &state, builder: &builder)

        case .deleteHighlightedCandidate:
            state.punctuationFlipState.reset()
            if forgetHighlightedCandidateLocked(state: &state, fallbackContext: event.context) {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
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
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .forwardDelete:
            state.punctuationFlipState.reset()
            state.pendingEnglishAutoSpace = false
            state.lastLearnedCommit = nil
            if state.session.forwardDelete() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .moveCursorLeft:
            state.punctuationFlipState.reset()
            if state.session.moveCursorLeft() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .moveCursorRight:
            state.punctuationFlipState.reset()
            if state.session.moveCursorRight() {
                pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            }
            builder.consumed = true

        case .clearComposition:
            state.punctuationFlipState.reset()
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true

        case .commitSelected:
            state.punctuationFlipState.reset()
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
            state.punctuationFlipState.reset()
            let result = state.session.commitRawAll(formatter: currentFormatterLocked())
            finalizeCommitResultLocked(result, state: &state, fallbackContext: event.context, recordLearning: false, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true

        case .moveSelection(let newIndex):
            state.punctuationFlipState.reset()
            if state.normalPanel.applyMove(to: newIndex, pageSize: pageSize) {
                state.latestDecodeSequence = event.sequence
                state.latestRenderedSequence = event.sequence
                builder.panelVersion = event.sequence
                presentActivePanelLocked(state: state, builder: &builder)
            }
            builder.consumed = true

        case .paginate(let newIndex):
            state.punctuationFlipState.reset()
            if state.normalPanel.applyPaginate(to: newIndex, pageSize: pageSize) {
                state.latestDecodeSequence = event.sequence
                state.latestRenderedSequence = event.sequence
                builder.panelVersion = event.sequence
                presentActivePanelLocked(state: state, builder: &builder)
            }
            builder.consumed = true

        case .setExpanded(let expanded, let newIndex):
            state.punctuationFlipState.reset()
            if state.normalPanel.applySetExpanded(expanded, to: newIndex, pageSize: pageSize) {
                state.latestDecodeSequence = event.sequence
                state.latestRenderedSequence = event.sequence
                builder.panelVersion = event.sequence
                presentActivePanelLocked(state: state, builder: &builder)
            }
            builder.consumed = true

        case .selectCandidate(let index):
            state.punctuationFlipState.reset()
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
            state.punctuationFlipState.reset()
            state.lastLearnedCommit = nil
            if state.sessionBaseContext == nil, let ctx = event.context {
                state.sessionBaseContext = ctx
            }
            state.session.append(ch)
            pendingSyncDecode = .refreshCandidates(fallbackContext: event.context)
            builder.consumed = true

        case .handlePunctuation(let ch):
            state.lastLearnedCommit = nil
            if state.session.isComposing,
               state.session.activeDecodeCode.count < state.session.remainingRawCode.count,
               !state.session.remainingRawCode.isEmpty {
                pendingSyncDecode = .commitAll(
                    fallbackContext: event.context,
                    trailingPunctuation: ch,
                    timestamp: event.timestamp
                )
                builder.consumed = true
            } else {
                completePunctuationLocked(
                    ch: ch,
                    timestamp: event.timestamp,
                    fallbackContext: event.context,
                    selectionLocation: event.selectionLocation,
                    selectionLength: event.selectionLength,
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
                selectionLocation: event.selectionLocation,
                selectionLength: event.selectionLength,
                state: &state,
                builder: &builder,
                spState: spState,
                tStart: tStart,
                tLocked: tLocked
            )
        }

        saveSessionLocked(state, id: event.sessionID)
        let timings = event.collectTimings ? makeEngineTimings(
            totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
            lockWaitNs: tLocked &- tStart,
            decodeNs: builder.decodeNs,
            stageTimings: builder.stageTimings,
            candidateCount: builder.candidateCount,
            cacheHit: builder.cacheHit,
            barrierWaited: builder.barrierWaited,
            barrierWaitNs: builder.barrierWaitNs,
            barrierTimedOut: builder.barrierTimedOut
        ) : nil
        let response = makeResponse(
            from: builder,
            state: state,
            generation: event.generation,
            sequence: event.sequence,
            engineTimings: timings
        )
        lock.unlock()

        InteractionSignposts.end(
            "EngineHandleKeyEvent",
            spState,
            detail: "consumed=\(builder.consumed) cands=\(builder.candidateCount)"
        )
        return response
    }

    public func awaitCandidatesAsync(
        _ request: AwaitCandidatesRequest,
        completion: @escaping @Sendable (ShellActionResponse) -> Void
    ) {
        lock.lock()
        let currentGen = activeGenerationBySession[request.sessionID] ?? 0
        guard let state = sessions[request.sessionID],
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
        let response = buildAwaitCandidatesResponseLocked(state: state, request: request)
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
            if case .commitComposition = request.command {
                return Self.commitBarrierTimeoutSeconds
            }
            return Self.panelBarrierTimeoutSeconds
        }()
        let isCommitCommand: Bool = {
            if case .commitComposition = request.command { return true }
            return false
        }()

        var barrierTimedOut = false
        if state.session.isComposing, let pendingJob = state.pendingDecodeJob {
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
                applyBarrierTimeoutFallbackLocked(
                    state: &refreshedState,
                    timedOutJob: pendingJob,
                    fallbackContext: request.context
                )
            }
            state = refreshedState
        }

        var builder = ResponseBuilder()
        var pendingSyncDecode: PostMutationSyncDecodeKind?

        switch request.command {
        case .selectCandidate(let index):
            state.punctuationFlipState.reset()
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
            if state.normalPanel.toggleExpanded(pageSize: max(1, pageSize)) {
                state.latestDecodeSequence = request.sequence
                state.latestRenderedSequence = request.sequence
                builder.panelVersion = request.sequence
                presentActivePanelLocked(state: state, builder: &builder)
            }
            builder.consumed = true

        case .commitComposition:
            state.punctuationFlipState.reset()
            if state.session.isComposing {
                if !isCommitCommand || !barrierTimedOut,
                   state.session.activeDecodeCode.count < state.session.remainingRawCode.count,
                   !state.session.remainingRawCode.isEmpty {
                    pendingSyncDecode = .commitAll(
                        fallbackContext: request.context,
                        trailingPunctuation: nil,
                        timestamp: 0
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
        lock.unlock()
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
                state.punctuationFlipState.reset()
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

    // MARK: - Echo-First Fast Allowlist & Async Decode Helpers

    private func classifyFastAllowlist(event: ShellKeyEvent, state: SessionState) -> FastAllowlistAction? {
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
        let hasBlockedMods = hasCommand || hasControl || (hasOption && !allowOptionDigit)

        if hasBlockedMods {
            return .passThrough
        }
        if hasCapsLock && !state.session.isComposing {
            return .passThrough
        }
        if event.keyCode == 51 && !hasShift {
            return state.session.isComposing ? .backspace : .passThrough
        }
        if event.keyCode == 53 {
            return state.session.isComposing ? .clearComposition : .passThrough
        }
        if allowOptionDigit,
           let digit = CompositionKeyRouter.literalDigit(
               keyCode: event.keyCode,
               charactersIgnoringModifiers: event.charactersIgnoringModifiers
           ) {
            return .appendRawChar(digit)
        }
        if !Self.specialNonLetterKeyCodes.contains(event.keyCode),
           event.characters.count == 1,
           let ch = event.characters.first,
           ch.isASCII {
            if ch.isLetter {
                return .appendRawChar(ch)
            }
            if state.session.isComposing && ch == "_" {
                return .appendRawChar(ch)
            }
            if state.session.isComposing && (ch == "." || ch == ":"),
               let last = state.session.charBeforeCursor,
               (last.isLetter || last.isNumber) {
                return .appendRawChar(ch)
            }
        }
        return nil
    }

    private func handleFastAllowlistLocked(
        fastAction: FastAllowlistAction,
        event: ShellKeyEvent,
        state: inout SessionState,
        spState: OSSignpostIntervalState,
        tStart: UInt64,
        tLocked: UInt64
    ) -> ShellActionResponse {
        var builder = ResponseBuilder()

        switch fastAction {
        case .passThrough:
            applyPassThroughLocked(event: event, state: &state, builder: &builder)
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=false passthrough=1")
            return resp

        case .clearComposition:
            state.punctuationFlipState.reset()
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true clear=1")
            return resp

        case .backspace:
            state.punctuationFlipState.reset()
            state.pendingEnglishAutoSpace = false
            state.lastLearnedCommit = nil
            let previousLockedCount = state.session.lockedSegments.count
            let previousLastLocked = state.session.lockedSegments.last
            _ = state.session.backspace()
            if state.session.lockedSegments.count < previousLockedCount,
               let unlockedSegment = previousLastLocked {
                state.pendingPartialSkippedFeedback.removeValue(
                    forKey: feedbackKey(rawCode: unlockedSegment.rawCode, text: unlockedSegment.text)
                )
            }

        case .appendRawChar(let ch):
            state.punctuationFlipState.reset()
            state.lastLearnedCommit = nil
            if state.sessionBaseContext == nil, let ctx = event.context {
                state.sessionBaseContext = ctx
            }
            state.session.append(ch)
        }

        if !state.session.isComposing {
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true empty=1")
            return resp
        }

        let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: event.context)

        // Check prefix decode cache synchronously (ZERO ANE, <0.1ms)
        if let eng = lastKnownEngine,
           let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
           let cached = state.prefixDecodeCache[cacheKey] {
            let decSp = InteractionSignposts.begin("EngineDecode", generation: state.generation, sequence: event.sequence)
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            state.normalPanel.set(cached)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.consumed = true
            builder.cacheHit = true
            builder.candidateCount = cached.count
            builder.panelVersion = event.sequence
            presentActivePanelLocked(state: state, builder: &builder)
            emitDecodeSignpostEnd(
                decSp,
                decodeCode: decodeCode,
                candidateCount: cached.count,
                hitCache: true,
                stageTimings: DecodeStageTimings()
            )
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: cached.count,
                cacheHit: true
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true cache_hit=1")
            return resp
        }

        // Compute instant provisional markedText (<0.2ms, zero ANE) and enqueue latest-wins DecodeJob
        let provisionalMarkedText = makeMarkedTextUpdateLocked(state: state)
        state.pendingDecodeJob?.markSuperseded()
        nextJobID &+= 1
        let job = DecodeJob(
            id: nextJobID,
            sessionID: event.sessionID,
            generation: state.generation,
            sequence: event.sequence,
            decodeCode: decodeCode,
            context: ctx,
            collectTimings: event.collectTimings
        )
        state.pendingDecodeJob = job
        state.latestDecodeSequence = event.sequence
        saveSessionLocked(state, id: event.sessionID)

        decodeQueue.async { [weak self] in
            guard let self else {
                job.markSuperseded()
                return
            }
            self.runDecodeJob(job)
        }

        // Invariant I3: release lock before waiting up to 4 ms!
        lock.unlock()

        let finishedInBudget = job.wait(timeoutSeconds: Self.fastSyncWaitBudgetSeconds)
        if finishedInBudget {
            lock.lock()
            guard let freshState = sessions[event.sessionID],
                  freshState.generation == job.generation,
                  (event.sequence == 0 || freshState.lastSequence == event.sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_sync_wait")
                return .staleDropped(generation: event.generation, sequence: event.sequence)
            }
            let snap = job.snapshotResult()
            if !snap.superseded && freshState.latestDecodeSequence == job.sequence {
                builder.consumed = true
                builder.decodeNs = snap.decodeNs
                builder.stageTimings = snap.stageTimings
                builder.candidateCount = snap.candidates.count
                builder.cacheHit = false
                builder.candidatesPending = false
                builder.panelVersion = event.sequence
                presentActivePanelLocked(state: freshState, builder: &builder)
                saveSessionLocked(freshState, id: event.sessionID)
                let timings = event.collectTimings ? makeEngineTimings(
                    totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                    lockWaitNs: tLocked &- tStart,
                    decodeNs: snap.decodeNs,
                    stageTimings: snap.stageTimings,
                    candidateCount: snap.candidates.count,
                    cacheHit: false
                ) : nil
                let resp = makeResponse(
                    from: builder,
                    state: freshState,
                    generation: event.generation,
                    sequence: event.sequence,
                    engineTimings: timings
                )
                lock.unlock()
                InteractionSignposts.end(
                    "EngineHandleKeyEvent",
                    spState,
                    detail: "consumed=true sync_budget=1 cands=\(snap.candidates.count)"
                )
                return resp
            }
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "superseded_in_budget")
            return .staleDropped(generation: event.generation, sequence: event.sequence)
        }

        // Did not finish within 4 ms: return instant provisional markedText + candidatesPending=true!
        let timings = event.collectTimings ? makeEngineTimings(
            totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
            lockWaitNs: tLocked &- tStart,
            decodeNs: 0,
            stageTimings: DecodeStageTimings(),
            candidateCount: 0,
            cacheHit: false
        ) : nil
        InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true pending=1")
        return ShellActionResponse(
            consumed: true,
            isComposing: true,
            commits: [],
            markedText: provisionalMarkedText,
            candidatePanel: nil,
            contextBufferCommands: [],
            resetCursorRect: false,
            generation: event.generation,
            sequence: event.sequence,
            droppedStale: false,
            candidatesPending: true,
            panelVersion: event.sequence,
            engineTimings: timings
        )
    }

    private func runDecodeJob(_ job: DecodeJob) {
        #if os(macOS)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        #endif

        if job.isSuperseded {
            return
        }

        let stillLatest: Bool = lock.withLock {
            guard let state = sessions[job.sessionID],
                  state.generation == job.generation,
                  state.pendingDecodeJob?.id == job.id else {
                return false
            }
            return true
        }
        guard stillLatest else {
            job.markSuperseded()
            return
        }

        // Invariant I3: decode runs completely outside InputSessionHost.lock.
        let decSp = InteractionSignposts.begin("EngineDecode", generation: job.generation, sequence: job.sequence)
        let tDec0 = DispatchTime.now().uptimeNanoseconds
        let engine = engineProvider()
        let preDecodeVersion = engine?.cacheVersion
        final class CancelFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var _cancelled = false
            var cancelled: Bool { lock.withLock { _cancelled } }
            func markCancelled() { lock.withLock { _cancelled = true } }
        }
        let cancelFlag = CancelFlag()
        let decodedResult = performDecodeOutsideLock(
            engine: engine,
            decodeCode: job.decodeCode,
            context: job.context,
            limit: 210,
            includePrefixes: true,
            isCancelled: { [weak self] in
                if job.isSuperseded || (self?.isJobSuperseded(sessionID: job.sessionID, generation: job.generation, sequence: job.sequence) ?? true) {
                    cancelFlag.markCancelled()
                    return true
                }
                return false
            }
        )
        let decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0
        let wasCancelled = cancelFlag.cancelled
        emitDecodeSignpostEnd(
            decSp,
            decodeCode: job.decodeCode,
            candidateCount: decodedResult.candidates.count,
            hitCache: false,
            cancelled: wasCancelled,
            stageTimings: decodedResult.stageTimings
        )

        var shouldComplete = false
        lock.lock()
        if let engine {
            lastKnownEngine = engine
        }
        if var state = sessions[job.sessionID], state.generation == job.generation {
            if !wasCancelled,
               state.session.isComposing,
               !decodedResult.candidates.isEmpty,
               let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: job.decodeCode, context: job.context) {
                if state.prefixDecodeCache.count >= 64 {
                    state.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                state.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }

            if !wasCancelled && state.pendingDecodeJob?.id == job.id && !job.isSuperseded {
                state.normalPanel.set(decodedResult.candidates)
                state.latestRenderedSequence = job.sequence
                state.pendingDecodeJob = nil
                if job.collectTimings {
                    state.lastCompletedDecodeSequence = job.sequence
                    state.lastCompletedDecodeTimings = makeEngineTimings(
                        totalNs: decodeNs,
                        lockWaitNs: 0,
                        decodeNs: decodeNs,
                        stageTimings: decodedResult.stageTimings,
                        candidateCount: decodedResult.candidates.count,
                        cacheHit: false
                    )
                }
                saveSessionLocked(state, id: job.sessionID)
                shouldComplete = true
            } else {
                saveSessionLocked(state, id: job.sessionID)
            }
        }
        lock.unlock()

        if shouldComplete {
            job.complete(
                candidates: decodedResult.candidates,
                stageTimings: decodedResult.stageTimings,
                decodeNs: decodeNs
            )
        } else {
            job.markSuperseded()
        }
    }

    private func completeSyncDecodeOutsideLock(
        kind: PostMutationSyncDecodeKind,
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        collectTimings: Bool,
        selectionLocation: Int?,
        selectionLength: Int?,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        spState: OSSignpostIntervalState,
        tStart: UInt64,
        tLocked: UInt64
    ) -> ShellActionResponse {
        switch kind {
        case .refreshCandidates(let fallbackContext):
            if !state.session.isComposing {
                state.pendingDecodeJob?.markSuperseded()
                state.pendingDecodeJob = nil
                clearCompositionLocked(state: &state, builder: &builder)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                break
            }

            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)

            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                let decSp = InteractionSignposts.begin("EngineDecode", generation: state.generation, sequence: sequence)
                builder.cacheHit = true
                builder.candidateCount = cached.count
                state.normalPanel.set(cached)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                presentActivePanelLocked(state: state, builder: &builder)
                emitDecodeSignpostEnd(
                    decSp,
                    decodeCode: decodeCode,
                    candidateCount: cached.count,
                    hitCache: true,
                    stageTimings: DecodeStageTimings()
                )
                break
            }

            saveSessionLocked(state, id: sessionID)
            lock.unlock()

            let decSp = InteractionSignposts.begin("EngineDecode", generation: generation, sequence: sequence)
            let tDec0 = DispatchTime.now().uptimeNanoseconds
            let engine = engineProvider()
            let preDecodeVersion = engine?.cacheVersion
            let decodedResult = performDecodeOutsideLock(
                engine: engine,
                decodeCode: decodeCode,
                context: ctx,
                limit: 210,
                includePrefixes: true
            )
            let decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0
            emitDecodeSignpostEnd(
                decSp,
                decodeCode: decodeCode,
                candidateCount: decodedResult.candidates.count,
                hitCache: false,
                stageTimings: decodedResult.stageTimings
            )

            lock.lock()
            if let engine {
                lastKnownEngine = engine
            }
            guard var freshState = sessions[sessionID],
                  freshState.generation == generation,
                  (sequence == 0 || freshState.lastSequence == sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_sync_decode")
                return .staleDropped(generation: generation, sequence: sequence)
            }
            if let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: decodeCode, context: ctx) {
                if freshState.prefixDecodeCache.count >= 64 {
                    freshState.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                freshState.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }
            freshState.normalPanel.set(decodedResult.candidates)
            freshState.latestDecodeSequence = sequence
            freshState.latestRenderedSequence = sequence
            builder.decodeNs = decodeNs
            builder.stageTimings = decodedResult.stageTimings
            builder.candidateCount = decodedResult.candidates.count
            builder.cacheHit = false
            builder.panelVersion = sequence
            presentActivePanelLocked(state: freshState, builder: &builder)
            state = freshState

        case .commitAll(let fallbackContext, let trailingPunctuation, let timestamp):
            let remainingCode = state.session.remainingRawCode
            let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
            var fullDecoded: [Candidate]? = nil
            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: remainingCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                fullDecoded = cached
            } else {
                saveSessionLocked(state, id: sessionID)
                lock.unlock()

                let engine = engineProvider()
                let decodedResult = performDecodeOutsideLock(
                    engine: engine,
                    decodeCode: remainingCode,
                    context: ctx,
                    limit: 5,
                    includePrefixes: false
                )

                lock.lock()
                if let engine {
                    lastKnownEngine = engine
                }
                guard let freshState = sessions[sessionID],
                      freshState.generation == generation,
                      (sequence == 0 || freshState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_commit_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                state = freshState
                fullDecoded = decodedResult.candidates
            }

            if let ch = trailingPunctuation {
                completePunctuationLocked(
                    ch: ch,
                    timestamp: timestamp,
                    fallbackContext: fallbackContext,
                    selectionLocation: selectionLocation,
                    selectionLength: selectionLength,
                    state: &state,
                    builder: &builder,
                    fullSpanOverride: fullDecoded,
                    sequence: sequence
                )
            } else {
                _ = commitAllCompositionLocked(
                    state: &state,
                    fallbackContext: fallbackContext,
                    builder: &builder,
                    fullSpanOverride: fullDecoded,
                    sequence: sequence
                )
            }
        }

        saveSessionLocked(state, id: sessionID)
        let timings = collectTimings ? makeEngineTimings(
            totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
            lockWaitNs: tLocked &- tStart,
            decodeNs: builder.decodeNs,
            stageTimings: builder.stageTimings,
            candidateCount: builder.candidateCount,
            cacheHit: builder.cacheHit,
            barrierWaited: builder.barrierWaited,
            barrierWaitNs: builder.barrierWaitNs,
            barrierTimedOut: builder.barrierTimedOut
        ) : nil
        let resp = makeResponse(
            from: builder,
            state: state,
            generation: generation,
            sequence: sequence,
            engineTimings: timings
        )
        lock.unlock()
        InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=\(builder.consumed) cands=\(builder.candidateCount)")
        return resp
    }

    private func completeSyncDecodeForCommandOutsideLock(
        kind: PostMutationSyncDecodeKind,
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        spState: OSSignpostIntervalState
    ) -> ShellActionResponse {
        switch kind {
        case .refreshCandidates(let fallbackContext):
            if !state.session.isComposing {
                state.pendingDecodeJob?.markSuperseded()
                state.pendingDecodeJob = nil
                clearCompositionLocked(state: &state, builder: &builder)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                break
            }

            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)

            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                state.normalPanel.set(cached)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                presentActivePanelLocked(state: state, builder: &builder)
                break
            }

            saveSessionLocked(state, id: sessionID)
            lock.unlock()

            let engine = engineProvider()
            let preDecodeVersion = engine?.cacheVersion
            let decodedResult = performDecodeOutsideLock(
                engine: engine,
                decodeCode: decodeCode,
                context: ctx,
                limit: 210,
                includePrefixes: true
            )

            lock.lock()
            if let engine {
                lastKnownEngine = engine
            }
            guard var freshState = sessions[sessionID],
                  freshState.generation == generation,
                  (sequence == 0 || freshState.lastSequence == sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_sync_decode")
                return .staleDropped(generation: generation, sequence: sequence)
            }
            if let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: decodeCode, context: ctx) {
                if freshState.prefixDecodeCache.count >= 64 {
                    freshState.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                freshState.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }
            freshState.normalPanel.set(decodedResult.candidates)
            freshState.latestDecodeSequence = sequence
            freshState.latestRenderedSequence = sequence
            builder.panelVersion = sequence
            presentActivePanelLocked(state: freshState, builder: &builder)
            state = freshState

        case .commitAll(let fallbackContext, _, _):
            let remainingCode = state.session.remainingRawCode
            let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
            var fullDecoded: [Candidate]? = nil
            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: remainingCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                fullDecoded = cached
            } else {
                saveSessionLocked(state, id: sessionID)
                lock.unlock()

                let engine = engineProvider()
                let decodedResult = performDecodeOutsideLock(
                    engine: engine,
                    decodeCode: remainingCode,
                    context: ctx,
                    limit: 5,
                    includePrefixes: false
                )

                lock.lock()
                if let engine {
                    lastKnownEngine = engine
                }
                guard let freshState = sessions[sessionID],
                      freshState.generation == generation,
                      (sequence == 0 || freshState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_commit_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                state = freshState
                fullDecoded = decodedResult.candidates
            }
            _ = commitAllCompositionLocked(
                state: &state,
                fallbackContext: fallbackContext,
                builder: &builder,
                fullSpanOverride: fullDecoded,
                sequence: sequence
            )
            state.pendingEnglishAutoSpace = false
        }

        saveSessionLocked(state, id: sessionID)
        let resp = makeResponse(
            from: builder,
            state: state,
            generation: generation,
            sequence: sequence
        )
        lock.unlock()
        InteractionSignposts.end("EngineHandleCommand", spState, detail: "ok")
        return resp
    }

    private func applyBarrierTimeoutFallbackLocked(
        state: inout SessionState,
        timedOutJob: DecodeJob,
        fallbackContext: TypingContext?
    ) {
        if state.pendingDecodeJob?.id == timedOutJob.id {
            timedOutJob.markSuperseded()
            state.pendingDecodeJob = nil
        }
        let decodeCode = state.session.activeDecodeCode
        guard !decodeCode.isEmpty else { return }
        let currentCoversCode = (state.normalPanel.candidates.first?.consumedCodeLength ?? 0) >= decodeCode.count
        guard !currentCoversCode else { return }

        let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
        // Only run pure-CPU fallback (never ANE or slow mock engine) on barrier timeout.
        if let neural = lastKnownEngine as? NeuralEngine {
            let fallbackCands = neural.fallback.decode(
                rawCode: decodeCode,
                context: ctx,
                limit: 210,
                includePrefixes: true
            )
            if !fallbackCands.isEmpty {
                state.normalPanel.set(fallbackCands)
                return
            }
        }
        state.normalPanel.set(Self.fallbackCandidates(rawCode: decodeCode))
    }

    func isJobSuperseded(sessionID: String, generation: UInt64, sequence: UInt64) -> Bool {
        lock.withLock {
            if generation > 0 {
                let currentGen = activeGenerationBySession[sessionID] ?? 0
                if generation != currentGen {
                    return true
                }
            }
            guard let state = sessions[sessionID] else {
                return true
            }
            if generation > 0 && state.generation != generation {
                return true
            }
            guard let pending = state.pendingDecodeJob else {
                return true
            }
            return pending.generation != generation || pending.sequence != sequence || pending.isSuperseded
        }
    }

    private func performDecodeOutsideLock(
        engine: (any InputEngine)?,
        decodeCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> (candidates: [Candidate], stageTimings: DecodeStageTimings) {
        guard let engine else {
            return (Self.fallbackCandidates(rawCode: decodeCode), DecodeStageTimings())
        }
        if let neural = engine as? NeuralEngine {
            let (cands, st) = neural.decodeWithTimings(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes,
                isCancelled: isCancelled
            )
            return (cands, st)
        } else if let lex = engine as? LexiconEngine {
            let (cands, st) = lex.decodeWithTimings(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes
            )
            return (cands, st)
        } else {
            let cands = engine.decode(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes
            )
            return (cands, DecodeStageTimings())
        }
    }

    private func buildAwaitCandidatesResponse(for request: AwaitCandidatesRequest) -> ShellActionResponse {
        lock.lock()
        defer { lock.unlock() }
        let currentGen = activeGenerationBySession[request.sessionID] ?? 0
        guard let state = sessions[request.sessionID],
              (request.generation == 0 || (request.generation == currentGen && state.generation == request.generation)),
              state.session.isComposing,
              state.latestDecodeSequence == request.sequence,
              state.latestRenderedSequence == request.sequence else {
            return .staleDropped(generation: request.generation, sequence: request.sequence)
        }
        return buildAwaitCandidatesResponseLocked(state: state, request: request)
    }

    private func buildAwaitCandidatesResponseLocked(
        state: SessionState,
        request: AwaitCandidatesRequest
    ) -> ShellActionResponse {
        let texts = state.normalPanel.candidates.map(\.text)
        let panel = CandidatePanelUpdate(
            visible: !texts.isEmpty,
            candidates: texts,
            selectedIndex: state.normalPanel.selectedIndex,
            isExpanded: state.normalPanel.isExpanded
        )
        let timings = (request.collectTimings && state.lastCompletedDecodeSequence == request.sequence)
            ? state.lastCompletedDecodeTimings
            : nil
        return ShellActionResponse(
            consumed: true,
            isComposing: state.session.isComposing,
            commits: [],
            markedText: nil,
            candidatePanel: panel,
            contextBufferCommands: [],
            resetCursorRect: false,
            generation: request.generation,
            sequence: request.sequence,
            droppedStale: false,
            candidatesPending: false,
            panelVersion: request.sequence,
            engineTimings: timings
        )
    }

    private func applyPassThroughLocked(
        event: ShellKeyEvent,
        state: inout SessionState,
        builder: inout ResponseBuilder
    ) {
        let hasShift = event.modifiers.contains(.shift)
        let hasControl = event.modifiers.contains(.control)
        let hasOption = event.modifiers.contains(.option)
        let hasCommand = event.modifiers.contains(.command)
        let hasCapsLock = event.modifiers.contains(.capsLock)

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
                return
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
    }

    private func completePunctuationLocked(
        ch: Character,
        timestamp: TimeInterval,
        fallbackContext: TypingContext?,
        selectionLocation: Int?,
        selectionLength: Int?,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        fullSpanOverride: [Candidate]? = nil,
        sequence: UInt64
    ) {
        let wasComposing = state.session.isComposing
        var postCommitContext = fallbackContext ?? state.sessionBaseContext ?? TypingContext()
        if wasComposing {
            let baseCtx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
            let committedOutput = commitAllCompositionLocked(
                state: &state,
                fallbackContext: fallbackContext,
                builder: &builder,
                fullSpanOverride: fullSpanOverride,
                sequence: sequence
            )
            postCommitContext = baseCtx.appendingPrecedingText(committedOutput)
            state.punctuationFlipState.reset()
        }
        state.pendingEnglishAutoSpace = false

        if settings.enablePunctuationTapFlip,
           !wasComposing,
           let flip = state.punctuationFlipState.tryFlip(key: ch, now: timestamp),
           let selLoc = selectionLocation,
           let selLen = selectionLength,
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
            return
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
            state.punctuationFlipState.record(key: ch, emitted: punct, timestamp: timestamp)
        } else {
            state.punctuationFlipState.reset()
        }
        builder.consumed = true
    }

    private func buildDecodeInputsLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?
    ) -> (decodeCode: String, context: TypingContext) {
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
        return (state.session.activeDecodeCode, ctx)
    }

    private func makePrefixCacheKey(
        engine: any InputEngine,
        decodeCode: String,
        context: TypingContext
    ) -> PrefixDecodeCacheKey? {
        engine.cacheVersion.map { ver in
            PrefixDecodeCacheKey(
                rawCode: decodeCode,
                precedingText: context.precedingText,
                appPrior: context.appPrior,
                workspaceCollidingTokens: context.workspaceCollidingTokens,
                limit: 210,
                includePrefixes: true,
                cacheVersion: ver
            )
        }
    }

    private func emitDecodeSignpostEnd(
        _ decSp: OSSignpostIntervalState,
        decodeCode: String,
        candidateCount: Int,
        hitCache: Bool,
        cancelled: Bool = false,
        stageTimings st: DecodeStageTimings
    ) {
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
            format: "len=%d cands=%d cache_hit=%d cancelled=%d s1a=%.1f s1b=%.1f fbw=%.1f resc=%.1f prk=%.1f pfx=%.1f qos=0x%x",
            decodeCode.count, candidateCount, hitCache ? 1 : 0, cancelled ? 1 : 0, s1aMs, s1bMs, fbwMs, rescMs, prkMs, pfxMs, qosRaw
        )
        if let rs = st.rescorerStats {
            decDetail += " bucket=\(rs.bucketName)(\(rs.bucketSeqLen):\(rs.bucketMaxEdges)) P=\(rs.prefixTokens) nodes=\(rs.usedNodes) edges=\(rs.usedEdges) chunks=\(rs.chunkCount)"
        }
        InteractionSignposts.end("EngineDecode", decSp, detail: decDetail)
    }

    private func makeEngineTimings(
        totalNs: UInt64,
        lockWaitNs: UInt64,
        decodeNs: UInt64,
        stageTimings: DecodeStageTimings,
        candidateCount: Int,
        cacheHit: Bool,
        barrierWaited: Bool = false,
        barrierWaitNs: UInt64 = 0,
        barrierTimedOut: Bool = false
    ) -> EngineHandleTimings {
        EngineHandleTimings(
            totalUs: Double(totalNs) / 1_000.0,
            lockWaitUs: Double(lockWaitNs) / 1_000.0,
            decodeUs: Double(decodeNs) / 1_000.0,
            stage1AneUs: Double(stageTimings.stage1AneNs) / 1_000.0,
            stage1BeamUs: Double(stageTimings.stage1BeamNs) / 1_000.0,
            rescorerUs: Double(stageTimings.rescorerNs) / 1_000.0,
            postRankUs: Double(stageTimings.postRankNs) / 1_000.0,
            prefixUs: Double(stageTimings.prefixNs) / 1_000.0,
            candidateCount: candidateCount,
            cacheHit: cacheHit,
            rescorerBucket: stageTimings.rescorerStats?.bucketName,
            rescorerPrefixTokens: stageTimings.rescorerStats?.prefixTokens,
            rescorerUsedNodes: stageTimings.rescorerStats?.usedNodes,
            rescorerUsedEdges: stageTimings.rescorerStats?.usedEdges,
            rescorerChunkCount: stageTimings.rescorerStats?.chunkCount,
            barrierWaited: barrierWaited,
            barrierWaitUs: Double(barrierWaitNs) / 1_000.0,
            barrierTimedOut: barrierTimedOut
        )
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
                sessions[id]?.pendingDecodeJob?.markSuperseded()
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
                sessions[victim]?.pendingDecodeJob?.markSuperseded()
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
            candidatesPending: builder.candidatesPending,
            panelVersion: builder.panelVersion,
            engineTimings: engineTimings
        )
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
        builder: inout ResponseBuilder,
        sequence: UInt64
    ) -> PostMutationSyncDecodeKind? {
        let formatter = currentFormatterLocked()
        guard index < state.normalPanel.candidates.count else {
            let result = state.session.commitRawAll(formatter: formatter)
            finalizeCommitResultLocked(result, state: &state, fallbackContext: fallbackContext, recordLearning: false, builder: &builder)
            state.latestDecodeSequence = sequence
            state.latestRenderedSequence = sequence
            builder.panelVersion = sequence
            return nil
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
            return .refreshCandidates(fallbackContext: fallbackContext)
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
            state.latestDecodeSequence = sequence
            state.latestRenderedSequence = sequence
            builder.panelVersion = sequence
            return nil
        }
    }

    @discardableResult
    private func commitAllCompositionLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder,
        fullSpanOverride: [Candidate]? = nil,
        sequence: UInt64 = 0
    ) -> String {
        let isViewingPrefixOnly = state.session.activeDecodeCode.count < state.session.remainingRawCode.count
        var highlighted = isViewingPrefixOnly ? nil : state.normalPanel.activeCandidate
        var fullSpanFallback = isViewingPrefixOnly
            ? nil
            : state.normalPanel.candidates.first(where: { !$0.isPartial && $0.consumedCodeLength >= state.session.remainingRawCode.count })

        if isViewingPrefixOnly, let fullDecoded = fullSpanOverride {
            fullSpanFallback = fullDecoded.first(where: { !$0.isPartial && $0.consumedCodeLength >= state.session.remainingRawCode.count })
            highlighted = fullSpanFallback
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
        let out = finalizeCommitResultLocked(
            result,
            state: &state,
            fallbackContext: fallbackContext,
            recordLearning: true,
            finalStepSkipped: skippedTopTexts,
            finalStepRawCode: stepRawCode,
            finalStepText: stepText,
            builder: &builder
        )
        state.latestDecodeSequence = sequence
        state.latestRenderedSequence = sequence
        builder.panelVersion = sequence
        return out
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
        fallbackContext: TypingContext?
    ) -> Bool {
        guard state.session.isComposing, let chosen = state.normalPanel.activeCandidate else { return false }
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
        (lastKnownEngine ?? engineProvider())?.forgetSelection(rawCode: rawSlice, selectedText: chosen.text)
        state.prefixDecodeCache.removeAll(keepingCapacity: true)
        return true
    }

    private func clearCompositionLocked(state: inout SessionState, builder: inout ResponseBuilder) {
        state.pendingDecodeJob?.markSuperseded()
        state.pendingDecodeJob = nil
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
