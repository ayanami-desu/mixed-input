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
    /// Optional Row-0 visible fit count (`1...pageSize`) measured by the UI bar so long sentences
    /// never truncate; falls back to `pageSize` when omitted.
    public let firstRowSize: Int?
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
        firstRowSize: Int? = nil,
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
        self.firstRowSize = firstRowSize
        self.context = context
        self.selectionLocation = selectionLocation
        self.selectionLength = selectionLength
        self.collectTimings = collectTimings
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, kind, keyCode, characters, charactersIgnoringModifiers
        case modifiers, timestamp, pageSize, firstRowSize, context, selectionLocation, selectionLength, collectTimings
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
        firstRowSize = try c.decodeIfPresent(Int.self, forKey: .firstRowSize)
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
    public let firstRowSize: Int?

    public init(
        sessionID: String,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        command: SessionCommandKind,
        context: TypingContext? = nil,
        expectedPanelVersion: UInt64? = nil,
        firstRowSize: Int? = nil
    ) {
        self.sessionID = sessionID
        self.generation = generation
        self.sequence = sequence
        self.command = command
        self.context = context
        self.expectedPanelVersion = expectedPanelVersion
        self.firstRowSize = firstRowSize
    }

    private enum CodingKeys: String, CodingKey {
        case sessionID, generation, sequence, command, context, expectedPanelVersion, firstRowSize
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sessionID = try c.decode(String.self, forKey: .sessionID)
        generation = try c.decodeIfPresent(UInt64.self, forKey: .generation) ?? 0
        sequence = try c.decodeIfPresent(UInt64.self, forKey: .sequence) ?? 0
        command = try c.decode(SessionCommandKind.self, forKey: .command)
        context = try c.decodeIfPresent(TypingContext.self, forKey: .context)
        expectedPanelVersion = try c.decodeIfPresent(UInt64.self, forKey: .expectedPanelVersion)
        firstRowSize = try c.decodeIfPresent(Int.self, forKey: .firstRowSize)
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
    /// Non-zero only for punctuation double-tap flip (replaces `replaceBackwardCount` UTF-16 units before caret).
    public let replaceBackwardCount: Int
    /// Exact punctuation text expected immediately before the caret when `replaceBackwardCount > 0`.
    /// Verified by the IMK shell via `attributedSubstring` before replacing so cursor moves never corrupt text.
    public let expectedReplacedText: String?

    public init(text: String, replaceBackwardCount: Int = 0, expectedReplacedText: String? = nil) {
        self.text = text
        self.replaceBackwardCount = replaceBackwardCount
        self.expectedReplacedText = expectedReplacedText
    }

    private enum CodingKeys: String, CodingKey {
        case text, replaceBackwardCount, expectedReplacedText
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        text = try c.decode(String.self, forKey: .text)
        replaceBackwardCount = try c.decodeIfPresent(Int.self, forKey: .replaceBackwardCount) ?? 0
        expectedReplacedText = try c.decodeIfPresent(String.self, forKey: .expectedReplacedText)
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
