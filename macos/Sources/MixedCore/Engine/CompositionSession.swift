import Foundation

/// A single locked prefix piece chosen by the user during incremental/partial candidate selection.
public struct LockedCompositionSegment: Sendable, Equatable {
    public let rawCode: String
    public let text: String
    public let isExplicitChoice: Bool
    public let skipLearning: Bool

    public init(rawCode: String, text: String, isExplicitChoice: Bool = true, skipLearning: Bool = false) {
        self.rawCode = rawCode
        self.text = text
        self.isExplicitChoice = isExplicitChoice
        self.skipLearning = skipLearning
    }
}

/// Learning entry emitted when a composition commits, pairing a raw code slice with its committed text.
public struct LearnedSelection: Sendable, Equatable {
    public let rawCode: String
    public let text: String

    public init(rawCode: String, text: String) {
        self.rawCode = rawCode
        self.text = text
    }
}

/// Finalized commit payload returned by `CompositionSession`.
public struct CompositionCommitResult: Sendable, Equatable {
    public let text: String
    public let fullRawCode: String
    public let learnedSelections: [LearnedSelection]
    public let wasIncremental: Bool

    public init(
        text: String,
        fullRawCode: String,
        learnedSelections: [LearnedSelection],
        wasIncremental: Bool = false
    ) {
        self.text = text
        self.fullRawCode = fullRawCode
        self.learnedSelections = learnedSelections
        self.wasIncremental = wasIncremental
    }
}

/// Outcome of choosing a candidate in `CompositionSession`.
public enum CompositionSelectionOutcome: Sendable, Equatable {
    case partialLocked(lockedText: String, remainingRawCode: String)
    case committed(CompositionCommitResult)
}

/// Pure, UI-independent state machine for incremental/partial Chinese+English composition.
/// Supports locking prefix candidates (e.g. `在` -> `输入` -> `长词组` out of `zduuruihcizu`),
/// unlocking the last locked piece on Backspace, and emitting both full assembled phrases
/// and explicitly chosen sub-phrases for `LexiconStore` user learning.
public struct CompositionSession: Sendable, Equatable {
    /// Maximum raw code length for persisting a full Chinese/mixed sentence into `UserMemory` (`<= 6` Hanzi).
    /// Prevents one-off long clauses (e.g. 14-24 keys) from bloating `user_freq` while still learning phrases & segments.
    public static let maxLearnablePhraseCodeLength = 12
    /// Maximum raw code length for persisting a standalone single ASCII/English word into `UserMemory`.
    public static let maxLearnableAsciiTokenCodeLength = 24

    public private(set) var lockedSegments: [LockedCompositionSegment] = []
    public private(set) var remainingRawCode: String = ""
    /// Character index inside `remainingRawCode` (`0...remainingRawCode.count`) where typing/backspace occurs.
    public private(set) var cursorOffset: Int = 0

    public init() {}

    public var isComposing: Bool {
        !lockedSegments.isEmpty || !remainingRawCode.isEmpty
    }

    public var fullRawCode: String {
        lockedSegments.map(\.rawCode).joined() + remainingRawCode
    }

    /// Slice of `remainingRawCode` decoded for candidates: when the caret sits mid-string
    /// (`0 < cursorOffset < remainingRawCode.count`), decodes only the prefix before the caret
    /// (matching macOS native Pinyin); at offset 0 or end, decodes all of `remainingRawCode`.
    public var activeDecodeCode: String {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        if clamped > 0 && clamped < remainingRawCode.count {
            return String(remainingRawCode.prefix(clamped))
        }
        return remainingRawCode
    }

    /// Character immediately before the current preedit caret.
    public var charBeforeCursor: Character? {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        guard clamped > 0 else { return nil }
        let idx = remainingRawCode.index(remainingRawCode.startIndex, offsetBy: clamped - 1)
        return remainingRawCode[idx]
    }

    public func lockedText(formatter: MixedTextFormatter = MixedTextFormatter()) -> String {
        guard !lockedSegments.isEmpty else { return "" }
        return formatter.applyPanguSpacing(Self.joinTexts(lockedSegments.map(\.text)))
    }

    public mutating func append(_ ch: Character) {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        if clamped == remainingRawCode.count {
            remainingRawCode.append(ch)
        } else {
            let idx = remainingRawCode.index(remainingRawCode.startIndex, offsetBy: clamped)
            remainingRawCode.insert(ch, at: idx)
        }
        cursorOffset = clamped + 1
    }

    /// Move the preedit caret one character to the left inside `remainingRawCode`.
    @discardableResult
    public mutating func moveCursorLeft() -> Bool {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        guard clamped > 0 else { return false }
        cursorOffset = clamped - 1
        return true
    }

    /// Move the preedit caret one character to the right inside `remainingRawCode`.
    @discardableResult
    public mutating func moveCursorRight() -> Bool {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        guard clamped < remainingRawCode.count else { return false }
        cursorOffset = clamped + 1
        return true
    }

    /// Delete one character immediately after the caret inside `remainingRawCode` (Fn+Delete / Forward Delete).
    @discardableResult
    public mutating func forwardDelete() -> Bool {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        guard clamped < remainingRawCode.count else { return false }
        let idx = remainingRawCode.index(remainingRawCode.startIndex, offsetBy: clamped)
        remainingRawCode.remove(at: idx)
        cursorOffset = clamped
        return true
    }

    /// Undo the most recently locked prefix segment back into `remainingRawCode` before deleting raw code,
    /// matching standard Chinese IME priority (cancel locked candidate > delete raw code).
    /// When the user explicitly moves the caret into the middle of `remainingRawCode`
    /// (`0 < cursorOffset < remainingRawCode.count`), Backspace deletes the character before the caret instead.
    /// If already at index 0 with no locked prefix, remove the leading character so Backspace can never deadlock
    /// a non-empty composition.
    @discardableResult
    public mutating func backspace() -> Bool {
        let clamped = min(max(0, cursorOffset), remainingRawCode.count)
        let isEditingMidString = clamped > 0 && clamped < remainingRawCode.count

        if !isEditingMidString, let last = lockedSegments.popLast() {
            let wasAtLeadingBoundary = (clamped == 0 && !remainingRawCode.isEmpty)
            remainingRawCode = last.rawCode + remainingRawCode
            cursorOffset = wasAtLeadingBoundary ? last.rawCode.count : remainingRawCode.count
            return true
        }
        if clamped > 0 {
            let idx = remainingRawCode.index(remainingRawCode.startIndex, offsetBy: clamped - 1)
            remainingRawCode.remove(at: idx)
            cursorOffset = clamped - 1
            return true
        }
        if !remainingRawCode.isEmpty {
            remainingRawCode.removeFirst()
            cursorOffset = 0
            return true
        }
        return false
    }

    /// Select a candidate (either partial prefix or full remaining span).
    /// Pass `isExplicitChoice = false` for unmodified Top-1 Spine prefixes so locking an already-correct
    /// leading slice while editing the tail does not pollute `user_freq` with artificial prefix entries.
    public mutating func select(
        candidate: Candidate,
        isExplicitChoice: Bool = true,
        skipLearning: Bool = false,
        formatter: MixedTextFormatter = MixedTextFormatter()
    ) -> CompositionSelectionOutcome {
        let totalRemaining = remainingRawCode.count
        let consume = max(1, min(candidate.consumedCodeLength, totalRemaining))
        let prefixCode = String(remainingRawCode.prefix(consume))
        let leftover = String(remainingRawCode.dropFirst(consume))

        let wasPartialSession = !lockedSegments.isEmpty || !leftover.isEmpty
        lockedSegments.append(
            LockedCompositionSegment(
                rawCode: prefixCode,
                text: candidate.text,
                isExplicitChoice: isExplicitChoice,
                skipLearning: candidate.isEmoji || candidate.fuzzyPenalty < -0.01 || skipLearning
            )
        )
        remainingRawCode = leftover
        cursorOffset = remainingRawCode.count

        if remainingRawCode.isEmpty {
            let result = finalizeCommit(
                finalCandidateSegments: candidate.segments,
                wasIncremental: wasPartialSession,
                formatter: formatter
            )
            return .committed(result)
        }
        return .partialLocked(lockedText: lockedText(formatter: formatter), remainingRawCode: remainingRawCode)
    }

    /// Commit the entire active composition immediately (e.g. when typing punctuation or switching focus).
    /// If the currently highlighted candidate is only a prefix, prefers `fullSpanFallback` so no raw tail is dropped.
    public mutating func commitAll(
        highlighted: Candidate?,
        fullSpanFallback: Candidate?,
        skipLearning: Bool = false,
        formatter: MixedTextFormatter = MixedTextFormatter()
    ) -> CompositionCommitResult {
        let requiredLen = remainingRawCode.count
        if let highlighted, !highlighted.isPartial, highlighted.consumedCodeLength >= requiredLen {
            if case .committed(let result) = select(candidate: highlighted, skipLearning: skipLearning, formatter: formatter) {
                return result
            }
        }
        if let full = fullSpanFallback, !full.isPartial, full.consumedCodeLength >= requiredLen {
            if case .committed(let result) = select(candidate: full, skipLearning: skipLearning, formatter: formatter) {
                return result
            }
        }
        return commitRawAll(formatter: formatter)
    }

    /// Commit `lockedText + remainingRawCode` verbatim (e.g. Return key).
    public mutating func commitRawAll(formatter: MixedTextFormatter = MixedTextFormatter()) -> CompositionCommitResult {
        let combinedCode = fullRawCode
        let text = lockedText(formatter: formatter) + remainingRawCode
        clear()
        return CompositionCommitResult(text: text, fullRawCode: combinedCode, learnedSelections: [])
    }

    public mutating func clear() {
        lockedSegments.removeAll()
        remainingRawCode = ""
        cursorOffset = 0
    }

    private mutating func finalizeCommit(
        finalCandidateSegments: [DecodedSegment],
        wasIncremental: Bool,
        formatter: MixedTextFormatter
    ) -> CompositionCommitResult {
        let pieces = lockedSegments
        let combinedCode = pieces.map(\.rawCode).joined()
        let combinedText = formatter.applyPanguSpacing(Self.joinTexts(pieces.map(\.text)))

        var learned: [LearnedSelection] = []
        var seen: Set<String> = []
        func addLearned(_ code: String, _ text: String) {
            // Explicit all-uppercase Shift commits (e.g. `JIUI` -> `JIUI`, `JG` -> `JG`) must never
            // pollute lowercase `UserMemory` keys (`jiui` -> `即使`, `jg`).
            if InputTokenRules.isExplicitAllUppercaseAscii(code) && text == code {
                return
            }
            let cleanCode = code.lowercased()
            guard !cleanCode.isEmpty, !text.isEmpty else { return }
            let dedupKey = "\(cleanCode)\u{0}\(text)"
            if seen.insert(dedupKey).inserted {
                learned.append(LearnedSelection(rawCode: cleanCode, text: text))
            }
        }

        let hasNonLearnablePiece = pieces.contains(where: \.skipLearning)

        // 1. Record the full assembled phrase unless it contains a non-learnable piece (e.g. emoji/fuzzy)
        // or exceeds the reusable phrase length cap (one-off long sentences are skipped while their sub-words are kept).
        if !hasNonLearnablePiece && Self.isLearnableWholePhrase(code: combinedCode, text: combinedText) {
            addLearned(combinedCode, combinedText)
        }

        // 2. If assembled via partial selection, also record every explicitly chosen learnable piece
        // within the reusable phrase length cap (e.g. `zd` -> `在`, `uuru` -> `输入`, `ihcizu` -> `长词组`).
        if wasIncremental {
            for piece in pieces where piece.isExplicitChoice && !piece.skipLearning && Self.isLearnableWholePhrase(code: piece.rawCode, text: piece.text) {
                addLearned(piece.rawCode, piece.text)
            }
        } else if !hasNonLearnablePiece {
            // 3. For single-shot full commits, reinforce multi-character Chinese segments
            // without polluting single-char/single-initial user preferences.
            for seg in finalCandidateSegments where !seg.isEnglish && seg.text.count >= 2 && seg.rawSlice.count <= Self.maxLearnablePhraseCodeLength {
                addLearned(seg.rawSlice, seg.text)
            }
        }

        clear()
        return CompositionCommitResult(
            text: combinedText,
            fullRawCode: combinedCode,
            learnedSelections: learned,
            wasIncremental: wasIncremental
        )
    }

    private static func isLearnableWholePhrase(code: String, text: String) -> Bool {
        guard !code.isEmpty, !text.isEmpty else { return false }
        let isStandaloneAscii = !text.contains(where: MixedTextFormatter.isCJK) && !text.contains(" ")
        if isStandaloneAscii {
            return code.count <= maxLearnableAsciiTokenCodeLength
        }
        return code.count <= maxLearnablePhraseCodeLength
    }

    private static func joinTexts(_ parts: [String]) -> String {
        var out = ""
        var prev: String?
        for part in parts where !part.isEmpty {
            if let p = prev,
               let lastCh = p.last, let firstCh = part.first,
               MixedTextFormatter.isASCIIAlphaNum(lastCh),
               MixedTextFormatter.isASCIIAlphaNum(firstCh) {
                out.append(" ")
            }
            out.append(part)
            prev = part
        }
        return out
    }
}
