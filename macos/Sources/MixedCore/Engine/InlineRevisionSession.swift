import Foundation

/// Pure state machine for zero-interruption inline segment revision on a multi-segment `Candidate`
/// (e.g. `Claude | 已经是 | 最强的 | 爱了` -> focus `爱了` -> re-decode `aile` as `AI 了`).
public struct InlineRevisionState: Sendable, Equatable {
    public private(set) var isActive: Bool = false
    public private(set) var segments: [DecodedSegment] = []
    public private(set) var focusedSegmentIndex: Int = 0
    public private(set) var lockedPrefix: String = ""
    public private(set) var revisedIndices: Set<Int> = []
    private var explicitRevisions: [LearnedSelection] = []

    public init() {}

    /// Currently focused segment while revision mode is active.
    public var focusedSegment: DecodedSegment? {
        guard isActive, segments.indices.contains(focusedSegmentIndex) else { return nil }
        return segments[focusedSegmentIndex]
    }

    /// Raw input slice owned by the focused segment (used to re-decode just that segment).
    public var focusedRawSlice: String? {
        focusedSegment?.rawSlice
    }

    /// Concatenated raw code across all segments in this revision session.
    public var fullRawCode: String {
        segments.map(\.rawSlice).joined()
    }

    /// Enter segment-revision mode for a multi-segment `Candidate`.
    /// Returns `false` if the candidate has fewer than 2 segments.
    @discardableResult
    public mutating func enterRevision(
        candidate: Candidate,
        lockedPrefix: String = "",
        initialFocusIndex: Int = 0
    ) -> Bool {
        guard candidate.segments.count >= 2 else { return false }
        self.isActive = true
        self.segments = candidate.segments
        self.focusedSegmentIndex = min(max(0, initialFocusIndex), candidate.segments.count - 1)
        self.lockedPrefix = lockedPrefix
        self.revisedIndices = []
        self.explicitRevisions = []
        return true
    }

    /// Move segment focus one step to the left. Returns `true` if focus changed.
    @discardableResult
    public mutating func moveFocusLeft() -> Bool {
        guard isActive, focusedSegmentIndex > 0 else { return false }
        focusedSegmentIndex -= 1
        return true
    }

    /// Move segment focus one step to the right. Returns `true` if focus changed.
    @discardableResult
    public mutating func moveFocusRight() -> Bool {
        guard isActive, focusedSegmentIndex + 1 < segments.count else { return false }
        focusedSegmentIndex += 1
        return true
    }

    /// Jump focus directly to `index`. Returns `true` if `index` is valid and active.
    @discardableResult
    public mutating func focusSegment(at index: Int) -> Bool {
        guard isActive, segments.indices.contains(index) else { return false }
        focusedSegmentIndex = index
        return true
    }

    /// Formatted text of all segments strictly before `focusedSegmentIndex`.
    public func prefixText(formatter: MixedTextFormatter = MixedTextFormatter()) -> String {
        guard isActive, focusedSegmentIndex > 0 else { return "" }
        let slice = Array(segments[0..<focusedSegmentIndex])
        return formatter.applyPanguSpacing(Self.joinSegments(slice))
    }

    /// Formatted text of all segments strictly after `focusedSegmentIndex`.
    public func suffixText(formatter: MixedTextFormatter = MixedTextFormatter()) -> String {
        guard isActive, focusedSegmentIndex + 1 < segments.count else { return "" }
        let slice = Array(segments[(focusedSegmentIndex + 1)...])
        return formatter.applyPanguSpacing(Self.joinSegments(slice))
    }

    /// Preceding context string to pass to `InputEngine.decode(rawCode:context:...)` when
    /// re-decoding only the focused segment (`basePrecedingText` + `lockedPrefix` + segments before focus).
    public func prefixContext(
        basePrecedingText: String = "",
        formatter: MixedTextFormatter = MixedTextFormatter(),
        maxLength: Int = 64
    ) -> String {
        let localPrefix = Self.joinNonEmpty(lockedPrefix, prefixText(formatter: formatter), formatter: formatter)
        let combined: String
        if basePrecedingText.isEmpty {
            combined = localPrefix
        } else if localPrefix.isEmpty {
            combined = basePrecedingText
        } else {
            let needsEnSpace = basePrecedingText.last.map(MixedTextFormatter.isASCIIAlphaNum) == true
                && localPrefix.first.map(MixedTextFormatter.isASCIIAlphaNum) == true
            let formattedLocal = formatter.formatForCommit(
                candidateText: localPrefix,
                precedingText: basePrecedingText,
                pendingEnglishAutoSpace: needsEnSpace
            )
            combined = basePrecedingText + formattedLocal
        }
        guard combined.count > maxLength else { return combined }
        return String(combined.suffix(maxLength))
    }

    /// Full assembled display text across `lockedPrefix` and all current segments.
    public func assembledText(formatter: MixedTextFormatter = MixedTextFormatter()) -> String {
        let body = formatter.applyPanguSpacing(Self.joinSegments(segments))
        return Self.joinNonEmpty(lockedPrefix, body, formatter: formatter)
    }

    /// Replace the focused segment in-place with a re-decoded `Candidate` for `focusedRawSlice`.
    @discardableResult
    public mutating func replaceFocusedSegment(with candidate: Candidate) -> Bool {
        guard isActive, segments.indices.contains(focusedSegmentIndex) else { return false }
        let current = segments[focusedSegmentIndex]
        let replacementSegments: [DecodedSegment]
        if !candidate.segments.isEmpty && candidate.segments.map(\.rawSlice).joined() == current.rawSlice {
            replacementSegments = candidate.segments
        } else {
            let inferredEnglish = candidate.segments.first?.isEnglish
                ?? MixedTextFormatter.isStandaloneEnglishToken(candidate.text)
            let inferredProper = candidate.segments.first?.isProperNoun ?? false
            replacementSegments = [
                DecodedSegment(
                    rawSlice: current.rawSlice,
                    text: candidate.text,
                    isEnglish: inferredEnglish,
                    isProperNoun: inferredProper
                )
            ]
        }

        applyReplacement(replacementSegments, learnedText: candidate.text, originalRawSlice: current.rawSlice)
        return true
    }

    /// Replace the focused segment in-place with a single `DecodedSegment`.
    @discardableResult
    public mutating func replaceFocusedSegment(with segment: DecodedSegment) -> Bool {
        guard isActive, segments.indices.contains(focusedSegmentIndex) else { return false }
        let current = segments[focusedSegmentIndex]
        let normalized = segment.rawSlice.isEmpty
            ? DecodedSegment(rawSlice: current.rawSlice, text: segment.text, isEnglish: segment.isEnglish, isProperNoun: segment.isProperNoun)
            : segment
        applyReplacement([normalized], learnedText: normalized.text, originalRawSlice: current.rawSlice)
        return true
    }

    /// Finalize the revised segments into a `CompositionCommitResult`, emitting learning entries
    /// for both the full assembled phrase and every revised segment, then clearing revision state.
    public mutating func finalize(formatter: MixedTextFormatter = MixedTextFormatter()) -> CompositionCommitResult {
        let combinedCode = fullRawCode
        let combinedText = assembledText(formatter: formatter)

        var learned: [LearnedSelection] = []
        var seen: Set<String> = []

        func addLearned(_ code: String, _ text: String) {
            let cleanCode = code.lowercased()
            guard !cleanCode.isEmpty, !text.isEmpty else { return }
            let dedupKey = "\(cleanCode)\u{0}\(text)"
            if seen.insert(dedupKey).inserted {
                learned.append(LearnedSelection(rawCode: cleanCode, text: text))
            }
        }

        // 1. Full assembled phrase (when no external lockedPrefix overrides rawCode alignment).
        if lockedPrefix.isEmpty {
            addLearned(combinedCode, combinedText)
        } else {
            let bodyText = formatter.applyPanguSpacing(Self.joinSegments(segments))
            addLearned(combinedCode, bodyText)
        }

        // 2. Revised segments recorded explicitly during revision.
        for item in explicitRevisions {
            addLearned(item.rawCode, item.text)
        }
        for idx in revisedIndices.sorted() where segments.indices.contains(idx) {
            let seg = segments[idx]
            addLearned(seg.rawSlice, seg.text)
        }

        exitRevision()
        return CompositionCommitResult(
            text: combinedText,
            fullRawCode: combinedCode,
            learnedSelections: learned
        )
    }

    public mutating func exitRevision() {
        isActive = false
        segments.removeAll()
        focusedSegmentIndex = 0
        lockedPrefix = ""
        revisedIndices.removeAll()
        explicitRevisions.removeAll()
    }

    private mutating func applyReplacement(
        _ replacementSegments: [DecodedSegment],
        learnedText: String,
        originalRawSlice: String
    ) {
        let idx = focusedSegmentIndex
        let delta = replacementSegments.count - 1
        if delta != 0 {
            var shifted: Set<Int> = []
            for existing in revisedIndices {
                if existing < idx {
                    shifted.insert(existing)
                } else if existing > idx {
                    shifted.insert(existing + delta)
                }
            }
            revisedIndices = shifted
        }
        segments.replaceSubrange(idx...idx, with: replacementSegments)
        for offset in 0..<replacementSegments.count {
            revisedIndices.insert(idx + offset)
        }
        if !originalRawSlice.isEmpty && !learnedText.isEmpty {
            explicitRevisions.append(LearnedSelection(rawCode: originalRawSlice, text: learnedText))
        }
    }

    private static func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        var prev: DecodedSegment?
        for seg in segments where !seg.text.isEmpty {
            if let p = prev, p.isEnglish && seg.isEnglish {
                let pWordLike = p.text.count >= 2 || p.text.allSatisfy({ $0.isASCII && $0.isNumber })
                let sWordLike = seg.text.count >= 2 || seg.text.allSatisfy({ $0.isASCII && $0.isNumber })
                if pWordLike && sWordLike {
                    out.append(" ")
                }
            }
            out.append(seg.text)
            prev = seg
        }
        return out
    }

    private static func joinNonEmpty(_ left: String, _ right: String, formatter: MixedTextFormatter) -> String {
        if left.isEmpty { return right }
        if right.isEmpty { return left }
        let formattedRight = formatter.formatForCommit(
            candidateText: right,
            precedingText: left,
            pendingEnglishAutoSpace: MixedTextFormatter.isStandaloneEnglishToken(left)
        )
        return left + formattedRight
    }
}
