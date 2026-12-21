import Foundation

/// Streaming evaluation helpers shared between `MixedBenchCLI` (`StreamingMode`) and unit tests.
///
/// Validates the Apple-style 3-zone candidate layout invariants defined by `LexiconFallbackDecoder`
/// and computes mixed-input-aware, case-insensitive prefix stability and flicker diagnostics.
public enum StreamingMetrics {
    /// Four-class stability transition outcome (with `errorToSameError` split from `errorToOtherError`).
    public enum TransitionClass: Sendable, Equatable {
        case correctToCorrect
        case errorToCorrect
        case correctToError
        case errorToOtherError
        case errorToSameError
    }

    public struct TransitionEvaluation: Sendable, Equatable {
        public let stableLen: Int
        public let isStable: Bool
        public let isEvenToOddBoundary: Bool
        public let transitionClass: TransitionClass
        public let distanceWeight: Double

        public init(
            stableLen: Int,
            isStable: Bool,
            isEvenToOddBoundary: Bool,
            transitionClass: TransitionClass,
            distanceWeight: Double
        ) {
            self.stableLen = stableLen
            self.isStable = isStable
            self.isEvenToOddBoundary = isEvenToOddBoundary
            self.transitionClass = transitionClass
            self.distanceWeight = distanceWeight
        }
    }

    /// Validate candidate list monotonicity against `LexiconFallbackDecoder`'s layout invariants:
    /// - Trailing raw ASCII fallback (`last.text == rawCode && last.score <= -900.0`) is stripped first.
    /// - Full-span candidates (`consumedCodeLength >= rawCode.count`) must stay contiguous at the front
    ///   and never reappear after a partial prefix (`!seenPartial`).
    /// - Short codes (`<= 4` keys): adjacent `consumedCodeLength` must be non-increasing throughout.
    /// - Spine-layout codes (`>= 5` keys):
    ///   (a) Zone 1 full-span count must not exceed `LexiconFallbackDecoder.maxFullSpanCandidates(forCodeLength:)`
    ///       (`<= 3` for 5–8 keys, `<= 1` for `>= 9` keys).
    ///   (b) Zone 2 immediately following Zone 1 must match `LexiconFallbackDecoder.expectedTop1SpinePrefixes`
    ///       (deduplicated against Zone 1 texts) in strictly decreasing `consumedCodeLength` order.
    ///       When `top1` cannot be split into >= 2 aligned atomic chunks (e.g. single English word,
    ///       misaligned punctuation like `Node.js`, odd-length CJK, or missing segments), Zone 2 is empty
    ///       and skipped gracefully.
    ///   (c) Zone 3 alternative partial prefixes are allowed to be ordered by score descending.
    public static func isCandidateListMonotonic(
        _ candidates: [Candidate],
        rawCode: String,
        formatter: MixedTextFormatter = MixedTextFormatter()
    ) -> Bool {
        let checkCands: [Candidate]
        if candidates.count > 1,
           let last = candidates.last,
           last.text == rawCode && last.score <= -900.0 {
            checkCands = Array(candidates.dropLast())
        } else {
            checkCands = candidates
        }

        guard checkCands.count >= 2 else { return true }

        var seenPartial = false
        var fullSpanCount = 0
        for cand in checkCands {
            if cand.consumedCodeLength < rawCode.count {
                seenPartial = true
            } else if seenPartial {
                return false
            } else {
                fullSpanCount += 1
            }
        }

        guard let maxFullSpan = LexiconFallbackDecoder.maxFullSpanCandidates(forCodeLength: rawCode.count) else {
            // Short codes (<= 4 keys): preserve strictly non-increasing consumedCodeLength throughout.
            for idx in 1..<checkCands.count {
                if checkCands[idx].consumedCodeLength > checkCands[idx - 1].consumedCodeLength {
                    return false
                }
            }
            return true
        }

        // >= 5 keys: Zone 1 full-span cap (5-8 keys: <= 3; >= 9 keys: <= 1).
        guard fullSpanCount <= maxFullSpan else { return false }
        guard fullSpanCount > 0 else { return true }

        // Zone 2: Top-1 spine prefix block (deduplicated against Zone 1 texts).
        let zone1Texts = Set(checkCands.prefix(fullSpanCount).map(\.text))
        let expectedSpine = LexiconFallbackDecoder
            .expectedTop1SpinePrefixes(from: checkCands[0], rawCode: rawCode, formatter: formatter)
            .filter { !zone1Texts.contains($0.text) }

        guard !expectedSpine.isEmpty else { return true }

        let zone2Start = fullSpanCount
        let remainingSlots = checkCands.count - zone2Start
        let spineCheckCount = min(expectedSpine.count, remainingSlots)

        for i in 0..<spineCheckCount {
            let cand = checkCands[zone2Start + i]
            let expected = expectedSpine[i]
            if cand.consumedCodeLength != expected.consumedCodeLength || cand.text != expected.text {
                return false
            }
            if i > 0 && cand.consumedCodeLength >= checkCands[zone2Start + i - 1].consumedCodeLength {
                return false
            }
        }

        return true
    }

    /// Normalize candidate/reference text for streaming comparison by stripping whitespace and lowercasing.
    public static func normalizeForStreamingComparison(_ text: String) -> [Character] {
        Array(text.filter { !$0.isWhitespace }.lowercased())
    }

    /// Case-insensitive, whitespace-stripped prefix alignment check.
    public static func isPrefixAligned(_ prefixNormChars: [Character], expectedNormChars: [Character]) -> Bool {
        guard !prefixNormChars.isEmpty, prefixNormChars.count <= expectedNormChars.count else { return false }
        return expectedNormChars.prefix(prefixNormChars.count).elementsEqual(prefixNormChars)
    }

    /// Compute mixed-input-aware stable prefix length from the previous keystroke's Top-1 candidate:
    /// - Chinese segments contribute `rawSlice.count / 2` completed characters (2 keys per char in Xiaohe Shuangpin).
    /// - English segments contribute `rawSlice.count` completed letters (1 key per letter).
    /// - Falls back to `max(1, (k - 1) / 2)` when `prevTop1` is missing or lacks valid segment slices.
    /// - Always clamped to a minimum of `1`.
    public static func computeStableLength(prevTop1: Candidate?, keystrokeIndex k: Int) -> Int {
        let fallback = max(1, (k - 1) / 2)
        guard let prev = prevTop1, !prev.segments.isEmpty else {
            return fallback
        }
        let totalRawKeys = prev.segments.reduce(0) { $0 + $1.rawSlice.count }
        guard totalRawKeys > 0 else {
            return fallback
        }
        let completedChars = prev.segments.reduce(0) { acc, seg in
            acc + (seg.isEnglish ? seg.rawSlice.count : (seg.rawSlice.count / 2))
        }
        return max(1, completedChars)
    }

    /// Determine whether keystroke `k` crosses a Chinese Shuangpin even-to-odd syllable boundary
    /// (i.e. immediately after a completed even-length Chinese tail in `prevTop1`).
    ///
    /// Using the trailing Chinese segment length rather than global `k % 2 == 1` prevents odd-length
    /// English words (e.g. `git` + `mofa`) from shifting all subsequent Chinese even/odd boundaries.
    /// Falls back to `k % 2 == 1` when `prevTop1` is missing or has no segment metadata.
    public static func isChineseEvenToOddBoundary(prevTop1: Candidate?, keystrokeIndex k: Int) -> Bool {
        guard let prev = prevTop1, !prev.segments.isEmpty else {
            return k % 2 == 1
        }
        var trailingChineseKeys = 0
        for seg in prev.segments.reversed() {
            if seg.isEnglish {
                break
            }
            trailingChineseKeys += seg.rawSlice.count
        }
        return trailingChineseKeys > 0 && trailingChineseKeys % 2 == 0
    }

    /// Evaluate prefix stability, Chinese even-to-odd boundary stability, 4-class transition, and
    /// distance-weighted flicker for a single keystroke transition (`k - 1` -> `k`), using consistent
    /// case-insensitive normalization across all metrics.
    public static func evaluateTransition(
        prevTop1: Candidate?,
        currTop1: Candidate?,
        expectedNormChars: [Character],
        keystrokeIndex k: Int
    ) -> TransitionEvaluation {
        let prevNorm = normalizeForStreamingComparison(prevTop1?.text ?? "")
        let currNorm = normalizeForStreamingComparison(currTop1?.text ?? "")
        let stableLen = computeStableLength(prevTop1: prevTop1, keystrokeIndex: k)
        let reqLen = min(stableLen, prevNorm.count)
        let isStable = reqLen > 0
            && currNorm.count >= reqLen
            && prevNorm.prefix(reqLen).elementsEqual(currNorm.prefix(reqLen))

        let isEvenToOdd = isChineseEvenToOddBoundary(prevTop1: prevTop1, keystrokeIndex: k)
        let prevAligned = isPrefixAligned(prevNorm, expectedNormChars: expectedNormChars)
        let currAligned = isPrefixAligned(currNorm, expectedNormChars: expectedNormChars)

        let commonCount = min(prevNorm.count, currNorm.count)
        var firstDiffPos = commonCount
        for idx in 0..<commonCount {
            if prevNorm[idx] != currNorm[idx] {
                firstDiffPos = idx
                break
            }
        }
        let existingPrefixChanged = firstDiffPos < prevNorm.count

        let transitionClass: TransitionClass
        let distanceWeight: Double
        if prevAligned && currAligned {
            transitionClass = .correctToCorrect
            distanceWeight = 0.0
        } else if !prevAligned && currAligned {
            transitionClass = .errorToCorrect
            distanceWeight = 0.0
        } else if prevAligned && !currAligned {
            transitionClass = .correctToError
            let prefixLen = max(1, prevNorm.count)
            distanceWeight = 1.0 + Double(max(0, prefixLen - firstDiffPos)) / Double(prefixLen)
        } else if existingPrefixChanged {
            transitionClass = .errorToOtherError
            let prefixLen = max(1, prevNorm.count)
            distanceWeight = 1.0 + Double(max(0, prefixLen - firstDiffPos)) / Double(prefixLen)
        } else {
            transitionClass = .errorToSameError
            distanceWeight = 0.0
        }

        return TransitionEvaluation(
            stableLen: stableLen,
            isStable: isStable,
            isEvenToOddBoundary: isEvenToOdd,
            transitionClass: transitionClass,
            distanceWeight: distanceWeight
        )
    }
}
