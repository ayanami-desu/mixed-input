import XCTest
@testable import MixedCore

final class StreamingMetricsTests: XCTestCase {
    private func makeCandidate(
        text: String,
        rawCode: String,
        score: Double = -10.0,
        segments: [DecodedSegment] = [],
        consumedCodeLength: Int? = nil
    ) -> Candidate {
        Candidate(
            text: text,
            rawCode: rawCode,
            score: score,
            source: .lexicon,
            segments: segments,
            consumedCodeLength: consumedCodeLength ?? rawCode.count
        )
    }

    // MARK: - 3-Zone Monotonicity Validation

    func testMonotonicityRejectsMoreThanThreeFullSpanCandidatesForMediumCodes() {
        let raw = "woyckjpr" // 8 keys -> max 3 full-span
        let segs = [DecodedSegment(rawSlice: raw, text: "我要看怕", isEnglish: false)]
        let cands = [
            makeCandidate(text: "我要看怕", rawCode: raw, score: -10.0, segments: segs),
            makeCandidate(text: "我要看片", rawCode: raw, score: -10.5, segments: [DecodedSegment(rawSlice: raw, text: "我要看片", isEnglish: false)]),
            makeCandidate(text: "我要看破", rawCode: raw, score: -11.0, segments: [DecodedSegment(rawSlice: raw, text: "我要看破", isEnglish: false)]),
            makeCandidate(text: "我要看排", rawCode: raw, score: -11.5, segments: [DecodedSegment(rawSlice: raw, text: "我要看排", isEnglish: false)]),
            makeCandidate(text: "我要看", rawCode: raw, score: -12.0, consumedCodeLength: 6),
            makeCandidate(text: "我要", rawCode: raw, score: -12.5, consumedCodeLength: 4),
            makeCandidate(text: "我", rawCode: raw, score: -13.0, consumedCodeLength: 2),
        ]
        XCTAssertFalse(
            StreamingMetrics.isCandidateListMonotonic(cands, rawCode: raw),
            "5–8 key inputs must reject > 3 full-span candidates"
        )

        // Keeping <= 3 full-span candidates followed by valid spine passes.
        let validCands = Array(cands.prefix(3)) + Array(cands.dropFirst(4))
        XCTAssertTrue(StreamingMetrics.isCandidateListMonotonic(validCands, rawCode: raw))
    }

    func testMonotonicityRejectsMultipleFullSpanCandidatesForLongSentences() {
        let raw = "mofaucnvxnyr" // 12 keys (>= 9) -> max 1 full-span
        let top1 = makeCandidate(
            text: "魔法少女小圆",
            rawCode: raw,
            score: -10.0,
            segments: [DecodedSegment(rawSlice: raw, text: "魔法少女小圆", isEnglish: false)]
        )
        let secondFull = makeCandidate(
            text: "魔法少女小院",
            rawCode: raw,
            score: -10.2,
            segments: [DecodedSegment(rawSlice: raw, text: "魔法少女小院", isEnglish: false)]
        )
        let spine = [
            makeCandidate(text: "魔法少女", rawCode: raw, score: -12.0, consumedCodeLength: 8),
            makeCandidate(text: "魔法少", rawCode: raw, score: -12.5, consumedCodeLength: 6),
            makeCandidate(text: "魔法", rawCode: raw, score: -13.0, consumedCodeLength: 4),
            makeCandidate(text: "魔", rawCode: raw, score: -13.5, consumedCodeLength: 2),
        ]

        XCTAssertFalse(
            StreamingMetrics.isCandidateListMonotonic([top1, secondFull] + spine, rawCode: raw),
            ">= 9 key inputs must reject > 1 full-span candidate"
        )
        XCTAssertTrue(StreamingMetrics.isCandidateListMonotonic([top1] + spine, rawCode: raw))
    }

    func testMonotonicityRejectsInvertedZone2SpineAndAllowsZone3ScoreOrdering() {
        let raw = "mofaucnvxnyr"
        let top1 = makeCandidate(
            text: "魔法少女小圆",
            rawCode: raw,
            score: -10.0,
            segments: [DecodedSegment(rawSlice: raw, text: "魔法少女小圆", isEnglish: false)]
        )
        // Inverted Zone 2 spine (2 -> 4 -> 6 -> 8 instead of 8 -> 6 -> 4 -> 2)
        let invertedSpine = [
            makeCandidate(text: "魔", rawCode: raw, score: -12.0, consumedCodeLength: 2),
            makeCandidate(text: "魔法", rawCode: raw, score: -12.5, consumedCodeLength: 4),
            makeCandidate(text: "魔法少", rawCode: raw, score: -13.0, consumedCodeLength: 6),
            makeCandidate(text: "魔法少女", rawCode: raw, score: -13.5, consumedCodeLength: 8),
        ]
        XCTAssertFalse(
            StreamingMetrics.isCandidateListMonotonic([top1] + invertedSpine, rawCode: raw),
            "Inverted Zone 2 spine order must fail monotonicity"
        )

        // Valid Zone 2 spine followed by Zone 3 ordered by score descending (length 2 before length 4)
        let validSpine = [
            makeCandidate(text: "魔法少女", rawCode: raw, score: -12.0, consumedCodeLength: 8),
            makeCandidate(text: "魔法少", rawCode: raw, score: -12.5, consumedCodeLength: 6),
            makeCandidate(text: "魔法", rawCode: raw, score: -13.0, consumedCodeLength: 4),
            makeCandidate(text: "魔", rawCode: raw, score: -13.5, consumedCodeLength: 2),
        ]
        let zone3ScoreOrdered = [
            makeCandidate(text: "模", rawCode: raw, score: -5.0, consumedCodeLength: 2),
            makeCandidate(text: "模范", rawCode: raw, score: -7.0, consumedCodeLength: 4),
            makeCandidate(text: "磨", rawCode: raw, score: -8.0, consumedCodeLength: 2),
        ]
        let asciiFallback = makeCandidate(text: raw, rawCode: raw, score: -999.0, consumedCodeLength: raw.count)
        XCTAssertTrue(
            StreamingMetrics.isCandidateListMonotonic([top1] + validSpine + zone3ScoreOrdered + [asciiFallback], rawCode: raw),
            "Zone 3 score-descending partial prefixes and trailing raw ASCII fallback must be accepted"
        )

        // Full-span candidate reappearing after partials (not raw ASCII fallback) must fail.
        let lateFull = makeCandidate(text: "魔法少女小院", rawCode: raw, score: -20.0, consumedCodeLength: raw.count)
        XCTAssertFalse(
            StreamingMetrics.isCandidateListMonotonic([top1] + validSpine + [lateFull], rawCode: raw),
            "Full-span candidate reappearing after partials must fail"
        )
    }

    func testMonotonicityBoundaryConditionsAndFallbackSkipping() {
        // Empty and single-candidate lists are trivially monotonic.
        XCTAssertTrue(StreamingMetrics.isCandidateListMonotonic([], rawCode: "mofaucnvxnyr"))
        let single = makeCandidate(text: "魔法少女小圆", rawCode: "mofaucnvxnyr")
        XCTAssertTrue(StreamingMetrics.isCandidateListMonotonic([single], rawCode: "mofaucnvxnyr"))

        // Misaligned English segment (`Node.js` vs `nodejsm`): Zone 2 spine is empty -> gracefully skipped.
        let nodeCode = "nodejsmofa"
        let nodeTop1 = makeCandidate(
            text: "Node.js 魔法",
            rawCode: nodeCode,
            segments: [
                DecodedSegment(rawSlice: "nodejsm", text: "Node.js", isEnglish: true),
                DecodedSegment(rawSlice: "ofa", text: "魔法", isEnglish: false),
            ]
        )
        let nodeZone3 = [
            makeCandidate(text: "诺", rawCode: nodeCode, score: -6.0, consumedCodeLength: 2),
            makeCandidate(text: "诺德", rawCode: nodeCode, score: -8.0, consumedCodeLength: 4),
        ]
        XCTAssertTrue(
            StreamingMetrics.isCandidateListMonotonic([nodeTop1] + nodeZone3, rawCode: nodeCode),
            "Misaligned Top-1 segment with empty spine should skip Zone 2 gracefully"
        )

        // Single-chunk English word (`kubernetes`) has < 2 atomic chunks -> empty spine -> gracefully skipped.
        let enCode = "kubernetes"
        let enTop1 = makeCandidate(
            text: "Kubernetes",
            rawCode: enCode,
            segments: [DecodedSegment(rawSlice: enCode, text: "Kubernetes", isEnglish: true)]
        )
        let enZone3 = [
            makeCandidate(text: "库", rawCode: enCode, score: -9.0, consumedCodeLength: 2),
            makeCandidate(text: "kube", rawCode: enCode, score: -11.0, consumedCodeLength: 4),
        ]
        XCTAssertTrue(StreamingMetrics.isCandidateListMonotonic([enTop1] + enZone3, rawCode: enCode))

        // Short <= 4-key codes enforce non-increasing consumedCodeLength throughout.
        let shortCode = "mofa"
        let shortBad = [
            makeCandidate(text: "魔法", rawCode: shortCode, consumedCodeLength: 4),
            makeCandidate(text: "魔", rawCode: shortCode, consumedCodeLength: 2),
            makeCandidate(text: "模范", rawCode: shortCode, consumedCodeLength: 4),
        ]
        XCTAssertFalse(StreamingMetrics.isCandidateListMonotonic(shortBad, rawCode: shortCode))
    }

    func testMonotonicityEndToEndWithLexiconFallbackDecoder() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "mofaucnv", text: "魔法少女", weight: 200_000)
        lexicon.addChineseEntry(spCode: "mofa", text: "魔法", weight: 500_000)
        lexicon.addChineseEntry(spCode: "mofa", text: "模范", weight: 100_000)
        lexicon.addChineseEntry(spCode: "ucnv", text: "少女", weight: 400_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "小圆", weight: 90_000)
        lexicon.addChineseEntry(spCode: "mo", text: "魔", weight: 500_000)
        lexicon.addChineseEntry(spCode: "mo", text: "模", weight: 300_000)
        lexicon.addEnglishEntry(key: "pytorch", canonical: "PyTorch", weight: 100_000, isProperNoun: true)

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)
        for raw in ["mo", "mof", "mofa", "mofau", "mofaucnv", "mofaucnvxnyr", "pytorchmofa"] {
            let cands = engine.decode(rawCode: raw, context: TypingContext(), limit: 15, includePrefixes: true)
            XCTAssertTrue(
                StreamingMetrics.isCandidateListMonotonic(cands, rawCode: raw),
                "LexiconEngine output for '\(raw)' failed monotonicity: \(cands.map { "\($0.text)(\($0.consumedCodeLength))" })"
            )
        }
    }

    // MARK: - Mixed-Input Stable Window & Syllable Boundary

    func testMixedInputStableLengthCalculationAndFallbacks() {
        // Pure Chinese: 4 keys -> 2 chars, 5 keys -> 2 chars (3rd char incomplete).
        let cn4 = makeCandidate(
            text: "魔法",
            rawCode: "mofa",
            segments: [DecodedSegment(rawSlice: "mofa", text: "魔法", isEnglish: false)]
        )
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: cn4, keystrokeIndex: 5), 2)

        let cn5 = makeCandidate(
            text: "魔法少",
            rawCode: "mofau",
            segments: [DecodedSegment(rawSlice: "mofau", text: "魔法少", isEnglish: false)]
        )
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: cn5, keystrokeIndex: 6), 2)

        // Pure English: 5 keys (`githu`) -> 5 letters (not (6-1)/2 = 2).
        let en5 = makeCandidate(
            text: "githu",
            rawCode: "githu",
            segments: [DecodedSegment(rawSlice: "githu", text: "githu", isEnglish: true)]
        )
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: en5, keystrokeIndex: 6), 5)

        // Mixed EN + CN: `git` (3 EN) + `mo` (2 CN -> 1 char) = 4.
        let mixedEnCn = makeCandidate(
            text: "Git 魔",
            rawCode: "gitmo",
            segments: [
                DecodedSegment(rawSlice: "git", text: "Git", isEnglish: true),
                DecodedSegment(rawSlice: "mo", text: "魔", isEnglish: false),
            ]
        )
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: mixedEnCn, keystrokeIndex: 6), 4)

        // Mixed CN + EN: `woyckj` (6 CN -> 3 chars) + `githu` (5 EN -> 5 letters) = 8.
        let mixedCnEn = makeCandidate(
            text: "我要看 githu",
            rawCode: "woyckjgithu",
            segments: [
                DecodedSegment(rawSlice: "woyckj", text: "我要看", isEnglish: false),
                DecodedSegment(rawSlice: "githu", text: "githu", isEnglish: true),
            ]
        )
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: mixedCnEn, keystrokeIndex: 12), 8)

        // Fallback when prevTop1 is nil or lacks segments: max(1, (k - 1) / 2).
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: nil, keystrokeIndex: 7), 3)
        let noSegs = makeCandidate(text: "魔法", rawCode: "mofa", segments: [])
        XCTAssertEqual(StreamingMetrics.computeStableLength(prevTop1: noSegs, keystrokeIndex: 3), 1)
    }

    func testChineseEvenToOddBoundaryAfterOddLengthEnglishWord() {
        // `git` (3 keys, odd English) + `mofa` (4 keys, 2 Chinese chars):
        // k=4 (`gitm`), prev=`git` (EN 3) -> NOT a Chinese even->odd boundary.
        let prevGit = makeCandidate(
            text: "Git",
            rawCode: "git",
            segments: [DecodedSegment(rawSlice: "git", text: "Git", isEnglish: true)]
        )
        XCTAssertFalse(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: prevGit, keystrokeIndex: 4))

        // k=5 (`gitmo`), prev=`gitm` (EN 3 + CN 1) -> odd CN tail -> NOT even->odd (even though 5 % 2 == 1!).
        let prevGitM = makeCandidate(
            text: "Git 魔",
            rawCode: "gitm",
            segments: [
                DecodedSegment(rawSlice: "git", text: "Git", isEnglish: true),
                DecodedSegment(rawSlice: "m", text: "魔", isEnglish: false),
            ]
        )
        XCTAssertFalse(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: prevGitM, keystrokeIndex: 5))

        // k=6 (`gitmof`), prev=`gitmo` (EN 3 + CN 2) -> even CN tail -> IS Chinese even->odd (even though 6 % 2 == 0!).
        let prevGitMo = makeCandidate(
            text: "Git 魔",
            rawCode: "gitmo",
            segments: [
                DecodedSegment(rawSlice: "git", text: "Git", isEnglish: true),
                DecodedSegment(rawSlice: "mo", text: "魔", isEnglish: false),
            ]
        )
        XCTAssertTrue(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: prevGitMo, keystrokeIndex: 6))

        // k=7 (`gitmofa`), prev=`gitmof` (EN 3 + CN 3) -> odd CN tail -> NOT even->odd.
        let prevGitMof = makeCandidate(
            text: "Git 魔法",
            rawCode: "gitmof",
            segments: [
                DecodedSegment(rawSlice: "git", text: "Git", isEnglish: true),
                DecodedSegment(rawSlice: "mof", text: "魔法", isEnglish: false),
            ]
        )
        XCTAssertFalse(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: prevGitMof, keystrokeIndex: 7))

        // Fallback when segments are absent matches k % 2 == 1.
        XCTAssertTrue(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: nil, keystrokeIndex: 5))
        XCTAssertFalse(StreamingMetrics.isChineseEvenToOddBoundary(prevTop1: nil, keystrokeIndex: 6))
    }

    // MARK: - Case-Insensitive Stability & 4-Class Transition Consistency

    func testCanonicalCasingCorrectionDoesNotTriggerFlickerOrErrorToOtherError() {
        let prev = makeCandidate(
            text: "githu",
            rawCode: "githu",
            segments: [DecodedSegment(rawSlice: "githu", text: "githu", isEnglish: true)]
        )
        let curr = makeCandidate(
            text: "GitHub",
            rawCode: "github",
            segments: [DecodedSegment(rawSlice: "github", text: "GitHub", isEnglish: true, isProperNoun: true)]
        )

        // Aligned with expected "GitHub": stable + C->C + zero distance weight.
        let alignedEval = StreamingMetrics.evaluateTransition(
            prevTop1: prev,
            currTop1: curr,
            expectedNormChars: StreamingMetrics.normalizeForStreamingComparison("GitHub"),
            keystrokeIndex: 6
        )
        XCTAssertEqual(alignedEval.stableLen, 5)
        XCTAssertTrue(alignedEval.isStable, "github -> GitHub casing normalization must not count as flicker")
        XCTAssertEqual(alignedEval.transitionClass, .correctToCorrect)
        XCTAssertEqual(alignedEval.distanceWeight, 0.0)

        // Unaligned with expected "GitLab": stable + E->SameE (NOT E->OtherE) + zero distance weight.
        let unalignedEval = StreamingMetrics.evaluateTransition(
            prevTop1: prev,
            currTop1: curr,
            expectedNormChars: StreamingMetrics.normalizeForStreamingComparison("GitLab"),
            keystrokeIndex: 6
        )
        XCTAssertTrue(unalignedEval.isStable)
        XCTAssertEqual(unalignedEval.transitionClass, .errorToSameError)
        XCTAssertEqual(unalignedEval.distanceWeight, 0.0)

        // Empty candidates must never be counted as stable.
        let emptyEval = StreamingMetrics.evaluateTransition(
            prevTop1: nil,
            currTop1: nil,
            expectedNormChars: StreamingMetrics.normalizeForStreamingComparison("GitHub"),
            keystrokeIndex: 3
        )
        XCTAssertFalse(emptyEval.isStable)
    }
}
