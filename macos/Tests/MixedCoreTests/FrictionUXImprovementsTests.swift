import Foundation
import XCTest
@testable import MixedCore

final class FrictionUXImprovementsTests: XCTestCase {

    // MARK: - P1-2: Chinese-Clause .codeOrURL Punctuation Rules

    func testChineseClauseCodeOrURLKeepsClausePunctuationFullWidth() {
        let formatter = MixedTextFormatter()

        // Path tail in a Chinese clause: clause-level punctuation stays full-width
        for (key, expected): (Character, String) in [(",", "，"), ("?", "？"), ("!", "！"), (";", "；")] {
            XCTAssertEqual(
                formatter.formatPunctuation(key, precedingText: "经上传到~/.ssh/"),
                expected,
                "Path tail in Chinese clause should keep '\(key)' full-width"
            )
        }

        // Alphanumeric token tail in a Chinese clause (`4h18g 4h24g`, `v2`)
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "配置 4h18g 4h24g"), "，")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "升级到 v2"), "，")
        XCTAssertEqual(formatter.formatPunctuation("?", precedingText: "升级到 v2"), "？")
        XCTAssertEqual(formatter.formatPunctuation("!", precedingText: "终于跑通 v2"), "！")
        XCTAssertEqual(formatter.formatPunctuation(";", precedingText: "支持 4h24g"), "；")

        // Domain tail in a Chinese clause
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "访问 github.com"), "，")
        XCTAssertEqual(formatter.formatPunctuation("?", precedingText: "能打开 github.com"), "？")
        XCTAssertEqual(formatter.formatPunctuation("!", precedingText: "快看 github.com"), "！")
        XCTAssertEqual(formatter.formatPunctuation(";", precedingText: "先看 github.com"), "；")

        // Numeric tail in a Chinese clause (existing behavior preserved)
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "圆周率是 3.14"), "，")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "我今年 18"), "，")
    }

    func testCodeOrURLKeepsContinuationAndSyntaxPunctuationHalfWidth() {
        let formatter = MixedTextFormatter()

        // Continuation/syntax punctuation in Chinese+code clause stays half-width
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "访问 github.com"), ".")
        XCTAssertEqual(formatter.formatPunctuation("/", precedingText: "访问 github.com"), "/")
        XCTAssertEqual(formatter.formatPunctuation(":", precedingText: "访问 github.com"), ":")
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "github.com"), ".")
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "经上传到~/.ssh/"), ".")
        XCTAssertEqual(formatter.formatPunctuation("/", precedingText: "经上传到~/.ssh"), "/")
        XCTAssertEqual(formatter.formatPunctuation("\\", precedingText: "路径 C:\\Users"), "\\")
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "圆周率大约是 3"), ".")
        XCTAssertEqual(formatter.formatPunctuation(":", precedingText: "当前时间 12"), ":")

        // Pure-ASCII code/alphanumeric clauses (no CJK) stay half-width even for `,`
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "4h18g 4h24g"), ",")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "see github.com"), ",")
        XCTAssertEqual(formatter.formatPunctuation(";", precedingText: "return v2"), ";")

        // Active raw code in composition keeps punctuation half-width
        XCTAssertEqual(
            formatter.formatPunctuation(".", precedingText: "请访问 ", activeRawCode: "github.com"),
            "."
        )
        XCTAssertEqual(
            formatter.formatPunctuation(",", precedingText: "请访问 ", activeRawCode: "github.com"),
            ","
        )
    }

    // MARK: - P2-1: CompositionCommitResult.wasIncremental Accuracy

    func testCompositionCommitResultDefaultWasIncrementalIsFalse() {
        let compat = CompositionCommitResult(
            text: "实现方案",
            fullRawCode: "uixmfh",
            learnedSelections: [LearnedSelection(rawCode: "uixmfh", text: "实现方案")]
        )
        XCTAssertFalse(compat.wasIncremental)
    }

    func testSingleShotMultiSegmentCommitIsNotIncremental() {
        let formatter = MixedTextFormatter()
        var session = CompositionSession()
        for ch in "uixmfhan" { session.append(ch) }

        // Single-shot full-span candidate with multiple multi-char Chinese segments produces
        // `learnedSelections.count > 1`, yet `wasIncremental` MUST be `false`.
        let fullCand = Candidate(
            text: "实现方案",
            rawCode: "uixmfhan",
            score: -10.0,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "uixm", text: "实现", isEnglish: false),
                DecodedSegment(rawSlice: "fhan", text: "方案", isEnglish: false),
            ],
            consumedCodeLength: 8
        )

        let outcome = session.select(candidate: fullCand, formatter: formatter)
        guard case .committed(let result) = outcome else {
            return XCTFail("Expected single-shot full-span selection to commit immediately")
        }
        XCTAssertFalse(result.wasIncremental)
        XCTAssertGreaterThan(result.learnedSelections.count, 1)
        XCTAssertEqual(result.text, "实现方案")
    }

    func testCommitAllSingleShotIsNotIncremental() {
        let formatter = MixedTextFormatter()
        var session = CompositionSession()
        for ch in "uixmfhan" { session.append(ch) }

        let fullCand = Candidate(
            text: "实现方案",
            rawCode: "uixmfhan",
            score: -10.0,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "uixm", text: "实现", isEnglish: false),
                DecodedSegment(rawSlice: "fhan", text: "方案", isEnglish: false),
            ],
            consumedCodeLength: 8
        )

        let result = session.commitAll(highlighted: fullCand, fullSpanFallback: fullCand, formatter: formatter)
        XCTAssertFalse(result.wasIncremental)
        XCTAssertEqual(result.text, "实现方案")
    }

    func testMultiStepPartialComposeSetsWasIncrementalTrue() {
        let formatter = MixedTextFormatter()
        var session = CompositionSession()
        for ch in "xpyiuixm" { session.append(ch) }

        let prefixCand = Candidate(
            text: "协议",
            rawCode: "xpyi",
            score: -8.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "xpyi", text: "协议", isEnglish: false)],
            consumedCodeLength: 4
        )
        let step1 = session.select(candidate: prefixCand, formatter: formatter)
        XCTAssertEqual(step1, .partialLocked(lockedText: "协议", remainingRawCode: "uixm"))

        let suffixCand = Candidate(
            text: "实现",
            rawCode: "uixm",
            score: -8.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "uixm", text: "实现", isEnglish: false)],
            consumedCodeLength: 4
        )
        let step2 = session.select(candidate: suffixCand, formatter: formatter)
        guard case .committed(let result) = step2 else {
            return XCTFail("Expected second step to commit")
        }
        XCTAssertTrue(result.wasIncremental)
        XCTAssertEqual(result.text, "协议实现")
        XCTAssertEqual(result.fullRawCode, "xpyiuixm")
        XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "xpyiuixm", text: "协议实现")))
        XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "xpyi", text: "协议")))
        XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "uixm", text: "实现")))
    }

    // MARK: - P2-3: ContextProvider English-Heavy Bundle Classification

    func testExpandedEnglishHeavyBundlesClassification() {
        let newEnglishHeavy = [
            "dev.zed.Zed",
            "com.exafunction.windsurf",
            "org.alacritty",
            "io.alacritty",
            "net.kovidgoyal.kitty",
            "com.github.wez.wezterm",
            "com.sublimetext.4",
            "com.neovide.neovide",
            "com.jetbrains.goland",
            "com.jetbrains.WebStorm",
            "com.jetbrains.CLion",
            "com.jetbrains.rider",
        ]
        for bundleID in newEnglishHeavy {
            XCTAssertEqual(
                ContextProvider.classifyAppPrior(bundleID: bundleID),
                .englishHeavy,
                "Expected \(bundleID) to be classified as .englishHeavy"
            )
        }

        // Existing terminals/IDEs remain .englishHeavy
        for existing in ["com.apple.Terminal", "com.googlecode.iterm2", "com.microsoft.VSCode", "com.apple.dt.Xcode"] {
            XCTAssertEqual(ContextProvider.classifyAppPrior(bundleID: existing), .englishHeavy)
        }

        // Chat apps remain .chineseHeavy
        for chat in ["com.tencent.xinWeChat", "com.tencent.qq", "com.alibaba.DingTalkMac", "com.electron.lark"] {
            XCTAssertEqual(ContextProvider.classifyAppPrior(bundleID: chat), .chineseHeavy)
        }

        // Browsers and AI chat apps must stay .balanced
        for balanced in [
            "com.apple.Safari",
            "com.google.Chrome",
            "company.thebrowser.Browser",
            "com.anthropic.claudefordesktop",
            "com.openai.chat",
        ] {
            XCTAssertEqual(
                ContextProvider.classifyAppPrior(bundleID: balanced),
                .balanced,
                "Expected browser/AI chat app \(balanced) to stay .balanced"
            )
        }
        XCTAssertEqual(ContextProvider.classifyAppPrior(bundleID: nil), .balanced)
    }

    // MARK: - Printable ASCII Symbols During Composition (`/`, `@`, `#`, `~`, etc.)

    func testSlashAndOtherPrintableASCIISymbolsCommitInsteadOfPassingThroughWhileComposing() {
        let symbols: [(UInt16, Character)] = [
            (44, "/"),
            (19, "@"),
            (20, "#"),
            (23, "%"),
            (26, "&"),
            (28, "*"),
            (50, "~"),
            (50, "`"),
            (33, "{"),
            (30, "}"),
            (42, "|"),
        ]

        for (keyCode, ch) in symbols {
            for expanded in [false, true] {
                for count in [0, 1, 5] {
                    let act = CompositionKeyRouter.route(
                        keyCode: keyCode,
                        characters: String(ch),
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "u",
                        candidateCount: count,
                        selectedIndex: 0,
                        pageSize: 5,
                        inputMode: .chineseMixed,
                        isExpanded: expanded
                    )
                    XCTAssertEqual(
                        act,
                        .handlePunctuation(ch),
                        "Printable symbol '\(ch)' while composing must commit via .handlePunctuation, never .passThrough"
                    )
                }
            }

            // When NOT composing, these ASCII symbols pass through untouched.
            let idleAct = CompositionKeyRouter.route(
                keyCode: keyCode,
                characters: String(ch),
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                pageSize: 5,
                inputMode: .chineseMixed,
                isExpanded: false
            )
            XCTAssertEqual(
                idleAct,
                .passThrough,
                "Symbol '\(ch)' when not composing must still pass through"
            )
        }

        // Formatting `/` and other non-fullwidth symbols after Chinese prose preserves half-width ASCII.
        let formatter = MixedTextFormatter()
        XCTAssertEqual(formatter.formatPunctuation("/", precedingText: "比如"), "/")
        XCTAssertEqual(formatter.formatPunctuation("@", precedingText: "比如"), "@")
        XCTAssertEqual(formatter.formatPunctuation("#", precedingText: "比如"), "#")
        XCTAssertEqual(formatter.formatPunctuation("~", precedingText: "比如"), "~")
    }

    // MARK: - Backspace Priority: Cancel Locked Candidate Before Deleting Raw Code

    func testBackspaceCancelsLockedCandidatesBeforeDeletingRawCode() {
        let formatter = MixedTextFormatter()
        var session = CompositionSession()
        for ch in "biruxlveyh" { session.append(ch) }

        let pickBiru = Candidate(
            text: "比如",
            rawCode: "biru",
            score: -5.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "biru", text: "比如", isEnglish: false)],
            consumedCodeLength: 4
        )
        let pickXiang = Candidate(
            text: "像",
            rawCode: "xl",
            score: -5.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "xl", text: "像", isEnglish: false)],
            consumedCodeLength: 2
        )

        XCTAssertEqual(session.select(candidate: pickBiru, formatter: formatter), .partialLocked(lockedText: "比如", remainingRawCode: "xlveyh"))
        XCTAssertEqual(session.select(candidate: pickXiang, formatter: formatter), .partialLocked(lockedText: "比如像", remainingRawCode: "veyh"))

        // 1st Backspace cancels `像` (restoring `xl` before `veyh`) instead of deleting `h`.
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "比如")
        XCTAssertEqual(session.remainingRawCode, "xlveyh")
        XCTAssertEqual(session.cursorOffset, 6)

        // 2nd Backspace cancels `比如` (restoring `biru`).
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "")
        XCTAssertEqual(session.remainingRawCode, "biruxlveyh")
        XCTAssertEqual(session.cursorOffset, 10)

        // 3rd Backspace has no locked candidates left, so it deletes the trailing raw code char `h`.
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.remainingRawCode, "biruxlvey")
        XCTAssertEqual(session.cursorOffset, 9)
    }

    func testBackspaceStillEditsMidStringWhenCaretMovedInsideRemainingRawCode() {
        let formatter = MixedTextFormatter()
        var session = CompositionSession()
        for ch in "biruxlveyh" { session.append(ch) }

        let pickBiru = Candidate(
            text: "比如",
            rawCode: "biru",
            score: -5.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "biru", text: "比如", isEnglish: false)],
            consumedCodeLength: 4
        )
        let pickXiang = Candidate(
            text: "像",
            rawCode: "xl",
            score: -5.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "xl", text: "像", isEnglish: false)],
            consumedCodeLength: 2
        )

        _ = session.select(candidate: pickBiru, formatter: formatter)
        _ = session.select(candidate: pickXiang, formatter: formatter)

        // Move caret explicitly into the middle of `veyh`: `比如像ve|yh`
        XCTAssertTrue(session.moveCursorLeft())
        XCTAssertTrue(session.moveCursorLeft())
        XCTAssertEqual(session.cursorOffset, 2)

        // Backspace edits `e` before caret while keeping `比如像` locked.
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "比如像")
        XCTAssertEqual(session.remainingRawCode, "vyh")
        XCTAssertEqual(session.cursorOffset, 1)

        // Next Backspace deletes `v`, reaching leading boundary `比如像|yh` (offset 0).
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "比如像")
        XCTAssertEqual(session.remainingRawCode, "yh")
        XCTAssertEqual(session.cursorOffset, 0)

        // Next Backspace at offset 0 unlocks `像` and preserves the caret right after `xl` (`比如xl|yh`).
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "比如")
        XCTAssertEqual(session.remainingRawCode, "xlyh")
        XCTAssertEqual(session.cursorOffset, 2)

        // Subsequent Backspace at mid-string offset 2 edits `l` from `xl`.
        XCTAssertTrue(session.backspace())
        XCTAssertEqual(session.lockedText(formatter: formatter), "比如")
        XCTAssertEqual(session.remainingRawCode, "xyh")
        XCTAssertEqual(session.cursorOffset, 1)
    }
}
