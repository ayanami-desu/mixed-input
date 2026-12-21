import Foundation
import XCTest
@testable import MixedCore

final class SessionAndFormattingBugFixesTests: XCTestCase {

    // MARK: - 1. Punctuation commit + Backspace must not erroneously revert prior word learning

    func testBackspaceAfterStandaloneOrTrailingPunctuationDoesNotPrematurelyRevertWordLearning() {
        let engine = StubInputEngine(map: [
            "h": [makeCandidate("好", rawCode: "h")],
            "hc": [makeCandidate("好", rawCode: "hc"), makeCandidate("号", rawCode: "hc")],
        ])
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { engine }
        )
        let sid = "punct-backspace-undo"
        let baseCtx = TypingContext(precedingText: "", appPrior: .balanced)

        // Scenario A: commit 1-char word `好`, then standalone `,` -> `，`, then Backspace deletes `，`.
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 4, characters: "h", charactersIgnoringModifiers: "h", context: baseCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 8, characters: "c", charactersIgnoringModifiers: "c", context: baseCtx
        ))
        let wordCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: baseCtx
        ))
        XCTAssertEqual(wordCommit.commits.map(\.text), ["好"])

        let standalonePunct = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 43, characters: ",", charactersIgnoringModifiers: ",",
            context: TypingContext(precedingText: "好", appPrior: .balanced)
        ))
        XCTAssertEqual(standalonePunct.commits.map(\.text), ["，"])

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}",
            context: TypingContext(precedingText: "好，", appPrior: .balanced)
        ))
        host.drainLearningQueue()
        XCTAssertEqual(engine.recordedFeedbacks.count, 1)
        XCTAssertTrue(
            engine.revertedFeedbacks.isEmpty,
            "Deleting standalone punctuation after a committed word must not revert the earlier word's learning"
        )

        // Scenario B: commit 1-char word `好` together with `,` (`好，`).
        // First Backspace deletes `，` (must NOT revert `好`); second Backspace deletes `好` (MUST revert `好`).
        let sid2 = "punct-with-compose-undo"
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid2, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 4, characters: "h", charactersIgnoringModifiers: "h", context: baseCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid2, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 8, characters: "c", charactersIgnoringModifiers: "c", context: baseCtx
        ))
        let combined = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid2, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 43, characters: ",", charactersIgnoringModifiers: ",", context: baseCtx
        ))
        XCTAssertEqual(combined.commits.map(\.text), ["好", "，"])

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid2, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}",
            context: TypingContext(precedingText: "好，", appPrior: .balanced)
        ))
        host.drainLearningQueue()
        XCTAssertTrue(
            engine.revertedFeedbacks.isEmpty,
            "First Backspace only deletes trailing `，` and must not prematurely revert `好`"
        )

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid2, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}",
            context: TypingContext(precedingText: "好", appPrior: .balanced)
        ))
        host.drainLearningQueue()
        XCTAssertEqual(
            engine.revertedFeedbacks.count,
            1,
            "Second Backspace deletes `好` itself and should revert its learning"
        )
    }

    // MARK: - 2. Forgotten app-scoped short English acronym recovers on re-selection

    func testForgottenAppScopedShortEnglishAcronymRecoversOnReselectionAndReload() throws {
        let dir = try makeTempDir("usermem-scoped-acronym-recover")
        let dbURL = dir.appendingPathComponent("user.sqlite")
        let mem = UserMemory(sqliteURL: dbURL)

        // Forget built-in short English acronym `PR` for code `pr` (creates both user_forgotten and count = -1 demotion).
        mem.forgetSelection(rawCode: "pr", selectedText: "PR", isBuiltIn: true, timestamp: 1_700_000_001)
        XCTAssertTrue(mem.snapshot().isForgotten(rawCode: "pr", text: "PR"))

        // Re-select `PR` in an englishHeavy/code app -> isScopedShortEnAcronym == true.
        mem.recordSelectionWithFeedback(
            rawCode: "pr",
            chosenText: "PR",
            skippedTopTexts: ["骗人"],
            precedingText: "合并这个",
            appPrior: .englishHeavy,
            now: Date(timeIntervalSince1970: 1_700_000_010)
        )
        XCTAssertFalse(
            mem.snapshot().isForgotten(rawCode: "pr", text: "PR"),
            "Re-selecting a forgotten app-scoped short English acronym must clear forgotten & demoted state"
        )
        XCTAssertNil(
            mem.snapshot().userFreqBoost(rawCode: "pr", text: "PR"),
            "Scoped short English acronym re-selection must not pollute global user_freq"
        )

        // Verify persistence across SQLite reload.
        mem.flushSync()
        let reloaded = UserMemory(sqliteURL: dbURL)
        XCTAssertFalse(
            reloaded.snapshot().isForgotten(rawCode: "pr", text: "PR"),
            "Cleared forgotten/demoted state must survive SQLite reload"
        )
        XCTAssertGreaterThan(
            reloaded.snapshot().contextMarginBonus(
                rawCode: "pr",
                text: "PR",
                precedingText: "合并这个",
                appPrior: .englishHeavy,
                now: Date(timeIntervalSince1970: 1_700_000_020)
            ),
            0.0
        )
    }

    // MARK: - 3. Mixed/multi-word commit ending with English arms pendingEnglishAutoSpace

    func testEnglishEndingMixedAndMultiWordCommitArmsPendingEnglishAutoSpace() {
        XCTAssertTrue(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "Python"))
        XCTAssertTrue(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "用 Python"))
        XCTAssertTrue(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "用Python"))
        XCTAssertTrue(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "hello world"))
        XCTAssertTrue(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "升级 v2.3"))

        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "用 Python。"))
        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "用 Python "))
        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "self."))
        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "foo_"))
        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "买了 123"))
        XCTAssertFalse(MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: "你好"))

        // End-to-end InputSessionHost flow: commit `用 Python`, then immediately commit `script` -> ` script`.
        let engine = StubInputEngine(map: [
            "y": [makeCandidate("用", rawCode: "y")],
            "ys": [makeCandidate("用 Python", rawCode: "ys")],
            "s": [makeCandidate("s", rawCode: "s", isEnglish: true)],
            "sc": [makeCandidate("script", rawCode: "sc", isEnglish: true)],
        ])
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "mixed-en-tail-autospace"

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 16, characters: "y", charactersIgnoringModifiers: "y",
            context: TypingContext(precedingText: "", appPrior: .balanced)
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 1, characters: "s", charactersIgnoringModifiers: "s",
            context: TypingContext(precedingText: "", appPrior: .balanced)
        ))
        let firstCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ",
            context: TypingContext(precedingText: "", appPrior: .balanced)
        ))
        XCTAssertEqual(firstCommit.commits.map(\.text), ["用 Python"])

        let afterFirstCtx = TypingContext(precedingText: "用 Python", appPrior: .balanced)
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 1, characters: "s", charactersIgnoringModifiers: "s", context: afterFirstCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 8, characters: "c", charactersIgnoringModifiers: "c", context: afterFirstCtx
        ))
        let secondCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 6, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: afterFirstCtx
        ))
        XCTAssertEqual(
            secondCommit.commits.map(\.text),
            [" script"],
            "A mixed Chinese-English commit ending with an English word must insert a space before the next English commit"
        )
    }

    // MARK: - 4. English contraction apostrophe inside Chinese clause stays half-width

    func testEnglishContractionApostropheStaysHalfWidthInsideChineseClause() {
        let formatter = MixedTextFormatter()

        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "我觉得 it"), "'")
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "这个 don"), "'")
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "用 Apple"), "'")

        // Full-width Chinese single quote cases remain unchanged.
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "所谓"), "‘")
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "我觉得 it "), "‘")
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "所谓‘Python"), "’")

        // Option + ' still inverts to full-width `‘`.
        XCTAssertEqual(formatter.formatPunctuation("'", precedingText: "我觉得 it", invertWidth: true), "‘")
    }

    // MARK: - 5. Trailing full-width Chinese punctuation never leaks half-width punctuation

    func testFullWidthChinesePunctuationTailDoesNotLeakHalfWidthPunctuation() {
        let formatter = MixedTextFormatter()

        for preceding in ["版本 1.0，", "打开 github.com）", "Python，", "售价 100："] {
            XCTAssertEqual(
                ClauseLanguageAnalyzer.inferState(precedingText: preceding),
                .chinesePrimary,
                "Expected chinesePrimary after trailing full-width punctuation in '\(preceding)'"
            )
            XCTAssertEqual(formatter.formatPunctuation("(", precedingText: preceding), "（", "Failed '(' for '\(preceding)'")
            XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: preceding), "“", "Failed '\"' for '\(preceding)'")
            XCTAssertEqual(formatter.formatPunctuation(".", precedingText: preceding), "。", "Failed '.' for '\(preceding)'")
            XCTAssertEqual(formatter.formatPunctuation(":", precedingText: preceding), "：", "Failed ':' for '\(preceding)'")
        }

        // In englishHeavy apps, a clause ending in full-width sentence punctuation (`Python。`) stays Chinese prose.
        XCTAssertEqual(
            ClauseLanguageAnalyzer.inferState(precedingText: "Python。", appPrior: .englishHeavy),
            .chinesePrimary
        )
        XCTAssertEqual(
            formatter.formatPunctuation(",", precedingText: "Python。", appPrior: .englishHeavy),
            "，"
        )
        XCTAssertEqual(
            formatter.formatPunctuation("(", precedingText: "Python。", appPrior: .englishHeavy),
            "（"
        )

        // Existing English-after-Chinese-period and bracket closing behavior remain intact.
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "你好。hello"), ",")
        XCTAssertEqual(formatter.formatPunctuation(")", precedingText: "支持（macOS 15"), "）")
    }

    // MARK: - 6. Quote state resets on cursor movement/editing and syncs with preceding text

    func testQuoteStateResetsAfterNavigationEditingAndSyncsWithPrecedingText() {
        // passThroughEffect must reset quoteState on navigation & editing keys.
        let navAndEditKeyCodes: [UInt16] = [36, 48, 53, 115, 117, 119, 123, 124, 125, 126]
        for code in navAndEditKeyCodes {
            let eff = CompositionKeyRouter.passThroughEffect(
                keyCode: code, characters: "", hasCommand: false, hasControl: false, hasOption: false
            )
            XCTAssertTrue(eff.resetsQuoteState, "Expected resetsQuoteState=true for keyCode \(code)")
        }
        XCTAssertTrue(
            CompositionKeyRouter.passThroughEffect(
                keyCode: 51, characters: "\u{7F}", hasCommand: true, hasControl: false, hasOption: false
            ).resetsQuoteState
        )
        XCTAssertTrue(
            CompositionKeyRouter.passThroughEffect(
                keyCode: 51, characters: "\u{7F}", hasCommand: false, hasControl: false, hasOption: true
            ).resetsQuoteState
        )
        XCTAssertTrue(
            CompositionKeyRouter.passThroughEffect(
                keyCode: 6, characters: "z", hasCommand: true, hasControl: false, hasOption: false
            ).resetsQuoteState
        )

        // End-to-end InputSessionHost tests for Backspace, arrow navigation, and quotes spanning `。`.
        let engine = StubInputEngine(map: [:])
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "quote-sync-session"

        // Open quote -> Backspace removes `“` -> next `"` opens `“` instead of `”`.
        let q1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 39, characters: "\"", charactersIgnoringModifiers: "'",
            modifiers: [.shift], context: TypingContext(precedingText: "你好", appPrior: .balanced)
        ))
        XCTAssertEqual(q1.commits.map(\.text), ["“"])

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}",
            context: nil
        ))

        let q2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 39, characters: "\"", charactersIgnoringModifiers: "'",
            modifiers: [.shift], context: TypingContext(precedingText: "你好", appPrior: .balanced)
        ))
        XCTAssertEqual(q2.commits.map(\.text), ["“"], "After backspacing an opening quote, next quote must open `“`")

        // Left arrow moves cursor elsewhere -> next `"` opens `“` even if context is nil.
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 123, characters: "", charactersIgnoringModifiers: "",
            context: nil
        ))
        let q3 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 39, characters: "\"", charactersIgnoringModifiers: "'",
            modifiers: [.shift], context: nil
        ))
        XCTAssertEqual(q3.commits.map(\.text), ["“"], "After arrow navigation, quote state must reset to opening `“`")

        // Quote spanning a Chinese period (`“第一句。第二句`) still closes with `”`.
        let q4 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 6, kind: .keyDown,
            keyCode: 39, characters: "\"", charactersIgnoringModifiers: "'",
            modifiers: [.shift], context: TypingContext(precedingText: "“第一句。第二句", appPrior: .balanced)
        ))
        XCTAssertEqual(q4.commits.map(\.text), ["”"], "Open quote spanning `。` in the same paragraph must still close with `”`")
    }
}
