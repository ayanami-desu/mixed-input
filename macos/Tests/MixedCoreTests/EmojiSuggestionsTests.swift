import XCTest
@testable import MixedCore

final class EmojiSuggestionsTests: XCTestCase {
    private final class RecordingMockEngine: InputEngine, @unchecked Sendable {
        struct FeedbackCall: Equatable {
            let rawCode: String
            let chosenText: String
            let skippedTopTexts: [String]
        }

        private let lock = NSLock()
        private let handler: @Sendable (String) -> [Candidate]
        private var _recordedFeedbacks: [FeedbackCall] = []
        private var _revertedFeedbacks: [FeedbackCall] = []
        private var _forgotten: [(String, String)] = []

        init(handler: @escaping @Sendable (String) -> [Candidate]) {
            self.handler = handler
        }

        var recordedFeedbacks: [FeedbackCall] { lock.withLock { _recordedFeedbacks } }
        var revertedFeedbacks: [FeedbackCall] { lock.withLock { _revertedFeedbacks } }
        var forgotten: [(String, String)] { lock.withLock { _forgotten } }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            Array(handler(rawCode).prefix(limit))
        }

        func recordSelection(rawCode: String, selectedText: String) {
            recordSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: selectedText,
                skippedTopTexts: [],
                precedingText: "",
                appPrior: .balanced
            )
        }

        func recordSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            lock.withLock {
                _recordedFeedbacks.append(
                    FeedbackCall(rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts)
                )
            }
        }

        func revertSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            lock.withLock {
                _revertedFeedbacks.append(
                    FeedbackCall(rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts)
                )
            }
        }

        func forgetSelection(rawCode: String, selectedText: String) {
            lock.withLock {
                _forgotten.append((rawCode, selectedText))
            }
        }
    }

    private static func buildCand(_ text: String, rawCode: String, consumed: Int? = nil, score: Double = 0.0, isEnglish: Bool = false) -> Candidate {
        Candidate(
            text: text,
            rawCode: rawCode,
            score: score,
            source: .neuralRescorer,
            segments: [DecodedSegment(rawSlice: String(rawCode.prefix(consumed ?? rawCode.count)), text: text, isEnglish: isEnglish)],
            consumedCodeLength: consumed ?? rawCode.count
        )
    }

    private func makeCand(_ text: String, rawCode: String, consumed: Int? = nil, score: Double = 0.0, isEnglish: Bool = false) -> Candidate {
        Self.buildCand(text, rawCode: rawCode, consumed: consumed, score: score, isEnglish: isEnglish)
    }

    func testBundledEmojiMapContainsPureChineseAndEnglishWithoutNoise() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
        let tsvURL = repoRoot.appendingPathComponent("config/emoji_map.tsv")
        XCTAssertTrue(FileManager.default.fileExists(atPath: tsvURL.path), "config/emoji_map.tsv should exist")

        let lex = try EmojiLexicon.load(from: tsvURL)
        XCTAssertGreaterThan(lex.count, 5000)

        // Chinese lookups
        XCTAssertEqual(lex.emojis(for: "笑哭"), ["🤣", "😂"])
        XCTAssertEqual(lex.emojis(for: "点赞"), ["👍"])
        XCTAssertEqual(lex.emojis(for: "苹果"), ["🍎", "🍏"])
        XCTAssertEqual(lex.emojis(for: "火"), ["🔥"])
        XCTAssertEqual(lex.emojis(for: "咖啡"), ["☕"])

        // English lookups (case-insensitive)
        XCTAssertEqual(lex.emojis(for: "fire"), ["🔥"])
        XCTAssertEqual(lex.emojis(for: "Fire"), ["🔥"])
        XCTAssertEqual(lex.emojis(for: "ROCKET"), ["🚀"])
        XCTAssertEqual(lex.emojis(for: "smile").first, "😊")
        XCTAssertEqual(lex.emojis(for: "ok").first, "👌")
        XCTAssertEqual(lex.emojis(for: "cat").first, "🐱")

        // Pure-emoji hygiene: no currency/symbol-only entries and no common code/stopwords
        XCTAssertTrue(lex.emojis(for: "人民币").isEmpty)
        for noisy in ["the", "for", "set", "get", "map", "list", "code", "git", "file", "a", "b", "copyright", "tm"] {
            XCTAssertTrue(lex.emojis(for: noisy).isEmpty, "Unexpected emoji mapping for noisy key '\(noisy)'")
        }
    }

    func testExpanderPlacesEmojisNearRearOfFirstPageProtectingLeadingSlots() {
        let lex = EmojiLexicon(entries: [
            "笑哭": ["🤣", "😂"],
            "smile": ["😊", "😄", "🙂"],
            "fire": ["🔥"],
        ])

        // Case 1: 8 full-span Chinese candidates + 2 emojis -> placed at indices 5, 6 (slots 6, 7)
        let cnBase = ["笑哭", "效果", "校服", "孝顺", "销毁", "小酷", "消苦", "校库"]
            .enumerated()
            .map { makeCand($0.element, rawCode: "xg", score: Double(10 - $0.offset)) }
        let cnExpanded = EmojiCandidateExpander.expand(candidates: cnBase, rawCode: "xg", lexicon: lex)
        XCTAssertEqual(cnExpanded.count, 10)
        XCTAssertEqual(cnExpanded.prefix(5).map(\.text), ["笑哭", "效果", "校服", "孝顺", "销毁"])
        XCTAssertEqual(cnExpanded[5].text, "🤣")
        XCTAssertEqual(cnExpanded[6].text, "😂")
        XCTAssertTrue(cnExpanded[5].isEmoji)
        XCTAssertTrue(cnExpanded[6].isEmoji)
        XCTAssertEqual(cnExpanded[7].text, "小酷")

        // Case 2: 7 full-span English candidates + 3 emojis -> protect first 4, emojis at indices 4, 5, 6
        let enBase = ["Smile", "Smiles", "Smiled", "Smiley", "Smail", "Smole", "Smyle"]
            .enumerated()
            .map { makeCand($0.element, rawCode: "smile", score: Double(10 - $0.offset), isEnglish: true) }
        let enExpanded = EmojiCandidateExpander.expand(candidates: enBase, rawCode: "smile", lexicon: lex)
        XCTAssertEqual(enExpanded.prefix(4).map(\.text), ["Smile", "Smiles", "Smiled", "Smiley"])
        XCTAssertEqual(enExpanded[4...6].map(\.text), ["😊", "😄", "🙂"])

        // Case 3: Fewer full-span candidates than protected slots + trailing partial candidates ->
        // emojis go right after full-span candidates and ahead of partials.
        let shortBase = [
            makeCand("fire", rawCode: "fire", consumed: 4, score: 10, isEnglish: true),
            makeCand("飞人", rawCode: "fire", consumed: 4, score: 8),
            makeCand("飞", rawCode: "fire", consumed: 2, score: 5),
        ]
        let shortExpanded = EmojiCandidateExpander.expand(candidates: shortBase, rawCode: "fire", lexicon: lex)
        XCTAssertEqual(shortExpanded.map(\.text), ["fire", "飞人", "🔥", "飞"])
        XCTAssertTrue(shortExpanded[2].isEmoji)
    }

    func testExpanderSkipsLongSentences() {
        let lex = EmojiLexicon(entries: ["今天天气真好": ["☀️"]])
        let longCands = [makeCand("今天天气真好", rawCode: "jbtitqzh", score: 10)]
        let expanded = EmojiCandidateExpander.expand(candidates: longCands, rawCode: "jbtitqzh", lexicon: lex)
        XCTAssertEqual(expanded.map(\.text), ["今天天气真好"])
    }

    func testSelectingEmojiCommitsTextWithoutEnteringUserMemoryOrPenalizingSkippedWords() {
        let lex = EmojiLexicon(entries: ["笑哭": ["🤣", "😂"]])
        let engine = RecordingMockEngine { code in
            if code == "xg" {
                return ["笑哭", "效果", "校服", "孝顺", "销毁", "小酷"]
                    .enumerated()
                    .map { Self.buildCand($0.element, rawCode: "xg", score: Double(10 - $0.offset)) }
            }
            return [Self.buildCand(code, rawCode: code, isEnglish: true)]
        }

        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableEmojiSuggestions: true),
            engineProvider: { engine },
            emojiLexiconProvider: { lex }
        )

        let sid = "emoji-session"
        var seq: UInt64 = 0
        func sendKey(keyCode: UInt16, chars: String, modifiers: KeyEventModifiers = []) -> ShellActionResponse {
            seq += 1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: keyCode,
                characters: chars,
                charactersIgnoringModifiers: chars,
                modifiers: modifiers,
                timestamp: Double(seq),
                pageSize: 7,
                context: TypingContext()
            ))
            if resp.candidatesPending {
                return host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: seq))
            }
            return resp
        }

        _ = sendKey(keyCode: 7, chars: "x")
        let panelResp = sendKey(keyCode: 5, chars: "g")
        let candidates = panelResp.candidatePanel?.candidates ?? []
        XCTAssertEqual(candidates.prefix(7), ["笑哭", "效果", "校服", "孝顺", "销毁", "🤣", "😂"])

        // Select slot 6 (index 5 -> 🤣) using digit key '6'
        let commitResp = sendKey(keyCode: 22, chars: "6")
        XCTAssertEqual(commitResp.commits.map(\.text), ["🤣"])
        XCTAssertFalse(commitResp.isComposing)

        // MUST NOT enter UserMemory or record skipped-top penalties
        XCTAssertTrue(engine.recordedFeedbacks.isEmpty, "Selecting an emoji must never write to UserMemory")

        // Immediate backspace after committing emoji must not trigger revertSelectionWithFeedback
        _ = sendKey(keyCode: 51, chars: "\u{7F}")
        XCTAssertTrue(engine.revertedFeedbacks.isEmpty)
    }

    func testSelectingNormalCandidateAfterEmojiExcludesEmojiFromSkippedTopTexts() {
        let lex = EmojiLexicon(entries: ["fire": ["🔥"]])
        let engine = RecordingMockEngine { code in
            if code == "fire" {
                return [
                    Self.buildCand("fire", rawCode: "fire", score: 10, isEnglish: true),
                    Self.buildCand("飞人", rawCode: "fire", score: 8),
                    Self.buildCand("发人", rawCode: "fire", score: 7),
                    Self.buildCand("匪人", rawCode: "fire", score: 6),
                    Self.buildCand("非人", rawCode: "fire", score: 5),
                    Self.buildCand("肥肉", rawCode: "fire", score: 4),
                    Self.buildCand("费人", rawCode: "fire", score: 3),
                ]
            }
            return [Self.buildCand(code, rawCode: code, isEnglish: true)]
        }

        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableEmojiSuggestions: true),
            engineProvider: { engine },
            emojiLexiconProvider: { lex }
        )

        let sid = "emoji-skip-session"
        var seq: UInt64 = 0
        func sendKey(keyCode: UInt16, chars: String) -> ShellActionResponse {
            seq += 1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: keyCode,
                characters: chars,
                charactersIgnoringModifiers: chars,
                modifiers: [],
                timestamp: Double(seq),
                pageSize: 7,
                context: TypingContext()
            ))
            if resp.candidatesPending {
                return host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: seq))
            }
            return resp
        }

        _ = sendKey(keyCode: 3, chars: "f")
        _ = sendKey(keyCode: 34, chars: "i")
        _ = sendKey(keyCode: 15, chars: "r")
        let panelResp = sendKey(keyCode: 14, chars: "e")
        let candidates = panelResp.candidatePanel?.candidates ?? []
        // Index 6 should be 🔥, index 7 should be 费人
        XCTAssertEqual(candidates[6], "🔥")
        XCTAssertEqual(candidates[7], "费人")

        // Select index 7 ("费人") via command
        seq += 1
        let selectResp = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: seq,
            command: .selectCandidate(index: 7)
        ))
        XCTAssertEqual(selectResp.commits.map(\.text), ["费人"])
        XCTAssertEqual(engine.recordedFeedbacks.count, 1)
        XCTAssertFalse(engine.recordedFeedbacks[0].skippedTopTexts.contains("🔥"))
    }

    func testForgettingHighlightedEmojiIsIgnoredAndSettingToggleWorks() throws {
        let lex = EmojiLexicon(entries: ["fire": ["🔥"]])
        let engine = RecordingMockEngine { code in
            [Self.buildCand("fire", rawCode: code, score: 10, isEnglish: true)]
        }
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableEmojiSuggestions: true),
            engineProvider: { engine },
            emojiLexiconProvider: { lex }
        )

        let sid = "emoji-toggle-session"
        var seq: UInt64 = 0
        func sendKey(keyCode: UInt16, chars: String, modifiers: KeyEventModifiers = []) -> ShellActionResponse {
            seq += 1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: keyCode,
                characters: chars,
                charactersIgnoringModifiers: chars,
                modifiers: modifiers,
                timestamp: Double(seq),
                pageSize: 7,
                context: TypingContext()
            ))
            if resp.candidatesPending {
                return host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: seq))
            }
            return resp
        }

        let respOn = sendKey(keyCode: 3, chars: "f")
        XCTAssertEqual(respOn.candidatePanel?.candidates, ["fire", "🔥"])

        // Move highlight right to 🔥 and press Ctrl+Backspace (forget candidate)
        _ = sendKey(keyCode: 124, chars: "")
        _ = sendKey(keyCode: 51, chars: "\u{7F}", modifiers: [.control])
        XCTAssertTrue(engine.forgotten.isEmpty, "Emoji candidates must never be added to forgotten table")

        // Disable emoji suggestions -> cache invalidated & emoji disappears
        host.updateSettings(AppSettingsSnapshot(enableEmojiSuggestions: false))
        _ = sendKey(keyCode: 53, chars: "") // Esc clear
        let respOff = sendKey(keyCode: 3, chars: "f")
        XCTAssertEqual(respOff.candidatePanel?.candidates, ["fire"])
    }

    func testIncrementalCommitWithEmojiLearnsOnlyNormalSegment() {
        var session = CompositionSession()
        session.append("h")
        session.append("o")
        session.append("x")
        session.append("g")

        let normalPrefix = Candidate(
            text: "好",
            rawCode: "hoxg",
            score: 5.0,
            source: .neuralRescorer,
            segments: [DecodedSegment(rawSlice: "ho", text: "好", isEnglish: false)],
            consumedCodeLength: 2
        )
        let partialOutcome = session.select(candidate: normalPrefix)
        guard case .partialLocked = partialOutcome else {
            return XCTFail("Expected partialLocked")
        }

        let emojiCand = Candidate(
            text: "🤣",
            rawCode: "xg",
            score: -90.0,
            source: .emoji,
            segments: [DecodedSegment(rawSlice: "xg", text: "🤣", isEnglish: false)],
            consumedCodeLength: 2
        )
        let commitOutcome = session.select(candidate: emojiCand)
        guard case .committed(let result) = commitOutcome else {
            return XCTFail("Expected committed")
        }
        XCTAssertEqual(result.text, "好🤣")
        // Only the normal segment ("ho" -> "好") may be learned; neither "🤣" nor "好🤣" may enter memory!
        XCTAssertEqual(result.learnedSelections, [LearnedSelection(rawCode: "ho", text: "好")])
    }
}
