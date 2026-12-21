import XCTest
@testable import MixedCore

final class EmojiSuggestionsTests: XCTestCase {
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

    private func sendAndAwait(_ driver: SessionDriver, keyCode: UInt16, chars: String, modifiers: KeyEventModifiers = []) -> ShellActionResponse {
        let resp = driver.sendKey(keyCode: keyCode, chars: chars, charsIgnoringModifiers: chars, modifiers: modifiers, context: TypingContext())
        if resp.candidatesPending {
            return driver.host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver.sessionID, generation: driver.generation, sequence: driver.sequence))
        }
        return resp
    }

    func testBundledEmojiMapContainsPureChineseAndEnglishWithoutNoise() throws {
        let tsvURL = repoRootURL().appendingPathComponent("config/emoji_map.tsv")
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
            .map { Self.buildCand($0.element, rawCode: "xg", score: Double(10 - $0.offset)) }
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
            .map { Self.buildCand($0.element, rawCode: "smile", score: Double(10 - $0.offset), isEnglish: true) }
        let enExpanded = EmojiCandidateExpander.expand(candidates: enBase, rawCode: "smile", lexicon: lex)
        XCTAssertEqual(enExpanded.prefix(4).map(\.text), ["Smile", "Smiles", "Smiled", "Smiley"])
        XCTAssertEqual(enExpanded[4...6].map(\.text), ["😊", "😄", "🙂"])

        // Case 3: Fewer full-span candidates than protected slots + trailing partial candidates ->
        // emojis go right after full-span candidates and ahead of partials.
        let shortBase = [
            Self.buildCand("fire", rawCode: "fire", consumed: 4, score: 10, isEnglish: true),
            Self.buildCand("飞人", rawCode: "fire", consumed: 4, score: 8),
            Self.buildCand("飞", rawCode: "fire", consumed: 2, score: 5),
        ]
        let shortExpanded = EmojiCandidateExpander.expand(candidates: shortBase, rawCode: "fire", lexicon: lex)
        XCTAssertEqual(shortExpanded.map(\.text), ["fire", "飞人", "🔥", "飞"])
        XCTAssertTrue(shortExpanded[2].isEmoji)
    }

    func testExpanderSkipsLongSentences() {
        let lex = EmojiLexicon(entries: ["今天天气真好": ["☀️"]])
        let longCands = [Self.buildCand("今天天气真好", rawCode: "jbtitqzh", score: 10)]
        let expanded = EmojiCandidateExpander.expand(candidates: longCands, rawCode: "jbtitqzh", lexicon: lex)
        XCTAssertEqual(expanded.map(\.text), ["今天天气真好"])
    }

    func testSelectingEmojiCommitsTextWithoutEnteringUserMemoryOrPenalizingSkippedWords() {
        let lex = EmojiLexicon(entries: ["笑哭": ["🤣", "😂"]])
        let engine = StubInputEngine { code in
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
        let driver = SessionDriver(host: host, sessionID: "emoji-session")

        _ = sendAndAwait(driver, keyCode: 7, chars: "x")
        let panelResp = sendAndAwait(driver, keyCode: 5, chars: "g")
        let candidates = panelResp.candidatePanel?.candidates ?? []
        XCTAssertEqual(candidates.prefix(7), ["笑哭", "效果", "校服", "孝顺", "销毁", "🤣", "😂"])

        // Select slot 6 (index 5 -> 🤣) using digit key '6'
        let commitResp = sendAndAwait(driver, keyCode: 22, chars: "6")
        XCTAssertEqual(commitResp.commits.map(\.text), ["🤣"])
        XCTAssertFalse(commitResp.isComposing)

        // MUST NOT enter UserMemory or record skipped-top penalties
        host.drainLearningQueue()
        XCTAssertTrue(engine.recordedFeedbacks.isEmpty, "Selecting an emoji must never write to UserMemory")

        // Immediate backspace after committing emoji must not trigger revertSelectionWithFeedback
        _ = sendAndAwait(driver, keyCode: 51, chars: "\u{7F}")
        host.drainLearningQueue()
        XCTAssertTrue(engine.revertedFeedbacks.isEmpty)
    }

    func testSelectingNormalCandidateAfterEmojiExcludesEmojiFromSkippedTopTexts() {
        let lex = EmojiLexicon(entries: ["fire": ["🔥"]])
        let engine = StubInputEngine { code in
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
        let driver = SessionDriver(host: host, sessionID: "emoji-skip-session")

        _ = sendAndAwait(driver, keyCode: 3, chars: "f")
        _ = sendAndAwait(driver, keyCode: 34, chars: "i")
        _ = sendAndAwait(driver, keyCode: 15, chars: "r")
        let panelResp = sendAndAwait(driver, keyCode: 14, chars: "e")
        let collapsedCandidates = panelResp.candidatePanel?.candidates ?? []
        XCTAssertEqual(collapsedCandidates.count, 7)
        XCTAssertEqual(panelResp.candidatePanel?.totalCandidateCount, 8)
        // Index 6 should be 🔥 in collapsed slice
        XCTAssertEqual(collapsedCandidates[6], "🔥")

        // Expand to verify index 7 ("费人") is delivered in full list
        driver.sequence += 1
        let expandedResp = host.handleSessionCommand(SessionCommandRequest(
            sessionID: driver.sessionID,
            generation: 1,
            sequence: driver.sequence,
            command: .toggleExpanded(pageSize: 7)
        ))
        let expandedCandidates = expandedResp.candidatePanel?.candidates ?? []
        XCTAssertEqual(expandedCandidates.count, 8)
        XCTAssertEqual(expandedCandidates[7], "费人")

        // Select index 7 ("费人") via command
        driver.sequence += 1
        let selectResp = host.handleSessionCommand(SessionCommandRequest(
            sessionID: driver.sessionID,
            generation: 1,
            sequence: driver.sequence,
            command: .selectCandidate(index: 7)
        ))
        XCTAssertEqual(selectResp.commits.map(\.text), ["费人"])
        host.drainLearningQueue()
        XCTAssertEqual(engine.recordedFeedbacks.count, 1)
        XCTAssertFalse(engine.recordedFeedbacks[0].skippedTopTexts.contains("🔥"))
    }

    func testForgettingHighlightedEmojiIsIgnoredAndSettingToggleWorks() throws {
        let lex = EmojiLexicon(entries: ["fire": ["🔥"]])
        let engine = StubInputEngine { code in
            [Self.buildCand("fire", rawCode: code, score: 10, isEnglish: true)]
        }
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableEmojiSuggestions: true),
            engineProvider: { engine },
            emojiLexiconProvider: { lex }
        )
        let driver = SessionDriver(host: host, sessionID: "emoji-toggle-session")

        let respOn = sendAndAwait(driver, keyCode: 3, chars: "f")
        XCTAssertEqual(respOn.candidatePanel?.candidates, ["fire", "🔥"])

        // Move highlight right to 🔥 and press Ctrl+Backspace (forget candidate)
        _ = sendAndAwait(driver, keyCode: 124, chars: "")
        _ = sendAndAwait(driver, keyCode: 51, chars: "\u{7F}", modifiers: [.control])
        XCTAssertTrue(engine.forgotten.isEmpty, "Emoji candidates must never be added to forgotten table")

        // Disable emoji suggestions -> cache invalidated & emoji disappears
        host.updateSettings(AppSettingsSnapshot(enableEmojiSuggestions: false))
        _ = sendAndAwait(driver, keyCode: 53, chars: "") // Esc clear
        let respOff = sendAndAwait(driver, keyCode: 3, chars: "f")
        XCTAssertEqual(respOff.candidatePanel?.candidates, ["fire"])
    }

    func testIncrementalCommitWithEmojiLearnsOnlyNormalSegment() {
        var session = CompositionSession()
        for ch in "hoxg" { session.append(ch) }

        let normalPrefix = makeCandidate("好", rawCode: "hoxg", score: 5.0, source: .neuralRescorer, consumedCodeLength: 2, rawSlice: "ho")
        let partialOutcome = session.select(candidate: normalPrefix)
        guard case .partialLocked = partialOutcome else {
            return XCTFail("Expected partialLocked")
        }

        let emojiCand = makeCandidate("🤣", rawCode: "xg", score: -90.0, source: .emoji)
        let commitOutcome = session.select(candidate: emojiCand)
        guard case .committed(let result) = commitOutcome else {
            return XCTFail("Expected committed")
        }
        XCTAssertEqual(result.text, "好🤣")
        // Only the normal segment ("ho" -> "好") may be learned; neither "🤣" nor "好🤣" may enter memory!
        XCTAssertEqual(result.learnedSelections, [LearnedSelection(rawCode: "ho", text: "好")])
    }
}
