import Foundation
import XCTest
@testable import MixedCore

/// Scripted engine: returns candidates per raw code and records decode contexts, feedback and topic text.
private final class ScriptedReplayEngine: InputEngine, @unchecked Sendable {
    private let lock = NSLock()
    private let script: [String: [Candidate]]
    private(set) var decodeContexts: [(code: String, preceding: String)] = []
    private(set) var feedback: [(rawCode: String, chosen: String, skipped: [String], preceding: String)] = []
    private(set) var topics: [String] = []

    init(_ script: [String: [Candidate]]) { self.script = script }

    func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
        lock.withLock {
            decodeContexts.append((rawCode, context.precedingText))
            return Array((script[rawCode] ?? []).prefix(limit))
        }
    }

    func recordSelection(rawCode: String, selectedText: String) {}

    func recordSelectionWithFeedback(rawCode: String, chosenText: String, skippedTopTexts: [String], precedingText: String, appPrior: AppLanguagePrior) {
        lock.withLock { feedback.append((rawCode, chosenText, skippedTopTexts, precedingText)) }
    }

    func observeTopicText(_ text: String) {
        lock.withLock { topics.append(text) }
    }
}

final class ConservativeUserSimulatorTests: XCTestCase {
    private func cand(_ text: String, _ code: String, consumed: Int? = nil, english: Bool = false) -> Candidate {
        let n = consumed ?? code.count
        return Candidate(
            text: text,
            rawCode: code,
            score: 0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: String(code.prefix(n)), text: text, isEnglish: english)],
            consumedCodeLength: n
        )
    }

    private func fillers(_ code: String, _ n: Int, prefix: String = "错") -> [Candidate] {
        (0..<n).map { cand("\(prefix)\($0)", code) }
    }

    func testOneShotTop1HasZeroExtraActionsAndLearns() {
        let engine = ScriptedReplayEngine(["vidc": [cand("知道", "vidc"), cand("直到", "vidc")]])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(ReplayClauseInput(expected: "知道", rawCode: "vidc"), context: TypingContext(precedingText: "我"), pendingEnglishAutoSpace: false)
        XCTAssertEqual(r.outcome, .oneShotTop1)
        XCTAssertEqual(r.actions, 5)
        XCTAssertEqual(r.extraActions, 0)
        XCTAssertEqual(r.committedOutput, "知道")
        XCTAssertEqual(engine.feedback.first?.chosen, "知道")
        XCTAssertEqual(engine.feedback.first?.skipped, [])
        XCTAssertEqual(engine.feedback.first?.preceding, "我")
        XCTAssertEqual(engine.topics, ["知道"])
    }

    func testFirstPageSelectionCostsOneExtraAndRecordsSkippedSameSpan() {
        let engine = ScriptedReplayEngine(["vidc": [cand("直到", "vidc"), cand("指导", "vidc"), cand("知到", "vidc"), cand("知道", "vidc")]])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(ReplayClauseInput(expected: "知道", rawCode: "vidc"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(r.outcome, .oneShotFirstPage)
        XCTAssertEqual(r.extraActions, 1)
        XCTAssertEqual(r.steps.map(\.rank), [3])
        XCTAssertEqual(engine.feedback.first?.skipped, ["直到", "指导"])
    }

    func testLongestCorrectPrefixThenRemainderUsesLockedContext() {
        // Whole-clause candidates are all wrong; page 1 offers a 2-key and a 4-key correct prefix.
        let full = "zduuruihcizu"
        var first = fillers(full, 3)
        first.append(cand("在", full, consumed: 2))
        first.append(cand("在输入", full, consumed: 6))
        let engine = ScriptedReplayEngine([
            full: first,
            "ihcizu": [cand("长词组", "ihcizu")],
        ])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(ReplayClauseInput(expected: "在输入长词组", rawCode: full), context: TypingContext(precedingText: "请"), pendingEnglishAutoSpace: false)
        XCTAssertEqual(r.outcome, .prefixSteps)
        XCTAssertEqual(r.steps.map(\.text), ["在输入", "长词组"])
        // 12 keys + (rank 4 on page 1 = 2) + (rank 0 = 1); ideal 13.
        XCTAssertEqual(r.actions, 15)
        XCTAssertEqual(r.extraActions, 2)
        XCTAssertEqual(engine.decodeContexts.map(\.preceding), ["请", "请在输入"])
        XCTAssertEqual(r.committedOutput, "在输入长词组")
    }

    func testPageFlipCostsAndOutcome() {
        var cands = fillers("vidc", 9)
        cands.append(cand("知道", "vidc"))
        let engine = ScriptedReplayEngine(["vidc": cands])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(ReplayClauseInput(expected: "知道", rawCode: "vidc"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(r.outcome, .paged)
        XCTAssertEqual(r.steps.first?.page, 1)
        // 4 keys + 1 flip + 2 select = 7; ideal 5.
        XCTAssertEqual(r.extraActions, 2)
    }

    func testUnreachableClauseKeepsTargetInDocumentWithoutLearning() {
        let engine = ScriptedReplayEngine(["vidc": fillers("vidc", 30)])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(ReplayClauseInput(expected: "知道", rawCode: "vidc"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(r.outcome, .unreachable)
        XCTAssertEqual(r.unreachableCodeLength, 4)
        XCTAssertEqual(r.extraActions, 8) // 4 + (2*4 + 1) - 5
        XCTAssertEqual(r.committedOutput, "知道")
        XCTAssertTrue(engine.feedback.isEmpty)
    }

    func testAcceptListAndDocumentContextChaining() {
        let engine = ScriptedReplayEngine([
            "yiji": [cand("以及", "yiji")],
            "uuru": [cand("输入", "uuru")],
        ])
        let sim = ConservativeUserSimulator(engine: engine)
        var ticks = 0
        sim.afterClause = { ticks += 1 }
        let results = sim.replayDocument(
            [ReplayClauseInput(expected: "已经", rawCode: "yiji", accept: ["以及"]), ReplayClauseInput(expected: "输入", rawCode: "uuru")],
            baseContext: TypingContext(precedingText: "前文")
        )
        XCTAssertEqual(results.map(\.outcome), [.oneShotTop1, .oneShotTop1])
        XCTAssertEqual(engine.decodeContexts.map(\.preceding), ["前文", "前文以及"])
        XCTAssertEqual(ticks, 2)
    }

    func testCasingOnlyMatchCostsOneFixAndExactWinsOnSamePage() {
        let engine = ScriptedReplayEngine(["gitlsui": [cand("git 历史", "gitlsui"), cand("Git 历史", "gitlsui")]])
        let sim = ConservativeUserSimulator(engine: engine)
        let (exact, _) = sim.replayClause(ReplayClauseInput(expected: "Git 历史", rawCode: "gitlsui"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(exact.steps.map(\.rank), [1])
        XCTAssertEqual(exact.normalizationFixes, 0)

        let looseEngine = ScriptedReplayEngine(["gitlsui": [cand("git 历史", "gitlsui")]])
        let (casingOnly, _) = ConservativeUserSimulator(engine: looseEngine)
            .replayClause(ReplayClauseInput(expected: "Git 历史", rawCode: "gitlsui"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(casingOnly.outcome, .oneShotTop1)
        XCTAssertEqual(casingOnly.normalizationFixes, 1)
        XCTAssertEqual(casingOnly.extraActions, 1)
        XCTAssertEqual(casingOnly.committedOutput, "Git 历史")

        // 1 case-diff run ("g" -> "G") + 1 space removal ("git 历史" -> "Git历史") = 2 fixes.
        let (casingAndSpace, _) = ConservativeUserSimulator(engine: ScriptedReplayEngine(["gitlsui": [cand("git 历史", "gitlsui")]]))
            .replayClause(ReplayClauseInput(expected: "Git历史", rawCode: "gitlsui"), context: TypingContext(), pendingEnglishAutoSpace: false)
        XCTAssertEqual(casingAndSpace.outcome, .oneShotTop1)
        XCTAssertEqual(casingAndSpace.normalizationFixes, 2)
        XCTAssertEqual(casingAndSpace.extraActions, 2)
        XCTAssertEqual(casingAndSpace.committedOutput, "Git 历史", "Fixed text (with Pangu spacing) enters the document")
    }

    func testMultiSiteCasingAndSpacingPenaltyScalesProportionally() {
        // "用swiftui写coreml" vs "用 SwiftUI 写 CoreML":
        // 4 case-diff runs ("S", "UI", "C", "ML") + 3 inserted spaces = 7 fixes.
        XCTAssertEqual(
            ConservativeUserSimulator.normalizationFixCost(candidate: "用swiftui写coreml", target: "用 SwiftUI 写 CoreML"),
            7
        )
        let code = "ysswiftuixpcoreml"
        let engine = ScriptedReplayEngine([code: [cand("用swiftui写coreml", code)]])
        let (r, _) = ConservativeUserSimulator(engine: engine).replayClause(
            ReplayClauseInput(expected: "用 SwiftUI 写 CoreML", rawCode: code),
            context: TypingContext(),
            pendingEnglishAutoSpace: false
        )
        XCTAssertEqual(r.outcome, .oneShotTop1)
        XCTAssertEqual(r.normalizationFixes, 7)
        XCTAssertEqual(r.extraActions, 7)
        XCTAssertEqual(r.committedOutput, "用 SwiftUI 写 CoreML")
    }

    func testWordByWordFallbackSucceedsWhenWholeAndPrefixMissPage1() {
        // Whole clause misses page 1 (all fillers), then falls back to segments ["知道", "答案"].
        let full = "vidcdaan"
        let engine = ScriptedReplayEngine([
            full: fillers(full, 10),
            "vidc": [cand("知道", "vidc")],
            "daan": fillers("daan", 8) + [cand("答案", "daan")], // page 2 (1 flip)
        ])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(
            ReplayClauseInput(expected: "知道答案", rawCode: full, segments: ["知道", "答案"]),
            context: TypingContext(precedingText: "我"),
            pendingEnglishAutoSpace: false
        )
        XCTAssertEqual(r.outcome, .wordFallback)
        XCTAssertEqual(r.wordFallbackCount, 1)
        XCTAssertEqual(r.unreachableCodeLength, 0)
        XCTAssertEqual(r.committedOutput, "知道答案")
        // Actions: 8 (initial) + 8 (delete) + 4 (word1) + 1 (rank0) + 4 (word2) + 1 (flip) + 2 (digit) = 28; ideal = 9; extra = 19.
        XCTAssertEqual(r.actions, 28)
        XCTAssertEqual(r.extraActions, 19)
        XCTAssertEqual(engine.decodeContexts.map(\.preceding), ["我", "我", "我知道"])
    }

    func testWordFallbackMarksOnlyFailedWordUnreachableAndContinues() {
        let full = "vidcdaan"
        let engine = ScriptedReplayEngine([
            full: fillers(full, 10),
            "vidc": fillers("vidc", 30), // unreachable even after 2 page flips
            "daan": [cand("答案", "daan")], // succeeds on page 1
        ])
        let sim = ConservativeUserSimulator(engine: engine)
        let (r, _) = sim.replayClause(
            ReplayClauseInput(expected: "知道答案", rawCode: full, segments: ["知道", "答案"]),
            context: TypingContext(),
            pendingEnglishAutoSpace: false
        )
        XCTAssertEqual(r.outcome, .unreachable)
        XCTAssertEqual(r.wordFallbackCount, 1)
        XCTAssertEqual(r.unreachableCodeLength, 4)
        XCTAssertEqual(r.committedOutput, "知道答案")
        // Actions: 8 (initial) + 8 (delete) + 4 (word1 type) + 4 (word1 penalty) + 4 (word2 type) + 1 (word2 rank0) = 29; ideal = 9.
        XCTAssertEqual(r.actions, 29)
        XCTAssertEqual(r.extraActions, 20)
        // Second word still sees "知道" in document context and learns "答案".
        XCTAssertEqual(engine.decodeContexts.last?.preceding, "知道")
        XCTAssertEqual(engine.feedback.map(\.chosen), ["答案"])
    }

    func testReplayDrivesInputSessionHostSynchronouslyWithVirtualClock() {
        final class ClockBox: @unchecked Sendable {
            var t: TimeInterval = 1000
        }
        let clock = ClockBox()
        let engine = ScriptedReplayEngine(["vidc": [cand("知道", "vidc")]])
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableFrictionLogging: false, enableEmojiSuggestions: false),
            engineProvider: { engine },
            onCommittedWorkspaceText: { engine.observeTopicText($0) },
            nowProvider: { clock.t },
            synchronousReplayMode: true
        )
        let sim = ConservativeUserSimulator(sessionHost: host)
        sim.afterClause = { clock.t += 3.0 }
        let results = sim.replayDocument(
            [ReplayClauseInput(expected: "知道", rawCode: "vidc", segments: ["知道"])],
            baseContext: TypingContext(precedingText: "前文")
        )
        XCTAssertEqual(results.count, 1)
        XCTAssertEqual(results[0].outcome, .oneShotTop1)
        XCTAssertEqual(clock.t, 1003.0)
        // Learning happened synchronously before replayDocument returned.
        XCTAssertEqual(engine.feedback.map(\.chosen), ["知道"])
        XCTAssertEqual(engine.topics, ["知道"])
    }

    func testReplayIsDeterministicAcrossRuns() {
        var cands = fillers("vidc", 2)
        cands.append(cand("知", "vidc", consumed: 2))
        let script = ["vidc": cands, "dc": [cand("道", "dc")]]
        let a = ConservativeUserSimulator(engine: ScriptedReplayEngine(script))
            .replayDocument([ReplayClauseInput(expected: "知道", rawCode: "vidc")], baseContext: TypingContext())
        let b = ConservativeUserSimulator(engine: ScriptedReplayEngine(script))
            .replayDocument([ReplayClauseInput(expected: "知道", rawCode: "vidc")], baseContext: TypingContext())
        XCTAssertEqual(a.map(\.actions), b.map(\.actions))
        XCTAssertEqual(a.map(\.steps), b.map(\.steps))
        XCTAssertEqual(a.first?.outcome, .prefixSteps)
    }
}
