import XCTest
@testable import MixedCore

private final class StubActionCostEngine: InputEngine, @unchecked Sendable {
    private let handler: (String, TypingContext, Int, Bool) -> [Candidate]

    init(handler: @escaping (String, TypingContext, Int, Bool) -> [Candidate]) {
        self.handler = handler
    }

    func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
        handler(rawCode, context, limit, false)
    }

    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
        handler(rawCode, context, limit, includePrefixes)
    }

    func recordSelection(rawCode: String, selectedText: String) {}
}

final class StaticActionCostSimulatorTests: XCTestCase {
    private func makeDistractors(count: Int, rawCode: String) -> [Candidate] {
        (0..<count).map { idx in
            Candidate(
                text: "干扰\(idx)",
                rawCode: rawCode,
                score: Double(-idx - 1),
                source: .lexicon,
                consumedCodeLength: rawCode.count
            )
        }
    }

    private func assertMonotonicReachability(_ metrics: ActionCostMetrics, file: StaticString = #filePath, line: UInt = #line) {
        if metrics.reachableAt1 {
            XCTAssertTrue(metrics.reachableAt2, "reachableAt1 must imply reachableAt2", file: file, line: line)
        }
        if metrics.reachableAt2 {
            XCTAssertTrue(metrics.reachableAt3, "reachableAt2 must imply reachableAt3", file: file, line: line)
        }
    }

    func testSelectionKeystrokesPageBoundaries() {
        for rank in 0...6 {
            XCTAssertEqual(
                StaticActionCostSimulator.selectionKeystrokes(forRank: rank),
                1,
                "Rank \(rank) on page 1 should take 1 selection key"
            )
        }
        for rank in 7...13 {
            XCTAssertEqual(
                StaticActionCostSimulator.selectionKeystrokes(forRank: rank),
                2,
                "Rank \(rank) on page 2 should take 2 selection keys (1 page turn + 1 select)"
            )
        }
        for rank in 14...20 {
            XCTAssertEqual(
                StaticActionCostSimulator.selectionKeystrokes(forRank: rank),
                3,
                "Rank \(rank) on page 3 should take 3 selection keys (2 page turns + 1 select)"
            )
        }
        XCTAssertEqual(StaticActionCostSimulator.selectionKeystrokes(forRank: 21), 4)
        XCTAssertEqual(StaticActionCostSimulator.selectionKeystrokes(forRank: 0, pageSize: 5), 1)
        XCTAssertEqual(StaticActionCostSimulator.selectionKeystrokes(forRank: 5, pageSize: 5), 2)
    }

    func testExactMatchAcrossPagesFollowsActionBudgets() {
        let rawCode = "nihc"
        let expected = "你好"

        let cases: [(rank: Int, expectedSelKeys: Int, expectedExtra: Int, firstPage: Bool, r1: Bool, r2: Bool, r3: Bool)] = [
            (0, 1, 0, true, true, true, true),
            (1, 1, 1, true, true, true, true),
            (6, 1, 1, true, true, true, true),
            (7, 2, 2, false, false, true, true),
            (13, 2, 2, false, false, true, true),
            (14, 3, 3, false, false, false, true),
            (20, 3, 3, false, false, false, true),
            (21, 4, 4, false, false, false, false),
        ]

        for tc in cases {
            var cands = makeDistractors(count: tc.rank, rawCode: rawCode)
            cands.append(
                Candidate(
                    text: expected,
                    rawCode: rawCode,
                    score: -100.0,
                    source: .lexicon,
                    consumedCodeLength: rawCode.count
                )
            )
            let metrics = StaticActionCostSimulator.simulate(
                rawCode: rawCode,
                expected: expected
            ) { _, _, _ in cands }

            XCTAssertEqual(metrics.keystrokes, rawCode.count + tc.expectedSelKeys, "rank=\(tc.rank)")
            XCTAssertEqual(metrics.extraActions, tc.expectedExtra, "rank=\(tc.rank)")
            XCTAssertEqual(metrics.firstPageHit, tc.firstPage, "rank=\(tc.rank)")
            XCTAssertEqual(metrics.reachableAt1, tc.r1, "rank=\(tc.rank)")
            XCTAssertEqual(metrics.reachableAt2, tc.r2, "rank=\(tc.rank)")
            XCTAssertEqual(metrics.reachableAt3, tc.r3, "rank=\(tc.rank)")
            assertMonotonicReachability(metrics)
        }
    }

    func testPrefixRecoveryTwoPageOneSteps() {
        let rawCode = "nihc"
        let expected = "你好"

        let metrics = StaticActionCostSimulator.simulate(
            rawCode: rawCode,
            expected: expected
        ) { code, _, _ in
            if code == "nihc" {
                var cands = self.makeDistractors(count: 2, rawCode: code)
                cands.append(
                    Candidate(
                        text: "你",
                        rawCode: code,
                        score: -3.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                )
                return cands
            }
            if code == "hc" {
                return [
                    Candidate(
                        text: "好",
                        rawCode: code,
                        score: 0.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                ]
            }
            return []
        }

        // Step 1 rank 2 -> 1 key; Step 2 rank 0 -> 1 key; total selection keys = 2.
        XCTAssertEqual(metrics.keystrokes, rawCode.count + 2)
        XCTAssertEqual(metrics.extraActions, 2)
        XCTAssertFalse(metrics.firstPageHit)
        XCTAssertEqual(metrics.prefixReach7, true)
        XCTAssertFalse(metrics.catastrophicError)
        XCTAssertFalse(metrics.reachableAt1)
        XCTAssertTrue(metrics.reachableAt2)
        XCTAssertTrue(metrics.reachableAt3)
        assertMonotonicReachability(metrics)
    }

    func testPrefixRecoveryWithOffPageStepChargesOnePlusRankDivPageSize() {
        let rawCode = "nihc"
        let expected = "你好"

        // Step 1 partial at rank 7 (2 keys) + Step 2 commit at rank 0 (1 key) = 3 selection actions.
        let metrics3 = StaticActionCostSimulator.simulate(
            rawCode: rawCode,
            expected: expected
        ) { code, _, _ in
            if code == "nihc" {
                var cands = self.makeDistractors(count: 7, rawCode: code)
                cands.append(
                    Candidate(
                        text: "你",
                        rawCode: code,
                        score: -10.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                )
                return cands
            }
            if code == "hc" {
                return [
                    Candidate(
                        text: "好",
                        rawCode: code,
                        score: 0.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                ]
            }
            return []
        }

        XCTAssertEqual(metrics3.keystrokes, rawCode.count + 3)
        XCTAssertEqual(metrics3.extraActions, 3)
        XCTAssertFalse(metrics3.reachableAt1)
        XCTAssertFalse(metrics3.reachableAt2)
        XCTAssertTrue(metrics3.reachableAt3)
        assertMonotonicReachability(metrics3)

        // Step 1 partial at rank 7 (2 keys) + Step 2 commit at rank 7 (2 keys) = 4 selection actions.
        let metrics4 = StaticActionCostSimulator.simulate(
            rawCode: rawCode,
            expected: expected
        ) { code, _, _ in
            if code == "nihc" {
                var cands = self.makeDistractors(count: 7, rawCode: code)
                cands.append(
                    Candidate(
                        text: "你",
                        rawCode: code,
                        score: -10.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                )
                return cands
            }
            if code == "hc" {
                var cands = self.makeDistractors(count: 7, rawCode: code)
                cands.append(
                    Candidate(
                        text: "好",
                        rawCode: code,
                        score: -10.0,
                        source: .lexicon,
                        consumedCodeLength: 2
                    )
                )
                return cands
            }
            return []
        }

        XCTAssertEqual(metrics4.keystrokes, rawCode.count + 4)
        XCTAssertEqual(metrics4.extraActions, 4)
        XCTAssertFalse(metrics4.reachableAt1)
        XCTAssertFalse(metrics4.reachableAt2)
        XCTAssertFalse(metrics4.reachableAt3)
        assertMonotonicReachability(metrics4)
    }

    func testUnrecoveredFallbackCostModelAndComparisonToPage2() {
        // 2-character Chinese target: rawCode(4) + Escape(1) + 2 * 3 = 11 > page-2 exact match (4 + 2 = 6).
        let cnRaw = "nihc"
        let cnExpected = "你好"
        let fallbackCost = StaticActionCostSimulator.unrecoveredFallbackKeystrokes(
            rawCode: cnRaw,
            expected: cnExpected
        )
        XCTAssertEqual(fallbackCost, 4 + 1 + 6)
        XCTAssertGreaterThan(fallbackCost, cnRaw.count + StaticActionCostSimulator.selectionKeystrokes(forRank: 7))

        // Pure ASCII target: rawCode(3) + Escape(1) + 3 * 1 = 7.
        XCTAssertEqual(
            StaticActionCostSimulator.unrecoveredFallbackKeystrokes(rawCode: "git", expected: "git"),
            3 + 1 + 3
        )

        // Mixed CN + ASCII target: rawCode(5) + Escape(1) + 1*3 (用) + 4*1 (" git") = 13.
        XCTAssertEqual(
            StaticActionCostSimulator.unrecoveredFallbackKeystrokes(rawCode: "ysgit", expected: "用 git"),
            5 + 1 + 3 + 4
        )

        // End-to-end unrecovered simulation via InputEngine overload.
        let engine = StubActionCostEngine { code, _, _, _ in
            self.makeDistractors(count: 3, rawCode: code)
        }
        let unrecovered = StaticActionCostSimulator.simulate(
            rawCode: cnRaw,
            expected: cnExpected,
            context: TypingContext(),
            engine: engine
        )
        XCTAssertEqual(unrecovered.keystrokes, 11)
        XCTAssertFalse(unrecovered.firstPageHit)
        XCTAssertEqual(unrecovered.prefixReach7, false)
        XCTAssertTrue(unrecovered.catastrophicError)
        XCTAssertFalse(unrecovered.reachableAt1)
        XCTAssertFalse(unrecovered.reachableAt2)
        XCTAssertFalse(unrecovered.reachableAt3)
        assertMonotonicReachability(unrecovered)
    }
}
