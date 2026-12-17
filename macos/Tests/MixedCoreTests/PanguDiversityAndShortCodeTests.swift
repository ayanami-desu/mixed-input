import Foundation
import XCTest
@testable import MixedCore

final class PanguDiversityAndShortCodeTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        try ShuangpinScheme.load(from: repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json"))
    }

    private func makeFsa(
        text: String,
        score: Double,
        lexScore: Double = 0.0,
        hasEn: Bool = false,
        consumed: Int,
        nEdits: UInt8 = 0,
        isUserHotword: Bool = false,
        isExactUserHotword: Bool = false,
        isWorkspaceSafe: Bool = false
    ) -> NeuralEngine.FsaCandidate {
        let stats = PooledCandidate.structuralStats(of: text)
        return NeuralEngine.FsaCandidate(
            text: text,
            decoderScore: score,
            lexScore: lexScore,
            hasEn: hasEn || stats.hasEn,
            nSwitches: stats.nSwitches,
            nSpaces: stats.nSpaces,
            cnRatio: stats.cnRatio,
            consumedCodeLength: consumed,
            isUserHotword: isUserHotword,
            isExactUserHotword: isExactUserHotword,
            isWorkspaceSafe: isWorkspaceSafe,
            nEdits: nEdits
        )
    }

    // MARK: - 1. Single-Pass Pangu + Semantic Case Deduplication

    func testCandidatePoolBuilderDeduplicatesPanguAndCaseVariantsAndMergesFlags() {
        let rawCode = "uisejg"
        let input = [
            makeFsa(text: "UI设计稿更新了", score: -1.2, lexScore: 0.3, hasEn: true, consumed: 14, isUserHotword: true),
            makeFsa(text: "UI 设计稿更新了", score: -0.9, lexScore: 0.7, hasEn: true, consumed: 14, isExactUserHotword: true, isWorkspaceSafe: true),
            // Case duplicate ("render" vs "Render") collapses strictly 1-to-1 into one semantic slot.
            makeFsa(text: "每次 render 都在中算", score: 3.5, hasEn: true, consumed: 18),
            makeFsa(text: "每次 Render 都在中算", score: 2.3, hasEn: true, consumed: 18),
            // 1-edit duplicate of an already-clean semantic proposal upgrades to edits == 0 cleanly.
            makeFsa(text: "UI设计稿更新了", score: -2.0, hasEn: true, consumed: 14, nEdits: 1),
        ]

        let proposals = CandidatePoolBuilder.collect(
            rawBeamCands: input,
            fallbackFullSpan: [],
            rawCode: rawCode,
            rawLower: rawCode,
            context: TypingContext(),
            memSnap: UserMemory().snapshot(),
            formatter: MixedTextFormatter(),
            resolveCasing: { text, _ in text },
            isMalformedEn: { _ in false },
            hasUnknownEn: { _ in false },
            alignWithLattice: { _ in nil }
        )

        XCTAssertEqual(proposals.count, 2)
        let ui = proposals[0]
        XCTAssertEqual(ui.text, "UI 设计稿更新了")
        XCTAssertEqual(ui.s1 ?? -99, -0.9, accuracy: 1e-9)
        XCTAssertEqual(ui.beamLexScore, 0.7, accuracy: 1e-9)
        XCTAssertEqual(ui.edits, 0)
        XCTAssertTrue(ui.user.isUserHotword)
        XCTAssertTrue(ui.user.isExactUserHotword)
        XCTAssertTrue(ui.user.isWorkspaceSafe)

        let render = proposals[1]
        XCTAssertEqual(render.text, "每次 render 都在中算")
        XCTAssertEqual(render.s1 ?? -99, 3.5, accuracy: 1e-9)
    }

    func testPanguNormalizationPreservesCompoundsAndExistingSpaces() {
        let formatter = MixedTextFormatter()
        let cases: [(input: String, expected: String)] = [
            ("U盘", "U盘"),
            ("用U盘", "用U盘"),
            ("B站", "B站"),
            ("在B站看视频", "在B站看视频"),
            ("C语言", "C语言"),
            ("C++", "C++"),
            ("C++代码", "C++代码"),
            ("macOS", "macOS"),
            ("在macOS上运行", "在 macOS 上运行"),
            ("UI 设计稿", "UI 设计稿"),
            ("error code", "error code"),
        ]
        for (input, expected) in cases {
            XCTAssertEqual(formatter.applyPanguSpacing(input), expected)
        }
    }

    // MARK: - 2. RescorerBatchSelector Homophone Diversity Cap & Complement Protection

    func testRescorerBatchSelectorLimitsSingleCjkHomophoneFloodAndProtectsDistinctScriptEn() {
        let rawCode = "uuxitslwxkxits"
        let flooded = [
            makeFsa(text: "书系统类型系统", score: 0.5, consumed: rawCode.count),
            makeFsa(text: "树系统类型系统", score: 0.4, consumed: rawCode.count),
            makeFsa(text: "数系统类型系统", score: 0.3, consumed: rawCode.count),
            makeFsa(text: "述系统类型系统", score: 0.2, consumed: rawCode.count),
            makeFsa(text: "束系统类型系统", score: 0.1, consumed: rawCode.count),
            makeFsa(text: "熟系统类型系统", score: 0.0, consumed: rawCode.count),
            makeFsa(text: "熟悉 TS 类型系统", score: -0.6, hasEn: true, consumed: rawCode.count),
            makeFsa(text: "熟悉同类型系统", score: -0.8, consumed: rawCode.count),
        ]
        let snap = UserMemory().snapshot()
        let proposals = CandidatePoolBuilder.collect(
            rawBeamCands: flooded,
            fallbackFullSpan: [],
            rawCode: rawCode,
            rawLower: rawCode,
            context: TypingContext(precedingText: "服务端用", appPrior: .chineseHeavy),
            memSnap: snap,
            formatter: MixedTextFormatter(),
            resolveCasing: { text, _ in text },
            isMalformedEn: { _ in false },
            hasUnknownEn: { _ in false },
            alignWithLattice: { _ in nil }
        )
        let selection = RescorerBatchSelector.select(
            proposals: proposals,
            budget: 4,
            rawCode: rawCode,
            rawLower: rawCode,
            context: TypingContext(precedingText: "服务端用", appPrior: .chineseHeavy),
            memSnap: snap,
            fallbackTopIsFuzzy: false,
            allowRescorer: true
        )
        let top4 = selection.selectedIndices.map { proposals[$0].text }
        XCTAssertTrue(top4.contains("书系统类型系统"))
        XCTAssertTrue(top4.contains("树系统类型系统"))
        XCTAssertTrue(top4.contains("熟悉 TS 类型系统"))
        XCTAssertTrue(top4.contains("熟悉同类型系统"))
    }

    // MARK: - 3. Invalid-Shuangpin Table, Step 4c Suppression & R2 Language Gate

    func testInputTokenRulesXiaoheTwoKeyTableMatchesXiaoheJsonExhaustively() throws {
        let scheme = try loadXiaoheScheme()
        let letters = Array("abcdefghijklmnopqrstuvwxyz")
        for a in letters {
            for b in letters {
                let code = String([a, b])
                XCTAssertEqual(
                    InputTokenRules.isValidXiaoheTwoKeyPair(code),
                    scheme.decodeCode(code) != nil,
                    "Mismatch for Xiaohe 2-key pair '\(code)'"
                )
            }
        }
    }

    func testFallbackDecoderSuppressesStep4cFuzzyCnForInvalidShuangpinExactEn() throws {
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.addEnglishEntry(key: "db", canonical: "DB", weight: 5000, isProperNoun: true)
        lex.addChineseEntry(spCode: "dv", text: "对", weight: 500_000)
        lex.addChineseEntry(spCode: "dw", text: "得", weight: 500_000)

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lex, enableFuzzyTyping: true)
        let dbCands = decoder.decode(rawCode: "db", context: TypingContext(), topK: 10)
        XCTAssertEqual(dbCands.first?.text, "DB")
        XCTAssertFalse(dbCands.contains(where: { $0.text == "对" }))

        let dqCands = decoder.decode(rawCode: "dq", context: TypingContext(), topK: 10)
        XCTAssertTrue(dqCands.contains(where: { $0.text == "得" }))
    }

    func testCandidateRankerR2LanguageGateExemptsInvalidXiaoheAndCapsLaggingValidEnBelowBestCn() {
        let cal = CalibratorConfig()
        // 1. Invalid-Xiaohe 2-key clean EN (`DB`, `ML`, `PR`, `QA`, `OS`) is exempt via explicitEnEvidence.
        for text in ["DB 索引要重建", "ML 训练脚本在跑", "PR 里改了十几个文件", "QA 提了三个问题", "OS 层做了抽象", "DB"] {
            let stats = PooledCandidate.structuralStats(of: text)
            let p = PooledCandidate(
                text: text, key: text.lowercased(), segments: [], consumed: 6,
                s1: -5.0, s2: -10.0, beamLexScore: 0.0, lexLogP: nil, edits: 0,
                origin: .beam, user: .empty,
                hasEn: true, hasUnknownEn: false, cnRatio: stats.cnRatio, nSwitches: stats.nSwitches, nSpaces: stats.nSpaces
            )
            XCTAssertTrue(
                CandidateRanker.hasExplicitEnEvidence(
                    proposal: p, isKnownCleanEn: true, rawHasExplicitShift: false,
                    appPrior: .balanced, precedingEndsWithCJK: true, s1Gap: -6.0
                ),
                "Expected invalid-Xiaohe 2-key EN '\(text)' to be exempt"
            )
        }

        // 2. Lagging valid-Xiaohe EN (`name`) when pure-CN top-1 wins Stage-1 is capped right below bestCN (kept at #2, not -100 nuked).
        let cn = PooledCandidate(
            text: "那么", key: "那么", segments: [], consumed: 4,
            s1: 1.0, s2: -12.0, beamLexScore: 0.0, lexLogP: -8.0, edits: 0,
            origin: [.beam, .lexicon], user: .empty,
            hasEn: false, hasUnknownEn: false, cnRatio: 1.0, nSwitches: 0, nSpaces: 0
        )
        let en = PooledCandidate(
            text: "name", key: "name", segments: [], consumed: 4,
            s1: -4.0, s2: -4.0, beamLexScore: 0.0, lexLogP: -8.0, edits: 0,
            origin: [.beam, .lexicon], user: .empty,
            hasEn: true, hasUnknownEn: false, cnRatio: 0.0, nSwitches: 0, nSpaces: 0
        )
        let ranked = CandidateRanker.rank(
            proposals: [cn, en],
            selectedSet: [0, 1],
            rescorerRan: true,
            skippedEarlyExit: false,
            rawCode: "name",
            context: TypingContext(precedingText: "中文", appPrior: .balanced),
            calibrator: cal
        )
        XCTAssertEqual(ranked.map(\.proposal.text), ["那么", "name"])
        XCTAssertEqual(ranked[1].bucket, 1, "Capped EN stays reachable at #2 in bucket 1 instead of -100 nuking")
        XCTAssertLessThan(ranked[1].score, ranked[0].score)
        XCTAssertGreaterThan(ranked[1].score, ranked[0].score - 1.0)
    }
}
