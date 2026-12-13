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
        nSwitches: Int = 0,
        nSpaces: Int? = nil,
        cnRatio: Double? = nil,
        nEdits: UInt8 = 0,
        isTypoRescue: Bool = false,
        bypassHijackGuard: Bool = false,
        isUserHotword: Bool = false,
        isExactUserHotword: Bool = false,
        isWorkspaceSafe: Bool = false
    ) -> NeuralEngine.FsaCandidate {
        let computedSpaces = nSpaces ?? text.filter { $0 == " " }.count
        let computedCnRatio: Double = {
            if let cnRatio { return cnRatio }
            let cjk = text.filter(MixedTextFormatter.isCJK).count
            return Double(cjk) / Double(max(1, text.count))
        }()
        return NeuralEngine.FsaCandidate(
            text: text,
            decoderScore: score,
            lexScore: lexScore,
            hasEn: hasEn,
            nSwitches: nSwitches,
            nSpaces: computedSpaces,
            cnRatio: computedCnRatio,
            consumedCodeLength: consumed,
            isTypoRescue: isTypoRescue,
            bypassHijackGuard: bypassHijackGuard,
            isUserHotword: isUserHotword,
            isExactUserHotword: isExactUserHotword,
            isWorkspaceSafe: isWorkspaceSafe,
            nEdits: nEdits
        )
    }

    // MARK: - 1. Pangu Normalization, Dedup, Flag OR-Merge & Compound Preservation

    func testPanguNormalizationDeduplicatesAndMergesScoresAndFlags() {
        let input = [
            makeFsa(
                text: "UI设计稿更新了",
                score: -1.2,
                lexScore: 0.3,
                hasEn: true,
                consumed: 14,
                nSwitches: 1,
                isTypoRescue: false,
                bypassHijackGuard: false,
                isUserHotword: true,
                isExactUserHotword: false,
                isWorkspaceSafe: false
            ),
            makeFsa(
                text: "UI 设计稿更新了",
                score: -0.9,
                lexScore: 0.7,
                hasEn: true,
                consumed: 14,
                nSwitches: 1,
                isTypoRescue: true,
                bypassHijackGuard: true,
                isUserHotword: false,
                isExactUserHotword: true,
                isWorkspaceSafe: true
            ),
            makeFsa(
                text: "DB索引",
                score: -0.5,
                lexScore: 0.8,
                hasEn: true,
                consumed: 6,
                nSwitches: 1,
                bypassHijackGuard: true
            ),
            makeFsa(
                text: "DB 索引",
                score: -1.1,
                lexScore: 0.2,
                hasEn: true,
                consumed: 6,
                nSwitches: 1,
                isWorkspaceSafe: true
            ),
            // Separate dedup namespace for nEdits > 0
            makeFsa(
                text: "DB索引",
                score: -2.0,
                lexScore: 0.1,
                hasEn: true,
                consumed: 6,
                nSwitches: 1,
                nEdits: 1
            ),
        ]

        let deduped = NeuralEngine.normalizePanguAndDeduplicateFsaCandidates(input)
        XCTAssertEqual(deduped.count, 3)

        let ui = deduped[0]
        XCTAssertEqual(ui.text, "UI 设计稿更新了")
        XCTAssertEqual(ui.decoderScore, -0.9, accuracy: 1e-9)
        XCTAssertEqual(ui.lexScore, 0.7, accuracy: 1e-9)
        XCTAssertEqual(ui.nSpaces, 1)
        XCTAssertTrue(ui.isTypoRescue)
        XCTAssertTrue(ui.bypassHijackGuard)
        XCTAssertTrue(ui.isUserHotword)
        XCTAssertTrue(ui.isExactUserHotword)
        XCTAssertTrue(ui.isWorkspaceSafe)

        let db = deduped[1]
        XCTAssertEqual(db.text, "DB 索引")
        XCTAssertEqual(db.decoderScore, -0.5, accuracy: 1e-9)
        XCTAssertEqual(db.lexScore, 0.8, accuracy: 1e-9)
        XCTAssertEqual(db.nSpaces, 1)
        XCTAssertTrue(db.bypassHijackGuard)
        XCTAssertTrue(db.isWorkspaceSafe)

        let dbEdit = deduped[2]
        XCTAssertEqual(dbEdit.text, "DB 索引")
        XCTAssertEqual(dbEdit.nEdits, 1)
    }

    func testPanguNormalizationPreservesCompoundsAndExistingSpaces() {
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
        let input = cases.map {
            makeFsa(text: $0.input, score: -1.0, hasEn: true, consumed: 4)
        }
        let deduped = NeuralEngine.normalizePanguAndDeduplicateFsaCandidates(input)
        XCTAssertEqual(deduped.map(\.text), cases.map(\.expected))
    }

    // MARK: - 2. Homophone Diversity Cap & Post-SubEdit EN Protection

    func testHomophoneDiversityCapLimitsSingleCjkVariantsAndPreservesShortWords() {
        let rawCode = "uuxitslwxkxits"
        let flooded = [
            makeFsa(text: "书系统类型系统", score: 0.5, consumed: rawCode.count),
            makeFsa(text: "树系统类型系统", score: 0.4, consumed: rawCode.count),
            makeFsa(text: "数系统类型系统", score: 0.3, consumed: rawCode.count),
            makeFsa(text: "述系统类型系统", score: 0.2, consumed: rawCode.count),
            makeFsa(text: "束系统类型系统", score: 0.1, consumed: rawCode.count),
            makeFsa(text: "熟系统类型系统", score: 0.0, consumed: rawCode.count),
            makeFsa(text: "熟悉 TS 类型系统", score: -0.6, hasEn: true, consumed: rawCode.count, nSwitches: 2),
            makeFsa(text: "熟悉同类型系统", score: -0.8, consumed: rawCode.count),
        ]

        let diverse = CandidateMerger.applyHomophoneDiversityCap(
            flooded,
            headLimit: 8,
            rawCodeLength: rawCode.count,
            topScore: 0.5,
            maxVariantsPerTemplate: 2,
            hasUnknownEn: { _ in false }
        )

        // First 4 slots must contain only 2 `*系统类型系统` variants, letting diverse hypotheses rise up.
        let top4 = Array(diverse.prefix(4).map(\.text))
        XCTAssertEqual(top4[0], "书系统类型系统")
        XCTAssertEqual(top4[1], "树系统类型系统")
        XCTAssertTrue(top4.contains("熟悉 TS 类型系统"))
        XCTAssertTrue(top4.contains("熟悉同类型系统"))
        // Deferred homophones remain preserved at the tail (never deleted).
        XCTAssertEqual(diverse.count, flooded.count)

        // Short 4-key 2-char Chinese words (e.g. `知道/直到/指导/执导`) must NOT be capped.
        let fourKey = [
            makeFsa(text: "知道", score: 1.0, consumed: 4),
            makeFsa(text: "直到", score: 0.9, consumed: 4),
            makeFsa(text: "指导", score: 0.8, consumed: 4),
            makeFsa(text: "执导", score: 0.7, consumed: 4),
        ]
        let unchanged = CandidateMerger.applyHomophoneDiversityCap(
            fourKey,
            headLimit: 4,
            rawCodeLength: 4,
            topScore: 1.0,
            maxVariantsPerTemplate: 2,
            hasUnknownEn: { _ in false }
        )
        XCTAssertEqual(unchanged.map(\.text), fourKey.map(\.text))
    }

    func testDistinctScriptEnSlotIndependentOfPEnAndSurvivesSubEditInsertion() {
        let mem = UserMemory()
        let snap = mem.snapshot()
        let rawCode = "goxpdewhgrxknghc"

        // CJK preceding text + chineseHeavy prior drives P(EN) well below 0.22 (`shouldProtectEnRescorerSlot == false`).
        let ctx = TypingContext(precedingText: "服务端用", appPrior: .chineseHeavy)

        // 7 pure-CN Stage-1 hypotheses (with 2+ distinct templates so headKeep=5 stays pure CN),
        // followed by a clean mixed-EN hypothesis within Delta=4.5 at rank 7.
        let fsa = [
            makeFsa(text: "过写的网关性能好", score: 1.0, consumed: rawCode.count),
            makeFsa(text: "国写的网关性能好", score: 0.9, consumed: rawCode.count),
            makeFsa(text: "过谢的网关性能好", score: 0.7, consumed: rawCode.count),
            makeFsa(text: "过写得网关性能好", score: 0.5, consumed: rawCode.count),
            makeFsa(text: "国谢得网关性能好", score: 0.3, consumed: rawCode.count),
            makeFsa(text: "果谢得网关性能好", score: 0.1, consumed: rawCode.count),
            makeFsa(text: "锅谢得网关性能好", score: -0.1, consumed: rawCode.count),
            makeFsa(text: "Go 写的网关性能好", score: -1.5, hasEn: true, consumed: rawCode.count, nSwitches: 1),
        ]

        // Fallback provides a top pure-CN candidate missing from headKeep (`锅写的网关性能好`),
        // and subEditFsa provides 2 strong 1-edit candidates that previously inserted at index 6 and
        // pushed index 6/7 out of `rescorerBudget = 8`.
        let fallback = [
            Candidate(
                text: "锅写的网关性能好",
                rawCode: rawCode,
                score: -10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: "锅写的网关性能好", isEnglish: false)],
                consumedCodeLength: rawCode.count
            ),
        ]
        let subEdits = [
            makeFsa(text: "改写的网关性能好", score: 0.2, consumed: rawCode.count, nEdits: 1),
            makeFsa(text: "够写的网关性能好", score: 0.0, consumed: rawCode.count, nEdits: 1),
        ]

        let result = CandidateMerger.merge(
            fsaCands: fsa,
            subEditFsa: subEdits,
            fallbackFullSpan: fallback,
            rawCode: rawCode,
            rawLower: rawCode,
            context: ctx,
            memSnap: snap,
            rescorerBudget: 8,
            hasUnknownEn: { _ in false },
            userContextMargin: { _, _, _ in 0.0 }
        )

        // Confirm P(EN) gate was indeed false, proving protection ran independent of P(EN).
        XCTAssertFalse(result.languageIntent.shouldProtectEnRescorerSlot)

        let budget = Array(result.mergedFsa.prefix(8).map(\.text))
        let cnIdx = budget.firstIndex(of: "锅写的网关性能好")
        let enIdx = budget.firstIndex(of: "Go 写的网关性能好")
        XCTAssertNotNil(cnIdx, "topFallbackPureCnText must remain inside rescorerBudget: \(budget)")
        XCTAssertNotNil(enIdx, "Protected distinct-script EN must survive subEditFsa inside rescorerBudget: \(budget)")
        if let cnIdx, let enIdx {
            XCTAssertGreaterThan(enIdx, cnIdx, "Protected EN must be placed strictly AFTER topFallbackPureCnText")
        }
        // At least 1 subEdit still fits in the remaining slot inside budget.
        XCTAssertTrue(budget.contains("改写的网关性能好"))
    }

    // MARK: - 3. Invalid-Shuangpin 4c Suppression & CN-Hijack Exemption

    func testSafetyPolicyXiaoheTwoKeyTableMatchesXiaoheJsonExhaustively() throws {
        let scheme = try loadXiaoheScheme()
        let letters = Array("abcdefghijklmnopqrstuvwxyz")
        for a in letters {
            for b in letters {
                let code = String([a, b])
                XCTAssertEqual(
                    SafetyPolicy.isValidXiaoheTwoKeyPair(code),
                    scheme.decodeCode(code) != nil,
                    "Mismatch for Xiaohe 2-key pair '\(code)'"
                )
            }
        }
    }

    func testFallbackDecoderSuppressesStep4cFuzzyCnForInvalidShuangpinExactEn() throws {
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        // Exact English entry for invalid-Xiaohe 2-key span `db` (`d` + `in` is not valid Xiaohe).
        lex.addEnglishEntry(key: "db", canonical: "DB", weight: 5000, isProperNoun: true)
        // Nearby valid Xiaohe Chinese syllable `dv` (`对`) that step 4c would otherwise substitute from `db`.
        lex.addChineseEntry(spCode: "dv", text: "对", weight: 500_000)
        // Nearby valid Xiaohe Chinese syllable `dw` (`得`) for a non-English invalid-Xiaohe typo `dq`.
        lex.addChineseEntry(spCode: "dw", text: "得", weight: 500_000)

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lex, enableFuzzyTyping: true)

        // 1. `db` is invalid Xiaohe + exact EN `DB`: step 4c must NOT emit fuzzy Chinese `对`.
        let dbCands = decoder.decode(rawCode: "db", context: TypingContext(), topK: 10)
        XCTAssertEqual(dbCands.first?.text, "DB", "Expected exact EN 'DB' at Top-1, got \(dbCands.map(\.text))")
        XCTAssertEqual(dbCands.first?.fuzzyPenalty ?? -1.0, 0.0, accuracy: 1e-9)
        XCTAssertFalse(dbCands.contains(where: { $0.text == "对" }), "Step 4c fuzzy CN '对' should be suppressed for exact EN 'db'")

        // 2. `dq` is invalid Xiaohe with NO exact EN entry: step 4c must still recover fuzzy Chinese `得` (`dw`).
        let dqCands = decoder.decode(rawCode: "dq", context: TypingContext(), topK: 10)
        XCTAssertTrue(dqCands.contains(where: { $0.text == "得" }), "Step 4c fuzzy CN should stay active for non-EN typo 'dq'")
    }

    func testSafetyPolicyExemptsInvalidShuangpinTwoKeyEnWhileKeepingPureCnGuardIntact() {
        // Invalid Xiaohe 2-key clean EN tokens (`DB`, `ML`, `PR`, `QA`, `OS`) must be exempt.
        for text in ["DB 索引要重建", "ML 训练脚本在跑", "PR 里改了十几个文件", "QA 提了三个问题", "OS 层做了抽象", "DB"] {
            let fc = makeFsa(text: text, score: -5.0, hasEn: true, consumed: 6, nSwitches: 1)
            let blocked = SafetyPolicy.isCnHijackBlocked(
                isRescored: true,
                top1IsPureCn: true,
                fc: fc,
                decoderEnMargin: -6.0,
                stage1DecoderScore: -5.0,
                bestCnDecoder: 1.0,
                cnHijackMargin: -1.0,
                isUserHotword: false,
                isWorkspaceSafe: false,
                userMargin: 0.0,
                topicCache: 0.0,
                appPrior: .balanced,
                isKnownCleanEn: true,
                precedingEndsWithCJK: true
            )
            XCTAssertFalse(blocked, "Expected invalid-Shuangpin 2-key EN '\(text)' to be exempt from CN-hijack block")
        }

        // Valid Xiaohe 2-key EN tokens (`UI`, `TS`, `PM`), multi-char EN collisions (`sonata`, `name`),
        // and multi-word pure-EN splices (`DB ML`) must remain strictly blocked when lagging CN!
        for text in ["UI 设计稿更新了", "TS 编译报错了", "PM 确认了排期", "sonata", "name", "DB ML"] {
            let isPureEnMulti = (text == "DB ML")
            let fc = makeFsa(
                text: text,
                score: -5.0,
                hasEn: true,
                consumed: 6,
                nSwitches: 1,
                nSpaces: isPureEnMulti ? 1 : 0,
                cnRatio: isPureEnMulti ? 0.0 : nil
            )
            let blocked = SafetyPolicy.isCnHijackBlocked(
                isRescored: true,
                top1IsPureCn: true,
                fc: fc,
                decoderEnMargin: -6.0,
                stage1DecoderScore: -5.0,
                bestCnDecoder: 1.0,
                cnHijackMargin: -1.0,
                isUserHotword: false,
                isWorkspaceSafe: false,
                userMargin: 0.0,
                topicCache: 0.0,
                appPrior: .balanced,
                isKnownCleanEn: true,
                precedingEndsWithCJK: true
            )
            XCTAssertTrue(blocked, "Expected valid-Shuangpin or multi-char EN '\(text)' to remain blocked by CN-hijack guard")
        }

        // Unknown / OOV 2-key tokens (e.g. `isKnownCleanEn == false`) must NOT be exempted.
        let oovFc = makeFsa(text: "DQ 测试", score: -5.0, hasEn: true, consumed: 6, nSwitches: 1)
        XCTAssertTrue(SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: oovFc,
            decoderEnMargin: -6.0,
            stage1DecoderScore: -5.0,
            bestCnDecoder: 1.0,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .balanced,
            isKnownCleanEn: false,
            precedingEndsWithCJK: true
        ))

        // Clean mixed CN-EN hypothesis when Stage-1 top-1 itself was non-pure-CN stays Tier 1 even if
        // Pangu-space tokenization adds LM lag, while pure-CN top-1 still demotes rejected hybrids to Tier 2.
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: -25.0, isTwoKey: false,
                isVerifiedLex: false, isKnownCleanEn: true, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 14, cnRatio: 0.625,
                top1IsPureCn: false, isRescorerRejectedHybrid: true
            ),
            1
        )
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: -25.0, isTwoKey: false,
                isVerifiedLex: false, isKnownCleanEn: true, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 14, cnRatio: 0.625,
                top1IsPureCn: true, isRescorerRejectedHybrid: true
            ),
            2
        )
    }
}
