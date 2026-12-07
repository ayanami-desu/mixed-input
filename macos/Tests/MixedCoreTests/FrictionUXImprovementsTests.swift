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

    // MARK: - P1-3: Tech-Domain Chinese Disambiguator Vocabulary

    func testDisambiguatorRecognizesExpandedTechDomainTerms() {
        let disambiguator = PostLatticeDisambiguator(weights: .default, gramLM: nil)
        let newTerms = [
            "移除", "入站", "出站", "对端", "流控", "运维", "延时", "重试",
            "私钥", "合入", "带宽", "并发", "触发", "重载", "子代理", "灰测",
            "隧道池", "选字",
        ]

        let ideContext = TypingContext(precedingText: "", appPrior: .englishHeavy)
        for term in newTerms {
            let cand = Candidate(
                text: term,
                rawCode: "test",
                score: -10.0,
                source: .l1Lexicon,
                segments: [DecodedSegment(rawSlice: "test", text: term, isEnglish: false)]
            )
            let feats = disambiguator.extractFeatures(candidate: cand, bestLatticeScore: -10.0, context: ideContext)
            XCTAssertGreaterThan(
                feats[12],
                0.0,
                "Expected techDomainChineseSet to include '\(term)' (f12=\(feats[12]))"
            )
        }
    }

    func testDisambiguatorReranksTechDomainTermsInBalancedTechContext() {
        let disambiguator = PostLatticeDisambiguator(weights: .default, gramLM: nil)

        // Two tech terms in a balanced-app sentence (`入站` + `流控`) trigger `sentTech >= 2` -> `isTechCtx == true`,
        // allowing `techCnInTechCtx` (f12) to beat an everyday homophone candidate.
        let techCand = Candidate(
            text: "入站流控",
            rawCode: "ruvj",
            score: -12.0,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "ruvj", text: "入站", isEnglish: false),
                DecodedSegment(rawSlice: "lqks", text: "流控", isEnglish: false),
            ]
        )
        let wrongCand = Candidate(
            text: "入栈流空",
            rawCode: "ruvj",
            score: -11.5,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "ruvj", text: "入栈", isEnglish: false),
                DecodedSegment(rawSlice: "lqks", text: "流空", isEnglish: false),
            ]
        )

        let balancedCtx = TypingContext(precedingText: "排查网关问题，", appPrior: .balanced)
        let reranked = disambiguator.rerank(candidates: [wrongCand, techCand], context: balancedCtx, limit: 2)
        XCTAssertEqual(reranked.first?.text, "入站流控")

        // Verify `隧道池`, `子代理`, `灰测` in tech context
        let proxyTech = Candidate(
            text: "子代理隧道池灰测",
            rawCode: "ziddlisvdciihvce",
            score: -20.0,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "ziddli", text: "子代理", isEnglish: false),
                DecodedSegment(rawSlice: "svdcii", text: "隧道池", isEnglish: false),
                DecodedSegment(rawSlice: "hvce", text: "灰测", isEnglish: false),
            ]
        )
        let proxyWrong = Candidate(
            text: "自打理碎道池回测",
            rawCode: "ziddlisvdciihvce",
            score: -19.2,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "ziddli", text: "自打理", isEnglish: false),
                DecodedSegment(rawSlice: "svdcii", text: "碎道池", isEnglish: false),
                DecodedSegment(rawSlice: "hvce", text: "回测", isEnglish: false),
            ]
        )
        let rerankedProxy = disambiguator.rerank(
            candidates: [proxyWrong, proxyTech],
            context: TypingContext(precedingText: "运维配置", appPrior: .balanced),
            limit: 2
        )
        XCTAssertEqual(rerankedProxy.first?.text, "子代理隧道池灰测")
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
            source: .l1Lexicon,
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
            source: .l1Lexicon,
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
            source: .l1Lexicon,
            segments: [DecodedSegment(rawSlice: "xpyi", text: "协议", isEnglish: false)],
            consumedCodeLength: 4
        )
        let step1 = session.select(candidate: prefixCand, formatter: formatter)
        XCTAssertEqual(step1, .partialLocked(lockedText: "协议", remainingRawCode: "uixm"))

        let suffixCand = Candidate(
            text: "实现",
            rawCode: "uixm",
            score: -8.0,
            source: .l1Lexicon,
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
}
