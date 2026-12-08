import Foundation
import XCTest
@testable import MixedCore

final class MixedCoreTests: XCTestCase {
    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        let thisFile = URL(fileURLWithPath: #filePath)
        let repoRoot = thisFile
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
        let jsonURL = repoRoot.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: jsonURL)
    }

    func testXiaoheCodecRoundTrip() throws {
        let scheme = try loadXiaoheScheme()
        XCTAssertEqual(scheme.decodeCode("wo"), "wo")
        XCTAssertEqual(scheme.decodeCode("ys"), "yong")
        XCTAssertEqual(scheme.decodeCode("hr"), "huan")
        XCTAssertEqual(scheme.decodeCode("xp"), "xie")
        XCTAssertEqual(scheme.decodeCode("dd"), "dai")
        XCTAssertEqual(scheme.decodeCode("lo"), "luo")
        XCTAssertEqual(scheme.decodeCode("ui"), "shi")
        XCTAssertEqual(scheme.decodeCode("ts"), "tong")
        XCTAssertEqual(scheme.encodeSyllable("huan"), "hr")
        XCTAssertEqual(scheme.encodeSyllable("ang"), "ah")
    }

    func testMixedLatticeDecodesXiaoheAndEnglish() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 4000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 3000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 4500)
        lexicon.loadHotwords([UserHotword(canonical: "PyTorch", aliases: ["pytorch"], weight: 200)])

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)
        let candidates = decoder.decode(rawCode: "woyspytorchxpddma")

        XCTAssertEqual(candidates.first?.text, "我用 PyTorch 写代码")
    }

    func testPanguSpacingAndSmartAutoSpace() {
        let formatter = MixedTextFormatter()
        XCTAssertEqual(formatter.applyPanguSpacing("我用PyTorch写代码"), "我用 PyTorch 写代码")

        // Continuous English typing: `git` + Space + `status` -> `git status`
        let next = formatter.formatForCommit(
            candidateText: "status",
            precedingText: "git",
            pendingEnglishAutoSpace: true
        )
        XCTAssertEqual(next, " status")

        // Context-aware punctuation & paired Chinese quotes
        var quotes = PairedQuoteState()
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "3", quoteState: &quotes), ".")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "hello", quoteState: &quotes), ",")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "你好", quoteState: &quotes), "，")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "你好", quoteState: &quotes), "“")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "你好", quoteState: &quotes), "”")
        XCTAssertEqual(formatter.formatPunctuation("<", precedingText: "看", quoteState: &quotes), "《")
        XCTAssertEqual(formatter.formatPunctuation(">", precedingText: "看", quoteState: &quotes), "》")
        XCTAssertEqual(formatter.formatPunctuation("\\", precedingText: "苹果", quoteState: &quotes), "、")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "hello", quoteState: &quotes), "\"")
    }

    func testMixedEngineProtocolDecode() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 4000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 3000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 4500)
        lexicon.loadHotwords([UserHotword(canonical: "PyTorch", aliases: ["pytorch"], weight: 200)])

        let engine: any InputEngine = MixedEngine(scheme: scheme, lexicon: lexicon)
        let candidates = engine.decode(rawCode: "woyspytorchxpddma", context: TypingContext(), limit: 5)
        XCTAssertEqual(candidates.first?.text, "我用 PyTorch 写代码")
    }

    func testWorkspaceIdentifierCollisionTiering() throws {
        let scheme = try loadXiaoheScheme()
        // High-collision 2–4 char lowercase tokens (direct syllables, boundary hazards, lowercase acronyms)
        for colliding in ["ui", "ts", "go", "ai", "db", "api", "log", "http", "json", "code", "data", "make", "push", "sync", "time"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(colliding, scheme: scheme),
                .tier2Colliding,
                "Expected \(colliding) to be classified as tier2Colliding"
            )
        }
        // Safe OOV/long/CamelCase/digit/symbol tokens are Tier-1
        for safe in ["MixedLatticeDecoder", "AXUIElement", "k8s", "vLLM", "HTTP", "API", "sha256", "user_id", "traefik", "flyway", "vitest"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(safe, scheme: scheme),
                .tier1Safe,
                "Expected \(safe) to be classified as tier1Safe"
            )
        }
        // Lowercase Tier-1 workspace token must preserve existing canonical proper-noun casing
        let lexicon = LexiconStore()
        lexicon.addEnglishEntry(key: "pytorch", canonical: "PyTorch", weight: 12_000, isProperNoun: true)
        lexicon.loadWorkspaceIdentifiers(["pytorch"], scheme: scheme, enforceCollisionTiering: true, weight: 60_000)
        XCTAssertEqual(lexicon.lookupEnglish(key: "pytorch", limit: 1).first?.text, "PyTorch")
        // Secrets and single-char tokens must be ignored
        for ignored in ["a", "sk-1234567890abcdef", "ghp_secretTokenValue12345", "deadbeef0123456789abcdef"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(ignored, scheme: scheme),
                .ignored,
                "Expected \(ignored) to be ignored"
            )
        }
    }

    func testPhoneticRoundTripVerifierBlocksHallucinations() {
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "bf", text: "本", weight: 1000)
        lexicon.addChineseEntry(spCode: "di", text: "地", weight: 1000)
        lexicon.addChineseEntry(spCode: "yy", text: "运", weight: 1000)
        lexicon.addChineseEntry(spCode: "xk", text: "行", weight: 1000)
        lexicon.addChineseEntry(spCode: "mo", text: "模", weight: 1000)
        lexicon.addChineseEntry(spCode: "xk", text: "型", weight: 1000)
        lexicon.addChineseEntry(spCode: "ai", text: "爱", weight: 1000)

        let rawCode = "bfdiyyxkaimoxk" // 本地运行 AI 模型
        // Valid mixed-language correction passes
        XCTAssertTrue(lexicon.verifyPhoneticMatch(candidate: "本地运行 AI 模型", rawCode: rawCode))
        // English translation hallucination blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "Run AI model locally", rawCode: rawCode))
        // Context echo / added word blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "现在本地运行 AI 模型", rawCode: rawCode))
        // Hallucinated comma blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "本地运行，AI 模型", rawCode: rawCode))
    }

    func testRimeGramCompactEncoding() {
        XCTAssertEqual(RimeGramLM.encode(string: "$"), [0x24])
        XCTAssertEqual(RimeGramLM.encode(string: "abc"), [0x61, 0x62, 0x63])
        // CJK U+4E2D ('中'): (0x4E + 0x40) = 0x8E, low byte = 0x2D
        XCTAssertEqual(RimeGramLM.encode(string: "中"), [0x8E, 0x2D])
        // CJK U+6587 ('文'): (0x65 + 0x40) = 0xA5, low byte = 0x87
        XCTAssertEqual(RimeGramLM.encode(string: "中文"), [0x8E, 0x2D, 0xA5, 0x87])
    }

    func testStandaloneDigitInMixedSentence() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "vi", text: "只", weight: 5000)
        lexicon.addChineseEntry(spCode: "fh", text: "放", weight: 5000)
        lexicon.addChineseEntry(spCode: "lqll", text: "流量", weight: 5000)
        lexicon.addEnglishEntry(key: "percent", canonical: "percent", weight: 10_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)
        let candidates = decoder.decode(rawCode: "vifh5percentlqll")
        XCTAssertEqual(candidates.first?.text, "只放 5 percent 流量")
    }

    func testRimeGramLMCollocationOrderingIfInstalled() {
        guard let gramURL = SettingsStore.gramModelURL,
              let lm = RimeGramLM(url: gramURL) else {
            return
        }
        // End-of-sentence particle `吧` must outrank `把`
        XCTAssertGreaterThan(lm.rearBonus(word: "吧"), lm.rearBonus(word: "把"))
        // Real collocation `推 + 到` must outrank `推 + 倒`
        XCTAssertGreaterThan(
            lm.collocationBonus(context: "推", word: "到"),
            lm.collocationBonus(context: "推", word: "倒")
        )
    }

    func testWorkspaceHotwordServiceTieringAndTTL() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 1_000)
        let snap = service.ingestText(
            "Fixing MixedLatticeDecoder.swift with UI and ts plus sk-1234567890abcdef",
            now: t0
        )
        XCTAssertEqual(snap.tier1Tokens["mixedlatticedecoder"], "MixedLatticeDecoder")
        // High-collision short codes must stay in Tier-2, never Tier-1
        XCTAssertNil(snap.tier1Tokens["ui"])
        XCTAssertNil(snap.tier1Tokens["ts"])
        XCTAssertTrue(snap.tier2Tokens.contains("ui"))
        XCTAssertTrue(snap.tier2Tokens.contains("ts"))
        // Secrets must be completely dropped
        XCTAssertNil(snap.tier1Tokens["sk-1234567890abcdef"])

        // After TTL expiry, snapshot must cleanly prune transient tokens
        let expiredSnap = service.currentSnapshot(now: t0.addingTimeInterval(61))
        XCTAssertTrue(expiredSnap.tier1Tokens.isEmpty)
        XCTAssertTrue(expiredSnap.tier2Tokens.isEmpty)
    }

    func testCandidateRerankerBidirectionalContext() {
        let reranker = CandidateReranker(model: .default, gramLM: nil)
        let cnCand = Candidate(
            text: "这个是组件太卡了",
            rawCode: "vegeuizujmtdkale",
            score: -20.0,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "vege", text: "这个", isEnglish: false),
                DecodedSegment(rawSlice: "ui", text: "是", isEnglish: false),
                DecodedSegment(rawSlice: "zujm", text: "组件", isEnglish: false),
                DecodedSegment(rawSlice: "tdkale", text: "太卡了", isEnglish: false),
            ]
        )
        let enCand = Candidate(
            text: "这个 UI 组件太卡了",
            rawCode: "vegeuizujmtdkale",
            score: -21.5,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "vege", text: "这个", isEnglish: false),
                DecodedSegment(rawSlice: "ui", text: "UI", isEnglish: true, isProperNoun: true),
                DecodedSegment(rawSlice: "zujm", text: "组件", isEnglish: false),
                DecodedSegment(rawSlice: "tdkale", text: "太卡了", isEnglish: false),
            ]
        )
        let techCtx = TypingContext(precedingText: "帮我优化一下前端，")
        let reranked = reranker.rerank(candidates: [cnCand, enCand], context: techCtx, limit: 2)
        XCTAssertEqual(reranked.first?.text, "这个 UI 组件太卡了")
    }

    func testTrailingIncompleteXiaohePrefixCompletion() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ufmeyh", text: "什么样", weight: 65_020)
        lexicon.addChineseEntry(spCode: "ufmeyhzi", text: "什么样子", weight: 100)
        lexicon.addChineseEntry(spCode: "zi", text: "子", weight: 8_641_973)
        lexicon.addChineseEntry(spCode: "zd", text: "在", weight: 19_195_987)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 505_814)
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "一", weight: 35_000_000)
        lexicon.addEnglishEntry(key: "key", canonical: "key", weight: 5_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)

        // Trailing incomplete initial `z` in `ufmeyhz` should complete to `什么样子`, never `什么样 z`
        let incompletePhrase = decoder.decode(rawCode: "ufmeyhz", topK: 5)
        XCTAssertEqual(incompletePhrase.first?.text, "什么样子")
        XCTAssertFalse(incompletePhrase.prefix(3).contains(where: { $0.text == "什么样 z" }))

        // Single lowercase letter `z` yields top `z`-initial Chinese characters
        let singleInitial = decoder.decode(rawCode: "z", topK: 5)
        XCTAssertEqual(singleInitial.first?.text, "在")

        // Single uppercase letter `Z` stays English
        let singleUpper = decoder.decode(rawCode: "Z", topK: 5)
        XCTAssertEqual(singleUpper.first?.text, "Z")

        // Complete 3-letter English word `key` must STILL beat incomplete Chinese prefix `可以` (`keyi`)
        let completeEnglish = decoder.decode(rawCode: "key", topK: 5)
        XCTAssertEqual(completeEnglish.first?.text, "key")
        XCTAssertTrue(completeEnglish.contains(where: { $0.text == "可以" }))
    }

    func testPreeditFormatterSeparatesShuangpinSyllablesAndKeepsEnglishIntact() {
        // Pure Chinese multi-word sentence: every 2-letter Shuangpin syllable is spaced
        let cnCand = Candidate(
            text: "逗号分开很不习惯",
            rawCode: "dzhcffkdhfbuxigr",
            score: -10,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "dzhc", text: "逗号", isEnglish: false),
                DecodedSegment(rawSlice: "ffkd", text: "分开", isEnglish: false),
                DecodedSegment(rawSlice: "hf", text: "很", isEnglish: false),
                DecodedSegment(rawSlice: "bu", text: "不", isEnglish: false),
                DecodedSegment(rawSlice: "xigr", text: "习惯", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "dzhcffkdhfbuxigr", candidate: cnCand),
            "dz'hc'ff'kd'hf'bu'xi'gr"
        )

        // Mixed CN + EN sentence: Chinese splits into 2-letter syllables, English token stays unbroken
        let mixedCand = Candidate(
            text: "我用 PyTorch 写代码",
            rawCode: "woyspytorchxpddma",
            score: -10,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "wo", text: "我", isEnglish: false),
                DecodedSegment(rawSlice: "ys", text: "用", isEnglish: false),
                DecodedSegment(rawSlice: "pytorch", text: "PyTorch", isEnglish: true, isProperNoun: true),
                DecodedSegment(rawSlice: "xp", text: "写", isEnglish: false),
                DecodedSegment(rawSlice: "ddma", text: "代码", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "woyspytorchxpddma", candidate: mixedCand),
            "wo'ys'pytorch'xp'dd'ma"
        )

        // Trailing incomplete Shuangpin initial
        let incompleteCand = Candidate(
            text: "什么样子",
            rawCode: "ufmeyhz",
            score: -10,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "ufmeyh", text: "什么样", isEnglish: false),
                DecodedSegment(rawSlice: "z", text: "子", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "ufmeyhz", candidate: incompleteCand),
            "uf'me'yh'z"
        )
    }

    func testHotwordsReloadAtomicallyReplacesOldEntriesWhilePreservingBaseLexicon() {
        let lexicon = LexiconStore()
        lexicon.addEnglishEntry(key: "fastapi", canonical: "fastapi", weight: 1_000, isProperNoun: false)

        lexicon.loadHotwords([
            UserHotword(canonical: "FastAPI", aliases: ["fastapi", "fapi"], weight: 220),
            UserHotword(canonical: "OldTool", aliases: ["oldtool"], weight: 200),
        ])
        XCTAssertEqual(lexicon.lookupEnglish(key: "fastapi", limit: 1).first?.text, "FastAPI")
        XCTAssertEqual(lexicon.lookupEnglish(key: "fapi", limit: 1).first?.text, "FastAPI")
        XCTAssertEqual(lexicon.lookupEnglish(key: "oldtool", limit: 1).first?.text, "OldTool")

        // Reloading without OldTool and with NewTool must remove OldTool immediately
        lexicon.loadHotwords([
            UserHotword(canonical: "NewTool", aliases: ["newtool"], weight: 210),
        ])
        XCTAssertTrue(lexicon.lookupEnglish(key: "oldtool", limit: 3).isEmpty)
        XCTAssertTrue(lexicon.lookupEnglish(key: "fapi", limit: 3).isEmpty)
        XCTAssertEqual(lexicon.lookupEnglish(key: "newtool", limit: 1).first?.text, "NewTool")
        // Base lexicon entry must remain intact after hotword removal
        XCTAssertEqual(lexicon.lookupEnglish(key: "fastapi", limit: 1).first?.text, "fastapi")

        // Workspace Tier-1 lowercase overlay must preserve canonical proper-noun casing from hotwordMemory
        lexicon.setWorkspaceTier1Overlay(["newtool": "newtool"])
        XCTAssertEqual(lexicon.lookupEnglish(key: "newtool", limit: 1).first?.text, "NewTool")
    }

    func testHotwordsFileWatcherDetectsDirectEditAndAtomicRename() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixedinput-hotwords-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let hotwordsURL = tempDir.appendingPathComponent("hotwords.yaml")
        let lexicon = LexiconStore()

        let createdExp = expectation(description: "Watcher detects initial hotwords.yaml creation")
        let replacedExp = expectation(description: "Watcher detects atomic-rename update of hotwords.yaml")
        final class StageBox: @unchecked Sendable {
            private let lock = NSLock()
            private var stage = 0
            func advanceIf(expected: Int, next: Int) -> Bool {
                lock.lock()
                defer { lock.unlock() }
                guard stage == expected else { return false }
                stage = next
                return true
            }
        }
        let stageBox = StageBox()

        let watcher = HotwordsFileWatcher(url: hotwordsURL, debounceInterval: 0.05) {
            let hotwords = (try? UserHotwordsLoader.load(from: hotwordsURL)) ?? []
            lexicon.loadHotwords(hotwords)
            if !lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty,
               stageBox.advanceIf(expected: 0, next: 1) {
                createdExp.fulfill()
            } else if lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty,
                      !lexicon.lookupEnglish(key: "betatool", limit: 1).isEmpty,
                      stageBox.advanceIf(expected: 1, next: 2) {
                replacedExp.fulfill()
            }
        }
        defer { watcher.stop() }

        // 1. Create file directly
        let yamlV1 = """
        hotwords:
          - text: AlphaTool
            aliases: ["alphatool"]
            weight: 220
        """
        try yamlV1.write(to: hotwordsURL, atomically: false, encoding: .utf8)
        wait(for: [createdExp], timeout: 3.0)
        XCTAssertEqual(lexicon.lookupEnglish(key: "alphatool", limit: 1).first?.text, "AlphaTool")

        // 2. Replace via atomic rename (mimicking VS Code / vim / TextEdit save)
        let yamlV2 = """
        hotwords:
          - text: BetaTool
            aliases: ["betatool"]
            weight: 220
        """
        try yamlV2.write(to: hotwordsURL, atomically: true, encoding: .utf8)
        wait(for: [replacedExp], timeout: 3.0)
        XCTAssertTrue(lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty)
        XCTAssertEqual(lexicon.lookupEnglish(key: "betatool", limit: 1).first?.text, "BetaTool")
    }

    func testLatticeFeatureVectorExactScoreIdentity() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 4_500_000)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 500_000)
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "一", weight: 8_000_000)
        lexicon.addChineseEntry(spCode: "upj", text: "U盘", weight: 50_000)
        lexicon.addEnglishEntry(key: "python", canonical: "Python", weight: 30_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "ui", canonical: "UI", weight: 30_000, isProperNoun: true)

        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        memory.observeTopicText("Python 代码")
        memory.recordSelectionWithFeedback(
            rawCode: "ui",
            chosenText: "UI",
            skippedTopTexts: ["是"],
            precedingText: "前端",
            appPrior: .englishHeavy
        )

        let weights = LogLinearLatticeWeights(
            segmentPenalty: -2.1,
            multiCharLengthBonus: 1.5,
            singleCharCnPenalty: -2.8,
            rimeGramWeight: 0.9,
            classLMWeight: 1.1,
            cacheLMWeight: 0.8,
            userMarginWeight: 0.9
        )
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let decoder = MixedLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            userMemory: memory,
            gramLM: gramLM,
            latticeWeights: weights,
            classLM: .default,
            enableFuzzyTyping: true
        )

        let cases: [(String, TypingContext)] = [
            ("woyspythonxpddma", TypingContext(precedingText: "今天", appPrior: .balanced)),
            ("woyspytohnxpddma", TypingContext(precedingText: "今天", appPrior: .balanced)),
            ("keiy", TypingContext(precedingText: "", appPrior: .balanced)),
            ("upj", TypingContext(precedingText: "", appPrior: .balanced)),
            ("ui", TypingContext(precedingText: "前端", appPrior: .englishHeavy)),
            ("key", TypingContext(precedingText: "", appPrior: .balanced)),
            ("wo5python", TypingContext(precedingText: "", appPrior: .balanced)),
        ]

        for (code, ctx) in cases {
            let plain = decoder.decode(rawCode: code, context: ctx, topK: 8)
            let withFeats = decoder.decodeWithFeatures(rawCode: code, context: ctx, topK: 8)
            XCTAssertEqual(plain.map(\.text), withFeats.map(\.candidate.text), "Rank mismatch for \(code)")
            for item in withFeats {
                let recomputed = weights.score(item.features) + item.fixedOffset
                XCTAssertEqual(
                    recomputed,
                    item.candidate.score,
                    accuracy: 1e-9,
                    "Feature decomposition drift for rawCode=\(code) cand=\(item.candidate.text)"
                )
            }
        }
    }

    func testGhostPreviewGeneratorCoversAllKindsAndCapsLongChinese() {
        // 1. English prefix completion: seamless suffix without separator
        let enPrefix = Candidate(
            text: "Python",
            rawCode: "pyth",
            score: -1.0,
            source: .l1Lexicon,
            segments: [DecodedSegment(rawSlice: "pyth", text: "Python", isEnglish: true, isProperNoun: true)]
        )
        let g1 = GhostPreviewGenerator.generate(remainingRawCode: "pyth", topCandidate: enPrefix)
        XCTAssertEqual(g1?.kind, .englishPrefixCompletion)
        XCTAssertEqual(g1?.ghostSuffix, "on")
        XCTAssertEqual(g1?.displaySuffix, "on")

        // 2. Fuzzy English correction preview
        let enFuzzy = Candidate(
            text: "Python",
            rawCode: "pytohn",
            score: -2.0,
            source: .l1Lexicon,
            segments: [DecodedSegment(rawSlice: "pytohn", text: "Python", isEnglish: true, isProperNoun: true)],
            fuzzyPenalty: 3.4
        )
        let g2 = GhostPreviewGenerator.generate(remainingRawCode: "pytohn", topCandidate: enFuzzy)
        XCTAssertEqual(g2?.kind, .fuzzyCorrectionPreview)
        XCTAssertEqual(g2?.ghostSuffix, "Python")
        XCTAssertEqual(g2?.displaySuffix, " ▸ Python")

        // 3. Short trailing incomplete Chinese syllable completion
        let cnIncomplete = Candidate(
            text: "可以",
            rawCode: "key",
            score: -2.0,
            source: .l1Lexicon,
            segments: [DecodedSegment(rawSlice: "key", text: "可以", isEnglish: false)]
        )
        let g3 = GhostPreviewGenerator.generate(remainingRawCode: "key", topCandidate: cnIncomplete)
        XCTAssertEqual(g3?.kind, .incompleteSyllableCompletion)
        XCTAssertEqual(g3?.ghostSuffix, "可以")
        XCTAssertEqual(g3?.displaySuffix, " ▸ 可以")

        // 4. Long Chinese sentence must NOT echo the entire sentence behind preedit syllables
        let longCN = Candidate(
            text: "我们今天晚上去吃火锅吧",
            rawCode: "womfjmtxwjuhqucihogo",
            score: -5.0,
            source: .l1Lexicon,
            segments: [DecodedSegment(rawSlice: "womfjmtxwjuhqucihogo", text: "我们今天晚上去吃火锅吧", isEnglish: false)]
        )
        XCTAssertNil(GhostPreviewGenerator.generate(remainingRawCode: "womfjmtxwjuhqucihogo", topCandidate: longCN))
    }

    func testPhoneticGuardBlocksTypoContaminationInUserPhrases() {
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "以", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "rj", text: "软", weight: 1_000_000)
        lexicon.addChineseEntry(spCode: "jm", text: "件", weight: 1_000_000)
        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())

        // Exact phonetic user phrase must be learned cleanly
        memory.recordSelection(rawCode: "rjjm", selectedText: "软件")
        XCTAssertTrue(memory.snapshot().applyUserFreqBoosts([], rawCode: "rjjm", limit: 3).contains(where: { $0.text == "软件" }))

        // Transposed typo (`keiy` -> `可以`) must NOT pollute exact lookup for `keiy`
        memory.recordSelection(rawCode: "keiy", selectedText: "可以")
        XCTAssertFalse(memory.snapshot().applyUserFreqBoosts([], rawCode: "keiy", limit: 3).contains(where: { $0.text == "可以" }))
    }

    func testCandidateRerankerLatticeStatsParityAndSettingsSnapshot() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 100_000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 90_000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 80_000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 95_000)
        lexicon.loadHotwords([
            UserHotword(canonical: "AI", aliases: ["ai"], weight: 150),
            UserHotword(canonical: "Rust", aliases: ["rust"], weight: 200),
        ])

        let fixedNow = Date(timeIntervalSince1970: 1_700_000_000)
        let memory = UserMemory(hanziToCodes: lexicon.phoneticMap(), nowProvider: { fixedNow })
        memory.observeTopicText("Rust AI compiler")
        memory.recordSelectionWithFeedback(
            rawCode: "ai",
            chosenText: "AI",
            skippedTopTexts: ["爱"],
            precedingText: "Rust",
            appPrior: .englishHeavy
        )

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let weights = LogLinearLatticeWeights.default
        let decoder = MixedLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            userMemory: memory,
            gramLM: gramLM,
            latticeWeights: weights,
            classLM: .default,
            enableFuzzyTyping: true
        )

        let context = TypingContext(precedingText: "Rust ", appPrior: .englishHeavy)
        let decoded = decoder.decode(rawCode: "woysai", context: context, topK: 8)
        XCTAssertFalse(decoded.isEmpty)

        let reranker = CandidateReranker(model: .default, gramLM: gramLM, classLM: .default)
        let ctxCache = reranker.makeContextCache(for: context)
        let bestScore = decoded[0].score
        let memSnap = memory.snapshot()

        for cand in decoded where cand.latticeStats != nil {
            let featsFromStats = reranker.extractFeatures(
                candidate: cand,
                bestLatticeScore: bestScore,
                context: context,
                contextCache: ctxCache
            )
            let stripped = Candidate(
                text: cand.text,
                rawCode: cand.rawCode,
                score: cand.score,
                source: cand.source,
                segments: cand.segments,
                consumedCodeLength: cand.consumedCodeLength,
                fuzzyPenalty: cand.fuzzyPenalty,
                latticeStats: nil
            )
            let fallbackCache = memSnap.cacheBonus(forCandidateText: stripped.text, segments: stripped.segments)
            let fallbackMargin: Double = {
                let full = memSnap.contextMarginBonus(
                    rawCode: stripped.rawCode,
                    text: stripped.text,
                    precedingText: context.precedingText,
                    appPrior: context.appPrior
                )
                if full != 0.0 || stripped.segments.count <= 1 { return full }
                var sum = 0.0
                var prefix = context.precedingText
                for seg in stripped.segments {
                    let bigramOnly = !seg.isEnglish && seg.rawSlice.count <= 2
                    sum += memSnap.contextMarginBonus(
                        rawCode: seg.rawSlice,
                        text: seg.text,
                        precedingText: prefix,
                        appPrior: context.appPrior,
                        bigramOnly: bigramOnly
                    )
                    prefix = String((prefix + seg.text).suffix(64))
                }
                return sum
            }()
            let featsFallback = reranker.extractFeatures(
                candidate: stripped,
                bestLatticeScore: bestScore,
                context: context,
                signals: RerankerSignals(cacheLMScore: fallbackCache, userContextMargin: fallbackMargin),
                contextCache: ctxCache
            )
            XCTAssertEqual(featsFromStats.count, RerankerModel.featureCount)
            for idx in 0..<featsFromStats.count {
                XCTAssertEqual(
                    featsFromStats[idx],
                    featsFallback[idx],
                    accuracy: 1e-9,
                    "Feature[\(idx)] mismatch for \(cand.text)"
                )
            }
        }

        // Verify SettingsStore.snapshot stays atomic and consistent with property mutations
        let suiteName = "io.mixedinput.tests.\(UUID().uuidString)"
        let settings = SettingsStore(suiteName: suiteName)
        defer { UserDefaults.standard.removePersistentDomain(forName: suiteName) }

        let initialSnap = settings.snapshot
        XCTAssertEqual(initialSnap.enablePanguSpacing, settings.enablePanguSpacing)
        XCTAssertEqual(initialSnap.enableGhostPreview, settings.enableGhostPreview)

        settings.enablePanguSpacing = false
        settings.enableFuzzyTyping = false
        settings.enableGhostPreview = false
        let updatedSnap = settings.snapshot
        XCTAssertFalse(updatedSnap.enablePanguSpacing)
        XCTAssertFalse(updatedSnap.enableFuzzyTyping)
        XCTAssertFalse(updatedSnap.enableGhostPreview)
        XCTAssertEqual(updatedSnap.formattingSettings.enablePanguSpacing, false)
        XCTAssertEqual(updatedSnap.enableSmartAutoSpace, settings.enableSmartAutoSpace)
    }

    func testShuangpinSchemeBitmapAndInitialMaskParity() throws {
        let scheme = try loadXiaoheScheme()
        XCTAssertEqual(MemoryLayout.size(ofValue: scheme.validPairBitmap), 88)
        let lowers: [UInt8] = Array("abcdefghijklmnopqrstuvwxyz".utf8)
        for a in lowers {
            let expectedInitial = scheme.decodeCode(String(decoding: [a], as: UTF8.self)) != nil
                || lowers.contains(where: { b in scheme.decodeCode(String(decoding: [a, b], as: UTF8.self)) != nil })
            if expectedInitial {
                XCTAssertTrue(scheme.isValidInitialByte(a), "Expected initial mask bit for \(UnicodeScalar(a))")
            }
            for b in lowers {
                let code = String(decoding: [a, b], as: UTF8.self)
                let expected = scheme.decodeCode(code) != nil
                XCTAssertEqual(
                    scheme.isValidExactLowerPair(a, b),
                    expected,
                    "Mismatch for lowercase pair \(code)"
                )
                XCTAssertEqual(
                    scheme.isValidPairASCII(a, b),
                    expected,
                    "Mismatch for ASCII lower pair \(code)"
                )
                let upperA = a - 32
                XCTAssertEqual(
                    scheme.isValidPairASCII(upperA, b),
                    expected,
                    "Mismatch for uppercase ASCII pair"
                )
                XCTAssertFalse(scheme.isValidExactLowerPair(upperA, b))
            }
        }
        XCTAssertFalse(scheme.isValidInitialByte(UInt8(ascii: "0")))
        XCTAssertFalse(scheme.isValidPairASCII(UInt8(ascii: "a"), UInt8(ascii: "0")))
    }

    func testRimeGramEncodedContextUInt64Packing() throws {
        XCTAssertEqual(MemoryLayout<RimeGramLM.EncodedContext>.size, 8)
        XCTAssertEqual(MemoryLayout<RimeGramLM.EncodedContext>.stride, 8)

        let c1 = RimeGramLM.EncodedContext(text: "测试", maxScalars: 4)
        XCTAssertFalse(c1.isEmpty)
        let c2 = c1.appending("环境部署", maxScalars: 4)
        let expected = RimeGramLM.EncodedContext(text: "环境部署", maxScalars: 4)
        XCTAssertEqual(c2.packed, expected.packed)

        let c3 = RimeGramLM.EncodedContext(text: "我", maxScalars: 4).appending("用", maxScalars: 4)
        let expected3 = RimeGramLM.EncodedContext(text: "我用", maxScalars: 4)
        XCTAssertEqual(c3.packed, expected3.packed)

        // Ensure rare >2B encoded scalars gracefully drop oldest scalars instead of crashing
        let rare = RimeGramLM.EncodedContext(text: "😀😁😂😃", maxScalars: 4)
        XCTAssertFalse(rare.isEmpty)
    }

    func testIncrementalLatticeCacheAppendBackspaceMiddleEditParity() throws {
        let store = LexiconStore()
        store.addChineseEntry(spCode: "ce", text: "测", weight: 5_000)
        store.addChineseEntry(spCode: "ui", text: "试", weight: 5_000)
        store.addChineseEntry(spCode: "ceui", text: "测试", weight: 80_000)
        store.addChineseEntry(spCode: "uh", text: "设", weight: 5_000)
        store.addChineseEntry(spCode: "vi", text: "置", weight: 5_000)
        store.addChineseEntry(spCode: "uhvi", text: "设置", weight: 75_000)
        store.addEnglishEntry(key: "redis", canonical: "Redis", weight: 120_000, isProperNoun: true)
        store.addEnglishEntry(key: "red", canonical: "red", weight: 40_000, isProperNoun: false)

        let scheme = try loadXiaoheScheme()
        let cachedDecoder = MixedLatticeDecoder(scheme: scheme, lexicon: store)
        let coldDecoder = MixedLatticeDecoder(scheme: scheme, lexicon: store)
        let ctx1 = TypingContext(precedingText: "用 ", appPrior: .englishHeavy)
        let ctx2 = TypingContext(precedingText: "打开 ", appPrior: .balanced)

        let seq = ["r", "re", "red", "redi", "redis", "redisc", "redisce", "redisceu", "redisceui", "redisce", "redisuhvi"]
        for code in seq {
            let incBase = cachedDecoder.decode(rawCode: code, context: ctx1, topK: 5)
            let coldBase = coldDecoder.decode(rawCode: code, context: ctx1, topK: 5)
            XCTAssertEqual(incBase.map { $0.text }, coldBase.map { $0.text }, "Incremental vs cold mismatch for \(code)")
            for (a, b) in zip(incBase, coldBase) {
                XCTAssertEqual(a.score, b.score, accuracy: 1e-9, "Score mismatch for \(code) \(a.text)")
            }

            let incPref = cachedDecoder.interleavePrefixCandidates(
                rawCode: code,
                context: ctx1,
                fullSpanCandidates: incBase,
                limit: 8
            )
            let coldPref = coldDecoder.interleavePrefixCandidates(
                rawCode: code,
                context: ctx1,
                fullSpanCandidates: coldBase,
                limit: 8
            )
            XCTAssertEqual(incPref.map { $0.text }, coldPref.map { $0.text }, "Prefix interleave mismatch for \(code)")
        }

        // Context change must invalidate/recompute cleanly and match cold decode
        let incCtx2 = cachedDecoder.decode(rawCode: "redisuhvi", context: ctx2, topK: 5)
        let coldCtx2 = coldDecoder.decode(rawCode: "redisuhvi", context: ctx2, topK: 5)
        XCTAssertEqual(incCtx2.map { $0.text }, coldCtx2.map { $0.text })
        for (a, b) in zip(incCtx2, coldCtx2) {
            XCTAssertEqual(a.score, b.score, accuracy: 1e-9)
        }
    }
}
