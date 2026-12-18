import XCTest
@testable import MixedCore

final class CanonicalCasingAndTraceTests: XCTestCase {
    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        let testFile = URL(fileURLWithPath: #filePath)
        let repoRoot = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let schemeURL = repoRoot.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: schemeURL)
    }

    func testCanonicalCasingResolverPriorityHierarchy() throws {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        guard FileManager.default.fileExists(atPath: lexURL.path),
              let mmap = MmapLexicon(url: lexURL) else {
            throw XCTSkip("Live production lexicon.bin not installed")
        }

        let lex = LexiconStore()
        lex.loadHotwords([
            UserHotword(canonical: "KV-Cache", aliases: ["kv-cache"], weight: 220),
            UserHotword(canonical: "vLLM", aliases: ["vllm"], weight: 220),
        ])
        lex.setWorkspaceSafeOverlay(["mycustomsymbol": "MyCustomSymbol"])

        let mem = UserMemory()
        mem.recordSelection(rawCode: "api", selectedText: "api")
        let memSnap = mem.snapshot()

        // Priority 1: Explicit user Shift input always wins over dictionary/hotword canonicals AND UserMemory
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "PyTorch", rawCode: "PYTORCH", lexicon: lex, mmapLexicon: mmap),
            "PYTORCH"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "在 github.com 查看", rawCode: "zdGitHub.comiakj", lexicon: lex, mmapLexicon: mmap),
            "在 GitHub.com 查看"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "api", rawCode: "API", lexicon: lex, mmapLexicon: mmap, userMemory: memSnap),
            "API"
        )
        // Repeated English tokens with distinct Shift casing must resolve per occurrence without bleeding
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "test 和 test", rawCode: "testheTest", lexicon: lex, mmapLexicon: mmap),
            "test 和 Test"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "test 和 test", rawCode: "Testhetest", lexicon: lex, mmapLexicon: mmap),
            "Test 和 test"
        )

        // Priority 2: Explicit UserMemory preference overrides dictionary canonical
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "API", rawCode: "api", lexicon: lex, mmapLexicon: mmap, userMemory: memSnap),
            "api"
        )

        // Priority 3: User hotwords & workspace safe identifiers
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "清理 kv-cache 缓存", rawCode: "qklikv-cachehrcy", lexicon: lex, mmapLexicon: mmap),
            "清理 KV-Cache 缓存"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "调用 mycustomsymbol 函数", rawCode: "dnyomycustomsymbolhjui", lexicon: lex, mmapLexicon: mmap),
            "调用 MyCustomSymbol 函数"
        )

        // Priority 4: Dotted URLs, domains, file extensions, and branded dot-frameworks
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "检查 GitHub.com 的 PR", rawCode: "jmiagithub.comdepr", lexicon: lex, mmapLexicon: mmap),
            "检查 github.com 的 PR"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "打开 docs.Python.org 查语法", rawCode: "dakddocs.python.orgiayufa", lexicon: lex, mmapLexicon: mmap),
            "打开 docs.python.org 查语法"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "编译 lexicon.SQLite 数据库", rawCode: "bmyilexicon.sqliteuujuku", lexicon: lex, mmapLexicon: mmap),
            "编译 lexicon.sqlite 数据库"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "用 next.js 搭建官网", rawCode: "ysnext.jsdajmghwh", lexicon: lex, mmapLexicon: mmap),
            "用 Next.js 搭建官网"
        )

        // Priority 5a: Mixed-case tech brands (`vLLM`, `GitLab`, `NumPy`, `PowerShell`)
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "用 VLLM 部署替代 TensorRT", rawCode: "ysvllmbuuutiddtensorrt", lexicon: lex, mmapLexicon: mmap),
            "用 vLLM 部署替代 TensorRT"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "代码托管在 Gitlab 仓库", rawCode: "ddmatogrzdgitlabchku", lexicon: lex, mmapLexicon: mmap),
            "代码托管在 GitLab 仓库"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "用 Numpy 和 Pandas 清洗", rawCode: "ysnumpyhepandasqkxi", lexicon: lex, mmapLexicon: mmap),
            "用 NumPy 和 Pandas 清洗"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "在 Powershell 运行脚本", rawCode: "zdpowershellyyxkjnbn", lexicon: lex, mmapLexicon: mmap),
            "在 PowerShell 运行脚本"
        )

        // Priority 5b: Standalone pure-English non-proper words & mangled lowercase tech tools
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "Payload", rawCode: "payload", lexicon: lex, mmapLexicon: mmap),
            "payload"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "Middleware", rawCode: "middleware", lexicon: lex, mmapLexicon: mmap),
            "middleware"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "对比 Milvus 和 PgVector 的召回", rawCode: "dvbimilvushepgvectordevchv", lexicon: lex, mmapLexicon: mmap),
            "对比 Milvus 和 pgvector 的召回"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "用 WRK 和 locust 做压测", rawCode: "yswrkhelocustzoyace", lexicon: lex, mmapLexicon: mmap),
            "用 wrk 和 Locust 做压测"
        )

        // Priority 5c: Tech proper nouns & acronyms + multi-word lowercase English phrase guard
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "迁移到 bun 运行时", rawCode: "qmyidcbunyyxkui", lexicon: lex, mmapLexicon: mmap),
            "迁移到 Bun 运行时"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "把 webpack 迁移到 vite", rawCode: "bawebpackqmyidcvite", lexicon: lex, mmapLexicon: mmap),
            "把 Webpack 迁移到 Vite"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "yaml 更好读", rawCode: "yamlgghcdu", lexicon: lex, mmapLexicon: mmap),
            "YAML 更好读"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "看看 docker logs 里的报错", rawCode: "kjkjdockerlogslidebcco", lexicon: lex, mmapLexicon: mmap),
            "看看 docker logs 里的报错"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "校验一下 json schema 格式", rawCode: "jxynyixxjsonschemagesi", lexicon: lex, mmapLexicon: mmap),
            "校验一下 json schema 格式"
        )

        // Must preserve contextual TitleCase on common words/names inside CJK sentences
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "打开 iPhone 上的 App Store", rawCode: "dakdiphoneuhdeappstore", lexicon: lex, mmapLexicon: mmap),
            "打开 iPhone 上的 App Store"
        )
        // Priority 5d: Restore TitleCase proper nouns (even when non-tech) from lowercase decoder output
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "包括 mac 电脑和 windows 电脑", rawCode: "bckomacdmncwindowsdmnc", lexicon: lex, mmapLexicon: mmap),
            "包括 Mac 电脑和 Windows 电脑"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "直接用 Claude Code", rawCode: "vijpysclaudecode", lexicon: lex, mmapLexicon: mmap),
            "直接用 Claude Code"
        )
    }

    func testLiveNeuralEngineDecodeWithTraceAndCanonicalCasing() throws {
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine() else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let (cands, _, trace) = neural.decodeWithTrace(
            rawCode: "ysvllmbuuutiddtensorrt",
            context: TypingContext(precedingText: "推理服务"),
            limit: 5
        )
        XCTAssertEqual(cands.first?.text, "用 vLLM 部署替代 TensorRT")
        let stageNames = trace.stages.map(\.stage)
        XCTAssertTrue(stageNames.contains("rawBeam"))
        XCTAssertTrue(stageNames.contains("sanitized"))
        XCTAssertTrue(stageNames.contains("mergedPool"))
        XCTAssertTrue(stageNames.contains("postRanked"))
        XCTAssertTrue(stageNames.contains("casingResolved"))
        XCTAssertTrue(stageNames.contains("final"))

        // Cross-script ambiguous query must invoke Stage-2 Rescorer and record the `rescored` stage.
        let (_, _, ambigTrace) = neural.decodeWithTrace(
            rawCode: "done",
            context: TypingContext(precedingText: "任务已经"),
            limit: 5
        )
        XCTAssertTrue(ambigTrace.stages.map(\.stage).contains("rescored"))

        let analysis = trace.analyze(expected: "用 vLLM 部署替代 TensorRT")
        XCTAssertEqual(analysis.outcome, "top1_exact")
        XCTAssertTrue(analysis.inRescorerBudgetExact)

        // Explicit all-uppercase Shift inputs (including OOV acronyms colliding with valid Shuangpin)
        // must hit the fast path verbatim as Top-1, and mixed Shift-uppercase clauses must stay protected.
        let cnCtx = TypingContext(precedingText: "遇到个很奇怪的问题")
        for upper in ["JIUI", "JG", "JI", "JIU", "WO", "ZH", "API", "P1", "FOO_BAR"] {
            let upperCands = neural.decode(rawCode: upper, context: cnCtx, limit: 5)
            XCTAssertEqual(upperCands.first?.text, upper, "Expected all-uppercase '\(upper)' as Top-1")
        }
        XCTAssertEqual(
            neural.decode(rawCode: "woysJG", context: TypingContext(), limit: 5).first?.text,
            "我用 JG"
        )
        XCTAssertEqual(
            neural.decode(rawCode: "woysJIUI", context: TypingContext(), limit: 5).first?.text,
            "我用 JIUI"
        )
    }

    func testExplicitShiftUppercaseFastPathPreeditAndMixedProtection() throws {
        // 1. Predicate invariants
        XCTAssertTrue(InputTokenRules.isExplicitAllUppercaseAscii("J"))
        XCTAssertTrue(InputTokenRules.isExplicitAllUppercaseAscii("JIUI"))
        XCTAssertTrue(InputTokenRules.isExplicitAllUppercaseAscii("JG"))
        XCTAssertTrue(InputTokenRules.isExplicitAllUppercaseAscii("P1"))
        XCTAssertTrue(InputTokenRules.isExplicitAllUppercaseAscii("FOO_BAR"))
        XCTAssertFalse(InputTokenRules.isExplicitAllUppercaseAscii(""))
        XCTAssertFalse(InputTokenRules.isExplicitAllUppercaseAscii("123"))
        XCTAssertFalse(InputTokenRules.isExplicitAllUppercaseAscii("jiui"))
        XCTAssertFalse(InputTokenRules.isExplicitAllUppercaseAscii("Jiui"))
        XCTAssertFalse(InputTokenRules.isExplicitAllUppercaseAscii("woysJG"))

        XCTAssertTrue(InputTokenRules.hasExplicitMultiUpperRun("JG"))
        XCTAssertTrue(InputTokenRules.hasExplicitMultiUpperRun("woysJG"))
        XCTAssertTrue(InputTokenRules.hasExplicitMultiUpperRun("ysSwiftUIxpjpmm"))
        XCTAssertFalse(InputTokenRules.hasExplicitMultiUpperRun("Jiui"))
        XCTAssertFalse(InputTokenRules.hasExplicitMultiUpperRun("hvcw"))

        XCTAssertTrue(InputTokenRules.isExplicitShiftEnglishToken("JIUI", in: "JIUI"))
        XCTAssertFalse(InputTokenRules.isExplicitShiftEnglishToken("JIU", in: "JIUI"))
        XCTAssertTrue(InputTokenRules.isExplicitShiftEnglishToken("JG", in: "woysJG"))
        XCTAssertTrue(InputTokenRules.isExplicitShiftEnglishToken("JIUI", in: "woysJIUI"))
        XCTAssertTrue(InputTokenRules.isExplicitShiftEnglishToken("SwiftUI", in: "ysSwiftUIxpjpmm"))
        XCTAssertFalse(InputTokenRules.isExplicitShiftEnglishToken("CW", in: "hvcw"))

        // 2. LexiconFallbackDecoder / LexiconEngine all-uppercase fast path
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.addChineseEntry(spCode: "jiui", text: "即使", weight: 5_000_000)
        lex.addChineseEntry(spCode: "wo", text: "我", weight: 10_000_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lex)
        XCTAssertEqual(engine.decode(rawCode: "JIUI", context: TypingContext(precedingText: "题"), limit: 5).map(\.text), ["JIUI"])
        XCTAssertEqual(engine.decode(rawCode: "JG", context: TypingContext(), limit: 5).map(\.text), ["JG"])
        XCTAssertEqual(engine.decode(rawCode: "WO", context: TypingContext(precedingText: "题"), limit: 5).map(\.text), ["WO"])
        // Lowercase continues to decode Chinese normally
        XCTAssertEqual(engine.decode(rawCode: "jiui", context: TypingContext(precedingText: "题"), limit: 5).first?.text, "即使")

        // 3. PreeditFormatter keeps all-uppercase and contiguous uppercase runs unbroken even with nil candidate
        XCTAssertEqual(PreeditFormatter.format(rawCode: "JIUI", candidate: nil), "JIUI")
        XCTAssertEqual(PreeditFormatter.format(rawCode: "woysJIUI", candidate: nil), "wo'ys'JIUI")
        XCTAssertEqual(PreeditFormatter.format(rawCode: "woysJG", candidate: nil), "wo'ys'JG")

        // 4. CompositionSession never pollutes lowercase UserMemory when committing verbatim all-uppercase Shift inputs
        var session = CompositionSession()
        for ch in "JIUI" { session.append(ch) }
        let jiuiCand = Candidate(
            text: "JIUI",
            rawCode: "JIUI",
            score: 10.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "JIUI", text: "JIUI", isEnglish: true)],
            consumedCodeLength: 4
        )
        if case .committed(let commit) = session.select(candidate: jiuiCand) {
            XCTAssertEqual(commit.text, "JIUI")
            XCTAssertTrue(commit.learnedSelections.isEmpty, "Verbatim all-uppercase Shift commit must not pollute lowercase UserMemory")
        } else {
            XCTFail("Expected full-span commit for JIUI")
        }

        // 5. RescorerBatchSelector preserves confident Shift-uppercase mixed Top-1 without typo-rescue or pure-CN injection
        let memSnap = UserMemory().snapshot()
        let topMixed = NeuralEngine.FsaCandidate(
            text: "我用 JG",
            decoderScore: 0.85,
            lexScore: 0.0,
            hasEn: true,
            nSwitches: 1,
            nSpaces: 1,
            cnRatio: 0.4,
            consumedCodeLength: 6
        )
        let runnerMixed = NeuralEngine.FsaCandidate(
            text: "我拥 JG",
            decoderScore: -7.16,
            lexScore: 0.0,
            hasEn: true,
            nSwitches: 1,
            nSpaces: 1,
            cnRatio: 0.4,
            consumedCodeLength: 6
        )
        let fuzzyCn = Candidate(
            text: "我勇敢",
            rawCode: "woysJG",
            score: 5.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: "woysJG", text: "我勇敢", isEnglish: false)],
            consumedCodeLength: 6,
            fuzzyPenalty: -1.5
        )
        let collected = CandidatePoolBuilder.collect(
            rawBeamCands: [topMixed, runnerMixed],
            fallbackFullSpan: [fuzzyCn],
            rawCode: "woysJG",
            rawLower: "woysjg",
            context: TypingContext(),
            memSnap: memSnap,
            formatter: MixedTextFormatter(),
            resolveCasing: { text, _ in text },
            isMalformedEn: { _ in false },
            hasUnknownEn: { _ in false },
            alignWithLattice: { _ in nil }
        )
        let selection = RescorerBatchSelector.select(
            proposals: collected,
            budget: 8,
            rawCode: "woysJG",
            rawLower: "woysjg",
            context: TypingContext(),
            memSnap: memSnap,
            fallbackTopIsFuzzy: true,
            allowRescorer: true
        )
        XCTAssertFalse(selection.enableTypoRescue)
        let selectedTexts = selection.selectedIndices.map { collected[$0].text }
        XCTAssertEqual(selectedTexts.first, "我用 JG")
        XCTAssertFalse(selectedTexts.contains("我勇敢"))

        // 6. R2 Language Gate exempts explicit Shift-uppercase candidates
        XCTAssertTrue(CandidateRanker.hasExplicitEnEvidence(
            proposal: collected[0],
            isKnownCleanEn: true,
            rawHasExplicitShift: true,
            appPrior: .balanced,
            precedingEndsWithCJK: true,
            s1Gap: -5.0
        ))
    }
}
