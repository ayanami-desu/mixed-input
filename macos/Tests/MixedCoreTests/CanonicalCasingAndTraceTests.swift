import XCTest
@testable import MixedCore

final class CanonicalCasingAndTraceTests: XCTestCase {
    func testCanonicalCasingResolverPriorityHierarchy() throws {
        guard let mmap = LiveNeuralTestFixtures.shared.mmapLexicon else {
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

    func testCandidatePoolBuilderTwoPhaseInvokesResolveCasingOncePerUniqueEnglishKey() {
        let rawCode = "uisejg"
        let mem = UserMemory()
        mem.recordSelection(rawCode: rawCode, selectedText: "UI 设计稿更新了")
        mem.recordSelection(rawCode: rawCode, selectedText: "纯中文记忆")
        let memSnap = mem.snapshot()

        let rawBeamCands: [NeuralEngine.FsaCandidate] = [
            makeFsaCandidate(text: "UI设计稿更新了", score: -1.2, lexScore: 0.3, hasEn: true, consumed: 14, isUserHotword: true),
            makeFsaCandidate(text: "UI 设计稿更新了", score: -0.9, lexScore: 0.7, hasEn: true, consumed: 14, isExactUserHotword: true, isWorkspaceSafe: true),
            makeFsaCandidate(text: "ui设计稿更新了", score: -2.0, lexScore: 0.1, hasEn: true, consumed: 14, nEdits: 1),
            makeFsaCandidate(text: "用 VLLM 部署", score: -0.4, lexScore: 0.5, hasEn: true, consumed: 14),
            makeFsaCandidate(text: "用 vllm 部署", score: -1.1, lexScore: 0.2, hasEn: true, consumed: 14),
            makeFsaCandidate(text: "纯中文候选", score: 0.5, lexScore: 0.4, hasEn: false, consumed: 14),
        ]

        let fallbackFullSpan: [Candidate] = [
            Candidate(
                text: "ui 设计稿更新了",
                rawCode: rawCode,
                score: -6.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: "ui 设计稿更新了", isEnglish: true, isUserHotword: true)],
                consumedCodeLength: 14
            ),
            Candidate(
                text: "用 vLLM 部署",
                rawCode: rawCode,
                score: -5.5,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: "用 vLLM 部署", isEnglish: true)],
                consumedCodeLength: 14
            ),
            Candidate(
                text: "docker logs",
                rawCode: rawCode,
                score: -7.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: "docker logs", isEnglish: true)],
                consumedCodeLength: 14
            ),
            Candidate(
                text: "纯中文候选",
                rawCode: rawCode,
                score: -4.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: "纯中文候选", isEnglish: false)],
                consumedCodeLength: 14
            ),
        ]

        var resolvedInputs: [String] = []
        let proposals = CandidatePoolBuilder.collect(
            rawBeamCands: rawBeamCands,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: rawCode,
            rawLower: rawCode,
            context: TypingContext(),
            memSnap: memSnap,
            formatter: MixedTextFormatter(),
            resolveCasing: { text, _ in
                resolvedInputs.append(text)
                return text.replacingOccurrences(of: "VLLM", with: "vLLM")
            },
            isMalformedEn: { _ in false },
            hasUnknownEn: { _ in false },
            alignWithLattice: { text in text == "docker logs" ? (-3.2, 0.4) : nil }
        )

        // Strictly 1 resolveCasing call per unique English-containing semantic key (0 for pure-Chinese).
        XCTAssertEqual(resolvedInputs.count, 3)
        XCTAssertEqual(Set(resolvedInputs.map { $0.lowercased() }), Set(["ui 设计稿更新了", "用 vllm 部署", "docker logs"]))

        XCTAssertEqual(proposals.count, 5)

        let ui = try! XCTUnwrap(proposals.first(where: { $0.key == "ui 设计稿更新了" }))
        XCTAssertEqual(ui.text, "UI 设计稿更新了")
        XCTAssertEqual(ui.s1 ?? -99, -0.9, accuracy: 1e-9)
        XCTAssertEqual(ui.beamLexScore, 0.7, accuracy: 1e-9)
        XCTAssertEqual(ui.edits, 0)
        XCTAssertEqual(ui.latticeRank, 0)
        XCTAssertTrue(ui.origin.contains([.beam, .fuzzy, .lexicon, .hotword, .memory]))
        XCTAssertTrue(ui.user.isUserHotword)
        XCTAssertTrue(ui.user.isExactUserHotword)
        XCTAssertTrue(ui.user.isWorkspaceSafe)
        XCTAssertEqual(ui.user.freqCount, 1)

        let vllm = try! XCTUnwrap(proposals.first(where: { $0.key == "用 vllm 部署" }))
        XCTAssertEqual(vllm.text, "用 vLLM 部署")
        XCTAssertEqual(vllm.s1 ?? -99, -0.4, accuracy: 1e-9)
        XCTAssertTrue(vllm.origin.contains([.beam, .lexicon]))

        let docker = try! XCTUnwrap(proposals.first(where: { $0.key == "docker logs" }))
        XCTAssertEqual(docker.text, "docker logs")
        XCTAssertEqual(docker.s1 ?? -99, -3.2, accuracy: 1e-9)
        XCTAssertEqual(docker.beamLexScore, 0.4, accuracy: 1e-9)
    }

    func testResolveContextMatchesStaticResolverAcrossPrioritiesAndReusesCaches() throws {
        let dir = try makeTempDir("casing-ctx")
        let dict8105 = dir.appendingPathComponent("8105.dict.yaml")
        try """
        ---
        name: 8105
        ...
        用\tyong\t5000000
        和\the\t5000000
        看\tkan\t5000000
        """.write(to: dict8105, atomically: true, encoding: .utf8)

        let enDict = dir.appendingPathComponent("en.dict.yaml")
        try """
        ---
        name: en
        ...
        PyTorch\tpytorch\t12000
        vLLM\tvllm\t12000
        Docker\tdocker\t12000
        logs\tlogs\t5000
        payload\tpayload\t5000
        API\tapi\t12000
        """.write(to: enDict, atomically: true, encoding: .utf8)

        let outBin = dir.appendingPathComponent("lexicon.bin")
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = [
            "python3", "-m", "mixed_ml.lexicon_compiler",
            "--binary-output", outBin.path,
            "--scheme", repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json").path,
            "--rime-dict", dict8105.path,
            "--rime-en-dict", enDict.path,
            "--en-dict", repoRootURL().appendingPathComponent("config/en_dicts/tech_supplement.txt").path,
            "--hotwords", repoRootURL().appendingPathComponent("config/user_hotwords.example.yaml").path,
        ]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = repoRootURL().appendingPathComponent("ml/src").path
        proc.environment = env
        let pipe = Pipe()
        proc.standardError = pipe
        try proc.run()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0, let mmap = MmapLexicon(url: outBin) else {
            let err = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            XCTFail("Failed to compile synthetic MmapLexicon: \(err)")
            return
        }

        let lex = LexiconStore()
        lex.loadHotwords([UserHotword(canonical: "KV-Cache", aliases: ["kv-cache"], weight: 220)])
        lex.setWorkspaceSafeOverlay(["mycustomsymbol": "MyCustomSymbol"])

        let mem = UserMemory()
        mem.recordSelection(rawCode: "api", selectedText: "Api")
        mem.recordSelection(rawCode: "api", selectedText: "api")
        mem.recordSelection(rawCode: "api", selectedText: "api")
        let memSnap = mem.snapshot()

        // Reuse one ResolveContext across multiple candidates for the same rawCode (exercises memory table & mmapTokenCache).
        let mixedRaw = "ysvllmhepytorch"
        let mixedCtx = CanonicalCasingResolver.ResolveContext(
            rawCode: mixedRaw,
            rawLower: mixedRaw,
            lexicon: lex,
            mmapLexicon: mmap,
            userMemory: memSnap
        )
        let mixedCandidates = [
            "用 VLLM 和 Pytorch",
            "用 vllm 和 PYTORCH",
            "看看 docker logs 和 docker",
            "看看 DOCKER 和 unknownoovtok",
            "清理 kv-cache 和 mycustomsymbol",
            "检查 GitHub.com 和 lexicon.SQLite",
            "Payload",
            "纯中文无英文",
        ]
        for cand in mixedCandidates {
            let ctxOut = mixedCtx.resolve(text: cand)
            let staticOut = CanonicalCasingResolver.resolve(
                text: cand,
                rawCode: mixedRaw,
                lexicon: lex,
                mmapLexicon: mmap,
                userMemory: memSnap
            )
            XCTAssertEqual(ctxOut, staticOut, "ResolveContext diverged from static resolve for '\(cand)'")
        }
        XCTAssertEqual(mixedCtx.resolve(text: "用 VLLM 和 Pytorch"), "用 vLLM 和 PyTorch")
        XCTAssertEqual(mixedCtx.resolve(text: "看看 docker logs"), "看看 docker logs")
        XCTAssertEqual(mixedCtx.resolve(text: "清理 kv-cache 和 mycustomsymbol"), "清理 KV-Cache 和 MyCustomSymbol")
        XCTAssertEqual(mixedCtx.resolve(text: "检查 GitHub.com 和 lexicon.SQLite"), "检查 github.com 和 lexicon.sqlite")
        XCTAssertEqual(mixedCtx.resolve(text: "Payload"), "payload")

        // Priority 2 (highest-count UserMemory) vs Priority 1 (explicit Shift).
        let apiLowerCtx = CanonicalCasingResolver.ResolveContext(
            rawCode: "api",
            lexicon: lex,
            mmapLexicon: mmap,
            userMemory: memSnap
        )
        XCTAssertEqual(apiLowerCtx.resolve(text: "API"), "api")
        XCTAssertEqual(apiLowerCtx.resolve(text: "Api"), "api")

        let apiShiftCtx = CanonicalCasingResolver.ResolveContext(
            rawCode: "API",
            lexicon: lex,
            mmapLexicon: mmap,
            userMemory: memSnap
        )
        XCTAssertEqual(apiShiftCtx.resolve(text: "api"), "API")
    }

    func testRescorerBatchSelectorExposesEffectiveBudgetForShortAndLongClauses() {
        let memSnap = UserMemory().snapshot()
        let shortCode = "ysvllmbuuu" // 10 chars < 16
        let longCode = "ysvllmbuuutiddtensorrt" // 22 chars >= 16

        let makeProposals: (String) -> [PooledCandidate] = { code in
            let beams = (0..<10).map { i in
                self.makeFsaCandidate(
                    text: "候选\(i)",
                    score: -Double(i) * 0.5,
                    lexScore: 0.0,
                    hasEn: false,
                    consumed: code.count
                )
            }
            return CandidatePoolBuilder.collect(
                rawBeamCands: beams,
                fallbackFullSpan: [],
                rawCode: code,
                rawLower: code.lowercased(),
                context: TypingContext(),
                memSnap: memSnap,
                formatter: MixedTextFormatter(),
                resolveCasing: { text, _ in text },
                isMalformedEn: { _ in false },
                hasUnknownEn: { _ in false },
                alignWithLattice: { _ in nil }
            )
        }

        let shortProposals = makeProposals(shortCode)
        let shortSelection = RescorerBatchSelector.select(
            proposals: shortProposals,
            budget: 8,
            rawCode: shortCode,
            rawLower: shortCode,
            context: TypingContext(),
            memSnap: memSnap,
            fallbackTopIsFuzzy: false,
            allowRescorer: true
        )
        XCTAssertEqual(shortSelection.effectiveBudget, 8)
        XCTAssertEqual(shortSelection.selectedIndices.count, 8)

        let longProposals = makeProposals(longCode)
        let longSelection = RescorerBatchSelector.select(
            proposals: longProposals,
            budget: 8,
            rawCode: longCode,
            rawLower: longCode,
            context: TypingContext(),
            memSnap: memSnap,
            fallbackTopIsFuzzy: false,
            allowRescorer: true
        )
        XCTAssertEqual(longSelection.effectiveBudget, 6)
        XCTAssertEqual(longSelection.selectedIndices.count, 6)

        let emptySelection = RescorerBatchSelector.select(
            proposals: [],
            budget: 8,
            rawCode: longCode,
            rawLower: longCode,
            context: TypingContext(),
            memSnap: memSnap,
            fallbackTopIsFuzzy: false,
            allowRescorer: true
        )
        XCTAssertEqual(emptySelection.effectiveBudget, 0)
        XCTAssertTrue(emptySelection.selectedIndices.isEmpty)
    }

    func testDecodeTraceLongClauseTailBudgetExclusionAndDroppedAtMergeBudget() {
        let target = "目标长句候选"
        var trace = DecodeTrace(
            rawCode: "ysvllmbuuutiddtensorrt",
            precedingContext: "",
            rescorerBudget: 6,
            rescorerRan: true,
            skippedEarlyExit: false
        )
        let sanitized = (0..<6).map { i in
            StageCandidateSnapshot(text: "选中\(i)", score: -Double(i), source: "neuralDecoder")
        } + [
            StageCandidateSnapshot(text: target, score: -6.5, source: "neuralDecoder"),
            StageCandidateSnapshot(text: "尾部7", score: -7.0, source: "neuralDecoder"),
        ]
        let mergedPool = (0..<6).map { i in
            StageCandidateSnapshot(text: "选中\(i)", score: -Double(i), source: "selected")
        } + [
            StageCandidateSnapshot(text: target, score: -6.5, source: "tail"),
            StageCandidateSnapshot(text: "尾部7", score: -7.0, source: "tail"),
        ]
        trace.record(stage: "sanitized", candidates: sanitized)
        trace.record(stage: "mergedPool", candidates: mergedPool)
        trace.record(stage: "final", candidates: [
            StageCandidateSnapshot(text: "选中0", score: -0.1, source: "neuralRescorer")
        ])

        let analysis = trace.analyze(expected: target)
        XCTAssertFalse(analysis.inRescorerBudgetExact)
        XCTAssertFalse(analysis.inRescorerBudgetCI)
        XCTAssertEqual(analysis.outcome, "dropped_at_merge_budget")

        // Even if a trace carries a larger nominal rescorerBudget (e.g. legacy 8) or fewer selected candidates,
        // a candidate tagged `source == "tail"` must never be counted as inside rescorer budget.
        var tailWithinNominalBudget = DecodeTrace(
            rawCode: "ysvllmbuuutiddtensorrt",
            precedingContext: "",
            rescorerBudget: 8,
            rescorerRan: true,
            skippedEarlyExit: false
        )
        tailWithinNominalBudget.record(stage: "sanitized", candidates: sanitized)
        tailWithinNominalBudget.record(stage: "mergedPool", candidates: mergedPool)
        tailWithinNominalBudget.record(stage: "final", candidates: [
            StageCandidateSnapshot(text: "选中0", score: -0.1, source: "neuralRescorer")
        ])
        let legacyBudgetAnalysis = tailWithinNominalBudget.analyze(expected: target)
        XCTAssertFalse(legacyBudgetAnalysis.inRescorerBudgetExact)
        XCTAssertFalse(legacyBudgetAnalysis.inRescorerBudgetCI)
        XCTAssertEqual(legacyBudgetAnalysis.outcome, "dropped_at_merge_budget")
    }

    func testDecodeTraceDistinguishesEarlyExitRescorerNotRunAndDemotedAfterRescorer() throws {
        let target = "目标候选"
        let makeBaseTrace: (Bool, Bool, Bool) -> DecodeTrace = { rescorerRan, skippedEarlyExit, recordRescored in
            var tr = DecodeTrace(
                rawCode: "mubnhzxr",
                precedingContext: "",
                rescorerBudget: 8,
                rescorerRan: rescorerRan,
                skippedEarlyExit: skippedEarlyExit
            )
            tr.record(stage: "sanitized", candidates: [
                StageCandidateSnapshot(text: "冠军候选", score: 0.0, source: "neuralDecoder"),
                StageCandidateSnapshot(text: target, score: -4.0, source: "neuralDecoder"),
            ])
            tr.record(stage: "mergedPool", candidates: [
                StageCandidateSnapshot(text: "冠军候选", score: 0.0, source: "selected"),
                StageCandidateSnapshot(text: target, score: -4.0, source: "selected"),
            ])
            if recordRescored {
                tr.record(stage: "rescored", candidates: [
                    StageCandidateSnapshot(text: "冠军候选", score: 0.0, source: "neuralRescorer", rescorerScore: -1.0),
                    StageCandidateSnapshot(text: target, score: -4.0, source: "neuralRescorer", rescorerScore: -5.0),
                ])
            }
            tr.record(stage: "final", candidates: [
                StageCandidateSnapshot(text: "冠军候选", score: 0.0, source: "neuralDecoder")
            ])
            return tr
        }

        // 1. Early-Exit skipped Stage-2 rescorer while target was inside budget and absent from final.
        let earlyExitAnalysis = makeBaseTrace(false, true, false).analyze(expected: target)
        XCTAssertTrue(earlyExitAnalysis.inRescorerBudgetExact)
        XCTAssertTrue(earlyExitAnalysis.inRescorerBudgetCI)
        XCTAssertEqual(earlyExitAnalysis.outcome, "early_exit_missed")

        // 2. Stage-2 rescorer did not run and was not skipped by Early-Exit.
        let notRunAnalysis = makeBaseTrace(false, false, false).analyze(expected: target)
        XCTAssertTrue(notRunAnalysis.inRescorerBudgetCI)
        XCTAssertEqual(notRunAnalysis.outcome, "rescorer_not_run")

        // 3. Stage-2 rescorer actually ran and target was demoted out of final.
        let demotedAnalysis = makeBaseTrace(true, false, true).analyze(expected: target)
        XCTAssertTrue(demotedAnalysis.inRescorerBudgetCI)
        XCTAssertEqual(demotedAnalysis.outcome, "demoted_after_rescorer")

        // 4. Backward-compatible decoding of legacy DecodeTrace JSON missing `rescorerRan` and `skippedEarlyExit`.
        let legacyJSON = """
        {
          "rawCode": "mubnhzxr",
          "precedingContext": "",
          "rescorerBudget": 8,
          "stages": [
            {
              "stage": "sanitized",
              "totalCount": 2,
              "candidates": [
                {"text": "冠军候选", "score": 0.0, "source": "neuralDecoder", "nEdits": 0},
                {"text": "目标候选", "score": -4.0, "source": "neuralDecoder", "nEdits": 0}
              ]
            },
            {
              "stage": "mergedPool",
              "totalCount": 2,
              "candidates": [
                {"text": "冠军候选", "score": 0.0, "source": "selected", "nEdits": 0},
                {"text": "目标候选", "score": -4.0, "source": "selected", "nEdits": 0}
              ]
            },
            {
              "stage": "rescored",
              "totalCount": 2,
              "candidates": [
                {"text": "冠军候选", "score": 0.0, "source": "neuralRescorer", "nEdits": 0, "rescorerScore": -1.0},
                {"text": "目标候选", "score": -4.0, "source": "neuralRescorer", "nEdits": 0, "rescorerScore": -5.0}
              ]
            },
            {
              "stage": "final",
              "totalCount": 1,
              "candidates": [
                {"text": "冠军候选", "score": 0.0, "source": "neuralRescorer", "nEdits": 0}
              ]
            }
          ]
        }
        """
        let decodedLegacy = try JSONDecoder().decode(DecodeTrace.self, from: Data(legacyJSON.utf8))
        XCTAssertFalse(decodedLegacy.rescorerRan)
        XCTAssertFalse(decodedLegacy.skippedEarlyExit)
        // Legacy trace with a recorded `rescored` stage continues to classify as `demoted_after_rescorer`.
        XCTAssertEqual(decodedLegacy.analyze(expected: target).outcome, "demoted_after_rescorer")
    }
}
