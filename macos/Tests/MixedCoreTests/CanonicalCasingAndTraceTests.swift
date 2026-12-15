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

        // Must preserve contextual TitleCase on common words/names inside CJK sentences
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "打开 iPhone 上的 App Store", rawCode: "dakdiphoneuhdeappstore", lexicon: lex, mmapLexicon: mmap),
            "打开 iPhone 上的 App Store"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "包括 Mac 电脑和 Windows 电脑", rawCode: "bckomacdmncwindowsdmnc", lexicon: lex, mmapLexicon: mmap),
            "包括 Mac 电脑和 Windows 电脑"
        )
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "直接用 Claude Code", rawCode: "vijpysclaudecode", lexicon: lex, mmapLexicon: mmap),
            "直接用 Claude Code"
        )
    }

    func testLiveNeuralEngineDecodeWithTraceAndCanonicalCasing() throws {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL) else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.setPhoneticMap(mmap.buildSingleCharPhoneticMap())
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        guard let neural = NeuralEngine(modelDirectory: modelsDir, fallback: fallback, userMemory: mem, strictAssets: true) else {
            XCTFail("Failed to instantiate live NeuralEngine")
            return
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
        XCTAssertTrue(stageNames.contains("rescored"))
        XCTAssertTrue(stageNames.contains("postRanked"))
        XCTAssertTrue(stageNames.contains("casingResolved"))
        XCTAssertTrue(stageNames.contains("final"))

        let analysis = trace.analyze(expected: "用 vLLM 部署替代 TensorRT")
        XCTAssertEqual(analysis.outcome, "top1_exact")
        XCTAssertTrue(analysis.inRescorerBudgetExact)
    }
}
