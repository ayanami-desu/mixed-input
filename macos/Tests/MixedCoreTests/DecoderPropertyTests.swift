import Foundation
import XCTest
@testable import MixedCore

/// Property-based and invariant regression tests for the decoding, ranking, and lattice engine.
final class DecoderPropertyTests: XCTestCase {
    // MARK: - Prop 1: Workspace Tier-2 Collision Guard & Canonical Casing Preservation
    // Guards against: lowercase 2-4 char tokens hijacking Chinese syllables or downgrading proper nouns (`PyTorch` -> `pytorch`).

    func testProp01_WorkspaceTier2CollisionAndCanonicalCasing() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lowerLetters = Array("abcdefghijklmnopqrstuvwxyz")
        let upperLetters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        // Exhaustive over ALL 676 2-letter lowercase AND ALL 676 2-letter uppercase tokens:
        // NO 2-letter pure-letter token may EVER enter Tier-1.
        for a in lowerLetters {
            for b in lowerLetters {
                let token = String([a, b])
                XCTAssertNotEqual(
                    WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                    .tier1Safe,
                    "2-letter lowercase token '\(token)' must never be promoted to Tier-1"
                )
            }
        }
        for a in upperLetters {
            for b in upperLetters {
                let token = String([a, b])
                XCTAssertNotEqual(
                    WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                    .tier1Safe,
                    "2-letter uppercase token '\(token)' must never be promoted to Tier-1 (lookup is case-insensitive)"
                )
            }
        }

        // All 3-4 char lowercase pure-letter words must never enter Tier-1.
        let shortLowerSamples = [
            "api", "log", "key", "bug", "git", "sql", "cpu", "gpu", "llm", "rag",
            "http", "json", "yaml", "code", "data", "make", "push", "pull", "sync",
            "time", "node", "rust", "java", "bash", "curl", "grep", "diff", "ping",
        ]
        for token in shortLowerSamples {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                .tier2Colliding,
                "Short lowercase token '\(token)' must stay in Tier-2"
            )
        }

        // Secrets and high-entropy hex strings must always be ignored.
        let secretSamples = [
            "sk-1234567890abcdef1234",
            "sk-proj-abc123def456ghi789",
            "ghp_0123456789abcdefABCD1234",
            "gho_secretTokenValue987654",
            "AIzaSyD1234567890abcdef12345",
            "deadbeef0123456789abcdef0123",
            "0123456789abcdef01234567",
        ]
        for secret in secretSamples {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(secret, scheme: scheme),
                .ignored,
                "Secret-like token '\(secret)' must always be ignored"
            )
        }

        // Canonical proper-noun casing must be preserved across both persistent and transient Tier-1 overlays.
        let properNouns = [
            "PyTorch", "FastAPI", "SwiftUI", "GraphQL", "TypeScript",
            "TensorRT", "WebRTC", "MetalKit", "Kubernetes", "PostgreSQL",
        ]
        let lexicon = LexiconStore()
        for pn in properNouns {
            lexicon.addEnglishEntry(key: pn.lowercased(), canonical: pn, weight: 12_000, isProperNoun: true)
        }
        lexicon.loadWorkspaceIdentifiers(properNouns.map { $0.lowercased() }, scheme: scheme, enforceCollisionTiering: true)
        for pn in properNouns {
            XCTAssertEqual(
                lexicon.lookupEnglish(key: pn.lowercased(), limit: 1).first?.text,
                pn,
                "Lowercase workspace token must not downgrade canonical casing of '\(pn)'"
            )
        }
        var overlay: [String: String] = [:]
        for pn in properNouns { overlay[pn.lowercased()] = pn.lowercased() }
        lexicon.setWorkspaceTier1Overlay(overlay)
        for pn in properNouns {
            XCTAssertEqual(
                lexicon.lookupEnglish(key: pn.lowercased(), limit: 1).first?.text,
                pn,
                "Transient Tier-1 overlay must not downgrade canonical casing of '\(pn)'"
            )
        }
    }

    // MARK: - Prop 2: RimeGramLM Encoding Injectivity & Zero-Centered Scoring Safety
    // Guards against: broken compact encoding, positive-LM over-segmentation, and uncentered CN-hijack drift.

    func testProp02_RimeGramEncodingInjectivityAndCalibration() throws {
        let samples = [
            "$", "a", "ab", "中", "文", "中文", "什么", "什么样", "什么样子",
            "量化", "权重", "只留", "直流", "推", "到", "倒", "吧", "把",
            "前端", "后端", "代码", "测试", "部署", "服务", "网关", "模型",
        ]
        var seenEncodings: [Data: String] = [:]
        for s in samples {
            let encoded = Data(RimeGramLM.encode(string: s))
            XCTAssertFalse(encoded.isEmpty, "Encoding for '\(s)' must not be empty")
            if let existing = seenEncodings[encoded] {
                XCTFail("Encoding collision between '\(existing)' and '\(s)'")
            }
            seenEncodings[encoded] = s
        }

        // If local bgw/bgc .gram is installed, verify calibrated zero-centered transition behavior.
        guard let gramURL = SettingsStore.gramModelURL,
              let lm = RimeGramLM(url: gramURL) else {
            return
        }
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        // Multi-char word must not be over-segmented into single chars even with active RimeGramLM.
        lexicon.addChineseEntry(spCode: "llhx", text: "量化", weight: 50_000)
        lexicon.addChineseEntry(spCode: "qrvs", text: "权重", weight: 50_000)
        lexicon.addChineseEntry(spCode: "ll", text: "量", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "hx", text: "花", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "qr", text: "圈", weight: 2_000_000)
        lexicon.addChineseEntry(spCode: "vs", text: "中", weight: 8_000_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon, gramLM: lm)
        let cands = decoder.decode(rawCode: "llhxqrvs", topK: 5)
        XCTAssertEqual(cands.first?.text, "量化权重")
    }

    // MARK: - Prop 3: Generic 2-Letter English Continuity Must Never Hijack Chinese
    // Guards against: `enContinuityBonus` turning `和`/`从`/`头` into `he`/`CS`/`to` beside English tokens.

    func testProp03_TwoLetterEnglishContinuityNeverHijacksChinese() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        let pairs: [(code: String, cn: String, en: String)] = [
            ("he", "和", "he"),
            ("cs", "从", "cs"),
            ("tz", "头", "to"),
            ("yb", "因", "in"),
            ("ma", "吗", "ma"),
        ]
        for p in pairs {
            lexicon.addChineseEntry(spCode: p.code, text: p.cn, weight: 8_000_000)
            lexicon.addEnglishEntry(key: p.code, canonical: p.en, weight: 5_000)
        }
        let anchors = [("docker", "Docker"), ("redis", "Redis"), ("kafka", "Kafka"), ("swiftui", "SwiftUI")]
        for (k, v) in anchors {
            lexicon.addEnglishEntry(key: k, canonical: v, weight: 60_000, isProperNoun: true)
        }
        lexicon.addEnglishEntry(key: "code", canonical: "code", weight: 20_000)
        lexicon.addEnglishEntry(key: "review", canonical: "review", weight: 20_000)
        lexicon.addEnglishEntry(key: "dark", canonical: "dark", weight: 20_000)
        lexicon.addEnglishEntry(key: "mode", canonical: "mode", weight: 20_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)

        // `<Anchor> + <2-letter CN> + <Anchor>` must keep Chinese conjunction/preposition in balanced context.
        for p in pairs {
            let raw = "docker\(p.code)redis"
            let top = decoder.decode(rawCode: raw, context: TypingContext(appPrior: .balanced), topK: 5).first?.text
            XCTAssertEqual(top, "Docker \(p.cn) Redis", "Generic 2-letter English '\(p.en)' hijacked Chinese '\(p.cn)' in '\(raw)'")
        }

        // Adjacent 3+ letter English tokens stay properly separated by a single space.
        XCTAssertEqual(decoder.decode(rawCode: "codereview", topK: 5).first?.text, "code review")
        XCTAssertEqual(decoder.decode(rawCode: "darkmode", topK: 5).first?.text, "dark mode")
    }

    // MARK: - Prop 4: Xiaohe + Digit Separation vs Atomic Tech Tokens
    // Guards against: `isCompactOOVTechToken` swallowing `vifh5` / `fh5` as a raw OOV token instead of `只放 5`.

    func testProp04_XiaohePlusDigitNeverSwallowedAsOOV() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        let cnPrefixes: [(code: String, text: String)] = [
            ("vi", "只"),
            ("fh", "放"),
            ("di", "第"),
            ("vifh", "只放"),
            ("yigf", "一根"),
        ]
        for item in cnPrefixes {
            lexicon.addChineseEntry(spCode: item.code, text: item.text, weight: 50_000)
        }
        lexicon.addEnglishEntry(key: "percent", canonical: "percent", weight: 15_000)
        lexicon.addEnglishEntry(key: "github", canonical: "github", weight: 50_000)
        lexicon.addEnglishEntry(key: "localhost", canonical: "localhost", weight: 50_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)

        for item in cnPrefixes {
            for digits in ["1", "5", "42", "2026"] {
                let raw = "\(item.code)\(digits)"
                let top = decoder.decode(rawCode: raw, topK: 5).first?.text
                XCTAssertEqual(top, "\(item.text) \(digits)", "Xiaohe+digit '\(raw)' must not be swallowed as OOV")
            }
        }

        // Genuine atomic tech tokens stay intact.
        for atomic in ["k8s", "OAuth2", "v2.0", "github.com", "localhost:8080"] {
            let top = decoder.decode(rawCode: atomic, topK: 5).first?.text
            XCTAssertEqual(top, atomic, "Atomic tech token '\(atomic)' must stay intact")
        }
    }

    // MARK: - Prop 5: Universal Trailing Incomplete Xiaohe Completion (ALL 26 Letters a-z / A-Z)
    // Guards against: `什么样 z` / `你 h` flashing on odd keystrokes, while protecting ALL uppercase letters,
    // tech extensions (`main.c`), and complete odd-length English words (`key`, `bug`, `debug`, `redis`).

    func testProp05_TrailingIncompleteXiaoheUniversalAll26Letters() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ufmeyh", text: "什么样", weight: 65_020)
        lexicon.addChineseEntry(spCode: "ufmeyhzi", text: "什么样子", weight: 100)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 505_814)
        lexicon.addChineseEntry(spCode: "bugo", text: "不过", weight: 501_600)
        lexicon.addChineseEntry(spCode: "geti", text: "个体", weight: 120_000)
        lexicon.addChineseEntry(spCode: "mapi", text: "马屁", weight: 80_000)

        // Seed at least one valid 2-letter Xiaohe character for EVERY one of the 26 initials a..z.
        let oneCharPerInitial: [(initial: Character, code: String, hanzi: String)] = [
            ("a", "aa", "啊"), ("b", "ba", "把"), ("c", "cs", "从"), ("d", "de", "的"),
            ("e", "ee", "嗯"), ("f", "fh", "放"), ("g", "ge", "个"), ("h", "ho", "或"),
            ("i", "ig", "成"), ("j", "jq", "就"), ("k", "kj", "看"), ("l", "ld", "来"),
            ("m", "ma", "吗"), ("n", "na", "那"), ("o", "oo", "哦"), ("p", "pk", "平"),
            ("q", "qk", "请"), ("r", "rf", "人"), ("s", "so", "所"), ("t", "ta", "他"),
            ("u", "ui", "是"), ("v", "ve", "这"), ("w", "wo", "我"), ("x", "xx", "下"),
            ("y", "yi", "一"), ("z", "zd", "在"),
        ]
        for entry in oneCharPerInitial {
            XCTAssertNotNil(scheme.decodeCode(entry.code), "Seed code '\(entry.code)' must be valid Xiaohe")
            lexicon.addChineseEntry(spCode: entry.code, text: entry.hanzi, weight: 5_000_000)
        }

        // Seed complete odd-length English words that share prefixes with high-weight Chinese phrases.
        let oddEnglishWords = ["key", "bug", "get", "set", "dev", "log", "run", "map", "debug", "redis", "token", "cache", "model"]
        for w in oddEnglishWords {
            lexicon.addEnglishEntry(key: w, canonical: w, weight: 5_000)
        }
        lexicon.addEnglishEntry(key: "main", canonical: "main", weight: 15_000)

        let decoder = MixedLatticeDecoder(scheme: scheme, lexicon: lexicon)

        // Universal property 5a: ALL 26 lowercase letters complete to Chinese and NEVER produce `什么样 <ch>`.
        for entry in oneCharPerInitial {
            let singleTop = decoder.decode(rawCode: String(entry.initial), topK: 5).first?.text
            XCTAssertEqual(
                singleTop,
                entry.hanzi,
                "Single lowercase Xiaohe initial '\(entry.initial)' must yield Chinese '\(entry.hanzi)'"
            )

            let trailCode = "ufmeyh\(entry.initial)"
            let trailCands = decoder.decode(rawCode: trailCode, topK: 5)
            XCTAssertFalse(
                trailCands.contains(where: { $0.text == "什么样 \(entry.initial)" }),
                "Trailing incomplete initial '\(entry.initial)' must never produce '什么样 \(entry.initial)'"
            )
            XCTAssertTrue(
                trailCands.first?.text.allSatisfy({ MixedTextFormatter.isCJK($0) }) == true,
                "Top-1 for '\(trailCode)' must be pure Chinese completion, got '\(trailCands.first?.text ?? "nil")'"
            )
        }
        // Multi-char prefix completion specifically wins for `ufmeyhz` -> `什么样子`.
        XCTAssertEqual(decoder.decode(rawCode: "ufmeyhz", topK: 5).first?.text, "什么样子")

        // Universal property 5b: ALL 26 uppercase letters stay English (never converted to Chinese).
        for upper in Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ") {
            XCTAssertEqual(decoder.decode(rawCode: String(upper), topK: 5).first?.text, String(upper))
            XCTAssertEqual(decoder.decode(rawCode: "ufmeyh\(upper)", topK: 5).first?.text, "什么样 \(upper)")
        }

        // Property 5c: Tech separators followed by a lowercase letter (`main.c`, `main_c`) stay ASCII.
        for sep in [".", ":", "_", "-"] {
            let code = "main\(sep)c"
            let top = decoder.decode(rawCode: code, topK: 5).first?.text ?? ""
            XCTAssertFalse(
                top.contains("从"),
                "Tech separator sequence '\(code)' must not convert trailing 'c' into Chinese, got '\(top)'"
            )
        }

        // Property 5d: Complete odd-length English words ALWAYS outrank incomplete Chinese prefix completions.
        for w in oddEnglishWords {
            let cands = decoder.decode(rawCode: w, topK: 5)
            XCTAssertEqual(cands.first?.text, w, "Complete odd-length English word '\(w)' must win Top-1")
        }
    }

    // MARK: - Prop 6: Candidate Richness & No Hard 10-Candidate Truncation
    // Guards against: `MixedEngine.decode` hard-capping candidates at 10 and narrow `lookupLimit` dropping 5th-ranked words like `只留`.

    func testProp06_CandidateRichnessAndNoHardTenCap() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()

        // Seed 50 distinct single characters under `yz` (mirroring real lexicon richness).
        let hanziPool = Array("有又由友游右优犹幽油尤忧悠诱幼哟佑邮黝呦酉铀釉柚疣攸铕宥侑囿蚴莜莸蝣鱿黝怞牗羑輶麀鼬魷鸺鲕哊姷庮梄湵")
        var uniqueChars: [Character] = []
        for ch in hanziPool where !uniqueChars.contains(ch) {
            uniqueChars.append(ch)
        }
        XCTAssertGreaterThanOrEqual(uniqueChars.count, 45)
        for (idx, ch) in uniqueChars.enumerated() {
            lexicon.addChineseEntry(spCode: "yz", text: String(ch), weight: 10_000_000 - idx * 100_000)
        }

        // Seed `vilq` with `只留` at rank #5 (must NOT be truncated out of multi-word lattice!).
        lexicon.addChineseEntry(spCode: "veyh", text: "这样", weight: 500_000)
        lexicon.addChineseEntry(spCode: "vilq", text: "直流", weight: 106_065)
        lexicon.addChineseEntry(spCode: "vilq", text: "滞留", weight: 46_180)
        lexicon.addChineseEntry(spCode: "vilq", text: "支流", weight: 37_250)
        lexicon.addChineseEntry(spCode: "vilq", text: "之流", weight: 25_355)
        lexicon.addChineseEntry(spCode: "vilq", text: "只留", weight: 23_855)

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon)

        // Property 6a: Requesting limit 45 returns 45 distinct candidates (never capped at 10!).
        for requestedLimit in [15, 30, 45] {
            let cands = engine.decode(rawCode: "yz", context: TypingContext(), limit: requestedLimit)
            XCTAssertEqual(cands.count, requestedLimit, "Expected \(requestedLimit) candidates for 'yz', got \(cands.count)")
            XCTAssertEqual(Set(cands.map(\.text)).count, cands.count, "Candidates must contain no duplicate texts")
        }

        // Property 6b: Determinism across repeated runs.
        let run1 = engine.decode(rawCode: "yz", context: TypingContext(), limit: 45).map(\.text)
        let run2 = engine.decode(rawCode: "yz", context: TypingContext(), limit: 45).map(\.text)
        XCTAssertEqual(run1, run2, "Engine decode order must be strictly deterministic")

        // Property 6c: Rank-5 sub-word (`只留`) must be reachable inside a multi-word sentence.
        let sentenceCands = engine.decode(rawCode: "veyhvilq", context: TypingContext(), limit: 30).map(\.text)
        XCTAssertTrue(
            sentenceCands.contains("这样只留"),
            "5th-ranked lexicon word '只留' must be reachable in multi-word decode of 'veyhvilq', got: \(sentenceCands)"
        )
    }

    // MARK: - Prop 9: CandidateReranker Determinism & Context Monotonicity
    // Guards against: hash-order tie nondeterminism and broken bidirectional / workspace Tier-2 reranking.

    func testProp09_DisambiguatorDeterminismAndContextMonotonicity() {
        let disambiguator = CandidateReranker(model: .default, gramLM: nil)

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
            score: -21.0,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "vege", text: "这个", isEnglish: false),
                DecodedSegment(rawSlice: "ui", text: "UI", isEnglish: true, isProperNoun: true),
                DecodedSegment(rawSlice: "zujm", text: "组件", isEnglish: false),
                DecodedSegment(rawSlice: "tdkale", text: "太卡了", isEnglish: false),
            ]
        )

        // Determinism across 20 runs with reversed input orders.
        let ctx = TypingContext(precedingText: "帮我优化前端页面，", appPrior: .balanced, workspaceTier2Tokens: ["ui"])
        let baseline = disambiguator.rerank(candidates: [cnCand, enCand], context: ctx, limit: 2).map(\.text)
        XCTAssertEqual(baseline.first, "这个 UI 组件太卡了")
        for _ in 0..<20 {
            XCTAssertEqual(disambiguator.rerank(candidates: [cnCand, enCand], context: ctx, limit: 2).map(\.text), baseline)
            XCTAssertEqual(disambiguator.rerank(candidates: [enCand, cnCand], context: ctx, limit: 2).map(\.text), baseline)
        }

        // Monotonicity: adding Tier-2 workspace presence must strictly increase the short-EN candidate's score margin.
        let baseCtx = TypingContext(precedingText: "", appPrior: .balanced, workspaceTier2Tokens: [])
        let wsCtx = TypingContext(precedingText: "", appPrior: .balanced, workspaceTier2Tokens: ["ui"])
        let baseEnScore = disambiguator.rerank(candidates: [cnCand, enCand], context: baseCtx, limit: 2)
            .first(where: { $0.text == enCand.text })!.score
        let wsEnScore = disambiguator.rerank(candidates: [cnCand, enCand], context: wsCtx, limit: 2)
            .first(where: { $0.text == enCand.text })!.score
        XCTAssertGreaterThan(wsEnScore, baseEnScore, "Workspace Tier-2 presence must monotonically boost short EN score")

        // Everyday prose context must suppress short EN hijack.
        let proseCn = Candidate(
            text: "今天是不是很开心",
            rawCode: "jbtmuibuuihfkxxb",
            score: -18.0,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "jbtm", text: "今天", isEnglish: false),
                DecodedSegment(rawSlice: "uibu", text: "是不", isEnglish: false),
                DecodedSegment(rawSlice: "ui", text: "是", isEnglish: false),
                DecodedSegment(rawSlice: "hf", text: "很", isEnglish: false),
                DecodedSegment(rawSlice: "kxxb", text: "开心", isEnglish: false),
            ]
        )
        let proseEn = Candidate(
            text: "今天是不 UI 很开心",
            rawCode: "jbtmuibuuihfkxxb",
            score: -18.2,
            source: .l1Lexicon,
            segments: [
                DecodedSegment(rawSlice: "jbtm", text: "今天", isEnglish: false),
                DecodedSegment(rawSlice: "uibu", text: "是不", isEnglish: false),
                DecodedSegment(rawSlice: "ui", text: "UI", isEnglish: true, isProperNoun: true),
                DecodedSegment(rawSlice: "hf", text: "很", isEnglish: false),
                DecodedSegment(rawSlice: "kxxb", text: "开心", isEnglish: false),
            ]
        )
        let proseCtx = TypingContext(precedingText: "周末和朋友吃饭，", appPrior: .chineseHeavy)
        XCTAssertEqual(
            disambiguator.rerank(candidates: [proseCn, proseEn], context: proseCtx, limit: 2).first?.text,
            "今天是不是很开心"
        )
    }

    // MARK: - Prop 15: Candidate Consumed-Length Strict Monotonicity Invariant
    // Guards against: full-length sentences reappearing on later pages (e.g. Page 5) after shorter prefixes
    // and single characters. Candidates with `includePrefixes: true` must always decrease monotonically in length.

    func testProp15_CandidateConsumedLengthMonotonicityInvariant() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        // Replicate `mofaucnvxnyr` ("魔法少女小圆") with many single-char & full-sentence variants
        lexicon.addChineseEntry(spCode: "mofaucnv", text: "魔法少女", weight: 200_000)
        lexicon.addChineseEntry(spCode: "mofa", text: "魔法", weight: 500_000)
        lexicon.addChineseEntry(spCode: "mofa", text: "模范", weight: 100_000)
        lexicon.addChineseEntry(spCode: "mofa", text: "模仿", weight: 90_000)
        lexicon.addChineseEntry(spCode: "ucnv", text: "少女", weight: 400_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "小院", weight: 80_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "小元", weight: 70_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "小圆", weight: 60_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "笑元", weight: 50_000)
        lexicon.addChineseEntry(spCode: "xnyr", text: "笑远", weight: 40_000)
        for (idx, ch) in ["魔", "磨", "摸", "模", "莫", "末", "默", "墨", "膜", "抹", "脉", "陌"].enumerated() {
            lexicon.addChineseEntry(spCode: "mo", text: ch, weight: 500_000 - idx * 20_000)
        }
        lexicon.addEnglishEntry(key: "pytorch", canonical: "PyTorch", weight: 100_000, isProperNoun: true)

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon)

        for raw in ["mofaucnvxnyr", "mofaucnv", "mofa", "pytorchmofa"] {
            let cands = engine.decode(rawCode: raw, context: TypingContext(), limit: 45, includePrefixes: true)
            XCTAssertFalse(cands.isEmpty, "Expected candidates for \(raw)")
            for i in 0..<(cands.count - 1) {
                XCTAssertGreaterThanOrEqual(
                    cands[i].consumedCodeLength,
                    cands[i + 1].consumedCodeLength,
                    "Candidate lengths for '\(raw)' must be monotonically non-increasing: "
                        + "[\(i)] '\(cands[i].text)'(\(cands[i].consumedCodeLength)) -> "
                        + "[\(i + 1)] '\(cands[i + 1].text)'(\(cands[i + 1].consumedCodeLength))"
                )
            }
        }

        // Specifically verify `mofaucnvxnyr` has full-length first, then 4-char `魔法少女`, then 2-char `魔法`, then 1-char `魔`
        let cands = engine.decode(rawCode: "mofaucnvxnyr", context: TypingContext(), limit: 45, includePrefixes: true)
        guard let idx4 = cands.firstIndex(where: { $0.text == "魔法少女" }),
              let idx2 = cands.firstIndex(where: { $0.text == "魔法" }),
              let idx1 = cands.firstIndex(where: { $0.text == "魔" }) else {
            return XCTFail("Expected 魔法少女, 魔法, and 魔 in candidates: \(cands.map(\.text))")
        }
        XCTAssertLessThan(idx4, idx2)
        XCTAssertLessThan(idx2, idx1)
    }
}
