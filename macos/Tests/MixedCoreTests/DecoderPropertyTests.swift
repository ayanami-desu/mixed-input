import Foundation
import XCTest
#if canImport(CoreML)
import CoreML
#endif
@testable import MixedCore

/// Property-based and invariant regression tests for the decoding and ranking engine.
final class DecoderPropertyTests: XCTestCase {
    // MARK: - Prop 1: Workspace Colliding-Token Guard & Canonical Casing Preservation
    // Guards against: lowercase 2-4 char tokens hijacking Chinese syllables or downgrading proper nouns (`PyTorch` -> `pytorch`).

    func testProp01_WorkspaceCollisionAndCanonicalCasing() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lowerLetters = Array("abcdefghijklmnopqrstuvwxyz")
        let upperLetters = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

        // Exhaustive over ALL 676 2-letter lowercase AND ALL 676 2-letter uppercase tokens:
        // NO 2-letter pure-letter token may EVER enter safe overlay.
        for a in lowerLetters {
            for b in lowerLetters {
                let token = String([a, b])
                XCTAssertNotEqual(
                    WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                    .safe,
                    "2-letter lowercase token '\(token)' must never be promoted to safe"
                )
            }
        }
        for a in upperLetters {
            for b in upperLetters {
                let token = String([a, b])
                XCTAssertNotEqual(
                    WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                    .safe,
                    "2-letter uppercase token '\(token)' must never be promoted to safe (lookup is case-insensitive)"
                )
            }
        }

        // All 3-4 char lowercase pure-letter words must never enter safe overlay.
        let shortLowerSamples = [
            "api", "log", "key", "bug", "git", "sql", "cpu", "gpu", "llm", "rag",
            "http", "json", "yaml", "code", "data", "make", "push", "pull", "sync",
            "time", "node", "rust", "java", "bash", "curl", "grep", "diff", "ping",
        ]
        for token in shortLowerSamples {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(token, scheme: scheme),
                .colliding,
                "Short lowercase token '\(token)' must stay in colliding"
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

        // Canonical proper-noun casing must be preserved across both persistent and transient safe overlays.
        let properNouns = [
            "PyTorch", "FastAPI", "SwiftUI", "GraphQL", "TypeScript",
            "TensorRT", "WebRTC", "MetalKit", "Kubernetes", "PostgreSQL",
        ]
        let lexicon = LexiconStore()
        for pn in properNouns {
            lexicon.addEnglishEntry(key: pn.lowercased(), canonical: pn, weight: 12_000, isProperNoun: true)
        }
        lexicon.loadWorkspaceIdentifiers(properNouns.map { $0.lowercased() }, scheme: scheme, enforceCollisionFilter: true)
        for pn in properNouns {
            XCTAssertEqual(
                lexicon.lookupEnglish(key: pn.lowercased(), limit: 1).first?.text,
                pn,
                "Lowercase workspace token must not downgrade canonical casing of '\(pn)'"
            )
        }
        var overlay: [String: String] = [:]
        for pn in properNouns { overlay[pn.lowercased()] = pn.lowercased() }
        lexicon.setWorkspaceSafeOverlay(overlay)
        for pn in properNouns {
            XCTAssertEqual(
                lexicon.lookupEnglish(key: pn.lowercased(), limit: 1).first?.text,
                pn,
                "Transient safe overlay must not downgrade canonical casing of '\(pn)'"
            )
        }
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

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)

        // `<Anchor> + <2-letter CN> + <Anchor>` must keep Chinese conjunction/preposition in balanced context.
        for p in pairs {
            let raw = "docker\(p.code)redis"
            let top = decoder.decode(rawCode: raw, context: TypingContext(appPrior: .balanced), topK: 5).first?.text
            XCTAssertEqual(top, "Docker \(p.cn) Redis", "Generic 2-letter English '\(p.en)' hijacked Chinese '\(p.cn)' in '\(raw)'")
        }

        // Adjacent 3+ letter English tokens stay properly separated by a single space.
        XCTAssertEqual(decoder.decode(rawCode: "codereview", context: TypingContext(), topK: 5).first?.text, "code review")
        XCTAssertEqual(decoder.decode(rawCode: "darkmode", context: TypingContext(), topK: 5).first?.text, "dark mode")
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

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)

        for item in cnPrefixes {
            for digits in ["1", "5", "42", "2026"] {
                let raw = "\(item.code)\(digits)"
                let top = decoder.decode(rawCode: raw, context: TypingContext(), topK: 5).first?.text
                XCTAssertEqual(top, "\(item.text) \(digits)", "Xiaohe+digit '\(raw)' must not be swallowed as OOV")
            }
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

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)

        // Universal property 5a: ALL 26 lowercase letters complete to Chinese and NEVER produce `什么样 <ch>`.
        for entry in oneCharPerInitial {
            let singleTop = decoder.decode(rawCode: String(entry.initial), context: TypingContext(), topK: 5).first?.text
            XCTAssertEqual(
                singleTop,
                entry.hanzi,
                "Single lowercase Xiaohe initial '\(entry.initial)' must yield Chinese '\(entry.hanzi)'"
            )

            let trailCode = "ufmeyh\(entry.initial)"
            let trailCands = decoder.decode(rawCode: trailCode, context: TypingContext(), topK: 5)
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
        XCTAssertEqual(decoder.decode(rawCode: "ufmeyhz", context: TypingContext(), topK: 5).first?.text, "什么样子")

        // Universal property 5b: ALL 26 uppercase letters stay English (never converted to Chinese).
        for upper in Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ") {
            XCTAssertEqual(decoder.decode(rawCode: String(upper), context: TypingContext(), topK: 5).first?.text, String(upper))
        }
    }

    // MARK: - Prop 6: Candidate Richness & No Hard 10-Candidate Truncation
    // Guards against: `LexiconEngine.decode` hard-capping candidates at 10 and narrow `lookupLimit` dropping 5th-ranked words like `只留`.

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

        // Seed `vilq` with `只留` at rank #5 (must NOT be truncated out of multi-word decode!).
        lexicon.addChineseEntry(spCode: "veyh", text: "这样", weight: 500_000)
        lexicon.addChineseEntry(spCode: "vilq", text: "直流", weight: 106_065)
        lexicon.addChineseEntry(spCode: "vilq", text: "滞留", weight: 46_180)
        lexicon.addChineseEntry(spCode: "vilq", text: "支流", weight: 37_250)
        lexicon.addChineseEntry(spCode: "vilq", text: "之流", weight: 25_355)
        lexicon.addChineseEntry(spCode: "vilq", text: "只留", weight: 23_855)

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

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

    // MARK: - Prop 15: Apple-Style 3-Zone Long-Clause Candidate Distribution Invariant
    // Verifies:
    // (a) Full-span candidates stay contiguous at the front (never reappearing after partials) and cap at <= 2 for >=5-key clauses.
    // (b) Top-1 spine prefixes follow immediately in strictly decreasing consumedCodeLength (capped at 4 atomic chunks).
    // (c) Alternative partial prefix tail contains only partial candidates ordered by score descending (length as tiebreak),
    //     while short <=4-key codes keep strict non-increasing consumedCodeLength throughout.

    func testProp15_LongClauseThreeZoneDistributionAndTop1SpineInvariant() throws {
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

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        for raw in ["mofaucnvxnyr", "mofaucnv", "mofa", "pytorchmofa"] {
            let cands = engine.decode(rawCode: raw, context: TypingContext(), limit: 45, includePrefixes: true)
            XCTAssertFalse(cands.isEmpty, "Expected candidates for \(raw)")

            // (a) Full-span block must stay contiguous at the front and never reappear after partials.
            var seenPartial = false
            var fullCount = 0
            for cand in cands {
                if cand.consumedCodeLength < raw.count {
                    seenPartial = true
                } else {
                    XCTAssertFalse(seenPartial, "Full-span candidate '\(cand.text)' reappeared after partials for '\(raw)'")
                    fullCount += 1
                }
            }
            if raw.count >= 9 {
                XCTAssertEqual(fullCount, 1, "Long sentence '\(raw)' (>=9 keys) must keep strictly Top-1 full sentence (got \(fullCount))")
            } else if raw.count >= 5 {
                XCTAssertGreaterThanOrEqual(fullCount, 1)
                XCTAssertLessThanOrEqual(fullCount, 3, "3-4 char word '\(raw)' (5-8 keys) must keep at most 3 full-span alternatives (got \(fullCount))")
            } else {
                for i in 0..<(cands.count - 1) {
                    XCTAssertGreaterThanOrEqual(cands[i].consumedCodeLength, cands[i + 1].consumedCodeLength)
                }
            }
        }

        // Verify `mofaucnvxnyr` surfaces Top-1 spine `魔法少女 (8) -> 魔法少 (6) -> 魔法 (4) -> 魔 (2)` in strictly decreasing order.
        let cands = engine.decode(rawCode: "mofaucnvxnyr", context: TypingContext(), limit: 45, includePrefixes: true)
        guard let idx4 = cands.firstIndex(where: { $0.text == "魔法少女" && $0.consumedCodeLength == 8 }),
              let idx3 = cands.firstIndex(where: { $0.text == "魔法少" && $0.consumedCodeLength == 6 }),
              let idx2 = cands.firstIndex(where: { $0.text == "魔法" && $0.consumedCodeLength == 4 }),
              let idx1 = cands.firstIndex(where: { $0.text == "魔" && $0.consumedCodeLength == 2 }) else {
            return XCTFail("Expected Top-1 spine 魔法少女 -> 魔法少 -> 魔法 -> 魔 in candidates: \(cands.prefix(10).map { "\($0.text)(\($0.consumedCodeLength))" })")
        }
        XCTAssertLessThan(idx4, idx3)
        XCTAssertLessThan(idx3, idx2)
        XCTAssertLessThan(idx2, idx1)
        XCTAssertLessThan(idx1, 7, "Top-1 spine single-char prefix '魔' must be reachable on Page 1")
    }

    func testProp15b_LongClauseEscapeSlotAlignmentAndFuzzySkipLearning() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        for (idx, ch) in ["我", "喔", "窝", "沃", "握", "卧"].enumerated() {
            lexicon.addChineseEntry(spCode: "wo", text: ch, weight: 500_000 - idx * 40_000)
        }
        lexicon.addChineseEntry(spCode: "woye", text: "我爷", weight: 80_000)
        lexicon.addChineseEntry(spCode: "woye", text: "沃野", weight: 120_000)
        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)

        // 1. High-confidence pure-CN long sentence: ONLY Top-1 full sentence + 4-chunk spine
        // (`我也没有 -> 我也没 -> 我也 -> 我`) even though `我也没有` / `我也没` are NOT in `lexicon`.
        let longCode = "woyembyzummbhkdbsilule"
        let confidentFull = [
            Candidate(
                text: "我也没有什么好的思路了",
                rawCode: longCode,
                score: -12.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: longCode, text: "我也没有什么好的思路了", isEnglish: false)],
                consumedCodeLength: longCode.count
            ),
            Candidate(
                text: "我也没有什么好的死路了",
                rawCode: longCode,
                score: -18.0, // gap 6.0 >= 2.5, same script -> no escape slot
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: longCode, text: "我也没有什么好的死路了", isEnglish: false)],
                consumedCodeLength: longCode.count
            ),
        ]
        let applePanel = decoder.interleavePrefixCandidates(
            rawCode: longCode,
            context: TypingContext(),
            fullSpanCandidates: confidentFull,
            limit: 15
        )
        XCTAssertEqual(applePanel.prefix(5).map(\.text), ["我也没有什么好的思路了", "我也没有", "我也没", "我也", "我"])
        XCTAssertEqual(applePanel.prefix(5).map(\.consumedCodeLength), [22, 8, 6, 4, 2])
        XCTAssertFalse(applePanel.contains(where: { $0.text == "我也没有什么好的死路了" }), "Distant same-script runner-up should not consume a Page-1 slot")

        // 2. 5-8-key word-level inputs (e.g. 4-char `woyckjpr`) keep up to 3 full-span alternatives
        // so 2nd/3rd homophone words (like `不要制服` / `乐福鞋`) remain 1-key selectable before spine prefixes.
        let mixedCode = "woyckjpr"
        let closeRunnerUpFull = [
            Candidate(
                text: "我要看怕",
                rawCode: mixedCode,
                score: -10.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: mixedCode, text: "我要看怕", isEnglish: false)],
                consumedCodeLength: mixedCode.count
            ),
            Candidate(
                text: "我要看 PR",
                rawCode: mixedCode,
                score: -10.5,
                source: .neuralRescorer,
                segments: [
                    DecodedSegment(rawSlice: "woyckj", text: "我要看", isEnglish: false),
                    DecodedSegment(rawSlice: "pr", text: "PR", isEnglish: true),
                ],
                consumedCodeLength: mixedCode.count
            ),
            Candidate(
                text: "我要看片",
                rawCode: mixedCode,
                score: -11.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: mixedCode, text: "我要看片", isEnglish: false)],
                consumedCodeLength: mixedCode.count
            ),
            Candidate(
                text: "我要看破",
                rawCode: mixedCode,
                score: -12.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: mixedCode, text: "我要看破", isEnglish: false)],
                consumedCodeLength: mixedCode.count
            ),
        ]
        let mixedPanel = decoder.interleavePrefixCandidates(
            rawCode: mixedCode,
            context: TypingContext(),
            fullSpanCandidates: closeRunnerUpFull,
            limit: 12
        )
        XCTAssertEqual(mixedPanel.prefix(6).map(\.text), ["我要看怕", "我要看 PR", "我要看片", "我要看", "我要", "我"])
        XCTAssertEqual(mixedPanel.prefix(6).map(\.consumedCodeLength), [8, 8, 8, 6, 4, 2])
        XCTAssertFalse(mixedPanel.contains(where: { $0.text == "我要看破" }), "4th full-span alternative on 5-8 keys must not consume spine slots")

        // 2b. >=9-key long mixed sentence still keeps strictly Top-1 full sentence even on close runner-up.
        let longMixedCode = "woyckjvegepr"
        let longMixedFull = [
            Candidate(
                text: "我要看这个怕",
                rawCode: longMixedCode,
                score: -10.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: longMixedCode, text: "我要看这个怕", isEnglish: false)],
                consumedCodeLength: longMixedCode.count
            ),
            Candidate(
                text: "我要看这个 PR",
                rawCode: longMixedCode,
                score: -10.2,
                source: .neuralRescorer,
                segments: [
                    DecodedSegment(rawSlice: "woyckjvege", text: "我要看这个", isEnglish: false),
                    DecodedSegment(rawSlice: "pr", text: "PR", isEnglish: true),
                ],
                consumedCodeLength: longMixedCode.count
            ),
        ]
        let longMixedPanel = decoder.interleavePrefixCandidates(
            rawCode: longMixedCode,
            context: TypingContext(),
            fullSpanCandidates: longMixedFull,
            limit: 12
        )
        XCTAssertEqual(longMixedPanel.prefix(5).map(\.text), ["我要看这个怕", "我要看这", "我要看", "我要", "我"])
        XCTAssertFalse(longMixedPanel.contains(where: { $0.text == "我要看这个 PR" }))

        // 3. Mixed CN+EN atomic chunking (`PyTorch 魔法` -> `PyTorch 魔 (9)`, `PyTorch (7)`), never splitting English mid-word.
        let ptCode = "pytorchmofa"
        let ptFull = [
            Candidate(
                text: "PyTorch 魔法",
                rawCode: ptCode,
                score: -8.0,
                source: .neuralRescorer,
                segments: [
                    DecodedSegment(rawSlice: "pytorch", text: "PyTorch", isEnglish: true, isProperNoun: true),
                    DecodedSegment(rawSlice: "mofa", text: "魔法", isEnglish: false),
                ],
                consumedCodeLength: ptCode.count
            ),
        ]
        let ptPanel = decoder.interleavePrefixCandidates(rawCode: ptCode, context: TypingContext(), fullSpanCandidates: ptFull, limit: 10)
        XCTAssertEqual(ptPanel.prefix(3).map(\.text), ["PyTorch 魔法", "PyTorch 魔", "PyTorch"])
        XCTAssertEqual(ptPanel.prefix(3).map(\.consumedCodeLength), [11, 9, 7])

        // 4. Misaligned segment (`Node.js` vs `nodejsm`) must skip spine synthesis instead of corrupting remainingRawCode.
        let nodeCode = "nodejsmofa"
        let nodeFull = [
            Candidate(
                text: "Node.js 魔法",
                rawCode: nodeCode,
                score: -8.0,
                source: .neuralRescorer,
                segments: [
                    DecodedSegment(rawSlice: "nodejsm", text: "Node.js", isEnglish: true),
                    DecodedSegment(rawSlice: "ofa", text: "魔法", isEnglish: false),
                ],
                consumedCodeLength: nodeCode.count
            ),
        ]
        let nodePanel = decoder.interleavePrefixCandidates(rawCode: nodeCode, context: TypingContext(), fullSpanCandidates: nodeFull, limit: 10)
        XCTAssertFalse(nodePanel.contains(where: { $0.text == "Node.js" && $0.consumedCodeLength == 7 }), "Misaligned English segment must never emit a corrupted spine prefix")

        // 5. Fuzzy Top-1 spine prefix propagates fuzzyPenalty and skips UserMemory learning on CompositionSession.select.
        let fuzzyFull = [
            Candidate(
                text: "我也没有什么",
                rawCode: "woyembyzummb",
                score: -10.0,
                source: .neuralRescorer,
                segments: [DecodedSegment(rawSlice: "woyembyzummb", text: "我也没有什么", isEnglish: false)],
                consumedCodeLength: 12,
                fuzzyPenalty: -1.0
            ),
        ]
        let fuzzyPanel = decoder.interleavePrefixCandidates(rawCode: "woyembyzummb", context: TypingContext(), fullSpanCandidates: fuzzyFull, limit: 10)
        guard let fuzzyPrefix = fuzzyPanel.first(where: { $0.text == "我也没有" }) else {
            return XCTFail("Expected spine prefix '我也没有' for fuzzy Top-1")
        }
        XCTAssertLessThan(fuzzyPrefix.fuzzyPenalty, -0.01)
        var session = CompositionSession()
        for ch in "woyembyzummb" { session.append(ch) }
        _ = session.select(candidate: fuzzyPrefix)
        XCTAssertEqual(session.lockedSegments.first?.skipLearning, true, "Fuzzy-derived spine prefix must never be learned into UserMemory")
    }

    // MARK: - Prop 16: Deep Single-Char Homophone Reachability (Long Clause + Single Syllable)

    func testProp16_DeepSingleCharHomophonesRemainReachableDuringPaging() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "niyige", text: "你一个", weight: 100_000)
        lexicon.addChineseEntry(spCode: "niyi", text: "拟议", weight: 80_000)
        lexicon.addChineseEntry(spCode: "niyi", text: "你已", weight: 90_000)
        lexicon.addChineseEntry(spCode: "yige", text: "一个", weight: 500_000)
        lexicon.addChineseEntry(spCode: "bn", text: "表", weight: 400_000)
        lexicon.addChineseEntry(spCode: "bn", text: "标", weight: 300_000)

        let niChars = ["你", "尼", "泥", "逆", "拟", "匿", "腻", "妮", "倪", "霓", "溺", "睨", "呢", "祢", "猊", "鲵"]
        for (idx, ch) in niChars.enumerated() {
            lexicon.addChineseEntry(spCode: "ni", text: ch, weight: 500_000 - idx * 20_000)
        }

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        // 1. Long clause `niyigebn`: must expose ALL 16 single-char homophones for `ni` (not truncated at 3!)
        // while keeping full-span candidates contiguous at the front (never reappearing after partials).
        let clauseCands = engine.decode(rawCode: "niyigebn", context: TypingContext(), limit: 105, includePrefixes: true)
        var seenPartial = false
        for cand in clauseCands {
            if cand.consumedCodeLength < "niyigebn".count {
                seenPartial = true
            } else {
                XCTAssertFalse(seenPartial, "Full-span candidate '\(cand.text)' reappeared after partials")
            }
        }
        let clauseTexts = Set(clauseCands.map(\.text))
        XCTAssertTrue(clauseTexts.contains("拟"), "Expected '拟' reachable in long clause paging: \(clauseCands.map(\.text))")
        XCTAssertTrue(clauseTexts.contains("鲵"), "Expected deep single-char homophone '鲵' reachable in long clause paging")

        // 2. Direct 2-key syllable `ni`: all 16 homophones must be returned.
        let singleCands = engine.decode(rawCode: "ni", context: TypingContext(), limit: 105, includePrefixes: true)
        let singleTexts = Set(singleCands.map(\.text))
        for ch in niChars {
            XCTAssertTrue(singleTexts.contains(ch), "Missing '\(ch)' in direct 'ni' lookup")
        }
    }

    // MARK: - Prop 17: Dense 4-Key Verified Word Preservation & 3-Key Odd Prefix Reachability

    func testProp17_FourKeyVerifiedWordsPreservedAndOddThreeKeyPrefixReachable() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        // Seed 20 verified 2-char words under `uiji` (simulating dense real-world homophone words)
        let uijiWords = [
            "实际", "世纪", "时机", "识记", "史记", "市级", "事迹", "试剂", "诗集", "十几",
            "市集", "史迹", "食积", "石鸡", "时计", "实绩", "世系", "试机", "室籍", "石矶",
        ]
        for (idx, w) in uijiWords.enumerated() {
            lexicon.addChineseEntry(spCode: "uiji", text: w, weight: 800_000 - idx * 20_000)
        }
        for (idx, ch) in ["是", "时", "事", "实", "十", "世", "市", "使"].enumerated() {
            lexicon.addChineseEntry(spCode: "ui", text: ch, weight: 900_000 - idx * 30_000)
        }
        for (idx, ch) in ["你", "尼", "泥", "逆", "拟", "匿"].enumerated() {
            lexicon.addChineseEntry(spCode: "ni", text: ch, weight: 500_000 - idx * 20_000)
        }
        lexicon.addChineseEntry(spCode: "niyi", text: "拟议", weight: 80_000)
        lexicon.addChineseEntry(spCode: "niyz", text: "你有", weight: 200_000)

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        // 1. Dense 4-key code `uiji` with synthetic splices mixed in: ALL 20 verified words must survive
        // interleavePrefixCandidates (never truncated at 10) while synthetic splices are capped.
        let syntheticSplices = (0..<12).map { i in
            Candidate(
                text: "假词\(i)",
                rawCode: "uiji",
                score: -1.0 - Double(i),
                source: .neuralDecoder,
                segments: [
                    DecodedSegment(rawSlice: "ui", text: "假", isEnglish: false),
                    DecodedSegment(rawSlice: "ji", text: "词\(i)", isEnglish: false),
                ],
                consumedCodeLength: 4
            )
        }
        let verifiedCands = uijiWords.enumerated().map { idx, w in
            Candidate(
                text: w,
                rawCode: "uiji",
                score: 10.0 - Double(idx) * 0.2,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "uiji", text: w, isEnglish: false)],
                consumedCodeLength: 4
            )
        }
        let interleaved4 = engine.decoder.interleavePrefixCandidates(
            rawCode: "uiji",
            context: TypingContext(),
            fullSpanCandidates: Array(verifiedCands.prefix(2)) + syntheticSplices + Array(verifiedCands.dropFirst(2)),
            limit: 210
        )
        let interleaved4Texts = Set(interleaved4.map(\.text))
        for w in uijiWords {
            XCTAssertTrue(interleaved4Texts.contains(w), "Verified 4-key word '\(w)' was dropped by interleavePrefixCandidates")
        }
        let survivingSynth = interleaved4.filter { $0.text.hasPrefix("假词") }.count
        XCTAssertLessThanOrEqual(survivingSynth, 3, "Synthetic 4-key splices must be capped at 3 when verified words exist")
        XCTAssertTrue(interleaved4Texts.contains("是"), "Leading 2-key single-char prefix '是' must follow verified 4-key words")

        // 2. 3-key odd code `niy`: must include `plen=2` single-char homophones (`拟`) with strict monotonicity.
        let odd3 = engine.decode(rawCode: "niy", context: TypingContext(), limit: 105, includePrefixes: true)
        for i in 0..<(odd3.count - 1) {
            XCTAssertGreaterThanOrEqual(odd3[i].consumedCodeLength, odd3[i + 1].consumedCodeLength)
        }
        XCTAssertTrue(odd3.contains(where: { $0.text == "拟" && $0.consumedCodeLength == 2 }), "3-key odd code 'niy' must expose leading single-char homophone '拟'")
    }

    // MARK: - Prop 18: Inline Hyphen Token Hygiene & Topic-Cache Subtoken Parity

    func testProp18_HyphenatedEnglishNoDuplicateLetterFuzzyAndSubtokenTopicCacheParity() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addEnglishEntry(key: "oracle", canonical: "oracle", weight: 500_000)
        lexicon.addEnglishEntry(key: "mixed", canonical: "mixed", weight: 400_000)
        lexicon.addEnglishEntry(key: "input", canonical: "input", weight: 400_000)
        lexicon.addEnglishEntry(key: "cloud", canonical: "cloud", weight: 400_000)

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        // 1. Exact word + trailing/inline hyphen must NOT produce duplicated-letter fuzzy garbage like `oracle e-` or `mixed d-input`.
        let oracleHyphen = engine.decode(rawCode: "oracle-", context: TypingContext(), limit: 15, includePrefixes: false)
        XCTAssertEqual(oracleHyphen.first?.text, "oracle-")
        XCTAssertFalse(oracleHyphen.contains(where: { $0.text == "oracle e-" }), "Must not emit duplicated-letter fuzzy garbage 'oracle e-': \(oracleHyphen.map(\.text))")
        XCTAssertFalse(oracleHyphen.contains(where: { $0.text == "oracle -" }), "Must not insert space before inline hyphen: \(oracleHyphen.map(\.text))")

        let mixedInput = engine.decode(rawCode: "mixed-input", context: TypingContext(), limit: 15, includePrefixes: false)
        XCTAssertEqual(mixedInput.first?.text, "mixed-input")
        XCTAssertFalse(mixedInput.contains(where: { $0.text == "mixed d-input" }), "Must not emit 'mixed d-input': \(mixedInput.map(\.text))")

        // 2. Genuine deletion typo (`oracl-` missing `e`) must still be rescued to `oracle-`.
        let typoHyphen = engine.decode(rawCode: "oracl-", context: TypingContext(), limit: 15, includePrefixes: false)
        XCTAssertTrue(typoHyphen.contains(where: { $0.text == "oracle-" }), "Genuine deletion typo 'oracl-' should still recover 'oracle-': \(typoHyphen.map(\.text))")

        // 3. Topic-cache query keys for hyphenated English segments (`oracle-`, `oracle-cloud`) must extract
        //    the `oracle` subtoken so a previously committed `oracle` boosts `oracle-` instead of only split variants.
        let mem = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_000_000)
        mem.recordSelectionWithFeedback(
            rawCode: "oracle",
            chosenText: "oracle",
            skippedTopTexts: [],
            precedingText: "",
            appPrior: .balanced,
            now: now
        )
        let snap = mem.snapshot()
        let gluedSegs = NeuralEngine.buildSegments(text: "oracle-", rawCode: "oracle-")
        let bonus = snap.cacheBonus(forCandidateText: "oracle-", segments: gluedSegs, now: now)
        XCTAssertGreaterThan(bonus, 0.0, "Hyphenated candidate 'oracle-' must receive topic-cache credit for subtoken 'oracle'")
    }

    // MARK: - Prop 19: Stage-1 Aligned Bucket Routing & ANE Strided Tensor Copy

    func testProp19_DecoderBucketRoutingAndStridedTensorCopy() throws {
        // 1. Strict key-count routing for 3-bucket layout [5, 32, 64]
        let caps = [5, 32, 64]
        for k in 1...5 {
            XCTAssertEqual(NeuralEngine.selectDecoderBucketIndex(forKeyCount: k, bucketMaxKeys: caps), 0)
        }
        for k in 6...32 {
            XCTAssertEqual(NeuralEngine.selectDecoderBucketIndex(forKeyCount: k, bucketMaxKeys: caps), 1)
        }
        for k in 33...64 {
            XCTAssertEqual(NeuralEngine.selectDecoderBucketIndex(forKeyCount: k, bucketMaxKeys: caps), 2)
        }

        // 2. Strided CoreML tensor copy (simulates ANE 64-byte row padding with sentinel garbage in padding slots)
        #if canImport(CoreML)
        do {
            // Float32 [1, 5, 6] with padded row stride 32 (instead of contiguous 6)
            let rows = 5
            let cols = 6
            let paddedStride1 = 32
            var backing = Array(repeating: Float32(-999.0), count: rows * paddedStride1)
            var expected: [Float32] = []
            for t in 0..<4 {
                for c in 0..<cols {
                    let v = Float32(t * 10 + c) + 0.25
                    backing[t * paddedStride1 + c] = v
                    expected.append(v)
                }
            }
            let copied: [Float32]? = try backing.withUnsafeMutableBytes { raw in
                let arr = try MLMultiArray(
                    dataPointer: raw.baseAddress!,
                    shape: [1, NSNumber(value: rows), NSNumber(value: cols)],
                    dataType: .float32,
                    strides: [NSNumber(value: rows * paddedStride1), NSNumber(value: paddedStride1), 1],
                    deallocator: nil
                )
                return NeuralEngine.copyActiveFloat32Tensor(arr, rows: 4, cols: cols)
            }
            XCTAssertEqual(copied, expected, "Strided Float32 copy must skip ANE row padding cleanly")
        }

        do {
            // Float16 [1, 5, 16] with padded row stride 64
            let rows = 5
            let cols = 16
            let paddedStride1 = 64
            var backing = Array(repeating: Float16(-777.0), count: rows * paddedStride1)
            var expected16: [Float16] = []
            var expected32: [Float32] = []
            for t in 0..<3 {
                for c in 0..<cols {
                    let v = Float16(Double(t) * -1.5 - Double(c) * 0.125)
                    backing[t * paddedStride1 + c] = v
                    expected16.append(v)
                    expected32.append(Float32(v))
                }
            }
            let (copied16, copied32): ([Float16]?, [Float32]?) = try backing.withUnsafeMutableBytes { raw in
                let arr = try MLMultiArray(
                    dataPointer: raw.baseAddress!,
                    shape: [1, NSNumber(value: rows), NSNumber(value: cols)],
                    dataType: .float16,
                    strides: [NSNumber(value: rows * paddedStride1), NSNumber(value: paddedStride1), 1],
                    deallocator: nil
                )
                return (
                    NeuralEngine.copyActiveFloat16Tensor(arr, rows: 3, cols: cols),
                    NeuralEngine.copyActiveFloat32Tensor(arr, rows: 3, cols: cols)
                )
            }
            XCTAssertEqual(copied16, expected16, "Strided Float16 copy must skip ANE row padding cleanly")
            XCTAssertEqual(copied32, expected32, "Float16->Float32 strided fallback copy must match exact values")
        }
        #endif
    }

    // MARK: - Beam pruning total order
    // Guards against: equal-score hypotheses (e.g. homophones `妙时` / `妙视`) being ordered by
    // `Dictionary.values` iteration, which follows the per-process random hash seed and made
    // candidate lists differ between identical bench runs.

    func testBeamHypRanksBeforeIsTotalOrderUnderShuffle() {
        func hyp(_ text: String, _ score: Double, inCnCont: Bool = false, pendingInit: UInt8 = 0) -> NeuralEngine.BeamHyp {
            NeuralEngine.BeamHyp(
                score: score, text: text, inCnCont: inCnCont, pendingInit: pendingInit,
                lastCjkID: 0, tailCjk: NeuralEngine.TailScalars(), hasEn: false,
                nSwitches: 0, nSpaces: 0, lexScore: 0.0, lastScript: 1
            )
        }
        let hyps = [
            hyp("妙时耗尽了 cpu", -3.872304), hyp("妙视耗尽了 cpu", -3.872304),
            hyp("app 段核 web 端", -12.315729), hyp("app 煅和 web 端", -12.315729),
            hyp("秒是", 0.04), hyp("秒是", 0.04, inCnCont: true), hyp("秒是", 0.04, inCnCont: true, pendingInit: 2),
        ]
        let expected = hyps.sorted(by: NeuralEngine.BeamHyp.ranksBefore).map { "\($0.text)|\($0.inCnCont)|\($0.pendingInit)" }
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<200 {
            let got = hyps.shuffled(using: &rng).sorted(by: NeuralEngine.BeamHyp.ranksBefore).map { "\($0.text)|\($0.inCnCont)|\($0.pendingInit)" }
            XCTAssertEqual(got, expected)
        }
        XCTAssertEqual(expected.first, "秒是|false|0", "Higher score first; ties broken by text, then inCnCont=false, then pendingInit")
    }

    // MARK: - Strided cn_delta MLMultiArray view

    func testStridedCnDeltaViewMatchesDenseCopyAcrossPaddedAndNonUnitStrides() throws {
        #if canImport(CoreML)
        // 1. Float16 with padded row stride (s1 > cols, s2 == 1) and non-unit column stride (s1 > cols, s2 == 2)
        for s2 in [1, 2] {
            let totalRows = 5
            let activeRows = 4
            let cols = 16
            let paddedStride1 = 64
            var backing = Array(repeating: Float16(-777.0), count: totalRows * paddedStride1)
            for t in 0..<activeRows {
                for c in 0..<cols {
                    backing[t * paddedStride1 + c * s2] = Float16(Double(t) * -1.25 - Double(c) * 0.125)
                }
            }
            try backing.withUnsafeMutableBytes { raw in
                let arr = try MLMultiArray(
                    dataPointer: raw.baseAddress!,
                    shape: [1, NSNumber(value: totalRows), NSNumber(value: cols)],
                    dataType: .float16,
                    strides: [
                        NSNumber(value: totalRows * paddedStride1),
                        NSNumber(value: paddedStride1),
                        NSNumber(value: s2),
                    ],
                    deallocator: nil
                )
                let expected = try XCTUnwrap(NeuralEngine.copyActiveFloat16Tensor(arr, rows: activeRows, cols: cols))
                let view = try XCTUnwrap(NeuralEngine.StridedCnDeltaView(array: arr, rows: activeRows, cols: cols))
                let readValues: [Double]? = view.withUnsafeReader { cnDelta in
                    var out: [Double] = []
                    out.reserveCapacity(activeRows * cols)
                    for t in 0..<activeRows {
                        for c in 0..<cols {
                            out.append(cnDelta(t, c))
                        }
                    }
                    return out
                }
                XCTAssertEqual(
                    readValues,
                    expected.map(Double.init),
                    "Strided Float16 reader (s2=\(s2)) must match copyActiveFloat16Tensor bit-for-bit"
                )
            }
        }

        // 2. Float32 with padded row stride (s1 > cols, s2 == 1) and non-unit column stride (s1 > cols, s2 == 2)
        for s2 in [1, 2] {
            let totalRows = 5
            let activeRows = 4
            let cols = 12
            let paddedStride1 = 48
            var backing = Array(repeating: Float32(-999.0), count: totalRows * paddedStride1)
            for t in 0..<activeRows {
                for c in 0..<cols {
                    backing[t * paddedStride1 + c * s2] = Float32(t * 100 + c) * -0.0625
                }
            }
            try backing.withUnsafeMutableBytes { raw in
                let arr = try MLMultiArray(
                    dataPointer: raw.baseAddress!,
                    shape: [1, NSNumber(value: totalRows), NSNumber(value: cols)],
                    dataType: .float32,
                    strides: [
                        NSNumber(value: totalRows * paddedStride1),
                        NSNumber(value: paddedStride1),
                        NSNumber(value: s2),
                    ],
                    deallocator: nil
                )
                let expected = try XCTUnwrap(NeuralEngine.copyActiveFloat32Tensor(arr, rows: activeRows, cols: cols))
                let view = try XCTUnwrap(NeuralEngine.StridedCnDeltaView(array: arr, rows: activeRows, cols: cols))
                let readValues: [Double]? = view.withUnsafeReader { cnDelta in
                    var out: [Double] = []
                    out.reserveCapacity(activeRows * cols)
                    for t in 0..<activeRows {
                        for c in 0..<cols {
                            out.append(cnDelta(t, c))
                        }
                    }
                    return out
                }
                XCTAssertEqual(
                    readValues,
                    expected.map(Double.init),
                    "Strided Float32 reader (s2=\(s2)) must match copyActiveFloat32Tensor bit-for-bit"
                )
            }
        }
        #endif
    }

    func testStridedCnDeltaViewRejectsMalformedTensors() throws {
        #if canImport(CoreML)
        // 1. Invalid rank (2D and 4D)
        let arr2D = try MLMultiArray(shape: [4, 8], dataType: .float16)
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: arr2D, rows: 4, cols: 8))

        let arr4D = try MLMultiArray(shape: [1, 1, 4, 8], dataType: .float16)
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: arr4D, rows: 4, cols: 8))

        // 2. Unsupported data types (.int32, .double)
        let arrInt32 = try MLMultiArray(shape: [1, 4, 8], dataType: .int32)
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: arrInt32, rows: 4, cols: 8))

        let arrDouble = try MLMultiArray(shape: [1, 4, 8], dataType: .double)
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: arrDouble, rows: 4, cols: 8))

        // 3. Out-of-bounds shape or non-positive active dimensions
        let validArr = try MLMultiArray(shape: [1, 4, 8], dataType: .float16)
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: validArr, rows: 5, cols: 8))
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: validArr, rows: 4, cols: 9))
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: validArr, rows: 0, cols: 8))
        XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: validArr, rows: 4, cols: 0))

        // 4. Invalid non-positive column stride (s2 == 0), if CoreML permits constructing one
        var backing = Array(repeating: Float32(0), count: 32)
        backing.withUnsafeMutableBytes { raw in
            if let badStrideArr = try? MLMultiArray(
                dataPointer: raw.baseAddress!,
                shape: [1, 4, 8],
                dataType: .float32,
                strides: [32, 8, 0],
                deallocator: nil
            ) {
                XCTAssertNil(NeuralEngine.StridedCnDeltaView(array: badStrideArr, rows: 4, cols: 8))
            }
        }
        #endif
    }

    func testStridedDecoderLatticeMatchesDenseLattice() throws {
        #if canImport(CoreML)
        let lowerBytes = Array("nihc".utf8)
        let L = lowerBytes.count
        let vocabSize = 16
        let paddedStride1 = 32
        let modeBuf = Array(repeating: Float32(-0.5), count: L * 6)
        let spaceBuf = Array(repeating: Float32(-0.2), count: L * 2)
        let tokToID: [Character: Int32] = ["你": 5, "好": 11]
        let spNI: UInt16 = (UInt16(UInt8(ascii: "n")) << 8) | UInt16(UInt8(ascii: "i"))
        let spHC: UInt16 = (UInt16(UInt8(ascii: "h")) << 8) | UInt16(UInt8(ascii: "c"))

        var backing16 = Array(repeating: Float16(-99.0), count: L * paddedStride1)
        backing16[1 * paddedStride1 + 5] = Float16(-0.375)
        backing16[3 * paddedStride1 + 11] = Float16(-0.625)

        try backing16.withUnsafeMutableBytes { raw in
            let arr = try MLMultiArray(
                dataPointer: raw.baseAddress!,
                shape: [1, NSNumber(value: L), NSNumber(value: vocabSize)],
                dataType: .float16,
                strides: [NSNumber(value: L * paddedStride1), NSNumber(value: paddedStride1), 1],
                deallocator: nil
            )
            let denseFP16 = try XCTUnwrap(NeuralEngine.copyActiveFloat16Tensor(arr, rows: L, cols: vocabSize))
            let cnView = try XCTUnwrap(NeuralEngine.StridedCnDeltaView(array: arr, rows: L, cols: vocabSize))

            let stridedLattice = DecoderLattice(
                lowerBytes: lowerBytes,
                modeBuf: modeBuf,
                spaceBuf: spaceBuf,
                cnDeltaView: cnView,
                vocabSize: vocabSize,
                tokToID: tokToID,
                idToFirstScalar: Array(repeating: 0, count: vocabSize),
                spToIDsByKey: [spNI: [5], spHC: [11]],
                initToIDs: [UInt8(ascii: "n"): [5], UInt8(ascii: "h"): [11]],
                softNeighborsByKey: [:],
                decoderLexicon: nil,
                defaultBgLP: -8.5
            )
            let denseLattice = DecoderLattice(
                lowerBytes: lowerBytes,
                modeBuf: modeBuf,
                spaceBuf: spaceBuf,
                cnIsFP16: true,
                cnFP16Buf: denseFP16,
                cnFP32Buf: [],
                vocabSize: vocabSize,
                tokToID: tokToID,
                idToFirstScalar: Array(repeating: 0, count: vocabSize),
                spToIDsByKey: [spNI: [5], spHC: [11]],
                initToIDs: [UInt8(ascii: "n"): [5], UInt8(ascii: "h"): [11]],
                softNeighborsByKey: [:],
                decoderLexicon: nil,
                defaultBgLP: -8.5
            )

            let stridedScore = try XCTUnwrap(stridedLattice.scoreExact("你好"))
            let denseScore = try XCTUnwrap(denseLattice.scoreExact("你好"))
            XCTAssertEqual(stridedScore.score, denseScore.score, accuracy: 1e-12)
            XCTAssertEqual(stridedScore.lexScore, denseScore.lexScore, accuracy: 1e-12)
        }
        #endif
    }
}
