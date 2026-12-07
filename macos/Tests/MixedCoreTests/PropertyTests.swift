import AppKit
import Carbon
import Foundation
import SQLite3
import XCTest
@testable import MixedCore

/// Property-based and invariant regression suite locking every fixed bug so none can silently regress.
final class PropertyTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
    }

    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        try ShuangpinScheme.load(from: repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json"))
    }

    // MARK: - Prop 1: Workspace Tier-2 Collision Guard & Canonical Casing Preservation
    // Guards against: lowercase 2-4 char tokens hijacking Chinese syllables or downgrading proper nouns (`PyTorch` -> `pytorch`).

    func testProp01_WorkspaceTier2CollisionAndCanonicalCasing() throws {
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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
        let scheme = try loadXiaoheScheme()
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

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, disambiguatorWeights: .default)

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

    // MARK: - Prop 7: Exhaustive Pagination Key Router State Machine
    // Guards against: pressing `-` on Page 1 leaking `------` into `rawBuffer`, or `=`/`+` failing on single/multi-page lists.

    func testProp07_PaginationKeyRouterExhaustiveInvariants() {
        let pageSize = 5
        let counts = [1, 2, 5, 6, 10, 11, 23, 45]
        let nextKeys: [(UInt16, String)] = [(24, "="), (69, "+"), (0, "="), (0, "+")]
        let prevKeys: [(UInt16, String)] = [(27, "-"), (78, "-"), (0, "-")]

        for count in counts {
            let totalPages = (count + pageSize - 1) / pageSize
            let lastPageStart = (totalPages - 1) * pageSize

            for sel in 0..<count {
                let currentPage = sel / pageSize

                // Every '=' / '+' press while composing MUST paginate, stay in bounds, and NEVER append a character.
                for (code, ch) in nextKeys {
                    let act = CompositionKeyRouter.route(
                        keyCode: code,
                        characters: ch,
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    guard case .paginate(let nextIdx) = act else {
                        XCTFail("Next-page key (\(code), '\(ch)') must paginate, got \(act)")
                        continue
                    }
                    XCTAssertGreaterThanOrEqual(nextIdx, 0)
                    XCTAssertLessThan(nextIdx, count)
                    XCTAssertEqual(nextIdx % pageSize, 0, "Pagination must land on page start")
                    let expected = (currentPage + 1 < totalPages) ? (currentPage + 1) * pageSize : currentPage * pageSize
                    XCTAssertEqual(nextIdx, expected)

                    // Round-trip invariant: on any non-last page, next -> prev returns to the starting page.
                    if currentPage + 1 < totalPages {
                        let back = CompositionKeyRouter.route(
                            keyCode: 27,
                            characters: "-",
                            hasCommandControlOption: false,
                            isComposing: true,
                            rawBufferLastChar: "e",
                            candidateCount: count,
                            selectedIndex: nextIdx,
                            pageSize: pageSize
                        )
                        XCTAssertEqual(back, .paginate(newSelectedIndex: currentPage * pageSize))
                    }
                }

                // Every '-' press while composing MUST paginate (never append '-' to rawBuffer!), even on page 1!
                for (code, ch) in prevKeys {
                    let act = CompositionKeyRouter.route(
                        keyCode: code,
                        characters: ch,
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    guard case .paginate(let prevIdx) = act else {
                        XCTFail("Prev-page key (\(code), '\(ch)') must paginate (never append '-'), got \(act)")
                        continue
                    }
                    XCTAssertGreaterThanOrEqual(prevIdx, 0)
                    XCTAssertLessThan(prevIdx, count)
                    XCTAssertEqual(prevIdx % pageSize, 0)
                    let expected = max(0, (currentPage - 1) * pageSize)
                    XCTAssertEqual(prevIdx, expected)
                }

                // Last page next-page idempotency.
                if currentPage == totalPages - 1 {
                    let stay = CompositionKeyRouter.route(
                        keyCode: 24,
                        characters: "=",
                        hasCommandControlOption: false,
                        isComposing: true,
                        rawBufferLastChar: "e",
                        candidateCount: count,
                        selectedIndex: sel,
                        pageSize: pageSize
                    )
                    XCTAssertEqual(stay, .paginate(newSelectedIndex: lastPageStart))
                }
            }
        }

        // When NOT composing, '-', '=', '+' pass through untouched so normal typing is unaffected.
        for (code, ch) in (nextKeys + prevKeys) {
            let act = CompositionKeyRouter.route(
                keyCode: code,
                characters: ch,
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                pageSize: pageSize
            )
            XCTAssertEqual(act, .passThrough)
        }

        // Even if candidateCount == 0 while composing, '-' must never append into rawBuffer.
        let zeroCandHyphen = CompositionKeyRouter.route(
            keyCode: 27,
            characters: "-",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 0,
            selectedIndex: 0,
            pageSize: pageSize
        )
        XCTAssertNotEqual(zeroCandHyphen, .appendRawChar("-"))
    }

    // MARK: - Prop 8: macOS IMK Bundle Info.plist, Localization & Vector Template Icon Invariants
    // Guards against: missing `TISInputSourceID` inside mode dict (causing `.MixedInput.MixedInput.xiaohe` mismatch
    // that hides the IME from the menu bar & blanks the icon), missing localized names, low-res raster icon pixelation
    // in the switcher HUD, and opaque box-backed template icons that render as an ugly white block inside the macOS blue cursor pill.

    func testProp08_MacOSBundleMetadataLocalizationAndIconInvariants() throws {
        let appDir = repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp")
        let plistURL = appDir.appendingPathComponent("Info.plist")
        let plistData = try Data(contentsOf: plistURL)
        let plistObj = try PropertyListSerialization.propertyList(from: plistData, format: nil)
        guard let plist = plistObj as? [String: Any] else {
            return XCTFail("Info.plist must be a dictionary")
        }

        guard let topTISID = plist["TISInputSourceID"] as? String, !topTISID.isEmpty else {
            return XCTFail("Info.plist must define top-level TISInputSourceID")
        }
        XCTAssertEqual(
            plist["TISIntendedLanguage"] as? String,
            "zh-Hans",
            "Info.plist must set top-level TISIntendedLanguage = zh-Hans (matching SCIM)"
        )
        XCTAssertEqual(
            plist["TICapsLockLanguageSwitchCapable"] as? Bool,
            true,
            "Info.plist must set TICapsLockLanguageSwitchCapable = true so macOS Caps Lock ABC switching works"
        )
        let repertoire = plist["tsInputMethodCharacterRepertoireKey"] as? [String] ?? []
        XCTAssertEqual(
            repertoire,
            ["Hans"],
            "tsInputMethodCharacterRepertoireKey must exclude 'Latn' so macOS TIS does not mark the IME ASCII-capable and block Caps Lock -> ABC switching"
        )
        guard let modeDict = plist["ComponentInputModeDict"] as? [String: Any],
              let modeList = modeDict["tsInputModeListKey"] as? [String: [String: Any]],
              let orderedModes = modeDict["tsVisibleInputModeOrderedArrayKey"] as? [String],
              !orderedModes.isEmpty else {
            return XCTFail("Info.plist must define non-empty ComponentInputModeDict")
        }

        let resourcesDir = appDir.appendingPathComponent("Resources")

        for modeID in orderedModes {
            guard let cfg = modeList[modeID] else {
                XCTFail("Visible mode '\(modeID)' missing from tsInputModeListKey")
                continue
            }
            // Explicit TISInputSourceID inside each mode dict prevents macOS from synthesizing a double-prefixed ID!
            XCTAssertEqual(
                cfg["TISInputSourceID"] as? String,
                modeID,
                "Mode '\(modeID)' must explicitly set TISInputSourceID == '\(modeID)' to match AppleEnabledInputSources"
            )
            let iconLabels = cfg["TISIconLabels"] as? [String: String]
            XCTAssertEqual(
                iconLabels?["Primary"],
                "m",
                "Mode '\(modeID)' must define TISIconLabels.Primary == 'm' matching the vector icon glyph"
            )
            XCTAssertEqual(cfg["tsInputModeIsVisibleKey"] as? Bool, true)
            let menuIcon = cfg["tsInputModeMenuIconFileKey"] as? String
            let paletteIcon = cfg["tsInputModePaletteIconFileKey"] as? String
            let altIcon = cfg["tsInputModeAlternateMenuIconFileKey"] as? String
            XCTAssertEqual(menuIcon, "icon.pdf")
            XCTAssertEqual(paletteIcon, "icon.pdf")
            XCTAssertEqual(altIcon, "icon.pdf")

            // Every localization must provide a human-readable display name (never raw bundle ID).
            for lproj in ["zh-Hans.lproj", "en.lproj", "Base.lproj"] {
                let stringsURL = resourcesDir.appendingPathComponent("\(lproj)/InfoPlist.strings")
                let dict = NSDictionary(contentsOf: stringsURL) as? [String: String]
                let localized = dict?[modeID]
                XCTAssertNotNil(localized, "\(lproj)/InfoPlist.strings must localize '\(modeID)'")
                XCTAssertFalse(
                    localized?.contains("io.mixedinput.") ?? true,
                    "Localized name in \(lproj) must not expose raw bundle ID"
                )
            }
        }

        // Guard against stale raster icon.tiff coexisting with vector icon.pdf.
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: resourcesDir.appendingPathComponent("icon.tiff").path),
            "Stale raster Resources/icon.tiff must be removed in favor of vector Resources/icon.pdf"
        )

        // Verify icon.pdf is a true scalable vector PDF (22x16 pt) with transparent borderless background
        // (no solid box that would render as a white square inside the macOS blue cursor indicator capsule).
        let iconURL = resourcesDir.appendingPathComponent("icon.pdf")
        guard let img = NSImage(contentsOf: iconURL) else {
            return XCTFail("Failed to load Resources/icon.pdf")
        }
        XCTAssertEqual(img.size.width, 22, accuracy: 0.5, "Input source vector icon must be 22 pt wide")
        XCTAssertEqual(img.size.height, 16, accuracy: 0.5, "Input source vector icon must be 16 pt tall")
        XCTAssertTrue(
            img.representations.contains(where: { $0 is NSPDFImageRep }),
            "icon.pdf must contain an NSPDFImageRep so cursor capsule and switcher HUD render crisply at any scale"
        )

        for scale in [2, 3] {
            let w = 22 * scale
            let h = 16 * scale
            guard let rep = NSBitmapImageRep(
                bitmapDataPlanes: nil,
                pixelsWide: w,
                pixelsHigh: h,
                bitsPerSample: 8,
                samplesPerPixel: 4,
                hasAlpha: true,
                isPlanar: false,
                colorSpaceName: .deviceRGB,
                bytesPerRow: 0,
                bitsPerPixel: 0
            ) else {
                return XCTFail("Failed to allocate bitmap for \(scale)x icon.pdf render check")
            }
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
            img.draw(in: NSRect(x: 0, y: 0, width: w, height: h))
            NSGraphicsContext.restoreGraphicsState()

            // Outer perimeter must be fully transparent (borderless glyph, no filled box background).
            for x in 0..<w {
                let topAlpha = rep.colorAt(x: x, y: 0)?.alphaComponent ?? 1
                let bottomAlpha = rep.colorAt(x: x, y: h - 1)?.alphaComponent ?? 1
                XCTAssertLessThan(topAlpha, 0.05, "icon.pdf @\(scale)x top border must be transparent (no filled box)")
                XCTAssertLessThan(bottomAlpha, 0.05, "icon.pdf @\(scale)x bottom border must be transparent (no filled box)")
            }
            for y in 0..<h {
                let leftAlpha = rep.colorAt(x: 0, y: y)?.alphaComponent ?? 1
                let rightAlpha = rep.colorAt(x: w - 1, y: y)?.alphaComponent ?? 1
                XCTAssertLessThan(leftAlpha, 0.05, "icon.pdf @\(scale)x left border must be transparent (no filled box)")
                XCTAssertLessThan(rightAlpha, 0.05, "icon.pdf @\(scale)x right border must be transparent (no filled box)")
            }

            // Interior must contain crisp monochrome black template glyph pixels without solid-box overfill.
            var opaqueCount = 0
            var nonMonochromeCount = 0
            for y in 0..<h {
                for x in 0..<w {
                    guard let c = rep.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else { continue }
                    if c.alphaComponent > 0.5 {
                        opaqueCount += 1
                        if c.redComponent > 0.15 || c.greenComponent > 0.15 || c.blueComponent > 0.15 {
                            nonMonochromeCount += 1
                        }
                    }
                }
            }
            let coverage = Double(opaqueCount) / Double(w * h)
            XCTAssertGreaterThan(coverage, 0.08, "icon.pdf @\(scale)x glyph must be clearly visible (not blank)")
            XCTAssertLessThan(coverage, 0.50, "icon.pdf @\(scale)x must be a borderless glyph, not a solid filled box (coverage=\(coverage))")
            XCTAssertEqual(nonMonochromeCount, 0, "icon.pdf @\(scale)x template foreground pixels must be monochrome black")
        }
    }

    // MARK: - Prop 9: PostLatticeDisambiguator Determinism & Context Monotonicity
    // Guards against: hash-order tie nondeterminism and broken bidirectional / workspace Tier-2 reranking.

    func testProp09_DisambiguatorDeterminismAndContextMonotonicity() {
        let disambiguator = PostLatticeDisambiguator(weights: .default, gramLM: nil)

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

    // MARK: - Prop 10: Pure English Mode Pass-Through, Caps Lock & Shift-Tap Switcher Invariants

    func testProp10_EnglishModeSwitchAndShiftTapInvariants() {
        // 1. InputMode toggling, badge labels & uniform badge color role (prevents 中/英 color mismatch)
        XCTAssertEqual(InputMode.chineseMixed.toggled, .english)
        XCTAssertEqual(InputMode.english.toggled, .chineseMixed)
        XCTAssertEqual(InputMode.chineseMixed.shortBadgeText, "中")
        XCTAssertEqual(InputMode.english.shortBadgeText, "英")
        let badgeRoles = Set(InputMode.allCases.map(\.badgeColorRole))
        XCTAssertEqual(
            badgeRoles,
            [.primaryLabel],
            "All InputMode badges (中/英) must share a single unified color role"
        )
        let indicatorSourceURL = repoRootURL()
            .appendingPathComponent("macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift")
        if let src = try? String(contentsOf: indicatorSourceURL, encoding: .utf8) {
            XCTAssertTrue(
                src.contains("mode.badgeColorRole"),
                "ModeIndicatorWindowController must derive text color from mode.badgeColorRole"
            )
            XCTAssertFalse(
                src.contains("controlAccentColor"),
                "ModeIndicatorWindowController must not tint 英 differently with controlAccentColor"
            )
        }

        // 2. ShiftTapDetector: clean Left & Right Shift taps toggle; combos, holds, and resets never trigger.
        var detector = ShiftTapDetector(maxTapDuration: 0.8)

        // Clean Left Shift tap
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 10.0))
        XCTAssertTrue(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 10.15))

        // Clean Right Shift tap
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 60, hasShift: true, hasOtherModifiers: false, timestamp: 11.0))
        XCTAssertTrue(detector.handleFlagsChanged(keyCode: 60, hasShift: false, hasOtherModifiers: false, timestamp: 11.20))

        // Shift + keyDown (e.g. typing uppercase 'A' or '!') must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 12.0))
        detector.recordKeyDown()
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 12.18))

        // Shift + Cmd / Ctrl / Opt / Fn must NOT toggle regardless of release order
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 13.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 55, hasShift: true, hasOtherModifiers: true, timestamp: 13.05))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 55, hasShift: true, hasOtherModifiers: false, timestamp: 13.10))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 13.15))

        // Cmd pressed first, then Shift
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: true, timestamp: 14.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: true, timestamp: 14.1))

        // Long Shift hold (> maxTapDuration, e.g. Shift-click) must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 15.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 16.0))

        // Caps Lock alone or Shift + Caps Lock must NOT toggle
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 57, hasShift: false, hasOtherModifiers: false, timestamp: 17.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 18.0))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 57, hasShift: true, hasOtherModifiers: false, timestamp: 18.05))
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 18.10))

        // Reset clears pending state
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: true, hasOtherModifiers: false, timestamp: 19.0))
        detector.reset()
        XCTAssertFalse(detector.handleFlagsChanged(keyCode: 56, hasShift: false, hasOtherModifiers: false, timestamp: 19.1))

        // 3. CompositionKeyRouter in pure English mode passes ALL keys straight through.
        let englishModeSamples: [(UInt16, String)] = [
            (0, "a"), (0, "Z"), (18, "1"), (49, " "), (36, "\r"),
            (51, "\u{8}"), (53, "\u{1B}"), (27, "-"), (24, "="),
            (43, ","), (47, "."), (39, "'"), (39, "\""),
        ]
        for (code, ch) in englishModeSamples {
            let act = CompositionKeyRouter.route(
                keyCode: code,
                characters: ch,
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .english,
                isCapsLockOn: false
            )
            XCTAssertEqual(act, .passThrough, "English mode must pass through key '\(ch)' (\(code))")
        }

        // 4. Caps Lock ON when not composing passes letters and punctuation straight through.
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 0,
                characters: "A",
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .chineseMixed,
                isCapsLockOn: true
            ),
            .passThrough
        )
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 43,
                characters: ",",
                hasCommandControlOption: false,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                inputMode: .chineseMixed,
                isCapsLockOn: true
            ),
            .passThrough
        )

        // 5. SettingsStore.enableShiftToggleEnglish defaults to true and toggles persistently in suite.
        let suiteName = "io.mixedinput.tests.\(UUID().uuidString)"
        let store = SettingsStore(suiteName: suiteName)
        XCTAssertTrue(store.enableShiftToggleEnglish)
        store.enableShiftToggleEnglish = false
        XCTAssertFalse(store.enableShiftToggleEnglish)
        UserDefaults.standard.removePersistentDomain(forName: suiteName)
    }

    // MARK: - Prop 11: TIS Duplicate Registration & Stability Invariants
    // Guards against: macOS 26/27 HIToolbox bug where having the same third-party IME in both
    // `AppleEnabledThirdPartyInputSources` and `AppleEnabledInputSources` makes every filtered
    // `TISCreateInputSourceList` call append another duplicate input mode row in System Settings.

    func testProp11_TISDuplicateRegistrationInvariants() throws {
        // 1. Registration script must include the HIToolbox/inputsources deduplication guard.
        let scriptURL = repoRootURL().appendingPathComponent("scripts/register_input_method.swift")
        let script = try String(contentsOf: scriptURL, encoding: .utf8)
        XCTAssertTrue(
            script.contains("AppleEnabledThirdPartyInputSources") && script.contains("AppleEnabledInputSources"),
            "register_input_method.swift must prune duplicate HIToolbox entries when present in AppleEnabledThirdPartyInputSources"
        )

        // 2. On hosts where MixedInput is installed, repeated filtered TIS queries must never multiply mode entries.
        let modeID = "io.mixedinput.inputmethod.MixedInput.xiaohe"
        let queries = [
            "com.apple.keylayout.ABC",
            modeID,
            "com.apple.keylayout.ABC",
            modeID,
            modeID,
        ]
        var counts: [Int] = []
        for id in queries {
            let filter = [kTISPropertyInputSourceID as String: id] as CFDictionary
            let list = (TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource]) ?? []
            if id == modeID {
                counts.append(list.count)
            }
        }
        if let first = counts.first, first > 0 {
            XCTAssertEqual(first, 1, "Installed MixedInput mode must appear exactly once in TIS (got \(counts))")
            XCTAssertTrue(
                counts.allSatisfy { $0 == first },
                "Repeated filtered TISCreateInputSourceList calls must remain constant without growing duplicates (got \(counts))"
            )
        }
    }

    // MARK: - Prop 12: Persistent User Frequency (熟词记忆) & Custom Phrase (用户自造词) Invariants
    // Guards against: `l` failing to default to `了` or refusing user's correction (`来` <-> `了`),
    // `user_freq` not being preloaded from SQLite across restarts, and user-coined phrases being ignored.

    func testProp12_UserFrequencyPersistenceAndImmediateCorrectionInvariants() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-userfreq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
        let schemaSQL = """
        CREATE TABLE cn_entries (sp_code TEXT NOT NULL, pinyin TEXT NOT NULL, text TEXT NOT NULL, weight INTEGER NOT NULL DEFAULT 100);
        CREATE INDEX idx_cn_sp_code ON cn_entries (sp_code, weight DESC);
        CREATE TABLE en_entries (lower_key TEXT NOT NULL, canonical TEXT NOT NULL, weight INTEGER NOT NULL DEFAULT 100, is_proper_noun INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX idx_en_lower_key ON en_entries (lower_key, weight DESC);
        CREATE TABLE user_freq (raw_code TEXT NOT NULL, selected_text TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1, last_used_ts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (raw_code, selected_text));
        INSERT INTO cn_entries VALUES ('ld', 'lai', '来', 14837007);
        INSERT INTO cn_entries VALUES ('le', 'le', '了', 3481243);
        INSERT INTO cn_entries VALUES ('zd', 'zai', '在', 5000000);
        INSERT INTO cn_entries VALUES ('uu', 'shu', '数', 1000000);
        INSERT INTO cn_entries VALUES ('ru', 'ru', '入', 1000000);
        INSERT INTO cn_entries VALUES ('ih', 'chang', '长', 3100060);
        INSERT INTO cn_entries VALUES ('ci', 'ci', '词', 900000);
        INSERT INTO cn_entries VALUES ('zu', 'zu', '组', 900000);
        INSERT INTO cn_entries VALUES ('zduu', 'zaishu', '在数', 26460);
        INSERT INTO cn_entries VALUES ('ruih', 'ruchang', '入场', 49120);
        INSERT INTO cn_entries VALUES ('uuru', 'shuru', '输入', 500844);
        INSERT INTO cn_entries VALUES ('cizu', 'cizu', '词组', 49350);
        """
        XCTAssertEqual(sqlite3_exec(db, schemaSQL, nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)

        // Session 1: verify baseline (`了` beats `来` on `l`), then apply user corrections & custom phrase.
        do {
            let lexicon = LexiconStore(sqliteURL: dbURL)
            let engine = MixedEngine(scheme: scheme, lexicon: lexicon)

            XCTAssertEqual(engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text, "了")

            // Correcting to `来` (ts=100) then back to `了` (ts=200) must take effect IMMEDIATELY.
            lexicon.recordSelection(rawCode: "l", selectedText: "来", timestamp: 100)
            XCTAssertEqual(
                engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text,
                "来",
                "Correcting `l` to `来` must immediately promote `来` to Top-1"
            )
            lexicon.recordSelection(rawCode: "l", selectedText: "了", timestamp: 200)
            XCTAssertEqual(
                engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text,
                "了",
                "Correcting `l` from `来` to `了` must immediately promote `了` to Top-1"
            )

            // User-coined multi-character phrase not present in `cn_entries` must immediately rank Top-1.
            XCTAssertEqual(engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5).first?.text, "在数入场词组")
            lexicon.recordSelection(rawCode: "zduuruihcizu", selectedText: "在输入长词组", timestamp: 300)
            XCTAssertEqual(
                engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5).first?.text,
                "在输入长词组",
                "User-coined phrase `在输入长词组` must immediately promote to Top-1"
            )
        }

        // Session 2 (fresh LexiconStore simulating app restart / reboot): both corrections MUST persist!
        do {
            let restartedLexicon = LexiconStore(sqliteURL: dbURL)
            let restartedEngine = MixedEngine(scheme: scheme, lexicon: restartedLexicon)

            XCTAssertEqual(
                restartedEngine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text,
                "了",
                "User single-initial correction `l` -> `了` must persist across app restarts"
            )
            XCTAssertEqual(
                restartedEngine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5).first?.text,
                "在输入长词组",
                "User-coined phrase `在输入长词组` must persist across app restarts"
            )
        }
    }

    // MARK: - Prop 13: Incremental Prefix Candidate Selection & Phrase Assembly Invariants
    // Guards against: long compositions (e.g. `zduuruihcizu`) only emitting full-length permutations
    // with no prefix/single-char candidates, making it impossible to assemble desired phrases incrementally.

    func testProp13_PrefixSelectionAndIncrementalPhraseLearningInvariants() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "zd", text: "在", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "zd", text: "再", weight: 3_000_000)
        lexicon.addChineseEntry(spCode: "uu", text: "输", weight: 800_000)
        lexicon.addChineseEntry(spCode: "uu", text: "数", weight: 1_200_000)
        lexicon.addChineseEntry(spCode: "ru", text: "入", weight: 1_000_000)
        lexicon.addChineseEntry(spCode: "ih", text: "长", weight: 3_100_060)
        lexicon.addChineseEntry(spCode: "ih", text: "场", weight: 1_443_226)
        lexicon.addChineseEntry(spCode: "ci", text: "词", weight: 900_000)
        lexicon.addChineseEntry(spCode: "zu", text: "组", weight: 900_000)
        lexicon.addChineseEntry(spCode: "zduu", text: "在数", weight: 26_460)
        lexicon.addChineseEntry(spCode: "ruih", text: "入场", weight: 49_120)
        lexicon.addChineseEntry(spCode: "uuru", text: "输入", weight: 500_844)
        lexicon.addChineseEntry(spCode: "cizu", text: "词组", weight: 49_350)

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon)
        let formatter = MixedTextFormatter()

        // 1. With `includePrefixes: true`, Page 1/2 must include prefix candidates (`在` / `在输入`) alongside full sentences.
        let cands = engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 45, includePrefixes: true)
        XCTAssertFalse(cands.isEmpty)
        XCTAssertFalse(cands[0].isPartial, "Slot 1 must still be a full-sentence candidate")
        let partialCands = cands.filter(\.isPartial)
        XCTAssertFalse(partialCands.isEmpty, "Long composition must offer partial/prefix candidates")
        XCTAssertTrue(
            cands.prefix(8).contains(where: { $0.text == "在" && $0.consumedCodeLength == 2 }),
            "First-syllable single character `在` must be quickly reachable (within top 8, got \(cands.prefix(8).map(\.text)))"
        )

        // 2. Drive CompositionSession incrementally: `在` + `输入` + `长` + `词组` -> `在输入长词组`
        var session = CompositionSession()
        for ch in "zduuruihcizu" { session.append(ch) }

        guard let pickZai = cands.first(where: { $0.text == "在" && $0.consumedCodeLength == 2 }) else {
            return XCTFail("Missing single-char prefix `在`")
        }
        let step1 = session.select(candidate: pickZai, formatter: formatter)
        XCTAssertEqual(step1, .partialLocked(lockedText: "在", remainingRawCode: "uuruihcizu"))
        XCTAssertEqual(
            PreeditFormatter.format(lockedPrefix: session.lockedText(formatter: formatter), remainingRawCode: session.remainingRawCode, candidate: nil),
            "在uu'ru'ih'ci'zu"
        )

        // Next decode on remaining `uuruihcizu` must offer `输入` (consumedCodeLength == 4)
        let cands2 = engine.decode(
            rawCode: session.remainingRawCode,
            context: TypingContext().appendingPrecedingText(session.lockedText(formatter: formatter)),
            limit: 45,
            includePrefixes: true
        )
        guard let pickShuru = cands2.first(where: { $0.text == "输入" && $0.consumedCodeLength == 4 }) else {
            return XCTFail("Missing prefix `输入` for remaining `uuruihcizu`, got \(cands2.prefix(10).map { "\($0.text)(\($0.consumedCodeLength))" })")
        }
        let step2 = session.select(candidate: pickShuru, formatter: formatter)
        XCTAssertEqual(step2, .partialLocked(lockedText: "在输入", remainingRawCode: "ihcizu"))

        // Backspace deletes remaining tail char-by-char, then unlocks last locked prefix (`输入` -> `uuru`)
        var rollbackSession = session
        for _ in 0..<6 { XCTAssertTrue(rollbackSession.backspace()) }
        XCTAssertEqual(rollbackSession.remainingRawCode, "")
        XCTAssertEqual(rollbackSession.lockedText(formatter: formatter), "在输入")
        XCTAssertTrue(rollbackSession.backspace())
        XCTAssertEqual(rollbackSession.lockedText(formatter: formatter), "在")
        XCTAssertEqual(rollbackSession.remainingRawCode, "uuru")

        // Finish selecting `长` + `词组`
        let cands3 = engine.decode(rawCode: session.remainingRawCode, context: TypingContext(), limit: 45, includePrefixes: true)
        guard let pickChang = cands3.first(where: { $0.text == "长" && $0.consumedCodeLength == 2 }) else {
            return XCTFail("Missing prefix `长` for `ihcizu`")
        }
        let step3 = session.select(candidate: pickChang, formatter: formatter)
        XCTAssertEqual(step3, .partialLocked(lockedText: "在输入长", remainingRawCode: "cizu"))

        let cands4 = engine.decode(rawCode: session.remainingRawCode, context: TypingContext(), limit: 45, includePrefixes: true)
        guard let pickCizu = cands4.first(where: { $0.text == "词组" && !$0.isPartial }) else {
            return XCTFail("Missing final candidate `词组` for `cizu`")
        }
        let step4 = session.select(candidate: pickCizu, formatter: formatter)
        guard case .committed(let commitResult) = step4 else {
            return XCTFail("Final selection must commit the assembled phrase")
        }
        XCTAssertEqual(commitResult.text, "在输入长词组")
        XCTAssertEqual(commitResult.fullRawCode, "zduuruihcizu")
        XCTAssertFalse(session.isComposing)
        XCTAssertTrue(commitResult.learnedSelections.contains(LearnedSelection(rawCode: "zduuruihcizu", text: "在输入长词组")))

        // 3. Feed learned selections back into engine: next time `zduuruihcizu` MUST decode to `在输入长词组` at Top-1!
        for item in commitResult.learnedSelections {
            engine.recordSelection(rawCode: item.rawCode, selectedText: item.text)
        }
        let afterLearning = engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5, includePrefixes: true)
        XCTAssertEqual(afterLearning.first?.text, "在输入长词组")

        // 4. Punctuation / focus-loss `commitAll` while a partial candidate is highlighted never drops remaining tail.
        var punctSession = CompositionSession()
        for ch in "zduuruihcizu" { punctSession.append(ch) }
        let punctCommit = punctSession.commitAll(
            highlighted: pickZai,
            fullSpanFallback: afterLearning.first(where: { !$0.isPartial }),
            formatter: formatter
        )
        XCTAssertEqual(punctCommit.text, "在输入长词组")
        XCTAssertFalse(punctSession.isComposing)
    }

    // MARK: - Prop 14: Expandable macOS-Style Candidate Grid Navigation & Windowing Invariants
    // Guards against: pressing ↓ / Tab failing to expand multi-row candidate grid, ↑ on row 0 failing to collapse,
    // or `CandidateGridLayout` ever hiding the active `currentRow` outside its visible row window.

    func testProp14_ExpandableCandidateGridInvariants() {
        let pageSize = 5
        let maxRows = 5

        // 1. Exhaustive CandidateGridLayout invariants across counts, selections, and expand states.
        for count in [1, 3, 5, 6, 12, 25, 45] {
            let totalRows = (count + pageSize - 1) / pageSize
            for sel in 0..<count {
                let collapsed = CandidateGridLayout.compute(
                    candidateCount: count,
                    selectedIndex: sel,
                    pageSize: pageSize,
                    isExpanded: false,
                    maxExpandedRows: maxRows
                )
                XCTAssertFalse(collapsed.isExpanded)
                XCTAssertEqual(collapsed.firstVisibleRow, sel / pageSize)
                XCTAssertEqual(collapsed.lastVisibleRow, sel / pageSize)

                let expanded = CandidateGridLayout.compute(
                    candidateCount: count,
                    selectedIndex: sel,
                    pageSize: pageSize,
                    isExpanded: true,
                    maxExpandedRows: maxRows
                )
                XCTAssertEqual(expanded.isExpanded, totalRows > 1)
                XCTAssertTrue(
                    expanded.visibleRowRange.contains(expanded.currentRow),
                    "Expanded grid window \(expanded.visibleRowRange) must always contain active row \(expanded.currentRow)"
                )
                let visibleCount = expanded.lastVisibleRow - expanded.firstVisibleRow + 1
                XCTAssertEqual(visibleCount, min(totalRows, maxRows))
                XCTAssertGreaterThanOrEqual(expanded.firstVisibleRow, 0)
                XCTAssertLessThan(expanded.lastVisibleRow, totalRows)
            }
        }

        // 2. Down arrow (125) and Tab (48) expand collapsed multi-row candidates and land on Row 2.
        for keyCode: UInt16 in [125, 48] {
            let expand = CompositionKeyRouter.route(
                keyCode: keyCode,
                characters: "",
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "u",
                candidateCount: 23,
                selectedIndex: 1,
                pageSize: pageSize,
                isExpanded: false
            )
            XCTAssertEqual(expand, .setExpanded(expanded: true, newSelectedIndex: 6))
        }

        // 3. In expanded mode: Down moves by +pageSize, Up from Row 2+ moves up staying expanded,
        //    Up from Row 1 -> Row 0 collapses immediately (exact symmetric inverse of Down!),
        //    Up on Row 0 collapses, and Left across Row 1 -> Row 0 boundary collapses too!
        let downInGrid = CompositionKeyRouter.route(
            keyCode: 125,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(downInGrid, .moveSelection(newSelectedIndex: 11))

        let upFromRow2 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 11,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(upFromRow2, .moveSelection(newSelectedIndex: 6))

        let collapseFromRow1 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseFromRow1, .setExpanded(expanded: false, newSelectedIndex: 1))

        let collapseFromRow0 = CompositionKeyRouter.route(
            keyCode: 126,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 2,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseFromRow0, .setExpanded(expanded: false, newSelectedIndex: 2))

        let collapseViaLeft = CompositionKeyRouter.route(
            keyCode: 123,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 5,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(collapseViaLeft, .setExpanded(expanded: false, newSelectedIndex: 4))

        // 4. Number key `3` while focused on Row 2 (index 6) selects item #3 on Row 2 (index 7).
        let pickOnRow2 = CompositionKeyRouter.route(
            keyCode: 20,
            characters: "3",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 23,
            selectedIndex: 6,
            pageSize: pageSize,
            isExpanded: true
        )
        XCTAssertEqual(pickOnRow2, .selectCandidate(index: 7))

        // 5. Single-row candidate lists (<= pageSize) never enter expanded mode on Down arrow.
        let singleRowDown = CompositionKeyRouter.route(
            keyCode: 125,
            characters: "",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "a",
            candidateCount: 4,
            selectedIndex: 0,
            pageSize: pageSize,
            isExpanded: false
        )
        XCTAssertEqual(singleRowDown, .moveSelection(newSelectedIndex: 1))

        // 6. Uniform-column scrollable grid geometry invariants: every row has identical width & equal-width columns,
        //    and vertical scroll document height covers all remaining rows while viewport caps at `maxVisibleGridRows`.
        for count in [6, 12, 25, 45] {
            let m = CandidateGridMetrics.compute(
                totalCandidates: count,
                columns: pageSize,
                topRowNaturalWidth: 340,
                maxGridCellNaturalWidth: 58,
                horizontalPadding: 10,
                minColumnWidth: 62,
                rowHeight: 32,
                maxVisibleGridRows: 4
            )
            let expectedGridRows = (count - pageSize + pageSize - 1) / pageSize
            XCTAssertEqual(m.gridRowCount, expectedGridRows)
            XCTAssertEqual(m.visibleGridRows, min(expectedGridRows, 4))
            XCTAssertEqual(m.panelWidth, m.columnWidth * Double(pageSize) + 20, accuracy: 0.001)
            XCTAssertGreaterThanOrEqual(m.panelWidth, 340)
            XCTAssertEqual(m.documentHeight, Double(expectedGridRows) * 32, accuracy: 0.001)
            XCTAssertEqual(m.viewportHeight, Double(min(expectedGridRows, 4)) * 32, accuracy: 0.001)
            if expectedGridRows > 4 {
                XCTAssertGreaterThan(m.documentHeight, m.viewportHeight, "Overflowing grid must enable vertical scrolling")
            }
        }

        // 7. Rolling 1..pageSize numbers follow the active row exclusively (never stuck on Row 0 when Row 2 is focused).
        for sel in 0..<23 {
            let activeRow = sel / pageSize
            var numberedIndices: [Int] = []
            for idx in 0..<23 {
                let num = CandidateGridMetrics.displayNumber(forCandidateIndex: idx, selectedIndex: sel, pageSize: pageSize)
                if idx / pageSize == activeRow {
                    XCTAssertEqual(num, (idx % pageSize) + 1)
                    numberedIndices.append(idx)
                } else {
                    XCTAssertNil(num, "Non-active row item \(idx) must not display a stale number when selectedIndex=\(sel)")
                }
            }
            let expectedRowLen = min(pageSize, 23 - activeRow * pageSize)
            XCTAssertEqual(numberedIndices.count, expectedRowLen)
        }

        // 8. 7-per-row grid invariants + row indicator presence in CandidateWindowController.
        let sevenPage = 7
        let pickSevenRow2 = CompositionKeyRouter.route(
            keyCode: 26,
            characters: "7",
            hasCommandControlOption: false,
            isComposing: true,
            rawBufferLastChar: "u",
            candidateCount: 30,
            selectedIndex: 8, // Row 1 (indices 7...13)
            pageSize: sevenPage,
            isExpanded: true
        )
        XCTAssertEqual(pickSevenRow2, .selectCandidate(index: 13))
        XCTAssertEqual(CandidateGridMetrics.displayNumber(forCandidateIndex: 13, selectedIndex: 8, pageSize: sevenPage), 7)
        XCTAssertNil(CandidateGridMetrics.displayNumber(forCandidateIndex: 0, selectedIndex: 8, pageSize: sevenPage))

        // 9. Strict Row 0 == Rows 1..N column alignment, dedicated right accessory gutter,
        //    reserved number slot width (zero horizontal shift on row change), and vibrant-safe secondary text contrast.
        let alignedMetrics = CandidateGridMetrics.compute(
            totalCandidates: 49,
            columns: sevenPage,
            topRowNaturalWidth: 0,
            maxGridCellNaturalWidth: 66,
            horizontalPadding: 10,
            rightAccessoryWidth: 56,
            minColumnWidth: 64,
            rowHeight: 32,
            maxVisibleGridRows: 4,
            cellHorizontalInset: 8,
            numberSlotWidth: 10,
            numberTextGap: 4
        )
        XCTAssertEqual(
            alignedMetrics.panelWidth,
            alignedMetrics.columnWidth * Double(sevenPage) + 20 + 56,
            accuracy: 0.001
        )
        for col in 0..<sevenPage {
            let colX = alignedMetrics.columnX(forColumn: col)
            XCTAssertEqual(colX, 10 + Double(col) * alignedMetrics.columnWidth, accuracy: 0.001)
            XCTAssertEqual(
                alignedMetrics.candidateTextOriginX(forColumn: col),
                colX + 8 + 10 + 4,
                accuracy: 0.001,
                "Candidate text X origin must reserve leading number slot width identically on active and inactive rows"
            )
            XCTAssertLessThanOrEqual(
                colX + alignedMetrics.cellWidth(),
                alignedMetrics.rightAccessoryOriginX(),
                "Grid columns must never overlap the top-right page indicator/toggle gutter"
            )
        }

        let candCtrlURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp/CandidateWindowController.swift")
        if let src = try? String(contentsOf: candCtrlURL, encoding: .utf8) {
            XCTAssertTrue(src.contains("static let pageSize = 7"), "CandidateWindowController must show 7 candidates per row")
            XCTAssertTrue(src.contains("makePageIndicatorLabel"), "CandidateWindowController must display row/page indicator")
            XCTAssertTrue(src.contains("effectView.material = .popover"), "CandidateWindowController must use .popover material for crisp contrast over dark windows")
            let codeLines = src.split(separator: "\n", omittingEmptySubsequences: false)
                .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
                .joined(separator: "\n")
            XCTAssertFalse(codeLines.contains("secondaryLabelColor"), "CandidateWindowController must avoid VibrantLight opaque-gray secondaryLabelColor in UI code")
            XCTAssertTrue(src.contains("metrics.columnX(forColumn:"), "Row 0 and grid rows must share identical CandidateGridMetrics column X origins")
        }
    }

    // MARK: - Prop 16: Top-10 Chart Alignment & Proportional Scaling Invariants
    // Guards against: Swift Charts categorical-Y BarMark shifting bars by one row relative to labels or collapsing bar thickness.

    func testProp16_TopWordsBarChartAlignmentAndScalingInvariants() throws {
        // 1. Empty & demoted-only records produce no Top-10 entries.
        let emptyEntries = TopWordBarLayout.buildEntries(from: [], limit: 10)
        XCTAssertTrue(emptyEntries.isEmpty)

        let demotedOnly = [
            UserWordRecord(rawCode: "aa", text: "啊", count: -1, lastUsedTs: 100),
            UserWordRecord(rawCode: "bb", text: "吧", count: 0, lastUsedTs: 200),
        ]
        XCTAssertTrue(TopWordBarLayout.buildEntries(from: demotedOnly, limit: 10).isEmpty)

        // 2. Randomized / tied / overflowing datasets: strict cap at 10, 1-to-1 label/bar pairing, monotonic ratios.
        for countN in [1, 5, 10, 25] {
            var records: [UserWordRecord] = []
            for i in 0..<countN {
                records.append(UserWordRecord(
                    rawCode: "c\(i)",
                    text: "词\(i)",
                    count: (i % 7) + 1,
                    lastUsedTs: Int64(1_700_000_000 + (i * 13) % 50)
                ))
            }
            // Also inject demoted items that must never enter Top 10.
            records.append(UserWordRecord(rawCode: "dem", text: "降权词", count: -1, lastUsedTs: 1_900_000_000))

            let entries = TopWordBarLayout.buildEntries(from: records, limit: 10)
            XCTAssertEqual(entries.count, min(10, countN))
            XCTAssertEqual(Set(entries.map(\.id)).count, entries.count, "Every Top-10 bar row must have a unique ID")

            let maxCount = entries.first?.count ?? 1
            for (idx, entry) in entries.enumerated() {
                XCTAssertEqual(entry.rank, idx + 1)
                XCTAssertEqual(entry.displayLabel, "\(entry.text) (\(entry.rawCode))")
                XCTAssertGreaterThan(entry.count, 0)
                XCTAssertEqual(entry.ratio, Double(entry.count) / Double(maxCount), accuracy: 1e-9)
                if idx == 0 {
                    XCTAssertEqual(entry.ratio, 1.0, accuracy: 1e-9)
                } else {
                    XCTAssertGreaterThanOrEqual(entries[idx - 1].count, entry.count)
                    XCTAssertGreaterThanOrEqual(entries[idx - 1].ratio, entry.ratio)
                }

                let trackWidth = 220.0
                let w = TopWordBarLayout.barWidth(ratio: entry.ratio, availableTrackWidth: trackWidth, minBarWidth: 6)
                XCTAssertGreaterThanOrEqual(w, 6.0)
                XCTAssertLessThanOrEqual(w, trackWidth + 1e-9)
                if idx > 0 {
                    let prevW = TopWordBarLayout.barWidth(ratio: entries[idx - 1].ratio, availableTrackWidth: trackWidth, minBarWidth: 6)
                    XCTAssertGreaterThanOrEqual(prevW, w)
                }
            }
        }

        // 3. Structural guard: ManagerRootView uses aligned TopWordsBarChartCard instead of categorical BarMark.
        let managerViewURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputManager/ManagerRootView.swift")
        let src = try String(contentsOf: managerViewURL, encoding: .utf8)
        XCTAssertTrue(src.contains("TopWordsBarChartCard"), "ManagerRootView must render Top-10 using aligned TopWordsBarChartCard")
        XCTAssertFalse(src.contains("BarMark("), "Misaligned Swift Charts BarMark must not be used for Top-10 rows")
    }

    // MARK: - Prop 17: SQLite & Hotwords Paginated Loading Invariants
    // Guards against: loading/rendering all personal lexicon rows without pagination or dropping/duplicating rows across pages.

    func testProp17_PersonalLexiconSQLiteAndHotwordPaginationInvariants() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed_prop17_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let dbURL = tmpDir.appendingPathComponent("lexicon.sqlite")
        var handle: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbURL.path, &handle), SQLITE_OK)
        guard let db = handle else {
            return XCTFail("Failed to open temp sqlite db")
        }
        defer { sqlite3_close(db) }

        let createSQL = """
        CREATE TABLE user_freq (
            raw_code TEXT NOT NULL,
            selected_text TEXT NOT NULL,
            count INTEGER NOT NULL,
            last_used_ts INTEGER NOT NULL,
            PRIMARY KEY (raw_code, selected_text)
        );
        CREATE TABLE user_context_margin (
            raw_code TEXT NOT NULL,
            text TEXT NOT NULL,
            left_ctx TEXT NOT NULL,
            right_ctx TEXT NOT NULL,
            margin REAL NOT NULL,
            updated_ts INTEGER NOT NULL
        );
        """
        XCTAssertEqual(sqlite3_exec(db, createSQL, nil, nil, nil), SQLITE_OK)

        // Populate 145 realistic records spanning all categories + demoted entries.
        var allRecords: [UserWordRecord] = []
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        var insStmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts) VALUES (?, ?, ?, ?);", -1, &insStmt, nil), SQLITE_OK)
        for i in 0..<145 {
            let mod = i % 5
            let rawCode: String
            let text: String
            let count: Int
            if mod == 0 {
                rawCode = "zw\(i)"
                text = "中文词\(i)"
                count = (i % 19) + 1
            } else if mod == 1 {
                rawCode = "py\(i)"
                text = "PyTorch\(i)"
                count = (i % 17) + 1
            } else if mod == 2 {
                rawCode = "up\(i)"
                text = "U盘\(i)"
                count = (i % 13) + 1
            } else if mod == 3 {
                rawCode = "dm\(i)"
                text = "降权\(i)"
                count = -1
            } else {
                rawCode = "ts\(i)"
                text = "测试\(i)"
                count = (i % 23) + 1
            }
            let ts = Int64(1_700_000_000 + (i * 37) % 1000)
            allRecords.append(UserWordRecord(rawCode: rawCode, text: text, count: count, lastUsedTs: ts))

            sqlite3_reset(insStmt)
            sqlite3_clear_bindings(insStmt)
            _ = rawCode.withCString { sqlite3_bind_text(insStmt, 1, $0, -1, transient) }
            _ = text.withCString { sqlite3_bind_text(insStmt, 2, $0, -1, transient) }
            sqlite3_bind_int64(insStmt, 3, Int64(count))
            sqlite3_bind_int64(insStmt, 4, ts)
            XCTAssertEqual(sqlite3_step(insStmt), SQLITE_DONE)
        }
        sqlite3_finalize(insStmt)

        for j in 0..<12 {
            let sql = "INSERT INTO user_context_margin VALUES ('c\(j)', 't\(j)', 'l', 'r', 1.0, 100);"
            XCTAssertEqual(sqlite3_exec(db, sql, nil, nil, nil), SQLITE_OK)
        }

        // 1. Summary KPIs match ground truth.
        let summary = PersonalLexiconQueryEngine.fetchSummary(fromDatabaseAt: dbURL, topLimit: 10)
        let activeTruth = allRecords.filter { !$0.isDemoted }
        let demotedTruth = allRecords.filter { $0.isDemoted }
        XCTAssertEqual(summary.totalWordCount, allRecords.count)
        XCTAssertEqual(summary.activeWordCount, activeTruth.count)
        XCTAssertEqual(summary.demotedWordCount, demotedTruth.count)
        XCTAssertEqual(summary.totalSelections, activeTruth.reduce(0) { $0 + $1.count })
        XCTAssertEqual(summary.contextMemoryCount, 12)
        XCTAssertEqual(summary.topWords, TopWordBarLayout.buildEntries(from: activeTruth, limit: 10))

        // 2. Exhaustive pagination invariants across filters, sorts, queries, and page sizes.
        for scope in UserWordFilterScope.allCases {
            for sort in UserWordSortMode.allCases {
                for query in ["", "py", "U盘", "none_match"] {
                    let qLower = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    let expected = allRecords.filter { item in
                        switch scope {
                        case .all: break
                        case .chinese: if item.isDemoted || item.category != .chinese { return false }
                        case .english: if item.isDemoted || item.category != .english { return false }
                        case .mixed: if item.isDemoted || item.category != .mixed { return false }
                        case .demoted: if !item.isDemoted { return false }
                        }
                        if !qLower.isEmpty {
                            return item.text.lowercased().contains(qLower) || item.rawCode.contains(qLower)
                        }
                        return true
                    }.sorted { lhs, rhs in
                        switch sort {
                        case .frequency:
                            if lhs.count != rhs.count { return lhs.count > rhs.count }
                            if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                            if lhs.text != rhs.text { return lhs.text < rhs.text }
                            return lhs.rawCode < rhs.rawCode
                        case .recent:
                            if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                            if lhs.count != rhs.count { return lhs.count > rhs.count }
                            if lhs.text != rhs.text { return lhs.text < rhs.text }
                            return lhs.rawCode < rhs.rawCode
                        case .code:
                            if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
                            if lhs.count != rhs.count { return lhs.count > rhs.count }
                            return lhs.text < rhs.text
                        }
                    }

                    for pageSize in [7, 30, 50] {
                        let firstPage = PersonalLexiconQueryEngine.fetchPage(
                            fromDatabaseAt: dbURL,
                            query: query,
                            filter: scope,
                            sort: sort,
                            pageIndex: 0,
                            pageSize: pageSize
                        )
                        XCTAssertEqual(firstPage.totalItems, expected.count)
                        let expectedTotalPages = max(1, (expected.count + pageSize - 1) / pageSize)
                        XCTAssertEqual(firstPage.totalPages, expectedTotalPages)

                        var collected: [UserWordRecord] = []
                        var nextStart = 1
                        for p in 0..<firstPage.totalPages {
                            let page = PersonalLexiconQueryEngine.fetchPage(
                                fromDatabaseAt: dbURL,
                                query: query,
                                filter: scope,
                                sort: sort,
                                pageIndex: p,
                                pageSize: pageSize
                            )
                            XCTAssertEqual(page.pageIndex, p)
                            XCTAssertLessThanOrEqual(page.items.count, pageSize)
                            if expected.isEmpty {
                                XCTAssertTrue(page.items.isEmpty)
                                XCTAssertNil(page.displayRange)
                            } else if let range = page.displayRange {
                                XCTAssertEqual(range.lowerBound, nextStart)
                                XCTAssertEqual(range.count, page.items.count)
                                nextStart = range.upperBound + 1
                            } else {
                                XCTFail("Non-empty page must have displayRange")
                            }
                            collected.append(contentsOf: page.items)
                        }
                        XCTAssertEqual(collected, expected, "Concatenated pages must match full sorted/filtered set for scope=\(scope) sort=\(sort) query=\(query)")

                        // Clamping out-of-range page index
                        let overflowPage = PersonalLexiconQueryEngine.fetchPage(
                            fromDatabaseAt: dbURL,
                            query: query,
                            filter: scope,
                            sort: sort,
                            pageIndex: 999,
                            pageSize: pageSize
                        )
                        XCTAssertEqual(overflowPage.pageIndex, expectedTotalPages - 1)
                    }
                }
            }
        }

        // 3. Hotword array slicing invariants.
        for total in [0, 1, 27, 50, 103] {
            let items = Array(0..<total)
            for pageSize in [10, 20, 50] {
                let first = Paginator.slice(items, pageIndex: -3, pageSize: pageSize)
                XCTAssertEqual(first.pageIndex, 0)
                let last = Paginator.slice(items, pageIndex: 999, pageSize: pageSize)
                XCTAssertEqual(last.pageIndex, first.totalPages - 1)
                var merged: [Int] = []
                for p in 0..<first.totalPages {
                    let page = Paginator.slice(items, pageIndex: p, pageSize: pageSize)
                    XCTAssertLessThanOrEqual(page.items.count, pageSize)
                    merged.append(contentsOf: page.items)
                }
                XCTAssertEqual(merged, items)
            }
        }
    }

    // MARK: - Prop 18: Custom Hotwords Scrollability & Nested-Scroll Isolation Invariants
    // Guards against: nested horizontal ScrollViews inside vertical lists swallowing scroll-wheel events on macOS.

    func testProp18_CustomHotwordsScrollabilityAndFlowLayoutInvariants() throws {
        // 1. AliasFlowGeometry places all pills inside container width without overlaps or horizontal scroll need.
        let sampleWidths: [[Double]] = [
            [48],
            [52, 64, 78, 92],
            [120, 110, 95, 88, 140, 60, 75, 130],
            [400], // Single pill wider than container clamps safely to maxWidth
        ]
        for widths in sampleWidths {
            let sizes = widths.map { (width: $0, height: 20.0) }
            for maxWidth in [120.0, 260.0, 420.0] {
                let layout = AliasFlowGeometry.layout(
                    itemSizes: sizes,
                    maxWidth: maxWidth,
                    horizontalSpacing: 6,
                    verticalSpacing: 5
                )
                XCTAssertEqual(layout.placements.count, sizes.count)
                for p in layout.placements {
                    XCTAssertGreaterThanOrEqual(p.x, 0)
                    XCTAssertGreaterThanOrEqual(p.y, 0)
                    XCTAssertLessThanOrEqual(p.x + p.width, maxWidth + 0.001)
                    XCTAssertLessThanOrEqual(p.y + p.height, layout.totalHeight + 0.001)
                }
                for i in 0..<layout.placements.count {
                    for j in (i + 1)..<layout.placements.count {
                        let a = layout.placements[i]
                        let b = layout.placements[j]
                        let overlapX = a.x < b.x + b.width - 0.001 && b.x < a.x + a.width - 0.001
                        let overlapY = a.y < b.y + b.height - 0.001 && b.y < a.y + a.height - 0.001
                        XCTAssertFalse(overlapX && overlapY, "Flow layout pills must never overlap")
                    }
                }
            }
        }

        // 2. Structural guard: no nested ScrollView(.horizontal) inside vertical tables, and bounded window sizing.
        let managerViewURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputManager/ManagerRootView.swift")
        let managerViewSrc = try String(contentsOf: managerViewURL, encoding: .utf8)
        XCTAssertFalse(
            managerViewSrc.contains("ScrollView(.horizontal"),
            "Rows inside vertical tables must not embed ScrollView(.horizontal), which swallows vertical scrollWheel events on macOS"
        )
        XCTAssertTrue(managerViewSrc.contains("ScrollView(.vertical"))
        XCTAssertTrue(managerViewSrc.contains("AliasFlowLayout"))
        XCTAssertTrue(managerViewSrc.contains("PaginationFooterBar"))

        let managerAppURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputManager/ManagerApp.swift")
        let managerAppSrc = try String(contentsOf: managerAppURL, encoding: .utf8)
        XCTAssertTrue(
            managerAppSrc.contains("sizingOptions = [.minSize]"),
            "NSHostingController must bound window sizing so vertical ScrollView scrolls instead of expanding the window"
        )
    }

    // MARK: - Prop 15: Candidate Consumed-Length Strict Monotonicity Invariant
    // Guards against: full-length sentences reappearing on later pages (e.g. Page 5) after shorter prefixes
    // and single characters. Candidates with `includePrefixes: true` must always decrease monotonically in length.

    func testProp15_CandidateConsumedLengthMonotonicityInvariant() throws {
        let scheme = try loadXiaoheScheme()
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

    // MARK: - Prop 19: Home-Row Quick-Select Removal & Punctuation Routing Invariant
    // Guards against: `;` or `'` hijacking candidate selection instead of routing as normal punctuation while composing.

    func testProp19_HomeRowQuickSelectRemovedAndPunctuationRoutingInvariant() throws {
        for expanded in [false, true] {
            for count in [1, 3, 7, 15] {
                for selected in [0, min(1, count - 1), min(7, count - 1)] {
                    for (keyCode, ch): (UInt16, Character) in [(41, ";"), (39, "'")] {
                        let act = CompositionKeyRouter.route(
                            keyCode: keyCode,
                            characters: String(ch),
                            hasCommandControlOption: false,
                            isComposing: true,
                            rawBufferLastChar: "a",
                            candidateCount: count,
                            selectedIndex: selected,
                            pageSize: 7,
                            inputMode: .chineseMixed,
                            isExpanded: expanded
                        )
                        XCTAssertEqual(
                            act,
                            .handlePunctuation(ch),
                            "Key '\(ch)' while composing must route as punctuation rather than quick-selecting a candidate"
                        )
                    }
                }
            }
        }

        let controllerURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp/MixedInputController.swift")
        let controllerSrc = try String(contentsOf: controllerURL, encoding: .utf8)
        XCTAssertFalse(controllerSrc.contains("主行快选"))
        XCTAssertFalse(controllerSrc.contains("toggleHomeRowQuickSelect"))

        let settingsURL = repoRootURL().appendingPathComponent("macos/Sources/MixedCore/Config/SettingsStore.swift")
        let settingsSrc = try String(contentsOf: settingsURL, encoding: .utf8)
        XCTAssertFalse(settingsSrc.contains("enableHomeRowQuickSelect"))
    }

    // MARK: - Prop 20: IMK Menu Titles Concise & No-Ellipsis Invariant
    // Guards against: jargon, wordy permission/logging labels, or trailing ellipses returning to the IMK menu.

    func testProp20_MenuLabelsConciseAndNoEllipsisInvariant() throws {
        let controllerURL = repoRootURL().appendingPathComponent("macos/Sources/MixedInputApp/MixedInputController.swift")
        let src = try String(contentsOf: controllerURL, encoding: .utf8)
        guard let menuStart = src.range(of: "override func menu() -> NSMenu!"),
              let menuEnd = src.range(of: "return menu", range: menuStart.upperBound..<src.endIndex) else {
            return XCTFail("Could not locate menu() in MixedInputController.swift")
        }
        let menuBody = String(src[menuStart.lowerBound..<menuEnd.upperBound])

        XCTAssertFalse(menuBody.contains("…"), "Menu items must not contain ellipsis '…'")
        XCTAssertFalse(menuBody.contains("..."), "Menu items must not contain '...'")
        for jargon in ["盘古之白", "语境自适应", "纠错样本", "深度上下文", "直接上屏"] {
            XCTAssertFalse(menuBody.contains(jargon), "Menu items must avoid jargon '\(jargon)'")
        }
        for expected in [
            "中英混输模式",
            "纯英文模式（直接输入英文）",
            "轻按 Shift 切换中/英文",
            "中英文之间自动加空格",
            "自动匹配中/英文标点",
            "连按两次标点切换中/英样式",
            "按键容错与拼写纠错",
            "个人词库与统计",
            "自定义常用词",
            "记录本地纠错日志",
            "辅助功能权限（已开启）",
            "开启辅助功能权限",
        ] {
            XCTAssertTrue(menuBody.contains(expected), "Expected concise menu item '\(expected)'")
        }
    }
}
