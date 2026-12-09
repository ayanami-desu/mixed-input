import Foundation
import SQLite3
import XCTest
@testable import MixedCore

/// Regression and property tests guarding against:
/// 1. P0-1: Single-character `user_freq` × `user_context_margin` double-boosting shattering 2-char phrases
///    (`实现`, `开始`, `措施`, `提示`, `重试`, `使用`, `同时`, `正式`, `尝试`, `延时`, `针对`, `对于`,
///    `除了`, `合格`, `日期`, `优先`, `坏的`, `中的`) or swamping `RimeGramLM` (`把/吧`).
/// 2. P1-1: Single initial `l` defaulting to `了` (`dvl` -> `对了`), low-frequency/non-tech 3-letter
///    English tokens (`soy`, `Ann`, `TCL`, `nil`) not outranking high-frequency 4-code Chinese incomplete
///    prefixes (`所有`/`所以`, `按钮`, `讨论`, `你来`) in balanced/chineseHeavy modes, and high-frequency
///    tech 3-letter tokens (`bug`, `api`, `git`, `log`, `tcp`, `dns`, `sql`, `llm`, `gpu`, `cpu`, `ssh`)
///    beating incomplete 2+1 Chinese splits (`eexkbug` -> `恶性 bug`).
final class AdaptiveMemoryGuardTests: XCTestCase {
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

    private func makeRealisticLexiconAndMemory(dbURL: URL? = nil) -> (LexiconStore, UserMemory) {
        let lexicon = LexiconStore()
        let cnEntries: [(String, String, Int)] = [
            // Single-character Chinese entries (realistic rime-ice weights)
            ("ui", "是", 31_422_712), ("ui", "时", 8_207_119), ("de", "的", 76_938_354),
            ("de", "得", 7_186_260), ("le", "了", 3_481_243), ("ld", "来", 14_837_007),
            ("li", "里", 7_329_328), ("dv", "对", 6_195_038), ("he", "和", 6_252_031),
            ("ri", "日", 1_944_999), ("xm", "先", 1_662_684), ("xm", "现", 1_161_139),
            ("qi", "起", 5_819_918), ("qi", "期", 647_443), ("qi", "器", 200_000),
            ("kd", "开", 4_346_834), ("co", "错", 839_927), ("ti", "提", 1_026_285),
            ("is", "充", 409_223), ("is", "重", 114_049), ("ys", "用", 3_170_468),
            ("ts", "同", 2_614_683), ("vg", "正", 2_933_903), ("vg", "整", 911_668),
            ("ih", "长", 3_100_060), ("yj", "眼", 3_495_315), ("vf", "真", 3_314_815),
            ("yu", "与", 2_104_552), ("iu", "出", 2_294_943), ("iu", "处", 1_626_691),
            ("ge", "个", 14_789_406), ("yz", "有", 17_847_013), ("hk", "坏", 365_836),
            ("hk", "怀", 60_703), ("vs", "中", 7_680_869), ("vs", "重", 1_900_814),
            ("ba", "把", 3_798_288), ("ba", "吧", 2_403_165), ("wo", "我", 29_569_261),
            ("uz", "手", 2_145_966), ("ds", "动", 2_394_310), ("uj", "删", 150_000),
            ("bu", "不", 2_985_809), ("gd", "改", 1_700_000),
            // Two-character & multi-character Chinese entries
            ("uixm", "实现", 1_062_326), ("kdui", "开始", 502_439), ("coui", "措施", 500_742),
            ("tiui", "提示", 50_486), ("isui", "重试", 28_500), ("uiys", "使用", 504_528),
            ("tsui", "同时", 503_344), ("vgui", "正式", 500_656), ("ihui", "尝试", 500_255),
            ("yjui", "延时", 70_195), ("vfdv", "针对", 500_789), ("dvyu", "对于", 502_344),
            ("iule", "除了", 50_106), ("hege", "合格", 500_357), ("riqi", "日期", 501_327),
            ("yzxm", "优先", 500_272), ("hkde", "坏的", 58_000), ("vsde", "中的", 9_307),
            ("dvle", "对了", 205_865), ("uzds", "手动", 180_000), ("ujiu", "删除", 220_000),
            ("eexk", "恶性", 67_420), ("bugo", "不过", 501_600), ("soyz", "所有", 502_652),
            ("soyi", "所以", 502_905), ("annq", "按钮", 500_353), ("tcly", "讨论", 500_727),
            ("nild", "你来", 105_295),
        ]
        for (code, text, weight) in cnEntries { lexicon.addChineseEntry(spCode: code, text: text, weight: weight) }

        let enEntries: [(String, String, Int, Bool)] = [
            ("soy", "soy", 5_000, false), ("ann", "Ann", 5_000, true), ("tcl", "TCL", 5_000, true),
            ("nil", "nil", 5_000, false), ("bug", "bug", 5_000, false), ("api", "API", 12_000, true),
            ("git", "git", 12_000, false), ("log", "log", 5_000, false), ("tcp", "TCP", 12_000, true),
            ("dns", "DNS", 12_000, true), ("sql", "SQL", 12_000, true), ("llm", "LLM", 12_000, true),
            ("gpu", "GPU", 12_000, true), ("cpu", "CPU", 12_000, true), ("ssh", "SSH", 12_000, true),
        ]
        for (key, canonical, weight, isProper) in enEntries {
            lexicon.addEnglishEntry(key: key, canonical: canonical, weight: weight, isProperNoun: isProper)
        }

        let memory = UserMemory(sqliteURL: dbURL, hanziToCodes: lexicon.phoneticMap())
        return (lexicon, memory)
    }

    func testRepeatedSingleCharSelectionsNeverShatterTwoCharWords() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-p01-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("user.sqlite")
        let (lexicon, memory) = makeRealisticLexiconAndMemory(dbURL: dbURL)
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, userMemory: memory, gramLM: gramLM)

        // Simulate 1+ days of heavy single-char selections (20x routine commits + mistake-driven corrections).
        let singleCharHabits: [(code: String, chosen: String, skipped: [String], count: Int)] = [
            ("ui", "是", [], 20),
            ("de", "的", [], 20),
            ("le", "了", [], 20),
            ("dv", "对", [], 20),
            ("he", "和", [], 10),
            ("ri", "日", [], 10),
            ("xm", "先", [], 10),
            ("qi", "器", ["起", "期"], 5), // mistake-driven rare homophone!
            ("yu", "与", [], 10),
            ("iu", "处", ["出"], 10),
            ("ge", "个", [], 10),
            ("yz", "有", [], 10),
            ("hk", "怀", ["坏"], 10),
            ("vs", "重", ["中"], 10),
            ("is", "充", [], 10),
            ("kd", "开", [], 10),
            ("co", "错", [], 10),
            ("ti", "提", [], 10),
            ("ys", "用", [], 10),
            ("ts", "同", [], 10),
            ("vg", "整", ["正"], 10),
            ("ih", "长", [], 10),
            ("yj", "眼", [], 10),
            ("vf", "真", [], 10),
        ]
        for item in singleCharHabits {
            for _ in 0..<item.count {
                engine.recordSelectionWithFeedback(
                    rawCode: item.code,
                    chosenText: item.chosen,
                    skippedTopTexts: item.skipped,
                    precedingText: "",
                    appPrior: .balanced
                )
            }
        }

        // Every 2-char Chinese word from the friction logs MUST remain intact at Top-1.
        let expectedTwoCharWords: [(code: String, expected: String)] = [
            ("uixm", "实现"),
            ("kdui", "开始"),
            ("coui", "措施"),
            ("tiui", "提示"),
            ("isui", "重试"),
            ("uiys", "使用"),
            ("tsui", "同时"),
            ("vgui", "正式"),
            ("ihui", "尝试"),
            ("yjui", "延时"),
            ("vfdv", "针对"),
            ("dvyu", "对于"),
            ("iule", "除了"),
            ("hege", "合格"),
            ("riqi", "日期"),
            ("yzxm", "优先"),
            ("hkde", "坏的"),
            ("vsde", "中的"),
        ]
        for pair in expectedTwoCharWords {
            let top = engine.decode(rawCode: pair.code, context: TypingContext(), limit: 5).first?.text
            XCTAssertEqual(top, pair.expected, "Single-char habit must never shatter '\(pair.code)' -> '\(pair.expected)', got '\(top ?? "nil")'")
        }
    }

    func testStaleLegacySingleCharUnconditionedMarginsAreCappedAndIgnoredInMultiSyllableDecode() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-stale-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("user.sqlite")
        let (lexicon, _) = makeRealisticLexiconAndMemory()

        // Inject stale +6.0 unconditioned single-char margins directly into SQLite (simulating pre-fix DB).
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
        let nowTs = Int64(Date().timeIntervalSince1970)
        let injectSQL = """
        CREATE TABLE IF NOT EXISTS user_context_margin (
            app_scope TEXT NOT NULL,
            prev_token TEXT NOT NULL,
            raw_code TEXT NOT NULL,
            text TEXT NOT NULL,
            margin REAL NOT NULL,
            count INTEGER NOT NULL,
            last_used_ts INTEGER NOT NULL,
            PRIMARY KEY (app_scope, prev_token, raw_code, text)
        );
        INSERT INTO user_context_margin VALUES ('balanced', '', 'ui', '是', 6.0, 14, \(nowTs));
        INSERT INTO user_context_margin VALUES ('global', '', 'ui', '是', 2.4, 14, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'de', '的', 6.0, 23, \(nowTs));
        INSERT INTO user_context_margin VALUES ('global', '', 'de', '的', 2.4, 23, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'vs', '重', 6.0, 10, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'ri', '日', 5.0, 5, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'qi', '器', 5.0, 5, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'xm', '先', 3.1, 5, \(nowTs));
        """
        XCTAssertEqual(sqlite3_exec(db, injectSQL, nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)

        let memory = UserMemory(sqliteURL: dbURL, hanziToCodes: lexicon.phoneticMap())
        let snap = memory.snapshot()
        // Standalone unconditioned single-char bonus must stay capped <= 1.2 even on stale DB rows.
        let unconditioned = snap.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced)
        XCTAssertLessThanOrEqual(unconditioned, 1.2 + 1e-6)
        // With bigramOnly=true (used by multi-syllable decode), unconditioned single-char margin must be 0.0.
        XCTAssertEqual(
            snap.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced, bigramOnly: true),
            0.0,
            accuracy: 1e-9
        )

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, userMemory: memory)
        XCTAssertEqual(engine.decode(rawCode: "vsde", context: TypingContext(), limit: 5).first?.text, "中的")
        XCTAssertEqual(engine.decode(rawCode: "riqi", context: TypingContext(), limit: 5).first?.text, "日期")
        XCTAssertEqual(engine.decode(rawCode: "uixm", context: TypingContext(), limit: 5).first?.text, "实现")
    }

    func testAdaptiveMemoryMistakeDrivenSingleCharAndPreservedBigramAndMultiCharLearning() {
        let memory = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        // Routine single-char commit (no skipped candidates, no preceding token) must NOT inflate unconditioned margin.
        for _ in 0..<10 {
            memory.recordSelectionWithFeedback(
                rawCode: "de",
                chosenText: "的",
                skippedTopTexts: [],
                precedingText: "",
                appPrior: .balanced,
                now: now
            )
        }
        XCTAssertEqual(
            memory.snapshot().contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced, now: now),
            0.0,
            accuracy: 1e-9
        )

        // Mistake-driven single-char correction (skipped non-empty) learns, but stays capped <= 1.2 unconditioned.
        for _ in 0..<5 {
            memory.recordSelectionWithFeedback(
                rawCode: "ba",
                chosenText: "吧",
                skippedTopTexts: ["把"],
                precedingText: "",
                appPrior: .balanced,
                now: now
            )
        }
        let capped = memory.snapshot().contextMarginBonus(rawCode: "ba", text: "吧", precedingText: "", appPrior: .balanced, now: now)
        XCTAssertGreaterThan(capped, 0.0)
        XCTAssertLessThanOrEqual(capped, 1.2 + 1e-6)

        // Bigram-scoped single-char learning (with precedingText) continues to learn strongly.
        for _ in 0..<3 {
            memory.recordSelectionWithFeedback(
                rawCode: "ba",
                chosenText: "吧",
                skippedTopTexts: ["把"],
                precedingText: "那就走",
                appPrior: .balanced,
                now: now
            )
        }
        let bigramBonus = memory.snapshot().contextMarginBonus(
            rawCode: "ba",
            text: "吧",
            precedingText: "那就走",
            appPrior: .balanced,
            now: now,
            bigramOnly: true
        )
        XCTAssertGreaterThan(bigramBonus, 2.0)

        // Multi-char (rawCode >= 3) margin learning remains full-strength even without skippedTopTexts.
        for _ in 0..<3 {
            memory.recordSelectionWithFeedback(
                rawCode: "isui",
                chosenText: "重试",
                skippedTopTexts: [],
                precedingText: "",
                appPrior: .balanced,
                now: now
            )
        }
        XCTAssertGreaterThan(
            memory.snapshot().contextMarginBonus(rawCode: "isui", text: "重试", precedingText: "", appPrior: .balanced, now: now),
            2.5
        )
    }

    func testSingleCharCorrectionAndParticleLDefault() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, memory) = makeRealisticLexiconAndMemory()
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, userMemory: memory, gramLM: gramLM)

        // P1-1: `l` defaults to `了`, `dvl` prefers `对了`, and trailing-`l` odd code `wouzdsujiul` prefers `了` over `来`.
        XCTAssertEqual(engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text, "了")
        XCTAssertEqual(engine.decode(rawCode: "dvl", context: TypingContext(), limit: 5).first?.text, "对了")
        let trailingL = engine.decode(rawCode: "wouzdsujiul", context: TypingContext(), limit: 5).first?.text ?? ""
        XCTAssertTrue(trailingL.hasSuffix("了"), "Trailing-l odd code should end with '了', got '\(trailingL)'")
        XCTAssertFalse(trailingL.hasSuffix("来"), "Trailing-l odd code must not misfire as '来', got '\(trailingL)'")

        // User correction on single char (`l` -> `来` -> `了`, and `ba` -> `吧`) works cleanly even with RimeGramLM.
        engine.recordSelectionWithFeedback(
            rawCode: "l",
            chosenText: "来",
            skippedTopTexts: ["了"],
            precedingText: "",
            appPrior: .balanced
        )
        XCTAssertEqual(engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text, "来")
        engine.recordSelectionWithFeedback(
            rawCode: "l",
            chosenText: "了",
            skippedTopTexts: ["来"],
            precedingText: "",
            appPrior: .balanced
        )
        XCTAssertEqual(engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text, "了")

        // `ba` with context correction to `吧` beats `把`.
        engine.recordSelectionWithFeedback(
            rawCode: "ba",
            chosenText: "吧",
            skippedTopTexts: ["把"],
            precedingText: "我们走",
            appPrior: .balanced
        )
        XCTAssertEqual(
            engine.decode(rawCode: "ba", context: TypingContext(precedingText: "我们走"), limit: 5).first?.text,
            "吧"
        )
    }

    func testThreeLetterNonTechEnglishVsHighFreqChineseAndTechEnglish() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, _) = makeRealisticLexiconAndMemory()
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, gramLM: gramLM)

        // Low-freq / non-tech lowercase 3-letter English must NOT beat high-freq 4-code Chinese prefixes in balanced/chineseHeavy.
        for prior in [AppLanguagePrior.balanced, .chineseHeavy] {
            let soyTop = engine.decode(rawCode: "soy", context: TypingContext(appPrior: prior), limit: 5).first?.text
            XCTAssertTrue(soyTop == "所以" || soyTop == "所有", "Expected 所以/所有 for 'soy' in \(prior), got '\(soyTop ?? "nil")'")

            let annTop = engine.decode(rawCode: "ann", context: TypingContext(appPrior: prior), limit: 5).first?.text
            XCTAssertEqual(annTop, "按钮", "Expected 按钮 for 'ann' in \(prior), got '\(annTop ?? "nil")'")

            let tclTop = engine.decode(rawCode: "tcl", context: TypingContext(appPrior: prior), limit: 5).first?.text
            XCTAssertEqual(tclTop, "讨论", "Expected 讨论 for 'tcl' in \(prior), got '\(tclTop ?? "nil")'")

            let nilTop = engine.decode(rawCode: "nil", context: TypingContext(appPrior: prior), limit: 5).first?.text
            XCTAssertEqual(nilTop, "你来", "Expected 你来 for 'nil' in \(prior), got '\(nilTop ?? "nil")'")
        }

        // Still allowed in englishHeavy or explicit uppercase!
        XCTAssertEqual(engine.decode(rawCode: "soy", context: TypingContext(appPrior: .englishHeavy), limit: 5).first?.text, "soy")
        XCTAssertEqual(engine.decode(rawCode: "ann", context: TypingContext(appPrior: .englishHeavy), limit: 5).first?.text, "Ann")
        XCTAssertEqual(engine.decode(rawCode: "tcl", context: TypingContext(appPrior: .englishHeavy), limit: 5).first?.text, "TCL")
        XCTAssertEqual(engine.decode(rawCode: "nil", context: TypingContext(appPrior: .englishHeavy), limit: 5).first?.text, "nil")
        XCTAssertEqual(engine.decode(rawCode: "Ann", context: TypingContext(appPrior: .balanced), limit: 5).first?.text, "Ann")
        XCTAssertEqual(engine.decode(rawCode: "TCL", context: TypingContext(appPrior: .balanced), limit: 5).first?.text, "TCL")

        // High-freq tech 3-letter tokens MUST beat incomplete 2+1 Chinese splits!
        XCTAssertEqual(
            engine.decode(rawCode: "eexkbug", context: TypingContext(appPrior: .balanced), limit: 5).first?.text,
            "恶性 bug"
        )
        let expectedTech3: [(code: String, text: String)] = [
            ("bug", "bug"), ("api", "API"), ("git", "git"), ("log", "log"),
            ("tcp", "TCP"), ("dns", "DNS"), ("sql", "SQL"), ("llm", "LLM"),
            ("gpu", "GPU"), ("cpu", "CPU"), ("ssh", "SSH"),
        ]
        for item in expectedTech3 {
            XCTAssertEqual(
                engine.decode(rawCode: item.code, context: TypingContext(appPrior: .balanced), limit: 5).first?.text,
                item.text,
                "Expected tech token '\(item.text)' for '\(item.code)'"
            )
        }
    }

    func testRareSingleCharSelectionNeverHijacksHighFreqDefaultAndClauseFinalBaAndCnEnFuzzyGuard() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, memory) = makeRealisticLexiconAndMemory()
        lexicon.addChineseEntry(spCode: "ui", text: "式", weight: 1_200_000)
        lexicon.addChineseEntry(spCode: "ui", text: "事", weight: 4_729_336)
        lexicon.addChineseEntry(spCode: "hv", text: "会", weight: 6_824_927)
        lexicon.addChineseEntry(spCode: "hv", text: "灰", weight: 202_762)
        lexicon.addChineseEntry(spCode: "jq", text: "就", weight: 11_305_679)
        lexicon.addChineseEntry(spCode: "jq", text: "旧", weight: 429_844)
        lexicon.addChineseEntry(spCode: "hdui", text: "还是", weight: 505_000)
        lexicon.addChineseEntry(spCode: "qkli", text: "清理", weight: 220_000)
        lexicon.addChineseEntry(spCode: "chku", text: "仓库", weight: 240_000)
        lexicon.addChineseEntry(spCode: "bung", text: "不能", weight: 505_000)
        lexicon.addEnglishEntry(key: "bait", canonical: "bait", weight: 12_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "bun", canonical: "Bun", weight: 12_000, isProperNoun: true)
        memory.setPhoneticMap(lexicon.phoneticMap())

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, userMemory: memory, gramLM: gramLM)

        // 1. Selecting a rare 2-char single homophone once (or a few times) must NEVER hijack 10x+ base-weight defaults (`的`/`是`/`会`/`就`).
        engine.recordSelectionWithFeedback(rawCode: "de", chosenText: "得", skippedTopTexts: ["的"], precedingText: "我觉", appPrior: .balanced)
        XCTAssertEqual(engine.decode(rawCode: "de", context: TypingContext(precedingText: "其他"), limit: 5).first?.text, "的")

        engine.recordSelectionWithFeedback(rawCode: "ui", chosenText: "式", skippedTopTexts: ["是"], precedingText: "格", appPrior: .balanced)
        XCTAssertEqual(engine.decode(rawCode: "ui", context: TypingContext(precedingText: "然后"), limit: 5).first?.text, "是")

        engine.recordSelectionWithFeedback(rawCode: "hv", chosenText: "灰", skippedTopTexts: ["会"], precedingText: "颜色偏", appPrior: .balanced)
        XCTAssertEqual(engine.decode(rawCode: "hv", context: TypingContext(precedingText: "为什么流量"), limit: 5).first?.text, "会")

        engine.recordSelectionWithFeedback(rawCode: "jq", chosenText: "旧", skippedTopTexts: ["就"], precedingText: "清理掉", appPrior: .balanced)
        XCTAssertEqual(engine.decode(rawCode: "jq", context: TypingContext(precedingText: "到95%"), limit: 5).first?.text, "就")

        // 2. Clause-final `ba` prefers particle `吧` after completed verbs/clauses, while clause-start and pre-verbal `我决定` keep `把`.
        XCTAssertEqual(engine.decode(rawCode: "hduiba", context: TypingContext(), limit: 5).first?.text, "还是吧")
        XCTAssertEqual(engine.decode(rawCode: "qkliba", context: TypingContext(), limit: 5).first?.text, "清理吧")
        // 2. English 1-edit fuzzy must never swallow `ba + git` in `bagitchku` into `bait`.
        XCTAssertEqual(
            engine.decode(rawCode: "bagitchku", context: TypingContext(precedingText: "清理掉备份，"), limit: 5).first?.text,
            "把 git 仓库"
        )

        // 3. `bun` yields to `不能` in Chinese balanced context, while keeping `Bun` in englishHeavy/uppercase.
        XCTAssertEqual(
            engine.decode(rawCode: "bun", context: TypingContext(precedingText: "规则表里面的", appPrior: .balanced), limit: 5).first?.text,
            "不能"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "bun", context: TypingContext(precedingText: "install with ", appPrior: .englishHeavy), limit: 5).first?.text,
            "Bun"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "Bun", context: TypingContext(precedingText: "用 ", appPrior: .balanced), limit: 5).first?.text,
            "Bun"
        )
    }

    func testP0MixedCnEnStructuralAccuracyAndContinuationAndFuzzyRecovery() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, _) = makeRealisticLexiconAndMemory()

        // 1. Multi-word English continuation (`error code` must beat `error 错的`).
        lexicon.addEnglishEntry(key: "error", canonical: "error", weight: 5_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "code", canonical: "code", weight: 5_000, isProperNoun: false)
        lexicon.addChineseEntry(spCode: "code", text: "错的", weight: 120_000)
        lexicon.addChineseEntry(spCode: "budv", text: "不对", weight: 200_000)

        // 2. Weight-scaled multiCharLengthBonus (`DB 索引要重建` vs low-weight `缩阴药`).
        lexicon.addEnglishEntry(key: "db", canonical: "DB", weight: 5_000, isProperNoun: true)
        lexicon.addChineseEntry(spCode: "soyb", text: "索引", weight: 188_885)
        lexicon.addChineseEntry(spCode: "yc", text: "要", weight: 8_000_000)
        lexicon.addChineseEntry(spCode: "isjm", text: "重建", weight: 120_000)
        lexicon.addChineseEntry(spCode: "soybyc", text: "缩阴药", weight: 10)

        // 3. Cross-EN Chinese syntactic frames (`在 SQLite 里建索引`, `用 FastAPI 写接口`, `OS 层`).
        lexicon.addEnglishEntry(key: "sqlite", canonical: "SQLite", weight: 13_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "fastapi", canonical: "FastAPI", weight: 13_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "os", canonical: "OS", weight: 12_000, isProperNoun: true)
        lexicon.addChineseEntry(spCode: "zd", text: "在", weight: 10_000_000)
        lexicon.addChineseEntry(spCode: "li", text: "里", weight: 7_329_328)
        lexicon.addChineseEntry(spCode: "li", text: "力", weight: 3_298_612)
        lexicon.addChineseEntry(spCode: "jm", text: "建", weight: 2_200_000)
        lexicon.addChineseEntry(spCode: "lijm", text: "立减", weight: 9_999)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 3_170_468)
        lexicon.addChineseEntry(spCode: "xp", text: "些", weight: 3_752_167)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 605_147)
        lexicon.addChineseEntry(spCode: "jpkz", text: "接口", weight: 240_000)
        lexicon.addChineseEntry(spCode: "cg", text: "曾", weight: 621_971)
        lexicon.addChineseEntry(spCode: "cg", text: "层", weight: 390_823)

        // 4. Mixed CN-EN trailing CJK context (`U盘里` vs `U盘力`).
        lexicon.addChineseEntry(spCode: "upj", text: "U盘", weight: 12_000)

        // 5. Same-length proper-noun English fuzzy recovery (`dockre` -> `Docker`, `typescirpt` -> `TypeScript`).
        lexicon.addEnglishEntry(key: "dock", canonical: "dock", weight: 5_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "docker", canonical: "Docker", weight: 42_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "types", canonical: "types", weight: 5_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "type", canonical: "type", weight: 5_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "script", canonical: "script", weight: 5_000, isProperNoun: false)
        lexicon.addEnglishEntry(key: "typescript", canonical: "TypeScript", weight: 42_000, isProperNoun: true)
        lexicon.addChineseEntry(spCode: "re", text: "热", weight: 1_500_000)
        lexicon.addChineseEntry(spCode: "jkxl", text: "镜像", weight: 180_000)
        lexicon.addChineseEntry(spCode: "jkxl", text: "景象", weight: 180_000)
        lexicon.addChineseEntry(spCode: "hz", text: "后", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "gg", text: "更", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "wf", text: "稳", weight: 800_000)

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, gramLM: gramLM)

        XCTAssertEqual(
            engine.decode(rawCode: "errorcodebudv", context: TypingContext(), limit: 5).first?.text,
            "error code 不对"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "dbsoybycisjm", context: TypingContext(), limit: 5).first?.text,
            "DB 索引要重建"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "zdsqlitelijmsoyb", context: TypingContext(), limit: 5).first?.text,
            "在 SQLite 里建索引"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "ysfastapixpjpkz", context: TypingContext(), limit: 5).first?.text,
            "用 FastAPI 写接口"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "oscg", context: TypingContext(precedingText: "系统架构的"), limit: 5).first?.text,
            "OS 层"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "upjli", context: TypingContext(), limit: 5).first?.text,
            "U盘里"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "dockrejkxl", context: TypingContext(), limit: 5).first?.text,
            "Docker 镜像"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "typescirpthzggwf", context: TypingContext(), limit: 5).first?.text,
            "TypeScript 后更稳"
        )
    }

    func testP10BeamDeduplicationAndPrecedingBoundaryGuard() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, _) = makeRealisticLexiconAndMemory()

        // Multi-path surface deduplication (`会`+`下`+`大雨` vs `会下`+`大雨` vs `会`+`下大雨`).
        lexicon.addChineseEntry(spCode: "vzmo", text: "周末", weight: 250_000)
        lexicon.addChineseEntry(spCode: "hv", text: "会", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "xx", text: "下", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "hvxx", text: "麾下", weight: 40_000)
        lexicon.addChineseEntry(spCode: "hvxx", text: "会下", weight: 15_000)
        lexicon.addChineseEntry(spCode: "xxdayu", text: "下大雨", weight: 80_000)
        lexicon.addChineseEntry(spCode: "dayu", text: "大雨", weight: 180_000)

        // Preceding-text boundary guard: must NOT bridge across precedingText (`测试框架`) to turn `把 Jest` into `吧 Jest`.
        lexicon.addChineseEntry(spCode: "ba", text: "把", weight: 6_500_000)
        lexicon.addChineseEntry(spCode: "ba", text: "吧", weight: 6_200_000)
        lexicon.addEnglishEntry(key: "jest", canonical: "Jest", weight: 13_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "vitest", canonical: "Vitest", weight: 13_000, isProperNoun: true)
        lexicon.addChineseEntry(spCode: "hrig", text: "换成", weight: 300_000)

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(
            scheme: scheme,
            lexicon: lexicon,
            gramLM: gramLM,
            enableBeamDeduplication: true
        )

        let rain = engine.decode(rawCode: "vzmohvxxdayu", context: TypingContext(precedingText: "天气预报说"), limit: 5)
        XCTAssertEqual(rain.first?.text, "周末会下大雨")
        // Beam deduplication must never produce duplicate surface candidates.
        XCTAssertEqual(Set(rain.map(\.text)).count, rain.count)

        let jest = engine.decode(rawCode: "bajesthrigvitest", context: TypingContext(precedingText: "测试框架"), limit: 5)
        XCTAssertEqual(jest.first?.text, "把 Jest 换成 Vitest")
    }

    func testP11CoreMLNeuralLMAndByteLevelBPETokenizer() throws {
        guard let modelURL = SettingsStore.neuralLMModelURL,
              let tokURL = SettingsStore.neuralLMTokenizerURL else {
            return
        }
        let tokenizer = try XCTUnwrap(ByteLevelBPETokenizer(url: tokURL))
        XCTAssertEqual(tokenizer.vocabSize, 6400)
        XCTAssertEqual(tokenizer.bosTokenID, 1)
        let ids = tokenizer.encode("\n用 Rust 写高并发服务")
        XCTAssertFalse(ids.isEmpty)
        XCTAssertEqual(ids, tokenizer.encode("\n用 Rust 写高并发服务"), "BPE encoding must be deterministic")

        let neuralLM = try XCTUnwrap(CoreMLNeuralLM(modelURL: modelURL, tokenizerURL: tokURL))
        XCTAssertGreaterThanOrEqual(neuralLM.batchSize, 5)
        XCTAssertEqual(neuralLM.seqLen, 32)

        let deScores = try XCTUnwrap(neuralLM.scoreCandidates(context: "", candidates: ["写得相当干净", "写的相当干净"]))
        XCTAssertGreaterThan(deScores[0], deScores[1], "Neural LM should prefer 写得相当干净 over 写的相当干净")

        let memScores = try XCTUnwrap(neuralLM.scoreCandidates(context: "", candidates: ["memory cache 没释放", "memory cache 美食坊"]))
        XCTAssertGreaterThan(memScores[0], memScores[1], "Neural LM should prefer memory cache 没释放 over 美食坊")

        let slackScores = try XCTUnwrap(neuralLM.scoreCandidates(context: "", candidates: ["把告警推到 Slack 频道", "把告警推倒 Slack 频道"]))
        XCTAssertGreaterThan(slackScores[0], slackScores[1], "Neural LM should prefer 推到 over 推倒")
    }

    func testOptionDigitRoutingAndDecoderGluing() throws {
        let scheme = try loadXiaoheScheme()
        let (lexicon, _) = makeRealisticLexiconAndMemory()

        lexicon.addChineseEntry(spCode: "woys", text: "我用", weight: 400_000)
        lexicon.addChineseEntry(spCode: "xmzo", text: "先做", weight: 200_000)
        lexicon.addChineseEntry(spCode: "nm", text: "年", weight: 1_200_000)
        lexicon.addChineseEntry(spCode: "yt", text: "月", weight: 1_200_000)
        lexicon.addChineseEntry(spCode: "cuda", text: "粗大", weight: 5_000)
        lexicon.addEnglishEntry(key: "python", canonical: "Python", weight: 42_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "qwen", canonical: "Qwen3", weight: 44_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "qwen", canonical: "Qwen", weight: 13_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "qwen3", canonical: "Qwen3", weight: 44_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "cuda", canonical: "CUDA", weight: 20_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "gpt", canonical: "GPT", weight: 40_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "ipv", canonical: "IPv", weight: 15_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "sha", canonical: "SHA", weight: 15_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "vue", canonical: "Vue", weight: 25_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "utf", canonical: "UTF", weight: 15_000, isProperNoun: true)

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon)

        // 1. Unmodified digits 1..7 ALWAYS select candidates regardless of English/Chinese tail
        //    (e.g. `pro` + `1` selects candidate #1; `make` + `2` selects candidate #2).
        for (digit, expectedIdx) in [("1", 0), ("2", 1), ("7", 6)] {
            let action = CompositionKeyRouter.route(
                keyCode: 18,
                characters: digit,
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "o",
                candidateCount: 10,
                selectedIndex: 0,
                pageSize: 7
            )
            XCTAssertEqual(action, .selectCandidate(index: expectedIdx))
        }

        // 2. Option + 0..9 while composing ALWAYS appends the literal ASCII digit even when macOS
        //    translates `NSEvent.characters` into Option-symbols (`¡™£¢∞§¶•ªº`), via either
        //    `charactersIgnoringModifiers` or hardware keyCode (main row and numpad).
        let optionSamples: [(UInt16, String, String, Character)] = [
            (18, "¡", "1", "1"),
            (19, "™", "2", "2"),
            (20, "£", "3", "3"),
            (21, "¢", "4", "4"),
            (23, "∞", "", "5"),   // keyCode fallback when charactersIgnoringModifiers is empty
            (22, "§", "6", "6"),
            (26, "¶", "7", "7"),
            (28, "•", "8", "8"),
            (25, "ª", "9", "9"),
            (29, "º", "0", "0"),
            (85, "3", "", "3"),   // Numpad 3
        ]
        for (keyCode, optChar, unmod, expectedDigit) in optionSamples {
            let action = CompositionKeyRouter.route(
                keyCode: keyCode,
                characters: optChar,
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "n",
                candidateCount: 10,
                selectedIndex: 0,
                pageSize: 7,
                hasOption: true,
                charactersIgnoringModifiers: unmod
            )
            XCTAssertEqual(action, .appendRawChar(expectedDigit), "Option+\(expectedDigit) must append literal digit")
        }

        // 3. Option + digit outside composition or combined with Command/Control/Shift passes through.
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 20,
                characters: "£",
                hasCommandControlOption: true,
                isComposing: false,
                rawBufferLastChar: nil,
                candidateCount: 0,
                selectedIndex: 0,
                pageSize: 7,
                hasOption: true,
                charactersIgnoringModifiers: "3"
            ),
            .passThrough
        )
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 20,
                characters: "£",
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "n",
                candidateCount: 10,
                selectedIndex: 0,
                pageSize: 7,
                hasShift: true,
                hasOption: true,
                charactersIgnoringModifiers: "3"
            ),
            .passThrough
        )

        // 4. Decoder glues English word + digit/version tightly without unwanted spaces,
        //    while preserving Chinese + number runs (`nm10yt` -> `年 10 月`).
        XCTAssertEqual(engine.decode(rawCode: "python3", context: TypingContext(), limit: 5).first?.text, "Python3")
        XCTAssertEqual(engine.decode(rawCode: "woyspython3", context: TypingContext(), limit: 5).first?.text, "我用 Python3")
        XCTAssertEqual(engine.decode(rawCode: "qwen2", context: TypingContext(), limit: 5).first?.text, "Qwen2")
        XCTAssertEqual(engine.decode(rawCode: "qwen2.5", context: TypingContext(), limit: 5).first?.text, "Qwen2.5")
        XCTAssertEqual(engine.decode(rawCode: "qwen3", context: TypingContext(), limit: 5).first?.text, "Qwen3")
        XCTAssertEqual(engine.decode(rawCode: "cuda12", context: TypingContext(), limit: 5).first?.text, "CUDA12")
        XCTAssertEqual(engine.decode(rawCode: "gpt-4", context: TypingContext(), limit: 5).first?.text, "GPT-4")
        XCTAssertEqual(engine.decode(rawCode: "ipv6", context: TypingContext(), limit: 5).first?.text, "IPv6")
        XCTAssertEqual(engine.decode(rawCode: "sha256", context: TypingContext(), limit: 5).first?.text, "SHA256")
        XCTAssertEqual(engine.decode(rawCode: "vue3", context: TypingContext(), limit: 5).first?.text, "Vue3")
        XCTAssertEqual(engine.decode(rawCode: "utf8", context: TypingContext(), limit: 5).first?.text, "UTF8")
        XCTAssertEqual(engine.decode(rawCode: "xmzoP1", context: TypingContext(), limit: 5).first?.text, "先做 P1")
        XCTAssertEqual(engine.decode(rawCode: "nm10yt", context: TypingContext(), limit: 5).first?.text, "年 10 月")
    }

    func testUserExplicitFeedbackAndForgettingGuardPreservedWithLatticeStats() throws {
        let scheme = try loadXiaoheScheme()
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let neuralLM: CoreMLNeuralLM?
        if let modelURL = SettingsStore.neuralLMModelURL,
           let tokURL = SettingsStore.neuralLMTokenizerURL {
            neuralLM = CoreMLNeuralLM(modelURL: modelURL, tokenizerURL: tokURL)
        } else {
            neuralLM = nil
        }

        func assertGuards(neuralLM: CoreMLNeuralLM?, label: String) throws {
            let (lexicon, memory) = makeRealisticLexiconAndMemory()
            lexicon.addChineseEntry(spCode: "lopj", text: "落盘", weight: 500_000)
            lexicon.addChineseEntry(spCode: "lopj", text: "罗盘", weight: 200_000)
            lexicon.addChineseEntry(spCode: "coui", text: "错失", weight: 200_000)
            memory.setPhoneticMap(lexicon.phoneticMap())

            let engine = MixedEngine(
                scheme: scheme,
                lexicon: lexicon,
                userMemory: memory,
                gramLM: gramLM,
                neuralLM: neuralLM
            )

            // 1. Explicit 1-shot correction keeps the user's chosen candidate at Top-1 with
            //    positive `latticeStats?.userContextMargin`, even when preceding context strongly
            //    favors the competing candidate under CoreML Neural LM.
            let correctionCtx = TypingContext(precedingText: "数据同步", appPrior: .balanced)
            let coldBeforeCorrection = engine.decode(rawCode: "lopj", context: correctionCtx, limit: 5)
            XCTAssertEqual(coldBeforeCorrection.first?.text, "落盘", "[\(label)] Cold-start should prefer 落盘")

            engine.recordSelectionWithFeedback(
                rawCode: "lopj",
                chosenText: "罗盘",
                skippedTopTexts: ["落盘"],
                precedingText: correctionCtx.precedingText,
                appPrior: correctionCtx.appPrior
            )
            let afterCorrection = engine.decode(rawCode: "lopj", context: correctionCtx, limit: 5)
            let correctedTop = try XCTUnwrap(afterCorrection.first, "[\(label)] Expected non-empty candidates after 1-shot correction")
            XCTAssertEqual(correctedTop.text, "罗盘", "[\(label)] 1-shot correction must keep user choice at Top-1")
            let userMargin = try XCTUnwrap(
                correctedTop.latticeStats?.userContextMargin,
                "[\(label)] Top-1 candidate must preserve latticeStats.userContextMargin"
            )
            XCTAssertGreaterThan(userMargin, 0.0, "[\(label)] Expected positive userContextMargin after 1-shot correction")

            // 2. Explicit `forgetSelection` keeps the forgotten candidate off Top-1 even when both
            //    base frequency and Neural LM context strongly favor it.
            let forgetCtx = TypingContext(precedingText: "采取防护", appPrior: .balanced)
            let coldBeforeForget = engine.decode(rawCode: "coui", context: forgetCtx, limit: 5)
            XCTAssertEqual(coldBeforeForget.first?.text, "措施", "[\(label)] Cold-start should prefer 措施")

            engine.forgetSelection(rawCode: "coui", selectedText: "措施")
            let afterForget = engine.decode(rawCode: "coui", context: forgetCtx, limit: 5)
            let forgetTop = try XCTUnwrap(afterForget.first, "[\(label)] Expected non-empty candidates after forgetSelection")
            XCTAssertNotEqual(forgetTop.text, "措施", "[\(label)] Forgotten candidate must never return to Top-1")
            XCTAssertEqual(forgetTop.text, "错失", "[\(label)] Non-forgotten alternative should become Top-1")
        }

        // Always verify pure statistical engine (passes in CI without compiled CoreML models).
        try assertGuards(neuralLM: nil, label: "stat")

        // Also verify with real CoreML ANE Neural LM when the local compiled model is available.
        if let neuralLM {
            try assertGuards(neuralLM: neuralLM, label: "ane")
        }
    }
}
