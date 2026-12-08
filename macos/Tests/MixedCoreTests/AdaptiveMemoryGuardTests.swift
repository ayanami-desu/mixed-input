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

    private func makeRealisticLexiconAndMemory(dbURL: URL) throws -> (LexiconStore, AdaptiveUserMemory) {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
        defer { if let db { sqlite3_close(db) } }

        let schemaAndSeedSQL = """
        CREATE TABLE cn_entries (sp_code TEXT NOT NULL, pinyin TEXT NOT NULL, text TEXT NOT NULL, weight INTEGER NOT NULL DEFAULT 100);
        CREATE INDEX idx_cn_sp_code ON cn_entries (sp_code, weight DESC);
        CREATE TABLE en_entries (lower_key TEXT NOT NULL, canonical TEXT NOT NULL, weight INTEGER NOT NULL DEFAULT 100, is_proper_noun INTEGER NOT NULL DEFAULT 0);
        CREATE INDEX idx_en_lower_key ON en_entries (lower_key, weight DESC);
        CREATE TABLE user_freq (raw_code TEXT NOT NULL, selected_text TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1, last_used_ts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (raw_code, selected_text));

        -- Single-character Chinese entries (realistic rime-ice weights)
        INSERT INTO cn_entries VALUES ('ui', 'shi', '是', 31422712);
        INSERT INTO cn_entries VALUES ('ui', 'shi', '时', 8207119);
        INSERT INTO cn_entries VALUES ('de', 'de', '的', 76938354);
        INSERT INTO cn_entries VALUES ('de', 'de', '得', 7186260);
        INSERT INTO cn_entries VALUES ('le', 'le', '了', 3481243);
        INSERT INTO cn_entries VALUES ('ld', 'lai', '来', 14837007);
        INSERT INTO cn_entries VALUES ('li', 'li', '里', 7329328);
        INSERT INTO cn_entries VALUES ('dv', 'dui', '对', 6195038);
        INSERT INTO cn_entries VALUES ('he', 'he', '和', 6252031);
        INSERT INTO cn_entries VALUES ('ri', 'ri', '日', 1944999);
        INSERT INTO cn_entries VALUES ('xm', 'xian', '先', 1662684);
        INSERT INTO cn_entries VALUES ('xm', 'xian', '现', 1161139);
        INSERT INTO cn_entries VALUES ('qi', 'qi', '起', 5819918);
        INSERT INTO cn_entries VALUES ('qi', 'qi', '期', 647443);
        INSERT INTO cn_entries VALUES ('qi', 'qi', '器', 200000);
        INSERT INTO cn_entries VALUES ('kd', 'kai', '开', 4346834);
        INSERT INTO cn_entries VALUES ('co', 'cuo', '错', 839927);
        INSERT INTO cn_entries VALUES ('ti', 'ti', '提', 1026285);
        INSERT INTO cn_entries VALUES ('is', 'chong', '充', 409223);
        INSERT INTO cn_entries VALUES ('is', 'chong', '重', 114049);
        INSERT INTO cn_entries VALUES ('ys', 'yong', '用', 3170468);
        INSERT INTO cn_entries VALUES ('ts', 'tong', '同', 2614683);
        INSERT INTO cn_entries VALUES ('vg', 'zheng', '正', 2933903);
        INSERT INTO cn_entries VALUES ('vg', 'zheng', '整', 911668);
        INSERT INTO cn_entries VALUES ('ih', 'chang', '长', 3100060);
        INSERT INTO cn_entries VALUES ('yj', 'yan', '眼', 3495315);
        INSERT INTO cn_entries VALUES ('vf', 'zhen', '真', 3314815);
        INSERT INTO cn_entries VALUES ('yu', 'yu', '与', 2104552);
        INSERT INTO cn_entries VALUES ('iu', 'chu', '出', 2294943);
        INSERT INTO cn_entries VALUES ('iu', 'chu', '处', 1626691);
        INSERT INTO cn_entries VALUES ('ge', 'ge', '个', 14789406);
        INSERT INTO cn_entries VALUES ('yz', 'you', '有', 17847013);
        INSERT INTO cn_entries VALUES ('hk', 'huai', '坏', 365836);
        INSERT INTO cn_entries VALUES ('hk', 'huai', '怀', 60703);
        INSERT INTO cn_entries VALUES ('vs', 'zhong', '中', 7680869);
        INSERT INTO cn_entries VALUES ('vs', 'zhong', '重', 1900814);
        INSERT INTO cn_entries VALUES ('ba', 'ba', '把', 3798288);
        INSERT INTO cn_entries VALUES ('ba', 'ba', '吧', 2403165);
        INSERT INTO cn_entries VALUES ('wo', 'wo', '我', 29569261);
        INSERT INTO cn_entries VALUES ('uz', 'shou', '手', 2145966);
        INSERT INTO cn_entries VALUES ('ds', 'dong', '动', 2394310);
        INSERT INTO cn_entries VALUES ('uj', 'shan', '删', 150000);
        INSERT INTO cn_entries VALUES ('bu', 'bu', '不', 2985809);
        INSERT INTO cn_entries VALUES ('gd', 'gai', '改', 1700000);

        -- Two-character & multi-character Chinese entries (realistic weights, including low-weight `中的` / `坏的`)
        INSERT INTO cn_entries VALUES ('uixm', 'shixian', '实现', 1062326);
        INSERT INTO cn_entries VALUES ('kdui', 'kaishi', '开始', 502439);
        INSERT INTO cn_entries VALUES ('coui', 'cuoshi', '措施', 500742);
        INSERT INTO cn_entries VALUES ('tiui', 'tishi', '提示', 50486);
        INSERT INTO cn_entries VALUES ('isui', 'chongshi', '重试', 28500);
        INSERT INTO cn_entries VALUES ('uiys', 'shiyong', '使用', 504528);
        INSERT INTO cn_entries VALUES ('tsui', 'tongshi', '同时', 503344);
        INSERT INTO cn_entries VALUES ('vgui', 'zhengshi', '正式', 500656);
        INSERT INTO cn_entries VALUES ('ihui', 'changshi', '尝试', 500255);
        INSERT INTO cn_entries VALUES ('yjui', 'yanshi', '延时', 70195);
        INSERT INTO cn_entries VALUES ('vfdv', 'zhendui', '针对', 500789);
        INSERT INTO cn_entries VALUES ('dvyu', 'duiyu', '对于', 502344);
        INSERT INTO cn_entries VALUES ('iule', 'chule', '除了', 50106);
        INSERT INTO cn_entries VALUES ('hege', 'hege', '合格', 500357);
        INSERT INTO cn_entries VALUES ('riqi', 'riqi', '日期', 501327);
        INSERT INTO cn_entries VALUES ('yzxm', 'youxian', '优先', 500272);
        INSERT INTO cn_entries VALUES ('hkde', 'huaide', '坏的', 58000);
        INSERT INTO cn_entries VALUES ('vsde', 'zhongde', '中的', 9307);
        INSERT INTO cn_entries VALUES ('dvle', 'duile', '对了', 205865);
        INSERT INTO cn_entries VALUES ('uzds', 'shoudong', '手动', 180000);
        INSERT INTO cn_entries VALUES ('ujiu', 'shanchu', '删除', 220000);
        INSERT INTO cn_entries VALUES ('eexk', 'exing', '恶性', 67420);
        INSERT INTO cn_entries VALUES ('bugo', 'buguo', '不过', 501600);
        INSERT INTO cn_entries VALUES ('soyz', 'suoyou', '所有', 502652);
        INSERT INTO cn_entries VALUES ('soyi', 'suoyi', '所以', 502905);
        INSERT INTO cn_entries VALUES ('annq', 'anniu', '按钮', 500353);
        INSERT INTO cn_entries VALUES ('tcly', 'taolun', '讨论', 500727);
        INSERT INTO cn_entries VALUES ('nild', 'nilai', '你来', 105295);

        -- English entries (matching compiled lexicon weights & proper_noun flags)
        INSERT INTO en_entries VALUES ('soy', 'soy', 5000, 0);
        INSERT INTO en_entries VALUES ('ann', 'Ann', 5000, 1);
        INSERT INTO en_entries VALUES ('tcl', 'TCL', 5000, 1);
        INSERT INTO en_entries VALUES ('nil', 'nil', 5000, 0);
        INSERT INTO en_entries VALUES ('bug', 'bug', 5000, 0);
        INSERT INTO en_entries VALUES ('api', 'API', 12000, 1);
        INSERT INTO en_entries VALUES ('git', 'git', 12000, 0);
        INSERT INTO en_entries VALUES ('log', 'log', 5000, 0);
        INSERT INTO en_entries VALUES ('tcp', 'TCP', 12000, 1);
        INSERT INTO en_entries VALUES ('dns', 'DNS', 12000, 1);
        INSERT INTO en_entries VALUES ('sql', 'SQL', 12000, 1);
        INSERT INTO en_entries VALUES ('llm', 'LLM', 12000, 1);
        INSERT INTO en_entries VALUES ('gpu', 'GPU', 12000, 1);
        INSERT INTO en_entries VALUES ('cpu', 'CPU', 12000, 1);
        INSERT INTO en_entries VALUES ('ssh', 'SSH', 12000, 1);
        """
        XCTAssertEqual(sqlite3_exec(db, schemaAndSeedSQL, nil, nil, nil), SQLITE_OK)

        let lexicon = LexiconStore(sqliteURL: dbURL)
        let memory = AdaptiveUserMemory(sqliteURL: dbURL)
        return (lexicon, memory)
    }

    func testRepeatedSingleCharSelectionsNeverShatterTwoCharWords() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-p01-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, memory) = try makeRealisticLexiconAndMemory(dbURL: dbURL)
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, gramLM: gramLM, adaptiveMemory: memory)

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

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, _) = try makeRealisticLexiconAndMemory(dbURL: dbURL)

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

        let memory = AdaptiveUserMemory(sqliteURL: dbURL)
        // Standalone unconditioned single-char bonus must stay capped <= 1.2 even on stale DB rows.
        let unconditioned = memory.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced)
        XCTAssertLessThanOrEqual(unconditioned, 1.2 + 1e-6)
        // With bigramOnly=true (used by multi-syllable decode), unconditioned single-char margin must be 0.0.
        XCTAssertEqual(
            memory.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced, bigramOnly: true),
            0.0,
            accuracy: 1e-9
        )

        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, adaptiveMemory: memory)
        XCTAssertEqual(engine.decode(rawCode: "vsde", context: TypingContext(), limit: 5).first?.text, "中的")
        XCTAssertEqual(engine.decode(rawCode: "riqi", context: TypingContext(), limit: 5).first?.text, "日期")
        XCTAssertEqual(engine.decode(rawCode: "uixm", context: TypingContext(), limit: 5).first?.text, "实现")
    }

    func testAdaptiveMemoryMistakeDrivenSingleCharAndPreservedBigramAndMultiCharLearning() {
        let memory = AdaptiveUserMemory(sqliteURL: nil)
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
            memory.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced, now: now),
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
        let capped = memory.contextMarginBonus(rawCode: "ba", text: "吧", precedingText: "", appPrior: .balanced, now: now)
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
        let bigramBonus = memory.contextMarginBonus(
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
            memory.contextMarginBonus(rawCode: "isui", text: "重试", precedingText: "", appPrior: .balanced, now: now),
            2.5
        )
    }

    func testSingleCharCorrectionAndParticleLDefault() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-l-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, memory) = try makeRealisticLexiconAndMemory(dbURL: dbURL)
        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, gramLM: gramLM, adaptiveMemory: memory)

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
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-3en-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, _) = try makeRealisticLexiconAndMemory(dbURL: dbURL)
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
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-guard-recency-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, memory) = try makeRealisticLexiconAndMemory(dbURL: dbURL)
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

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(scheme: scheme, lexicon: lexicon, gramLM: gramLM, adaptiveMemory: memory)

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
        XCTAssertEqual(engine.decode(rawCode: "ba", context: TypingContext(precedingText: "清理"), limit: 5).first?.text, "吧")
        XCTAssertEqual(engine.decode(rawCode: "ba", context: TypingContext(precedingText: "那就这样"), limit: 5).first?.text, "吧")
        XCTAssertEqual(engine.decode(rawCode: "ba", context: TypingContext(precedingText: "我决定"), limit: 5).first?.text, "把")
        XCTAssertEqual(engine.decode(rawCode: "ba", context: TypingContext(precedingText: "清理掉备份，"), limit: 5).first?.text, "把")

        // 3. English 1-edit fuzzy must never swallow `ba + git` in `bagitchku` into `bait`.
        XCTAssertEqual(
            engine.decode(rawCode: "bagitchku", context: TypingContext(precedingText: "清理掉备份，"), limit: 5).first?.text,
            "把 git 仓库"
        )

        // 4. `bun` yields to `不能` in Chinese balanced context, while keeping `Bun` in englishHeavy/uppercase.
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

        // 5. Obscure low-weight 4-letter TitleCase proper nouns (`Mero`, weight=5000) must not hijack
        //    valid 2+2 Chinese Shuangpin (`mero` -> `么弱`) in balanced/chineseHeavy modes, while explicit
        //    uppercase (`Mero`), `englishHeavy`, and high-weight 4-letter tech proper nouns (`Hugo`/`ANSI`) still win.
        lexicon.addChineseEntry(spCode: "me", text: "么", weight: 2_500_000)
        lexicon.addChineseEntry(spCode: "ro", text: "弱", weight: 500_000)
        lexicon.addEnglishEntry(key: "mero", canonical: "Mero", weight: 5_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "hugo", canonical: "Hugo", weight: 12_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "ansi", canonical: "ANSI", weight: 5_000, isProperNoun: true)

        XCTAssertEqual(
            engine.decode(rawCode: "mero", context: TypingContext(precedingText: "怎么这", appPrior: .balanced), limit: 5).first?.text,
            "么弱"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "Mero", context: TypingContext(appPrior: .balanced), limit: 5).first?.text,
            "Mero"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "mero", context: TypingContext(appPrior: .englishHeavy), limit: 5).first?.text,
            "Mero"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "hugo", context: TypingContext(appPrior: .balanced), limit: 5).first?.text,
            "Hugo"
        )
        XCTAssertEqual(
            engine.decode(rawCode: "ansi", context: TypingContext(appPrior: .balanced), limit: 5).first?.text,
            "ANSI"
        )
    }

    func testP0MixedCnEnStructuralAccuracyAndContinuationAndFuzzyRecovery() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-p0-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, _) = try makeRealisticLexiconAndMemory(dbURL: dbURL)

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

    func testP10BeamDeduplicationAndIntraCompositionCharGramFallback() throws {
        let scheme = try loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-p10-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, _) = try makeRealisticLexiconAndMemory(dbURL: dbURL)

        // Intra-composition bgc fallback case: `周末会下大雨` vs `周末麾下大雨` (`会` vs `麾下`).
        lexicon.addChineseEntry(spCode: "vzmo", text: "周末", weight: 250_000)
        lexicon.addChineseEntry(spCode: "hv", text: "会", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "xx", text: "下", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "hvxx", text: "麾下", weight: 40_000)
        lexicon.addChineseEntry(spCode: "hvxx", text: "会下", weight: 15_000)
        lexicon.addChineseEntry(spCode: "dayu", text: "大雨", weight: 180_000)

        // Preceding-text boundary guard: `bgc` must NOT bridge across precedingText (`测试框架`) to turn `把 Jest` into `吧 Jest`.
        lexicon.addChineseEntry(spCode: "ba", text: "把", weight: 6_500_000)
        lexicon.addChineseEntry(spCode: "ba", text: "吧", weight: 6_200_000)
        lexicon.addEnglishEntry(key: "jest", canonical: "Jest", weight: 13_000, isProperNoun: true)
        lexicon.addEnglishEntry(key: "vitest", canonical: "Vitest", weight: 13_000, isProperNoun: true)
        lexicon.addChineseEntry(spCode: "hrig", text: "换成", weight: 300_000)

        let gramLM = SettingsStore.gramModelURL.flatMap { RimeGramLM(url: $0) }
        let charGramLM = SettingsStore.charGramModelURL.flatMap { RimeGramLM(url: $0) }
        let engine = MixedEngine(
            scheme: scheme,
            lexicon: lexicon,
            gramLM: gramLM,
            charGramLM: charGramLM,
            charGramWeight: charGramLM != nil ? 0.30 : 0.0,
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
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-alnum-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let dbURL = tempDir.appendingPathComponent("lexicon.sqlite")
        let (lexicon, _) = try makeRealisticLexiconAndMemory(dbURL: dbURL)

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
}
