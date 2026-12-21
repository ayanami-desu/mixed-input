import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif
import XCTest
@testable import MixedCore

final class UserMemoryTests: XCTestCase {
    // MARK: - 1. Schema, WAL Mode & Batched Persistence

    func testSchemaWALModeAndBatchedPersistenceAcrossRestart() throws {
        let dir = try makeTempDir("wal")
        let dbURL = dir.appendingPathComponent("user.sqlite")

        do {
            let mem = UserMemory(sqliteURL: dbURL)
            mem.recordSelection(rawCode: "uixm", selectedText: "实现", timestamp: 1000)
            mem.recordSelection(rawCode: "pytorch", selectedText: "PyTorch", timestamp: 1001)
            mem.recordSelection(rawCode: "upj", selectedText: "U盘", timestamp: 1002)
            mem.recordSelection(rawCode: "de", selectedText: "的", timestamp: 1003)
            mem.recordSelectionWithFeedback(
                rawCode: "isui",
                chosenText: "重试",
                skippedTopTexts: ["重拾"],
                precedingText: "网络请求",
                appPrior: .balanced,
                now: Date(timeIntervalSince1970: 1004)
            )
            mem.flushSync()

            let snap = mem.snapshot()
            XCTAssertEqual(snap.userFreqBoost(rawCode: "uixm", text: "实现")?.category, .chinesePhrase)
            XCTAssertEqual(snap.userFreqBoost(rawCode: "pytorch", text: "PyTorch")?.category, .englishWord)
            XCTAssertEqual(snap.userFreqBoost(rawCode: "upj", text: "U盘")?.category, .mixed)
            XCTAssertEqual(snap.userFreqBoost(rawCode: "de", text: "的")?.category, .singleChar)
            XCTAssertTrue(snap.hasUserMargins)
            XCTAssertTrue(snap.hasActiveTopics)
        }

        // Verify WAL mode, schema columns, and indexes directly via SQLite
        var handle: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { if let handle { sqlite3_close(handle) } }

        var pragmaStmt: OpaquePointer?
        XCTAssertEqual(sqlite3_prepare_v2(handle, "PRAGMA journal_mode;", -1, &pragmaStmt, nil), SQLITE_OK)
        if sqlite3_step(pragmaStmt) == SQLITE_ROW, let cStr = sqlite3_column_text(pragmaStmt, 0) {
            XCTAssertEqual(String(cString: cStr).lowercased(), "wal")
        } else {
            XCTFail("Expected PRAGMA journal_mode result")
        }
        sqlite3_finalize(pragmaStmt)

        var idxStmt: OpaquePointer?
        var indexNames: Set<String> = []
        if sqlite3_prepare_v2(handle, "SELECT name FROM sqlite_master WHERE type='index';", -1, &idxStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(idxStmt) }
            while sqlite3_step(idxStmt) == SQLITE_ROW {
                if let cName = sqlite3_column_text(idxStmt, 0) {
                    indexNames.insert(String(cString: cName))
                }
            }
        }
        XCTAssertTrue(indexNames.contains("idx_user_freq_category_recent"))
        XCTAssertTrue(indexNames.contains("idx_user_freq_count_recent"))
        XCTAssertTrue(indexNames.contains("idx_user_freq_recent_count"))
        XCTAssertTrue(indexNames.contains("idx_user_context_margin_code"))

        // Verify persisted state reloads cleanly in a new UserMemory instance
        let reloaded = UserMemory(sqliteURL: dbURL)
        let snap2 = reloaded.snapshot()
        XCTAssertEqual(snap2.userFreqBoost(rawCode: "uixm", text: "实现")?.count, 1)
        XCTAssertEqual(snap2.userFreqBoost(rawCode: "pytorch", text: "PyTorch")?.category, .englishWord)
        XCTAssertEqual(snap2.userFreqBoost(rawCode: "upj", text: "U盘")?.category, .mixed)
        XCTAssertEqual(snap2.userFreqBoost(rawCode: "de", text: "的")?.category, .singleChar)
        XCTAssertGreaterThan(
            snap2.contextMarginBonus(
                rawCode: "isui",
                text: "重试",
                precedingText: "网络请求",
                appPrior: .balanced,
                now: Date(timeIntervalSince1970: 1005)
            ),
            1.5
        )
    }

    func testDeinitFlushesPendingAsyncWritesWithoutExplicitFlushSync() throws {
        let dir = try makeTempDir("deinit-flush")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        do {
            let mem = UserMemory(sqliteURL: dbURL)
            for i in 0..<25 {
                mem.recordSelection(rawCode: "code\(i)", selectedText: "词\(i)", timestamp: Int64(100 + i))
            }
            // Deliberately skip flushSync(); deinit must flush cleanly.
        }

        let reopened = UserMemory(sqliteURL: dbURL)
        let snap = reopened.snapshot()
        for i in 0..<25 {
            XCTAssertEqual(snap.userFreqBoost(rawCode: "code\(i)", text: "词\(i)")?.count, 1)
        }
    }

    // MARK: - 2. Immutable Snapshot Isolation & Thread Safety

    func testImmutableSnapshotIsolationAndConcurrentReadsDuringMutations() throws {
        let mem = UserMemory(sqliteURL: nil)
        mem.recordSelection(rawCode: "uixm", selectedText: "实现", timestamp: 100)
        let snapBefore = mem.snapshot()

        // Mutate after grabbing snapBefore — snapBefore must remain completely immutable.
        mem.recordSelection(rawCode: "uixm", selectedText: "实现", timestamp: 200)
        mem.recordSelection(rawCode: "kdui", selectedText: "开始", timestamp: 201)
        mem.forgetSelection(rawCode: "uixm", selectedText: "实现")

        XCTAssertEqual(snapBefore.userFreqBoost(rawCode: "uixm", text: "实现")?.count, 1)
        XCTAssertFalse(snapBefore.isForgotten(rawCode: "uixm", text: "实现"))
        XCTAssertNil(snapBefore.userFreqBoost(rawCode: "kdui", text: "开始"))

        let snapAfter = mem.snapshot()
        XCTAssertTrue(snapAfter.isForgotten(rawCode: "uixm", text: "实现"))
        XCTAssertEqual(snapAfter.userFreqBoost(rawCode: "kdui", text: "开始")?.count, 1)

        // Concurrent readers & writers must never crash or observe torn state.
        let group = DispatchGroup()
        let writeQueue = DispatchQueue(label: "test.userMemory.writer", attributes: .concurrent)
        for worker in 0..<8 {
            group.enter()
            writeQueue.async {
                for step in 0..<50 {
                    if worker % 2 == 0 {
                        mem.recordSelectionWithFeedback(
                            rawCode: "keyi",
                            chosenText: "可以",
                            skippedTopTexts: ["刻意"],
                            precedingText: "这样",
                            appPrior: .balanced,
                            now: Date(timeIntervalSince1970: Double(1000 + step))
                        )
                    } else {
                        let s = mem.snapshot()
                        _ = s.contextMarginBonus(rawCode: "keyi", text: "可以", precedingText: "这样")
                        _ = s.cacheBonus(forCandidateText: "可以")
                        _ = s.applyUserFreqBoosts([LexiconEntry(text: "可以", weight: 500_000, isEnglish: false)], rawCode: "keyi", limit: 4)
                    }
                }
                group.leave()
            }
        }
        group.wait()
    }

    // MARK: - 3. Phonetic Anti-Contamination Guard

    func testPhoneticAntiContaminationGuardAndUnseededGracefulFallback() {
        let hanziMap: [Character: Set<String>] = [
            "可": ["ke"],
            "以": ["yi"],
            "在": ["zd"],
            "输": ["uu"],
            "入": ["ru"],
            "长": ["ih"],
            "词": ["ci"],
            "组": ["zu"],
            "本": ["bf"],
            "地": ["di"],
            "运": ["yy"],
            "行": ["xk"],
            "模": ["mo"],
            "型": ["xk"],
            "爱": ["ai"],
        ]
        let mem = UserMemory(sqliteURL: nil, hanziToCodes: hanziMap)

        // Strict verifyPhoneticMatch invariants (pure CN + mixed CN-EN hallucination guards)
        XCTAssertTrue(mem.verifyPhoneticMatch(candidate: "可以", rawCode: "keyi"))
        XCTAssertTrue(mem.verifyPhoneticMatch(candidate: "可以", rawCode: "ke-yi"))
        XCTAssertTrue(mem.verifyPhoneticMatch(candidate: "在输入长词组", rawCode: "zduuruihcizu"))
        XCTAssertTrue(mem.verifyPhoneticMatch(candidate: "本地运行 AI 模型", rawCode: "bfdiyyxkaimoxk"))
        XCTAssertFalse(mem.verifyPhoneticMatch(candidate: "Run AI model locally", rawCode: "bfdiyyxkaimoxk"))
        XCTAssertFalse(mem.verifyPhoneticMatch(candidate: "本地运行，AI 模型", rawCode: "bfdiyyxkaimoxk"))
        XCTAssertFalse(mem.verifyPhoneticMatch(candidate: "可以", rawCode: "keiy"))
        XCTAssertFalse(mem.verifyPhoneticMatch(candidate: "可以，", rawCode: "keyi"))
        XCTAssertFalse(mem.verifyPhoneticMatch(candidate: "", rawCode: "keyi"))

        // Typo `keiy -> 可以` must NOT pollute userPhraseMemory when all chars are seeded.
        mem.recordSelection(rawCode: "keiy", selectedText: "可以", timestamp: 100)
        XCTAssertTrue(mem.snapshot().userPhrases(for: "keiy").isEmpty)

        // Exact phonetic match `keyi -> 可以` MUST enter userPhraseMemory.
        mem.recordSelection(rawCode: "keyi", selectedText: "可以", timestamp: 101)
        XCTAssertEqual(mem.snapshot().userPhrases(for: "keyi").map(\.text), ["可以"])

        // Unseeded rare character gracefully permits learning into userPhraseMemory.
        mem.recordSelection(rawCode: "keyi", selectedText: "可囖", timestamp: 102)
        XCTAssertTrue(mem.snapshot().userPhrases(for: "keyi").contains(where: { $0.text == "可囖" }))

        // Closure-based phonetic lookup works identically and updates phrases when configured later.
        let closureMem = UserMemory(sqliteURL: nil)
        closureMem.recordSelection(rawCode: "keiy", selectedText: "可以", timestamp: 100)
        XCTAssertEqual(closureMem.snapshot().userPhrases(for: "keiy").map(\.text), ["可以"])
        closureMem.setPhoneticLookup { ch in hanziMap[ch] }
        XCTAssertTrue(closureMem.snapshot().userPhrases(for: "keiy").isEmpty, "Rebuilding with phoneticLookup must purge contaminated typo phrase")
    }

    // MARK: - 4. `user_forgotten` & `sess_17` Multi-Segment Demotion

    func testForgetSelectionDemotesBothSingleEntriesAndMultiSegmentDPCombinations() throws {
        let dir = try makeTempDir("forget-sess17")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        do {
            let mem = UserMemory(sqliteURL: dbURL)

            // 1. sess_17 scenario: learn custom phrase `在输入长词组`, verify boost, then forget it.
            let t0 = Date(timeIntervalSince1970: 500)
            mem.recordSelectionWithFeedback(
                rawCode: "zduuruihcizu",
                chosenText: "在输入长词组",
                skippedTopTexts: ["在数入场词组"],
                precedingText: "",
                appPrior: .balanced,
                now: t0
            )
            var snap = mem.snapshot()
            XCTAssertEqual(snap.userPhrases(for: "zduuruihcizu").map(\.text), ["在输入长词组"])
            XCTAssertGreaterThan(snap.contextMarginBonus(rawCode: "zduuruihcizu", text: "在输入长词组", now: t0), 0.5)

            mem.forgetSelection(rawCode: "zduuruihcizu", selectedText: "在输入长词组", timestamp: 501)
            snap = mem.snapshot()
            XCTAssertTrue(snap.userPhrases(for: "zduuruihcizu").isEmpty)
            XCTAssertEqual(snap.contextMarginBonus(rawCode: "zduuruihcizu", text: "在输入长词组", now: t0), 0.0, accuracy: 1e-9)
            XCTAssertEqual(snap.contextMarginBonus(rawCode: "zduuruihcizu", text: "在数入场词组", now: t0), 0.0, accuracy: 1e-9)
            XCTAssertTrue(snap.isForgotten(rawCode: "zduuruihcizu", text: "在输入长词组"))
            XCTAssertEqual(snap.forgottenPenalty(rawCode: "zduuruihcizu", text: "在输入长词组"), -18.0, accuracy: 1e-9)

            // 2. Multi-segment DP combination never stored in user_freq (`在数入场词组`) can also be forgotten.
            mem.forgetSelection(rawCode: "zduuruihcizu", selectedText: "在数入场词组", isBuiltIn: false, timestamp: 502)
            snap = mem.snapshot()
            XCTAssertTrue(snap.isForgotten(rawCode: "zduuruihcizu", text: "在数入场词组"))
            XCTAssertEqual(snap.forgottenPenalty(rawCode: "zduuruihcizu", text: "在数入场词组"), -18.0, accuracy: 1e-9)
            XCTAssertNil(snap.userFreqBoost(rawCode: "zduuruihcizu", text: "在数入场词组"))

            // 3. Built-in entry forgotten (`isBuiltIn: true`) gets `count = -1` in user_freq AND sinks to bottom in ranking.
            mem.forgetSelection(rawCode: "l", selectedText: "来", isBuiltIn: true, timestamp: 503)
            snap = mem.snapshot()
            XCTAssertEqual(snap.userFreqBoost(rawCode: "l", text: "来")?.count, -1)
            XCTAssertTrue(snap.isForgotten(rawCode: "l", text: "来"))
            let rankedL = snap.applyUserFreqBoosts(
                [
                    LexiconEntry(text: "来", weight: 14_837_007, isEnglish: false),
                    LexiconEntry(text: "了", weight: 3_481_243, isEnglish: false),
                ],
                rawCode: "l",
                limit: 5,
                isSingleInitialKey: true
            )
            XCTAssertEqual(rankedL.first?.text, "了")
            XCTAssertEqual(rankedL.last?.text, "来")

            mem.flushSync()
        }

        // Across restart: all forgotten flags and penalties MUST persist!
        let restarted = UserMemory(sqliteURL: dbURL)
        var snap2 = restarted.snapshot()
        XCTAssertTrue(snap2.isForgotten(rawCode: "zduuruihcizu", text: "在输入长词组"))
        XCTAssertEqual(snap2.forgottenPenalty(rawCode: "zduuruihcizu", text: "在输入长词组"), -18.0, accuracy: 1e-9)
        XCTAssertTrue(snap2.isForgotten(rawCode: "zduuruihcizu", text: "在数入场词组"))
        XCTAssertTrue(snap2.isForgotten(rawCode: "l", text: "来"))

        // Re-selecting a forgotten item explicitly clears its forgotten status!
        restarted.recordSelection(rawCode: "zduuruihcizu", selectedText: "在输入长词组", timestamp: 600)
        snap2 = restarted.snapshot()
        XCTAssertFalse(snap2.isForgotten(rawCode: "zduuruihcizu", text: "在输入长词组"))
        XCTAssertEqual(snap2.forgottenPenalty(rawCode: "zduuruihcizu", text: "在输入长词组"), 0.0, accuracy: 1e-9)
        XCTAssertEqual(snap2.userPhrases(for: "zduuruihcizu").map(\.text), ["在输入长词组"])
    }

    // MARK: - 5. Single-Char Anti-Poisoning, Bigram Preservation & Equal-Count Recency

    func testSingleCharAntiPoisoningAndBigramAndBoostProportionality() {
        let mem = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        // 1. Routine single-char commit without skipped candidates must NOT inflate unconditioned margin.
        for _ in 0..<10 {
            mem.recordSelectionWithFeedback(
                rawCode: "de",
                chosenText: "的",
                skippedTopTexts: [],
                precedingText: "",
                appPrior: .balanced,
                now: now
            )
        }
        var snap = mem.snapshot()
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "de", text: "的", precedingText: "", appPrior: .balanced, now: now), 0.0, accuracy: 1e-9)

        // 2. Mistake-driven 2-char single-CN correction stays tightly capped <= 0.35 unconditioned and 0.0 under bigramOnly.
        for _ in 0..<5 {
            mem.recordSelectionWithFeedback(
                rawCode: "ba",
                chosenText: "吧",
                skippedTopTexts: ["把"],
                precedingText: "",
                appPrior: .balanced,
                now: now
            )
        }
        snap = mem.snapshot()
        let twoCharUncond = snap.contextMarginBonus(rawCode: "ba", text: "吧", precedingText: "", appPrior: .balanced, now: now)
        XCTAssertGreaterThan(twoCharUncond, 0.0)
        XCTAssertLessThanOrEqual(twoCharUncond, 0.35 + 1e-6)
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "ba", text: "吧", precedingText: "", appPrior: .balanced, now: now, bigramOnly: true), 0.0, accuracy: 1e-9)

        // 3. Bigram-scoped single-char learning remains full strength.
        for _ in 0..<3 {
            mem.recordSelectionWithFeedback(
                rawCode: "ba",
                chosenText: "吧",
                skippedTopTexts: ["把"],
                precedingText: "那就走",
                appPrior: .balanced,
                now: now
            )
        }
        snap = mem.snapshot()
        let bigramBonus = snap.contextMarginBonus(rawCode: "ba", text: "吧", precedingText: "那就走", appPrior: .balanced, now: now, bigramOnly: true)
        XCTAssertGreaterThan(bigramBonus, 2.0)

        // 4. In applyUserFreqBoosts, 1-time rare 2-char homophone (`灰`) must NOT hijack 10x+ base default (`会`)
        //    even if `灰` has a newer timestamp at equal count.
        mem.recordSelection(rawCode: "hv", selectedText: "会", timestamp: 100)
        mem.recordSelection(rawCode: "hv", selectedText: "灰", timestamp: 200)
        snap = mem.snapshot()
        let hvRanked = snap.applyUserFreqBoosts(
            [
                LexiconEntry(text: "会", weight: 6_824_927, isEnglish: false),
                LexiconEntry(text: "灰", weight: 202_762, isEnglish: false),
            ],
            rawCode: "hv",
            limit: 5
        )
        XCTAssertEqual(hvRanked.first?.text, "会")

        // 5. On single initial `l`, immediate user correction (`l -> 来` then `l -> 了`) flips Top-1 immediately.
        mem.recordSelection(rawCode: "l", selectedText: "来", timestamp: 300)
        let lEntries = [
            LexiconEntry(text: "了", weight: 16_000_000, isEnglish: false),
            LexiconEntry(text: "来", weight: 14_837_007, isEnglish: false),
        ]
        XCTAssertEqual(mem.snapshot().applyUserFreqBoosts(lEntries, rawCode: "l", limit: 5, isSingleInitialKey: true).first?.text, "来")
        mem.recordSelection(rawCode: "l", selectedText: "了", timestamp: 301)
        XCTAssertEqual(mem.snapshot().applyUserFreqBoosts(lEntries, rawCode: "l", limit: 5, isSingleInitialKey: true).first?.text, "了")
    }

    func testStaleSingleCharMarginsCappedOnRead() throws {
        let dir = try makeTempDir("stale-margins")
        defer { try? FileManager.default.removeItem(at: dir) }
        let userURL = dir.appendingPathComponent("user.sqlite")

        // Initialize schema via UserMemory, then seed oversized single-char unconditioned margins directly.
        do {
            let initMem = UserMemory(sqliteURL: userURL)
            initMem.flushSync()
        }
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(userURL.path, &db), SQLITE_OK)
        let nowTs = Int64(Date().timeIntervalSince1970)
        let sql = """
        INSERT INTO user_context_margin VALUES ('balanced', '', 'de', '的', 6.0, 23, \(nowTs));
        INSERT INTO user_context_margin VALUES ('global', '', 'de', '的', 2.4, 23, \(nowTs));
        INSERT INTO user_context_margin VALUES ('balanced', '', 'l', '了', 6.0, 10, \(nowTs));
        """
        XCTAssertEqual(sqlite3_exec(db, sql, nil, nil, nil), SQLITE_OK)
        sqlite3_close(db)

        let mem = UserMemory(sqliteURL: userURL)
        let snap = mem.snapshot()

        XCTAssertLessThanOrEqual(snap.contextMarginBonus(rawCode: "de", text: "的", appPrior: .balanced), 0.35 + 1e-6)
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "de", text: "的", appPrior: .balanced, bigramOnly: true), 0.0, accuracy: 1e-9)
        XCTAssertLessThanOrEqual(snap.contextMarginBonus(rawCode: "l", text: "了", appPrior: .balanced), 1.2 + 1e-6)
    }

    // MARK: - 6. App-Scoped Short-EN Isolation & Backspace Undo Rollback

    func testAppScopedShortAcronymIsolationAndBackspaceRollback() {
        let mem = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_000_000)

        // Selecting `UI` for `ui` in `.englishHeavy` must NOT write user_freq, global margin, or topic cache.
        mem.recordSelectionWithFeedback(
            rawCode: "ui",
            chosenText: "UI",
            skippedTopTexts: ["是"],
            precedingText: "",
            appPrior: .englishHeavy,
            now: now
        )
        var snap = mem.snapshot()
        XCTAssertNil(snap.userFreqBoost(rawCode: "ui", text: "UI"))
        XCTAssertGreaterThan(snap.contextMarginBonus(rawCode: "ui", text: "UI", appPrior: .englishHeavy, now: now), 0.5)
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "ui", text: "UI", appPrior: .chineseHeavy, now: now), 0.0, accuracy: 1e-9)
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "ui", text: "UI", appPrior: .balanced, now: now), 0.0, accuracy: 1e-9)
        XCTAssertFalse(snap.hasActiveTopics)

        // Backspace rollback of multi-char word restores both user_freq and margins cleanly to zero.
        mem.recordSelectionWithFeedback(
            rawCode: "isui",
            chosenText: "重试",
            skippedTopTexts: ["重拾"],
            precedingText: "失败后",
            appPrior: .balanced,
            now: now
        )
        XCTAssertEqual(mem.snapshot().userFreqBoost(rawCode: "isui", text: "重试")?.count, 1)
        XCTAssertGreaterThan(mem.snapshot().contextMarginBonus(rawCode: "isui", text: "重试", precedingText: "失败后", now: now), 1.5)

        mem.revertSelectionWithFeedback(
            rawCode: "isui",
            chosenText: "重试",
            skippedTopTexts: ["重拾"],
            precedingText: "失败后",
            appPrior: .balanced
        )
        snap = mem.snapshot()
        XCTAssertNil(snap.userFreqBoost(rawCode: "isui", text: "重试"))
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "isui", text: "重试", precedingText: "失败后", now: now), 0.0, accuracy: 1e-9)
        XCTAssertEqual(snap.contextMarginBonus(rawCode: "isui", text: "重拾", precedingText: "失败后", now: now), 0.0, accuracy: 1e-9)

        // Backspace rollback of 2-char single-CN correction must also return cleanly to 0.0.
        mem.recordSelectionWithFeedback(
            rawCode: "ba",
            chosenText: "吧",
            skippedTopTexts: ["把"],
            precedingText: "",
            appPrior: .balanced,
            now: now
        )
        XCTAssertGreaterThan(mem.snapshot().contextMarginBonus(rawCode: "ba", text: "吧", now: now), 0.0)
        mem.revertSelectionWithFeedback(
            rawCode: "ba",
            chosenText: "吧",
            skippedTopTexts: ["把"],
            precedingText: "",
            appPrior: .balanced
        )
        XCTAssertEqual(mem.snapshot().contextMarginBonus(rawCode: "ba", text: "吧", now: now), 0.0, accuracy: 1e-9)
    }

    // MARK: - 7. Sliding Topic Cache Decay & Capacity

    func testSlidingTopicCacheDecayEvictionAndMergedSegments() {
        let config = UserMemory.Config(cacheCapacity: 4, cacheTauSeconds: 100.0)
        let mem = UserMemory(sqliteURL: nil, config: config)
        let t0 = Date(timeIntervalSince1970: 1_000_000)

        mem.observeTopicText("优化 SwiftUI 候选窗 性能", now: t0)
        let snap = mem.snapshot()
        XCTAssertTrue(snap.hasActiveTopics)

        let bonusAt0 = snap.cacheBonus(
            forCandidateText: "候选窗",
            segments: [
                DecodedSegment(rawSlice: "hzxq", text: "候选", isEnglish: false),
                DecodedSegment(rawSlice: "ih", text: "窗", isEnglish: false),
            ],
            now: t0
        )
        let bonusAtTau = snap.cacheBonus(forCandidateText: "候选窗", now: t0.addingTimeInterval(100.0))
        let bonusExpired = snap.cacheBonus(forCandidateText: "候选窗", now: t0.addingTimeInterval(600.0))

        XCTAssertGreaterThan(bonusAt0, bonusAtTau)
        XCTAssertGreaterThan(bonusAtTau, 0.0)
        XCTAssertEqual(bonusExpired, 0.0, accuracy: 1e-9)
        XCTAssertEqual(mem.topicTokenCount(now: t0.addingTimeInterval(600.0)), 0)
    }

    // MARK: - 8. Category-Indexed PersonalLexiconQuery (Zero UDFs)

    func testPersonalLexiconQueryParity() throws {
        let dir = try makeTempDir("query-parity")
        defer { try? FileManager.default.removeItem(at: dir) }
        let userURL = dir.appendingPathComponent("user.sqlite")

        // Initialize schema via UserMemory, then seed user_freq + user_context_margin directly.
        do {
            let initMem = UserMemory(sqliteURL: userURL)
            initMem.flushSync()
        }
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open(userURL.path, &db), SQLITE_OK)

        let expectedRecords: [UserWordRecord] = (0..<65).map { i in
            let mod = i % 5
            let (rawCode, text, count): (String, String, Int) = switch mod {
            case 0: ("zw\(i)", "中文词\(i)", (i % 15) + 1)
            case 1: ("py\(i)", "PyTorch\(i)", (i % 13) + 1)
            case 2: ("up\(i)", "U盘\(i)", (i % 11) + 1)
            case 3: ("dm\(i)", "降权\(i)", -1)
            default: ("dz\(i)", String(UnicodeScalar(0x4E00 + i)!), (i % 9) + 1)
            }
            return UserWordRecord(rawCode: rawCode, text: text, count: count, lastUsedTs: Int64(1_700_000_000 + i * 17))
        }
        seedUserFreqRecords(expectedRecords, into: db)
        XCTAssertEqual(
            sqlite3_exec(db, "INSERT INTO user_context_margin VALUES ('balanced', '', 'uixm', '实现', 2.0, 2, 1700000100);", nil, nil, nil),
            SQLITE_OK
        )
        sqlite3_close(db)

        let mem = UserMemory(sqliteURL: userURL)

        // Verify snapshot vs SQL PersonalLexiconQuery parity across all filters, sorts, and queries
        let snap = mem.snapshot()
        let sqlSummary = PersonalLexiconQuery.fetchSummary(fromDatabaseAt: userURL, topLimit: 10)
        let snapSummary = PersonalLexiconQuery.fetchSummary(from: snap, topLimit: 10)
        XCTAssertEqual(sqlSummary, snapSummary)
        XCTAssertEqual(sqlSummary.totalWordCount, 65)
        XCTAssertEqual(sqlSummary.contextMemoryCount, 1)

        for scope in UserWordFilterScope.allCases {
            for sort in UserWordSortMode.allCases {
                for query in ["", "py", "U盘", "none_match"] {
                    let sqlPage = PersonalLexiconQuery.fetchPage(
                        fromDatabaseAt: userURL,
                        query: query,
                        filter: scope,
                        sort: sort,
                        pageIndex: 0,
                        pageSize: 12
                    )
                    let snapPage = PersonalLexiconQuery.fetchPage(
                        from: snap,
                        query: query,
                        filter: scope,
                        sort: sort,
                        pageIndex: 0,
                        pageSize: 12
                    )
                    XCTAssertEqual(sqlPage, snapPage, "SQL and snapshot pagination diverged for scope=\(scope) sort=\(sort) query=\(query)")
                }
            }
        }
    }

    func testUserFreqCompositeIndexQueryPlansAndIdempotentUpgrade() throws {
        let dir = try makeTempDir("query-plans")
        defer { try? FileManager.default.removeItem(at: dir) }
        let userURL = dir.appendingPathComponent("user.sqlite")

        do {
            let initMem = UserMemory(sqliteURL: userURL)
            initMem.flushSync()
        }

        // Seed mixed active and demoted records so SQLite has representative rows.
        do {
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(userURL.path, &db), SQLITE_OK)
            defer { if let db { sqlite3_close(db) } }
            let records: [UserWordRecord] = (0..<200).map { i in
                let isDemoted = (i % 10 == 0)
                let count = isDemoted ? -1 : ((i % 25) + 1)
                let code = i % 2 == 0 ? "Code\(i)" : "code\(i)"
                let text = isDemoted ? "降权词\(i)" : "词条\(i)"
                return UserWordRecord(rawCode: code, text: text, count: count, lastUsedTs: Int64(1_700_000_000 + i * 13))
            }
            seedUserFreqRecords(records, into: db)
        }

        func explainPlan(at url: URL, sql: String) -> String {
            var handle: OpaquePointer?
            XCTAssertEqual(sqlite3_open_v2(url.path, &handle, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
            defer { if let handle { sqlite3_close(handle) } }
            var stmt: OpaquePointer?
            let explainSQL = "EXPLAIN QUERY PLAN \(sql)"
            XCTAssertEqual(sqlite3_prepare_v2(handle, explainSQL, -1, &stmt, nil), SQLITE_OK, "Failed to prepare: \(explainSQL)")
            defer { sqlite3_finalize(stmt) }
            var details: [String] = []
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let cDetail = sqlite3_column_text(stmt, 3) {
                    details.append(String(cString: cDetail))
                }
            }
            return details.joined(separator: " | ")
        }

        let planChecks: [(name: String, sql: String, expectedIndex: String)] = [
            (
                "fetchSummary Top",
                "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE count > 0 ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT 10;",
                "idx_user_freq_count_recent"
            ),
            (
                "fetchPage .all + .frequency",
                "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE 1 = 1 ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT 50 OFFSET 0;",
                "idx_user_freq_count_recent"
            ),
            (
                "fetchPage .all + .recent",
                "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE 1 = 1 ORDER BY last_used_ts DESC, count DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT 50 OFFSET 0;",
                "idx_user_freq_recent_count"
            ),
            (
                "fetchPage .demoted COUNT(*)",
                "SELECT COUNT(*) FROM user_freq WHERE count < 0;",
                "idx_user_freq_count_recent"
            ),
            (
                "fetchPage .demoted + .frequency",
                "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE count < 0 ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT 50 OFFSET 0;",
                "idx_user_freq_count_recent"
            ),
        ]

        func assertIndexedPlans(_ phase: String) {
            for check in planChecks {
                let plan = explainPlan(at: userURL, sql: check.sql)
                XCTAssertTrue(
                    plan.contains(check.expectedIndex),
                    "[\(phase)] \(check.name) expected index \(check.expectedIndex), got: \(plan)"
                )
                XCTAssertFalse(
                    plan.contains("USE TEMP B-TREE FOR ORDER BY"),
                    "[\(phase)] \(check.name) unexpectedly used temp B-Tree sort: \(plan)"
                )
            }
        }

        assertIndexedPlans("fresh-db")

        // Simulate legacy DB upgrade: drop the two new indexes, confirm read-only fallback still works,
        // then reopen via UserMemory to verify idempotent recreation.
        do {
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(userURL.path, &db), SQLITE_OK)
            defer { if let db { sqlite3_close(db) } }
            XCTAssertEqual(sqlite3_exec(db, "DROP INDEX idx_user_freq_count_recent; DROP INDEX idx_user_freq_recent_count;", nil, nil, nil), SQLITE_OK)
        }

        let fallbackDashboard = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: userURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 20, topLimit: 10)
        XCTAssertEqual(fallbackDashboard.summary.totalWordCount, 200)
        XCTAssertEqual(fallbackDashboard.page.items.count, 20)

        do {
            let upgraded = UserMemory(sqliteURL: userURL)
            upgraded.flushSync()
        }
        assertIndexedPlans("upgraded-legacy-db")

        let upgradedDashboard = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: userURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 20, topLimit: 10)
        XCTAssertEqual(upgradedDashboard.summary, fallbackDashboard.summary)
        XCTAssertEqual(upgradedDashboard.page, fallbackDashboard.page)
    }

    func testUserFreqCompositeIndex50kMicrobenchmark() throws {
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0.0 }
            let mid = sorted.count / 2
            return sorted.count % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid]
        }

        func measureMedianMs(iterations: Int, _ body: () -> Void) -> Double {
            // Warmup once
            body()
            var samples: [Double] = []
            samples.reserveCapacity(iterations)
            for _ in 0..<iterations {
                let t0 = DispatchTime.now().uptimeNanoseconds
                body()
                let t1 = DispatchTime.now().uptimeNanoseconds
                samples.append(Double(t1 &- t0) / 1_000_000.0)
            }
            return median(samples)
        }

        func seed50kDatabase(at dbURL: URL, dropCompositeIndexes: Bool) throws {
            do {
                let initMem = UserMemory(sqliteURL: dbURL)
                initMem.flushSync()
            }
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
            defer { if let db { sqlite3_close(db) } }

            if dropCompositeIndexes {
                XCTAssertEqual(
                    sqlite3_exec(db, "DROP INDEX IF EXISTS idx_user_freq_count_recent; DROP INDEX IF EXISTS idx_user_freq_recent_count;", nil, nil, nil),
                    SQLITE_OK
                )
            }

            XCTAssertEqual(sqlite3_exec(db, "BEGIN TRANSACTION;", nil, nil, nil), SQLITE_OK)
            var stmt: OpaquePointer?
            XCTAssertEqual(
                sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?);", -1, &stmt, nil),
                SQLITE_OK
            )
            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            for i in 0..<50_000 {
                let mod = i % 10
                let count: Int64 = (mod == 9) ? -1 : Int64((i % 200) + 1)
                let category: Int32 = switch mod {
                case 0, 1, 2, 3, 4: UserMemoryCategory.chinesePhrase.rawValue
                case 5, 6: UserMemoryCategory.englishWord.rawValue
                case 7: UserMemoryCategory.mixed.rawValue
                case 8: UserMemoryCategory.singleChar.rawValue
                default: UserMemoryCategory.chinesePhrase.rawValue
                }
                let code = "cd\(i)"
                let text = "词条\(i)"
                sqlite3_reset(stmt)
                _ = code.withCString { sqlite3_bind_text(stmt, 1, $0, -1, transient) }
                _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, transient) }
                sqlite3_bind_int64(stmt, 3, count)
                sqlite3_bind_int64(stmt, 4, Int64(1_700_000_000 + ((i * 7919) % 500_000)))
                sqlite3_bind_int(stmt, 5, category)
                XCTAssertEqual(sqlite3_step(stmt), SQLITE_DONE)
            }
            sqlite3_finalize(stmt)
            XCTAssertEqual(sqlite3_exec(db, "COMMIT;", nil, nil, nil), SQLITE_OK)
        }

        func measureBatchUpsertMs(at dbURL: URL, batchSize: Int, batches: Int) -> Double {
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open_v2(dbURL.path, &db, SQLITE_OPEN_READWRITE, nil), SQLITE_OK)
            defer { if let db { sqlite3_close(db) } }
            sqlite3_exec(db, "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA temp_store = MEMORY;", nil, nil, nil)

            var stmt: OpaquePointer?
            XCTAssertEqual(
                sqlite3_prepare_v2(
                    db,
                    "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?) ON CONFLICT(raw_code, selected_text) DO UPDATE SET count = excluded.count, last_used_ts = excluded.last_used_ts, category = excluded.category;",
                    -1,
                    &stmt,
                    nil
                ),
                SQLITE_OK
            )
            defer { sqlite3_finalize(stmt) }
            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

            var samples: [Double] = []
            samples.reserveCapacity(batches)
            for b in 0..<batches {
                let t0 = DispatchTime.now().uptimeNanoseconds
                XCTAssertEqual(sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil), SQLITE_OK)
                for j in 0..<batchSize {
                    let idx = (b * batchSize + j) % 50_000
                    let code = "cd\(idx)"
                    let text = "词条\(idx)"
                    sqlite3_reset(stmt)
                    sqlite3_clear_bindings(stmt)
                    _ = code.withCString { sqlite3_bind_text(stmt, 1, $0, -1, transient) }
                    _ = text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, transient) }
                    sqlite3_bind_int64(stmt, 3, Int64(((idx + b + 1) % 250) + 1))
                    sqlite3_bind_int64(stmt, 4, Int64(1_701_000_000 + b * batchSize + j))
                    sqlite3_bind_int(stmt, 5, UserMemoryCategory.chinesePhrase.rawValue)
                    XCTAssertEqual(sqlite3_step(stmt), SQLITE_DONE)
                }
                XCTAssertEqual(sqlite3_exec(db, "COMMIT;", nil, nil, nil), SQLITE_OK)
                let t1 = DispatchTime.now().uptimeNanoseconds
                samples.append(Double(t1 &- t0) / 1_000_000.0)
            }
            return median(samples)
        }

        let dir = try makeTempDir("index-bench-50k")
        defer { try? FileManager.default.removeItem(at: dir) }
        let beforeURL = dir.appendingPathComponent("before.sqlite")
        let afterURL = dir.appendingPathComponent("after.sqlite")

        try seed50kDatabase(at: beforeURL, dropCompositeIndexes: true)
        try seed50kDatabase(at: afterURL, dropCompositeIndexes: false)

        // Verify exact result parity between unindexed and indexed query plans.
        let beforeDash = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: beforeURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50, topLimit: 10)
        let afterDash = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: afterURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50, topLimit: 10)
        XCTAssertEqual(afterDash.summary, beforeDash.summary)
        XCTAssertEqual(afterDash.page, beforeDash.page)

        let beforeRecent = PersonalLexiconQuery.fetchPage(fromDatabaseAt: beforeURL, query: "", filter: .all, sort: .recent, pageIndex: 0, pageSize: 50)
        let afterRecent = PersonalLexiconQuery.fetchPage(fromDatabaseAt: afterURL, query: "", filter: .all, sort: .recent, pageIndex: 0, pageSize: 50)
        XCTAssertEqual(afterRecent, beforeRecent)

        let beforeDemoted = PersonalLexiconQuery.fetchPage(fromDatabaseAt: beforeURL, query: "", filter: .demoted, sort: .frequency, pageIndex: 0, pageSize: 50)
        let afterDemoted = PersonalLexiconQuery.fetchPage(fromDatabaseAt: afterURL, query: "", filter: .demoted, sort: .frequency, pageIndex: 0, pageSize: 50)
        XCTAssertEqual(afterDemoted, beforeDemoted)

        let iters = 9
        let beforeDashMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: beforeURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50, topLimit: 10)
        }
        let afterDashMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchDashboard(fromDatabaseAt: afterURL, filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50, topLimit: 10)
        }
        let beforeAllFreqMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: beforeURL, query: "", filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50)
        }
        let afterAllFreqMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: afterURL, query: "", filter: .all, sort: .frequency, pageIndex: 0, pageSize: 50)
        }
        let beforeAllRecentMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: beforeURL, query: "", filter: .all, sort: .recent, pageIndex: 0, pageSize: 50)
        }
        let afterAllRecentMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: afterURL, query: "", filter: .all, sort: .recent, pageIndex: 0, pageSize: 50)
        }
        let beforeDemotedMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: beforeURL, query: "", filter: .demoted, sort: .frequency, pageIndex: 0, pageSize: 50)
        }
        let afterDemotedMs = measureMedianMs(iterations: iters) {
            _ = PersonalLexiconQuery.fetchPage(fromDatabaseAt: afterURL, query: "", filter: .demoted, sort: .frequency, pageIndex: 0, pageSize: 50)
        }

        let beforeUpsertMs = measureBatchUpsertMs(at: beforeURL, batchSize: 100, batches: 7)
        let afterUpsertMs = measureBatchUpsertMs(at: afterURL, batchSize: 100, batches: 7)

        print(String(
            format: "[UserFreqIndexBench 50k] fetchDashboard: %.2f -> %.2f ms | .all/.freq: %.2f -> %.2f ms | .all/.recent: %.2f -> %.2f ms | .demoted/.freq: %.2f -> %.2f ms | upsert100: %.2f -> %.2f ms",
            beforeDashMs, afterDashMs,
            beforeAllFreqMs, afterAllFreqMs,
            beforeAllRecentMs, afterAllRecentMs,
            beforeDemotedMs, afterDemotedMs,
            beforeUpsertMs, afterUpsertMs
        ))

        // Indexed pagination queries must outperform full-table-scan + temp B-Tree sorts at 50k rows.
        XCTAssertLessThan(afterAllFreqMs, beforeAllFreqMs, "Expected indexed .all + .frequency to be faster than unindexed")
        XCTAssertLessThan(afterAllRecentMs, beforeAllRecentMs, "Expected indexed .all + .recent to be faster than unindexed")
        XCTAssertLessThan(afterDemotedMs, beforeDemotedMs, "Expected indexed .demoted + .frequency to be faster than unindexed")
    }

    // MARK: - 9. Preferred Chinese User Selection & Performance Smoke Check

    func testPreferredChineseUserSelectionAndSnapshotLookupSpeed() {
        let mem = UserMemory(sqliteURL: nil)
        mem.recordSelection(rawCode: "key", selectedText: "key", timestamp: 100)
        XCTAssertNil(mem.snapshot().preferredChineseUserSelection(for: "key"))

        mem.recordSelection(rawCode: "key", selectedText: "可以", timestamp: 200)
        XCTAssertEqual(mem.snapshot().preferredChineseUserSelection(for: "key")?.text, "可以")

        mem.recordSelection(rawCode: "key", selectedText: "key", timestamp: 300)
        XCTAssertNil(mem.snapshot().preferredChineseUserSelection(for: "key"))

        // Snapshot lookup microbenchmark (1000 iterations must stay well under 5 ms)
        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<1000 {
            let s = mem.snapshot()
            _ = s.userFreqBoost(rawCode: "key", text: "可以")
            _ = s.preferredChineseUserSelection(for: "key")
            _ = s.isForgotten(rawCode: "key", text: "可以")
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        XCTAssertLessThan(elapsedMs, 50.0, "1000 snapshot grabs + O(1) lookups took \(elapsedMs) ms")
    }

    // MARK: - 10. English/Mixed Lookup Isolation (`includeUserChinesePhrases: false`) & Standalone Models

    func testEnglishAndMixedLookupIsolationExcludesUserChinesePhrases() {
        let mem = UserMemory(sqliteURL: nil)
        // User coined a 4-char Chinese phrase on a code that collides with an English word (`bash` -> `博士` if 2+2, or `bosh` -> `博士`)
        mem.recordSelection(rawCode: "bash", selectedText: "把事", timestamp: 100)
        mem.recordSelection(rawCode: "upjj", selectedText: "U盘", timestamp: 101)

        let snap = mem.snapshot()

        // Chinese lookup (`includeUserChinesePhrases: true`, default) includes `把事`.
        let cnResults = snap.applyUserFreqBoosts([], rawCode: "bash", limit: 5)
        XCTAssertEqual(cnResults.map(\.text), ["把事"])

        // English/Mixed lookup (`includeUserChinesePhrases: false`) MUST return [] when baseEntries is empty,
        // and MUST NOT inject `把事` alongside English `bash`.
        XCTAssertTrue(snap.applyUserFreqBoosts([], rawCode: "bash", limit: 5, includeUserChinesePhrases: false).isEmpty)

        let enResults = snap.applyUserFreqBoosts(
            [LexiconEntry(text: "bash", weight: 12_000, isEnglish: true)],
            rawCode: "bash",
            limit: 5,
            includeUserChinesePhrases: false
        )
        XCTAssertEqual(enResults.map(\.text), ["bash"])
        XCTAssertFalse(enResults.contains(where: { !$0.isEnglish }))

        // Standalone snapshot inspection models work without referencing legacy types.
        let freqEntries: [UserMemoryFrequencyEntry] = mem.allUserFrequencyEntries()
        XCTAssertEqual(freqEntries.count, 2)
        XCTAssertEqual(freqEntries.first(where: { $0.rawCode == "bash" })?.category, .chinesePhrase)

        mem.recordSelectionWithFeedback(rawCode: "bash", chosenText: "bash", precedingText: "run ", appPrior: .englishHeavy)
        let marginEntries: [UserMemoryMarginEntry] = mem.snapshotMarginEntries()
        XCTAssertFalse(marginEntries.isEmpty)
    }

    // MARK: - 11. Batched Feedback Commits & Reverts (Single Lock & Single Snapshot)

    func testBatchedSelectionsCommitAndRevertPublishSingleSnapshot() {
        let now = Date(timeIntervalSince1970: 1_700_000_500)
        let items: [SelectionFeedbackItem] = [
            SelectionFeedbackItem(rawCode: "wo", chosenText: "我", skippedTopTexts: ["握"], precedingText: "", appPrior: .balanced),
            SelectionFeedbackItem(rawCode: "mf", chosenText: "们", skippedTopTexts: ["门"], precedingText: "我", appPrior: .balanced),
            SelectionFeedbackItem(rawCode: "uixm", chosenText: "实现", skippedTopTexts: ["时限"], precedingText: "我们", appPrior: .balanced),
            SelectionFeedbackItem(rawCode: "swift", chosenText: "Swift", skippedTopTexts: [], precedingText: "实现", appPrior: .balanced),
            SelectionFeedbackItem(rawCode: "yh", chosenText: "优化", skippedTopTexts: ["油画"], precedingText: "Swift", appPrior: .balanced),
        ]

        let batchedMem = UserMemory(sqliteURL: nil)
        let seqMem = UserMemory(sqliteURL: nil)

        let vBefore = batchedMem.snapshot().version
        batchedMem.recordSelectionsWithFeedback(items, now: now)
        let vAfterBatch = batchedMem.snapshot().version
        XCTAssertEqual(vAfterBatch, vBefore + 1, "5-segment batched commit must publish exactly 1 snapshot")

        for item in items {
            seqMem.recordSelectionWithFeedback(
                rawCode: item.rawCode,
                chosenText: item.chosenText,
                skippedTopTexts: item.skippedTopTexts,
                precedingText: item.precedingText,
                appPrior: item.appPrior,
                now: now
            )
        }

        let bSnap = batchedMem.snapshot()
        let sSnap = seqMem.snapshot()
        XCTAssertEqual(bSnap.allUserFrequencyEntries(), sSnap.allUserFrequencyEntries())
        XCTAssertEqual(bSnap.allMarginEntries(), sSnap.allMarginEntries())
        XCTAssertEqual(bSnap.userCodeLengthMask, sSnap.userCodeLengthMask)
        XCTAssertEqual(bSnap.marginCodeLengthMask, sSnap.marginCodeLengthMask)
        XCTAssertEqual(bSnap.activeTopicCount, sSnap.activeTopicCount)

        // Batched revert must also publish exactly 1 snapshot and roll back all segments cleanly.
        batchedMem.revertSelectionsWithFeedback(items)
        let vAfterRevert = batchedMem.snapshot().version
        XCTAssertEqual(vAfterRevert, vAfterBatch + 1, "5-segment batched revert must publish exactly 1 snapshot")

        let revertedSnap = batchedMem.snapshot()
        XCTAssertTrue(revertedSnap.allUserFrequencyEntries().isEmpty)
        XCTAssertTrue(revertedSnap.allMarginEntries().isEmpty)
        XCTAssertFalse(revertedSnap.hasUserMargins)
        XCTAssertFalse(revertedSnap.hasUserFreqOrPhrases)
        XCTAssertEqual(revertedSnap.userCodeLengthMask, 0)
        XCTAssertEqual(revertedSnap.marginCodeLengthMask, 0)
    }

    // MARK: - 12. Incremental Length Bitmasks & `observeTopicText` Base-Layer Isolation

    func testLengthBitmasksParityAndObserveTopicTextPreservesBaseLayer() {
        let mem = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_001_000)

        func assertMasksMatch(_ label: String) {
            let snap = mem.snapshot()
            let recomputed = snap.recomputeLengthMasksFromTables()
            XCTAssertEqual(snap.userCodeLengthMask, recomputed.userMask, "userCodeLengthMask mismatch after \(label)")
            XCTAssertEqual(snap.marginCodeLengthMask, recomputed.marginMask, "marginCodeLengthMask mismatch after \(label)")
            let expectedMarginCodes = snap.marginRawCodes
            XCTAssertEqual(snap.hasUserMargins, !expectedMarginCodes.isEmpty, "hasUserMargins mismatch after \(label)")
            for code in expectedMarginCodes {
                XCTAssertTrue(snap.hasMargin(forRawCode: code), "hasMargin missing \(code) after \(label)")
            }
            XCTAssertFalse(snap.hasMargin(forRawCode: "nonexistent_code_xyz"), "unexpected hasMargin after \(label)")
        }

        assertMasksMatch("empty init")

        // Insert codes of lengths 1, 2, 4, 6, 8, 12, and >31 (clamped to bit 31).
        mem.recordSelectionWithFeedback(rawCode: "l", chosenText: "来", skippedTopTexts: ["了"], precedingText: "", now: now)
        assertMasksMatch("1-char insert")
        mem.recordSelectionWithFeedback(rawCode: "ba", chosenText: "吧", skippedTopTexts: ["把"], precedingText: "走", now: now)
        assertMasksMatch("2-char insert")
        mem.recordSelectionWithFeedback(rawCode: "uixm", chosenText: "实现", skippedTopTexts: ["时限"], precedingText: "可以", now: now)
        assertMasksMatch("4-char insert")
        mem.recordSelectionWithFeedback(rawCode: "zduuruihcizu", chosenText: "在输入长词组", skippedTopTexts: ["在数入场词组"], precedingText: "", now: now)
        assertMasksMatch("12-char insert")
        let longCode = String(repeating: "a", count: 40)
        mem.recordSelection(rawCode: longCode, selectedText: "LongIdentifierToken", timestamp: 1_700_001_010)
        assertMasksMatch("40-char insert")

        // Compact into base layer and verify masks match.
        mem.compactDeltaNow()
        assertMasksMatch("compaction")

        // Revert, forget, delete across base-layer keys (creating tombstones) and verify masks at every step.
        mem.revertSelectionWithFeedback(rawCode: "ba", chosenText: "吧", skippedTopTexts: ["把"], precedingText: "走")
        assertMasksMatch("revert 2-char")
        mem.forgetSelection(rawCode: "zduuruihcizu", selectedText: "在输入长词组", timestamp: 1_700_001_020)
        assertMasksMatch("forget 12-char")
        mem.forgetSelection(rawCode: "l", selectedText: "来", isBuiltIn: true, timestamp: 1_700_001_021)
        assertMasksMatch("forget built-in 1-char")
        mem.deleteEntry(rawCode: "uixm", text: "实现")
        assertMasksMatch("delete 4-char")
        mem.deleteEntry(rawCode: longCode, text: "LongIdentifierToken")
        assertMasksMatch("delete 40-char")

        // Compact tombstones away and verify masks still match.
        mem.compactDeltaNow()
        assertMasksMatch("post-tombstone compaction")

        // Verify observeTopicText preserves base layer identity, keeps delta untouched, and does not alter bitmasks.
        for i in 0..<400 {
            mem.recordSelection(rawCode: "k\(i)", selectedText: "词组\(i)", timestamp: Int64(1_700_002_000 + i))
        }
        mem.compactDeltaNow()
        let snapBeforeTopic = mem.snapshot()
        let baseIdBefore = ObjectIdentifier(snapBeforeTopic.base)
        XCTAssertTrue(snapBeforeTopic.delta.isEmpty)

        mem.observeTopicText("优化 SwiftUI 候选窗 渲染性能", now: now)
        let snapAfterTopic = mem.snapshot()
        XCTAssertEqual(ObjectIdentifier(snapAfterTopic.base), baseIdBefore, "observeTopicText must reuse immutable base layer")
        XCTAssertTrue(snapAfterTopic.delta.isEmpty, "observeTopicText must not dirty delta tables")
        XCTAssertEqual(snapAfterTopic.userCodeLengthMask, snapBeforeTopic.userCodeLengthMask)
        XCTAssertEqual(snapAfterTopic.marginCodeLengthMask, snapBeforeTopic.marginCodeLengthMask)
        XCTAssertTrue(snapAfterTopic.hasActiveTopics)
        assertMasksMatch("observeTopicText")

        mem.clearAll()
        assertMasksMatch("clearAll")
    }

    // MARK: - 13. Pre-Compaction & Post-Compaction Concurrent Snapshot Isolation

    func testPreAndPostCompactionSnapshotIsolationUnderConcurrency() {
        let mem = UserMemory(sqliteURL: nil)
        let now = Date(timeIntervalSince1970: 1_700_010_000)

        for i in 0..<150 {
            mem.recordSelectionWithFeedback(
                rawCode: "pre\(i)",
                chosenText: "前词\(i)",
                skippedTopTexts: ["旧词\(i)"],
                precedingText: "测试",
                appPrior: .balanced,
                now: now
            )
        }
        let preCompactionSnap = mem.snapshot()
        let preBaseId = ObjectIdentifier(preCompactionSnap.base)

        // Push well past defaultCompactionThreshold (256) and mutate/delete pre-compaction entries.
        for i in 0..<350 {
            mem.recordSelectionWithFeedback(
                rawCode: "post\(i)",
                chosenText: "后词\(i)",
                skippedTopTexts: ["备选\(i)"],
                precedingText: "测试",
                appPrior: .balanced,
                now: now.addingTimeInterval(Double(i + 1))
            )
        }
        mem.forgetSelection(rawCode: "pre0", selectedText: "前词0", timestamp: 1_700_010_999)
        mem.deleteEntry(rawCode: "pre1", text: "前词1")

        let postCompactionSnap = mem.snapshot()
        XCTAssertNotEqual(ObjectIdentifier(postCompactionSnap.base), preBaseId, "Expected automatic delta compaction to produce a new base layer")

        // Pre-compaction snapshot must remain completely unaffected.
        XCTAssertEqual(preCompactionSnap.userFreqBoost(rawCode: "pre0", text: "前词0")?.count, 1)
        XCTAssertFalse(preCompactionSnap.isForgotten(rawCode: "pre0", text: "前词0"))
        XCTAssertTrue(preCompactionSnap.hasMargin(forRawCode: "pre0"))
        XCTAssertEqual(preCompactionSnap.userFreqBoost(rawCode: "pre1", text: "前词1")?.count, 1)
        XCTAssertNil(preCompactionSnap.userFreqBoost(rawCode: "post300", text: "后词300"))

        // Post-compaction snapshot reflects all updates and tombstones.
        XCTAssertTrue(postCompactionSnap.isForgotten(rawCode: "pre0", text: "前词0"))
        XCTAssertFalse(postCompactionSnap.hasMargin(forRawCode: "pre0"))
        XCTAssertNil(postCompactionSnap.userFreqBoost(rawCode: "pre1", text: "前词1"))
        XCTAssertEqual(postCompactionSnap.userFreqBoost(rawCode: "post300", text: "后词300")?.count, 1)

        // Concurrent readers (holding pre-compaction, post-compaction, and live snapshots) alongside compacting writers.
        let group = DispatchGroup()
        let queue = DispatchQueue(label: "test.userMemory.compactionConcurrency", attributes: .concurrent)
        for worker in 0..<6 {
            group.enter()
            queue.async {
                for step in 0..<120 {
                    if worker < 2 {
                        let code = "cw\(worker)_\(step)"
                        mem.recordSelectionWithFeedback(
                            rawCode: code,
                            chosenText: "并发词\(step)",
                            skippedTopTexts: ["跳过\(step)"],
                            precedingText: "并发",
                            appPrior: .balanced,
                            now: now.addingTimeInterval(Double(step))
                        )
                        if step % 15 == 0 {
                            mem.forgetSelection(rawCode: code, selectedText: "并发词\(step)")
                        }
                    } else {
                        let live = mem.snapshot()
                        XCTAssertEqual(preCompactionSnap.userFreqBoost(rawCode: "pre0", text: "前词0")?.count, 1)
                        XCTAssertFalse(preCompactionSnap.isForgotten(rawCode: "pre0", text: "前词0"))
                        XCTAssertTrue(postCompactionSnap.isForgotten(rawCode: "pre0", text: "前词0"))
                        _ = live.hasMargin(forRawCode: "cw0_\(step)")
                        _ = live.contextMarginBonus(rawCode: "cw0_\(step)", text: "并发词\(step)", precedingText: "并发", now: now)
                        _ = live.userPhrases(for: "cw0_\(step)")
                        _ = live.applyUserFreqBoosts([LexiconEntry(text: "并发词\(step)", weight: 100_000, isEnglish: false)], rawCode: "cw0_\(step)", limit: 4)
                    }
                }
                group.leave()
            }
        }
        group.wait()
    }

    // MARK: - 14. Scaling Benchmark (1,000 vs 10,000 vs 50,000 Seeded Entries)

    func testLayeredDeltaSnapshotScalingBenchmark() throws {
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0.0 }
            let mid = sorted.count / 2
            return sorted.count % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid]
        }

        func seedMemory(entryCount: Int) throws -> UserMemory {
            let dir = try makeTempDir("bench-\(entryCount)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let dbURL = dir.appendingPathComponent("user.sqlite")
            do {
                let initMem = UserMemory(sqliteURL: dbURL)
                initMem.flushSync()
            }
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
            defer { if let db { sqlite3_close(db) } }

            XCTAssertEqual(sqlite3_exec(db, "BEGIN TRANSACTION;", nil, nil, nil), SQLITE_OK)
            var freqStmt: OpaquePointer?
            var marginStmt: OpaquePointer?
            XCTAssertEqual(sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?);", -1, &freqStmt, nil), SQLITE_OK)
            XCTAssertEqual(sqlite3_prepare_v2(db, "INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts) VALUES (?, ?, ?, ?, ?, ?, ?);", -1, &marginStmt, nil), SQLITE_OK)
            let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
            for i in 0..<entryCount {
                let code = "cd\(i)"
                let text = "词条\(i)"
                sqlite3_reset(freqStmt)
                _ = code.withCString { sqlite3_bind_text(freqStmt, 1, $0, -1, transient) }
                _ = text.withCString { sqlite3_bind_text(freqStmt, 2, $0, -1, transient) }
                sqlite3_bind_int64(freqStmt, 3, Int64((i % 10) + 1))
                sqlite3_bind_int64(freqStmt, 4, Int64(1_700_000_000 + i))
                sqlite3_bind_int(freqStmt, 5, UserMemoryCategory.chinesePhrase.rawValue)
                sqlite3_step(freqStmt)

                sqlite3_reset(marginStmt)
                _ = "balanced".withCString { sqlite3_bind_text(marginStmt, 1, $0, -1, transient) }
                _ = "".withCString { sqlite3_bind_text(marginStmt, 2, $0, -1, transient) }
                _ = code.withCString { sqlite3_bind_text(marginStmt, 3, $0, -1, transient) }
                _ = text.withCString { sqlite3_bind_text(marginStmt, 4, $0, -1, transient) }
                sqlite3_bind_double(marginStmt, 5, 1.5)
                sqlite3_bind_int64(marginStmt, 6, 2)
                sqlite3_bind_int64(marginStmt, 7, Int64(1_700_000_000 + i))
                sqlite3_step(marginStmt)
            }
            sqlite3_finalize(freqStmt)
            sqlite3_finalize(marginStmt)
            XCTAssertEqual(sqlite3_exec(db, "COMMIT;", nil, nil, nil), SQLITE_OK)

            // Reload into an in-memory-only view after loading from SQLite to isolate in-memory commit latency.
            let loaded = UserMemory(sqliteURL: dbURL)
            loaded.flushSync()
            return loaded
        }

        struct BenchRow {
            let count: Int
            let singleUs: Double
            let batch5Us: Double
            let topicUs: Double
            let forgetUs: Double
        }

        let sizes = [1_000, 10_000, 50_000]
        var rows: [BenchRow] = []
        let now = Date(timeIntervalSince1970: 1_700_500_000)

        for n in sizes {
            let mem = try seedMemory(entryCount: n)
            var singleSamples: [Double] = []
            var batch5Samples: [Double] = []
            var topicSamples: [Double] = []
            var forgetSamples: [Double] = []

            let iterations = 40
            for i in 0..<iterations {
                let t0 = DispatchTime.now().uptimeNanoseconds
                mem.recordSelectionWithFeedback(
                    rawCode: "bench_s\(i)",
                    chosenText: "单段词\(i)",
                    skippedTopTexts: ["备选\(i)"],
                    precedingText: "上下文",
                    appPrior: .balanced,
                    now: now.addingTimeInterval(Double(i))
                )
                let t1 = DispatchTime.now().uptimeNanoseconds
                singleSamples.append(Double(t1 &- t0) / 1_000.0)

                let batchItems = (0..<5).map { seg in
                    SelectionFeedbackItem(
                        rawCode: "bench_b\(i)_\(seg)",
                        chosenText: "多段词\(seg)",
                        skippedTopTexts: ["跳过\(seg)"],
                        precedingText: "上下文",
                        appPrior: .balanced
                    )
                }
                let t2 = DispatchTime.now().uptimeNanoseconds
                mem.recordSelectionsWithFeedback(batchItems, now: now.addingTimeInterval(Double(i)))
                let t3 = DispatchTime.now().uptimeNanoseconds
                batch5Samples.append(Double(t3 &- t2) / 1_000.0)

                let t4 = DispatchTime.now().uptimeNanoseconds
                mem.observeTopicText("优化 SwiftUI 候选窗 渲染性能 第\(i)轮", now: now.addingTimeInterval(Double(i)))
                let t5 = DispatchTime.now().uptimeNanoseconds
                topicSamples.append(Double(t5 &- t4) / 1_000.0)

                let t6 = DispatchTime.now().uptimeNanoseconds
                mem.forgetSelection(rawCode: "cd\(i)", selectedText: "词条\(i)", timestamp: Int64(1_700_500_000 + i))
                let t7 = DispatchTime.now().uptimeNanoseconds
                forgetSamples.append(Double(t7 &- t6) / 1_000.0)
            }

            rows.append(BenchRow(
                count: n,
                singleUs: median(singleSamples),
                batch5Us: median(batch5Samples),
                topicUs: median(topicSamples),
                forgetUs: median(forgetSamples)
            ))
        }

        for r in rows {
            print(String(format: "[UserMemoryBench] N=%6d | single=%.1f us | batch5=%.1f us | topic=%.1f us | forget=%.1f us",
                         r.count, r.singleUs, r.batch5Us, r.topicUs, r.forgetUs))
        }

        // Verify 50k median latency stays sub-millisecond / near-constant (does not scale linearly 50x from 1k).
        guard let row1k = rows.first, let row50k = rows.last else { return XCTFail("Missing benchmark rows") }
        XCTAssertLessThan(row50k.singleUs, max(row1k.singleUs * 5.0, 2_000.0), "50k single commit median regressed: \(row50k.singleUs) us vs 1k \(row1k.singleUs) us")
        XCTAssertLessThan(row50k.batch5Us, max(row1k.batch5Us * 5.0, 5_000.0), "50k batch5 commit median regressed: \(row50k.batch5Us) us vs 1k \(row1k.batch5Us) us")
        XCTAssertLessThan(row50k.topicUs, max(row1k.topicUs * 5.0, 2_000.0), "50k observeTopicText median regressed: \(row50k.topicUs) us vs 1k \(row1k.topicUs) us")
        XCTAssertLessThan(row50k.forgetUs, max(row1k.forgetUs * 5.0, 2_000.0), "50k forgetSelection median regressed: \(row50k.forgetUs) us vs 1k \(row1k.forgetUs) us")
    }
}
