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

    // MARK: - 11. Odd-Prefix Hash Index Correctness, Lifecycle & Scalability

    func testOddPrefixIndexCorrectnessAndLifecycleParity() throws {
        let dir = try makeTempDir("odd-prefix-index")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        let mem = UserMemory(sqliteURL: dbURL)

        // 1. Empty memory returns empty immediately.
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).isEmpty)

        // 2. Seed multiple suffixes under the same prefix (including 'z' suffix and 'z'-ending prefix)
        //    plus multiple phrases sharing the same rawCode.
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 100)
        mem.recordSelection(rawCode: "dvle", selectedText: "对乐", timestamp: 101)
        mem.recordSelection(rawCode: "dvla", selectedText: "对拉", timestamp: 102)
        mem.recordSelection(rawCode: "dvlz", selectedText: "对组", timestamp: 103)
        mem.recordSelection(rawCode: "dvza", selectedText: "对杂", timestamp: 104)
        mem.recordSelection(rawCode: "dvzz", selectedText: "对资", timestamp: 105)
        mem.recordSelection(rawCode: "vegegsng", selectedText: "这个功能", timestamp: 106)

        // Repeated frequency update on an existing code must not duplicate code in prefix bucket.
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 107)
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 108)

        var snap = mem.snapshot()

        // Case normalization parity
        let expectedDvl = Set(["对了", "对乐", "对拉", "对组"])
        for variant in ["dvl", "DVL", "dVl"] {
            let res = snap.userPhrases(matchingPrefix: variant, exactCodeLength: 4)
            XCTAssertEqual(res.count, 4, "No duplicate entries expected for prefix \(variant)")
            XCTAssertEqual(Set(res.map(\.text)), expectedDvl)
        }
        // Verify updated frequency weight for "对了" (count == 3) > "对乐" (count == 1)
        let dvlEntries = snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4)
        let wDuiLe = try XCTUnwrap(dvlEntries.first(where: { $0.text == "对了" })?.weight)
        let wDuiYue = try XCTUnwrap(dvlEntries.first(where: { $0.text == "对乐" })?.weight)
        XCTAssertGreaterThan(wDuiLe, wDuiYue)

        // Boundary 'z'-ending prefix (`dvz` -> `dvza`, `dvzz`)
        let dvzRes = snap.userPhrases(matchingPrefix: "dvz", exactCodeLength: 4)
        XCTAssertEqual(Set(dvzRes.map(\.text)), Set(["对杂", "对资"]))

        // 8-char code matched by 7-char odd prefix
        let longRes = snap.userPhrases(matchingPrefix: "vegegsn", exactCodeLength: 8)
        XCTAssertEqual(longRes.map(\.text), ["这个功能"])

        // Invalid prefix guards & length bitmask pruning
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "", exactCodeLength: 1).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "d", exactCodeLength: 2).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 3).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 5).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dv1", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dv-", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "d中", exactCodeLength: 3).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "vegeg", exactCodeLength: 6).isEmpty)

        // 3. Forgetting one phrase of a shared rawCode keeps sibling phrases intact.
        mem.forgetSelection(rawCode: "dvle", selectedText: "对了", timestamp: 200)
        snap = mem.snapshot()
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对乐", "对拉", "对组"]))

        // Forgetting the last phrase of `dvle` removes `dvle` from bucket while keeping `dvla` & `dvlz`.
        mem.forgetSelection(rawCode: "dvle", selectedText: "对乐", timestamp: 201)
        snap = mem.snapshot()
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对拉", "对组"]))

        // 4. Revert selection removes newly added code & cleans up empty prefix bucket.
        mem.recordSelection(rawCode: "kdui", selectedText: "开始", timestamp: 202)
        XCTAssertEqual(mem.snapshot().userPhrases(matchingPrefix: "kdu", exactCodeLength: 4).map(\.text), ["开始"])
        mem.revertSelection(rawCode: "kdui", selectedText: "开始")
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "kdu", exactCodeLength: 4).isEmpty)

        // 5. Phonetic validator update rebuilds odd-prefix index and purges invalid phrases.
        mem.recordSelection(rawCode: "keiy", selectedText: "可以", timestamp: 203)
        XCTAssertEqual(mem.snapshot().userPhrases(matchingPrefix: "kei", exactCodeLength: 4).map(\.text), ["可以"])
        mem.setPhoneticMap(["可": ["ke"], "以": ["yi"]])
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "kei", exactCodeLength: 4).isEmpty)

        // 6. Persistence reload preserves odd-prefix index parity.
        mem.flushSync()
        mem.reloadFromDB()
        snap = mem.snapshot()
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对拉", "对组"]))
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvz", exactCodeLength: 4).map(\.text)), Set(["对杂", "对资"]))
        XCTAssertEqual(snap.userPhrases(matchingPrefix: "vegegsn", exactCodeLength: 8).map(\.text), ["这个功能"])

        // 7. clearAll empties odd-prefix index.
        mem.clearAll()
        snap = mem.snapshot()
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvz", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "vegegsn", exactCodeLength: 8).isEmpty)

        // 8. Direct UserMemorySnapshot init with nil userPhraseCodesByPrefix builds index automatically.
        let fallbackSnap = UserMemorySnapshot(
            version: 1,
            config: UserMemory.Config(),
            userFreqByCode: [:],
            userPhrasesByCode: [
                "dvle": [LexiconEntry(text: "对了", weight: 500_000, isEnglish: false)],
                "dvlz": [LexiconEntry(text: "对组", weight: 450_000, isEnglish: false)],
            ],
            margins: [:],
            marginRawCodes: [],
            forgottenTimestamps: [:],
            topicIndex: [:],
            activeTopicCount: 0,
            phoneticValidator: UserMemory.PhoneticValidator(hanziToCodes: [:], lookup: nil),
            nowProvider: { Date() }
        )
        XCTAssertEqual(Set(fallbackSnap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对了", "对组"]))
    }

    func testOddPrefixLookupScalabilityNearConstantTime() throws {
        let dir = try makeTempDir("odd-prefix-scale")
        defer { try? FileManager.default.removeItem(at: dir) }
        let letters = Array("abcdefghijklmnopqrstuvwxyz")

        func seedMemory(name: String, count: Int) throws -> UserMemorySnapshot {
            let dbURL = dir.appendingPathComponent("\(name).sqlite")
            do {
                let initMem = UserMemory(sqliteURL: dbURL)
                initMem.flushSync()
            }
            var records: [UserWordRecord] = [
                UserWordRecord(rawCode: "dvle", text: "对了", count: 2, lastUsedTs: 1),
                UserWordRecord(rawCode: "womfqu", text: "我们去", count: 2, lastUsedTs: 2),
                UserWordRecord(rawCode: "vegegsng", text: "这个功能", count: 2, lastUsedTs: 3),
                UserWordRecord(rawCode: "womfqukjte", text: "我们去看他", count: 2, lastUsedTs: 4),
            ]
            records.reserveCapacity(count + 4)
            for i in 0..<count {
                let c0 = letters[i % 26]
                let c1 = letters[(i / 26) % 26]
                let c2 = letters[(i / 676) % 26]
                let c3 = letters[(i / 17576 + i) % 26]
                let code: String
                let text: String
                switch i % 4 {
                case 0:
                    code = String([c0, c1, c2, c3])
                    text = "词组"
                case 1:
                    code = String([c0, c1, c2, c3, c0, c1])
                    text = "词组三"
                case 2:
                    code = String([c0, c1, c2, c3, c1, c2, c3, c0])
                    text = "词组四字"
                default:
                    code = String([c0, c1, c2, c3, c2, c3, c0, c1, c2, c3])
                    text = "词组五个字"
                }
                records.append(UserWordRecord(rawCode: code, text: text, count: 1, lastUsedTs: Int64(10 + i)))
            }
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
            XCTAssertEqual(sqlite3_exec(db, "BEGIN TRANSACTION;", nil, nil, nil), SQLITE_OK)
            seedUserFreqRecords(records, into: db)
            XCTAssertEqual(sqlite3_exec(db, "COMMIT;", nil, nil, nil), SQLITE_OK)
            sqlite3_close(db)

            let mem = UserMemory(sqliteURL: dbURL)
            return mem.snapshot()
        }

        let smallSnap = try seedMemory(name: "small", count: 100)
        let largeSnap = try seedMemory(name: "large", count: 10_000)

        let queries: [(prefix: String, exactLen: Int, expected: String?)] = [
            ("dvl", 4, "对了"),
            ("womfq", 6, "我们去"),
            ("vegegsn", 8, "这个功能"),
            ("womfqukjt", 10, "我们去看他"),
            ("zzzzzzz", 8, nil),
        ]

        // Verify parity on both scales
        for q in queries {
            let smallHits = smallSnap.userPhrases(matchingPrefix: q.prefix, exactCodeLength: q.exactLen)
            let largeHits = largeSnap.userPhrases(matchingPrefix: q.prefix, exactCodeLength: q.exactLen)
            if let expected = q.expected {
                XCTAssertTrue(smallHits.contains(where: { $0.text == expected }))
                XCTAssertTrue(largeHits.contains(where: { $0.text == expected }))
            } else {
                XCTAssertTrue(smallHits.isEmpty)
                XCTAssertTrue(largeHits.isEmpty)
            }
        }

        let iterations = 1_000
        let t0 = DispatchTime.now().uptimeNanoseconds
        var smallCount = 0
        for _ in 0..<iterations {
            for q in queries {
                smallCount &+= smallSnap.userPhrases(matchingPrefix: q.prefix, exactCodeLength: q.exactLen).count
            }
        }
        let smallMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        let t1 = DispatchTime.now().uptimeNanoseconds
        var largeCount = 0
        for _ in 0..<iterations {
            for q in queries {
                largeCount &+= largeSnap.userPhrases(matchingPrefix: q.prefix, exactCodeLength: q.exactLen).count
            }
        }
        let largeMs = Double(DispatchTime.now().uptimeNanoseconds &- t1) / 1_000_000.0

        XCTAssertGreaterThan(smallCount, 0)
        XCTAssertGreaterThanOrEqual(largeCount, smallCount)
        // With O(1) prefix hash index, 5,000 lookups on 10,000 phrases must stay near-constant
        // (far below the O(N) linear-scan ~100x slowdown).
        XCTAssertLessThan(
            largeMs,
            max(smallMs * 5.0, 50.0),
            String(format: "Odd-prefix lookup degraded with lexicon size: small=%.3f ms, large=%.3f ms", smallMs, largeMs)
        )
        print(String(format: "[UserMemoryTests] 5000 odd-prefix lookups: 100 phrases=%.3f ms, 10000 phrases=%.3f ms", smallMs, largeMs))
    }
}
