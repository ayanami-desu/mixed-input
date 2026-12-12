import Foundation
#if os(Linux)
import CSQLite3
#else
import SQLite3
#endif
import XCTest
@testable import MixedCore

/// Property-based and invariant regression tests for persistent user memory, incremental phrase assembly, and lexicon pagination.
final class UserMemoryPropertyTests: XCTestCase {
    // MARK: - Prop 12: Persistent User Frequency (熟词记忆) & Custom Phrase (用户自造词) Invariants
    // Guards against: `l` failing to default to `了` or refusing user's correction (`来` <-> `了`),
    // `user_freq` not being preloaded from SQLite across restarts, and user-coined phrases being ignored.

    func testProp12_UserFrequencyPersistenceAndImmediateCorrectionInvariants() throws {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed-userfreq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let userDBURL = tempDir.appendingPathComponent("user.sqlite")
        func makeTestLexicon() -> LexiconStore {
            let lex = LexiconStore()
            let entries: [(String, String, Int)] = [
                ("ld", "来", 14_837_007), ("le", "了", 3_481_243), ("zd", "在", 5_000_000),
                ("uu", "数", 1_000_000), ("ru", "入", 1_000_000), ("ih", "长", 3_100_060),
                ("ci", "词", 900_000), ("zu", "组", 900_000), ("zduu", "在数", 26_460),
                ("ruih", "入场", 49_120), ("uuru", "输入", 500_844), ("cizu", "词组", 49_350),
            ]
            for (code, text, weight) in entries { lex.addChineseEntry(spCode: code, text: text, weight: weight) }
            return lex
        }

        // Session 1: verify baseline (`了` beats `来` on `l`), then apply user corrections & custom phrase.
        do {
            let lexicon = makeTestLexicon()
            let memory = UserMemory(sqliteURL: userDBURL, hanziToCodes: lexicon.phoneticMap())
            let engine = LexiconEngine(scheme: scheme, lexicon: lexicon, userMemory: memory)

            XCTAssertEqual(engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text, "了")

            // Correcting to `来` (ts=100) then back to `了` (ts=200) must take effect IMMEDIATELY.
            memory.recordSelection(rawCode: "l", selectedText: "来", timestamp: 100)
            XCTAssertEqual(
                engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text,
                "来",
                "Correcting `l` to `来` must immediately promote `来` to Top-1"
            )
            memory.recordSelection(rawCode: "l", selectedText: "了", timestamp: 200)
            XCTAssertEqual(
                engine.decode(rawCode: "l", context: TypingContext(), limit: 5).first?.text,
                "了",
                "Correcting `l` from `来` to `了` must immediately promote `了` to Top-1"
            )

            // User-coined multi-character phrase not present in static lexicon must immediately rank Top-1.
            XCTAssertEqual(engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5).first?.text, "在数入场词组")
            memory.recordSelection(rawCode: "zduuruihcizu", selectedText: "在输入长词组", timestamp: 300)
            XCTAssertEqual(
                engine.decode(rawCode: "zduuruihcizu", context: TypingContext(), limit: 5).first?.text,
                "在输入长词组",
                "User-coined phrase `在输入长词组` must immediately promote to Top-1"
            )
            memory.flushSync()
        }

        // Session 2 (fresh UserMemory simulating app restart / reboot): both corrections MUST persist!
        do {
            let restartedLexicon = makeTestLexicon()
            let restartedMemory = UserMemory(sqliteURL: userDBURL, hanziToCodes: restartedLexicon.phoneticMap())
            let restartedEngine = LexiconEngine(scheme: scheme, lexicon: restartedLexicon, userMemory: restartedMemory)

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
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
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

        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)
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

        // Backspace prioritizes unlocking locked prefixes (`输入` -> `uuru`, then `在` -> `zd`)
        // before deleting trailing raw code characters (`ihcizu`).
        var rollbackSession = session
        XCTAssertTrue(rollbackSession.backspace())
        XCTAssertEqual(rollbackSession.lockedText(formatter: formatter), "在")
        XCTAssertEqual(rollbackSession.remainingRawCode, "uuruihcizu")
        XCTAssertEqual(rollbackSession.cursorOffset, rollbackSession.remainingRawCode.count)
        XCTAssertTrue(rollbackSession.backspace())
        XCTAssertEqual(rollbackSession.lockedText(formatter: formatter), "")
        XCTAssertEqual(rollbackSession.remainingRawCode, "zduuruihcizu")
        XCTAssertEqual(rollbackSession.cursorOffset, rollbackSession.remainingRawCode.count)
        XCTAssertTrue(rollbackSession.backspace())
        XCTAssertEqual(rollbackSession.remainingRawCode, "zduuruihciz")
        XCTAssertEqual(rollbackSession.cursorOffset, rollbackSession.remainingRawCode.count)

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

    // MARK: - Prop 17: SQLite & Hotwords Paginated Loading Invariants
    // Guards against: loading/rendering all personal lexicon rows without pagination or dropping/duplicating rows across pages.

    func testProp17_PersonalLexiconSQLiteAndHotwordPaginationInvariants() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("mixed_prop17_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let dbURL = tmpDir.appendingPathComponent("user.sqlite")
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
            category INTEGER NOT NULL DEFAULT 0,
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
        XCTAssertEqual(sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?);", -1, &insStmt, nil), SQLITE_OK)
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
            sqlite3_bind_int(insStmt, 5, UserMemoryCategory.classify(text).rawValue)
            XCTAssertEqual(sqlite3_step(insStmt), SQLITE_DONE)
        }
        sqlite3_finalize(insStmt)

        for j in 0..<12 {
            let sql = "INSERT INTO user_context_margin VALUES ('c\(j)', 't\(j)', 'l', 'r', 1.0, 100);"
            XCTAssertEqual(sqlite3_exec(db, sql, nil, nil, nil), SQLITE_OK)
        }

        // 1. Summary KPIs match ground truth.
        let summary = PersonalLexiconQuery.fetchSummary(fromDatabaseAt: dbURL, topLimit: 10)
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
                        let firstPage = PersonalLexiconQuery.fetchPage(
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
                            let page = PersonalLexiconQuery.fetchPage(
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
                        let overflowPage = PersonalLexiconQuery.fetchPage(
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
}
