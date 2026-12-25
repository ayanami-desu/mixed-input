import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif
import XCTest
@testable import MixedCore

final class PersonalLexiconServiceTests: XCTestCase {
    private struct TableDump: Equatable {
        struct FreqRow: Equatable {
            let rawCode: String
            let selectedText: String
            let count: Int64
            let lastUsedTs: Int64
            let category: Int32
        }

        struct MarginRow: Equatable {
            let appScope: String
            let prevToken: String
            let rawCode: String
            let text: String
            let margin: Double
            let count: Int64
            let lastUsedTs: Int64
        }

        struct ForgottenRow: Equatable {
            let rawCode: String
            let text: String
            let forgottenTs: Int64
        }

        let freq: [FreqRow]
        let margins: [MarginRow]
        let forgotten: [ForgottenRow]
    }

    // MARK: - 1. Semantic Equivalence: Direct SQLite Delete vs UserMemory.deleteEntry

    func testDirectDeleteEntryMatchesUserMemorySemanticsAndReloadFromDB() throws {
        let dir = try makeTempDir("lexicon-direct-delete")
        defer { try? FileManager.default.removeItem(at: dir) }

        let directDB = dir.appendingPathComponent("direct.sqlite")
        let legacyDB = dir.appendingPathComponent("legacy.sqlite")
        seedIdenticalPersonalMemory(at: directDB)
        seedIdenticalPersonalMemory(at: legacyDB)

        // Keep a live engine-side UserMemory handle open before the manager mutates SQLite directly.
        let liveEngineMemory = UserMemory(sqliteURL: directDB)
        XCTAssertNotNil(liveEngineMemory.snapshot().userFreqBoost(rawCode: "uixm", text: "实现"))
        XCTAssertTrue(liveEngineMemory.snapshot().isForgotten(rawCode: "dm01", text: "降权词"))
        XCTAssertTrue(liveEngineMemory.snapshot().hasMargin(forRawCode: "uixm"))

        // Empty / whitespace-only inputs and non-existent files must be safe no-ops.
        XCTAssertFalse(PersonalLexiconMutation.deleteEntry(rawCode: "   ", text: "实现", inDatabaseAt: directDB))
        XCTAssertFalse(PersonalLexiconMutation.deleteEntry(rawCode: "uixm", text: " \n ", inDatabaseAt: directDB))
        let missingDB = dir.appendingPathComponent("does-not-exist.sqlite")
        XCTAssertFalse(PersonalLexiconMutation.deleteEntry(rawCode: "uixm", text: "实现", inDatabaseAt: missingDB))
        XCTAssertFalse(FileManager.default.fileExists(atPath: missingDB.path))

        // Delete active entry (with mixed case + surrounding whitespace) and demoted entry via direct SQLite.
        XCTAssertTrue(PersonalLexiconMutation.deleteEntry(rawCode: "  UiXm\n", text: " 实现 ", inDatabaseAt: directDB))
        XCTAssertTrue(PersonalLexiconMutation.deleteEntry(rawCode: " DM01 ", text: " 降权词 ", inDatabaseAt: directDB))

        // Perform the exact same deletions via legacy UserMemory + flushSync().
        do {
            let legacyMem = UserMemory(sqliteURL: legacyDB)
            legacyMem.deleteEntry(rawCode: "  UiXm\n", text: " 实现 ")
            legacyMem.deleteEntry(rawCode: " DM01 ", text: " 降权词 ")
            legacyMem.flushSync()
        }

        // All three SQLite tables must be byte-for-byte semantically identical.
        let directDump = try dumpTables(at: directDB)
        let legacyDump = try dumpTables(at: legacyDB)
        XCTAssertEqual(directDump, legacyDump)

        // Sibling entry under the same rawCode ("uixm", "实线") must remain intact in both freq and margin tables.
        XCTAssertTrue(directDump.freq.contains { $0.rawCode == "uixm" && $0.selectedText == "实线" })
        XCTAssertTrue(directDump.margins.contains { $0.rawCode == "uixm" && $0.text == "实线" })
        XCTAssertFalse(directDump.freq.contains { $0.rawCode == "uixm" && $0.selectedText == "实现" })
        XCTAssertFalse(directDump.margins.contains { $0.rawCode == "uixm" && $0.text == "实现" })
        XCTAssertFalse(directDump.forgotten.contains { $0.rawCode == "dm01" && $0.text == "降权词" })

        // Verify engine hot-reload reflects direct SQLite deletions.
        liveEngineMemory.reloadFromDB()
        let reloadedSnap = liveEngineMemory.snapshot()
        XCTAssertNil(reloadedSnap.userFreqBoost(rawCode: "uixm", text: "实现"))
        XCTAssertFalse(reloadedSnap.isForgotten(rawCode: "dm01", text: "降权词"))
        XCTAssertNotNil(reloadedSnap.userFreqBoost(rawCode: "uixm", text: "实线"))
        XCTAssertNotNil(reloadedSnap.userFreqBoost(rawCode: "pytorch", text: "PyTorch"))
    }

    // MARK: - 2. Semantic Equivalence: Direct SQLite ClearAll vs UserMemory.clearAll

    func testDirectClearAllMatchesUserMemorySemanticsAndReloadFromDB() throws {
        let dir = try makeTempDir("lexicon-direct-clear")
        defer { try? FileManager.default.removeItem(at: dir) }

        let directDB = dir.appendingPathComponent("direct.sqlite")
        let legacyDB = dir.appendingPathComponent("legacy.sqlite")
        seedIdenticalPersonalMemory(at: directDB)
        seedIdenticalPersonalMemory(at: legacyDB)

        let liveEngineMemory = UserMemory(sqliteURL: directDB)
        XCTAssertFalse(liveEngineMemory.allUserFrequencyEntries().isEmpty)
        XCTAssertFalse(liveEngineMemory.snapshotMarginEntries().isEmpty)

        let missingDB = dir.appendingPathComponent("missing-clear.sqlite")
        XCTAssertFalse(PersonalLexiconMutation.clearAll(inDatabaseAt: missingDB))
        XCTAssertFalse(FileManager.default.fileExists(atPath: missingDB.path))

        XCTAssertTrue(PersonalLexiconMutation.clearAll(inDatabaseAt: directDB))
        do {
            let legacyMem = UserMemory(sqliteURL: legacyDB)
            legacyMem.clearAll()
            legacyMem.flushSync()
        }

        let directDump = try dumpTables(at: directDB)
        let legacyDump = try dumpTables(at: legacyDB)
        XCTAssertEqual(directDump, legacyDump)
        XCTAssertTrue(directDump.freq.isEmpty)
        XCTAssertTrue(directDump.margins.isEmpty)
        XCTAssertTrue(directDump.forgotten.isEmpty)

        liveEngineMemory.reloadFromDB()
        XCTAssertTrue(liveEngineMemory.allUserFrequencyEntries().isEmpty)
        XCTAssertTrue(liveEngineMemory.snapshotMarginEntries().isEmpty)
        XCTAssertEqual(PersonalLexiconQuery.fetchSummary(from: liveEngineMemory.snapshot()), .empty)
    }

    // MARK: - 3. PersonalLexiconService Actor Connection Reuse & Parity

    func testPersonalLexiconServiceConnectionReuseAndParity() async throws {
        let dir = try makeTempDir("lexicon-service-reuse")
        defer { try? FileManager.default.removeItem(at: dir) }

        let dbURL = dir.appendingPathComponent("user.sqlite")
        let service = PersonalLexiconService(databaseURL: dbURL)

        // Before the DB file exists, service safely returns empty results and reports mutation failure.
        let initialDashboard = await service.fetchDashboard(pageSize: 20)
        XCTAssertEqual(initialDashboard.summary, .empty)
        XCTAssertTrue(initialDashboard.page.items.isEmpty)
        let missingDelete = await service.deleteEntryAndReloadDashboard(rawCode: "uixm", text: "实现", pageSize: 20)
        XCTAssertFalse(missingDelete.succeeded)
        XCTAssertEqual(missingDelete.dashboard.summary, .empty)
        let missingClear = await service.clearAllAndReloadDashboard(pageSize: 20)
        XCTAssertFalse(missingClear.succeeded)
        XCTAssertEqual(missingClear.dashboard.summary, .empty)

        // Create and seed the database; service opens and reuses a read-only handle automatically.
        seedIdenticalPersonalMemory(at: dbURL)

        let expectedSummary = PersonalLexiconQuery.fetchSummary(fromDatabaseAt: dbURL, topLimit: 10)
        let serviceSummary = await service.fetchSummary(topLimit: 10)
        XCTAssertEqual(serviceSummary, expectedSummary)

        for scope in UserWordFilterScope.allCases {
            for sort in UserWordSortMode.allCases {
                for query in ["", "py", "实现", "no_such_entry"] {
                    let expectedPage = PersonalLexiconQuery.fetchPage(
                        fromDatabaseAt: dbURL,
                        query: query,
                        filter: scope,
                        sort: sort,
                        pageIndex: 0,
                        pageSize: 10
                    )
                    let servicePage = await service.fetchPage(
                        query: query,
                        filter: scope,
                        sort: sort,
                        pageIndex: 0,
                        pageSize: 10
                    )
                    XCTAssertEqual(servicePage, expectedPage)
                }
            }
        }

        // Direct delete + reload on the same actor must immediately see committed WAL state on the reused read handle.
        let afterDelete = await service.deleteEntryAndReloadDashboard(
            rawCode: "uixm",
            text: "实现",
            pageSize: 20
        )
        XCTAssertTrue(afterDelete.succeeded)
        XCTAssertEqual(afterDelete.dashboard.summary.totalWordCount, expectedSummary.totalWordCount - 1)
        XCTAssertFalse(afterDelete.dashboard.page.items.contains { $0.rawCode == "uixm" && $0.text == "实现" })

        // Clear all + reload must immediately reflect empty state.
        let afterClear = await service.clearAllAndReloadDashboard(pageSize: 20)
        XCTAssertTrue(afterClear.succeeded)
        XCTAssertEqual(afterClear.dashboard.summary, .empty)
        XCTAssertTrue(afterClear.dashboard.page.items.isEmpty)

        // Replacing the underlying file on disk (new inode) must trigger automatic reopen.
        // Checkpoint WAL into the main DB file before moving it standalone because macOS libsqlite3
        // persists `-wal` sidecars across close by default.
        let replacementURL = dir.appendingPathComponent("replacement.sqlite")
        seedIdenticalPersonalMemory(at: replacementURL)
        checkpointWAL(at: replacementURL)
        try FileManager.default.removeItem(at: dbURL)
        try? FileManager.default.removeItem(atPath: dbURL.path + "-wal")
        try? FileManager.default.removeItem(atPath: dbURL.path + "-shm")
        try FileManager.default.moveItem(at: replacementURL, to: dbURL)
        try? FileManager.default.removeItem(atPath: replacementURL.path + "-wal")
        try? FileManager.default.removeItem(atPath: replacementURL.path + "-shm")

        let afterReplace = await service.fetchSummary(topLimit: 10)
        XCTAssertEqual(afterReplace.totalWordCount, expectedSummary.totalWordCount)
        await service.closeConnection()
    }

    // MARK: - 4. Debounced Search Cancellation & Generation Token Protection

    func testDebouncedSearchCancellationAndGenerationTokenProtection() async throws {
        let dir = try makeTempDir("lexicon-debounce-race")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        do {
            let mem = UserMemory(sqliteURL: dbURL)
            for i in 0..<200 {
                mem.recordSelection(rawCode: "py\(i)", selectedText: "PyTorch\(i)", timestamp: Int64(1_700_000_000 + i))
            }
            mem.recordSelection(rawCode: "swift", selectedText: "Swift6Actor", timestamp: 1_700_001_000)
            mem.flushSync()
        }

        let service = PersonalLexiconService(databaseURL: dbURL)

        @MainActor
        final class SearchRaceHarness {
            let service: PersonalLexiconService
            let debounceDuration: Duration
            var queryTask: Task<Void, Never>?
            var queryGeneration: UInt64 = 0
            var executedQueryCount: Int = 0
            var appliedQuery: String = ""
            var latestPage: PageResult<UserWordRecord> = PageResult(items: [], pageIndex: 0, pageSize: 20, totalItems: 0, totalPages: 1)

            init(service: PersonalLexiconService, debounceDuration: Duration) {
                self.service = service
                self.debounceDuration = debounceDuration
            }

            func updateSearch(_ text: String, artificialDelay: Duration = .zero, debounced: Bool = true) {
                queryTask?.cancel()
                queryGeneration &+= 1
                let expectedGen = queryGeneration
                let svc = service
                let sleepDuration = debounced ? debounceDuration : .zero

                queryTask = Task { @MainActor [weak self] in
                    if sleepDuration > .zero {
                        try? await Task.sleep(for: sleepDuration)
                        if Task.isCancelled { return }
                    }
                    self?.executedQueryCount += 1
                    let page = await svc.fetchPage(query: text, pageSize: 20)
                    if artificialDelay > .zero {
                        try? await Task.sleep(for: artificialDelay)
                    }
                    guard let self, !Task.isCancelled, self.queryGeneration == expectedGen else { return }
                    self.appliedQuery = text
                    self.latestPage = page
                }
            }
        }

        // Part A: 10 rapid keystrokes within ~50ms coalesce to 1-2 actual DB queries.
        let harness = await MainActor.run { SearchRaceHarness(service: service, debounceDuration: .milliseconds(160)) }
        let keystrokes = ["p", "py", "pyt", "pyto", "pytor", "pytorc", "pytorch", "pytorch1", "pytorch19", "pytorch199"]
        for key in keystrokes {
            await MainActor.run { harness.updateSearch(key, debounced: true) }
            try await Task.sleep(for: .milliseconds(5)) // 5ms between keystrokes
        }
        try await Task.sleep(for: .milliseconds(300)) // wait for debounce + query completion

        let (execCount, applied, items) = await MainActor.run {
            (harness.executedQueryCount, harness.appliedQuery, harness.latestPage.items)
        }
        XCTAssertLessThanOrEqual(execCount, 2, "10 rapid keystrokes should coalesce to at most 2 DB queries, got \(execCount)")
        XCTAssertEqual(applied, "pytorch199")
        XCTAssertEqual(items.count, 1)
        XCTAssertEqual(items.first?.text, "PyTorch199")

        // Part B: Explicit generation-token guard against slow earlier query finishing after fast newer query.
        @MainActor
        final class GenerationGuardBox {
            var generation: UInt64 = 0
            var appliedText: String = ""
            var appliedPage: PageResult<UserWordRecord>?
        }
        let raceState = await MainActor.run { GenerationGuardBox() }

        let slowTask = Task { @MainActor in
            raceState.generation &+= 1
            let gen1 = raceState.generation
            let page1 = await service.fetchPage(query: "py", pageSize: 20)
            try? await Task.sleep(for: .milliseconds(120)) // slow query finishes later
            if raceState.generation == gen1 {
                raceState.appliedText = "py"
                raceState.appliedPage = page1
            }
        }

        try await Task.sleep(for: .milliseconds(15))

        let fastTask = Task { @MainActor in
            raceState.generation &+= 1
            let gen2 = raceState.generation
            let page2 = await service.fetchPage(query: "swift", pageSize: 20)
            if raceState.generation == gen2 {
                raceState.appliedText = "swift"
                raceState.appliedPage = page2
            }
        }

        await fastTask.value
        await slowTask.value

        let (finalText, finalItems) = await MainActor.run {
            (raceState.appliedText, raceState.appliedPage?.items ?? [])
        }
        XCTAssertEqual(finalText, "swift", "Earlier slow query must never overwrite newer query result")
        XCTAssertEqual(finalItems.count, 1)
        XCTAssertEqual(finalItems.first?.text, "Swift6Actor")
    }

    // MARK: - 5. Concurrent WAL Read/Write Stress Test

    func testConcurrentWALReadsAndWritesConsistency() async throws {
        let dir = try makeTempDir("lexicon-wal-concurrency")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        let engineMemory = UserMemory(sqliteURL: dbURL)
        for i in 0..<100 {
            engineMemory.recordSelection(rawCode: "seed\(i)", selectedText: "初始词\(i)", timestamp: Int64(1_700_000_000 + i))
        }
        engineMemory.flushSync()

        let service = PersonalLexiconService(databaseURL: dbURL)

        await withTaskGroup(of: Void.self) { group in
            // Concurrent writer simulating engine WAL commits.
            group.addTask {
                for i in 0..<60 {
                    engineMemory.recordSelectionWithFeedback(
                        rawCode: "live\(i)",
                        chosenText: "实时词\(i)",
                        skippedTopTexts: ["跳过\(i)"],
                        precedingText: "并发语境",
                        appPrior: .balanced,
                        now: Date(timeIntervalSince1970: TimeInterval(1_700_010_000 + i))
                    )
                    if i % 10 == 0 {
                        engineMemory.flushSync()
                    }
                }
                engineMemory.flushSync()
            }

            // Concurrent readers & targeted deletes through PersonalLexiconService.
            group.addTask {
                for i in 0..<40 {
                    let page = await service.fetchPage(query: i % 2 == 0 ? "词" : "", pageIndex: 0, pageSize: 25)
                    XCTAssertGreaterThanOrEqual(page.totalItems, 0)
                    if i < 20 {
                        let result = await service.deleteEntryAndReloadDashboard(
                            rawCode: "seed\(i)",
                            text: "初始词\(i)",
                            pageSize: 25
                        )
                        XCTAssertTrue(result.succeeded)
                        XCTAssertGreaterThanOrEqual(result.dashboard.summary.totalWordCount, 0)
                    }
                }
            }
        }

        // After quiescence, engine reload and PersonalLexiconService must agree 100%.
        engineMemory.reloadFromDB()
        let serviceSummary = await service.fetchSummary(topLimit: 10)
        let engineSummary = PersonalLexiconQuery.fetchSummary(from: engineMemory.snapshot(), topLimit: 10)
        XCTAssertEqual(serviceSummary, engineSummary)
        XCTAssertNil(engineMemory.snapshot().userFreqBoost(rawCode: "seed0", text: "初始词0"))
        XCTAssertNil(engineMemory.snapshot().userFreqBoost(rawCode: "seed19", text: "初始词19"))
        XCTAssertNotNil(engineMemory.snapshot().userFreqBoost(rawCode: "seed20", text: "初始词20"))
    }

    // MARK: - 6. Source Guard: PersonalLexiconStore Must Not Construct UserMemory on MainActor

    func testPersonalLexiconStoreDoesNotInstantiateUserMemoryOrFlushSync() throws {
        let storeURL = PropertyTestHelpers.repoRootURL()
            .appendingPathComponent("macos/Sources/MixedInputManager/PersonalLexiconStore.swift")
        let src = try String(contentsOf: storeURL, encoding: .utf8)

        XCTAssertFalse(src.contains("UserMemory(sqliteURL:"), "PersonalLexiconStore must not instantiate UserMemory on @MainActor")
        XCTAssertFalse(src.contains("flushSync()"), "PersonalLexiconStore must not call blocking flushSync()")
        XCTAssertFalse(src.contains("DistributedNotificationCenter"), "PersonalLexiconStore must not use DistributedNotificationCenter")
        XCTAssertTrue(src.contains("PersonalLexiconService"), "PersonalLexiconStore must delegate SQLite work to PersonalLexiconService")
        XCTAssertTrue(src.contains("EngineControlClient.notifyUserMemoryDidChange"), "PersonalLexiconStore must keep EngineControlClient IPC notification")
    }

    // MARK: - 7. Micro-Benchmark: Direct SQLite Delete vs Legacy UserMemory Construction (10k & 50k)

    func testDirectDeleteVsLegacyUserMemoryBenchmark10kAnd50k() throws {
        func medianMs(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0 }
            let mid = sorted.count / 2
            return sorted.count % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) * 0.5 : sorted[mid]
        }

        for count in [10_000, 50_000] {
            let dir = try makeTempDir("lexicon-delete-bench-\(count)")
            defer { try? FileManager.default.removeItem(at: dir) }

            let legacyDB = dir.appendingPathComponent("legacy.sqlite")
            let directDB = dir.appendingPathComponent("direct.sqlite")
            try seedBulkEntries(count: count, at: legacyDB)
            try FileManager.default.copyItem(at: legacyDB, to: directDB)

            let iterations = 5
            var legacyMs: [Double] = []
            var directMs: [Double] = []

            for i in 0..<iterations {
                let code = "cd\(i)"
                let text = "词条\(i)"

                let t0 = DispatchTime.now().uptimeNanoseconds
                do {
                    let mem = UserMemory(sqliteURL: legacyDB)
                    mem.deleteEntry(rawCode: code, text: text)
                    mem.flushSync()
                }
                let t1 = DispatchTime.now().uptimeNanoseconds
                legacyMs.append(Double(t1 &- t0) / 1_000_000.0)

                let t2 = DispatchTime.now().uptimeNanoseconds
                let ok = PersonalLexiconMutation.deleteEntry(rawCode: code, text: text, inDatabaseAt: directDB)
                let t3 = DispatchTime.now().uptimeNanoseconds
                XCTAssertTrue(ok)
                directMs.append(Double(t3 &- t2) / 1_000_000.0)
            }

            let legacyMed = medianMs(legacyMs)
            let directMed = medianMs(directMs)
            let speedup = directMed > 0 ? legacyMed / directMed : 0
            print(String(
                format: "[PersonalLexiconMutationBench] N=%6d | legacy UserMemory=%.2f ms | direct SQLite=%.2f ms | speedup=%.1fx",
                count, legacyMed, directMed, speedup
            ))

            XCTAssertLessThan(
                directMed,
                legacyMed,
                "Direct SQLite single-transaction delete (\(directMed) ms) should be faster than legacy UserMemory reconstruction (\(legacyMed) ms) at N=\(count)"
            )
        }
    }

    // MARK: - Helpers

    private func seedIdenticalPersonalMemory(at dbURL: URL) {
        let mem = UserMemory(sqliteURL: dbURL)
        mem.recordSelection(rawCode: "uixm", selectedText: "实现", timestamp: 1_700_000_001)
        mem.recordSelection(rawCode: "uixm", selectedText: "实现", timestamp: 1_700_000_002)
        mem.recordSelection(rawCode: "uixm", selectedText: "实线", timestamp: 1_700_000_003)
        mem.recordSelection(rawCode: "pytorch", selectedText: "PyTorch", timestamp: 1_700_000_004)
        mem.recordSelection(rawCode: "upj", selectedText: "U盘", timestamp: 1_700_000_005)
        mem.recordSelectionWithFeedback(
            rawCode: "uixm",
            chosenText: "实现",
            skippedTopTexts: ["实线"],
            precedingText: "功能",
            appPrior: .balanced,
            now: Date(timeIntervalSince1970: 1_700_000_010)
        )
        mem.recordSelectionWithFeedback(
            rawCode: "uixm",
            chosenText: "实线",
            skippedTopTexts: ["时限"],
            precedingText: "绘制",
            appPrior: .chineseHeavy,
            now: Date(timeIntervalSince1970: 1_700_000_011)
        )
        mem.forgetSelection(rawCode: "dm01", selectedText: "降权词", timestamp: 1_700_000_020)
        mem.flushSync()
    }

    private func checkpointWAL(at dbURL: URL) {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(dbURL.path, &db, SQLITE_OPEN_READWRITE, nil), SQLITE_OK)
        defer { if let db { sqlite3_close(db) } }
        XCTAssertEqual(sqlite3_exec(db, "PRAGMA wal_checkpoint(TRUNCATE);", nil, nil, nil), SQLITE_OK)
    }

    private func seedBulkEntries(count: Int, at dbURL: URL) throws {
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
        XCTAssertEqual(
            sqlite3_prepare_v2(
                db,
                "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?);",
                -1,
                &freqStmt,
                nil
            ),
            SQLITE_OK
        )
        XCTAssertEqual(
            sqlite3_prepare_v2(
                db,
                "INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts) VALUES (?, ?, ?, ?, ?, ?, ?);",
                -1,
                &marginStmt,
                nil
            ),
            SQLITE_OK
        )
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        for i in 0..<count {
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
    }

    private func dumpTables(at dbURL: URL) throws -> TableDump {
        var db: OpaquePointer?
        XCTAssertEqual(sqlite3_open_v2(dbURL.path, &db, SQLITE_OPEN_READONLY, nil), SQLITE_OK)
        defer { if let db { sqlite3_close(db) } }

        var freq: [TableDump.FreqRow] = []
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(db, "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq ORDER BY raw_code, selected_text;", -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                freq.append(TableDump.FreqRow(
                    rawCode: String(cString: sqlite3_column_text(stmt, 0)),
                    selectedText: String(cString: sqlite3_column_text(stmt, 1)),
                    count: sqlite3_column_int64(stmt, 2),
                    lastUsedTs: sqlite3_column_int64(stmt, 3),
                    category: sqlite3_column_int(stmt, 4)
                ))
            }
        }

        var margins: [TableDump.MarginRow] = []
        var marginStmt: OpaquePointer?
        if sqlite3_prepare_v2(db, "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin ORDER BY app_scope, prev_token, raw_code, text;", -1, &marginStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(marginStmt) }
            while sqlite3_step(marginStmt) == SQLITE_ROW {
                margins.append(TableDump.MarginRow(
                    appScope: String(cString: sqlite3_column_text(marginStmt, 0)),
                    prevToken: String(cString: sqlite3_column_text(marginStmt, 1)),
                    rawCode: String(cString: sqlite3_column_text(marginStmt, 2)),
                    text: String(cString: sqlite3_column_text(marginStmt, 3)),
                    margin: sqlite3_column_double(marginStmt, 4),
                    count: sqlite3_column_int64(marginStmt, 5),
                    lastUsedTs: sqlite3_column_int64(marginStmt, 6)
                ))
            }
        }

        var forgotten: [TableDump.ForgottenRow] = []
        var forgottenStmt: OpaquePointer?
        if sqlite3_prepare_v2(db, "SELECT raw_code, text, forgotten_ts FROM user_forgotten ORDER BY raw_code, text;", -1, &forgottenStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(forgottenStmt) }
            while sqlite3_step(forgottenStmt) == SQLITE_ROW {
                forgotten.append(TableDump.ForgottenRow(
                    rawCode: String(cString: sqlite3_column_text(forgottenStmt, 0)),
                    text: String(cString: sqlite3_column_text(forgottenStmt, 1)),
                    forgottenTs: sqlite3_column_int64(forgottenStmt, 2)
                ))
            }
        }

        return TableDump(freq: freq, margins: margins, forgotten: forgotten)
    }
}
