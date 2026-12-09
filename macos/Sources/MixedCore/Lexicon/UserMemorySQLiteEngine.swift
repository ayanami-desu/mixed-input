import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Single-Connection WAL Background Persistence Engine

internal final class SQLitePersistenceEngine: @unchecked Sendable {
    enum WriteOp {
        case upsertUserFreq(rawCode: String, text: String, record: UserFreqRecord)
        case deleteUserFreq(rawCode: String, text: String)
        case upsertMargin(UserMemorySnapshot.MarginKey, UserMemorySnapshot.MarginRecord)
        case deleteMargin(UserMemorySnapshot.MarginKey)
        case deleteMarginsByCodeText(rawCode: String, text: String)
        case deleteMarginsByScopeCodeText(appScope: String, rawCode: String, text: String)
        case upsertForgotten(rawCode: String, text: String, forgottenTs: Int64)
        case deleteForgotten(rawCode: String, text: String)
        case clearAll
    }

    struct LoadedData {
        var freq: [String: [String: UserFreqRecord]] = [:]
        var margins: [UserMemorySnapshot.MarginKey: UserMemorySnapshot.MarginRecord] = [:]
        var forgotten: [UserMemorySnapshot.ForgottenKey: Int64] = [:]
    }

    private enum SQLParam { case text(String), int(Int32), int64(Int64), double(Double) }

    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
    private let queue = DispatchQueue(label: "io.mixedinput.usermemory.sqlite", qos: .utility)
    private let pendingLock = NSLock()
    private var pendingOps: [WriteOp] = []
    private var flushScheduled = false
    private var isClosed = false

    private var db: OpaquePointer?
    private var upsertUserFreqStmt: OpaquePointer?
    private var deleteUserFreqStmt: OpaquePointer?
    private var upsertMarginStmt: OpaquePointer?
    private var deleteMarginStmt: OpaquePointer?
    private var deleteMarginsByCodeTextStmt: OpaquePointer?
    private var deleteMarginsByScopeCodeTextStmt: OpaquePointer?
    private var upsertForgottenStmt: OpaquePointer?
    private var deleteForgottenStmt: OpaquePointer?

    init?(url: URL) {
        if url.isFileURL {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        }
        var openedDB: OpaquePointer?
        guard sqlite3_open_v2(url.path, &openedDB, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX, nil) == SQLITE_OK, let openedDB else {
            if let openedDB { sqlite3_close(openedDB) }
            return nil
        }
        self.db = openedDB
        sqlite3_exec(openedDB, "PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL; PRAGMA busy_timeout = 2000; PRAGMA temp_store = MEMORY;", nil, nil, nil)
        sqlite3_exec(openedDB, """
        CREATE TABLE IF NOT EXISTS user_freq (
            raw_code TEXT NOT NULL, selected_text TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1,
            last_used_ts INTEGER NOT NULL DEFAULT 0, category INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (raw_code, selected_text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent ON user_freq (category, last_used_ts DESC);
        CREATE TABLE IF NOT EXISTS user_context_margin (
            app_scope TEXT NOT NULL, prev_token TEXT NOT NULL, raw_code TEXT NOT NULL, text TEXT NOT NULL,
            margin REAL NOT NULL, count INTEGER NOT NULL, last_used_ts INTEGER NOT NULL,
            PRIMARY KEY (app_scope, prev_token, raw_code, text)
        );
        CREATE INDEX IF NOT EXISTS idx_user_context_margin_code ON user_context_margin (raw_code);
        CREATE TABLE IF NOT EXISTS user_forgotten (
            raw_code TEXT NOT NULL, text TEXT NOT NULL, forgotten_ts INTEGER NOT NULL, PRIMARY KEY (raw_code, text)
        );
        """, nil, nil, nil)
        ensureCategoryColumn(db: openedDB)
        prepareStatements(db: openedDB)
    }

    private func ensureCategoryColumn(db: OpaquePointer) {
        var pragmaStmt: OpaquePointer?
        var hasCategory = false
        if sqlite3_prepare_v2(db, "PRAGMA table_info(user_freq);", -1, &pragmaStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(pragmaStmt) }
            while sqlite3_step(pragmaStmt) == SQLITE_ROW {
                if let cName = sqlite3_column_text(pragmaStmt, 1), String(cString: cName) == "category" {
                    hasCategory = true; break
                }
            }
        }
        if !hasCategory {
            sqlite3_exec(db, "ALTER TABLE user_freq ADD COLUMN category INTEGER NOT NULL DEFAULT 0;", nil, nil, nil)
            sqlite3_exec(db, "CREATE INDEX IF NOT EXISTS idx_user_freq_category_recent ON user_freq (category, last_used_ts DESC);", nil, nil, nil)
        }
    }

    private func prepareStatements(db: OpaquePointer) {
        sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?) ON CONFLICT(raw_code, selected_text) DO UPDATE SET count = excluded.count, last_used_ts = excluded.last_used_ts, category = excluded.category;", -1, &upsertUserFreqStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;", -1, &deleteUserFreqStmt, nil)
        sqlite3_prepare_v2(db, "INSERT INTO user_context_margin (app_scope, prev_token, raw_code, text, margin, count, last_used_ts) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(app_scope, prev_token, raw_code, text) DO UPDATE SET margin = excluded.margin, count = excluded.count, last_used_ts = excluded.last_used_ts;", -1, &upsertMarginStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE app_scope = ? AND prev_token = ? AND raw_code = ? AND text = ?;", -1, &deleteMarginStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;", -1, &deleteMarginsByCodeTextStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_context_margin WHERE app_scope = ? AND raw_code = ? AND text = ?;", -1, &deleteMarginsByScopeCodeTextStmt, nil)
        sqlite3_prepare_v2(db, "INSERT INTO user_forgotten (raw_code, text, forgotten_ts) VALUES (?, ?, ?) ON CONFLICT(raw_code, text) DO UPDATE SET forgotten_ts = excluded.forgotten_ts;", -1, &upsertForgottenStmt, nil)
        sqlite3_prepare_v2(db, "DELETE FROM user_forgotten WHERE raw_code = ? AND text = ?;", -1, &deleteForgottenStmt, nil)
    }

    func loadAllSync() -> LoadedData {
        queue.sync {
            guard let db else { return LoadedData() }
            var out = LoadedData()
            queryRows(db: db, sql: "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                let text = String(cString: c1)
                let cat = UserMemoryCategory(rawValue: sqlite3_column_int(stmt, 4)) ?? UserMemoryCategory.classify(text)
                out.freq[String(cString: c0).lowercased(), default: [:]][text] = UserFreqRecord(count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: cat)
            }
            queryRows(db: db, sql: "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1),
                      let c2 = sqlite3_column_text(stmt, 2), let c3 = sqlite3_column_text(stmt, 3) else { return }
                let key = UserMemorySnapshot.MarginKey(appScope: String(cString: c0), prevToken: String(cString: c1), rawCode: String(cString: c2).lowercased(), text: String(cString: c3))
                out.margins[key] = UserMemorySnapshot.MarginRecord(margin: sqlite3_column_double(stmt, 4), count: Int(sqlite3_column_int64(stmt, 5)), lastUsedTs: sqlite3_column_int64(stmt, 6))
            }
            queryRows(db: db, sql: "SELECT raw_code, text, forgotten_ts FROM user_forgotten;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                out.forgotten[UserMemorySnapshot.ForgottenKey(rawCode: String(cString: c0).lowercased(), text: String(cString: c1))] = sqlite3_column_int64(stmt, 2)
            }
            return out
        }
    }

    func enqueue(_ ops: [WriteOp]) {
        guard !ops.isEmpty else { return }
        let shouldSchedule: Bool = pendingLock.withLock {
            guard !isClosed else { return false }
            pendingOps.append(contentsOf: ops)
            if !flushScheduled { flushScheduled = true; return true }
            return false
        }
        if shouldSchedule {
            queue.async { [weak self] in self?.drainAndCommitOnQueue() }
        }
    }

    func flushSync() { queue.sync { drainAndCommitOnQueue() } }

    func shutdownSync() {
        pendingLock.withLock { isClosed = true }
        queue.sync {
            drainAndCommitOnQueue()
            for stmt in [upsertUserFreqStmt, deleteUserFreqStmt, upsertMarginStmt, deleteMarginStmt,
                         deleteMarginsByCodeTextStmt, deleteMarginsByScopeCodeTextStmt, upsertForgottenStmt, deleteForgottenStmt] {
                if let stmt { sqlite3_finalize(stmt) }
            }
            upsertUserFreqStmt = nil; deleteUserFreqStmt = nil; upsertMarginStmt = nil; deleteMarginStmt = nil
            deleteMarginsByCodeTextStmt = nil; deleteMarginsByScopeCodeTextStmt = nil; upsertForgottenStmt = nil; deleteForgottenStmt = nil
            if let db { sqlite3_close(db); self.db = nil }
        }
    }

    func migrateFromLegacySync(legacyURL: URL) -> UserMemoryMigrationResult {
        queue.sync {
            guard let db else { return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0) }
            if tableHasRows(db: db, table: "user_freq") || tableHasRows(db: db, table: "user_context_margin") || tableHasRows(db: db, table: "user_forgotten") {
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, skippedBecauseNotEmpty: true)
            }
            var legacyDB: OpaquePointer?
            guard sqlite3_open_v2(legacyURL.path, &legacyDB, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let legacyDB else {
                if let legacyDB { sqlite3_close(legacyDB) }
                return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0, legacyNotFound: true)
            }
            defer { sqlite3_close(legacyDB) }
            sqlite3_exec(legacyDB, "PRAGMA busy_timeout = 2000;", nil, nil, nil)

            var freqRows: [(String, String, UserFreqRecord)] = []
            queryRows(db: legacyDB, sql: "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1) else { return }
                let text = String(cString: c1)
                freqRows.append((String(cString: c0).lowercased(), text, UserFreqRecord(count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: UserMemoryCategory.classify(text))))
            }
            var marginRows: [(UserMemorySnapshot.MarginKey, UserMemorySnapshot.MarginRecord)] = []
            queryRows(db: legacyDB, sql: "SELECT app_scope, prev_token, raw_code, text, margin, count, last_used_ts FROM user_context_margin;") { stmt in
                guard let c0 = sqlite3_column_text(stmt, 0), let c1 = sqlite3_column_text(stmt, 1),
                      let c2 = sqlite3_column_text(stmt, 2), let c3 = sqlite3_column_text(stmt, 3) else { return }
                let key = UserMemorySnapshot.MarginKey(appScope: String(cString: c0), prevToken: String(cString: c1), rawCode: String(cString: c2).lowercased(), text: String(cString: c3))
                marginRows.append((key, UserMemorySnapshot.MarginRecord(margin: sqlite3_column_double(stmt, 4), count: Int(sqlite3_column_int64(stmt, 5)), lastUsedTs: sqlite3_column_int64(stmt, 6))))
            }
            guard !freqRows.isEmpty || !marginRows.isEmpty else { return UserMemoryMigrationResult(migratedFreqRows: 0, migratedMarginRows: 0) }

            sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
            for (code, text, rec) in freqRows { exec(upsertUserFreqStmt, [.text(code), .text(text), .int64(Int64(rec.count)), .int64(rec.lastUsedTs), .int(rec.category.rawValue)]) }
            for (key, rec) in marginRows { exec(upsertMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text), .double(rec.margin), .int64(Int64(rec.count)), .int64(rec.lastUsedTs)]) }
            sqlite3_exec(db, "COMMIT;", nil, nil, nil)
            return UserMemoryMigrationResult(migratedFreqRows: freqRows.count, migratedMarginRows: marginRows.count)
        }
    }

    private func queryRows(db: OpaquePointer, sql: String, body: (OpaquePointer) -> Void) {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else { return }
        defer { sqlite3_finalize(stmt) }
        while sqlite3_step(stmt) == SQLITE_ROW { body(stmt) }
    }

    private func tableHasRows(db: OpaquePointer, table: String) -> Bool {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, "SELECT 1 FROM \(table) LIMIT 1;", -1, &stmt, nil) == SQLITE_OK else { return false }
        defer { sqlite3_finalize(stmt) }
        return sqlite3_step(stmt) == SQLITE_ROW
    }

    private func drainAndCommitOnQueue() {
        var batch: [WriteOp] = pendingLock.withLock {
            flushScheduled = false
            guard !pendingOps.isEmpty else { return [] }
            let drained = pendingOps
            pendingOps.removeAll(keepingCapacity: true)
            return drained
        }
        guard !batch.isEmpty, let db else { return }

        if let lastClearIdx = batch.lastIndex(where: { if case .clearAll = $0 { return true }; return false }) {
            batch = [.clearAll] + Array(batch[(lastClearIdx + 1)...])
        }

        sqlite3_exec(db, "BEGIN IMMEDIATE;", nil, nil, nil)
        for op in batch {
            switch op {
            case let .upsertUserFreq(code, text, rec):
                exec(upsertUserFreqStmt, [.text(code), .text(text), .int64(Int64(rec.count)), .int64(rec.lastUsedTs), .int(rec.category.rawValue)])
            case let .deleteUserFreq(code, text):
                exec(deleteUserFreqStmt, [.text(code), .text(text)])
            case let .upsertMargin(key, rec):
                exec(upsertMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text), .double(rec.margin), .int64(Int64(rec.count)), .int64(rec.lastUsedTs)])
            case let .deleteMargin(key):
                exec(deleteMarginStmt, [.text(key.appScope), .text(key.prevToken), .text(key.rawCode), .text(key.text)])
            case let .deleteMarginsByCodeText(code, text):
                exec(deleteMarginsByCodeTextStmt, [.text(code), .text(text)])
            case let .deleteMarginsByScopeCodeText(scope, code, text):
                exec(deleteMarginsByScopeCodeTextStmt, [.text(scope), .text(code), .text(text)])
            case let .upsertForgotten(code, text, ts):
                exec(upsertForgottenStmt, [.text(code), .text(text), .int64(ts)])
            case let .deleteForgotten(code, text):
                exec(deleteForgottenStmt, [.text(code), .text(text)])
            case .clearAll:
                sqlite3_exec(db, "DELETE FROM user_freq; DELETE FROM user_context_margin; DELETE FROM user_forgotten;", nil, nil, nil)
            }
        }
        sqlite3_exec(db, "COMMIT;", nil, nil, nil)
    }

    private func exec(_ stmt: OpaquePointer?, _ params: [SQLParam]) {
        guard let stmt else { return }
        sqlite3_reset(stmt)
        sqlite3_clear_bindings(stmt)
        for (idx, param) in params.enumerated() {
            let bindIdx = Int32(idx + 1)
            switch param {
            case let .text(s): _ = s.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, Self.sqliteTransient) }
            case let .int(v): sqlite3_bind_int(stmt, bindIdx, v)
            case let .int64(v): sqlite3_bind_int64(stmt, bindIdx, v)
            case let .double(v): sqlite3_bind_double(stmt, bindIdx, v)
            }
        }
        sqlite3_step(stmt)
        sqlite3_reset(stmt)
    }
}
