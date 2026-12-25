import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Category-Indexed PersonalLexiconQuery (Zero UDFs)

/// Clean category-indexed summary & pagination APIs for `MixedInputManager` and tests.
/// Operates either in-memory on `UserMemorySnapshot` or directly against `user.sqlite` using
/// the indexed `category INTEGER` column with ZERO SQLite C-callback UDFs.
public enum PersonalLexiconQuery {
    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    public static func fetchSummary(from snapshot: UserMemorySnapshot, topLimit: Int = 10) -> UserLexiconSummary {
        summarize(records: snapshot.allUserWordRecords(), marginCount: snapshot.allMarginEntries().count, topLimit: topLimit)
    }

    public static func fetchPage(
        from snapshot: UserMemorySnapshot,
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50
    ) -> PageResult<UserWordRecord> {
        paginate(records: snapshot.allUserWordRecords(), query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
    }

    private static func summarize(records: [UserWordRecord], marginCount: Int, topLimit: Int) -> UserLexiconSummary {
        var total = 0, active = 0, demoted = 0, selections = 0, maxCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var activeRecords: [UserWordRecord] = []
        for record in records {
            total += 1
            if record.isDemoted { demoted += 1; continue }
            active += 1; selections += record.count; maxCount = max(maxCount, record.count)
            languageCounts[record.category, default: 0] += 1
            if record.count > 0 { activeRecords.append(record) }
        }
        return UserLexiconSummary(
            totalWordCount: total,
            activeWordCount: active,
            demotedWordCount: demoted,
            totalSelections: selections,
            maxWordCount: maxCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: TopWordBarLayout.buildEntries(from: activeRecords, limit: topLimit)
        )
    }

    private static func paginate(
        records: [UserWordRecord],
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = records.filter { item in
            switch filter {
            case .all: break
            case .chinese: if item.isDemoted || item.category != .chinese { return false }
            case .english: if item.isDemoted || item.category != .english { return false }
            case .mixed: if item.isDemoted || item.category != .mixed { return false }
            case .demoted: if !item.isDemoted { return false }
            }
            return q.isEmpty || item.text.lowercased().contains(q) || item.rawCode.contains(q)
        }.sorted { lhs, rhs in
            switch sort {
            case .frequency:
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                return lhs.text != rhs.text ? lhs.text < rhs.text : lhs.rawCode < rhs.rawCode
            case .recent:
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs.text != rhs.text ? lhs.text < rhs.text : lhs.rawCode < rhs.rawCode
            case .code:
                if lhs.rawCode != rhs.rawCode { return lhs.rawCode < rhs.rawCode }
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs.text < rhs.text
            }
        }
        return Paginator.slice(filtered, pageIndex: pageIndex, pageSize: pageSize)
    }

    public static func fetchSummary(fromDatabaseAt dbURL: URL, topLimit: Int = 10) -> UserLexiconSummary {
        withReadOnlyDB(at: dbURL) { fetchSummary(handle: $0, topLimit: topLimit) } ?? .empty
    }

    public static func fetchDashboard(
        fromDatabaseAt dbURL: URL,
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50,
        topLimit: Int = 10
    ) -> (summary: UserLexiconSummary, page: PageResult<UserWordRecord>) {
        let emptyPage = PageResult<UserWordRecord>(
            items: [],
            pageIndex: 0,
            pageSize: max(1, pageSize),
            totalItems: 0,
            totalPages: 1
        )
        return withReadOnlyDB(at: dbURL) { handle in
            let summary = fetchSummary(handle: handle, topLimit: topLimit)
            let page = fetchPage(
                handle: handle,
                query: query,
                filter: filter,
                sort: sort,
                pageIndex: pageIndex,
                pageSize: pageSize
            )
            return (summary, page)
        } ?? (.empty, emptyPage)
    }

    public static func fetchSummary(handle: OpaquePointer, topLimit: Int = 10) -> UserLexiconSummary {
        var total = 0, active = 0, demoted = 0, selections = 0, maxCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var aggStmt: OpaquePointer?
        let aggSQL = """
        SELECT category, SUM(CASE WHEN count < 0 THEN 1 ELSE 0 END), SUM(CASE WHEN count >= 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN count >= 0 THEN count ELSE 0 END), MAX(CASE WHEN count >= 0 THEN count ELSE 0 END)
        FROM user_freq GROUP BY category;
        """
        if sqlite3_prepare_v2(handle, aggSQL, -1, &aggStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(aggStmt) }
            while sqlite3_step(aggStmt) == SQLITE_ROW {
                let catRaw = sqlite3_column_int(aggStmt, 0)
                let d = Int(sqlite3_column_int64(aggStmt, 1)), a = Int(sqlite3_column_int64(aggStmt, 2))
                demoted += d; active += a; total += d + a
                selections += Int(sqlite3_column_int64(aggStmt, 3))
                maxCount = max(maxCount, Int(sqlite3_column_int64(aggStmt, 4)))
                if a > 0 {
                    let langCat = (UserMemoryCategory(rawValue: catRaw) ?? .chinesePhrase).languageCategory
                    languageCounts[langCat, default: 0] += a
                }
            }
        }

        var topRecords: [UserWordRecord] = []
        if topLimit > 0 {
            var topStmt: OpaquePointer?
            let topSQL = "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE count > 0 ORDER BY count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC LIMIT ?;"
            if sqlite3_prepare_v2(handle, topSQL, -1, &topStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(topStmt) }
                sqlite3_bind_int64(topStmt, 1, Int64(topLimit))
                while sqlite3_step(topStmt) == SQLITE_ROW {
                    if let rec = readUserWordRecord(stmt: topStmt) { topRecords.append(rec) }
                }
            }
        }

        var marginCount = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_context_margin;", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if sqlite3_step(countStmt) == SQLITE_ROW { marginCount = Int(sqlite3_column_int64(countStmt, 0)) }
        }

        return UserLexiconSummary(
            totalWordCount: total,
            activeWordCount: active,
            demotedWordCount: demoted,
            totalSelections: selections,
            maxWordCount: maxCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: TopWordBarLayout.buildEntries(from: topRecords, limit: topLimit)
        )
    }

    public static func fetchPage(
        fromDatabaseAt dbURL: URL,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        withReadOnlyDB(at: dbURL) {
            fetchPage(handle: $0, query: query, filter: filter, sort: sort, pageIndex: pageIndex, pageSize: pageSize)
        } ?? PageResult(items: [], pageIndex: 0, pageSize: max(1, pageSize), totalItems: 0, totalPages: 1)
    }

    public static func fetchPage(
        handle: OpaquePointer,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let whereClause = buildWhereClause(filter: filter, hasQuery: !q.isEmpty)

        var totalItems = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_freq WHERE \(whereClause);", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if !q.isEmpty {
                _ = q.withCString { sqlite3_bind_text(countStmt, 1, $0, -1, sqliteTransient) }
                _ = q.withCString { sqlite3_bind_text(countStmt, 2, $0, -1, sqliteTransient) }
            }
            if sqlite3_step(countStmt) == SQLITE_ROW { totalItems = Int(sqlite3_column_int64(countStmt, 0)) }
        }

        let (clampedPage, safeSize, totalPages) = Paginator.clampPageIndex(pageIndex, totalItems: totalItems, pageSize: pageSize)
        guard totalItems > 0 else { return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1) }

        let pageSQL = "SELECT raw_code, selected_text, count, last_used_ts, category FROM user_freq WHERE \(whereClause) ORDER BY \(buildOrderClause(sort: sort)) LIMIT ? OFFSET ?;"
        var items: [UserWordRecord] = []
        items.reserveCapacity(safeSize)
        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, pageSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            var bindIdx: Int32 = 1
            if !q.isEmpty {
                _ = q.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }; bindIdx += 1
                _ = q.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }; bindIdx += 1
            }
            sqlite3_bind_int64(stmt, bindIdx, Int64(safeSize)); bindIdx += 1
            sqlite3_bind_int64(stmt, bindIdx, Int64(clampedPage * safeSize))
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let rec = readUserWordRecord(stmt: stmt) { items.append(rec) }
            }
        }
        return PageResult(items: items, pageIndex: clampedPage, pageSize: safeSize, totalItems: totalItems, totalPages: totalPages)
    }

    /// Opens an existing SQLite database for read-only access without `SQLITE_OPEN_CREATE`.
    /// Uses `SQLITE_OPEN_READWRITE` + `PRAGMA query_only = ON` first so SQLite can materialize
    /// `-shm` sidecars for standalone WAL databases that have no active writer yet, falling back
    /// to `SQLITE_OPEN_READONLY` if the database file itself is read-only on disk.
    internal static func openReadOnlyHandle(atPath path: String) -> OpaquePointer? {
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        var handle: OpaquePointer?
        if sqlite3_open_v2(path, &handle, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK, let opened = handle {
            sqlite3_exec(opened, "PRAGMA query_only = ON; PRAGMA busy_timeout = 2000;", nil, nil, nil)
            return opened
        }
        if let failed = handle { sqlite3_close(failed) }
        handle = nil
        guard sqlite3_open_v2(path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let opened = handle else {
            if let handle { sqlite3_close(handle) }
            return nil
        }
        sqlite3_exec(opened, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return opened
    }

    private static func withReadOnlyDB<T>(at dbURL: URL, body: (OpaquePointer) -> T) -> T? {
        guard let opened = openReadOnlyHandle(atPath: dbURL.path) else { return nil }
        defer { sqlite3_close(opened) }
        return body(opened)
    }

    private static func readUserWordRecord(stmt: OpaquePointer?) -> UserWordRecord? {
        guard let stmt, let cCode = sqlite3_column_text(stmt, 0), let cText = sqlite3_column_text(stmt, 1) else { return nil }
        let text = String(cString: cText)
        let cat = (UserMemoryCategory(rawValue: sqlite3_column_int(stmt, 4)) ?? UserMemoryCategory.classify(text)).languageCategory
        return UserWordRecord(rawCode: String(cString: cCode).lowercased(), text: text, count: Int(sqlite3_column_int64(stmt, 2)), lastUsedTs: sqlite3_column_int64(stmt, 3), category: cat)
    }

    private static func buildWhereClause(filter: UserWordFilterScope, hasQuery: Bool) -> String {
        let filterCond: String
        switch filter {
        case .all: filterCond = "1 = 1"
        case .chinese: filterCond = "count >= 0 AND category IN (0, 3)"
        case .english: filterCond = "count >= 0 AND category = 1"
        case .mixed: filterCond = "count >= 0 AND category = 2"
        case .demoted: filterCond = "count < 0"
        }
        return hasQuery ? "\(filterCond) AND (INSTR(LOWER(selected_text), ?) > 0 OR INSTR(LOWER(raw_code), ?) > 0)" : filterCond
    }

    private static func buildOrderClause(sort: UserWordSortMode) -> String {
        switch sort {
        case .frequency: return "count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .recent: return "last_used_ts DESC, count DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .code: return "LOWER(raw_code) ASC, count DESC, selected_text ASC"
        }
    }
}
