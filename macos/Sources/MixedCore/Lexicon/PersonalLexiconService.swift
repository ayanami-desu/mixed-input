import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Background Serial Personal Lexicon Service

/// Combined dashboard snapshot returned across actor isolation boundaries as a `Sendable` value type.
public struct PersonalLexiconDashboard: Equatable, Sendable {
    public let summary: UserLexiconSummary
    public let page: PageResult<UserWordRecord>

    public init(summary: UserLexiconSummary, page: PageResult<UserWordRecord>) {
        self.summary = summary
        self.page = page
    }
}

/// Result of a serialized direct SQLite mutation followed by a dashboard reload.
public struct PersonalLexiconMutationResult: Equatable, Sendable {
    public let succeeded: Bool
    public let dashboard: PersonalLexiconDashboard

    public init(succeeded: Bool, dashboard: PersonalLexiconDashboard) {
        self.succeeded = succeeded
        self.dashboard = dashboard
    }
}

/// Serialized background actor for `MixedInputManager` personal lexicon reads and mutations.
///
/// Reuses a single read-only SQLite connection across paginated queries and searches, and strictly
/// serializes direct SQLite mutations (`PersonalLexiconMutation`) with their subsequent dashboard
/// reloads so callers never observe stale reads or block the main actor.
public actor PersonalLexiconService {
    /// Owns the read-only `OpaquePointer` handle so ARC closes it deterministically without
    /// touching a non-`Sendable` stored property from a Swift 6 `nonisolated` actor `deinit`.
    private final class ReadConnectionBox: @unchecked Sendable {
        let handle: OpaquePointer
        let fileNumber: UInt64?

        init(handle: OpaquePointer, fileNumber: UInt64?) {
            self.handle = handle
            self.fileNumber = fileNumber
        }

        deinit {
            sqlite3_close(handle)
        }
    }

    public let databaseURL: URL
    private var readConnection: ReadConnectionBox?

    public init(databaseURL: URL) {
        self.databaseURL = databaseURL
    }

    /// Closes the cached read-only SQLite connection if open.
    public func closeConnection() {
        readConnection = nil
    }

    public func fetchSummary(topLimit: Int = 10) -> UserLexiconSummary {
        guard let handle = activeReadHandle() else { return .empty }
        return PersonalLexiconQuery.fetchSummary(handle: handle, topLimit: topLimit)
    }

    public func fetchPage(
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50
    ) -> PageResult<UserWordRecord> {
        let safeSize = max(1, pageSize)
        guard let handle = activeReadHandle() else {
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        return PersonalLexiconQuery.fetchPage(
            handle: handle,
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: safeSize
        )
    }

    public func fetchDashboard(
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50,
        topLimit: Int = 10
    ) -> PersonalLexiconDashboard {
        let safeSize = max(1, pageSize)
        guard let handle = activeReadHandle() else {
            return PersonalLexiconDashboard(
                summary: .empty,
                page: PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
            )
        }
        let summary = PersonalLexiconQuery.fetchSummary(handle: handle, topLimit: topLimit)
        let page = PersonalLexiconQuery.fetchPage(
            handle: handle,
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: safeSize
        )
        return PersonalLexiconDashboard(summary: summary, page: page)
    }

    @discardableResult
    public func deleteEntry(rawCode: String, text: String) -> Bool {
        PersonalLexiconMutation.deleteEntry(rawCode: rawCode, text: text, inDatabaseAt: databaseURL)
    }

    @discardableResult
    public func clearAll() -> Bool {
        PersonalLexiconMutation.clearAll(inDatabaseAt: databaseURL)
    }

    /// Executes a direct single-transaction deletion and immediately reloads the dashboard
    /// on the same serial actor so no stale read can interleave between write and refresh.
    public func deleteEntryAndReloadDashboard(
        rawCode: String,
        text: String,
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50,
        topLimit: Int = 10
    ) -> PersonalLexiconMutationResult {
        let succeeded = PersonalLexiconMutation.deleteEntry(rawCode: rawCode, text: text, inDatabaseAt: databaseURL)
        let dashboard = fetchDashboard(
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: pageSize,
            topLimit: topLimit
        )
        return PersonalLexiconMutationResult(succeeded: succeeded, dashboard: dashboard)
    }

    /// Clears all three personal memory tables in a single transaction and immediately reloads
    /// the dashboard on the same serial actor.
    public func clearAllAndReloadDashboard(
        query: String = "",
        filter: UserWordFilterScope = .all,
        sort: UserWordSortMode = .frequency,
        pageIndex: Int = 0,
        pageSize: Int = 50,
        topLimit: Int = 10
    ) -> PersonalLexiconMutationResult {
        let succeeded = PersonalLexiconMutation.clearAll(inDatabaseAt: databaseURL)
        let dashboard = fetchDashboard(
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: pageSize,
            topLimit: topLimit
        )
        return PersonalLexiconMutationResult(succeeded: succeeded, dashboard: dashboard)
    }

    // MARK: - Private Read Connection Management

    private func activeReadHandle() -> OpaquePointer? {
        let path = databaseURL.path
        guard FileManager.default.fileExists(atPath: path) else {
            readConnection = nil
            return nil
        }

        let currentFileNumber = fileNumber(atPath: path)
        if let existing = readConnection {
            if existing.fileNumber == currentFileNumber {
                return existing.handle
            }
            // Underlying file was replaced on disk; close stale descriptor before reopening.
            readConnection = nil
        }

        var handle: OpaquePointer?
        // Open without `SQLITE_OPEN_CREATE` using READWRITE + `PRAGMA query_only = ON` so SQLite can
        // materialize `-shm` sidecars for standalone WAL databases that have no active writer yet.
        // Fall back to `SQLITE_OPEN_READONLY` if the database file itself is read-only on disk.
        if sqlite3_open_v2(path, &handle, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK, let opened = handle {
            sqlite3_exec(opened, "PRAGMA query_only = ON; PRAGMA busy_timeout = 2000;", nil, nil, nil)
            let box = ReadConnectionBox(handle: opened, fileNumber: currentFileNumber)
            readConnection = box
            return box.handle
        }
        if let failed = handle { sqlite3_close(failed) }
        handle = nil
        guard sqlite3_open_v2(path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let opened = handle else {
            if let handle { sqlite3_close(handle) }
            return nil
        }
        sqlite3_exec(opened, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        let box = ReadConnectionBox(handle: opened, fileNumber: currentFileNumber)
        readConnection = box
        return box.handle
    }

    private func fileNumber(atPath path: String) -> UInt64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let number = attrs[.systemFileNumber] as? NSNumber else {
            return nil
        }
        return number.uint64Value
    }
}
