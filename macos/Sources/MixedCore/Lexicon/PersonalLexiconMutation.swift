import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

// MARK: - Direct Single-Transaction SQLite Mutations for Personal Lexicon

/// Lightweight direct SQLite mutation helpers for `user.sqlite`.
///
/// Bypasses full `UserMemory` table loading and in-memory index reconstruction (`O(N)`)
/// by executing targeted single-transaction mutations (`O(log N)` for single-entry delete)
/// that match `UserMemory.deleteEntry` and `SQLitePersistenceEngine.WriteOp.clearAll` semantics.
public enum PersonalLexiconMutation {
    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    /// Deletes a single normalized `(rawCode, text)` entry across `user_freq`, `user_forgotten`,
    /// and `user_context_margin` in a single `BEGIN IMMEDIATE ... COMMIT` transaction.
    ///
    /// Returns `true` if the transaction committed successfully, or `false` if the input pair
    /// was empty after normalization, the database file does not exist, or SQLite returned an error.
    @discardableResult
    public static func deleteEntry(rawCode: String, text: String, inDatabaseAt dbURL: URL) -> Bool {
        guard let (key, target) = UserMemory.normalizedPair(rawCode, text) else { return false }
        return withReadWriteDB(at: dbURL) { handle in
            deleteNormalizedEntry(rawCode: key, text: target, handle: handle)
        } ?? false
    }

    /// Deletes a single normalized `(rawCode, text)` entry on an already-open read-write SQLite handle
    /// inside a single `BEGIN IMMEDIATE ... COMMIT` transaction.
    @discardableResult
    public static func deleteEntry(rawCode: String, text: String, handle: OpaquePointer) -> Bool {
        guard let (key, target) = UserMemory.normalizedPair(rawCode, text) else { return false }
        return deleteNormalizedEntry(rawCode: key, text: target, handle: handle)
    }

    /// Clears all rows from `user_freq`, `user_context_margin`, and `user_forgotten`
    /// in a single `BEGIN IMMEDIATE ... COMMIT` transaction.
    ///
    /// Returns `true` if the transaction committed successfully, or `false` if the database file
    /// does not exist or SQLite returned an error.
    @discardableResult
    public static func clearAll(inDatabaseAt dbURL: URL) -> Bool {
        withReadWriteDB(at: dbURL) { handle in
            clearAll(handle: handle)
        } ?? false
    }

    /// Clears all rows from `user_freq`, `user_context_margin`, and `user_forgotten`
    /// on an already-open read-write SQLite handle inside a single `BEGIN IMMEDIATE ... COMMIT` transaction.
    @discardableResult
    public static func clearAll(handle: OpaquePointer) -> Bool {
        guard sqlite3_exec(handle, "BEGIN IMMEDIATE;", nil, nil, nil) == SQLITE_OK else {
            return false
        }
        let clearSQL = "DELETE FROM user_freq; DELETE FROM user_context_margin; DELETE FROM user_forgotten;"
        guard sqlite3_exec(handle, clearSQL, nil, nil, nil) == SQLITE_OK else {
            sqlite3_exec(handle, "ROLLBACK;", nil, nil, nil)
            return false
        }
        guard sqlite3_exec(handle, "COMMIT;", nil, nil, nil) == SQLITE_OK else {
            sqlite3_exec(handle, "ROLLBACK;", nil, nil, nil)
            return false
        }
        return true
    }

    // MARK: - Private Helpers

    private static func deleteNormalizedEntry(rawCode: String, text: String, handle: OpaquePointer) -> Bool {
        guard sqlite3_exec(handle, "BEGIN IMMEDIATE;", nil, nil, nil) == SQLITE_OK else {
            return false
        }

        let statements = [
            "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;",
            "DELETE FROM user_forgotten WHERE raw_code = ? AND text = ?;",
            "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;",
        ]

        for sql in statements {
            guard executeTwoTextParamDelete(handle: handle, sql: sql, param1: rawCode, param2: text) else {
                sqlite3_exec(handle, "ROLLBACK;", nil, nil, nil)
                return false
            }
        }

        guard sqlite3_exec(handle, "COMMIT;", nil, nil, nil) == SQLITE_OK else {
            sqlite3_exec(handle, "ROLLBACK;", nil, nil, nil)
            return false
        }
        return true
    }

    private static func executeTwoTextParamDelete(
        handle: OpaquePointer,
        sql: String,
        param1: String,
        param2: String
    ) -> Bool {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(handle, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else {
            return false
        }
        defer { sqlite3_finalize(stmt) }

        let bind1 = param1.withCString { sqlite3_bind_text(stmt, 1, $0, -1, sqliteTransient) }
        let bind2 = param2.withCString { sqlite3_bind_text(stmt, 2, $0, -1, sqliteTransient) }
        guard bind1 == SQLITE_OK, bind2 == SQLITE_OK else {
            return false
        }
        return sqlite3_step(stmt) == SQLITE_DONE
    }

    private static func withReadWriteDB<T>(at dbURL: URL, body: (OpaquePointer) -> T) -> T? {
        guard FileManager.default.fileExists(atPath: dbURL.path) else { return nil }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READWRITE, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return nil
        }
        defer { sqlite3_close(handle) }
        // Respect the 2s contention budget without issuing redundant `PRAGMA journal_mode = WAL`,
        // which acquires an exclusive lock against the live `MixedInputEngine.xpc` connection.
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000; PRAGMA synchronous = NORMAL;", nil, nil, nil)
        return body(handle)
    }
}
