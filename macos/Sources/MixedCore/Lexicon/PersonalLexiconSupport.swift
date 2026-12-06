import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif

public enum UserWordLanguageCategory: String, CaseIterable, Identifiable, Sendable {
    case chinese = "纯中文"
    case english = "纯英文"
    case mixed = "中英混排"

    public var id: String { rawValue }

    public var shortBadge: String {
        switch self {
        case .chinese: return "中"
        case .english: return "EN"
        case .mixed: return "混"
        }
    }

    var sqliteCode: Int32 {
        switch self {
        case .chinese: return 0
        case .english: return 1
        case .mixed: return 2
        }
    }

    public static func classify(_ text: String) -> UserWordLanguageCategory {
        var hasCJK = false
        var hasASCII = false
        for ch in text {
            if MixedTextFormatter.isCJK(ch) {
                hasCJK = true
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                hasASCII = true
            }
            if hasCJK && hasASCII {
                return .mixed
            }
        }
        if hasCJK { return .chinese }
        if hasASCII { return .english }
        return .chinese
    }
}

public enum UserWordFilterScope: String, CaseIterable, Identifiable, Sendable {
    case all = "全部"
    case chinese = "纯中文"
    case english = "纯英文"
    case mixed = "中英混排"
    case demoted = "已降权"

    public var id: String { rawValue }
}

public enum UserWordSortMode: String, CaseIterable, Identifiable, Sendable {
    case frequency = "按使用次数"
    case recent = "按最近使用"
    case code = "按输入码"

    public var id: String { rawValue }
}

public struct UserWordRecord: Identifiable, Hashable, Sendable {
    public let rawCode: String
    public let text: String
    public let count: Int
    public let lastUsedTs: Int64
    public let category: UserWordLanguageCategory

    public var id: String { "\(rawCode)\u{1F}\(text)" }
    public var isDemoted: Bool { count < 0 }

    public init(
        rawCode: String,
        text: String,
        count: Int,
        lastUsedTs: Int64,
        category: UserWordLanguageCategory? = nil
    ) {
        self.rawCode = rawCode
        self.text = text
        self.count = count
        self.lastUsedTs = lastUsedTs
        self.category = category ?? UserWordLanguageCategory.classify(text)
    }
}

public struct TopWordBarEntry: Identifiable, Equatable, Sendable {
    public let id: String
    public let rank: Int
    public let text: String
    public let rawCode: String
    public let count: Int
    public let lastUsedTs: Int64
    public let ratio: Double

    public var displayLabel: String {
        "\(text) (\(rawCode))"
    }

    public init(
        id: String,
        rank: Int,
        text: String,
        rawCode: String,
        count: Int,
        lastUsedTs: Int64,
        ratio: Double
    ) {
        self.id = id
        self.rank = rank
        self.text = text
        self.rawCode = rawCode
        self.count = count
        self.lastUsedTs = lastUsedTs
        self.ratio = ratio
    }
}

public enum TopWordBarLayout {
    public static func buildEntries(from activeRecords: [UserWordRecord], limit: Int = 10) -> [TopWordBarEntry] {
        guard limit > 0 else { return [] }
        let sorted = activeRecords
            .filter { !$0.isDemoted && $0.count > 0 }
            .sorted { lhs, rhs in
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
                if lhs.text != rhs.text { return lhs.text < rhs.text }
                return lhs.rawCode < rhs.rawCode
            }
        let top = Array(sorted.prefix(limit))
        let maxCount = max(top.first?.count ?? 1, 1)
        return top.enumerated().map { idx, item in
            let ratio = min(1.0, max(0.0, Double(item.count) / Double(maxCount)))
            return TopWordBarEntry(
                id: item.id,
                rank: idx + 1,
                text: item.text,
                rawCode: item.rawCode,
                count: item.count,
                lastUsedTs: item.lastUsedTs,
                ratio: ratio
            )
        }
    }

    public static func barWidth(ratio: Double, availableTrackWidth: Double, minBarWidth: Double = 6) -> Double {
        let safeTrack = max(0, availableTrackWidth)
        guard safeTrack > 0 else { return 0 }
        let clampedRatio = min(1.0, max(0.0, ratio))
        let effectiveMin = min(minBarWidth, safeTrack)
        return max(effectiveMin, safeTrack * clampedRatio)
    }
}

public struct UserLexiconSummary: Equatable, Sendable {
    public let totalWordCount: Int
    public let activeWordCount: Int
    public let demotedWordCount: Int
    public let totalSelections: Int
    public let maxWordCount: Int
    public let contextMemoryCount: Int
    public let languageCounts: [UserWordLanguageCategory: Int]
    public let topWords: [TopWordBarEntry]

    public static let empty = UserLexiconSummary(
        totalWordCount: 0,
        activeWordCount: 0,
        demotedWordCount: 0,
        totalSelections: 0,
        maxWordCount: 1,
        contextMemoryCount: 0,
        languageCounts: [:],
        topWords: []
    )
}

public struct PageResult<Item>: Sendable where Item: Sendable {
    public let items: [Item]
    public let pageIndex: Int
    public let pageSize: Int
    public let totalItems: Int
    public let totalPages: Int

    public var hasPreviousPage: Bool { pageIndex > 0 }
    public var hasNextPage: Bool { pageIndex + 1 < totalPages }

    public var displayRange: ClosedRange<Int>? {
        guard totalItems > 0, !items.isEmpty else { return nil }
        let start = pageIndex * pageSize + 1
        let end = min(totalItems, start + items.count - 1)
        return start...end
    }

    public init(
        items: [Item],
        pageIndex: Int,
        pageSize: Int,
        totalItems: Int,
        totalPages: Int
    ) {
        self.items = items
        self.pageIndex = pageIndex
        self.pageSize = pageSize
        self.totalItems = totalItems
        self.totalPages = totalPages
    }
}

extension PageResult: Equatable where Item: Equatable {}

public enum Paginator {
    public static func clampPageIndex(_ pageIndex: Int, totalItems: Int, pageSize: Int) -> (pageIndex: Int, pageSize: Int, totalPages: Int) {
        let safeSize = max(1, pageSize)
        let totalPages = max(1, (max(0, totalItems) + safeSize - 1) / safeSize)
        let clamped = min(max(0, pageIndex), totalPages - 1)
        return (clamped, safeSize, totalPages)
    }

    public static func slice<T: Sendable>(_ items: [T], pageIndex: Int, pageSize: Int) -> PageResult<T> {
        let total = items.count
        let (clamped, safeSize, totalPages) = clampPageIndex(pageIndex, totalItems: total, pageSize: pageSize)
        guard total > 0 else {
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        let start = clamped * safeSize
        let end = min(total, start + safeSize)
        return PageResult(
            items: Array(items[start..<end]),
            pageIndex: clamped,
            pageSize: safeSize,
            totalItems: total,
            totalPages: totalPages
        )
    }
}

/// Computes pure row-wrapping geometry for inline alias pills so rows never need nested horizontal scroll views.
public enum AliasFlowGeometry {
    public struct ItemPlacement: Equatable, Sendable {
        public let index: Int
        public let x: Double
        public let y: Double
        public let width: Double
        public let height: Double
    }

    public struct LayoutResult: Equatable, Sendable {
        public let placements: [ItemPlacement]
        public let totalWidth: Double
        public let totalHeight: Double
        public let lineCount: Int
    }

    public static func layout(
        itemSizes: [(width: Double, height: Double)],
        maxWidth: Double,
        horizontalSpacing: Double = 6,
        verticalSpacing: Double = 5
    ) -> LayoutResult {
        guard !itemSizes.isEmpty else {
            return LayoutResult(placements: [], totalWidth: 0, totalHeight: 0, lineCount: 0)
        }
        let effectiveMaxWidth = max(1, maxWidth)
        var placements: [ItemPlacement] = []
        placements.reserveCapacity(itemSizes.count)

        var cursorX = 0.0
        var cursorY = 0.0
        var currentLineHeight = 0.0
        var maxUsedWidth = 0.0
        var lineCount = 1

        for (idx, size) in itemSizes.enumerated() {
            let itemW = min(max(0, size.width), effectiveMaxWidth)
            let itemH = max(0, size.height)

            if cursorX > 0 && cursorX + itemW > effectiveMaxWidth + 0.001 {
                cursorX = 0
                cursorY += currentLineHeight + verticalSpacing
                currentLineHeight = 0
                lineCount += 1
            }

            placements.append(ItemPlacement(index: idx, x: cursorX, y: cursorY, width: itemW, height: itemH))
            maxUsedWidth = max(maxUsedWidth, cursorX + itemW)
            currentLineHeight = max(currentLineHeight, itemH)
            cursorX += itemW + horizontalSpacing
        }

        let totalHeight = cursorY + currentLineHeight
        return LayoutResult(
            placements: placements,
            totalWidth: maxUsedWidth,
            totalHeight: totalHeight,
            lineCount: lineCount
        )
    }
}

public enum PersonalLexiconQueryEngine {
    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    public static func fetchSummary(fromDatabaseAt dbURL: URL, topLimit: Int = 10) -> UserLexiconSummary {
        guard FileManager.default.fileExists(atPath: dbURL.path) else {
            return .empty
        }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return .empty
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return fetchSummary(handle: handle, topLimit: topLimit)
    }

    public static func fetchSummary(handle: OpaquePointer, topLimit: Int = 10) -> UserLexiconSummary {
        var totalWordCount = 0
        var activeWordCount = 0
        var demotedWordCount = 0
        var totalSelections = 0
        var maxWordCount = 1
        var languageCounts: [UserWordLanguageCategory: Int] = [:]
        var topHeap: [UserWordRecord] = []
        topHeap.reserveCapacity(max(topLimit + 1, 11))

        var stmt: OpaquePointer?
        let sql = "SELECT raw_code, selected_text, count, last_used_ts FROM user_freq;"
        if sqlite3_prepare_v2(handle, sql, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(stmt, 0),
                      let cText = sqlite3_column_text(stmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = Int(sqlite3_column_int64(stmt, 2))
                let ts = sqlite3_column_int64(stmt, 3)

                totalWordCount += 1
                if count < 0 {
                    demotedWordCount += 1
                    continue
                }

                activeWordCount += 1
                totalSelections += count
                if count > maxWordCount {
                    maxWordCount = count
                }
                let category = UserWordLanguageCategory.classify(text)
                languageCounts[category, default: 0] += 1

                if topLimit > 0 && count > 0 {
                    let record = UserWordRecord(
                        rawCode: rawCode,
                        text: text,
                        count: count,
                        lastUsedTs: ts,
                        category: category
                    )
                    topHeap.append(record)
                    if topHeap.count > topLimit * 4 {
                        topHeap = Array(
                            topHeap.sorted(by: isHigherTopRank)
                                .prefix(topLimit)
                        )
                    }
                }
            }
        }

        var marginCount = 0
        var countStmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, "SELECT COUNT(*) FROM user_context_margin;", -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if sqlite3_step(countStmt) == SQLITE_ROW {
                marginCount = Int(sqlite3_column_int64(countStmt, 0))
            }
        }

        let topWords = TopWordBarLayout.buildEntries(from: topHeap, limit: topLimit)
        return UserLexiconSummary(
            totalWordCount: totalWordCount,
            activeWordCount: activeWordCount,
            demotedWordCount: demotedWordCount,
            totalSelections: totalSelections,
            maxWordCount: maxWordCount,
            contextMemoryCount: marginCount,
            languageCounts: languageCounts,
            topWords: topWords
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
        guard FileManager.default.fileExists(atPath: dbURL.path) else {
            let safeSize = max(1, pageSize)
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        var handle: OpaquePointer?
        guard sqlite3_open_v2(dbURL.path, &handle, SQLITE_OPEN_READONLY, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            let safeSize = max(1, pageSize)
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        return fetchPage(
            handle: handle,
            query: query,
            filter: filter,
            sort: sort,
            pageIndex: pageIndex,
            pageSize: pageSize
        )
    }

    public static func fetchPage(
        handle: OpaquePointer,
        query: String,
        filter: UserWordFilterScope,
        sort: UserWordSortMode,
        pageIndex: Int,
        pageSize: Int
    ) -> PageResult<UserWordRecord> {
        registerHelperFunctions(on: handle)

        let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let whereClause = buildWhereClause(filter: filter, hasQuery: !trimmedQuery.isEmpty)

        var totalItems = 0
        var countStmt: OpaquePointer?
        let countSQL = "SELECT COUNT(*) FROM user_freq WHERE \(whereClause);"
        if sqlite3_prepare_v2(handle, countSQL, -1, &countStmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(countStmt) }
            if !trimmedQuery.isEmpty {
                _ = trimmedQuery.withCString { sqlite3_bind_text(countStmt, 1, $0, -1, sqliteTransient) }
                _ = trimmedQuery.withCString { sqlite3_bind_text(countStmt, 2, $0, -1, sqliteTransient) }
            }
            if sqlite3_step(countStmt) == SQLITE_ROW {
                totalItems = Int(sqlite3_column_int64(countStmt, 0))
            }
        }

        let (clampedPage, safeSize, totalPages) = Paginator.clampPageIndex(
            pageIndex,
            totalItems: totalItems,
            pageSize: pageSize
        )
        guard totalItems > 0 else {
            return PageResult(items: [], pageIndex: 0, pageSize: safeSize, totalItems: 0, totalPages: 1)
        }

        let offset = clampedPage * safeSize
        let orderClause = buildOrderClause(sort: sort)
        let pageSQL = """
        SELECT raw_code, selected_text, count, last_used_ts
        FROM user_freq
        WHERE \(whereClause)
        ORDER BY \(orderClause)
        LIMIT ? OFFSET ?;
        """

        var items: [UserWordRecord] = []
        items.reserveCapacity(safeSize)

        var stmt: OpaquePointer?
        if sqlite3_prepare_v2(handle, pageSQL, -1, &stmt, nil) == SQLITE_OK {
            defer { sqlite3_finalize(stmt) }
            var bindIdx: Int32 = 1
            if !trimmedQuery.isEmpty {
                _ = trimmedQuery.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }
                bindIdx += 1
                _ = trimmedQuery.withCString { sqlite3_bind_text(stmt, bindIdx, $0, -1, sqliteTransient) }
                bindIdx += 1
            }
            sqlite3_bind_int64(stmt, bindIdx, Int64(safeSize))
            bindIdx += 1
            sqlite3_bind_int64(stmt, bindIdx, Int64(offset))

            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let cCode = sqlite3_column_text(stmt, 0),
                      let cText = sqlite3_column_text(stmt, 1) else { continue }
                let rawCode = String(cString: cCode).lowercased()
                let text = String(cString: cText)
                let count = Int(sqlite3_column_int64(stmt, 2))
                let ts = sqlite3_column_int64(stmt, 3)
                items.append(
                    UserWordRecord(
                        rawCode: rawCode,
                        text: text,
                        count: count,
                        lastUsedTs: ts
                    )
                )
            }
        }

        return PageResult(
            items: items,
            pageIndex: clampedPage,
            pageSize: safeSize,
            totalItems: totalItems,
            totalPages: totalPages
        )
    }

    private static func isHigherTopRank(_ lhs: UserWordRecord, _ rhs: UserWordRecord) -> Bool {
        if lhs.count != rhs.count { return lhs.count > rhs.count }
        if lhs.lastUsedTs != rhs.lastUsedTs { return lhs.lastUsedTs > rhs.lastUsedTs }
        if lhs.text != rhs.text { return lhs.text < rhs.text }
        return lhs.rawCode < rhs.rawCode
    }

    private static func buildWhereClause(filter: UserWordFilterScope, hasQuery: Bool) -> String {
        var parts: [String] = []
        switch filter {
        case .all:
            parts.append("1 = 1")
        case .chinese:
            parts.append("count >= 0 AND mixed_lang_cat(selected_text) = 0")
        case .english:
            parts.append("count >= 0 AND mixed_lang_cat(selected_text) = 1")
        case .mixed:
            parts.append("count >= 0 AND mixed_lang_cat(selected_text) = 2")
        case .demoted:
            parts.append("count < 0")
        }
        if hasQuery {
            parts.append("(mixed_icontains(selected_text, ?) = 1 OR mixed_icontains(LOWER(raw_code), ?) = 1)")
        }
        return parts.joined(separator: " AND ")
    }

    private static func buildOrderClause(sort: UserWordSortMode) -> String {
        switch sort {
        case .frequency:
            return "count DESC, last_used_ts DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .recent:
            return "last_used_ts DESC, count DESC, selected_text ASC, LOWER(raw_code) ASC"
        case .code:
            return "LOWER(raw_code) ASC, count DESC, selected_text ASC"
        }
    }

    private static func registerHelperFunctions(on handle: OpaquePointer) {
        let flags = SQLITE_UTF8 | SQLITE_DETERMINISTIC
        sqlite3_create_function_v2(
            handle,
            "mixed_lang_cat",
            1,
            flags,
            nil,
            { ctx, argc, argv in
                guard argc == 1, let argv, let cStr = sqlite3_value_text(argv[0]) else {
                    sqlite3_result_int(ctx, 0)
                    return
                }
                let text = String(cString: cStr)
                sqlite3_result_int(ctx, UserWordLanguageCategory.classify(text).sqliteCode)
            },
            nil,
            nil,
            nil
        )

        sqlite3_create_function_v2(
            handle,
            "mixed_icontains",
            2,
            flags,
            nil,
            { ctx, argc, argv in
                guard argc == 2,
                      let argv,
                      let cHaystack = sqlite3_value_text(argv[0]),
                      let cNeedle = sqlite3_value_text(argv[1]) else {
                    sqlite3_result_int(ctx, 0)
                    return
                }
                let needle = String(cString: cNeedle)
                if needle.isEmpty {
                    sqlite3_result_int(ctx, 1)
                    return
                }
                let haystack = String(cString: cHaystack).lowercased()
                sqlite3_result_int(ctx, haystack.contains(needle) ? 1 : 0)
            },
            nil,
            nil,
            nil
        )
    }
}
