import Foundation
import MixedCore
import SQLite3
import SwiftUI

enum ManagerTab: String, CaseIterable, Identifiable {
    case stats = "stats"
    case hotwords = "hotwords"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .stats: return "个人词频"
        case .hotwords: return "自定义常用词"
        }
    }

    var systemImage: String {
        switch self {
        case .stats: return "chart.bar.xaxis"
        case .hotwords: return "star.bubble"
        }
    }
}

extension UserWordLanguageCategory {
    var badgeColor: Color {
        switch self {
        case .chinese: return .blue
        case .english: return .teal
        case .mixed: return .purple
        }
    }
}

struct LanguageShareItem: Identifiable {
    let category: UserWordLanguageCategory
    let count: Int

    var id: String { category.id }
}

struct HotwordItem: Identifiable, Hashable {
    let id: UUID
    var text: String
    var aliases: [String]
    var weight: Int

    init(id: UUID = UUID(), text: String, aliases: [String], weight: Int = 220) {
        self.id = id
        self.text = text
        self.aliases = aliases
        self.weight = weight
    }
}

@MainActor
final class PersonalLexiconStore: ObservableObject {
    static let userMemoryChangedNotification = Notification.Name("io.mixedinput.userMemoryDidChange")
    static let openTabNotification = Notification.Name("io.mixedinput.openManagerTab")
    static let pageSizeOptions = [30, 50, 100]

    @Published var selectedTab: ManagerTab = .stats
    @Published var summary: UserLexiconSummary = .empty
    @Published var wordPage: PageResult<UserWordRecord> = PageResult(
        items: [],
        pageIndex: 0,
        pageSize: 50,
        totalItems: 0,
        totalPages: 1
    )
    @Published var wordSearchText: String = ""
    @Published var wordFilterScope: UserWordFilterScope = .all
    @Published var wordSortMode: UserWordSortMode = .frequency
    @Published var wordPageSize: Int = 50
    @Published var wordPageIndex: Int = 0

    @Published var hotwords: [HotwordItem] = []
    @Published var hotwordSearchText: String = ""
    @Published var hotwordPageSize: Int = 50
    @Published var hotwordPageIndex: Int = 0

    @Published var statusBanner: String?

    private static let sqliteTransient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)

    var languageDistribution: [LanguageShareItem] {
        UserWordLanguageCategory.allCases.compactMap { cat in
            let n = summary.languageCounts[cat] ?? 0
            return n > 0 ? LanguageShareItem(category: cat, count: n) : nil
        }
    }

    var filteredHotwords: [HotwordItem] {
        let q = hotwordSearchText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return hotwords }
        return hotwords.filter { item in
            item.text.lowercased().contains(q)
                || item.aliases.contains(where: { $0.contains(q) })
        }
    }

    var hotwordPage: PageResult<HotwordItem> {
        Paginator.slice(filteredHotwords, pageIndex: hotwordPageIndex, pageSize: hotwordPageSize)
    }

    func reloadAll() {
        loadSQLiteStats()
        loadHotwords()
    }

    // MARK: - Word Query & Pagination

    func updateWordSearch(_ text: String) {
        guard wordSearchText != text else { return }
        wordSearchText = text
        wordPageIndex = 0
        loadWordPage()
    }

    func updateWordFilter(_ scope: UserWordFilterScope) {
        guard wordFilterScope != scope else { return }
        wordFilterScope = scope
        wordPageIndex = 0
        loadWordPage()
    }

    func updateWordSort(_ mode: UserWordSortMode) {
        guard wordSortMode != mode else { return }
        wordSortMode = mode
        wordPageIndex = 0
        loadWordPage()
    }

    func updateWordPageSize(_ size: Int) {
        let clamped = max(1, size)
        guard wordPageSize != clamped else { return }
        wordPageSize = clamped
        wordPageIndex = 0
        loadWordPage()
    }

    func goToWordPage(_ pageIndex: Int) {
        let target = max(0, pageIndex)
        wordPageIndex = target
        loadWordPage()
    }

    func loadSQLiteStats() {
        let dbURL = SettingsStore.lexiconDatabaseURL
        summary = PersonalLexiconQueryEngine.fetchSummary(fromDatabaseAt: dbURL, topLimit: 10)
        loadWordPage()
    }

    func loadWordPage() {
        let dbURL = SettingsStore.lexiconDatabaseURL
        let page = PersonalLexiconQueryEngine.fetchPage(
            fromDatabaseAt: dbURL,
            query: wordSearchText,
            filter: wordFilterScope,
            sort: wordSortMode,
            pageIndex: wordPageIndex,
            pageSize: wordPageSize
        )
        wordPage = page
        if wordPageIndex != page.pageIndex {
            wordPageIndex = page.pageIndex
        }
    }

    func deleteWord(_ item: UserWordRecord) {
        mutateDatabase { handle in
            var stmt: OpaquePointer?
            if sqlite3_prepare_v2(handle, "DELETE FROM user_freq WHERE raw_code = ? AND selected_text = ?;", -1, &stmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(stmt) }
                _ = item.rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, Self.sqliteTransient) }
                _ = item.text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, Self.sqliteTransient) }
                sqlite3_step(stmt)
            }
            var mStmt: OpaquePointer?
            if sqlite3_prepare_v2(handle, "DELETE FROM user_context_margin WHERE raw_code = ? AND text = ?;", -1, &mStmt, nil) == SQLITE_OK {
                defer { sqlite3_finalize(mStmt) }
                _ = item.rawCode.withCString { sqlite3_bind_text(mStmt, 1, $0, -1, Self.sqliteTransient) }
                _ = item.text.withCString { sqlite3_bind_text(mStmt, 2, $0, -1, Self.sqliteTransient) }
                sqlite3_step(mStmt)
            }
        }
        loadSQLiteStats()
        notifyInputMethodMemoryChanged()
        showTransientBanner(item.isDemoted ? "已恢复「\(item.text)」的默认排序" : "已移除「\(item.text)」的个人词频")
    }

    func clearAllUserMemory() {
        mutateDatabase { handle in
            sqlite3_exec(handle, "DELETE FROM user_freq;", nil, nil, nil)
            sqlite3_exec(handle, "DELETE FROM user_context_margin;", nil, nil, nil)
        }
        wordPageIndex = 0
        loadSQLiteStats()
        notifyInputMethodMemoryChanged()
        showTransientBanner("已清空全部个人词频与语境记忆")
    }

    private func mutateDatabase(_ operation: (OpaquePointer) -> Void) {
        let dbURL = SettingsStore.lexiconDatabaseURL
        guard FileManager.default.fileExists(atPath: dbURL.path) else { return }

        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(dbURL.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return
        }
        defer { sqlite3_close(handle) }
        sqlite3_exec(handle, "PRAGMA busy_timeout = 2000;", nil, nil, nil)
        operation(handle)
    }

    private func notifyInputMethodMemoryChanged() {
        DistributedNotificationCenter.default().postNotificationName(
            Self.userMemoryChangedNotification,
            object: nil,
            userInfo: nil,
            deliverImmediately: true
        )
    }

    // MARK: - Custom Hotwords & Pagination

    func updateHotwordSearch(_ text: String) {
        guard hotwordSearchText != text else { return }
        hotwordSearchText = text
        hotwordPageIndex = 0
    }

    func updateHotwordPageSize(_ size: Int) {
        let clamped = max(1, size)
        guard hotwordPageSize != clamped else { return }
        hotwordPageSize = clamped
        hotwordPageIndex = 0
    }

    func goToHotwordPage(_ pageIndex: Int) {
        let totalPages = max(1, (filteredHotwords.count + max(1, hotwordPageSize) - 1) / max(1, hotwordPageSize))
        hotwordPageIndex = min(max(0, pageIndex), totalPages - 1)
    }

    func loadHotwords() {
        let userURL = SettingsStore.userHotwordsURL
        let sourceURL: URL?
        if FileManager.default.fileExists(atPath: userURL.path) {
            sourceURL = userURL
        } else {
            sourceURL = bundledExampleHotwordsURL()
        }

        guard let sourceURL, let loaded = try? UserHotwordsLoader.load(from: sourceURL) else {
            hotwords = []
            hotwordPageIndex = 0
            return
        }
        hotwords = loaded.map { hw in
            HotwordItem(text: hw.canonical, aliases: hw.aliases, weight: hw.weight)
        }
        clampHotwordPageIndex()
    }

    @discardableResult
    func addHotword(text: String, aliasesRaw: String) -> Bool {
        let cleanedText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanedText.isEmpty else { return false }

        let aliases = parseAliases(aliasesRaw, fallbackText: cleanedText)
        if let existingIdx = hotwords.firstIndex(where: { $0.text.caseInsensitiveCompare(cleanedText) == .orderedSame }) {
            let existing = hotwords[existingIdx]
            hotwords[existingIdx] = HotwordItem(id: existing.id, text: cleanedText, aliases: aliases, weight: existing.weight)
            saveHotwords()
            showTransientBanner("已更新常用词「\(cleanedText)」，已自动生效")
            return true
        }

        hotwords.insert(HotwordItem(text: cleanedText, aliases: aliases, weight: 220), at: 0)
        hotwordPageIndex = 0
        saveHotwords()
        showTransientBanner("已添加「\(cleanedText)」，已自动生效")
        return true
    }

    func updateHotword(id: UUID, text: String, aliasesRaw: String) {
        let cleanedText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanedText.isEmpty,
              let idx = hotwords.firstIndex(where: { $0.id == id }) else { return }
        let aliases = parseAliases(aliasesRaw, fallbackText: cleanedText)
        hotwords[idx].text = cleanedText
        hotwords[idx].aliases = aliases
        saveHotwords()
        showTransientBanner("已保存「\(cleanedText)」，已自动生效")
    }

    func deleteHotword(_ item: HotwordItem) {
        hotwords.removeAll { $0.id == item.id }
        clampHotwordPageIndex()
        saveHotwords()
        showTransientBanner("已删除「\(item.text)」，已自动生效")
    }

    private func clampHotwordPageIndex() {
        let clamped = Paginator.clampPageIndex(
            hotwordPageIndex,
            totalItems: filteredHotwords.count,
            pageSize: hotwordPageSize
        )
        hotwordPageIndex = clamped.pageIndex
    }

    private func parseAliases(_ raw: String, fallbackText: String) -> [String] {
        let separators = CharacterSet(charactersIn: ",，;； ")
        var parsed = raw
            .components(separatedBy: separators)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
            .filter { !$0.isEmpty }

        if parsed.isEmpty {
            let lowerFallback = fallbackText.lowercased()
            if lowerFallback.allSatisfy({ $0.isASCII }) {
                parsed = [lowerFallback]
            }
        }
        var seen: Set<String> = []
        return parsed.filter { seen.insert($0).inserted }
    }

    private func saveHotwords() {
        let userURL = SettingsStore.userHotwordsURL
        let parentDir = userURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)

        let models = hotwords.map { UserHotword(canonical: $0.text, aliases: $0.aliases, weight: $0.weight) }
        let yaml = UserHotwordsLoader.serialize(hotwords: models)
        try? yaml.write(to: userURL, atomically: true, encoding: .utf8)
    }

    private func bundledExampleHotwordsURL() -> URL? {
        if let direct = Bundle.main.url(forResource: "user_hotwords.example", withExtension: "yaml") {
            return direct
        }
        // Fallback: parent MixedInput.app's Resources directory (Contents/Helpers/MixedInputManager.app -> Contents/Resources/)
        let parentResources = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Resources/user_hotwords.example.yaml")
        if FileManager.default.fileExists(atPath: parentResources.path) {
            return parentResources
        }
        return nil
    }

    private func showTransientBanner(_ message: String) {
        statusBanner = message
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 2_600_000_000)
            if self?.statusBanner == message {
                self?.statusBanner = nil
            }
        }
    }
}
