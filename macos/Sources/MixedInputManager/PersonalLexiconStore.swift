import Foundation
import MixedCore
import SwiftUI

enum ManagerTab: String, CaseIterable, Identifiable {
    case stats
    case hotwords
    case models

    var id: String { rawValue }

    var title: String {
        switch self {
        case .stats: return "个人词频"
        case .hotwords: return "常用词"
        case .models: return "神经模型"
        }
    }

    var systemImage: String {
        switch self {
        case .stats: return "chart.bar.fill"
        case .hotwords: return "star.fill"
        case .models: return "cpu"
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

    private(set) var todayStartTs: Int64 = 0
    private(set) var yesterdayStartTs: Int64 = 0
    private var hasLoadedStats = false
    private var hasLoadedHotwords = false

    private let lexiconService: PersonalLexiconService
    private let searchDebounceDuration: Duration
    private var queryTask: Task<Void, Never>?
    private var queryGeneration: UInt64 = 0
    private var summaryGeneration: UInt64 = 0

    init(
        databaseURL: URL = SettingsStore.userDatabaseURL,
        searchDebounceDuration: Duration = .milliseconds(180)
    ) {
        self.lexiconService = PersonalLexiconService(databaseURL: databaseURL)
        self.searchDebounceDuration = searchDebounceDuration
    }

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

    func ensureTabLoaded(_ tab: ManagerTab) {
        switch tab {
        case .stats:
            if !hasLoadedStats { loadSQLiteStats() }
        case .hotwords:
            if !hasLoadedHotwords { loadHotwords() }
        case .models:
            break
        }
    }

    func reloadAll() {
        switch selectedTab {
        case .stats:
            loadSQLiteStats()
            hasLoadedHotwords = false
        case .hotwords:
            loadHotwords()
            hasLoadedStats = false
        case .models:
            hasLoadedStats = false
            hasLoadedHotwords = false
        }
    }

    // MARK: - Word Query & Pagination

    private func updateWordQuery<T: Equatable>(
        _ keyPath: ReferenceWritableKeyPath<PersonalLexiconStore, T>,
        to value: T,
        debounced: Bool
    ) {
        guard self[keyPath: keyPath] != value else { return }
        self[keyPath: keyPath] = value
        wordPageIndex = 0
        scheduleWordPageLoad(debounced: debounced)
    }

    func updateWordSearch(_ text: String) { updateWordQuery(\.wordSearchText, to: text, debounced: true) }
    func updateWordFilter(_ scope: UserWordFilterScope) { updateWordQuery(\.wordFilterScope, to: scope, debounced: false) }
    func updateWordSort(_ mode: UserWordSortMode) { updateWordQuery(\.wordSortMode, to: mode, debounced: false) }
    func updateWordPageSize(_ size: Int) { updateWordQuery(\.wordPageSize, to: max(1, size), debounced: false) }

    func goToWordPage(_ pageIndex: Int) {
        wordPageIndex = max(0, pageIndex)
        scheduleWordPageLoad(debounced: false)
    }

    func loadSQLiteStats() {
        refreshDayBoundaries()
        queryTask?.cancel()
        queryGeneration &+= 1
        summaryGeneration &+= 1
        let expectedQueryGen = queryGeneration
        let expectedSummaryGen = summaryGeneration
        let query = wordSearchText
        let filter = wordFilterScope
        let sort = wordSortMode
        let pageIndex = wordPageIndex
        let pageSize = wordPageSize
        let service = lexiconService

        queryTask = Task { @MainActor [weak self] in
            let dashboard = await service.fetchDashboard(
                query: query,
                filter: filter,
                sort: sort,
                pageIndex: pageIndex,
                pageSize: pageSize,
                topLimit: 10
            )
            guard let self, !Task.isCancelled else { return }
            if self.summaryGeneration == expectedSummaryGen {
                self.summary = dashboard.summary
                self.hasLoadedStats = true
            }
            if self.queryGeneration == expectedQueryGen {
                self.wordPage = dashboard.page
                if self.wordPageIndex != dashboard.page.pageIndex {
                    self.wordPageIndex = dashboard.page.pageIndex
                }
            }
        }
    }

    private func refreshDayBoundaries() {
        let cal = Calendar.current
        let todayStart = cal.startOfDay(for: Date())
        todayStartTs = Int64(todayStart.timeIntervalSince1970)
        if let yesterdayStart = cal.date(byAdding: .day, value: -1, to: todayStart) {
            yesterdayStartTs = Int64(yesterdayStart.timeIntervalSince1970)
        } else {
            yesterdayStartTs = todayStartTs - 86_400
        }
    }

    func loadWordPage() {
        scheduleWordPageLoad(debounced: false)
    }

    private func scheduleWordPageLoad(debounced: Bool) {
        queryTask?.cancel()
        queryGeneration &+= 1
        let expectedQueryGen = queryGeneration
        let query = wordSearchText
        let filter = wordFilterScope
        let sort = wordSortMode
        let pageIndex = wordPageIndex
        let pageSize = wordPageSize
        let debounceDuration = debounced ? searchDebounceDuration : .zero
        let service = lexiconService

        queryTask = Task { @MainActor [weak self] in
            if debounceDuration > .zero {
                try? await Task.sleep(for: debounceDuration)
                if Task.isCancelled { return }
            }
            let page = await service.fetchPage(
                query: query,
                filter: filter,
                sort: sort,
                pageIndex: pageIndex,
                pageSize: pageSize
            )
            guard let self, !Task.isCancelled, self.queryGeneration == expectedQueryGen else { return }
            self.wordPage = page
            if self.wordPageIndex != page.pageIndex {
                self.wordPageIndex = page.pageIndex
            }
        }
    }

    func deleteWord(_ item: UserWordRecord) {
        queryTask?.cancel()
        queryGeneration &+= 1
        summaryGeneration &+= 1
        let expectedQueryGen = queryGeneration
        let expectedSummaryGen = summaryGeneration
        let query = wordSearchText
        let filter = wordFilterScope
        let sort = wordSortMode
        let pageIndex = wordPageIndex
        let pageSize = wordPageSize
        let rawCode = item.rawCode
        let text = item.text
        let successBanner = item.isDemoted ? "已恢复「\(text)」的默认排序" : "已移除「\(text)」的个人词频"
        let failureBanner = item.isDemoted ? "恢复「\(text)」失败，请稍后重试" : "移除「\(text)」失败，请稍后重试"
        let service = lexiconService

        Task { @MainActor [weak self] in
            let result = await service.deleteEntryAndReloadDashboard(
                rawCode: rawCode,
                text: text,
                query: query,
                filter: filter,
                sort: sort,
                pageIndex: pageIndex,
                pageSize: pageSize,
                topLimit: 10
            )
            if result.succeeded {
                self?.notifyInputMethodMemoryChanged()
            }
            guard let self else { return }
            self.refreshDayBoundaries()
            if self.summaryGeneration == expectedSummaryGen {
                self.summary = result.dashboard.summary
                self.hasLoadedStats = true
            }
            if self.queryGeneration == expectedQueryGen {
                self.wordPage = result.dashboard.page
                if self.wordPageIndex != result.dashboard.page.pageIndex {
                    self.wordPageIndex = result.dashboard.page.pageIndex
                }
            }
            self.showTransientBanner(result.succeeded ? successBanner : failureBanner)
        }
    }

    func clearAllUserMemory() {
        wordPageIndex = 0
        queryTask?.cancel()
        queryGeneration &+= 1
        summaryGeneration &+= 1
        let expectedQueryGen = queryGeneration
        let expectedSummaryGen = summaryGeneration
        let query = wordSearchText
        let filter = wordFilterScope
        let sort = wordSortMode
        let pageSize = wordPageSize
        let service = lexiconService

        Task { @MainActor [weak self] in
            let result = await service.clearAllAndReloadDashboard(
                query: query,
                filter: filter,
                sort: sort,
                pageIndex: 0,
                pageSize: pageSize,
                topLimit: 10
            )
            if result.succeeded {
                self?.notifyInputMethodMemoryChanged()
            }
            guard let self else { return }
            self.refreshDayBoundaries()
            if self.summaryGeneration == expectedSummaryGen {
                self.summary = result.dashboard.summary
                self.hasLoadedStats = true
            }
            if self.queryGeneration == expectedQueryGen {
                self.wordPage = result.dashboard.page
                if self.wordPageIndex != result.dashboard.page.pageIndex {
                    self.wordPageIndex = result.dashboard.page.pageIndex
                }
            }
            self.showTransientBanner(result.succeeded ? "已清空全部个人词频与语境记忆" : "清空个人词库失败，请稍后重试")
        }
    }

    private func notifyInputMethodMemoryChanged() {
        DispatchQueue.global(qos: .userInitiated).async {
            _ = EngineControlClient.notifyUserMemoryDidChange(timeoutSeconds: 2.0)
        }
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
        hotwordPageIndex = pageIndex
        clampHotwordPageIndex()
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
            hasLoadedHotwords = true
            return
        }
        hotwords = loaded.map { hw in
            HotwordItem(text: hw.canonical, aliases: hw.aliases, weight: hw.weight)
        }
        clampHotwordPageIndex()
        hasLoadedHotwords = true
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
            showTransientBanner("已更新「\(cleanedText)」")
            return true
        }

        hotwords.insert(HotwordItem(text: cleanedText, aliases: aliases, weight: 220), at: 0)
        hotwordPageIndex = 0
        saveHotwords()
        showTransientBanner("已添加「\(cleanedText)」")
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
        showTransientBanner("已保存「\(cleanedText)」")
    }

    func deleteHotword(_ item: HotwordItem) {
        hotwords.removeAll { $0.id == item.id }
        clampHotwordPageIndex()
        saveHotwords()
        showTransientBanner("已删除「\(item.text)」")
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
            try? await Task.sleep(for: .milliseconds(2600))
            if self?.statusBanner == message {
                self?.statusBanner = nil
            }
        }
    }
}
