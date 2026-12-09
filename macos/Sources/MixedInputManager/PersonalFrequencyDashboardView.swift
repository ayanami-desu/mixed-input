import MixedCore
import SwiftUI

// MARK: - Tab 1: Personal Frequency Stats & Paginated Table

struct PersonalFrequencyDashboardView: View {
    @ObservedObject var store: PersonalLexiconStore
    @State private var showClearConfirm = false

    private var searchBinding: Binding<String> {
        Binding(
            get: { store.wordSearchText },
            set: { store.updateWordSearch($0) }
        )
    }

    private var filterBinding: Binding<UserWordFilterScope> {
        Binding(
            get: { store.wordFilterScope },
            set: { store.updateWordFilter($0) }
        )
    }

    private var sortBinding: Binding<UserWordSortMode> {
        Binding(
            get: { store.wordSortMode },
            set: { store.updateWordSort($0) }
        )
    }

    private var wordScrollResetToken: String {
        "\(store.wordPage.pageIndex)-\(store.wordPage.pageSize)-\(store.wordFilterScope.rawValue)-\(store.wordSortMode.rawValue)-\(store.wordSearchText)"
    }

    var body: some View {
        VStack(spacing: 14) {
            kpiCardRow
                .padding(.horizontal, 18)
                .padding(.top, 14)

            if store.summary.activeWordCount > 0 {
                chartsRow
                    .padding(.horizontal, 18)
            }

            tableSection
                .padding(.horizontal, 18)
                .padding(.bottom, 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .alert("清空全部个人词频？", isPresented: $showClearConfirm) {
            Button("取消", role: .cancel) {}
            Button("确认清空", role: .destructive) {
                store.clearAllUserMemory()
            }
        } message: {
            Text("将清空全部 \(store.summary.totalWordCount) 条个人选词记录和 \(store.summary.contextMemoryCount) 条语境习惯记忆，恢复默认词库排序，操作不可撤销。")
        }
    }

    private var kpiCardRow: some View {
        HStack(spacing: 12) {
            StatCard(
                title: "已学习词条",
                value: "\(store.summary.activeWordCount)",
                icon: "text.book.closed.fill",
                tint: .blue
            )
            StatCard(
                title: "累计选词次数",
                value: "\(store.summary.totalSelections)",
                icon: "hand.tap.fill",
                tint: .indigo
            )
            StatCard(
                title: "语境习惯记忆",
                value: "\(store.summary.contextMemoryCount)",
                icon: "brain.head.profile",
                tint: .teal
            )
            StatCard(
                title: "已降权/遗忘",
                value: "\(store.summary.demotedWordCount)",
                icon: "eye.slash.fill",
                tint: .orange
            )
        }
    }

    private var chartsRow: some View {
        HStack(spacing: 12) {
            TopWordsBarChartCard(entries: store.summary.topWords)

            // Right: Language composition donut chart
            VStack(alignment: .leading, spacing: 8) {
                Text("词条语言构成")
                    .font(.subheadline.weight(.semibold))

                HStack(spacing: 12) {
                    LanguageDonutChart(slices: store.languageDistribution)
                        .overlay {
                            VStack(spacing: 1) {
                                Text("\(store.summary.activeWordCount)")
                                    .font(.system(size: 16, weight: .semibold, design: .rounded))
                                    .monospacedDigit()
                                Text("词条")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .frame(width: 120, height: 140)

                    VStack(alignment: .leading, spacing: 10) {
                        let total = max(store.summary.activeWordCount, 1)
                        ForEach(store.languageDistribution) { slice in
                            let pct = Double(slice.count) * 100.0 / Double(total)
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(slice.category.badgeColor)
                                    .frame(width: 8, height: 8)
                                VStack(alignment: .leading, spacing: 1) {
                                    Text(slice.category.rawValue)
                                        .font(.caption.weight(.medium))
                                    Text("\(slice.count) 条 · \(String(format: "%.1f%%", pct))")
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                }
                .frame(height: 186)
                .frame(maxWidth: .infinity)
            }
            .padding(12)
            .frame(width: 268)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.07), lineWidth: 0.5))
        }
    }

    private var tableSection: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(.secondary)
                    TextField("搜索词条或双拼编码…", text: searchBinding)
                        .textFieldStyle(.plain)
                    if !store.wordSearchText.isEmpty {
                        Button {
                            store.updateWordSearch("")
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Color.primary.opacity(0.12), lineWidth: 0.5))
                .frame(maxWidth: 230)

                Picker("筛选", selection: filterBinding) {
                    ForEach(UserWordFilterScope.allCases) { scope in
                        Text(scope.rawValue).tag(scope)
                    }
                }
                .labelsHidden()
                .pickerStyle(.segmented)
                .frame(maxWidth: 320)

                Spacer()

                Picker("排序", selection: sortBinding) {
                    ForEach(UserWordSortMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .labelsHidden()
                .frame(width: 112)

                Button(role: .destructive) {
                    showClearConfirm = true
                } label: {
                    Text("清空全部…")
                }
                .disabled(store.summary.totalWordCount == 0 && store.summary.contextMemoryCount == 0)
            }

            VStack(spacing: 0) {
                // Table header
                HStack(spacing: 10) {
                    Text("词条")
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text("输入码")
                        .frame(width: 120, alignment: .leading)
                    Text("使用频次")
                        .frame(width: 150, alignment: .leading)
                    Text("最近使用")
                        .frame(width: 118, alignment: .leading)
                    Text("操作")
                        .frame(width: 56, alignment: .trailing)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color.primary.opacity(0.035))

                Divider()

                if store.wordPage.items.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "tray")
                            .font(.title2)
                            .foregroundStyle(.tertiary)
                        Text(store.summary.totalWordCount == 0 ? "还没有个人词频记录，正常打字后会自动学习" : "没有匹配的词条")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .padding(24)
                } else {
                    ScrollViewReader { scrollProxy in
                        ScrollView(.vertical, showsIndicators: true) {
                            LazyVStack(spacing: 0) {
                                Color.clear
                                    .frame(height: 0)
                                    .id("wordTableTop")

                                let items = store.wordPage.items
                                ForEach(Array(items.enumerated()), id: \.element.id) { idx, item in
                                    WordTableRow(
                                        item: item,
                                        maxCount: store.summary.maxWordCount,
                                        todayStartTs: store.todayStartTs,
                                        yesterdayStartTs: store.yesterdayStartTs,
                                        onDeleteOrRestore: { store.deleteWord(item) }
                                    )
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)

                                    if idx < items.count - 1 {
                                        Divider()
                                            .padding(.leading, 12)
                                    }
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .onChange(of: wordScrollResetToken) { _, _ in
                            scrollProxy.scrollTo("wordTableTop", anchor: .top)
                        }
                    }
                }

                Divider()

                PaginationFooterBar(
                    displayRange: store.wordPage.displayRange,
                    totalItems: store.wordPage.totalItems,
                    pageIndex: store.wordPage.pageIndex,
                    totalPages: store.wordPage.totalPages,
                    pageSize: store.wordPageSize,
                    pageSizeOptions: PersonalLexiconStore.pageSizeOptions,
                    onChangePageSize: { store.updateWordPageSize($0) },
                    onSelectPage: { store.goToWordPage($0) }
                )
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5))
            .clipShape(RoundedRectangle(cornerRadius: 10))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct WordTableRow: View {
    let item: UserWordRecord
    let maxCount: Int
    let todayStartTs: Int64
    let yesterdayStartTs: Int64
    let onDeleteOrRestore: () -> Void

    private static let sameDayFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm"
        return df
    }()

    private static let dateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "MM-dd HH:mm"
        return df
    }()

    var body: some View {
        HStack(spacing: 10) {
            HStack(spacing: 6) {
                Text(item.text)
                    .font(.body.weight(.medium))
                    .lineLimit(1)
                Text(item.category.shortBadge)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(item.category.badgeColor)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(item.category.badgeColor.opacity(0.12), in: Capsule())
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack {
                Text(item.rawCode)
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 4))
                Spacer(minLength: 0)
            }
            .frame(width: 120, alignment: .leading)

            Group {
                if item.isDemoted {
                    Text("已降权")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.orange)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.orange.opacity(0.14), in: Capsule())
                } else {
                    HStack(spacing: 8) {
                        let ratio = min(1.0, max(0.08, Double(item.count) / Double(max(1, maxCount))))
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(Color.primary.opacity(0.07))
                            Capsule()
                                .fill(Color.accentColor.opacity(0.8))
                                .frame(width: 72 * ratio)
                        }
                        .frame(width: 72, height: 6)

                        Text("\(item.count) 次")
                            .font(.callout.monospacedDigit())
                            .foregroundStyle(.primary)
                    }
                }
            }
            .frame(width: 150, alignment: .leading)

            Text(formattedTimestamp(item.lastUsedTs))
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .frame(width: 118, alignment: .leading)

            HStack {
                Spacer(minLength: 0)
                Button {
                    onDeleteOrRestore()
                } label: {
                    if item.isDemoted {
                        Text("恢复")
                            .font(.caption)
                    } else {
                        Image(systemName: "trash")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .buttonStyle(.borderless)
                .help(item.isDemoted ? "恢复该词条的默认排序" : "删除这条个人词频记录")
            }
            .frame(width: 56, alignment: .trailing)
        }
    }

    private func formattedTimestamp(_ ts: Int64) -> String {
        guard ts > 0 else { return "—" }
        let date = Date(timeIntervalSince1970: TimeInterval(ts))
        if ts >= todayStartTs && ts < todayStartTs + 86_400 {
            return "今天 " + Self.sameDayFormatter.string(from: date)
        } else if ts >= yesterdayStartTs && ts < todayStartTs {
            return "昨天 " + Self.sameDayFormatter.string(from: date)
        } else {
            return Self.dateFormatter.string(from: date)
        }
    }
}
