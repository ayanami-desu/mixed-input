import MixedCore
import SwiftUI

// MARK: - Tab 1: Personal Frequency Stats & Paginated Table

struct PersonalFrequencyDashboardView: View {
    @ObservedObject var store: PersonalLexiconStore
    @State private var showClearConfirm = false

    private var wordScrollResetToken: String {
        "\(store.wordPage.pageIndex)-\(store.wordPage.pageSize)-\(store.wordFilterScope.rawValue)-\(store.wordSortMode.rawValue)-\(store.wordSearchText)"
    }

    var body: some View {
        VStack(spacing: 12) {
            kpiCardRow
            if store.summary.activeWordCount > 0 {
                chartsRow
            }
            tableSection
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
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
        let cards: [(title: String, value: Int, icon: String, tint: Color)] = [
            ("已学习词条", store.summary.activeWordCount, "text.book.closed.fill", .blue),
            ("累计选词", store.summary.totalSelections, "hand.tap.fill", .indigo),
            ("语境记忆", store.summary.contextMemoryCount, "text.bubble.fill", .teal),
            ("已降权词条", store.summary.demotedWordCount, "arrow.down.circle.fill", .orange),
        ]
        return HStack(spacing: 12) {
            ForEach(cards, id: \.title) { card in
                StatCard(title: card.title, value: card.value, icon: card.icon, tint: card.tint)
            }
        }
    }

    private var chartsRow: some View {
        HStack(spacing: 12) {
            TopWordsBarChartCard(entries: store.summary.topWords)

            VStack(alignment: .leading, spacing: 8) {
                Label("语言分布", systemImage: "chart.pie.fill")
                    .font(.headline)

                HStack(spacing: 12) {
                    LanguageDonutChart(slices: store.languageDistribution)
                        .overlay {
                            VStack(spacing: 1) {
                                Text("\(store.summary.activeWordCount)")
                                    .font(.system(size: 16, weight: .semibold, design: .rounded))
                                    .monospacedDigit()
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.65)
                                    .frame(width: 70)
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
                .frame(height: 168)
                .frame(maxWidth: .infinity)
            }
            .padding(12)
            .frame(width: 288)
            .managerCard()
        }
    }

    private var tableSection: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                ManagerSearchField(
                    prompt: "搜索词条或输入码",
                    text: Binding(get: { store.wordSearchText }, set: store.updateWordSearch)
                )
                .frame(maxWidth: 260)

                Picker("筛选", selection: Binding(get: { store.wordFilterScope }, set: store.updateWordFilter)) {
                    ForEach(UserWordFilterScope.allCases) { scope in
                        Text(scope.rawValue).tag(scope)
                    }
                }
                .labelsHidden()
                .pickerStyle(.menu)
                .buttonBorderShape(.capsule)
                .frame(width: 106)

                Spacer(minLength: 0)
                Picker("排序", selection: Binding(get: { store.wordSortMode }, set: store.updateWordSort)) {
                    ForEach(UserWordSortMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .labelsHidden()
                .buttonBorderShape(.capsule)
                .frame(width: 128)

                Button(role: .destructive) {
                    showClearConfirm = true
                } label: {
                    Label("清空全部…", systemImage: "trash")
                }
                .buttonBorderShape(.capsule)
                .disabled(store.summary.totalWordCount == 0 && store.summary.contextMemoryCount == 0)
            }

            ManagerPagedTable(
                page: store.wordPage,
                pageSize: store.wordPageSize,
                emptyIcon: "tray",
                emptyMessage: store.summary.totalWordCount == 0 ? "还没有个人词频记录，正常打字后会自动学习" : "没有匹配的词条",
                scrollResetToken: wordScrollResetToken,
                onChangePageSize: store.updateWordPageSize,
                onSelectPage: store.goToWordPage
            ) {
                HStack(spacing: 10) {
                    Text("词条").frame(maxWidth: .infinity, alignment: .leading)
                    Text("输入码").frame(width: 120, alignment: .leading)
                    Text("选词次数").frame(width: 150, alignment: .leading)
                    Text("最近使用").frame(width: 118, alignment: .leading)
                    Text("操作").frame(width: 56, alignment: .trailing)
                }
            } rowContent: { item in
                WordTableRow(
                    item: item,
                    maxCount: store.summary.maxWordCount,
                    todayStartTs: store.todayStartTs,
                    yesterdayStartTs: store.yesterdayStartTs,
                    onDeleteOrRestore: { store.deleteWord(item) }
                )
            }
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
                    .lineLimit(1)
                    .help(item.rawCode)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.055), in: Capsule())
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
                        Label("删除词频记录", systemImage: "trash")
                            .labelStyle(.iconOnly)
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
