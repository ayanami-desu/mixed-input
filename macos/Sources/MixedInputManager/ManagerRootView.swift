import MixedCore
import SwiftUI

struct ManagerRootView: View {
    @ObservedObject var store: PersonalLexiconStore

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider()
            Group {
                switch store.selectedTab {
                case .stats:
                    PersonalFrequencyDashboardView(store: store)
                case .hotwords:
                    CustomHotwordsManagerView(store: store)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .overlay(alignment: .bottom) {
            if let banner = store.statusBanner {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                    Text(banner)
                        .font(.callout)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.regularMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5))
                .shadow(color: .black.opacity(0.12), radius: 8, y: 3)
                .padding(.bottom, 16)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.easeInOut(duration: 0.2), value: store.statusBanner)
        .onChange(of: store.selectedTab) { _, newTab in
            store.ensureTabLoaded(newTab)
        }
        .frame(minWidth: 780, idealWidth: 860, minHeight: 580, idealHeight: 660)
    }

    private var topHeaderBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "keyboard")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(.tint)
                Text("MixedInput 个人词库")
                    .font(.headline)
            }

            Spacer()

            Picker("", selection: $store.selectedTab) {
                ForEach(ManagerTab.allCases) { tab in
                    Label(tab.title, systemImage: tab.systemImage).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .frame(width: 240)

            Spacer()

            Button {
                store.reloadAll()
            } label: {
                Label("刷新", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(.bar)
    }
}

// MARK: - Tab 1: Personal Frequency Stats & Paginated Table

private struct PersonalFrequencyDashboardView: View {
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

private struct LanguageDonutChart: View {
    let slices: [LanguageShareItem]

    var body: some View {
        Canvas { context, size in
            let total = slices.reduce(0) { $0 + $1.count }
            guard total > 0 else { return }

            let diameter = min(size.width, size.height) - 4
            guard diameter > 8 else { return }
            let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
            let outerR = diameter * 0.5
            let innerR = outerR * 0.58
            let midR = (outerR + innerR) * 0.5
            let thickness = outerR - innerR
            let gapRadians: Double = slices.count > 1 ? 0.035 : 0.0

            var startAngle = -Double.pi * 0.5
            for slice in slices where slice.count > 0 {
                let sweep = Double(slice.count) / Double(total) * (2.0 * Double.pi)
                let segStart = startAngle + gapRadians * 0.5
                let segEnd = startAngle + sweep - gapRadians * 0.5
                startAngle += sweep
                guard segEnd > segStart else { continue }

                var arc = Path()
                arc.addArc(
                    center: center,
                    radius: midR,
                    startAngle: .radians(segStart),
                    endAngle: .radians(segEnd),
                    clockwise: false
                )
                context.stroke(
                    arc,
                    with: .color(slice.category.badgeColor.opacity(0.9)),
                    style: StrokeStyle(lineWidth: thickness, lineCap: .butt)
                )
            }
        }
    }
}

private struct TopWordsBarChartCard: View {
    let entries: [TopWordBarEntry]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("高频词 Top 10")
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text("按选词次数")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            GeometryReader { geo in
                let trackWidth = max(0, Double(geo.size.width) - 118 - 8 - 36)
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(entries) { entry in
                        let barWidth = TopWordBarLayout.barWidth(
                            ratio: entry.ratio,
                            availableTrackWidth: trackWidth,
                            minBarWidth: 6
                        )
                        HStack(spacing: 8) {
                            Text(entry.displayLabel)
                                .font(.caption)
                                .foregroundStyle(.primary)
                                .lineLimit(1)
                                .truncationMode(.tail)
                                .frame(width: 118, alignment: .leading)

                            HStack(spacing: 6) {
                                RoundedRectangle(cornerRadius: 4, style: .continuous)
                                    .fill(
                                        LinearGradient(
                                            colors: [.blue.opacity(0.85), .cyan.opacity(0.75)],
                                            startPoint: .leading,
                                            endPoint: .trailing
                                        )
                                    )
                                    .frame(width: barWidth, height: 9)

                                Text("\(entry.count)")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                                    .fixedSize()

                                Spacer(minLength: 0)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .frame(height: 15)
                    }
                }
                .frame(width: geo.size.width, alignment: .topLeading)
            }
            .frame(height: 186, alignment: .top)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.07), lineWidth: 0.5))
    }
}

private struct PaginationFooterBar: View {
    let displayRange: ClosedRange<Int>?
    let totalItems: Int
    let pageIndex: Int
    let totalPages: Int
    let pageSize: Int
    let pageSizeOptions: [Int]
    let onChangePageSize: (Int) -> Void
    let onSelectPage: (Int) -> Void

    private var summaryText: String {
        if let range = displayRange, totalItems > 0 {
            return "第 \(range.lowerBound)–\(range.upperBound) 条，共 \(totalItems) 条"
        }
        return "共 0 条"
    }

    var body: some View {
        HStack(spacing: 10) {
            Text(summaryText)
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)

            Spacer()

            HStack(spacing: 4) {
                Text("每页")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("每页条数", selection: Binding(
                    get: { pageSize },
                    set: { onChangePageSize($0) }
                )) {
                    ForEach(pageSizeOptions, id: \.self) { size in
                        Text("\(size) 条").tag(size)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
                .frame(width: 78)
            }

            HStack(spacing: 4) {
                Button {
                    onSelectPage(0)
                } label: {
                    Image(systemName: "backward.end")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(pageIndex <= 0)
                .help("首页")

                Button {
                    onSelectPage(pageIndex - 1)
                } label: {
                    Image(systemName: "chevron.left")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(pageIndex <= 0)
                .help("上一页")

                Text("第 \(pageIndex + 1) / \(max(1, totalPages)) 页")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 78)

                Button {
                    onSelectPage(pageIndex + 1)
                } label: {
                    Image(systemName: "chevron.right")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(pageIndex + 1 >= totalPages)
                .help("下一页")

                Button {
                    onSelectPage(max(0, totalPages - 1))
                } label: {
                    Image(systemName: "forward.end")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(pageIndex + 1 >= totalPages)
                .help("末页")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(Color.primary.opacity(0.02))
    }
}

private struct StatCard: View {
    let title: String
    let value: String
    let icon: String
    let tint: Color

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 32, height: 32)
                .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 8))

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text(value)
                    .font(.system(size: 18, weight: .semibold, design: .rounded))
                    .monospacedDigit()
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.07), lineWidth: 0.5))
    }
}

private struct WordTableRow: View {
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

// MARK: - Tab 2: Friendly Custom Hotwords Manager (Flow Layout + Vertical Scroll + Pagination)

private struct AliasFlowLayout: Layout {
    var horizontalSpacing: CGFloat = 6
    var verticalSpacing: CGFloat = 5

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let sizes = subviews.map { subview -> (width: Double, height: Double) in
            let s = subview.sizeThatFits(.unspecified)
            return (Double(s.width), Double(s.height))
        }
        let maxWidth: Double
        if let proposedW = proposal.width, proposedW.isFinite, proposedW > 0 {
            maxWidth = Double(proposedW)
        } else {
            let sumW = sizes.reduce(0.0) { $0 + $1.width } + Double(max(0, sizes.count - 1)) * Double(horizontalSpacing)
            maxWidth = max(1, sumW)
        }
        let result = AliasFlowGeometry.layout(
            itemSizes: sizes,
            maxWidth: maxWidth,
            horizontalSpacing: Double(horizontalSpacing),
            verticalSpacing: Double(verticalSpacing)
        )
        return CGSize(
            width: proposal.width.map { $0.isFinite ? max(Double($0), result.totalWidth) : result.totalWidth } ?? result.totalWidth,
            height: result.totalHeight
        )
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let sizes = subviews.map { subview -> (width: Double, height: Double) in
            let s = subview.sizeThatFits(.unspecified)
            return (Double(s.width), Double(s.height))
        }
        let result = AliasFlowGeometry.layout(
            itemSizes: sizes,
            maxWidth: max(1, Double(bounds.width)),
            horizontalSpacing: Double(horizontalSpacing),
            verticalSpacing: Double(verticalSpacing)
        )
        for placement in result.placements where placement.index < subviews.count {
            subviews[placement.index].place(
                at: CGPoint(x: bounds.minX + placement.x, y: bounds.minY + placement.y),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: placement.width, height: placement.height)
            )
        }
    }
}

private struct CustomHotwordsManagerView: View {
    @ObservedObject var store: PersonalLexiconStore

    @State private var newWordText = ""
    @State private var newAliasesText = ""
    @State private var editingItem: HotwordItem?
    @State private var editWordText = ""
    @State private var editAliasesText = ""

    private var searchBinding: Binding<String> {
        Binding(
            get: { store.hotwordSearchText },
            set: { store.updateHotwordSearch($0) }
        )
    }

    private var hotwordScrollResetToken: String {
        "\(store.hotwordPage.pageIndex)-\(store.hotwordPage.pageSize)-\(store.hotwordSearchText)"
    }

    var body: some View {
        let page = store.hotwordPage

        VStack(spacing: 14) {
            // Friendly intro + quick add bar
            VStack(alignment: .leading, spacing: 10) {
                Text("为常用的专有名词、大小写写法或个人短语添加固定词条（例如 PyTorch、sing-box）。保存后会自动生效，无需重启或重载。")
                    .font(.callout)
                    .foregroundStyle(.secondary)

                HStack(spacing: 10) {
                    TextField("词条（如 PyTorch、sing-box）", text: $newWordText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 220)
                        .onSubmit { submitNewHotword() }

                    TextField("快捷触发码（可选，留空默认按小写触发，多个用逗号分隔）", text: $newAliasesText)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit { submitNewHotword() }

                    Button("添加") {
                        submitNewHotword()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(newWordText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(14)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.07), lineWidth: 0.5))
            .padding(.horizontal, 18)
            .padding(.top, 14)

            // Search + count bar
            HStack {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(.secondary)
                    TextField("搜索常用词或触发码…", text: searchBinding)
                        .textFieldStyle(.plain)
                    if !store.hotwordSearchText.isEmpty {
                        Button {
                            store.updateHotwordSearch("")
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
                .frame(maxWidth: 260)

                Spacer()

                Text("共 \(store.hotwords.count) 条 · 修改即时生效")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 18)

            // Clean scrollable & paginated list (without nested horizontal ScrollViews)
            VStack(spacing: 0) {
                HStack(spacing: 10) {
                    Text("显示词条")
                        .frame(width: 220, alignment: .leading)
                    Text("触发码")
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Text("操作")
                        .frame(width: 84, alignment: .trailing)
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color.primary.opacity(0.035))

                Divider()

                if page.items.isEmpty {
                    VStack(spacing: 8) {
                        Image(systemName: "star.bubble")
                            .font(.title2)
                            .foregroundStyle(.tertiary)
                        Text(store.hotwords.isEmpty ? "还没有自定义常用词，可在上方直接添加" : "没有找到匹配的常用词")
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
                                    .id("hotwordTableTop")

                                ForEach(Array(page.items.enumerated()), id: \.element.id) { idx, item in
                                    HotwordTableRow(
                                        item: item,
                                        onEdit: {
                                            editingItem = item
                                            editWordText = item.text
                                            editAliasesText = item.aliases.joined(separator: ", ")
                                        },
                                        onDelete: {
                                            store.deleteHotword(item)
                                        }
                                    )
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 7)

                                    if idx < page.items.count - 1 {
                                        Divider()
                                            .padding(.leading, 12)
                                    }
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .onChange(of: hotwordScrollResetToken) { _, _ in
                            scrollProxy.scrollTo("hotwordTableTop", anchor: .top)
                        }
                    }
                }

                Divider()

                PaginationFooterBar(
                    displayRange: page.displayRange,
                    totalItems: page.totalItems,
                    pageIndex: page.pageIndex,
                    totalPages: page.totalPages,
                    pageSize: store.hotwordPageSize,
                    pageSizeOptions: PersonalLexiconStore.pageSizeOptions,
                    onChangePageSize: { store.updateHotwordPageSize($0) },
                    onSelectPage: { store.goToHotwordPage($0) }
                )
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5))
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .padding(.horizontal, 18)
            .padding(.bottom, 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .sheet(item: $editingItem) { item in
            VStack(alignment: .leading, spacing: 14) {
                Text("编辑常用词")
                    .font(.headline)

                VStack(alignment: .leading, spacing: 6) {
                    Text("显示词条")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextField("例如 PyTorch", text: $editWordText)
                        .textFieldStyle(.roundedBorder)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("触发码（可选，多个用逗号分隔）")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    TextField("例如 pytorch, torch", text: $editAliasesText)
                        .textFieldStyle(.roundedBorder)
                }

                HStack {
                    Spacer()
                    Button("取消") {
                        editingItem = nil
                    }
                    Button("保存") {
                        store.updateHotword(id: item.id, text: editWordText, aliasesRaw: editAliasesText)
                        editingItem = nil
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(editWordText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(20)
            .frame(width: 380)
        }
    }

    private func submitNewHotword() {
        if store.addHotword(text: newWordText, aliasesRaw: newAliasesText) {
            newWordText = ""
            newAliasesText = ""
        }
    }
}

private struct HotwordTableRow: View {
    let item: HotwordItem
    let onEdit: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            Text(item.text)
                .font(.body.weight(.medium))
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(width: 220, alignment: .leading)

            AliasFlowLayout(horizontalSpacing: 6, verticalSpacing: 5) {
                let displayed = item.aliases.isEmpty ? [item.text.lowercased()] : item.aliases
                ForEach(displayed, id: \.self) { alias in
                    Text(alias)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.primary.opacity(0.055), in: Capsule())
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 10) {
                Button("编辑", action: onEdit)
                    .buttonStyle(.borderless)
                    .font(.caption)

                Button(action: onDelete) {
                    Image(systemName: "trash")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .help("删除该常用词")
            }
            .frame(width: 84, alignment: .trailing)
        }
    }
}
