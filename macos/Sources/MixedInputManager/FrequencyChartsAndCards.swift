import MixedCore
import SwiftUI

struct LanguageDonutChart: View {
    let slices: [LanguageShareItem]

    var body: some View {
        Canvas { context, size in
            let total = slices.reduce(0) { $0 + $1.count }
            guard total > 0 else { return }

            let diameter = min(size.width, size.height) - 4
            guard diameter > 8 else { return }
            let center = CGPoint(x: size.width * 0.5, y: size.height * 0.5)
            let outerR = diameter * 0.5
            let innerR = outerR * 0.70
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

struct TopWordsBarChartCard: View {
    let entries: [TopWordBarEntry]

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("高频词", systemImage: "chart.bar.xaxis")
                    .font(.headline)
                Spacer()
                Text("选词次数")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            VStack(spacing: 2) {
                ForEach(entries) { entry in
                    HStack(spacing: 10) {
                        Text(entry.displayLabel)
                            .font(.caption)
                            .lineLimit(1)
                            .frame(width: 110, alignment: .leading)
                            .help(entry.displayLabel)
                        GeometryReader { geo in
                            Capsule()
                                .fill(LinearGradient(colors: [.blue, .cyan], startPoint: .leading, endPoint: .trailing))
                                .frame(width: TopWordBarLayout.barWidth(
                                    ratio: entry.ratio, availableTrackWidth: geo.size.width, minBarWidth: 4
                                ))
                        }
                        .frame(height: 7)
                        Text(entry.count, format: .number)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(minWidth: 44, alignment: .trailing)
                    }
                    .frame(height: 15)
                }
            }
            .frame(height: 168, alignment: .top)
        }
        .padding(12)
        .managerCard()
    }
}

struct PaginationFooterBar: View {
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

            HStack(spacing: 6) {
                pageButton("首页", "chevron.left.2", 0)
                pageButton("上一页", "chevron.left", pageIndex - 1)
                Text("\(pageIndex + 1) / \(max(1, totalPages))")
                    .font(.caption.monospacedDigit())
                    .frame(minWidth: 64)
                pageButton("下一页", "chevron.right", pageIndex + 1)
                pageButton("末页", "chevron.right.2", totalPages - 1)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .background(Color.primary.opacity(0.02))
    }

    private func pageButton(_ title: String, _ icon: String, _ target: Int) -> some View {
        Button(title, systemImage: icon) { onSelectPage(target) }
            .labelStyle(.iconOnly)
            .buttonStyle(.borderless)
            .frame(width: 22, height: 22)
            .disabled(target < 0 || target >= totalPages || target == pageIndex)
            .help(title)
    }
}

struct StatCard: View {
    let title: String
    let value: Int
    let icon: String
    let tint: Color

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 32, height: 32)
                .background(tint.opacity(0.12), in: Circle())

            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text(value, format: .number)
                    .font(.system(size: 18, weight: .semibold, design: .rounded))
                    .monospacedDigit()
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .managerCard()
    }
}

struct ManagerPagedTable<Item: Identifiable & Sendable, ResetToken: Equatable, Header: View, Row: View>: View {
    let page: PageResult<Item>
    let pageSize: Int
    let emptyIcon: String
    let emptyMessage: String
    let scrollResetToken: ResetToken
    var rowVerticalPadding: CGFloat = 6
    let onChangePageSize: (Int) -> Void
    let onSelectPage: (Int) -> Void
    @ViewBuilder let header: () -> Header
    @ViewBuilder let rowContent: (Item) -> Row

    var body: some View {
        VStack(spacing: 0) {
            header()
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(Color.primary.opacity(0.035))

            Divider()

            if page.items.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: emptyIcon)
                        .font(.title2)
                        .foregroundStyle(.tertiary)
                    Text(emptyMessage)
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
                                .id("pagedTableTop")

                            ForEach(Array(page.items.enumerated()), id: \.element.id) { idx, item in
                                rowContent(item)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, rowVerticalPadding)

                                if idx < page.items.count - 1 {
                                    Divider()
                                        .padding(.leading, 12)
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .topLeading)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .onChange(of: scrollResetToken) { _, _ in
                        scrollProxy.scrollTo("pagedTableTop", anchor: .top)
                    }
                }
            }

            Divider()

            PaginationFooterBar(
                displayRange: page.displayRange,
                totalItems: page.totalItems,
                pageIndex: page.pageIndex,
                totalPages: page.totalPages,
                pageSize: pageSize,
                pageSizeOptions: PersonalLexiconStore.pageSizeOptions,
                onChangePageSize: onChangePageSize,
                onSelectPage: onSelectPage
            )
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .managerCard()
    }
}
