import Charts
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

struct TopWordsBarChartCard: View {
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

struct StatCard: View {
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
