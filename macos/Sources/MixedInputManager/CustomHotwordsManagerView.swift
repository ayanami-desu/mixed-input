import MixedCore
import SwiftUI

// MARK: - Tab 2: Friendly Custom Hotwords Manager (Flow Layout + Vertical Scroll + Pagination)

struct AliasFlowLayout: Layout {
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

struct CustomHotwordsManagerView: View {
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
                Text("为常用的专有名词、中文短语或中英混合词条添加固定词条（如 PyTorch、小鹤双拼、Claude模型）。中文/混合词条留空触发码时会自动按小鹤双拼触发，保存后立即生效。")
                    .font(.callout)
                    .foregroundStyle(.secondary)

                HStack(spacing: 10) {
                    TextField("词条（如 PyTorch、小鹤双拼、Claude模型）", text: $newWordText)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 240)
                        .onSubmit { submitNewHotword() }

                    TextField("自定义触发码（可选，留空自动按小写/小鹤双拼触发，多个用逗号分隔）", text: $newAliasesText)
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

struct HotwordTableRow: View {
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
                let hasCJK = item.text.contains(where: MixedTextFormatter.isCJK)
                let displayed: [String] = {
                    if !item.aliases.isEmpty { return item.aliases }
                    return hasCJK ? ["自动小鹤双拼"] : [item.text.lowercased()]
                }()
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
