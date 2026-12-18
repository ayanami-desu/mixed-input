import MixedCore
import SwiftUI

// MARK: - Tab 2: Friendly Custom Hotwords Manager (Flow Layout + Vertical Scroll + Pagination)

struct AliasFlowLayout: Layout {
    var horizontalSpacing: CGFloat = 6
    var verticalSpacing: CGFloat = 5

    private func measuredSizes(_ subviews: Subviews) -> [(width: Double, height: Double)] {
        subviews.map {
            let s = $0.sizeThatFits(.unspecified)
            return (Double(s.width), Double(s.height))
        }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let sizes = measuredSizes(subviews)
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
        let result = AliasFlowGeometry.layout(
            itemSizes: measuredSizes(subviews),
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

    private var hotwordScrollResetToken: String {
        "\(store.hotwordPage.pageIndex)-\(store.hotwordPage.pageSize)-\(store.hotwordSearchText)"
    }

    var body: some View {
        let page = store.hotwordPage

        VStack(spacing: 14) {
            VStack(alignment: .leading, spacing: 12) {
                Label("添加常用词", systemImage: "star.fill")
                    .font(.headline)
                HStack(alignment: .bottom, spacing: 12) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("词条").font(.callout.weight(.medium))
                        TextField("例如：小鹤双拼", text: $newWordText)
                    }
                    VStack(alignment: .leading, spacing: 5) {
                        Text("触发码（可选）").font(.callout.weight(.medium))
                        TextField("多个触发码用逗号分隔", text: $newAliasesText)
                    }
                    Button("添加", systemImage: "plus", action: submitNewHotword)
                        .buttonStyle(.glassProminent)
                        .disabled(newWordText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
                .textFieldStyle(.roundedBorder)
                .controlSize(.large)
                .onSubmit { submitNewHotword() }
                Text("留空时，中文和中英混排使用小鹤双拼，英文使用小写。添加同名词条会更新触发码。")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            .padding(18)
            .managerCard()
            .padding(.horizontal, 18)
            .padding(.top, 14)

            HStack {
                ManagerSearchField(
                    prompt: "搜索常用词或触发码",
                    text: Binding(get: { store.hotwordSearchText }, set: store.updateHotwordSearch)
                )
                .frame(maxWidth: 260)
                Spacer()
                Label("保存后立即生效", systemImage: "bolt.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 18)

            ManagerPagedTable(
                page: page,
                pageSize: store.hotwordPageSize,
                emptyIcon: "star.bubble",
                emptyMessage: store.hotwords.isEmpty ? "还没有常用词，在上方添加第一条" : "没有匹配的常用词",
                scrollResetToken: hotwordScrollResetToken,
                rowVerticalPadding: 7,
                onChangePageSize: store.updateHotwordPageSize,
                onSelectPage: store.goToHotwordPage
            ) {
                HStack(spacing: 10) {
                    Text("词条").frame(width: 220, alignment: .leading)
                    Text("触发码").frame(maxWidth: .infinity, alignment: .leading)
                    Text("操作").frame(width: 84, alignment: .trailing)
                }
            } rowContent: { item in
                HotwordTableRow(
                    item: item,
                    onEdit: { editingItem = item },
                    onDelete: { store.deleteHotword(item) }
                )
            }
            .padding(.horizontal, 18)
            .padding(.bottom, 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .sheet(item: $editingItem) { item in
            HotwordEditSheet(
                item: item,
                onCancel: { editingItem = nil },
                onSave: { word, aliasesRaw in
                    store.updateHotword(id: item.id, text: word, aliasesRaw: aliasesRaw)
                    editingItem = nil
                }
            )
            .id(item.id)
        }
    }

    private func submitNewHotword() {
        if store.addHotword(text: newWordText, aliasesRaw: newAliasesText) {
            newWordText = ""
            newAliasesText = ""
        }
    }
}

private struct HotwordEditSheet: View {
    let item: HotwordItem
    let onCancel: () -> Void
    let onSave: (String, String) -> Void

    @State private var wordText: String
    @State private var aliasesText: String

    init(
        item: HotwordItem,
        onCancel: @escaping () -> Void,
        onSave: @escaping (String, String) -> Void
    ) {
        self.item = item
        self.onCancel = onCancel
        self.onSave = onSave
        _wordText = State(initialValue: item.text)
        _aliasesText = State(initialValue: item.aliases.joined(separator: ", "))
    }

    private var canSave: Bool {
        !wordText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Label("编辑常用词", systemImage: "pencil")
                .font(.headline)

            VStack(alignment: .leading, spacing: 6) {
                Text("词条")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextField("例如 PyTorch", text: $wordText)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(saveIfValid)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("触发码（可选，多个用逗号分隔）")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                TextField("例如 pytorch, torch", text: $aliasesText)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(saveIfValid)
            }

            HStack {
                Spacer()
                Button("取消", action: onCancel)
                    .keyboardShortcut(.cancelAction)
                Button("保存", action: saveIfValid)
                    .buttonStyle(.glassProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canSave)
            }
        }
        .padding(20)
        .frame(width: 380)
    }

    private func saveIfValid() {
        guard canSave else { return }
        onSave(wordText, aliasesText)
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
                .help(item.text)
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
                        .frame(maxWidth: 290)
                        .help(alias)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color.primary.opacity(0.055), in: Capsule())
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 10) {
                Button("编辑常用词", systemImage: "pencil", action: onEdit)
                    .labelStyle(.iconOnly)
                    .help("编辑常用词")
                Button("删除常用词", systemImage: "trash", action: onDelete)
                    .labelStyle(.iconOnly)
                    .foregroundStyle(.secondary)
                    .help("删除常用词")
            }
            .buttonStyle(.borderless)
            .frame(width: 84, alignment: .trailing)
        }
    }
}
