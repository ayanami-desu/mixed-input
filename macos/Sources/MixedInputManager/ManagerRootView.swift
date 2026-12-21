import SwiftUI

struct ManagerRootView: View {
    @ObservedObject var store: PersonalLexiconStore
    @ObservedObject var modelStore: ModelManagerStore
    @Namespace private var navigation
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 0) {
            navigationBar
            Group {
                switch store.selectedTab {
                case .stats: PersonalFrequencyDashboardView(store: store)
                case .hotwords: CustomHotwordsManagerView(store: store)
                case .models: ModelManagerView(modelStore: modelStore)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background {
            LinearGradient(colors: [.accentColor.opacity(0.09), .clear, .teal.opacity(0.04)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
        }
        .ignoresSafeArea(.container, edges: .top)
        .overlay(alignment: .bottom) {
            if let banner = store.statusBanner {
                Label(banner, systemImage: "checkmark.circle.fill")
                    .font(.callout)
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .glassEffect()
                    .padding(.bottom, 16)
                    .transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.2), value: store.statusBanner)
        .onChange(of: store.selectedTab) { _, tab in
            store.ensureTabLoaded(tab)
            if tab == .models { modelStore.refreshStatus() }
        }
    }

    private var navigationBar: some View {
        HStack(spacing: 2) {
            ForEach(ManagerTab.allCases) { tab in
                let selected = store.selectedTab == tab
                Button {
                    store.selectedTab = tab
                } label: {
                    Label(tab.title, systemImage: tab.systemImage)
                        .labelStyle(.titleAndIcon)
                        .font(.body.weight(.medium))
                        .foregroundStyle(selected ? Color.accentColor : .primary)
                        .padding(.horizontal, 16)
                        .frame(height: 32)
                        .contentShape(Capsule())
                        .background {
                            if selected {
                                Capsule().fill(Color.accentColor.opacity(0.14))
                                    .matchedGeometryEffect(id: "selection", in: navigation)
                            }
                        }
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
        .animation(reduceMotion ? nil : .snappy(duration: 0.24), value: store.selectedTab)
        .padding(4)
        .glassEffect()
        .frame(maxWidth: .infinity)
        .overlay(alignment: .trailing) {
            Button("刷新", systemImage: "arrow.clockwise") {
                if store.selectedTab == .models { modelStore.refreshStatus(force: true) }
                else { store.reloadAll() }
            }
            .buttonStyle(.glass)
            .keyboardShortcut("r")
            .padding(.trailing, 18)
        }
        .padding(.top, 12)
        .padding(.bottom, 4)
    }
}

extension View {
    func managerCard() -> some View {
        let shape = RoundedRectangle(cornerRadius: 18, style: .continuous)
        return background(Color(nsColor: .controlBackgroundColor).opacity(0.78))
            .clipShape(shape)
            .overlay(shape.strokeBorder(.primary.opacity(0.07), lineWidth: 0.5))
    }
}

struct ManagerSearchField: View {
    let prompt: String
    @Binding var text: String
    @FocusState private var focused: Bool

    var body: some View {
        HStack(spacing: 7) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField(prompt, text: $text)
                .textFieldStyle(.plain)
                .focused($focused)
            if !text.isEmpty {
                Button("清除搜索", systemImage: "xmark.circle.fill") { text = "" }
                    .labelStyle(.iconOnly).buttonStyle(.plain).foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 11)
        .frame(height: 30)
        .background(.background.opacity(0.75), in: Capsule())
        .overlay(Capsule().strokeBorder(focused ? Color.accentColor : .primary.opacity(0.12), lineWidth: focused ? 2 : 0.5))
    }
}
