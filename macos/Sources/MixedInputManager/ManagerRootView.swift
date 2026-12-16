import MixedCore
import SwiftUI

struct ManagerRootView: View {
    @ObservedObject var store: PersonalLexiconStore
    @ObservedObject var modelStore: ModelManagerStore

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
                case .models:
                    ModelManagerView(modelStore: modelStore)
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
            if newTab == .models {
                modelStore.refreshStatus()
            }
        }
        .frame(minWidth: 780, idealWidth: 860, minHeight: 580, idealHeight: 660)
    }

    private var topHeaderBar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "keyboard")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(.tint)
                Text("MixedInput 管理中心")
                    .font(.headline)
            }

            Spacer()

            Picker("", selection: $store.selectedTab) {
                ForEach(ManagerTab.allCases) { tab in
                    Label(tab.title, systemImage: tab.systemImage).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .frame(width: 340)

            Spacer()

            Button {
                if store.selectedTab == .models {
                    modelStore.refreshStatus()
                } else {
                    store.reloadAll()
                }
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
