import AppKit
import SwiftUI

@main
@MainActor
@objc(ManagerAppDelegate)
final class ManagerAppDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow?
    private let store = PersonalLexiconStore()
    private let modelStore = ModelManagerStore()
    private var tabObserver: NSObjectProtocol?
    private static let isPrewarmLaunch = CommandLine.arguments.contains("--prewarm")

    static func main() {
        let app = NSApplication.shared
        if isPrewarmLaunch {
            app.setActivationPolicy(.prohibited)
        }
        let delegate = ManagerAppDelegate()
        app.delegate = delegate
        app.run()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        if Self.isPrewarmLaunch {
            DispatchQueue.main.async {
                NSApp.terminate(nil)
            }
            return
        }

        NSApp.setActivationPolicy(.regular)
        setupMainMenu()

        if let initialTab = parseInitialTab() {
            store.selectedTab = initialTab
        }
        store.ensureTabLoaded(store.selectedTab)
        if store.selectedTab == .models {
            modelStore.refreshStatus()
            if shouldAutoDownloadOnLaunch() {
                modelStore.startDownloadIfIdle()
            }
        }

        let rootView = ManagerRootView(store: store, modelStore: modelStore)
        let hostingController = NSHostingController(rootView: rootView)
        hostingController.sizingOptions = []

        let win = NSWindow(
            contentRect: .zero,
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        win.contentViewController = hostingController
        win.title = "MixedInput 管理中心"
        win.titleVisibility = .hidden
        win.titlebarAppearsTransparent = true
        win.minSize = NSSize(width: 780, height: 580)
        win.setContentSize(NSSize(width: 920, height: 720))
        win.center()
        win.isReleasedWhenClosed = false
        win.makeKeyAndOrderFront(nil)
        self.window = win

        NSApp.activate(ignoringOtherApps: true)

        tabObserver = DistributedNotificationCenter.default().addObserver(
            forName: PersonalLexiconStore.openTabNotification,
            object: nil,
            queue: .main
        ) { [weak self] note in
            let rawTab = note.userInfo?["tab"] as? String
            let autoDownload = (note.userInfo?["autoDownload"] as? Bool) ?? false
            Task { @MainActor [weak self] in
                guard let self else { return }
                if let rawTab,
                   let tab = ManagerTab(rawValue: rawTab) {
                    self.store.selectedTab = tab
                }
                if self.store.selectedTab == .models {
                    self.modelStore.refreshStatus()
                    if autoDownload {
                        self.modelStore.startDownloadIfIdle()
                    }
                } else {
                    self.store.reloadAll()
                }
                self.window?.makeKeyAndOrderFront(nil)
                NSApp.activate(ignoringOtherApps: true)
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let tabObserver {
            DistributedNotificationCenter.default().removeObserver(tabObserver)
        }
    }

    private func parseInitialTab() -> ManagerTab? {
        let args = CommandLine.arguments
        if let idx = args.firstIndex(of: "--tab"), idx + 1 < args.count {
            return ManagerTab(rawValue: args[idx + 1])
        }
        if let envTab = ProcessInfo.processInfo.environment["MIXEDINPUT_MANAGER_TAB"] {
            return ManagerTab(rawValue: envTab)
        }
        return nil
    }

    private func shouldAutoDownloadOnLaunch() -> Bool {
        CommandLine.arguments.contains("--auto-download")
            || ProcessInfo.processInfo.environment["MIXEDINPUT_AUTO_DOWNLOAD"] == "1"
    }

    private func setupMainMenu() {
        let mainMenu = NSMenu()

        let appMenuItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "退出 MixedInput 管理中心", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let editMenuItem = NSMenuItem()
        let editMenu = NSMenu(title: "编辑")
        editMenu.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        editMenu.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "Z")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        let windowMenuItem = NSMenuItem()
        let windowMenu = NSMenu(title: "窗口")
        windowMenu.addItem(withTitle: "关闭", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
    }
}
