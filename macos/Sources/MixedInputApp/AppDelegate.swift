import AppKit
import ApplicationServices
import InputMethodKit
import MixedCore

@main
@objc(AppDelegate)
final class AppDelegate: NSObject, NSApplicationDelegate {
    private var server: IMKServer?

    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
            ?? "MixedInput_1_Connection"
        let bundleIdentifier = Bundle.main.bundleIdentifier
            ?? "io.mixedinput.inputmethod.MixedInput"
        server = IMKServer(name: connectionName, bundleIdentifier: bundleIdentifier)
        SharedRuntime.shared.bootstrap()
    }
}

/// Thin IMK shell runtime: owns ONLY UI/session/context state and a fault-tolerant XPC proxy
/// to `MixedInputEngine.xpc`. All heavy model loading, CoreML inference, SQLite UserMemory,
/// lexicon mmap, and workspace scanning are isolated in the out-of-process XPC service.
final class SharedRuntime: @unchecked Sendable {
    static let shared = SharedRuntime()

    let settings = SettingsStore.shared
    let contextProvider = ContextProvider(maxLength: 64)
    let frictionLogger = FrictionLogger(logURL: SettingsStore.frictionLogURL)
    let engineClient = EngineXPCClient()

    private let modeLock = NSLock()
    private var _inputMode: InputMode = .chineseMixed

    var engine: any InputEngine {
        engineClient
    }

    var inputMode: InputMode {
        get { modeLock.withLock { _inputMode } }
        set { modeLock.withLock { _inputMode = newValue } }
    }

    var formatter: MixedTextFormatter {
        MixedTextFormatter(settings: settings.formattingSettings)
    }

    private init() {}

    func bootstrap() {
        try? FileManager.default.createDirectory(
            at: SettingsStore.appSupportDirectory,
            withIntermediateDirectories: true
        )
        // Non-blocking warmup: IMKServer stays responsive immediately while launchd spawns MixedInputEngine.xpc.
        engineClient.warmUpAsync(settings: settings.snapshot)
    }

    func syncEngineSettings() {
        engineClient.updateSettings(settings.snapshot)
    }

    func reloadEngineAsync() {
        engineClient.reloadEngineAsync()
    }

    func refreshWorkspaceAsync() {
        engineClient.refreshWorkspaceAsync()
    }

    func recordCommittedWorkspaceText(_ text: String) {
        engineClient.recordCommittedWorkspaceTextAsync(text)
    }

    func openManagerApp(tab: String) {
        let helperBundleID = "io.mixedinput.inputmethod.MixedInputManager"
        if let running = NSRunningApplication.runningApplications(withBundleIdentifier: helperBundleID)
            .first(where: { !$0.isTerminated }) {
            running.activate(options: [.activateAllWindows])
            DistributedNotificationCenter.default().postNotificationName(
                Notification.Name("io.mixedinput.openManagerTab"),
                object: nil,
                userInfo: ["tab": tab],
                deliverImmediately: true
            )
            return
        }

        let helperURL = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Helpers/MixedInputManager.app", isDirectory: true)
        guard FileManager.default.fileExists(atPath: helperURL.path) else { return }

        let config = NSWorkspace.OpenConfiguration()
        config.activates = true
        config.arguments = ["--tab", tab]
        config.environment = ["MIXEDINPUT_MANAGER_TAB": tab]

        NSWorkspace.shared.openApplication(at: helperURL, configuration: config) { _, _ in }
    }

    func requestAccessibilityPermission() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
    }

    var isAccessibilityGranted: Bool {
        AXIsProcessTrusted()
    }
}
