import AppKit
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

extension Notification.Name {
    static let mixedInputEngineInterrupted = Notification.Name("io.mixedinput.local.engineInterrupted")
}

/// Ultra-thin IMK shell runtime: owns ONLY macOS-bound bridges (context probe, preferences,
/// UI window triggers) and a fault-tolerant XPC client to `MixedInputEngine.xpc`.
/// All composition state, key routing, formatting, learning, friction logging, and decoding
/// live out-of-process inside `MixedInputEngine.xpc` so they hot-update with zero IMK restarts.
final class SharedRuntime: @unchecked Sendable {
    static let shared = SharedRuntime()

    let settings = SettingsStore.shared
    let contextProvider = ContextProvider(maxLength: ContextProvider.defaultMaxPrecedingLength)
    let engineClient = EngineXPCClient()
    private var latencyActivity: NSObjectProtocol?
    private var appActivationObserver: NSObjectProtocol?

    private init() {}

    func bootstrap() {
        latencyActivity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
            reason: "Real-time IME input shell"
        )
        contextProvider.refreshFrontmostBundleID()
        appActivationObserver = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.didActivateApplicationNotification,
            object: nil,
            queue: nil
        ) { [weak self] notification in
            let app = notification.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
            self?.contextProvider.setCachedFrontmostBundleID(app?.bundleIdentifier)
        }
        try? FileManager.default.createDirectory(
            at: SettingsStore.appSupportDirectory,
            withIntermediateDirectories: true
        )
        engineClient.setInterruptionHandler {
            NotificationCenter.default.post(name: .mixedInputEngineInterrupted, object: nil)
            Task { @MainActor in
                CandidateWindowController.shared.hide()
            }
        }
        // Non-blocking warmup: IMKServer stays responsive immediately while launchd spawns MixedInputEngine.xpc.
        engineClient.warmUpAsync(settings: settings.snapshot)
        Task { @MainActor in
            CandidateWindowController.shared.prewarm()
        }
    }

    func syncEngineSettings() {
        engineClient.updateSettings(settings.snapshot)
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

        NSWorkspace.shared.openApplication(at: helperURL, configuration: config) { _, _ in }
    }
}
