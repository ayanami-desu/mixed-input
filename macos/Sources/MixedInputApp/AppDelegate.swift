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

/// Shared singleton holding the lexicon, Xiaohe scheme, ContextProvider, and InputEngine.
final class SharedRuntime: @unchecked Sendable {
    static let shared = SharedRuntime()

    let settings = SettingsStore.shared
    let contextProvider = ContextProvider(maxLength: 64)

    private(set) var lexicon: LexiconStore!
    private(set) var gramLM: RimeGramLM?
    private(set) var scheme: ShuangpinScheme!
    private(set) var workspaceService: WorkspaceHotwordService!
    private var hotwordsWatcher: HotwordsFileWatcher?
    private(set) var disambiguatorWeights: DisambiguatorWeights = .default
    private(set) var engine: (any InputEngine)!
    private let workspaceQueue = DispatchQueue(label: "io.mixedinput.workspace", qos: .utility)
    private let modeLock = NSLock()
    private var _inputMode: InputMode = .chineseMixed

    var inputMode: InputMode {
        get { modeLock.withLock { _inputMode } }
        set { modeLock.withLock { _inputMode = newValue } }
    }

    var formatter: MixedTextFormatter {
        MixedTextFormatter(settings: settings.formattingSettings)
    }

    private init() {}

    func bootstrap() {
        try? FileManager.default.createDirectory(at: SettingsStore.appSupportDirectory, withIntermediateDirectories: true)

        let schemeURL = Bundle.main.url(forResource: "xiaohe", withExtension: "json")
        if let schemeURL, let loaded = try? ShuangpinScheme.load(from: schemeURL) {
            scheme = loaded
        } else {
            fatalError("Missing bundled xiaohe.json configuration")
        }

        let dbURL = SettingsStore.lexiconDatabaseURL
        lexicon = LexiconStore(sqliteURL: FileManager.default.fileExists(atPath: dbURL.path) ? dbURL : nil)
        if let gramURL = SettingsStore.gramModelURL {
            gramLM = RimeGramLM(url: gramURL)
        }
        if let weightsURL = Bundle.main.url(forResource: "disambiguator_weights", withExtension: "json"),
           let loadedWeights = try? DisambiguatorWeights.load(from: weightsURL) {
            disambiguatorWeights = loadedWeights
        }
        workspaceService = WorkspaceHotwordService(scheme: scheme)
        reloadHotwords()
        hotwordsWatcher = HotwordsFileWatcher(url: SettingsStore.userHotwordsURL) { [weak self] in
            self?.reloadHotwords()
        }
        rebuildEngine()
        refreshWorkspaceAsync()
    }

    func rebuildEngine() {
        engine = MixedEngine(
            scheme: scheme,
            lexicon: lexicon,
            formatter: formatter,
            gramLM: gramLM,
            disambiguatorWeights: disambiguatorWeights
        )
    }

    /// Passively refresh clipboard + optional focused window title off the main input thread.
    func refreshWorkspaceAsync() {
        guard let ws = workspaceService, let lex = lexicon else { return }
        workspaceQueue.async {
            let snap = ws.refreshFromEnvironment()
            lex.setWorkspaceTier1Overlay(snap.tier1Tokens)
        }
    }

    func recordCommittedWorkspaceText(_ text: String) {
        guard let ws = workspaceService, let lex = lexicon else { return }
        workspaceQueue.async {
            let snap = ws.ingestText(text)
            lex.setWorkspaceTier1Overlay(snap.tier1Tokens)
        }
    }

    func currentWorkspaceTier2Tokens() -> Set<String> {
        workspaceService?.currentSnapshot().tier2Tokens ?? []
    }

    func reloadHotwords() {
        let userURL = SettingsStore.userHotwordsURL
        if FileManager.default.fileExists(atPath: userURL.path) {
            if let hotwords = try? UserHotwordsLoader.load(from: userURL) {
                lexicon.loadHotwords(hotwords)
            }
        } else if let bundledHW = Bundle.main.url(forResource: "user_hotwords.example", withExtension: "yaml"),
                  let hotwords = try? UserHotwordsLoader.load(from: bundledHW) {
            lexicon.loadHotwords(hotwords)
        } else {
            lexicon.loadHotwords([])
        }
    }

    func ensureHotwordsFileAndOpen() {
        let userURL = SettingsStore.userHotwordsURL
        let parentDir = userURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: userURL.path),
           let bundled = Bundle.main.url(forResource: "user_hotwords.example", withExtension: "yaml") {
            try? FileManager.default.copyItem(at: bundled, to: userURL)
        }
        NSWorkspace.shared.open(userURL)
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
