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
    let frictionLogger = FrictionLogger(logURL: SettingsStore.frictionLogURL)

    private(set) var lexicon: LexiconStore!
    private(set) var mmapLexicon: MmapLexicon?
    private(set) var userMemory: UserMemory!
    private(set) var gramLM: RimeGramLM?
    private(set) var charGramLM: RimeGramLM?
    private(set) var neuralLM: CoreMLNeuralLM?
    private(set) var scheme: ShuangpinScheme!
    private(set) var workspaceService: WorkspaceHotwordService!
    private var hotwordsWatcher: HotwordsFileWatcher?
    private var userMemoryObserver: NSObjectProtocol?
    private(set) var latticeWeights: LogLinearLatticeWeights = .default
    private(set) var classLM: CrossLingualClassLM = .default
    private(set) var rerankerModel: RerankerModel = .default
    private(set) var engine: (any InputEngine)!
    private let workspaceQueue = DispatchQueue(label: "io.mixedinput.workspace", qos: .utility)
    private var lastObservedWorkspaceTokens: Set<String> = []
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

        lexicon = LexiconStore()
        let mem = UserMemory(sqliteURL: SettingsStore.userDatabaseURL)
        let legacyDBURL = SettingsStore.lexiconDatabaseURL
        if FileManager.default.fileExists(atPath: legacyDBURL.path) {
            _ = mem.migrateFromLegacySQLite(legacyURL: legacyDBURL)
        }
        userMemory = mem
        if let mapped = MmapLexicon(url: SettingsStore.lexiconBinaryURL) {
            mmapLexicon = mapped
            workspaceQueue.async {
                mem.setPhoneticMap(mapped.buildSingleCharPhoneticMap())
            }
        } else {
            mmapLexicon = nil
        }
        if let gramURL = SettingsStore.gramModelURL {
            gramLM = RimeGramLM(url: gramURL)
        }
        if let charGramURL = SettingsStore.charGramModelURL {
            charGramLM = RimeGramLM(url: charGramURL)
        }
        if let neuralURL = SettingsStore.neuralLMModelURL,
           let neuralTokURL = SettingsStore.neuralLMTokenizerURL {
            neuralLM = CoreMLNeuralLM(modelURL: neuralURL, tokenizerURL: neuralTokURL)
        }
        if let latticeURL = Bundle.main.url(forResource: "lattice_weights", withExtension: "json"),
           let loadedLattice = try? LogLinearLatticeWeights.load(from: latticeURL) {
            latticeWeights = loadedLattice
        }
        if let classLMURL = Bundle.main.url(forResource: "class_lm", withExtension: "json"),
           let loadedClassLM = try? CrossLingualClassLM.load(from: classLMURL) {
            classLM = loadedClassLM
        }
        if let rerankerURL = Bundle.main.url(forResource: "reranker_weights", withExtension: "json"),
           let loadedReranker = try? RerankerModel.load(from: rerankerURL) {
            rerankerModel = loadedReranker
        }
        workspaceService = WorkspaceHotwordService(scheme: scheme)
        reloadHotwords()
        hotwordsWatcher = HotwordsFileWatcher(url: SettingsStore.userHotwordsURL) { [weak self] in
            self?.reloadHotwords()
        }
        userMemoryObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name("io.mixedinput.userMemoryDidChange"),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.reloadUserMemoryFromDisk()
        }
        rebuildEngine()
        refreshWorkspaceAsync()
    }

    func reloadUserMemoryFromDisk() {
        userMemory?.reloadFromDB()
        (engine as? MixedEngine)?.decoder.invalidateCache()
    }

    func rebuildEngine() {
        engine = MixedEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            formatter: formatter,
            gramLM: gramLM,
            charGramLM: charGramLM,
            charGramWeight: charGramLM != nil ? 0.30 : 0.0,
            latticeWeights: latticeWeights,
            classLM: classLM,
            rerankerModel: rerankerModel,
            neuralLM: neuralLM,
            neuralLMWeight: neuralLM != nil ? 1.00 : 0.0,
            enableFuzzyTyping: settings.enableFuzzyTyping
        )
    }

    /// Passively refresh clipboard + optional focused window title off the main input thread.
    func refreshWorkspaceAsync() {
        guard let ws = workspaceService, let lex = lexicon else { return }
        workspaceQueue.async { [weak self] in
            let snap = ws.refreshFromEnvironment()
            lex.setWorkspaceTier1Overlay(snap.tier1Tokens)
            guard let self else { return }
            (self.engine as? MixedEngine)?.decoder.invalidateCache()
            let currentTokens = Set(snap.tier1Tokens.values).union(snap.tier2Tokens)
            let newTokens = currentTokens.subtracting(self.lastObservedWorkspaceTokens)
            self.lastObservedWorkspaceTokens = currentTokens
            if !newTokens.isEmpty {
                self.engine?.observeTopicText(newTokens.joined(separator: " "))
            }
        }
    }

    func recordCommittedWorkspaceText(_ text: String) {
        guard let ws = workspaceService, let lex = lexicon else { return }
        workspaceQueue.async { [weak self] in
            let snap = ws.ingestText(text)
            lex.setWorkspaceTier1Overlay(snap.tier1Tokens)
            self?.engine?.observeTopicText(text)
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
        (engine as? MixedEngine)?.decoder.invalidateCache()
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
