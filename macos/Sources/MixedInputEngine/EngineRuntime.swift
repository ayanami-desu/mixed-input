import Foundation
import MixedCore
import os

/// Out-of-process decoding runtime hosted exclusively inside `MixedInputEngine.xpc`.
///
/// Isolates all heavy, crash-prone, and frequently iterated components (CoreML neural decoder & rescorer,
/// MmapLexicon, SQLite UserMemory, LexiconFallbackDecoder, WorkspaceHotwordService)
/// away from the thin `IMKServer` shell (`MixedInputApp`).
final class EngineRuntime: @unchecked Sendable {
    static let shared = EngineRuntime()

    private let logger = Logger(subsystem: "io.mixedinput.inputmethod.MixedInputEngine", category: "runtime")

    private let lifecycleQueue = DispatchQueue(label: "io.mixedinput.engine.lifecycle", qos: .userInitiated)
    private let workspaceQueue = DispatchQueue(label: "io.mixedinput.engine.workspace", qos: .utility)

    private let stateLock = NSLock()
    private var settings: AppSettingsSnapshot = SettingsStore.shared.snapshot
    private var activeEngine: (any InputEngine)?
    private var engineKind: String = "initializing"
    private var isBootstrapped: Bool = false

    private var scheme: ShuangpinScheme?
    private var lexicon: LexiconStore?
    private var mmapLexicon: MmapLexicon?
    private var userMemory: UserMemory?
    private var workspaceService: WorkspaceHotwordService?
    private var hotwordsWatcher: HotwordsFileWatcher?

    private var userMemoryObserver: NSObjectProtocol?
    private var reloadObserver: NSObjectProtocol?
    private var lastObservedWorkspaceTokens: Set<String> = []
    private let bootstrapGroup = DispatchGroup()

    private init() {
        bootstrapGroup.enter()
        lifecycleQueue.async { [weak self] in
            defer { self?.bootstrapGroup.leave() }
            self?.performInitialBootstrap()
        }
    }

    // MARK: - Bootstrap & Hot Reload

    private func performInitialBootstrap() {
        let t0 = DispatchTime.now().uptimeNanoseconds
        try? FileManager.default.createDirectory(
            at: SettingsStore.appSupportDirectory,
            withIntermediateDirectories: true
        )

        guard let schemeURL = Bundle.main.url(forResource: "xiaohe", withExtension: "json"),
              let loadedScheme = try? ShuangpinScheme.load(from: schemeURL) else {
            logger.error("Missing bundled xiaohe.json in MixedInputEngine.xpc")
            return
        }
        scheme = loadedScheme

        let lex = LexiconStore()
        lexicon = lex

        let mem = UserMemory(sqliteURL: SettingsStore.userDatabaseURL)
        let legacyDBURL = SettingsStore.lexiconDatabaseURL
        if FileManager.default.fileExists(atPath: legacyDBURL.path) {
            _ = mem.migrateFromLegacySQLite(legacyURL: legacyDBURL)
        }
        userMemory = mem

        loadExternalModelsLocked()
        reloadHotwordsLocked()

        workspaceService = WorkspaceHotwordService(scheme: loadedScheme)
        hotwordsWatcher = HotwordsFileWatcher(url: SettingsStore.userHotwordsURL) { [weak self] in
            self?.lifecycleQueue.async {
                self?.reloadHotwordsLocked()
                self?.invalidateFallbackCache()
            }
        }

        userMemoryObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name("io.mixedinput.userMemoryDidChange"),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            self?.lifecycleQueue.async {
                self?.userMemory?.reloadFromDB()
                self?.invalidateFallbackCache()
            }
        }

        reloadObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(MixedInputEngineXPC.reloadNotificationName),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            _ = self?.reloadEngineSync()
        }

        rebuildEngineLocked()
        stateLock.withLock { isBootstrapped = true }
        refreshWorkspaceAsync()

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
        let kind = stateLock.withLock { engineKind }
        logger.notice("MixedInputEngine bootstrapped (pid=\(getpid()), engine=\(kind, privacy: .public), ms=\(elapsedMs, format: .fixed(precision: 1)))")
    }

    private func loadExternalModelsLocked() {
        if let mapped = MmapLexicon(url: SettingsStore.lexiconBinaryURL) {
            mmapLexicon = mapped
            if let mem = userMemory {
                workspaceQueue.async {
                    mem.setPhoneticMap(mapped.buildSingleCharPhoneticMap())
                }
            }
        } else {
            mmapLexicon = nil
        }
    }

    private func reloadHotwordsLocked() {
        guard let lex = lexicon else { return }
        let userURL = SettingsStore.userHotwordsURL
        if FileManager.default.fileExists(atPath: userURL.path),
           let hotwords = try? UserHotwordsLoader.load(from: userURL) {
            lex.loadHotwords(hotwords)
        } else if let bundledHW = Bundle.main.url(forResource: "user_hotwords.example", withExtension: "yaml"),
                  let hotwords = try? UserHotwordsLoader.load(from: bundledHW) {
            lex.loadHotwords(hotwords)
        } else {
            lex.loadHotwords([])
        }
    }

    private func rebuildEngineLocked() {
        guard let scheme, let lexicon, let userMemory else { return }
        let snap = stateLock.withLock { settings }
        let formatter = MixedTextFormatter(settings: snap.formattingSettings)

        let neuralDir = SettingsStore.neuralModelsDirectoryURL
        let prefs = UserDefaults(suiteName: "io.mixedinput.preferences")
        let disableNeural = (prefs?.bool(forKey: "DisableNeuralEngine") ?? false)
            || UserDefaults.standard.bool(forKey: "DisableNeuralEngine")
        let hasNeuralDecoder = FileManager.default.fileExists(
            atPath: neuralDir.appendingPathComponent("decoder.mlmodelc").path
        )

        let fallbackEngine = LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            formatter: formatter,
            enableFuzzyTyping: snap.enableFuzzyTyping
        )

        let builtEngine: any InputEngine
        let kind: String
        if !disableNeural, hasNeuralDecoder,
           let neural = NeuralEngine(
               modelDirectory: neuralDir,
               fallback: fallbackEngine,
               userMemory: userMemory
           ) {
            builtEngine = neural
            kind = "neural"
        } else {
            builtEngine = fallbackEngine
            kind = "lexicon"
        }

        stateLock.withLock {
            activeEngine = builtEngine
            engineKind = kind
        }
    }

    private func invalidateFallbackCache() {
        let current = stateLock.withLock { activeEngine }
        ((current as? NeuralEngine)?.fallback ?? (current as? LexiconEngine))?.decoder.invalidateCache()
    }

    private func waitUntilReady(timeout: TimeInterval = 4.0) -> (any InputEngine)? {
        if let eng = stateLock.withLock({ activeEngine }) {
            return eng
        }
        _ = bootstrapGroup.wait(timeout: .now() + timeout)
        return stateLock.withLock { activeEngine }
    }

    // MARK: - Public Service API

    func status() -> EngineStatusResponse {
        _ = bootstrapGroup.wait(timeout: .now() + 4.0)
        return stateLock.withLock {
            EngineStatusResponse(
                pid: getpid(),
                protocolVersion: MixedInputEngineXPC.protocolVersion,
                engineKind: engineKind,
                isReady: isBootstrapped && activeEngine != nil
            )
        }
    }

    func decode(_ request: EngineDecodeRequest) -> EngineDecodeResponse {
        guard let engine = waitUntilReady(timeout: 2.0) else {
            return EngineDecodeResponse(candidates: EngineXPCClient.emergencyFallback(rawCode: request.rawCode))
        }

        let ctx: TypingContext
        if request.context.workspaceCollidingTokens.isEmpty,
           let colliding = workspaceService?.currentSnapshot().collidingTokens,
           !colliding.isEmpty {
            ctx = request.context.withWorkspaceColliding(colliding)
        } else {
            ctx = request.context
        }

        let candidates = engine.decode(
            rawCode: request.rawCode,
            context: ctx,
            limit: request.limit,
            includePrefixes: request.includePrefixes
        )
        return EngineDecodeResponse(candidates: candidates)
    }

    func recordSelection(_ req: EngineSelectionRequest) {
        waitUntilReady()?.recordSelection(rawCode: req.rawCode, selectedText: req.selectedText)
    }

    func revertSelection(_ req: EngineSelectionRequest) {
        waitUntilReady()?.revertSelection(rawCode: req.rawCode, selectedText: req.selectedText)
    }

    func forgetSelection(_ req: EngineSelectionRequest) {
        waitUntilReady()?.forgetSelection(rawCode: req.rawCode, selectedText: req.selectedText)
    }

    func recordSelectionWithFeedback(_ req: EngineFeedbackRequest) {
        waitUntilReady()?.recordSelectionWithFeedback(
            rawCode: req.rawCode,
            chosenText: req.chosenText,
            skippedTopTexts: req.skippedTopTexts,
            precedingText: req.precedingText,
            appPrior: req.appPrior
        )
    }

    func revertSelectionWithFeedback(_ req: EngineFeedbackRequest) {
        waitUntilReady()?.revertSelectionWithFeedback(
            rawCode: req.rawCode,
            chosenText: req.chosenText,
            skippedTopTexts: req.skippedTopTexts,
            precedingText: req.precedingText,
            appPrior: req.appPrior
        )
    }

    func observeTopicText(_ text: String) {
        waitUntilReady()?.observeTopicText(text)
    }

    func updateSettings(_ newSettings: AppSettingsSnapshot) {
        let changed: Bool = stateLock.withLock {
            let diff = (settings != newSettings)
            settings = newSettings
            return diff
        }
        guard changed else { return }
        lifecycleQueue.async { [weak self] in
            self?.rebuildEngineLocked()
        }
    }

    func reloadEngineSync() -> EngineStatusResponse {
        _ = bootstrapGroup.wait(timeout: .now() + 10.0)
        return lifecycleQueue.sync {
            let t0 = DispatchTime.now().uptimeNanoseconds
            userMemory?.reloadFromDB()
            loadExternalModelsLocked()
            reloadHotwordsLocked()
            rebuildEngineLocked()
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
            let kind = stateLock.withLock { engineKind }
            logger.notice("Hot-reloaded engine in-place (pid=\(getpid()), engine=\(kind, privacy: .public), ms=\(elapsedMs, format: .fixed(precision: 1)))")
            return stateLock.withLock {
                EngineStatusResponse(
                    pid: getpid(),
                    protocolVersion: MixedInputEngineXPC.protocolVersion,
                    engineKind: engineKind,
                    isReady: isBootstrapped && activeEngine != nil
                )
            }
        }
    }

    func refreshWorkspaceAsync() {
        workspaceQueue.async { [weak self] in
            guard let self else { return }
            _ = self.bootstrapGroup.wait(timeout: .now() + 4.0)
            guard let ws = self.workspaceService, let lex = self.lexicon else { return }
            let snap = ws.refreshFromEnvironment()
            lex.setWorkspaceSafeOverlay(snap.safeTokens)
            self.invalidateFallbackCache()

            let currentTokens = Set(snap.safeTokens.values).union(snap.collidingTokens)
            let newTokens = currentTokens.subtracting(self.lastObservedWorkspaceTokens)
            self.lastObservedWorkspaceTokens = currentTokens
            if !newTokens.isEmpty {
                self.stateLock.withLock { self.activeEngine }?.observeTopicText(newTokens.joined(separator: " "))
            }
        }
    }

    func recordCommittedWorkspaceTextAsync(_ text: String) {
        guard !text.isEmpty else { return }
        workspaceQueue.async { [weak self] in
            guard let self else { return }
            _ = self.bootstrapGroup.wait(timeout: .now() + 4.0)
            guard let ws = self.workspaceService, let lex = self.lexicon else { return }
            let snap = ws.ingestText(text)
            lex.setWorkspaceSafeOverlay(snap.safeTokens)
            self.stateLock.withLock { self.activeEngine }?.observeTopicText(text)
        }
    }
}
