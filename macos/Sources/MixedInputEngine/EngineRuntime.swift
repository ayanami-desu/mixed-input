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
    private var loadedModelsPath: String?
    private var modelBundleDigest: String?
    private var isBootstrapped: Bool = false

    private var scheme: ShuangpinScheme?
    private var lexicon: LexiconStore?
    private var mmapLexicon: MmapLexicon?
    private var emojiLexicon: EmojiLexicon?
    private var userMemory: UserMemory?
    private var workspaceService: WorkspaceHotwordService?
    private var hotwordsWatcher: HotwordsFileWatcher?

    private var userMemoryObserver: NSObjectProtocol?
    private var reloadObserver: NSObjectProtocol?
    private var statusObserver: NSObjectProtocol?
    private var lastObservedWorkspaceTokens: Set<String> = []
    private let bootstrapGroup = DispatchGroup()
    private let frictionLogger = FrictionLogger(logURL: SettingsStore.frictionLogURL)
    private var sessionHost: InputSessionHost!

    private init() {
        let initialSettings = stateLock.withLock { settings }
        sessionHost = InputSessionHost(
            settings: initialSettings,
            engineProvider: { [weak self] in
                self?.waitUntilReady(timeout: 2.0)
            },
            emojiLexiconProvider: { [weak self] in
                self?.stateLock.withLock { self?.emojiLexicon }
            },
            workspaceCollidingProvider: { [weak self] in
                self?.workspaceService?.currentSnapshot().collidingTokens ?? []
            },
            onCommittedWorkspaceText: { [weak self] text in
                self?.recordCommittedWorkspaceTextAsync(text)
            },
            onRefreshWorkspace: { [weak self] in
                self?.refreshWorkspaceAsync()
            },
            frictionLogger: frictionLogger
        )
        bootstrapGroup.enter()
        lifecycleQueue.async { [weak self] in
            defer { self?.bootstrapGroup.leave() }
            self?.performInitialBootstrap()
        }
    }

    // MARK: - Bootstrap & Hot Reload

    private func performInitialBootstrap() {
        ensureInteractiveProcessPriority()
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
        userMemory = mem

        loadExternalModelsLocked()
        reloadHotwordsLocked()
        reloadEmojiLexiconLocked()

        workspaceService = WorkspaceHotwordService(scheme: loadedScheme)
        hotwordsWatcher = HotwordsFileWatcher(url: SettingsStore.userHotwordsURL) { [weak self] in
            guard let self else { return }
            self.lifecycleQueue.async { [weak self] in
                self?.reloadHotwordsLocked()
                self?.invalidateFallbackCache()
            }
        }

        userMemoryObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name("io.mixedinput.userMemoryDidChange"),
            object: nil,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.lifecycleQueue.async { [weak self] in
                self?.userMemory?.reloadFromDB()
                self?.invalidateFallbackCache()
            }
        }

        reloadObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(MixedInputEngineXPC.reloadNotificationName),
            object: nil,
            queue: nil
        ) { [weak self] note in
            guard let self else { return }
            let requestID = (note.object as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                let status = self.reloadEngineSync()
                guard let requestID, !requestID.isEmpty else { return }
                let reply = EngineReloadNotificationReply(requestID: requestID, status: status)
                if let data = try? JSONEncoder().encode(reply),
                   let payload = String(data: data, encoding: .utf8) {
                    DistributedNotificationCenter.default().postNotificationName(
                        Notification.Name(MixedInputEngineXPC.reloadResultNotificationName),
                        object: payload,
                        userInfo: nil,
                        deliverImmediately: true
                    )
                }
            }
        }

        statusObserver = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(MixedInputEngineXPC.statusNotificationName),
            object: nil,
            queue: nil
        ) { [weak self] note in
            guard let self else { return }
            let rawObject = (note.object as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !rawObject.isEmpty else { return }
            let runProbe = rawObject.hasSuffix(":probe")
            let requestID = runProbe ? String(rawObject.dropLast(":probe".count)) : rawObject
            guard !requestID.isEmpty else { return }
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                let status = self.status(runProbe: runProbe)
                let reply = EngineReloadNotificationReply(requestID: requestID, status: status)
                if let data = try? JSONEncoder().encode(reply),
                   let payload = String(data: data, encoding: .utf8) {
                    DistributedNotificationCenter.default().postNotificationName(
                        Notification.Name(MixedInputEngineXPC.statusResultNotificationName),
                        object: payload,
                        userInfo: nil,
                        deliverImmediately: true
                    )
                }
            }
        }

        // Progressive non-blocking bootstrap:
        // 1) Mount lightweight LexiconEngine immediately (<1 ms) so typing is never blocked even on a cold E5 compile.
        // 2) Upgrade to Stage-1 Neural Decoder (~1-2 s cold / ~0.1 s warm), then Stage-2 Rescorer in place on lifecycleQueue.
        let initialFallback = makeFallbackEngineLocked()
        stateLock.withLock {
            activeEngine = initialFallback
            engineKind = "lexicon"
            isBootstrapped = true
        }
        let fastMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
        logger.notice("MixedInputEngine fast-ready (pid=\(getpid()), engine=lexicon, ms=\(fastMs, format: .fixed(precision: 1)))")

        // Signal bootstrapGroup now via caller defer? Actually performInitialBootstrap returns right after
        // scheduling the neural upgrade on lifecycleQueue so waitUntilReady() returns immediately.
        lifecycleQueue.async { [weak self] in
            guard let self else { return }
            self.upgradeToNeuralProgressiveLocked(bootStartNs: t0)
            self.refreshWorkspaceAsync()
        }
    }

    private func makeFallbackEngineLocked() -> LexiconEngine? {
        guard let scheme, let lexicon, let userMemory else { return nil }
        let snap = stateLock.withLock { settings }
        let formatter = MixedTextFormatter(settings: snap.formattingSettings)
        return LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: userMemory,
            formatter: formatter,
            enableFuzzyTyping: snap.enableFuzzyTyping
        )
    }

    private func upgradeToNeuralProgressiveLocked(bootStartNs: UInt64) {
        guard let userMemory, let fallbackEngine = makeFallbackEngineLocked() else { return }
        let snap = stateLock.withLock { settings }
        let neuralDir = SettingsStore.neuralModelsDirectoryURL
        let prefs = UserDefaults(suiteName: "io.mixedinput.preferences")
        let disableNeural = (prefs?.bool(forKey: "DisableNeuralEngine") ?? false)
            || UserDefaults.standard.bool(forKey: "DisableNeuralEngine")
        let hasNeuralDecoder = FileManager.default.fileExists(
            atPath: neuralDir.appendingPathComponent("decoder.mlmodelc").path
        )
        guard !disableNeural, hasNeuralDecoder else {
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- bootStartNs) / 1_000_000.0
            logger.notice("MixedInputEngine bootstrapped (pid=\(getpid()), engine=lexicon, ms=\(elapsedMs, format: .fixed(precision: 1)))")
            return
        }

        // Stage 1: Load single-bucket neural decoder first so neural decoding goes live immediately.
        guard let stage1Engine = NeuralEngine(
            modelDirectory: neuralDir,
            fallback: fallbackEngine,
            userMemory: userMemory,
            enableSubEditBeam: snap.enableFuzzyTyping,
            loadRescorer: false
        ) else {
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- bootStartNs) / 1_000_000.0
            logger.notice("MixedInputEngine bootstrapped (pid=\(getpid()), engine=lexicon, ms=\(elapsedMs, format: .fixed(precision: 1)))")
            return
        }

        let resolvedNeuralURL = neuralDir.resolvingSymlinksInPath().standardizedFileURL
        let bundleDigest = ModelAssetManifest.bundleDigest12(in: resolvedNeuralURL)

        stateLock.withLock {
            activeEngine = stage1Engine
            engineKind = "neural"
            loadedModelsPath = resolvedNeuralURL.path
            modelBundleDigest = bundleDigest
        }
        sessionHost.invalidateCache()
        let stage1Ms = Double(DispatchTime.now().uptimeNanoseconds &- bootStartNs) / 1_000_000.0
        logger.notice("MixedInputEngine Stage-1 neural ready (pid=\(getpid()), buckets=\(stage1Engine.decoderBuckets.joined(separator: ","), privacy: .public), ms=\(stage1Ms, format: .fixed(precision: 1)))")

        // Stage 2: Load single-bucket pure-ANE rescorer and atomically attach it.
        let rescorerModelURL = neuralDir.appendingPathComponent("rescorer.mlmodelc")
        let rescorerEmbedURL = neuralDir.appendingPathComponent("rescorer_embed.bin")
        let rescorerTokenizerURL = neuralDir.appendingPathComponent("rescorer_tokenizer.json")
        if let rescorer = NeuralRescorer(
            modelURL: rescorerModelURL,
            tokenizerURL: rescorerTokenizerURL,
            embedURL: rescorerEmbedURL
        ) {
            let fullNeural = stage1Engine.attaching(rescorer: rescorer)
            stateLock.withLock {
                activeEngine = fullNeural
                engineKind = "neural"
                loadedModelsPath = resolvedNeuralURL.path
                modelBundleDigest = bundleDigest
            }
            sessionHost.invalidateCache()
            let activeBucketCount = fullNeural.decoderBuckets.count + fullNeural.rescorerBuckets.count
            pruneStaleE5BundleCachesAsync(activeBucketCount: activeBucketCount)
        } else {
            pruneStaleE5BundleCachesAsync(activeBucketCount: stage1Engine.decoderBuckets.count)
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- bootStartNs) / 1_000_000.0
        let kind = stateLock.withLock { engineKind }
        logger.notice("MixedInputEngine bootstrapped (pid=\(getpid()), engine=\(kind, privacy: .public), ms=\(elapsedMs, format: .fixed(precision: 1)))")
    }

    private func loadExternalModelsLocked() {
        if let mapped = MmapLexicon(url: SettingsStore.lexiconBinaryURL) {
            mmapLexicon = mapped
            let phoneticMap = mapped.buildSingleCharPhoneticMap()
            lexicon?.setPhoneticMap(phoneticMap)
            userMemory?.setPhoneticMap(phoneticMap)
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

    private func reloadEmojiLexiconLocked() {
        let userURL = SettingsStore.emojiMapURL
        let loaded: EmojiLexicon?
        if FileManager.default.fileExists(atPath: userURL.path),
           let custom = try? EmojiLexicon.load(from: userURL) {
            loaded = custom
        } else if let bundled = Bundle.main.url(forResource: "emoji_map", withExtension: "tsv"),
                  let standard = try? EmojiLexicon.load(from: bundled) {
            loaded = standard
        } else {
            loaded = nil
        }
        stateLock.withLock {
            emojiLexicon = loaded
        }
        if let loaded {
            logger.notice("Loaded emoji lexicon (\(loaded.count) entries)")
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
        let modelsPath: String?
        let bundleDigest: String?
        if !disableNeural, hasNeuralDecoder,
           let neural = NeuralEngine(
               modelDirectory: neuralDir,
               fallback: fallbackEngine,
               userMemory: userMemory,
               enableSubEditBeam: snap.enableFuzzyTyping
           ) {
            let resolvedURL = neuralDir.resolvingSymlinksInPath().standardizedFileURL
            builtEngine = neural
            kind = "neural"
            modelsPath = resolvedURL.path
            bundleDigest = ModelAssetManifest.bundleDigest12(in: resolvedURL)
        } else {
            builtEngine = fallbackEngine
            kind = "lexicon"
            modelsPath = nil
            bundleDigest = nil
        }

        stateLock.withLock {
            activeEngine = builtEngine
            engineKind = kind
            loadedModelsPath = modelsPath
            modelBundleDigest = bundleDigest
        }
        sessionHost.invalidateCache()
        if let neural = builtEngine as? NeuralEngine {
            let activeBucketCount = neural.decoderBuckets.count + neural.rescorerBuckets.count
            pruneStaleE5BundleCachesAsync(activeBucketCount: activeBucketCount)
        }
    }

    /// Reap superseded CoreML E5 bundle cache generations (e.g. after binary re-sign or model swap)
    /// while strictly preserving the active generation (`activeBucketCount * 2` newest entries).
    private func pruneStaleE5BundleCachesAsync(activeBucketCount: Int) {
        let keepCount = max(4, activeBucketCount * 2)
        workspaceQueue.async { [logger] in
            let fm = FileManager.default
            guard let bundleID = Bundle.main.bundleIdentifier, !bundleID.isEmpty,
                  let cachesDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first else {
                return
            }
            let e5Root = cachesDir
                .appendingPathComponent(bundleID, isDirectory: true)
                .appendingPathComponent("com.apple.e5rt.e5bundlecache", isDirectory: true)
            guard let osDirs = try? fm.contentsOfDirectory(
                at: e5Root,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else {
                return
            }
            var removedCount = 0
            for osDir in osDirs {
                guard (try? osDir.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                      let entries = try? fm.contentsOfDirectory(
                          at: osDir,
                          includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
                          options: [.skipsHiddenFiles]
                      ) else {
                    continue
                }
                let bundleDirs: [(url: URL, mtime: Date)] = entries.compactMap { url in
                    guard let vals = try? url.resourceValues(forKeys: [.isDirectoryKey, .contentModificationDateKey]),
                          vals.isDirectory == true,
                          let mtime = vals.contentModificationDate else {
                        return nil
                    }
                    return (url, mtime)
                }
                guard bundleDirs.count > keepCount else { continue }
                let sorted = bundleDirs.sorted { $0.mtime > $1.mtime }
                guard let newestMtime = sorted.first?.mtime else { continue }
                let staleCutoff = newestMtime.addingTimeInterval(-120.0)
                for stale in sorted.dropFirst(keepCount) where stale.mtime < staleCutoff {
                    if (try? fm.removeItem(at: stale.url)) != nil {
                        removedCount += 1
                    }
                }
            }
            if removedCount > 0 {
                logger.notice("Pruned \(removedCount) stale E5 bundle cache directories (kept newest \(keepCount))")
            }
        }
    }

    private func invalidateFallbackCache() {
        let current = stateLock.withLock { activeEngine }
        ((current as? NeuralEngine)?.fallback ?? (current as? LexiconEngine))?.decoder.invalidateCache()
        sessionHost.invalidateCache()
    }

    private func waitUntilReady(timeout: TimeInterval = 4.0) -> (any InputEngine)? {
        if let eng = stateLock.withLock({ activeEngine }) {
            return eng
        }
        _ = bootstrapGroup.wait(timeout: .now() + timeout)
        return stateLock.withLock { activeEngine }
    }

    // MARK: - Public Service API

    func status(runProbe: Bool = false) -> EngineStatusResponse {
        _ = bootstrapGroup.wait(timeout: .now() + 4.0)
        return buildStatusResponse(runProbe: runProbe)
    }

    private func buildStatusResponse(runProbe: Bool) -> EngineStatusResponse {
        let snap: (engine: (any InputEngine)?, kind: String, ready: Bool, modelsPath: String?, digest: String?) = stateLock.withLock {
            (activeEngine, engineKind, isBootstrapped && activeEngine != nil, loadedModelsPath, modelBundleDigest)
        }
        let hasRescorer: Bool? = (snap.engine as? NeuralEngine).map { $0.rescorer != nil }
        var probeResult: Bool? = nil
        if runProbe {
            if let engine = snap.engine {
                let probeHost = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
                let sid = "health-probe-\(UUID().uuidString)"
                var seq: UInt64 = 0
                for ch in "nihc" {
                    seq += 1
                    _ = probeHost.handleKeyEvent(ShellKeyEvent(
                        sessionID: sid,
                        generation: 1,
                        sequence: seq,
                        kind: .keyDown,
                        keyCode: 0,
                        characters: String(ch),
                        charactersIgnoringModifiers: String(ch)
                    ))
                }
                seq += 1
                let commitResp = probeHost.handleKeyEvent(ShellKeyEvent(
                    sessionID: sid,
                    generation: 1,
                    sequence: seq,
                    kind: .keyDown,
                    keyCode: 49,
                    characters: " ",
                    charactersIgnoringModifiers: " "
                ))
                probeResult = commitResp.consumed
                    && !commitResp.isComposing
                    && !(commitResp.commits.first?.text.isEmpty ?? true)
            } else {
                probeResult = false
            }
        }
        return EngineStatusResponse(
            pid: getpid(),
            protocolVersion: MixedInputEngineXPC.protocolVersion,
            engineKind: snap.kind,
            isReady: snap.ready,
            hasRescorer: hasRescorer,
            loadedModelsPath: snap.modelsPath,
            modelBundleDigest: snap.digest,
            probeOK: probeResult
        )
    }

    func handleKeyEvent(_ event: ShellKeyEvent) -> ShellActionResponse {
        sessionHost.handleKeyEvent(event)
    }

    func awaitCandidatesAsync(
        _ request: AwaitCandidatesRequest,
        completion: @escaping @Sendable (ShellActionResponse) -> Void
    ) {
        sessionHost.awaitCandidatesAsync(request, completion: completion)
    }

    func handleSessionCommand(_ request: SessionCommandRequest) -> ShellActionResponse {
        sessionHost.handleSessionCommand(request)
    }

    func notifySessionLifecycle(_ notification: SessionLifecycleNotification) {
        sessionHost.notifyLifecycle(notification)
    }

    func updateSettings(_ newSettings: AppSettingsSnapshot) {
        let (changed, needsEngineRebuild): (Bool, Bool) = stateLock.withLock {
            let old = settings
            let diff = (old != newSettings)
            let rebuild = old.enablePanguSpacing != newSettings.enablePanguSpacing
                || old.enableSmartAutoSpace != newSettings.enableSmartAutoSpace
                || old.enableContextPunctuation != newSettings.enableContextPunctuation
                || old.enableFuzzyTyping != newSettings.enableFuzzyTyping
            settings = newSettings
            return (diff, rebuild)
        }
        guard changed else { return }
        sessionHost.updateSettings(newSettings)
        if needsEngineRebuild {
            lifecycleQueue.async { [weak self] in
                self?.rebuildEngineLocked()
            }
        }
    }

    func reloadEngineSync() -> EngineStatusResponse {
        _ = bootstrapGroup.wait(timeout: .now() + 10.0)
        return lifecycleQueue.sync {
            let t0 = DispatchTime.now().uptimeNanoseconds
            userMemory?.reloadFromDB()
            loadExternalModelsLocked()
            reloadHotwordsLocked()
            reloadEmojiLexiconLocked()
            rebuildEngineLocked()
            sessionHost.invalidateCache()
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
            let kind = stateLock.withLock { engineKind }
            logger.notice("Hot-reloaded engine in-place (pid=\(getpid()), engine=\(kind, privacy: .public), ms=\(elapsedMs, format: .fixed(precision: 1)))")
            return buildStatusResponse(runProbe: true)
        }
    }

    private func refreshWorkspaceAsync() {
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

    private func recordCommittedWorkspaceTextAsync(_ text: String) {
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
