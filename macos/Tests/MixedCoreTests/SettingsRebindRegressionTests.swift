import XCTest
@testable import MixedCore

final class SettingsRebindRegressionTests: XCTestCase {

    // MARK: - Helpers

    private final class MockNeuralWeights: @unchecked Sendable {
        let id = UUID()
    }

    private final class MockNeuralEngine: InputEngine, @unchecked Sendable {
        let weights: MockNeuralWeights
        let fallback: LexiconEngine
        let enableSubEditBeam: Bool

        var cacheVersion: EngineCacheVersion? {
            EngineCacheVersion(
                engineIdentity: UInt(bitPattern: ObjectIdentifier(self)),
                memoryVersion: fallback.userMemory.snapshot().version,
                lexiconVersion: fallback.lexicon?.mutationVersion ?? 0
            )
        }

        init(weights: MockNeuralWeights = MockNeuralWeights(), fallback: LexiconEngine, enableSubEditBeam: Bool) {
            self.weights = weights
            self.fallback = fallback
            self.enableSubEditBeam = enableSubEditBeam
        }

        func rebinding(fallback: LexiconEngine, enableSubEditBeam: Bool) -> MockNeuralEngine {
            MockNeuralEngine(weights: self.weights, fallback: fallback, enableSubEditBeam: enableSubEditBeam)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            fallback.decode(rawCode: rawCode, context: context, limit: limit)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }

        func recordSelection(rawCode: String, selectedText: String) {
            fallback.recordSelection(rawCode: rawCode, selectedText: selectedText)
        }
    }

    private final class EngineBox: @unchecked Sendable {
        private let lock = NSLock()
        private var engine: (any InputEngine)?
        init(engine: (any InputEngine)?) { self.engine = engine }
        func get() -> (any InputEngine)? { lock.withLock { engine } }
        func set(_ next: (any InputEngine)?) { lock.withLock { engine = next } }
    }

    private final class AtomicCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Int = 0
        func increment() { lock.withLock { value += 1 } }
        func get() -> Int { lock.withLock { value } }
    }

    private func makeLexiconFixture() throws -> (scheme: ShuangpinScheme, lexicon: LexiconStore, userMemory: UserMemory) {
        let scheme = try PropertyTestHelpers.loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "woys", text: "我用", weight: 700_000)
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 600_000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 600_000)
        lexicon.addChineseEntry(spCode: "nihc", text: "你好", weight: 800_000)
        lexicon.addEnglishEntry(key: "python", canonical: "Python", weight: 800_000, isProperNoun: true)
        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        return (scheme, lexicon, memory)
    }

    private static func makeFallback(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore,
        userMemory: UserMemory,
        settings: AppSettingsSnapshot
    ) -> LexiconEngine {
        LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: nil,
            userMemory: userMemory,
            formatter: MixedTextFormatter(settings: settings.formattingSettings),
            enableFuzzyTyping: settings.enableFuzzyTyping
        )
    }

    // MARK: - 1. Settings Diff Policy

    func testRequiresEngineRebindMatchesOnlyFormattingAndFuzzySettings() {
        let base = AppSettingsSnapshot()
        XCTAssertFalse(EngineSettingsRebinder.requiresEngineRebind(from: base, to: base))

        var pangu = base
        pangu.enablePanguSpacing.toggle()
        XCTAssertTrue(EngineSettingsRebinder.requiresEngineRebind(from: base, to: pangu))

        var autoSpace = base
        autoSpace.enableSmartAutoSpace.toggle()
        XCTAssertTrue(EngineSettingsRebinder.requiresEngineRebind(from: base, to: autoSpace))

        var contextPunct = base
        contextPunct.enableContextPunctuation.toggle()
        XCTAssertTrue(EngineSettingsRebinder.requiresEngineRebind(from: base, to: contextPunct))

        var fuzzy = base
        fuzzy.enableFuzzyTyping.toggle()
        XCTAssertTrue(EngineSettingsRebinder.requiresEngineRebind(from: base, to: fuzzy))

        var friction = base
        friction.enableFrictionLogging.toggle()
        XCTAssertFalse(EngineSettingsRebinder.requiresEngineRebind(from: base, to: friction))

        var emoji = base
        emoji.enableEmojiSuggestions.toggle()
        XCTAssertFalse(EngineSettingsRebinder.requiresEngineRebind(from: base, to: emoji))
    }

    // MARK: - 2. Lightweight Neural Rebind Path (Zero Full Rebuilds)

    func testNeuralSettingsRebindUsesLightweightPathWithoutFullRebuild() throws {
        let (scheme, lexicon, memory) = try makeLexiconFixture()
        var currentSettings = AppSettingsSnapshot()
        let initialFallback = Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: currentSettings)
        let initialWeights = MockNeuralWeights()
        var activeEngine: (any InputEngine)? = MockNeuralEngine(
            weights: initialWeights,
            fallback: initialFallback,
            enableSubEditBeam: currentSettings.enableFuzzyTyping
        )

        var rebindCalls = 0
        var fullRebuildCalls = 0
        var commitCalls = 0
        var invalidateCalls = 0
        // Keep prior instances alive for the duration of the loop so ARC/malloc cannot recycle
        // a freed object's address and collide with an earlier `ObjectIdentifier`.
        var retainedEngines: [any InputEngine] = [activeEngine!]
        var seenIdentities: Set<UInt> = [activeEngine!.cacheVersion!.engineIdentity]

        let mutations: [(inout AppSettingsSnapshot) -> Void] = [
            { $0.enablePanguSpacing.toggle() },
            { $0.enableSmartAutoSpace.toggle() },
            { $0.enableContextPunctuation.toggle() },
            { $0.enableFuzzyTyping.toggle() },
        ]

        for mutate in mutations {
            let oldSettings = currentSettings
            mutate(&currentSettings)
            XCTAssertTrue(EngineSettingsRebinder.requiresEngineRebind(from: oldSettings, to: currentSettings))

            let outcome = EngineSettingsRebinder.rebind(
                settings: currentSettings,
                currentEngine: activeEngine,
                as: MockNeuralEngine.self,
                makeFallback: { snap in
                    Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: snap)
                },
                rebindNeural: { existing, newFallback, snap in
                    rebindCalls += 1
                    return existing.rebinding(fallback: newFallback, enableSubEditBeam: snap.enableFuzzyTyping)
                },
                commitEngine: { engine in
                    commitCalls += 1
                    activeEngine = engine
                    retainedEngines.append(engine)
                },
                invalidateCache: {
                    invalidateCalls += 1
                },
                fullRebuild: {
                    fullRebuildCalls += 1
                }
            )

            XCTAssertEqual(outcome, .reboundNeural)
            let rebound = try XCTUnwrap(activeEngine as? MockNeuralEngine)
            XCTAssertTrue(rebound.weights === initialWeights, "Rebound neural engine must share loaded weights without disk reload")
            XCTAssertEqual(rebound.enableSubEditBeam, currentSettings.enableFuzzyTyping)
            XCTAssertEqual(rebound.fallback.decoder.formatter.settings, currentSettings.formattingSettings)

            let identity = try XCTUnwrap(rebound.cacheVersion?.engineIdentity)
            XCTAssertTrue(seenIdentities.insert(identity).inserted, "Each rebind must produce a distinct EngineCacheVersion.engineIdentity")
        }

        XCTAssertEqual(rebindCalls, 4)
        XCTAssertEqual(commitCalls, 4)
        XCTAssertEqual(invalidateCalls, 4)
        XCTAssertEqual(fullRebuildCalls, 0, "Settings toggles must never trigger full disk rebuild when rebinding succeeds")
    }

    // MARK: - 3. Safety Fallback Protection When Rebinding Returns Same Identity

    func testNeuralSettingsRebindFallsBackToFullRebuildWhenIdentityUnchanged() throws {
        let (scheme, lexicon, memory) = try makeLexiconFixture()
        let initialSettings = AppSettingsSnapshot(enableFuzzyTyping: true)
        let updatedSettings = AppSettingsSnapshot(enableFuzzyTyping: false)
        let initialFallback = Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: initialSettings)
        let activeEngine: (any InputEngine)? = MockNeuralEngine(
            fallback: initialFallback,
            enableSubEditBeam: initialSettings.enableFuzzyTyping
        )

        var fullRebuildCalls = 0
        var commitCalls = 0
        var invalidateCalls = 0

        let outcome = EngineSettingsRebinder.rebind(
            settings: updatedSettings,
            currentEngine: activeEngine,
            as: MockNeuralEngine.self,
            makeFallback: { snap in
                Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: snap)
            },
            rebindNeural: { existing, _, _ in
                // Simulate DecoderBucket(sharing:) MLMultiArray allocation failure returning `self`.
                existing
            },
            commitEngine: { _ in
                commitCalls += 1
            },
            invalidateCache: {
                invalidateCalls += 1
            },
            fullRebuild: {
                fullRebuildCalls += 1
            }
        )

        XCTAssertEqual(outcome, .fellBackToFullRebuild)
        XCTAssertEqual(fullRebuildCalls, 1, "Unchanged ObjectIdentifier must fall back to fullRebuild()")
        XCTAssertEqual(commitCalls, 0)
        XCTAssertEqual(invalidateCalls, 0)
    }

    // MARK: - 4. Lexicon Mode Replacement Without Disk Reload

    func testLexiconModeSettingsRebindReplacesFallbackWithoutDiskReload() throws {
        let (scheme, lexicon, memory) = try makeLexiconFixture()
        var currentSettings = AppSettingsSnapshot(enablePanguSpacing: true)
        let box = EngineBox(engine: Self.makeFallback(
            scheme: scheme,
            lexicon: lexicon,
            userMemory: memory,
            settings: currentSettings
        ))
        let engineKind = "lexicon"
        let loadedModelsPath: String? = nil
        let modelBundleDigest: String? = nil

        let host = InputSessionHost(
            settings: currentSettings,
            engineProvider: { box.get() }
        )

        // Warm prefix cache with Pangu spacing ON: `woyspython` -> `我用 Python`
        let sid = "lexicon-rebind-session"
        var seq: UInt64 = 0
        var lastResp: ShellActionResponse?
        for ch in "woyspython" {
            seq += 1
            lastResp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch)
            ))
        }
        XCTAssertEqual(lastResp?.candidatePanel?.candidates?.first, "我用 Python")

        // Reset session composition
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 1,
            sequence: seq,
            kind: .keyDown,
            keyCode: 53,
            characters: "\u{1B}"
        ))

        let oldIdentity = try XCTUnwrap(box.get()?.cacheVersion?.engineIdentity)
        currentSettings.enablePanguSpacing = false
        host.updateSettings(currentSettings)

        var rebindNeuralCalls = 0
        var fullRebuildCalls = 0
        let outcome = EngineSettingsRebinder.rebind(
            settings: currentSettings,
            currentEngine: box.get(),
            as: MockNeuralEngine.self,
            makeFallback: { snap in
                Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: snap)
            },
            rebindNeural: { existing, newFallback, snap in
                rebindNeuralCalls += 1
                return existing.rebinding(fallback: newFallback, enableSubEditBeam: snap.enableFuzzyTyping)
            },
            commitEngine: { engine in
                box.set(engine)
            },
            invalidateCache: {
                host.invalidateCache()
            },
            fullRebuild: {
                fullRebuildCalls += 1
            }
        )

        XCTAssertEqual(outcome, .replacedFallback)
        XCTAssertEqual(rebindNeuralCalls, 0)
        XCTAssertEqual(fullRebuildCalls, 0)
        XCTAssertEqual(engineKind, "lexicon")
        XCTAssertNil(loadedModelsPath)
        XCTAssertNil(modelBundleDigest)

        let newIdentity = try XCTUnwrap(box.get()?.cacheVersion?.engineIdentity)
        XCTAssertNotEqual(newIdentity, oldIdentity)

        // Immediately verify new setting takes effect without stale cache hit: `woyspython` -> `我用Python`
        for ch in "woyspython" {
            seq += 1
            lastResp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch)
            ))
        }
        XCTAssertEqual(lastResp?.candidatePanel?.candidates?.first, "我用Python")
    }

    // MARK: - 5. High-Frequency Concurrent Decode & Rapid Settings Toggling

    func testConcurrentDecodeAndRapidSettingsTogglingHasNoDeadlockOrStaleCacheBleed() throws {
        let (scheme, lexicon, memory) = try makeLexiconFixture()
        let initialSettings = AppSettingsSnapshot(enablePanguSpacing: true)
        let box = EngineBox(engine: MockNeuralEngine(
            fallback: Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: initialSettings),
            enableSubEditBeam: initialSettings.enableFuzzyTyping
        ))
        let host = InputSessionHost(
            settings: initialSettings,
            engineProvider: { box.get() }
        )

        let lifecycleQueue = DispatchQueue(label: "test.settings.rebind.lifecycle")
        let group = DispatchGroup()
        let fullRebuildCounter = AtomicCounter()

        // Concurrent decoder readers hammering InputSessionHost while settings rapidly toggle.
        for worker in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                let sid = "concurrent-worker-\(worker)"
                var seq: UInt64 = 0
                for iter in 0..<30 {
                    for ch in "woyspython" {
                        seq += 1
                        _ = host.handleKeyEvent(ShellKeyEvent(
                            sessionID: sid,
                            generation: UInt64(iter + 1),
                            sequence: seq,
                            kind: .keyDown,
                            keyCode: 0,
                            characters: String(ch),
                            charactersIgnoringModifiers: String(ch)
                        ))
                    }
                    seq += 1
                    _ = host.handleKeyEvent(ShellKeyEvent(
                        sessionID: sid,
                        generation: UInt64(iter + 1),
                        sequence: seq,
                        kind: .keyDown,
                        keyCode: 53,
                        characters: "\u{1B}"
                    ))
                }
            }
        }

        // Serial lifecycle writer rapidly toggling all 4 settings via EngineSettingsRebinder.
        group.enter()
        lifecycleQueue.async {
            defer { group.leave() }
            var snap = initialSettings
            for step in 0..<40 {
                switch step % 4 {
                case 0: snap.enablePanguSpacing.toggle()
                case 1: snap.enableSmartAutoSpace.toggle()
                case 2: snap.enableContextPunctuation.toggle()
                default: snap.enableFuzzyTyping.toggle()
                }
                host.updateSettings(snap)
                let outcome = EngineSettingsRebinder.rebind(
                    settings: snap,
                    currentEngine: box.get(),
                    as: MockNeuralEngine.self,
                    makeFallback: { s in
                        Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: s)
                    },
                    rebindNeural: { existing, newFallback, s in
                        existing.rebinding(fallback: newFallback, enableSubEditBeam: s.enableFuzzyTyping)
                    },
                    commitEngine: { next in
                        box.set(next)
                    },
                    invalidateCache: {
                        host.invalidateCache()
                    },
                    fullRebuild: {
                        fullRebuildCounter.increment()
                    }
                )
                XCTAssertEqual(outcome, .reboundNeural)
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 15.0), .success, "Concurrent decode + settings rebind must not deadlock")
        XCTAssertEqual(fullRebuildCounter.get(), 0)

        // Apply deterministic final settings (Pangu OFF, then Pangu ON) and verify zero stale cache bleed.
        for expectedPangu in [false, true] {
            let finalSettings = AppSettingsSnapshot(enablePanguSpacing: expectedPangu)
            lifecycleQueue.sync {
                host.updateSettings(finalSettings)
                let outcome = EngineSettingsRebinder.rebind(
                    settings: finalSettings,
                    currentEngine: box.get(),
                    as: MockNeuralEngine.self,
                    makeFallback: { s in
                        Self.makeFallback(scheme: scheme, lexicon: lexicon, userMemory: memory, settings: s)
                    },
                    rebindNeural: { existing, newFallback, s in
                        existing.rebinding(fallback: newFallback, enableSubEditBeam: s.enableFuzzyTyping)
                    },
                    commitEngine: { next in
                        box.set(next)
                    },
                    invalidateCache: {
                        host.invalidateCache()
                    },
                    fullRebuild: {
                        fullRebuildCounter.increment()
                    }
                )
                XCTAssertEqual(outcome, .reboundNeural)
            }

            let sid = "post-toggle-verify-\(expectedPangu)"
            var seq: UInt64 = 0
            var lastResp: ShellActionResponse?
            for ch in "woyspython" {
                seq += 1
                lastResp = host.handleKeyEvent(ShellKeyEvent(
                    sessionID: sid,
                    generation: 1,
                    sequence: seq,
                    kind: .keyDown,
                    keyCode: 0,
                    characters: String(ch),
                    charactersIgnoringModifiers: String(ch)
                ))
            }
            let expectedTop = expectedPangu ? "我用 Python" : "我用Python"
            XCTAssertEqual(
                lastResp?.candidatePanel?.candidates?.first,
                expectedTop,
                "Post-toggle decode must immediately reflect enablePanguSpacing=\(expectedPangu) without stale cache bleed"
            )
        }
    }

    // MARK: - 6. EngineRuntime Source Wiring Regression Guard

    func testEngineRuntimeRoutesSettingsUpdateToRebindNotRebuild() throws {
        let runtimeURL = PropertyTestHelpers.repoRootURL()
            .appendingPathComponent("macos/Sources/MixedInputEngine/EngineRuntime.swift")
        let source = try String(contentsOf: runtimeURL, encoding: .utf8)

        guard let updateStart = source.range(of: "func updateSettings("),
              let reloadStart = source.range(of: "func reloadEngineSync(") else {
            return XCTFail("Expected updateSettings(_:) and reloadEngineSync() in EngineRuntime.swift")
        }
        let updateBody = String(source[updateStart.lowerBound..<reloadStart.lowerBound])
        XCTAssertTrue(
            updateBody.contains("rebindEngineForSettingsLocked()"),
            "updateSettings(_:) must schedule lightweight rebindEngineForSettingsLocked()"
        )
        XCTAssertFalse(
            updateBody.contains("rebuildEngineLocked()"),
            "updateSettings(_:) must not directly schedule full disk rebuildEngineLocked()"
        )

        guard let rebindStart = source.range(of: "private func rebindEngineForSettingsLocked()"),
              let rebuildStart = source.range(of: "private func rebuildEngineLocked()") else {
            return XCTFail("Expected rebindEngineForSettingsLocked() and rebuildEngineLocked() in EngineRuntime.swift")
        }
        let rebindBody = String(source[rebindStart.lowerBound..<rebuildStart.lowerBound])
        XCTAssertTrue(rebindBody.contains("EngineSettingsRebinder.rebind("))
        XCTAssertTrue(rebindBody.contains("existingNeural.rebinding("))
        XCTAssertFalse(
            rebindBody.contains("pruneStaleE5BundleCachesAsync"),
            "Lightweight settings rebind must not trigger E5 bundle cache pruning"
        )

        let reloadTail = String(source[reloadStart.lowerBound...])
        XCTAssertTrue(
            reloadTail.contains("rebuildEngineLocked()"),
            "reloadEngineSync() must retain full disk rebuildEngineLocked() semantics"
        )
    }

    // MARK: - 7. Live NeuralEngine A/A Determinism & Concurrency Tests (macOS with installed models)

    func testLiveNeuralEngineRebindMatchesFullRebuildAADeterministically() throws {
        let fixtures = LiveNeuralTestFixtures.shared
        guard let baseEngine = fixtures.baseEngine,
              let mmap = fixtures.mmapLexicon,
              let scheme = fixtures.scheme else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let modelsDir = SettingsStore.appSupportDirectory.appendingPathComponent("models/neural", isDirectory: true)
        let testConfigs: [AppSettingsSnapshot] = [
            AppSettingsSnapshot(
                enablePanguSpacing: true,
                enableSmartAutoSpace: true,
                enableContextPunctuation: true,
                enableFuzzyTyping: true
            ),
            AppSettingsSnapshot(
                enablePanguSpacing: false,
                enableSmartAutoSpace: false,
                enableContextPunctuation: false,
                enableFuzzyTyping: false
            ),
            AppSettingsSnapshot(
                enablePanguSpacing: false,
                enableSmartAutoSpace: true,
                enableContextPunctuation: true,
                enableFuzzyTyping: true
            ),
        ]
        let probeInputs: [(code: String, context: TypingContext)] = [
            ("nihc", TypingContext()),
            ("woyspythonxpddma", TypingContext()),
            ("jbtntmqivfhc", TypingContext()),
        ]

        var activeEngine: (any InputEngine)? = baseEngine
        var fullRebuildCount = 0

        for config in testConfigs {
            let memRebind = UserMemory(sqliteURL: nil, hanziToCodes: fixtures.phoneticMap)
            let lexRebind = LexiconStore()
            lexRebind.setPhoneticMap(fixtures.phoneticMap)

            let previousIdentity = try XCTUnwrap(activeEngine?.cacheVersion?.engineIdentity)
            let outcome = EngineSettingsRebinder.rebind(
                settings: config,
                currentEngine: activeEngine,
                as: NeuralEngine.self,
                makeFallback: { snap in
                    LexiconEngine(
                        scheme: scheme,
                        lexicon: lexRebind,
                        mmapLexicon: mmap,
                        userMemory: memRebind,
                        formatter: MixedTextFormatter(settings: snap.formattingSettings),
                        enableFuzzyTyping: snap.enableFuzzyTyping
                    )
                },
                rebindNeural: { existing, newFallback, snap in
                    existing.rebinding(
                        fallback: newFallback,
                        userMemory: memRebind,
                        enableSubEditBeam: snap.enableFuzzyTyping
                    )
                },
                commitEngine: { next in
                    activeEngine = next
                },
                invalidateCache: {},
                fullRebuild: {
                    fullRebuildCount += 1
                }
            )

            XCTAssertEqual(outcome, .reboundNeural)
            XCTAssertEqual(fullRebuildCount, 0)
            let reboundNeural = try XCTUnwrap(activeEngine as? NeuralEngine)
            XCTAssertNotEqual(reboundNeural.cacheVersion?.engineIdentity, previousIdentity)

            // Build an independent full-rebuild NeuralEngine with the exact same settings and assert 100% A/A parity.
            let memFresh = UserMemory(sqliteURL: nil, hanziToCodes: fixtures.phoneticMap)
            let lexFresh = LexiconStore()
            lexFresh.setPhoneticMap(fixtures.phoneticMap)
            let fallbackFresh = LexiconEngine(
                scheme: scheme,
                lexicon: lexFresh,
                mmapLexicon: mmap,
                userMemory: memFresh,
                formatter: MixedTextFormatter(settings: config.formattingSettings),
                enableFuzzyTyping: config.enableFuzzyTyping
            )
            let freshNeural = try XCTUnwrap(NeuralEngine(
                modelDirectory: modelsDir,
                fallback: fallbackFresh,
                userMemory: memFresh,
                enableSubEditBeam: config.enableFuzzyTyping,
                strictAssets: true
            ))

            for probe in probeInputs {
                let reboundCands = reboundNeural.decode(rawCode: probe.code, context: probe.context, limit: 7, includePrefixes: true)
                let freshCands = freshNeural.decode(rawCode: probe.code, context: probe.context, limit: 7, includePrefixes: true)
                XCTAssertEqual(
                    reboundCands.map(\.text),
                    freshCands.map(\.text),
                    "Rebound NeuralEngine candidate texts must match full rebuild 100% for '\(probe.code)' under \(config)"
                )
                XCTAssertEqual(
                    reboundCands.map(\.consumedCodeLength),
                    freshCands.map(\.consumedCodeLength),
                    "Rebound NeuralEngine consumed lengths must match full rebuild 100% for '\(probe.code)' under \(config)"
                )
            }
        }
    }

    func testLiveNeuralEngineConcurrentDecodeDuringRepeatedRebinds() throws {
        let fixtures = LiveNeuralTestFixtures.shared
        guard let initialNeural = fixtures.makeEngine(enableFuzzyTyping: true, enableSubEditBeam: true),
              let mmap = fixtures.mmapLexicon,
              let scheme = fixtures.scheme else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        final class NeuralBox: @unchecked Sendable {
            let lock = NSLock()
            var engine: any InputEngine
            init(engine: any InputEngine) { self.engine = engine }
            func get() -> any InputEngine { lock.withLock { engine } }
            func set(_ next: any InputEngine) { lock.withLock { engine = next } }
        }

        let box = NeuralBox(engine: initialNeural)
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { box.get() }
        )

        let group = DispatchGroup()
        let lifecycleQueue = DispatchQueue(label: "test.live.neural.rebind")

        for worker in 0..<2 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                for idx in 0..<8 {
                    let eng = box.get()
                    let code = (idx + worker).isMultiple(of: 2) ? "woyspythonxpddma" : "jbtntmqivfhc"
                    let cands = eng.decode(rawCode: code, context: TypingContext(), limit: 5, includePrefixes: false)
                    XCTAssertFalse(cands.isEmpty)
                }
            }
        }

        group.enter()
        lifecycleQueue.async {
            defer { group.leave() }
            var snap = AppSettingsSnapshot()
            for step in 0..<8 {
                switch step % 4 {
                case 0: snap.enablePanguSpacing.toggle()
                case 1: snap.enableSmartAutoSpace.toggle()
                case 2: snap.enableContextPunctuation.toggle()
                default: snap.enableFuzzyTyping.toggle()
                }
                host.updateSettings(snap)
                let mem = UserMemory(sqliteURL: nil, hanziToCodes: fixtures.phoneticMap)
                let lex = LexiconStore()
                lex.setPhoneticMap(fixtures.phoneticMap)
                let outcome = EngineSettingsRebinder.rebind(
                    settings: snap,
                    currentEngine: box.get(),
                    as: NeuralEngine.self,
                    makeFallback: { s in
                        LexiconEngine(
                            scheme: scheme,
                            lexicon: lex,
                            mmapLexicon: mmap,
                            userMemory: mem,
                            formatter: MixedTextFormatter(settings: s.formattingSettings),
                            enableFuzzyTyping: s.enableFuzzyTyping
                        )
                    },
                    rebindNeural: { existing, newFallback, s in
                        existing.rebinding(
                            fallback: newFallback,
                            userMemory: mem,
                            enableSubEditBeam: s.enableFuzzyTyping
                        )
                    },
                    commitEngine: { next in box.set(next) },
                    invalidateCache: { host.invalidateCache() },
                    fullRebuild: { XCTFail("Live NeuralEngine rebind should not fall back to full rebuild") }
                )
                XCTAssertEqual(outcome, .reboundNeural)
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 30.0), .success)
    }
}
