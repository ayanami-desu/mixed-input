import Foundation
import XCTest
@testable import MixedCore

final class DistributionAuditRegressionTests: XCTestCase {
    // MARK: - 1. No-Op Navigation Key Publishes Fresh Candidates After Async Decode

    func testNoOpUpArrowAfterAsyncDecodePublishesFreshPanelForWYSIWYG() {
        for (sid, delayMs, sleepBeforeUp) in [("noop-up-wysiwyg", 25, 0.0), ("noop-up-post-complete", 20, 0.05)] {
            let slowEngine = StubInputEngine(
                identity: 1,
                delayMs: delayMs,
                map: ["n": [makeCandidate("你", rawCode: "n"), makeCandidate("拟", rawCode: "n")]]
            )
            let driver = SessionDriver(host: InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { slowEngine }), sessionID: sid)

            let r1 = driver.sendKey(chars: "n")
            XCTAssertTrue(r1.candidatesPending)
            XCTAssertNil(r1.candidatePanel)

            if sleepBeforeUp > 0 { Thread.sleep(forTimeInterval: sleepBeforeUp) }

            let r2 = driver.sendKey(keyCode: 126)
            XCTAssertTrue(r2.consumed)
            XCTAssertEqual(r2.panelVersion, 2)
            XCTAssertEqual(r2.candidatePanel?.candidates, ["你", "拟"])
            XCTAssertEqual(r2.candidatePanel?.selectedIndex, 0)

            let space = driver.sendKey(keyCode: 49, chars: " ")
            XCTAssertEqual(space.commits, [CommitTextAction(text: "你")])
        }
    }

    // MARK: - 3. Segmented Commit Never Learns Fallback Segments or Phrases Containing Them

    func testSegmentedCommitSkipsFallbackLearningInFirstLastAndAllowsCleanNormal() {
        // Scenario A: Fallback in first segment, normal in second segment.
        do {
            var session = CompositionSession()
            for ch in "nihc" { session.append(ch) }
            let seg1 = makeCandidate("ni", rawCode: "ni", isEnglish: true, consumedCodeLength: 2)
            let seg2 = makeCandidate("好", rawCode: "hc", consumedCodeLength: 2)
            let p1 = session.select(candidate: seg1, skipLearning: true)
            if case .partialLocked = p1 {} else { return XCTFail("Expected partial lock") }
            guard case .committed(let result) = session.select(candidate: seg2, skipLearning: false) else {
                return XCTFail("Expected commit")
            }
            XCTAssertFalse(result.learnedSelections.contains(where: { $0.rawCode == "nihc" }), "Must not learn full phrase containing fallback piece")
            XCTAssertFalse(result.learnedSelections.contains(where: { $0.rawCode == "ni" }), "Must not learn fallback first piece")
            XCTAssertEqual(result.learnedSelections, [LearnedSelection(rawCode: "hc", text: "好")])
        }

        // Scenario B: Normal in first segment, fallback in last segment.
        do {
            var session = CompositionSession()
            for ch in "nihc" { session.append(ch) }
            let seg1 = makeCandidate("你", rawCode: "ni", consumedCodeLength: 2)
            let seg2 = makeCandidate("hc", rawCode: "hc", isEnglish: true, consumedCodeLength: 2)
            _ = session.select(candidate: seg1, skipLearning: false)
            guard case .committed(let result) = session.select(candidate: seg2, skipLearning: true) else {
                return XCTFail("Expected commit")
            }
            XCTAssertFalse(result.learnedSelections.contains(where: { $0.rawCode == "nihc" }), "Must not learn full phrase containing fallback tail")
            XCTAssertFalse(result.learnedSelections.contains(where: { $0.rawCode == "hc" }), "Must not learn fallback tail piece")
            XCTAssertEqual(result.learnedSelections, [LearnedSelection(rawCode: "ni", text: "你")])
        }

        // Scenario C: Never fallback -> learns both full phrase and explicit segments.
        do {
            var session = CompositionSession()
            for ch in "nihc" { session.append(ch) }
            let seg1 = makeCandidate("你", rawCode: "ni", consumedCodeLength: 2)
            let seg2 = makeCandidate("好", rawCode: "hc", consumedCodeLength: 2)
            _ = session.select(candidate: seg1, skipLearning: false)
            guard case .committed(let result) = session.select(candidate: seg2, skipLearning: false) else {
                return XCTFail("Expected commit")
            }
            XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "nihc", text: "你好")))
            XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "ni", text: "你")))
            XCTAssertTrue(result.learnedSelections.contains(LearnedSelection(rawCode: "hc", text: "好")))
        }

        // End-to-end host verification: stalled first segment hits barrier timeout (fallbackOnly=true),
        // then second segment decodes normally -> feedback recorder must NOT see fallback segment or combined phrase.
        do {
            let gate = DispatchSemaphore(value: 0)
            let engine = StubInputEngine(
                identity: 1,
                map: [
                    "nihc": [makeCandidate("你", rawCode: "ni", consumedCodeLength: 2), makeCandidate("你好", rawCode: "nihc", consumedCodeLength: 4)],
                    "ni": [makeCandidate("你", rawCode: "ni", consumedCodeLength: 2)],
                    "hc": [makeCandidate("好", rawCode: "hc", consumedCodeLength: 2)],
                ]
            )
            // First decode stalls >120ms so barrier times out into fallbackOnly; then release gate for clean 2nd step.
            engine.decodeGate = gate
            let driver = SessionDriver(host: InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine }), sessionID: "fallback-seg-host")
            for ch in "ni" { _ = driver.sendKey(chars: String(ch)) }
            XCTAssertEqual(engine.decodeEntered.wait(timeout: .now() + 1.0), .success)
            // Space waits 120ms barrier, times out -> commits raw fallback "ni" with isFallbackOnly=true!
            let spaceResp = driver.sendKey(keyCode: 49, chars: " ")
            gate.signal()
            gate.signal()
            XCTAssertEqual(spaceResp.commits, [CommitTextAction(text: "ni")])
            driver.host.drainLearningQueue()
            XCTAssertTrue(engine.recordedFeedbacks.isEmpty, "Fallback-only commit must never record feedback into UserMemory")
        }
    }

    // MARK: - 4. Engine Switch Epoch Blocks Stale Cross-Engine Write-Back

    func testEngineSwitchEpochRejectsInFlightOldEngineResults() {
        let gateA = DispatchSemaphore(value: 0)
        let engineA = StubInputEngine(
            identity: 100,
            map: [
                "n": [makeCandidate("旧引擎A", rawCode: "n")],
                "ni": [makeCandidate("旧引擎A2", rawCode: "ni")],
            ]
        )
        engineA.decodeGate = gateA

        let engineB = StubInputEngine(
            identity: 200,
            map: [
                "n": [makeCandidate("新引擎B", rawCode: "n")],
                "ni": [makeCandidate("新引擎B2", rawCode: "ni")],
            ]
        )

        let box = LockedBox<any InputEngine>(engineA)
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { box.value })
        let driver = SessionDriver(host: host, sessionID: "epoch-switch")

        // Start decode on Engine A (blocks on gateA).
        let r1 = driver.sendKey(chars: "n")
        XCTAssertTrue(r1.candidatesPending)
        XCTAssertEqual(engineA.decodeEntered.wait(timeout: .now() + 1.0), .success)

        // Switch active engine to B and invalidate cache (bumps engineEpoch).
        box.value = engineB
        host.invalidateCache()

        // Release Engine A -> its late completion MUST NOT populate cache, panel, or lastKnownEngine!
        gateA.signal()
        Thread.sleep(forTimeInterval: 0.03)

        // Type 'i' -> should decode on Engine B.
        let r2 = driver.sendKey(chars: "i")
        XCTAssertEqual(r2.candidatePanel?.candidates, ["新引擎B2"])

        // Backspace back to 'n' -> must NEVER hit Engine A's stale cached "旧引擎A"!
        let bs = driver.sendKey(keyCode: 51, chars: "\u{7F}")
        XCTAssertEqual(bs.candidatePanel?.candidates, ["新引擎B"])

        // Space commits Engine B's candidate.
        let commit = driver.sendKey(keyCode: 49, chars: " ")
        XCTAssertEqual(commit.commits, [CommitTextAction(text: "新引擎B")])
    }

    // MARK: - 5. Backward-Compatible Settings & EngineStatus Decoding

    func testAppSettingsSnapshotDecodesLegacyJSONMissingEnableEmojiSuggestions() throws {
        let legacyJSON = """
        {
          "enablePanguSpacing": false,
          "enableSmartAutoSpace": true,
          "enableContextPunctuation": false,
          "enableFuzzyTyping": true,
          "enablePunctuationTapFlip": false,
          "enableFrictionLogging": true
        }
        """.data(using: .utf8)!

        let decoded = try JSONDecoder().decode(AppSettingsSnapshot.self, from: legacyJSON)
        XCTAssertFalse(decoded.enablePanguSpacing)
        XCTAssertTrue(decoded.enableSmartAutoSpace)
        XCTAssertFalse(decoded.enableContextPunctuation)
        XCTAssertTrue(decoded.enableFuzzyTyping)
        XCTAssertTrue(decoded.enableFrictionLogging)
        XCTAssertTrue(decoded.enableEmojiSuggestions, "Missing enableEmojiSuggestions must default to true")
    }

    func testEngineStatusResponseLegacyDecodeAndBundleDigest12() throws {
        let legacyJSON = """
        {"pid": 123, "protocolVersion": 6, "engineKind": "neural", "isReady": true}
        """.data(using: .utf8)!
        let legacy = try JSONDecoder().decode(EngineStatusResponse.self, from: legacyJSON)
        XCTAssertEqual(legacy.pid, 123)
        XCTAssertNil(legacy.hasRescorer)
        XCTAssertNil(legacy.modelBundleDigest)

        let full = EngineStatusResponse(
            pid: 456,
            protocolVersion: 6,
            engineKind: "neural",
            isReady: true,
            hasRescorer: true,
            loadedModelsPath: "/tmp/neural-abc",
            modelBundleDigest: "deadbeef1234",
            probeOK: true
        )
        let roundTrip = try JSONDecoder().decode(EngineStatusResponse.self, from: JSONEncoder().encode(full))
        XCTAssertEqual(roundTrip, full)

        // Verify bundleDigest12 matches manifest.json SHA-256 prefix
        let tmpDir = try makeTempDir("mixed-digest")
        let manifestURL = tmpDir.appendingPathComponent("manifest.json")
        try Data("{\"schemaVersion\":1}".utf8).write(to: manifestURL)
        let expected = ModelAssetManifest.sha256Hex(of: manifestURL).map { String($0.prefix(12)) }
        XCTAssertEqual(ModelAssetManifest.bundleDigest12(in: tmpDir), expected)
    }

    // MARK: - 6. NeuralRescorer Missing Sentinel vs Legitimate Low Scores

    func testNeuralRescorerFinalizeScoresSeparatesValidLowScoresFromMissing() {
        // Two valid scores (-98, -101), one missing (nil), context tail = -10.0.
        // Both valid scores must subtract -10.0 -> -88.0 and -91.0; only missing maps to -100.0.
        let adjusted = NeuralRescorer.finalizeContextAdjustedScores(
            rawScores: [-98.0, -101.0, nil, -10.0],
            candidateCount: 3,
            hasCtxTail: true
        )
        XCTAssertEqual(adjusted.count, 3)
        XCTAssertEqual(adjusted[0], -88.0, accuracy: 1e-9)
        XCTAssertEqual(adjusted[1], -91.0, accuracy: 1e-9)
        XCTAssertEqual(adjusted[2], -100.0, accuracy: 1e-9)

        // Even when ctxTailScore itself is < -99.0, valid scores still adjust cleanly.
        let deepTail = NeuralRescorer.finalizeContextAdjustedScores(
            rawScores: [-120.0, -105.0],
            candidateCount: 1,
            hasCtxTail: true
        )
        XCTAssertEqual(deepTail[0], -15.0, accuracy: 1e-9)
    }

    // MARK: - 7. CanonicalCasingResolver Mixed CJK/English Collision (`heHE` -> `和 HE`)

    func testCanonicalCasingResolverHandlesCjkShuangpinCollidingWithEnglishShiftToken() {
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "和 he", rawCode: "heHE", lexicon: nil, mmapLexicon: nil),
            "和 HE"
        )
        // Reverse collision: uppercase inside CJK span must not bleed onto trailing lowercase English token.
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "he 和 he", rawCode: "heHehe", lexicon: nil, mmapLexicon: nil),
            "he 和 he"
        )
        // Explicit decoded segments align exact slices regardless of fuzzy/short CJK code lengths.
        let segs = [
            DecodedSegment(rawSlice: "h", text: "和", isEnglish: false),
            DecodedSegment(rawSlice: "HE", text: "he", isEnglish: true),
        ]
        XCTAssertEqual(
            CanonicalCasingResolver.resolve(text: "和 he", rawCode: "hHE", lexicon: nil, mmapLexicon: nil, segments: segs),
            "和 HE"
        )
    }

    // MARK: - 8. ContextProvider Authoritative IMK Sync & Expired Buffer Protection

    func testContextProviderSyncsAuthoritativeIMKAndDoesNotResurrectExpiredBuffer() {
        let clock = LockedBox<TimeInterval>(2_000.0)
        let provider = ContextProvider(maxLength: 64, sessionTimeoutSeconds: 15.0, nowProvider: { clock.value })

        // 1. Seed old fallback buffer, then IMK returns authoritative new context -> subsequent IMK failure must NOT bring back old text.
        provider.appendCommittedText("旧前文", bundleID: "com.test.App")
        let authoritative = provider.captureContext(bundleIDOverride: "com.test.App", imkPrecedingReader: { "真实新前文" })
        XCTAssertEqual(authoritative.precedingText, "真实新前文")
        let afterFail = provider.captureContext(bundleIDOverride: "com.test.App", imkPrecedingReader: { nil })
        XCTAssertEqual(afterFail.precedingText, "真实新前文")

        // 2. After idle timeout expires, appendCommittedText must clear expired text before appending (never resurrect).
        clock.value += 20.0
        provider.appendCommittedText("新句", bundleID: "com.test.App")
        let afterAppend = provider.captureContext(bundleIDOverride: "com.test.App", imkPrecedingReader: { nil })
        XCTAssertEqual(afterAppend.precedingText, "新句")

        // 3. After idle timeout expires, deleteLastCharacters must NOT resurrect old text or refresh its timestamp.
        clock.value += 20.0
        provider.deleteLastCharacters(1)
        let afterDelete = provider.captureContext(bundleIDOverride: "com.test.App", imkPrecedingReader: { nil })
        XCTAssertEqual(afterDelete.precedingText, "")
    }

    // MARK: - 9. NeuralModelInstaller Verification, Security, and Atomic Swap

    func testNeuralModelInstallerTarValidationAndSidecarParsing() throws {
        XCTAssertEqual(
            NeuralModelInstaller.defaultLatestReleaseURLString,
            "https://github.com/ayanami-desu/mixed-input/releases/download/models-latest/mixedinput-neural-models.tar.gz"
        )
        XCTAssertEqual(
            NeuralModelInstaller.parseSHA256Sidecar("ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789  mixedinput-neural-models.tar.gz\n"),
            "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"
        )
        XCTAssertNil(NeuralModelInstaller.parseSHA256Sidecar("not-a-valid-sha"))

        // Safe relative listing passes (single-argument and paired verbose + paths)
        let validVerbose = """
        drwxr-xr-x  0 user staff       0 Dec 16 20:00 neural/
        -rw-r--r--  0 user staff     123 Dec 16 20:00 neural/manifest.json
        -rw-r--r--  0 build user dev group 456 Dec 16 20:00 neural/decoder_vocab.json
        """
        let validPaths = """
        neural/
        neural/manifest.json
        neural/decoder_vocab.json
        """
        try NeuralModelInstaller.validateTarListing(validVerbose)
        try NeuralModelInstaller.validateTarListing(verboseListing: validVerbose, pathsListing: validPaths)

        // Traversal, absolute path, and symlinks are rejected
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            "-rw-r--r--  0 user staff     123 Dec 16 20:00 ../evil.txt\n"
        ))
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            "-rw-r--r--  0 user staff     123 Dec 16 20:00 /etc/passwd\n"
        ))
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            "lrwxr-xr-x  0 user staff       0 Dec 16 20:00 neural/link -> /tmp/x\n"
        ))

        // Spaces in uname/gname must not shift columns to bypass traversal or absolute-path checks
        let spacedUnameTraversalVerbose = "-rw-r--r--  0 evil user staff   123 Dec 16 11:00 ../canary\n"
        let spacedGnameAbsoluteVerbose = "-rw-r--r--  0 user evil group   123 Dec 16 11:00 /tmp/canary\n"
        for (verbose, path) in [
            (spacedUnameTraversalVerbose, "../canary\n"),
            (spacedGnameAbsoluteVerbose, "/tmp/canary\n"),
        ] {
            XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(verbose)) { error in
                guard case NeuralModelInstallerError.unsafeArchiveEntry = error else {
                    return XCTFail("Expected unsafeArchiveEntry, got \(error)")
                }
            }
            XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(verboseListing: verbose, pathsListing: path)) { error in
                guard case NeuralModelInstallerError.unsafeArchiveEntry = error else {
                    return XCTFail("Expected unsafeArchiveEntry, got \(error)")
                }
            }
        }

        // Strict entry-type allowlist rejects FIFOs (p), sockets (s), hardlinks (h), devices (b/c), and unknown (?)
        for modeLine in [
            "prw-r--r--  0 user staff       0 Dec 16 20:00 neural/pipe\n",
            "srwxr-xr-x  0 user staff       0 Dec 16 20:00 neural/sock\n",
            "hrw-r--r--  0 user staff       0 Dec 16 20:00 neural/hardlink link to neural/manifest.json\n",
            "brw-r--r--  0 user staff  3,   1 Dec 16 20:00 neural/blk\n",
            "crw-r--r--  0 user staff  3,   1 Dec 16 20:00 neural/chr\n",
            "?rw-r--r--  0 user staff       0 Dec 16 20:00 neural/unknown\n",
        ] {
            XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(modeLine)) { error in
                guard case NeuralModelInstallerError.unsafeArchiveEntry = error else {
                    return XCTFail("Expected unsafeArchiveEntry, got \(error)")
                }
            }
            XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
                verboseListing: modeLine,
                pathsListing: "neural/entry\n"
            )) { error in
                guard case NeuralModelInstallerError.unsafeArchiveEntry = error else {
                    return XCTFail("Expected unsafeArchiveEntry, got \(error)")
                }
            }
        }

        // Control characters, empty paths, and mismatched verbose/paths line counts are rejected
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            verboseListing: "-rw-r--r--  0 user staff     123 Dec 16 20:00 neural/ok.json\n",
            pathsListing: "neural/bad\rname.json\n"
        ))
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            verboseListing: "-rw-r--r--  0 user staff     123 Dec 16 20:00 neural/ok.json\n",
            pathsListing: "\n"
        ))
        XCTAssertThrowsError(try NeuralModelInstaller.validateTarListing(
            verboseListing: "-rw-r--r--  0 user staff     123 Dec 16 20:00 neural/a\n",
            pathsListing: "neural/a\nneural/b\n"
        ))
    }

    #if os(macOS)
    func testNeuralModelInstallerEndToEndAtomicInstallAndDownloadController() throws {
        let fm = FileManager.default
        let tmp = try makeTempDir("mixed-installer-test")

        // Build a synthetic valid neural bundle with real manifest.json checksums
        let bundleRoot = tmp.appendingPathComponent("stage/neural", isDirectory: true)
        let decDir = bundleRoot.appendingPathComponent("decoder.mlmodelc", isDirectory: true)
        let rescDir = bundleRoot.appendingPathComponent("rescorer.mlmodelc", isDirectory: true)
        try fm.createDirectory(at: decDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: rescDir, withIntermediateDirectories: true)
        try Data("dec".utf8).write(to: decDir.appendingPathComponent("model.mil"))
        try Data("resc".utf8).write(to: rescDir.appendingPathComponent("model.mil"))
        try Data("{}".utf8).write(to: bundleRoot.appendingPathComponent("decoder_vocab.json"))

        let manifest = ModelAssetManifest(
            decoderVersion: "test-dec-v1",
            rescorerVersion: "test-resc-v1",
            checksums: [
                "decoder.mlmodelc": try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: decDir)),
                "rescorer.mlmodelc": try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: rescDir)),
                "decoder_vocab.json": try XCTUnwrap(ModelAssetManifest.sha256Hex(of: bundleRoot.appendingPathComponent("decoder_vocab.json"))),
            ]
        )
        let manifestData = try JSONEncoder().encode(manifest)
        try manifestData.write(to: bundleRoot.appendingPathComponent("manifest.json"))

        // Pack into .tar.gz + .sha256 sidecar
        let archiveURL = tmp.appendingPathComponent("mixedinput-neural-models.tar.gz")
        let tar = Process()
        tar.executableURL = URL(fileURLWithPath: "/usr/bin/tar")
        tar.arguments = ["-C", tmp.appendingPathComponent("stage").path, "-czf", archiveURL.path, "neural"]
        try tar.run()
        tar.waitUntilExit()
        XCTAssertEqual(tar.terminationStatus, 0)

        let archiveSHA = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: archiveURL))
        try Data("\(archiveSHA)  mixedinput-neural-models.tar.gz\n".utf8)
            .write(to: URL(fileURLWithPath: archiveURL.path + ".sha256"))

        // Prepare modelsRoot with an unmanaged user directory that must never be pruned
        let modelsRoot = tmp.appendingPathComponent("models", isDirectory: true)
        let unmanagedDir = modelsRoot.appendingPathComponent("neural-user-custom", isDirectory: true)
        try fm.createDirectory(at: unmanagedDir, withIntermediateDirectories: true)
        try Data("keep".utf8).write(to: unmanagedDir.appendingPathComponent("note.txt"))

        // Tampered SHA must fail before extracting
        XCTAssertThrowsError(try NeuralModelInstaller.installFromLocalArchive(
            archiveURL: archiveURL,
            expectedSHA256: String(repeating: "0", count: 64),
            modelsRoot: modelsRoot
        ))

        // Full streaming download controller via explicit file:// opt-in + auto .sha256 sidecar verification
        let doneSem = DispatchSemaphore(value: 0)
        let holder = LockedBox<ModelInstallStage>(.idle)
        let controller = NeuralModelDownloadController()
        controller.start(
            urlString: archiveURL.absoluteString,
            allowLocalFileURL: true,
            modelsRoot: modelsRoot,
            reloadLiveEngine: false
        ) { stage in
            switch stage {
            case .completed, .failed, .cancelled:
                holder.value = stage
                doneSem.signal()
            default:
                break
            }
        }
        XCTAssertEqual(doneSem.wait(timeout: .now() + 10.0), .success)
        if case .completed(let info, let liveReloaded) = holder.value {
            XCTAssertTrue(info.isInstalled)
            XCTAssertTrue(info.hasRescorer)
            XCTAssertFalse(liveReloaded)
            XCTAssertEqual(info.decoderVersion, "test-dec-v1")
            XCTAssertEqual(info.rescorerVersion, "test-resc-v1")
        } else {
            XCTFail("Expected .completed, got \(holder.value)")
        }

        // Unmanaged directory must still exist untouched
        XCTAssertTrue(fm.fileExists(atPath: unmanagedDir.appendingPathComponent("note.txt").path))
        // Installed neural path must be a symlink pointing to managed directory
        let neuralLink = modelsRoot.appendingPathComponent("neural")
        let dest = try fm.destinationOfSymbolicLink(atPath: neuralLink.path)
        XCTAssertTrue(dest.hasPrefix("neural-"))
        XCTAssertTrue(fm.fileExists(atPath: modelsRoot.appendingPathComponent(dest).appendingPathComponent(NeuralModelInstaller.managedMarkerFileName).path))
    }
    #endif

    // MARK: - 10. HTTPS Enforcement, Redirect Blocking, and Manifest Integrity Hardening

    func testNeuralModelDownloadControllerRejectsInsecureURLSchemesAndRedirects() throws {
        // http:// must be rejected
        XCTAssertThrowsError(try NeuralModelInstaller.validateDownloadURL(
            "http://example.com/mixedinput-neural-models.tar.gz"
        )) { error in
            XCTAssertEqual(
                error as? NeuralModelInstallerError,
                .insecureDownloadURL("http://example.com/mixedinput-neural-models.tar.gz")
            )
        }

        // file:// must be rejected by default without explicit opt-in
        XCTAssertThrowsError(try NeuralModelInstaller.validateDownloadURL(
            "file:///tmp/mixedinput-neural-models.tar.gz"
        )) { error in
            XCTAssertEqual(
                error as? NeuralModelInstallerError,
                .insecureDownloadURL("file:///tmp/mixedinput-neural-models.tar.gz")
            )
        }

        // file:// succeeds only when allowLocalFileURL is true
        let localURL = try NeuralModelInstaller.validateDownloadURL(
            "file:///tmp/mixedinput-neural-models.tar.gz",
            allowLocalFileURL: true
        )
        XCTAssertTrue(localURL.isFileURL)

        // https:// succeeds
        let httpsURL = try NeuralModelInstaller.validateDownloadURL(
            "https://github.com/ayanami-desu/mixed-input/releases/download/models-latest/mixedinput-neural-models.tar.gz"
        )
        XCTAssertEqual(httpsURL.scheme, "https")

        // NeuralModelDownloadController.start fails immediately on http://
        let httpStage = LockedBox<ModelInstallStage>(.idle)
        let controller = NeuralModelDownloadController()
        controller.start(
            urlString: "http://example.com/mixedinput-neural-models.tar.gz",
            reloadLiveEngine: false
        ) { stage in
            httpStage.value = stage
        }
        if case .failed(let msg) = httpStage.value {
            XCTAssertTrue(msg.contains("HTTPS"))
        } else {
            XCTFail("Expected .failed for http:// URL, got \(httpStage.value)")
        }

        // Redirect handler blocks HTTPS-to-HTTP downgrade and permits HTTPS-to-HTTPS
        let httpRedirectReq = URLRequest(url: URL(string: "http://mirror.example.com/model.tar.gz")!)
        let httpsRedirectReq = URLRequest(url: URL(string: "https://mirror.example.com/model.tar.gz")!)
        XCTAssertFalse(NeuralModelDownloadController.isAllowedRedirectRequest(httpRedirectReq))
        XCTAssertTrue(NeuralModelDownloadController.isAllowedRedirectRequest(httpsRedirectReq))

        let dummyTask = URLSession.shared.downloadTask(with: httpsURL)
        let redirectResp = try XCTUnwrap(HTTPURLResponse(
            url: httpsURL,
            statusCode: 302,
            httpVersion: "HTTP/1.1",
            headerFields: ["Location": "http://mirror.example.com/model.tar.gz"]
        ))
        let downgradeResult = LockedBox<URLRequest?>(httpRedirectReq)
        controller.urlSession(
            URLSession.shared,
            task: dummyTask,
            willPerformHTTPRedirection: redirectResp,
            newRequest: httpRedirectReq
        ) { allowed in
            downgradeResult.value = allowed
        }
        XCTAssertNil(downgradeResult.value, "HTTPS-to-HTTP redirect must be blocked")

        let upgradeResult = LockedBox<URLRequest?>(nil)
        controller.urlSession(
            URLSession.shared,
            task: dummyTask,
            willPerformHTTPRedirection: redirectResp,
            newRequest: httpsRedirectReq
        ) { allowed in
            upgradeResult.value = allowed
        }
        XCTAssertEqual(upgradeResult.value?.url, httpsRedirectReq.url)
        dummyTask.cancel()
    }

    func testModelAssetManifestHardeningRejectsEmptyInvalidTraversalAndMissingStrictMode() throws {
        let fm = FileManager.default
        let tmpDir = try makeTempDir("mixed-manifest-hardening")

        // 1. Missing manifest must NOT be healthy in strict mode
        let missingStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        XCTAssertEqual(missingStatus, .missing)
        XCTAssertFalse(missingStatus.isHealthyForStrictMode)

        // Create a valid decoder.mlmodelc and tracked asset file
        let decDir = tmpDir.appendingPathComponent("decoder.mlmodelc", isDirectory: true)
        try fm.createDirectory(at: decDir, withIntermediateDirectories: true)
        try Data("dec".utf8).write(to: decDir.appendingPathComponent("model.mil"))
        let vocabURL = tmpDir.appendingPathComponent("decoder_vocab.json")
        try Data("{}".utf8).write(to: vocabURL)
        let decHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: decDir))
        let vocabHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: vocabURL))

        // 2. Empty checksums map must fail
        let emptyManifest = ModelAssetManifest(decoderVersion: "v1", rescorerVersion: "v1", checksums: [:])
        let emptyIssues = emptyManifest.verifyAssets(in: tmpDir)
        XCTAssertFalse(emptyIssues.isEmpty)
        XCTAssertTrue(emptyIssues.contains(where: { $0.contains("empty") }))

        // 3. Empty digest value must fail (not silently skipped)
        let emptyDigestManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: [
                "decoder.mlmodelc": "",
                "decoder_vocab.json": vocabHash,
            ]
        )
        let emptyDigestIssues = emptyDigestManifest.verifyAssets(in: tmpDir)
        XCTAssertTrue(emptyDigestIssues.contains(where: { $0.contains("decoder.mlmodelc") && $0.contains("invalid") }))

        // 4. Non-64-hex digest value must fail
        let badHexManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: [
                "decoder.mlmodelc": String(repeating: "z", count: 64),
                "decoder_vocab.json": vocabHash,
            ]
        )
        let badHexIssues = badHexManifest.verifyAssets(in: tmpDir)
        XCTAssertTrue(badHexIssues.contains(where: { $0.contains("decoder.mlmodelc") && $0.contains("invalid") }))

        // 5. Missing decoder.mlmodelc entry must fail
        let missingDecoderManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: ["decoder_vocab.json": vocabHash]
        )
        let missingDecoderIssues = missingDecoderManifest.verifyAssets(in: tmpDir)
        XCTAssertTrue(missingDecoderIssues.contains(where: { $0.contains("decoder.mlmodelc") }))

        // 6. Present tracked asset omitted from checksums must fail
        let missingTrackedManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: ["decoder.mlmodelc": decHash]
        )
        let missingTrackedIssues = missingTrackedManifest.verifyAssets(in: tmpDir)
        XCTAssertTrue(missingTrackedIssues.contains(where: { $0.contains("decoder_vocab.json") }))

        // 7. Path traversal and leading-slash keys must fail
        let outsideFile = tmpDir.deletingLastPathComponent().appendingPathComponent("outside-\(UUID().uuidString).txt")
        try Data("secret".utf8).write(to: outsideFile)
        defer { try? fm.removeItem(at: outsideFile) }
        let outsideHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: outsideFile))

        let traversalManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: [
                "decoder.mlmodelc": decHash,
                "decoder_vocab.json": vocabHash,
                "../\(outsideFile.lastPathComponent)": outsideHash,
                "/etc/hosts": String(repeating: "a", count: 64),
                "sub/../../\(outsideFile.lastPathComponent)": outsideHash,
            ]
        )
        let traversalIssues = traversalManifest.verifyAssets(in: tmpDir)
        XCTAssertTrue(traversalIssues.contains(where: { $0.contains("../") && $0.contains("invalid path") }))
        XCTAssertTrue(traversalIssues.contains(where: { $0.contains("/etc/hosts") && $0.contains("invalid path") }))
        XCTAssertTrue(traversalIssues.contains(where: { $0.contains("sub/../../") && $0.contains("invalid path") }))

        // 8. Complete, well-formed manifest passes cleanly
        let validManifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: [
                "decoder.mlmodelc": decHash,
                "decoder_vocab.json": vocabHash,
            ]
        )
        try JSONEncoder().encode(validManifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))
        let verifiedStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        XCTAssertEqual(verifiedStatus, .verified(validManifest))
        XCTAssertTrue(verifiedStatus.isHealthyForStrictMode)
    }
}
