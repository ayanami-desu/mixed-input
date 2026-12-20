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
        {"pid": 123, "protocolVersion": 5, "engineKind": "neural", "isReady": true}
        """.data(using: .utf8)!
        let legacy = try JSONDecoder().decode(EngineStatusResponse.self, from: legacyJSON)
        XCTAssertEqual(legacy.pid, 123)
        XCTAssertNil(legacy.hasRescorer)
        XCTAssertNil(legacy.modelBundleDigest)

        let full = EngineStatusResponse(
            pid: 456,
            protocolVersion: 5,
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

        // Safe relative listing passes
        try NeuralModelInstaller.validateTarListing("""
        drwxr-xr-x  0 user staff       0 Dec 16 20:00 neural/
        -rw-r--r--  0 user staff     123 Dec 16 20:00 neural/manifest.json
        """)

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

        // Full streaming download controller via file:// URL + auto .sha256 verification
        let doneSem = DispatchSemaphore(value: 0)
        let holder = LockedBox<ModelInstallStage>(.idle)
        let controller = NeuralModelDownloadController()
        controller.start(
            urlString: archiveURL.absoluteString,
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
}
