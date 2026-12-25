import Foundation
import XCTest
@testable import MixedCore

final class PerformanceHardeningTests: XCTestCase {
    private final class MockKVSlot: PrefixKVSlot {
        var cachedPrefixIDs: [Int32] = []
        var isValid: Bool = false
        var readerCount: Int = 0
    }

    func testManifestFastVerificationSkipsHashingWhileStrictDetectsTamper() throws {
        let dir = try makeTempDir("manifest-fast-check")
        let decDir = dir.appendingPathComponent("decoder.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: decDir, withIntermediateDirectories: true)
        let weightURL = decDir.appendingPathComponent("weights.bin")
        try Data("original-weights".utf8).write(to: weightURL)
        let vocabURL = dir.appendingPathComponent("decoder_vocab.json")
        try Data("{}".utf8).write(to: vocabURL)

        let decHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: decDir))
        let vocabHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: vocabURL))
        let manifest = ModelAssetManifest(
            decoderVersion: "v3",
            rescorerVersion: "hunyuan-0.5b",
            checksums: [
                "decoder.mlmodelc": decHash,
                "decoder_vocab.json": vocabHash,
            ]
        )
        let manifestData = try JSONEncoder().encode(manifest)
        try manifestData.write(to: dir.appendingPathComponent(ModelAssetManifest.fileName))

        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: dir, verifyChecksums: true), .verified(manifest))
        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: dir, verifyChecksums: false), .verified(manifest))

        // Mutate file contents: fast mode verifies structure & existence, strict mode catches SHA-256 mismatch.
        try Data("tampered-weights".utf8).write(to: weightURL)
        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: dir, verifyChecksums: false), .verified(manifest))
        if case .mismatch(_, let issues) = ModelAssetManifest.loadAndVerify(in: dir, verifyChecksums: true) {
            XCTAssertTrue(issues.contains(where: { $0.contains("sha256 mismatch") }))
        } else {
            XCTFail("Expected strict verification to detect tampered asset")
        }

        // Removing a declared asset must still be caught even when verifyChecksums == false.
        try FileManager.default.removeItem(at: vocabURL)
        if case .mismatch(_, let issues) = ModelAssetManifest.loadAndVerify(in: dir, verifyChecksums: false) {
            XCTAssertTrue(issues.contains(where: { $0.contains("decoder_vocab.json: missing") }))
        } else {
            XCTFail("Expected fast verification to detect missing declared asset")
        }
    }

    func testContextProviderUsesCachedFrontmostBundleIDAndClearsOnSwitch() {
        let provider = ContextProvider(maxLength: 64, sessionTimeoutSeconds: 30)
        provider.setCachedFrontmostBundleID("com.apple.Terminal")
        provider.appendCommittedText("git status")

        let ctx1 = provider.captureContext(imkPrecedingReader: { nil })
        XCTAssertEqual(ctx1.frontmostBundleID, "com.apple.Terminal")
        XCTAssertEqual(ctx1.appPrior, .englishHeavy)
        XCTAssertEqual(ctx1.precedingText, "git status")

        // Switching cached frontmost app clears the local fallback session buffer and updates prior.
        provider.setCachedFrontmostBundleID("com.tencent.xinWeChat")
        let ctx2 = provider.captureContext(imkPrecedingReader: { nil })
        XCTAssertEqual(ctx2.frontmostBundleID, "com.tencent.xinWeChat")
        XCTAssertEqual(ctx2.appPrior, .chineseHeavy)
        XCTAssertEqual(ctx2.precedingText, "")
    }

    func testPrewarmYieldsImmediatelyWhenPrefillLockContendedOrShouldYieldTrue() {
        let coord = PrefixKVSlotCoordinator(
            bosSlot: MockKVSlot(),
            activeSlot: MockKVSlot(),
            stagingSlot: MockKVSlot()
        )
        var prefillRuns = 0

        // 1. shouldYield == true aborts before running prefill.
        let yielded = coord.prewarm(prefixIDs: [1, 2, 3], shouldYield: { true }) { _ in
            prefillRuns += 1
            return true
        }
        XCTAssertFalse(yielded)
        XCTAssertEqual(prefillRuns, 0)

        // 2. Re-entrant shouldYield that queries coordinator.hasForegroundPrefillWaiter must NEVER deadlock.
        let ok = coord.prewarm(
            prefixIDs: [1, 2, 3],
            shouldYield: { coord.hasForegroundPrefillWaiter }
        ) { _ in
            prefillRuns += 1
            return true
        }
        XCTAssertTrue(ok)
        XCTAssertEqual(prefillRuns, 1)

        // 3. When foreground holds prefillLock, prewarm returns false immediately without blocking.
        coord.prefillLock.lock()
        defer { coord.prefillLock.unlock() }
        let contended = coord.prewarm(prefixIDs: [1, 2, 4]) { _ in
            prefillRuns += 1
            return true
        }
        XCTAssertFalse(contended)
        XCTAssertEqual(prefillRuns, 1)
    }

    func testNeuralEnginePrewarmAndForegroundDecodeDoNotDeadlock() throws {
        let modelDir = SettingsStore.neuralModelsDirectoryURL
        guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("decoder.mlmodelc").path),
              FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("rescorer.mlmodelc").path) else {
            throw XCTSkip("Local neural models not installed")
        }
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        let mmap = MmapLexicon(url: SettingsStore.lexiconBinaryURL)
        let mem = UserMemory(sqliteURL: nil)
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        guard let engine = NeuralEngine(modelDirectory: modelDir, fallback: fallback, userMemory: mem) else {
            throw XCTSkip("Unable to initialize NeuralEngine")
        }

        // Trigger background prewarm immediately followed by foreground contextual decode.
        // Previously, shouldYield re-entered slotStateLock via hasForegroundPrefillWaiter and deadlocked.
        let done = expectation(description: "prewarm and contextual decode complete without deadlock")
        DispatchQueue.global(qos: .userInitiated).async {
            for idx in 0..<3 {
                let ctxText = "今天天气真不错，我们去吃火锅吧\(idx)"
                engine.prewarmContext(ctxText)
                let cands = engine.decode(
                    rawCode: "nihc",
                    context: TypingContext(precedingText: ctxText),
                    limit: 5
                )
                XCTAssertFalse(cands.isEmpty)
            }
            done.fulfill()
        }
        wait(for: [done], timeout: 15.0)
    }

    func testLexiconEngineAndWordLatticeRespectCancellation() throws {
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.addChineseEntry(spCode: "ni", text: "你", weight: 1000)
        lex.addChineseEntry(spCode: "hc", text: "好", weight: 1000)
        lex.addChineseEntry(spCode: "nihc", text: "你好", weight: 5000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lex)

        let normal = engine.decodeWithTimings(rawCode: "nihc", context: TypingContext(), limit: 5, includePrefixes: true)
        XCTAssertEqual(normal.candidates.first?.text, "你好")

        let cancelled = engine.decodeWithTimings(
            rawCode: "nihc",
            context: TypingContext(),
            limit: 5,
            includePrefixes: true,
            isCancelled: { true }
        )
        XCTAssertTrue(cancelled.candidates.isEmpty)
    }

    func testChineseOverlaySnapshotTracksEntriesAndHotwordsLockFree() {
        let store = LexiconStore()
        XCTAssertFalse(store.chineseOverlaySnapshot().hasChineseEntries)

        store.addChineseEntry(spCode: "ni", text: "你", weight: 500)
        store.addChineseEntry(spCode: "nihc", text: "你好", weight: 1000)
        let snap1 = store.chineseOverlaySnapshot()
        XCTAssertTrue(snap1.hasChineseEntries)
        XCTAssertTrue(snap1.hasInitialEntries)
        XCTAssertEqual(snap1.lookupChinese(lowerCode: "nihc", limit: 2).first?.text, "你好")
        XCTAssertEqual(snap1.lookupChineseInitial(lowerInitial: "n", limit: 2).first?.text, "你")

        store.setPhoneticMap(["测": ["ce"], "试": ["ui"]])
        store.loadHotwords([UserHotword(canonical: "测试", aliases: [], weight: 200)])
        let snap2 = store.chineseOverlaySnapshot()
        XCTAssertEqual(snap2.lookupChinese(lowerCode: "ceui", limit: 2).first?.text, "测试")
    }
}
