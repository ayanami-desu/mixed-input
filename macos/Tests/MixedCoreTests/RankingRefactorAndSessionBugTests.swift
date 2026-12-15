import Foundation
import XCTest
@testable import MixedCore

final class RankingRefactorAndSessionBugTests: XCTestCase {
    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        try ShuangpinScheme.load(from: repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json"))
    }

    private func makeFsa(
        text: String,
        score: Double,
        lexScore: Double = 0.0,
        hasEn: Bool = false,
        consumed: Int,
        nSwitches: Int = 0,
        nSpaces: Int = 0,
        cnRatio: Double? = nil,
        nEdits: UInt8 = 0,
        isTypoRescue: Bool = false,
        bypassHijackGuard: Bool = false,
        isUserHotword: Bool = false,
        isExactUserHotword: Bool = false,
        isWorkspaceSafe: Bool = false
    ) -> NeuralEngine.FsaCandidate {
        NeuralEngine.FsaCandidate(
            text: text,
            decoderScore: score,
            lexScore: lexScore,
            hasEn: hasEn,
            nSwitches: nSwitches,
            nSpaces: nSpaces,
            cnRatio: cnRatio ?? (hasEn ? 0.0 : 1.0),
            consumedCodeLength: consumed,
            isTypoRescue: isTypoRescue,
            bypassHijackGuard: bypassHijackGuard,
            isUserHotword: isUserHotword,
            isExactUserHotword: isExactUserHotword,
            isWorkspaceSafe: isWorkspaceSafe,
            nEdits: nEdits
        )
    }

    // MARK: - CandidateMerger Tests

    func testCandidateMergerProtectsVerifiedExactEnglishAndEvictsForgottenFromHead() {
        let mem = UserMemory()
        mem.forgetSelection(rawCode: "name", selectedText: "那么")
        let snap = mem.snapshot()

        // Stage-1 beam (beamSize=20): "那么" (forgotten) at #0, hybrid fragments at #1..#3, rare CN at #4..#8
        let fsaCands = [
            makeFsa(text: "那么", score: 1.4, consumed: 4),
            makeFsa(text: "na么", score: -5.5, hasEn: true, consumed: 4, nSwitches: 1, cnRatio: 0.33),
            makeFsa(text: "那me", score: -5.7, hasEn: true, consumed: 4, nSwitches: 1, cnRatio: 0.33),
            makeFsa(text: "Na么", score: -7.1, hasEn: true, consumed: 4, nSwitches: 1, cnRatio: 0.33),
            makeFsa(text: "哪么", score: -7.5, consumed: 4),
            makeFsa(text: "纳么", score: -7.6, consumed: 4),
            makeFsa(text: "拿么", score: -8.5, consumed: 4),
            makeFsa(text: "南么", score: -8.6, consumed: 4),
            makeFsa(text: "娜么", score: -9.0, consumed: 4),
        ]

        // Fallback has real dictionary "name" (score -9.0) + raw sentinel (if unknown) + CN entries
        let fallbackFullSpan = [
            Candidate(
                text: "name",
                rawCode: "name",
                score: -9.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "name", text: "name", isEnglish: true)],
                consumedCodeLength: 4
            ),
            Candidate(
                text: "哪么",
                rawCode: "name",
                score: -19.5,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "name", text: "哪么", isEnglish: false)],
                consumedCodeLength: 4
            ),
            Candidate(
                text: "拿么",
                rawCode: "name",
                score: -19.6,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "name", text: "拿么", isEnglish: false)],
                consumedCodeLength: 4
            ),
            Candidate(
                text: "纳么",
                rawCode: "name",
                score: -20.9,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "name", text: "纳么", isEnglish: false)],
                consumedCodeLength: 4
            ),
        ]

        let result = CandidateMerger.merge(
            fsaCands: fsaCands,
            subEditFsa: [],
            fallbackFullSpan: fallbackFullSpan,
            rawCode: "name",
            rawLower: "name",
            context: TypingContext(),
            memSnap: snap,
            rescorerBudget: 8,
            hasUnknownEn: { text in text != "name" },
            userContextMargin: { _, _, _ in 0.0 }
        )

        // 1. "name" must be in verifiedLexiconFullSpan even though text == rawCode
        XCTAssertTrue(result.verifiedLexiconFullSpan.contains("name"))
        XCTAssertTrue(result.topWasForgotten)

        // 2. Forgotten "那么" must NOT occupy the Stage-2 budget prefix (first 8 slots)
        let budgetTexts = result.mergedFsa.prefix(8).map(\.text)
        XCTAssertFalse(budgetTexts.contains("那么"))
        // 3. Verified exact English "name" must enter the Stage-2 budget with bypassHijackGuard=true
        XCTAssertTrue(budgetTexts.contains("name"))
        let nameEntry = result.mergedFsa.first(where: { $0.text == "name" })
        XCTAssertEqual(nameEntry?.bypassHijackGuard, true)
    }

    func testCandidateMergerExcludesSyntheticRawPassthroughAndPreservesFullSpanOrder() {
        let mem = UserMemory()
        let snap = mem.snapshot()
        let fsaCands = [
            makeFsa(text: "对", score: -1.0, consumed: 2),
            makeFsa(text: "对了", score: -1.5, consumed: 3),
        ]
        let fallbackFullSpan = [
            Candidate(
                text: "对了",
                rawCode: "dvl",
                score: -9.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "dvl", text: "对了", isEnglish: false)],
                consumedCodeLength: 3
            ),
            Candidate(
                text: "dvl",
                rawCode: "dvl",
                score: -999.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: "dvl", text: "dvl", isEnglish: true)],
                consumedCodeLength: 3
            ),
        ]

        let result = CandidateMerger.merge(
            fsaCands: fsaCands,
            subEditFsa: [],
            fallbackFullSpan: fallbackFullSpan,
            rawCode: "dvl",
            rawLower: "dvl",
            context: TypingContext(),
            memSnap: snap,
            rescorerBudget: 8,
            hasUnknownEn: { $0 == "dvl" },
            userContextMargin: { _, _, _ in 0.0 }
        )

        XCTAssertFalse(result.verifiedLexiconFullSpan.contains("dvl"))
        XCTAssertTrue(result.verifiedLexiconFullSpan.contains("对了"))
        XCTAssertEqual(result.mergedFsa.first?.text, "对了")
    }

    // MARK: - CandidateFeatures & SafetyPolicy Tests

    func testCandidateFeaturesCalibratedAndEmptyContextUnigramScoring() {
        let weights = [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80]
        let zhidao = CandidateFeatures(
            decoderScore: 1.44,
            rescorerScore: -15.52,
            lexScore: 0.0,
            lexiconPrior: -8.54,
            hasEn: false,
            nSwitches: 0,
            nSpaces: 0,
            textLength: 2,
            cnRatio: 1.0,
            userMargin: 0.0,
            topicCache: 0.0,
            userFreqBoost: 0.0,
            appPriorDelta: 0.0,
            hotwordBoost: 0.0,
            workspaceBoost: 0.0,
            typoPenalty: 0.0
        )
        let zhidaoUntil = CandidateFeatures(
            decoderScore: 1.48,
            rescorerScore: -12.48,
            lexScore: 0.0,
            lexiconPrior: -10.14,
            hasEn: false,
            nSwitches: 0,
            nSpaces: 0,
            textLength: 2,
            cnRatio: 1.0,
            userMargin: 0.0,
            topicCache: 0.0,
            userFreqBoost: 0.0,
            appPriorDelta: 0.0,
            hotwordBoost: 0.0,
            workspaceBoost: 0.0,
            typoPenalty: 0.0
        )

        let calibrator = CalibratorConfig(weights: weights)
        // Without empty-context unigram calibration, <bos>-only Stage-2 rescorer starter bias prefers "直到".
        XCTAssertGreaterThan(
            zhidaoUntil.totalScore(calibrator: calibrator, mode: .rescored, emptyContextUnigramActive: false),
            zhidao.totalScore(calibrator: calibrator, mode: .rescored, emptyContextUnigramActive: false)
        )
        // With empty-context unigram calibration, MmapLexicon frequency prior cleanly prefers "知道".
        XCTAssertGreaterThan(
            zhidao.totalScore(calibrator: calibrator, mode: .rescored, emptyContextUnigramActive: true),
            zhidaoUntil.totalScore(calibrator: calibrator, mode: .rescored, emptyContextUnigramActive: true)
        )
    }

    func testSafetyPolicyCnHijackGuardAndTierHierarchy() {
        let fcEn = makeFsa(text: "name", score: -9.0, hasEn: true, consumed: 4)
        let blocked = SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcEn,
            decoderEnMargin: -10.4,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .balanced,
            isKnownCleanEn: true
        )
        XCTAssertTrue(blocked)

        let blockedEarlyExit = SafetyPolicy.isCnHijackBlocked(
            isRescored: false,
            isEarlyExitHead: true,
            top1IsPureCn: true,
            fc: fcEn,
            decoderEnMargin: -10.4,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .balanced,
            isKnownCleanEn: true
        )
        XCTAssertTrue(blockedEarlyExit)

        let exemptEnHeavy = SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcEn,
            decoderEnMargin: -10.4,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .englishHeavy,
            isKnownCleanEn: true
        )
        XCTAssertFalse(exemptEnHeavy)

        // 5-tier hierarchy: exact hotword (0) < rescored clean (1) < unverified short splice (2) < CN-hijack-blocked (3) < forgotten (4)
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: true, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: 10.0, isTwoKey: false,
                isVerifiedLex: true, isKnownCleanEn: true, isUserHotword: true, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 4, cnRatio: 0.0
            ),
            0
        )
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: -19.0, isTwoKey: false,
                isVerifiedLex: false, isKnownCleanEn: false, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 4, cnRatio: 0.33
            ),
            2
        )
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: -110.0, isTwoKey: false,
                isVerifiedLex: true, isKnownCleanEn: true, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 4, cnRatio: 0.0
            ),
            3
        )
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: true, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: false, isEarlyExitHead: false, score: -50.0, isTwoKey: false,
                isVerifiedLex: true, isKnownCleanEn: false, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 4, cnRatio: 1.0
            ),
            4
        )
    }

    // MARK: - ModelAssetManifest Tests

    func testModelAssetManifestVerificationAndStrictModeBehavior() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixed-manifest-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // 1. Missing manifest -> .missing (healthy for strict mode)
        let missingStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        XCTAssertEqual(missingStatus, .missing)
        XCTAssertTrue(missingStatus.isHealthyForStrictMode)

        // 2. Write tracked files & matching manifest -> .verified
        var checksums: [String: String] = [:]
        for fname in ModelAssetManifest.trackedAssetFiles {
            let fileURL = tmpDir.appendingPathComponent(fname)
            try Data("fixture-\(fname)".utf8).write(to: fileURL)
            checksums[fname] = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: fileURL))
        }
        let manifest = ModelAssetManifest(
            schemaVersion: 1,
            decoderVersion: "decoder-v1",
            rescorerVersion: "hunyuan-16l-v1",
            featureSchemaVersion: 2,
            checksums: checksums
        )
        let encoded = try JSONEncoder().encode(manifest)
        try encoded.write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))

        let verifiedStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        XCTAssertEqual(verifiedStatus, .verified(manifest))
        XCTAssertTrue(verifiedStatus.isHealthyForStrictMode)

        // 3. Corrupt calibrator.json -> .mismatch (unhealthy for strict mode)
        try Data("tampered".utf8).write(to: tmpDir.appendingPathComponent("calibrator.json"))
        let mismatchStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        if case .mismatch(_, let issues) = mismatchStatus {
            XCTAssertTrue(issues.contains(where: { $0.contains("calibrator.json") }))
        } else {
            XCTFail("Expected .mismatch, got \(mismatchStatus)")
        }
        XCTAssertFalse(mismatchStatus.isHealthyForStrictMode)
    }

    func testLiveNeuralEngineAssetManifestStrictAndProductionModes() throws {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL) else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.setPhoneticMap(mmap.buildSingleCharPhoneticMap())
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixed-live-manifest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let assets = [
            "decoder.mlmodelc",
            "rescorer.mlmodelc",
            "decoder_vocab.json",
            "decoder_lexicon.bin",
            "calibrator.json",
            "rescorer_tokenizer.json",
        ]
        for name in assets {
            try FileManager.default.createSymbolicLink(
                at: tmpDir.appendingPathComponent(name),
                withDestinationURL: modelsDir.appendingPathComponent(name)
            )
        }

        var checksums: [String: String] = [:]
        for tracked in ModelAssetManifest.trackedAssetFiles {
            checksums[tracked] = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: modelsDir.appendingPathComponent(tracked)))
        }
        let validManifest = ModelAssetManifest(
            schemaVersion: 1,
            decoderVersion: "stage1-live",
            rescorerVersion: "hunyuan-16l-live",
            featureSchemaVersion: 2,
            checksums: checksums
        )
        try JSONEncoder().encode(validManifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))

        guard let verifiedEngine = NeuralEngine(modelDirectory: tmpDir, fallback: fallback, userMemory: mem, strictAssets: true) else {
            XCTFail("Expected NeuralEngine to initialize with verified manifest in strict mode")
            return
        }
        XCTAssertEqual(verifiedEngine.assetManifestStatus, .verified(validManifest))

        // Introduce checksum mismatch in manifest.json
        var badChecksums = checksums
        badChecksums["calibrator.json"] = String(repeating: "0", count: 64)
        let badManifest = ModelAssetManifest(
            schemaVersion: 1,
            decoderVersion: "stage1-live",
            rescorerVersion: "hunyuan-16l-live",
            featureSchemaVersion: 2,
            checksums: badChecksums
        )
        try JSONEncoder().encode(badManifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))

        // Strict mode must return nil on mismatch
        XCTAssertNil(NeuralEngine(modelDirectory: tmpDir, fallback: fallback, userMemory: mem, strictAssets: true))

        // Production mode (strictAssets: false) must allow boot and expose .mismatch(...)
        guard let prodEngine = NeuralEngine(modelDirectory: tmpDir, fallback: fallback, userMemory: mem, strictAssets: false) else {
            XCTFail("Production mode must degrade gracefully on manifest mismatch")
            return
        }
        if case .mismatch(_, let issues) = prodEngine.assetManifestStatus {
            XCTAssertTrue(issues.contains(where: { $0.contains("calibrator.json") }))
        } else {
            XCTFail("Expected .mismatch status on production NeuralEngine, got \(prodEngine.assetManifestStatus)")
        }
    }

    // MARK: - Live NeuralEngine Cooperative Cancellation & Real Session Bug Tests

    func testLiveNeuralEngineCooperativeCancellationAndSess41AndSess60() throws {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL) else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        lex.setPhoneticMap(mmap.buildSingleCharPhoneticMap())
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        guard let neural = NeuralEngine(modelDirectory: modelsDir, fallback: fallback, userMemory: mem) else {
            XCTFail("Failed to instantiate live NeuralEngine")
            return
        }

        // 1. Pre-Stage-1 cooperative cancellation returns empty immediately without ANE work.
        let (preStage1Cands, preStage1Timings) = neural.decodeWithTimings(
            rawCode: "nihk",
            context: TypingContext(),
            limit: 5,
            isCancelled: { true }
        )
        XCTAssertTrue(preStage1Cands.isEmpty)
        XCTAssertEqual(preStage1Timings.stage1AneNs, 0)
        XCTAssertEqual(preStage1Timings.rescorerNs, 0)

        // 2. Pre-Stage-2 cooperative cancellation (false before Stage-1, true before Stage-2) skips Rescorer.
        final class Counter: @unchecked Sendable { var calls = 0 }
        let counter = Counter()
        let (preStage2Cands, preStage2Timings) = neural.decodeWithTimings(
            rawCode: "yiyi",
            context: TypingContext(),
            limit: 5,
            isCancelled: {
                counter.calls += 1
                return counter.calls >= 2
            }
        )
        XCTAssertTrue(preStage2Cands.isEmpty)
        XCTAssertGreaterThan(preStage2Timings.stage1AneNs, 0)
        XCTAssertEqual(preStage2Timings.rescorerNs, 0)

        // 3. sess_41: forget("name", "那么") -> decode("name") must return "name" (not "na么"),
        //    and selecting "那么" afterward restores "那么" to Top-1.
        neural.forgetSelection(rawCode: "name", selectedText: "那么")
        let afterForget = neural.decode(rawCode: "name", context: TypingContext(), limit: 5)
        XCTAssertEqual(afterForget.first?.text, "name", "sess_41: expected 'name' at Top-1 after forgetting '那么', got \(afterForget.map(\.text))")

        neural.recordSelectionWithFeedback(
            rawCode: "name",
            chosenText: "那么",
            skippedTopTexts: ["name"],
            precedingText: "",
            appPrior: .balanced
        )
        let afterReselect = neural.decode(rawCode: "name", context: TypingContext(), limit: 5)
        XCTAssertEqual(afterReselect.first?.text, "那么", "sess_41: expected '那么' restored at Top-1, got \(afterReselect.map(\.text))")

        // 4. sess_60: 4x select("vi", "只") -> decode("vidc") must still return "知道" (not "直到").
        for _ in 0..<4 {
            neural.recordSelectionWithFeedback(
                rawCode: "vi",
                chosenText: "只",
                skippedTopTexts: ["之"],
                precedingText: "",
                appPrior: .balanced
            )
        }
        let vidcAfter = neural.decode(rawCode: "vidc", context: TypingContext(), limit: 5)
        XCTAssertEqual(vidcAfter.first?.text, "知道", "sess_60: expected '知道' at Top-1, got \(vidcAfter.map(\.text))")
    }

    func testContextAwareEnglishHeavyGuardAndRejectedSpliceDemotion() {
        let fcSingleEn = makeFsa(text: "code", score: -11.4, hasEn: true, consumed: 4)
        let fcMultiEn = makeFsa(text: "name do", score: -0.66, hasEn: true, consumed: 6, nSpaces: 1)

        // 1. After CJK in englishHeavy without memory/topic/hotword, a deeply lagging EN candidate is blocked.
        XCTAssertTrue(SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcSingleEn,
            decoderEnMargin: -12.4,
            stage1DecoderScore: -11.4,
            bestCnDecoder: 1.0,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .englishHeavy,
            isKnownCleanEn: true,
            precedingEndsWithCJK: true
        ))

        // 2. After CJK in englishHeavy, a competitive Stage-1 EN candidate (margin >= -2.5) stays exempt.
        let fcCompetitiveEn = makeFsa(text: "AI", score: -6.82, hasEn: true, consumed: 2)
        XCTAssertFalse(SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcCompetitiveEn,
            decoderEnMargin: -0.05,
            stage1DecoderScore: -6.82,
            bestCnDecoder: -6.77,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .englishHeavy,
            isKnownCleanEn: true,
            precedingEndsWithCJK: true
        ))

        // 3. After CJK in englishHeavy, an ungenerated fallback EN candidate (stage1DecoderScore == nil) is blocked.
        let fcInjectedDiff = makeFsa(text: "diff", score: -1.5, hasEn: true, consumed: 4)
        XCTAssertTrue(SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcInjectedDiff,
            decoderEnMargin: -1e9,
            stage1DecoderScore: nil,
            bestCnDecoder: 0.15,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .englishHeavy,
            isKnownCleanEn: true,
            precedingEndsWithCJK: true
        ))

        // 4. Multi-word pure-EN splices (`nSpaces > 0`) are never exempted by englishHeavy.
        XCTAssertTrue(SafetyPolicy.isCnHijackBlocked(
            isRescored: true,
            top1IsPureCn: true,
            fc: fcMultiEn,
            decoderEnMargin: -3.0,
            stage1DecoderScore: -4.0,
            bestCnDecoder: -1.0,
            cnHijackMargin: -1.0,
            isUserHotword: false,
            isWorkspaceSafe: false,
            userMargin: 0.0,
            topicCache: 0.0,
            appPrior: .englishHeavy,
            isKnownCleanEn: true,
            precedingEndsWithCJK: false
        ))

        // 5. CandidateFeatures.extract: bare short EN after CJK in englishHeavy gets 0.0 appPriorDelta;
        //    with topicCache > 0 or ASCII context it keeps +2.1; multi-word pure-EN splice gets 0.0.
        let cjkCtx = TypingContext(precedingText: "先在本地", appPrior: .englishHeavy)
        let asciiCtx = TypingContext(precedingText: "let ", appPrior: .englishHeavy)
        let bareAfterCjk = CandidateFeatures.extract(
            fc: fcSingleEn, rescorerScore: -10.0, lexiconPrior: nil, segments: [], rawCode: "code",
            context: cjkCtx, isKnownCleanEn: true, isUserHotword: false, isExactUserHotword: false,
            isWorkspaceSafe: false, enableTypoRescue: false, forgotten: false,
            userMargin: 0.0, topicCache: 0.0, userBoostCount: 0
        )
        XCTAssertEqual(bareAfterCjk.appPriorDelta, 0.0, accuracy: 1e-9)

        let topicBackedAfterCjk = CandidateFeatures.extract(
            fc: fcSingleEn, rescorerScore: -10.0, lexiconPrior: nil, segments: [], rawCode: "code",
            context: cjkCtx, isKnownCleanEn: true, isUserHotword: false, isExactUserHotword: false,
            isWorkspaceSafe: false, enableTypoRescue: false, forgotten: false,
            userMargin: 0.0, topicCache: 0.6, userBoostCount: 0
        )
        XCTAssertEqual(topicBackedAfterCjk.appPriorDelta, 2.1, accuracy: 1e-9)

        let afterAscii = CandidateFeatures.extract(
            fc: fcSingleEn, rescorerScore: -10.0, lexiconPrior: nil, segments: [], rawCode: "code",
            context: asciiCtx, isKnownCleanEn: true, isUserHotword: false, isExactUserHotword: false,
            isWorkspaceSafe: false, enableTypoRescue: false, forgotten: false,
            userMargin: 0.0, topicCache: 0.0, userBoostCount: 0
        )
        XCTAssertEqual(afterAscii.appPriorDelta, 2.1, accuracy: 1e-9)

        let multiEnFeatures = CandidateFeatures.extract(
            fc: fcMultiEn, rescorerScore: -18.0, lexiconPrior: nil, segments: [], rawCode: "namedo",
            context: asciiCtx, isKnownCleanEn: true, isUserHotword: false, isExactUserHotword: false,
            isWorkspaceSafe: false, enableTypoRescue: false, forgotten: false,
            userMargin: 0.0, topicCache: 0.0, userBoostCount: 0
        )
        XCTAssertEqual(multiEnFeatures.appPriorDelta, 0.0, accuracy: 1e-9)

        // 6. SafetyPolicy.classifyTier demotes rescorer-rejected multi-word pure-EN splices to Tier 2.
        XCTAssertEqual(
            SafetyPolicy.classifyTier(
                forgotten: false, isIncomplete: false, isExactUserHotword: false, userMargin: 0.0,
                isRescored: true, isEarlyExitHead: false, score: -14.6, isTwoKey: false,
                isVerifiedLex: false, isKnownCleanEn: true, isUserHotword: false, isWorkspaceSafe: false,
                isTypoRescue: false, topicCache: 0.0, hasUserBoost: false, rawCodeLength: 6, cnRatio: 0.0,
                isRescorerRejectedHybrid: true
            ),
            2
        )
    }

    func testLanguageIntentClassifierAndLongClauseEnMergeBudgetProtection() {
        // 1. Classifier probability ordering: ASCII + Shift + englishHeavy >> balanced CJK >> chineseHeavy CJK
        let strongEn = LanguageIntentClassifier.estimate(LanguageIntentInputs(
            rawCode: "Go",
            precedingText: "use ",
            appPrior: .englishHeavy,
            hasExactLexiconEn: true,
            hasExactLexiconCn: true,
            hasUserEnMemory: false,
            hasActiveEnTopic: true,
            hasWorkspaceEnMatch: false,
            stage1EnMargin: 1.5
        ))
        let pureCn = LanguageIntentClassifier.estimate(LanguageIntentInputs(
            rawCode: "nihk",
            precedingText: "我们今天",
            appPrior: .chineseHeavy,
            hasExactLexiconEn: false,
            hasExactLexiconCn: true,
            hasUserEnMemory: false,
            hasActiveEnTopic: false,
            hasWorkspaceEnMatch: false,
            stage1EnMargin: -5.0
        ))
        XCTAssertGreaterThan(strongEn.englishProbability, 0.9)
        XCTAssertTrue(strongEn.shouldProtectEnRescorerSlot)
        XCTAssertLessThan(pureCn.englishProbability, 0.15)
        XCTAssertFalse(pureCn.shouldProtectEnRescorerSlot)
        XCTAssertTrue(pureCn.shouldProtectCnRescorerSlot)

        // 2. CandidateMerger promotes a clean Stage-1 mixed-EN hypothesis sitting outside headKeep (rank 6)
        //    into the Stage-2 rescorer budget (<= 8) when the head is purely Chinese.
        let mem = UserMemory()
        let snap = mem.snapshot()
        let rawCode = "tsbmyibccole"
        let fsa: [NeuralEngine.FsaCandidate] = [
            makeFsa(text: "通编译报错了", score: 0.2, consumed: rawCode.count),
            makeFsa(text: "同编译报错了", score: 0.0, consumed: rawCode.count),
            makeFsa(text: "统编译报错了", score: -0.2, consumed: rawCode.count),
            makeFsa(text: "痛编译报错了", score: -0.4, consumed: rawCode.count),
            makeFsa(text: "铜编译报错了", score: -0.6, consumed: rawCode.count),
            makeFsa(text: "童编译报错了", score: -0.8, consumed: rawCode.count),
            makeFsa(text: "TS 编译报错了", score: -1.05, hasEn: true, consumed: rawCode.count, nSwitches: 1, nSpaces: 1, cnRatio: 0.6),
        ]
        let merged = CandidateMerger.merge(
            fsaCands: fsa,
            subEditFsa: [],
            fallbackFullSpan: [],
            rawCode: rawCode,
            rawLower: rawCode,
            context: TypingContext(precedingText: "", appPrior: .balanced),
            memSnap: snap,
            rescorerBudget: 8,
            hasUnknownEn: { _ in false },
            userContextMargin: { _, _, _ in 0.0 }
        )
        let enIdx = merged.mergedFsa.firstIndex(where: { $0.text == "TS 编译报错了" })
        XCTAssertNotNil(enIdx)
        XCTAssertLessThan(enIdx ?? 99, 8, "Clean mixed-EN hypothesis should be promoted into Stage-2 rescorer budget")
    }

    func testModelAssetManifestVerifiesBundleDirectories() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("manifest_dir_test_\(UUID().uuidString)")
        let bundleDir = tmpDir.appendingPathComponent("decoder.mlmodelc")
        try fm.createDirectory(at: bundleDir.appendingPathComponent("weights"), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let weightFile = bundleDir.appendingPathComponent("weights/weight.bin")
        try Data("v1-weights".utf8).write(to: weightFile)
        try Data("{\"net\":1}".utf8).write(to: bundleDir.appendingPathComponent("model.mil"))

        let bundleHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: bundleDir))
        let manifest = ModelAssetManifest(
            decoderVersion: "v1",
            rescorerVersion: "v1",
            checksums: ["decoder.mlmodelc": bundleHash]
        )
        let manifestData = try JSONEncoder().encode(manifest)
        try manifestData.write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))

        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: tmpDir), .verified(manifest))

        // Mutating a file inside `.mlmodelc` must be caught as a checksum mismatch.
        try Data("v2-tampered".utf8).write(to: weightFile)
        if case .mismatch(_, let issues) = ModelAssetManifest.loadAndVerify(in: tmpDir) {
            XCTAssertTrue(issues.contains(where: { $0.contains("decoder.mlmodelc") && $0.contains("mismatch") }))
        } else {
            XCTFail("Expected manifest mismatch after mutating .mlmodelc directory contents")
        }
    }

    func testCalibratorConfigStrictV2DecodingAndExtraWeightsScoring() throws {
        // 1. Legacy v1 calibrator JSON without `extra_weights` must fail decoding.
        let v1JSON = """
        {
          "feature_names": ["p1_score","p2_unnorm_lp","lex_score","has_en","n_switches","n_spaces","char_len","cn_ratio"],
          "weights": [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80],
          "cn_hijack_margin": -1.0
        }
        """
        XCTAssertThrowsError(try JSONDecoder().decode(CalibratorConfig.self, from: Data(v1JSON.utf8)))

        // 2. Partial `extra_weights` missing required keys must also fail decoding.
        let partialJSON = """
        {
          "weights": [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80],
          "cn_hijack_margin": -1.0,
          "extra_weights": { "lang_prior_en": 0.5 }
        }
        """
        XCTAssertThrowsError(try JSONDecoder().decode(CalibratorConfig.self, from: Data(partialJSON.utf8)))

        // 3. Corrupt weights array length must fail decoding so strictAssets rejects broken files.
        let badJSON = #"{"weights":[0.5, 0.5],"cn_hijack_margin":-1.0,"extra_weights":{"lang_prior_en":0,"lang_prior_non_cn":0,"verified_lex":0,"known_clean_en":0,"cjk_ctx_en":0,"empty_ctx_rescorer_scale":0.2,"empty_ctx_lex_prior_weight":0.7,"app_prior_scale":1.0}}"#
        XCTAssertThrowsError(try JSONDecoder().decode(CalibratorConfig.self, from: Data(badJSON.utf8)))

        // 4. Full v2 calibrator JSON decodes cleanly and modulates EN vs CN via languagePrior & cjkCtxEn.
        let v2JSON = """
        {
          "weights": [0.65, 0.75, 0.0, 0.60, 0.0, -0.12, 0.02, -0.80],
          "cn_hijack_margin": -1.0,
          "extra_weights": {
            "lang_prior_en": 1.6,
            "lang_prior_non_cn": 0.0,
            "verified_lex": 0.4,
            "known_clean_en": 0.0,
            "cjk_ctx_en": -0.5,
            "empty_ctx_rescorer_scale": 0.2,
            "empty_ctx_lex_prior_weight": 0.7,
            "app_prior_scale": 0.8
          }
        }
        """
        let v2 = try JSONDecoder().decode(CalibratorConfig.self, from: Data(v2JSON.utf8))
        XCTAssertEqual(v2.langPriorEnWeight, 1.6, accuracy: 1e-9)
        XCTAssertEqual(v2.verifiedLexWeight, 0.4, accuracy: 1e-9)
        XCTAssertEqual(v2.cjkCtxEnWeight, -0.5, accuracy: 1e-9)
        XCTAssertEqual(v2.appPriorScale, 0.8, accuracy: 1e-9)

        let enLowPrior = CandidateFeatures(
            decoderScore: -3.0, rescorerScore: -5.0, lexScore: 0.0,
            hasEn: true, nSwitches: 0, nSpaces: 0, textLength: 4, cnRatio: 0.0,
            userMargin: 0.0, topicCache: 0.0, userFreqBoost: 0.0, appPriorDelta: 1.0,
            hotwordBoost: 0.0, workspaceBoost: 0.0, typoPenalty: 0.0,
            languagePrior: 0.10, isVerifiedLex: true, isKnownCleanEn: true, precedingEndsWithCJK: true
        )
        let enHighPrior = CandidateFeatures(
            decoderScore: -3.0, rescorerScore: -5.0, lexScore: 0.0,
            hasEn: true, nSwitches: 0, nSpaces: 0, textLength: 4, cnRatio: 0.0,
            userMargin: 0.0, topicCache: 0.0, userFreqBoost: 0.0, appPriorDelta: 1.0,
            hotwordBoost: 0.0, workspaceBoost: 0.0, typoPenalty: 0.0,
            languagePrior: 0.90, isVerifiedLex: true, isKnownCleanEn: true, precedingEndsWithCJK: false
        )
        let sLow = enLowPrior.totalScore(calibrator: v2, mode: .rescored)
        let sHigh = enHighPrior.totalScore(calibrator: v2, mode: .rescored)
        XCTAssertGreaterThan(sHigh - sLow, 1.7)
    }
}
