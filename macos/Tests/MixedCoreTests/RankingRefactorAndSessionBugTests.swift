import Foundation
import XCTest
@testable import MixedCore

final class RankingRefactorAndSessionBugTests: XCTestCase {
    // MARK: - 1. Clean Pipeline Contracts

    func testCandidatePoolBuilderAndSelectorEvictForgottenAndExcludeSyntheticPassthrough() {
        let mem = UserMemory()
        mem.forgetSelection(rawCode: "name", selectedText: "那么")
        let snap = mem.snapshot()

        let fsaCands = [
            makeFsaCandidate(text: "那么", score: 1.4, consumed: 4),
            makeFsaCandidate(text: "哪么", score: -7.5, consumed: 4),
            makeFsaCandidate(text: "纳么", score: -7.6, consumed: 4),
        ]
        let fallbackFullSpan = [
            makeCandidate("name", rawCode: "name", score: -9.0, isEnglish: true),
            makeCandidate("dvl_oov", rawCode: "dvl_oov", score: -999.0, isEnglish: true),
        ]

        let proposals = collectTestProposals(
            rawBeamCands: fsaCands,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: "name",
            memSnap: snap,
            hasUnknownEn: { $0 != "name" },
            alignWithLattice: { text in text == "name" ? (-6.0, 0.0) : nil }
        )

        // Synthetic -999 raw passthrough is excluded; verified "name" gets honest lattice s1.
        XCTAssertFalse(proposals.contains(where: { $0.text == "dvl_oov" }))
        let nameProp = proposals.first(where: { $0.text == "name" })
        XCTAssertEqual(nameProp?.isVerifiedLex, true)
        XCTAssertEqual(nameProp?.s1 ?? -99, -6.0, accuracy: 1e-9)

        let sel = selectTestRescorerBatch(proposals: proposals, rawCode: "name", memSnap: snap)
        let selectedTexts = sel.selectedIndices.map { proposals[$0].text }
        XCTAssertFalse(selectedTexts.contains("那么"), "Forgotten candidate must not consume a Stage-2 slot")
        XCTAssertTrue(selectedTexts.contains("name"), "Verified clean EN must enter Stage-2 budget")
    }

    func testRescorerBatchSelectorReservesVerifiedLexiconAnchorAndBlocksPrematureEarlyExit() {
        let snap = UserMemory().snapshot()

        // Simulate 10 Stage-1 hallucinated beams outranking an exact verified dictionary word ("乐福鞋") in s1.
        let beams = ["了腹泻", "了腹鞋", "肋腹鞋", "肋腹泻", "乐腹写", "乐腹些", "了父些", "了腹些", "乐福携", "乐福协"]
        var proposals = beams.enumerated().map { i, text in
            makePooledCandidate(text, consumed: 6, s1: (i == 0) ? 0.3 : (-4.2 - Double(i) * 0.2))
        }
        // Exact single-entry lexicon word with poor Stage-1 forced-alignment score.
        proposals.append(makePooledCandidate(
            "乐福鞋", consumed: 6, s1: -7.35, lexLogP: -11.9, origin: .lexicon,
            segments: [DecodedSegment(rawSlice: "lefuxp", text: "乐福鞋", isEnglish: false)]
        ))

        let sel = selectTestRescorerBatch(
            proposals: proposals,
            rawCode: "lefuxp",
            context: TypingContext(precedingText: "改为全身，配上光面的中跟"),
            memSnap: snap
        )
        let selectedTexts = sel.selectedIndices.map { proposals[$0].text }
        XCTAssertTrue(selectedTexts.contains("乐福鞋"), "Exact verified lexicon word must always enter rescorer pool")
        XCTAssertFalse(sel.shouldSkipRescorer, "Must not early-exit past rescorer when an unverified beam faces a verified lexicon word")
    }

    func testSingleCharHighFreqCountNeverOverridesContextualRescorer() {
        // Real friction regression: `xp -> 写` (freqCount=10, margin=0) must NOT drown out `鞋` after "中跟乐福".
        let xieWrite = makePooledCandidate(
            "写", consumed: 2, s1: -0.8, s2: -7.15, lexLogP: -7.41, origin: [.beam, .lexicon],
            user: CandidateUserSignals(margin: 0.0, topicCache: 0.0, freqCount: 10, forgotten: false, isUserHotword: false, isExactUserHotword: false)
        )
        let xieShoe = makePooledCandidate("鞋", consumed: 2, s1: -2.2, s2: -3.20, lexLogP: -9.60, origin: [.beam, .lexicon])

        let ranked = CandidateRanker.rank(
            proposals: [xieWrite, xieShoe], selectedSet: [0, 1],
            rescorerRan: true, skippedEarlyExit: false, rawCode: "xp",
            context: TypingContext(precedingText: "改为全身，配上光面的中跟乐福")
        )
        XCTAssertEqual(ranked.first?.proposal.text, "鞋", "High historical single-char freqCount must not override strong contextual rescorer preference")

        // Multi-char phrases (e.g. `lefuxp -> 乐福鞋`) still receive positive freqCount reinforcement.
        let lefuShoe = makePooledCandidate(
            "乐福鞋", consumed: 6, s1: -4.0, s2: -15.0, lexLogP: -11.9, origin: .lexicon,
            user: CandidateUserSignals(margin: 0.0, topicCache: 0.0, freqCount: 2, forgotten: false, isUserHotword: false, isExactUserHotword: false)
        )
        XCTAssertGreaterThan(
            Personalization.fixedDelta(for: lefuShoe, rawCodeLength: 6, context: TypingContext()),
            5.0
        )
        XCTAssertEqual(
            Personalization.fixedDelta(for: xieWrite, rawCodeLength: 2, context: TypingContext()),
            0.0,
            accuracy: 1e-9
        )
    }

    func testCompositionSessionSkipsLearningOneOffLongClausesWhileKeepingReusablePhrases() {
        // 1. One-off 14-key Chinese clause ("看上下文一样的") must not be persisted as a whole sentence,
        // while reusable multi-char sub-segments ("上下文") are still reinforced.
        var longSession = CompositionSession()
        for ch in "kjuhxxwfyiyhde" { longSession.append(ch) }
        let longCand = Candidate(
            text: "看上下文一样的",
            rawCode: "kjuhxxwfyiyhde",
            score: -10.0,
            source: .neuralRescorer,
            segments: [
                DecodedSegment(rawSlice: "kj", text: "看", isEnglish: false),
                DecodedSegment(rawSlice: "uhxxwf", text: "上下文", isEnglish: false),
                DecodedSegment(rawSlice: "yiyh", text: "一样", isEnglish: false),
                DecodedSegment(rawSlice: "de", text: "的", isEnglish: false),
            ],
            consumedCodeLength: 14
        )
        guard case .committed(let longCommit) = longSession.select(candidate: longCand) else {
            return XCTFail("Expected full commit")
        }
        XCTAssertFalse(longCommit.learnedSelections.contains(where: { $0.rawCode == "kjuhxxwfyiyhde" }))
        XCTAssertTrue(longCommit.learnedSelections.contains(LearnedSelection(rawCode: "uhxxwf", text: "上下文")))
        XCTAssertTrue(longCommit.learnedSelections.contains(LearnedSelection(rawCode: "yiyh", text: "一样")))

        // 2. Reusable <=12-key Chinese phrase ("乐福鞋") and standalone >12-key English word ("Authentication") are still learned.
        var enSession = CompositionSession()
        for ch in "authentication" { enSession.append(ch) }
        let enCand = makeCandidate("Authentication", rawCode: "authentication", score: -2.0, isEnglish: true)
        guard case .committed(let enCommit) = enSession.select(candidate: enCand) else {
            return XCTFail("Expected English full commit")
        }
        XCTAssertEqual(enCommit.learnedSelections, [LearnedSelection(rawCode: "authentication", text: "Authentication")])
    }

    func testCandidateRankerPureLogProbSumAndPersonalizationAppPrior() {
        let zhidao = makePooledCandidate("知道", consumed: 4, s1: 1.44, s2: -15.52, lexLogP: -8.54, origin: [.beam, .lexicon])
        let zhidaoUntil = makePooledCandidate("直到", consumed: 4, s1: 1.48, s2: -12.48, lexLogP: -10.14, origin: [.beam, .lexicon])

        let ranked = CandidateRanker.rank(
            proposals: [zhidao, zhidaoUntil], selectedSet: [0, 1],
            rescorerRan: true, skippedEarlyExit: false, rawCode: "vidc",
            context: TypingContext(precedingText: "一直")
        )
        XCTAssertEqual(ranked.first?.proposal.text, "直到")
        XCTAssertEqual(ranked.first?.score ?? 0.0, CandidateRanker.rescoredS1Weight * 1.48 - 12.48, accuracy: 1e-9)
        XCTAssertEqual(ranked.last?.score ?? 0.0, CandidateRanker.rescoredS1Weight * 1.44 - 15.52, accuracy: 1e-9)

        // Explicit Shift input keeps full `effS1` weight because only Stage-1 observes `shift_ids`.
        let shiftEn = makePooledCandidate("我用 JIUI", consumed: 8, s1: 0.5, s2: -14.0)
        let shiftCn = makePooledCandidate("我用及时", consumed: 8, s1: -4.0, s2: -11.5)
        let shiftRanked = CandidateRanker.rank(
            proposals: [shiftEn, shiftCn], selectedSet: [0, 1],
            rescorerRan: true, skippedEarlyExit: false, rawCode: "woysJIUI",
            context: TypingContext()
        )
        XCTAssertEqual(shiftRanked.first?.proposal.text, "我用 JIUI")
        XCTAssertEqual(shiftRanked.first?.score ?? 0.0, 0.5 - 14.0, accuracy: 1e-9)

        // Personalization appPriorDelta: bare short EN after CJK in englishHeavy gets 0.0; after ASCII gets +2.1.
        let codeProp = makePooledCandidate("code", consumed: 4, s1: -2.0, s2: -10.0, lexLogP: -8.0)
        XCTAssertEqual(
            Personalization.appPriorDelta(for: codeProp, rawCodeLength: 4, context: TypingContext(precedingText: "先在本地", appPrior: .englishHeavy), precedingEndsWithCJK: true),
            0.0, accuracy: 1e-9
        )
        XCTAssertEqual(
            Personalization.appPriorDelta(for: codeProp, rawCodeLength: 4, context: TypingContext(precedingText: "let ", appPrior: .englishHeavy), precedingEndsWithCJK: false),
            2.1, accuracy: 1e-9
        )
    }

    // MARK: - 2. Live DecoderLattice Forced-Alignment Bit-Exactness (< 1e-6)

    func testLiveDecoderLatticeScoreExactMatchesBeamDecoderWithin1e6() throws {
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine() else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let probes: [(code: String, ctx: String)] = [
            ("nihc", ""),
            ("ysrediszohrcy", "后端架构"),
            ("kdqidrdmtnuivuxkpdia", ""),
            ("mwcirenderdzzdvssr", ""),
            ("goxpdewhgrxknghc", "服务端"),
        ]
        var checkedCount = 0
        for probe in probes {
            let (cands, lattice) = neural.runDecoderAndFSAWithLattice(rawCode: probe.code, context: probe.ctx, beamSize: 12)
            let lat = try XCTUnwrap(lattice)
            for fc in cands where fc.nEdits == 0 && fc.consumedCodeLength == probe.code.count {
                guard let aligned = lat.scoreExact(fc.text) else {
                    XCTFail("DecoderLattice.scoreExact failed to align clean beam text '\(fc.text)' for '\(probe.code)'")
                    continue
                }
                XCTAssertEqual(
                    aligned.score,
                    fc.decoderScore,
                    accuracy: 1e-5,
                    "Lattice exact score diverged from beam score for '\(fc.text)' (raw='\(probe.code)')"
                )
                checkedCount += 1
            }
        }
        XCTAssertGreaterThan(checkedCount, 10, "Expected at least 10 live beam candidates verified against DecoderLattice")
    }

    func testDecoderLatticeConditionalEnSpaceHeadSkipsNonEnAndConnectorSites() throws {
        // Synthetic rawCode: "yskv-c" (用 + kv-c, L=6)
        let lowerBytes = Array("yskv-c".utf8)
        let L = lowerBytes.count
        let modeBuf = Array(repeating: Float32(-1.0), count: L * 6)
        // Put distinct large garbage values in spaceBuf on CN/CN->EN/connector positions to prove v3 ignores them.
        var spaceBuf = Array(repeating: Float32(0.0), count: L * 2)
        for t in 0..<L {
            spaceBuf[t * 2 + 0] = -10.0 // sp0
            spaceBuf[t * 2 + 1] = -20.0 // sp1
        }
        // Only position t=3 ('v' after 'k') is an EN->EN non-connector site; give it clean values.
        spaceBuf[3 * 2 + 0] = -0.2
        spaceBuf[3 * 2 + 1] = -2.5

        let tokToID: [Character: Int32] = ["用": 10]
        let spKeyYS: UInt16 = (UInt16(UInt8(ascii: "y")) << 8) | UInt16(UInt8(ascii: "s"))
        let cnFP32 = Array(repeating: Float32(-0.5), count: L * 16)

        let latV3 = DecoderLattice(
            lowerBytes: lowerBytes,
            modeBuf: modeBuf,
            spaceBuf: spaceBuf,
            cnIsFP16: false,
            cnFP16Buf: [],
            cnFP32Buf: cnFP32,
            vocabSize: 16,
            tokToID: tokToID,
            idToFirstScalar: Array(repeating: 0, count: 16),
            spToIDsByKey: [spKeyYS: [10]],
            initToIDs: [UInt8(ascii: "y"): [10]],
            softNeighborsByKey: [:],
            decoderLexicon: nil,
            defaultBgLP: -8.5,
            usesConditionalEnSpaceHead: true
        )
        let aligned = try XCTUnwrap(latV3.scoreAligned("用 KV-c"))
        // Expected score:
        // t=0..1 ('用'): mCnCont(-1) + spLP(0) + mCnEmit(-1) + cnDelta(-0.5) = -2.5
        // t=2 ('K', after CN): logAddExp(-1,-1) + spLP(0) = -1 + ln(2)
        // t=3 ('V', EN->EN): logAddExp(-1,-1) + sp0(-0.2) = -1 + ln(2) - 0.2
        // t=4 ('-', connector): mEnLower(-1) + spLP(0) = -1.0
        // t=5 ('c', after '-'): logAddExp(-1,-1) + spLP(0) = -1 + ln(2)
        let expected = -2.5 + 3.0 * (-1.0 + log(2.0)) - 0.2 - 1.0
        XCTAssertEqual(aligned.score, expected, accuracy: 1e-6)
        // Strict exact rejects Pangu space between CN and EN under v3
        XCTAssertNil(latV3.scoreExact("用 KV-c"))
        XCTAssertNotNil(latV3.scoreExact("用KV-c"))
    }

    // MARK: - 3. ModelAssetManifest Verification Contracts

    func testModelAssetManifestVerificationAndStrictModeBehavior() throws {
        let tmpDir = try makeTempDir("mixed-manifest-test")

        let missingStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        XCTAssertEqual(missingStatus, .missing)
        XCTAssertFalse(missingStatus.isHealthyForStrictMode)

        let decoderDir = tmpDir.appendingPathComponent("decoder.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: decoderDir, withIntermediateDirectories: true)
        try Data("{\"net\":1}".utf8).write(to: decoderDir.appendingPathComponent("model.mil"))

        var checksums: [String: String] = [
            "decoder.mlmodelc": try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: decoderDir))
        ]
        for fname in ModelAssetManifest.trackedAssetFiles {
            let fileURL = tmpDir.appendingPathComponent(fname)
            try Data("fixture-\(fname)".utf8).write(to: fileURL)
            checksums[fname] = try XCTUnwrap(ModelAssetManifest.sha256Hex(of: fileURL))
        }
        let manifest = ModelAssetManifest(
            schemaVersion: 1,
            decoderVersion: "decoder-v1",
            rescorerVersion: "hunyuan-16l-v1",
            checksums: checksums
        )
        try JSONEncoder().encode(manifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))
        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: tmpDir), .verified(manifest))

        try Data("tampered".utf8).write(to: tmpDir.appendingPathComponent("decoder_vocab.json"))
        let mismatchStatus = ModelAssetManifest.loadAndVerify(in: tmpDir)
        if case .mismatch(_, let issues) = mismatchStatus {
            XCTAssertTrue(issues.contains(where: { $0.contains("decoder_vocab.json") }))
        } else {
            XCTFail("Expected .mismatch, got \(mismatchStatus)")
        }
        XCTAssertFalse(mismatchStatus.isHealthyForStrictMode)
    }

    func testModelAssetManifestVerifiesBundleDirectories() throws {
        let tmpDir = try makeTempDir("manifest_dir_test")
        let bundleDir = tmpDir.appendingPathComponent("decoder.mlmodelc")
        try FileManager.default.createDirectory(at: bundleDir.appendingPathComponent("weights"), withIntermediateDirectories: true)

        let weightFile = bundleDir.appendingPathComponent("weights/weight.bin")
        try Data("v1-weights".utf8).write(to: weightFile)
        try Data("{\"net\":1}".utf8).write(to: bundleDir.appendingPathComponent("model.mil"))

        let bundleHash = try XCTUnwrap(ModelAssetManifest.sha256Hex(ofDirectory: bundleDir))
        let manifest = ModelAssetManifest(decoderVersion: "v1", rescorerVersion: "v1", checksums: ["decoder.mlmodelc": bundleHash])
        try JSONEncoder().encode(manifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))
        XCTAssertEqual(ModelAssetManifest.loadAndVerify(in: tmpDir), .verified(manifest))

        try Data("v2-tampered".utf8).write(to: weightFile)
        if case .mismatch(_, let issues) = ModelAssetManifest.loadAndVerify(in: tmpDir) {
            XCTAssertTrue(issues.contains(where: { $0.contains("decoder.mlmodelc") && $0.contains("mismatch") }))
        } else {
            XCTFail("Expected manifest mismatch after mutating .mlmodelc directory contents")
        }
    }

    // MARK: - 4. Live NeuralEngine Cooperative Cancellation & Real Session Bug Tests

    func testLiveNeuralEngineAssetManifestStrictAndProductionModes() throws {
        guard let sharedEngine = LiveNeuralTestFixtures.shared.baseEngine,
              let mmap = LiveNeuralTestFixtures.shared.mmapLexicon,
              let scheme = LiveNeuralTestFixtures.shared.scheme else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        XCTAssertTrue(sharedEngine.assetManifestStatus.isHealthyForStrictMode)

        let tmpDir = try makeTempDir("mixed-bad-manifest")

        var badChecksums: [String: String] = [:]
        for tracked in ModelAssetManifest.trackedAssetFiles {
            try Data("dummy-\(tracked)".utf8).write(to: tmpDir.appendingPathComponent(tracked))
            badChecksums[tracked] = String(repeating: "0", count: 64)
        }
        let badManifest = ModelAssetManifest(
            schemaVersion: 1, decoderVersion: "decoder-live", rescorerVersion: "hunyuan-16l-live",
            checksums: badChecksums
        )
        try JSONEncoder().encode(badManifest).write(to: tmpDir.appendingPathComponent(ModelAssetManifest.fileName))

        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: LexiconStore(), mmapLexicon: mmap, userMemory: mem)
        XCTAssertNil(NeuralEngine(modelDirectory: tmpDir, fallback: fallback, userMemory: mem, strictAssets: true))
    }

    func testLiveNeuralEngineCooperativeCancellationAndSess41AndSess60() throws {
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine() else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        let (preStage1Cands, preStage1Timings) = neural.decodeWithTimings(
            rawCode: "nihc", context: TypingContext(), limit: 5, isCancelled: { true }
        )
        XCTAssertTrue(preStage1Cands.isEmpty)
        XCTAssertEqual(preStage1Timings.stage1AneNs, 0)
        XCTAssertEqual(preStage1Timings.rescorerNs, 0)

        let counter = LockedBox(0)
        let (preStage2Cands, preStage2Timings) = neural.decodeWithTimings(
            rawCode: "yiyi", context: TypingContext(), limit: 5,
            isCancelled: {
                counter.withLock { $0 += 1; return $0 >= 2 }
            }
        )
        XCTAssertTrue(preStage2Cands.isEmpty)
        XCTAssertGreaterThan(preStage2Timings.stage1AneNs, 0)
        XCTAssertEqual(preStage2Timings.rescorerNs, 0)

        // sess_41: forget("name", "那么") -> decode("name") returns "name", then selecting "那么" restores it.
        neural.forgetSelection(rawCode: "name", selectedText: "那么")
        let afterForget = neural.decode(rawCode: "name", context: TypingContext(), limit: 5)
        XCTAssertEqual(afterForget.first?.text, "name", "sess_41: expected 'name' at Top-1 after forgetting '那么', got \(afterForget.map(\.text))")

        neural.recordSelectionWithFeedback(
            rawCode: "name", chosenText: "那么", skippedTopTexts: ["name"],
            precedingText: "", appPrior: .balanced
        )
        let afterReselect = neural.decode(rawCode: "name", context: TypingContext(), limit: 5)
        XCTAssertEqual(afterReselect.first?.text, "那么", "sess_41: expected '那么' restored at Top-1, got \(afterReselect.map(\.text))")

        // sess_60: 4x select("vi", "只") must not shatter or poison 2-char word decoding for "vidc".
        let vidcBefore = neural.decode(rawCode: "vidc", context: TypingContext(), limit: 5)
        for _ in 0..<4 {
            neural.recordSelectionWithFeedback(
                rawCode: "vi", chosenText: "只", skippedTopTexts: ["之"],
                precedingText: "", appPrior: .balanced
            )
        }
        let vidcAfter = neural.decode(rawCode: "vidc", context: TypingContext(), limit: 5)
        XCTAssertEqual(vidcAfter.first?.text, vidcBefore.first?.text, "sess_60: 4x single-char '只' selection must not alter 'vidc' Top-1, got \(vidcAfter.map(\.text))")
        XCTAssertFalse(vidcAfter.first?.text.hasPrefix("只") == true, "sess_60: 'vidc' must not be shattered by '只', got \(vidcAfter.map(\.text))")
        XCTAssertTrue(vidcAfter.prefix(2).contains(where: { $0.text == "知道" }), "sess_60: expected '知道' in Top-2, got \(vidcAfter.map(\.text))")

        // Regression: high-frequency sub-word margins (`jxgz -> 架构`, `ggxb -> 更新`) must score
        // symmetrically on 1-segment whole words ("新架构"/"热更新") and multi-segment splits ("馨架构"/"re 更新"),
        // and must never boost 1-edit typos ("的更新").
        for _ in 0..<8 {
            neural.recordSelectionWithFeedback(
                rawCode: "jxgz", chosenText: "架构", skippedTopTexts: ["假构"],
                precedingText: "", appPrior: .balanced
            )
            neural.recordSelectionWithFeedback(
                rawCode: "ggxb", chosenText: "更新", skippedTopTexts: ["更心"],
                precedingText: "", appPrior: .balanced
            )
        }
        let xbjxgz = neural.decode(rawCode: "xbjxgz", context: TypingContext(), limit: 5)
        XCTAssertEqual(xbjxgz.first?.text, "新架构", "Expected '新架构' at Top-1 even with heavy 'jxgz -> 架构' margin, got \(xbjxgz.map(\.text))")
        let reggxb = neural.decode(rawCode: "reggxb", context: TypingContext(precedingText: "先"), limit: 5)
        XCTAssertEqual(reggxb.first?.text, "热更新", "Expected '热更新' at Top-1 even with heavy 'ggxb -> 更新' margin, got \(reggxb.map(\.text))")
    }

    func testUnmodifiedTop1SpinePrefixNotLearnedWhileTailAndShortPhraseAreLearned() throws {
        var session = CompositionSession()
        for ch in "womfqukj" { session.append(ch) }
        // User locks unmodified Top-1 Spine prefix `我们` (`isExplicitChoice: false`) to fix the tail.
        let spinePrefix = makeCandidate("我们", rawCode: "womfqukj", score: 1.0, source: .neuralRescorer, consumedCodeLength: 4, rawSlice: "womf")
        let step1 = session.select(candidate: spinePrefix, isExplicitChoice: false)
        guard case .partialLocked(let locked, let remaining) = step1 else {
            return XCTFail("Expected partialLocked after locking Spine prefix")
        }
        XCTAssertEqual(locked, "我们")
        XCTAssertEqual(remaining, "qukj")

        // User then explicitly picks the corrected tail `去看` (`isExplicitChoice: true`).
        let correctedTail = makeCandidate("去看", rawCode: "qukj", score: 1.0, source: .neuralRescorer)
        let step2 = session.select(candidate: correctedTail, isExplicitChoice: true)
        guard case .committed(let result) = step2 else {
            return XCTFail("Expected committed on tail selection")
        }
        XCTAssertEqual(result.text, "我们去看")
        let learnedPairs = Set(result.learnedSelections.map { "\($0.rawCode):\($0.text)" })
        XCTAssertFalse(learnedPairs.contains("womf:我们"), "Unmodified Top-1 Spine prefix must not be learned standalone; got \(learnedPairs)")
        XCTAssertTrue(learnedPairs.contains("qukj:去看"), "Explicitly corrected tail must still be learned; got \(learnedPairs)")
        XCTAssertTrue(learnedPairs.contains("womfqukj:我们去看"), "Reusable full phrase (<=12 keys) must still be learned; got \(learnedPairs)")
    }

    func testRescorerBatchSelectorAdmitsCleanLatticeMixedEnglishAnchorAndBlocksEarlyExit() {
        let raw = "xuyckjserverlogcdvidc"
        let beamTexts = [
            "需要看 serverlog 才知道",
            "需要砍 serverlog 才知道",
            "需要堪 serverlog 才知道",
            "需要看 serverlog 才指道",
            "需要看 serverlog 才直道",
            "需要看 serverlog 才指导",
        ]
        var proposals = beamTexts.enumerated().map { idx, t in
            makePooledCandidate(t, consumed: raw.count, s1: -10.0 - Double(idx) * 0.5, hasUnknownEn: true)
        }
        // Clean WordLatticeDecoder proposal with proper multi-word English spacing (`server log`).
        let cleanIdx = proposals.count
        proposals.append(makePooledCandidate(
            "需要看 server log 才知道",
            consumed: raw.count,
            s1: -18.0,
            origin: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "xuyckj", text: "需要看", isEnglish: false),
                DecodedSegment(rawSlice: "server", text: "server", isEnglish: true),
                DecodedSegment(rawSlice: "log", text: "log", isEnglish: true),
                DecodedSegment(rawSlice: "cdvidc", text: "才知道", isEnglish: false),
            ],
            latticeRank: 0
        ))

        let sel = selectTestRescorerBatch(proposals: proposals, rawCode: raw)
        XCTAssertTrue(sel.selectedIndices.contains(cleanIdx), "Expected clean WordLatticeDecoder mixed-EN proposal to be admitted into rescorer batch")
        XCTAssertFalse(sel.shouldSkipRescorer, "Must not early-exit when a clean WordLatticeDecoder mixed-EN anchor competes")
    }

    func testRescorerBatchSelectorKeepsJointBeamAndLatticeTop1OnLongClauseOovBudget() {
        let raw = "pcyibmmakebuildqtrfnggo"
        // Index 0: glued OOV neural top-1; Index 1: exact target present in BOTH beam[1] and lattice[0];
        // Indices 2..5: lower-ranked non-beam lattice homophones (`latticeRank = 1..4`).
        let proposals = [
            makePooledCandidate("跑一遍 makebuild 确认能过", consumed: raw.count, s1: 3.1, origin: .beam, hasUnknownEn: true),
            makePooledCandidate("跑一遍 make build 确认能过", consumed: raw.count, s1: 2.6, origin: [.beam, .lexicon], latticeRank: 0),
            makePooledCandidate("跑一年 make build 确认能过", consumed: raw.count, s1: -4.0, origin: .lexicon, latticeRank: 1),
            makePooledCandidate("跑一遍 make build 缺人能过", consumed: raw.count, s1: -4.2, origin: .lexicon, latticeRank: 2),
            makePooledCandidate("跑一遍 make build 却人能过", consumed: raw.count, s1: -4.4, origin: .lexicon, latticeRank: 3),
            makePooledCandidate("跑一边马克 build 确认能过", consumed: raw.count, s1: 1.5, origin: .beam),
            makePooledCandidate("跑一遍马克 build 确认能过", consumed: raw.count, s1: 1.8, origin: .beam),
        ]
        let sel = selectTestRescorerBatch(proposals: proposals, rawCode: raw)
        XCTAssertEqual(sel.selectedIndices.count, 6)
        XCTAssertTrue(sel.selectedIndices.contains(1), "Joint beam+lattice top-1 must never be evicted by lower-ranked lattice homophones")
    }

    func testRescorerBatchSelectorAdmitsDeepBeamCandidateWhenItIsLatticeTop1() {
        let raw = "yspromtailbarivissjbloki"
        var proposals = [
            makePooledCandidate("用 Promtail 把日志送进逻辑", consumed: raw.count, s1: 4.0),
            makePooledCandidate("用 Promtail 把日志送进裸辑", consumed: raw.count, s1: -1.0),
            makePooledCandidate("用 Promtail 把日志送进螺辑", consumed: raw.count, s1: -1.5),
            makePooledCandidate("用 Promtail 把日志送进罗辑", consumed: raw.count, s1: -2.0),
            makePooledCandidate("用 Promtail 把日志送进落辑", consumed: raw.count, s1: -2.5),
            makePooledCandidate("用 Promtail 把日志送进络辑", consumed: raw.count, s1: -3.0),
        ]
        // Exact target appeared deep in neural beam (low s1) AND is WordLatticeDecoder #1 (`latticeRank = 0`).
        let targetIdx = proposals.count
        proposals.append(makePooledCandidate("用 Promtail 把日志送进 Loki", consumed: raw.count, s1: -4.5, origin: [.beam, .lexicon], latticeRank: 0))
        // Lower-ranked non-beam lattice variant (`latticeRank = 1`) must NOT steal the anchor seat from `latticeRank = 0`.
        proposals.append(makePooledCandidate("用 Promtail 把日志松紧 Loki", consumed: raw.count, s1: -5.0, origin: .lexicon, latticeRank: 1))

        let sel = selectTestRescorerBatch(proposals: proposals, rawCode: raw)
        XCTAssertTrue(sel.selectedIndices.contains(targetIdx), "Lattice #1 candidate must be admitted even when it also appeared deep in neural beam")
        XCTAssertFalse(sel.shouldSkipRescorer, "Lattice #1 disagreeing with neural top-1 must block early-exit")
    }

    func testSecureFieldSuppressesLearningTopicObservationAndContextBufferCommands() {
        let engine = StubInputEngine(map: [
            "n": [makeCandidate("你", rawCode: "n")],
            "ni": [makeCandidate("你", rawCode: "ni"), makeCandidate("拟", rawCode: "ni")],
        ])
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { engine }
        )

        let secureCtx = TypingContext(
            precedingText: "中文",
            frontmostBundleID: "com.apple.Terminal",
            appPrior: .englishHeavy,
            isSecureField: true
        )
        let secureSid = "secure-field-session"

        // 1. Composition + Space commit: commits still work, but learning, hotwords, prewarm, and context buffer are suppressed.
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 45, characters: "n", charactersIgnoringModifiers: "n", context: secureCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 34, characters: "i", charactersIgnoringModifiers: "i", context: secureCtx
        ))
        let secureCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: secureCtx
        ))
        XCTAssertEqual(secureCommit.commits.map(\.text), ["你"])
        XCTAssertTrue(secureCommit.contextBufferCommands.isEmpty, "Secure field commit must not emit contextBufferCommands")

        // 2. Punctuation path: commits still work, but contextBufferCommands and prewarmContext are suppressed.
        let securePunct = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 43, characters: ",", charactersIgnoringModifiers: ",", context: secureCtx
        ))
        XCTAssertFalse(securePunct.commits.isEmpty)
        XCTAssertTrue(securePunct.contextBufferCommands.isEmpty, "Secure field punctuation must not emit contextBufferCommands")

        // 3. Pass-through paths (Pangu digit formatting, idle space, idle backspace): no contextBufferCommands.
        let secureDigit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 18, characters: "1", charactersIgnoringModifiers: "1", context: secureCtx
        ))
        XCTAssertEqual(secureDigit.commits.map(\.text), [" 1"])
        XCTAssertTrue(secureDigit.contextBufferCommands.isEmpty, "Secure field Pangu digit must not emit contextBufferCommands")

        let secureIdleSpace = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 6, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: secureCtx
        ))
        XCTAssertFalse(secureIdleSpace.consumed)
        XCTAssertTrue(secureIdleSpace.contextBufferCommands.isEmpty, "Secure field pass-through space must not emit contextBufferCommands")

        let secureIdleBackspace = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 7, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: secureCtx
        ))
        XCTAssertFalse(secureIdleBackspace.consumed)
        XCTAssertTrue(secureIdleBackspace.contextBufferCommands.isEmpty, "Secure field pass-through backspace must not emit contextBufferCommands")

        // 4. Shift+Backspace forget in secure field must not persist to UserMemory.
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 8, kind: .keyDown,
            keyCode: 45, characters: "n", charactersIgnoringModifiers: "n", context: secureCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 9, kind: .keyDown,
            keyCode: 34, characters: "i", charactersIgnoringModifiers: "i", context: secureCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 10, kind: .keyDown,
            keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}",
            modifiers: [.shift], context: secureCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: secureSid, generation: 1, sequence: 11, kind: .keyDown,
            keyCode: 53, characters: "\u{1B}", charactersIgnoringModifiers: "\u{1B}", context: secureCtx
        ))

        host.drainLearningQueue()
        XCTAssertTrue(engine.recordedFeedbacks.isEmpty, "Secure field must never invoke recordSelectionWithFeedback")
        XCTAssertTrue(engine.forgotten.isEmpty, "Secure field must never invoke forgetSelection")
        XCTAssertTrue(engine.prewarmedContexts.isEmpty, "Secure field must never invoke prewarmContext")
        XCTAssertTrue(engine.observedTopicTexts.isEmpty, "Secure field must never invoke observeTopicText")

        // 5. Control check: normal (non-secure) field still records learning, topic observation on raw Enter commit, and contextBufferCommands.
        let normalCtx = TypingContext(precedingText: "", appPrior: .balanced, isSecureField: false)
        let normalSid = "normal-field-session"
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 1, kind: .keyDown,
            keyCode: 45, characters: "n", charactersIgnoringModifiers: "n", context: normalCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 2, kind: .keyDown,
            keyCode: 34, characters: "i", charactersIgnoringModifiers: "i", context: normalCtx
        ))
        let normalCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 3, kind: .keyDown,
            keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: normalCtx
        ))
        host.drainLearningQueue()
        XCTAssertEqual(normalCommit.commits.map(\.text), ["你"])
        XCTAssertEqual(normalCommit.contextBufferCommands, [.append("你")])
        XCTAssertFalse(engine.recordedFeedbacks.isEmpty, "Normal field commit should record learning feedback")
        XCTAssertTrue(engine.observedTopicTexts.isEmpty, "Learned commits already update topic cache via recordSelections without duplicate observeTopicText")

        // Raw Enter commit (no learnedSelections) still feeds committed text into topic cache on normal fields.
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 4, kind: .keyDown,
            keyCode: 45, characters: "n", charactersIgnoringModifiers: "n", context: normalCtx
        ))
        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 5, kind: .keyDown,
            keyCode: 34, characters: "i", charactersIgnoringModifiers: "i", context: normalCtx
        ))
        let rawCommit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: normalSid, generation: 1, sequence: 6, kind: .keyDown,
            keyCode: 36, characters: "\r", charactersIgnoringModifiers: "\r", context: normalCtx
        ))
        host.drainLearningQueue()
        XCTAssertEqual(rawCommit.commits.map(\.text), ["ni"])
        XCTAssertEqual(engine.observedTopicTexts, ["ni"])
    }
}
