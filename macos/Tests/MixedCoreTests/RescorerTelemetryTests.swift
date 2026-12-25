import Foundation
import XCTest
#if canImport(CoreML)
import CoreML
#endif
@testable import MixedCore

final class RescorerTelemetryTests: XCTestCase {
    #if canImport(CoreML)
    func testMmapEmbeddingTableReadsAndComputesDotProduct() throws {
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("test_embed_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let vocabSize = 4
        let hiddenDim = 8
        let scalesOffset = 64
        let weightsOffset = 128
        var bytes = Data(repeating: 0, count: weightsOffset + vocabSize * hiddenDim)
        bytes.replaceSubrange(0..<8, with: Array("MXEMB01\0".utf8))
        func writeLE<T>(_ v: T, at off: Int) {
            var val = v
            withUnsafeBytes(of: &val) { raw in
                bytes.replaceSubrange(off..<(off + raw.count), with: raw)
            }
        }
        writeLE(UInt32(1), at: 8)
        writeLE(UInt32(vocabSize), at: 12)
        writeLE(UInt32(hiddenDim), at: 16)
        writeLE(UInt32(1), at: 20)
        writeLE(UInt64(scalesOffset), at: 24)
        writeLE(UInt64(weightsOffset), at: 32)

        // Row 1: scale = 0.5, weights = [2, -4, 6, 0, 2, -2, 4, 8] -> [1.0, -2.0, 3.0, 0.0, 1.0, -1.0, 2.0, 4.0]
        writeLE(Float16(0.5).bitPattern, at: scalesOffset + 1 * 2)
        let row1: [Int8] = [2, -4, 6, 0, 2, -2, 4, 8]
        for (i, w) in row1.enumerated() {
            bytes[weightsOffset + 1 * hiddenDim + i] = UInt8(bitPattern: w)
        }
        try bytes.write(to: tmpURL)

        let table = try XCTUnwrap(MmapEmbeddingTable(url: tmpURL))
        XCTAssertEqual(table.vocabSize, vocabSize)
        XCTAssertEqual(table.hiddenDim, hiddenDim)

        let embeds = try MLMultiArray(shape: [1, 3, NSNumber(value: hiddenDim)], dataType: .float16)
        let ids: [Int32] = [1, 0]
        ids.withUnsafeBufferPointer { buf in
            table.fillInputEmbeddings(tokenIDs: buf.baseAddress!, usedNodes: 2, clearUpTo: 3, into: embeds)
        }
        let s1 = embeds.strides[1].intValue
        let embedElems = max(3 * hiddenDim, 2 * s1 + 1)
        try embeds.withUnsafeBytes { rawBuf in
            let base = try XCTUnwrap(rawBuf.baseAddress)
            XCTAssertGreaterThanOrEqual(rawBuf.count, embedElems * MemoryLayout<Float16>.stride)
            let ePtr = base.bindMemory(to: Float16.self, capacity: embedElems)
            XCTAssertEqual(Float(ePtr[0]), 1.0, accuracy: 1e-3)
            XCTAssertEqual(Float(ePtr[1]), -2.0, accuracy: 1e-3)
            XCTAssertEqual(Float(ePtr[2]), 3.0, accuracy: 1e-3)
            XCTAssertEqual(Float(ePtr[2 * s1]), 0.0, accuracy: 1e-3) // cleared padding row
        }

        // Dot product with h = [1, 1, ..., 1]: sum([1, -2, 3, 0, 1, -1, 2, 4]) = 8.0
        let hSel = try MLMultiArray(shape: [1, NSNumber(value: hiddenDim)], dataType: .float16)
        try hSel.withUnsafeMutableBytes { rawBuf, _ in
            let base = try XCTUnwrap(rawBuf.baseAddress)
            XCTAssertGreaterThanOrEqual(rawBuf.count, hiddenDim * MemoryLayout<Float16>.stride)
            let hPtr = base.bindMemory(to: Float16.self, capacity: hiddenDim)
            for d in 0..<hiddenDim { hPtr[d] = Float16(1.0) }
        }
        var outLogits = [0.0]
        let tgt: [Int32] = [1]
        let ok = tgt.withUnsafeBufferPointer { tBuf in
            outLogits.withUnsafeMutableBufferPointer { oBuf in
                table.computeTargetLogits(hSelArray: hSel, targetIDs: tBuf.baseAddress!, usedEdges: 1, outLogits: oBuf.baseAddress!)
            }
        }
        XCTAssertTrue(ok)
        XCTAssertEqual(outLogits[0], 8.0, accuracy: 1e-3)
    }
    #endif

    func testRescorerCallStatsAndDecodeStageTimingsDefaults() {
        var timings = DecodeStageTimings()
        XCTAssertNil(timings.rescorerStats)
        XCTAssertFalse(timings.isNeural)

        let stats = RescorerCallStats(
            generation: 3,
            bucketName: "f_48_32",
            bucketSeqLen: 48,
            bucketMaxEdges: 32,
            prefixTokens: 7,
            usedNodes: 23,
            usedEdges: 19,
            chunkCount: 1,
            candidateCount: 8
        )
        timings.rescorerStats = stats
        timings.rescorerNs = 5_000_000

        XCTAssertTrue(timings.isNeural)
        XCTAssertEqual(timings.rescorerStats?.bucketName, "f_48_32")
        XCTAssertEqual(timings.rescorerStats?.prefixTokens, 7)
        XCTAssertEqual(timings.rescorerStats?.usedNodes, 23)
        XCTAssertEqual(timings.rescorerStats?.usedEdges, 19)
        XCTAssertEqual(timings.rescorerStats?.chunkCount, 1)
    }

    func testEngineHandleTimingsCodableRoundTripWithRescorerStats() throws {
        let full = EngineHandleTimings(
            totalUs: 2000.0,
            lockWaitUs: 5.0,
            decodeUs: 1900.0,
            stage1AneUs: 700.0,
            stage1BeamUs: 100.0,
            rescorerUs: 950.0,
            postRankUs: 80.0,
            prefixUs: 70.0,
            candidateCount: 15,
            cacheHit: false,
            rescorerBucket: "f_48_32",
            rescorerPrefixTokens: 9,
            rescorerUsedNodes: 31,
            rescorerUsedEdges: 24,
            rescorerChunkCount: 1
        )
        let encoded = try JSONEncoder().encode(full)
        let decodedFull = try JSONDecoder().decode(EngineHandleTimings.self, from: encoded)
        XCTAssertEqual(decodedFull, full)
    }

    func testLiveNeuralRescorerPopulatesPerCallAndLastCallStats() throws {
        guard let rescorer = LiveNeuralTestFixtures.shared.rescorer else {
            throw XCTSkip("Live production neural rescorer not installed")
        }

        var stats1: RescorerCallStats? = nil
        let scores1 = try XCTUnwrap(
            rescorer.scoreCandidates(
                context: "",
                candidates: ["你好", "拟好"],
                stats: &stats1
            )
        )
        XCTAssertEqual(scores1.count, 2)
        let s1 = try XCTUnwrap(stats1)
        XCTAssertFalse(s1.bucketName.isEmpty)
        XCTAssertEqual(s1.prefixTokens, 1)
        XCTAssertGreaterThanOrEqual(s1.usedNodes, 1)
        XCTAssertGreaterThanOrEqual(s1.usedEdges, 2)
        XCTAssertEqual(s1.chunkCount, 1)
        XCTAssertEqual(s1.candidateCount, 2)
        XCTAssertEqual(rescorer.lastCallStats, s1)

        var stats2: RescorerCallStats? = nil
        let scores2 = try XCTUnwrap(
            rescorer.scoreCandidates(
                context: "我刚才在测试系统",
                candidates: ["memory cache 没释放", "memory cache 美食坊"],
                stats: &stats2
            )
        )
        XCTAssertEqual(scores2.count, 2)
        let s2 = try XCTUnwrap(stats2)
        XCTAssertEqual(rescorer.lastCallStats, s2)
        XCTAssertGreaterThan(s2.generation, s1.generation)
        XCTAssertGreaterThan(s2.prefixTokens, 1)
    }

    func testLiveNeuralRescorerPreparedContextPrewarmAndScoreConsistency() throws {
        guard let rescorer = LiveNeuralTestFixtures.shared.rescorer else {
            throw XCTSkip("Live production neural rescorer not installed")
        }

        let unit = "我刚才在排查 MixedInput 2026 的 Prefix KV-Cache 延迟，we're checking memory cache 命中率与边界分词。 "
        func makeContext(_ targetChars: Int) -> String {
            var out = ""
            while out.count < targetChars {
                out.append(unit)
            }
            return String(out.prefix(targetChars))
        }

        let candidates = [
            "memory cache 没释放",
            "memory cache 美食坊",
            "把告警推到 Slack 频道",
            "把告警推倒 Slack 频道",
            "缓存命中率提升了",
            "缓存在命中率提升",
            "测试上文边界拼接",
            "继续排查性能瓶颈",
        ]

        for ctxLen in [192, 384] {
            let ctx = makeContext(ctxLen)
            let maxCtxChars = max(48, rescorer.seqLen * 3)
            let ctxSlice = ctx.count > maxCtxChars ? String(ctx.suffix(maxCtxChars)) : ctx

            // Verify incremental tokenization parity on the exact slice passed to NeuralRescorer.
            let prepared = rescorer.tokenizer.prepareContext(for: ctxSlice)
            XCTAssertEqual(prepared.fullTokenIDs, rescorer.tokenizer.encode(ctxSlice))
            for cand in candidates {
                XCTAssertEqual(
                    rescorer.tokenizer.encode(candidate: cand, appendingTo: prepared),
                    rescorer.tokenizer.encode(ctxSlice + cand)
                )
            }

            // Prewarm PreparedContext + Prefix KV-Cache and verify deterministic, plausible scores.
            rescorer.prewarmContext(ctx)

            var stats1: RescorerCallStats? = nil
            let scores1 = try XCTUnwrap(
                rescorer.scoreCandidates(context: ctx, candidates: candidates, stats: &stats1)
            )
            var stats2: RescorerCallStats? = nil
            let scores2 = try XCTUnwrap(
                rescorer.scoreCandidates(context: ctx, candidates: candidates, stats: &stats2)
            )

            XCTAssertEqual(scores1.count, candidates.count)
            XCTAssertEqual(scores2.count, candidates.count)
            for i in 0..<candidates.count {
                XCTAssertTrue(scores1[i].isFinite, "Score \(i) must be finite for ctxLen=\(ctxLen)")
                XCTAssertEqual(scores1[i], scores2[i], accuracy: 1e-4, "Scores must be deterministic across repeated calls")
            }
            XCTAssertGreaterThan(
                scores1[0],
                scores1[1],
                "NeuralRescorer should prefer 'memory cache 没释放' over 'memory cache 美食坊' (ctxLen=\(ctxLen))"
            )
            XCTAssertGreaterThan(
                scores1[2],
                scores1[3],
                "NeuralRescorer should prefer '推到' over '推倒' (ctxLen=\(ctxLen))"
            )
            XCTAssertGreaterThan(try XCTUnwrap(stats1).prefixTokens, 1)
            XCTAssertGreaterThan(try XCTUnwrap(stats2).generation, try XCTUnwrap(stats1).generation)
        }
    }
    private final class MockKVSlot: PrefixKVSlot, @unchecked Sendable {
        let name: String
        var cachedPrefixIDs: [Int32] = []
        var isValid: Bool = false
        var readerCount: Int = 0
        var writtenPrefix: [Int32] = []

        init(name: String) {
            self.name = name
        }
    }

    func testDoubleBufferedKVSlotCoordinatorNonBlockingDuringSlowBackgroundPrefill() {
        let bos = MockKVSlot(name: "bos")
        bos.cachedPrefixIDs = [1]
        bos.writtenPrefix = [1]
        bos.isValid = true

        let coordinator = PrefixKVSlotCoordinator(
            bosSlot: bos,
            activeSlot: MockKVSlot(name: "slotA"),
            stagingSlot: MockKVSlot(name: "slotB")
        )

        // Seed activeSlot with prefix [1, 10, 20].
        let prefixA: [Int32] = [1, 10, 20]
        let seeded = coordinator.prewarm(prefixIDs: prefixA) { slot in
            slot.writtenPrefix = prefixA
            return true
        }
        XCTAssertTrue(seeded)

        // Start a slow background prefill for a different prefix [1, 30, 40] that blocks inside prefillLock for >=150ms.
        let prefillEntered = DispatchSemaphore(value: 0)
        let prefillRelease = DispatchSemaphore(value: 0)
        let prefillDone = DispatchSemaphore(value: 0)
        let prefixB: [Int32] = [1, 30, 40]

        DispatchQueue.global(qos: .utility).async {
            let ok = coordinator.prewarm(prefixIDs: prefixB) { slot in
                prefillEntered.signal()
                _ = prefillRelease.wait(timeout: .now() + 2.0)
                Thread.sleep(forTimeInterval: 0.15)
                slot.writtenPrefix = prefixB
                return true
            }
            XCTAssertTrue(ok)
            prefillDone.signal()
        }

        XCTAssertEqual(prefillEntered.wait(timeout: .now() + 1.0), .success)

        // 1. Empty-context bosSlot read must complete immediately with zero prefillLock wait.
        let tBos0 = DispatchTime.now().uptimeNanoseconds
        XCTAssertTrue(coordinator.bosSlot.isValid)
        XCTAssertEqual(coordinator.bosSlot.writtenPrefix, [1])
        let bosMs = Double(DispatchTime.now().uptimeNanoseconds &- tBos0) / 1_000_000.0
        XCTAssertLessThan(bosMs, 20.0)

        // 2. Cached activeSlot Zero-ANE read (no prefillLock, no scoreLock) must NOT block on background prefill.
        let tZero0 = DispatchTime.now().uptimeNanoseconds
        let pinnedZero = coordinator.acquirePinnedSlot(covering: prefixA) { _ in
            XCTFail("Cached activeSlot hit must not invoke prefill")
            return false
        }
        XCTAssertNotNil(pinnedZero)
        XCTAssertEqual(pinnedZero?.writtenPrefix, prefixA)
        if let pinnedZero { coordinator.unpinSlot(pinnedZero) }
        let zeroAneMs = Double(DispatchTime.now().uptimeNanoseconds &- tZero0) / 1_000_000.0
        XCTAssertLessThan(zeroAneMs, 30.0, "Zero-ANE cached-slot scoring must not block on slow background prefill (fails under single coarse lock)")

        // 3. Cached activeSlot kv_score read (acquiring scoreLock) must NOT block on background prefill.
        let tScore0 = DispatchTime.now().uptimeNanoseconds
        let pinnedScore = coordinator.acquirePinnedSlot(covering: prefixA) { _ in
            XCTFail("Cached activeSlot hit must not invoke prefill")
            return false
        }
        XCTAssertNotNil(pinnedScore)
        coordinator.scoreLock.withLock {
            XCTAssertEqual(pinnedScore?.writtenPrefix, prefixA)
        }
        if let pinnedScore { coordinator.unpinSlot(pinnedScore) }
        let scoreMs = Double(DispatchTime.now().uptimeNanoseconds &- tScore0) / 1_000_000.0
        XCTAssertLessThan(scoreMs, 30.0, "Cached-slot kv_score must not block on slow background prefill (fails under single coarse lock)")

        prefillRelease.signal()
        XCTAssertEqual(prefillDone.wait(timeout: .now() + 2.0), .success)

        // After background prefill publishes, activeSlot now covers prefixB.
        let pinnedB = coordinator.acquirePinnedSlot(covering: prefixB) { _ in
            XCTFail("Published prefixB must hit activeSlot without re-prefilling")
            return false
        }
        XCTAssertEqual(pinnedB?.writtenPrefix, prefixB)
        if let pinnedB { coordinator.unpinSlot(pinnedB) }
    }

    func testDoubleBufferedKVSlotCoordinatorWaitsForPinnedReaderBeforeOverwrite() {
        let bos = MockKVSlot(name: "bos")
        bos.isValid = true
        let coordinator = PrefixKVSlotCoordinator(
            bosSlot: bos,
            activeSlot: MockKVSlot(name: "slotA"),
            stagingSlot: MockKVSlot(name: "slotB")
        )

        let prefixA: [Int32] = [1, 10]
        let prefixB: [Int32] = [1, 20]
        let prefixC: [Int32] = [1, 30]
        XCTAssertTrue(coordinator.prewarm(prefixIDs: prefixA) { $0.writtenPrefix = prefixA; return true })

        // Pin activeSlot (holds prefixA).
        let pinnedA = coordinator.acquirePinnedSlot(covering: prefixA) { _ in false }
        XCTAssertNotNil(pinnedA)

        // First prewarm writes into stagingSlot (unpinned) and swaps activeSlot -> prefixB, stagingSlot -> pinnedA.
        XCTAssertTrue(coordinator.prewarm(prefixIDs: prefixB) { $0.writtenPrefix = prefixB; return true })

        // Second prewarm wants to write into stagingSlot (which is still pinnedA!). It MUST wait until unpinSlot(pinnedA).
        let secondPrefillStartedWrite = DispatchSemaphore(value: 0)
        let secondPrefillFinished = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async {
            let ok = coordinator.prewarm(prefixIDs: prefixC) { slot in
                secondPrefillStartedWrite.signal()
                slot.writtenPrefix = prefixC
                return true
            }
            XCTAssertTrue(ok)
            secondPrefillFinished.signal()
        }

        // While pinnedA is still held, the second writer must NOT enter runPrefill.
        XCTAssertEqual(
            secondPrefillStartedWrite.wait(timeout: .now() + 0.08),
            .timedOut,
            "Writer must never overwrite a slot while a foreground reader still holds a pin"
        )
        XCTAssertEqual(pinnedA?.writtenPrefix, prefixA)

        // Unpin pinnedA -> writer unblocks and completes safely.
        if let pinnedA { coordinator.unpinSlot(pinnedA) }
        XCTAssertEqual(secondPrefillStartedWrite.wait(timeout: .now() + 1.0), .success)
        XCTAssertEqual(secondPrefillFinished.wait(timeout: .now() + 1.0), .success)
    }

    func testDoubleBufferedKVSlotCoordinatorDeduplicatesInFlightSamePrefixPrefill() {
        let bos = MockKVSlot(name: "bos")
        bos.isValid = true
        let coordinator = PrefixKVSlotCoordinator(
            bosSlot: bos,
            activeSlot: MockKVSlot(name: "slotA"),
            stagingSlot: MockKVSlot(name: "slotB")
        )

        final class Counter: @unchecked Sendable {
            let lock = NSLock()
            var count = 0
            func inc() { lock.withLock { count += 1 } }
            var value: Int { lock.withLock { count } }
        }
        let prefillCount = Counter()
        let prefillEntered = DispatchSemaphore(value: 0)
        let prefillRelease = DispatchSemaphore(value: 0)
        let targetPrefix: [Int32] = [1, 42, 43, 44]

        // Background prewarm starts prefilling targetPrefix.
        let bgDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInitiated).async {
            let ok = coordinator.prewarm(prefixIDs: targetPrefix) { slot in
                prefillCount.inc()
                prefillEntered.signal()
                _ = prefillRelease.wait(timeout: .now() + 2.0)
                slot.writtenPrefix = targetPrefix
                return true
            }
            XCTAssertTrue(ok)
            bgDone.signal()
        }

        XCTAssertEqual(prefillEntered.wait(timeout: .now() + 1.0), .success)

        // Foreground requests the exact same prefix (or a shorter covered prefix) while background prefill is in-flight.
        let fgDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInteractive).async {
            let slot = coordinator.acquirePinnedSlot(covering: [1, 42, 43]) { _ in
                prefillCount.inc()
                return true
            }
            XCTAssertNotNil(slot)
            XCTAssertEqual(slot?.writtenPrefix, targetPrefix)
            if let slot { coordinator.unpinSlot(slot) }
            fgDone.signal()
        }

        // Give foreground a moment to enter the in-flight wait, then release background prefill.
        Thread.sleep(forTimeInterval: 0.02)
        prefillRelease.signal()

        XCTAssertEqual(bgDone.wait(timeout: .now() + 2.0), .success)
        XCTAssertEqual(fgDone.wait(timeout: .now() + 2.0), .success)
        XCTAssertEqual(prefillCount.value, 1, "Foreground must reuse in-flight same-prefix prefill instead of running a duplicate kv_prefill")
    }

    func testDoubleBufferedKVSlotCoordinatorPrefillFailureClearsInFlightAndWakesWaiters() {
        let bos = MockKVSlot(name: "bos")
        bos.isValid = true
        let coordinator = PrefixKVSlotCoordinator(
            bosSlot: bos,
            activeSlot: MockKVSlot(name: "slotA"),
            stagingSlot: MockKVSlot(name: "slotB")
        )

        let prefixA: [Int32] = [1, 10, 20]
        XCTAssertTrue(coordinator.prewarm(prefixIDs: prefixA) { slot in
            slot.writtenPrefix = prefixA
            return true
        })

        // 1. Background prewarm fails while a foreground waiter is blocked on the in-flight prefix.
        let prefillEntered = DispatchSemaphore(value: 0)
        let prefillRelease = DispatchSemaphore(value: 0)
        let bgDone = DispatchSemaphore(value: 0)
        let targetPrefix: [Int32] = [1, 50, 51, 52]

        DispatchQueue.global(qos: .userInitiated).async {
            let ok = coordinator.prewarm(prefixIDs: targetPrefix) { _ in
                prefillEntered.signal()
                _ = prefillRelease.wait(timeout: .now() + 2.0)
                return false
            }
            XCTAssertFalse(ok)
            bgDone.signal()
        }

        XCTAssertEqual(prefillEntered.wait(timeout: .now() + 1.0), .success)

        let fgDone = DispatchSemaphore(value: 0)
        let fgRequested: [Int32] = [1, 50, 51]
        DispatchQueue.global(qos: .userInteractive).async {
            let slot = coordinator.acquirePinnedSlot(covering: fgRequested) { target in
                target.writtenPrefix = fgRequested
                return true
            }
            XCTAssertNotNil(slot)
            XCTAssertEqual(slot?.writtenPrefix, fgRequested)
            if let slot { coordinator.unpinSlot(slot) }
            fgDone.signal()
        }

        // Wait deterministically until foreground enters the in-flight wait loop.
        let deadline = Date().addingTimeInterval(1.0)
        while !coordinator.hasForegroundPrefillWaiter && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.002)
        }
        XCTAssertTrue(coordinator.hasForegroundPrefillWaiter)

        prefillRelease.signal()
        XCTAssertEqual(bgDone.wait(timeout: .now() + 2.0), .success)
        XCTAssertEqual(fgDone.wait(timeout: .now() + 2.0), .success)
        XCTAssertFalse(coordinator.hasForegroundPrefillWaiter)

        // 2. Direct foreground acquirePinnedSlot failure must not swap activeSlot or leave stagingSlot valid/pinned.
        let activeBeforeFail = coordinator.activeSlot
        let failPrefix: [Int32] = [1, 90, 91]
        let failedSlot = coordinator.acquirePinnedSlot(covering: failPrefix) { _ in false }
        XCTAssertNil(failedSlot)
        XCTAssertTrue(coordinator.activeSlot === activeBeforeFail)
        XCTAssertTrue(coordinator.activeSlot.isValid)
        XCTAssertFalse(coordinator.stagingSlot.isValid)
        XCTAssertTrue(coordinator.stagingSlot.cachedPrefixIDs.isEmpty)
        XCTAssertEqual(coordinator.stagingSlot.readerCount, 0)

        // Subsequent acquire for the same prefix must succeed (in-flight state and locks cleanly released).
        let retrySlot = coordinator.acquirePinnedSlot(covering: failPrefix) { target in
            target.writtenPrefix = failPrefix
            return true
        }
        XCTAssertNotNil(retrySlot)
        XCTAssertEqual(retrySlot?.writtenPrefix, failPrefix)
        if let retrySlot { coordinator.unpinSlot(retrySlot) }
    }

    func testDoubleBufferedKVSlotCoordinatorConcurrentStressTSanClean() {
        let bos = MockKVSlot(name: "bos")
        bos.cachedPrefixIDs = [1]
        bos.writtenPrefix = [1]
        bos.isValid = true
        let coordinator = PrefixKVSlotCoordinator(
            bosSlot: bos,
            activeSlot: MockKVSlot(name: "slotA"),
            stagingSlot: MockKVSlot(name: "slotB")
        )

        let prefixes: [[Int32]] = [
            [1, 10, 11],
            [1, 20, 21, 22],
            [1, 30, 31],
            [1, 40, 41, 42, 43],
        ]

        let group = DispatchGroup()
        // 2 background prewarm threads + 4 foreground reader threads.
        for worker in 0..<2 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                for iter in 0..<40 {
                    let p = prefixes[(iter + worker) % prefixes.count]
                    _ = coordinator.prewarm(prefixIDs: p) { slot in
                        // Simulate non-trivial prefill work without holding slotStateLock.
                        slot.writtenPrefix = p
                        return true
                    }
                }
            }
        }

        for reader in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                defer { group.leave() }
                for iter in 0..<60 {
                    if iter % 5 == 0 {
                        // Empty-context bosSlot fast path.
                        XCTAssertTrue(coordinator.bosSlot.isValid)
                        XCTAssertEqual(coordinator.bosSlot.writtenPrefix, [1])
                        continue
                    }
                    let p = prefixes[(iter + reader) % prefixes.count]
                    guard let slot = coordinator.acquirePinnedSlot(covering: p, runPrefill: { target in
                        target.writtenPrefix = p
                        return true
                    }) else {
                        XCTFail("acquirePinnedSlot returned nil")
                        return
                    }
                    defer { coordinator.unpinSlot(slot) }
                    // Verify slot contents remain intact and cover `p` throughout Zero-ANE and kv_score reads.
                    XCTAssertTrue(PrefixKVSlotCoordinator<MockKVSlot>.prefix(slot.writtenPrefix, covers: p))
                    if iter % 2 == 0 {
                        coordinator.scoreLock.withLock {
                            XCTAssertTrue(PrefixKVSlotCoordinator<MockKVSlot>.prefix(slot.writtenPrefix, covers: p))
                        }
                    }
                }
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)
    }

    #if canImport(CoreML)
    func testLiveNeuralRescorerConcurrentPrewarmAndScoringNumericalEquivalence() throws {
        guard let rescorer = LiveNeuralTestFixtures.shared.rescorer else {
            throw XCTSkip("Live production neural rescorer not installed")
        }

        let ctxA = "我刚才在测试系统"
        let ctxB = "请把明天的会议纪要整理发给大家"
        let cands = ["的", "了"]
        let multiCands = ["memory cache 没释放", "memory cache 美食坊"]

        // 1. Capture deterministic baseline scores for empty context and ctxA.
        let baselineEmpty = try XCTUnwrap(rescorer.scoreCandidates(context: "", candidates: cands))
        let baselineCtxA = try XCTUnwrap(rescorer.scoreCandidates(context: ctxA, candidates: multiCands))

        // 2. Inject a 120ms prefill delay while background prewarms ctxB into stagingSlot.
        let prefillEntered = DispatchSemaphore(value: 0)
        let prefillDone = DispatchSemaphore(value: 0)
        rescorer.testPrefillDelayHook = {
            prefillEntered.signal()
            Thread.sleep(forTimeInterval: 0.12)
        }
        defer { rescorer.testPrefillDelayHook = nil }

        DispatchQueue.global(qos: .userInitiated).async {
            rescorer.prewarmContext(ctxB)
            prefillDone.signal()
        }

        XCTAssertEqual(prefillEntered.wait(timeout: .now() + 2.0), .success)

        // Foreground bosSlot (empty context) and cached ctxA must NOT block for 120ms and must match baseline scores.
        let t0 = DispatchTime.now().uptimeNanoseconds
        let concurrentEmpty = try XCTUnwrap(rescorer.scoreCandidates(context: "", candidates: cands))
        let concurrentCtxA = try XCTUnwrap(rescorer.scoreCandidates(context: ctxA, candidates: multiCands))
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        XCTAssertLessThan(elapsedMs, 80.0, "Foreground bosSlot and cached-prefix scoring must not block on 120ms background prewarm")
        for (lhs, rhs) in zip(baselineEmpty, concurrentEmpty) {
            XCTAssertEqual(lhs, rhs, accuracy: 1e-6)
        }
        for (lhs, rhs) in zip(baselineCtxA, concurrentCtxA) {
            XCTAssertEqual(lhs, rhs, accuracy: 1e-6)
        }

        XCTAssertEqual(prefillDone.wait(timeout: .now() + 3.0), .success)
    }
    #endif
}
