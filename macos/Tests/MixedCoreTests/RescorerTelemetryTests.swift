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
        let ePtr = embeds.dataPointer.bindMemory(to: Float16.self, capacity: 3 * hiddenDim)
        let s1 = embeds.strides[1].intValue
        XCTAssertEqual(Float(ePtr[0]), 1.0, accuracy: 1e-3)
        XCTAssertEqual(Float(ePtr[1]), -2.0, accuracy: 1e-3)
        XCTAssertEqual(Float(ePtr[2]), 3.0, accuracy: 1e-3)
        XCTAssertEqual(Float(ePtr[2 * s1]), 0.0, accuracy: 1e-3) // cleared padding row

        // Dot product with h = [1, 1, ..., 1]: sum([1, -2, 3, 0, 1, -1, 2, 4]) = 8.0
        let hSel = try MLMultiArray(shape: [1, NSNumber(value: hiddenDim)], dataType: .float16)
        let hPtr = hSel.dataPointer.bindMemory(to: Float16.self, capacity: hiddenDim)
        for d in 0..<hiddenDim { hPtr[d] = Float16(1.0) }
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
}
