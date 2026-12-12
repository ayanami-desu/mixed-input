import XCTest
@testable import MixedCore

final class RescorerTelemetryTests: XCTestCase {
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

    func testEngineHandleTimingsBackwardCompatibleCodableWithRescorerStats() throws {
        // Legacy JSON without rescorer bucket fields must decode cleanly with nil fields.
        let legacyJSON = """
        {
          "totalUs": 1234.5,
          "lockWaitUs": 10.0,
          "decodeUs": 1100.0,
          "stage1AneUs": 600.0,
          "stage1BeamUs": 120.0,
          "rescorerUs": 300.0,
          "postRankUs": 50.0,
          "prefixUs": 30.0,
          "candidateCount": 12,
          "cacheHit": false
        }
        """.data(using: .utf8)!
        let decodedLegacy = try JSONDecoder().decode(EngineHandleTimings.self, from: legacyJSON)
        XCTAssertEqual(decodedLegacy.totalUs, 1234.5)
        XCTAssertNil(decodedLegacy.rescorerBucket)
        XCTAssertNil(decodedLegacy.rescorerPrefixTokens)
        XCTAssertNil(decodedLegacy.rescorerUsedNodes)
        XCTAssertNil(decodedLegacy.rescorerUsedEdges)
        XCTAssertNil(decodedLegacy.rescorerChunkCount)

        // Full payload with rescorer bucket telemetry round-trips identically.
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
        let modelURL = SettingsStore.neuralModelsDirectoryURL.appendingPathComponent("rescorer.mlmodelc")
        let tokURL = SettingsStore.neuralModelsDirectoryURL.appendingPathComponent("rescorer_tokenizer.json")
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: tokURL.path) else {
            return
        }
        let rescorer = try XCTUnwrap(NeuralRescorer(modelURL: modelURL, tokenizerURL: tokURL))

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

        // Calling legacy 2-arg signature also advances lastCallStats.generation cleanly.
        let scores2 = try XCTUnwrap(
            rescorer.scoreCandidates(
                context: "我刚才在测试系统",
                candidates: ["memory cache 没释放", "memory cache 美食坊"]
            )
        )
        XCTAssertEqual(scores2.count, 2)
        let s2 = try XCTUnwrap(rescorer.lastCallStats)
        XCTAssertGreaterThan(s2.generation, s1.generation)
        XCTAssertGreaterThan(s2.prefixTokens, 1)
    }
}
