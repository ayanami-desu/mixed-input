import Foundation
import XCTest
@testable import MixedCore

final class EchoAdaptiveBudgetTests: XCTestCase {
    private func assertFastBudget(_ host: InputSessionHost, codeLength: Int, _ message: String = "", file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: codeLength), InputSessionHost.fastSyncWaitBudgetSeconds, accuracy: 1e-9, message, file: file, line: line)
    }

    private func keyEvent(
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        ch: String,
        keyCode: UInt16 = 0
    ) -> ShellKeyEvent {
        ShellKeyEvent(
            sessionID: sessionID,
            generation: generation,
            sequence: sequence,
            kind: .keyDown,
            keyCode: keyCode,
            characters: ch,
            charactersIgnoringModifiers: ch.lowercased(),
            collectTimings: true
        )
    }

    func testLengthBucketClassification() {
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 0), .len1)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 1), .len1)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 2), .len2)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 3), .len3to4)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 4), .len3to4)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 5), .len5to8)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 8), .len5to8)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 9), .len9to16)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 16), .len9to16)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 17), .len17Plus)
        XCTAssertEqual(InputSessionHost.DecodeLengthBucket.bucket(forLength: 42), .len17Plus)
    }

    func testPerBucketEWMAInitializationUpdatesAndReset() {
        let engine = StubInputEngine(delayMs: 0)
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })

        // Initially no stats -> all buckets use fastSyncWaitBudgetSeconds (4ms)
        for bucket in InputSessionHost.DecodeLengthBucket.allCases {
            XCTAssertNil(host.adaptiveDecodeBucketStats(for: bucket))
        }
        assertFastBudget(host, codeLength: 2)

        // 1st sample (10ms) in bucket 2: initializes EWMA to 10ms, still below warmup count (2) -> retains 4ms budget
        host.lock.withLock {
            host.recordDecodeLatencyLocked(codeLength: 2, decodeNs: 10_000_000)
        }
        let s1 = host.adaptiveDecodeBucketStats(for: .len2)
        XCTAssertEqual(s1?.sampleCount, 1)
        XCTAssertEqual(s1?.ewmaDecodeMs ?? 0.0, 10.0, accuracy: 1e-6)
        assertFastBudget(host, codeLength: 2, "Warmup requires at least 2 samples before disabling sync-wait budget")

        // Fast 1-key samples must stay isolated in `.len1` and never dilute `.len2` EWMA!
        host.lock.withLock {
            host.recordDecodeLatencyLocked(codeLength: 1, decodeNs: 200_000)
            host.recordDecodeLatencyLocked(codeLength: 1, decodeNs: 200_000)
        }
        XCTAssertEqual(host.adaptiveDecodeBucketStats(for: .len1)?.sampleCount, 2)
        XCTAssertEqual(host.adaptiveDecodeBucketStats(for: .len2)?.sampleCount, 1)
        assertFastBudget(host, codeLength: 1)

        // 2nd sample (6ms) in bucket 2: EWMA = 0.3 * 6.0 + 0.7 * 10.0 = 8.8ms (> 3.0ms) -> switches to 0.0 for len=2 only
        host.lock.withLock {
            host.recordDecodeLatencyLocked(codeLength: 2, decodeNs: 6_000_000)
        }
        let s2 = host.adaptiveDecodeBucketStats(for: .len2)
        XCTAssertEqual(s2?.sampleCount, 2)
        let expectedEWMA = InputSessionHost.adaptiveSyncWaitEWMAAlpha * 6.0
            + (1.0 - InputSessionHost.adaptiveSyncWaitEWMAAlpha) * 10.0
        XCTAssertEqual(s2?.ewmaDecodeMs ?? 0.0, expectedEWMA, accuracy: 1e-6)
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 2), 0.0, accuracy: 1e-9)
        assertFastBudget(host, codeLength: 1, "Slow 2-key Stage-1 EWMA must not disable 1-key fast lexicon sync-wait budget")

        // Other buckets remain independent and retain 4ms budget
        XCTAssertNil(host.adaptiveDecodeBucketStats(for: .len3to4))
        assertFastBudget(host, codeLength: 3)

        // Bucket 5-8 with fast samples (1.5ms, 2.5ms -> EWMA = 1.8ms <= 3.0ms) keeps 4ms budget
        host.lock.withLock {
            host.recordDecodeLatencyLocked(codeLength: 5, decodeNs: 1_500_000)
            host.recordDecodeLatencyLocked(codeLength: 8, decodeNs: 2_500_000)
        }
        let s58 = host.adaptiveDecodeBucketStats(for: .len5to8)
        XCTAssertEqual(s58?.sampleCount, 2)
        XCTAssertLessThanOrEqual(s58?.ewmaDecodeMs ?? 99.0, 3.0)
        assertFastBudget(host, codeLength: 6)

        // invalidateCache() resets adaptive bucket stats so a newly loaded engine starts fresh
        host.invalidateCache()
        XCTAssertNil(host.adaptiveDecodeBucketStats(for: .len1))
        XCTAssertNil(host.adaptiveDecodeBucketStats(for: .len2))
        assertFastBudget(host, codeLength: 2)
    }

    func testSlowBucketSwitchesToZeroSyncWaitAndEliminates4msStall() {
        let engine = StubInputEngine(
            delayMs: 0,
            delayByBucket: [.len1: 18],
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "m": [makeCandidate("吗", rawCode: "m")],
                "w": [makeCandidate("我", rawCode: "w")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "slow-bucket"

        // Sample 1 ("n", len=1): warms up bucket 1
        let r1 = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 1, sequence: 1, ch: "n"))
        XCTAssertTrue(r1.candidatesPending)
        let a1 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
        XCTAssertEqual(a1.candidatePanel?.candidates, ["你"])

        // Sample 2 ("m", len=1 in gen 2): finishes warmup -> EWMA > 3.0ms -> budget becomes 0.0
        let r2 = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 2, sequence: 1, ch: "m"))
        XCTAssertTrue(r2.candidatesPending)
        let a2 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 2, sequence: 1))
        XCTAssertEqual(a2.candidatePanel?.candidates, ["吗"])

        let stats = host.adaptiveDecodeBucketStats(for: .len1)
        XCTAssertEqual(stats?.sampleCount, 2)
        XCTAssertGreaterThan(stats?.ewmaDecodeMs ?? 0.0, InputSessionHost.adaptiveSyncWaitThresholdMs)
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 1), 0.0, accuracy: 1e-9)

        // Sample 3 in a fresh generation ("w", len=1): must return immediately with zero 4ms sync wait!
        let t0 = DispatchTime.now().uptimeNanoseconds
        let r3 = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 3, sequence: 1, ch: "w"))
        let echoMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        XCTAssertTrue(r3.consumed)
        XCTAssertTrue(r3.isComposing)
        XCTAssertTrue(r3.candidatesPending)
        XCTAssertNil(r3.candidatePanel, "Immediate Echo-First return must retain previous candidate panel (nil update)")
        XCTAssertEqual(r3.markedText?.text, "w")
        XCTAssertLessThan(echoMs, 3.0, "Adaptive 0ms sync-wait budget must avoid the 4ms blocking stall (got \(echoMs) ms)")

        let a3 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 3, sequence: 1))
        XCTAssertFalse(a3.droppedStale)
        XCTAssertEqual(a3.candidatePanel?.candidates, ["我"])
    }

    func testFastBucketRetainsSyncWaitBudgetAndGetsSyncHits() {
        let engine = StubInputEngine(
            delayMs: 0,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你", rawCode: "ni")],
                "nih": [makeCandidate("你好", rawCode: "nih")],
                "nihc": [makeCandidate("你好", rawCode: "nihc")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "fast-bucket"

        for (idx, ch) in "nihc".enumerated() {
            let seq = UInt64(idx + 1)
            let resp = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 1, sequence: seq, ch: String(ch)))
            XCTAssertTrue(resp.consumed)
            XCTAssertFalse(resp.candidatesPending, "Fast decode (<=3ms) should complete within 4ms sync-wait budget")
            XCTAssertNotNil(resp.candidatePanel)
            XCTAssertEqual(resp.panelVersion, seq)
        }

        let stats1 = host.adaptiveDecodeBucketStats(for: .len1)
        let stats2 = host.adaptiveDecodeBucketStats(for: .len2)
        let stats34 = host.adaptiveDecodeBucketStats(for: .len3to4)
        XCTAssertEqual(stats1?.sampleCount, 1)
        XCTAssertEqual(stats2?.sampleCount, 1)
        XCTAssertEqual(stats34?.sampleCount, 2)
        XCTAssertLessThanOrEqual(stats1?.ewmaDecodeMs ?? 99.0, InputSessionHost.adaptiveSyncWaitThresholdMs)
        XCTAssertLessThanOrEqual(stats2?.ewmaDecodeMs ?? 99.0, InputSessionHost.adaptiveSyncWaitThresholdMs)
        XCTAssertLessThanOrEqual(stats34?.ewmaDecodeMs ?? 99.0, InputSessionHost.adaptiveSyncWaitThresholdMs)
        for len in [1, 2, 4] { assertFastBudget(host, codeLength: len) }
    }

    func testAdaptiveBudgetRecoversWhenBucketSpeedsUpAgain() {
        let engine = StubInputEngine(delayMs: 0, delayByBucket: [.len1: 12])
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "recover-bucket"

        // Drive bucket 1 into 0ms sync-wait mode
        for gen in UInt64(1)...2 {
            let r = host.handleKeyEvent(keyEvent(sessionID: sid, generation: gen, sequence: 1, ch: "a"))
            XCTAssertTrue(r.candidatesPending)
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: gen, sequence: 1))
        }
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 1), 0.0, accuracy: 1e-9)

        // Speed engine back up to 0ms; async completions should decay EWMA below 3.0ms and restore 4ms sync budget
        engine.setDelay(ms: 0, for: .len1)
        for gen in UInt64(3)...12 {
            let r = host.handleKeyEvent(keyEvent(sessionID: sid, generation: gen, sequence: 1, ch: "b"))
            if r.candidatesPending {
                _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: gen, sequence: 1))
            }
        }

        XCTAssertLessThanOrEqual(
            host.adaptiveDecodeBucketStats(for: .len1)?.ewmaDecodeMs ?? 99.0,
            InputSessionHost.adaptiveSyncWaitThresholdMs
        )
        assertFastBudget(host, codeLength: 1, "EWMA must recover and re-enable 4ms sync-wait budget once decodes become fast again")
    }

    func testEchoFirstInvariantsRemainIntactUnderZeroSyncWait() {
        let engine = StubInputEngine(
            identity: 99,
            delayMs: 20,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("拟", rawCode: "ni")],
                "nih": [makeCandidate("你好吗", rawCode: "nih")],
                "nihc": [
                    makeCandidate("你好", rawCode: "nihc"),
                    makeCandidate("拟好", rawCode: "nihc"),
                ],
            ]
        )
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { engine },
            panelBarrierTimeoutSeconds: 0.5
        )

        // Pre-warm len1, len2, and 3-4 buckets into 0ms adaptive sync-wait mode
        host.lock.withLock {
            host.recordDecodeLatencyLocked(codeLength: 1, decodeNs: 20_000_000)
            host.recordDecodeLatencyLocked(codeLength: 1, decodeNs: 20_000_000)
            host.recordDecodeLatencyLocked(codeLength: 2, decodeNs: 20_000_000)
            host.recordDecodeLatencyLocked(codeLength: 2, decodeNs: 20_000_000)
            host.recordDecodeLatencyLocked(codeLength: 3, decodeNs: 20_000_000)
            host.recordDecodeLatencyLocked(codeLength: 4, decodeNs: 20_000_000)
        }
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 1), 0.0, accuracy: 1e-9)
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 2), 0.0, accuracy: 1e-9)
        XCTAssertEqual(host.adaptiveSyncWaitBudgetSeconds(forCodeLength: 4), 0.0, accuracy: 1e-9)

        let sid = "invariants-zero-wait"

        // 1. Rapid typing with 0ms sync-wait preserves monotonic panelVersion, provisional markedText, and I1/I2 latest-wins
        let expectedPreedits = ["n", "ni", "ni'h", "ni'hc"]
        for (idx, ch) in "nihc".enumerated() {
            let seq = UInt64(idx + 1)
            let r = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 1, sequence: seq, ch: String(ch)))
            XCTAssertTrue(r.consumed)
            XCTAssertTrue(r.isComposing)
            XCTAssertTrue(r.candidatesPending)
            XCTAssertNil(r.candidatePanel)
            XCTAssertEqual(r.panelVersion, seq)
            XCTAssertEqual(r.markedText?.text, expectedPreedits[idx])
        }

        // Stale awaitCandidates for earlier sequences must be dropped (Invariant I1)
        XCTAssertTrue(host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1)).droppedStale)
        XCTAssertTrue(host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2)).droppedStale)
        XCTAssertTrue(host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 3)).droppedStale)

        // Stale mouse click with old panelVersion=1 while seq=4 is pending must be ignored (Invariant I5)
        let staleClick = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: 5,
            command: .selectCandidate(index: 0),
            expectedPanelVersion: 1
        ))
        XCTAssertFalse(staleClick.consumed)
        XCTAssertTrue(staleClick.commits.isEmpty)

        // Immediate Space must still wait on deterministic barrier and commit decoded Top-1 "你好" (Invariant I4)
        let spaceResp = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 1,
            sequence: 6,
            kind: .keyDown,
            keyCode: 49,
            characters: " ",
            charactersIgnoringModifiers: " ",
            collectTimings: true
        ))
        XCTAssertTrue(spaceResp.consumed)
        XCTAssertFalse(spaceResp.isComposing)
        XCTAssertEqual(spaceResp.commits, [CommitTextAction(text: "你好")])

        // 2. Prefix-cache fast path must STILL return synchronously even when adaptive sync-wait budget is 0.0 (Invariant I6)
        let r1 = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 2, sequence: 1, ch: "n"))
        XCTAssertTrue(r1.candidatesPending)
        let a1 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 2, sequence: 1))
        XCTAssertEqual(a1.candidatePanel?.candidates, ["你"])

        let r2 = host.handleKeyEvent(keyEvent(sessionID: sid, generation: 2, sequence: 2, ch: "i"))
        XCTAssertTrue(r2.candidatesPending)
        _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 2, sequence: 2))

        // Backspace 'ni' -> 'n' hits prefix cache synchronously with candidatesPending == false!
        let bsResp = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 2,
            sequence: 3,
            kind: .keyDown,
            keyCode: 51,
            characters: "\u{7F}",
            collectTimings: true
        ))
        XCTAssertTrue(bsResp.consumed)
        XCTAssertFalse(bsResp.candidatesPending, "Prefix-cache hit must bypass adaptive 0ms wait and return synchronously")
        XCTAssertEqual(bsResp.engineTimings?.cacheHit, true)
        XCTAssertEqual(bsResp.candidatePanel?.candidates, ["你"])
    }
}
