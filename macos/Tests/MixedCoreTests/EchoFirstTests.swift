import Foundation
import XCTest
@testable import MixedCore
#if os(macOS)
import Darwin
#endif

final class EchoFirstTests: XCTestCase {
    func testProtocolVersionAndWireRoundTrips() throws {
        XCTAssertEqual(MixedInputEngineXPC.protocolVersion, 6)

        let awaitReq = AwaitCandidatesRequest(sessionID: "s1", generation: 3, sequence: 7, collectTimings: true)
        let awaitData = try JSONEncoder().encode(awaitReq)
        XCTAssertEqual(try JSONDecoder().decode(AwaitCandidatesRequest.self, from: awaitData), awaitReq)

        let cmd = SessionCommandRequest(
            sessionID: "s1",
            generation: 3,
            sequence: 8,
            command: .selectCandidate(index: 0),
            expectedPanelVersion: 7
        )
        let cmdData = try JSONEncoder().encode(cmd)
        XCTAssertEqual(try JSONDecoder().decode(SessionCommandRequest.self, from: cmdData), cmd)

        let resp = ShellActionResponse(
            consumed: true,
            isComposing: true,
            markedText: MarkedTextUpdate(text: "ni'h", utf16CursorLocation: 4, isEditingMidString: false),
            candidatePanel: nil,
            generation: 3,
            sequence: 7,
            droppedStale: false,
            candidatesPending: true,
            panelVersion: 7
        )
        let respData = try JSONEncoder().encode(resp)
        XCTAssertEqual(try JSONDecoder().decode(ShellActionResponse.self, from: respData), resp)
    }

    func testSlowEngineReturnsInstantEchoAndDeliversCandidatesViaAwaitCandidates() {
        let mock = StubInputEngine(
            delayMs: 25,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你", rawCode: "ni"), makeCandidate("拟", rawCode: "ni")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "echo-basic"

        let t0 = DispatchTime.now().uptimeNanoseconds
        let r1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 1,
            sequence: 1,
            kind: .keyDown,
            keyCode: 0,
            characters: "n",
            charactersIgnoringModifiers: "n",
            collectTimings: true
        ))
        let echoMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        XCTAssertTrue(r1.consumed)
        XCTAssertTrue(r1.isComposing)
        XCTAssertTrue(r1.candidatesPending, "Slow >4ms decode must return candidatesPending=true")
        XCTAssertNil(r1.candidatePanel)
        XCTAssertEqual(r1.panelVersion, 1)
        XCTAssertEqual(r1.markedText?.text, "n")
        XCTAssertLessThan(echoMs, 12.0, "EchoLatency must stay well below slow 25ms decode")

        let async1 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1, collectTimings: true))
        XCTAssertFalse(async1.droppedStale)
        XCTAssertFalse(async1.candidatesPending)
        XCTAssertNil(async1.markedText, "v1 Echo-First invariant: async delivery never updates markedText")
        XCTAssertEqual(async1.panelVersion, 1)
        XCTAssertEqual(async1.candidatePanel?.candidates, ["你"])
        XCTAssertGreaterThan(async1.engineTimings?.decodeUs ?? 0, 15_000.0)

        #if os(macOS)
        XCTAssertEqual(mock.observedQoSRaw.first, QOS_CLASS_USER_INTERACTIVE.rawValue, "Invariant I9: decodeQueue must run at userInteractive QoS")
        #endif
    }

    func testLockNotHeldDuringDecodeAndLatestWinsDropsIntermediateJob() {
        let mock = StubInputEngine(
            delayMs: 35,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你", rawCode: "ni")],
                "nih": [makeCandidate("你好吗", rawCode: "nih")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "latest-wins"

        // Key 1 starts slow 35ms decode on decodeQueue
        let r1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n"
        ))
        XCTAssertTrue(r1.candidatesPending)

        // Wait until key 1 actually enters StubInputEngine.decode (so key 1 is in-flight)
        XCTAssertEqual(mock.decodeEntered.wait(timeout: .now() + 1.0), .success)

        // While key 1 is sleeping inside decode(), keys 2 and 3 MUST acquire lock and echo in <12ms (Invariant I3!)
        let t2 = DispatchTime.now().uptimeNanoseconds
        let r2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
            characters: "i", charactersIgnoringModifiers: "i"
        ))
        let ms2 = Double(DispatchTime.now().uptimeNanoseconds &- t2) / 1_000_000.0
        XCTAssertLessThan(ms2, 12.0, "Invariant I3: lock must NOT be held during key 1 decode")
        XCTAssertEqual(r2.markedText?.text, "ni")
        XCTAssertTrue(r2.candidatesPending)

        let t3 = DispatchTime.now().uptimeNanoseconds
        let r3 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 0,
            characters: "h", charactersIgnoringModifiers: "h"
        ))
        let ms3 = Double(DispatchTime.now().uptimeNanoseconds &- t3) / 1_000_000.0
        XCTAssertLessThan(ms3, 12.0, "Invariant I3: lock must NOT be held during key 1 decode")
        XCTAssertEqual(r3.markedText?.text, "ni'h")
        XCTAssertTrue(r3.candidatesPending)

        // Stale awaitCandidates for seq 1 and 2 must be dropped (Invariant I1)
        let a1 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
        let a2 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2))
        XCTAssertTrue(a1.droppedStale)
        XCTAssertTrue(a2.droppedStale)

        // Latest seq 3 delivers final decoded candidates
        let a3 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 3))
        XCTAssertFalse(a3.droppedStale)
        XCTAssertEqual(a3.candidatePanel?.candidates, ["你好吗"])

        // Invariant I2: intermediate "ni" job was superseded before decode() ran!
        let decoded = mock.lock.withLock { mock.decodedCodes }
        XCTAssertEqual(decoded, ["n", "nih"], "Invariant I2: intermediate 'ni' job must be dropped before running decode")
    }

    func testDeterministicBarrierForSpaceCommitAndDigitSelection() {
        let mock = StubInputEngine(
            delayMs: 25,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "nihc": [
                    makeCandidate("你好", rawCode: "nihc"),
                    makeCandidate("拟好", rawCode: "nihc"),
                ],
            ]
        )
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { mock },
            panelBarrierTimeoutSeconds: 0.5
        )
        let sid = "barrier-commit"

        for (idx, ch) in "nihc".enumerated() {
            let r = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(idx + 1),
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch)
            ))
            XCTAssertTrue(r.candidatesPending)
        }

        // Immediately press Space (no gap) -> must wait on deterministic barrier and commit final decoded Top-1 "你好"
        let spaceResp = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 1,
            sequence: 5,
            kind: .keyDown,
            keyCode: 49,
            characters: " ",
            charactersIgnoringModifiers: " ",
            collectTimings: true
        ))
        XCTAssertTrue(spaceResp.consumed)
        XCTAssertFalse(spaceResp.isComposing)
        XCTAssertEqual(spaceResp.commits, [CommitTextAction(text: "你好")])
        XCTAssertTrue(spaceResp.engineTimings?.barrierWaited ?? false)
        XCTAssertFalse(spaceResp.engineTimings?.barrierTimedOut ?? true)

        // Also test digit '2' selecting 2nd candidate while decode is in-flight (Invariant I4/I5)
        for (idx, ch) in "nihc".enumerated() {
            _ = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 2,
                sequence: UInt64(idx + 1),
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch)
            ))
        }
        let digit2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 2,
            sequence: 5,
            kind: .keyDown,
            keyCode: 19,
            characters: "2",
            charactersIgnoringModifiers: "2"
        ))
        XCTAssertEqual(digit2.commits, [CommitTextAction(text: "拟好")])
    }

    func testStaleMouseClickWithMismatchedPanelVersionIsIgnored() {
        let mock = StubInputEngine(
            delayMs: 25,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("拟", rawCode: "ni")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "stale-click"

        // Type 'n' (seq=1) and await candidates so panelVersion=1 is rendered
        let r1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n"
        ))
        XCTAssertTrue(r1.candidatesPending)
        let a1 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
        XCTAssertEqual(a1.panelVersion, 1)

        // Type 'i' (seq=2), which is pending in background
        let r2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
            characters: "i", charactersIgnoringModifiers: "i"
        ))
        XCTAssertTrue(r2.candidatesPending)

        // Click candidate 0 carrying old expectedPanelVersion=1 while seq=2 is pending -> MUST BE IGNORED
        let staleClickDuringPending = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: 3,
            command: .selectCandidate(index: 0),
            expectedPanelVersion: 1
        ))
        XCTAssertFalse(staleClickDuringPending.consumed)
        XCTAssertTrue(staleClickDuringPending.isComposing)
        XCTAssertTrue(staleClickDuringPending.commits.isEmpty)
        XCTAssertFalse(staleClickDuringPending.droppedStale)

        // Await seq=2 (should STILL succeed despite seq=3 stale click!)
        let a2 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2))
        XCTAssertFalse(a2.droppedStale)
        XCTAssertEqual(a2.panelVersion, 2)
        XCTAssertEqual(a2.candidatePanel?.candidates, ["拟"])

        // Click with old expectedPanelVersion=1 after seq=2 already rendered -> MUST STILL BE IGNORED
        let staleClickAfterRender = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: 4,
            command: .selectCandidate(index: 0),
            expectedPanelVersion: 1
        ))
        XCTAssertFalse(staleClickAfterRender.consumed)
        XCTAssertTrue(staleClickAfterRender.isComposing)
        XCTAssertTrue(staleClickAfterRender.commits.isEmpty)

        // Click with matching expectedPanelVersion=2 -> COMMITS!
        let validClick = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: 5,
            command: .selectCandidate(index: 0),
            expectedPanelVersion: 2
        ))
        XCTAssertTrue(validClick.consumed)
        XCTAssertFalse(validClick.isComposing)
        XCTAssertEqual(validClick.commits, [CommitTextAction(text: "拟")])
    }

    func testCommitCompositionObeys16MsCap() {
        let stalledEngine = StubInputEngine(
            delayMs: 80,
            map: ["n": [makeCandidate("你", rawCode: "n")]]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { stalledEngine })
        let sid = "commit-cap"

        let r1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n"
        ))
        XCTAssertTrue(r1.candidatesPending)

        let t0 = DispatchTime.now().uptimeNanoseconds
        let commitResp = host.handleSessionCommand(SessionCommandRequest(
            sessionID: sid,
            generation: 1,
            sequence: 2,
            command: .commitComposition
        ))
        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        XCTAssertTrue(commitResp.consumed)
        XCTAssertFalse(commitResp.isComposing)
        XCTAssertEqual(commitResp.commits, [CommitTextAction(text: "n")])
        XCTAssertLessThan(elapsedMs, 35.0, "Invariant I7: commitComposition barrier must cap at 16ms and never block for 80ms")
    }

    func testBackspaceCacheMissEchoesAsyncAndCacheHitReturnsSync() throws {
        let engine = StubInputEngine(
            identity: 42,
            delayMs: 20,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("拟", rawCode: "ni")],
                "nih": [makeCandidate("你好", rawCode: "nih")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let driver = SessionDriver(host: host, sessionID: "backspace-i6")

        // Type n -> i -> h rapidly so 'ni' is skipped by latest-wins (uncached) while 'n' was cached!
        _ = driver.sendKey(chars: "n")
        XCTAssertEqual(engine.decodeEntered.wait(timeout: .now() + 1.0), .success)
        _ = driver.sendKey(chars: "i")
        _ = driver.sendKey(chars: "h")
        let a3 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver.sessionID, generation: 1, sequence: 3))
        XCTAssertEqual(a3.candidatePanel?.candidates, ["你好"])

        // Backspace 1: 'nih' -> 'ni' (missed cache because 'ni' was skipped by latest-wins -> instant echo + async decode)
        let bsMiss = driver.sendKey(keyCode: 51, chars: "\u{7F}")
        XCTAssertTrue(bsMiss.candidatesPending, "Invariant I6: uncached backspace must still echo instantly with candidatesPending=true")
        XCTAssertEqual(bsMiss.markedText?.text, "ni")
        let a4 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver.sessionID, generation: 1, sequence: 4))
        XCTAssertEqual(a4.candidatePanel?.candidates, ["拟"])

        // Backspace 2: 'ni' -> 'n' (cached from seq=1 -> sync hit with candidatesPending=false!)
        let bsHit = driver.sendKey(keyCode: 51, chars: "\u{7F}", collectTimings: true)
        XCTAssertFalse(bsHit.candidatesPending, "Invariant I6: cached backspace must return synchronously")
        XCTAssertEqual(bsHit.engineTimings?.cacheHit, true)
        XCTAssertEqual(bsHit.candidatePanel?.candidates, ["你"])
    }

    #if os(macOS)
    func testRealMachXPCAwaitCandidatesDoesNotBlockSubsequentKeyEvent() throws {
        let mock = StubInputEngine(
            delayMs: 30,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你好", rawCode: "ni")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let handler = HostBackedXPCHandler(host: host)
        let (listener, delegate) = makeAnonymousXPCListener(handler: handler)
        defer { _ = delegate; listener.invalidate() }

        let client = EngineXPCClient(endpoint: listener.endpoint, requestTimeoutSeconds: 0.5, coldStartTimeoutSeconds: 1.0)
        XCTAssertEqual(client.fetchStatus(timeout: 1.0)?.protocolVersion, 6)

        let sid = "mach-echo-first"
        let r1 = client.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n"
        ))
        XCTAssertEqual(r1?.candidatesPending, true)

        // Dispatch awaitCandidates(1) on background queue while immediately sending key 2 on the SAME XPC client!
        let awaitDone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInteractive).async {
            let a1 = client.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
            XCTAssertNotNil(a1)
            awaitDone.signal()
        }

        // Wait briefly so awaitCandidates(1) has already arrived at the XPC server
        Thread.sleep(forTimeInterval: 0.003)

        let t2 = DispatchTime.now().uptimeNanoseconds
        let r2 = client.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
            characters: "i", charactersIgnoringModifiers: "i"
        ))
        let ms2 = Double(DispatchTime.now().uptimeNanoseconds &- t2) / 1_000_000.0

        XCTAssertEqual(r2?.candidatesPending, true)
        XCTAssertEqual(r2?.markedText?.text, "ni")
        XCTAssertLessThan(ms2, 12.0, "Non-blocking awaitCandidates must NEVER stall subsequent handleKeyEvent on the same NSXPCConnection")
        XCTAssertEqual(awaitDone.wait(timeout: .now() + 1.0), .success)

        let a2 = client.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2))
        XCTAssertEqual(a2?.candidatePanel?.candidates, ["你好"])
    }
    #endif

    func testHyphenWaitsOnBarrierForDeterministicEnglishVsPaginationRouting() {
        let mock = StubInputEngine(
            delayMs: 25,
            map: [
                "gpt": [makeCandidate("GPT", rawCode: "gpt", isEnglish: true)],
                "nihc": [
                    makeCandidate("你好", rawCode: "nihc"),
                    makeCandidate("拟好", rawCode: "nihc"),
                    makeCandidate("尼好", rawCode: "nihc"),
                    makeCandidate("你号", rawCode: "nihc"),
                    makeCandidate("逆好", rawCode: "nihc"),
                    makeCandidate("呢好", rawCode: "nihc"),
                    makeCandidate("腻好", rawCode: "nihc"),
                    makeCandidate("泥好", rawCode: "nihc"),
                ],
            ]
        )
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { mock },
            panelBarrierTimeoutSeconds: 0.5
        )

        // 1. English token "gpt" + "-" -> waits on barrier -> recognizes English tail -> appends "-" to rawCode ("gpt-")
        for (idx, ch) in "gpt".enumerated() {
            _ = host.handleKeyEvent(ShellKeyEvent(
                sessionID: "hyphen-en", generation: 1, sequence: UInt64(idx + 1),
                kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch)
            ))
        }
        let hyphenEn = host.handleKeyEvent(ShellKeyEvent(
            sessionID: "hyphen-en", generation: 1, sequence: 4,
            kind: .keyDown, keyCode: 27, characters: "-", charactersIgnoringModifiers: "-",
            collectTimings: true
        ))
        XCTAssertTrue(hyphenEn.engineTimings?.barrierWaited ?? false)
        XCTAssertEqual(hyphenEn.markedText?.text, "gpt-")

        // 2. Chinese token "nihc" + "=" (page 2) then "-" (page 1) -> waits on barrier -> paginates without leaking "-"
        for (idx, ch) in "nihc".enumerated() {
            _ = host.handleKeyEvent(ShellKeyEvent(
                sessionID: "hyphen-cn", generation: 1, sequence: UInt64(idx + 1),
                kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch)
            ))
        }
        let page2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: "hyphen-cn", generation: 1, sequence: 5,
            kind: .keyDown, keyCode: 24, characters: "=", charactersIgnoringModifiers: "=", pageSize: 7,
            collectTimings: true
        ))
        XCTAssertTrue(page2.engineTimings?.barrierWaited ?? false)
        XCTAssertEqual(page2.candidatePanel?.selectedIndex, 7)

        let page1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: "hyphen-cn", generation: 1, sequence: 6,
            kind: .keyDown, keyCode: 27, characters: "-", charactersIgnoringModifiers: "-", pageSize: 7
        ))
        XCTAssertEqual(page1.candidatePanel?.selectedIndex, 0)
        XCTAssertEqual(page1.markedText?.text, "ni'hc")
    }

    func testIsJobSupersededAndStage1ToStage2CooperativeCancellation() throws {
        // 1. Verify InputSessionHost.isJobSuperseded tracks active vs superseded/reset/generation transitions.
        let mock = StubInputEngine(
            delayMs: 30,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("拟", rawCode: "ni")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "coop-cancel"

        let r1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n"
        ))
        XCTAssertTrue(r1.candidatesPending)
        XCTAssertEqual(mock.decodeEntered.wait(timeout: .now() + 1.0), .success)
        XCTAssertFalse(host.isJobSuperseded(sessionID: sid, generation: 1, sequence: 1))

        let r2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
            characters: "i", charactersIgnoringModifiers: "i"
        ))
        XCTAssertTrue(r2.candidatesPending)
        XCTAssertTrue(host.isJobSuperseded(sessionID: sid, generation: 1, sequence: 1))
        XCTAssertFalse(host.isJobSuperseded(sessionID: sid, generation: 1, sequence: 2))

        // Wait for seq=2 to finish, after which no pending decode job remains for seq=2.
        let a2 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2))
        XCTAssertEqual(a2.candidatePanel?.candidates, ["拟"])
        XCTAssertTrue(host.isJobSuperseded(sessionID: sid, generation: 1, sequence: 2))

        // 2. Wire InputSessionHost.isJobSuperseded into live NeuralEngine.decodeWithTimings between Stage-1 and Stage-2.
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine() else {
            return
        }

        let liveHost = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let liveSid = "coop-cancel-live"
        _ = liveHost.handleKeyEvent(ShellKeyEvent(
            sessionID: liveSid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "y", charactersIgnoringModifiers: "y"
        ))
        XCTAssertEqual(mock.decodeEntered.wait(timeout: .now() + 1.0), .success)

        final class CheckCounter: @unchecked Sendable { var calls = 0 }
        let counter = CheckCounter()
        let (cands, timings) = neural.decodeWithTimings(
            rawCode: "yiyi",
            context: TypingContext(),
            limit: 8,
            isCancelled: {
                counter.calls += 1
                if counter.calls == 2 {
                    // Supersede seq=1 right after Stage-1 finishes and before Stage-2 Rescorer runs.
                    _ = liveHost.handleKeyEvent(ShellKeyEvent(
                        sessionID: liveSid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
                        characters: "i", charactersIgnoringModifiers: "i"
                    ))
                }
                return liveHost.isJobSuperseded(sessionID: liveSid, generation: 1, sequence: 1)
            }
        )
        XCTAssertTrue(cands.isEmpty, "Job superseded between Stage-1 and Stage-2 must abort and return empty")
        XCTAssertGreaterThan(timings.stage1AneNs, 0, "Stage-1 ANE should have executed before superseding keystroke")
        XCTAssertEqual(timings.rescorerNs, 0, "Stage-2 Rescorer must be skipped when superseded")
        XCTAssertNil(timings.rescorerStats)
    }

    func testBarrierTimeoutEqualLengthOverwriteNeverCommitsStaleCandidateOrPollutesMemory() {
        let engine = StubInputEngine(
            delayByCode: ["nimf": 250],
            map: [
                "nimf": [makeCandidate("你们", rawCode: "nimf")],
                "nihc": [makeCandidate("你好", rawCode: "nihc")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let driver = SessionDriver(host: host, sessionID: "stale-equal-len-timeout")

        // 1. Type `nihc` and await its decoded panel ("你好", consumedCodeLength=4).
        var lastTyped: ShellActionResponse?
        for ch in ["n", "i", "h", "c"] { lastTyped = driver.sendKey(chars: ch) }
        let ready = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver.sessionID, generation: 1, sequence: driver.sequence))
        let delivered = ready.candidatePanel?.candidates ?? lastTyped?.candidatePanel?.candidates
        XCTAssertEqual(delivered?.first, "你好")

        // 2. Backspace twice (`ni`) and overwrite with equal-length `mf` (`nimf`, length 4) whose decode stalls.
        _ = driver.sendKey(keyCode: 51)
        _ = driver.sendKey(keyCode: 51)
        _ = driver.sendKey(chars: "m")
        _ = driver.sendKey(chars: "f")

        // 3. Press Space immediately: barrier times out while stale panel still had length-4 "你好".
        // Must NOT commit stale "你好", must commit raw fallback "nimf", and must NOT pollute UserMemory!
        let commitResp = driver.sendKey(keyCode: 49, chars: " ")
        XCTAssertEqual(commitResp.commits.map(\.text), ["nimf"])
        host.drainLearningQueue()
        XCTAssertTrue(engine.recordedFeedbacks.isEmpty, "Timeout fallback commit must not record learning")
    }

    func testPunctuationCommitDispatchesSinglePrewarmWithFinalContext() {
        let engine = StubInputEngine(
            map: [
                "nihc": [makeCandidate("你好", rawCode: "nihc")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let driver = SessionDriver(host: host, sessionID: "punct-single-prewarm")
        let baseCtx = TypingContext(precedingText: "刚才")

        for ch in ["n", "i", "h", "c"] {
            _ = driver.sendKey(chars: ch, context: baseCtx)
        }
        _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver.sessionID, generation: 1, sequence: driver.sequence))
        XCTAssertTrue(engine.prewarmedContexts.isEmpty, "Typing without committing should not prewarm")

        // Press comma to commit both the active composition ("你好") and full-width Chinese punctuation ("，").
        let punctResp = driver.sendKey(keyCode: 43, chars: ",", context: baseCtx)
        XCTAssertTrue(punctResp.consumed)
        XCTAssertFalse(punctResp.isComposing)
        XCTAssertEqual(punctResp.commits.map(\.text), ["你好", "，"])
        host.drainLearningQueue()
        XCTAssertEqual(
            engine.prewarmedContexts,
            ["刚才你好，"],
            "completePunctuationLocked must suppress intermediate prewarm and dispatch exactly one prewarm with composition + punctuation"
        )
    }

    func testShellEchoFirstInvariantsInMixedInputControllerSource() throws {
        let controllerSrc = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputApp")
        XCTAssertTrue(controllerSrc.contains("activeController"), "Invariant I1: shell must guard singleton CandidateWindowController with activeController")
        XCTAssertTrue(controllerSrc.contains("allowClientRectQuery: false"), "Invariant I8: async candidate paint must never query IMKTextInput")
        XCTAssertTrue(controllerSrc.contains("expectedPanelVersion"), "Invariant I5: mouse clicks must carry expectedPanelVersion")
        XCTAssertTrue(controllerSrc.contains("echoLatency"), "Telemetry: EchoLatency signpost required")
        XCTAssertTrue(controllerSrc.contains("candidatePaintLatency"), "Telemetry: CandidatePaintLatency signpost required")
    }

    func testAsyncAwaitCandidatesEmitsCollapsedSliceAndSubsequentSelectionOmitsCandidates() {
        let twenty = (0..<20).map { idx in
            makeCandidate("候\(idx)", rawCode: "ni", score: Double(100 - idx))
        }
        let mock = StubInputEngine(
            delayMs: 25,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": twenty,
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "echo-slice-delta"

        _ = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "n", charactersIgnoringModifiers: "n", pageSize: 7
        ))
        let r2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0,
            characters: "i", charactersIgnoringModifiers: "i", pageSize: 7
        ))
        XCTAssertTrue(r2.candidatesPending)

        let awaited = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 2))
        guard let panel = awaited.candidatePanel else {
            return XCTFail("Expected awaitCandidates panel update")
        }
        XCTAssertTrue(panel.visible)
        XCTAssertFalse(panel.isExpanded)
        XCTAssertEqual(panel.candidates?.count, 7, "Async awaitCandidates must emit at most pageSize (7) candidates in collapsed mode")
        XCTAssertEqual(panel.candidates, (0..<7).map { "候\($0)" })
        XCTAssertEqual(panel.totalCandidateCount, 20)
        XCTAssertEqual(panel.windowStartIndex, 0)
        XCTAssertGreaterThan(panel.candidateRevision, 0)
        let rev = panel.candidateRevision

        // Moving selection within collapsed page after async delivery must omit candidates
        let right1 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 124, pageSize: 7
        ))
        XCTAssertEqual(right1.candidatePanel?.selectedIndex, 1)
        XCTAssertNil(right1.candidatePanel?.candidates, "Selection move after awaitCandidates must omit unchanged candidates")
        XCTAssertEqual(right1.candidatePanel?.candidateRevision, rev)
        XCTAssertEqual(right1.candidatePanel?.totalCandidateCount, 20)

        // Paginating to page 2 expands and sends full list once
        let page2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 4, kind: .keyDown, keyCode: 24,
            characters: "=", charactersIgnoringModifiers: "=", pageSize: 7
        ))
        XCTAssertEqual(page2.candidatePanel?.isExpanded, true)
        XCTAssertEqual(page2.candidatePanel?.selectedIndex, 7)
        XCTAssertEqual(page2.candidatePanel?.candidates?.count, 20)
        XCTAssertEqual(page2.candidatePanel?.candidateRevision, rev)

        // Subsequent navigation in expanded grid omits candidates
        let right2 = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid, generation: 1, sequence: 5, kind: .keyDown, keyCode: 124, pageSize: 7
        ))
        XCTAssertEqual(right2.candidatePanel?.isExpanded, true)
        XCTAssertEqual(right2.candidatePanel?.selectedIndex, 8)
        XCTAssertNil(right2.candidatePanel?.candidates)
        XCTAssertEqual(right2.candidatePanel?.candidateRevision, rev)
    }

    func testKeyModifierClassificationCommandAndControlAlwaysBlock() {
        let cmdDigit = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 18,
            characters: "1",
            charactersIgnoringModifiers: "1",
            modifiers: [.command, .option]
        )
        let cmdDigitCls = InputSessionHost.KeyModifierClassification(event: cmdDigit, isComposing: true)
        XCTAssertTrue(cmdDigitCls.hasCommand)
        XCTAssertTrue(cmdDigitCls.hasOption)
        XCTAssertNil(cmdDigitCls.optionLiteralDigit)
        XCTAssertFalse(cmdDigitCls.allowOptionDigit)
        XCTAssertFalse(cmdDigitCls.allowOptionOppositePunct)
        XCTAssertTrue(cmdDigitCls.hasBlockedMods)

        let ctrlPunct = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 43,
            characters: ",",
            charactersIgnoringModifiers: ",",
            modifiers: [.control, .option]
        )
        let ctrlPunctCls = InputSessionHost.KeyModifierClassification(event: ctrlPunct, isComposing: true)
        XCTAssertTrue(ctrlPunctCls.hasControl)
        XCTAssertTrue(ctrlPunctCls.hasOption)
        XCTAssertNil(ctrlPunctCls.optionLiteralDigit)
        XCTAssertFalse(ctrlPunctCls.allowOptionDigit)
        XCTAssertFalse(ctrlPunctCls.allowOptionOppositePunct)
        XCTAssertTrue(ctrlPunctCls.hasBlockedMods)

        let plainOptionLetter = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 0,
            characters: "å",
            charactersIgnoringModifiers: "a",
            modifiers: [.option]
        )
        let plainOptionLetterCls = InputSessionHost.KeyModifierClassification(event: plainOptionLetter, isComposing: true)
        XCTAssertTrue(plainOptionLetterCls.hasOption)
        XCTAssertNil(plainOptionLetterCls.optionLiteralDigit)
        XCTAssertFalse(plainOptionLetterCls.allowOptionDigit)
        XCTAssertFalse(plainOptionLetterCls.allowOptionOppositePunct)
        XCTAssertTrue(plainOptionLetterCls.hasBlockedMods)
    }

    func testKeyModifierClassificationOptionDigitAndOppositePunctuationRules() {
        // Option + '1' (keyCode 18): allowed as literal digit only while composing without Shift,
        // and mutually exclusive with allowOptionOppositePunct.
        let optionOne = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 18,
            characters: "¡",
            charactersIgnoringModifiers: "1",
            modifiers: [.option]
        )
        let composingOne = InputSessionHost.KeyModifierClassification(event: optionOne, isComposing: true)
        XCTAssertEqual(composingOne.optionLiteralDigit, "1")
        XCTAssertTrue(composingOne.allowOptionDigit)
        XCTAssertFalse(composingOne.allowOptionOppositePunct)
        XCTAssertFalse(composingOne.hasBlockedMods)

        let idleOne = InputSessionHost.KeyModifierClassification(event: optionOne, isComposing: false)
        XCTAssertNil(idleOne.optionLiteralDigit)
        XCTAssertFalse(idleOne.allowOptionDigit)
        XCTAssertFalse(idleOne.allowOptionOppositePunct)
        XCTAssertTrue(idleOne.hasBlockedMods)

        // Option + Shift + '1' (keyCode 18 -> '!'): disallowed as literal digit, allowed as opposite-width punctuation.
        let optionShiftOne = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 18,
            characters: "⁄",
            charactersIgnoringModifiers: "!",
            modifiers: [.option, .shift]
        )
        let composingBang = InputSessionHost.KeyModifierClassification(event: optionShiftOne, isComposing: true)
        XCTAssertTrue(composingBang.hasShift)
        XCTAssertNil(composingBang.optionLiteralDigit)
        XCTAssertFalse(composingBang.allowOptionDigit)
        XCTAssertTrue(composingBang.allowOptionOppositePunct)
        XCTAssertFalse(composingBang.hasBlockedMods)

        // Option + ',' (keyCode 43): allowed as opposite-width punctuation both when composing and idle.
        let optionComma = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 43,
            characters: "≤",
            charactersIgnoringModifiers: ",",
            modifiers: [.option]
        )
        let composingComma = InputSessionHost.KeyModifierClassification(event: optionComma, isComposing: true)
        XCTAssertNil(composingComma.optionLiteralDigit)
        XCTAssertFalse(composingComma.allowOptionDigit)
        XCTAssertTrue(composingComma.allowOptionOppositePunct)
        XCTAssertFalse(composingComma.hasBlockedMods)

        let idleComma = InputSessionHost.KeyModifierClassification(event: optionComma, isComposing: false)
        XCTAssertNil(idleComma.optionLiteralDigit)
        XCTAssertFalse(idleComma.allowOptionDigit)
        XCTAssertTrue(idleComma.allowOptionOppositePunct)
        XCTAssertFalse(idleComma.hasBlockedMods)
    }

    func testKeyModifierClassificationCapsLockWithOptionCombinations() {
        // CapsLock + Option + ',' is allowed while composing, but blocked when not composing.
        let capsOptionComma = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 43,
            characters: "≤",
            charactersIgnoringModifiers: ",",
            modifiers: [.capsLock, .option]
        )
        let composingCapsComma = InputSessionHost.KeyModifierClassification(event: capsOptionComma, isComposing: true)
        XCTAssertTrue(composingCapsComma.hasCapsLock)
        XCTAssertTrue(composingCapsComma.allowOptionOppositePunct)
        XCTAssertFalse(composingCapsComma.hasBlockedMods)

        let idleCapsComma = InputSessionHost.KeyModifierClassification(event: capsOptionComma, isComposing: false)
        XCTAssertTrue(idleCapsComma.hasCapsLock)
        XCTAssertFalse(idleCapsComma.allowOptionOppositePunct)
        XCTAssertTrue(idleCapsComma.hasBlockedMods)

        // CapsLock + Option + '3' while composing is still allowed as literal digit (CapsLock does not block Option+digit).
        let capsOptionThree = ShellKeyEvent(
            sessionID: "mod-test",
            kind: .keyDown,
            keyCode: 20,
            characters: "£",
            charactersIgnoringModifiers: "3",
            modifiers: [.capsLock, .option]
        )
        let composingCapsThree = InputSessionHost.KeyModifierClassification(event: capsOptionThree, isComposing: true)
        XCTAssertTrue(composingCapsThree.hasCapsLock)
        XCTAssertEqual(composingCapsThree.optionLiteralDigit, "3")
        XCTAssertTrue(composingCapsThree.allowOptionDigit)
        XCTAssertFalse(composingCapsThree.allowOptionOppositePunct)
        XCTAssertFalse(composingCapsThree.hasBlockedMods)
    }
}
