import Foundation
import XCTest
@testable import MixedCore
#if os(macOS)
import Darwin
#endif

final class EchoFirstTests: XCTestCase {
    private final class SlowMockEngine: InputEngine, @unchecked Sendable {
        let delayMs: Int
        let lock = NSLock()
        var decodedCodes: [String] = []
        var observedQoSRaw: [UInt32] = []
        var activeDecodeStarted = DispatchSemaphore(value: 0)
        private let map: [String: [Candidate]]

        init(delayMs: Int, map: [String: [Candidate]]) {
            self.delayMs = delayMs
            self.map = map
        }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            lock.withLock {
                decodedCodes.append(rawCode)
                #if os(macOS)
                observedQoSRaw.append(qos_class_self().rawValue)
                #endif
            }
            activeDecodeStarted.signal()
            if delayMs > 0 {
                Thread.sleep(forTimeInterval: Double(delayMs) / 1000.0)
            }
            if let cands = map[rawCode] {
                return Array(cands.prefix(limit))
            }
            return [
                Candidate(
                    text: rawCode,
                    rawCode: rawCode,
                    score: 0.0,
                    source: .lexicon,
                    segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                    consumedCodeLength: rawCode.count
                )
            ]
        }

        func recordSelection(rawCode: String, selectedText: String) {}
    }

    private func makeCandidate(_ text: String, rawCode: String, isEnglish: Bool = false) -> Candidate {
        Candidate(
            text: text,
            rawCode: rawCode,
            score: 0.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: rawCode, text: text, isEnglish: isEnglish)],
            consumedCodeLength: rawCode.count
        )
    }

    func testProtocolVersionAndWireRoundTrips() throws {
        XCTAssertEqual(MixedInputEngineXPC.protocolVersion, 5)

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
        let mock = SlowMockEngine(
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
        let mock = SlowMockEngine(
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

        // Wait until key 1 actually enters SlowMockEngine.decode (so key 1 is in-flight)
        XCTAssertEqual(mock.activeDecodeStarted.wait(timeout: .now() + 1.0), .success)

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
        let mock = SlowMockEngine(
            delayMs: 25,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "nihk": [
                    makeCandidate("你好", rawCode: "nihk"),
                    makeCandidate("拟好", rawCode: "nihk"),
                ],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let sid = "barrier-commit"

        for (idx, ch) in "nihk".enumerated() {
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
        for (idx, ch) in "nihk".enumerated() {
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
        let mock = SlowMockEngine(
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
        let stalledEngine = SlowMockEngine(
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
        let baseMock = SlowMockEngine(
            delayMs: 20,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("拟", rawCode: "ni")],
                "nih": [makeCandidate("你好", rawCode: "nih")],
            ]
        )
        // Wrap with cacheVersion support
        final class VersionedSlowEngine: InputEngine, @unchecked Sendable {
            let inner: SlowMockEngine
            init(_ inner: SlowMockEngine) { self.inner = inner }
            var cacheVersion: EngineCacheVersion? { EngineCacheVersion(engineIdentity: 42, memoryVersion: 1, lexiconVersion: 1) }
            func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
                inner.decode(rawCode: rawCode, context: context, limit: limit)
            }
            func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
                inner.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
            }
            func recordSelection(rawCode: String, selectedText: String) {}
        }

        let engine = VersionedSlowEngine(baseMock)
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "backspace-i6"

        // Type n -> i -> h rapidly so 'ni' is skipped by latest-wins (uncached) while 'n' was cached!
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
        XCTAssertEqual(baseMock.activeDecodeStarted.wait(timeout: .now() + 1.0), .success)
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 0, characters: "h", charactersIgnoringModifiers: "h"))
        let a3 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 3))
        XCTAssertEqual(a3.candidatePanel?.candidates, ["你好"])

        // Backspace 1: 'nih' -> 'ni' (missed cache because 'ni' was skipped by latest-wins -> instant echo + async decode)
        let bsMiss = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 4, kind: .keyDown, keyCode: 51, characters: "\u{7F}"))
        XCTAssertTrue(bsMiss.candidatesPending, "Invariant I6: uncached backspace must still echo instantly with candidatesPending=true")
        XCTAssertEqual(bsMiss.markedText?.text, "ni")
        let a4 = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 4))
        XCTAssertEqual(a4.candidatePanel?.candidates, ["拟"])

        // Backspace 2: 'ni' -> 'n' (cached from seq=1 -> sync hit with candidatesPending=false!)
        let bsHit = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 5, kind: .keyDown, keyCode: 51, characters: "\u{7F}", collectTimings: true))
        XCTAssertFalse(bsHit.candidatesPending, "Invariant I6: cached backspace must return synchronously")
        XCTAssertEqual(bsHit.engineTimings?.cacheHit, true)
        XCTAssertEqual(bsHit.candidatePanel?.candidates, ["你"])
    }

    #if os(macOS)
    func testRealMachXPCAwaitCandidatesDoesNotBlockSubsequentKeyEvent() throws {
        final class XPCMockHandler: NSObject, MixedInputEngineXPCProtocol {
            let host: InputSessionHost
            init(host: InputSessionHost) { self.host = host }
            func ping(reply: @escaping @Sendable (Data) -> Void) {
                let status = EngineStatusResponse(pid: getpid(), protocolVersion: MixedInputEngineXPC.protocolVersion, engineKind: "mock", isReady: true)
                reply((try? JSONEncoder().encode(status)) ?? Data())
            }
            func handleKeyEvent(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(ShellKeyEvent.self, from: requestData) else { reply(Data()); return }
                let resp = host.handleKeyEvent(req)
                reply((try? JSONEncoder().encode(resp)) ?? Data())
            }
            func awaitCandidates(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(AwaitCandidatesRequest.self, from: requestData) else { reply(Data()); return }
                host.awaitCandidatesAsync(req) { resp in
                    reply((try? JSONEncoder().encode(resp)) ?? Data())
                }
            }
            func handleSessionCommand(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(SessionCommandRequest.self, from: requestData) else { reply(Data()); return }
                let resp = host.handleSessionCommand(req)
                reply((try? JSONEncoder().encode(resp)) ?? Data())
            }
            func notifySessionLifecycle(requestData: Data) {
                guard let notif = try? JSONDecoder().decode(SessionLifecycleNotification.self, from: requestData) else { return }
                host.notifyLifecycle(notif)
            }
            func updateSettings(settingsData: Data) {}
            func reloadEngine(reply: @escaping @Sendable (Data) -> Void) { ping(reply: reply) }
        }

        final class Delegate: NSObject, NSXPCListenerDelegate {
            let handler: XPCMockHandler
            init(handler: XPCMockHandler) { self.handler = handler }
            func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
                newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
                newConnection.exportedObject = handler
                newConnection.resume()
                return true
            }
        }

        let mock = SlowMockEngine(
            delayMs: 30,
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你好", rawCode: "ni")],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let handler = XPCMockHandler(host: host)
        let delegate = Delegate(handler: handler)
        let listener = NSXPCListener.anonymous()
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        let client = EngineXPCClient(endpoint: listener.endpoint, requestTimeoutSeconds: 0.5, coldStartTimeoutSeconds: 1.0)
        XCTAssertEqual(client.fetchStatus(timeout: 1.0)?.protocolVersion, 5)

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
        let mock = SlowMockEngine(
            delayMs: 25,
            map: [
                "gpt": [makeCandidate("GPT", rawCode: "gpt", isEnglish: true)],
                "nihk": [
                    makeCandidate("你好", rawCode: "nihk"),
                    makeCandidate("拟好", rawCode: "nihk"),
                    makeCandidate("尼好", rawCode: "nihk"),
                    makeCandidate("你号", rawCode: "nihk"),
                    makeCandidate("逆好", rawCode: "nihk"),
                    makeCandidate("呢好", rawCode: "nihk"),
                    makeCandidate("腻好", rawCode: "nihk"),
                    makeCandidate("泥好", rawCode: "nihk"),
                ],
            ]
        )
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })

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

        // 2. Chinese token "nihk" + "=" (page 2) then "-" (page 1) -> waits on barrier -> paginates without leaking "-"
        for (idx, ch) in "nihk".enumerated() {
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
        XCTAssertEqual(page1.markedText?.text, "ni'hk")
    }

    func testIsJobSupersededAndStage1ToStage2CooperativeCancellation() throws {
        // 1. Verify InputSessionHost.isJobSuperseded tracks active vs superseded/reset/generation transitions.
        let mock = SlowMockEngine(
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
        XCTAssertEqual(mock.activeDecodeStarted.wait(timeout: .now() + 1.0), .success)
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
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        let schemeURL = PropertyTestHelpers.repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json")
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL),
              let scheme = try? ShuangpinScheme.load(from: schemeURL) else {
            return
        }

        let lex = LexiconStore()
        lex.setPhoneticMap(mmap.buildSingleCharPhoneticMap())
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        guard let neural = NeuralEngine(modelDirectory: modelsDir, fallback: fallback, userMemory: mem) else {
            return
        }

        let liveHost = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { mock })
        let liveSid = "coop-cancel-live"
        _ = liveHost.handleKeyEvent(ShellKeyEvent(
            sessionID: liveSid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0,
            characters: "y", charactersIgnoringModifiers: "y"
        ))
        XCTAssertEqual(mock.activeDecodeStarted.wait(timeout: .now() + 1.0), .success)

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
        final class SelectiveSlowEngine: InputEngine, @unchecked Sendable {
            let lock = NSLock()
            var recordedSelections: [(String, String)] = []
            func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
                decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
            }
            func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
                if rawCode == "nimf" {
                    // Exceed panelBarrierTimeoutSeconds (120ms) so Space triggers barrier timeout fallback.
                    Thread.sleep(forTimeInterval: 0.25)
                    return [
                        Candidate(
                            text: "你们",
                            rawCode: "nimf",
                            score: 0.0,
                            source: .lexicon,
                            segments: [DecodedSegment(rawSlice: "nimf", text: "你们", isEnglish: false)],
                            consumedCodeLength: 4
                        )
                    ]
                }
                if rawCode == "nihk" {
                    return [
                        Candidate(
                            text: "你好",
                            rawCode: "nihk",
                            score: 0.0,
                            source: .lexicon,
                            segments: [DecodedSegment(rawSlice: "nihk", text: "你好", isEnglish: false)],
                            consumedCodeLength: 4
                        )
                    ]
                }
                return [
                    Candidate(
                        text: rawCode,
                        rawCode: rawCode,
                        score: 0.0,
                        source: .lexicon,
                        segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                        consumedCodeLength: rawCode.count
                    )
                ]
            }
            func recordSelection(rawCode: String, selectedText: String) {
                lock.withLock { recordedSelections.append((rawCode, selectedText)) }
            }
            func recordSelectionWithFeedback(
                rawCode: String,
                chosenText: String,
                skippedTopTexts: [String],
                precedingText: String,
                appPrior: AppLanguagePrior
            ) {
                lock.withLock { recordedSelections.append((rawCode, chosenText)) }
            }
        }

        let engine = SelectiveSlowEngine()
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "stale-equal-len-timeout"
        var seq: UInt64 = 0
        func send(keyCode: UInt16 = 0, chars: String = "") -> ShellActionResponse {
            seq += 1
            return host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid, generation: 1, sequence: seq, kind: .keyDown,
                keyCode: keyCode, characters: chars, charactersIgnoringModifiers: chars.lowercased()
            ))
        }

        // 1. Type `nihk` and await its decoded panel ("你好", consumedCodeLength=4).
        for ch in ["n", "i", "h", "k"] { _ = send(chars: ch) }
        let ready = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: seq))
        XCTAssertEqual(ready.candidatePanel?.candidates.first, "你好")

        // 2. Backspace twice (`ni`) and overwrite with equal-length `mf` (`nimf`, length 4) whose decode stalls.
        _ = send(keyCode: 51)
        _ = send(keyCode: 51)
        _ = send(chars: "m")
        _ = send(chars: "f")

        // 3. Press Space immediately: barrier times out while stale panel still had length-4 "你好".
        // Must NOT commit stale "你好", must commit raw fallback "nimf", and must NOT pollute UserMemory!
        let commitResp = send(keyCode: 49, chars: " ")
        XCTAssertEqual(commitResp.commits.map(\.text), ["nimf"])
        XCTAssertTrue(engine.lock.withLock { engine.recordedSelections.isEmpty }, "Timeout fallback commit must not record learning")
    }

    func testShellEchoFirstInvariantsInMixedInputControllerSource() throws {
        let controllerSrc = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputApp")
        XCTAssertTrue(controllerSrc.contains("activeController"), "Invariant I1: shell must guard singleton CandidateWindowController with activeController")
        XCTAssertTrue(controllerSrc.contains("allowClientRectQuery: false"), "Invariant I8: async candidate paint must never query IMKTextInput")
        XCTAssertTrue(controllerSrc.contains("expectedPanelVersion"), "Invariant I5: mouse clicks must carry expectedPanelVersion")
        XCTAssertTrue(controllerSrc.contains("echoLatency"), "Telemetry: EchoLatency signpost required")
        XCTAssertTrue(controllerSrc.contains("candidatePaintLatency"), "Telemetry: CandidatePaintLatency signpost required")
    }
}
