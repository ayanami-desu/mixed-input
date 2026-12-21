import Foundation
import XCTest
@testable import MixedCore

final class SessionLockContentionTests: XCTestCase {
    // MARK: - Helpers

    private final class LockProbeBox: @unchecked Sendable {
        private let stateLock = NSLock()
        private var _host: InputSessionHost?
        private var _violations: [String] = []

        var host: InputSessionHost? {
            get { stateLock.withLock { _host } }
            set { stateLock.withLock { _host = newValue } }
        }

        var violations: [String] {
            stateLock.withLock { _violations }
        }

        func verifyLockNotHeld(_ label: String) {
            guard let host = self.host else { return }
            // Retry briefly so transient lock holds by another thread (e.g. main thread handling
            // the next keystroke) do not false-positive while a same-thread hold still fails.
            let deadline = DispatchTime.now().uptimeNanoseconds &+ 50_000_000
            while true {
                if host.lock.try() {
                    host.lock.unlock()
                    return
                }
                if DispatchTime.now().uptimeNanoseconds >= deadline {
                    stateLock.withLock { _violations.append(label) }
                    return
                }
                Thread.sleep(forTimeInterval: 0.0005)
            }
        }
    }

    private final class FallbackSpyEngine: InputEngine, @unchecked Sendable {
        private let stateLock = NSLock()
        private let map: [String: [Candidate]]
        private let delayMs: Int
        private let probe: LockProbeBox?
        var enteredSem: DispatchSemaphore?
        var releaseGate: DispatchSemaphore?
        private var _decodeCalls: [String] = []

        var decodeCalls: [String] { stateLock.withLock { _decodeCalls } }

        init(
            map: [String: [Candidate]],
            delayMs: Int = 0,
            probe: LockProbeBox? = nil,
            enteredSem: DispatchSemaphore? = nil,
            releaseGate: DispatchSemaphore? = nil
        ) {
            self.map = map
            self.delayMs = delayMs
            self.probe = probe
            self.enteredSem = enteredSem
            self.releaseGate = releaseGate
        }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            probe?.verifyLockNotHeld("fallback.decode")
            stateLock.withLock { _decodeCalls.append(rawCode) }
            enteredSem?.signal()
            if let gate = releaseGate {
                _ = gate.wait(timeout: .now() + 2.0)
            }
            if delayMs > 0 {
                Thread.sleep(forTimeInterval: Double(delayMs) / 1000.0)
            }
            if let cands = map[rawCode] {
                return Array(cands.prefix(limit))
            }
            return []
        }

        func recordSelection(rawCode: String, selectedText: String) {}
    }

    private final class PrimaryFallbackProvidingEngine: BarrierTimeoutFallbackProviding, @unchecked Sendable {
        private let stateLock = NSLock()
        private let map: [String: [Candidate]]
        private let delayByCode: [String: Int]
        let barrierTimeoutFallbackEngine: any InputEngine
        private let probe: LockProbeBox?
        private let learningDelayMs: Int
        private var _eventLog: [String] = []
        private var _recordedCount = 0
        private var _revertedCount = 0
        private var _forgottenCount = 0
        private var _prewarmCount = 0

        var eventLog: [String] { stateLock.withLock { _eventLog } }
        var recordedCount: Int { stateLock.withLock { _recordedCount } }
        var revertedCount: Int { stateLock.withLock { _revertedCount } }
        var forgottenCount: Int { stateLock.withLock { _forgottenCount } }
        var prewarmCount: Int { stateLock.withLock { _prewarmCount } }

        init(
            map: [String: [Candidate]],
            delayByCode: [String: Int] = [:],
            fallback: any InputEngine,
            probe: LockProbeBox? = nil,
            learningDelayMs: Int = 0
        ) {
            self.map = map
            self.delayByCode = delayByCode
            self.barrierTimeoutFallbackEngine = fallback
            self.probe = probe
            self.learningDelayMs = learningDelayMs
        }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            if let delay = delayByCode[rawCode], delay > 0 {
                Thread.sleep(forTimeInterval: Double(delay) / 1000.0)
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

        func recordSelection(rawCode: String, selectedText: String) {
            probe?.verifyLockNotHeld("recordSelection")
            if learningDelayMs > 0 {
                Thread.sleep(forTimeInterval: Double(learningDelayMs) / 1000.0)
            }
            stateLock.withLock {
                _recordedCount += 1
                _eventLog.append("record:\(rawCode):\(selectedText)")
            }
        }

        func recordSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            probe?.verifyLockNotHeld("recordSelectionWithFeedback")
            if learningDelayMs > 0 {
                Thread.sleep(forTimeInterval: Double(learningDelayMs) / 1000.0)
            }
            stateLock.withLock {
                _recordedCount += 1
                _eventLog.append("record:\(rawCode):\(chosenText)")
            }
        }

        func revertSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            probe?.verifyLockNotHeld("revertSelectionWithFeedback")
            if learningDelayMs > 0 {
                Thread.sleep(forTimeInterval: Double(learningDelayMs) / 1000.0)
            }
            stateLock.withLock {
                _revertedCount += 1
                _eventLog.append("revert:\(rawCode):\(chosenText)")
            }
        }

        func forgetSelection(rawCode: String, selectedText: String) {
            probe?.verifyLockNotHeld("forgetSelection")
            stateLock.withLock {
                _forgottenCount += 1
                _eventLog.append("forget:\(rawCode):\(selectedText)")
            }
        }

        func prewarmContext(_ precedingText: String) {
            probe?.verifyLockNotHeld("prewarmContext")
            stateLock.withLock { _prewarmCount += 1 }
        }
    }

    private final class LearningWrappingEngine: InputEngine, @unchecked Sendable {
        private let wrapped: LexiconEngine
        private let probe: LockProbeBox
        private let stateLock = NSLock()
        private let commitDelayMs: Int
        private var _eventLog: [String] = []

        var eventLog: [String] { stateLock.withLock { _eventLog } }

        init(wrapped: LexiconEngine, probe: LockProbeBox, commitDelayMs: Int = 0) {
            self.wrapped = wrapped
            self.probe = probe
            self.commitDelayMs = commitDelayMs
        }

        var cacheVersion: EngineCacheVersion? { wrapped.cacheVersion }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            wrapped.decode(rawCode: rawCode, context: context, limit: limit)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            wrapped.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }

        func recordSelection(rawCode: String, selectedText: String) {
            probe.verifyLockNotHeld("recordSelection")
            if commitDelayMs > 0 {
                Thread.sleep(forTimeInterval: Double(commitDelayMs) / 1000.0)
            }
            stateLock.withLock { _eventLog.append("record:\(rawCode):\(selectedText)") }
            wrapped.recordSelection(rawCode: rawCode, selectedText: selectedText)
        }

        func recordSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            probe.verifyLockNotHeld("recordSelectionWithFeedback")
            if commitDelayMs > 0 {
                Thread.sleep(forTimeInterval: Double(commitDelayMs) / 1000.0)
            }
            stateLock.withLock { _eventLog.append("record:\(rawCode):\(chosenText)") }
            wrapped.recordSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
        }

        func revertSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            probe.verifyLockNotHeld("revertSelectionWithFeedback")
            stateLock.withLock { _eventLog.append("revert:\(rawCode):\(chosenText)") }
            wrapped.revertSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
        }

        func forgetSelection(rawCode: String, selectedText: String) {
            probe.verifyLockNotHeld("forgetSelection")
            stateLock.withLock { _eventLog.append("forget:\(rawCode):\(selectedText)") }
            wrapped.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        }

        func prewarmContext(_ precedingText: String) {
            probe.verifyLockNotHeld("prewarmContext")
            wrapped.prewarmContext(precedingText)
        }
    }

    // MARK: - 1. Barrier Timeout Fallback Runs Outside Lock (KeyEvent & Command)

    func testLockNotHeldDuringBarrierTimeoutFallbackDecodeInKeyEventAndCommand() {
        let probe = LockProbeBox()
        let fallback = FallbackSpyEngine(
            map: [
                "ni": [makeCandidate("你", rawCode: "ni")],
                "hc": [makeCandidate("好", rawCode: "hc")],
            ],
            delayMs: 10,
            probe: probe
        )
        let primary = PrimaryFallbackProvidingEngine(
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你", rawCode: "ni")],
                "h": [makeCandidate("好", rawCode: "h")],
                "hc": [makeCandidate("好", rawCode: "hc")],
            ],
            delayByCode: ["ni": 200, "hc": 200],
            fallback: fallback,
            probe: probe
        )

        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: {
                probe.verifyLockNotHeld("engineProvider")
                return primary
            },
            panelBarrierTimeoutSeconds: 0.015
        )
        probe.host = host

        // Prime lastKnownEngine via a fast decode on "n"
        let driver1 = SessionDriver(host: host, sessionID: "timeout-key")
        let r1 = driver1.sendKey(chars: "n")
        if r1.candidatesPending {
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver1.sessionID, generation: 1, sequence: driver1.sequence))
        }
        // Now type "i" -> "ni" stalls 200ms > 15ms barrier timeout; press Space to trigger fallback decode in handleKeyEvent.
        _ = driver1.sendKey(chars: "i")
        let spaceResp = driver1.sendKey(keyCode: 49, chars: " ", collectTimings: true)
        XCTAssertTrue(spaceResp.engineTimings?.barrierTimedOut ?? false)
        XCTAssertEqual(spaceResp.commits.map(\.text), ["你"])

        // Test handleSessionCommand(.commitComposition) barrier-timeout fallback path
        let driver2 = SessionDriver(host: host, sessionID: "timeout-cmd")
        let hResp = driver2.sendKey(chars: "h")
        if hResp.candidatesPending {
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: driver2.sessionID, generation: 1, sequence: driver2.sequence))
        }
        _ = driver2.sendKey(chars: "c")
        driver2.sequence += 1
        let cmdResp = host.handleSessionCommand(SessionCommandRequest(
            sessionID: driver2.sessionID,
            generation: 1,
            sequence: driver2.sequence,
            command: .commitComposition
        ))
        XCTAssertTrue(cmdResp.consumed)
        XCTAssertFalse(cmdResp.isComposing)
        XCTAssertEqual(cmdResp.commits.map(\.text), ["好"])

        host.drainLearningQueue()
        XCTAssertEqual(fallback.decodeCalls, ["ni", "hc"])
        XCTAssertEqual(primary.recordedCount, 0, "Barrier-timeout fallback commits must keep isFallbackOnly anti-poisoning")
        XCTAssertTrue(probe.violations.isEmpty, "InputSessionHost.lock must never be held during: \(probe.violations)")
    }

    // MARK: - 2. Barrier Timeout Fallback Stale Revalidation (Sequence, Epoch, Generation)

    func testBarrierTimeoutFallbackDropsStaleOnSupersededSequenceEpochAndGeneration() {
        // Sub-case A: Superseded sequence during unlocked fallback decode in handleKeyEvent
        do {
            let entered = DispatchSemaphore(value: 0)
            let gate = DispatchSemaphore(value: 0)
            let fallback = FallbackSpyEngine(
                map: ["ni": [makeCandidate("你", rawCode: "ni")]],
                enteredSem: entered,
                releaseGate: gate
            )
            let primary = PrimaryFallbackProvidingEngine(
                map: ["n": [makeCandidate("你", rawCode: "n")]],
                delayByCode: ["ni": 250],
                fallback: fallback
            )
            let host = InputSessionHost(
                settings: AppSettingsSnapshot(),
                engineProvider: { primary },
                panelBarrierTimeoutSeconds: 0.015
            )
            let sid = "stale-seq-fallback"
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))

            final class RespBox: @unchecked Sendable { var resp: ShellActionResponse? }
            let box = RespBox()
            let done = DispatchSemaphore(value: 0)
            DispatchQueue.global(qos: .userInteractive).async {
                box.resp = host.handleKeyEvent(ShellKeyEvent(
                    sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " "
                ))
                done.signal()
            }
            XCTAssertEqual(entered.wait(timeout: .now() + 1.0), .success)
            // While seq=3 is in unlocked fallback decode, send newer seq=4 on the same session.
            _ = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid, generation: 1, sequence: 4, kind: .keyDown, keyCode: 53, characters: "\u{1B}", charactersIgnoringModifiers: "\u{1B}"
            ))
            gate.signal()
            XCTAssertEqual(done.wait(timeout: .now() + 1.0), .success)
            XCTAssertEqual(box.resp?.droppedStale, true, "Timed-out key event superseded by newer sequence must return staleDropped")
        }

        // Sub-case B: engineEpoch bump (invalidateCache) during unlocked fallback decode in handleKeyEvent
        do {
            let entered = DispatchSemaphore(value: 0)
            let gate = DispatchSemaphore(value: 0)
            let fallback = FallbackSpyEngine(
                map: ["ni": [makeCandidate("你", rawCode: "ni")]],
                enteredSem: entered,
                releaseGate: gate
            )
            let primary = PrimaryFallbackProvidingEngine(
                map: ["n": [makeCandidate("你", rawCode: "n")]],
                delayByCode: ["ni": 250],
                fallback: fallback
            )
            let host = InputSessionHost(
                settings: AppSettingsSnapshot(),
                engineProvider: { primary },
                panelBarrierTimeoutSeconds: 0.015
            )
            let sid = "stale-epoch-fallback"
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))

            final class RespBox: @unchecked Sendable { var resp: ShellActionResponse? }
            let box = RespBox()
            let done = DispatchSemaphore(value: 0)
            DispatchQueue.global(qos: .userInteractive).async {
                box.resp = host.handleKeyEvent(ShellKeyEvent(
                    sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " "
                ))
                done.signal()
            }
            XCTAssertEqual(entered.wait(timeout: .now() + 1.0), .success)
            host.invalidateCache()
            gate.signal()
            XCTAssertEqual(done.wait(timeout: .now() + 1.0), .success)
            XCTAssertEqual(box.resp?.droppedStale, true, "Timed-out key event invalidated by engineEpoch bump must return staleDropped")
        }

        // Sub-case C: Superseded generation during unlocked fallback decode in handleSessionCommand
        do {
            let entered = DispatchSemaphore(value: 0)
            let gate = DispatchSemaphore(value: 0)
            let fallback = FallbackSpyEngine(
                map: ["ni": [makeCandidate("你", rawCode: "ni")]],
                enteredSem: entered,
                releaseGate: gate
            )
            let primary = PrimaryFallbackProvidingEngine(
                map: ["n": [makeCandidate("你", rawCode: "n")]],
                delayByCode: ["ni": 250],
                fallback: fallback
            )
            let host = InputSessionHost(
                settings: AppSettingsSnapshot(),
                engineProvider: { primary },
                panelBarrierTimeoutSeconds: 0.015
            )
            let sid = "stale-gen-cmd-fallback"
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
            _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sid, generation: 1, sequence: 1))
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))

            final class RespBox: @unchecked Sendable { var resp: ShellActionResponse? }
            let box = RespBox()
            let done = DispatchSemaphore(value: 0)
            DispatchQueue.global(qos: .userInteractive).async {
                box.resp = host.handleSessionCommand(SessionCommandRequest(
                    sessionID: sid, generation: 1, sequence: 3, command: .commitComposition
                ))
                done.signal()
            }
            XCTAssertEqual(entered.wait(timeout: .now() + 1.0), .success)
            host.notifyLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .reset, generation: 2))
            gate.signal()
            XCTAssertEqual(done.wait(timeout: .now() + 1.0), .success)
            XCTAssertEqual(box.resp?.droppedStale, true, "Timed-out session command superseded by newer generation must return staleDropped")
        }
    }

    // MARK: - 3. Lock Never Held During engineProvider() or Learning Callbacks

    func testLockNotHeldDuringEngineProviderAndLearningCallbacks() {
        let probe = LockProbeBox()
        let fallback = FallbackSpyEngine(map: [:], probe: probe)
        let primary = PrimaryFallbackProvidingEngine(
            map: [
                "ni": [makeCandidate("你", rawCode: "ni")],
                "nihc": [
                    makeCandidate("你好", rawCode: "nihc"),
                    makeCandidate("拟好", rawCode: "nihc"),
                ],
                "wo": [makeCandidate("我", rawCode: "wo")],
            ],
            fallback: fallback,
            probe: probe
        )
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: {
                probe.verifyLockNotHeld("engineProvider")
                return primary
            }
        )
        probe.host = host
        let driver = SessionDriver(host: host, sessionID: "learning-lock-free")

        // 1. Type "nihc" and commit "你好" -> recordSelectionWithFeedback + prewarmContext
        for ch in "nihc" { _ = driver.sendKey(chars: String(ch)) }
        let commitResp = driver.sendKey(keyCode: 49, chars: " ")
        XCTAssertEqual(commitResp.commits.map(\.text), ["你好"])

        // 2. Post-commit backspace undo (2 chars for "你好") -> revertSelectionWithFeedback
        _ = driver.sendKey(keyCode: 51, chars: "\u{7F}")
        _ = driver.sendKey(keyCode: 51, chars: "\u{7F}")

        // 3. Type "wo" and press punctuation "," -> commit + prewarmContext
        for ch in "wo" { _ = driver.sendKey(chars: String(ch)) }
        let punctResp = driver.sendKey(keyCode: 43, chars: ",")
        XCTAssertEqual(punctResp.commits.map(\.text), ["我", "，"])

        // 4. Type "nihc" and Shift+Delete to forget highlighted candidate -> forgetSelection
        for ch in "nihc" { _ = driver.sendKey(chars: String(ch)) }
        _ = driver.sendKey(keyCode: 51, chars: "\u{7F}", modifiers: [.shift])

        host.drainLearningQueue()
        XCTAssertEqual(primary.recordedCount, 2)
        XCTAssertEqual(primary.revertedCount, 1)
        XCTAssertEqual(primary.forgottenCount, 1)
        XCTAssertEqual(primary.prewarmCount, 2)
        XCTAssertTrue(probe.violations.isEmpty, "InputSessionHost.lock must never be held during: \(probe.violations)")
    }

    // MARK: - 4. Forget Immediately Excludes Candidate & Serializes Behind Prior Commit

    func testForgetHighlightedCandidateImmediatelyExcludesForgottenCandidateInSameKeyEvent() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "nihc", text: "你好", weight: 900_000)
        lexicon.addChineseEntry(spCode: "nihc", text: "拟好", weight: 800_000)
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 900_000)
        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        let lexEngine = LexiconEngine(scheme: scheme, lexicon: lexicon, userMemory: memory)

        let probe = LockProbeBox()
        let wrapped = LearningWrappingEngine(wrapped: lexEngine, probe: probe, commitDelayMs: 15)
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: {
                probe.verifyLockNotHeld("engineProvider")
                return wrapped
            }
        )
        probe.host = host
        let driver = SessionDriver(host: host, sessionID: "forget-immediate")

        // First commit "我" (slow 15ms learning on learningQueue) to verify forget serializes behind it.
        for ch in "wo" { _ = driver.sendKey(chars: String(ch)) }
        let commitWo = driver.sendKey(keyCode: 49, chars: " ")
        XCTAssertEqual(commitWo.commits.map(\.text), ["我"])

        // Immediately type "nihc" and press Shift+Delete to forget Top-1 "你好"
        var lastResp: ShellActionResponse!
        for ch in "nihc" { lastResp = driver.sendKey(chars: String(ch)) }
        XCTAssertEqual(lastResp.candidatePanel?.candidates?.first, "你好")

        let forgetResp = driver.sendKey(keyCode: 51, chars: "\u{7F}", modifiers: [.shift])
        XCTAssertTrue(forgetResp.consumed)
        XCTAssertEqual(
            forgetResp.candidatePanel?.candidates?.first,
            "拟好",
            "Refreshed panel returned by the same handleKeyEvent must immediately demote forgotten candidate"
        )
        XCTAssertEqual(
            wrapped.eventLog,
            ["record:wo:我", "forget:nihc:你好"],
            "forgetSelection must serialize after prior commit on learningQueue"
        )
        XCTAssertTrue(probe.violations.isEmpty, "InputSessionHost.lock must never be held during: \(probe.violations)")
    }

    // MARK: - 5. Rapid Commit + Backspace Undo Strict FIFO Ordering

    func testRapidCommitFollowedByBackspaceUndoExecutesInStrictFIFOOrder() {
        let probe = LockProbeBox()
        let fallback = FallbackSpyEngine(map: [:], probe: probe)
        let primary = PrimaryFallbackProvidingEngine(
            map: ["nihc": [makeCandidate("你好", rawCode: "nihc")]],
            fallback: fallback,
            probe: probe,
            learningDelayMs: 15
        )
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { primary }
        )
        probe.host = host
        let driver = SessionDriver(host: host, sessionID: "fifo-commit-undo")

        for ch in "nihc" { _ = driver.sendKey(chars: String(ch)) }
        let commitResp = driver.sendKey(keyCode: 49, chars: " ")
        XCTAssertEqual(commitResp.commits.map(\.text), ["你好"])

        // Immediately send 2 backspaces without waiting for learningQueue
        _ = driver.sendKey(keyCode: 51, chars: "\u{7F}")
        _ = driver.sendKey(keyCode: 51, chars: "\u{7F}")

        host.drainLearningQueue()
        XCTAssertEqual(
            primary.eventLog,
            ["record:nihc:你好", "revert:nihc:你好"],
            "recordSelectionWithFeedback must execute strictly before revertSelectionWithFeedback"
        )
        XCTAssertTrue(probe.violations.isEmpty, "InputSessionHost.lock must never be held during: \(probe.violations)")
    }

    // MARK: - 6. Before-and-After Concurrent Session lockWaitUs Benchmark

    func testConcurrentSessionLockWaitBenchmarkUnderFallbackLearningAndSlowProvider() {
        func percentile95(_ samples: [Double]) -> Double {
            guard !samples.isEmpty else { return 0 }
            let sorted = samples.sorted()
            let idx = min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.95))
            return sorted[idx]
        }

        // Baseline simulation: holding InputSessionHost.lock for 25ms (pre-fix behavior during fallback/learning/bootstrap wait).
        let baselineHost = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { nil })
        var baselineLockWaitSamples: [Double] = []
        for i in 0..<5 {
            let heldSem = DispatchSemaphore(value: 0)
            let doneSem = DispatchSemaphore(value: 0)
            DispatchQueue.global(qos: .userInteractive).async {
                baselineHost.lock.lock()
                heldSem.signal()
                Thread.sleep(forTimeInterval: 0.025)
                baselineHost.lock.unlock()
                doneSem.signal()
            }
            XCTAssertEqual(heldSem.wait(timeout: .now() + 1.0), .success)
            let resp = baselineHost.handleKeyEvent(ShellKeyEvent(
                sessionID: "baseline-concurrent",
                generation: 1,
                sequence: UInt64(i + 1),
                kind: .keyDown,
                keyCode: 53,
                characters: "\u{1B}",
                charactersIgnoringModifiers: "\u{1B}",
                collectTimings: true
            ))
            baselineLockWaitSamples.append(resp.engineTimings?.lockWaitUs ?? 0)
            XCTAssertEqual(doneSem.wait(timeout: .now() + 1.0), .success)
        }
        let baselineP95Us = percentile95(baselineLockWaitSamples)
        let baselineMaxUs = baselineLockWaitSamples.max() ?? 0

        // Post-fix measurement: concurrent session typing while another session triggers
        // (1) 25ms barrier-timeout fallback decode, (2) 25ms multi-segment commit learning, and (3) 25ms slow engineProvider wait.
        let fallbackEntered = DispatchSemaphore(value: 0)
        let fallback = FallbackSpyEngine(
            map: ["ni": [makeCandidate("你", rawCode: "ni")]],
            delayMs: 25,
            enteredSem: fallbackEntered
        )
        let primary = PrimaryFallbackProvidingEngine(
            map: [
                "n": [makeCandidate("你", rawCode: "n")],
                "ni": [makeCandidate("你", rawCode: "ni")],
                "wo": [makeCandidate("我", rawCode: "wo")],
                "mf": [makeCandidate("们", rawCode: "mf")],
                "womf": [
                    makeCandidate("我", rawCode: "wo", consumedCodeLength: 2),
                    makeCandidate("我们", rawCode: "womf", consumedCodeLength: 4),
                ],
            ],
            delayByCode: ["ni": 250],
            fallback: fallback,
            learningDelayMs: 25
        )

        final class ProviderDelayToggle: @unchecked Sendable {
            private let lock = NSLock()
            private var _delayMs: Int = 0
            var delayMs: Int {
                get { lock.withLock { _delayMs } }
                set { lock.withLock { _delayMs = newValue } }
            }
        }
        let providerDelay = ProviderDelayToggle()
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: {
                let ms = providerDelay.delayMs
                if ms > 0 {
                    Thread.sleep(forTimeInterval: Double(ms) / 1000.0)
                }
                return primary
            },
            panelBarrierTimeoutSeconds: 0.015
        )

        // Prime lastKnownEngine
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: "heavy", generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
        _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: "heavy", generation: 1, sequence: 1))

        var postFixSamples: [Double] = []
        var concurrentSeq: UInt64 = 0

        func sampleConcurrentLockWait(count: Int) {
            for _ in 0..<count {
                concurrentSeq += 1
                let resp = host.handleKeyEvent(ShellKeyEvent(
                    sessionID: "concurrent",
                    generation: 1,
                    sequence: concurrentSeq,
                    kind: .keyDown,
                    keyCode: 53,
                    characters: "\u{1B}",
                    charactersIgnoringModifiers: "\u{1B}",
                    collectTimings: true
                ))
                if let waitUs = resp.engineTimings?.lockWaitUs {
                    postFixSamples.append(waitUs)
                }
                Thread.sleep(forTimeInterval: 0.002)
            }
        }

        // Phase A: Concurrent session during 25ms barrier-timeout fallback decode
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: "heavy", generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))
        let phaseADone = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .userInteractive).async {
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: "heavy", generation: 1, sequence: 3, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " "))
            phaseADone.signal()
        }
        XCTAssertEqual(fallbackEntered.wait(timeout: .now() + 1.0), .success)
        sampleConcurrentLockWait(count: 8)
        XCTAssertEqual(phaseADone.wait(timeout: .now() + 1.0), .success)

        // Phase B: Concurrent session during multi-segment commit learning + slow engineProvider wait (25ms + 25ms)
        let heavyDriver = SessionDriver(host: host, sessionID: "heavy-learn")
        for ch in "womf" { _ = heavyDriver.sendKey(chars: String(ch)) }
        _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: "heavy-learn", generation: 1, sequence: heavyDriver.sequence))
        // Partial-lock "我" then commit "们" (multi-segment) with slow engineProvider enabled
        _ = heavyDriver.sendKey(keyCode: 18, chars: "1")
        providerDelay.delayMs = 25
        _ = heavyDriver.sendKey(keyCode: 49, chars: " ")
        sampleConcurrentLockWait(count: 10)
        providerDelay.delayMs = 0
        host.drainLearningQueue()

        let postFixP95Us = percentile95(postFixSamples)
        let postFixMaxUs = postFixSamples.max() ?? 0

        print(String(
            format: "[SessionLockBenchmark] baseline p95=%.1fus max=%.1fus | post-fix p95=%.1fus max=%.1fus (n=%d)",
            baselineP95Us, baselineMaxUs, postFixP95Us, postFixMaxUs, postFixSamples.count
        ))

        XCTAssertGreaterThan(baselineP95Us, 15_000.0, "Baseline should exhibit >15ms lock stall")
        XCTAssertLessThan(postFixP95Us, 1_000.0, "Post-fix concurrent session p95 lockWaitUs must stay below 1 ms")
        XCTAssertLessThan(postFixMaxUs, 5_000.0, "Post-fix concurrent session max lockWaitUs must remain low without lock stalls")
        XCTAssertLessThan(postFixMaxUs, baselineP95Us / 5.0, "Post-fix max lockWaitUs must be dramatically lower than baseline")
    }
}
