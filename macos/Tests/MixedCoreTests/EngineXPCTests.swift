import XCTest
@testable import MixedCore

final class EngineXPCTests: XCTestCase {
    func testSettingsAndStatusCodableRoundTrip() throws {
        let settings = AppSettingsSnapshot(
            enablePanguSpacing: false,
            enableSmartAutoSpace: true,
            enableContextPunctuation: true,
            enableFuzzyTyping: true,
            enablePunctuationTapFlip: false,
            enableFrictionLogging: true
        )
        let sData = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(AppSettingsSnapshot.self, from: sData), settings)

        let status = EngineStatusResponse(
            pid: 4242,
            protocolVersion: MixedInputEngineXPC.protocolVersion,
            engineKind: "neural",
            isReady: true
        )
        let stData = try JSONEncoder().encode(status)
        XCTAssertEqual(try JSONDecoder().decode(EngineStatusResponse.self, from: stData), status)
    }

    func testContextProviderClearsGhostBufferOnBackspaceAppSwitchTimeoutAndEmptyIMK() {
        final class FakeClock: @unchecked Sendable {
            var now: TimeInterval = 1_000.0
        }
        let clock = FakeClock()
        let provider = ContextProvider(maxLength: 64, sessionTimeoutSeconds: 15.0, nowProvider: { clock.now })

        // 1. Backspace synchronizes local fallback buffer so deleted classical poetry never leaks into new words
        provider.appendCommittedText("此恨绵绵无绝期", bundleID: "com.test.AppA")
        provider.deleteLastCharacters(7)
        let afterDelete = provider.captureContext(bundleIDOverride: "com.test.AppA", imkPrecedingReader: { nil })
        XCTAssertEqual(afterDelete.precedingText, "")

        // 2. Partial backspace keeps only surviving prefix
        provider.appendCommittedText("外面正在下", bundleID: "com.test.AppA")
        provider.deleteLastCharacters(2)
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppA", imkPrecedingReader: { nil }).precedingText, "外面正")

        // 3. Switching frontmost application immediately invalidates session buffer
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 4. Idle timeout (>15s) expires stale session context
        provider.appendCommittedText("陈旧句子", bundleID: "com.test.AppB")
        clock.now += 20.0
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 5. Explicit empty IMK substring (cursor at position 0) clears stale sessionBuffer
        provider.appendCommittedText("残留文本", bundleID: "com.test.AppB")
        let emptyIMK = provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { "" })
        XCTAssertEqual(emptyIMK.precedingText, "")
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 6. Multiline preceding text keeps only the active trailing line
        XCTAssertEqual(ContextProvider.normalizePrecedingLine("第一行古诗\n第二行实际"), "第二行实际")
    }

    func testShellWireTypesCodableRoundTrip() throws {
        let keyEvent = ShellKeyEvent(
            sessionID: "sess-1",
            kind: .keyDown,
            keyCode: 51,
            characters: "\u{7F}",
            charactersIgnoringModifiers: "\u{7F}",
            modifiers: [.shift],
            timestamp: 123.45,
            pageSize: 7,
            context: TypingContext(precedingText: "测试", appPrior: .balanced),
            selectionLocation: 2,
            selectionLength: 0
        )
        let encodedKey = try JSONEncoder().encode(keyEvent)
        XCTAssertEqual(try JSONDecoder().decode(ShellKeyEvent.self, from: encodedKey), keyEvent)

        let cmd = SessionCommandRequest(
            sessionID: "sess-1",
            command: .toggleExpanded(pageSize: 7),
            context: nil
        )
        let encodedCmd = try JSONEncoder().encode(cmd)
        XCTAssertEqual(try JSONDecoder().decode(SessionCommandRequest.self, from: encodedCmd), cmd)

        let notif = SessionLifecycleNotification(sessionID: "sess-1", kind: .activate)
        let encodedNotif = try JSONEncoder().encode(notif)
        XCTAssertEqual(try JSONDecoder().decode(SessionLifecycleNotification.self, from: encodedNotif), notif)

        let resp = ShellActionResponse(
            consumed: true,
            isComposing: true,
            commits: [CommitTextAction(text: ",", replaceBackwardCount: 1)],
            markedText: MarkedTextUpdate(text: "比如xl've'yh", utf16CursorLocation: 10, isEditingMidString: false),
            candidatePanel: CandidatePanelUpdate(visible: true, candidates: ["想这样", "像这样"], selectedIndex: 0, isExpanded: false),
            contextBufferCommands: [.deleteLast(1), .append(",")],
            resetCursorRect: false
        )
        let encodedResp = try JSONEncoder().encode(resp)
        XCTAssertEqual(try JSONDecoder().decode(ShellActionResponse.self, from: encodedResp), resp)
    }

    func testInputSessionHostEndToEndBackspacePriorityAndPunctuationTapFlip() throws {
        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "biru", text: "比如", weight: 500_000)
        lexicon.addChineseEntry(spCode: "xl", text: "像", weight: 400_000)
        lexicon.addChineseEntry(spCode: "veyh", text: "这样", weight: 600_000)
        lexicon.addChineseEntry(spCode: "nihk", text: "你好", weight: 800_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        final class FakeClock: @unchecked Sendable { var now: TimeInterval = 100.0 }
        let clock = FakeClock()
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(),
            engineProvider: { engine },
            nowProvider: { clock.now }
        )

        let sid = "test-session"
        // 1. Type `biruxlveyh`, select `比如`, then `像`, then verify Backspace cancels `像` -> `比如` -> deletes `h`.
        var lastResp: ShellActionResponse!
        for ch in "biruxlveyh" {
            lastResp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch),
                timestamp: clock.now
            ))
            XCTAssertTrue(lastResp.consumed)
            XCTAssertTrue(lastResp.isComposing)
        }

        guard let idxBiru = lastResp.candidatePanel?.candidates.firstIndex(of: "比如") else {
            return XCTFail("Expected `比如` prefix candidate, got \(lastResp.candidatePanel?.candidates ?? [])")
        }
        let afterBiru = host.handleSessionCommand(SessionCommandRequest(sessionID: sid, command: .selectCandidate(index: idxBiru)))
        XCTAssertTrue(afterBiru.isComposing)
        XCTAssertEqual(afterBiru.markedText?.text, "比如xl've'yh")

        guard let idxXiang = afterBiru.candidatePanel?.candidates.firstIndex(of: "像") else {
            return XCTFail("Expected `像` prefix candidate, got \(afterBiru.candidatePanel?.candidates ?? [])")
        }
        let afterXiang = host.handleSessionCommand(SessionCommandRequest(sessionID: sid, command: .selectCandidate(index: idxXiang)))
        XCTAssertEqual(afterXiang.markedText?.text, "比如像ve'yh")

        let bs1 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 51, characters: "\u{7F}"))
        XCTAssertEqual(bs1.markedText?.text, "比如xl've'yh")

        let bs2 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 51, characters: "\u{7F}"))
        XCTAssertEqual(bs2.markedText?.text, "bi'ru'xl've'yh")

        let bs3 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 51, characters: "\u{7F}"))
        XCTAssertEqual(bs3.markedText?.text, "bi'ru'xl've'y")

        // Clear composition via Escape
        let esc = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 53, characters: "\u{1B}"))
        XCTAssertFalse(esc.isComposing)
        XCTAssertEqual(esc.markedText, .empty)
        XCTAssertEqual(esc.candidatePanel, .hidden)

        // 2. Typing `nihk` + `,` commits `你好` and appends full-width `，` in one response, then double-tap flips to `,`.
        for ch in "nihk" {
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch), timestamp: clock.now))
        }
        let commaResp = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 43, characters: ",", charactersIgnoringModifiers: ",", timestamp: clock.now))
        XCTAssertTrue(commaResp.consumed)
        XCTAssertFalse(commaResp.isComposing)
        XCTAssertEqual(commaResp.commits, [CommitTextAction(text: "你好"), CommitTextAction(text: "，")])

        // Second `,` within tap-flip window replaces `，` with `,`
        clock.now += 0.2
        let flipResp = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            kind: .keyDown,
            keyCode: 43,
            characters: ",",
            charactersIgnoringModifiers: ",",
            timestamp: clock.now,
            context: TypingContext(precedingText: "你好，"),
            selectionLocation: 3,
            selectionLength: 0
        ))
        XCTAssertTrue(flipResp.consumed)
        XCTAssertEqual(flipResp.commits, [CommitTextAction(text: ",", replaceBackwardCount: 1)])
        XCTAssertEqual(flipResp.contextBufferCommands, [.deleteLast(1), .append(",")])
    }

    func testCursorMovementRedecodesPrefixCandidatesAndCommitsSafely() throws {
        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 500_000)
        lexicon.addChineseEntry(spCode: "yi", text: "以", weight: 500_000)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 800_000)
        lexicon.addChineseEntry(spCode: "le", text: "了", weight: 700_000)
        lexicon.addChineseEntry(spCode: "ma", text: "吗", weight: 700_000)
        lexicon.addChineseEntry(spCode: "keyile", text: "可以了", weight: 900_000)
        lexicon.addChineseEntry(spCode: "keyilema", text: "可以了吗", weight: 950_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "cursor-prefix-session"

        for ch in "keyilema" {
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch)))
        }

        // Move left twice: `ke'yi'le'ma` -> caret after `keyile` (offset 6) -> candidates switch to `可以了`
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        let atKeyile = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        XCTAssertEqual(atKeyile.markedText?.text, "ke'yi'le'ma")
        XCTAssertEqual(atKeyile.markedText?.utf16CursorLocation, 8)
        XCTAssertEqual(atKeyile.candidatePanel?.candidates.first, "可以了")

        // Selecting top candidate `可以了` locks prefix and keeps remaining tail `ma` active (`可以了ma`)
        let afterPick = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 49, characters: " "))
        XCTAssertTrue(afterPick.isComposing)
        XCTAssertEqual(afterPick.markedText?.text, "可以了ma")
        XCTAssertEqual(afterPick.candidatePanel?.candidates.first, "吗")

        // Moving caret to mid-string and typing punctuation still commits the full phrase cleanly (never drops or duplicates tail)
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 53, characters: "\u{1B}"))
        for ch in "keyilema" {
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch)))
        }
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        let punctMid = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 44, characters: "?", charactersIgnoringModifiers: "?"))
        XCTAssertFalse(punctMid.isComposing)
        XCTAssertEqual(punctMid.commits, [CommitTextAction(text: "可以了吗"), CommitTextAction(text: "？")])
    }

    func testLeftRightArrowsNavigateCandidatesAtEndAndMoveCaretMidString() throws {
        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "dazi", text: "打字", weight: 900_000)
        lexicon.addChineseEntry(spCode: "dazi", text: "大姊", weight: 800_000)
        lexicon.addChineseEntry(spCode: "dazi", text: "搭子", weight: 700_000)
        lexicon.addChineseEntry(spCode: "da", text: "打", weight: 600_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "arrow-candidate-nav"

        for ch in "dazi" {
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 0, characters: String(ch), charactersIgnoringModifiers: String(ch)))
        }

        // Caret at rightmost end (`da'zi|`): Right arrow advances candidate highlight 0 -> 1 -> 2.
        let r1 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 124))
        XCTAssertEqual(r1.candidatePanel?.selectedIndex, 1)
        let r2 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 124))
        XCTAssertEqual(r2.candidatePanel?.selectedIndex, 2)

        // Left arrow steps candidate highlight back 2 -> 1 -> 0 before moving the preedit caret.
        let l1 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        XCTAssertEqual(l1.candidatePanel?.selectedIndex, 1)
        XCTAssertEqual(l1.markedText?.isEditingMidString, false)

        let l2 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        XCTAssertEqual(l2.candidatePanel?.selectedIndex, 0)
        XCTAssertEqual(l2.markedText?.isEditingMidString, false)

        // Another Left arrow at index 0 moves caret left into mid-string (`da'z|i`).
        let l3 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 123))
        XCTAssertEqual(l3.markedText?.isEditingMidString, true)
        XCTAssertEqual(l3.candidatePanel?.selectedIndex, 0)

        // Right arrow while mid-string at index 0 moves caret back to the end (`da'zi|`),
        // and the next Right arrow resumes candidate selection (0 -> 1).
        let rBackToEnd = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 124))
        XCTAssertEqual(rBackToEnd.markedText?.isEditingMidString, false)
        XCTAssertEqual(rBackToEnd.candidatePanel?.selectedIndex, 0)

        let rNextCand = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, kind: .keyDown, keyCode: 124))
        XCTAssertEqual(rNextCand.candidatePanel?.selectedIndex, 1)
    }

    func testIdleDigitAfterCJKInsertsSymmetricPanguLeadingSpace() {
        let host = InputSessionHost(settings: AppSettingsSnapshot(enablePanguSpacing: true), engineProvider: { nil })
        let sid = "idle-digit-pangu"

        // 1. Digit directly after CJK (`大概` + `5`) gets a leading Pangu space (` 5`)
        let afterCJK = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            kind: .keyDown,
            keyCode: 23,
            characters: "5",
            charactersIgnoringModifiers: "5",
            context: TypingContext(precedingText: "大概")
        ))
        XCTAssertTrue(afterCJK.consumed)
        XCTAssertEqual(afterCJK.commits, [CommitTextAction(text: " 5")])
        XCTAssertEqual(afterCJK.contextBufferCommands, [.append(" 5")])

        // 2. Subsequent digit (`大概 5` + `0`) passes through without extra space (`大概 50`)
        let secondDigit = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            kind: .keyDown,
            keyCode: 29,
            characters: "0",
            charactersIgnoringModifiers: "0",
            context: TypingContext(precedingText: "大概 5")
        ))
        XCTAssertFalse(secondDigit.consumed)
        XCTAssertTrue(secondDigit.commits.isEmpty)

        // 3. Digit at start of line, after Chinese punctuation, or after English passes through raw
        for prev in ["", "大概，", "大概 ", "v"] {
            let res = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                kind: .keyDown,
                keyCode: 23,
                characters: "5",
                charactersIgnoringModifiers: "5",
                context: TypingContext(precedingText: prev)
            ))
            XCTAssertFalse(res.consumed, "Digit after `\(prev)` must pass through untouched")
            XCTAssertTrue(res.commits.isEmpty)
        }

        // 4. Respects enablePanguSpacing == false
        let noPanguHost = InputSessionHost(settings: AppSettingsSnapshot(enablePanguSpacing: false), engineProvider: { nil })
        let disabled = noPanguHost.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            kind: .keyDown,
            keyCode: 23,
            characters: "5",
            charactersIgnoringModifiers: "5",
            context: TypingContext(precedingText: "大概")
        ))
        XCTAssertFalse(disabled.consumed)
        XCTAssertTrue(disabled.commits.isEmpty)
    }

    func testThinIMKShellDoesNotEmbedBusinessStateMachine() throws {
        let appSources = try PropertyTestHelpers.loadSwiftSources(inRelativeDir: "macos/Sources/MixedInputApp")
        for forbidden in ["CompositionSession", "CompositionKeyRouter", "MixedTextFormatter", "PreeditFormatter", "ShiftTapDetector", "FrictionLogger", "CandidatePresentationState"] {
            XCTAssertFalse(
                appSources.contains(forbidden),
                "Ultra-thin MixedInputApp shell must delegate '\(forbidden)' to MixedInputEngine.xpc"
            )
        }
    }

    func testVersionedSessionRejectsStaleGenerationDuplicateSequenceAndOutOfOrderLifecycle() throws {
        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ni", text: "你", weight: 900_000)
        lexicon.addChineseEntry(spCode: "nihk", text: "你好", weight: 800_000)
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 900_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })
        let sid = "versioned-session"

        // Start generation 2 and type `n`, `i`
        host.notifyLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .activate, generation: 2))
        let k1 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 2, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n"))
        XCTAssertTrue(k1.consumed)
        XCTAssertFalse(k1.droppedStale)
        XCTAssertEqual(k1.generation, 2)
        XCTAssertEqual(k1.sequence, 1)

        // Out-of-order stale deactivate from generation 1 MUST be ignored and NOT wipe active composition
        host.notifyLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .deactivate, generation: 1))
        let k2 = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 2, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))
        XCTAssertTrue(k2.isComposing)
        XCTAssertEqual(k2.markedText?.text, "ni")

        // Stale event from generation 1 or duplicate sequence 2 in generation 2 MUST be dropped
        let staleGen = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 9, kind: .keyDown, keyCode: 0, characters: "x", charactersIgnoringModifiers: "x"))
        XCTAssertTrue(staleGen.droppedStale)
        let dupSeq = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 2, sequence: 2, kind: .keyDown, keyCode: 0, characters: "h", charactersIgnoringModifiers: "h"))
        XCTAssertTrue(dupSeq.droppedStale)

        // Advancing to generation 3 automatically discards stale `ni` even without an explicit reset notification
        let freshGen = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 3, sequence: 1, kind: .keyDown, keyCode: 0, characters: "w", charactersIgnoringModifiers: "w"))
        XCTAssertFalse(freshGen.droppedStale)
        XCTAssertEqual(freshGen.generation, 3)
        XCTAssertEqual(freshGen.markedText?.text, "w", "New generation must start clean without inheriting stale `ni`")
    }

    #if os(macOS)
    func testRealMachXPCTimeoutRecoveryPreventsGhostCompositionOnFirstAndMidKeystroke() throws {
        final class FaultInjectingHandler: NSObject, MixedInputEngineXPCProtocol {
            let host: InputSessionHost
            private let lock = NSLock()
            var delayMsForNextKey: Int = 0
            var completedDelayedKey = DispatchSemaphore(value: 0)

            init(host: InputSessionHost) {
                self.host = host
            }

            func ping(reply: @escaping (Data) -> Void) {
                let status = EngineStatusResponse(pid: getpid(), protocolVersion: MixedInputEngineXPC.protocolVersion, engineKind: "lexicon", isReady: true)
                reply((try? JSONEncoder().encode(status)) ?? Data())
            }

            func handleKeyEvent(requestData: Data, reply: @escaping (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(ShellKeyEvent.self, from: requestData) else {
                    reply(Data())
                    return
                }
                let delayMs: Int = lock.withLock {
                    let d = delayMsForNextKey
                    delayMsForNextKey = 0
                    return d
                }
                if delayMs > 0 {
                    DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + .milliseconds(delayMs)) {
                        let resp = self.host.handleKeyEvent(req)
                        reply((try? JSONEncoder().encode(resp)) ?? Data())
                        self.completedDelayedKey.signal()
                    }
                    return
                }
                let resp = host.handleKeyEvent(req)
                reply((try? JSONEncoder().encode(resp)) ?? Data())
            }

            func awaitCandidates(requestData: Data, reply: @escaping (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(AwaitCandidatesRequest.self, from: requestData) else {
                    reply(Data())
                    return
                }
                host.awaitCandidatesAsync(req) { resp in
                    reply((try? JSONEncoder().encode(resp)) ?? Data())
                }
            }

            func handleSessionCommand(requestData: Data, reply: @escaping (Data) -> Void) {
                guard let req = try? JSONDecoder().decode(SessionCommandRequest.self, from: requestData) else {
                    reply(Data())
                    return
                }
                let resp = host.handleSessionCommand(req)
                reply((try? JSONEncoder().encode(resp)) ?? Data())
            }

            func notifySessionLifecycle(requestData: Data) {
                guard let notif = try? JSONDecoder().decode(SessionLifecycleNotification.self, from: requestData) else { return }
                host.notifyLifecycle(notif)
            }

            func updateSettings(settingsData: Data) {
                guard let settings = try? JSONDecoder().decode(AppSettingsSnapshot.self, from: settingsData) else { return }
                host.updateSettings(settings)
            }

            func reloadEngine(reply: @escaping (Data) -> Void) { ping(reply: reply) }
        }

        final class Delegate: NSObject, NSXPCListenerDelegate {
            let handler: FaultInjectingHandler
            init(handler: FaultInjectingHandler) { self.handler = handler }
            func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
                newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
                newConnection.exportedObject = handler
                newConnection.resume()
                return true
            }
        }

        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 900_000)
        lexicon.addChineseEntry(spCode: "ni", text: "你", weight: 900_000)
        lexicon.addChineseEntry(spCode: "nihk", text: "你好", weight: 950_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)
        let host = InputSessionHost(settings: AppSettingsSnapshot(), engineProvider: { engine })

        let handler = FaultInjectingHandler(host: host)
        let delegate = Delegate(handler: handler)
        let listener = NSXPCListener.anonymous()
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        // Short 80ms normal timeout to exercise real XPC timeout recovery quickly and deterministically
        let client = EngineXPCClient(endpoint: listener.endpoint, requestTimeoutSeconds: 0.08, coldStartTimeoutSeconds: 1.0)
        XCTAssertNotNil(client.fetchStatus(timeout: 1.0))

        let sid = "fault-inject-session"

        // Case 1: Mid-composition timeout (`n`, `i` succeed; `h` stalls 180ms > 80ms timeout)
        let r1 = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n", collectTimings: true))
        XCTAssertEqual(r1?.markedText?.text, "n")
        XCTAssertNotNil(r1?.engineTimings)

        let r2 = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 0, characters: "i", charactersIgnoringModifiers: "i"))
        XCTAssertEqual(r2?.markedText?.text, "ni")

        handler.delayMsForNextKey = 180
        let timedOutMid = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 3, kind: .keyDown, keyCode: 0, characters: "h", charactersIgnoringModifiers: "h"))
        XCTAssertNil(timedOutMid, "Stalled XPC request must time out and return nil")

        // Shell recovers: bumps generation to 2 and sends reset
        client.notifySessionLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .reset, generation: 2))
        // Wait for the stalled generation-1 keystroke to finish on the engine side
        XCTAssertEqual(handler.completedDelayedKey.wait(timeout: .now() + 1.0), .success)

        // Next fresh keystroke in generation 2 MUST start clean (`w`), NEVER ghost-appending to `nih`!
        let afterMidRecover = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 2, sequence: 1, kind: .keyDown, keyCode: 0, characters: "w", charactersIgnoringModifiers: "w"))
        XCTAssertEqual(afterMidRecover?.markedText?.text, "w", "Post-timeout keystroke must never inherit stale pre-timeout composition")

        // Case 2: First-keystroke timeout (`w` stalls on brand-new generation 3 when shell is not yet composing)
        client.notifySessionLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .reset, generation: 3))
        handler.delayMsForNextKey = 180
        let timedOutFirst = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 3, sequence: 1, kind: .keyDown, keyCode: 0, characters: "w", charactersIgnoringModifiers: "w"))
        XCTAssertNil(timedOutFirst)

        // Shell bumps generation to 4 and resets even though cachedIsComposing was false
        client.notifySessionLifecycle(SessionLifecycleNotification(sessionID: sid, kind: .reset, generation: 4))
        XCTAssertEqual(handler.completedDelayedKey.wait(timeout: .now() + 1.0), .success)

        let afterFirstRecover = client.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 4, sequence: 1, kind: .keyDown, keyCode: 0, characters: "o", charactersIgnoringModifiers: "o"))
        XCTAssertEqual(afterFirstRecover?.markedText?.text, "o", "First-key timeout recovery must prevent `wo` ghost composition")
    }
    #endif
}
