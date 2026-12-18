import AppKit
import InputMethodKit
import MixedCore

private final class WeakControllerBox: @unchecked Sendable {
    weak var value: MixedInputController?
    init(_ controller: MixedInputController) {
        self.value = controller
    }
}

/// Ultra-thin macOS `IMKInputController` shell.
/// Forwards keystrokes, lifecycle events, and candidate clicks to the out-of-process
/// `MixedInputEngine.xpc` (`InputSessionHost`) and applies its declarative UI/text updates.
@objc(MixedInputController)
final class MixedInputController: IMKInputController {
    @MainActor
    private static weak var activeController: MixedInputController?
    private static let awaitCandidatesQueue = DispatchQueue(
        label: "io.mixedinput.shell.awaitCandidates",
        qos: .userInteractive,
        attributes: .concurrent
    )

    private let sessionID = UUID().uuidString
    private var sessionGeneration: UInt64 = 1
    private var nextSequence: UInt64 = 0
    private var pendingCandidateSequence: UInt64 = 0
    private var cachedIsComposing: Bool = false
    private var sessionCursorRect: NSRect?
    private weak var activeClientObject: AnyObject?
    private var lastCommitAnchor: (clientID: ObjectIdentifier, postInsertLocation: Int?, emittedText: String)?
    private var interruptionObserver: NSObjectProtocol?

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        let weakBox = WeakControllerBox(self)
        interruptionObserver = NotificationCenter.default.addObserver(
            forName: .mixedInputEngineInterrupted,
            object: nil,
            queue: .main
        ) { _ in
            weakBox.value?.handleEngineInterruptedNotification()
        }
    }

    deinit {
        if let obs = interruptionObserver {
            NotificationCenter.default.removeObserver(obs)
        }
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .deactivate, generation: nextGeneration())
        )
    }

    private func nextGeneration() -> UInt64 {
        sessionGeneration &+= 1
        if sessionGeneration == 0 { sessionGeneration = 1 }
        nextSequence = 0
        return sessionGeneration
    }

    private func nextRequestIdentity() -> (generation: UInt64, sequence: UInt64) {
        nextSequence &+= 1
        if nextSequence == 0 { nextSequence = 1 }
        return (sessionGeneration, nextSequence)
    }

    private func handleEngineInterruptedNotification() {
        _ = nextGeneration()
        pendingCandidateSequence = 0
        let wasComposing = cachedIsComposing
        cachedIsComposing = false
        sessionCursorRect = nil
        activeClientObject = nil
        lastCommitAnchor = nil
        if wasComposing, let textClient = client() {
            textClient.setMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
            )
        }
        runOnMainActor {
            CandidateWindowController.shared.hide()
        }
    }

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, event.type == .keyDown, let textClient = sender as? IMKTextInput else {
            return false
        }

        let controllerBox = WeakControllerBox(self)
        runOnMainActor {
            Self.activeController = controllerBox.value
        }
        activeClientObject = textClient as AnyObject
        pendingCandidateSequence = 0

        let reqID = nextRequestIdentity()
        let echoSp = InteractionSignposts.begin(InteractionSignposts.Name.echoLatency, generation: reqID.generation, sequence: reqID.sequence)
        let paintSp = InteractionSignposts.begin(InteractionSignposts.Name.candidatePaintLatency, generation: reqID.generation, sequence: reqID.sequence)

        let modifiers = Self.encodeModifiers(event.modifierFlags)
        let chars = event.characters ?? ""
        let charsIgnoringMods = event.charactersIgnoringModifiers ?? ""

        // Capture IMK/AX context ONLY when idle and the key may start composition or emit punctuation.
        var capturedContext: TypingContext?
        var selectionLocation: Int?
        var selectionLength: Int?
        if !cachedIsComposing,
           !modifiers.contains(.command),
           !modifiers.contains(.control),
           !modifiers.contains(.option),
           let first = chars.first,
           first.isASCII,
           let ascii = first.asciiValue,
           ascii >= 0x21 && ascii <= 0x7E {
            let ctxSp = InteractionSignposts.begin("ContextCapture", generation: reqID.generation, sequence: reqID.sequence)
            let sel = textClient.selectedRange()
            if sel.location != NSNotFound {
                selectionLocation = sel.location
                selectionLength = sel.length
            }
            capturedContext = captureContext(from: textClient, cachedSelectedRange: sel)
            InteractionSignposts.end("ContextCapture", ctxSp)
        }

        let shellEvent = ShellKeyEvent(
            sessionID: sessionID,
            generation: reqID.generation,
            sequence: reqID.sequence,
            kind: .keyDown,
            keyCode: event.keyCode,
            characters: chars,
            charactersIgnoringModifiers: charsIgnoringMods,
            modifiers: modifiers,
            timestamp: event.timestamp,
            pageSize: CandidateWindowController.pageSize,
            firstRowSize: CandidateWindowController.currentFirstRowSize,
            context: capturedContext,
            selectionLocation: selectionLocation,
            selectionLength: selectionLength
        )

        let xpcSp = InteractionSignposts.begin("XPCRoundTrip", generation: reqID.generation, sequence: reqID.sequence)
        guard let response = SharedRuntime.shared.engineClient.handleKeyEvent(shellEvent) else {
            InteractionSignposts.end("XPCRoundTrip", xpcSp, detail: "timeout_or_disconnect")
            recoverFromEngineDisconnect(client: textClient)
            InteractionSignposts.end(InteractionSignposts.Name.echoLatency, echoSp, detail: "recovered_timeout")
            InteractionSignposts.end(InteractionSignposts.Name.candidatePaintLatency, paintSp, detail: "recovered_timeout")
            return false
        }
        InteractionSignposts.end("XPCRoundTrip", xpcSp, detail: "ok")

        guard !response.droppedStale,
              response.generation == reqID.generation,
              response.sequence == reqID.sequence else {
            InteractionSignposts.emitEvent(
                "ShellStaleResponseIgnored",
                detail: "expected=\(reqID.generation):\(reqID.sequence) got=\(response.generation):\(response.sequence)"
            )
            InteractionSignposts.end(InteractionSignposts.Name.echoLatency, echoSp, detail: "stale_ignored")
            InteractionSignposts.end(InteractionSignposts.Name.candidatePaintLatency, paintSp, detail: "stale_ignored")
            return false
        }

        applyResponse(response, generation: reqID.generation, sequence: reqID.sequence, client: textClient)

        if response.candidatesPending && response.isComposing {
            // Invariant I8: capture cursor rect synchronously inside handle(_:client:) so async paint never touches IMKTextInput.
            if sessionCursorRect == nil || sessionCursorRect == .zero {
                var lineRect = NSRect.zero
                textClient.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
                if lineRect != NSRect.zero {
                    sessionCursorRect = lineRect
                }
            }
            pendingCandidateSequence = reqID.sequence
            InteractionSignposts.end(InteractionSignposts.Name.echoLatency, echoSp, detail: "pending=1 consumed=\(response.consumed)")

            let awaitReq = AwaitCandidatesRequest(
                sessionID: sessionID,
                generation: reqID.generation,
                sequence: reqID.sequence
            )
            let weakBox = WeakControllerBox(self)
            Self.awaitCandidatesQueue.async {
                let asyncResp = SharedRuntime.shared.engineClient.awaitCandidates(awaitReq)
                Task { @MainActor in
                    guard let controller = weakBox.value else {
                        InteractionSignposts.end(InteractionSignposts.Name.candidatePaintLatency, paintSp, detail: "deallocated")
                        return
                    }
                    guard let asyncResp,
                          controller === Self.activeController,
                          controller.cachedIsComposing,
                          asyncResp.generation == controller.sessionGeneration,
                          asyncResp.sequence == controller.pendingCandidateSequence,
                          !asyncResp.droppedStale else {
                        InteractionSignposts.end(InteractionSignposts.Name.candidatePaintLatency, paintSp, detail: "stale_ignored")
                        return
                    }
                    controller.pendingCandidateSequence = 0
                    if let panelUpdate = asyncResp.candidatePanel {
                        let uiSp = InteractionSignposts.begin("RenderCandidateWindow", generation: asyncResp.generation, sequence: asyncResp.sequence)
                        if panelUpdate.visible && !panelUpdate.candidates.isEmpty {
                            if let activeClient: any IMKTextInput = controller.client() ?? (controller.activeClientObject as? IMKTextInput) {
                                controller.renderCandidateWindow(
                                    panelUpdate,
                                    panelVersion: asyncResp.panelVersion,
                                    for: activeClient,
                                    allowClientRectQuery: false
                                )
                            }
                        } else {
                            CandidateWindowController.shared.hide()
                        }
                        InteractionSignposts.end("RenderCandidateWindow", uiSp)
                        InteractionSignposts.end(
                            InteractionSignposts.Name.candidatePaintLatency,
                            paintSp,
                            detail: "async=1 cands=\(panelUpdate.candidates.count)"
                        )
                    } else {
                        InteractionSignposts.end(InteractionSignposts.Name.candidatePaintLatency, paintSp, detail: "no_panel")
                    }
                }
            }
        } else {
            InteractionSignposts.end(InteractionSignposts.Name.echoLatency, echoSp, detail: "pending=0 consumed=\(response.consumed)")
            InteractionSignposts.end(
                InteractionSignposts.Name.candidatePaintLatency,
                paintSp,
                detail: response.candidatePanel != nil ? "sync=1" : "no_panel"
            )
        }

        return response.consumed
    }

    override func commitComposition(_ sender: Any!) {
        pendingCandidateSequence = 0
        guard cachedIsComposing, let textClient = sender as? IMKTextInput else {
            return
        }
        let reqID = nextRequestIdentity()
        let req = SessionCommandRequest(
            sessionID: sessionID,
            generation: reqID.generation,
            sequence: reqID.sequence,
            command: .commitComposition
        )
        if let response = SharedRuntime.shared.engineClient.handleSessionCommand(req),
           !response.droppedStale,
           response.generation == reqID.generation,
           response.sequence == reqID.sequence {
            applyResponse(response, generation: reqID.generation, sequence: reqID.sequence, client: textClient)
        } else {
            recoverFromEngineDisconnect(client: textClient)
        }
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        let gen = nextGeneration()
        pendingCandidateSequence = 0
        cachedIsComposing = false
        sessionCursorRect = nil
        activeClientObject = sender as AnyObject?
        lastCommitAnchor = nil
        let controllerBox = WeakControllerBox(self)
        runOnMainActor {
            Self.activeController = controllerBox.value
        }
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: gen)
        )
    }

    override func deactivateServer(_ sender: Any!) {
        let gen = nextGeneration()
        pendingCandidateSequence = 0
        cachedIsComposing = false
        sessionCursorRect = nil
        activeClientObject = nil
        lastCommitAnchor = nil
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .deactivate, generation: gen)
        )
        let controllerBox = WeakControllerBox(self)
        runOnMainActor {
            if let controller = controllerBox.value, Self.activeController === controller {
                Self.activeController = nil
            }
            CandidateWindowController.shared.hide()
        }
        super.deactivateServer(sender)
    }

    // MARK: - Declarative Response Application

    private func applyResponse(
        _ response: ShellActionResponse,
        generation: UInt64,
        sequence: UInt64,
        client: IMKTextInput
    ) {
        cachedIsComposing = response.isComposing

        let clientID = ObjectIdentifier(client as AnyObject)
        if response.commits.isEmpty || response.isComposing {
            lastCommitAnchor = nil
        }

        for commit in response.commits {
            if commit.replaceBackwardCount > 0 {
                let sel = client.selectedRange()
                let sameClient = (lastCommitAnchor?.clientID == clientID)
                let expectedLocMatches: Bool = {
                    guard let expectedLoc = lastCommitAnchor?.postInsertLocation else { return true }
                    return sel.location == expectedLoc
                }()
                var verifiedBeforeCursor = false
                var replaceRange = NSRange(location: NSNotFound, length: NSNotFound)
                if sameClient,
                   expectedLocMatches,
                   sel.location != NSNotFound,
                   sel.length == 0,
                   sel.location >= commit.replaceBackwardCount {
                    let candidateRange = NSRange(
                        location: sel.location - commit.replaceBackwardCount,
                        length: commit.replaceBackwardCount
                    )
                    if let expectedText = commit.expectedReplacedText {
                        verifiedBeforeCursor = (client.attributedSubstring(from: candidateRange)?.string == expectedText)
                    } else if let anchor = lastCommitAnchor {
                        verifiedBeforeCursor = (client.attributedSubstring(from: candidateRange)?.string == anchor.emittedText)
                    }
                    if verifiedBeforeCursor {
                        replaceRange = candidateRange
                    }
                }
                if verifiedBeforeCursor {
                    client.insertText(commit.text, replacementRange: replaceRange)
                } else {
                    // Unable to verify cursor stayed right after the original punctuation: insert safely without overwriting.
                    client.insertText(commit.text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
                }
                lastCommitAnchor = nil
            } else {
                let preSel = client.selectedRange()
                client.insertText(commit.text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
                let postSel = client.selectedRange()
                let postLoc: Int?
                if postSel.location != NSNotFound && (preSel.location == NSNotFound || postSel.location != preSel.location) {
                    postLoc = postSel.location
                } else if preSel.location != NSNotFound {
                    postLoc = preSel.location + (commit.text as NSString).length
                } else {
                    postLoc = nil
                }
                lastCommitAnchor = (clientID: clientID, postInsertLocation: postLoc, emittedText: commit.text)
            }
        }

        for cmd in response.contextBufferCommands {
            switch cmd {
            case .clear:
                SharedRuntime.shared.contextProvider.clearSessionBuffer()
            case .deleteLast(let count):
                SharedRuntime.shared.contextProvider.deleteLastCharacters(count)
            case .append(let text):
                SharedRuntime.shared.contextProvider.appendCommittedText(text)
            }
        }

        if response.resetCursorRect {
            sessionCursorRect = nil
        }

        if let marked = response.markedText {
            let mtSp = InteractionSignposts.begin("ApplyMarkedText", generation: generation, sequence: sequence)
            applyMarkedText(marked, client: client)
            InteractionSignposts.end("ApplyMarkedText", mtSp)
        }

        if let panelUpdate = response.candidatePanel {
            let panelVersion = response.panelVersion
            let controllerBox = WeakControllerBox(self)
            nonisolated(unsafe) let unsafeClient = client
            runOnMainActor {
                guard let controller = controllerBox.value else { return }
                let uiSp = InteractionSignposts.begin("RenderCandidateWindow", generation: generation, sequence: sequence)
                if panelUpdate.visible && !panelUpdate.candidates.isEmpty {
                    controller.renderCandidateWindow(
                        panelUpdate,
                        panelVersion: panelVersion,
                        for: unsafeClient,
                        allowClientRectQuery: true
                    )
                } else {
                    CandidateWindowController.shared.hide()
                }
                InteractionSignposts.end("RenderCandidateWindow", uiSp)
            }
        }
    }

    private func applyMarkedText(_ marked: MarkedTextUpdate, client: IMKTextInput) {
        if marked.text.isEmpty {
            client.setMarkedText(
                "",
                selectionRange: NSRange(location: 0, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
            )
            return
        }

        let nsText = marked.text as NSString
        let totalLen = nsText.length
        let caretLoc = min(max(0, marked.utf16CursorLocation), totalLen)
        let attr = NSMutableAttributedString(string: marked.text)

        if totalLen > 0 {
            attr.addAttributes(
                [
                    .underlineStyle: NSUnderlineStyle.single.rawValue,
                    .underlineColor: NSColor.secondaryLabelColor,
                    .markedClauseSegment: 0,
                ],
                range: NSRange(location: 0, length: totalLen)
            )
        }

        client.setMarkedText(
            attr,
            selectionRange: NSRange(location: caretLoc, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
    }

    @MainActor
    private func renderCandidateWindow(
        _ update: CandidatePanelUpdate,
        panelVersion: UInt64,
        for client: IMKTextInput,
        allowClientRectQuery: Bool
    ) {
        var lineRect = sessionCursorRect ?? NSRect.zero
        if lineRect == NSRect.zero && allowClientRectQuery {
            client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            if lineRect != NSRect.zero {
                sessionCursorRect = lineRect
            }
        }
        let weakClientObj = client as AnyObject
        CandidateWindowController.shared.show(
            candidates: update.candidates,
            selectedIndex: update.selectedIndex,
            isExpanded: update.isExpanded,
            panelVersion: panelVersion,
            near: lineRect,
            onSelect: { [weak self, weak weakClientObj] clickedIndex in
                guard let self,
                      self === Self.activeController,
                      let textClient: any IMKTextInput = self.client() ?? (weakClientObj as? IMKTextInput) ?? (self.activeClientObject as? IMKTextInput) else {
                    return
                }
                let renderedVersion = CandidateWindowController.shared.currentPanelVersion
                self.sendCommand(
                    .selectCandidate(index: clickedIndex),
                    expectedPanelVersion: renderedVersion > 0 ? renderedVersion : nil,
                    client: textClient
                )
            },
            onToggleExpand: { [weak self, weak weakClientObj] in
                guard let self,
                      self === Self.activeController,
                      let textClient: any IMKTextInput = self.client() ?? (weakClientObj as? IMKTextInput) ?? (self.activeClientObject as? IMKTextInput) else {
                    return
                }
                self.sendCommand(.toggleExpanded(pageSize: CandidateWindowController.pageSize), client: textClient)
            }
        )
    }

    private func sendCommand(
        _ command: SessionCommandKind,
        expectedPanelVersion: UInt64? = nil,
        client: IMKTextInput
    ) {
        let reqID = nextRequestIdentity()
        let req = SessionCommandRequest(
            sessionID: sessionID,
            generation: reqID.generation,
            sequence: reqID.sequence,
            command: command,
            expectedPanelVersion: expectedPanelVersion,
            firstRowSize: CandidateWindowController.currentFirstRowSize
        )
        if let response = SharedRuntime.shared.engineClient.handleSessionCommand(req),
           !response.droppedStale,
           response.generation == reqID.generation,
           response.sequence == reqID.sequence {
            if response.consumed || !response.isComposing {
                pendingCandidateSequence = 0
            }
            applyResponse(response, generation: reqID.generation, sequence: reqID.sequence, client: client)
        } else {
            recoverFromEngineDisconnect(client: client)
        }
    }

    private func recoverFromEngineDisconnect(client: IMKTextInput) {
        // Always bump generation and reset the engine-side session — EVEN when `cachedIsComposing` is false
        // (e.g. a first-keystroke timeout), so a late-completing engine request can never leave ghost composition state.
        let resetGen = nextGeneration()
        pendingCandidateSequence = 0
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: resetGen)
        )
        let wasComposing = cachedIsComposing
        cachedIsComposing = false
        sessionCursorRect = nil
        activeClientObject = nil
        lastCommitAnchor = nil
        guard wasComposing else { return }
        client.setMarkedText(
            "",
            selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
        runOnMainActor {
            CandidateWindowController.shared.hide()
        }
    }

    private func captureContext(from client: IMKTextInput, cachedSelectedRange: NSRange) -> TypingContext {
        SharedRuntime.shared.contextProvider.captureContext {
            guard cachedSelectedRange.location != NSNotFound else { return nil }
            if cachedSelectedRange.location == 0 {
                return cachedSelectedRange.length == 0 ? "" : nil
            }
            let length = min(ContextProvider.defaultMaxPrecedingLength, cachedSelectedRange.location)
            let range = NSRange(location: cachedSelectedRange.location - length, length: length)
            return client.attributedSubstring(from: range)?.string
        }
    }

    private func runOnMainActor(_ work: @escaping @MainActor @Sendable () -> Void) {
        if Thread.isMainThread {
            MainActor.assumeIsolated(work)
        } else {
            Task { @MainActor in work() }
        }
    }

    private static func encodeModifiers(_ flags: NSEvent.ModifierFlags) -> KeyEventModifiers {
        var out: KeyEventModifiers = []
        if flags.contains(.shift) { out.insert(.shift) }
        if flags.contains(.control) { out.insert(.control) }
        if flags.contains(.option) { out.insert(.option) }
        if flags.contains(.command) { out.insert(.command) }
        if flags.contains(.capsLock) { out.insert(.capsLock) }
        if flags.contains(.function) { out.insert(.function) }
        return out
    }

    // MARK: - Native macOS Input Method Menu Bar Preferences

    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "MixedInput")
        let settings = SharedRuntime.shared.settings

        let panguItem = NSMenuItem(title: "中英文之间自动加空格", action: #selector(togglePanguSpacing(_:)), keyEquivalent: "")
        panguItem.state = settings.enablePanguSpacing ? .on : .off
        panguItem.target = self
        menu.addItem(panguItem)

        let punctItem = NSMenuItem(title: "自动匹配中/英文标点", action: #selector(toggleContextPunctuation(_:)), keyEquivalent: "")
        punctItem.state = settings.enableContextPunctuation ? .on : .off
        punctItem.target = self
        menu.addItem(punctItem)

        let tapFlipItem = NSMenuItem(title: "连按两次标点切换中/英样式", action: #selector(togglePunctuationTapFlip(_:)), keyEquivalent: "")
        tapFlipItem.state = settings.enablePunctuationTapFlip ? .on : .off
        tapFlipItem.target = self
        menu.addItem(tapFlipItem)

        let fuzzyItem = NSMenuItem(title: "按键容错与拼写纠错", action: #selector(toggleFuzzyTyping(_:)), keyEquivalent: "")
        fuzzyItem.state = settings.enableFuzzyTyping ? .on : .off
        fuzzyItem.target = self
        menu.addItem(fuzzyItem)

        let emojiItem = NSMenuItem(title: "Emoji 表情联想", action: #selector(toggleEmojiSuggestions(_:)), keyEquivalent: "")
        emojiItem.state = settings.enableEmojiSuggestions ? .on : .off
        emojiItem.target = self
        menu.addItem(emojiItem)

        menu.addItem(.separator())

        let viewStatsItem = NSMenuItem(title: "个人词库与统计", action: #selector(openUserStats(_:)), keyEquivalent: "")
        viewStatsItem.target = self
        menu.addItem(viewStatsItem)

        let customWordsItem = NSMenuItem(title: "自定义常用词", action: #selector(openCustomHotwords(_:)), keyEquivalent: "")
        customWordsItem.target = self
        menu.addItem(customWordsItem)

        let hasNeuralModel = FileManager.default.fileExists(
            atPath: SettingsStore.neuralModelsDirectoryURL.appendingPathComponent("decoder.mlmodelc").path
        )
        let modelItemTitle = hasNeuralModel ? "神经模型管理与更新…" : "下载神经模型…"
        let modelsItem = NSMenuItem(title: modelItemTitle, action: #selector(openNeuralModels(_:)), keyEquivalent: "")
        modelsItem.target = self
        menu.addItem(modelsItem)

        let reloadEngineItem = NSMenuItem(title: "重载输入法", action: #selector(reloadEngine(_:)), keyEquivalent: "")
        reloadEngineItem.target = self
        menu.addItem(reloadEngineItem)

        menu.addItem(.separator())

        let frictionItem = NSMenuItem(title: "记录本地纠错日志", action: #selector(toggleFrictionLogging(_:)), keyEquivalent: "")
        frictionItem.state = settings.enableFrictionLogging ? .on : .off
        frictionItem.target = self
        menu.addItem(frictionItem)

        return menu
    }

    @objc private func togglePanguSpacing(_ sender: Any?) {
        SharedRuntime.shared.settings.enablePanguSpacing.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func toggleContextPunctuation(_ sender: Any?) {
        SharedRuntime.shared.settings.enableContextPunctuation.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func togglePunctuationTapFlip(_ sender: Any?) {
        SharedRuntime.shared.settings.enablePunctuationTapFlip.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func toggleFuzzyTyping(_ sender: Any?) {
        SharedRuntime.shared.settings.enableFuzzyTyping.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func toggleEmojiSuggestions(_ sender: Any?) {
        SharedRuntime.shared.settings.enableEmojiSuggestions.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func openUserStats(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "stats")
    }

    @objc private func openCustomHotwords(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "hotwords")
    }

    @objc private func openNeuralModels(_ sender: Any?) {
        let hasNeuralModel = FileManager.default.fileExists(
            atPath: SettingsStore.neuralModelsDirectoryURL.appendingPathComponent("decoder.mlmodelc").path
        )
        SharedRuntime.shared.openManagerApp(tab: "models", autoDownload: !hasNeuralModel)
    }

    @objc private func reloadEngine(_ sender: Any?) {
        SharedRuntime.shared.reloadEngineAsync()
    }

    @objc private func toggleFrictionLogging(_ sender: Any?) {
        SharedRuntime.shared.settings.enableFrictionLogging.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }
}
