import AppKit
import Carbon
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

    @discardableResult
    private func resetLocalSessionState(activeClient: AnyObject? = nil) -> Bool {
        let wasComposing = cachedIsComposing
        pendingCandidateSequence = 0
        cachedIsComposing = false
        sessionCursorRect = nil
        activeClientObject = activeClient
        return wasComposing
    }

    private func clearMarkedText(on client: IMKTextInput) {
        client.setMarkedText(
            "",
            selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
    }

    private func isCurrentResponse(
        _ response: ShellActionResponse,
        for reqID: (generation: UInt64, sequence: UInt64)
    ) -> Bool {
        !response.droppedStale && response.generation == reqID.generation && response.sequence == reqID.sequence
    }

    private func handleEngineInterruptedNotification() {
        _ = nextGeneration()
        if resetLocalSessionState(), let textClient = client() {
            clearMarkedText(on: textClient)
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

        if IsSecureEventInputEnabled() {
            let wasComposing = resetLocalSessionState()
            if wasComposing {
                let resetGen = nextGeneration()
                clearMarkedText(on: textClient)
                SharedRuntime.shared.engineClient.notifySessionLifecycle(
                    SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: resetGen)
                )
            }
            SharedRuntime.shared.contextProvider.clearSessionBuffer()
            runOnMainActor {
                CandidateWindowController.shared.hide()
            }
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

        // Capture IMK/AX context ONLY when idle and the key may start composition or emit punctuation
        // (including Option + punctuation for explicit opposite-width punctuation).
        var capturedContext: TypingContext?
        let contextTriggerChar: Character? = {
            guard !modifiers.contains(.command), !modifiers.contains(.control) else { return nil }
            if modifiers.contains(.option) {
                guard !modifiers.contains(.capsLock) else { return nil }
                return charsIgnoringMods.first
            }
            return chars.first
        }()
        if !cachedIsComposing,
           let first = contextTriggerChar,
           first.isASCII,
           let ascii = first.asciiValue,
           ascii >= 0x21 && ascii <= 0x7E {
            let ctxSp = InteractionSignposts.begin("ContextCapture", generation: reqID.generation, sequence: reqID.sequence)
            capturedContext = captureContext(from: textClient, cachedSelectedRange: textClient.selectedRange())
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
            context: capturedContext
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

        guard isCurrentResponse(response, for: reqID) else {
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
                        if panelUpdate.visible && panelUpdate.totalCandidateCount > 0 {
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
                            detail: "async=1 cands=\(panelUpdate.candidates?.count ?? 0) total=\(panelUpdate.totalCandidateCount)"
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
           isCurrentResponse(response, for: reqID) {
            applyResponse(response, generation: reqID.generation, sequence: reqID.sequence, client: textClient)
        } else {
            recoverFromEngineDisconnect(client: textClient)
        }
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        let gen = nextGeneration()
        resetLocalSessionState(activeClient: sender as AnyObject?)
        let controllerBox = WeakControllerBox(self)
        runOnMainActor {
            Self.activeController = controllerBox.value
        }
        SharedRuntime.shared.contextProvider.refreshFrontmostBundleID()
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: gen)
        )
    }

    override func deactivateServer(_ sender: Any!) {
        let gen = nextGeneration()
        resetLocalSessionState()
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

        for commit in response.commits {
            client.insertText(commit.text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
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
                if panelUpdate.visible && panelUpdate.totalCandidateCount > 0 {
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
            clearMarkedText(on: client)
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
        let resolveClient: @MainActor () -> (any IMKTextInput)? = { [weak self, weak weakClientObj] in
            guard let self, self === Self.activeController else { return nil }
            return self.client() ?? (weakClientObj as? IMKTextInput) ?? (self.activeClientObject as? IMKTextInput)
        }
        CandidateWindowController.shared.show(
            candidates: update.candidates,
            selectedIndex: update.selectedIndex,
            isExpanded: update.isExpanded,
            candidateRevision: update.candidateRevision,
            totalCandidateCount: update.totalCandidateCount,
            windowStartIndex: update.windowStartIndex,
            panelVersion: panelVersion,
            near: lineRect,
            onSelect: { [weak self] clickedIndex in
                guard let self, let textClient = resolveClient() else { return }
                let renderedVersion = CandidateWindowController.shared.currentPanelVersion
                self.sendCommand(
                    .selectCandidate(index: clickedIndex),
                    expectedPanelVersion: renderedVersion > 0 ? renderedVersion : nil,
                    client: textClient
                )
            },
            onToggleExpand: { [weak self] in
                guard let self, let textClient = resolveClient() else { return }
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
           isCurrentResponse(response, for: reqID) {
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
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: resetGen)
        )
        guard resetLocalSessionState() else { return }
        clearMarkedText(on: client)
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

    private var hasNeuralModel: Bool {
        FileManager.default.fileExists(
            atPath: SettingsStore.neuralModelsDirectoryURL.appendingPathComponent("decoder.mlmodelc").path
        )
    }

    private func addToggleItem(
        _ title: String,
        action: Selector,
        isOn: Bool,
        to menu: NSMenu
    ) {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.state = isOn ? .on : .off
        item.target = self
        menu.addItem(item)
    }

    private func addActionItem(_ title: String, action: Selector, to menu: NSMenu) {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.target = self
        menu.addItem(item)
    }

    override func menu() -> NSMenu! {
        let settings = SharedRuntime.shared.settings
        let menu = NSMenu(title: "MixedInput")
        addToggleItem("中英文之间自动加空格", action: #selector(togglePanguSpacing(_:)), isOn: settings.enablePanguSpacing, to: menu)
        addToggleItem("自动匹配中/英文标点", action: #selector(toggleContextPunctuation(_:)), isOn: settings.enableContextPunctuation, to: menu)
        addToggleItem("按键容错与拼写纠错", action: #selector(toggleFuzzyTyping(_:)), isOn: settings.enableFuzzyTyping, to: menu)
        addToggleItem("Emoji 表情联想", action: #selector(toggleEmojiSuggestions(_:)), isOn: settings.enableEmojiSuggestions, to: menu)
        menu.addItem(.separator())
        addActionItem("个人词库与统计", action: #selector(openUserStats(_:)), to: menu)
        addActionItem("自定义常用词", action: #selector(openCustomHotwords(_:)), to: menu)
        addActionItem(hasNeuralModel ? "神经模型管理与更新…" : "下载神经模型…", action: #selector(openNeuralModels(_:)), to: menu)
        addActionItem("重载输入法", action: #selector(reloadEngine(_:)), to: menu)
        menu.addItem(.separator())
        addToggleItem("记录本地纠错日志", action: #selector(toggleFrictionLogging(_:)), isOn: settings.enableFrictionLogging, to: menu)
        return menu
    }

    private func toggleSetting(_ keyPath: ReferenceWritableKeyPath<SettingsStore, Bool>) {
        SharedRuntime.shared.settings[keyPath: keyPath].toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func togglePanguSpacing(_ sender: Any?) {
        toggleSetting(\.enablePanguSpacing)
    }

    @objc private func toggleContextPunctuation(_ sender: Any?) {
        toggleSetting(\.enableContextPunctuation)
    }

    @objc private func toggleFuzzyTyping(_ sender: Any?) {
        toggleSetting(\.enableFuzzyTyping)
    }

    @objc private func toggleEmojiSuggestions(_ sender: Any?) {
        toggleSetting(\.enableEmojiSuggestions)
    }

    @objc private func toggleFrictionLogging(_ sender: Any?) {
        toggleSetting(\.enableFrictionLogging)
    }

    @objc private func openUserStats(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "stats")
    }

    @objc private func openCustomHotwords(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "hotwords")
    }

    @objc private func openNeuralModels(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "models")
    }

    @objc private func reloadEngine(_ sender: Any?) {
        SharedRuntime.shared.engineClient.reloadEngineAsync()
    }
}
