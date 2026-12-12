import AppKit
import InputMethodKit
import MixedCore

/// Ultra-thin macOS `IMKInputController` shell.
/// Forwards keystrokes, lifecycle events, and candidate clicks to the out-of-process
/// `MixedInputEngine.xpc` (`InputSessionHost`) and applies its declarative UI/text updates.
@objc(MixedInputController)
final class MixedInputController: IMKInputController {
    private let sessionID = UUID().uuidString
    private var sessionGeneration: UInt64 = 1
    private var nextSequence: UInt64 = 0
    private var cachedIsComposing: Bool = false
    private var sessionCursorRect: NSRect?
    private var interruptionObserver: NSObjectProtocol?

    override init!(server: IMKServer!, delegate: Any!, client inputClient: Any!) {
        super.init(server: server, delegate: delegate, client: inputClient)
        interruptionObserver = NotificationCenter.default.addObserver(
            forName: .mixedInputEngineInterrupted,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.handleEngineInterruptedNotification()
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
        cachedIsComposing = false
        sessionCursorRect = nil
        if let textClient = client() {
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

        let reqID = nextRequestIdentity()
        let e2eSp = InteractionSignposts.begin("E2EKeystroke", generation: reqID.generation, sequence: reqID.sequence)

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
            context: capturedContext,
            selectionLocation: selectionLocation,
            selectionLength: selectionLength
        )

        let xpcSp = InteractionSignposts.begin("XPCRoundTrip", generation: reqID.generation, sequence: reqID.sequence)
        guard let response = SharedRuntime.shared.engineClient.handleKeyEvent(shellEvent) else {
            InteractionSignposts.end("XPCRoundTrip", xpcSp, detail: "timeout_or_disconnect")
            recoverFromEngineDisconnect(client: textClient)
            InteractionSignposts.end("E2EKeystroke", e2eSp, detail: "recovered_timeout")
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
            InteractionSignposts.end("E2EKeystroke", e2eSp, detail: "stale_ignored")
            return false
        }

        applyResponse(response, generation: reqID.generation, sequence: reqID.sequence, client: textClient)
        InteractionSignposts.end("E2EKeystroke", e2eSp, detail: "consumed=\(response.consumed)")
        return response.consumed
    }

    override func commitComposition(_ sender: Any!) {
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
        cachedIsComposing = false
        sessionCursorRect = nil
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: gen)
        )
    }

    override func deactivateServer(_ sender: Any!) {
        let gen = nextGeneration()
        cachedIsComposing = false
        sessionCursorRect = nil
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .deactivate, generation: gen)
        )
        runOnMainActor {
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
            if commit.replaceBackwardCount > 0 {
                let sel = client.selectedRange()
                if sel.location != NSNotFound, sel.length == 0, sel.location >= commit.replaceBackwardCount {
                    let replaceRange = NSRange(
                        location: sel.location - commit.replaceBackwardCount,
                        length: commit.replaceBackwardCount
                    )
                    client.insertText(commit.text, replacementRange: replaceRange)
                } else {
                    client.insertText(commit.text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
                }
            } else {
                client.insertText(commit.text, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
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
            runOnMainActor {
                let uiSp = InteractionSignposts.begin("RenderCandidateWindow", generation: generation, sequence: sequence)
                if panelUpdate.visible && !panelUpdate.candidates.isEmpty {
                    self.renderCandidateWindow(panelUpdate, for: client)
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
    private func renderCandidateWindow(_ update: CandidatePanelUpdate, for client: IMKTextInput) {
        var lineRect = sessionCursorRect ?? NSRect.zero
        if lineRect == NSRect.zero {
            client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            if lineRect != NSRect.zero {
                sessionCursorRect = lineRect
            }
        }
        CandidateWindowController.shared.show(
            candidates: update.candidates,
            selectedIndex: update.selectedIndex,
            isExpanded: update.isExpanded,
            near: lineRect,
            onSelect: { [weak self] clickedIndex in
                self?.sendCommand(.selectCandidate(index: clickedIndex), client: client)
            },
            onToggleExpand: { [weak self] in
                self?.sendCommand(.toggleExpanded(pageSize: CandidateWindowController.pageSize), client: client)
            }
        )
    }

    private func sendCommand(_ command: SessionCommandKind, client: IMKTextInput) {
        let reqID = nextRequestIdentity()
        let req = SessionCommandRequest(
            sessionID: sessionID,
            generation: reqID.generation,
            sequence: reqID.sequence,
            command: command
        )
        if let response = SharedRuntime.shared.engineClient.handleSessionCommand(req),
           !response.droppedStale,
           response.generation == reqID.generation,
           response.sequence == reqID.sequence {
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
        let wasComposing = cachedIsComposing
        cachedIsComposing = false
        sessionCursorRect = nil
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
            let length = min(64, cachedSelectedRange.location)
            let range = NSRange(location: cachedSelectedRange.location - length, length: length)
            return client.attributedSubstring(from: range)?.string
        }
    }

    private func runOnMainActor(_ work: @escaping @MainActor () -> Void) {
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

        menu.addItem(.separator())

        let viewStatsItem = NSMenuItem(title: "个人词库与统计", action: #selector(openUserStats(_:)), keyEquivalent: "")
        viewStatsItem.target = self
        menu.addItem(viewStatsItem)

        let customWordsItem = NSMenuItem(title: "自定义常用词", action: #selector(openCustomHotwords(_:)), keyEquivalent: "")
        customWordsItem.target = self
        menu.addItem(customWordsItem)

        let reloadEngineItem = NSMenuItem(title: "重载输入法", action: #selector(reloadEngine(_:)), keyEquivalent: "")
        reloadEngineItem.target = self
        menu.addItem(reloadEngineItem)

        menu.addItem(.separator())

        let frictionItem = NSMenuItem(title: "记录本地纠错日志", action: #selector(toggleFrictionLogging(_:)), keyEquivalent: "")
        frictionItem.state = settings.enableFrictionLogging ? .on : .off
        frictionItem.target = self
        menu.addItem(frictionItem)

        let axGranted = SharedRuntime.shared.isAccessibilityGranted
        let axTitle = axGranted ? "辅助功能权限（已开启）" : "开启辅助功能权限"
        let axItem = NSMenuItem(title: axTitle, action: #selector(requestAccessibility(_:)), keyEquivalent: "")
        axItem.state = axGranted ? .on : .off
        axItem.target = self
        menu.addItem(axItem)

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

    @objc private func openUserStats(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "stats")
    }

    @objc private func openCustomHotwords(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "hotwords")
    }

    @objc private func reloadEngine(_ sender: Any?) {
        SharedRuntime.shared.reloadEngineAsync()
    }

    @objc private func toggleFrictionLogging(_ sender: Any?) {
        SharedRuntime.shared.settings.enableFrictionLogging.toggle()
        SharedRuntime.shared.syncEngineSettings()
    }

    @objc private func requestAccessibility(_ sender: Any?) {
        SharedRuntime.shared.requestAccessibilityPermission()
    }
}
