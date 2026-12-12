import AppKit
import InputMethodKit
import MixedCore

/// Ultra-thin macOS `IMKInputController` shell.
/// Forwards keystrokes, lifecycle events, and candidate clicks to the out-of-process
/// `MixedInputEngine.xpc` (`InputSessionHost`) and applies its declarative UI/text updates.
@objc(MixedInputController)
final class MixedInputController: IMKInputController {
    private let sessionID = UUID().uuidString
    private var cachedIsComposing: Bool = false
    private var sessionCursorRect: NSRect?

    deinit {
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .deactivate)
        )
    }

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.flagsChanged.rawValue)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, let textClient = sender as? IMKTextInput else {
            return false
        }

        let modifiers = Self.encodeModifiers(event.modifierFlags)

        if event.type == .flagsChanged {
            guard SharedRuntime.shared.settings.enableShiftToggleEnglish else {
                return false
            }
            let shellEvent = ShellKeyEvent(
                sessionID: sessionID,
                kind: .flagsChanged,
                keyCode: event.keyCode,
                modifiers: modifiers,
                timestamp: event.timestamp,
                pageSize: CandidateWindowController.pageSize
            )
            if let response = SharedRuntime.shared.engineClient.handleKeyEvent(shellEvent) {
                applyResponse(response, client: textClient)
            }
            return false
        }

        guard event.type == .keyDown else {
            return false
        }

        // Fast local pass-through in pure English mode when idle and Shift isn't held
        // (avoids unnecessary XPC calls while still letting Shift+key cancel Shift-tap detection).
        if SharedRuntime.shared.inputMode == .english
            && !cachedIsComposing
            && !modifiers.contains(.shift) {
            return false
        }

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
            let sel = textClient.selectedRange()
            if sel.location != NSNotFound {
                selectionLocation = sel.location
                selectionLength = sel.length
            }
            capturedContext = captureContext(from: textClient, cachedSelectedRange: sel)
        }

        let shellEvent = ShellKeyEvent(
            sessionID: sessionID,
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

        guard let response = SharedRuntime.shared.engineClient.handleKeyEvent(shellEvent) else {
            recoverFromEngineDisconnect(client: textClient)
            return false
        }
        applyResponse(response, client: textClient)
        return response.consumed
    }

    override func commitComposition(_ sender: Any!) {
        guard cachedIsComposing, let textClient = sender as? IMKTextInput else {
            return
        }
        let req = SessionCommandRequest(sessionID: sessionID, command: .commitComposition)
        if let response = SharedRuntime.shared.engineClient.handleSessionCommand(req) {
            applyResponse(response, client: textClient)
        } else {
            recoverFromEngineDisconnect(client: textClient)
        }
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        cachedIsComposing = false
        sessionCursorRect = nil
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate)
        )
    }

    override func deactivateServer(_ sender: Any!) {
        cachedIsComposing = false
        sessionCursorRect = nil
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .deactivate)
        )
        runOnMainActor {
            CandidateWindowController.shared.hide()
            ModeIndicatorWindowController.shared.hide()
        }
        super.deactivateServer(sender)
    }

    // MARK: - Declarative Response Application

    private func applyResponse(_ response: ShellActionResponse, client: IMKTextInput) {
        cachedIsComposing = response.isComposing
        SharedRuntime.shared.inputMode = response.inputMode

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
            applyMarkedText(marked, client: client)
        }

        let panelUpdate = response.candidatePanel
        let hideIndicator = response.hideModeIndicator
        let showIndicatorMode = response.showModeIndicator
        if panelUpdate != nil || hideIndicator || showIndicatorMode != nil {
            runOnMainActor {
                if hideIndicator {
                    ModeIndicatorWindowController.shared.hide()
                }
                if let panelUpdate {
                    if panelUpdate.visible && !panelUpdate.candidates.isEmpty {
                        self.renderCandidateWindow(panelUpdate, for: client)
                    } else {
                        CandidateWindowController.shared.hide()
                    }
                }
                if let mode = showIndicatorMode {
                    var lineRect = NSRect.zero
                    client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
                    ModeIndicatorWindowController.shared.show(mode: mode, near: lineRect)
                }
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

        if marked.isEditingMidString {
            if caretLoc > 0 {
                attr.addAttributes(
                    [
                        .underlineStyle: NSUnderlineStyle.thick.rawValue,
                        .markedClauseSegment: 0,
                    ],
                    range: NSRange(location: 0, length: caretLoc)
                )
            }
            if caretLoc < totalLen {
                attr.addAttributes(
                    [
                        .underlineStyle: NSUnderlineStyle.single.rawValue,
                        .foregroundColor: NSColor.secondaryLabelColor,
                        .markedClauseSegment: 1,
                    ],
                    range: NSRange(location: caretLoc, length: totalLen - caretLoc)
                )
            }
        } else if totalLen > 0 {
            attr.addAttributes(
                [
                    .underlineStyle: NSUnderlineStyle.single.rawValue,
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
        let req = SessionCommandRequest(sessionID: sessionID, command: command)
        if let response = SharedRuntime.shared.engineClient.handleSessionCommand(req) {
            applyResponse(response, client: client)
        } else {
            recoverFromEngineDisconnect(client: client)
        }
    }

    private func recoverFromEngineDisconnect(client: IMKTextInput) {
        guard cachedIsComposing else { return }
        cachedIsComposing = false
        sessionCursorRect = nil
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
        let currentMode = SharedRuntime.shared.inputMode

        let cnModeItem = NSMenuItem(title: "中英混输模式", action: #selector(switchToChineseMixedMode(_:)), keyEquivalent: "")
        cnModeItem.state = (currentMode == .chineseMixed) ? .on : .off
        cnModeItem.target = self
        menu.addItem(cnModeItem)

        let enModeItem = NSMenuItem(title: "纯英文模式（直接输入英文）", action: #selector(switchToEnglishMode(_:)), keyEquivalent: "")
        enModeItem.state = (currentMode == .english) ? .on : .off
        enModeItem.target = self
        menu.addItem(enModeItem)

        let shiftToggleItem = NSMenuItem(title: "轻按 Shift 切换中/英文", action: #selector(toggleShiftSwitch(_:)), keyEquivalent: "")
        shiftToggleItem.state = settings.enableShiftToggleEnglish ? .on : .off
        shiftToggleItem.target = self
        menu.addItem(shiftToggleItem)

        menu.addItem(.separator())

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

    @objc private func switchToChineseMixedMode(_ sender: Any?) {
        setInputModeViaEngine(.chineseMixed)
    }

    @objc private func switchToEnglishMode(_ sender: Any?) {
        setInputModeViaEngine(.english)
    }

    @objc private func toggleShiftSwitch(_ sender: Any?) {
        SharedRuntime.shared.settings.enableShiftToggleEnglish.toggle()
        SharedRuntime.shared.syncEngineSettings()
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

    private func setInputModeViaEngine(_ mode: InputMode) {
        if let textClient = client() {
            sendCommand(.setInputMode(mode: mode, showIndicator: true), client: textClient)
            return
        }
        SharedRuntime.shared.inputMode = mode
        SharedRuntime.shared.contextProvider.clearSessionBuffer()
        SharedRuntime.shared.engineClient.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .syncInputMode(mode))
        )
        if mode == .english {
            runOnMainActor {
                CandidateWindowController.shared.hide()
            }
        }
    }
}
