import AppKit
import InputMethodKit
import MixedCore

/// Main macOS `IMKInputController` handling:
/// - Xiaohe Shuangpin + English no-switch input
/// - Instant Chinese/Mixed <-> Pure English mode switching (Shift tap, Caps Lock pass-through, menu bar)
/// - Space smart auto-space (`git` + Space + `status` -> `git status`)
/// - Pagination (`↑`/`↓`/`←`/`→`, `Tab`, `-`/`=`, `PageUp`/`PageDown`, `1~5`, mouse click)
/// - Full context-aware Chinese/English punctuation with paired quotes
/// - Native macOS input method menu bar preferences (`menu()`)
@objc(MixedInputController)
final class MixedInputController: IMKInputController {
    private var session = CompositionSession()
    private var candidates: [Candidate] = []
    private var selectedIndex: Int = 0
    private var isCandidatePanelExpanded: Bool = false
    private var pendingEnglishAutoSpace: Bool = false
    private var quoteState = PairedQuoteState()
    private var shiftTapDetector = ShiftTapDetector()

    override func recognizedEvents(_ sender: Any!) -> Int {
        Int(NSEvent.EventTypeMask.keyDown.rawValue | NSEvent.EventTypeMask.flagsChanged.rawValue)
    }

    override func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let event, let textClient = sender as? IMKTextInput else {
            return false
        }

        if event.type == .flagsChanged {
            if SharedRuntime.shared.settings.enableShiftToggleEnglish {
                let hasShift = event.modifierFlags.contains(.shift)
                let otherMods = event.modifierFlags.intersection([.command, .control, .option, .function])
                if shiftTapDetector.handleFlagsChanged(
                    keyCode: event.keyCode,
                    hasShift: hasShift,
                    hasOtherModifiers: !otherMods.isEmpty,
                    timestamp: event.timestamp
                ) {
                    toggleInputMode(client: textClient, showIndicator: true)
                }
            }
            return false
        }

        guard event.type == .keyDown else {
            return false
        }

        shiftTapDetector.recordKeyDown()

        let currentMode = SharedRuntime.shared.inputMode
        if currentMode == .english {
            if session.isComposing {
                clearComposition(client: textClient)
            }
            return false
        }

        let mods = event.modifierFlags.intersection([.command, .control, .option])
        let chars = event.characters ?? ""
        let pageSize = CandidateWindowController.pageSize

        let action = CompositionKeyRouter.route(
            keyCode: event.keyCode,
            characters: chars,
            hasCommandControlOption: !mods.isEmpty,
            isComposing: session.isComposing,
            rawBufferLastChar: session.remainingRawCode.last,
            candidateCount: candidates.count,
            selectedIndex: selectedIndex,
            pageSize: pageSize,
            inputMode: currentMode,
            isCapsLockOn: event.modifierFlags.contains(.capsLock),
            isExpanded: isCandidatePanelExpanded
        )

        switch action {
        case .passThrough:
            if event.keyCode == 51 || event.keyCode == 49 {
                pendingEnglishAutoSpace = false
            } else if event.keyCode == 36 {
                pendingEnglishAutoSpace = false
                quoteState.reset()
                SharedRuntime.shared.contextProvider.clearSessionBuffer()
            }
            return false

        case .backspace:
            pendingEnglishAutoSpace = false
            guard session.backspace() else { return false }
            refreshCandidates(client: textClient)
            return true

        case .clearComposition:
            clearComposition(client: textClient)
            return true

        case .commitSelected:
            selectCandidate(at: selectedIndex, client: textClient)
            return true

        case .commitRawBuffer:
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: textClient, recordLearning: false)
            return true

        case .moveSelection(let newIndex):
            let shouldExpand: Bool
            if newIndex >= pageSize && candidates.count > pageSize {
                shouldExpand = true
            } else if newIndex < pageSize {
                shouldExpand = false
            } else {
                shouldExpand = isCandidatePanelExpanded
            }
            if newIndex != selectedIndex || shouldExpand != isCandidatePanelExpanded {
                selectedIndex = newIndex
                isCandidatePanelExpanded = shouldExpand
                updateMarkedText(client: textClient)
                Task { @MainActor in self.renderCandidateWindow(for: textClient) }
            }
            return true

        case .paginate(let newIndex):
            let shouldExpand = (newIndex >= pageSize && candidates.count > pageSize)
            if newIndex != selectedIndex || shouldExpand != isCandidatePanelExpanded {
                selectedIndex = newIndex
                isCandidatePanelExpanded = shouldExpand
                updateMarkedText(client: textClient)
                Task { @MainActor in self.renderCandidateWindow(for: textClient) }
            }
            return true

        case .setExpanded(let expanded, let newIndex):
            let effectiveExpanded = expanded && candidates.count > pageSize
            if effectiveExpanded != isCandidatePanelExpanded || newIndex != selectedIndex {
                isCandidatePanelExpanded = effectiveExpanded
                selectedIndex = newIndex
                updateMarkedText(client: textClient)
                Task { @MainActor in self.renderCandidateWindow(for: textClient) }
            }
            return true

        case .selectCandidate(let index):
            selectCandidate(at: index, client: textClient)
            return true

        case .appendRawChar(let ch):
            session.append(ch)
            refreshCandidates(client: textClient)
            return true

        case .handlePunctuation(let ch):
            if session.isComposing {
                commitAllComposition(client: textClient)
            }
            pendingEnglishAutoSpace = false
            let updatedCtx = captureContext(from: textClient)
            let punct = SharedRuntime.shared.formatter.formatPunctuation(
                ch,
                precedingText: updatedCtx.precedingText,
                quoteState: &quoteState
            )
            textClient.insertText(punct, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
            SharedRuntime.shared.contextProvider.appendCommittedText(punct)
            return true
        }
    }

    override func commitComposition(_ sender: Any!) {
        shiftTapDetector.reset()
        guard session.isComposing, let textClient = sender as? IMKTextInput else {
            pendingEnglishAutoSpace = false
            return
        }
        commitAllComposition(client: textClient)
        pendingEnglishAutoSpace = false
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        shiftTapDetector.reset()
        SharedRuntime.shared.refreshWorkspaceAsync()
    }

    override func deactivateServer(_ sender: Any!) {
        session.clear()
        candidates = []
        selectedIndex = 0
        isCandidatePanelExpanded = false
        pendingEnglishAutoSpace = false
        quoteState.reset()
        shiftTapDetector.reset()
        Task { @MainActor in
            CandidateWindowController.shared.hide()
            ModeIndicatorWindowController.shared.hide()
        }
        super.deactivateServer(sender)
    }

    // MARK: - Native macOS Input Method Menu Bar Preferences

    override func menu() -> NSMenu! {
        let menu = NSMenu(title: "MixedInput")
        let settings = SharedRuntime.shared.settings
        let currentMode = SharedRuntime.shared.inputMode

        let cnModeItem = NSMenuItem(title: "中文混输模式", action: #selector(switchToChineseMixedMode(_:)), keyEquivalent: "")
        cnModeItem.state = (currentMode == .chineseMixed) ? .on : .off
        cnModeItem.target = self
        menu.addItem(cnModeItem)

        let enModeItem = NSMenuItem(title: "纯英文模式（直接上屏）", action: #selector(switchToEnglishMode(_:)), keyEquivalent: "")
        enModeItem.state = (currentMode == .english) ? .on : .off
        enModeItem.target = self
        menu.addItem(enModeItem)

        let shiftToggleItem = NSMenuItem(title: "按 Shift 键切换中/英文", action: #selector(toggleShiftSwitch(_:)), keyEquivalent: "")
        shiftToggleItem.state = settings.enableShiftToggleEnglish ? .on : .off
        shiftToggleItem.target = self
        menu.addItem(shiftToggleItem)

        menu.addItem(.separator())

        let panguItem = NSMenuItem(title: "中英间自动空格（盘古之白）", action: #selector(togglePanguSpacing(_:)), keyEquivalent: "")
        panguItem.state = settings.enablePanguSpacing ? .on : .off
        panguItem.target = self
        menu.addItem(panguItem)

        let punctItem = NSMenuItem(title: "标点符号语境自适应", action: #selector(toggleContextPunctuation(_:)), keyEquivalent: "")
        punctItem.state = settings.enableContextPunctuation ? .on : .off
        punctItem.target = self
        menu.addItem(punctItem)

        menu.addItem(.separator())

        let editHW = NSMenuItem(title: "编辑用户热词表 (hotwords.yaml)…", action: #selector(openHotwordsFile(_:)), keyEquivalent: "")
        editHW.target = self
        menu.addItem(editHW)

        let reloadHW = NSMenuItem(title: "立即重载热词表", action: #selector(reloadHotwords(_:)), keyEquivalent: "")
        reloadHW.target = self
        menu.addItem(reloadHW)

        let openSupport = NSMenuItem(title: "打开词库目录…", action: #selector(openAppSupportFolder(_:)), keyEquivalent: "")
        openSupport.target = self
        menu.addItem(openSupport)

        menu.addItem(.separator())

        let axGranted = SharedRuntime.shared.isAccessibilityGranted
        let axTitle = axGranted ? "深度上下文（辅助功能权限已开启）" : "授权辅助功能权限（开启深度上下文）…"
        let axItem = NSMenuItem(title: axTitle, action: #selector(requestAccessibility(_:)), keyEquivalent: "")
        axItem.state = axGranted ? .on : .off
        axItem.target = self
        menu.addItem(axItem)

        return menu
    }

    @objc private func switchToChineseMixedMode(_ sender: Any?) {
        setInputMode(.chineseMixed, client: client(), showIndicator: true)
    }

    @objc private func switchToEnglishMode(_ sender: Any?) {
        setInputMode(.english, client: client(), showIndicator: true)
    }

    @objc private func toggleShiftSwitch(_ sender: Any?) {
        SharedRuntime.shared.settings.enableShiftToggleEnglish.toggle()
        shiftTapDetector.reset()
    }

    @objc private func togglePanguSpacing(_ sender: Any?) {
        SharedRuntime.shared.settings.enablePanguSpacing.toggle()
        SharedRuntime.shared.rebuildEngine()
    }

    @objc private func toggleContextPunctuation(_ sender: Any?) {
        SharedRuntime.shared.settings.enableContextPunctuation.toggle()
        SharedRuntime.shared.rebuildEngine()
    }

    @objc private func openHotwordsFile(_ sender: Any?) {
        SharedRuntime.shared.ensureHotwordsFileAndOpen()
    }

    @objc private func reloadHotwords(_ sender: Any?) {
        SharedRuntime.shared.reloadHotwords()
    }

    @objc private func openAppSupportFolder(_ sender: Any?) {
        NSWorkspace.shared.open(SettingsStore.appSupportDirectory)
    }

    @objc private func requestAccessibility(_ sender: Any?) {
        SharedRuntime.shared.requestAccessibilityPermission()
    }

    // MARK: - Mode Switching & Candidate Window

    private func toggleInputMode(client: IMKTextInput, showIndicator: Bool) {
        let nextMode = SharedRuntime.shared.inputMode.toggled
        setInputMode(nextMode, client: client, showIndicator: showIndicator)
    }

    private func setInputMode(_ mode: InputMode, client: IMKTextInput?, showIndicator: Bool) {
        if mode == .english, session.isComposing, let client {
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: client, recordLearning: false)
        }
        SharedRuntime.shared.inputMode = mode
        pendingEnglishAutoSpace = false
        quoteState.reset()

        if mode == .english {
            Task { @MainActor in
                CandidateWindowController.shared.hide()
            }
        }

        if showIndicator {
            var lineRect = NSRect.zero
            client?.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            Task { @MainActor in
                ModeIndicatorWindowController.shared.show(mode: mode, near: lineRect)
            }
        }
    }

    private func refreshCandidates(client: IMKTextInput) {
        if !session.isComposing {
            clearComposition(client: client)
            return
        }

        let lockedPrefix = session.lockedText(formatter: SharedRuntime.shared.formatter)
        let ctx = captureContext(from: client).appendingPrecedingText(lockedPrefix)
        let decoded = SharedRuntime.shared.engine.decode(
            rawCode: session.remainingRawCode,
            context: ctx,
            limit: 63,
            includePrefixes: true
        )
        self.candidates = decoded
        self.selectedIndex = 0
        self.isCandidatePanelExpanded = false
        updateMarkedText(client: client)
        Task { @MainActor in
            ModeIndicatorWindowController.shared.hide()
            self.renderCandidateWindow(for: client)
        }
    }

    private func updateMarkedText(client: IMKTextInput) {
        let activeCandidate = (selectedIndex < candidates.count) ? candidates[selectedIndex] : nil
        let lockedPrefix = session.lockedText(formatter: SharedRuntime.shared.formatter)
        let preedit = PreeditFormatter.format(
            lockedPrefix: lockedPrefix,
            remainingRawCode: session.remainingRawCode,
            candidate: activeCandidate
        )
        client.setMarkedText(
            preedit,
            selectionRange: NSRange(location: preedit.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
    }

    private func selectCandidate(at index: Int, client: IMKTextInput) {
        guard index < candidates.count else {
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: client, recordLearning: false)
            return
        }
        let chosen = candidates[index]
        switch session.select(candidate: chosen, formatter: SharedRuntime.shared.formatter) {
        case .partialLocked:
            refreshCandidates(client: client)
        case .committed(let result):
            finalizeCommitResult(result, client: client, recordLearning: true)
        }
    }

    private func commitAllComposition(client: IMKTextInput) {
        let highlighted = (selectedIndex < candidates.count) ? candidates[selectedIndex] : nil
        let fullSpanFallback = candidates.first(where: { !$0.isPartial })
        let result = session.commitAll(
            highlighted: highlighted,
            fullSpanFallback: fullSpanFallback,
            formatter: SharedRuntime.shared.formatter
        )
        finalizeCommitResult(result, client: client, recordLearning: true)
    }

    private func finalizeCommitResult(
        _ result: CompositionCommitResult,
        client: IMKTextInput,
        recordLearning: Bool
    ) {
        let ctx = captureContext(from: client)
        let finalOutput = SharedRuntime.shared.formatter.formatForCommit(
            candidateText: result.text,
            precedingText: ctx.precedingText,
            pendingEnglishAutoSpace: pendingEnglishAutoSpace
        )

        client.insertText(finalOutput, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
        SharedRuntime.shared.contextProvider.appendCommittedText(finalOutput)
        SharedRuntime.shared.recordCommittedWorkspaceText(finalOutput)

        if recordLearning {
            for learned in result.learnedSelections {
                SharedRuntime.shared.engine.recordSelection(rawCode: learned.rawCode, selectedText: learned.text)
            }
        }

        // Arm smart auto-space when committing a standalone English token so `git` + Space + `status` -> `git status`
        pendingEnglishAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(result.text)
        clearComposition(client: client)
    }

    private func clearComposition(client: IMKTextInput) {
        session.clear()
        candidates = []
        selectedIndex = 0
        isCandidatePanelExpanded = false
        client.setMarkedText(
            "",
            selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
        Task { @MainActor in
            CandidateWindowController.shared.hide()
        }
    }

    @MainActor
    private func renderCandidateWindow(for client: IMKTextInput) {
        var lineRect = NSRect.zero
        client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
        CandidateWindowController.shared.show(
            candidates: candidates,
            selectedIndex: selectedIndex,
            isExpanded: isCandidatePanelExpanded,
            near: lineRect,
            onSelect: { [weak self] clickedIndex in
                self?.selectCandidate(at: clickedIndex, client: client)
            },
            onToggleExpand: { [weak self] in
                guard let self, self.candidates.count > CandidateWindowController.pageSize else { return }
                self.isCandidatePanelExpanded.toggle()
                if !self.isCandidatePanelExpanded {
                    self.selectedIndex = min(self.selectedIndex, CandidateWindowController.pageSize - 1)
                }
                self.updateMarkedText(client: client)
                self.renderCandidateWindow(for: client)
            }
        )
    }

    private func captureContext(from client: IMKTextInput) -> TypingContext {
        let base = SharedRuntime.shared.contextProvider.captureContext {
            let sel = client.selectedRange()
            guard sel.location != NSNotFound, sel.location > 0 else { return nil }
            let length = min(64, sel.location)
            let range = NSRange(location: sel.location - length, length: length)
            return client.attributedSubstring(from: range)?.string
        }
        return base.withWorkspaceTier2(SharedRuntime.shared.currentWorkspaceTier2Tokens())
    }
}
