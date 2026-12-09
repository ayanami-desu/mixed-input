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
    internal struct FeedbackRecord {
        let rawCode: String
        let chosenText: String
        let skippedTopTexts: [String]
    }

    internal struct LearnedCommitState {
        let records: [FeedbackRecord]
        let precedingText: String
        let appPrior: AppLanguagePrior
        let committedLength: Int
        var deletedChars: Int
        let timestamp: TimeInterval
    }

    internal var session = CompositionSession()
    internal var normalPanel = CandidatePresentationState()
    internal var revisionPanel = CandidatePresentationState()
    internal var pendingEnglishAutoSpace: Bool = false
    internal var quoteState = PairedQuoteState()
    internal var punctuationFlipState = PunctuationFlipState()
    internal var inlineRevision = InlineRevisionState()
    internal var pendingPartialSkippedFeedback: [String: [String]] = [:]
    private var shiftTapDetector = ShiftTapDetector()
    internal var lastLearnedCommit: LearnedCommitState?
    internal var recentUndoneCommit: (rawCode: String, text: String, timestamp: TimeInterval)?
    internal var lastCommitTop5: [String] = []
    internal var lastCommitChosenRank: Int = 0
    /// Cached base context & anchor cursor rect for the active composition session so keystrokes 2..N
    /// skip cross-process IMK/Accessibility IPC round-trips completely.
    internal var sessionBaseContext: TypingContext?
    internal var sessionCursorRect: NSRect?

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
            punctuationFlipState.reset()
            if session.isComposing {
                clearComposition(client: textClient)
            }
            return false
        }

        let hasShift = event.modifierFlags.contains(.shift)
        let hasControl = event.modifierFlags.contains(.control)
        let hasOption = event.modifierFlags.contains(.option)
        let hasCommand = event.modifierFlags.contains(.command)
        let hasCommandOrOption = hasCommand || hasOption

        if inlineRevision.isActive {
            return handleInlineRevisionKey(event, client: textClient)
        }

        // Option + ← enters inline segment revision for multi-segment candidates.
        if session.isComposing,
           event.keyCode == 123,
           hasOption,
           !hasCommand,
           !hasControl,
           let targetCandidate = normalPanel.activeCandidate,
           targetCandidate.segments.count >= 2 {
            let lockedPrefix = session.lockedText(formatter: SharedRuntime.shared.formatter)
            if inlineRevision.enterRevision(
                candidate: targetCandidate,
                lockedPrefix: lockedPrefix,
                initialFocusIndex: targetCandidate.segments.count - 1
            ) {
                punctuationFlipState.reset()
                lastLearnedCommit = nil
                refreshRevisionCandidates(client: textClient)
                return true
            }
        }

        let chars = event.characters ?? ""
        let charsIgnoringMods = event.charactersIgnoringModifiers ?? ""
        let allowControlDelete = session.isComposing && event.keyCode == 51 && hasControl && !hasCommandOrOption
        let allowOptionDigit = session.isComposing
            && hasOption
            && !hasCommand
            && !hasControl
            && !hasShift
            && CompositionKeyRouter.literalDigit(
                keyCode: event.keyCode,
                charactersIgnoringModifiers: charsIgnoringMods
            ) != nil
        let hasBlockedMods = hasCommand
            || (hasOption && !allowOptionDigit)
            || (hasControl && !allowControlDelete)
        let pageSize = CandidateWindowController.pageSize

        let topCandidateIsEnglish = normalPanel.candidates.first.map {
            !$0.text.contains(where: MixedTextFormatter.isCJK)
        } ?? false
        let tailSegment = normalPanel.candidates.first?.segments.last
        let tailSegmentIsEnglish = tailSegment?.isEnglish ?? false
        let charBeforeCursor = session.charBeforeCursor
        let tailCharIsTechOrDigit = charBeforeCursor.map {
            $0.isNumber || $0 == "-" || $0 == "." || $0 == "_" || $0 == ":"
        } ?? false
        let hasEnglishTailInTop3 = normalPanel.candidates.prefix(3).contains {
            guard let lastSeg = $0.segments.last else { return false }
            return lastSeg.isEnglish && lastSeg.rawSlice.count >= 2
        }
        let allowHyphenInToken = session.isComposing
            && !normalPanel.isExpanded
            && normalPanel.selectedIndex < pageSize
            && charBeforeCursor != nil
            && charBeforeCursor != "-"
            && (topCandidateIsEnglish || tailSegmentIsEnglish || tailCharIsTechOrDigit || hasEnglishTailInTop3)

        let action = CompositionKeyRouter.route(
            keyCode: event.keyCode,
            characters: chars,
            hasCommandControlOption: hasBlockedMods,
            isComposing: session.isComposing,
            rawBufferLastChar: charBeforeCursor,
            candidateCount: normalPanel.candidates.count,
            selectedIndex: normalPanel.selectedIndex,
            pageSize: pageSize,
            inputMode: currentMode,
            isCapsLockOn: event.modifierFlags.contains(.capsLock),
            isExpanded: normalPanel.isExpanded,
            hasShift: hasShift,
            hasControl: hasControl,
            hasOption: hasOption,
            charactersIgnoringModifiers: charsIgnoringMods,
            allowHyphenInToken: allowHyphenInToken
        )

        switch action {
        case .passThrough:
            punctuationFlipState.reset()
            if event.keyCode == 51 {
                pendingEnglishAutoSpace = false
                handlePostCommitBackspaceUndo()
            } else if event.keyCode == 49 {
                pendingEnglishAutoSpace = false
                lastLearnedCommit = nil
            } else if event.keyCode == 36 {
                pendingEnglishAutoSpace = false
                lastLearnedCommit = nil
                quoteState.reset()
                SharedRuntime.shared.contextProvider.clearSessionBuffer()
            } else {
                lastLearnedCommit = nil
            }
            return false

        case .deleteHighlightedCandidate:
            punctuationFlipState.reset()
            forgetHighlightedCandidate(client: textClient)
            return true

        case .backspace:
            punctuationFlipState.reset()
            pendingEnglishAutoSpace = false
            lastLearnedCommit = nil
            let unlockedSegment = (session.cursorOffset == 0) ? session.lockedSegments.last : nil
            if session.backspace() {
                if let unlockedSegment {
                    pendingPartialSkippedFeedback.removeValue(
                        forKey: feedbackKey(rawCode: unlockedSegment.rawCode, text: unlockedSegment.text)
                    )
                }
                refreshCandidates(client: textClient)
            }
            return true

        case .forwardDelete:
            punctuationFlipState.reset()
            pendingEnglishAutoSpace = false
            lastLearnedCommit = nil
            if session.forwardDelete() {
                refreshCandidates(client: textClient)
            }
            return true

        case .moveCursorLeft:
            punctuationFlipState.reset()
            if session.moveCursorLeft() {
                updateMarkedText(client: textClient)
            }
            return true

        case .moveCursorRight:
            punctuationFlipState.reset()
            if session.moveCursorRight() {
                updateMarkedText(client: textClient)
            }
            return true

        case .clearComposition:
            punctuationFlipState.reset()
            clearComposition(client: textClient)
            return true

        case .commitSelected:
            punctuationFlipState.reset()
            selectCandidate(at: normalPanel.selectedIndex, client: textClient)
            return true

        case .commitRawBuffer:
            punctuationFlipState.reset()
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: textClient, recordLearning: false)
            return true

        case .moveSelection(let newIndex):
            punctuationFlipState.reset()
            if normalPanel.applyMove(to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: false)
            }
            return true

        case .paginate(let newIndex):
            punctuationFlipState.reset()
            if normalPanel.applyPaginate(to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: false)
            }
            return true

        case .setExpanded(let expanded, let newIndex):
            punctuationFlipState.reset()
            if normalPanel.applySetExpanded(expanded, to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: false)
            }
            return true

        case .selectCandidate(let index):
            punctuationFlipState.reset()
            selectCandidate(at: index, client: textClient)
            return true

        case .appendRawChar(let ch):
            punctuationFlipState.reset()
            lastLearnedCommit = nil
            session.append(ch)
            refreshCandidates(client: textClient)
            return true

        case .handlePunctuation(let ch):
            lastLearnedCommit = nil
            let wasComposing = session.isComposing
            if wasComposing {
                commitAllComposition(client: textClient)
                punctuationFlipState.reset()
            }
            pendingEnglishAutoSpace = false

            if SharedRuntime.shared.settings.enablePunctuationTapFlip,
               !wasComposing,
               let flip = punctuationFlipState.tryFlip(key: ch, now: event.timestamp) {
                let sel = textClient.selectedRange()
                if sel.location != NSNotFound, sel.length == 0, sel.location >= flip.deleteCount {
                    let replaceRange = NSRange(location: sel.location - flip.deleteCount, length: flip.deleteCount)
                    textClient.insertText(flip.replacement, replacementRange: replaceRange)
                    SharedRuntime.shared.contextProvider.appendCommittedText(flip.replacement)
                    if SharedRuntime.shared.settings.enableFrictionLogging {
                        let flipCtx = captureContext(from: textClient)
                        SharedRuntime.shared.frictionLogger.log(
                            type: .punctuationFlip,
                            context: flipCtx,
                            rawCode: String(ch),
                            chosenText: flip.replacement
                        )
                    }
                    return true
                }
            }

            let updatedCtx = captureContext(from: textClient)
            let punct = SharedRuntime.shared.formatter.formatPunctuation(
                ch,
                precedingText: updatedCtx.precedingText,
                quoteState: &quoteState,
                appPrior: updatedCtx.appPrior
            )
            textClient.insertText(punct, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
            SharedRuntime.shared.contextProvider.appendCommittedText(punct)
            if SharedRuntime.shared.settings.enablePunctuationTapFlip {
                punctuationFlipState.record(key: ch, emitted: punct, timestamp: event.timestamp)
            } else {
                punctuationFlipState.reset()
            }
            return true
        }
    }

    override func commitComposition(_ sender: Any!) {
        shiftTapDetector.reset()
        punctuationFlipState.reset()
        if inlineRevision.isActive, let textClient = sender as? IMKTextInput {
            commitInlineRevision(client: textClient)
            pendingEnglishAutoSpace = false
            return
        }
        guard session.isComposing, let textClient = sender as? IMKTextInput else {
            inlineRevision.exitRevision()
            revisionPanel.reset()
            pendingEnglishAutoSpace = false
            return
        }
        commitAllComposition(client: textClient)
        pendingEnglishAutoSpace = false
    }

    override func activateServer(_ sender: Any!) {
        super.activateServer(sender)
        sessionBaseContext = nil
        sessionCursorRect = nil
        shiftTapDetector.reset()
        punctuationFlipState.reset()
        SharedRuntime.shared.refreshWorkspaceAsync()
    }

    override func deactivateServer(_ sender: Any!) {
        session.clear()
        sessionBaseContext = nil
        sessionCursorRect = nil
        normalPanel.reset()
        inlineRevision.exitRevision()
        revisionPanel.reset()
        pendingPartialSkippedFeedback.removeAll()
        pendingEnglishAutoSpace = false
        lastLearnedCommit = nil
        quoteState.reset()
        punctuationFlipState.reset()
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

    @objc private func togglePunctuationTapFlip(_ sender: Any?) {
        SharedRuntime.shared.settings.enablePunctuationTapFlip.toggle()
        punctuationFlipState.reset()
    }

    @objc private func toggleFuzzyTyping(_ sender: Any?) {
        SharedRuntime.shared.settings.enableFuzzyTyping.toggle()
        SharedRuntime.shared.rebuildEngine()
    }

    @objc private func openUserStats(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "stats")
    }

    @objc private func openCustomHotwords(_ sender: Any?) {
        SharedRuntime.shared.openManagerApp(tab: "hotwords")
    }

    @objc private func toggleFrictionLogging(_ sender: Any?) {
        SharedRuntime.shared.settings.enableFrictionLogging.toggle()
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
        punctuationFlipState.reset()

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
}
