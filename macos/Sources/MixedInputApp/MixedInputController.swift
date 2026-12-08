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
    private struct FeedbackRecord {
        let rawCode: String
        let chosenText: String
        let skippedTopTexts: [String]
    }

    private struct LearnedCommitState {
        let records: [FeedbackRecord]
        let precedingText: String
        let appPrior: AppLanguagePrior
        let committedLength: Int
        var deletedChars: Int
        let timestamp: TimeInterval
    }

    private var session = CompositionSession()
    private var candidates: [Candidate] = []
    private var selectedIndex: Int = 0
    private var isCandidatePanelExpanded: Bool = false
    private var pendingEnglishAutoSpace: Bool = false
    private var quoteState = PairedQuoteState()
    private var punctuationFlipState = PunctuationFlipState()
    private var inlineRevision = InlineRevisionState()
    private var revisionCandidates: [Candidate] = []
    private var revisionSelectedIndex: Int = 0
    private var isRevisionPanelExpanded: Bool = false
    private var pendingPartialSkippedFeedback: [String: [String]] = [:]
    private var shiftTapDetector = ShiftTapDetector()
    private var lastLearnedCommit: LearnedCommitState?
    private var recentUndoneCommit: (rawCode: String, text: String, timestamp: TimeInterval)?
    private var lastCommitTop5: [String] = []
    private var lastCommitChosenRank: Int = 0
    /// Cached base context & anchor cursor rect for the active composition session so keystrokes 2..N
    /// skip cross-process IMK/Accessibility IPC round-trips completely.
    private var sessionBaseContext: TypingContext?
    private var sessionCursorRect: NSRect?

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
           selectedIndex < candidates.count,
           candidates[selectedIndex].segments.count >= 2 {
            let targetCandidate = candidates[selectedIndex]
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

        let topCandidateIsEnglish = candidates.first.map {
            !$0.text.contains(where: MixedTextFormatter.isCJK)
        } ?? false
        let tailSegment = candidates.first?.segments.last
        let tailSegmentIsEnglish = tailSegment?.isEnglish ?? false
        let charBeforeCursor = session.charBeforeCursor
        let tailCharIsTechOrDigit = charBeforeCursor.map {
            $0.isNumber || $0 == "-" || $0 == "." || $0 == "_" || $0 == ":"
        } ?? false
        let hasEnglishTailInTop3 = candidates.prefix(3).contains {
            guard let lastSeg = $0.segments.last else { return false }
            return lastSeg.isEnglish && lastSeg.rawSlice.count >= 2
        }
        let allowHyphenInToken = session.isComposing
            && !isCandidatePanelExpanded
            && selectedIndex < pageSize
            && charBeforeCursor != nil
            && charBeforeCursor != "-"
            && (topCandidateIsEnglish || tailSegmentIsEnglish || tailCharIsTechOrDigit || hasEnglishTailInTop3)

        let action = CompositionKeyRouter.route(
            keyCode: event.keyCode,
            characters: chars,
            hasCommandControlOption: hasBlockedMods,
            isComposing: session.isComposing,
            rawBufferLastChar: charBeforeCursor,
            candidateCount: candidates.count,
            selectedIndex: selectedIndex,
            pageSize: pageSize,
            inputMode: currentMode,
            isCapsLockOn: event.modifierFlags.contains(.capsLock),
            isExpanded: isCandidatePanelExpanded,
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
            selectCandidate(at: selectedIndex, client: textClient)
            return true

        case .commitRawBuffer:
            punctuationFlipState.reset()
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: textClient, recordLearning: false)
            return true

        case .moveSelection(let newIndex):
            punctuationFlipState.reset()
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
                runOnMainActor { self.renderCandidateWindow(for: textClient) }
            }
            return true

        case .paginate(let newIndex):
            punctuationFlipState.reset()
            let shouldExpand = (newIndex >= pageSize && candidates.count > pageSize)
            if newIndex != selectedIndex || shouldExpand != isCandidatePanelExpanded {
                selectedIndex = newIndex
                isCandidatePanelExpanded = shouldExpand
                updateMarkedText(client: textClient)
                runOnMainActor { self.renderCandidateWindow(for: textClient) }
            }
            return true

        case .setExpanded(let expanded, let newIndex):
            punctuationFlipState.reset()
            let effectiveExpanded = expanded && candidates.count > pageSize
            if effectiveExpanded != isCandidatePanelExpanded || newIndex != selectedIndex {
                isCandidatePanelExpanded = effectiveExpanded
                selectedIndex = newIndex
                updateMarkedText(client: textClient)
                runOnMainActor { self.renderCandidateWindow(for: textClient) }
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
            revisionCandidates = []
            revisionSelectedIndex = 0
            isRevisionPanelExpanded = false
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
        candidates = []
        selectedIndex = 0
        isCandidatePanelExpanded = false
        inlineRevision.exitRevision()
        revisionCandidates = []
        revisionSelectedIndex = 0
        isRevisionPanelExpanded = false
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

        let ghostItem = NSMenuItem(title: "行内补全预览", action: #selector(toggleGhostPreview(_:)), keyEquivalent: "")
        ghostItem.state = settings.enableGhostPreview ? .on : .off
        ghostItem.target = self
        menu.addItem(ghostItem)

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

    @objc private func toggleGhostPreview(_ sender: Any?) {
        SharedRuntime.shared.settings.enableGhostPreview.toggle()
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

    private func refreshCandidates(client: IMKTextInput) {
        if !session.isComposing {
            clearComposition(client: client)
            return
        }

        let lockedPrefix = session.lockedText(formatter: SharedRuntime.shared.formatter)
        let baseCtx: TypingContext
        if let cached = sessionBaseContext {
            baseCtx = cached
        } else {
            let captured = captureContext(from: client)
            sessionBaseContext = captured
            baseCtx = captured
        }
        let ctx = baseCtx.appendingPrecedingText(lockedPrefix)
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
        runOnMainActor {
            ModeIndicatorWindowController.shared.hide()
            self.renderCandidateWindow(for: client)
        }
    }

    private func updateMarkedText(client: IMKTextInput) {
        let activeCandidate = (selectedIndex < candidates.count) ? candidates[selectedIndex] : nil
        let lockedPrefix = session.lockedText(formatter: SharedRuntime.shared.formatter)
        let preedit = PreeditFormatter.formatWithCursor(
            lockedPrefix: lockedPrefix,
            remainingRawCode: session.remainingRawCode,
            cursorOffset: session.cursorOffset,
            candidate: activeCandidate
        )

        // Build an explicit NSAttributedString with `markedClauseSegment` instead of passing a bare String.
        // Passing a bare String makes IMK/Chromium wrap the entire preedit in a solid blue highlight that
        // hides the mid-string caret; clause-styled attributes preserve the native caret AND visually split
        // the active left half (thick underline) from the trailing right half (thin underline).
        let isEditingMidString = session.cursorOffset < session.remainingRawCode.count
        let nsText = preedit.text as NSString
        let totalLen = nsText.length
        let caretLoc = min(max(0, preedit.utf16CursorLocation), totalLen)
        let attr = NSMutableAttributedString(string: preedit.text)

        if isEditingMidString {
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
            if SharedRuntime.shared.settings.enableGhostPreview,
               let ghost = GhostPreviewGenerator.generate(
                   remainingRawCode: session.remainingRawCode,
                   topCandidate: activeCandidate
               ) {
                attr.append(
                    NSAttributedString(
                        string: ghost.displaySuffix,
                        attributes: [
                            .foregroundColor: NSColor.tertiaryLabelColor,
                            .markedClauseSegment: 2,
                        ]
                    )
                )
            }
        }

        client.setMarkedText(
            attr,
            selectionRange: NSRange(location: caretLoc, length: 0),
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
        let skippedTopTexts = skippedSameSpanTexts(before: index, consumedCodeLength: chosen.consumedCodeLength)
        let consumedLen = max(1, min(chosen.consumedCodeLength, session.remainingRawCode.count))
        let stepRawCode = String(session.remainingRawCode.prefix(consumedLen)).lowercased()
        lastCommitTop5 = Array(candidates.prefix(5).map(\.text))
        lastCommitChosenRank = index

        switch session.select(candidate: chosen, formatter: SharedRuntime.shared.formatter) {
        case .partialLocked:
            if !skippedTopTexts.isEmpty {
                pendingPartialSkippedFeedback[feedbackKey(rawCode: stepRawCode, text: chosen.text)] = skippedTopTexts
            }
            refreshCandidates(client: client)
        case .committed(let result):
            finalizeCommitResult(
                result,
                client: client,
                recordLearning: true,
                finalStepSkipped: skippedTopTexts,
                finalStepRawCode: stepRawCode,
                finalStepText: chosen.text
            )
        }
    }

    private func commitAllComposition(client: IMKTextInput) {
        let highlighted = (selectedIndex < candidates.count) ? candidates[selectedIndex] : nil
        let fullSpanFallback = candidates.first(where: { !$0.isPartial })
        let usedHighlighted = highlighted != nil && !(highlighted?.isPartial ?? true)
        let skippedTopTexts = (usedHighlighted && selectedIndex > 0)
            ? highlighted.map { skippedSameSpanTexts(before: selectedIndex, consumedCodeLength: $0.consumedCodeLength) } ?? []
            : []
        let stepRawCode = session.remainingRawCode.lowercased()
        let stepText = usedHighlighted ? (highlighted?.text ?? "") : (fullSpanFallback?.text ?? "")

        let result = session.commitAll(
            highlighted: highlighted,
            fullSpanFallback: fullSpanFallback,
            formatter: SharedRuntime.shared.formatter
        )
        finalizeCommitResult(
            result,
            client: client,
            recordLearning: true,
            finalStepSkipped: skippedTopTexts,
            finalStepRawCode: stepRawCode,
            finalStepText: stepText
        )
    }

    private func finalizeCommitResult(
        _ result: CompositionCommitResult,
        client: IMKTextInput,
        recordLearning: Bool,
        finalStepSkipped: [String] = [],
        finalStepRawCode: String = "",
        finalStepText: String = ""
    ) {
        let ctx = sessionBaseContext ?? captureContext(from: client)
        let finalOutput = SharedRuntime.shared.formatter.formatForCommit(
            candidateText: result.text,
            precedingText: ctx.precedingText,
            pendingEnglishAutoSpace: pendingEnglishAutoSpace
        )

        client.insertText(finalOutput, replacementRange: NSRange(location: NSNotFound, length: NSNotFound))
        SharedRuntime.shared.contextProvider.appendCommittedText(finalOutput)
        SharedRuntime.shared.recordCommittedWorkspaceText(finalOutput)

        if recordLearning && !result.learnedSelections.isEmpty {
            var feedbackRecords: [FeedbackRecord] = []
            feedbackRecords.reserveCapacity(result.learnedSelections.count)

            for (idx, learned) in result.learnedSelections.enumerated() {
                let key = feedbackKey(rawCode: learned.rawCode, text: learned.text)
                var skipped = pendingPartialSkippedFeedback[key] ?? []
                let canApplyFinalStepSkipped = (!result.wasIncremental && idx == 0)
                    || (learned.rawCode == finalStepRawCode && learned.text == finalStepText)
                if skipped.isEmpty,
                   !finalStepSkipped.isEmpty,
                   canApplyFinalStepSkipped {
                    skipped = finalStepSkipped
                }
                SharedRuntime.shared.engine.recordSelectionWithFeedback(
                    rawCode: learned.rawCode,
                    chosenText: learned.text,
                    skippedTopTexts: skipped,
                    precedingText: ctx.precedingText,
                    appPrior: ctx.appPrior
                )
                feedbackRecords.append(
                    FeedbackRecord(rawCode: learned.rawCode, chosenText: learned.text, skippedTopTexts: skipped)
                )
            }

            lastLearnedCommit = LearnedCommitState(
                records: feedbackRecords,
                precedingText: ctx.precedingText,
                appPrior: ctx.appPrior,
                committedLength: max(result.text.count, 1),
                deletedChars: 0,
                timestamp: Date().timeIntervalSinceReferenceDate
            )

            if SharedRuntime.shared.settings.enableFrictionLogging,
               let primary = result.learnedSelections.first {
                let nowTs = Date().timeIntervalSinceReferenceDate
                if let undone = recentUndoneCommit, nowTs - undone.timestamp <= 8.0 {
                    SharedRuntime.shared.frictionLogger.log(
                        type: .backspaceRetype,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: lastCommitChosenRank,
                        wrongRawCode: undone.rawCode,
                        wrongText: undone.text
                    )
                    recentUndoneCommit = nil
                } else if result.wasIncremental {
                    SharedRuntime.shared.frictionLogger.log(
                        type: .multiStepCompose,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: lastCommitChosenRank
                    )
                } else if lastCommitChosenRank > 0 {
                    SharedRuntime.shared.frictionLogger.log(
                        type: .nonTop1Select,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: lastCommitChosenRank
                    )
                }
            }
        } else {
            lastLearnedCommit = nil
        }

        // Arm smart auto-space when committing a standalone English token so `git` + Space + `status` -> `git status`
        pendingEnglishAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(result.text)
        clearComposition(client: client)
    }

    /// If the user immediately backspaces away a just-committed word within 4 seconds,
    /// undo that learning increment so accidental Space commits don't pollute `user_freq` or `user_context_margin`.
    private func handlePostCommitBackspaceUndo() {
        guard var pending = lastLearnedCommit else { return }
        let now = Date().timeIntervalSinceReferenceDate
        guard now - pending.timestamp <= 4.0 else {
            lastLearnedCommit = nil
            return
        }
        pending.deletedChars += 1
        if pending.deletedChars >= pending.committedLength {
            for record in pending.records {
                SharedRuntime.shared.engine.revertSelectionWithFeedback(
                    rawCode: record.rawCode,
                    chosenText: record.chosenText,
                    skippedTopTexts: record.skippedTopTexts,
                    precedingText: pending.precedingText,
                    appPrior: pending.appPrior
                )
            }
            if let first = pending.records.first {
                recentUndoneCommit = (rawCode: first.rawCode, text: first.chosenText, timestamp: now)
            }
            lastLearnedCommit = nil
        } else {
            lastLearnedCommit = pending
        }
    }

    // MARK: - Inline Segment Revision

    private func handleInlineRevisionKey(_ event: NSEvent, client textClient: IMKTextInput) -> Bool {
        let hasCommand = event.modifierFlags.contains(.command)
        let hasControl = event.modifierFlags.contains(.control)
        if hasCommand || hasControl {
            return false
        }

        let hasShift = event.modifierFlags.contains(.shift)
        let pageSize = CandidateWindowController.pageSize
        let chars = event.characters ?? ""

        switch event.keyCode {
        case 53, 51: // Esc or Backspace -> exit revision cleanly back to normal composition
            inlineRevision.exitRevision()
            revisionCandidates = []
            revisionSelectedIndex = 0
            isRevisionPanelExpanded = false
            refreshCandidates(client: textClient)
            return true

        case 123: // Left arrow -> move segment focus left
            if inlineRevision.moveFocusLeft() {
                refreshRevisionCandidates(client: textClient)
            }
            return true

        case 124: // Right arrow -> move segment focus right
            if inlineRevision.moveFocusRight() {
                refreshRevisionCandidates(client: textClient)
            }
            return true

        case 49, 36: // Space or Return -> apply highlighted candidate if changed & finalize revised sentence
            if revisionSelectedIndex < revisionCandidates.count {
                let chosen = revisionCandidates[revisionSelectedIndex]
                if chosen.text != inlineRevision.focusedSegment?.text {
                    inlineRevision.replaceFocusedSegment(with: chosen)
                }
            }
            commitInlineRevision(client: textClient)
            return true

        default:
            break
        }

        let action = CompositionKeyRouter.route(
            keyCode: event.keyCode,
            characters: chars,
            hasCommandControlOption: event.modifierFlags.contains(.option),
            isComposing: true,
            rawBufferLastChar: inlineRevision.focusedRawSlice?.last,
            candidateCount: revisionCandidates.count,
            selectedIndex: revisionSelectedIndex,
            pageSize: pageSize,
            inputMode: .chineseMixed,
            isCapsLockOn: event.modifierFlags.contains(.capsLock),
            isExpanded: isRevisionPanelExpanded,
            hasShift: hasShift,
            hasControl: false
        )

        switch action {
        case .moveSelection(let newIndex):
            let shouldExpand: Bool
            if newIndex >= pageSize && revisionCandidates.count > pageSize {
                shouldExpand = true
            } else if newIndex < pageSize {
                shouldExpand = false
            } else {
                shouldExpand = isRevisionPanelExpanded
            }
            if newIndex != revisionSelectedIndex || shouldExpand != isRevisionPanelExpanded {
                revisionSelectedIndex = newIndex
                isRevisionPanelExpanded = shouldExpand
                updateRevisionMarkedText(client: textClient)
                Task { @MainActor in self.renderRevisionCandidateWindow(for: textClient) }
            }
            return true

        case .paginate(let newIndex):
            let shouldExpand = (newIndex >= pageSize && revisionCandidates.count > pageSize)
            if newIndex != revisionSelectedIndex || shouldExpand != isRevisionPanelExpanded {
                revisionSelectedIndex = newIndex
                isRevisionPanelExpanded = shouldExpand
                updateRevisionMarkedText(client: textClient)
                Task { @MainActor in self.renderRevisionCandidateWindow(for: textClient) }
            }
            return true

        case .setExpanded(let expanded, let newIndex):
            let effectiveExpanded = expanded && revisionCandidates.count > pageSize
            if effectiveExpanded != isRevisionPanelExpanded || newIndex != revisionSelectedIndex {
                isRevisionPanelExpanded = effectiveExpanded
                revisionSelectedIndex = newIndex
                updateRevisionMarkedText(client: textClient)
                Task { @MainActor in self.renderRevisionCandidateWindow(for: textClient) }
            }
            return true

        case .selectCandidate(let index):
            selectRevisionCandidate(at: index, client: textClient)
            return true

        case .appendRawChar(let ch):
            inlineRevision.exitRevision()
            revisionCandidates = []
            revisionSelectedIndex = 0
            isRevisionPanelExpanded = false
            session.append(ch)
            refreshCandidates(client: textClient)
            return true

        case .handlePunctuation(let ch):
            commitInlineRevision(client: textClient)
            pendingEnglishAutoSpace = false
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
            }
            return true

        default:
            return true
        }
    }

    private func refreshRevisionCandidates(client: IMKTextInput) {
        guard inlineRevision.isActive, let rawSlice = inlineRevision.focusedRawSlice else {
            inlineRevision.exitRevision()
            revisionCandidates = []
            revisionSelectedIndex = 0
            isRevisionPanelExpanded = false
            refreshCandidates(client: client)
            return
        }

        let baseCtx = captureContext(from: client)
        let revPreceding = inlineRevision.prefixContext(
            basePrecedingText: baseCtx.precedingText,
            formatter: SharedRuntime.shared.formatter
        )
        let revCtx = TypingContext(
            precedingText: revPreceding,
            frontmostBundleID: baseCtx.frontmostBundleID,
            appPrior: baseCtx.appPrior,
            isSecureField: baseCtx.isSecureField,
            workspaceTier2Tokens: baseCtx.workspaceTier2Tokens
        )
        let decoded = SharedRuntime.shared.engine.decode(
            rawCode: rawSlice,
            context: revCtx,
            limit: 63,
            includePrefixes: false
        )
        revisionCandidates = decoded
        if let currentText = inlineRevision.focusedSegment?.text,
           let matchIdx = decoded.firstIndex(where: { $0.text == currentText }) {
            revisionSelectedIndex = matchIdx
        } else {
            revisionSelectedIndex = 0
        }
        isRevisionPanelExpanded = false
        updateRevisionMarkedText(client: client)
        Task { @MainActor in
            ModeIndicatorWindowController.shared.hide()
            self.renderRevisionCandidateWindow(for: client)
        }
    }

    private func selectRevisionCandidate(at index: Int, client: IMKTextInput) {
        guard inlineRevision.isActive, index < revisionCandidates.count else { return }
        let chosen = revisionCandidates[index]
        inlineRevision.replaceFocusedSegment(with: chosen)
        refreshRevisionCandidates(client: client)
    }

    private func commitInlineRevision(client: IMKTextInput) {
        let result = inlineRevision.finalize(formatter: SharedRuntime.shared.formatter)
        revisionCandidates = []
        revisionSelectedIndex = 0
        isRevisionPanelExpanded = false
        finalizeCommitResult(result, client: client, recordLearning: true)
    }

    private func updateRevisionMarkedText(client: IMKTextInput) {
        let formatter = SharedRuntime.shared.formatter
        let lockedPrefix = inlineRevision.lockedPrefix
        let segPrefix = inlineRevision.prefixText(formatter: formatter)
        var prefix = joinWithSpacing(lockedPrefix, segPrefix)
        let focused = (revisionSelectedIndex < revisionCandidates.count
            ? revisionCandidates[revisionSelectedIndex].text
            : inlineRevision.focusedSegment?.text) ?? ""
        var suffix = inlineRevision.suffixText(formatter: formatter)

        if needsSegmentBoundarySpace(prefix, focused) {
            prefix.append(" ")
        }
        if needsSegmentBoundarySpace(focused, suffix) {
            suffix = " " + suffix
        }

        let attr = NSMutableAttributedString(
            string: prefix,
            attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue]
        )
        attr.append(
            NSAttributedString(
                string: focused,
                attributes: [
                    .underlineStyle: NSUnderlineStyle.thick.rawValue,
                    .backgroundColor: NSColor.controlAccentColor.withAlphaComponent(0.18),
                ]
            )
        )
        attr.append(
            NSAttributedString(
                string: suffix,
                attributes: [.underlineStyle: NSUnderlineStyle.single.rawValue]
            )
        )

        let cursorLoc = (prefix as NSString).length + (focused as NSString).length
        client.setMarkedText(
            attr,
            selectionRange: NSRange(location: cursorLoc, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
    }

    @MainActor
    private func renderRevisionCandidateWindow(for client: IMKTextInput) {
        var lineRect = NSRect.zero
        client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
        CandidateWindowController.shared.show(
            candidates: revisionCandidates,
            selectedIndex: revisionSelectedIndex,
            isExpanded: isRevisionPanelExpanded,
            near: lineRect,
            onSelect: { [weak self] clickedIndex in
                self?.selectRevisionCandidate(at: clickedIndex, client: client)
            },
            onToggleExpand: { [weak self] in
                guard let self, self.revisionCandidates.count > CandidateWindowController.pageSize else { return }
                self.isRevisionPanelExpanded.toggle()
                if !self.isRevisionPanelExpanded {
                    self.revisionSelectedIndex = min(self.revisionSelectedIndex, CandidateWindowController.pageSize - 1)
                }
                self.updateRevisionMarkedText(client: client)
                self.renderRevisionCandidateWindow(for: client)
            }
        )
    }

    private func skippedSameSpanTexts(before index: Int, consumedCodeLength: Int) -> [String] {
        guard index > 0 else { return [] }
        return Array(
            candidates.prefix(index)
                .filter { $0.consumedCodeLength == consumedCodeLength }
                .prefix(2)
                .map(\.text)
        )
    }

    private func feedbackKey(rawCode: String, text: String) -> String {
        "\(rawCode.lowercased())\u{0}\(text)"
    }

    private func joinWithSpacing(_ left: String, _ right: String) -> String {
        if left.isEmpty { return right }
        if right.isEmpty { return left }
        return needsSegmentBoundarySpace(left, right) ? (left + " " + right) : (left + right)
    }

    private func needsSegmentBoundarySpace(_ left: String, _ right: String) -> Bool {
        guard let l = left.last, let r = right.first else { return false }
        if MixedTextFormatter.isASCIIAlphaNum(l) && MixedTextFormatter.isASCIIAlphaNum(r) {
            return true
        }
        guard SharedRuntime.shared.settings.enablePanguSpacing else { return false }
        return (MixedTextFormatter.isCJK(l) && MixedTextFormatter.isASCIIAlphaNum(r))
            || (MixedTextFormatter.isASCIIAlphaNum(l) && MixedTextFormatter.isCJK(r))
    }

    private func forgetHighlightedCandidate(client: IMKTextInput) {
        guard session.isComposing, selectedIndex < candidates.count else { return }
        let chosen = candidates[selectedIndex]
        let consumedLen = min(max(chosen.consumedCodeLength, 1), session.remainingRawCode.count)
        let rawSlice = String(session.remainingRawCode.prefix(consumedLen))
        if SharedRuntime.shared.settings.enableFrictionLogging {
            let ctx = captureContext(from: client)
            SharedRuntime.shared.frictionLogger.log(
                type: .forgetCandidate,
                context: ctx,
                rawCode: rawSlice,
                topCandidates: Array(candidates.prefix(5).map(\.text)),
                chosenText: chosen.text,
                chosenRank: selectedIndex
            )
        }
        SharedRuntime.shared.engine.forgetSelection(rawCode: rawSlice, selectedText: chosen.text)
        refreshCandidates(client: client)
    }

    private func clearComposition(client: IMKTextInput) {
        session.clear()
        sessionBaseContext = nil
        sessionCursorRect = nil
        candidates = []
        selectedIndex = 0
        isCandidatePanelExpanded = false
        inlineRevision.exitRevision()
        revisionCandidates = []
        revisionSelectedIndex = 0
        isRevisionPanelExpanded = false
        pendingPartialSkippedFeedback.removeAll()
        client.setMarkedText(
            "",
            selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
        runOnMainActor {
            CandidateWindowController.shared.hide()
        }
    }

    private func runOnMainActor(_ work: @escaping @MainActor () -> Void) {
        if Thread.isMainThread {
            MainActor.assumeIsolated(work)
        } else {
            Task { @MainActor in work() }
        }
    }

    @MainActor
    private func renderCandidateWindow(for client: IMKTextInput) {
        var lineRect = sessionCursorRect ?? NSRect.zero
        if lineRect == NSRect.zero {
            client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            if lineRect != NSRect.zero {
                sessionCursorRect = lineRect
            }
        }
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
