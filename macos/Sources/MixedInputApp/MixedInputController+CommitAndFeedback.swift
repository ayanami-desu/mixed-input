import AppKit
import InputMethodKit
import MixedCore

extension MixedInputController {
    func refreshCandidates(client: IMKTextInput) {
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
        normalPanel.set(decoded)
        presentActivePanel(client: client, isRevision: false, hideModeIndicator: true)
    }

    func updateMarkedText(client: IMKTextInput) {
        let activeCandidate = normalPanel.activeCandidate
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
        }

        client.setMarkedText(
            attr,
            selectionRange: NSRange(location: caretLoc, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: NSNotFound)
        )
    }

    func selectCandidate(at index: Int, client: IMKTextInput) {
        guard index < normalPanel.candidates.count else {
            let result = session.commitRawAll(formatter: SharedRuntime.shared.formatter)
            finalizeCommitResult(result, client: client, recordLearning: false)
            return
        }
        let chosen = normalPanel.candidates[index]
        let skippedTopTexts = skippedSameSpanTexts(before: index, consumedCodeLength: chosen.consumedCodeLength)
        let consumedLen = max(1, min(chosen.consumedCodeLength, session.remainingRawCode.count))
        let stepRawCode = String(session.remainingRawCode.prefix(consumedLen)).lowercased()
        lastCommitTop5 = Array(normalPanel.candidates.prefix(5).map(\.text))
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

    func commitAllComposition(client: IMKTextInput) {
        let highlighted = normalPanel.activeCandidate
        let fullSpanFallback = normalPanel.candidates.first(where: { !$0.isPartial })
        let usedHighlighted = highlighted != nil && !(highlighted?.isPartial ?? true)
        let skippedTopTexts = (usedHighlighted && normalPanel.selectedIndex > 0)
            ? highlighted.map { skippedSameSpanTexts(before: normalPanel.selectedIndex, consumedCodeLength: $0.consumedCodeLength) } ?? []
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

    func finalizeCommitResult(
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
    func handlePostCommitBackspaceUndo() {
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

    func presentActivePanel(
        client: IMKTextInput,
        isRevision: Bool,
        hideModeIndicator: Bool = false
    ) {
        if isRevision {
            updateRevisionMarkedText(client: client)
        } else {
            updateMarkedText(client: client)
        }
        runOnMainActor {
            if hideModeIndicator {
                ModeIndicatorWindowController.shared.hide()
            }
            self.renderCandidateWindow(for: client, isRevision: isRevision)
        }
    }

    private func skippedSameSpanTexts(before index: Int, consumedCodeLength: Int) -> [String] {
        guard index > 0 else { return [] }
        return Array(
            normalPanel.candidates.prefix(index)
                .filter { $0.consumedCodeLength == consumedCodeLength }
                .prefix(2)
                .map(\.text)
        )
    }

    func feedbackKey(rawCode: String, text: String) -> String {
        "\(rawCode.lowercased())\u{0}\(text)"
    }

    func joinWithSpacing(_ left: String, _ right: String) -> String {
        if left.isEmpty { return right }
        if right.isEmpty { return left }
        return needsSegmentBoundarySpace(left, right) ? (left + " " + right) : (left + right)
    }

    func needsSegmentBoundarySpace(_ left: String, _ right: String) -> Bool {
        guard let l = left.last, let r = right.first else { return false }
        if MixedTextFormatter.isASCIIAlphaNum(l) && MixedTextFormatter.isASCIIAlphaNum(r) {
            return true
        }
        guard SharedRuntime.shared.settings.enablePanguSpacing else { return false }
        return (MixedTextFormatter.isCJK(l) && MixedTextFormatter.isASCIIAlphaNum(r))
            || (MixedTextFormatter.isASCIIAlphaNum(l) && MixedTextFormatter.isCJK(r))
    }

    func forgetHighlightedCandidate(client: IMKTextInput) {
        guard session.isComposing, let chosen = normalPanel.activeCandidate else { return }
        let consumedLen = min(max(chosen.consumedCodeLength, 1), session.remainingRawCode.count)
        let rawSlice = String(session.remainingRawCode.prefix(consumedLen))
        if SharedRuntime.shared.settings.enableFrictionLogging {
            let ctx = captureContext(from: client)
            SharedRuntime.shared.frictionLogger.log(
                type: .forgetCandidate,
                context: ctx,
                rawCode: rawSlice,
                topCandidates: Array(normalPanel.candidates.prefix(5).map(\.text)),
                chosenText: chosen.text,
                chosenRank: normalPanel.selectedIndex
            )
        }
        SharedRuntime.shared.engine.forgetSelection(rawCode: rawSlice, selectedText: chosen.text)
        refreshCandidates(client: client)
    }

    func clearComposition(client: IMKTextInput) {
        session.clear()
        sessionBaseContext = nil
        sessionCursorRect = nil
        normalPanel.reset()
        inlineRevision.exitRevision()
        revisionPanel.reset()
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
    private func renderCandidateWindow(for client: IMKTextInput, isRevision: Bool) {
        var lineRect = sessionCursorRect ?? NSRect.zero
        if lineRect == NSRect.zero {
            client.attributes(forCharacterIndex: 0, lineHeightRectangle: &lineRect)
            if lineRect != NSRect.zero {
                sessionCursorRect = lineRect
            }
        }
        let panel = isRevision ? revisionPanel : normalPanel
        CandidateWindowController.shared.show(
            candidates: panel.candidates,
            selectedIndex: panel.selectedIndex,
            isExpanded: panel.isExpanded,
            near: lineRect,
            onSelect: { [weak self] clickedIndex in
                if isRevision {
                    self?.selectRevisionCandidate(at: clickedIndex, client: client)
                } else {
                    self?.selectCandidate(at: clickedIndex, client: client)
                }
            },
            onToggleExpand: { [weak self] in
                guard let self else { return }
                let pageSize = CandidateWindowController.pageSize
                let toggled = isRevision
                    ? self.revisionPanel.toggleExpanded(pageSize: pageSize)
                    : self.normalPanel.toggleExpanded(pageSize: pageSize)
                guard toggled else { return }
                self.presentActivePanel(client: client, isRevision: isRevision)
            }
        )
    }

    func captureContext(from client: IMKTextInput) -> TypingContext {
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
