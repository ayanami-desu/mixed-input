import AppKit
import InputMethodKit
import MixedCore

extension MixedInputController {
    // MARK: - Inline Segment Revision

    func handleInlineRevisionKey(_ event: NSEvent, client textClient: IMKTextInput) -> Bool {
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
            revisionPanel.reset()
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
            if let chosen = revisionPanel.activeCandidate,
               chosen.text != inlineRevision.focusedSegment?.text {
                inlineRevision.replaceFocusedSegment(with: chosen)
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
            candidateCount: revisionPanel.candidates.count,
            selectedIndex: revisionPanel.selectedIndex,
            pageSize: pageSize,
            inputMode: .chineseMixed,
            isCapsLockOn: event.modifierFlags.contains(.capsLock),
            isExpanded: revisionPanel.isExpanded,
            hasShift: hasShift,
            hasControl: false
        )

        switch action {
        case .moveSelection(let newIndex):
            if revisionPanel.applyMove(to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: true)
            }
            return true

        case .paginate(let newIndex):
            if revisionPanel.applyPaginate(to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: true)
            }
            return true

        case .setExpanded(let expanded, let newIndex):
            if revisionPanel.applySetExpanded(expanded, to: newIndex, pageSize: pageSize) {
                presentActivePanel(client: textClient, isRevision: true)
            }
            return true

        case .selectCandidate(let index):
            selectRevisionCandidate(at: index, client: textClient)
            return true

        case .appendRawChar(let ch):
            inlineRevision.exitRevision()
            revisionPanel.reset()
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

    func refreshRevisionCandidates(client: IMKTextInput) {
        guard inlineRevision.isActive, let rawSlice = inlineRevision.focusedRawSlice else {
            inlineRevision.exitRevision()
            revisionPanel.reset()
            refreshCandidates(client: client)
            return
        }

        let baseCtx = sessionBaseContext ?? captureContext(from: client)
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
        let initialIdx = inlineRevision.focusedSegment.flatMap { seg in
            decoded.firstIndex(where: { $0.text == seg.text })
        } ?? 0
        revisionPanel.set(decoded, selectedIndex: initialIdx)
        presentActivePanel(client: client, isRevision: true, hideModeIndicator: true)
    }

    func selectRevisionCandidate(at index: Int, client: IMKTextInput) {
        guard inlineRevision.isActive, index < revisionPanel.candidates.count else { return }
        inlineRevision.replaceFocusedSegment(with: revisionPanel.candidates[index])
        refreshRevisionCandidates(client: client)
    }

    func commitInlineRevision(client: IMKTextInput) {
        let result = inlineRevision.finalize(formatter: SharedRuntime.shared.formatter)
        revisionPanel.reset()
        finalizeCommitResult(result, client: client, recordLearning: true)
    }

    func updateRevisionMarkedText(client: IMKTextInput) {
        let formatter = SharedRuntime.shared.formatter
        let lockedPrefix = inlineRevision.lockedPrefix
        let segPrefix = inlineRevision.prefixText(formatter: formatter)
        var prefix = joinWithSpacing(lockedPrefix, segPrefix)
        let focused = (revisionPanel.activeCandidate?.text ?? inlineRevision.focusedSegment?.text) ?? ""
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
}
