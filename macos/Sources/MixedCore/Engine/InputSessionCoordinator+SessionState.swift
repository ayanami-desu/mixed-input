import Foundation
import os
#if os(macOS)
import Darwin
#endif

extension InputSessionHost {
    // MARK: - Internal Helpers (Caller Holds `lock`)

    func resolveVersionedSessionLocked(
        id: String,
        generation: UInt64,
        sequence: UInt64
    ) -> SessionState? {
        if generation > 0 {
            let currentGen = activeGenerationBySession[id] ?? 0
            if generation < currentGen {
                return nil
            }
            if generation > currentGen {
                activeGenerationBySession[id] = generation
                sessions[id]?.pendingDecodeJob?.markSuperseded()
                sessions.removeValue(forKey: id)
                var fresh = SessionState()
                fresh.generation = generation
                fresh.lastSequence = sequence
                fresh.lastActiveTime = nowProvider()
                return fresh
            }
            var existing = fetchSessionLocked(id: id)
            existing.generation = generation
            if sequence > 0 && sequence <= existing.lastSequence {
                return nil
            }
            if sequence > 0 {
                existing.lastSequence = sequence
            }
            return existing
        }
        return fetchSessionLocked(id: id)
    }

    func fetchSessionLocked(id: String) -> SessionState {
        if var existing = sessions[id] {
            existing.lastActiveTime = nowProvider()
            return existing
        }
        var fresh = SessionState()
        fresh.lastActiveTime = nowProvider()
        return fresh
    }

    func saveSessionLocked(_ state: SessionState, id: String) {
        var updated = state
        updated.lastActiveTime = nowProvider()
        sessions[id] = updated
        if sessions.count > maxSessions {
            // Evict oldest non-composing session first; fall back to absolute oldest if all are composing.
            let candidateToEvict = sessions
                .filter { $0.key != id && !$0.value.session.isComposing }
                .min(by: { $0.value.lastActiveTime < $1.value.lastActiveTime })
                ?? sessions
                    .filter { $0.key != id }
                    .min(by: { $0.value.lastActiveTime < $1.value.lastActiveTime })
            if let victim = candidateToEvict?.key {
                sessions[victim]?.pendingDecodeJob?.markSuperseded()
                sessions.removeValue(forKey: victim)
                activeGenerationBySession.removeValue(forKey: victim)
            }
        }
    }

    func currentFormatterLocked() -> MixedTextFormatter {
        MixedTextFormatter(settings: settings.formattingSettings)
    }

    func makeResponse(
        from builder: ResponseBuilder,
        state: SessionState,
        generation: UInt64 = 0,
        sequence: UInt64 = 0,
        engineTimings: EngineHandleTimings? = nil
    ) -> ShellActionResponse {
        ShellActionResponse(
            consumed: builder.consumed,
            isComposing: state.session.isComposing,
            commits: builder.commits,
            markedText: builder.markedText,
            candidatePanel: builder.candidatePanel,
            contextBufferCommands: builder.contextBufferCommands,
            resetCursorRect: builder.resetCursorRect,
            generation: generation,
            sequence: sequence,
            droppedStale: false,
            candidatesPending: builder.candidatesPending,
            panelVersion: builder.panelVersion,
            engineTimings: engineTimings
        )
    }

    func makeMarkedTextUpdateLocked(state: SessionState) -> MarkedTextUpdate {
        let lockedPrefix = state.session.lockedText(formatter: currentFormatterLocked())
        let preedit = PreeditFormatter.formatWithCursor(
            lockedPrefix: lockedPrefix,
            remainingRawCode: state.session.remainingRawCode,
            cursorOffset: state.session.cursorOffset,
            candidate: state.normalPanel.activeCandidate
        )
        let isEditingMidString = state.session.cursorOffset < state.session.remainingRawCode.count
        return MarkedTextUpdate(
            text: preedit.text,
            utf16CursorLocation: preedit.utf16CursorLocation,
            isEditingMidString: isEditingMidString
        )
    }

    func makePanelUpdateLocked(
        state: inout SessionState,
        pageSize: Int,
        firstRowSize: Int?
    ) -> CandidatePanelUpdate {
        let totalCount = state.normalPanel.candidates.count
        let revision = state.normalPanel.candidateRevision
        let selectedIndex = state.normalPanel.selectedIndex
        let isExpanded = state.normalPanel.isExpanded

        guard totalCount > 0 else {
            state.lastDeliveredCandidateRevision = revision
            state.lastDeliveredCoverage = .none
            return CandidatePanelUpdate(
                visible: false,
                candidates: [],
                selectedIndex: 0,
                isExpanded: false,
                candidateRevision: revision,
                totalCandidateCount: 0,
                windowStartIndex: 0
            )
        }

        let safePageSize = max(1, pageSize)
        let sameRevision = (state.lastDeliveredCandidateRevision == revision)

        if isExpanded {
            if sameRevision && state.lastDeliveredCoverage == .full {
                return CandidatePanelUpdate(
                    visible: true,
                    candidates: nil,
                    selectedIndex: selectedIndex,
                    isExpanded: true,
                    candidateRevision: revision,
                    totalCandidateCount: totalCount,
                    windowStartIndex: 0
                )
            }
            let texts = state.normalPanel.candidates.map(\.text)
            state.lastDeliveredCandidateRevision = revision
            state.lastDeliveredCoverage = .full
            return CandidatePanelUpdate(
                visible: true,
                candidates: texts,
                selectedIndex: selectedIndex,
                isExpanded: true,
                candidateRevision: revision,
                totalCandidateCount: totalCount,
                windowStartIndex: 0
            )
        }

        let pagination = CandidateRowPagination(
            totalCount: totalCount,
            firstRowSize: firstRowSize,
            pageSize: safePageSize
        )
        let currentRow = pagination.rowIndex(for: selectedIndex)
        let targetRange: Range<Int>
        if currentRow == 0 {
            // Deliver up to `safePageSize` items for Row 0 so CandidateWindowController can
            // measure natural candidate widths and compute the dynamic first-row fit.
            targetRange = 0..<min(totalCount, safePageSize)
        } else {
            targetRange = pagination.rowRange(forRow: currentRow)
        }

        if sameRevision {
            switch state.lastDeliveredCoverage {
            case .full:
                return CandidatePanelUpdate(
                    visible: true,
                    candidates: nil,
                    selectedIndex: selectedIndex,
                    isExpanded: false,
                    candidateRevision: revision,
                    totalCandidateCount: totalCount,
                    windowStartIndex: 0
                )
            case .slice(let deliveredRange)
                where deliveredRange.lowerBound <= targetRange.lowerBound
                    && deliveredRange.upperBound >= targetRange.upperBound:
                return CandidatePanelUpdate(
                    visible: true,
                    candidates: nil,
                    selectedIndex: selectedIndex,
                    isExpanded: false,
                    candidateRevision: revision,
                    totalCandidateCount: totalCount,
                    windowStartIndex: deliveredRange.lowerBound
                )
            default:
                break
            }
        }

        let texts = state.normalPanel.candidates[targetRange].map(\.text)
        state.lastDeliveredCandidateRevision = revision
        state.lastDeliveredCoverage = (targetRange.lowerBound == 0 && targetRange.upperBound == totalCount)
            ? .full
            : .slice(targetRange)
        return CandidatePanelUpdate(
            visible: true,
            candidates: texts,
            selectedIndex: selectedIndex,
            isExpanded: false,
            candidateRevision: revision,
            totalCandidateCount: totalCount,
            windowStartIndex: targetRange.lowerBound
        )
    }

    func presentActivePanelLocked(
        state: inout SessionState,
        builder: inout ResponseBuilder
    ) {
        builder.markedText = makeMarkedTextUpdateLocked(state: state)
        builder.candidatePanel = makePanelUpdateLocked(
            state: &state,
            pageSize: state.lastPageSize,
            firstRowSize: state.lastFirstRowSize
        )
    }

    func selectCandidateLocked(
        at index: Int,
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder,
        sequence: UInt64
    ) -> PostMutationSyncDecodeKind? {
        let formatter = currentFormatterLocked()
        let panelMatchesActiveCode = state.normalPanel.decodedRawCode == state.session.activeDecodeCode
        guard panelMatchesActiveCode, index < state.normalPanel.candidates.count else {
            let result = state.session.commitRawAll(formatter: formatter)
            finalizeCommitResultLocked(result, state: &state, fallbackContext: fallbackContext, recordLearning: false, builder: &builder)
            state.latestDecodeSequence = sequence
            state.latestRenderedSequence = sequence
            builder.panelVersion = sequence
            return nil
        }
        let chosen = state.normalPanel.candidates[index]
        let isFallbackPanel = state.normalPanel.isFallbackOnly
        let skippedTopTexts = (chosen.isEmoji || isFallbackPanel)
            ? []
            : skippedSameSpanTexts(in: state.normalPanel, before: index, consumedCodeLength: chosen.consumedCodeLength)
        let consumedLen = max(1, min(chosen.consumedCodeLength, state.session.remainingRawCode.count))
        let stepRawCode = String(state.session.remainingRawCode.prefix(consumedLen)).lowercased()
        state.lastCommitTop5 = Array(state.normalPanel.candidates.prefix(5).map(\.text))
        state.lastCommitChosenRank = index

        let isUnmodifiedTop1SpinePrefix = chosen.isPartial && (
            state.normalPanel.candidates.first.map {
                !$0.isPartial && !$0.isEmoji && $0.text.hasPrefix(chosen.text)
            } ?? false
        )
        switch state.session.select(
            candidate: chosen,
            isExplicitChoice: !isUnmodifiedTop1SpinePrefix,
            skipLearning: isFallbackPanel,
            formatter: formatter
        ) {
        case .partialLocked:
            if !chosen.isEmoji && !isFallbackPanel && !skippedTopTexts.isEmpty {
                state.pendingPartialSkippedFeedback[feedbackKey(rawCode: stepRawCode, text: chosen.text)] = skippedTopTexts
            }
            if !isFallbackPanel {
                let ctx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
                usageDailyLogger?.recordPrefixCommit(context: ctx, selectedRank1Based: index + 1)
            }
            return .refreshCandidates(fallbackContext: fallbackContext)
        case .committed(let result):
            finalizeCommitResultLocked(
                result,
                state: &state,
                fallbackContext: fallbackContext,
                recordLearning: !result.learnedSelections.isEmpty,
                finalStepSkipped: skippedTopTexts,
                finalStepRawCode: stepRawCode,
                finalStepText: chosen.text,
                selectedRank1Based: index + 1,
                isFallbackOnly: isFallbackPanel,
                builder: &builder
            )
            state.latestDecodeSequence = sequence
            state.latestRenderedSequence = sequence
            builder.panelVersion = sequence
            return nil
        }
    }

    @discardableResult
    func commitAllCompositionLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder,
        fullSpanOverride: [Candidate]? = nil,
        sequence: UInt64 = 0,
        shouldPrewarm: Bool = true
    ) -> String {
        let isViewingPrefixOnly = state.session.activeDecodeCode.count < state.session.remainingRawCode.count
        let panelMatchesRemaining = !isViewingPrefixOnly && state.normalPanel.decodedRawCode == state.session.remainingRawCode
        let isFallbackPanel = panelMatchesRemaining && state.normalPanel.isFallbackOnly
        var highlighted = panelMatchesRemaining ? state.normalPanel.activeCandidate : nil
        var fullSpanFallback = panelMatchesRemaining
            ? state.normalPanel.candidates.first(where: { !$0.isPartial && !$0.isEmoji && $0.consumedCodeLength >= state.session.remainingRawCode.count })
            : nil

        if isViewingPrefixOnly, let fullDecoded = fullSpanOverride {
            fullSpanFallback = fullDecoded.first(where: { !$0.isPartial && !$0.isEmoji && $0.consumedCodeLength >= state.session.remainingRawCode.count })
            highlighted = fullSpanFallback
        }

        let usedHighlighted = panelMatchesRemaining
            && highlighted != nil
            && !(highlighted?.isPartial ?? true)
            && (highlighted?.consumedCodeLength ?? 0) >= state.session.remainingRawCode.count
        let highlightedIsEmoji = usedHighlighted && (highlighted?.isEmoji ?? false)
        let skippedTopTexts = (usedHighlighted && !highlightedIsEmoji && !isFallbackPanel && state.normalPanel.selectedIndex > 0)
            ? highlighted.map {
                skippedSameSpanTexts(
                    in: state.normalPanel,
                    before: state.normalPanel.selectedIndex,
                    consumedCodeLength: $0.consumedCodeLength
                )
            } ?? []
            : []
        let stepRawCode = state.session.remainingRawCode.lowercased()
        let stepText = usedHighlighted ? (highlighted?.text ?? "") : (fullSpanFallback?.text ?? "")

        let selectedRank1Based: Int?
        if usedHighlighted {
            selectedRank1Based = state.normalPanel.selectedIndex + 1
        } else if let target = fullSpanFallback {
            let searchList = isViewingPrefixOnly ? (fullSpanOverride ?? []) : state.normalPanel.candidates
            if let idx = searchList.firstIndex(where: { $0.text == target.text && $0.consumedCodeLength == target.consumedCodeLength }) {
                selectedRank1Based = idx + 1
            } else {
                selectedRank1Based = 1
            }
        } else {
            selectedRank1Based = nil
        }

        let result = state.session.commitAll(
            highlighted: highlighted,
            fullSpanFallback: fullSpanFallback,
            skipLearning: isFallbackPanel,
            formatter: currentFormatterLocked()
        )
        let out = finalizeCommitResultLocked(
            result,
            state: &state,
            fallbackContext: fallbackContext,
            recordLearning: !result.learnedSelections.isEmpty,
            finalStepSkipped: skippedTopTexts,
            finalStepRawCode: stepRawCode,
            finalStepText: stepText,
            selectedRank1Based: selectedRank1Based,
            isFallbackOnly: isFallbackPanel,
            shouldPrewarm: shouldPrewarm,
            builder: &builder
        )
        state.latestDecodeSequence = sequence
        state.latestRenderedSequence = sequence
        builder.panelVersion = sequence
        return out
    }

    @discardableResult
    func finalizeCommitResultLocked(
        _ result: CompositionCommitResult,
        state: inout SessionState,
        fallbackContext: TypingContext?,
        recordLearning: Bool,
        finalStepSkipped: [String] = [],
        finalStepRawCode: String = "",
        finalStepText: String = "",
        selectedRank1Based: Int? = nil,
        isFallbackOnly: Bool = false,
        shouldPrewarm: Bool = true,
        builder: inout ResponseBuilder
    ) -> String {
        let ctx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
        let isSecureField = ctx.isSecureField || (fallbackContext?.isSecureField ?? false)
        let finalOutput = currentFormatterLocked().formatForCommit(
            candidateText: result.text,
            precedingText: ctx.precedingText,
            pendingEnglishAutoSpace: state.pendingEnglishAutoSpace
        )

        builder.commits.append(CommitTextAction(text: finalOutput))
        if !isSecureField {
            builder.contextBufferCommands.append(.append(finalOutput))
            if !isFallbackOnly && !finalOutput.isEmpty && !(recordLearning && !result.learnedSelections.isEmpty) {
                builder.deferredLearningActions.append(.observeTopicText(text: finalOutput))
            }
            if shouldPrewarm {
                builder.deferredLearningActions.append(
                    .prewarmContext(precedingText: ctx.appendingPrecedingText(finalOutput).precedingText)
                )
            }
        }

        let nowTs = nowProvider()
        if !isSecureField, let selectedRank1Based, !result.text.isEmpty {
            usageDailyLogger?.recordCommit(
                context: ctx,
                committedChars: result.text.count,
                selectedRank1Based: selectedRank1Based,
                isFallbackOnly: isFallbackOnly
            )
            if !isFallbackOnly {
                state.lastCommittedForTelemetry = (
                    timestamp: nowTs,
                    context: ctx,
                    committedChars: result.text.count,
                    deletedChars: 0,
                    backspaceRecorded: false
                )
            } else {
                state.lastCommittedForTelemetry = nil
            }
        } else if isSecureField {
            state.lastCommittedForTelemetry = nil
        }

        if !isSecureField && recordLearning && !result.learnedSelections.isEmpty {
            var feedbackRecords: [FeedbackRecord] = []
            feedbackRecords.reserveCapacity(result.learnedSelections.count)

            for (idx, learned) in result.learnedSelections.enumerated() {
                let key = feedbackKey(rawCode: learned.rawCode, text: learned.text)
                var skipped = state.pendingPartialSkippedFeedback[key] ?? []
                let canApplyFinalStepSkipped = (!result.wasIncremental && idx == 0)
                    || (learned.rawCode == finalStepRawCode && learned.text == finalStepText)
                if skipped.isEmpty,
                   !finalStepSkipped.isEmpty,
                   canApplyFinalStepSkipped {
                    skipped = finalStepSkipped
                }
                feedbackRecords.append(
                    FeedbackRecord(rawCode: learned.rawCode, chosenText: learned.text, skippedTopTexts: skipped)
                )
            }

            builder.deferredLearningActions.append(
                .recordSelections(
                    records: feedbackRecords,
                    precedingText: ctx.precedingText,
                    appPrior: ctx.appPrior
                )
            )

            state.lastLearnedCommit = LearnedCommitState(
                records: feedbackRecords,
                precedingText: ctx.precedingText,
                appPrior: ctx.appPrior,
                committedLength: max(result.text.count, 1),
                deletedChars: 0,
                timestamp: nowTs
            )

            if settings.enableFrictionLogging,
               let primary = result.learnedSelections.first {
                if let undone = state.recentUndoneCommit, nowTs - undone.timestamp <= 8.0 {
                    frictionLogger?.log(
                        type: .backspaceRetype,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank,
                        wrongRawCode: undone.rawCode,
                        wrongText: undone.text
                    )
                    state.recentUndoneCommit = nil
                } else if result.wasIncremental {
                    frictionLogger?.log(
                        type: .multiStepCompose,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank
                    )
                } else if state.lastCommitChosenRank > 0 {
                    frictionLogger?.log(
                        type: .nonTop1Select,
                        context: ctx,
                        rawCode: primary.rawCode,
                        topCandidates: state.lastCommitTop5,
                        chosenText: result.text,
                        chosenRank: state.lastCommitChosenRank
                    )
                }
            }
        } else {
            state.lastLearnedCommit = nil
        }

        state.pendingEnglishAutoSpace = MixedTextFormatter.shouldArmEnglishAutoSpace(afterCommittedText: finalOutput)
        clearCompositionLocked(state: &state, builder: &builder)
        return finalOutput
    }

    func handlePostCommitBackspaceUndoLocked(
        state: inout SessionState,
        builder: inout ResponseBuilder
    ) {
        guard var pending = state.lastLearnedCommit else { return }
        let now = nowProvider()
        guard now - pending.timestamp <= 4.0 else {
            state.lastLearnedCommit = nil
            return
        }
        pending.deletedChars += 1
        if pending.deletedChars >= pending.committedLength {
            builder.deferredLearningActions.append(
                .revertSelections(
                    records: pending.records,
                    precedingText: pending.precedingText,
                    appPrior: pending.appPrior
                )
            )
            if let first = pending.records.first {
                state.recentUndoneCommit = (rawCode: first.rawCode, text: first.chosenText, timestamp: now)
            }
            state.lastLearnedCommit = nil
        } else {
            state.lastLearnedCommit = pending
        }
    }

    func handlePostCommitBackspaceTelemetryLocked(state: inout SessionState) {
        guard var last = state.lastCommittedForTelemetry else { return }
        let now = nowProvider()
        guard now - last.timestamp <= UsageDailyLogger.postCommitBackspaceWindowSeconds else {
            state.lastCommittedForTelemetry = nil
            return
        }
        if !last.backspaceRecorded {
            last.backspaceRecorded = true
            usageDailyLogger?.recordPostCommitBackspace(context: last.context)
        }
        guard last.deletedChars < last.committedChars else {
            state.lastCommittedForTelemetry = nil
            return
        }
        last.deletedChars += 1
        let commitFullyDeleted = last.deletedChars >= last.committedChars
        usageDailyLogger?.recordPostCommitDeletedChar(
            context: last.context,
            commitFullyDeleted: commitFullyDeleted
        )
        if commitFullyDeleted {
            state.lastCommittedForTelemetry = nil
        } else {
            state.lastCommittedForTelemetry = last
        }
    }

    func forgetHighlightedCandidateLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?,
        builder: inout ResponseBuilder
    ) -> Bool {
        guard state.session.isComposing, let chosen = state.normalPanel.activeCandidate else { return false }
        // Emoji suggestions are never persisted to UserMemory or its forgotten table.
        if chosen.isEmoji { return false }
        let consumedLen = min(max(chosen.consumedCodeLength, 1), state.session.remainingRawCode.count)
        let rawSlice = String(state.session.remainingRawCode.prefix(consumedLen))
        let lockedPrefix = state.session.lockedText(formatter: currentFormatterLocked())
        let ctx = (state.sessionBaseContext ?? fallbackContext ?? TypingContext()).appendingPrecedingText(lockedPrefix)
        guard !ctx.isSecureField, !(fallbackContext?.isSecureField ?? false) else { return false }
        usageDailyLogger?.recordForget(context: ctx)
        if settings.enableFrictionLogging {
            frictionLogger?.log(
                type: .forgetCandidate,
                context: ctx,
                rawCode: rawSlice,
                topCandidates: Array(state.normalPanel.candidates.prefix(5).map(\.text)),
                chosenText: chosen.text,
                chosenRank: state.normalPanel.selectedIndex
            )
        }
        builder.deferredLearningActions.append(
            .forgetSelection(
                rawCode: rawSlice,
                selectedText: chosen.text,
                fallbackEngine: lastKnownEngine
            )
        )
        state.prefixDecodeCache.removeAll(keepingCapacity: true)
        return true
    }

    func clearCompositionLocked(state: inout SessionState, builder: inout ResponseBuilder) {
        state.pendingDecodeJob?.markSuperseded()
        state.pendingDecodeJob = nil
        state.hasUnpresentedPanelUpdate = false
        state.session.clear()
        state.sessionBaseContext = nil
        state.normalPanel.reset()
        state.lastDeliveredCandidateRevision = 0
        state.lastDeliveredCoverage = .none
        state.pendingPartialSkippedFeedback.removeAll()
        state.prefixDecodeCache.removeAll(keepingCapacity: true)
        builder.markedText = .empty
        builder.candidatePanel = .hidden
        builder.resetCursorRect = true
    }

    func skippedSameSpanTexts(
        in panel: CandidatePresentationState,
        before index: Int,
        consumedCodeLength: Int
    ) -> [String] {
        Self.skippedSameSpanTexts(in: panel.candidates, before: index, consumedCodeLength: consumedCodeLength)
    }

    /// Up to 2 non-emoji candidates ranked above `index` that cover the same code span; recorded as
    /// negative feedback when the user picks a lower-ranked candidate. Shared with `ConservativeUserSimulator`.
    static func skippedSameSpanTexts(
        in candidates: [Candidate],
        before index: Int,
        consumedCodeLength: Int
    ) -> [String] {
        guard index > 0 else { return [] }
        return Array(
            candidates.prefix(index)
                .filter { !$0.isEmoji && $0.consumedCodeLength == consumedCodeLength }
                .prefix(2)
                .map(\.text)
        )
    }

    func feedbackKey(rawCode: String, text: String) -> String {
        "\(rawCode.lowercased())\u{0}\(text)"
    }

    static func fallbackCandidates(rawCode: String) -> [Candidate] {
        guard !rawCode.isEmpty else { return [] }
        return [
            Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 0.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )
        ]
    }
}
