import Foundation
#if canImport(os)
import os
#endif

protocol BarrierTimeoutFallbackProviding: InputEngine {
    var barrierTimeoutFallbackEngine: any InputEngine { get }
}

extension NeuralEngine: BarrierTimeoutFallbackProviding {
    var barrierTimeoutFallbackEngine: any InputEngine { fallback }
}

extension InputSessionHost {
    struct BarrierTimeoutFallbackWork {
        let decodeCode: String
        let context: TypingContext
        let engineEpoch: UInt64
        let fallbackEngine: any InputEngine
    }

    func prepareBarrierTimeoutFallbackLocked(
        state: inout SessionState,
        timedOutJob: DecodeJob,
        fallbackContext: TypingContext?
    ) -> BarrierTimeoutFallbackWork? {
        if state.pendingDecodeJob?.id == timedOutJob.id {
            timedOutJob.markSuperseded()
            state.pendingDecodeJob = nil
        }
        let decodeCode = state.session.activeDecodeCode
        guard !decodeCode.isEmpty else { return nil }
        let currentMatchesCode = !state.normalPanel.candidates.isEmpty && state.normalPanel.decodedRawCode == decodeCode
        guard !currentMatchesCode else { return nil }

        let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
        // Only run pure-CPU fallback (never ANE or slow mock engine) on barrier timeout,
        // and execute the 210-candidate decode completely outside `InputSessionHost.lock`.
        if let fallbackProvider = lastKnownEngine as? any BarrierTimeoutFallbackProviding {
            return BarrierTimeoutFallbackWork(
                decodeCode: decodeCode,
                context: ctx,
                engineEpoch: engineEpoch,
                fallbackEngine: fallbackProvider.barrierTimeoutFallbackEngine
            )
        }
        state.normalPanel.set(Self.fallbackCandidates(rawCode: decodeCode), decodedRawCode: decodeCode, isFallbackOnly: true)
        state.hasUnpresentedPanelUpdate = true
        return nil
    }

    /// Splits barrier-timeout fallback into locked prepare, unlocked CPU decode, and locked revalidate/apply.
    /// - Returns: Updated `SessionState` with `lock` still held if current, or `nil` with `lock` unlocked if superseded.
    func applyBarrierTimeoutFallbackResolvingLock(
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        state: SessionState,
        timedOutJob: DecodeJob,
        fallbackContext: TypingContext?,
        signpostName: StaticString,
        spState: OSSignpostIntervalState
    ) -> SessionState? {
        var preparedState = state
        guard let work = prepareBarrierTimeoutFallbackLocked(
            state: &preparedState,
            timedOutJob: timedOutJob,
            fallbackContext: fallbackContext
        ) else {
            return preparedState
        }

        saveSessionLocked(preparedState, id: sessionID)
        lock.unlock()

        let fallbackCands = work.fallbackEngine.decode(
            rawCode: work.decodeCode,
            context: work.context,
            limit: 210,
            includePrefixes: true
        )

        lock.lock()
        guard engineEpoch == work.engineEpoch,
              var postFallbackState = sessions[sessionID],
              postFallbackState.generation == generation,
              (sequence == 0 || postFallbackState.lastSequence == sequence) else {
            lock.unlock()
            InteractionSignposts.end(signpostName, spState, detail: "stale_after_barrier_fallback")
            return nil
        }
        if postFallbackState.session.isComposing,
           postFallbackState.session.activeDecodeCode == work.decodeCode {
            let appliedCandidates = fallbackCands.isEmpty
                ? Self.fallbackCandidates(rawCode: work.decodeCode)
                : fallbackCands
            postFallbackState.normalPanel.set(
                appliedCandidates,
                decodedRawCode: work.decodeCode,
                isFallbackOnly: true
            )
            postFallbackState.hasUnpresentedPanelUpdate = true
        }
        return postFallbackState
    }

    // MARK: - Deferred Learning Execution (Outside `lock`)

    func dispatchDeferredLearningActions(_ actions: [DeferredLearningAction]) {
        guard !actions.isEmpty else { return }
        if synchronousReplayMode {
            for action in actions {
                executeDeferredLearningAction(action)
            }
            return
        }
        learningQueue.async { [weak self] in
            guard let self else { return }
            for action in actions {
                self.executeDeferredLearningAction(action)
            }
        }
    }

    func flushDeferredLearningActionsSync(_ actions: [DeferredLearningAction]) {
        learningQueue.sync {
            for action in actions {
                self.executeDeferredLearningAction(action)
            }
        }
    }

    func drainLearningQueue() {
        learningQueue.sync {}
    }

    private func executeDeferredLearningAction(_ action: DeferredLearningAction) {
        switch action {
        case .recordSelections(let records, let precedingText, let appPrior):
            guard let engine = engineProvider(), !records.isEmpty else { return }
            let batch = records.map {
                SelectionFeedbackItem(
                    rawCode: $0.rawCode,
                    chosenText: $0.chosenText,
                    skippedTopTexts: $0.skippedTopTexts,
                    precedingText: precedingText,
                    appPrior: appPrior
                )
            }
            engine.recordSelectionsWithFeedback(batch)
        case .revertSelections(let records, let precedingText, let appPrior):
            guard let engine = engineProvider(), !records.isEmpty else { return }
            let batch = records.map {
                SelectionFeedbackItem(
                    rawCode: $0.rawCode,
                    chosenText: $0.chosenText,
                    skippedTopTexts: $0.skippedTopTexts,
                    precedingText: precedingText,
                    appPrior: appPrior
                )
            }
            engine.revertSelectionsWithFeedback(batch)
        case .forgetSelection(let rawCode, let selectedText, let fallbackEngine):
            (engineProvider() ?? fallbackEngine)?.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        case .prewarmContext(let precedingText):
            engineProvider()?.prewarmContext(precedingText)
        }
    }

}
