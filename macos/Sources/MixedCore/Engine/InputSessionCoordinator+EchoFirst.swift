import Foundation
import os
#if os(macOS)
import Darwin
#endif

extension InputSessionHost {
    // MARK: - Echo-First Fast Allowlist & Async Decode Helpers

    func classifyFastAllowlist(event: ShellKeyEvent, state: SessionState) -> FastAllowlistAction? {
        let hasShift = event.modifiers.contains(.shift)
        let hasControl = event.modifiers.contains(.control)
        let hasOption = event.modifiers.contains(.option)
        let hasCommand = event.modifiers.contains(.command)
        let hasCapsLock = event.modifiers.contains(.capsLock)

        let allowOptionDigit = state.session.isComposing
            && hasOption
            && !hasCommand
            && !hasControl
            && !hasShift
            && CompositionKeyRouter.literalDigit(
                keyCode: event.keyCode,
                charactersIgnoringModifiers: event.charactersIgnoringModifiers
            ) != nil
        let hasBlockedMods = hasCommand || hasControl || (hasOption && !allowOptionDigit)

        if hasBlockedMods {
            return .passThrough
        }
        if hasCapsLock && !state.session.isComposing {
            return .passThrough
        }
        if event.keyCode == 51 && !hasShift {
            return state.session.isComposing ? .backspace : .passThrough
        }
        if event.keyCode == 53 {
            return state.session.isComposing ? .clearComposition : .passThrough
        }
        if allowOptionDigit,
           let digit = CompositionKeyRouter.literalDigit(
               keyCode: event.keyCode,
               charactersIgnoringModifiers: event.charactersIgnoringModifiers
           ) {
            return .appendRawChar(digit)
        }
        if !Self.specialNonLetterKeyCodes.contains(event.keyCode),
           event.characters.count == 1,
           let ch = event.characters.first,
           ch.isASCII {
            if ch.isLetter {
                return .appendRawChar(ch)
            }
            if state.session.isComposing && ch == "_" {
                return .appendRawChar(ch)
            }
            if state.session.isComposing && (ch == "." || ch == ":"),
               let last = state.session.charBeforeCursor,
               (last.isLetter || last.isNumber) {
                return .appendRawChar(ch)
            }
        }
        return nil
    }

    func handleFastAllowlistLocked(
        fastAction: FastAllowlistAction,
        event: ShellKeyEvent,
        state: inout SessionState,
        spState: OSSignpostIntervalState,
        tStart: UInt64,
        tLocked: UInt64
    ) -> ShellActionResponse {
        var builder = ResponseBuilder()

        switch fastAction {
        case .passThrough:
            applyPassThroughLocked(event: event, state: &state, builder: &builder)
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=false passthrough=1")
            return resp

        case .clearComposition:
            state.punctuationFlipState.reset()
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true clear=1")
            return resp

        case .backspace:
            state.punctuationFlipState.reset()
            state.pendingEnglishAutoSpace = false
            state.lastLearnedCommit = nil
            let previousLockedCount = state.session.lockedSegments.count
            let previousLastLocked = state.session.lockedSegments.last
            _ = state.session.backspace()
            if state.session.lockedSegments.count < previousLockedCount,
               let unlockedSegment = previousLastLocked {
                state.pendingPartialSkippedFeedback.removeValue(
                    forKey: feedbackKey(rawCode: unlockedSegment.rawCode, text: unlockedSegment.text)
                )
            }

        case .appendRawChar(let ch):
            state.punctuationFlipState.reset()
            state.lastLearnedCommit = nil
            if state.sessionBaseContext == nil, let ctx = event.context {
                state.sessionBaseContext = ctx
            }
            state.session.append(ch)
        }

        if !state.session.isComposing {
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            clearCompositionLocked(state: &state, builder: &builder)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            builder.panelVersion = event.sequence
            builder.consumed = true
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: 0,
                cacheHit: false
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true empty=1")
            return resp
        }

        let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: event.context)

        // Check prefix decode cache synchronously (ZERO ANE, <0.1ms)
        if let eng = lastKnownEngine,
           let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
           let cached = state.prefixDecodeCache[cacheKey] {
            let decSp = InteractionSignposts.begin("EngineDecode", generation: state.generation, sequence: event.sequence)
            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            state.normalPanel.set(cached, decodedRawCode: decodeCode)
            state.latestDecodeSequence = event.sequence
            state.latestRenderedSequence = event.sequence
            state.hasUnpresentedPanelUpdate = false
            builder.consumed = true
            builder.cacheHit = true
            builder.candidateCount = cached.count
            builder.panelVersion = event.sequence
            presentActivePanelLocked(state: state, builder: &builder)
            emitDecodeSignpostEnd(
                decSp,
                decodeCode: decodeCode,
                candidateCount: cached.count,
                hitCache: true,
                stageTimings: DecodeStageTimings()
            )
            saveSessionLocked(state, id: event.sessionID)
            let timings = event.collectTimings ? makeEngineTimings(
                totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                lockWaitNs: tLocked &- tStart,
                decodeNs: 0,
                stageTimings: DecodeStageTimings(),
                candidateCount: cached.count,
                cacheHit: true
            ) : nil
            let resp = makeResponse(
                from: builder,
                state: state,
                generation: event.generation,
                sequence: event.sequence,
                engineTimings: timings
            )
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=true cache_hit=1")
            return resp
        }

        // Compute instant provisional markedText (<0.2ms, zero ANE) and enqueue latest-wins DecodeJob
        let provisionalMarkedText = makeMarkedTextUpdateLocked(state: state)
        let syncWaitBudget = adaptiveSyncWaitBudgetSecondsLocked(forCodeLength: decodeCode.count)
        state.pendingDecodeJob?.markSuperseded()
        nextJobID &+= 1
        let job = DecodeJob(
            id: nextJobID,
            engineEpoch: engineEpoch,
            sessionID: event.sessionID,
            generation: state.generation,
            sequence: event.sequence,
            decodeCode: decodeCode,
            context: ctx,
            collectTimings: event.collectTimings
        )
        state.pendingDecodeJob = job
        state.latestDecodeSequence = event.sequence
        state.hasUnpresentedPanelUpdate = true
        saveSessionLocked(state, id: event.sessionID)

        decodeQueue.async { [weak self] in
            guard let self else {
                job.markSuperseded()
                return
            }
            self.runDecodeJob(job)
        }

        // Invariant I3: release lock before waiting up to adaptive sync-wait budget!
        lock.unlock()

        let finishedInBudget = syncWaitBudget > 0 ? job.wait(timeoutSeconds: syncWaitBudget) : false
        if finishedInBudget {
            lock.lock()
            guard var freshState = sessions[event.sessionID],
                  freshState.generation == job.generation,
                  (event.sequence == 0 || freshState.lastSequence == event.sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_sync_wait")
                return .staleDropped(generation: event.generation, sequence: event.sequence)
            }
            let snap = job.snapshotResult()
            if !snap.superseded && engineEpoch == job.engineEpoch && freshState.latestDecodeSequence == job.sequence {
                builder.consumed = true
                builder.decodeNs = snap.decodeNs
                builder.stageTimings = snap.stageTimings
                builder.candidateCount = snap.candidates.count
                builder.cacheHit = false
                builder.candidatesPending = false
                builder.panelVersion = event.sequence
                presentActivePanelLocked(state: freshState, builder: &builder)
                freshState.hasUnpresentedPanelUpdate = false
                saveSessionLocked(freshState, id: event.sessionID)
                let timings = event.collectTimings ? makeEngineTimings(
                    totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
                    lockWaitNs: tLocked &- tStart,
                    decodeNs: snap.decodeNs,
                    stageTimings: snap.stageTimings,
                    candidateCount: snap.candidates.count,
                    cacheHit: false
                ) : nil
                let resp = makeResponse(
                    from: builder,
                    state: freshState,
                    generation: event.generation,
                    sequence: event.sequence,
                    engineTimings: timings
                )
                lock.unlock()
                InteractionSignposts.end(
                    "EngineHandleKeyEvent",
                    spState,
                    detail: "consumed=true sync_budget=1 cands=\(snap.candidates.count)"
                )
                return resp
            }
            lock.unlock()
            InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "superseded_in_budget")
            return .staleDropped(generation: event.generation, sequence: event.sequence)
        }

        // Did not finish within adaptive sync-wait budget (or skipped via 0ms budget):
        // return instant provisional markedText + candidatesPending=true!
        let timings = event.collectTimings ? makeEngineTimings(
            totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
            lockWaitNs: tLocked &- tStart,
            decodeNs: 0,
            stageTimings: DecodeStageTimings(),
            candidateCount: 0,
            cacheHit: false
        ) : nil
        InteractionSignposts.end(
            "EngineHandleKeyEvent",
            spState,
            detail: "consumed=true pending=1 adaptive_skip=\(syncWaitBudget <= 0 ? 1 : 0)"
        )
        return ShellActionResponse(
            consumed: true,
            isComposing: true,
            commits: [],
            markedText: provisionalMarkedText,
            candidatePanel: nil,
            contextBufferCommands: [],
            resetCursorRect: false,
            generation: event.generation,
            sequence: event.sequence,
            droppedStale: false,
            candidatesPending: true,
            panelVersion: event.sequence,
            engineTimings: timings
        )
    }

    func runDecodeJob(_ job: DecodeJob) {
        #if os(macOS)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        #endif

        if job.isSuperseded {
            return
        }

        let stillLatest: Bool = lock.withLock {
            guard engineEpoch == job.engineEpoch,
                  let state = sessions[job.sessionID],
                  state.generation == job.generation,
                  state.pendingDecodeJob?.id == job.id else {
                return false
            }
            return true
        }
        guard stillLatest else {
            job.markSuperseded()
            return
        }

        // Invariant I3: decode runs completely outside InputSessionHost.lock.
        let decSp = InteractionSignposts.begin("EngineDecode", generation: job.generation, sequence: job.sequence)
        let tDec0 = DispatchTime.now().uptimeNanoseconds
        let engine = engineProvider()
        let preDecodeVersion = engine?.cacheVersion
        final class CancelFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var _cancelled = false
            var cancelled: Bool { lock.withLock { _cancelled } }
            func markCancelled() { lock.withLock { _cancelled = true } }
        }
        let cancelFlag = CancelFlag()
        let decodedResult = performDecodeOutsideLock(
            engine: engine,
            decodeCode: job.decodeCode,
            context: job.context,
            limit: 210,
            includePrefixes: true,
            includeEmoji: true,
            isCancelled: { [weak self] in
                if job.isSuperseded || (self?.isJobSuperseded(sessionID: job.sessionID, generation: job.generation, sequence: job.sequence, engineEpoch: job.engineEpoch) ?? true) {
                    cancelFlag.markCancelled()
                    return true
                }
                return false
            }
        )
        let decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0
        let wasCancelled = cancelFlag.cancelled
        emitDecodeSignpostEnd(
            decSp,
            decodeCode: job.decodeCode,
            candidateCount: decodedResult.candidates.count,
            hitCache: false,
            cancelled: wasCancelled,
            stageTimings: decodedResult.stageTimings
        )

        var shouldComplete = false
        lock.lock()
        guard engineEpoch == job.engineEpoch else {
            lock.unlock()
            job.markSuperseded()
            return
        }
        if let engine {
            lastKnownEngine = engine
        }
        if !wasCancelled {
            recordDecodeLatencyLocked(codeLength: job.decodeCode.count, decodeNs: decodeNs)
        }
        if var state = sessions[job.sessionID], state.generation == job.generation {
            if !wasCancelled,
               state.session.isComposing,
               !decodedResult.candidates.isEmpty,
               let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: job.decodeCode, context: job.context) {
                if state.prefixDecodeCache.count >= 64 {
                    state.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                state.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }

            if !wasCancelled && state.pendingDecodeJob?.id == job.id && !job.isSuperseded {
                state.normalPanel.set(decodedResult.candidates, decodedRawCode: job.decodeCode)
                state.latestRenderedSequence = job.sequence
                state.pendingDecodeJob = nil
                if job.collectTimings {
                    state.lastCompletedDecodeSequence = job.sequence
                    state.lastCompletedDecodeTimings = makeEngineTimings(
                        totalNs: decodeNs,
                        lockWaitNs: 0,
                        decodeNs: decodeNs,
                        stageTimings: decodedResult.stageTimings,
                        candidateCount: decodedResult.candidates.count,
                        cacheHit: false
                    )
                }
                saveSessionLocked(state, id: job.sessionID)
                shouldComplete = true
            } else {
                saveSessionLocked(state, id: job.sessionID)
            }
        }
        lock.unlock()

        if shouldComplete {
            job.complete(
                candidates: decodedResult.candidates,
                stageTimings: decodedResult.stageTimings,
                decodeNs: decodeNs
            )
        } else {
            job.markSuperseded()
        }
    }

    func completeSyncDecodeOutsideLock(
        kind: PostMutationSyncDecodeKind,
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        collectTimings: Bool,
        selectionLocation: Int?,
        selectionLength: Int?,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        spState: OSSignpostIntervalState,
        tStart: UInt64,
        tLocked: UInt64
    ) -> ShellActionResponse {
        switch kind {
        case .refreshCandidates(let fallbackContext):
            if !state.session.isComposing {
                state.pendingDecodeJob?.markSuperseded()
                state.pendingDecodeJob = nil
                clearCompositionLocked(state: &state, builder: &builder)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                break
            }

            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)

            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                let decSp = InteractionSignposts.begin("EngineDecode", generation: state.generation, sequence: sequence)
                builder.cacheHit = true
                builder.candidateCount = cached.count
                state.normalPanel.set(cached, decodedRawCode: decodeCode)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                state.hasUnpresentedPanelUpdate = false
                builder.panelVersion = sequence
                presentActivePanelLocked(state: state, builder: &builder)
                emitDecodeSignpostEnd(
                    decSp,
                    decodeCode: decodeCode,
                    candidateCount: cached.count,
                    hitCache: true,
                    stageTimings: DecodeStageTimings()
                )
                break
            }

            var capturedEpoch = engineEpoch
            saveSessionLocked(state, id: sessionID)
            lock.unlock()

            var decodeNs: UInt64 = 0
            var engine: (any InputEngine)? = nil
            var preDecodeVersion: EngineCacheVersion? = nil
            var decodedResult: (candidates: [Candidate], stageTimings: DecodeStageTimings) = ([], DecodeStageTimings())

            for attempt in 0..<2 {
                let decSp = InteractionSignposts.begin("EngineDecode", generation: generation, sequence: sequence)
                let tDec0 = DispatchTime.now().uptimeNanoseconds
                engine = engineProvider()
                preDecodeVersion = engine?.cacheVersion
                decodedResult = performDecodeOutsideLock(
                    engine: engine,
                    decodeCode: decodeCode,
                    context: ctx,
                    limit: 210,
                    includePrefixes: true,
                    includeEmoji: true
                )
                decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0
                emitDecodeSignpostEnd(
                    decSp,
                    decodeCode: decodeCode,
                    candidateCount: decodedResult.candidates.count,
                    hitCache: false,
                    stageTimings: decodedResult.stageTimings
                )

                lock.lock()
                if engineEpoch == capturedEpoch {
                    break
                }
                // Engine swapped mid-decode: reject old-engine result and retry once against current epoch.
                guard let retryState = sessions[sessionID],
                      retryState.generation == generation,
                      (sequence == 0 || retryState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_sync_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                if attempt == 1 {
                    break
                }
                capturedEpoch = engineEpoch
                lock.unlock()
            }

            let epochMatches = (engineEpoch == capturedEpoch)
            if epochMatches {
                if let engine {
                    lastKnownEngine = engine
                }
                recordDecodeLatencyLocked(codeLength: decodeCode.count, decodeNs: decodeNs)
            }
            guard var freshState = sessions[sessionID],
                  freshState.generation == generation,
                  (sequence == 0 || freshState.lastSequence == sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_sync_decode")
                return .staleDropped(generation: generation, sequence: sequence)
            }
            if epochMatches,
               let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: decodeCode, context: ctx) {
                if freshState.prefixDecodeCache.count >= 64 {
                    freshState.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                freshState.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }
            freshState.normalPanel.set(decodedResult.candidates, decodedRawCode: decodeCode)
            freshState.latestDecodeSequence = sequence
            freshState.latestRenderedSequence = sequence
            freshState.hasUnpresentedPanelUpdate = false
            builder.decodeNs = decodeNs
            builder.stageTimings = decodedResult.stageTimings
            builder.candidateCount = decodedResult.candidates.count
            builder.cacheHit = false
            builder.panelVersion = sequence
            presentActivePanelLocked(state: freshState, builder: &builder)
            state = freshState

        case .commitAll(let fallbackContext, let trailingPunctuation, let timestamp):
            let remainingCode = state.session.remainingRawCode
            let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
            var fullDecoded: [Candidate]? = nil
            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: remainingCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                fullDecoded = cached
            } else {
                var capturedEpoch = engineEpoch
                saveSessionLocked(state, id: sessionID)
                lock.unlock()

                var engine: (any InputEngine)? = nil
                var decodedResult: (candidates: [Candidate], stageTimings: DecodeStageTimings) = ([], DecodeStageTimings())
                for attempt in 0..<2 {
                    engine = engineProvider()
                    decodedResult = performDecodeOutsideLock(
                        engine: engine,
                        decodeCode: remainingCode,
                        context: ctx,
                        limit: 5,
                        includePrefixes: false
                    )
                    lock.lock()
                    if engineEpoch == capturedEpoch || attempt == 1 {
                        break
                    }
                    guard let retryState = sessions[sessionID],
                          retryState.generation == generation,
                          (sequence == 0 || retryState.lastSequence == sequence) else {
                        lock.unlock()
                        InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_commit_decode")
                        return .staleDropped(generation: generation, sequence: sequence)
                    }
                    capturedEpoch = engineEpoch
                    lock.unlock()
                }
                if engineEpoch == capturedEpoch, let engine {
                    lastKnownEngine = engine
                }
                guard let freshState = sessions[sessionID],
                      freshState.generation == generation,
                      (sequence == 0 || freshState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "stale_after_commit_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                state = freshState
                fullDecoded = decodedResult.candidates
            }

            if let ch = trailingPunctuation {
                completePunctuationLocked(
                    ch: ch,
                    timestamp: timestamp,
                    fallbackContext: fallbackContext,
                    selectionLocation: selectionLocation,
                    selectionLength: selectionLength,
                    state: &state,
                    builder: &builder,
                    fullSpanOverride: fullDecoded,
                    sequence: sequence
                )
            } else {
                _ = commitAllCompositionLocked(
                    state: &state,
                    fallbackContext: fallbackContext,
                    builder: &builder,
                    fullSpanOverride: fullDecoded,
                    sequence: sequence
                )
            }
        }

        saveSessionLocked(state, id: sessionID)
        let timings = collectTimings ? makeEngineTimings(
            totalNs: DispatchTime.now().uptimeNanoseconds &- tStart,
            lockWaitNs: tLocked &- tStart,
            decodeNs: builder.decodeNs,
            stageTimings: builder.stageTimings,
            candidateCount: builder.candidateCount,
            cacheHit: builder.cacheHit,
            barrierWaited: builder.barrierWaited,
            barrierWaitNs: builder.barrierWaitNs,
            barrierTimedOut: builder.barrierTimedOut
        ) : nil
        let resp = makeResponse(
            from: builder,
            state: state,
            generation: generation,
            sequence: sequence,
            engineTimings: timings
        )
        lock.unlock()
        InteractionSignposts.end("EngineHandleKeyEvent", spState, detail: "consumed=\(builder.consumed) cands=\(builder.candidateCount)")
        return resp
    }

    func completeSyncDecodeForCommandOutsideLock(
        kind: PostMutationSyncDecodeKind,
        sessionID: String,
        generation: UInt64,
        sequence: UInt64,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        spState: OSSignpostIntervalState
    ) -> ShellActionResponse {
        switch kind {
        case .refreshCandidates(let fallbackContext):
            if !state.session.isComposing {
                state.pendingDecodeJob?.markSuperseded()
                state.pendingDecodeJob = nil
                clearCompositionLocked(state: &state, builder: &builder)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                builder.panelVersion = sequence
                break
            }

            state.pendingDecodeJob?.markSuperseded()
            state.pendingDecodeJob = nil
            let (decodeCode, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)

            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: decodeCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                state.normalPanel.set(cached, decodedRawCode: decodeCode)
                state.latestDecodeSequence = sequence
                state.latestRenderedSequence = sequence
                state.hasUnpresentedPanelUpdate = false
                builder.panelVersion = sequence
                presentActivePanelLocked(state: state, builder: &builder)
                break
            }

            var capturedEpoch = engineEpoch
            saveSessionLocked(state, id: sessionID)
            lock.unlock()

            var decodeNs: UInt64 = 0
            var engine: (any InputEngine)? = nil
            var preDecodeVersion: EngineCacheVersion? = nil
            var decodedResult: (candidates: [Candidate], stageTimings: DecodeStageTimings) = ([], DecodeStageTimings())

            for attempt in 0..<2 {
                let tDec0 = DispatchTime.now().uptimeNanoseconds
                engine = engineProvider()
                preDecodeVersion = engine?.cacheVersion
                decodedResult = performDecodeOutsideLock(
                    engine: engine,
                    decodeCode: decodeCode,
                    context: ctx,
                    limit: 210,
                    includePrefixes: true,
                    includeEmoji: true
                )
                decodeNs = DispatchTime.now().uptimeNanoseconds &- tDec0

                lock.lock()
                if engineEpoch == capturedEpoch || attempt == 1 {
                    break
                }
                guard let retryState = sessions[sessionID],
                      retryState.generation == generation,
                      (sequence == 0 || retryState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_sync_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                capturedEpoch = engineEpoch
                lock.unlock()
            }

            let epochMatches = (engineEpoch == capturedEpoch)
            if epochMatches {
                if let engine {
                    lastKnownEngine = engine
                }
                recordDecodeLatencyLocked(codeLength: decodeCode.count, decodeNs: decodeNs)
            }
            guard var freshState = sessions[sessionID],
                  freshState.generation == generation,
                  (sequence == 0 || freshState.lastSequence == sequence) else {
                lock.unlock()
                InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_sync_decode")
                return .staleDropped(generation: generation, sequence: sequence)
            }
            if epochMatches,
               let engine,
               preDecodeVersion == engine.cacheVersion,
               let cacheKey = makePrefixCacheKey(engine: engine, decodeCode: decodeCode, context: ctx) {
                if freshState.prefixDecodeCache.count >= 64 {
                    freshState.prefixDecodeCache.removeAll(keepingCapacity: true)
                }
                freshState.prefixDecodeCache[cacheKey] = decodedResult.candidates
            }
            freshState.normalPanel.set(decodedResult.candidates, decodedRawCode: decodeCode)
            freshState.latestDecodeSequence = sequence
            freshState.latestRenderedSequence = sequence
            freshState.hasUnpresentedPanelUpdate = false
            builder.panelVersion = sequence
            presentActivePanelLocked(state: freshState, builder: &builder)
            state = freshState

        case .commitAll(let fallbackContext, _, _):
            let remainingCode = state.session.remainingRawCode
            let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
            var fullDecoded: [Candidate]? = nil
            if let eng = lastKnownEngine,
               let cacheKey = makePrefixCacheKey(engine: eng, decodeCode: remainingCode, context: ctx),
               let cached = state.prefixDecodeCache[cacheKey] {
                fullDecoded = cached
            } else {
                var capturedEpoch = engineEpoch
                saveSessionLocked(state, id: sessionID)
                lock.unlock()

                var engine: (any InputEngine)? = nil
                var decodedResult: (candidates: [Candidate], stageTimings: DecodeStageTimings) = ([], DecodeStageTimings())
                for attempt in 0..<2 {
                    engine = engineProvider()
                    decodedResult = performDecodeOutsideLock(
                        engine: engine,
                        decodeCode: remainingCode,
                        context: ctx,
                        limit: 5,
                        includePrefixes: false
                    )
                    lock.lock()
                    if engineEpoch == capturedEpoch || attempt == 1 {
                        break
                    }
                    guard let retryState = sessions[sessionID],
                          retryState.generation == generation,
                          (sequence == 0 || retryState.lastSequence == sequence) else {
                        lock.unlock()
                        InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_commit_decode")
                        return .staleDropped(generation: generation, sequence: sequence)
                    }
                    capturedEpoch = engineEpoch
                    lock.unlock()
                }
                if engineEpoch == capturedEpoch, let engine {
                    lastKnownEngine = engine
                }
                guard let freshState = sessions[sessionID],
                      freshState.generation == generation,
                      (sequence == 0 || freshState.lastSequence == sequence) else {
                    lock.unlock()
                    InteractionSignposts.end("EngineHandleCommand", spState, detail: "stale_after_commit_decode")
                    return .staleDropped(generation: generation, sequence: sequence)
                }
                state = freshState
                fullDecoded = decodedResult.candidates
            }
            _ = commitAllCompositionLocked(
                state: &state,
                fallbackContext: fallbackContext,
                builder: &builder,
                fullSpanOverride: fullDecoded,
                sequence: sequence
            )
            state.pendingEnglishAutoSpace = false
        }

        saveSessionLocked(state, id: sessionID)
        let resp = makeResponse(
            from: builder,
            state: state,
            generation: generation,
            sequence: sequence
        )
        lock.unlock()
        InteractionSignposts.end("EngineHandleCommand", spState, detail: "ok")
        return resp
    }

    func applyBarrierTimeoutFallbackLocked(
        state: inout SessionState,
        timedOutJob: DecodeJob,
        fallbackContext: TypingContext?
    ) {
        if state.pendingDecodeJob?.id == timedOutJob.id {
            timedOutJob.markSuperseded()
            state.pendingDecodeJob = nil
        }
        let decodeCode = state.session.activeDecodeCode
        guard !decodeCode.isEmpty else { return }
        let currentMatchesCode = !state.normalPanel.candidates.isEmpty && state.normalPanel.decodedRawCode == decodeCode
        guard !currentMatchesCode else { return }

        let (_, ctx) = buildDecodeInputsLocked(state: &state, fallbackContext: fallbackContext)
        // Only run pure-CPU fallback (never ANE or slow mock engine) on barrier timeout.
        if let neural = lastKnownEngine as? NeuralEngine {
            let fallbackCands = neural.fallback.decode(
                rawCode: decodeCode,
                context: ctx,
                limit: 210,
                includePrefixes: true
            )
            if !fallbackCands.isEmpty {
                state.normalPanel.set(fallbackCands, decodedRawCode: decodeCode, isFallbackOnly: true)
                state.hasUnpresentedPanelUpdate = true
                return
            }
        }
        state.normalPanel.set(Self.fallbackCandidates(rawCode: decodeCode), decodedRawCode: decodeCode, isFallbackOnly: true)
        state.hasUnpresentedPanelUpdate = true
    }

    // MARK: - Per-Bucket Adaptive Sync-Wait Budget

    func recordDecodeLatencyLocked(codeLength: Int, decodeNs: UInt64) {
        let bucket = DecodeLengthBucket.bucket(forLength: codeLength)
        let decodeMs = Double(decodeNs) / 1_000_000.0
        if var existing = adaptiveDecodeStatsByBucket[bucket] {
            let alpha = Self.adaptiveSyncWaitEWMAAlpha
            existing.ewmaDecodeMs = alpha * decodeMs + (1.0 - alpha) * existing.ewmaDecodeMs
            existing.sampleCount += 1
            adaptiveDecodeStatsByBucket[bucket] = existing
        } else {
            adaptiveDecodeStatsByBucket[bucket] = AdaptiveDecodeBucketStats(
                ewmaDecodeMs: decodeMs,
                sampleCount: 1
            )
        }
    }

    func adaptiveSyncWaitBudgetSecondsLocked(forCodeLength length: Int) -> TimeInterval {
        let bucket = DecodeLengthBucket.bucket(forLength: length)
        guard let stats = adaptiveDecodeStatsByBucket[bucket],
              stats.sampleCount >= Self.adaptiveSyncWaitWarmupSamples else {
            return Self.fastSyncWaitBudgetSeconds
        }
        return stats.ewmaDecodeMs > Self.adaptiveSyncWaitThresholdMs ? 0.0 : Self.fastSyncWaitBudgetSeconds
    }

    func isJobSuperseded(sessionID: String, generation: UInt64, sequence: UInt64, engineEpoch jobEpoch: UInt64? = nil) -> Bool {
        lock.withLock {
            if let jobEpoch, engineEpoch != jobEpoch {
                return true
            }
            if generation > 0 {
                let currentGen = activeGenerationBySession[sessionID] ?? 0
                if generation != currentGen {
                    return true
                }
            }
            guard let state = sessions[sessionID] else {
                return true
            }
            if generation > 0 && state.generation != generation {
                return true
            }
            guard let pending = state.pendingDecodeJob else {
                return true
            }
            return pending.generation != generation || pending.sequence != sequence || pending.isSuperseded
        }
    }

    func performDecodeOutsideLock(
        engine: (any InputEngine)?,
        decodeCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        includeEmoji: Bool = false,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> (candidates: [Candidate], stageTimings: DecodeStageTimings) {
        guard let engine else {
            return (Self.fallbackCandidates(rawCode: decodeCode), DecodeStageTimings())
        }
        let rawCandidates: [Candidate]
        let stageTimings: DecodeStageTimings
        if let neural = engine as? NeuralEngine {
            let (cands, st) = neural.decodeWithTimings(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes,
                isCancelled: isCancelled
            )
            rawCandidates = cands
            stageTimings = st
        } else if let lex = engine as? LexiconEngine {
            let (cands, st) = lex.decodeWithTimings(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes
            )
            rawCandidates = cands
            stageTimings = st
        } else {
            rawCandidates = engine.decode(
                rawCode: decodeCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes
            )
            stageTimings = DecodeStageTimings()
        }

        guard includeEmoji,
              !rawCandidates.isEmpty,
              lock.withLock({ settings.enableEmojiSuggestions }),
              let emojiLexicon = emojiLexiconProvider(),
              !emojiLexicon.isEmpty else {
            return (rawCandidates, stageTimings)
        }
        let expanded = EmojiCandidateExpander.expand(
            candidates: rawCandidates,
            rawCode: decodeCode,
            lexicon: emojiLexicon
        )
        return (expanded, stageTimings)
    }

    func buildAwaitCandidatesResponse(for request: AwaitCandidatesRequest) -> ShellActionResponse {
        lock.lock()
        defer { lock.unlock() }
        let currentGen = activeGenerationBySession[request.sessionID] ?? 0
        guard let state = sessions[request.sessionID],
              (request.generation == 0 || (request.generation == currentGen && state.generation == request.generation)),
              state.session.isComposing,
              state.latestDecodeSequence == request.sequence,
              state.latestRenderedSequence == request.sequence else {
            return .staleDropped(generation: request.generation, sequence: request.sequence)
        }
        return buildAwaitCandidatesResponseLocked(state: state, request: request)
    }

    func buildAwaitCandidatesResponseLocked(
        state: SessionState,
        request: AwaitCandidatesRequest
    ) -> ShellActionResponse {
        let texts = state.normalPanel.candidates.map(\.text)
        let panel = CandidatePanelUpdate(
            visible: !texts.isEmpty,
            candidates: texts,
            selectedIndex: state.normalPanel.selectedIndex,
            isExpanded: state.normalPanel.isExpanded
        )
        let timings = (request.collectTimings && state.lastCompletedDecodeSequence == request.sequence)
            ? state.lastCompletedDecodeTimings
            : nil
        return ShellActionResponse(
            consumed: true,
            isComposing: state.session.isComposing,
            commits: [],
            markedText: nil,
            candidatePanel: panel,
            contextBufferCommands: [],
            resetCursorRect: false,
            generation: request.generation,
            sequence: request.sequence,
            droppedStale: false,
            candidatesPending: false,
            panelVersion: request.sequence,
            engineTimings: timings
        )
    }

    func applyPassThroughLocked(
        event: ShellKeyEvent,
        state: inout SessionState,
        builder: inout ResponseBuilder
    ) {
        let hasShift = event.modifiers.contains(.shift)
        let hasControl = event.modifiers.contains(.control)
        let hasOption = event.modifiers.contains(.option)
        let hasCommand = event.modifiers.contains(.command)
        let hasCapsLock = event.modifiers.contains(.capsLock)

        if !state.session.isComposing,
           settings.enablePanguSpacing,
           !hasShift, !hasCommand, !hasControl, !hasOption, !hasCapsLock,
           event.characters.count == 1,
           let digit = event.characters.first,
           digit.isASCII && digit.isNumber,
           let preceding = event.context?.precedingText,
           !preceding.isEmpty {
            let formatted = currentFormatterLocked().formatForCommit(
                candidateText: String(digit),
                precedingText: preceding,
                pendingEnglishAutoSpace: false
            )
            if formatted != String(digit) {
                state.punctuationFlipState.reset()
                state.pendingEnglishAutoSpace = false
                state.lastLearnedCommit = nil
                builder.commits.append(CommitTextAction(text: formatted))
                builder.contextBufferCommands.append(.append(formatted))
                builder.consumed = true
                return
            }
        }

        state.punctuationFlipState.reset()
        let effect = CompositionKeyRouter.passThroughEffect(
            keyCode: event.keyCode,
            characters: event.characters,
            hasCommand: hasCommand,
            hasControl: hasControl,
            hasOption: hasOption
        )
        if effect.clearsPendingEnglishAutoSpace {
            state.pendingEnglishAutoSpace = false
        }
        if effect.triggersBackspaceUndo {
            handlePostCommitBackspaceUndoLocked(state: &state)
        } else {
            state.lastLearnedCommit = nil
        }
        if effect.resetsQuoteState {
            state.quoteState.reset()
        }
        switch effect.sessionBufferUpdate {
        case .none:
            break
        case .clear:
            builder.contextBufferCommands.append(.clear)
        case .deleteLast(let count):
            builder.contextBufferCommands.append(.deleteLast(count))
        case .append(let text):
            builder.contextBufferCommands.append(.append(text))
        }
        builder.consumed = false
    }

    func completePunctuationLocked(
        ch: Character,
        timestamp: TimeInterval,
        fallbackContext: TypingContext?,
        selectionLocation: Int?,
        selectionLength: Int?,
        state: inout SessionState,
        builder: inout ResponseBuilder,
        fullSpanOverride: [Candidate]? = nil,
        sequence: UInt64
    ) {
        let wasComposing = state.session.isComposing
        var postCommitContext = fallbackContext ?? state.sessionBaseContext ?? TypingContext()
        if wasComposing {
            let baseCtx = state.sessionBaseContext ?? fallbackContext ?? TypingContext()
            let committedOutput = commitAllCompositionLocked(
                state: &state,
                fallbackContext: fallbackContext,
                builder: &builder,
                fullSpanOverride: fullSpanOverride,
                sequence: sequence
            )
            postCommitContext = baseCtx.appendingPrecedingText(committedOutput)
            state.punctuationFlipState.reset()
        }
        state.pendingEnglishAutoSpace = false

        let armedEmitted = state.punctuationFlipState.emitted
        if settings.enablePunctuationTapFlip,
           !wasComposing,
           let selLoc = selectionLocation,
           let selLen = selectionLength,
           selLen == 0,
           (state.punctuationFlipState.expectedSelectionLocation != nil || fallbackContext != nil),
           let flip = state.punctuationFlipState.tryFlip(
               key: ch,
               now: timestamp,
               currentSelectionLocation: selLoc,
               precedingText: fallbackContext?.precedingText
           ),
           selLoc >= flip.deleteCount {
            builder.commits.append(
                CommitTextAction(
                    text: flip.replacement,
                    replaceBackwardCount: flip.deleteCount,
                    expectedReplacedText: armedEmitted
                )
            )
            builder.contextBufferCommands.append(.deleteLast(flip.deleteCount))
            builder.contextBufferCommands.append(.append(flip.replacement))
            if settings.enableFrictionLogging {
                frictionLogger?.log(
                    type: .punctuationFlip,
                    context: postCommitContext,
                    rawCode: String(ch),
                    chosenText: flip.replacement
                )
            }
            builder.consumed = true
            return
        }

        let punct = currentFormatterLocked().formatPunctuation(
            ch,
            precedingText: postCommitContext.precedingText,
            quoteState: &state.quoteState,
            appPrior: postCommitContext.appPrior
        )
        builder.commits.append(CommitTextAction(text: punct))
        builder.contextBufferCommands.append(.append(punct))
        engineProvider()?.prewarmContext(postCommitContext.appendingPrecedingText(punct).precedingText)
        if settings.enablePunctuationTapFlip {
            let expectedSelectionLoc: Int? = (!wasComposing && selectionLocation != nil)
                ? selectionLocation.map { $0 + punct.utf16.count }
                : nil
            state.punctuationFlipState.record(
                key: ch,
                emitted: punct,
                timestamp: timestamp,
                expectedSelectionLocation: expectedSelectionLoc
            )
        } else {
            state.punctuationFlipState.reset()
        }
        builder.consumed = true
    }

    func buildDecodeInputsLocked(
        state: inout SessionState,
        fallbackContext: TypingContext?
    ) -> (decodeCode: String, context: TypingContext) {
        let formatter = currentFormatterLocked()
        let lockedPrefix = state.session.lockedText(formatter: formatter)
        let baseCtx: TypingContext
        if let cached = state.sessionBaseContext {
            baseCtx = cached
        } else {
            let captured = fallbackContext ?? TypingContext()
            state.sessionBaseContext = captured
            baseCtx = captured
        }
        var ctx = baseCtx.appendingPrecedingText(lockedPrefix)
        if ctx.workspaceCollidingTokens.isEmpty {
            let colliding = workspaceCollidingProvider()
            if !colliding.isEmpty {
                ctx = ctx.withWorkspaceColliding(colliding)
            }
        }
        return (state.session.activeDecodeCode, ctx)
    }

    func makePrefixCacheKey(
        engine: any InputEngine,
        decodeCode: String,
        context: TypingContext
    ) -> PrefixDecodeCacheKey? {
        engine.cacheVersion.map { ver in
            PrefixDecodeCacheKey(
                rawCode: decodeCode,
                precedingText: context.precedingText,
                appPrior: context.appPrior,
                workspaceCollidingTokens: context.workspaceCollidingTokens,
                limit: 210,
                includePrefixes: true,
                cacheVersion: ver
            )
        }
    }

    func emitDecodeSignpostEnd(
        _ decSp: OSSignpostIntervalState,
        decodeCode: String,
        candidateCount: Int,
        hitCache: Bool,
        cancelled: Bool = false,
        stageTimings st: DecodeStageTimings
    ) {
        let s1aMs = Double(st.stage1AneNs) / 1_000_000.0
        let s1bMs = Double(st.stage1BeamNs) / 1_000_000.0
        let fbwMs = Double(st.fallbackWaitNs) / 1_000_000.0
        let rescMs = Double(st.rescorerNs) / 1_000_000.0
        let prkMs = Double(st.postRankNs) / 1_000_000.0
        let pfxMs = Double(st.prefixNs) / 1_000_000.0
        #if os(macOS)
        let qosRaw = qos_class_self().rawValue
        #else
        let qosRaw: UInt32 = 0
        #endif
        var decDetail = String(
            format: "len=%d cands=%d cache_hit=%d cancelled=%d s1a=%.1f s1b=%.1f fbw=%.1f resc=%.1f prk=%.1f pfx=%.1f qos=0x%x",
            decodeCode.count, candidateCount, hitCache ? 1 : 0, cancelled ? 1 : 0, s1aMs, s1bMs, fbwMs, rescMs, prkMs, pfxMs, qosRaw
        )
        if let rs = st.rescorerStats {
            decDetail += " bucket=\(rs.bucketName)(\(rs.bucketSeqLen):\(rs.bucketMaxEdges)) P=\(rs.prefixTokens) nodes=\(rs.usedNodes) edges=\(rs.usedEdges) chunks=\(rs.chunkCount)"
        }
        InteractionSignposts.end("EngineDecode", decSp, detail: decDetail)
    }

    func makeEngineTimings(
        totalNs: UInt64,
        lockWaitNs: UInt64,
        decodeNs: UInt64,
        stageTimings: DecodeStageTimings,
        candidateCount: Int,
        cacheHit: Bool,
        barrierWaited: Bool = false,
        barrierWaitNs: UInt64 = 0,
        barrierTimedOut: Bool = false
    ) -> EngineHandleTimings {
        EngineHandleTimings(
            totalUs: Double(totalNs) / 1_000.0,
            lockWaitUs: Double(lockWaitNs) / 1_000.0,
            decodeUs: Double(decodeNs) / 1_000.0,
            stage1AneUs: Double(stageTimings.stage1AneNs) / 1_000.0,
            stage1BeamUs: Double(stageTimings.stage1BeamNs) / 1_000.0,
            rescorerUs: Double(stageTimings.rescorerNs) / 1_000.0,
            postRankUs: Double(stageTimings.postRankNs) / 1_000.0,
            prefixUs: Double(stageTimings.prefixNs) / 1_000.0,
            candidateCount: candidateCount,
            cacheHit: cacheHit,
            rescorerBucket: stageTimings.rescorerStats?.bucketName,
            rescorerPrefixTokens: stageTimings.rescorerStats?.prefixTokens,
            rescorerUsedNodes: stageTimings.rescorerStats?.usedNodes,
            rescorerUsedEdges: stageTimings.rescorerStats?.usedEdges,
            rescorerChunkCount: stageTimings.rescorerStats?.chunkCount,
            barrierWaited: barrierWaited,
            barrierWaitUs: Double(barrierWaitNs) / 1_000.0,
            barrierTimedOut: barrierTimedOut
        )
    }
}
