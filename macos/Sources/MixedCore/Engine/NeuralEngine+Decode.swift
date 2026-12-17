import Foundation

extension NeuralEngine {
    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15, includePrefixes: Bool) -> [Candidate] {
        decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: nil, featureRecords: nil, isCancelled: nil)
    }

    public func decodeWithTimings(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool = false,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> (candidates: [Candidate], timings: DecodeStageTimings) {
        var timings = DecodeStageTimings()
        let cands = decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: &timings, trace: nil, featureRecords: nil, isCancelled: isCancelled)
        return (cands, timings)
    }

    public func decodeWithTrace(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool = false
    ) -> (candidates: [Candidate], timings: DecodeStageTimings, trace: DecodeTrace) {
        var timings = DecodeStageTimings()
        var trace = DecodeTrace(
            rawCode: rawCode,
            precedingContext: context.precedingText,
            rescorerBudget: rescorer?.batchSize ?? 8
        )
        let cands = decodeCore(
            rawCode: rawCode,
            context: context,
            limit: limit,
            includePrefixes: includePrefixes,
            timings: &timings,
            trace: &trace,
            featureRecords: nil,
            isCancelled: nil
        )
        return (cands, timings, trace)
    }

    public func decodeWithFeatures(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool = false,
        captureTrace: Bool = false
    ) -> (candidates: [Candidate], timings: DecodeStageTimings, trace: DecodeTrace?, features: [CandidateFeatureRecord]) {
        var timings = DecodeStageTimings()
        var records: [CandidateFeatureRecord] = []
        if captureTrace {
            var trace = DecodeTrace(
                rawCode: rawCode,
                precedingContext: context.precedingText,
                rescorerBudget: rescorer?.batchSize ?? 8
            )
            let cands = decodeCore(
                rawCode: rawCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes,
                timings: &timings,
                trace: &trace,
                featureRecords: &records,
                isCancelled: nil
            )
            return (cands, timings, trace, records)
        } else {
            let cands = decodeCore(
                rawCode: rawCode,
                context: context,
                limit: limit,
                includePrefixes: includePrefixes,
                timings: &timings,
                trace: nil,
                featureRecords: &records,
                isCancelled: nil
            )
            return (cands, timings, nil, records)
        }
    }

    /// Clean 4-stage neural decode orchestrator:
    /// 1. Stage-1 ANE + Beam + Lattice & parallel LexiconFallback
    /// 2. `CandidatePoolBuilder` (single-pass Pangu, single-pass CanonicalCasing, semantic dedup, lattice alignment)
    /// 3. `RescorerBatchSelector` + Stage-2 Hunyuan-0.5B Packed-Trie Rescoring (with Early-Exit)
    /// 4. `CandidateRanker` (single linear formula + R1/R2/R3 hard rules)
    private func decodeCore(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        timings: UnsafeMutablePointer<DecodeStageTimings>?,
        trace: UnsafeMutablePointer<DecodeTrace>?,
        featureRecords: UnsafeMutablePointer<[CandidateFeatureRecord]>?,
        isCancelled: (@Sendable () -> Bool)?
    ) -> [Candidate] {
        #if canImport(CoreML)
        guard !rawCode.isEmpty, rawCode.count <= Self.maxKeys else {
            return decodeViaFallback(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: timings, trace: trace, stageLabel: "fallback")
        }

        if InputTokenRules.isExplicitAllUppercaseAscii(rawCode) {
            let out = [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )]
            if let trace {
                trace.pointee.record(stage: "final", candidates: out.map {
                    StageCandidateSnapshot(text: $0.text, score: $0.score, source: "explicitUpperFastPath", consumedCodeLength: $0.consumedCodeLength)
                })
            }
            return out
        }

        if rawCode.count == 1 {
            let out = decodeSingleKey(rawCode: rawCode, context: context, limit: limit, timings: timings, isCancelled: isCancelled)
            if let trace {
                trace.pointee.record(stage: "final", candidates: out.map {
                    StageCandidateSnapshot(text: $0.text, score: $0.score, source: "singleKey", consumedCodeLength: $0.consumedCodeLength)
                })
            }
            return out
        }

        if isCancelled?() == true { return [] }

        // 1. Overlap lightweight LexiconFallbackDecoder with Stage-1 ANE + Beam + Lattice.
        final class FallbackBox: @unchecked Sendable { var result: [Candidate] = [] }
        let fbBox = FallbackBox()
        let fbGroup = DispatchGroup()
        let fbLimit = (rawCode.count <= 4) ? max(limit, 24) : min(max(limit, 16), 24)
        fbGroup.enter()
        parallelFallbackQueue.async { [fallback] in
            fbBox.result = fallback.decode(rawCode: rawCode, context: context, limit: fbLimit, includePrefixes: false)
            fbGroup.leave()
        }

        let (rawBeamCands, lattice) = runDecoderAndFSAWithLattice(rawCode: rawCode, context: context.precedingText, beamSize: 20, timings: timings)
        let tWait0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        fbGroup.wait()
        if let timings { timings.pointee.fallbackWaitNs = DispatchTime.now().uptimeNanoseconds &- tWait0 }

        let fallbackFullSpan = fbBox.result
        if let trace {
            trace.pointee.record(stage: "rawBeam", candidates: rawBeamCands.map {
                StageCandidateSnapshot(text: $0.text, score: $0.decoderScore, source: $0.nEdits > 0 ? "neuralSubEdit" : "neuralDecoder", nEdits: Int($0.nEdits), consumedCodeLength: $0.consumedCodeLength)
            })
            trace.pointee.record(stage: "fallback", candidates: fallbackFullSpan.map {
                StageCandidateSnapshot(text: $0.text, score: $0.score, source: "lexiconFallback", consumedCodeLength: $0.consumedCodeLength)
            })
        }

        guard !rawBeamCands.isEmpty else {
            return decodeViaFallback(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: trace, stageLabel: "lexiconFallback")
        }

        // 2. Collect, Pangu-normalize, canonical-case (ONCE), semantically deduplicate, and align `s1`.
        let tCollect0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let memSnap = userMemory.snapshot()
        let rawLower = rawCode.lowercased()
        var unknownEnCache: [String: Bool] = [:]
        @inline(__always)
        func cachedHasUnknownEn(_ text: String) -> Bool {
            if let hit = unknownEnCache[text] { return hit }
            let val = hasUnknownEnglishToken(text, rawCode: rawCode)
            unknownEnCache[text] = val
            return val
        }

        var proposals = CandidatePoolBuilder.collect(
            rawBeamCands: rawBeamCands,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: rawCode,
            rawLower: rawLower,
            context: context,
            memSnap: memSnap,
            formatter: fallback.decoder.formatter,
            resolveCasing: { [fallback] text, segs in
                CanonicalCasingResolver.resolve(
                    text: text,
                    rawCode: rawCode,
                    lexicon: fallback.lexicon,
                    mmapLexicon: fallback.mmapLexicon,
                    userMemory: memSnap,
                    segments: segs
                )
            },
            isMalformedEn: { [self] text in hasMalformedEnglishCasing(text, rawCode: rawCode) },
            hasUnknownEn: cachedHasUnknownEn,
            alignWithLattice: { text in lattice?.scoreAligned(text) }
        )

        guard !proposals.isEmpty else {
            return decodeViaFallback(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: trace, stageLabel: "lexiconFallback")
        }

        if let trace {
            trace.pointee.record(stage: "sanitized", candidates: proposals.map {
                StageCandidateSnapshot(text: $0.text, score: $0.s1 ?? -99.0, source: $0.origin.contains(.beam) ? "neuralDecoder" : "lexicon", nEdits: $0.edits, consumedCodeLength: $0.consumed)
            })
        }

        // 3. Select up to `rescorerBudget` proposals for Stage-2 Hunyuan-0.5B rescoring.
        let rescorerBudget = rescorer?.batchSize ?? 8
        let allowRescorer = rawCode.count >= 3 || (rawCode.count == 2 && !context.precedingText.isEmpty)
        let fallbackTopIsFuzzy = (fallbackFullSpan.first?.fuzzyPenalty ?? 0.0) < -0.01
        let selection = RescorerBatchSelector.select(
            proposals: proposals,
            budget: rescorerBudget,
            rawCode: rawCode,
            rawLower: rawLower,
            context: context,
            memSnap: memSnap,
            fallbackTopIsFuzzy: fallbackTopIsFuzzy,
            allowRescorer: allowRescorer
        )
        if let timings { timings.pointee.sanitizeMergeNs = DispatchTime.now().uptimeNanoseconds &- tCollect0 }

        let selectedSet = Set(selection.selectedIndices)
        if let trace {
            trace.pointee.rescorerBudget = rescorerBudget
            var orderedPool: [StageCandidateSnapshot] = []
            orderedPool.reserveCapacity(proposals.count)
            for idx in selection.selectedIndices {
                let p = proposals[idx]
                orderedPool.append(StageCandidateSnapshot(text: p.text, score: p.s1 ?? -99.0, source: p.edits > 0 ? "fuzzy" : "selected", nEdits: p.edits, consumedCodeLength: p.consumed))
            }
            for (idx, p) in proposals.enumerated() where !selectedSet.contains(idx) {
                orderedPool.append(StageCandidateSnapshot(text: p.text, score: p.s1 ?? -99.0, source: "tail", nEdits: p.edits, consumedCodeLength: p.consumed))
            }
            trace.pointee.record(stage: "mergedPool", candidates: orderedPool)
        }

        if isCancelled?() == true { return [] }

        var rescorerRan = false
        let tRes0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        if let rescorer, allowRescorer, selection.selectedIndices.count >= 2, !selection.shouldSkipRescorer {
            var stats: RescorerCallStats? = nil
            let textsToScore = selection.selectedIndices.map { proposals[$0].text }
            if let rScores = rescorer.scoreCandidates(context: context.precedingText, candidates: textsToScore, stats: &stats) {
                rescorerRan = true
                for i in 0..<min(selection.selectedIndices.count, rScores.count) {
                    proposals[selection.selectedIndices[i]].s2 = rScores[i]
                }
                if let timings { timings.pointee.rescorerStats = stats }
                if let trace {
                    trace.pointee.record(stage: "rescored", candidates: (0..<min(selection.selectedIndices.count, rScores.count)).map { i in
                        let p = proposals[selection.selectedIndices[i]]
                        return StageCandidateSnapshot(text: p.text, score: p.s1 ?? -99.0, source: "neuralRescorer", nEdits: p.edits, rescorerScore: rScores[i], consumedCodeLength: p.consumed)
                    })
                }
            }
        }
        if let timings { timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0 }

        // 4. Unified linear scoring + R1/R2/R3 hard rules (no second casing pass needed).
        let tPost0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let ranked = CandidateRanker.rank(
            proposals: proposals,
            selectedSet: selectedSet,
            rescorerRan: rescorerRan,
            skippedEarlyExit: selection.shouldSkipRescorer,
            rawCode: rawCode,
            context: context,
            calibrator: calibrator,
            featureRecords: featureRecords
        )

        let result: [Candidate] = ranked.prefix(limit).map { entry in
            let p = entry.proposal
            let source: CandidateSource = (p.s2 != nil) ? .neuralRescorer : (p.origin.contains(.beam) ? .neuralDecoder : .lexicon)
            return Candidate(
                text: p.text,
                rawCode: rawCode,
                score: entry.score,
                source: source,
                segments: p.segments,
                consumedCodeLength: p.consumed,
                fuzzyPenalty: p.edits > 0 ? -1.0 : 0.0
            )
        }
        if let timings { timings.pointee.postRankNs = DispatchTime.now().uptimeNanoseconds &- tPost0 }

        if let trace {
            trace.pointee.record(stage: "postRanked", candidates: ranked.prefix(20).map {
                StageCandidateSnapshot(text: $0.proposal.text, score: $0.score, source: $0.isRescored ? "neuralRescorer" : "neuralDecoder", tier: $0.bucket, consumedCodeLength: $0.proposal.consumed)
            })
            let finalSnaps = result.prefix(20).map {
                StageCandidateSnapshot(text: $0.text, score: $0.score, source: "\($0.source)", consumedCodeLength: $0.consumedCodeLength)
            }
            trace.pointee.record(stage: "casingResolved", candidates: finalSnaps)
        }

        if includePrefixes, rawCode.count >= 3 {
            let tPref0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
            let prefixFallback = fallback.decoder.interleavePrefixCandidates(rawCode: rawCode, context: context, fullSpanCandidates: result, limit: limit)
            if let timings { timings.pointee.prefixNs = DispatchTime.now().uptimeNanoseconds &- tPref0 }
            if let trace {
                trace.pointee.record(stage: "final", candidates: prefixFallback.prefix(20).map {
                    StageCandidateSnapshot(text: $0.text, score: $0.score, source: "\($0.source)", consumedCodeLength: $0.consumedCodeLength)
                })
            }
            return prefixFallback
        }

        if let trace {
            trace.pointee.record(stage: "final", candidates: result.prefix(20).map {
                StageCandidateSnapshot(text: $0.text, score: $0.score, source: "\($0.source)", consumedCodeLength: $0.consumedCodeLength)
            })
        }
        return result
        #else
        return fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        #endif
    }

    #if canImport(CoreML)
    private func decodeViaFallback(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        timings: UnsafeMutablePointer<DecodeStageTimings>?,
        trace: UnsafeMutablePointer<DecodeTrace>?,
        stageLabel: String
    ) -> [Candidate] {
        let out: [Candidate]
        if let timings {
            let (cands, fbTimings) = fallback.decodeWithTimings(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
            timings.pointee = fbTimings
            out = cands
        } else {
            out = fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }
        if let trace {
            let snaps = out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: stageLabel, consumedCodeLength: $0.consumedCodeLength) }
            if stageLabel == "fallback" { trace.pointee.record(stage: "fallback", candidates: snaps) }
            trace.pointee.record(stage: "final", candidates: snaps)
        }
        return out
    }

    func decodeSingleKey(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        timings: UnsafeMutablePointer<DecodeStageTimings>? = nil,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> [Candidate] {
        let tFb0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let base = fallback.decode(rawCode: rawCode, context: context, limit: max(limit, 12), includePrefixes: false)
        if let timings {
            let dt = DispatchTime.now().uptimeNanoseconds &- tFb0
            timings.pointee.fallbackWaitNs = dt
            timings.pointee.dpNs = dt
        }
        guard base.count >= 2 else { return Array(base.prefix(limit)) }

        let trimmedCtx = context.precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedCtx.isEmpty, let rescorer else {
            return Array(base.prefix(limit))
        }

        let memSnap = userMemory.snapshot()
        let rawLower = rawCode.lowercased()
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasUserPref = !userBoosts.isEmpty || memSnap.mayHaveMarginCode(length: 1)
        if hasUserPref {
            return Array(base.prefix(limit))
        }
        if isCancelled?() == true { return [] }

        let tRes0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let scoreN = min(base.count, rescorer.batchSize)
        var stats: RescorerCallStats? = nil
        guard let lmScores = rescorer.scoreCandidates(
            context: trimmedCtx,
            candidates: base.prefix(scoreN).map(\.text),
            stats: &stats
        ), lmScores.count == scoreN, let maxLM = lmScores.max() else {
            if let timings {
                timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0
                timings.pointee.rescorerStats = stats
            }
            return Array(base.prefix(limit))
        }
        if let timings {
            timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0
            timings.pointee.rescorerStats = stats
        }

        let tPost0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let baseTop = base[0].score
        var rescored: [(cand: Candidate, score: Double, forgotten: Bool, idx: Int)] = []
        rescored.reserveCapacity(base.count)
        for (i, c) in base.enumerated() {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: c.text)
            let priorNorm = c.score - baseTop
            let isAsciiSingle = (c.text.count == 1 && (c.text.first?.isASCII ?? false))
            var combined: Double
            if i < scoreN {
                let lmDelta = lmScores[i] - maxLM
                combined = 0.55 * priorNorm + 0.55 * lmDelta - (isAsciiSingle ? 2.5 : 0.0)
            } else {
                combined = priorNorm - 6.0
            }
            if forgotten { combined -= 50.0 }
            rescored.append((c, combined, forgotten, i))
        }
        rescored.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.idx < $1.idx
        }
        if let timings { timings.pointee.postRankNs = DispatchTime.now().uptimeNanoseconds &- tPost0 }
        return Array(rescored.prefix(limit).map(\.cand))
    }
    #endif
}
