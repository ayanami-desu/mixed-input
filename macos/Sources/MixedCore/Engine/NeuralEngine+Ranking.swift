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

        if SafetyPolicy.isExplicitAllUppercaseAscii(rawCode) {
            let out = [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )]
            if let trace {
                let snaps = out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "explicitUpperFastPath", consumedCodeLength: $0.consumedCodeLength) }
                trace.pointee.record(stage: "final", candidates: snaps)
            }
            return out
        }

        if rawCode.count == 1 {
            let out = decodeSingleKey(rawCode: rawCode, context: context, limit: limit, timings: timings, isCancelled: isCancelled)
            if let trace {
                let snaps = out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "singleKey", consumedCodeLength: $0.consumedCodeLength) }
                trace.pointee.record(stage: "final", candidates: snaps)
            }
            return out
        }

        if isCancelled?() == true { return [] }

        // Overlap lightweight LexiconFallbackDecoder with Stage-1 ANE inference.
        final class FallbackBox: @unchecked Sendable { var result: [Candidate] = [] }
        let fbBox = FallbackBox()
        let fbGroup = DispatchGroup()
        let fbLimit = (rawCode.count <= 4) ? max(limit, 24) : min(max(limit, 16), 24)
        fbGroup.enter()
        parallelFallbackQueue.async { [fallback] in
            fbBox.result = fallback.decode(rawCode: rawCode, context: context, limit: fbLimit, includePrefixes: false)
            fbGroup.leave()
        }

        let rawFsaCands = runDecoderAndFSA(rawCode: rawCode, context: context.precedingText, beamSize: 20, timings: timings)
        let tWait0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        fbGroup.wait()
        if let timings { timings.pointee.fallbackWaitNs = DispatchTime.now().uptimeNanoseconds &- tWait0 }

        if let trace {
            trace.pointee.record(stage: "rawBeam", candidates: rawFsaCands.map {
                StageCandidateSnapshot(text: $0.text, score: $0.decoderScore, source: $0.nEdits > 0 ? "neuralSubEdit" : "neuralDecoder", nEdits: Int($0.nEdits), consumedCodeLength: $0.consumedCodeLength)
            })
            trace.pointee.record(stage: "fallback", candidates: fbBox.result.map {
                StageCandidateSnapshot(text: $0.text, score: $0.score, source: "lexiconFallback", consumedCodeLength: $0.consumedCodeLength)
            })
        }

        guard !rawFsaCands.isEmpty else {
            return decodeViaFallback(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: trace, stageLabel: "lexiconFallback")
        }

        let tSan0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let memSnap = userMemory.snapshot()
        let allSanitizedFsa = sanitizeAndDeduplicateFsaCandidates(rawFsaCands, rawCode: rawCode, userMemory: memSnap)
        if let trace {
            trace.pointee.record(stage: "sanitized", candidates: allSanitizedFsa.map {
                StageCandidateSnapshot(text: $0.text, score: $0.decoderScore, source: $0.nEdits > 0 ? "neuralSubEdit" : "neuralDecoder", nEdits: Int($0.nEdits), consumedCodeLength: $0.consumedCodeLength)
            })
        }
        let fsaCands = allSanitizedFsa.filter { $0.nEdits == 0 }
        let subEditFsa = allSanitizedFsa.filter { $0.nEdits > 0 }
        guard !fsaCands.isEmpty else {
            return decodeViaFallback(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: trace, stageLabel: "lexiconFallback")
        }

        var unknownEnCache: [String: Bool] = [:]
        @inline(__always)
        func cachedHasUnknownEn(_ text: String) -> Bool {
            if let hit = unknownEnCache[text] { return hit }
            let val = hasUnknownEnglishToken(text, rawCode: rawCode)
            unknownEnCache[text] = val
            return val
        }

        let rawLower = rawCode.lowercased()
        let rescorerBudget = rescorer?.batchSize ?? 8
        let fallbackFullSpan = fbBox.result
        let mergeResult = CandidateMerger.merge(
            fsaCands: fsaCands,
            subEditFsa: subEditFsa,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: rawCode,
            rawLower: rawLower,
            context: context,
            memSnap: memSnap,
            rescorerBudget: rescorerBudget,
            hasUnknownEn: cachedHasUnknownEn,
            userContextMargin: { [self] code, text, segs in
                userContextMargin(rawCode: code, candidateText: text, segments: segs, context: context, snapshot: memSnap)
            }
        )
        if let timings { timings.pointee.sanitizeMergeNs = DispatchTime.now().uptimeNanoseconds &- tSan0 }

        let mergedFsa = mergeResult.mergedFsa
        if let trace {
            trace.pointee.rescorerBudget = rescorerBudget
            trace.pointee.record(stage: "mergedPool", candidates: mergedFsa.map {
                StageCandidateSnapshot(text: $0.text, score: $0.decoderScore, source: $0.nEdits > 0 ? "neuralSubEdit" : ($0.isTypoRescue ? "typoRescue" : "merged"), nEdits: Int($0.nEdits), consumedCodeLength: $0.consumedCodeLength)
            })
        }

        if isCancelled?() == true { return [] }

        let hasForgotten = memSnap.hasForgotten
        let hasActiveTopics = memSnap.hasActiveTopics
        let hasUserMargins = memSnap.hasUserMargins

        // Stage 2 ANE Rescoring (NeuralRescorer)
        var rescorerScores: [Double]? = nil
        var skippedRescorerHighConfidence = false
        let allowRescorer = rawCode.count >= 3 || (rawCode.count == 2 && !context.precedingText.isEmpty)
        let tRes0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        if let rescorer, allowRescorer, mergedFsa.count >= 2 {
            let scoreN = min(mergedFsa.count, rescorer.batchSize)
            if SafetyPolicy.shouldSkipRescorerHighConfidence(
                pool: mergedFsa.prefix(scoreN),
                rawCode: rawCode,
                context: context,
                enableTypoRescue: mergeResult.enableTypoRescue,
                hasForgotten: hasForgotten,
                hasUserMargins: hasUserMargins,
                hasActiveTopics: hasActiveTopics,
                memSnap: memSnap,
                rawLower: rawLower,
                verifiedLexiconFullSpan: mergeResult.verifiedLexiconFullSpan,
                fallbackHotwordByText: mergeResult.fallbackHotwordByText,
                hasUnknownEn: cachedHasUnknownEn
            ) {
                skippedRescorerHighConfidence = true
            } else {
                var stats: RescorerCallStats? = nil
                rescorerScores = rescorer.scoreCandidates(
                    context: context.precedingText,
                    candidates: mergedFsa.prefix(scoreN).map(\.text),
                    stats: &stats
                )
                if let timings {
                    timings.pointee.rescorerStats = stats
                }
            }
        }
        if let timings { timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0 }
        if let trace, let rScores = rescorerScores {
            trace.pointee.record(stage: "rescored", candidates: (0..<min(mergedFsa.count, rScores.count)).map { i in
                StageCandidateSnapshot(text: mergedFsa[i].text, score: mergedFsa[i].decoderScore, source: "neuralRescorer", nEdits: Int(mergedFsa[i].nEdits), rescorerScore: rScores[i], consumedCodeLength: mergedFsa[i].consumedCodeLength)
            })
        }

        let tPost0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        var scored = CandidateRanker.rank(
            mergedFsa: mergedFsa,
            mergeResult: mergeResult,
            rescorerScores: rescorerScores,
            skippedRescorerHighConfidence: skippedRescorerHighConfidence,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: rawCode,
            rawLower: rawLower,
            context: context,
            memSnap: memSnap,
            calibrator: calibrator,
            rescorerBudget: rescorerBudget,
            hasUnknownEn: cachedHasUnknownEn,
            userContextMargin: { [self] code, text, segs in
                userContextMargin(rawCode: code, candidateText: text, segments: segs, context: context, snapshot: memSnap)
            },
            featureRecords: featureRecords
        )
        SafetyPolicy.sortRankedEntries(&scored)

        if let featureRecords, !featureRecords.pointee.isEmpty {
            for i in featureRecords.pointee.indices {
                let raw = featureRecords.pointee[i].text
                if raw.contains(where: { $0.isASCII && $0.isLetter }) {
                    featureRecords.pointee[i].resolvedText = CanonicalCasingResolver.resolve(
                        text: raw,
                        rawCode: rawCode,
                        lexicon: fallback.lexicon,
                        mmapLexicon: fallback.mmapLexicon,
                        userMemory: memSnap
                    )
                }
            }
        }

        if let trace {
            trace.pointee.record(stage: "postRanked", candidates: scored.prefix(20).map {
                StageCandidateSnapshot(text: $0.cand.text, score: $0.finalScore, source: "\($0.cand.source)", tier: $0.tier, consumedCodeLength: $0.cand.consumedCodeLength)
            })
        }

        let result = resolveCanonicalCasing(scored: scored, rawCode: rawCode, memSnap: memSnap, limit: limit)
        if let timings { timings.pointee.postRankNs = DispatchTime.now().uptimeNanoseconds &- tPost0 }
        if let trace {
            trace.pointee.record(stage: "casingResolved", candidates: result.prefix(20).map {
                StageCandidateSnapshot(text: $0.text, score: $0.score, source: "\($0.source)", consumedCodeLength: $0.consumedCodeLength)
            })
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

    private func resolveCanonicalCasing(
        scored: [RankedCandidateEntry],
        rawCode: String,
        memSnap: UserMemorySnapshot,
        limit: Int
    ) -> [Candidate] {
        var result: [Candidate] = []
        result.reserveCapacity(min(limit, scored.count))
        var resolvedSeen = Set<String>()
        resolvedSeen.reserveCapacity(min(limit, scored.count))
        for item in scored {
            if result.count >= limit { break }
            let orig = item.cand
            let finalText = orig.text.contains(where: { $0.isASCII && $0.isLetter })
                ? CanonicalCasingResolver.resolve(
                    text: orig.text,
                    rawCode: rawCode,
                    lexicon: fallback.lexicon,
                    mmapLexicon: fallback.mmapLexicon,
                    userMemory: memSnap,
                    segments: orig.segments
                )
                : orig.text
            guard resolvedSeen.insert(finalText).inserted else { continue }
            if finalText == orig.text {
                result.append(orig)
            } else {
                result.append(Candidate(
                    text: finalText,
                    rawCode: orig.rawCode,
                    score: orig.score,
                    source: orig.source,
                    segments: Self.buildSegments(text: finalText, rawCode: orig.rawCode),
                    consumedCodeLength: orig.consumedCodeLength,
                    fuzzyPenalty: orig.fuzzyPenalty
                ))
            }
        }
        return result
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

    static func shouldSkipRescorerHighConfidence(
        pool: ArraySlice<FsaCandidate>,
        rawCode: String,
        context: TypingContext,
        enableTypoRescue: Bool,
        hasForgotten: Bool,
        hasUserMargins: Bool,
        hasActiveTopics: Bool,
        memSnap: UserMemorySnapshot,
        rawLower: String,
        verifiedLexiconFullSpan: Set<String>,
        fallbackHotwordByText: [String: (isUserHotword: Bool, isExactUserHotword: Bool, isWorkspaceSafe: Bool)],
        hasUnknownEn: (String) -> Bool
    ) -> Bool {
        let converted = fallbackHotwordByText.mapValues {
            CandidateHotwordFlags(isUserHotword: $0.isUserHotword, isExactUserHotword: $0.isExactUserHotword, isWorkspaceSafe: $0.isWorkspaceSafe)
        }
        return SafetyPolicy.shouldSkipRescorerHighConfidence(
            pool: pool,
            rawCode: rawCode,
            context: context,
            enableTypoRescue: enableTypoRescue,
            hasForgotten: hasForgotten,
            hasUserMargins: hasUserMargins,
            hasActiveTopics: hasActiveTopics,
            memSnap: memSnap,
            rawLower: rawLower,
            verifiedLexiconFullSpan: verifiedLexiconFullSpan,
            fallbackHotwordByText: converted,
            hasUnknownEn: hasUnknownEn
        )
    }
    #endif
}
