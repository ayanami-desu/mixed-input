import Foundation

extension NeuralEngine {
    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15, includePrefixes: Bool) -> [Candidate] {
        decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil, trace: nil)
    }

    public func decodeWithTimings(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool = false
    ) -> (candidates: [Candidate], timings: DecodeStageTimings) {
        var timings = DecodeStageTimings()
        let cands = decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: &timings, trace: nil)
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
            trace: &trace
        )
        return (cands, timings, trace)
    }

    private func decodeCore(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        timings: UnsafeMutablePointer<DecodeStageTimings>?,
        trace: UnsafeMutablePointer<DecodeTrace>?
    ) -> [Candidate] {
        #if canImport(CoreML)
        guard !rawCode.isEmpty, rawCode.count <= Self.maxKeys else {
            let out: [Candidate]
            if let timings {
                let (cands, fbTimings) = fallback.decodeWithTimings(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
                timings.pointee = fbTimings
                out = cands
            } else {
                out = fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
            }
            if let trace {
                let snaps = out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "fallback", consumedCodeLength: $0.consumedCodeLength) }
                trace.pointee.record(stage: "fallback", candidates: snaps)
                trace.pointee.record(stage: "final", candidates: snaps)
            }
            return out
        }

        // Fast-path single keystroke (`L == 1`): use frequency-ranked MmapLexicon + UserMemory from fallback,
        // and optionally apply context-aware rescoring when preceding text is present.
        if rawCode.count == 1 {
            let out = decodeSingleKey(rawCode: rawCode, context: context, limit: limit, timings: timings)
            if let trace {
                let snaps = out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "singleKey", consumedCodeLength: $0.consumedCodeLength) }
                trace.pointee.record(stage: "final", candidates: snaps)
            }
            return out
        }

        // Overlap lightweight LexiconFallbackDecoder (~0.15-0.47ms) with Stage 1 ANE inference (~2.46ms)
        // so fallback decode incurs zero wall-clock latency on the critical path.
        final class FallbackBox: @unchecked Sendable {
            var result: [Candidate] = []
        }
        let fbBox = FallbackBox()
        let fbGroup = DispatchGroup()
        // For 2-key single syllables and 4-key 2-char words, let fallback fetch the full paging `limit`
        // (zero-copy MmapLexicon slice takes <0.02 ms) so deep homophone pages never truncate at 24.
        let fbLimit = (rawCode.count <= 4) ? max(limit, 24) : min(max(limit, 16), 24)
        fbGroup.enter()
        parallelFallbackQueue.async { [fallback] in
            fbBox.result = fallback.decode(
                rawCode: rawCode,
                context: context,
                limit: fbLimit,
                includePrefixes: false
            )
            fbGroup.leave()
        }

        let rawFsaCands = runDecoderAndFSA(rawCode: rawCode, context: context.precedingText, beamSize: 20, timings: timings)
        let tWait0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        fbGroup.wait()
        if let timings {
            timings.pointee.fallbackWaitNs = DispatchTime.now().uptimeNanoseconds &- tWait0
        }

        if let trace {
            trace.pointee.record(
                stage: "rawBeam",
                candidates: rawFsaCands.map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.decoderScore,
                        source: $0.nEdits > 0 ? "neuralSubEdit" : "neuralDecoder",
                        nEdits: Int($0.nEdits),
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
            trace.pointee.record(
                stage: "fallback",
                candidates: fbBox.result.map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.score,
                        source: "lexiconFallback",
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
        }

        guard !rawFsaCands.isEmpty else {
            let out = fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
            if let trace {
                trace.pointee.record(stage: "final", candidates: out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "lexiconFallback", consumedCodeLength: $0.consumedCodeLength) })
            }
            return out
        }

        let tSan0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let memSnap = userMemory.snapshot()
        // Layer 1: Filter malformed mixed-case English permutations (e.g. `JsON`, `HTtP`, `ShADCN`),
        // resolve canonical English casing, and deduplicate case-variants to 1 semantic representative per group
        // so Stage 2 rescoring slots evaluate distinct semantic hypotheses.
        let allSanitizedFsa = sanitizeAndDeduplicateFsaCandidates(rawFsaCands, rawCode: rawCode, userMemory: memSnap)
        if let trace {
            trace.pointee.record(
                stage: "sanitized",
                candidates: allSanitizedFsa.map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.decoderScore,
                        source: $0.nEdits > 0 ? "neuralSubEdit" : "neuralDecoder",
                        nEdits: Int($0.nEdits),
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
        }
        let fsaCands = allSanitizedFsa.filter { $0.nEdits == 0 }
        let subEditFsa = allSanitizedFsa.filter { $0.nEdits > 0 }
        guard !fsaCands.isEmpty else {
            let out = fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
            if let trace {
                trace.pointee.record(stage: "final", candidates: out.map { StageCandidateSnapshot(text: $0.text, score: $0.score, source: "lexiconFallback", consumedCodeLength: $0.consumedCodeLength) })
            }
            return out
        }
        let fallbackFullSpan = fbBox.result

        // Build exact single-entry verified lexicon set (e.g. all 136 single chars for `yi`,
        // all 30 real 2-char words for `uiji`, exact 2-letter EN words like `UI`/`AI`/`Go`).
        var verifiedLexiconFullSpan = Set<String>()
        verifiedLexiconFullSpan.reserveCapacity(fallbackFullSpan.count)
        for fb in fallbackFullSpan where !fb.isPartial
            && fb.consumedCodeLength >= rawCode.count
            && fb.segments.count == 1
            && fb.fuzzyPenalty >= -0.01
            && !fb.text.isEmpty
            && fb.text != rawCode
        {
            verifiedLexiconFullSpan.insert(fb.text)
        }

        var unknownEnCache: [String: Bool] = [:]
        @inline(__always)
        func cachedHasUnknownEn(_ text: String) -> Bool {
            if let hit = unknownEnCache[text] { return hit }
            let val = hasUnknownEnglishToken(text)
            unknownEnCache[text] = val
            return val
        }

        let rawLower = rawCode.lowercased()
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasActiveTopics = memSnap.hasActiveTopics
        let hasUserMargins = memSnap.hasUserMargins
        let isOddLong = (rawCode.count >= 3 && rawCode.count % 2 == 1)

        // Compute Stage 1 EN vs CN margin for Hard CN-Hijack Guard, excluding explicitly forgotten candidates
        // so forgetting a dominant CN reading (e.g. `name` -> `那么`) does not keep hijacking the EN reading.
        let isNotForgotten: (FsaCandidate) -> Bool = { fc in
            !(hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text))
        }
        let bestCnDecoder = fsaCands.first(where: { !$0.hasEn && isNotForgotten($0) })?.decoderScore ?? -1e9
        let bestEnDecoder = fsaCands.first(where: { $0.hasEn && isNotForgotten($0) })?.decoderScore ?? -1e9
        let decoderEnMargin = bestEnDecoder - bestCnDecoder
        let topNonForgotten = fsaCands.first(where: isNotForgotten) ?? fsaCands[0]
        let top1IsPureCn = !topNonForgotten.hasEn && isNotForgotten(topNonForgotten)
        let top1HasOovEn = topNonForgotten.hasEn && cachedHasUnknownEn(topNonForgotten.text)
        let top1LowConfidence = (topNonForgotten.decoderScore / Double(max(1, rawCode.count))) < -2.2
        // High-precision fuzzy trigger: LexiconEngine's fallback only ranks a fuzzy repair at #1 when
        // no clean exact parse exists (0% false positive on clean_cn_fuzzy_guard).
        let fallbackTopIsFuzzy = (fallbackFullSpan.first?.fuzzyPenalty ?? 0.0) < -0.01
        let hasFallbackFuzzy = fallbackTopIsFuzzy || fallbackFullSpan.prefix(4).contains(where: { $0.fuzzyPenalty < -0.01 })
        let hasCleanFallbackForOov = top1HasOovEn && fallbackFullSpan.prefix(4).contains(where: {
            !$0.isPartial && !cachedHasUnknownEn($0.text)
        })
        let enableTypoRescue = fallbackTopIsFuzzy || (hasFallbackFuzzy && (top1HasOovEn || top1LowConfidence)) || hasCleanFallbackForOov

        // Build rescorer candidate pool: keep decoder Top-4/5 intact while promoting or injecting high-value
        // fallback candidates into the rescorer batch (batchSize=8).
        // CRITICAL: if a candidate already exists later in `fsaCands`, preserve its TRUE `decoderScore`
        // (never overwrite it with a synthetic floor or `-1e9` sentinel!).
        var existingFsaByText: [String: FsaCandidate] = [:]
        existingFsaByText.reserveCapacity(fsaCands.count)
        for fc in fsaCands {
            if existingFsaByText[fc.text] == nil { existingFsaByText[fc.text] = fc }
        }

        var mergedFsa = fsaCands
        let isDenseFourKey = (rawCode.count == 4 && verifiedLexiconFullSpan.count >= 3 && !enableTypoRescue)
        let headKeep = isDenseFourKey
            ? min(3, fsaCands.count)
            : (enableTypoRescue ? min(3, fsaCands.count) : min(5, fsaCands.count))
        var headSeen = Set(fsaCands.prefix(headKeep).map(\.text))
        var injected: [FsaCandidate] = []
        let rescorerBudget = rescorer?.batchSize ?? 8
        let maxInject = (isDenseFourKey || enableTypoRescue)
            ? min(5, max(2, rescorerBudget - headKeep))
            : min(4, max(2, rescorerBudget - headKeep))

        func safeAnchor(forHasEn fbHasEn: Bool, fallbackOffset: Double) -> Double {
            let matching = fbHasEn ? bestEnDecoder : bestCnDecoder
            if matching > -1e8 { return matching - fallbackOffset }
            return fsaCands[0].decoderScore - fallbackOffset
        }

        func makeInjectedFsa(
            from fb: Candidate,
            decoderScore: Double,
            lexScore: Double,
            isTypoRescue: Bool = false,
            bypassHijackGuard: Bool = false,
            isUserHotword: Bool = false,
            isExactUserHotword: Bool = false,
            isWorkspaceSafe: Bool = false
        ) -> FsaCandidate {
            if let existing = existingFsaByText[fb.text] {
                return FsaCandidate(
                    text: existing.text,
                    decoderScore: max(existing.decoderScore, decoderScore),
                    lexScore: existing.lexScore,
                    hasEn: existing.hasEn,
                    nSwitches: existing.nSwitches,
                    nSpaces: existing.nSpaces,
                    cnRatio: existing.cnRatio,
                    consumedCodeLength: existing.consumedCodeLength,
                    isTypoRescue: isTypoRescue || existing.isTypoRescue,
                    bypassHijackGuard: bypassHijackGuard || existing.bypassHijackGuard,
                    isUserHotword: isUserHotword || existing.isUserHotword,
                    isExactUserHotword: isExactUserHotword || existing.isExactUserHotword,
                    isWorkspaceSafe: isWorkspaceSafe || existing.isWorkspaceSafe
                )
            }
            let cjkCount = fb.text.filter(MixedTextFormatter.isCJK).count
            let cnRatio = Double(cjkCount) / Double(max(1, fb.text.count))
            let hasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
            var switches = 0
            var lastScr = 0
            for ch in fb.text {
                if MixedTextFormatter.isCJK(ch) {
                    if lastScr == 2 { switches += 1 }
                    lastScr = 1
                } else if ch.isASCII && ch.isLetter {
                    if lastScr == 1 { switches += 1 }
                    lastScr = 2
                }
            }
            let nSpaces = fb.text.filter { $0 == " " }.count
            return FsaCandidate(
                text: fb.text,
                decoderScore: decoderScore,
                lexScore: lexScore,
                hasEn: hasEn,
                nSwitches: switches,
                nSpaces: nSpaces,
                cnRatio: cnRatio,
                consumedCodeLength: fb.consumedCodeLength,
                isTypoRescue: isTypoRescue,
                bypassHijackGuard: bypassHijackGuard,
                isUserHotword: isUserHotword,
                isExactUserHotword: isExactUserHotword,
                isWorkspaceSafe: isWorkspaceSafe
            )
        }

        // Priority 1: Typo / transpose / English SymSpell rescues when decoder emitted OOV gibberish
        // or LexiconEngine itself chose a fuzzy repair at #1
        if enableTypoRescue {
            var typoCount = 0
            for fb in fallbackFullSpan.prefix(8) where !fb.isPartial {
                guard !cachedHasUnknownEn(fb.text) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let fuzzyAdj = fb.fuzzyPenalty < -0.01 ? (0.10 * max(fb.fuzzyPenalty, -6.0)) : 0.0
                let baseDecoderScore = topNonForgotten.decoderScore - (top1HasOovEn ? 0.25 : 0.55) + fuzzyAdj - Double(typoCount) * 0.20
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: baseDecoderScore,
                    lexScore: 0.6,
                    isTypoRescue: true,
                    bypassHijackGuard: true,
                    isUserHotword: fb.hasUserHotword,
                    isExactUserHotword: fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count,
                    isWorkspaceSafe: fb.hasWorkspaceSafe
                ))
                typoCount += 1
                if typoCount >= 4 || injected.count >= maxInject { break }
            }
        }

        // Priority 1.5: First-class user hotwords (pure-EN, aliases, pure-CN, mixed CN-EN) & safe workspace identifiers
        let fallbackHotwordByText: [String: (isUserHotword: Bool, isExactUserHotword: Bool, isWorkspaceSafe: Bool)] = {
            var map: [String: (Bool, Bool, Bool)] = [:]
            for fb in fallbackFullSpan where !fb.isPartial && (fb.hasUserHotword || fb.hasWorkspaceSafe) {
                let exactHW = fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
                if let prev = map[fb.text] {
                    map[fb.text] = (prev.0 || fb.hasUserHotword, prev.1 || exactHW, prev.2 || fb.hasWorkspaceSafe)
                } else {
                    map[fb.text] = (fb.hasUserHotword, exactHW, fb.hasWorkspaceSafe)
                }
            }
            return map
        }()
        if injected.count < maxInject {
            var hwInjected = 0
            for fb in fallbackFullSpan.prefix(12) where !fb.isPartial && (fb.hasUserHotword || fb.hasWorkspaceSafe) {
                guard injected.count < maxInject else { break }
                guard headSeen.insert(fb.text).inserted else { continue }
                let isExactHW = fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
                let anchor = fb.hasUserHotword
                    ? (topNonForgotten.decoderScore - 0.15 - Double(hwInjected) * 0.12)
                    : (topNonForgotten.decoderScore - 0.45 - Double(hwInjected) * 0.12)
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: anchor,
                    lexScore: 0.8,
                    isTypoRescue: false,
                    bypassHijackGuard: true,
                    isUserHotword: fb.hasUserHotword,
                    isExactUserHotword: isExactHW,
                    isWorkspaceSafe: fb.hasWorkspaceSafe
                ))
                hwInjected += 1
                if hwInjected >= 3 { break }
            }
        }

        // Priority 2: User-memory / TopicCache / englishHeavy short-EN hits missing from decoder head
        if injected.count < maxInject {
            let headMaxCache: Double = hasActiveTopics
                ? (fsaCands.prefix(headKeep).map {
                    memSnap.cacheBonus(forCandidateText: $0.text, segments: Self.buildSegments(text: $0.text, rawCode: rawCode))
                }.max() ?? 0.0)
                : 0.0
            for (fbRank, fb) in fallbackFullSpan.prefix(14).enumerated() where !fb.isPartial {
                guard injected.count < maxInject else { break }
                let fbSegs = fb.segments.isEmpty ? Self.buildSegments(text: fb.text, rawCode: rawCode) : fb.segments
                let uMargin = hasUserMargins
                    ? userContextMargin(rawCode: rawLower, candidateText: fb.text, segments: fbSegs, context: context, snapshot: memSnap)
                    : 0.0
                let tCache = hasActiveTopics
                    ? memSnap.cacheBonus(forCandidateText: fb.text, segments: fbSegs)
                    : 0.0
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                let isEnHeavyMatch = context.appPrior == .englishHeavy
                    && rawCode.count <= 6
                    && fbHasEn
                    && !cachedHasUnknownEn(fb.text)
                let hasUserFreq = userBoosts[fb.text] != nil
                let isBetterTopicHit = tCache > 0.25 && (tCache > headMaxCache + 0.05 || fbRank < 4)

                if uMargin > 0.25 || isBetterTopicHit || isEnHeavyMatch || hasUserFreq {
                    guard headSeen.insert(fb.text).inserted else { continue }
                    // Anchor explicit UserMemory/Topic hits near the active decoder head instead of a deeply penalized
                    // `bestEnDecoder` (~-17 on 2-key Shuangpin codes), so app-scoped user margins can reliably win.
                    let isStrongMemoryHit = (uMargin > 0.25 || hasUserFreq)
                    let refDecoderScore = isStrongMemoryHit
                        ? (topNonForgotten.decoderScore - 0.35)
                        : safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.55)
                    injected.append(makeInjectedFsa(
                        from: fb,
                        decoderScore: refDecoderScore - Double(injected.count) * 0.15,
                        lexScore: 0.5,
                        isTypoRescue: false,
                        bypassHijackGuard: true,
                        isUserHotword: fb.hasUserHotword,
                        isExactUserHotword: fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count,
                        isWorkspaceSafe: fb.hasWorkspaceSafe
                    ))
                }
            }
        }

        // Priority 3: Odd-length full-span CJK prefix words from MmapLexicon (e.g. dvl -> 对了, soy -> 所有/所以, ann -> 按钮)
        if isOddLong && rawCode.count <= 9 && injected.count < maxInject {
            let cnAnchor = safeAnchor(forHasEn: false, fallbackOffset: 0.25)
            var oddCount = 0
            for fb in fallbackFullSpan.prefix(8) where !fb.isPartial && fb.consumedCodeLength == rawCode.count {
                guard fb.text.contains(where: MixedTextFormatter.isCJK) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: cnAnchor - Double(oddCount) * 0.18,
                    lexScore: 0.7,
                    isTypoRescue: false,
                    bypassHijackGuard: false
                ))
                oddCount += 1
                if oddCount >= 2 || injected.count >= maxInject { break }
            }
        }

        // Priority 4: Verified dictionary full-span backup (including exact single-entry English words like `name` / `key`)
        if injected.count < maxInject && rawCode.count >= 2 {
            let maxBackup = isDenseFourKey ? (maxInject - injected.count) : 2
            var backupCount = 0
            for fb in fallbackFullSpan where !fb.isPartial {
                let hasCJK = fb.text.contains(where: MixedTextFormatter.isCJK)
                let isVerifiedExact = verifiedLexiconFullSpan.contains(fb.text)
                guard hasCJK || isVerifiedExact else { continue }
                if isDenseFourKey && !isVerifiedExact { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                let matchingScores = fsaCands.prefix(6).filter { $0.hasEn == fbHasEn && isNotForgotten($0) }.map(\.decoderScore)
                let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.0)) - 0.75
                let topWasForgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fsaCands[0].text)
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: decoderFloor - Double(backupCount) * 0.25,
                    lexScore: 0.5,
                    isTypoRescue: false,
                    bypassHijackGuard: topWasForgotten && isVerifiedExact
                ))
                backupCount += 1
                if backupCount >= maxBackup || injected.count >= maxInject { break }
            }
        }

        if !injected.isEmpty {
            let injectedSet = Set(injected.map(\.text))
            mergedFsa.removeAll { injectedSet.contains($0.text) }
            let insertPos = min(headKeep, mergedFsa.count)
            mergedFsa.insert(contentsOf: injected, at: insertPos)
        }

        // Reserve up to 2 Stage-2 batch slots (within batchSize=8, strictly after clean head/hotword/memory)
        // for isolated 1-edit adjacent-key candidates that are competitive with the clean decoder head.
        if !subEditFsa.isEmpty && rawCode.count >= 4 {
            let existingHeadSet = Set(mergedFsa.prefix(rescorerBudget).map(\.text))
            let editSlots = (rawCode.count >= 6) ? 2 : 1
            let minEditDecoderScore = topNonForgotten.decoderScore - 6.5
            let freshEdits = subEditFsa.filter {
                !existingHeadSet.contains($0.text)
                    && $0.consumedCodeLength >= rawCode.count
                    && $0.decoderScore >= minEditDecoderScore
            }.prefix(editSlots)
            if !freshEdits.isEmpty {
                let insertPos = min(max(headKeep, rescorerBudget - freshEdits.count), mergedFsa.count)
                mergedFsa.insert(contentsOf: freshEdits, at: insertPos)
            }
        }

        // First-principles key consumption: if full-span candidates consuming all `L` keys exist,
        // keep them ahead of suspended `L-1` tail candidates so the rescorer devotes all batch slots to
        // comparing complete hypotheses and never drops the user's last keystroke.
        let hasFullSpanCandidate = mergedFsa.contains(where: { $0.consumedCodeLength >= rawCode.count })
            || fallbackFullSpan.contains(where: { !$0.isPartial && $0.consumedCodeLength >= rawCode.count })
        if hasFullSpanCandidate {
            let fullCands = mergedFsa.filter { $0.consumedCodeLength >= rawCode.count }
            let partialCands = mergedFsa.filter { $0.consumedCodeLength < rawCode.count }
            if !fullCands.isEmpty && !partialCands.isEmpty {
                mergedFsa = fullCands + partialCands
            }
        }

        if let timings {
            timings.pointee.sanitizeMergeNs = DispatchTime.now().uptimeNanoseconds &- tSan0
        }

        if let trace {
            trace.pointee.rescorerBudget = rescorerBudget
            trace.pointee.record(
                stage: "mergedPool",
                candidates: mergedFsa.map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.decoderScore,
                        source: $0.nEdits > 0 ? "neuralSubEdit" : ($0.isTypoRescue ? "typoRescue" : "merged"),
                        nEdits: Int($0.nEdits),
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
        }

        // Stage 2 ANE Rescoring (NeuralRescorer) for >=3 keystrokes, or 2-key single-char when preceding context exists.
        // High-confidence early-exit gate: when Stage 1 already has a decisive margin with zero structural
        // ambiguity (no typo/1-edit, no CN/EN script conflict, no casing tie, no hotword/memory conflict),
        // skip the second ANE invocation to save ~10–15 ms on real-time intermittent keystrokes.
        var rescorerScores: [Double]? = nil
        var skippedRescorerHighConfidence = false
        let allowRescorer = rawCode.count >= 3 || (rawCode.count == 2 && !context.precedingText.isEmpty)
        let tRes0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        if let rescorer, allowRescorer, mergedFsa.count >= 2 {
            let scoreN = min(mergedFsa.count, rescorer.batchSize)
            if Self.shouldSkipRescorerHighConfidence(
                pool: mergedFsa.prefix(scoreN),
                rawCode: rawCode,
                context: context,
                enableTypoRescue: enableTypoRescue,
                hasForgotten: hasForgotten,
                hasUserMargins: hasUserMargins,
                hasActiveTopics: hasActiveTopics,
                memSnap: memSnap,
                rawLower: rawLower,
                verifiedLexiconFullSpan: verifiedLexiconFullSpan,
                fallbackHotwordByText: fallbackHotwordByText,
                hasUnknownEn: cachedHasUnknownEn
            ) {
                skippedRescorerHighConfidence = true
            } else {
                rescorerScores = rescorer.scoreCandidates(
                    context: context.precedingText,
                    candidates: mergedFsa.prefix(scoreN).map(\.text)
                )
            }
        }
        if let timings {
            timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0
        }
        if let trace, let rScores = rescorerScores {
            let rescoredSnaps = (0..<min(mergedFsa.count, rScores.count)).map { i in
                StageCandidateSnapshot(
                    text: mergedFsa[i].text,
                    score: mergedFsa[i].decoderScore,
                    source: "neuralRescorer",
                    nEdits: Int(mergedFsa[i].nEdits),
                    rescorerScore: rScores[i],
                    consumedCodeLength: mergedFsa[i].consumedCodeLength
                )
            }
            trace.pointee.record(stage: "rescored", candidates: rescoredSnaps)
        }

        let tPost0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let w = calWeights
        // Layer 2: Explicit 5-tier candidate quality hierarchy so verified dictionary words
        // strictly outrank unrescored synthetic FSA splices without fragile score-offset hacks:
        //   0 = explicit user memory
        //   1 = Stage-2 neural-rescored head (or verified 2-key neural head when rescorer skipped)
        //   2 = exact single-entry verified lexicon full-span words/chars
        //   3 = unrescored synthetic FSA / multi-segment fallback tail
        //   4 = incomplete tail / forgotten
        var scored: [(cand: Candidate, tier: Int, finalScore: Double, forgotten: Bool, incompleteTail: Bool, origIdx: Int)] = []
        scored.reserveCapacity(mergedFsa.count + fallbackFullSpan.count + 4)

        let rescorerCount = rescorerScores?.count ?? 0
        let rescorerMin = rescorerScores?.min() ?? 0.0
        let isTwoKey = (rawCode.count == 2)

        // Precompute best clean Gemma-3 LM score for safe arbitration of `nEdits > 0` candidates.
        var bestCleanLM: Double = -1e9
        if let rScores = rescorerScores {
            for i in 0..<min(mergedFsa.count, rScores.count) where mergedFsa[i].nEdits == 0 {
                let fc = mergedFsa[i]
                if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text) { continue }
                if rScores[i] > bestCleanLM { bestCleanLM = rScores[i] }
            }
        }
        let editAutoMargin = 7.5
        let editSuggestMargin = 1.5
        var deferredEdits: [(cand: Candidate, lmGain: Double, origIdx: Int)] = []

        for (idx, fc) in mergedFsa.enumerated() {
            let segs = Self.buildSegments(text: fc.text, rawCode: rawCode)
            let isKnownCleanEn = fc.hasEn && !cachedHasUnknownEn(fc.text)
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fc.text)
            let isRescored = (rescorerScores != nil && idx < rescorerCount)
            let isEarlyExitHead = (skippedRescorerHighConfidence && idx < rescorerBudget)
            let hwFlags = fallbackHotwordByText[fc.text]
            let isUserHotword = fc.isUserHotword || (hwFlags?.isUserHotword ?? false)
            let isExactUserHotword = fc.isExactUserHotword || (hwFlags?.isExactUserHotword ?? false)
            let isWorkspaceSafe = fc.isWorkspaceSafe || (hwFlags?.isWorkspaceSafe ?? false)

            // Defer `nEdits > 0` adjacent-key candidates until clean scores are finalized, so we can apply
            // a clean, calibrated Gemma-3 LM margin guard without double-penalizing OOD clean Stage-1 `cn_delta`.
            if fc.nEdits > 0 {
                if let rScores = rescorerScores, idx < rescorerCount, bestCleanLM > -1e8 {
                    let lmGain = rScores[idx] - bestCleanLM
                    if lmGain >= editSuggestMargin {
                        let cand = Candidate(
                            text: fc.text,
                            rawCode: rawCode,
                            score: lmGain,
                            source: .neuralRescorer,
                            segments: segs,
                            consumedCodeLength: fc.consumedCodeLength
                        )
                        deferredEdits.append((cand, lmGain, idx))
                    }
                }
                continue
            }

            var score: Double
            if let rScores = rescorerScores, idx < rescorerCount {
                let rescorerLP = rScores[idx]
                score = w[0] * fc.decoderScore
                    + w[1] * rescorerLP
                    + w[2] * fc.lexScore
                    + w[3] * (fc.hasEn ? 1.0 : 0.0)
                    + w[4] * Double(fc.nSwitches)
                    + w[5] * Double(fc.nSpaces)
                    + w[6] * Double(fc.text.count)
                    + w[7] * fc.cnRatio
            } else if rescorerScores != nil {
                score = w[0] * fc.decoderScore + w[1] * (rescorerMin - 4.0) + w[2] * fc.lexScore
            } else if isEarlyExitHead {
                score = w[0] * fc.decoderScore
                    + w[2] * fc.lexScore
                    + w[3] * (fc.hasEn ? 1.0 : 0.0)
                    + w[4] * Double(fc.nSwitches)
                    + w[5] * Double(fc.nSpaces)
                    + w[6] * Double(fc.text.count)
                    + w[7] * fc.cnRatio
            } else {
                score = fc.decoderScore
            }

            // OOV gibberish penalty ONLY when fallback actually produced a clean fuzzy/CJK rescue
            if enableTypoRescue && fc.hasEn && !isKnownCleanEn && !isUserHotword && !isWorkspaceSafe {
                score -= 3.2
            }

            // UserMemory context margin (app-scoped + bigram + global + negative skipped feedback)
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text)
            let marginScore = (!forgotten && hasUserMargins)
                ? userContextMargin(rawCode: rawLower, candidateText: fc.text, segments: segs, context: context, snapshot: memSnap)
                : 0.0
            let cacheScore = (!forgotten && hasActiveTopics)
                ? memSnap.cacheBonus(forCandidateText: fc.text, segments: segs)
                : 0.0

            // Hard CN-Hijack Guard (with explicit exemptions for user hotwords / workspace safe / user memory / topic / englishHeavy / typo rescue)
            if rescorerScores != nil, idx < rescorerCount, top1IsPureCn, fc.hasEn, decoderEnMargin < cnHijackMargin {
                let exempt = fc.bypassHijackGuard
                    || isUserHotword
                    || isWorkspaceSafe
                    || marginScore > 0.4
                    || cacheScore > 0.4
                    || (context.appPrior == .englishHeavy && isKnownCleanEn)
                if !exempt {
                    score -= 100.0
                }
            }

            // App language prior soft bias (gentle when no memory, strong enough to disambiguate short tokens like UI/TS/Go/code)
            if context.appPrior == .englishHeavy {
                if isKnownCleanEn {
                    let isPureShortEn = (fc.cnRatio == 0.0 && rawCode.count <= 6)
                    score += isPureShortEn ? 2.1 : 1.15
                }
            } else if context.appPrior == .chineseHeavy {
                if !fc.hasEn {
                    score += 0.9
                } else if rawCode.count <= 5 && marginScore <= 0.0 && !isUserHotword {
                    score -= 1.2
                }
            }

            // First-class user hotwords & dynamic workspace signals
            if !forgotten {
                if isExactUserHotword && marginScore >= 0.0 {
                    score += 8.5
                } else if isUserHotword && marginScore >= 0.0 {
                    score += 3.2
                } else if isWorkspaceSafe && marginScore >= 0.0 {
                    score += 2.2
                }
                if !context.workspaceCollidingTokens.isEmpty && fc.hasEn && (context.appPrior == .englishHeavy || context.precedingText.last?.isASCII == true) {
                    if segs.contains(where: { $0.isEnglish && context.workspaceCollidingTokens.contains($0.text.lowercased()) }) {
                        score += 1.5
                    }
                }
            }

            // Apply UserMemory signals cleanly without letting global userFreq override negative feedback or app isolation
            if !forgotten {
                if marginScore != 0.0 {
                    score += marginScore * 5.2
                }
                if cacheScore > 0.0 {
                    score += cacheScore * 6.5
                }
                if let boostRec = userBoosts[fc.text], boostRec.count > 0 {
                    if marginScore >= 0.0 {
                        let baseFreqBoost = (marginScore > 0.0)
                            ? (1.5 + log1p(Double(boostRec.count)) * 1.0)
                            : (5.5 + log1p(Double(boostRec.count)) * 2.2)
                        score += baseFreqBoost
                    }
                }
            } else {
                score -= 50.0
            }

            let cand = Candidate(
                text: fc.text,
                rawCode: rawCode,
                score: score,
                source: isRescored ? .neuralRescorer : .neuralDecoder,
                segments: segs,
                consumedCodeLength: fc.consumedCodeLength
            )
            let isIncomplete = hasFullSpanCandidate && fc.consumedCodeLength < rawCode.count
            let isPureKnownEn = (fc.cnRatio == 0.0 && isKnownCleanEn)
            let isUnverifiedShortSplice = rawCode.count <= 4
                && !isVerifiedLex
                && !isPureKnownEn
                && !isUserHotword
                && !isWorkspaceSafe
                && !fc.isTypoRescue
                && marginScore <= 0.0
                && cacheScore <= 0.0
                && userBoosts[fc.text] == nil
            let tier: Int
            if forgotten || isIncomplete {
                tier = 4
            } else if isExactUserHotword && marginScore >= 0.0 {
                tier = 0
            } else if isRescored || isEarlyExitHead {
                if score < -80.0 {
                    tier = 3
                } else if isUnverifiedShortSplice {
                    tier = 2
                } else {
                    tier = 1
                }
            } else if isTwoKey {
                // On 2-key single syllables without rescorer, verified chars/EN stay in Tier 1; synthetic junk drops to Tier 3.
                tier = (isVerifiedLex || isKnownCleanEn || isUserHotword) ? 1 : 3
            } else if isVerifiedLex {
                tier = 2
            } else {
                tier = 3
            }
            scored.append((cand, tier, score, forgotten, isIncomplete, idx))
        }

        // Arbitrate deferred `nEdits > 0` adjacent-key candidates strictly against finalized clean Tier-1 top score.
        if !deferredEdits.isEmpty {
            let bestCleanEntry = scored.filter { !$0.forgotten && !$0.incompleteTail && $0.tier <= 1 }
                .max { $0.finalScore < $1.finalScore }
            let bestCleanScore = bestCleanEntry?.finalScore ?? 0.0
            let bestCleanIsVerifiedShort = (rawCode.count <= 8)
                && (bestCleanEntry.map { verifiedLexiconFullSpan.contains($0.cand.text) } ?? false)
            let bestCleanHasOovEn = bestCleanEntry.map { cachedHasUnknownEn($0.cand.text) } ?? false

            let sortedDeferred = deferredEdits.sorted { $0.lmGain > $1.lmGain }
            for (rankIdx, item) in sortedDeferred.enumerated() {
                let effectiveMargin = bestCleanHasOovEn ? 0.5 : editAutoMargin
                let allowTop1 = (rawCode.count >= 6 || bestCleanHasOovEn)
                    && !bestCleanIsVerifiedShort
                    && item.lmGain >= effectiveMargin
                let finalScore: Double
                if allowTop1 {
                    finalScore = bestCleanScore + (item.lmGain - effectiveMargin) + 0.02
                } else {
                    // Place cleanly at Rank #2-#3 ("did-you-mean") strictly below clean Top-1
                    finalScore = bestCleanScore - 0.05 - Double(rankIdx) * 0.04
                }
                let updatedCand = Candidate(
                    text: item.cand.text,
                    rawCode: item.cand.rawCode,
                    score: finalScore,
                    source: .neuralRescorer,
                    segments: item.cand.segments,
                    consumedCodeLength: item.cand.consumedCodeLength
                )
                scored.append((updatedCand, 1, finalScore, false, false, item.origIdx))
            }
        }

        // Append remaining full-span dictionary candidates for rich paging BEFORE single-char prefixes:
        // Verified exact dictionary entries enter Tier 2 (strictly ahead of unrescored synthetic FSA splices in Tier 3),
        // preserving their corpus frequency + UserMemory order (`fb.score`).
        var existingTexts = Set(scored.map { $0.cand.text })
        let tailBaseScore = (scored.map(\.finalScore).min() ?? 0.0) - 0.5
        for (fbIdx, fb) in fallbackFullSpan.enumerated() where existingTexts.insert(fb.text).inserted {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text)
            let isIncomplete = hasFullSpanCandidate && fb.consumedCodeLength < rawCode.count
            let isVerifiedLex = verifiedLexiconFullSpan.contains(fb.text)
            let isExactHW = !fb.isPartial && fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
            let fbMargin = (!forgotten && hasUserMargins)
                ? userContextMargin(rawCode: rawLower, candidateText: fb.text, segments: fb.segments, context: context, snapshot: memSnap)
                : 0.0
            let tier: Int
            let fbScore: Double
            if forgotten || isIncomplete {
                tier = 4
                fbScore = (tailBaseScore - Double(fbIdx) * 0.15) - (forgotten ? 50.0 : 0.0)
            } else if isExactHW && fbMargin >= 0.0 {
                tier = 0
                fbScore = (scored.map(\.finalScore).max() ?? 0.0) + 1.5
            } else if isVerifiedLex {
                tier = 2
                fbScore = fb.score
            } else {
                tier = 3
                fbScore = tailBaseScore - Double(fbIdx) * 0.15
            }
            scored.append((fb, tier, fbScore, forgotten, isIncomplete, 1000 + fbIdx))
        }

        // Inject explicit 1-shot user-memorized phrase if not already present (respecting app-scoped negative feedback)
        var seenTexts = Set(scored.map { $0.cand.text })
        for (uText, uRec) in userBoosts where uRec.count > 0 && !seenTexts.contains(uText) {
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: uText) { continue }
            let uSegs = Self.buildSegments(text: uText, rawCode: rawCode)
            let uMargin = hasUserMargins
                ? userContextMargin(rawCode: rawLower, candidateText: uText, segments: uSegs, context: context, snapshot: memSnap)
                : 0.0
            if uMargin < 0.0 { continue }
            let topScore = scored.map(\.finalScore).max() ?? 0.0
            let uScore = topScore + 2.0 + log1p(Double(uRec.count))
            let cand = Candidate(
                text: uText,
                rawCode: rawCode,
                score: uScore,
                source: .lexicon,
                segments: uSegs,
                consumedCodeLength: rawCode.count
            )
            scored.append((cand, 0, uScore, false, false, -1))
            seenTexts.insert(uText)
        }

        scored.sort {
            if $0.forgotten != $1.forgotten { return !$0.forgotten }
            if $0.incompleteTail != $1.incompleteTail { return !$0.incompleteTail }
            if $0.tier != $1.tier { return $0.tier < $1.tier }
            if $0.finalScore != $1.finalScore { return $0.finalScore > $1.finalScore }
            return $0.origIdx < $1.origIdx
        }

        if let trace {
            trace.pointee.record(
                stage: "postRanked",
                candidates: scored.prefix(20).map {
                    StageCandidateSnapshot(
                        text: $0.cand.text,
                        score: $0.finalScore,
                        source: "\($0.cand.source)",
                        tier: $0.tier,
                        consumedCodeLength: $0.cand.consumedCodeLength
                    )
                }
            )
        }

        // Final Canonical Casing pass over post-ranked full-span candidates (ensures injected/fallback candidates
        // also obey the unified casing hierarchy and deduplicates any post-casing collisions).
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
                    userMemory: memSnap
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
        if let timings {
            timings.pointee.postRankNs = DispatchTime.now().uptimeNanoseconds &- tPost0
        }
        if let trace {
            trace.pointee.record(
                stage: "casingResolved",
                candidates: result.prefix(20).map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.score,
                        source: "\($0.source)",
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
        }

        // Preserve partial-prefix & deep single-char homophone paging UX when typing 3+ key inputs in IMKit
        if includePrefixes, rawCode.count >= 3 {
            let tPref0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
            let prefixFallback = fallback.decoder.interleavePrefixCandidates(
                rawCode: rawCode,
                context: context,
                fullSpanCandidates: result,
                limit: limit
            )
            if let timings {
                timings.pointee.prefixNs = DispatchTime.now().uptimeNanoseconds &- tPref0
            }
            if let trace {
                trace.pointee.record(
                    stage: "final",
                    candidates: prefixFallback.prefix(20).map {
                        StageCandidateSnapshot(
                            text: $0.text,
                            score: $0.score,
                            source: "\($0.source)",
                            consumedCodeLength: $0.consumedCodeLength
                        )
                    }
                )
            }
            return prefixFallback
        }

        if let trace {
            trace.pointee.record(
                stage: "final",
                candidates: result.prefix(20).map {
                    StageCandidateSnapshot(
                        text: $0.text,
                        score: $0.score,
                        source: "\($0.source)",
                        consumedCodeLength: $0.consumedCodeLength
                    )
                }
            )
        }
        return result
        #else
        return fallback.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        #endif
    }

    #if canImport(CoreML)
    func decodeSingleKey(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        timings: UnsafeMutablePointer<DecodeStageTimings>? = nil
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

        // Only rescore single-char CJK candidates with the neural rescorer when context exists, while strictly respecting
        // explicit user memory preferences so 1-shot single-key corrections are never overridden.
        let memSnap = userMemory.snapshot()
        let rawLower = rawCode.lowercased()
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasUserPref = !userBoosts.isEmpty || memSnap.mayHaveMarginCode(length: 1)
        if hasUserPref {
            return Array(base.prefix(limit))
        }

        let tRes0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let scoreN = min(base.count, rescorer.batchSize)
        guard let lmScores = rescorer.scoreCandidates(
            context: trimmedCtx,
            candidates: base.prefix(scoreN).map(\.text)
        ), lmScores.count == scoreN, let maxLM = lmScores.max() else {
            if let timings { timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0 }
            return Array(base.prefix(limit))
        }
        if let timings {
            timings.pointee.rescorerNs = DispatchTime.now().uptimeNanoseconds &- tRes0
        }

        let tPost0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let baseTop = base[0].score
        var rescored: [(cand: Candidate, score: Double, forgotten: Bool, idx: Int)] = []
        rescored.reserveCapacity(base.count)
        for (i, c) in base.enumerated() {
            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: c.text)
            let priorNorm = c.score - baseTop // <= 0
            let isAsciiSingle = (c.text.count == 1 && (c.text.first?.isASCII ?? false))
            var combined: Double
            if i < scoreN {
                let lmDelta = lmScores[i] - maxLM
                // Blend corpus frequency prior with neural context probability (suppress raw single ASCII letter in CN ctx)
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
        if let timings {
            timings.pointee.postRankNs = DispatchTime.now().uptimeNanoseconds &- tPost0
        }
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
        let baseMargin = 3.5

        if pool.count < 2 { return false }
        if hasUserMargins && memSnap.marginRawCodes.contains(rawLower) { return false }
        if hasActiveTopics && rawCode.count <= 6 { return false }

        let top0 = pool[pool.startIndex]
        if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: top0.text) { return false }
        if top0.nEdits > 0 || top0.isTypoRescue { return false }
        if top0.hasEn && hasUnknownEn(top0.text) { return false }

        let top0Lower = top0.text.lowercased()
        let top0IsVerifiedShort = (rawCode.count <= 8) && verifiedLexiconFullSpan.contains(top0.text)
        var runnerUpScore = -1e9
        var crossScriptRunnerUp = -1e9
        var anyKnownEnInPool = top0.hasEn && !hasUnknownEn(top0.text)

        for fc in pool.dropFirst() {
            if fc.isTypoRescue { return false }
            if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text) { continue }

            if fc.nEdits > 0 {
                if rawCode.count >= 6 && !top0IsVerifiedShort && fc.decoderScore >= top0.decoderScore - 4.5 {
                    return false
                }
                continue
            }

            let hw = fallbackHotwordByText[fc.text]
            if fc.isUserHotword || fc.isWorkspaceSafe || (hw?.isUserHotword ?? false) || (hw?.isWorkspaceSafe ?? false) {
                return false
            }

            if fc.text.lowercased() == top0Lower {
                return false
            }

            let isKnownEn = fc.hasEn && !hasUnknownEn(fc.text)
            if isKnownEn { anyKnownEnInPool = true }

            if fc.decoderScore > runnerUpScore {
                runnerUpScore = fc.decoderScore
            }
            if fc.hasEn != top0.hasEn && fc.decoderScore > crossScriptRunnerUp {
                crossScriptRunnerUp = fc.decoderScore
            }
        }

        // Odd-length pure-CN suspended initial (e.g. `wox` while typing `woxc`):
        // skip Stage-2 when there is no typo rescue, no valid English candidate in pool,
        // and no verified full-span abbreviation in lexicon.
        if !enableTypoRescue,
           rawCode.count >= 3,
           rawCode.count % 2 == 1,
           !top0.hasEn,
           !anyKnownEnInPool,
           context.appPrior != .englishHeavy,
           verifiedLexiconFullSpan.isEmpty {
            return true
        }

        guard !enableTypoRescue else { return false }
        guard runnerUpScore > -1e8 else { return true }
        let margin = top0.decoderScore - runnerUpScore

        if crossScriptRunnerUp > -1e8 {
            if context.appPrior == .englishHeavy && anyKnownEnInPool { return false }
            let crossMargin = top0.decoderScore - crossScriptRunnerUp
            if crossMargin < max(baseMargin + 1.5, 4.5) {
                return false
            }
        }

        var requiredMargin = baseMargin
        if !context.precedingText.isEmpty {
            requiredMargin += 1.2
            if rawCode.count == 2 {
                requiredMargin += 1.0
            }
        }
        return margin >= requiredMargin
    }
    #endif
}
