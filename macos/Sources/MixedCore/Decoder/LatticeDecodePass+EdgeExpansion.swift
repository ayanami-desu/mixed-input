import Foundation

extension LatticeDecodePass {
    /// Expand incoming edges landing at `targetJ` (`1...n`).
    /// Returns `(peeksNextByte, wasEmpty, exactEnMask)` so pure `dp[n]` can be cached safely for next keystroke.
    @discardableResult
    mutating func expandIncoming(
        targetJ: Int,
        isEndOfInput: Bool,
        cache: inout IncrementalLatticeCache
    ) -> (peeksNextByte: Bool, wasEmpty: Bool, exactEnMask: UInt32) {
        bucket.removeAll(keepingCapacity: true)
        let isRear = isEndOfInput
        var peekedNextByte = false

        // 1. Chinese Xiaohe Shuangpin edges (even lengths 2, 4, ..., 16) ending at `targetJ`
        expandChineseEdges(targetJ: targetJ, isEndOfInput: isEndOfInput, isRear: isRear, cache: &cache)

        // 1c. Preloaded mixed CN-EN lexicon edges (e.g. `upj` -> `U盘`, `bvj` -> `B站`)
        expandMixedCnEnEdges(targetJ: targetJ, isRear: isRear, cache: &cache)

        // 2. English / Proper-Noun / Tech-Token edges ending at `targetJ`
        var enSpanInfo: [EnglishFuzzySpan] = []
        let exactEnStartsMask = expandEnglishAndTechEdges(
            targetJ: targetJ,
            enSpanInfo: &enSpanInfo,
            cache: &cache
        )

        if isEndOfInput {
            expandIncompleteTail(exactEnMask: exactEnStartsMask, cache: &cache)
        }

        if decoder.enableFuzzyTyping {
            var bestExactScoreAtTarget = -Double.infinity
            for node in bucket where node.score > bestExactScoreAtTarget {
                bestExactScoreAtTarget = node.score
            }

            // 2b. Evaluate queued English 1-edit fuzzy spans ending at `targetJ`
            if !enSpanInfo.isEmpty {
                expandEnglishFuzzyEdges(
                    targetJ: targetJ,
                    enSpanInfo: enSpanInfo,
                    bestExactScoreAtTarget: bestExactScoreAtTarget,
                    peekedNextByte: &peekedNextByte,
                    cache: &cache
                )
            }

            // 1a-fuzzy. Bounded Xiaohe Shuangpin transposition & adjacent-key substitution ending at `targetJ`
            expandChineseFuzzyEdges(
                targetJ: targetJ,
                isRear: isRear,
                bestExactScoreAtTarget: bestExactScoreAtTarget,
                peekedNextByte: &peekedNextByte,
                cache: &cache
            )
        }

        // 3. OOV single-character escape edge when no edge landed at `targetJ`
        //    (deferred past `expandIncompleteTail` when `targetJ == n` in cached pure-DP mode).
        let wasEmptyBeforeOOV = bucket.isEmpty
        if wasEmptyBeforeOOV && (isEndOfInput || targetJ < n) {
            appendSingleCharOOV(targetJ: targetJ, cache: &cache)
        }

        if bucket.count > beamWidth || (decoder.enableBeamDeduplication && bucket.count > 1) {
            decoder.pruneBucket(&bucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
        }
        let peeksNextByte = peekedNextByte || MixedLatticeDecoder.isASCIIDigit(rawBytes[targetJ - 1])
        return (peeksNextByte, wasEmptyBeforeOOV, exactEnStartsMask)
    }

    // MARK: - 1. Chinese Xiaohe Shuangpin Edges

    private mutating func expandChineseEdges(
        targetJ: Int,
        isEndOfInput: Bool,
        isRear: Bool,
        cache: inout IncrementalLatticeCache
    ) {
        guard targetJ >= 2 && validLowerPairAt[targetJ - 2] else { return }

        let latticeWeights = decoder.latticeWeights
        let gramLM = decoder.gramLM
        let knownAllCJK = (decoder.mmapLexicon != nil)

        var len = 2
        while len <= Self.maxCnCodeLen && targetJ - len >= 0 {
            let i = targetJ - len
            if !validLowerPairAt[i] {
                break
            }
            let prevRange = cache.pureDpRanges[i]
            if !prevRange.isEmpty {
                let charCount = len / 2
                let isFullSpan = (isEndOfInput && i == 0 && len == n)
                let lookupLimit: Int = isFullSpan ? max(topK, 20) : (charCount == 1 ? 8 : 6)
                let isCompoundTailBa = (isRear && charCount == 1 && n >= 4 && i > 0 && lowerBytes[i] == 98 && lowerBytes[i + 1] == 97)
                var firstWeight = 0.0
                var hitCount = 0
                Self.forEachChineseHit(decoder: decoder, lowerBytes: lowerBytes, userSnap: userSnap, start: i, end: targetJ, limit: lookupLimit) { text, weight, score in
                    if hitCount == 0 { firstWeight = weight }
                    hitCount += 1
                    let singleCharAdjustment: Double
                    let multiCharFeatureVal: Double
                    if charCount == 1 {
                        singleCharAdjustment = singleCharPenalty
                        multiCharFeatureVal = 0.0
                    } else {
                        let logW = log10(max(weight, 10.0))
                        let minFactor: Double = (charCount >= 4) ? 0.60 : 0.20
                        let weightFactor = min(1.0, max(minFactor, (logW - 1.5) / 3.0))
                        multiCharFeatureVal = Double(charCount - 1) * weightFactor
                        singleCharAdjustment = multiCharFeatureVal * latticeWeights.multiCharLengthBonus
                    }
                    let baDelta: Double = isCompoundTailBa ? (text == "吧" ? 1.1 : (text == "把" ? -0.6 : 0.0)) : 0.0
                    let edgeScore = lexWeight * score + segmentBasePenalty + singleCharAdjustment + baDelta
                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                        ? LatticeFeatureVector(
                            lexiconLogProb: score,
                            segmentPenalty: 1.0,
                            multiCharLengthBonus: multiCharFeatureVal,
                            singleCharCnPenalty: charCount == 1 ? 1.0 : 0.0
                        )
                        : nil
                    let edgeFixed = baDelta + (charCount == 1 ? singleCharFallbackDelta : 0.0)
                    let encodedWord = gramLM?.preencodeWord(text)
                    decoder.extendArena(
                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                        rawStart: i, rawLen: len, text: text, isEnglish: false, isProperNoun: false,
                        edgeScore: edgeScore, isRear: isRear, encodedWord: encodedWord,
                        knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                        edgeFeatures: edgeFeat, edgeFixedOffset: edgeFixed, featureArena: &featureArena
                    )
                }
                if len == 2 {
                    weakSyllableCache[i] = (hitCount == 0) || firstWeight < 5_000.0
                } else if len == 4 {
                    exact4CharCache[i] = (hitCount > 0)
                }
            }
            len += 2
        }
    }

    // MARK: - 1c. Mixed CN-EN Lexicon Edges

    private mutating func emitMixedCnEn(
        prevRange: Range<Int>,
        rawStart i: Int,
        rawLen needLen: Int,
        text: String,
        score: Double,
        isProper: Bool,
        isRear: Bool,
        cache: inout IncrementalLatticeCache
    ) {
        let latticeWeights = decoder.latticeWeights
        let multiFactor = Double(max(text.count - 1, 1))
        let multiBonus = multiFactor * latticeWeights.multiCharLengthBonus + latticeWeights.mixedCnEnBonus
        let edgeScore = lexWeight * score + segmentBasePenalty + multiBonus
        let edgeFeat: LatticeFeatureVector? = trackFeatures
            ? LatticeFeatureVector(lexiconLogProb: score, segmentPenalty: 1.0, multiCharLengthBonus: multiFactor, mixedCnEnBonus: 1.0)
            : nil
        decoder.extendArena(
            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
            rawStart: i, rawLen: needLen, text: text, isEnglish: false, isProperNoun: isProper,
            edgeScore: edgeScore, isRear: isRear, encodedWord: decoder.gramLM?.preencodeWord(text),
            edgeFeatures: edgeFeat, featureArena: &featureArena
        )
    }

    private mutating func expandMixedCnEnEdges(
        targetJ: Int,
        isRear: Bool,
        cache: inout IncrementalLatticeCache
    ) {
        if let mmapLexicon = decoder.mmapLexicon {
            let mHits = incrementalSingleStep ? (targetJ == n ? mixedMatchesAtN : mixedMatchesAtPrev) : mixedMatchesByEnd[targetJ]
            if !mHits.isEmpty {
                var idx = 0
                while idx < mHits.count {
                    let i = mHits[idx].start
                    let needLen = targetJ - i
                    let prevRange = cache.pureDpRanges[i]
                    var nextIdx = idx + 1
                    while nextIdx < mHits.count && mHits[nextIdx].start == i { nextIdx += 1 }
                    if !prevRange.isEmpty {
                        let checkUser = userSnap?.mayHaveUserCode(length: needLen) ?? false
                        if checkUser, let userSnap {
                            let slice = lowerSliceString(i, targetJ)
                            if !userSnap.userFreqBoosts(for: slice).isEmpty || userSnap.hasForgotten {
                                var base: [LexiconEntry] = []
                                for k in idx..<nextIdx { base.append(mmapLexicon.entry(from: mHits[k].hit)) }
                                for entry in userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: 3, includeUserChinesePhrases: false) {
                                    emitMixedCnEn(
                                        prevRange: prevRange, rawStart: i, rawLen: needLen,
                                        text: entry.text, score: entry.score, isProper: entry.isProperNoun,
                                        isRear: isRear, cache: &cache
                                    )
                                }
                                idx = nextIdx
                                continue
                            }
                        }
                        for k in idx..<min(nextIdx, idx + 3) {
                            let hit = mHits[k].hit
                            let text = mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                            emitMixedCnEn(
                                prevRange: prevRange, rawStart: i, rawLen: needLen,
                                text: text, score: hit.score, isProper: hit.flags.contains(.isProper),
                                isRear: isRear, cache: &cache
                            )
                        }
                    }
                    idx = nextIdx
                }
            }
        } else if let lexicon = decoder.lexicon, targetJ >= 2 {
            let minMixedI = max(0, targetJ - 12)
            for i in minMixedI...(targetJ - 2) {
                let prevRange = cache.pureDpRanges[i]
                guard !prevRange.isEmpty else { continue }
                let needLen = targetJ - i
                let slice = lowerSliceString(i, targetJ)
                let base = lexicon.lookupMixedCnEn(code: slice, limit: 3)
                guard !base.isEmpty else { continue }
                let final = ((userSnap?.mayHaveUserCode(length: needLen) ?? false)
                    ? userSnap?.applyUserFreqBoosts(base, rawCode: slice, limit: 3, includeUserChinesePhrases: false)
                    : nil) ?? base
                for entry in final {
                    emitMixedCnEn(
                        prevRange: prevRange, rawStart: i, rawLen: needLen,
                        text: entry.text, score: entry.score, isProper: entry.isProperNoun,
                        isRear: isRear, cache: &cache
                    )
                }
            }
        }
    }

    // MARK: - 2. English / Proper-Noun / Tech-Token Edges

    private mutating func emitEnglishCandidate(
        prevRange: Range<Int>,
        rawStart i: Int,
        sliceLen: Int,
        text: String,
        entryScore: Double,
        isProper: Bool,
        hasUpper: Bool,
        hasTechChar: Bool,
        isKnownTech3: Bool,
        isHighConflict2: Bool,
        lowerSlice: String,
        cache: inout IncrementalLatticeCache
    ) {
        let latticeWeights = decoder.latticeWeights
        var adjust = 0.0
        var fixedAdjust = 0.0
        var properNounFeat = 0.0
        var shortBiasFeat = 0.0
        if hasUpper { adjust += latticeWeights.englishUppercaseBonus }
        if hasTechChar { adjust += latticeWeights.englishTechCharBonus }
        if isProper
            && sliceLen >= 3
            && (hasUpper || sliceLen >= 4 || isKnownTech3) {
            adjust += latticeWeights.englishProperNounBonus
            properNounFeat = 1.0
        }
        if sliceLen == 2 && !hasUpper {
            shortBiasFeat = decoder.shortTokenContextBias(
                context: context,
                isKnownTechAcronym: isHighConflict2,
                tokenLower: lowerSlice
            )
            adjust += latticeWeights.shortEnContextDelta * shortBiasFeat
        } else if sliceLen == 3 && !hasUpper && !hasTechChar && !isKnownTech3 {
            switch context.appPrior {
            case .englishHeavy: break
            case .balanced:
                let d = hasPrevTechSignal ? -2.5 : -7.5
                adjust += d; fixedAdjust += d
            case .chineseHeavy:
                let d = hasPrevTechSignal ? -4.0 : -8.5
                adjust += d; fixedAdjust += d
            }
        }
        let edgeScore = lexWeight * entryScore + segmentBasePenalty + adjust
        let edgeFeat: LatticeFeatureVector? = trackFeatures
            ? LatticeFeatureVector(
                lexiconLogProb: entryScore,
                segmentPenalty: 1.0,
                englishUppercaseBonus: hasUpper ? 1.0 : 0.0,
                englishTechCharBonus: hasTechChar ? 1.0 : 0.0,
                englishProperNounBonus: properNounFeat,
                shortEnContextDelta: shortBiasFeat
            )
            : nil
        decoder.extendArena(
            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
            rawStart: i, rawLen: sliceLen, text: text, isEnglish: true,
            isProperNoun: isProper || hasUpper, edgeScore: edgeScore,
            edgeFeatures: edgeFeat, edgeFixedOffset: fixedAdjust, featureArena: &featureArena
        )
    }

    private mutating func expandEnglishAndTechEdges(
        targetJ: Int,
        enSpanInfo: inout [EnglishFuzzySpan],
        cache: inout IncrementalLatticeCache
    ) -> UInt32 {
        let minEnI = max(0, targetJ - Self.maxEnLen)
        var hasUpper = false
        var hasTechChar = false
        var allDigits = true
        var allASCIILetters = true
        var allUpperLetters = true
        var exactEnStartsMask: UInt32 = 0 // bit k set if exact English word spans [targetJ - k ..< targetJ] for k <= 31

        let mmapLexicon = decoder.mmapLexicon
        let enHitsForJ = (mmapLexicon != nil) ? (incrementalSingleStep ? (targetJ == n ? enMatchesAtN : enMatchesAtPrev) : enMatchesByEnd[targetJ]) : []
        var enHitCursor = enHitsForJ.count - 1
        let overlayHitsForJ = hasOverlayTrie ? (incrementalSingleStep ? (targetJ == n ? overlayMatchesAtN : overlayMatchesAtPrev) : overlayMatchesByEnd[targetJ]) : []
        var overlayHitCursor = overlayHitsForJ.count - 1

        var i = targetJ - 1
        while i >= minEnI {
            let b = rawBytes[i]
            let isDigit = (b >= 48 && b <= 57)
            let isUpper = (b >= 65 && b <= 90)
            let isLower = (b >= 97 && b <= 122)
            let isAlpha = isUpper || isLower
            let isSep = (b == 46 || b == 45 || b == 95 || b == 58) // . - _ :

            if !isDigit && !isAlpha && !isSep {
                break
            }
            let hadUpperAfterI = hasUpper
            if isUpper { hasUpper = true } else { allUpperLetters = false }
            if isDigit || isSep { hasTechChar = true; allASCIILetters = false }
            if !isDigit { allDigits = false }
            if !isAlpha { allASCIILetters = false }

            let sliceLen = targetJ - i
            let prevRange = cache.pureDpRanges[i]
            while enHitCursor >= 0 && enHitsForJ[enHitCursor].start > i { enHitCursor -= 1 }
            let enHitEndIdx = enHitCursor
            while enHitCursor >= 0 && enHitsForJ[enHitCursor].start == i { enHitCursor -= 1 }
            let enHitStartIdx = enHitCursor + 1
            let hasMmapEnHits = (enHitStartIdx <= enHitEndIdx)

            while overlayHitCursor >= 0 && overlayHitsForJ[overlayHitCursor].start > i { overlayHitCursor -= 1 }
            let overlayMatchIdx = (overlayHitCursor >= 0 && overlayHitsForJ[overlayHitCursor].start == i) ? overlayHitCursor : -1
            if overlayMatchIdx >= 0 { overlayHitCursor -= 1 }
            let hasOverlayHits = (overlayMatchIdx >= 0)

            if !prevRange.isEmpty {
                // Standalone maximal integer run (`5`, `2026`)
                if allDigits,
                   (i == 0 || !MixedLatticeDecoder.isASCIIDigit(rawBytes[i - 1])),
                   (targetJ == n || !MixedLatticeDecoder.isASCIIDigit(rawBytes[targetJ])) {
                    let slice = asciiSliceString(i, targetJ)
                    decoder.extendArena(
                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                        rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: false,
                        edgeScore: -8.5 + segmentBasePenalty,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: -8.5, featureArena: &featureArena
                    )
                    i -= 1
                    continue
                }

                if sliceLen == 1 && n > 1 {
                    i -= 1
                    continue
                }

                // Atomic URL / domain / filename / version
                if hasTechChar {
                    let slice = asciiSliceString(i, targetJ)
                    let dec = decoder
                    let ovSnap = overlaySnap
                    if let atomicScore = LexicalTokenRecognizer.atomicDomainOrVersionScore(
                        slice,
                        hasEnglish: { Self.hasEnglishEntryKey(decoder: dec, overlaySnap: ovSnap, $0) }
                    ) {
                        let displayText = (sliceLen == 9 && lowerSliceString(i, targetJ) == "readme.md") ? "README.md" : slice
                        decoder.extendArena(
                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                            rawStart: i, rawLen: sliceLen, text: displayText, isEnglish: true, isProperNoun: false,
                            edgeScore: atomicScore + segmentBasePenalty,
                            edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                            edgeFixedOffset: atomicScore, featureArena: &featureArena
                        )
                        i -= 1
                        continue
                    }
                }

                let isCamelOrAcronym: Bool
                if hasUpper {
                    let dec = decoder
                    let lBytes = lowerBytes
                    let ovSnap = overlaySnap
                    isCamelOrAcronym = LexicalTokenRecognizer.isExplicitCamelOrAcronymRun(
                        bytes: rawBytes,
                        start: i,
                        end: targetJ,
                        hasEnglish: { Self.hasEnglishEntry(decoder: dec, lowerBytes: lBytes, overlaySnap: ovSnap, start: $0, end: $1) }
                    )
                } else {
                    isCamelOrAcronym = false
                }
                if isCamelOrAcronym {
                    let slice = asciiSliceString(i, targetJ)
                    decoder.extendArena(
                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                        rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: true,
                        edgeScore: -8.2 + segmentBasePenalty,
                        edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                        edgeFixedOffset: -8.2, featureArena: &featureArena
                    )
                }

                let checkUserEn = userSnap?.mayHaveUserCode(length: sliceLen) ?? false
                var spanHasExactEn = false
                var spanHasStrongExactEn = false

                if let mmapLexicon, !hasOverlayHits, !checkUserEn {
                    if hasMmapEnHits {
                        spanHasExactEn = true
                        let topHit = enHitsForJ[enHitStartIdx].hit
                        spanHasStrongExactEn = topHit.flags.contains(.isTech) || topHit.score >= -17.0
                        if sliceLen < 32 { exactEnStartsMask |= (1 &<< UInt32(sliceLen)) }
                        let needLowerStr = (sliceLen == 2 && !hasUpper) || (sliceLen == 3 && !context.workspaceTier2Tokens.isEmpty)
                        let lowerSlice = needLowerStr ? lowerSliceString(i, targetJ) : ""
                        let hitEnd = min(enHitEndIdx, enHitStartIdx + 1)
                        for k in enHitStartIdx...hitEnd {
                            let hit = enHitsForJ[k].hit
                            let isKnownTech3 = (sliceLen == 3) && (
                                hit.flags.contains(.isKnownTech3) || context.workspaceTier2Tokens.contains(lowerSlice)
                            )
                            let text = hasUpper
                                ? asciiSliceString(i, targetJ)
                                : mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                            emitEnglishCandidate(
                                prevRange: prevRange, rawStart: i, sliceLen: sliceLen, text: text,
                                entryScore: hit.score, isProper: hit.flags.contains(.isProper),
                                hasUpper: hasUpper, hasTechChar: hasTechChar,
                                isKnownTech3: isKnownTech3,
                                isHighConflict2: hit.flags.contains(.isHighConflict2),
                                lowerSlice: lowerSlice, cache: &cache
                            )
                        }
                    }
                } else {
                    var combined: [LexiconEntry] = []
                    if let mmapLexicon, hasMmapEnHits {
                        let takeEnd = min(enHitEndIdx, enHitStartIdx + 5)
                        for k in enHitStartIdx...takeEnd { combined.append(mmapLexicon.entry(from: enHitsForJ[k].hit)) }
                    }
                    if hasOverlayHits {
                        combined.append(contentsOf: overlayHitsForJ[overlayMatchIdx].entries)
                    }
                    let enEntries: [LexiconEntry]
                    var cachedLower: String?
                    if combined.isEmpty {
                        enEntries = []
                    } else if checkUserEn, let userSnap {
                        let lower = lowerSliceString(i, targetJ)
                        cachedLower = lower
                        enEntries = userSnap.applyUserFreqBoosts(combined, rawCode: lower, limit: 2, includeUserChinesePhrases: false)
                    } else if hasMmapEnHits && hasOverlayHits {
                        enEntries = UserMemorySnapshot.deduplicateOverlayEntries(combined, limit: 2)
                    } else {
                        enEntries = Array(combined.prefix(2))
                    }

                    if !enEntries.isEmpty {
                        spanHasExactEn = true
                        spanHasStrongExactEn = enEntries.contains { $0.score >= -16.8 }
                        if sliceLen < 32 { exactEnStartsMask |= (1 &<< UInt32(sliceLen)) }
                        let lowerSlice = cachedLower ?? lowerSliceString(i, targetJ)
                        let sliceStr = hasUpper ? asciiSliceString(i, targetJ) : ""
                        for entry in enEntries {
                            let isKnownTech3 = (sliceLen == 3) && (
                                MixedLatticeDecoder.overlayTechThreeLetterTokens.contains(lowerSlice)
                                    || context.workspaceTier2Tokens.contains(lowerSlice)
                                    || entry.weight >= 30_000.0
                            )
                            emitEnglishCandidate(
                                prevRange: prevRange, rawStart: i, sliceLen: sliceLen,
                                text: hasUpper ? sliceStr : entry.text,
                                entryScore: entry.score, isProper: entry.isProperNoun,
                                hasUpper: hasUpper, hasTechChar: hasTechChar,
                                isKnownTech3: isKnownTech3,
                                isHighConflict2: CandidateReranker.highConflictShortAcronyms.contains(lowerSlice),
                                lowerSlice: lowerSlice, cache: &cache
                            )
                        }
                    }
                }

                if !spanHasStrongExactEn {
                    if decoder.enableFuzzyTyping && !isCamelOrAcronym && !hasTechChar
                        && sliceLen >= KeyboardGeometry.minEnglishFuzzyLength
                        && sliceLen <= 12
                        && !allUpperLetters
                        && allASCIILetters {
                        enSpanInfo.append(
                            EnglishFuzzySpan(
                                start: i,
                                hasUpper: hasUpper,
                                hasTechChar: hasTechChar,
                                allASCIILetters: allASCIILetters,
                                allUpper: allUpperLetters,
                                isCamel: isCamelOrAcronym,
                                exactEmpty: !spanHasExactEn
                            )
                        )
                    }
                }
                if !spanHasExactEn {
                    if hasTechChar {
                        let dec = decoder
                        let rBytes = rawBytes
                        let lBytes = lowerBytes
                        let ovSnap = overlaySnap
                        let uSnap = userSnap
                        if let alnum = LexicalTokenRecognizer.attachedEnglishNumericCandidate(
                            bytes: rBytes,
                            start: i,
                            end: targetJ,
                            isAllValidShuangpinPairs: { dec.isAllValidShuangpinPairs(bytes: rBytes, start: $0, end: $1) },
                            lookupEnglish: { Self.lookupEnglishEntries(decoder: dec, lowerBytes: lBytes, overlaySnap: ovSnap, userSnap: uSnap, start: $0, end: $1, limit: $2) }
                        ) {
                            decoder.extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: sliceLen, text: alnum.text, isEnglish: true, isProperNoun: alnum.isProperNoun,
                                edgeScore: alnum.score + segmentBasePenalty,
                                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 1.0) : nil,
                                edgeFixedOffset: alnum.score, featureArena: &featureArena
                            )
                            i -= 1
                            continue
                        }
                    }
                    var emittedCompactOOV = false
                    if sliceLen >= 2 && sliceLen <= 12 {
                        let dec = decoder
                        let rBytes = rawBytes
                        if LexicalTokenRecognizer.isCompactOOVTechToken(
                            bytes: rBytes,
                            start: i,
                            end: targetJ,
                            isAllValidShuangpinPairs: { dec.isAllValidShuangpinPairs(bytes: rBytes, start: $0, end: $1) }
                        ) {
                            emittedCompactOOV = true
                            let slice = asciiSliceString(i, targetJ)
                            let isUpperAlnumCode = MixedLatticeDecoder.isASCIIUpper(rawBytes[i])
                                && hasTechChar
                                && MixedLatticeDecoder.containsASCIIDigit(rawBytes, start: i, end: targetJ)
                            let edgeScore = isUpperAlnumCode ? (-8.2 + segmentBasePenalty) : (-11.0 - Double(sliceLen) * 2.2)
                            decoder.extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true, isProperNoun: hasUpper,
                                edgeScore: edgeScore,
                                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: isUpperAlnumCode ? 1.0 : 0.0) : nil,
                                edgeFixedOffset: isUpperAlnumCode ? -8.2 : (-11.0 - Double(sliceLen) * 2.2),
                                featureArena: &featureArena
                            )
                        }
                    }
                    if !emittedCompactOOV,
                       !isCamelOrAcronym,
                       !hasTechChar,
                       allASCIILetters,
                       sliceLen >= 5,
                       sliceLen <= 20,
                       let englishLM = decoder.englishLM,
                       englishLM.hasCharModel
                    {
                        let validCase = !hadUpperAfterI
                        let longEnSuffixMask = exactEnStartsMask & ~UInt32(0x0F)
                        let swallowsLongEnSuffix = longEnSuffixMask != 0
                            && (sliceLen - (31 - longEnSuffixMask.leadingZeroBitCount)) >= 4
                        let dec = decoder
                        let rBytes = rawBytes
                        let isPureShuangpin = ((sliceLen & 1) == 0 && dec.isAllValidShuangpinPairs(bytes: rBytes, start: i, end: targetJ))
                            || ((sliceLen & 1) == 1 && dec.isAllValidShuangpinPairs(bytes: rBytes, start: i, end: targetJ - 1))
                        if validCase && !swallowsLongEnSuffix && !isPureShuangpin
                            && !isExact4CharPhrase(at: i)
                            && !isExact4CharPhrase(at: targetJ - 4)
                        {
                            let lBytes = lowerBytes
                            let charScore = lBytes.withUnsafeBufferPointer {
                                englishLM.scoreCharOOV(lowerBytes: $0, start: i, end: targetJ)
                            }
                            if charScore.avgLLR >= 0.45 && charScore.avgEnLogP >= -3.35 {
                                let uSnap = userSnap
                                let ovSnap = overlaySnap
                                let hasCn: (Int, Int) -> Bool = {
                                    Self.hasChineseEntry(decoder: dec, lowerBytes: lBytes, userSnap: uSnap, start: $0, end: $1)
                                }
                                let hasEn: (Int, Int) -> Bool = {
                                    Self.hasEnglishEntry(decoder: dec, lowerBytes: lBytes, overlaySnap: ovSnap, start: $0, end: $1)
                                }
                                var splitsCleanly =
                                    dec.canSplitIntoChinesePrefixAndExactEnglish(bytes: rBytes, start: i, end: targetJ, hasChinese: hasCn, hasEnglish: hasEn)
                                    || dec.canSplitIntoExactEnglishPrefixAndChinese(bytes: rBytes, start: i, end: targetJ, hasChinese: hasCn, hasEnglish: hasEn)
                                if !splitsCleanly && sliceLen >= 6 {
                                    var splitK = i + 3
                                    while splitK <= targetJ - 3 {
                                        if hasEn(i, splitK) && hasEn(splitK, targetJ) {
                                            splitsCleanly = true
                                            break
                                        }
                                        splitK += 1
                                    }
                                }
                                if !splitsCleanly {
                                    let slice = asciiSliceString(i, targetJ)
                                    let latticeWeights = decoder.latticeWeights
                                    let edgeScore = latticeWeights.oovEnSegmentBias
                                        + segmentBasePenalty
                                        + latticeWeights.oovEnCharLogP * charScore.enLogP
                                        + latticeWeights.oovEnSpLLR * charScore.avgLLR
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(
                                            segmentPenalty: 1.0,
                                            oovEnSegmentBias: 1.0,
                                            oovEnCharLogP: charScore.enLogP,
                                            oovEnSpLLR: charScore.avgLLR
                                        )
                                        : nil
                                    decoder.extendArena(
                                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                        rawStart: i, rawLen: sliceLen, text: slice, isEnglish: true,
                                        isProperNoun: hasUpper, edgeScore: edgeScore,
                                        edgeFeatures: edgeFeat, edgeFixedOffset: 0.0,
                                        featureArena: &featureArena
                                    )
                                }
                            }
                        }
                    }
                }
            }
            i -= 1
        }
        return exactEnStartsMask
    }

    // MARK: - 3. Single-Character OOV Escape Edge

    /// Single-character OOV escape edge when no edge landed at `targetJ`,
    /// skipping valid Chinese syllable starts (`validLowerPairAt[targetJ - 1]`) so
    /// split syllables like `v + ifh5` can never undercut real Chinese `vi + fh + 5`.
    mutating func appendSingleCharOOV(targetJ: Int, cache: inout IncrementalLatticeCache) {
        let prevIdxForOOV = targetJ - 1
        let suppressForValidCnPair: Bool
        if targetJ < n && validLowerPairAt[prevIdxForOOV] {
            suppressForValidCnPair = hasChineseEntry(start: prevIdxForOOV, end: targetJ + 1)
        } else {
            suppressForValidCnPair = false
        }
        let prevRangeOOV = cache.pureDpRanges[prevIdxForOOV]
        if !suppressForValidCnPair && !prevRangeOOV.isEmpty {
            let single = asciiSliceString(prevIdxForOOV, targetJ)
            decoder.extendArena(
                cache: &cache, prevRange: prevRangeOOV, into: &bucket, env: env,
                rawStart: prevIdxForOOV, rawLen: 1, text: single, isEnglish: true, isProperNoun: false,
                edgeScore: -24.0,
                edgeFeatures: trackFeatures ? LatticeFeatureVector(segmentPenalty: 0.0) : nil,
                edgeFixedOffset: -24.0, featureArena: &featureArena
            )
        }
    }
}
