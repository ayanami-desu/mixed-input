import Foundation

extension LatticeDecodePass {
    // MARK: - Trailing Incomplete Xiaohe Syllable Completion

    /// Trailing incomplete Xiaohe syllable prefix completion (cursor-end only; shared by both cached and feature-tracking modes).
    mutating func expandIncompleteTail(exactEnMask: UInt32, cache: inout IncrementalLatticeCache) {
        guard let lastByte = rawBytes.last, decoder.scheme.isValidInitialByte(lastByte) else { return }

        let latticeWeights = decoder.latticeWeights
        let gramLM = decoder.gramLM
        let mmapLexicon = decoder.mmapLexicon
        let lexicon = decoder.lexicon

        let minI = max(0, n - 7)
        var bestBucketBefore1b = -Double.infinity
        for node in bucket where node.score > bestBucketBefore1b {
            bestBucketBefore1b = node.score
        }
        var i = n - 1
        while i >= minI {
            let remaining = n - i
            if remaining >= 3 && !validLowerPairAt[i] { break }
            if remaining % 2 == 1 {
                let precededByTechSep = i > 0 && (rawBytes[i - 1] == 46 || rawBytes[i - 1] == 58 || rawBytes[i - 1] == 95 || rawBytes[i - 1] == 45)
                let prevRange = cache.pureDpRanges[i]
                if !precededByTechSep && !prevRange.isEmpty {
                    let maxPrevScore = cache.nodeArena[prevRange.lowerBound].score
                    let isKnownEnWordMid = (remaining >= 3 && i > 0 && (exactEnMask & (1 &<< UInt32(remaining))) != 0)
                    let skipMidLong = (remaining >= 5 && i > 0)
                    let offBeam = (remaining >= 3 && bestBucketBefore1b > -Double.infinity && maxPrevScore < bestBucketBefore1b + 4.0 && i > 0)
                    if !isKnownEnWordMid && !skipMidLong && !offBeam {
                        var hasUpper = false
                        for k in i..<n where rawBytes[k] >= 65 && rawBytes[k] <= 90 { hasUpper = true; break }
                        if !hasUpper {
                            if remaining == 1 {
                                let initLimit = (n == 1) ? min(max(topK, 10), 20) : 6
                                let checkUser1 = userSnap?.mayHaveUserCode(length: 1) ?? false
                                let fetchLim = checkUser1 ? max(initLimit, 12) : initLimit
                                var base: [LexiconEntry] = []
                                if let mmapLexicon {
                                    mmapLexicon.forEachChineseInitial(byte: lastByte, limit: fetchLim) {
                                        base.append(mmapLexicon.entry(from: $0))
                                    }
                                } else {
                                    base = lexicon?.lookupChineseInitial(initial: Character(UnicodeScalar(lastByte)), limit: fetchLim) ?? []
                                }
                                let entries: [LexiconEntry]
                                if checkUser1, let userSnap {
                                    let initStr = lowerSliceString(n - 1, n)
                                    entries = (!userSnap.userFreqBoosts(for: initStr).isEmpty || userSnap.hasForgotten)
                                        ? userSnap.applyUserFreqBoosts(base, rawCode: initStr, limit: initLimit, isSingleInitialKey: true)
                                        : Array(base.prefix(initLimit))
                                } else {
                                    entries = base
                                }
                                for entry in entries {
                                    let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                        lexiconScore: entry.score,
                                        prefixCodeLength: 1,
                                        targetCodeLength: 2
                                    )
                                    let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty
                                        + latticeWeights.incompleteInitialPenalty + curveBonus
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(
                                            lexiconLogProb: entry.score,
                                            segmentPenalty: 1.0,
                                            singleCharCnPenalty: 1.0,
                                            incompleteInitialPenalty: 1.0,
                                            incompletePrefixFreqCurve: curveVal
                                        )
                                        : nil
                                    decoder.extendArena(
                                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                        rawStart: i, rawLen: 1, text: entry.text, isEnglish: false, isProperNoun: false,
                                        edgeScore: edgeScore, isRear: true, encodedWord: gramLM?.preencodeWord(entry.text),
                                        knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                        edgeFeatures: edgeFeat, edgeFixedOffset: singleCharFallbackDelta, featureArena: &featureArena
                                    )
                                }
                            } else {
                                let tailSlice = asciiSliceString(i, n)
                                var base: [LexiconEntry] = []
                                if let mmapLexicon {
                                    lowerBytes.withUnsafeBufferPointer { buf in
                                        mmapLexicon.forEachChineseOddPrefix(bytes: UnsafeBufferPointer(rebasing: buf[i..<n]), limit: 3) {
                                            base.append(mmapLexicon.entry(from: $0))
                                        }
                                    }
                                } else {
                                    base = lexicon?.lookupChinesePrefix(spPrefix: tailSlice, exactCodeLength: remaining + 1, limit: 3) ?? []
                                }
                                var entries: [LexiconEntry]
                                let preferredUserCN: (text: String, count: Int, lastUsedTs: Int64)?
                                if let userSnap {
                                    let userPrefixed = userSnap.userPhrases(matchingPrefix: tailSlice, exactCodeLength: remaining + 1)
                                    if !userPrefixed.isEmpty { base.append(contentsOf: userPrefixed) }
                                    entries = (userSnap.hasUserFreqOrPhrases || userSnap.hasForgotten)
                                        ? userSnap.applyUserFreqBoosts(base, rawCode: tailSlice, limit: 3)
                                        : Array(base.prefix(3))
                                    preferredUserCN = !hasPrevTechSignal ? userSnap.preferredChineseUserSelection(for: tailSlice) : nil
                                } else {
                                    entries = base
                                    preferredUserCN = nil
                                }
                                if let pref = preferredUserCN, !entries.contains(where: { $0.text == pref.text }) {
                                    entries.insert(LexiconEntry(text: pref.text, weight: 2_000_000.0, isEnglish: false), at: 0)
                                }
                                let charCount = (remaining + 1) / 2
                                let multiCharBonus = Double(charCount - 1) * latticeWeights.multiCharLengthBonus
                                for entry in entries {
                                    let isPreferredByUser = (preferredUserCN?.text == entry.text)
                                    let curveVal = LatticeFeatureVector.incompletePrefixCurveValue(
                                        lexiconScore: entry.score,
                                        prefixCodeLength: remaining,
                                        targetCodeLength: remaining + 1
                                    )
                                    let curveBonus = latticeWeights.incompletePrefixFreqCurve * curveVal
                                    let incompletePhrasePenalty = isPreferredByUser
                                        ? 2.0
                                        : (latticeWeights.incompletePhrasePenalty + curveBonus)
                                    let edgeScore = lexWeight * entry.score + segmentBasePenalty + multiCharBonus + incompletePhrasePenalty
                                    let edgeFeat: LatticeFeatureVector? = trackFeatures
                                        ? LatticeFeatureVector(
                                            lexiconLogProb: entry.score,
                                            segmentPenalty: 1.0,
                                            multiCharLengthBonus: Double(charCount - 1),
                                            incompletePhrasePenalty: isPreferredByUser ? 0.0 : 1.0,
                                            incompletePrefixFreqCurve: isPreferredByUser ? 0.0 : curveVal
                                        )
                                        : nil
                                    decoder.extendArena(
                                        cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                        rawStart: i, rawLen: remaining, text: entry.text, isEnglish: false, isProperNoun: false,
                                        edgeScore: edgeScore, isRear: true, encodedWord: gramLM?.preencodeWord(entry.text),
                                        knownAllCJK: mmapLexicon != nil, isMultiSyllableInput: n > 2,
                                        edgeFeatures: edgeFeat, edgeFixedOffset: isPreferredByUser ? 2.0 : 0.0, featureArena: &featureArena
                                    )
                                }
                            }
                        }
                    }
                }
            }
            i -= 2
        }
    }

    // MARK: - 2b. English 1-Edit Fuzzy Spans

    mutating func expandEnglishFuzzyEdges(
        targetJ: Int,
        enSpanInfo: [EnglishFuzzySpan],
        bestExactScoreAtTarget: Double,
        peekedNextByte: inout Bool,
        cache: inout IncrementalLatticeCache
    ) {
        let latticeWeights = decoder.latticeWeights
        let mmapLexicon = decoder.mmapLexicon

        for span in enSpanInfo {
            let i = span.start
            let sliceLen = targetJ - i
            let prevRange = cache.pureDpRanges[i]
            let maxPrevAtI = cache.nodeArena[prevRange.lowerBound].score
            if bucket.count >= beamWidth && bestExactScoreAtTarget > -Double.infinity && maxPrevAtI < bestExactScoreAtTarget - 16.0 {
                continue
            }
            var hasNonFuzzyAtI = false
            for nodeIdx in prevRange {
                if !cache.nodeArena[nodeIdx].lastSegmentWasFuzzy && cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                    hasNonFuzzyAtI = true
                    break
                }
            }
            guard hasNonFuzzyAtI else { continue }
            guard !isExact4CharPhrase(at: i) else { continue }

            // Conservative lazy fuzzy gating: skip 4-byte English fuzzy if `i..<i+4` is already
            // two strong Chinese syllables (`>= 5000`); never skip >= 5-byte typos (`pytohn`, `reids`).
            let twoCharWeak = isSyllableWeakOrInvalid(at: i)
            if sliceLen == 4 && !twoCharWeak && i + 4 <= n && !isSyllableWeakOrInvalid(at: i + 2) {
                continue
            }

            let dec = decoder
            let lBytes = lowerBytes
            let uSnap = userSnap
            let ovSnap = overlaySnap
            let hasCn: (Int, Int) -> Bool = { Self.hasChineseEntry(decoder: dec, lowerBytes: lBytes, userSnap: uSnap, start: $0, end: $1) }
            let hasEn: (Int, Int) -> Bool = { Self.hasEnglishEntry(decoder: dec, lowerBytes: lBytes, overlaySnap: ovSnap, start: $0, end: $1) }

            guard !dec.isAllValidShuangpinPairs(bytes: rawBytes, start: i, end: targetJ),
                  !dec.isInsideValidShuangpinRun(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasCn) else {
                continue
            }

            let fuzzyHits: [(entry: LexiconEntry, penalty: Double)] = rawBytes.withUnsafeBufferPointer { rBuf in
                lBytes.withUnsafeBufferPointer { lBuf in
                    if let mmapLexicon {
                        let mHits = mmapLexicon.lookupEnglishFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: i, end: targetJ, limit: 2)
                        if !mHits.isEmpty { return mHits }
                    }
                    if let ovSnap, ovSnap.hasFuzzyEntries {
                        return ovSnap.lookupFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: i, end: targetJ, limit: 2)
                    }
                    return []
                }
            }
            guard !fuzzyHits.isEmpty else { continue }

            let enSummary = exactEnSummary(at: i, peekedNextByte: &peekedNextByte)
            if enSummary.maxLen >= 5 && sliceLen <= enSummary.maxLen + 1 { continue }
            if sliceLen >= 4 && sliceLen + 1 < 32 && (enSummary.lensMask & (1 &<< UInt32(sliceLen + 1))) != 0 { continue }
            if sliceLen >= 5 && dec.canSplitIntoChinesePrefixAndExactEnglish(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasCn, hasEnglish: hasEn) {
                continue
            }

            let hasExactEnPrefixAndCnSuffix = (sliceLen >= 5)
                && dec.canSplitIntoExactEnglishPrefixAndChinese(bytes: rawBytes, start: i, end: targetJ, hasChinese: hasCn, hasEnglish: hasEn)
            let lowerSlice = lowerSliceString(i, targetJ)
            for hit in fuzzyHits {
                let lowerCan = hit.entry.text.lowercased()
                if sliceLen < n && (lowerSlice.dropFirst() == lowerCan || lowerSlice.dropLast() == lowerCan) {
                    continue
                }
                if hasExactEnPrefixAndCnSuffix && (hit.entry.text.count != sliceLen || !hit.entry.isProperNoun) {
                    continue
                }
                if sliceLen >= 5 && hit.entry.text.count < sliceLen && hasEnglishEntry(start: i + 1, end: targetJ) {
                    continue
                }
                if sliceLen == 4 && !hit.entry.isProperNoun && hit.entry.weight < 12_000 {
                    continue
                }
                let fuzzyMag = abs(hit.penalty)
                let fuzzyCost = latticeWeights.fuzzySpatialPenalty * hit.penalty + latticeWeights.fuzzyEnglishBias - 0.8
                let edgeScore = lexWeight * hit.entry.score + segmentBasePenalty + fuzzyCost
                let edgeFeat: LatticeFeatureVector? = trackFeatures
                    ? LatticeFeatureVector(
                        lexiconLogProb: hit.entry.score,
                        segmentPenalty: 1.0,
                        fuzzySpatialPenalty: hit.penalty,
                        fuzzyEnglishBias: 1.0
                    )
                    : nil
                decoder.extendArena(
                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                    rawStart: i, rawLen: sliceLen, text: hit.entry.text, isEnglish: true, isProperNoun: hit.entry.isProperNoun,
                    edgeScore: edgeScore, edgeFuzzyPenalty: fuzzyMag,
                    edgeFeatures: edgeFeat, edgeFixedOffset: -0.8, featureArena: &featureArena
                )
                peekedNextByte = true
            }
        }
    }

    // MARK: - 1a-fuzzy. Bounded Xiaohe Shuangpin Fuzzy Transposition & Substitution

    mutating func expandChineseFuzzyEdges(
        targetJ: Int,
        isRear: Bool,
        bestExactScoreAtTarget: Double,
        peekedNextByte: inout Bool,
        cache: inout IncrementalLatticeCache
    ) {
        let latticeWeights = decoder.latticeWeights
        let scheme = decoder.scheme
        let gramLM = decoder.gramLM
        let knownAllCJK = (decoder.mmapLexicon != nil)

        // 4-char span fuzzy (`i = targetJ - 4`)
        if targetJ >= 4 {
            let i = targetJ - 4
            let prevRange = cache.pureDpRanges[i]
            let maxPrevAtI = prevRange.isEmpty ? -Double.infinity : cache.nodeArena[prevRange.lowerBound].score
            if !prevRange.isEmpty,
               (bestExactScoreAtTarget == -Double.infinity || maxPrevAtI >= bestExactScoreAtTarget - 14.0),
               MixedLatticeDecoder.isAllASCIILower(rawBytes, start: i, end: targetJ),
               !isExact4CharPhrase(at: i) {
                var hasNonFuzzyAtI = false
                for nodeIdx in prevRange where cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                    hasNonFuzzyAtI = true; break
                }
                let p1Weak = isSyllableWeakOrInvalid(at: i)
                let p2Weak = p1Weak ? false : isSyllableWeakOrInvalid(at: i + 2)
                let bothStrongValidSyllables = !p1Weak && !p2Weak
                let p1Valid = validLowerPairAt[i]
                let p2Valid = validLowerPairAt[i + 2]
                let needsTrans = !bothStrongValidSyllables
                let candSub1 = p1Weak && p2Valid
                let candSub2 = !p1Weak && p2Weak && p1Valid

                if hasNonFuzzyAtI && (needsTrans || candSub1 || candSub2) {
                    let p1 = (candSub1 || candSub2) ? asciiSliceString(i, i + 2) : ""
                    let p2 = (candSub1 || candSub2) ? asciiSliceString(i + 2, targetJ) : ""
                    let needsSub1 = candSub1 && !CandidateReranker.highConflictShortAcronyms.contains(p1)
                    let needsSub2 = candSub2 && !CandidateReranker.highConflictShortAcronyms.contains(p2)
                    if needsTrans || needsSub1 || needsSub2 {
                        let enSummary = exactEnSummary(at: i, peekedNextByte: &peekedNextByte)
                        if !enSummary.has4Plus {
                            if needsTrans {
                                let slice4 = asciiSliceString(i, targetJ)
                                for trans in KeyboardGeometry.fuzzyShuangpinTranspositions(for: slice4, scheme: scheme, hasExactPhraseMatch: false) {
                                    let fuzzyMag = abs(trans.penalty)
                                    let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6)
                                    for entry in lookupChineseEntries(spCode: trans.code, limit: 3) {
                                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                                            ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, multiCharLengthBonus: 1.0, fuzzyChineseTransposeBias: 1.0)
                                            : nil
                                        decoder.extendArena(
                                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                            rawStart: i, rawLen: 4, text: entry.text, isEnglish: false, isProperNoun: false,
                                            edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                            edgeFuzzyPenalty: fuzzyMag, knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                                            edgeFeatures: edgeFeat, edgeFixedOffset: trans.penalty + 4.6, featureArena: &featureArena
                                        )
                                    }
                                }
                            }

                            if needsSub1 || needsSub2 {
                                var subCandidates: [(code: String, penalty: Double)] = []
                                if needsSub1 {
                                    for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: p1, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 6) {
                                        subCandidates.append((sub.code + p2, sub.penalty))
                                    }
                                }
                                if needsSub2 {
                                    for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: p2, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 6) {
                                        subCandidates.append((p1 + sub.code, sub.penalty))
                                    }
                                }
                                for sub in subCandidates {
                                    let fuzzyMag = abs(sub.penalty)
                                    let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty + latticeWeights.fuzzyChineseSubBias
                                    for entry in lookupChineseEntries(spCode: sub.code, limit: 3) {
                                        let edgeScore = lexWeight * entry.score + segmentBasePenalty + latticeWeights.multiCharLengthBonus + fuzzyCost
                                        let edgeFeat: LatticeFeatureVector? = trackFeatures
                                            ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, multiCharLengthBonus: 1.0, fuzzySpatialPenalty: sub.penalty, fuzzyChineseSubBias: 1.0)
                                            : nil
                                        decoder.extendArena(
                                            cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                            rawStart: i, rawLen: 4, text: entry.text, isEnglish: false, isProperNoun: false,
                                            edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                            edgeFuzzyPenalty: fuzzyMag, knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                                            edgeFeatures: edgeFeat, featureArena: &featureArena
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2-char single-syllable fuzzy (`i = targetJ - 2`) ONLY when exact decode fails or is very weak
        if targetJ >= 2 {
            let i = targetJ - 2
            let prevRange = cache.pureDpRanges[i]
            let maxPrevAtI = prevRange.isEmpty ? -Double.infinity : cache.nodeArena[prevRange.lowerBound].score
            if !prevRange.isEmpty,
               (bestExactScoreAtTarget == -Double.infinity || maxPrevAtI >= bestExactScoreAtTarget - 12.0),
               MixedLatticeDecoder.isAllASCIILower(rawBytes, start: i, end: targetJ),
               isSyllableWeakOrInvalid(at: i) {
                var hasNonFuzzyAtI = false
                for nodeIdx in prevRange where cache.nodeArena[nodeIdx].fuzzyPenalty == 0.0 {
                    hasNonFuzzyAtI = true; break
                }
                if hasNonFuzzyAtI && !isExact4CharPhrase(at: i) && !exactEnSummary(at: i, peekedNextByte: &peekedNextByte).has4Plus {
                    let pair = asciiSliceString(i, targetJ)
                    if !validLowerPairAt[i] {
                        for trans in KeyboardGeometry.fuzzyShuangpinTranspositions(for: pair, scheme: scheme, allowExactTwoCharCode: false) {
                            let fuzzyMag = abs(trans.penalty)
                            let fuzzyCost = latticeWeights.fuzzyChineseTransposeBias + (trans.penalty + 4.6) - 1.5
                            for entry in lookupChineseEntries(spCode: trans.code, limit: 2) {
                                let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                                let edgeFeat: LatticeFeatureVector? = trackFeatures
                                    ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, singleCharCnPenalty: 1.0, fuzzyChineseTransposeBias: 1.0)
                                    : nil
                                decoder.extendArena(
                                    cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                    rawStart: i, rawLen: 2, text: entry.text, isEnglish: false, isProperNoun: false,
                                    edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                    edgeFuzzyPenalty: fuzzyMag, knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                                    edgeFeatures: edgeFeat, edgeFixedOffset: (trans.penalty + 4.6) - 1.5 + singleCharFallbackDelta,
                                    featureArena: &featureArena
                                )
                            }
                        }
                    }

                    for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: pair, scheme: scheme, maxNeighborsPerPosition: 4, maxResults: 4) {
                        let fuzzyMag = abs(sub.penalty)
                        let fuzzyCost = latticeWeights.fuzzySpatialPenalty * sub.penalty + latticeWeights.fuzzyChineseSubBias - 1.8
                        for entry in lookupChineseEntries(spCode: sub.code, limit: 2) {
                            let edgeScore = lexWeight * entry.score + segmentBasePenalty + singleCharPenalty + fuzzyCost
                            let edgeFeat: LatticeFeatureVector? = trackFeatures
                                ? LatticeFeatureVector(lexiconLogProb: entry.score, segmentPenalty: 1.0, singleCharCnPenalty: 1.0, fuzzySpatialPenalty: sub.penalty, fuzzyChineseSubBias: 1.0)
                                : nil
                            decoder.extendArena(
                                cache: &cache, prevRange: prevRange, into: &bucket, env: env,
                                rawStart: i, rawLen: 2, text: entry.text, isEnglish: false, isProperNoun: false,
                                edgeScore: edgeScore, isRear: isRear, encodedWord: gramLM?.preencodeWord(entry.text),
                                edgeFuzzyPenalty: fuzzyMag, knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                                edgeFeatures: edgeFeat, edgeFixedOffset: -1.8 + singleCharFallbackDelta, featureArena: &featureArena
                            )
                        }
                    }
                }
            }
        }
    }
}
