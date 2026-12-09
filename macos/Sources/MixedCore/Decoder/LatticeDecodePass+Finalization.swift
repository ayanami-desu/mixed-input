import Foundation

extension LatticeDecodePass {
    // MARK: - DP Loop & End-of-Input Adjustments

    mutating func runDP(cache: inout IncrementalLatticeCache) {
        if trackFeatures {
            if keepCount < n {
                for targetJ in keepCount..<n {
                    _ = expandIncoming(targetJ: targetJ, isEndOfInput: false, cache: &cache)
                    let startIdx = cache.nodeArena.count
                    cache.nodeArena.append(contentsOf: bucket)
                    let endIdx = cache.nodeArena.count
                    cache.pureDpRanges.append(startIdx..<endIdx)
                    cache.pureNodeEndAt.append(endIdx)
                    cache.pureEdgeEndAt.append(cache.edgeArena.count)
                }
            }
            _ = expandIncoming(targetJ: n, isEndOfInput: true, cache: &cache)
            swap(&weakSyllableCache, &cache.weakSyllableCache)
            swap(&exact4CharCache, &cache.exact4CharCache)
            cache.isValid = false
            return
        }

        // Build and cache ALL pure mid-sentence DP buckets `keepCount ... n` so the next keystroke
        // append runs `expandIncoming` ONCE instead of TWICE (saves ~50% of per-keystroke DP work!).
        if keepCount <= n {
            for targetJ in keepCount...n {
                let res = expandIncoming(targetJ: targetJ, isEndOfInput: false, cache: &cache)
                let startIdx = cache.nodeArena.count
                cache.nodeArena.append(contentsOf: bucket)
                let endIdx = cache.nodeArena.count
                cache.pureDpRanges.append(startIdx..<endIdx)
                cache.pureNodeEndAt.append(endIdx)
                cache.pureEdgeEndAt.append(cache.edgeArena.count)
                if targetJ == n {
                    cache.pureEndPeeksNextByte = res.peeksNextByte
                    cache.pureEndWasEmpty = res.wasEmpty
                    cache.exactEnMaskAtEnd = res.exactEnMask
                }
            }
        }

        // Construct end-of-input bucket from cached `pureDpRanges[n]` without mutating the cached slice.
        bucket.removeAll(keepingCapacity: true)
        let endRange = cache.pureDpRanges[n]
        bucket.append(contentsOf: cache.nodeArena[endRange])

        appendFullSpanChineseOverflow(cache: &cache)
        let bucketModified = applyEndOfInputGramAdjustment(cache: &cache)

        let countBeforeTail = bucket.count
        expandIncompleteTail(exactEnMask: cache.exactEnMaskAtEnd, cache: &cache)
        if bucket.isEmpty {
            appendSingleCharOOV(targetJ: n, cache: &cache)
        }
        if bucketModified || bucket.count != countBeforeTail {
            if bucket.count > beamWidth || (decoder.enableBeamDeduplication && bucket.count > 1) {
                decoder.pruneBucket(&bucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
            }
        }
        swap(&weakSyllableCache, &cache.weakSyllableCache)
        swap(&exact4CharCache, &cache.exact4CharCache)
        cache.isValid = true
    }

    /// Overflow single full-span Chinese hits beyond pure lookupLimit (e.g. `n == 2, topK == 63`).
    private mutating func appendFullSpanChineseOverflow(cache: inout IncrementalLatticeCache) {
        guard n <= Self.maxCnCodeLen && (n & 1) == 0 && validLowerPairAt[0] else { return }
        let charCount = n / 2
        let pureLimit = (charCount == 1) ? 8 : 6
        let fullLimit = max(topK, 20)
        guard fullLimit > pureLimit else { return }

        let latticeWeights = decoder.latticeWeights
        let gramLM = decoder.gramLM
        let knownAllCJK = (decoder.mmapLexicon != nil)
        let prevRange0 = cache.pureDpRanges[0]
        var seenIdx = 0
        Self.forEachChineseHit(decoder: decoder, lowerBytes: lowerBytes, userSnap: userSnap, start: 0, end: n, limit: fullLimit) { text, weight, score in
            defer { seenIdx += 1 }
            guard seenIdx >= pureLimit else { return }
            let singleCharAdjustment: Double
            if charCount == 1 {
                singleCharAdjustment = singleCharPenalty
            } else {
                let logW = log10(max(weight, 10.0))
                let minFactor: Double = (charCount >= 4) ? 0.60 : 0.20
                let weightFactor = min(1.0, max(minFactor, (logW - 1.5) / 3.0))
                singleCharAdjustment = Double(charCount - 1) * weightFactor * latticeWeights.multiCharLengthBonus
            }
            let edgeScore = lexWeight * score + segmentBasePenalty + singleCharAdjustment
            decoder.extendArena(
                cache: &cache, prevRange: prevRange0, into: &bucket, env: env,
                rawStart: 0, rawLen: n, text: text, isEnglish: false, isProperNoun: false,
                edgeScore: edgeScore, isRear: false, encodedWord: gramLM?.preencodeWord(text),
                knownAllCJK: knownAllCJK, isMultiSyllableInput: n > 2,
                featureArena: &featureArena
            )
        }
    }

    /// Lightweight end-of-input `.gram` `isRear` adjustment over the <= beamWidth surviving nodes.
    private mutating func applyEndOfInputGramAdjustment(cache: inout IncrementalLatticeCache) -> Bool {
        let gramLM = decoder.gramLM
        let lmCenter: Double = gramLM?.config.recommendedCenter ?? 11.5
        let lmScale: Double = gramLM?.config.bonusScale ?? 0.35
        let lmMaxBonus: Double = gramLM?.config.maxBonus ?? 3.2
        let lmMinPenalty: Double = -5.5
        var bucketModified = false
        var lastRearEdgeIdx: Int32 = -1
        var lastRearEncWord = RimeGramLM.EncodedWord(word: "", maxQueryScalars: 1)
        var lastRearVal = 0.0
        var lastRearAllowed = false

        for idx in 0..<bucket.count {
            let node = bucket[idx]
            guard node.edgeIdx >= 0 else { continue }
            let edge = cache.edgeArena[Int(node.edgeIdx)]
            guard !edge.isEnglish else { continue }
            let rStart = Int(edge.rawStart), rLen = Int(edge.rawLen)
            if n >= 4 && rStart > 0 && rLen == 2 && lowerBytes[rStart] == 98 && lowerBytes[rStart + 1] == 97 {
                let baDelta: Double = (edge.text == "吧") ? 1.1 : (edge.text == "把" ? -0.6 : 0.0)
                if baDelta != 0.0 { bucket[idx].score += baDelta; bucketModified = true }
            }
            if let gramLM, effectiveGramWeight > 0 {
                if node.edgeIdx != lastRearEdgeIdx {
                    lastRearEdgeIdx = node.edgeIdx
                    lastRearEncWord = gramLM.preencodeWord(edge.text)
                    lastRearAllowed = lastRearEncWord.fullScalarCount >= 2 || edge.text == "了" || edge.text == "吧" || edge.text == "吗" || edge.text == "呢" || edge.text == "啊"
                    lastRearVal = gramLM.rearBonus(word: lastRearEncWord)
                }
                guard lastRearVal > 0 else { continue }
                let encWord = lastRearEncWord
                let rearVal = lastRearVal
                let prevNode = (node.parentIdx >= 0) ? cache.nodeArena[Int(node.parentIdx)] : nil
                let prevLmCtx = prevNode?.lmCtx ?? 0
                if prevLmCtx == 0 {
                    let rearDelta = max(0.0, min(1.5, rearVal * 0.12))
                    if rearDelta > 0.0 {
                        bucket[idx].score += rearDelta * effectiveGramWeight
                        bucketModified = true
                    }
                } else if lastRearAllowed {
                    let rawNoRear = gramLM.collocationBonus(context: RimeGramLM.EncodedContext(packed: prevLmCtx), word: encWord, isRear: false)
                    if rearVal > rawNoRear {
                        let isIntraSentence = (prevNode?.hasSegments == true)
                        let oldLmDelta: Double
                        if !isIntraSentence {
                            oldLmDelta = (rawNoRear > 0) ? max(0.0, min(1.5, (rawNoRear - lmCenter) * lmScale * 0.5)) : 0.0
                        } else if rawNoRear > 0 {
                            oldLmDelta = max(lmMinPenalty, min(lmMaxBonus, (rawNoRear - lmCenter) * lmScale))
                        } else {
                            oldLmDelta = lmMinPenalty
                        }
                        let newLmDelta = isIntraSentence
                            ? max(lmMinPenalty, min(lmMaxBonus, (rearVal - lmCenter) * lmScale))
                            : max(0.0, min(1.5, rearVal * 0.12))
                        if newLmDelta > oldLmDelta {
                            bucket[idx].score += (newLmDelta - oldLmDelta) * effectiveGramWeight
                            if isIntraSentence {
                                if rawNoRear <= 0.0 && bucket[idx].gramUnmatched > 0 {
                                    bucket[idx].gramUnmatched &-= 1
                                    bucket[idx].gramBonusSum += rearVal
                                } else {
                                    bucket[idx].gramBonusSum += (rearVal - rawNoRear)
                                }
                            }
                            bucketModified = true
                        }
                    }
                }
            }
        }
        return bucketModified
    }

    // MARK: - End-Path Rescoring & Candidate Materialization

    /// Apply final path-level ClassLM, topic CacheLM & multi-segment phrase user-margin bonuses before ranking dp[n].
    mutating func materializeCandidates(cache: inout IncrementalLatticeCache) -> [DecodedCandidateWithFeatures] {
        let latticeWeights = decoder.latticeWeights
        let hasGramStats = (decoder.gramLM == nil || effectiveGramWeight > 0)
        let needsClassFinish = (decoder.classLM != nil && latticeWeights.classLMWeight != 0.0)
        let rawCodeLower = lowerSliceString(0, n)
        let hasFullRawMarginCode = hasActiveUserMargins && activeMarginCodes.contains(rawCodeLower)

        struct MaterializedEndPath {
            var node: LatticeNode
            var segments: [DecodedSegment]
            var surfaceText: String
            var formattedText: String
            var cacheBonus: Double
            var fullMargin: Double
        }

        let hasExactCacheStats = (userSnap == nil || !hasActiveTopicCache || latticeWeights.cacheLMWeight != 0.0)
        let hasExactMarginStats = (userSnap == nil || !hasActiveUserMargins || latticeWeights.userMarginWeight != 0.0)

        var endRecords: [MaterializedEndPath] = []
        endRecords.reserveCapacity(bucket.count)

        for node in bucket {
            var updated = node
            var segs: [DecodedSegment]?
            var surface: String?
            var formatted: String?

            if needsClassFinish, let classLM = decoder.classLM, let summary = precedingClassSummary,
               latticeWeights.classLMWeight != 0.0,
               (hasPrecedingClass || updated.hasEnglishSegment) {
                let s = MixedLatticeDecoder.materializeSegments(
                    node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena,
                    rawBytes: rawBytes, scratch: &cache.edgeIdxScratch
                )
                segs = s
                let fullClassBonus = classLM.crossBoundaryBonus(precedingSummary: summary, segments: s)
                let classDelta = fullClassBonus - updated.classBonus
                updated.score += classDelta * latticeWeights.classLMWeight
                updated.classBonus = fullClassBonus
                if trackFeatures && updated.featIdx >= 0 {
                    featureArena[Int(updated.featIdx)].features.classLMDelta += classDelta
                }
            }

            var updatedCacheBonus = 0.0
            var updatedFullUserMargin = 0.0
            if let userSnap {
                if hasActiveTopicCache && latticeWeights.cacheLMWeight != 0.0 {
                    let s = segs ?? MixedLatticeDecoder.materializeSegments(
                        node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena,
                        rawBytes: rawBytes, scratch: &cache.edgeIdxScratch
                    )
                    segs = s
                    let surf = surface ?? MixedLatticeDecoder.joinSegments(s)
                    surface = surf
                    let cacheRaw = userSnap.cacheBonus(forCandidateText: surf, segments: s)
                    updatedCacheBonus = cacheRaw
                    updated.score += cacheRaw * latticeWeights.cacheLMWeight
                    if trackFeatures && updated.featIdx >= 0 {
                        featureArena[Int(updated.featIdx)].features.cacheLMDelta += cacheRaw
                    }
                }
                if hasFullRawMarginCode && latticeWeights.userMarginWeight != 0.0 {
                    let s = segs ?? MixedLatticeDecoder.materializeSegments(
                        node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena,
                        rawBytes: rawBytes, scratch: &cache.edgeIdxScratch
                    )
                    segs = s
                    if s.count > 1 {
                        let surf = surface ?? MixedLatticeDecoder.joinSegments(s)
                        surface = surf
                        let fmt = decoder.formatter.applyPanguSpacing(surf)
                        formatted = fmt
                        var marginRaw = userSnap.contextMarginBonus(
                            rawCode: rawCode,
                            text: fmt,
                            precedingText: context.precedingText,
                            appPrior: context.appPrior
                        )
                        if marginRaw == 0.0 && fmt != surf {
                            marginRaw = userSnap.contextMarginBonus(
                                rawCode: rawCode,
                                text: surf,
                                precedingText: context.precedingText,
                                appPrior: context.appPrior
                            )
                        }
                        updatedFullUserMargin = marginRaw
                        updated.score += marginRaw * latticeWeights.userMarginWeight
                        if trackFeatures && updated.featIdx >= 0 {
                            featureArena[Int(updated.featIdx)].features.userMarginDelta += marginRaw
                        }
                    }
                }
            }

            let finalSegs = segs ?? MixedLatticeDecoder.materializeSegments(
                node: updated, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena,
                rawBytes: rawBytes, scratch: &cache.edgeIdxScratch
            )
            let finalSurf = surface ?? (finalSegs.count == 1 ? finalSegs[0].text : MixedLatticeDecoder.joinSegments(finalSegs))
            let finalFmt = formatted ?? decoder.formatter.applyPanguSpacing(finalSurf)
            if let userSnap, userSnap.hasForgotten, finalSegs.count > 1 {
                var pen = userSnap.forgottenPenalty(rawCode: rawCodeLower, text: finalFmt)
                if pen == 0.0 && finalFmt != finalSurf {
                    pen = userSnap.forgottenPenalty(rawCode: rawCodeLower, text: finalSurf)
                }
                if pen != 0.0 {
                    updated.score += pen
                    if trackFeatures && updated.featIdx >= 0 {
                        featureArena[Int(updated.featIdx)].fixedOffset += pen
                    }
                }
            }
            endRecords.append(
                MaterializedEndPath(
                    node: updated,
                    segments: finalSegs,
                    surfaceText: finalSurf,
                    formattedText: finalFmt,
                    cacheBonus: updatedCacheBonus,
                    fullMargin: updatedFullUserMargin
                )
            )
        }

        endRecords.sort {
            if $0.node.score != $1.node.score { return $0.node.score > $1.node.score }
            return $0.surfaceText < $1.surfaceText
        }

        var seen: Set<String> = []
        var candidates: [DecodedCandidateWithFeatures] = []
        candidates.reserveCapacity(min(topK, endRecords.count))
        for rec in endRecords {
            let formatted = rec.formattedText
            if seen.insert(formatted).inserted {
                let segs = rec.segments
                let node = rec.node
                let resolvedUserMargin: Double?
                if !hasExactMarginStats {
                    resolvedUserMargin = nil
                } else if !hasActiveUserMargins {
                    resolvedUserMargin = 0.0
                } else if segs.count <= 1 {
                    resolvedUserMargin = node.segmentUserMargin
                } else {
                    resolvedUserMargin = (rec.fullMargin != 0.0) ? rec.fullMargin : node.segmentUserMargin
                }
                let stats = CandidateLatticeStats(
                    hasGramStats: hasGramStats,
                    cnTransitions: Int(node.gramTransitions),
                    cnUnmatched: Int(node.gramUnmatched),
                    cnBonusSum: node.gramBonusSum,
                    classBonus: needsClassFinish ? node.classBonus : nil,
                    cacheBonus: hasExactCacheStats ? (hasActiveTopicCache ? rec.cacheBonus : 0.0) : nil,
                    userContextMargin: resolvedUserMargin
                )
                let cand = Candidate(
                    text: formatted,
                    rawCode: rawCode,
                    score: node.score,
                    source: .l1Lexicon,
                    segments: segs,
                    fuzzyPenalty: node.fuzzyPenalty,
                    latticeStats: stats
                )
                let featEntry = (trackFeatures && node.featIdx >= 0)
                    ? featureArena[Int(node.featIdx)]
                    : FeatureEntry(features: LatticeFeatureVector(segmentPenalty: 0.0), fixedOffset: 0.0)
                candidates.append(
                    DecodedCandidateWithFeatures(
                        candidate: cand,
                        features: featEntry.features,
                        fixedOffset: featEntry.fixedOffset
                    )
                )
                if candidates.count >= topK { break }
            }
        }

        if seen.insert(rawCode).inserted && candidates.count < topK {
            let fallback = Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -999.0,
                source: .l1Lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)]
            )
            candidates.append(
                DecodedCandidateWithFeatures(
                    candidate: fallback,
                    features: LatticeFeatureVector(segmentPenalty: 0.0),
                    fixedOffset: -999.0
                )
            )
        }
        return candidates
    }
}
