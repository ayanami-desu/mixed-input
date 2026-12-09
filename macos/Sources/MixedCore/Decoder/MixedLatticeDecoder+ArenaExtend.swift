import Foundation

extension MixedLatticeDecoder {
    // MARK: - Arena Extend & Materialization

    internal static let fnvOffsetBasis: UInt64 = 14_695_981_039_346_656_037
    private static let fnvPrime: UInt64 = 1_099_511_628_211

    @inline(__always)
    internal static func isASCIIDigit(_ b: UInt8) -> Bool { b >= 48 && b <= 57 }

    @inline(__always)
    internal static func isASCIIUpper(_ b: UInt8) -> Bool { b >= 65 && b <= 90 }

    @inline(__always)
    internal static func isAllASCIILower(_ bytes: [UInt8], start: Int, end: Int) -> Bool {
        for k in start..<end {
            let b = bytes[k]
            if b < 97 || b > 122 { return false }
        }
        return true
    }

    @inline(__always)
    internal static func containsASCIIDigit(_ bytes: [UInt8], start: Int, end: Int) -> Bool {
        for k in start..<end {
            if bytes[k] >= 48 && bytes[k] <= 57 { return true }
        }
        return false
    }

    @inline(__always)
    private static func isEdgeWordLike(_ text: String) -> Bool {
        if text.count >= 2 { return true }
        for b in text.utf8 {
            if b < 48 || b > 57 { return false }
        }
        return !text.isEmpty
    }

    internal func extendArena(
        cache: inout IncrementalLatticeCache,
        prevRange: Range<Int>,
        into nextBucket: inout [LatticeNode],
        env: DecodePassEnv,
        rawStart: Int,
        rawLen: Int,
        text: String,
        isEnglish: Bool,
        isProperNoun: Bool,
        edgeScore: Double,
        isRear: Bool = false,
        encodedWord: RimeGramLM.EncodedWord? = nil,
        edgeFuzzyPenalty: Double = 0.0,
        knownAllCJK: Bool = false,
        isMultiSyllableInput: Bool = false,
        edgeFeatures: LatticeFeatureVector? = nil,
        edgeFixedOffset: Double = 0.0,
        featureArena: inout ContiguousArray<FeatureEntry>
    ) {
        guard !prevRange.isEmpty else { return }

        let context = env.context
        let rawBytes = env.rawBytes
        let lowerBytes = env.lowerBytes
        let beamWidth = env.beamWidth
        let effectiveGramWeight = env.effectiveGramWeight
        let precedingClassSummary = env.precedingClassSummary
        let prevTrailingCJK2 = env.prevTrailingCJK2
        let activeMarginCodes = env.activeMarginCodes
        let userSnap = env.userSnap
        let hasPrevTechSignal = env.hasPrevTechSignal

        let isEnglishHeavyPrior = (context.appPrior == .englishHeavy)
        let switchPenalty: Double = isEnglishHeavyPrior
            ? latticeWeights.crossLangSwitchEnHeavyPenalty
            : latticeWeights.crossLangSwitchPenalty
        let enContinuityBonus: Double = latticeWeights.englishContinuityBonus
        let gramOverrideDelta = effectiveGramWeight - latticeWeights.rimeGramWeight
        let lmCenter: Double = gramLM?.config.recommendedCenter ?? 11.5
        let lmScale: Double = gramLM?.config.bonusScale ?? 0.35
        let lmMaxBonus: Double = gramLM?.config.maxBonus ?? 3.2
        let lmMinPenalty: Double = -5.5

        let isShortTechEnSeg: Bool
        if isEnglish && rawLen == 2 && !(rawBytes[rawStart] >= 65 && rawBytes[rawStart] <= 90) && !(rawBytes[rawStart + 1] >= 65 && rawBytes[rawStart + 1] <= 90) {
            let lower2 = String(decoding: lowerBytes[rawStart..<(rawStart + 2)], as: UTF8.self)
            isShortTechEnSeg = CandidateReranker.highConflictShortAcronyms.contains(lower2)
        } else {
            isShortTechEnSeg = false
        }
        let isSingleCnEdge = !isEnglish && (rawLen == 2 || (rawLen == 1 && isRear))
        let isTrailingCnParticle = isSingleCnEdge
            && text.count == 1
            && Self.trailingChineseParticlesAfterEnglish.contains(text)
        let isPostEnglishSyntaxCue = isSingleCnEdge
            && text.count == 1
            && (text == "写" || text == "做" || text == "跑"
                || text == "层" || text == "里" || text == "上" || text == "中")
        let needsPriorLongEnCheck = isShortTechEnSeg || isTrailingCnParticle || isPostEnglishSyntaxCue

        var checkUserMargin = false
        if let userSnap, userSnap.mayHaveMarginCode(length: rawLen), latticeWeights.userMarginWeight != 0.0 {
            let edgeRawLower = String(decoding: lowerBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
            checkUserMargin = activeMarginCodes.contains(edgeRawLower)
        }

        let isWordLike = isEnglish ? Self.isEdgeWordLike(text) : false
        let isAllCJK = !isEnglish && (knownAllCJK || text.allSatisfy(MixedTextFormatter.isCJK))
        let cjkResetCtx: UInt64
        if isEnglish || isAllCJK {
            cjkResetCtx = 0
        } else {
            let cjkSuffix = Self.trailingCJK(of: text, maxCount: 4)
            cjkResetCtx = cjkSuffix.isEmpty ? 0 : RimeGramLM.EncodedContext(text: cjkSuffix, maxScalars: 4).packed
        }
        let allowRear: Bool
        if let encodedWord {
            allowRear = isRear && (
                encodedWord.fullScalarCount >= 2
                    || text == "了" || text == "吧"
                    || text == "吗" || text == "呢" || text == "啊"
            )
        } else {
            allowRear = false
        }

        let edgeIdx = Int32(cache.edgeArena.count)
        cache.edgeArena.append(
            LatticeEdge(
                rawStart: UInt16(rawStart),
                rawLen: UInt16(rawLen),
                text: text,
                isEnglish: isEnglish,
                isProperNoun: isProperNoun
            )
        )

        let maxPrevCount = min(prevRange.count, beamWidth)
        let prevEnd = prevRange.lowerBound + maxPrevCount
        let isLongEnEdge = isEnglish && text.count >= 3
        let isRawLenGe3 = rawLen >= 3

        var newFlags: UInt8 = LatticeNode.flagHasSeg
        if isEnglish { newFlags |= LatticeNode.flagLastIsEnglish | LatticeNode.flagHasEnglish }
        if isWordLike { newFlags |= LatticeNode.flagLastWordLike }
        if isRawLenGe3 { newFlags |= LatticeNode.flagLastRawGe3 }
        if edgeFuzzyPenalty > 0.0 { newFlags |= LatticeNode.flagLastFuzzy }

        let canScoreEnBigram = isEnglish
            && englishLM?.hasWordBigramModel == true
            && latticeWeights.enWordBigramDelta != 0.0
        let prevTrailingEnglishLower = env.prevTrailingEnglishLower

        // 4-slot register-only cache for `prev.lmCtx` -> `(rawBonus, lmDelta)` deduplicating `.gram` queries
        var ctxK0: UInt64 = 0, ctxR0: Double = 0.0, ctxD0: Double = 0.0
        var ctxK1: UInt64 = 0, ctxR1: Double = 0.0, ctxD1: Double = 0.0
        var ctxK2: UInt64 = 0, ctxR2: Double = 0.0, ctxD2: Double = 0.0
        var ctxK3: UInt64 = 0, ctxR3: Double = 0.0, ctxD3: Double = 0.0
        var ctxWriteSlot = 0
        var lastBridgedCtx: UInt64 = 0, lastBridgedBonus: Double = 0.0
        var cachedRearVal: Double = -1.0

        for prevIdx in prevRange.lowerBound..<prevEnd {
            let prev = cache.nodeArena[prevIdx]
            var transition = 0.0
            var nextFixedOffset = edgeFixedOffset
            var nextFeatIdx: Int32 = -1
            var nextFeat: LatticeFeatureVector? = nil
            if edgeFeatures != nil && prev.featIdx >= 0 {
                let prevEntry = featureArena[Int(prev.featIdx)]
                var f = prevEntry.features
                f.add(edgeFeatures!)
                nextFeat = f
                nextFixedOffset += prevEntry.fixedOffset
            }

            if prev.hasSegments {
                if prev.lastIsEnglish != isEnglish {
                    transition = switchPenalty
                    if nextFeat != nil {
                        if isEnglishHeavyPrior {
                            nextFeat!.crossLangSwitchEnHeavyPenalty += 1.0
                        } else {
                            nextFeat!.crossLangSwitchPenalty += 1.0
                        }
                    }
                } else if prev.lastIsEnglish && isEnglish
                            && prev.lastRawLenGe3 && isRawLenGe3
                            && edgeFuzzyPenalty == 0.0 && !prev.lastSegmentWasFuzzy {
                    let longEnBonus = rawLen >= 4 ? 6.2 : 0.0
                    transition = enContinuityBonus + longEnBonus
                    if nextFeat != nil {
                        nextFeat!.englishContinuityBonus += 1.0
                        nextFixedOffset += longEnBonus
                    }
                }
            }

            if canScoreEnBigram, let englishLM {
                let biDelta: Double
                if prev.hasSegments {
                    if prev.lastIsEnglish && prev.edgeIdx >= 0 {
                        let prevEdge = cache.edgeArena[Int(prev.edgeIdx)]
                        biDelta = englishLM.wordBigramDelta(prevWord: prevEdge.text, currWord: text)
                    } else {
                        biDelta = 0.0
                    }
                } else if !prevTrailingEnglishLower.isEmpty {
                    biDelta = englishLM.wordBigramDelta(prevWord: prevTrailingEnglishLower, currWord: text)
                } else {
                    biDelta = 0.0
                }
                if biDelta != 0.0 {
                    transition += biDelta * latticeWeights.enWordBigramDelta
                    if nextFeat != nil {
                        nextFeat!.enWordBigramDelta += biDelta
                    }
                }
            }

            if needsPriorLongEnCheck {
                let hasPriorLongEnInPath = prev.hasPriorLongEnInPath
                if isShortTechEnSeg && hasPriorLongEnInPath {
                    transition += latticeWeights.shortEnInLongEnPathBonus
                    if nextFeat != nil {
                        nextFeat!.shortEnInLongEnPathBonus += 1.0
                    }
                }
                if isTrailingCnParticle && prev.hasSegments && prev.lastIsEnglish
                    && (hasPriorLongEnInPath || hasPrevTechSignal || context.appPrior == .englishHeavy) {
                    transition += latticeWeights.particleAfterEnglishRelief
                    if nextFeat != nil {
                        nextFeat!.particleAfterEnglishRelief += 1.0
                    }
                }
                if isPostEnglishSyntaxCue && prev.hasSegments && prev.lastIsEnglish {
                    let lastEdge = cache.edgeArena[Int(prev.edgeIdx)]
                    let prevBeforeEnText: String? = {
                        if prev.parentIdx >= 0 {
                            let gp = cache.nodeArena[Int(prev.parentIdx)]
                            if gp.edgeIdx >= 0 {
                                let gpEdge = cache.edgeArena[Int(gp.edgeIdx)]
                                return gpEdge.isEnglish ? nil : gpEdge.text
                            }
                        }
                        return prevTrailingCJK2.isEmpty ? nil : prevTrailingCJK2
                    }()
                    if let leftCN = prevBeforeEnText {
                        if leftCN.hasSuffix("用") && (text == "写" || text == "做" || text == "跑") {
                            transition += 2.8
                            nextFixedOffset += 2.8
                        } else if leftCN.hasSuffix("在") && (text == "里" || text == "上" || text == "中") {
                            transition += 3.6
                            nextFixedOffset += 3.6
                        }
                    }
                    if text == "层" && (lastEdge.isProperNoun || lastEdge.text.count >= 2) {
                        transition += 1.6
                        nextFixedOffset += 1.6
                    }
                }
            }

            var nextLmCtx: UInt64 = 0
            var nextBridgedCnCtx: UInt64 = 0
            var nextGramTransitions = prev.gramTransitions
            var nextGramUnmatched = prev.gramUnmatched
            var nextGramBonusSum = prev.gramBonusSum
            if isEnglish {
                // Bridged-EN: retain decayed left Chinese context across English segments (zero alloc)
                nextBridgedCnCtx = (prev.lmCtx != 0) ? prev.lmCtx : prev.bridgedCnCtx
            } else {
                if let gramLM, let encodedWord, effectiveGramWeight > 0 {
                    if prev.lmCtx != 0 {
                        let pCtx = prev.lmCtx
                        let rawBonus: Double
                        let lmDelta: Double
                        if prev.hasSegments && pCtx == ctxK0 {
                            rawBonus = ctxR0; lmDelta = ctxD0
                        } else if prev.hasSegments && pCtx == ctxK1 {
                            rawBonus = ctxR1; lmDelta = ctxD1
                        } else if prev.hasSegments && pCtx == ctxK2 {
                            rawBonus = ctxR2; lmDelta = ctxD2
                        } else if prev.hasSegments && pCtx == ctxK3 {
                            rawBonus = ctxR3; lmDelta = ctxD3
                        } else {
                            rawBonus = gramLM.collocationBonus(
                                context: RimeGramLM.EncodedContext(packed: pCtx),
                                word: encodedWord,
                                isRear: allowRear
                            )
                            if !prev.hasSegments {
                                // Cross-precedingText boundary: soft positive bias only, never heavy intra-sentence miss penalty.
                                lmDelta = (rawBonus > 0)
                                    ? max(0.0, min(1.5, (rawBonus - lmCenter) * lmScale * 0.5))
                                    : 0.0
                            } else if rawBonus > 0 {
                                lmDelta = max(lmMinPenalty, min(lmMaxBonus, (rawBonus - lmCenter) * lmScale))
                            } else {
                                lmDelta = lmMinPenalty
                            }
                            if prev.hasSegments {
                                switch ctxWriteSlot & 3 {
                                case 0: ctxK0 = pCtx; ctxR0 = rawBonus; ctxD0 = lmDelta
                                case 1: ctxK1 = pCtx; ctxR1 = rawBonus; ctxD1 = lmDelta
                                case 2: ctxK2 = pCtx; ctxR2 = rawBonus; ctxD2 = lmDelta
                                default: ctxK3 = pCtx; ctxR3 = rawBonus; ctxD3 = lmDelta
                                }
                                ctxWriteSlot &+= 1
                            }
                        }
                        if prev.hasSegments {
                            nextGramTransitions &+= 1
                            if rawBonus <= 0.0 {
                                nextGramUnmatched &+= 1
                            } else {
                                nextGramBonusSum += rawBonus
                            }
                        }
                        transition += lmDelta * effectiveGramWeight
                        if nextFeat != nil {
                            nextFeat!.rimeGramDelta += lmDelta
                            if gramOverrideDelta != 0.0 {
                                nextFixedOffset += lmDelta * gramOverrideDelta
                            }
                        }
                    } else {
                        if prev.bridgedCnCtx != 0 {
                            // Bridged-EN: query decayed CN -> (EN) -> CN collocation (bonus only, no miss penalty)
                            let bCtx = prev.bridgedCnCtx
                            let rawBonus: Double
                            if bCtx == lastBridgedCtx {
                                rawBonus = lastBridgedBonus
                            } else {
                                let queried = gramLM.collocationBonus(
                                    context: RimeGramLM.EncodedContext(packed: bCtx),
                                    word: encodedWord,
                                    isRear: allowRear
                                )
                                lastBridgedCtx = bCtx
                                lastBridgedBonus = queried
                                rawBonus = queried
                            }
                            if rawBonus > 0.0 {
                                let bridgedDecay = 0.45
                                let bridgedDelta = max(0.0, min(lmMaxBonus, (rawBonus - (lmCenter - 2.0)) * lmScale)) * bridgedDecay
                                if bridgedDelta > 0.0 {
                                    if prev.hasSegments { nextGramBonusSum += rawBonus * bridgedDecay }
                                    transition += bridgedDelta * effectiveGramWeight
                                    if nextFeat != nil {
                                        nextFeat!.rimeGramDelta += bridgedDelta
                                        if gramOverrideDelta != 0.0 { nextFixedOffset += bridgedDelta * gramOverrideDelta }
                                    }
                                }
                            }
                        }
                        if isRear {
                            if cachedRearVal < 0.0 { cachedRearVal = gramLM.rearBonus(word: encodedWord) }
                            if cachedRearVal > 0 {
                                let rearDelta = max(0.0, min(1.5, cachedRearVal * 0.12))
                                if rearDelta > 0.0 {
                                    transition += rearDelta * effectiveGramWeight
                                    if nextFeat != nil {
                                        nextFeat!.rimeGramDelta += rearDelta
                                        if gramOverrideDelta != 0.0 { nextFixedOffset += rearDelta * gramOverrideDelta }
                                    }
                                }
                            }
                        }
                    }
                    if isAllCJK {
                        nextLmCtx = RimeGramLM.EncodedContext(packed: prev.lmCtx).appending(text, maxScalars: 4).packed
                    } else {
                        nextLmCtx = cjkResetCtx
                    }
                }
            }

            var nextClassBonus = prev.classBonus
            if isShortTechEnSeg, let classLM, let summary = precedingClassSummary, latticeWeights.classLMWeight != 0.0 {
                var segs = prev.hasSegments
                    ? Self.materializeSegments(node: prev, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes)
                    : []
                let slice = String(decoding: rawBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
                segs.append(DecodedSegment(rawSlice: slice, text: text, isEnglish: isEnglish, isProperNoun: isProperNoun))
                nextClassBonus = classLM.crossBoundaryBonus(precedingSummary: summary, segments: segs)
                let classStepDelta = nextClassBonus - prev.classBonus
                transition += classStepDelta * latticeWeights.classLMWeight
                if nextFeat != nil {
                    nextFeat!.classLMDelta += classStepDelta
                }
            }

            var nextSegmentUserMargin = prev.segmentUserMargin
            if checkUserMargin, let userSnap {
                let segPrevText: String
                if !prev.hasSegments {
                    segPrevText = context.precedingText
                } else {
                    let prevSegs = Self.materializeSegments(node: prev, nodeArena: cache.nodeArena, edgeArena: cache.edgeArena, rawBytes: rawBytes)
                    segPrevText = context.precedingText + Self.joinSegments(prevSegs)
                }
                let requireBigramOnly = isMultiSyllableInput && !isEnglish && rawLen <= 2
                let edgeRaw = String(decoding: rawBytes[rawStart..<(rawStart + rawLen)], as: UTF8.self)
                let margin = userSnap.contextMarginBonus(
                    rawCode: edgeRaw,
                    text: text,
                    precedingText: segPrevText,
                    appPrior: context.appPrior,
                    bigramOnly: requireBigramOnly
                )
                nextSegmentUserMargin += margin
                transition += margin * latticeWeights.userMarginWeight
                if nextFeat != nil {
                    nextFeat!.userMarginDelta += margin
                }
            }

            var h = prev.surfaceHash
            if prev.hasSegments && prev.lastIsEnglish && isEnglish && prev.lastWordLike && isWordLike {
                h ^= 0x20
                h &*= Self.fnvPrime
            }
            for b in text.utf8 {
                h ^= UInt64(b)
                h &*= Self.fnvPrime
            }

            var nodeFlags = newFlags
            if prev.hasEnglishSegment { nodeFlags |= LatticeNode.flagHasEnglish }
            if prev.hasPriorLongEnInPath || isLongEnEdge { nodeFlags |= LatticeNode.flagPriorLongEn }

            if let f = nextFeat {
                nextFeatIdx = Int32(featureArena.count)
                featureArena.append(FeatureEntry(features: f, fixedOffset: nextFixedOffset))
            }

            nextBucket.append(
                LatticeNode(
                    score: prev.score + edgeScore + transition,
                    lmCtx: nextLmCtx,
                    bridgedCnCtx: nextBridgedCnCtx,
                    surfaceHash: h,
                    parentIdx: Int32(prevIdx),
                    edgeIdx: edgeIdx,
                    fuzzyPenalty: prev.fuzzyPenalty + edgeFuzzyPenalty,
                    classBonus: nextClassBonus,
                    gramBonusSum: nextGramBonusSum,
                    segmentUserMargin: nextSegmentUserMargin,
                    gramTransitions: nextGramTransitions,
                    gramUnmatched: nextGramUnmatched,
                    flags: nodeFlags,
                    featIdx: nextFeatIdx
                )
            )
        }

        if nextBucket.count > beamWidth * 4 {
            pruneBucket(&nextBucket, maxCount: beamWidth, seenScratch: &cache.seenHashScratch)
        }
    }

    internal func pruneBucket(_ bucket: inout [LatticeNode], maxCount: Int, seenScratch: inout [UInt64]) {
        bucket.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.surfaceHash != $1.surfaceHash { return $0.surfaceHash < $1.surfaceHash }
            if $0.parentIdx != $1.parentIdx { return $0.parentIdx < $1.parentIdx }
            return $0.edgeIdx < $1.edgeIdx
        }
        if enableBeamDeduplication {
            if maxCount <= 24 {
                seenScratch.removeAll(keepingCapacity: true)
                var writeIdx = 0
                for readIdx in 0..<bucket.count {
                    let h = bucket[readIdx].surfaceHash
                    var dup = false
                    for s in seenScratch where s == h { dup = true; break }
                    if !dup {
                        seenScratch.append(h)
                        if writeIdx != readIdx { bucket[writeIdx] = bucket[readIdx] }
                        writeIdx += 1
                        if writeIdx >= maxCount { break }
                    }
                }
                if bucket.count > writeIdx {
                    bucket.removeLast(bucket.count - writeIdx)
                }
            } else {
                var seen: Set<UInt64> = []
                seen.reserveCapacity(min(bucket.count, maxCount))
                var writeIdx = 0
                for readIdx in 0..<bucket.count {
                    if seen.insert(bucket[readIdx].surfaceHash).inserted {
                        if writeIdx != readIdx { bucket[writeIdx] = bucket[readIdx] }
                        writeIdx += 1
                        if writeIdx >= maxCount { break }
                    }
                }
                if bucket.count > writeIdx {
                    bucket.removeLast(bucket.count - writeIdx)
                }
            }
        } else if bucket.count > maxCount {
            bucket.removeLast(bucket.count - maxCount)
        }
    }

    internal static func materializeSegments(
        node: LatticeNode,
        nodeArena: ContiguousArray<LatticeNode>,
        edgeArena: ContiguousArray<LatticeEdge>,
        rawBytes: [UInt8]
    ) -> [DecodedSegment] {
        var scratch: [Int32] = []
        scratch.reserveCapacity(10)
        return materializeSegments(node: node, nodeArena: nodeArena, edgeArena: edgeArena, rawBytes: rawBytes, scratch: &scratch)
    }

    internal static func materializeSegments(
        node: LatticeNode,
        nodeArena: ContiguousArray<LatticeNode>,
        edgeArena: ContiguousArray<LatticeEdge>,
        rawBytes: [UInt8],
        scratch edgeIndices: inout [Int32]
    ) -> [DecodedSegment] {
        guard node.edgeIdx >= 0 else { return [] }
        edgeIndices.removeAll(keepingCapacity: true)
        var curEdge = node.edgeIdx
        var curParent = node.parentIdx
        while curEdge >= 0 {
            edgeIndices.append(curEdge)
            if curParent < 0 { break }
            let p = nodeArena[Int(curParent)]
            curEdge = p.edgeIdx
            curParent = p.parentIdx
        }
        var segs: [DecodedSegment] = []
        segs.reserveCapacity(edgeIndices.count)
        for idx in edgeIndices.reversed() {
            let e = edgeArena[Int(idx)]
            let start = Int(e.rawStart)
            let end = start + Int(e.rawLen)
            let slice = String(decoding: rawBytes[start..<end], as: UTF8.self)
            segs.append(DecodedSegment(rawSlice: slice, text: e.text, isEnglish: e.isEnglish, isProperNoun: e.isProperNoun))
        }
        return segs
    }

    /// Join adjacent segments, inserting a space between two distinct English/numeric tokens.
    internal static func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        out.reserveCapacity(segments.count * 6)
        var prev: DecodedSegment?
        for seg in segments {
            if let p = prev, p.isEnglish && seg.isEnglish {
                let pWordLike = p.text.count >= 2 || p.text.allSatisfy({ $0.isASCII && $0.isNumber })
                let sWordLike = seg.text.count >= 2 || seg.text.allSatisfy({ $0.isASCII && $0.isNumber })
                if pWordLike && sWordLike {
                    out.append(" ")
                }
            }
            out.append(seg.text)
            prev = seg
        }
        return out
    }
}
