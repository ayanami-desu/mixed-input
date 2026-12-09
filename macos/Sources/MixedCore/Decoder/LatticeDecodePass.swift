import Foundation

internal struct RawTrieMatch {
    let start: Int
    let hit: PackedLexiconHit
}

internal struct RawOverlayMatch {
    let start: Int
    let entries: [LexiconEntry]
}

internal struct EnglishFuzzySpan {
    let start: Int
    let hasUpper: Bool
    let hasTechChar: Bool
    let allASCIILetters: Bool
    let allUpper: Bool
    let isCamel: Bool
    let exactEmpty: Bool
}

/// Single-pass decode state that borrows reusable scratch buffers from `IncrementalLatticeCache`
/// via `swap` (zero Copy-on-Write heap copies on the live keystroke hot path).
internal struct LatticeDecodePass {
    static let maxCnCodeLen = 16
    static let maxEnLen = 24

    let decoder: MixedLatticeDecoder
    let rawCode: String
    let rawBytes: [UInt8]
    let lowerBytes: [UInt8]
    let validLowerPairAt: [Bool]
    let n: Int
    let context: TypingContext
    let topK: Int
    let beamWidth: Int
    let trackFeatures: Bool

    let effectiveGramWeight: Double
    let lexWeight: Double
    let segmentBasePenalty: Double
    let singleCharPenalty: Double
    let singleCharFallbackDelta: Double

    let userSnap: UserMemorySnapshot?
    let overlaySnap: EnglishOverlaySnapshot?
    let precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary?
    let hasPrecedingClass: Bool
    let hasPrevTechSignal: Bool
    let hasActiveTopicCache: Bool
    let activeMarginCodes: Set<String>
    let hasActiveUserMargins: Bool
    let keepCount: Int
    let env: DecodePassEnv

    let incrementalSingleStep: Bool
    let hasOverlayTrie: Bool
    var enMatchesByEnd: [[RawTrieMatch]]
    var mixedMatchesByEnd: [[RawTrieMatch]]
    var overlayMatchesByEnd: [[RawOverlayMatch]]
    var enMatchesAtPrev: [RawTrieMatch] = []
    var mixedMatchesAtPrev: [RawTrieMatch] = []
    var overlayMatchesAtPrev: [RawOverlayMatch] = []
    var enMatchesAtN: [RawTrieMatch] = []
    var mixedMatchesAtN: [RawTrieMatch] = []
    var overlayMatchesAtN: [RawOverlayMatch] = []

    var weakSyllableCache: [Bool?] = []
    var exact4CharCache: [Bool?] = []
    var featureArena: ContiguousArray<FeatureEntry> = []
    var bucket: [LatticeNode] = []

    init(
        decoder: MixedLatticeDecoder,
        rawCode: String,
        context: TypingContext,
        topK: Int,
        beamWidth: Int,
        trackFeatures: Bool,
        cache: inout IncrementalLatticeCache
    ) {
        self.decoder = decoder
        self.rawCode = rawCode
        self.context = context
        self.topK = topK
        self.beamWidth = beamWidth
        self.trackFeatures = trackFeatures

        let rawBytes = Array(rawCode.utf8)
        let n = rawBytes.count
        self.rawBytes = rawBytes
        self.n = n

        let latticeWeights = decoder.latticeWeights
        let gramLM = decoder.gramLM
        let effectiveGramWeight = (decoder.gramWeight != 0.8) ? decoder.gramWeight : latticeWeights.rimeGramWeight
        let lexWeight = latticeWeights.lexiconLogProb
        let segmentBasePenalty = latticeWeights.segmentPenalty
        let singleCharPenalty = (gramLM != nil)
            ? latticeWeights.singleCharCnPenalty
            : (latticeWeights.singleCharCnPenalty == -3.0 ? -4.5 : latticeWeights.singleCharCnPenalty)
        let singleCharFallbackDelta = singleCharPenalty - latticeWeights.singleCharCnPenalty
        self.effectiveGramWeight = effectiveGramWeight
        self.lexWeight = lexWeight
        self.segmentBasePenalty = segmentBasePenalty
        self.singleCharPenalty = singleCharPenalty
        self.singleCharFallbackDelta = singleCharFallbackDelta

        let userSnap = decoder.userMemory?.snapshot()
        let overlaySnap = decoder.lexicon?.englishOverlaySnapshot()
        self.userSnap = userSnap
        self.overlaySnap = overlaySnap

        let samePrecedingText = (cache.isValid || !cache.precedingText.isEmpty) && cache.precedingText == context.precedingText
        let precedingClassSummary: CrossLingualClassLM.PrecedingContextSummary?
        let hasPrevTechSignal: Bool
        let prevTrailingCJK2: String
        let prevTrailingEnglishLower: String
        let initialEncodedCN: UInt64
        let initialBridgedCN: UInt64
        if samePrecedingText {
            precedingClassSummary = cache.cachedClassSummary
            hasPrevTechSignal = cache.cachedHasPrevTechSignal
            prevTrailingCJK2 = cache.cachedPrevTrailingCJK2
            prevTrailingEnglishLower = cache.cachedPrevTrailingEnglishLower
            initialEncodedCN = cache.cachedInitialEncodedCN
            initialBridgedCN = cache.cachedInitialBridgedCN
        } else {
            precedingClassSummary = decoder.classLM?.summarizePrecedingContext(context.precedingText)
            let prevWindowForBonus = String(context.precedingText.suffix(36))
            hasPrevTechSignal = !prevWindowForBonus.isEmpty && LexicalTokenRecognizer.hasPrecedingTechEnglishToken(prevWindowForBonus)
            prevTrailingCJK2 = MixedLatticeDecoder.trailingCJK(of: context.precedingText, maxCount: 2)
            prevTrailingEnglishLower = Self.extractTrailingEnglishLower(from: context.precedingText)
            let initialTrailingCN = MixedLatticeDecoder.trailingCJK(of: context.precedingText, maxCount: 4)
            initialEncodedCN = (gramLM != nil && !initialTrailingCN.isEmpty)
                ? RimeGramLM.EncodedContext(text: initialTrailingCN, maxScalars: 4).packed
                : 0
            if gramLM != nil && initialTrailingCN.isEmpty {
                let bridgedTrailing = MixedLatticeDecoder.trailingCJKBeforeEnglish(of: context.precedingText, maxCount: 4)
                initialBridgedCN = bridgedTrailing.isEmpty
                    ? 0
                    : RimeGramLM.EncodedContext(text: bridgedTrailing, maxScalars: 4).packed
            } else {
                initialBridgedCN = 0
            }
            cache.cachedClassSummary = precedingClassSummary
            cache.cachedHasPrevTechSignal = hasPrevTechSignal
            cache.cachedPrevTrailingCJK2 = prevTrailingCJK2
            cache.cachedPrevTrailingEnglishLower = prevTrailingEnglishLower
            cache.cachedInitialEncodedCN = initialEncodedCN
            cache.cachedInitialBridgedCN = initialBridgedCN
        }
        self.precedingClassSummary = precedingClassSummary
        self.hasPrecedingClass = precedingClassSummary?.hasClasses ?? false
        self.hasPrevTechSignal = hasPrevTechSignal
        self.hasActiveTopicCache = userSnap?.hasActiveTopics ?? false
        let activeMarginCodes: Set<String> = (latticeWeights.userMarginWeight != 0.0)
            ? (userSnap?.marginRawCodes ?? [])
            : []
        self.activeMarginCodes = activeMarginCodes
        let hasActiveUserMargins = !activeMarginCodes.isEmpty
        self.hasActiveUserMargins = hasActiveUserMargins

        let userSnapVersion = userSnap?.version ?? 0
        let overlaySnapVersion = (overlaySnap?.version ?? 0) ^ ((decoder.lexicon?.mutationVersion ?? 0) &* 0x9E37_79B9_7F4A_7C15)

        // Check how much of the pure mid-sentence DP cache can be reused
        let oldN = cache.rawBytes.count
        var keepCount = 0
        var commonPrefixLen = 0
        if cache.isValid
            && !trackFeatures
            && samePrecedingText
            && cache.appPrior == context.appPrior
            && cache.workspaceTier2Tokens == context.workspaceTier2Tokens
            && beamWidth <= cache.beamWidth
            && cache.userSnapVersion == userSnapVersion
            && cache.overlaySnapVersion == overlaySnapVersion
            && (oldN <= 1) == (n <= 1)
            && (!hasActiveUserMargins || (oldN <= 2) == (n <= 2))
        {
            let maxCommon = min(oldN, n)
            while commonPrefixLen < maxCommon && cache.rawBytes[commonPrefixLen] == rawBytes[commonPrefixLen] {
                commonPrefixLen += 1
            }
            if commonPrefixLen == oldN && n > oldN && !cache.pureEndPeeksNextByte && cache.pureDpRanges.count == oldN + 1 {
                let canKeepEnd: Bool
                if !cache.pureEndWasEmpty {
                    canKeepEnd = true
                } else if oldN >= 1 && decoder.scheme.isValidExactLowerPair(rawBytes[oldN - 1], rawBytes[oldN]) {
                    if let mmapLexicon = decoder.mmapLexicon {
                        var found = false
                        let b0 = rawBytes[oldN - 1], b1 = rawBytes[oldN]
                        withUnsafeBytes(of: (b0, b1)) { raw in
                            let buf = raw.bindMemory(to: UInt8.self)
                            mmapLexicon.forEachChinese(lowerBytes: buf, start: 0, end: 2, limit: 1) { _ in found = true }
                        }
                        canKeepEnd = found
                    } else if let lexicon = decoder.lexicon {
                        let pair = String(decoding: rawBytes[(oldN - 1)...oldN], as: UTF8.self)
                        canKeepEnd = !lexicon.lookupChinese(spCode: pair, limit: 1).isEmpty
                    } else {
                        canKeepEnd = false
                    }
                } else {
                    canKeepEnd = false
                }
                // Pure append where previous end position did not peek past `oldN`: reuse `0...oldN`!
                keepCount = canKeepEnd ? (oldN + 1) : oldN
            } else if commonPrefixLen == n && n == oldN && cache.pureDpRanges.count == n + 1 {
                keepCount = n + 1
            } else {
                keepCount = min(commonPrefixLen, cache.pureDpRanges.count)
            }
        }
        if !cache.prefixLookupCache.isEmpty {
            let validLen = cache.isValid && !trackFeatures ? commonPrefixLen : 0
            cache.prefixLookupCache = cache.prefixLookupCache.filter { $0.key <= validLen }
        }

        // Reuse buffers in `cache` to avoid per-keystroke heap allocations
        cache.lowerBytes.removeAll(keepingCapacity: true)
        cache.lowerBytes.reserveCapacity(n)
        for idx in 0..<n {
            let b = rawBytes[idx]
            cache.lowerBytes.append((b >= 65 && b <= 90) ? (b &+ 32) : b)
        }

        let keepBytePrefix = (keepCount > 0) ? min(commonPrefixLen, keepCount) : 0

        if n >= 2 {
            let reusePairs = min(max(0, keepBytePrefix - 1), cache.validLowerPairAt.count)
            if cache.validLowerPairAt.count > reusePairs {
                cache.validLowerPairAt.removeSubrange(reusePairs..<cache.validLowerPairAt.count)
            }
            cache.validLowerPairAt.reserveCapacity(n - 1)
            for idx in reusePairs..<(n - 1) {
                cache.validLowerPairAt.append(decoder.scheme.isValidExactLowerPair(rawBytes[idx], rawBytes[idx + 1]))
            }
        } else {
            cache.validLowerPairAt.removeAll(keepingCapacity: true)
        }

        var weakSyllableCache: [Bool?] = []
        swap(&weakSyllableCache, &cache.weakSyllableCache)
        let keepWeak = keepBytePrefix >= 2 ? min(keepBytePrefix - 1, weakSyllableCache.count) : 0
        if weakSyllableCache.count > keepWeak {
            weakSyllableCache.removeSubrange(keepWeak..<weakSyllableCache.count)
        }
        weakSyllableCache.reserveCapacity(n)
        while weakSyllableCache.count < n { weakSyllableCache.append(nil) }
        self.weakSyllableCache = weakSyllableCache

        var exact4CharCache: [Bool?] = []
        swap(&exact4CharCache, &cache.exact4CharCache)
        let keepExact4 = keepBytePrefix >= 4 ? min(keepBytePrefix - 3, exact4CharCache.count) : 0
        if exact4CharCache.count > keepExact4 {
            exact4CharCache.removeSubrange(keepExact4..<exact4CharCache.count)
        }
        exact4CharCache.reserveCapacity(n)
        while exact4CharCache.count < n { exact4CharCache.append(nil) }
        self.exact4CharCache = exact4CharCache

        let lowerBytes = cache.lowerBytes
        let validLowerPairAt = cache.validLowerPairAt
        self.lowerBytes = lowerBytes
        self.validLowerPairAt = validLowerPairAt

        var featureArena: ContiguousArray<FeatureEntry> = []

        if keepCount > 0 {
            let nodeEnd = cache.pureNodeEndAt[keepCount - 1]
            let edgeEnd = cache.pureEdgeEndAt[keepCount - 1]
            if nodeEnd < cache.nodeArena.count {
                cache.nodeArena.removeSubrange(nodeEnd..<cache.nodeArena.count)
            }
            if edgeEnd < cache.edgeArena.count {
                cache.edgeArena.removeSubrange(edgeEnd..<cache.edgeArena.count)
            }
            if keepCount < cache.pureDpRanges.count {
                cache.pureDpRanges.removeSubrange(keepCount..<cache.pureDpRanges.count)
                cache.pureNodeEndAt.removeSubrange(keepCount..<cache.pureNodeEndAt.count)
                cache.pureEdgeEndAt.removeSubrange(keepCount..<cache.pureEdgeEndAt.count)
            }
        } else {
            cache.nodeArena.removeAll(keepingCapacity: true)
            cache.edgeArena.removeAll(keepingCapacity: true)
            cache.pureDpRanges.removeAll(keepingCapacity: true)
            cache.pureNodeEndAt.removeAll(keepingCapacity: true)
            cache.pureEdgeEndAt.removeAll(keepingCapacity: true)

            var rootFeatIdx: Int32 = -1
            if trackFeatures {
                rootFeatIdx = 0
                featureArena.append(FeatureEntry(features: LatticeFeatureVector(segmentPenalty: 0.0), fixedOffset: 0.0))
            }
            cache.nodeArena.append(
                LatticeNode(
                    score: 0.0,
                    lmCtx: initialEncodedCN,
                    bridgedCnCtx: initialBridgedCN,
                    surfaceHash: MixedLatticeDecoder.fnvOffsetBasis,
                    parentIdx: -1,
                    edgeIdx: -1,
                    fuzzyPenalty: 0.0,
                    classBonus: 0.0,
                    gramBonusSum: 0.0,
                    segmentUserMargin: 0.0,
                    gramTransitions: 0,
                    gramUnmatched: 0,
                    flags: 0,
                    featIdx: rootFeatIdx
                )
            )
            cache.pureDpRanges.append(0..<1)
            cache.pureNodeEndAt.append(1)
            cache.pureEdgeEndAt.append(0)
            keepCount = 1
        }
        self.featureArena = featureArena
        self.keepCount = keepCount

        cache.rawCode = rawCode
        cache.rawBytes = rawBytes
        cache.precedingText = context.precedingText
        cache.appPrior = context.appPrior
        cache.workspaceTier2Tokens = context.workspaceTier2Tokens
        if keepCount <= 1 || beamWidth > cache.beamWidth {
            cache.beamWidth = beamWidth
        }
        cache.userSnapVersion = userSnapVersion
        cache.overlaySnapVersion = overlaySnapVersion

        self.env = DecodePassEnv(
            context: context,
            rawBytes: rawBytes,
            lowerBytes: lowerBytes,
            beamWidth: beamWidth,
            effectiveGramWeight: effectiveGramWeight,
            precedingClassSummary: precedingClassSummary,
            prevTrailingCJK2: prevTrailingCJK2,
            prevTrailingEnglishLower: prevTrailingEnglishLower,
            activeMarginCodes: activeMarginCodes,
            userSnap: userSnap,
            hasPrevTechSignal: hasPrevTechSignal,
            isMultiSyllableInput: n > 2
        )

        let incrementalSingleStep = (keepCount >= n - 1 && !trackFeatures)
        self.incrementalSingleStep = incrementalSingleStep
        let hasOverlayTrie = (overlaySnap?.hasEntries == true)
        self.hasOverlayTrie = hasOverlayTrie
        self.enMatchesByEnd = (decoder.mmapLexicon != nil && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []
        self.mixedMatchesByEnd = (decoder.mmapLexicon != nil && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []
        self.overlayMatchesByEnd = (hasOverlayTrie && !incrementalSingleStep) ? Array(repeating: [], count: n + 1) : []

        // Borrow reused scratch bucket for building one target position `targetJ`
        swap(&self.bucket, &cache.scratchBucket)
        if self.bucket.capacity < beamWidth * 2 {
            self.bucket.reserveCapacity(beamWidth * 2)
        }
    }

    @inline(__always)
    mutating func restoreScratchBucket(to cache: inout IncrementalLatticeCache) {
        bucket.removeAll(keepingCapacity: true)
        swap(&bucket, &cache.scratchBucket)
    }

    /// Extract the trailing contiguous ASCII letter word (lowercased) from `precedingText`
    /// only when the text ends with that English word followed by optional ASCII spaces/tabs
    /// (never crossing CJK characters, digits, newlines, or punctuation).
    private static func extractTrailingEnglishLower(from text: String) -> String {
        guard !text.isEmpty else { return "" }
        let utf8 = text.utf8
        var end = utf8.endIndex
        while end > utf8.startIndex {
            let prev = utf8.index(before: end)
            let b = utf8[prev]
            if b == 0x20 || b == 0x09 {
                end = prev
            } else {
                break
            }
        }
        var start = end
        while start > utf8.startIndex {
            let prev = utf8.index(before: start)
            let b = utf8[prev]
            if (b >= 65 && b <= 90) || (b >= 97 && b <= 122) {
                start = prev
            } else {
                break
            }
        }
        guard start < end else { return "" }
        let count = utf8.distance(from: start, to: end)
        guard count <= 32 else { return "" }
        var lower: [UInt8] = []
        lower.reserveCapacity(count)
        var idx = start
        while idx < end {
            let b = utf8[idx]
            lower.append((b >= 65 && b <= 90) ? (b &+ 32) : b)
            idx = utf8.index(after: idx)
        }
        return String(decoding: lower, as: UTF8.self)
    }

    // MARK: - Pre-Scan English & Mixed Tries

    mutating func preScanEnglishAndMixedTries() {
        let mmapLexicon = decoder.mmapLexicon
        guard (mmapLexicon != nil || hasOverlayTrie), keepCount <= n else { return }

        let needPrevMatches = incrementalSingleStep && keepCount < n
        let prevPos = n - 1
        lowerBytes.withUnsafeBufferPointer { buf in
            let startBegin = incrementalSingleStep ? max(0, (needPrevMatches ? prevPos : n) - Self.maxEnLen) : 0
            for s in startBegin..<n {
                let maxL = min(Self.maxEnLen, n - s)
                let minL = incrementalSingleStep ? (needPrevMatches ? max(1, prevPos - s) : (n - s)) : max(1, keepCount - s)
                if minL <= maxL {
                    if let mmapLexicon {
                        mmapLexicon.stepEnglishTrie(bytes: buf, startingAt: s, maxLength: maxL, minLength: minL) { len, hit in
                            let endPos = s + len
                            if incrementalSingleStep {
                                if endPos == n {
                                    if hit.flags.contains(.isMixedCnEn) { mixedMatchesAtN.append(RawTrieMatch(start: s, hit: hit)) }
                                    else if hit.flags.contains(.isEnglish) { enMatchesAtN.append(RawTrieMatch(start: s, hit: hit)) }
                                } else if needPrevMatches && endPos == prevPos {
                                    if hit.flags.contains(.isMixedCnEn) { mixedMatchesAtPrev.append(RawTrieMatch(start: s, hit: hit)) }
                                    else if hit.flags.contains(.isEnglish) { enMatchesAtPrev.append(RawTrieMatch(start: s, hit: hit)) }
                                }
                            } else {
                                if hit.flags.contains(.isMixedCnEn) { mixedMatchesByEnd[endPos].append(RawTrieMatch(start: s, hit: hit)) }
                                else if hit.flags.contains(.isEnglish) { enMatchesByEnd[endPos].append(RawTrieMatch(start: s, hit: hit)) }
                            }
                        }
                    }
                    if hasOverlayTrie, let overlaySnap {
                        overlaySnap.stepTrie(bytes: buf, startingAt: s, maxLength: maxL, minLength: minL) { len, entries in
                            let endPos = s + len
                            if incrementalSingleStep {
                                if endPos == n { overlayMatchesAtN.append(RawOverlayMatch(start: s, entries: entries)) }
                                else if needPrevMatches && endPos == prevPos { overlayMatchesAtPrev.append(RawOverlayMatch(start: s, entries: entries)) }
                            } else {
                                overlayMatchesByEnd[endPos].append(RawOverlayMatch(start: s, entries: entries))
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Byte-Slice & Lexicon Lookup Helpers (Zero-Lock Fast Path)

    @inline(__always)
    func asciiSliceString(_ start: Int, _ end: Int) -> String {
        String(decoding: rawBytes[start..<end], as: UTF8.self)
    }

    @inline(__always)
    func lowerSliceString(_ start: Int, _ end: Int) -> String {
        String(decoding: lowerBytes[start..<end], as: UTF8.self)
    }

    static func forEachChineseHit(
        decoder: MixedLatticeDecoder,
        lowerBytes: [UInt8],
        userSnap: UserMemorySnapshot?,
        start: Int,
        end: Int,
        limit: Int,
        _ body: (_ text: String, _ weight: Double, _ score: Double) -> Void
    ) {
        let checkUser = userSnap?.mayHaveUserCode(length: end - start) ?? false
        if let mmapLexicon = decoder.mmapLexicon {
            if checkUser, let userSnap {
                let slice = String(decoding: lowerBytes[start..<end], as: UTF8.self)
                if !userSnap.userFreqBoosts(for: slice).isEmpty || !userSnap.userPhrases(for: slice).isEmpty || userSnap.hasForgotten {
                    var base: [LexiconEntry] = []
                    let fetchLim = max(limit, 12)
                    base.reserveCapacity(fetchLim)
                    lowerBytes.withUnsafeBufferPointer { buf in
                        mmapLexicon.forEachChinese(lowerBytes: buf, start: start, end: end, limit: fetchLim) {
                            base.append(mmapLexicon.entry(from: $0))
                        }
                    }
                    for entry in userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: limit) {
                        body(entry.text, entry.weight, entry.score)
                    }
                    return
                }
            }
            lowerBytes.withUnsafeBufferPointer { buf in
                mmapLexicon.forEachChinese(lowerBytes: buf, start: start, end: end, limit: limit) { hit in
                    body(mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen), hit.weight, hit.score)
                }
            }
            return
        }
        let slice = String(decoding: lowerBytes[start..<end], as: UTF8.self)
        let base = decoder.lexicon?.lookupChinese(spCode: slice, limit: checkUser ? max(limit, 12) : limit) ?? []
        let final = (checkUser ? userSnap?.applyUserFreqBoosts(base, rawCode: slice, limit: limit) : nil) ?? base
        for entry in final { body(entry.text, entry.weight, entry.score) }
    }

    @inline(__always)
    func forEachChineseHit(start: Int, end: Int, limit: Int, _ body: (_ text: String, _ weight: Double, _ score: Double) -> Void) {
        Self.forEachChineseHit(
            decoder: decoder,
            lowerBytes: lowerBytes,
            userSnap: userSnap,
            start: start,
            end: end,
            limit: limit,
            body
        )
    }

    @inline(__always)
    static func hasChineseEntry(
        decoder: MixedLatticeDecoder,
        lowerBytes: [UInt8],
        userSnap: UserMemorySnapshot?,
        start: Int,
        end: Int
    ) -> Bool {
        var found = false
        forEachChineseHit(decoder: decoder, lowerBytes: lowerBytes, userSnap: userSnap, start: start, end: end, limit: 1) { _, _, _ in
            found = true
        }
        return found
    }

    @inline(__always)
    func hasChineseEntry(start: Int, end: Int) -> Bool {
        Self.hasChineseEntry(decoder: decoder, lowerBytes: lowerBytes, userSnap: userSnap, start: start, end: end)
    }

    func lookupChineseEntries(spCode: String, limit: Int) -> [LexiconEntry] {
        let lower = spCode.lowercased()
        let checkUser = userSnap?.mayHaveUserCode(length: lower.utf8.count) ?? false
        let fetchLim = checkUser ? max(limit, 12) : limit
        let base: [LexiconEntry]
        if let mmapLexicon = decoder.mmapLexicon {
            var arr: [LexiconEntry] = []
            arr.reserveCapacity(min(fetchLim, 12))
            Array(lower.utf8).withUnsafeBufferPointer { buf in
                mmapLexicon.forEachChinese(bytes: buf, limit: fetchLim) { arr.append(mmapLexicon.entry(from: $0)) }
            }
            base = arr
        } else {
            base = decoder.lexicon?.lookupChinese(spCode: lower, limit: fetchLim) ?? []
        }
        return (checkUser ? userSnap?.applyUserFreqBoosts(base, rawCode: lower, limit: limit) : nil) ?? base
    }

    static func lookupEnglishEntries(
        decoder: MixedLatticeDecoder,
        lowerBytes: [UInt8],
        overlaySnap: EnglishOverlaySnapshot?,
        userSnap: UserMemorySnapshot?,
        start: Int,
        end: Int,
        limit: Int
    ) -> [LexiconEntry] {
        let checkUser = userSnap?.mayHaveUserCode(length: end - start) ?? false
        let overlayHits: [LexiconEntry] = (overlaySnap?.hasEntries == true)
            ? lowerBytes.withUnsafeBufferPointer { overlaySnap!.lookupExact(lowerBytes: $0, start: start, end: end) }
            : []
        let hasOverlay = !overlayHits.isEmpty
        var entries: [LexiconEntry] = []
        if let mmapLexicon = decoder.mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmapLexicon.forEachEnglishExact(lowerBytes: buf, start: start, end: end, limit: (hasOverlay || checkUser) ? max(limit, 6) : limit) {
                    entries.append(mmapLexicon.entry(from: $0))
                }
            }
        }
        if hasOverlay { entries.append(contentsOf: overlayHits) }
        if checkUser, let userSnap {
            let slice = String(decoding: lowerBytes[start..<end], as: UTF8.self)
            return userSnap.applyUserFreqBoosts(entries, rawCode: slice, limit: limit, includeUserChinesePhrases: false)
        }
        if hasOverlay && entries.count > 1 && decoder.mmapLexicon != nil {
            return UserMemorySnapshot.deduplicateOverlayEntries(entries, limit: limit)
        }
        return Array(entries.prefix(limit))
    }

    @inline(__always)
    static func hasEnglishEntry(
        decoder: MixedLatticeDecoder,
        lowerBytes: [UInt8],
        overlaySnap: EnglishOverlaySnapshot?,
        start: Int,
        end: Int
    ) -> Bool {
        lowerBytes.withUnsafeBufferPointer { buf in
            (decoder.mmapLexicon?.hasEnglishExact(lowerBytes: buf, start: start, end: end) ?? false)
                || (overlaySnap?.hasExact(lowerBytes: buf, start: start, end: end) ?? false)
        }
    }

    @inline(__always)
    func hasEnglishEntry(start: Int, end: Int) -> Bool {
        Self.hasEnglishEntry(decoder: decoder, lowerBytes: lowerBytes, overlaySnap: overlaySnap, start: start, end: end)
    }

    @inline(__always)
    static func hasEnglishEntryKey(
        decoder: MixedLatticeDecoder,
        overlaySnap: EnglishOverlaySnapshot?,
        _ key: String
    ) -> Bool {
        let bytes = Array(key.lowercased().utf8)
        return bytes.withUnsafeBufferPointer { buf in
            (decoder.mmapLexicon?.hasEnglishExact(lowerBytes: buf, start: 0, end: bytes.count) ?? false)
                || (overlaySnap?.hasExact(lowerBytes: buf, start: 0, end: bytes.count) ?? false)
        }
    }

    @inline(__always)
    mutating func isSyllableWeakOrInvalid(at startIdx: Int) -> Bool {
        guard startIdx + 2 <= n else { return false }
        if let cached = weakSyllableCache[startIdx] {
            return cached
        }
        let weak: Bool
        if !validLowerPairAt[startIdx] {
            weak = true
        } else {
            var topWeight = 0.0
            forEachChineseHit(start: startIdx, end: startIdx + 2, limit: 1) { _, w, _ in
                topWeight = w
            }
            weak = topWeight < 5_000.0
        }
        weakSyllableCache[startIdx] = weak
        return weak
    }

    @inline(__always)
    mutating func isExact4CharPhrase(at startIdx: Int) -> Bool {
        guard startIdx + 4 <= n else { return false }
        if let cached = exact4CharCache[startIdx] {
            return cached
        }
        let hit: Bool
        if validLowerPairAt[startIdx] && validLowerPairAt[startIdx + 2] {
            hit = hasChineseEntry(start: startIdx, end: startIdx + 4)
        } else {
            hit = false
        }
        exact4CharCache[startIdx] = hit
        return hit
    }

    /// Single-pass exact-English length summary at `startIdx` (computed only when fuzzy fires).
    func exactEnSummary(at startIdx: Int, peekedNextByte: inout Bool) -> (has4Plus: Bool, maxLen: Int, lensMask: UInt32) {
        peekedNextByte = true
        let endMax = min(n, startIdx + Self.maxEnLen)
        var validEnd = startIdx
        while validEnd < endMax {
            let b = rawBytes[validEnd]
            let ok = (b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || b == 46 || b == 45 || b == 95 || b == 58
            if !ok { break }
            validEnd += 1
        }
        let spanLimit = validEnd - startIdx
        guard spanLimit > 0 else { return (false, 0, 0) }
        var mask: UInt32 = 0
        var maxLen = 0
        lowerBytes.withUnsafeBufferPointer { buf in
            decoder.mmapLexicon?.stepEnglishTrie(bytes: buf, startingAt: startIdx, maxLength: spanLimit) { l, hit in
                guard hit.flags.contains(.isEnglish), !hit.flags.contains(.isMixedCnEn) else { return }
                if l == 1 && n > 1 { return }
                if l < 32 { mask |= (1 &<< UInt32(l)) }
                if l > maxLen { maxLen = l }
            }
            if hasOverlayTrie, let overlaySnap {
                overlaySnap.stepTrie(bytes: buf, startingAt: startIdx, maxLength: spanLimit) { l, _ in
                    if l == 1 && n > 1 { return }
                    if l < 32 { mask |= (1 &<< UInt32(l)) }
                    if l > maxLen { maxLen = l }
                }
            }
        }
        return (maxLen >= 4, maxLen, mask)
    }
}
