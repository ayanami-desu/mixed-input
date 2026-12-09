import Foundation

extension MixedLatticeDecoder {
    // MARK: - Zero-Recursion Prefix Interleaving

    /// Interleave prefix (partial-span) candidates after the top full-span decodes by reading
    /// already-computed `dp[len]` directly from `IncrementalLatticeCache` (zero recursive `decode()`).
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext = TypingContext(),
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        let rawBytes = Array(rawCode.utf8)
        let n = rawBytes.count
        guard n >= 3, limit > 1, rawBytes.allSatisfy({ $0 < 0x80 }) else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        struct PrefixKey: Hashable {
            let len: Int
            let text: String
        }

        let realFull = fullSpanCandidates.filter { !($0.text == rawCode && $0.score <= -900.0) }
        let rawFallback = fullSpanCandidates.first { $0.text == rawCode && $0.score <= -900.0 }

        var prefixCandidates: [Candidate] = []
        prefixCandidates.reserveCapacity(min(limit + 8, 24))
        var seenPrefix: Set<PrefixKey> = []
        let headFullTexts = Set(realFull.prefix(n >= 5 ? 2 : 10).map(\.text))

        func appendPrefix(_ cand: Candidate) {
            guard cand.consumedCodeLength > 0, cand.consumedCodeLength < n else { return }
            guard seenPrefix.insert(PrefixKey(len: cand.consumedCodeLength, text: cand.text)).inserted else { return }
            if headFullTexts.contains(cand.text) { return }
            prefixCandidates.append(cand)
        }

        // 1. Leading English/tech token from Top-1 full-span decode
        if let firstSeg = realFull.first?.segments.first,
           firstSeg.isEnglish,
           firstSeg.rawSlice.count >= 2,
           firstSeg.rawSlice.count < n {
            appendPrefix(
                Candidate(
                    text: firstSeg.text,
                    rawCode: rawCode,
                    score: -10.0,
                    source: .l1Lexicon,
                    segments: [firstSeg],
                    consumedCodeLength: firstSeg.rawSlice.count
                )
            )
        }

        // Batch all prefix cache reads & compositional dp[len] extraction under ONE lock acquisition.
        let maxPrefixLen = (n >= 5) ? min((n - 1) - ((n - 1) % 2), 8) : 0
        var validMultiLens: [Int] = []
        if maxPrefixLen >= 4 {
            var len = maxPrefixLen
            while len >= 4 {
                var hasUpper = false
                for k in 0..<len where rawBytes[k] >= 65 && rawBytes[k] <= 90 {
                    hasUpper = true; break
                }
                if !hasUpper && isAllValidShuangpinPairs(bytes: rawBytes, start: 0, end: len) {
                    validMultiLens.append(len)
                }
                len -= 2
            }
        }
        let hasFirstPair = scheme.isValidExactLowerPair(rawBytes[0], rawBytes[1])
        let leadingFullCount = (n <= 4) ? min(realFull.count, 8) : min(realFull.count, 2)
        let neededPrefixBudget = max(0, limit - leadingFullCount)
        let singleCharLimit = min(max(neededPrefixBudget + headFullTexts.count + 2, 12), max(limit, 30))

        let userSnap = userMemory?.snapshot()
        func fetchPrefixChinese(len: Int, neededLimit: Int) -> [LexiconEntry] {
            let checkUser = userSnap?.mayHaveUserCode(length: len) ?? false
            let fetchLim = checkUser ? max(neededLimit, 12) : neededLimit
            let base: [LexiconEntry]
            if let mmapLexicon {
                var arr: [LexiconEntry] = []
                arr.reserveCapacity(min(fetchLim, 16))
                rawBytes.withUnsafeBufferPointer { buf in
                    mmapLexicon.forEachChinese(lowerBytes: buf, start: 0, end: len, limit: fetchLim) { arr.append(mmapLexicon.entry(from: $0)) }
                }
                base = arr
            } else {
                base = lexicon?.lookupChinese(spCode: String(decoding: rawBytes[0..<len], as: UTF8.self), limit: fetchLim) ?? []
            }
            if checkUser, let userSnap {
                let slice = String(decoding: rawBytes[0..<len], as: UTF8.self).lowercased()
                return userSnap.applyUserFreqBoosts(base, rawCode: slice, limit: neededLimit)
            }
            return base
        }

        var exactByLen: [Int: [LexiconEntry]] = [:]
        var singleChars: [LexiconEntry] = []
        var needCompositionalCheckLens: [Int] = []
        var cachedCompositional: [Int: (text: String, score: Double, segments: [DecodedSegment])] = [:]
        var cacheMatchesFullInput = false

        let readCache: (inout IncrementalLatticeCache) -> Void = { c in
            let matchesPrefix = { (len: Int, cachedBytes: [UInt8]) -> Bool in
                guard cachedBytes.count >= len else { return false }
                for k in 0..<len where cachedBytes[k] != rawBytes[k] { return false }
                return true
            }
            if c.isValid {
                for len in validMultiLens {
                    let perLenCap = (len == 4) ? 3 : 2
                    if matchesPrefix(len, c.rawBytes), let hit = c.prefixLookupCache[len], hit.limit >= perLenCap {
                        exactByLen[len] = hit.entries.count > perLenCap ? Array(hit.entries.prefix(perLenCap)) : hit.entries
                    }
                }
                if hasFirstPair && matchesPrefix(2, c.rawBytes), let hit = c.prefixLookupCache[2], hit.limit >= singleCharLimit {
                    singleChars = hit.entries.count > singleCharLimit ? Array(hit.entries.prefix(singleCharLimit)) : hit.entries
                }
            }
            cacheMatchesFullInput = c.isValid
                && c.rawBytes == rawBytes
                && c.precedingText == context.precedingText
                && c.appPrior == context.appPrior
                && c.workspaceTier2Tokens == context.workspaceTier2Tokens
                && c.pureDpRanges.count >= n
        }

        withCacheLock(readCache)

        var newlyFetched: [(len: Int, limit: Int, entries: [LexiconEntry])] = []
        for len in validMultiLens {
            let entries: [LexiconEntry]
            if let hit = exactByLen[len] {
                entries = hit
            } else {
                let perLenCap = (len == 4) ? 3 : 2
                entries = fetchPrefixChinese(len: len, neededLimit: perLenCap)
                exactByLen[len] = entries
                newlyFetched.append((len, perLenCap, entries))
            }
            if len <= 6 && entries.isEmpty {
                needCompositionalCheckLens.append(len)
            }
        }
        if hasFirstPair && singleChars.isEmpty {
            singleChars = fetchPrefixChinese(len: 2, neededLimit: singleCharLimit)
            newlyFetched.append((2, singleCharLimit, singleChars))
        }

        if !needCompositionalCheckLens.isEmpty && !cacheMatchesFullInput {
            _ = decode(rawCode: rawCode, context: context, topK: max(limit, 10))
            cacheMatchesFullInput = true
        }

        if !newlyFetched.isEmpty || !needCompositionalCheckLens.isEmpty {
            let updateAndExtract = { (c: inout IncrementalLatticeCache) in
                if c.isValid {
                    for item in newlyFetched where c.rawBytes.count >= item.len {
                        var ok = true
                        for k in 0..<item.len where c.rawBytes[k] != rawBytes[k] { ok = false; break }
                        if ok { c.prefixLookupCache[item.len] = (limit: item.limit, entries: item.entries) }
                    }
                }
                if !needCompositionalCheckLens.isEmpty && c.isValid && c.rawBytes == rawBytes && c.pureDpRanges.count >= n {
                    for targetLen in needCompositionalCheckLens where targetLen < c.pureDpRanges.count {
                        let range = c.pureDpRanges[targetLen]
                        guard let firstIdx = range.first else { continue }
                        let bestNode = c.nodeArena[firstIdx]
                        let segs = Self.materializeSegments(node: bestNode, nodeArena: c.nodeArena, edgeArena: c.edgeArena, rawBytes: rawBytes)
                        let text = self.formatter.applyPanguSpacing(Self.joinSegments(segs))
                        cachedCompositional[targetLen] = (text, bestNode.score, segs)
                    }
                }
            }
            withCacheLock(updateAndExtract)
        }

        var multiCharPrefixCount = 0
        for len in validMultiLens where multiCharPrefixCount < 6 {
            if let exact = exactByLen[len] {
                let perLenCap = (len == 4) ? 3 : 2
                let slice = String(decoding: rawBytes[0..<len], as: UTF8.self)
                var addedAtThisLen = 0
                for entry in exact where addedAtThisLen < perLenCap && multiCharPrefixCount < 6 {
                    let seg = DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false)
                    let beforeCount = prefixCandidates.count
                    appendPrefix(
                        Candidate(
                            text: entry.text,
                            rawCode: rawCode,
                            score: entry.score,
                            source: .l1Lexicon,
                            segments: [seg],
                            consumedCodeLength: len
                        )
                    )
                    if prefixCandidates.count > beforeCount {
                        addedAtThisLen += 1
                        multiCharPrefixCount += 1
                    }
                }
                if len <= 6 && addedAtThisLen == 0 && multiCharPrefixCount < 6,
                   let bestPrefix = cachedCompositional[len],
                   bestPrefix.text != slice {
                    let beforeCount = prefixCandidates.count
                    appendPrefix(
                        Candidate(
                            text: bestPrefix.text,
                            rawCode: rawCode,
                            score: bestPrefix.score,
                            source: .l1Lexicon,
                            segments: bestPrefix.segments,
                            consumedCodeLength: len
                        )
                    )
                    if prefixCandidates.count > beforeCount {
                        multiCharPrefixCount += 1
                    }
                }
            }
        }

        // 3. First-syllable single-character candidates (`rawBytes[0..<2]`)
        if hasFirstPair {
            let firstPair = String(decoding: rawBytes[0..<2], as: UTF8.self)
            for entry in singleChars {
                if prefixCandidates.count >= neededPrefixBudget + 2 { break }
                if headFullTexts.contains(entry.text) { continue }
                let seg = DecodedSegment(rawSlice: firstPair, text: entry.text, isEnglish: false)
                prefixCandidates.append(
                    Candidate(
                        text: entry.text,
                        rawCode: rawCode,
                        score: entry.score,
                        source: .l1Lexicon,
                        segments: [seg],
                        consumedCodeLength: 2
                    )
                )
            }
        }

        guard !prefixCandidates.isEmpty else {
            return Array(fullSpanCandidates.prefix(limit))
        }

        // Items 2+ are already strictly ordered by descending `consumedCodeLength` (`8 -> 6 -> 4 -> 2`);
        // only item 0 (optional leading English segment) may need insertion into its sorted slot.
        if prefixCandidates.count > 1 && prefixCandidates[0].consumedCodeLength < prefixCandidates[1].consumedCodeLength {
            let firstEn = prefixCandidates.removeFirst()
            var insertIdx = 0
            while insertIdx < prefixCandidates.count && prefixCandidates[insertIdx].consumedCodeLength >= firstEn.consumedCodeLength {
                insertIdx += 1
            }
            prefixCandidates.insert(firstEn, at: insertIdx)
        }

        var combined: [Candidate] = []
        combined.reserveCapacity(limit)

        for cand in realFull.prefix(leadingFullCount) {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        for cand in prefixCandidates {
            combined.append(cand)
            if combined.count >= limit { return combined }
        }
        if combined.count < limit && prefixCandidates.isEmpty, let rawFallback {
            combined.append(rawFallback)
        }
        return combined
    }
}
