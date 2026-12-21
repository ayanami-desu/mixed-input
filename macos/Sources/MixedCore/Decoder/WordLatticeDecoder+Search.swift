import Foundation

extension WordLatticeDecoder {
    struct BackwardHeuristics {
        /// Exact remaining optimal score using 0 fuzzy edges.
        let h0: [[Double]]
        /// Exact remaining optimal score using <=1 fuzzy edge.
        let h1: [[Double]]
    }

    private struct AStarNode {
        let f: Double
        let g: Double
        let pos: Int32
        let stateIdx: Int32
        let fuzzyUsed: UInt8
        let fuzzyPenalty: Double
        let parentIdx: Int32
        let edgeIdx: Int32
    }

    private struct HeapEntry {
        let f: Double
        let g: Double
        let nodeIdx: Int32
    }

    private struct AStarMaxHeap {
        var storage: [HeapEntry] = []

        mutating func reserveCapacity(_ n: Int) {
            storage.reserveCapacity(n)
        }

        @inline(__always)
        private func higherPriority(_ a: HeapEntry, _ b: HeapEntry) -> Bool {
            if a.f != b.f { return a.f > b.f }
            if a.g != b.g { return a.g > b.g }
            return a.nodeIdx < b.nodeIdx
        }

        mutating func push(_ item: HeapEntry) {
            storage.append(item)
            var idx = storage.count - 1
            while idx > 0 {
                let parent = (idx - 1) >> 1
                if higherPriority(storage[idx], storage[parent]) {
                    storage.swapAt(idx, parent)
                    idx = parent
                } else {
                    break
                }
            }
        }

        mutating func pop() -> HeapEntry? {
            guard !storage.isEmpty else { return nil }
            let top = storage[0]
            let last = storage.removeLast()
            if !storage.isEmpty {
                storage[0] = last
                var idx = 0
                let count = storage.count
                while true {
                    let left = (idx << 1) + 1
                    let right = left + 1
                    var best = idx
                    if left < count && higherPriority(storage[left], storage[best]) { best = left }
                    if right < count && higherPriority(storage[right], storage[best]) { best = right }
                    if best == idx { break }
                    storage.swapAt(idx, best)
                    idx = best
                }
            }
            return top
        }
    }

    private struct ScorePair {
        var best0: Double
        var best1: Double

        @inline(__always)
        mutating func update(_ cand0: Double, _ cand1: Double) {
            if cand0 > best0 { best0 = cand0 }
            if cand1 > best1 { best1 = cand1 }
        }

        @inline(__always)
        mutating func mergeWithOffset(_ other: ScorePair, offset: Double, validThreshold: Double) {
            if other.best0 > validThreshold {
                let cand0 = offset + other.best0
                if cand0 > best0 { best0 = cand0 }
            }
            if other.best1 > validThreshold {
                let cand1 = offset + other.best1
                if cand1 > best1 { best1 = cand1 }
            }
        }
    }

    private struct CjkFirstCharGroup {
        let firstCjkID: UInt16
        var scores: ScorePair
    }

    /// Exact First-Order Markov Backward Viterbi (`h0` = 0 fuzzy remaining, `h1` = <=1 fuzzy remaining).
    ///
    /// Pre-reduces each position's outgoing edges in O(|E_pos|) by transition equivalence class and
    /// unique `firstCjkID`, lowering per-position complexity from O(|S_pos| × |E_pos|) to
    /// O(|E_pos| + |S_pos| × |U_pos|) (or O(|E_pos| + |S_pos|) when bigrams are inactive).
    func computeBackwardHeuristics(graph: LatticeGraph) -> BackwardHeuristics {
        let L = graph.length
        let negInf = -1e18
        let validThreshold = negInf * 0.5
        let negPair = ScorePair(best0: negInf, best1: negInf)

        var h0: [[Double]] = graph.incomingStateLists.map { Array(repeating: negInf, count: $0.count) }
        var h1: [[Double]] = graph.incomingStateLists.map { Array(repeating: negInf, count: $0.count) }
        for i in 0..<h0[L].count {
            h0[L][i] = 0.0
            h1[L][i] = 0.0
        }

        let hasBigram = (config.bigramWeight != 0.0 && decoderLexicon != nil)
        let switchPenalty = config.scriptSwitchPenalty
        var cjkGroups: [CjkFirstCharGroup] = []
        var cjkGroupIndex: [UInt16: Int] = [:]
        if hasBigram {
            cjkGroups.reserveCapacity(32)
            cjkGroupIndex.reserveCapacity(32)
        }

        for pos in stride(from: L - 1, through: 0, by: -1) {
            let eCount = graph.outgoingCount[pos]
            guard eCount > 0 else { continue }
            let statesAtPos = graph.incomingStateLists[pos]
            guard !statesAtPos.isEmpty else { continue }
            let eStart = graph.outgoingStart[pos]
            let eEnd = eStart + eCount

            if hasBigram {
                cjkGroups.removeAll(keepingCapacity: true)
                cjkGroupIndex.removeAll(keepingCapacity: true)
            }

            var allBest = negPair
            var allNonEnBest = negPair
            var allEnOrLiteralBest = negPair
            var allEnBest = negPair
            var allNonEnOrLiteralBest = negPair
            var noCjkEnBest = negPair
            var noCjkOtherBest = negPair
            var cjkAllBest = negPair

            // Pass 1: O(|E_pos|) state-independent edge pre-reduction.
            for eIdx in eStart..<eEnd {
                let edge = graph.allEdges[eIdx]
                let nxtPos = edge.end
                let nxtStateIdx = Int(edge.endStateIdx)

                var base0 = negInf
                var base1 = negInf
                if !edge.isFuzzy {
                    let rem0 = h0[nxtPos][nxtStateIdx]
                    if rem0 > validThreshold {
                        base0 = edge.edgeScore + rem0
                    }
                    let rem1 = h1[nxtPos][nxtStateIdx]
                    if rem1 > validThreshold {
                        base1 = edge.edgeScore + rem1
                    }
                } else {
                    let rem0 = h0[nxtPos][nxtStateIdx]
                    if rem0 > validThreshold {
                        base1 = edge.edgeScore + rem0
                    }
                }

                if base0 <= validThreshold && base1 <= validThreshold {
                    continue
                }

                allBest.update(base0, base1)

                if !edge.isEnglish && !edge.isLiteralSymbol {
                    allNonEnBest.update(base0, base1)
                } else {
                    allEnOrLiteralBest.update(base0, base1)
                }

                let isNonLiteralEnglish = edge.isEnglish && !edge.isLiteralSymbol
                if isNonLiteralEnglish {
                    allEnBest.update(base0, base1)
                } else {
                    allNonEnOrLiteralBest.update(base0, base1)
                }

                let firstCjkID = edge.firstCjkID
                if firstCjkID == 0 {
                    if isNonLiteralEnglish {
                        noCjkEnBest.update(base0, base1)
                    } else {
                        noCjkOtherBest.update(base0, base1)
                    }
                } else if hasBigram {
                    if let gIdx = cjkGroupIndex[firstCjkID] {
                        cjkGroups[gIdx].scores.update(base0, base1)
                    } else {
                        cjkGroupIndex[firstCjkID] = cjkGroups.count
                        cjkGroups.append(CjkFirstCharGroup(
                            firstCjkID: firstCjkID,
                            scores: ScorePair(best0: base0, best1: base1)
                        ))
                    }
                } else {
                    cjkAllBest.update(base0, base1)
                }
            }

            // Pass 2: O(1) for non-positive / no-bigram states, O(|U_pos|) for positive CJK states with bigram.
            let isAtStart = (pos == 0)
            for sIdx in 0..<statesAtPos.count {
                let stateKey = statesAtPos[sIdx]
                var result: ScorePair

                if stateKey > 0 {
                    if !hasBigram && isAtStart {
                        result = allBest
                    } else {
                        result = noCjkOtherBest
                        if isAtStart {
                            result.update(noCjkEnBest.best0, noCjkEnBest.best1)
                        } else {
                            result.mergeWithOffset(noCjkEnBest, offset: switchPenalty, validThreshold: validThreshold)
                        }
                        if hasBigram {
                            let prevID = UInt16(stateKey)
                            for group in cjkGroups {
                                let bg = centeredBigramScore(prevID, group.firstCjkID)
                                result.mergeWithOffset(group.scores, offset: bg, validThreshold: validThreshold)
                            }
                        } else {
                            result.update(cjkAllBest.best0, cjkAllBest.best1)
                        }
                    }
                } else if isAtStart {
                    result = allBest
                } else if stateKey == Self.stateEnglish {
                    result = allEnOrLiteralBest
                    result.mergeWithOffset(allNonEnBest, offset: switchPenalty, validThreshold: validThreshold)
                } else if stateKey == Self.stateUnknownCjk {
                    result = allNonEnOrLiteralBest
                    result.mergeWithOffset(allEnBest, offset: switchPenalty, validThreshold: validThreshold)
                } else {
                    result = allBest
                }

                h0[pos][sIdx] = result.best0
                h1[pos][sIdx] = result.best1
            }
        }
        return BackwardHeuristics(h0: h0, h1: h1)
    }

    /// Exact Forward A* N-Best extraction using parent-pointer nodes (O(1) per expansion).
    func extractNBest(
        graph: LatticeGraph,
        heuristics: BackwardHeuristics,
        rawCode: String,
        lowerStr: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        topK: Int
    ) -> (candidates: [Candidate], pops: Int) {
        let L = graph.length
        let negInf = -1e18
        let targetRawResults = max(topK + 8, 24)
        var bestByText: [String: Candidate] = [:]
        bestByText.reserveCapacity(targetRawResults + 4)

        let hasTopics = memSnap.hasActiveTopics
        let hasMargins = memSnap.hasUserMargins
        let hasForgotten = memSnap.hasForgotten
        var pops = 0

        if !heuristics.h1[0].isEmpty && heuristics.h1[0][0] > negInf * 0.5 {
            var nodes: [AStarNode] = []
            nodes.reserveCapacity(min(config.maxAStarPops * 3, 6144))
            var heap = AStarMaxHeap()
            heap.reserveCapacity(512)

            let visitCap = max(targetRawResults, 24)
            var visitCounts: [[Int]] = graph.incomingStateLists.map { Array(repeating: 0, count: $0.count * 2) }

            let rootNode = AStarNode(
                f: heuristics.h1[0][0],
                g: 0.0,
                pos: 0,
                stateIdx: 0,
                fuzzyUsed: 0,
                fuzzyPenalty: 0.0,
                parentIdx: -1,
                edgeIdx: -1
            )
            nodes.append(rootNode)
            heap.push(HeapEntry(f: rootNode.f, g: 0.0, nodeIdx: 0))

            var segScratch: [DecodedSegment] = []
            segScratch.reserveCapacity(L)

            while let top = heap.pop(), pops < config.maxAStarPops {
                pops += 1
                let nodeIdx = Int(top.nodeIdx)
                let node = nodes[nodeIdx]
                let pos = Int(node.pos)

                if pos == L {
                    segScratch.removeAll(keepingCapacity: true)
                    var cur = nodeIdx
                    while cur > 0 {
                        let n = nodes[cur]
                        let edge = graph.allEdges[Int(n.edgeIdx)]
                        segScratch.append(DecodedSegment(
                            rawSlice: edge.rawSlice,
                            text: edge.text,
                            isEnglish: edge.isEnglish,
                            isProperNoun: edge.isProperNoun,
                            isUserHotword: edge.isUserHotword,
                            isWorkspaceSafe: edge.isWorkspaceSafe
                        ))
                        cur = Int(n.parentIdx)
                    }
                    segScratch.reverse()
                    let segs = segScratch
                    let text = joinSegments(segs)
                    if !text.isEmpty {
                        var totalScore = node.g
                        if hasTopics {
                            totalScore += memSnap.cacheBonus(forCandidateText: text, segments: segs) * 2.5
                        }
                        if hasMargins {
                            totalScore += memSnap.contextMarginBonus(
                                rawCode: lowerStr,
                                text: text,
                                precedingText: context.precedingText,
                                appPrior: context.appPrior
                            ) * 2.5
                        }
                        if hasForgotten && memSnap.isForgotten(rawCode: lowerStr, text: text) {
                            totalScore += UserMemorySnapshot.forgottenScorePenalty
                        }
                        let cand = Candidate(
                            text: text,
                            rawCode: rawCode,
                            score: totalScore,
                            source: .lexicon,
                            segments: segs,
                            consumedCodeLength: L,
                            fuzzyPenalty: -node.fuzzyPenalty
                        )
                        if let prev = bestByText[text] {
                            if cand.score > prev.score { bestByText[text] = cand }
                        } else {
                            bestByText[text] = cand
                            if bestByText.count >= targetRawResults { break }
                        }
                    }
                    continue
                }

                let stateIdx = Int(node.stateIdx)
                let visitSlot = (stateIdx << 1) | Int(node.fuzzyUsed)
                if visitCounts[pos][visitSlot] >= visitCap { continue }
                visitCounts[pos][visitSlot] += 1

                let stateKey = graph.incomingStateLists[pos][stateIdx]
                let eStart = graph.outgoingStart[pos]
                let eEnd = eStart + graph.outgoingCount[pos]

                for eIdx in eStart..<eEnd {
                    let edge = graph.allEdges[eIdx]
                    if edge.isFuzzy && node.fuzzyUsed >= 1 { continue }
                    let nextFuzzy: UInt8 = node.fuzzyUsed + (edge.isFuzzy ? 1 : 0)
                    let nxtPos = edge.end
                    let nxtStateIdx = Int(edge.endStateIdx)
                    let remH = (nextFuzzy == 0) ? heuristics.h1[nxtPos][nxtStateIdx] : heuristics.h0[nxtPos][nxtStateIdx]
                    guard remH > negInf * 0.5 else { continue }

                    let step = transitionScore(from: stateKey, isAtStart: pos == 0, to: edge) + edge.edgeScore
                    let nextG = node.g + step
                    let nextF = nextG + remH
                    let newIdx = Int32(nodes.count)
                    nodes.append(AStarNode(
                        f: nextF,
                        g: nextG,
                        pos: Int32(nxtPos),
                        stateIdx: edge.endStateIdx,
                        fuzzyUsed: nextFuzzy,
                        fuzzyPenalty: node.fuzzyPenalty + edge.fuzzyPenalty,
                        parentIdx: top.nodeIdx,
                        edgeIdx: Int32(eIdx)
                    ))
                    heap.push(HeapEntry(f: nextF, g: nextG, nodeIdx: newIdx))
                }
            }
        }

        if bestByText[rawCode] == nil {
            bestByText[rawCode] = Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -999.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: L
            )
        }

        let sorted = bestByText.values
            .sorted { $0.score != $1.score ? $0.score > $1.score : $0.text < $1.text }
            .prefix(topK)
            .map { $0 }
        return (sorted, pops)
    }

    // MARK: - Markov Transition & Word Scoring Helpers

    @inline(__always)
    func centeredBigramScore(_ prevID: UInt16, _ currID: UInt16) -> Double {
        guard config.bigramWeight != 0.0,
              prevID > 0, currID > 0,
              let decoderLexicon else {
            return 0.0
        }
        let key = (UInt32(prevID) << 16) | UInt32(currID)
        let lift: Double
        if let lp = decoderLexicon.bigramLogProb(for: key) {
            lift = max(0.0, Double(lp) - defaultBgLP)
        } else {
            lift = 0.0
        }
        return config.bigramWeight * (lift - config.bigramNeutralOffset)
    }

    @inline(__always)
    func transitionScore(from stateKey: Int32, isAtStart: Bool, to edge: LatticeEdge) -> Double {
        if isAtStart {
            if stateKey > 0 && edge.firstCjkID > 0 {
                return centeredBigramScore(UInt16(stateKey), edge.firstCjkID)
            }
            return 0.0
        }
        if stateKey > 0 {
            if edge.firstCjkID > 0 {
                return centeredBigramScore(UInt16(stateKey), edge.firstCjkID)
            }
            return (edge.isEnglish && !edge.isLiteralSymbol) ? config.scriptSwitchPenalty : 0.0
        }
        if stateKey == Self.stateEnglish {
            return (!edge.isEnglish && !edge.isLiteralSymbol) ? config.scriptSwitchPenalty : 0.0
        }
        if stateKey == Self.stateUnknownCjk {
            return (edge.isEnglish && !edge.isLiteralSymbol) ? config.scriptSwitchPenalty : 0.0
        }
        return 0.0
    }

    func analyzeChineseWord(_ text: String) -> (firstID: UInt16, lastID: UInt16, internalBg: Double, suffixBonus: Double) {
        var firstID: UInt16 = 0
        var prevID: UInt16 = 0
        var internalBg = 0.0
        var count = 0
        for sc in text.unicodeScalars {
            let vid = vocabMap.vocabID(for: sc.value)
            if count == 0 {
                firstID = vid
            } else {
                internalBg += centeredBigramScore(prevID, vid)
            }
            prevID = vid
            count += 1
        }
        let suffixBonus: Double
        if count >= 2, config.suffixBonusWeight != 0.0, let decoderLexicon {
            suffixBonus = config.suffixBonusWeight * decoderLexicon.longestSuffixBonus(of: text)
        } else {
            suffixBonus = 0.0
        }
        return (firstID, prevID, internalBg, suffixBonus)
    }

    func analyzeBoundaryChars(_ text: String) -> (firstID: UInt16, lastID: UInt16) {
        var firstID: UInt16 = 0
        var lastID: UInt16 = 0
        if let first = text.first, MixedTextFormatter.isCJK(first) {
            firstID = vocabMap.vocabID(for: first)
        }
        if let last = text.last, MixedTextFormatter.isCJK(last) {
            lastID = vocabMap.vocabID(for: last)
        }
        return (firstID, lastID)
    }
}
