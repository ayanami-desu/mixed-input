import Foundation

extension NeuralRescorer {
    struct PackedTrieNodeSpec: Equatable {
        let tokenID: Int32
        let parentSlot: Int
        let depth: Int32
    }

    struct PackedTrieEdgeSpec: Equatable {
        let scorePos: Int32
        let targetID: Int32
    }

    struct PackedTrieCandEdges: Equatable {
        let candIdx: Int
        let edges: [Int]
    }

    // MARK: - Prefix KV-Cache Packed-Trie Planning

    struct KVPackedTrieChunkPlan: Equatable {
        /// Number of trie nodes materialized in `kv_score` (`0` means all edges are root edges -> Zero-ANE).
        let usedNodes: Int
        /// Number of non-root edges scored via `kv_score` (`0..<maxEdges`).
        let usedEdges: Int
        /// Distinct target token IDs predicted from virtual root `-1` (`cachedPrefixH[P - 1]`).
        let rootTargetIDs: [Int32]
        /// Materialized trie suffix nodes (`parentSlot == -1` means parent is virtual root).
        let addedNodes: [PackedTrieNodeSpec]
        /// Non-root edges (`scorePos >= 0`, referencing `addedNodes` slots `0..<usedNodes`).
        let trieEdges: [PackedTrieEdgeSpec]
        /// Per-candidate edge refs: negative `-(r + 1)` references `rootTargetIDs[r]`, non-negative `e` references `trieEdges[e]`.
        let candEdges: [PackedTrieCandEdges]
    }

    /// Build exact Packed-Trie chunk plan(s) for Prefix KV-Cache mode where prefix tokens live in `k_hist/v_hist`
    /// and the root hidden state `prefix_h[P - 1]` is cached on CPU.
    /// Root edges (`scorePos == -1`) consume 0 ANE node slots and 0 ANE edge slots.
    static func buildKVPackedTriePlans(
        prefixLength P: Int,
        candTokLists: [[Int32]],
        maxTrieLen: Int,
        maxEdges: Int
    ) -> [KVPackedTrieChunkPlan] {
        let count = candTokLists.count
        guard count > 0, P >= 1, maxTrieLen >= 1, maxEdges >= 1 else { return [] }

        var plans: [KVPackedTrieChunkPlan] = []
        var rootEdgeMap: [Int32: Int] = [:]
        var trieEdgeMap: [UInt64: Int] = [:]
        var childNodeMap: [UInt64: Int] = [:]
        rootEdgeMap.reserveCapacity(count + 1)
        trieEdgeMap.reserveCapacity(maxEdges)
        childNodeMap.reserveCapacity(maxTrieLen)

        var rootTargetIDs: [Int32] = []
        var addedNodes: [PackedTrieNodeSpec] = []
        var trieEdges: [PackedTrieEdgeSpec] = []
        var nodeDepths: [Int32] = []
        var chunkCandEdges: [PackedTrieCandEdges] = []
        rootTargetIDs.reserveCapacity(count + 1)
        addedNodes.reserveCapacity(maxTrieLen)
        trieEdges.reserveCapacity(maxEdges)
        nodeDepths.reserveCapacity(maxTrieLen)
        chunkCandEdges.reserveCapacity(count)

        var insertedRootKeys: [Int32] = []
        var insertedTrieEdgeKeys: [UInt64] = []
        var insertedChildKeys: [UInt64] = []

        var startIdx = 0
        while startIdx < count {
            var usedNodes = 0
            var usedEdges = 0
            rootEdgeMap.removeAll(keepingCapacity: true)
            trieEdgeMap.removeAll(keepingCapacity: true)
            childNodeMap.removeAll(keepingCapacity: true)
            rootTargetIDs.removeAll(keepingCapacity: true)
            addedNodes.removeAll(keepingCapacity: true)
            trieEdges.removeAll(keepingCapacity: true)
            nodeDepths.removeAll(keepingCapacity: true)
            chunkCandEdges.removeAll(keepingCapacity: true)

            var endIdx = startIdx
            while endIdx < count {
                let cids = candTokLists[endIdx]
                if cids.isEmpty {
                    endIdx += 1
                    continue
                }

                let cLen = cids.count
                let savedNodes = usedNodes
                let savedEdges = usedEdges
                let savedRootCount = rootTargetIDs.count
                let savedAddedCount = addedNodes.count
                let savedTrieEdgesCount = trieEdges.count
                let savedDepthsCount = nodeDepths.count
                insertedRootKeys.removeAll(keepingCapacity: true)
                insertedTrieEdgeKeys.removeAll(keepingCapacity: true)
                insertedChildKeys.removeAll(keepingCapacity: true)

                var curNode = -1 // virtual root (cached prefix_h[P - 1])
                var cEdges: [Int] = []
                cEdges.reserveCapacity(cLen)
                var overflowed = false

                for j in 0..<cLen {
                    let tid = cids[j]
                    if curNode == -1 {
                        let rIdx: Int
                        if let existingR = rootEdgeMap[tid] {
                            rIdx = existingR
                        } else {
                            rIdx = rootTargetIDs.count
                            rootEdgeMap[tid] = rIdx
                            insertedRootKeys.append(tid)
                            rootTargetIDs.append(tid)
                        }
                        cEdges.append(-(rIdx + 1))
                    } else {
                        let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                        let eIdx: Int
                        if let existingE = trieEdgeMap[key] {
                            eIdx = existingE
                        } else {
                            if usedEdges >= maxEdges {
                                overflowed = true
                                break
                            }
                            eIdx = usedEdges
                            trieEdgeMap[key] = eIdx
                            insertedTrieEdgeKeys.append(key)
                            trieEdges.append(PackedTrieEdgeSpec(scorePos: Int32(curNode), targetID: tid))
                            usedEdges += 1
                        }
                        cEdges.append(eIdx)
                    }

                    if j < cLen - 1 {
                        let childKey = (UInt64(UInt32(bitPattern: Int32(curNode))) << 32) | UInt64(UInt32(bitPattern: tid))
                        if let existingSlot = childNodeMap[childKey] {
                            curNode = existingSlot
                        } else {
                            if usedNodes >= maxTrieLen {
                                overflowed = true
                                break
                            }
                            let newSlot = usedNodes
                            let depth: Int32 = (curNode == -1) ? Int32(P) : (nodeDepths[curNode] + 1)
                            usedNodes += 1
                            addedNodes.append(PackedTrieNodeSpec(tokenID: tid, parentSlot: curNode, depth: depth))
                            nodeDepths.append(depth)
                            childNodeMap[childKey] = newSlot
                            insertedChildKeys.append(childKey)
                            curNode = newSlot
                        }
                    }
                }

                if overflowed && !chunkCandEdges.isEmpty {
                    for k in insertedRootKeys { rootEdgeMap.removeValue(forKey: k) }
                    for k in insertedTrieEdgeKeys { trieEdgeMap.removeValue(forKey: k) }
                    for k in insertedChildKeys { childNodeMap.removeValue(forKey: k) }
                    usedNodes = savedNodes
                    usedEdges = savedEdges
                    rootTargetIDs.removeSubrange(savedRootCount..<rootTargetIDs.count)
                    addedNodes.removeSubrange(savedAddedCount..<addedNodes.count)
                    trieEdges.removeSubrange(savedTrieEdgesCount..<trieEdges.count)
                    nodeDepths.removeSubrange(savedDepthsCount..<nodeDepths.count)
                    break
                }

                chunkCandEdges.append(PackedTrieCandEdges(candIdx: endIdx, edges: cEdges))
                endIdx += 1
            }

            if !chunkCandEdges.isEmpty {
                plans.append(
                    KVPackedTrieChunkPlan(
                        usedNodes: usedNodes,
                        usedEdges: usedEdges,
                        rootTargetIDs: rootTargetIDs,
                        addedNodes: addedNodes,
                        trieEdges: trieEdges,
                        candEdges: chunkCandEdges
                    )
                )
            }
            startIdx = endIdx
        }

        return plans
    }

    // MARK: - Boundary-Healing Context Score Finalization

    /// Finalize per-candidate scores by subtracting `ctxTailScore` for every genuinely scored candidate
    /// (regardless of how negative the valid log-probability is) and mapping only missing (`nil`) entries
    /// to the fallback sentinel (`missingFallback`).
    static func finalizeContextAdjustedScores(
        rawScores: [Double?],
        candidateCount: Int,
        hasCtxTail: Bool,
        missingFallback: Double = -100.0
    ) -> [Double] {
        var adjusted = rawScores
        if hasCtxTail, candidateCount < adjusted.count, let ctxTailScore = adjusted[candidateCount] {
            for i in 0..<candidateCount {
                if let score = adjusted[i] {
                    adjusted[i] = score - ctxTailScore
                }
            }
        }
        return adjusted.prefix(candidateCount).map { $0 ?? missingFallback }
    }
}
