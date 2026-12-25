import Foundation
#if canImport(CoreML)
import CoreML

extension NeuralRescorer {
    /// Pre-compute Prefix KV cache for `context` off the keystroke critical path (e.g. right after a commit).
    /// Safe to call from a background queue; no-op when `context` is empty, already cached, or yielding to foreground.
    public func prewarmContext(_ context: String, shouldYield: (@Sendable () -> Bool)? = nil) {
        guard !context.isEmpty else { return }
        if shouldYield?() == true { return }
        let kv = kvPair
        let maxCtxToks = max(1, kv.prefill.cap - 1)
        let maxCtxChars = max(48, kv.prefill.cap * 3)
        let ctxSlice = context.count > maxCtxChars ? String(context.suffix(maxCtxChars)) : context
        let preparedCtx = cachedPreparedContext(for: ctxSlice)
        let rawCtxIDs = preparedCtx.fullTokenIDs
        let dropCount = max(0, rawCtxIDs.count - maxCtxToks)
        let keptCtxIDs = dropCount > 0 ? Array(rawCtxIDs.dropFirst(dropCount)) : rawCtxIDs
        guard !keptCtxIDs.isEmpty else { return }
        if shouldYield?() == true { return }

        var fullPrefixIDs: [Int32] = [tokenizer.bosTokenID]
        fullPrefixIDs.reserveCapacity(1 + keptCtxIDs.count)
        fullPrefixIDs.append(contentsOf: keptCtxIDs)

        _ = kv.slotCoordinator.prewarm(
            prefixIDs: fullPrefixIDs,
            shouldYield: { shouldYield?() == true }
        ) { targetSlot in
            self.prefillSlotLocked(
                prefixIDs: fullPrefixIDs,
                into: targetSlot,
                prefill: kv.prefill,
                shouldYield: { kv.slotCoordinator.hasForegroundPrefillWaiter || shouldYield?() == true }
            )
        }
    }

    func readScalarLSE(_ array: MLMultiArray, at index: Int) -> Double? {
        let stride = array.strides.first?.intValue ?? 1
        let off = index * stride
        guard off >= 0, off < array.count else { return nil }
        let val: Double?
        if array.dataType == .float16 {
            let requiredBytes = (off + 1) * MemoryLayout<Float16>.stride
            val = array.withUnsafeBytes { rawBuf -> Double? in
                guard let base = rawBuf.baseAddress, rawBuf.count >= requiredBytes else { return nil }
                let ptr = base.bindMemory(to: Float16.self, capacity: off + 1)
                return Double(ptr[off])
            }
        } else if array.dataType == .float32 {
            let requiredBytes = (off + 1) * MemoryLayout<Float32>.stride
            val = array.withUnsafeBytes { rawBuf -> Double? in
                guard let base = rawBuf.baseAddress, rawBuf.count >= requiredBytes else { return nil }
                let ptr = base.bindMemory(to: Float32.self, capacity: off + 1)
                return Double(ptr[off])
            }
        } else {
            val = array[index].doubleValue
        }
        guard let val, val.isFinite else { return nil }
        return val
    }

    /// Execute `kv_prefill` into `slot` while caller holds `prefillLock` (and does NOT hold `slotStateLock`).
    /// Slot metadata (`isValid`, `cachedPrefixIDs`) is published atomically by `slotCoordinator` under `slotStateLock`.
    func prefillSlotLocked(
        prefixIDs: [Int32],
        into slot: KVCacheSlot,
        prefill: KVPrefillBucket,
        shouldYield: (@Sendable () -> Bool)? = nil
    ) -> Bool {
        let cap = prefill.cap
        let P = min(prefixIDs.count, cap)
        guard P >= 1 else { return false }

        let negInf = Float16(-10000.0)
        let zero16 = Float16(0.0)
        let dirtyLimit = max(P, prefill.prevUsedNodes)
        let maskElems = cap * cap

        let inputsPrepared: Bool = prefill.posArray.withUnsafeMutableBytes { posRaw, _ in
            prefill.attnMaskArray.withUnsafeMutableBytes { maskRaw, _ in
                guard let posBase = posRaw.baseAddress,
                      posRaw.count >= cap * MemoryLayout<Int32>.stride,
                      let maskBase = maskRaw.baseAddress,
                      maskRaw.count >= maskElems * MemoryLayout<Float16>.stride else {
                    return false
                }
                let posPtr = posBase.bindMemory(to: Int32.self, capacity: cap)
                let maskPtr = maskBase.bindMemory(to: Float16.self, capacity: maskElems)

                for i in 0..<P {
                    prefill.nodeTokenIDs[i] = prefixIDs[i]
                    posPtr[i] = Int32(i)
                    let rowOff = i * cap
                    for j in 0...i { maskPtr[rowOff + j] = zero16 }
                    if i + 1 < dirtyLimit {
                        for j in (i + 1)..<dirtyLimit { maskPtr[rowOff + j] = negInf }
                    }
                }
                if P < prefill.prevUsedNodes {
                    for i in P..<prefill.prevUsedNodes {
                        posPtr[i] = 0
                        let rowOff = i * cap
                        maskPtr[rowOff] = zero16
                        for j in 1..<prefill.prevUsedNodes { maskPtr[rowOff + j] = negInf }
                    }
                }
                for i in max(P, prefill.prevUsedNodes)..<cap {
                    posPtr[i] = 0
                }
                return true
            }
        }
        guard inputsPrepared else { return false }

        prefill.nodeTokenIDs.withUnsafeBufferPointer { idsBuf in
            if let base = idsBuf.baseAddress {
                embedTable.fillInputEmbeddings(
                    tokenIDs: base,
                    usedNodes: P,
                    clearUpTo: prefill.prevUsedNodes,
                    into: prefill.embedsArray
                )
            }
        }
        prefill.prevUsedNodes = P

        testPrefillDelayHook?()
        if shouldYield?() == true { return false }

        let ok: Bool = autoreleasepool {
            (try? prefill.model.prediction(from: prefill.inputProvider, options: slot.prefillOptions)) != nil
        }
        return ok
    }

    func scoreCandidatesWithKV(
        context: String,
        candidates: [String],
        stats: inout RescorerCallStats?,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> [Double]? {
        let kv = kvPair
        let count = min(candidates.count, batchSize)
        let cap = kv.prefill.cap
        let trieLen = kv.score.trieLen
        let maxEdges = kv.score.maxEdges
        let maxCandToks = max(1, min(maxEdges + 1, trieLen + 1))

        let fullPrefixIDs: [Int32]
        let P: Int
        var candTokLists: [[Int32]] = []
        let hasCtxTail: Bool
        var truncatedCandidateCount = 0

        if context.isEmpty {
            guard kv.bosSlot.isValid else { return nil }
            fullPrefixIDs = emptyPrefixIDs
            P = 1
            candTokLists.reserveCapacity(count)
            for i in 0..<count {
                var cids = tokenizer.encode(candidates[i])
                if cids.count > maxCandToks {
                    cids = Array(cids.prefix(maxCandToks))
                    truncatedCandidateCount += 1
                }
                candTokLists.append(cids)
            }
            hasCtxTail = false
        } else {
            // Exact Packed-Trie BPE Boundary Healing:
            // Tokenize `ctxSlice + candidate` jointly, back up the virtual trie root to the longest
            // common prefix (LCP) of `ctxSlice` and all candidates, and compute exact conditional log-prob:
            //   log P(cand | ctx) = [log P(ctx + cand | LCP)] - [log P(ctx | LCP)].
            // Cached prefix KV (`fullPrefixIDs`) covers `LCP` directly via attention-mask truncation.
            let maxCtxToks = max(1, cap - 1)
            let maxCtxChars = max(48, cap * 3)
            let ctxSlice = context.count > maxCtxChars ? String(context.suffix(maxCtxChars)) : context
            let preparedCtx = cachedPreparedContext(for: ctxSlice)
            let rawCtxIDs = preparedCtx.fullTokenIDs
            let dropCount = max(0, rawCtxIDs.count - maxCtxToks)
            let keptCtxIDs = dropCount > 0 ? Array(rawCtxIDs.dropFirst(dropCount)) : rawCtxIDs

            var pref: [Int32] = [tokenizer.bosTokenID]
            pref.reserveCapacity(1 + keptCtxIDs.count)
            pref.append(contentsOf: keptCtxIDs)
            fullPrefixIDs = pref

            var keptFullLists: [[Int32]] = []
            keptFullLists.reserveCapacity(count)
            var lcpLen = keptCtxIDs.count

            for i in 0..<count {
                let keptFull: [Int32]
                if dropCount <= preparedCtx.stablePrefixIDs.count {
                    keptFull = tokenizer.encode(
                        candidate: candidates[i],
                        appendingTo: preparedCtx,
                        dropLeadingCount: dropCount
                    )
                } else {
                    let fullRaw = tokenizer.encode(candidate: candidates[i], appendingTo: preparedCtx)
                    if fullRaw.count >= dropCount && fullRaw.prefix(dropCount).elementsEqual(rawCtxIDs.prefix(dropCount)) {
                        keptFull = Array(fullRaw.dropFirst(dropCount))
                    } else {
                        var fallback = keptCtxIDs
                        fallback.append(contentsOf: tokenizer.encode(candidates[i]))
                        keptFull = fallback
                    }
                }
                var k = 0
                let lim = min(lcpLen, keptFull.count)
                while k < lim && keptCtxIDs[k] == keptFull[k] {
                    k += 1
                }
                lcpLen = k
                keptFullLists.append(keptFull)
            }

            P = 1 + lcpLen
            let ctxTail = lcpLen < keptCtxIDs.count ? Array(keptCtxIDs[lcpLen...]) : []
            hasCtxTail = !ctxTail.isEmpty
            candTokLists.reserveCapacity(count + (hasCtxTail ? 1 : 0))
            for i in 0..<count {
                let full = keptFullLists[i]
                var suffix = lcpLen < full.count ? Array(full[lcpLen...]) : []
                if suffix.count > maxCandToks {
                    suffix = Array(suffix.prefix(maxCandToks))
                    truncatedCandidateCount += 1
                }
                candTokLists.append(suffix)
            }
            if hasCtxTail {
                var tail = ctxTail
                if tail.count > maxCandToks {
                    tail = Array(tail.prefix(maxCandToks))
                }
                candTokLists.append(tail)
            }
        }

        let totalItems = candTokLists.count
        let plans = Self.buildKVPackedTriePlans(
            prefixLength: P,
            candTokLists: candTokLists,
            maxTrieLen: trieLen,
            maxEdges: maxEdges
        )
        var rawScores: [Double?] = Array(repeating: nil, count: totalItems)
        guard !plans.isEmpty else {
            stats = nil
            return Array(repeating: -100.0, count: count)
        }

        if isCancelled?() == true { return nil }

        let slot: KVCacheSlot
        let shouldUnpinSlot: Bool
        if context.isEmpty {
            // Immutable post-warmup bosSlot: zero lock contention with background prewarm.
            slot = kv.bosSlot
            shouldUnpinSlot = false
        } else {
            guard let pinned = kv.slotCoordinator.acquirePinnedSlot(covering: fullPrefixIDs, runPrefill: { targetSlot in
                self.prefillSlotLocked(prefixIDs: fullPrefixIDs, into: targetSlot, prefill: kv.prefill)
            }) else {
                return nil
            }
            slot = pinned
            shouldUnpinSlot = true
        }
        defer {
            if shouldUnpinSlot {
                kv.slotCoordinator.unpinSlot(slot)
            }
        }

        let rootRow = P - 1
        guard let rootLSE = readScalarLSE(slot.prefixLSE, at: rootRow) else {
            return nil
        }

        let sc = kv.score
        let totalCols = cap + trieLen
        let negInf = Float16(-10000.0)
        let zero16 = Float16(0.0)

        var anyANECall = false
        var rootLogitsScratch: [Double] = []

        for plan in plans {
            if isCancelled?() == true { return nil }
            let rootCount = plan.rootTargetIDs.count
            if rootLogitsScratch.count < rootCount {
                rootLogitsScratch = Array(repeating: 0.0, count: rootCount)
            }
            let rootOK = rootLogitsScratch.withUnsafeMutableBufferPointer { outBuf -> Bool in
                guard let outBase = outBuf.baseAddress else { return false }
                return embedTable.computeTargetLogitsFromRow(
                    prefixHArray: slot.prefixH,
                    rowIndex: rootRow,
                    targetIDs: plan.rootTargetIDs,
                    outLogits: outBase
                )
            }
            guard rootOK else { return nil }
            var rootLPs = Array(repeating: 0.0, count: rootCount)
            for r in 0..<rootCount {
                rootLPs[r] = rootLogitsScratch[r] - rootLSE
            }

            let usedNodes = plan.usedNodes
            let usedEdges = plan.usedEdges
            var trieLPs: [Double] = []

            if usedNodes > 0 && usedEdges > 0 {
                anyANECall = true
                let chunkLPs: [Double]? = scoreLock.withLock {
                    let prevUsed = sc.prevUsedNodes
                    let dirtyTrieCols = max(usedNodes, prevUsed)
                    let maskElems = trieLen * totalCols

                    let inputsPrepared: Bool = sc.posArray.withUnsafeMutableBytes { posRaw, _ in
                        sc.attnMaskArray.withUnsafeMutableBytes { maskRaw, _ in
                            sc.scorePosArray.withUnsafeMutableBytes { sPosRaw, _ in
                                guard let posBase = posRaw.baseAddress,
                                      posRaw.count >= trieLen * MemoryLayout<Int32>.stride,
                                      let maskBase = maskRaw.baseAddress,
                                      maskRaw.count >= maskElems * MemoryLayout<Float16>.stride,
                                      let sPosBase = sPosRaw.baseAddress,
                                      sPosRaw.count >= maxEdges * MemoryLayout<Int32>.stride else {
                                    return false
                                }
                                let posPtr = posBase.bindMemory(to: Int32.self, capacity: trieLen)
                                let maskPtr = maskBase.bindMemory(to: Float16.self, capacity: maskElems)
                                let sPosPtr = sPosBase.bindMemory(to: Int32.self, capacity: maxEdges)

                                for idx in 0..<usedNodes {
                                    let node = plan.addedNodes[idx]
                                    sc.nodeTokenIDs[idx] = node.tokenID
                                    posPtr[idx] = node.depth
                                    let rowOff = idx * totalCols

                                    if node.parentSlot < 0 {
                                        // Direct child of cached prefix root: attends to k_hist[0..<P] and self (cap + idx).
                                        for col in 0..<P { maskPtr[rowOff + col] = zero16 }
                                        for col in P..<cap { maskPtr[rowOff + col] = negInf }
                                        for col in 0..<dirtyTrieCols { maskPtr[rowOff + cap + col] = negInf }
                                        maskPtr[rowOff + cap + idx] = zero16
                                    } else {
                                        let parentOff = node.parentSlot * totalCols
                                        maskPtr.advanced(by: rowOff).update(from: maskPtr.advanced(by: parentOff), count: cap + idx)
                                        maskPtr[rowOff + cap + idx] = zero16
                                        if idx + 1 < dirtyTrieCols {
                                            for col in (idx + 1)..<dirtyTrieCols {
                                                maskPtr[rowOff + cap + col] = negInf
                                            }
                                        }
                                    }
                                }

                                if usedNodes < prevUsed {
                                    for slotIdx in usedNodes..<prevUsed {
                                        posPtr[slotIdx] = 0
                                        let rowOff = slotIdx * totalCols
                                        maskPtr[rowOff] = zero16
                                        for col in 1..<cap { maskPtr[rowOff + col] = negInf }
                                        for col in 0..<prevUsed { maskPtr[rowOff + cap + col] = negInf }
                                    }
                                }
                                for slotIdx in max(usedNodes, prevUsed)..<trieLen {
                                    posPtr[slotIdx] = 0
                                }

                                for e in 0..<usedEdges {
                                    let edge = plan.trieEdges[e]
                                    sPosPtr[e] = edge.scorePos
                                    sc.targetTokenIDs[e] = edge.targetID
                                }
                                for e in usedEdges..<maxEdges {
                                    sPosPtr[e] = 0
                                    sc.targetTokenIDs[e] = 0
                                }
                                return true
                            }
                        }
                    }
                    guard inputsPrepared else { return nil }

                    sc.nodeTokenIDs.withUnsafeBufferPointer { idsBuf in
                        if let base = idsBuf.baseAddress {
                            embedTable.fillInputEmbeddings(
                                tokenIDs: base,
                                usedNodes: usedNodes,
                                clearUpTo: prevUsed,
                                into: sc.embedsArray
                            )
                        }
                    }
                    sc.prevUsedNodes = usedNodes

                    var lps = Array(repeating: 0.0, count: usedEdges)
                    let ok: Bool = autoreleasepool {
                        guard let outProvider = try? sc.model.prediction(from: slot.scoreProvider),
                              let hSelArray = outProvider.featureValue(for: "h_sel")?.multiArrayValue,
                              let lseArray = outProvider.featureValue(for: "total_lse")?.multiArrayValue else {
                            return false
                        }
                        let logitsOK = sc.targetTokenIDs.withUnsafeBufferPointer { tgtBuf -> Bool in
                            guard let tgtBase = tgtBuf.baseAddress else { return false }
                            return sc.edgeLogitsScratch.withUnsafeMutableBufferPointer { outBuf -> Bool in
                                guard let outBase = outBuf.baseAddress else { return false }
                                return embedTable.computeTargetLogits(
                                    hSelArray: hSelArray,
                                    targetIDs: tgtBase,
                                    usedEdges: usedEdges,
                                    outLogits: outBase
                                )
                            }
                        }
                        guard logitsOK else { return false }
                        return Self.extractEdgeLogProbs(
                            lseArray: lseArray,
                            logitsScratch: sc.edgeLogitsScratch,
                            usedEdges: usedEdges,
                            into: &lps
                        )
                    }
                    return ok ? lps : nil
                }
                guard let chunkLPs else { return nil }
                trieLPs = chunkLPs
            }

            for item in plan.candEdges {
                var sum = 0.0
                for ref in item.edges {
                    if ref < 0 {
                        sum += rootLPs[-ref - 1]
                    } else {
                        sum += trieLPs[ref]
                    }
                }
                rawScores[item.candIdx] = sum
            }
        }

        let scores = Self.finalizeContextAdjustedScores(
            rawScores: rawScores,
            candidateCount: count,
            hasCtxTail: hasCtxTail
        )

        stats = recordCallStats(
            bucketName: anyANECall ? sc.name : "kv_zero_ane",
            bucketSeqLen: trieLen,
            bucketMaxEdges: maxEdges,
            prefixTokens: P,
            usedNodes: plans.map(\.usedNodes).max() ?? 0,
            usedEdges: plans.reduce(0) { $0 + $1.rootTargetIDs.count + $1.usedEdges },
            chunkCount: anyANECall ? plans.count : 0,
            candidateCount: count,
            truncatedCandidateCount: truncatedCandidateCount
        )
        return scores
    }
}
#else
extension NeuralRescorer {
    public func prewarmContext(_ context: String) {}
}
#endif
