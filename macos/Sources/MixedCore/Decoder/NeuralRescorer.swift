import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Synchronous Apple Neural Engine (`CPU_AND_NE`) neural language model rescorer for Top-K rescoring.
///
/// Auto-detects the compiled CoreML model's execution mode:
/// - **Packed-Trie mode** (Gemma-3-270M): `input_ids [1, L]`, `position_ids [L]`, `attn_mask [1, 1, L, L]`,
///   `score_pos [K]`, `target_ids [K]` -> `tok_logp [K]`. Shares the context prefix & common candidate sub-prefixes
///   in a single ANE forward pass. Automatically loads CoreML Multi-Function shape buckets (e.g. `f_32_24`,
///   `f_48_32`, `f_80_48`) sharing one weight file on macOS 15+ and routes each query to the smallest fitting bucket.
/// - **Batched causal mode** (MiniMind2): `input_ids [B, L]`, `cand_mask [B, L-1]` -> `scores [B]`.
public final class NeuralRescorer: @unchecked Sendable {
    public let batchSize: Int
    public let seqLen: Int
    public let isPackedTrie: Bool
    public let loadedBucketNames: [String]
    public let tokenizer: ByteLevelBPETokenizer

    #if canImport(CoreML)
    private final class PackedTrieBucket {
        let name: String
        let model: MLModel
        let seqLen: Int
        let maxEdges: Int
        let idsArray: MLMultiArray
        let posArray: MLMultiArray
        let attnMaskArray: MLMultiArray
        let scorePosArray: MLMultiArray
        let targetIdsArray: MLMultiArray
        let inputProvider: MLDictionaryFeatureProvider
        var prevUsedNodes: Int

        init?(name: String, model: MLModel) {
            let inputsDesc = model.modelDescription.inputDescriptionsByName
            let shape = inputsDesc["input_ids"]?.multiArrayConstraint?.shape
            let kShape = inputsDesc["score_pos"]?.multiArrayConstraint?.shape
            let detectedL = (shape?.count ?? 0) >= 2 ? shape![1].intValue : 112
            let detectedK = (kShape?.count ?? 0) >= 1 ? kShape![0].intValue : 64
            guard detectedL >= 16, detectedK >= 8 else { return nil }

            guard let idsArr = try? MLMultiArray(shape: [1, NSNumber(value: detectedL)], dataType: .int32),
                  let posArr = try? MLMultiArray(shape: [NSNumber(value: detectedL)], dataType: .int32),
                  let attnArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: detectedL), NSNumber(value: detectedL)], dataType: .float16),
                  let sPosArr = try? MLMultiArray(shape: [NSNumber(value: detectedK)], dataType: .int32),
                  let tgtArr = try? MLMultiArray(shape: [NSNumber(value: detectedK)], dataType: .int32),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "input_ids": MLFeatureValue(multiArray: idsArr),
                      "position_ids": MLFeatureValue(multiArray: posArr),
                      "attn_mask": MLFeatureValue(multiArray: attnArr),
                      "score_pos": MLFeatureValue(multiArray: sPosArr),
                      "target_ids": MLFeatureValue(multiArray: tgtArr),
                  ]) else {
                return nil
            }

            // Pre-initialize full mask to -10000 with column 0 = 0.0 so padding rows never need rewriting.
            let maskPtr = attnArr.dataPointer.bindMemory(to: Float16.self, capacity: detectedL * detectedL)
            let negInf = Float16(-10000.0)
            let zero16 = Float16(0.0)
            for row in 0..<detectedL {
                let off = row * detectedL
                maskPtr[off] = zero16
                for col in 1..<detectedL {
                    maskPtr[off + col] = negInf
                }
            }

            self.name = name
            self.model = model
            self.seqLen = detectedL
            self.maxEdges = detectedK
            self.idsArray = idsArr
            self.posArray = posArr
            self.attnMaskArray = attnArr
            self.scorePosArray = sPosArr
            self.targetIdsArray = tgtArr
            self.inputProvider = provider
            self.prevUsedNodes = 0
        }
    }

    /// Packed-Trie buckets sorted ascending by `(seqLen, maxEdges)`. Empty in legacy batched mode.
    private let trieBuckets: [PackedTrieBucket]
    /// Legacy batched mode fields (nil in Packed-Trie mode).
    private let legacyModel: MLModel?
    private let legacyIdsArray: MLMultiArray?
    private let legacyMaskArray: MLMultiArray?
    private let legacyProvider: MLDictionaryFeatureProvider?
    private let predictLock = NSLock()
    #endif

    public init?(modelURL: URL, tokenizerURL: URL) {
        #if canImport(CoreML)
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: tokenizerURL.path),
              let tok = ByteLevelBPETokenizer(url: tokenizerURL) else {
            return nil
        }

        // First load default function to inspect model type (Packed-Trie vs legacy Batched)
        let defaultConfig = MLModelConfiguration()
        defaultConfig.computeUnits = .cpuAndNeuralEngine
        guard let defaultModel = try? MLModel(contentsOf: modelURL, configuration: defaultConfig) else {
            return nil
        }

        let inputsDesc = defaultModel.modelDescription.inputDescriptionsByName
        let shape = inputsDesc["input_ids"]?.multiArrayConstraint?.shape
        let hasPackedTrie = (inputsDesc["score_pos"] != nil && inputsDesc["target_ids"] != nil)

        if hasPackedTrie {
            var loadedBuckets: [PackedTrieBucket] = []

            // On macOS 15+, load CoreML Multi-Function shape buckets sharing one weight file.
            // Reuse `defaultModel` whenever its shape matches a bucket to avoid double-loading the default ANE plan.
            let defaultBucket = PackedTrieBucket(name: "default", model: defaultModel)
            let defaultShapeKey = defaultBucket.map { ($0.seqLen << 16) | $0.maxEdges } ?? -1
            if #available(macOS 15.0, *) {
                let candidateFns: [(name: String, l: Int, k: Int)] = [
                    ("f_32_24", 32, 24),
                    ("f_48_32", 48, 32),
                    ("f_64_40", 64, 40),
                    ("f_80_48", 80, 48),
                    ("f_96_64", 96, 64),
                    ("f_112_64", 112, 64),
                ]
                var seenShapes = Set<Int>()
                for item in candidateFns {
                    let shapeKey = (item.l << 16) | item.k
                    if shapeKey == defaultShapeKey, let db = defaultBucket {
                        if seenShapes.insert(shapeKey).inserted {
                            loadedBuckets.append(db)
                        }
                        continue
                    }
                    let fnCfg = MLModelConfiguration()
                    fnCfg.computeUnits = .cpuAndNeuralEngine
                    fnCfg.functionName = item.name
                    if let fnModel = try? MLModel(contentsOf: modelURL, configuration: fnCfg),
                       let bucket = PackedTrieBucket(name: item.name, model: fnModel) {
                        let actualKey = (bucket.seqLen << 16) | bucket.maxEdges
                        if seenShapes.insert(actualKey).inserted {
                            loadedBuckets.append(bucket)
                        }
                    }
                }
            }

            if loadedBuckets.isEmpty {
                guard let single = defaultBucket else {
                    return nil
                }
                loadedBuckets = [single]
            } else {
                loadedBuckets.sort {
                    if $0.seqLen != $1.seqLen { return $0.seqLen < $1.seqLen }
                    return $0.maxEdges < $1.maxEdges
                }
            }

            self.trieBuckets = loadedBuckets
            self.legacyModel = nil
            self.legacyIdsArray = nil
            self.legacyMaskArray = nil
            self.legacyProvider = nil
            self.tokenizer = tok
            self.batchSize = 8
            self.seqLen = loadedBuckets.last!.seqLen
            self.isPackedTrie = true
            self.loadedBucketNames = loadedBuckets.map { "\($0.name)(\($0.seqLen):\($0.maxEdges))" }
            warmup()
        } else {
            let detectedB = (shape?.count ?? 0) >= 2 ? shape![0].intValue : 5
            let detectedL = (shape?.count ?? 0) >= 2 ? shape![1].intValue : 32
            guard detectedB > 0, detectedL >= 4 else { return nil }

            guard let idsArr = try? MLMultiArray(shape: [NSNumber(value: detectedB), NSNumber(value: detectedL)], dataType: .int32),
                  let maskArr = try? MLMultiArray(shape: [NSNumber(value: detectedB), NSNumber(value: detectedL - 1)], dataType: .float32),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "input_ids": MLFeatureValue(multiArray: idsArr),
                      "cand_mask": MLFeatureValue(multiArray: maskArr),
                  ]) else {
                return nil
            }

            self.trieBuckets = []
            self.legacyModel = defaultModel
            self.legacyIdsArray = idsArr
            self.legacyMaskArray = maskArr
            self.legacyProvider = provider
            self.tokenizer = tok
            self.batchSize = detectedB
            self.seqLen = detectedL
            self.isPackedTrie = false
            self.loadedBucketNames = ["batched(\(detectedB)x\(detectedL))"]
            warmup()
        }
        #else
        return nil
        #endif
    }

    /// Score up to `batchSize` candidates given preceding text context.
    /// Returns unnormalized conditional `sum_t log P(tok_t | context, tok_<t)` (in Packed-Trie mode)
    /// or joint `log P("\n" + context + candidate)` (in legacy batched mode).
    public func scoreCandidates(context: String, candidates: [String]) -> [Double]? {
        #if canImport(CoreML)
        guard !candidates.isEmpty else { return [] }
        if isPackedTrie {
            return scoreCandidatesPackedTrie(context: context, candidates: candidates)
        }
        return scoreCandidatesBatched(context: context, candidates: candidates)
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private func scoreCandidatesPackedTrie(context: String, candidates: [String]) -> [Double]? {
        guard let maxBucket = trieBuckets.last else {
            return nil
        }
        let count = min(candidates.count, batchSize)
        let bos = tokenizer.bosTokenID
        let pad = tokenizer.padTokenID

        // Match training tokenization: prefix = [BOS] + encode(context)[-maxCtxToks:], cand = encode(cand)
        let maxCtxToks = min(32, maxBucket.seqLen / 2)
        var ctxIDs = context.isEmpty ? [] : tokenizer.encode(context)
        if ctxIDs.count > maxCtxToks {
            ctxIDs = Array(ctxIDs.suffix(maxCtxToks))
        }
        var prefixIDs: [Int32] = [bos]
        prefixIDs.reserveCapacity(ctxIDs.count + 1)
        prefixIDs.append(contentsOf: ctxIDs)
        let P = prefixIDs.count

        var candTokLists: [[Int32]] = []
        candTokLists.reserveCapacity(count)
        let maxCandToks = max(1, min(maxBucket.maxEdges, maxBucket.seqLen - P))
        for i in 0..<count {
            var cids = tokenizer.encode(candidates[i])
            if cids.count > maxCandToks {
                cids = Array(cids.prefix(maxCandToks))
            }
            candTokLists.append(cids)
        }

        // Pre-compute exact total Trie size to route directly to the smallest fitting Multi-Function ANE bucket.
        var estNodes = P
        var estEdges = 0
        if trieBuckets.count > 1 {
            var estEdgeSet = Set<UInt64>()
            estEdgeSet.reserveCapacity(maxBucket.maxEdges)
            var estChildMap: [UInt64: Int] = [:]
            estChildMap.reserveCapacity(maxBucket.maxEdges)
            for cids in candTokLists where !cids.isEmpty {
                var cur = P - 1
                for (j, tid) in cids.enumerated() {
                    let key = (UInt64(UInt32(cur)) << 32) | UInt64(UInt32(bitPattern: tid))
                    if estEdgeSet.insert(key).inserted { estEdges += 1 }
                    if j < cids.count - 1 {
                        if let ex = estChildMap[key] {
                            cur = ex
                        } else {
                            let ns = estNodes
                            estNodes += 1
                            estChildMap[key] = ns
                            cur = ns
                        }
                    }
                }
            }
        }

        // Choose smallest bucket that fits all candidates in 1 pass; otherwise fall back to largest bucket (chunked).
        let bucket: PackedTrieBucket
        if trieBuckets.count == 1 {
            bucket = maxBucket
        } else {
            bucket = trieBuckets.first(where: { estNodes <= $0.seqLen && estEdges <= $0.maxEdges }) ?? maxBucket
        }

        let bSeqLen = bucket.seqLen
        let bMaxEdges = bucket.maxEdges

        // Partition candidates into one or more packed-trie chunks that fit within (bSeqLen nodes, bMaxEdges edges).
        var scores = Array(repeating: -100.0, count: count)
        var startIdx = 0

        predictLock.lock()
        defer { predictLock.unlock() }

        let idsPtr = bucket.idsArray.dataPointer.bindMemory(to: Int32.self, capacity: bSeqLen)
        let posPtr = bucket.posArray.dataPointer.bindMemory(to: Int32.self, capacity: bSeqLen)
        let maskPtr = bucket.attnMaskArray.dataPointer.bindMemory(to: Float16.self, capacity: bSeqLen * bSeqLen)
        let sPosPtr = bucket.scorePosArray.dataPointer.bindMemory(to: Int32.self, capacity: bMaxEdges)
        let tgtPtr = bucket.targetIdsArray.dataPointer.bindMemory(to: Int32.self, capacity: bMaxEdges)
        let negInf = Float16(-10000.0)
        let zero16 = Float16(0.0)

        var edgeMap: [UInt64: Int] = [:]
        var childNodeMap: [UInt64: Int] = [:]
        edgeMap.reserveCapacity(bMaxEdges)
        childNodeMap.reserveCapacity(bMaxEdges)

        while startIdx < count {
            let dirtyLimit = max(P, bucket.prevUsedNodes)
            // Reset prefix slots 0..<P (only clear columns up to dirtyLimit; cols >= dirtyLimit are already negInf)
            for i in 0..<P {
                idsPtr[i] = prefixIDs[i]
                posPtr[i] = Int32(i)
                let rowOff = i * bSeqLen
                for j in 0...i { maskPtr[rowOff + j] = zero16 }
                if i + 1 < dirtyLimit {
                    for j in (i + 1)..<dirtyLimit { maskPtr[rowOff + j] = negInf }
                }
            }

            var usedNodes = P
            var usedEdges = 0
            edgeMap.removeAll(keepingCapacity: true)
            childNodeMap.removeAll(keepingCapacity: true)

            var chunkCandEdges: [(candIdx: Int, edges: [Int])] = []
            chunkCandEdges.reserveCapacity(count - startIdx)
            var endIdx = startIdx

            while endIdx < count {
                let cids = candTokLists[endIdx]
                if cids.isEmpty {
                    scores[endIdx] = -100.0
                    endIdx += 1
                    continue
                }

                // Dry-run check whether adding this candidate exceeds (bSeqLen, bMaxEdges)
                var needNodes = 0
                var needEdges = 0
                var simNode = P - 1
                var simEdgeKeys = Set<UInt64>()
                var simChildKeys = Set<UInt64>()
                var simChildSlot = usedNodes
                for (j, tid) in cids.enumerated() {
                    let key = (UInt64(UInt32(simNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                    if edgeMap[key] == nil && simEdgeKeys.insert(key).inserted {
                        needEdges += 1
                    }
                    if j < cids.count - 1 {
                        if let existing = childNodeMap[key] {
                            simNode = existing
                        } else if simChildKeys.insert(key).inserted {
                            needNodes += 1
                            simNode = simChildSlot
                            simChildSlot += 1
                        }
                    }
                }

                if endIdx > startIdx && (usedNodes + needNodes > bSeqLen || usedEdges + needEdges > bMaxEdges) {
                    break
                }

                // Commit candidate into Trie
                var curNode = P - 1
                var cEdges: [Int] = []
                cEdges.reserveCapacity(cids.count)
                for (j, tid) in cids.enumerated() {
                    let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                    let eIdx: Int
                    if let existingE = edgeMap[key] {
                        eIdx = existingE
                    } else {
                        guard usedEdges < bMaxEdges else { break }
                        eIdx = usedEdges
                        edgeMap[key] = eIdx
                        sPosPtr[eIdx] = Int32(curNode)
                        tgtPtr[eIdx] = tid
                        usedEdges += 1
                    }
                    cEdges.append(eIdx)

                    if j < cids.count - 1 {
                        if let existingSlot = childNodeMap[key] {
                            curNode = existingSlot
                        } else {
                            guard usedNodes < bSeqLen else { break }
                            let newSlot = usedNodes
                            usedNodes += 1
                            idsPtr[newSlot] = tid
                            posPtr[newSlot] = posPtr[curNode] + 1
                            let srcOff = curNode * bSeqLen
                            let dstOff = newSlot * bSeqLen
                            // Copy parent's active columns (0..<newSlot) and clear any stale columns up to dirtyLimit
                            for col in 0..<newSlot {
                                maskPtr[dstOff + col] = maskPtr[srcOff + col]
                            }
                            maskPtr[dstOff + newSlot] = zero16
                            if newSlot + 1 < dirtyLimit {
                                for col in (newSlot + 1)..<dirtyLimit {
                                    maskPtr[dstOff + col] = negInf
                                }
                            }
                            childNodeMap[key] = newSlot
                            curNode = newSlot
                        }
                    }
                }
                chunkCandEdges.append((endIdx, cEdges))
                endIdx += 1
            }

            if !chunkCandEdges.isEmpty {
                // Clean only previously-dirty padding rows `usedNodes..<prevUsedNodes`
                let prevUsed = bucket.prevUsedNodes
                if usedNodes < prevUsed {
                    for slot in usedNodes..<prevUsed {
                        idsPtr[slot] = pad
                        posPtr[slot] = 0
                        let rowOff = slot * bSeqLen
                        maskPtr[rowOff] = zero16
                        for col in 1..<prevUsed { maskPtr[rowOff + col] = negInf }
                    }
                }
                // Ensure ids/pos for remaining pad slots are clean (cheap O(L) linear writes)
                for slot in max(usedNodes, prevUsed)..<bSeqLen {
                    idsPtr[slot] = pad
                    posPtr[slot] = 0
                }
                bucket.prevUsedNodes = usedNodes

                // Pad remaining edge slots
                for e in usedEdges..<bMaxEdges {
                    sPosPtr[e] = 0
                    tgtPtr[e] = 0
                }

                let ok: Bool = autoreleasepool {
                    guard let outProvider = try? bucket.model.prediction(from: bucket.inputProvider),
                          let lpArray = outProvider.featureValue(for: "tok_logp")?.multiArrayValue else {
                        return false
                    }
                    var edgeLPs = Array(repeating: 0.0, count: usedEdges)
                    if lpArray.dataType == .float16 {
                        let ptr = lpArray.dataPointer.bindMemory(to: Float16.self, capacity: bMaxEdges)
                        for e in 0..<usedEdges {
                            let v = Double(ptr[e])
                            if !v.isFinite { return false }
                            edgeLPs[e] = v
                        }
                    } else if lpArray.dataType == .float32 {
                        let ptr = lpArray.dataPointer.bindMemory(to: Float32.self, capacity: bMaxEdges)
                        for e in 0..<usedEdges {
                            let v = Double(ptr[e])
                            if !v.isFinite { return false }
                            edgeLPs[e] = v
                        }
                    } else {
                        for e in 0..<usedEdges {
                            let v = lpArray[e].doubleValue
                            if !v.isFinite { return false }
                            edgeLPs[e] = v
                        }
                    }
                    for item in chunkCandEdges {
                        var sum = 0.0
                        for e in item.edges {
                            sum += edgeLPs[e]
                        }
                        scores[item.candIdx] = sum
                    }
                    return true
                }
                if !ok { return nil }
            }

            startIdx = endIdx
        }

        return scores
    }

    private func scoreCandidatesBatched(context: String, candidates: [String]) -> [Double]? {
        guard let legacyModel, let legacyIdsArray, let legacyMaskArray, let legacyProvider else { return nil }
        let count = min(candidates.count, batchSize)

        let maxCandChars = candidates.prefix(count).map(\.count).max() ?? 1
        let ctxCap = seqLen >= 60 ? 32 : 16
        let maxCtxChars = max(0, min(ctxCap, seqLen - maxCandChars - 4))
        let trimmedCtx = (maxCtxChars > 0 && !context.isEmpty) ? String(context.suffix(maxCtxChars)) : ""
        let prefixText = trimmedCtx.isEmpty ? "\n" : ("\n" + trimmedCtx)

        let bos = tokenizer.bosTokenID
        let pad = tokenizer.eosTokenID
        var encodedRows: [[Int32]] = []
        encodedRows.reserveCapacity(count)
        for row in 0..<count {
            var seq = [bos]
            seq.append(contentsOf: tokenizer.encode(prefixText + candidates[row]))
            if seq.count > seqLen {
                seq = Array(seq.suffix(seqLen))
                seq[0] = bos
            }
            encodedRows.append(seq)
        }

        predictLock.lock()
        defer { predictLock.unlock() }

        let idsPtr = legacyIdsArray.dataPointer.bindMemory(to: Int32.self, capacity: batchSize * seqLen)
        let maskPtr = legacyMaskArray.dataPointer.bindMemory(to: Float32.self, capacity: batchSize * (seqLen - 1))

        for row in 0..<batchSize {
            let rowIDOffset = row * seqLen
            let rowMaskOffset = row * (seqLen - 1)
            if row < count {
                let full = encodedRows[row]
                let validTransitions = max(0, full.count - 1)
                for col in 0..<seqLen {
                    idsPtr[rowIDOffset + col] = (col < full.count) ? full[col] : pad
                }
                for col in 0..<(seqLen - 1) {
                    maskPtr[rowMaskOffset + col] = (col < validTransitions) ? 1.0 : 0.0
                }
            } else {
                idsPtr[rowIDOffset] = bos
                for col in 1..<seqLen {
                    idsPtr[rowIDOffset + col] = pad
                }
                for col in 0..<(seqLen - 1) {
                    maskPtr[rowMaskOffset + col] = 0.0
                }
            }
        }

        return autoreleasepool {
            guard let outProvider = try? legacyModel.prediction(from: legacyProvider),
                  let scoreArray = outProvider.featureValue(for: "scores")?.multiArrayValue else {
                return nil
            }

            var scores: [Double] = []
            scores.reserveCapacity(count)
            for row in 0..<count {
                let val = scoreArray[row].doubleValue
                if !val.isFinite {
                    return nil
                }
                scores.append(val)
            }
            return scores
        }
    }

    private func warmup() {
        if isPackedTrie {
            // Warm up every Multi-Function bucket once at startup so first real keystroke hits hot ANE plans
            for bucket in trieBuckets {
                let idsPtr = bucket.idsArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.seqLen)
                let posPtr = bucket.posArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.seqLen)
                let sPosPtr = bucket.scorePosArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.maxEdges)
                let tgtPtr = bucket.targetIdsArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.maxEdges)
                idsPtr[0] = tokenizer.bosTokenID
                posPtr[0] = 0
                sPosPtr[0] = 0
                tgtPtr[0] = tokenizer.bosTokenID
                autoreleasepool {
                    _ = try? bucket.model.prediction(from: bucket.inputProvider)
                }
            }
        } else {
            _ = scoreCandidates(context: "", candidates: ["测试", "测是"])
        }
    }
    #endif
}
