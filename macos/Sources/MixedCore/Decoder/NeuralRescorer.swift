import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Synchronous Apple Neural Engine (`CPU_AND_NE`) neural language model rescorer for Top-K rescoring.
///
/// Auto-detects the compiled CoreML model's execution mode:
/// - **Packed-Trie mode** (Gemma-3-270M): `input_ids [1, L]`, `position_ids [L]`, `attn_mask [1, 1, L, L]`,
///   `score_pos [K]`, `target_ids [K]` -> `tok_logp [K]`. Shares the context prefix & common candidate sub-prefixes
///   in a single ANE forward pass (~6.5 ms on M1 Pro ANE).
/// - **Batched causal mode** (MiniMind2): `input_ids [B, L]`, `cand_mask [B, L-1]` -> `scores [B]`.
public final class NeuralRescorer: @unchecked Sendable {
    public let batchSize: Int
    public let seqLen: Int
    public let isPackedTrie: Bool
    public let tokenizer: ByteLevelBPETokenizer

    #if canImport(CoreML)
    private let model: MLModel
    private let idsArray: MLMultiArray
    private let maskArray: MLMultiArray?
    private let posArray: MLMultiArray?
    private let attnMaskArray: MLMultiArray?
    private let scorePosArray: MLMultiArray?
    private let targetIdsArray: MLMultiArray?
    private let maxTrieEdges: Int
    private let inputProvider: MLDictionaryFeatureProvider
    private let predictLock = NSLock()
    #endif

    public init?(modelURL: URL, tokenizerURL: URL) {
        #if canImport(CoreML)
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: tokenizerURL.path),
              let tok = ByteLevelBPETokenizer(url: tokenizerURL) else {
            return nil
        }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        guard let loaded = try? MLModel(contentsOf: modelURL, configuration: config) else {
            return nil
        }

        let inputsDesc = loaded.modelDescription.inputDescriptionsByName
        let shape = inputsDesc["input_ids"]?.multiArrayConstraint?.shape
        let hasPackedTrie = (inputsDesc["score_pos"] != nil && inputsDesc["target_ids"] != nil)

        if hasPackedTrie {
            let detectedL = (shape?.count ?? 0) >= 2 ? shape![1].intValue : 128
            let kShape = inputsDesc["score_pos"]?.multiArrayConstraint?.shape
            let detectedK = (kShape?.count ?? 0) >= 1 ? kShape![0].intValue : 48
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

            self.model = loaded
            self.tokenizer = tok
            self.batchSize = 8
            self.seqLen = detectedL
            self.isPackedTrie = true
            self.maxTrieEdges = detectedK
            self.idsArray = idsArr
            self.maskArray = nil
            self.posArray = posArr
            self.attnMaskArray = attnArr
            self.scorePosArray = sPosArr
            self.targetIdsArray = tgtArr
            self.inputProvider = provider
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

            self.model = loaded
            self.tokenizer = tok
            self.batchSize = detectedB
            self.seqLen = detectedL
            self.isPackedTrie = false
            self.maxTrieEdges = 0
            self.idsArray = idsArr
            self.maskArray = maskArr
            self.posArray = nil
            self.attnMaskArray = nil
            self.scorePosArray = nil
            self.targetIdsArray = nil
            self.inputProvider = provider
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
        guard let posArray, let attnMaskArray, let scorePosArray, let targetIdsArray else {
            return nil
        }
        let count = min(candidates.count, batchSize)
        let bos = tokenizer.bosTokenID
        let pad = tokenizer.padTokenID

        // Match training tokenization (`train_pass2_g15.py`): prefix = [BOS] + encode(context)[-48:], cand = encode(cand)
        let maxCtxToks = min(48, seqLen / 2)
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
        let maxCandToks = max(1, min(maxTrieEdges, seqLen - P))
        for i in 0..<count {
            var cids = tokenizer.encode(candidates[i])
            if cids.count > maxCandToks {
                cids = Array(cids.prefix(maxCandToks))
            }
            candTokLists.append(cids)
        }

        // Partition candidates into one or more packed-trie chunks that fit within (seqLen nodes, maxTrieEdges edges).
        // In >99% of IME queries, all 8 candidates fit in a SINGLE ANE pass.
        var scores = Array(repeating: -100.0, count: count)
        var startIdx = 0

        predictLock.lock()
        defer { predictLock.unlock() }

        let idsPtr = idsArray.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
        let posPtr = posArray.dataPointer.bindMemory(to: Int32.self, capacity: seqLen)
        let maskPtr = attnMaskArray.dataPointer.bindMemory(to: Float16.self, capacity: seqLen * seqLen)
        let sPosPtr = scorePosArray.dataPointer.bindMemory(to: Int32.self, capacity: maxTrieEdges)
        let tgtPtr = targetIdsArray.dataPointer.bindMemory(to: Int32.self, capacity: maxTrieEdges)
        let negInf = Float16(-10000.0)
        let zero16 = Float16(0.0)

        while startIdx < count {
            // Reset prefix slots 0..<P
            for i in 0..<P {
                idsPtr[i] = prefixIDs[i]
                posPtr[i] = Int32(i)
                let rowOff = i * seqLen
                for j in 0...i { maskPtr[rowOff + j] = zero16 }
                for j in (i + 1)..<seqLen { maskPtr[rowOff + j] = negInf }
            }

            var usedNodes = P
            var usedEdges = 0
            // Pack (parentSlot << 32) | UInt32(bitPattern: tokID) -> edgeIdx / childSlot
            var edgeMap: [UInt64: Int] = [:]
            var childNodeMap: [UInt64: Int] = [:]
            edgeMap.reserveCapacity(maxTrieEdges)
            childNodeMap.reserveCapacity(maxTrieEdges)

            var chunkCandEdges: [(candIdx: Int, edges: [Int])] = []
            var endIdx = startIdx

            while endIdx < count {
                let cids = candTokLists[endIdx]
                if cids.isEmpty {
                    scores[endIdx] = -100.0
                    endIdx += 1
                    continue
                }

                // Dry-run check whether adding this candidate exceeds (seqLen, maxTrieEdges)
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

                if endIdx > startIdx && (usedNodes + needNodes > seqLen || usedEdges + needEdges > maxTrieEdges) {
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
                        guard usedEdges < maxTrieEdges else { break }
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
                            guard usedNodes < seqLen else { break }
                            let newSlot = usedNodes
                            usedNodes += 1
                            idsPtr[newSlot] = tid
                            posPtr[newSlot] = posPtr[curNode] + 1
                            let srcOff = curNode * seqLen
                            let dstOff = newSlot * seqLen
                            for col in 0..<seqLen {
                                maskPtr[dstOff + col] = maskPtr[srcOff + col]
                            }
                            maskPtr[dstOff + newSlot] = zero16
                            childNodeMap[key] = newSlot
                            curNode = newSlot
                        }
                    }
                }
                chunkCandEdges.append((endIdx, cEdges))
                endIdx += 1
            }

            if !chunkCandEdges.isEmpty {
                // Pad remaining node slots
                for slot in usedNodes..<seqLen {
                    idsPtr[slot] = pad
                    posPtr[slot] = 0
                    let rowOff = slot * seqLen
                    maskPtr[rowOff] = zero16
                    for col in 1..<seqLen { maskPtr[rowOff + col] = negInf }
                }
                // Pad remaining edge slots
                for e in usedEdges..<maxTrieEdges {
                    sPosPtr[e] = 0
                    tgtPtr[e] = 0
                }

                let ok: Bool = autoreleasepool {
                    guard let outProvider = try? model.prediction(from: inputProvider),
                          let lpArray = outProvider.featureValue(for: "tok_logp")?.multiArrayValue else {
                        return false
                    }
                    var edgeLPs = Array(repeating: 0.0, count: usedEdges)
                    for e in 0..<usedEdges {
                        let v = lpArray[e].doubleValue
                        if !v.isFinite { return false }
                        edgeLPs[e] = v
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
        guard let maskArray else { return nil }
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

        let idsPtr = idsArray.dataPointer.bindMemory(to: Int32.self, capacity: batchSize * seqLen)
        let maskPtr = maskArray.dataPointer.bindMemory(to: Float32.self, capacity: batchSize * (seqLen - 1))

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
            guard let outProvider = try? model.prediction(from: inputProvider),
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
        _ = scoreCandidates(context: "", candidates: ["测试", "测是"])
    }
    #endif
}
