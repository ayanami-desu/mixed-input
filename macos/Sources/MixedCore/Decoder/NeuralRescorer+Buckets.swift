import Foundation
#if canImport(CoreML)
import CoreML

extension NeuralRescorer {
    final class KVPrefillBucket {
        let name: String
        let model: MLModel
        let cap: Int
        let hiddenDim: Int
        let nLayers: Int
        let nKVHeads: Int
        let headDim: Int
        let embedsArray: MLMultiArray
        let posArray: MLMultiArray
        let attnMaskArray: MLMultiArray
        let inputProvider: MLDictionaryFeatureProvider
        var nodeTokenIDs: [Int32]
        var prevUsedNodes: Int = 0

        init?(name: String, model: MLModel, expectedDim: Int) {
            let inDesc = model.modelDescription.inputDescriptionsByName
            let outDesc = model.modelDescription.outputDescriptionsByName
            guard let embShape = inDesc["inputs_embeds"]?.multiArrayConstraint?.shape,
                  embShape.count >= 3,
                  let kShape = outDesc["k_hist"]?.multiArrayConstraint?.shape,
                  kShape.count == 4,
                  outDesc["v_hist"] != nil,
                  outDesc["prefix_h"] != nil,
                  outDesc["prefix_lse"] != nil else {
                return nil
            }
            let cap = embShape[1].intValue
            let dim = embShape[2].intValue
            let nl = kShape[0].intValue
            let nkv = kShape[1].intValue
            let kCap = kShape[2].intValue
            let hd = kShape[3].intValue
            guard cap >= 32, cap == kCap, dim == expectedDim, nl > 0, nkv > 0, hd > 0 else { return nil }

            guard let embArr = try? MLMultiArray(shape: [1, NSNumber(value: cap), NSNumber(value: dim)], dataType: .float16),
                  let posArr = try? MLMultiArray(shape: [NSNumber(value: cap)], dataType: .int32),
                  let maskArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: cap), NSNumber(value: cap)], dataType: .float16),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "inputs_embeds": MLFeatureValue(multiArray: embArr),
                      "position_ids": MLFeatureValue(multiArray: posArr),
                      "attn_mask": MLFeatureValue(multiArray: maskArr),
                  ]) else {
                return nil
            }
            let maskElems = cap * cap
            let maskOK: Bool = maskArr.withUnsafeMutableBytes { rawBuf, _ in
                guard let base = rawBuf.baseAddress,
                      rawBuf.count >= maskElems * MemoryLayout<Float16>.stride else {
                    return false
                }
                let maskPtr = base.bindMemory(to: Float16.self, capacity: maskElems)
                let negInf = Float16(-10000.0)
                let zero16 = Float16(0.0)
                for row in 0..<cap {
                    let off = row * cap
                    maskPtr[off] = zero16
                    for col in 1..<cap { maskPtr[off + col] = negInf }
                }
                return true
            }
            guard maskOK else { return nil }

            self.name = name
            self.model = model
            self.cap = cap
            self.hiddenDim = dim
            self.nLayers = nl
            self.nKVHeads = nkv
            self.headDim = hd
            self.embedsArray = embArr
            self.posArray = posArr
            self.attnMaskArray = maskArr
            self.inputProvider = provider
            self.nodeTokenIDs = Array(repeating: 0, count: cap)
        }
    }

    final class KVScoreBucket {
        let name: String
        let model: MLModel
        let trieLen: Int
        let cap: Int
        let maxEdges: Int
        let hiddenDim: Int
        let embedsArray: MLMultiArray
        let posArray: MLMultiArray
        let attnMaskArray: MLMultiArray
        let scorePosArray: MLMultiArray
        var nodeTokenIDs: [Int32]
        var targetTokenIDs: [Int32]
        var edgeLogitsScratch: [Double]
        var prevUsedNodes: Int = 0

        init?(name: String, model: MLModel, expectedDim: Int, expectedCap: Int, expectedNL: Int, expectedNKV: Int, expectedHD: Int) {
            let inDesc = model.modelDescription.inputDescriptionsByName
            let outDesc = model.modelDescription.outputDescriptionsByName
            guard let embShape = inDesc["inputs_embeds"]?.multiArrayConstraint?.shape,
                  embShape.count >= 3,
                  let kShape = inDesc["score_pos"]?.multiArrayConstraint?.shape,
                  kShape.count >= 1,
                  let khShape = inDesc["k_hist"]?.multiArrayConstraint?.shape,
                  khShape.count == 4,
                  inDesc["v_hist"] != nil,
                  outDesc["h_sel"] != nil,
                  outDesc["total_lse"] != nil else {
                return nil
            }
            let tLen = embShape[1].intValue
            let dim = embShape[2].intValue
            let maxE = kShape[0].intValue
            guard tLen >= 16, maxE >= 16, dim == expectedDim,
                  khShape[0].intValue == expectedNL,
                  khShape[1].intValue == expectedNKV,
                  khShape[2].intValue == expectedCap,
                  khShape[3].intValue == expectedHD else {
                return nil
            }

            guard let embArr = try? MLMultiArray(shape: [1, NSNumber(value: tLen), NSNumber(value: dim)], dataType: .float16),
                  let posArr = try? MLMultiArray(shape: [NSNumber(value: tLen)], dataType: .int32),
                  let maskArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: tLen), NSNumber(value: expectedCap + tLen)], dataType: .float16),
                  let sPosArr = try? MLMultiArray(shape: [NSNumber(value: maxE)], dataType: .int32) else {
                return nil
            }

            let totalCols = expectedCap + tLen
            let maskElems = tLen * totalCols
            let maskOK: Bool = maskArr.withUnsafeMutableBytes { rawBuf, _ in
                guard let base = rawBuf.baseAddress,
                      rawBuf.count >= maskElems * MemoryLayout<Float16>.stride else {
                    return false
                }
                let maskPtr = base.bindMemory(to: Float16.self, capacity: maskElems)
                let negInf = Float16(-10000.0)
                let zero16 = Float16(0.0)
                for row in 0..<tLen {
                    let off = row * totalCols
                    maskPtr[off] = zero16
                    for col in 1..<totalCols { maskPtr[off + col] = negInf }
                }
                return true
            }
            guard maskOK else { return nil }

            self.name = name
            self.model = model
            self.trieLen = tLen
            self.cap = expectedCap
            self.maxEdges = maxE
            self.hiddenDim = dim
            self.embedsArray = embArr
            self.posArray = posArr
            self.attnMaskArray = maskArr
            self.scorePosArray = sPosArr
            self.nodeTokenIDs = Array(repeating: 0, count: tLen)
            self.targetTokenIDs = Array(repeating: 0, count: maxE)
            self.edgeLogitsScratch = Array(repeating: 0.0, count: maxE)
        }
    }

    final class KVCacheSlot: PrefixKVSlot, @unchecked Sendable {
        let kHist: MLMultiArray
        let vHist: MLMultiArray
        let prefixH: MLMultiArray
        let prefixLSE: MLMultiArray
        let prefillOptions: MLPredictionOptions
        let scoreProvider: MLDictionaryFeatureProvider
        var cachedPrefixIDs: [Int32] = []
        var isValid: Bool = false
        var readerCount: Int = 0

        init?(prefill: KVPrefillBucket, score: KVScoreBucket) {
            guard let kh = try? MLMultiArray(shape: [NSNumber(value: prefill.nLayers), NSNumber(value: prefill.nKVHeads), NSNumber(value: prefill.cap), NSNumber(value: prefill.headDim)], dataType: .float16),
                  let vh = try? MLMultiArray(shape: [NSNumber(value: prefill.nLayers), NSNumber(value: prefill.nKVHeads), NSNumber(value: prefill.cap), NSNumber(value: prefill.headDim)], dataType: .float16),
                  let ph = try? MLMultiArray(shape: [NSNumber(value: prefill.cap), NSNumber(value: prefill.hiddenDim)], dataType: .float16),
                  let plse = try? MLMultiArray(shape: [NSNumber(value: prefill.cap)], dataType: .float16),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "inputs_embeds": MLFeatureValue(multiArray: score.embedsArray),
                      "position_ids": MLFeatureValue(multiArray: score.posArray),
                      "attn_mask": MLFeatureValue(multiArray: score.attnMaskArray),
                      "score_pos": MLFeatureValue(multiArray: score.scorePosArray),
                      "k_hist": MLFeatureValue(multiArray: kh),
                      "v_hist": MLFeatureValue(multiArray: vh),
                  ]) else {
                return nil
            }
            for arr in [kh, vh, ph, plse] {
                arr.withUnsafeMutableBytes { rawBuf, _ in
                    _ = rawBuf.initializeMemory(as: UInt8.self, repeating: 0)
                }
            }

            let opts = MLPredictionOptions()
            opts.outputBackings = [
                "k_hist": kh,
                "v_hist": vh,
                "prefix_h": ph,
                "prefix_lse": plse,
            ]
            self.kHist = kh
            self.vHist = vh
            self.prefixH = ph
            self.prefixLSE = plse
            self.prefillOptions = opts
            self.scoreProvider = provider
        }

        func coversPrefix(_ prefixIDs: [Int32]) -> Bool {
            guard isValid, !prefixIDs.isEmpty, cachedPrefixIDs.count >= prefixIDs.count else { return false }
            for i in 0..<prefixIDs.count {
                if cachedPrefixIDs[i] != prefixIDs[i] { return false }
            }
            return true
        }
    }

    final class KVRescorerPair: @unchecked Sendable {
        let prefill: KVPrefillBucket
        let score: KVScoreBucket
        let slotCoordinator: PrefixKVSlotCoordinator<KVCacheSlot>
        var bosSlot: KVCacheSlot { slotCoordinator.bosSlot }
        var activeSlot: KVCacheSlot { slotCoordinator.activeSlot }
        var stagingSlot: KVCacheSlot { slotCoordinator.stagingSlot }

        init?(prefill: KVPrefillBucket, score: KVScoreBucket) {
            guard let bos = KVCacheSlot(prefill: prefill, score: score),
                  let active = KVCacheSlot(prefill: prefill, score: score),
                  let staging = KVCacheSlot(prefill: prefill, score: score) else {
                return nil
            }
            self.prefill = prefill
            self.score = score
            self.slotCoordinator = PrefixKVSlotCoordinator(
                bosSlot: bos,
                activeSlot: active,
                stagingSlot: staging
            )
        }
    }

    /// Compute edge log-probabilities `edgeLogitsScratch[e] - total_lse[e]` for `usedEdges` scored edges.
    static func extractEdgeLogProbs(
        lseArray: MLMultiArray,
        logitsScratch: [Double],
        usedEdges: Int,
        into outLPs: inout [Double]
    ) -> Bool {
        guard usedEdges > 0 else { return true }
        let lseStride = lseArray.strides.first?.intValue ?? 1
        guard lseStride >= 0 else { return false }
        let capacity = (usedEdges - 1) * lseStride + 1
        if lseArray.dataType == .float16 {
            let requiredBytes = capacity * MemoryLayout<Float16>.stride
            return lseArray.withUnsafeBytes { rawBuf -> Bool in
                guard let base = rawBuf.baseAddress, rawBuf.count >= requiredBytes else { return false }
                let ptr = base.bindMemory(to: Float16.self, capacity: capacity)
                for e in 0..<usedEdges {
                    let lse = Double(ptr[e * lseStride])
                    if !lse.isFinite { return false }
                    outLPs[e] = logitsScratch[e] - lse
                }
                return true
            }
        } else if lseArray.dataType == .float32 {
            let requiredBytes = capacity * MemoryLayout<Float32>.stride
            return lseArray.withUnsafeBytes { rawBuf -> Bool in
                guard let base = rawBuf.baseAddress, rawBuf.count >= requiredBytes else { return false }
                let ptr = base.bindMemory(to: Float32.self, capacity: capacity)
                for e in 0..<usedEdges {
                    let lse = Double(ptr[e * lseStride])
                    if !lse.isFinite { return false }
                    outLPs[e] = logitsScratch[e] - lse
                }
                return true
            }
        } else {
            for e in 0..<usedEdges {
                let lse = lseArray[e].doubleValue
                if !lse.isFinite { return false }
                outLPs[e] = logitsScratch[e] - lse
            }
            return true
        }
    }
}
#endif
