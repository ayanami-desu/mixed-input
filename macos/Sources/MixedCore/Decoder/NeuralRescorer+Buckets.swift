import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Mutable KV cache slot abstraction managed by `PrefixKVSlotCoordinator`.
protocol PrefixKVSlot: AnyObject {
    var cachedPrefixIDs: [Int32] { get set }
    var isValid: Bool { get set }
    var readerCount: Int { get set }
    func coversPrefix(_ prefixIDs: [Int32]) -> Bool
}

extension PrefixKVSlot {
    func coversPrefix(_ prefixIDs: [Int32]) -> Bool {
        guard isValid else { return false }
        return PrefixKVSlotCoordinator<Self>.prefix(cachedPrefixIDs, covers: prefixIDs)
    }
}

/// Double-buffered Prefix KV slot manager with split `prefillLock`, `scoreLock`, and nanosecond `slotStateLock`.
///
/// Concurrency invariants:
/// - `bosSlot` is filled once during startup and is strictly read-only thereafter (zero locks to read).
/// - `prefillLock` protects `KVPrefillBucket` input buffers and `prefill.model.prediction(...)`.
/// - `scoreLock` protects `KVScoreBucket` input buffers and `score.model.prediction(...)`.
/// - `slotStateLock` protects ONLY `activeSlot`/`stagingSlot` pointers, slot metadata (`isValid`,
///   `cachedPrefixIDs`, `readerCount`), and in-flight prefill state. CoreML/ANE inference and mask
///   rebuilding are NEVER performed while holding `slotStateLock`.
/// - A writer never overwrites a slot whose `readerCount > 0`.
final class PrefixKVSlotCoordinator<Slot: PrefixKVSlot>: @unchecked Sendable {
    let prefillLock = NSLock()
    let scoreLock = NSLock()
    let slotStateLock = NSCondition()

    let bosSlot: Slot
    private(set) var activeSlot: Slot
    private(set) var stagingSlot: Slot

    private var inFlightPrefillSlot: Slot? = nil
    private var inFlightPrefillPrefixIDs: [Int32]? = nil
    private var waitingForUnpinCount: Int = 0
    private var foregroundPrefillWaiterCount: Int = 0

    init(bosSlot: Slot, activeSlot: Slot, stagingSlot: Slot) {
        self.bosSlot = bosSlot
        self.activeSlot = activeSlot
        self.stagingSlot = stagingSlot
    }

    static func prefix(_ cached: [Int32], covers requested: [Int32]) -> Bool {
        guard !requested.isEmpty, cached.count >= requested.count else { return false }
        for i in 0..<requested.count {
            if cached[i] != requested[i] { return false }
        }
        return true
    }

    var hasForegroundPrefillWaiter: Bool {
        slotStateLock.lock()
        let waiting = foregroundPrefillWaiterCount > 0
        slotStateLock.unlock()
        return waiting
    }

    /// Background prefill into unpinned `stagingSlot` followed by atomic swap into `activeSlot`.
    /// Yields immediately if a foreground prefill waiter is active or if `prefixIDs` is already covered / in-flight.
    @discardableResult
    func prewarm(prefixIDs: [Int32], runPrefill: (Slot) -> Bool) -> Bool {
        guard !prefixIDs.isEmpty else { return false }

        slotStateLock.lock()
        if activeSlot.coversPrefix(prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        if let inFlight = inFlightPrefillPrefixIDs, Self.prefix(inFlight, covers: prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        if foregroundPrefillWaiterCount > 0 {
            slotStateLock.unlock()
            return false
        }
        slotStateLock.unlock()

        prefillLock.lock()
        defer { prefillLock.unlock() }

        slotStateLock.lock()
        if activeSlot.coversPrefix(prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        while stagingSlot.readerCount > 0 {
            waitingForUnpinCount += 1
            slotStateLock.wait()
            waitingForUnpinCount -= 1
        }
        let targetSlot = stagingSlot
        targetSlot.isValid = false
        targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
        inFlightPrefillSlot = targetSlot
        inFlightPrefillPrefixIDs = prefixIDs
        slotStateLock.unlock()

        let ok = runPrefill(targetSlot)

        slotStateLock.lock()
        inFlightPrefillSlot = nil
        inFlightPrefillPrefixIDs = nil
        if ok {
            targetSlot.cachedPrefixIDs = prefixIDs
            targetSlot.isValid = true
            swap(&activeSlot, &stagingSlot)
        } else {
            targetSlot.isValid = false
            targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
        }
        slotStateLock.broadcast()
        slotStateLock.unlock()
        return ok
    }

    /// Acquire and pin a slot covering `prefixIDs` for foreground scoring.
    /// - On `activeSlot` (or idle `stagingSlot`) hit: pins under nanosecond `slotStateLock` with zero `prefillLock` wait.
    /// - On in-flight same-prefix prefill: waits for publication and reuses it without triggering a duplicate prefill.
    /// - On cache miss: acquires `prefillLock`, prefills into unpinned `stagingSlot`, atomically swaps & pins.
    func acquirePinnedSlot(covering prefixIDs: [Int32], runPrefill: (Slot) -> Bool) -> Slot? {
        guard !prefixIDs.isEmpty else { return nil }

        while true {
            slotStateLock.lock()
            if activeSlot.coversPrefix(prefixIDs) {
                let slot = activeSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                let slot = stagingSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if let inFlight = inFlightPrefillPrefixIDs, Self.prefix(inFlight, covers: prefixIDs) {
                foregroundPrefillWaiterCount += 1
                while let currentInFlight = inFlightPrefillPrefixIDs,
                      Self.prefix(currentInFlight, covers: prefixIDs) {
                    slotStateLock.wait()
                }
                foregroundPrefillWaiterCount -= 1
                if activeSlot.coversPrefix(prefixIDs) {
                    let slot = activeSlot
                    slot.readerCount += 1
                    slotStateLock.unlock()
                    return slot
                }
                if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                    let slot = stagingSlot
                    slot.readerCount += 1
                    slotStateLock.unlock()
                    return slot
                }
                slotStateLock.unlock()
                continue
            }

            foregroundPrefillWaiterCount += 1
            slotStateLock.unlock()
            defer {
                slotStateLock.lock()
                foregroundPrefillWaiterCount -= 1
                slotStateLock.unlock()
            }

            prefillLock.lock()
            defer { prefillLock.unlock() }

            slotStateLock.lock()
            if activeSlot.coversPrefix(prefixIDs) {
                let slot = activeSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                let slot = stagingSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            while stagingSlot.readerCount > 0 {
                waitingForUnpinCount += 1
                slotStateLock.wait()
                waitingForUnpinCount -= 1
            }
            let targetSlot = stagingSlot
            targetSlot.isValid = false
            targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
            inFlightPrefillSlot = targetSlot
            inFlightPrefillPrefixIDs = prefixIDs
            slotStateLock.unlock()

            let ok = runPrefill(targetSlot)

            slotStateLock.lock()
            inFlightPrefillSlot = nil
            inFlightPrefillPrefixIDs = nil
            if ok {
                targetSlot.cachedPrefixIDs = prefixIDs
                targetSlot.isValid = true
                swap(&activeSlot, &stagingSlot)
                targetSlot.readerCount += 1
                slotStateLock.broadcast()
                slotStateLock.unlock()
                return targetSlot
            } else {
                targetSlot.isValid = false
                targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
                slotStateLock.broadcast()
                slotStateLock.unlock()
                return nil
            }
        }
    }

    func unpinSlot(_ slot: Slot) {
        slotStateLock.lock()
        if slot.readerCount > 0 {
            slot.readerCount -= 1
        }
        if slot.readerCount == 0 && waitingForUnpinCount > 0 {
            slotStateLock.broadcast()
        }
        slotStateLock.unlock()
    }
}

#if canImport(CoreML)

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
            let maskPtr = maskArr.dataPointer.bindMemory(to: Float16.self, capacity: cap * cap)
            let negInf = Float16(-10000.0)
            let zero16 = Float16(0.0)
            for row in 0..<cap {
                let off = row * cap
                maskPtr[off] = zero16
                for col in 1..<cap { maskPtr[off + col] = negInf }
            }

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
            let maskPtr = maskArr.dataPointer.bindMemory(to: Float16.self, capacity: tLen * totalCols)
            let negInf = Float16(-10000.0)
            let zero16 = Float16(0.0)
            for row in 0..<tLen {
                let off = row * totalCols
                maskPtr[off] = zero16
                for col in 1..<totalCols { maskPtr[off + col] = negInf }
            }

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
            memset(kh.dataPointer, 0, kh.count * 2)
            memset(vh.dataPointer, 0, vh.count * 2)
            memset(ph.dataPointer, 0, ph.count * 2)
            memset(plse.dataPointer, 0, plse.count * 2)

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
        let lseStride = lseArray.strides.first?.intValue ?? 1
        if lseArray.dataType == .float16 {
            let ptr = lseArray.dataPointer.bindMemory(to: Float16.self, capacity: max(1, usedEdges * lseStride))
            for e in 0..<usedEdges {
                let lse = Double(ptr[e * lseStride])
                if !lse.isFinite { return false }
                outLPs[e] = logitsScratch[e] - lse
            }
        } else if lseArray.dataType == .float32 {
            let ptr = lseArray.dataPointer.bindMemory(to: Float32.self, capacity: max(1, usedEdges * lseStride))
            for e in 0..<usedEdges {
                let lse = Double(ptr[e * lseStride])
                if !lse.isFinite { return false }
                outLPs[e] = logitsScratch[e] - lse
            }
        } else {
            for e in 0..<usedEdges {
                let lse = lseArray[e].doubleValue
                if !lse.isFinite { return false }
                outLPs[e] = logitsScratch[e] - lse
            }
        }
        return true
    }
}
#endif
