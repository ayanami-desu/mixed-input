import Foundation
#if canImport(CoreML)
import CoreML
#endif

// MARK: - Neural Decoder ANE Forward + Bigram-Coupled Beam Search

extension NeuralEngine {
    @inline(__always)
    static func logAddExp(_ a: Double, _ b: Double) -> Double {
        let m = max(a, b)
        return m + log(exp(a - m) + exp(b - m))
    }

    @inline(__always)
    static func isSpaceConnector(_ b: UInt8) -> Bool {
        b == UInt8(ascii: "-") || b == UInt8(ascii: "_") || b == UInt8(ascii: ".") || b == UInt8(ascii: ":")
    }

    /// Route strictly by key count into the smallest loaded bucket whose `maxKeys >= keyCount`
    /// (`<=5 -> f_32`, `<=32 -> f_64`, `<=64 -> f_128`).
    @inline(__always)
    static func selectDecoderBucketIndex(forKeyCount keyCount: Int, bucketMaxKeys: [Int]) -> Int {
        for (idx, cap) in bucketMaxKeys.enumerated() where keyCount <= cap {
            return idx
        }
        return max(0, bucketMaxKeys.count - 1)
    }

    #if canImport(CoreML)
    @inline(__always)
    func selectDecoderBucket(forKeyCount keyCount: Int) -> DecoderBucket {
        for bucket in loadedDecoderBuckets where keyCount <= bucket.maxKeys {
            return bucket
        }
        return loadedDecoderBuckets[loadedDecoderBuckets.count - 1]
    }

    /// Copy active `[0..<rows, 0..<cols]` slice from a 3D CoreML `[1, K, C]` MLMultiArray into a dense
    /// `[Float32]` buffer respecting `arr.strides` (handles ANE 64-byte row padding safely).
    static func copyActiveFloat32Tensor(
        _ arr: MLMultiArray,
        rows: Int,
        cols: Int
    ) -> [Float32]? {
        let strides = arr.strides
        guard strides.count >= 3, rows >= 0, cols > 0 else { return nil }
        if rows == 0 { return [] }
        let s1 = strides[1].intValue
        let s2 = strides[2].intValue
        let capacity = (rows - 1) * s1 + (cols - 1) * s2 + 1
        guard capacity > 0 else { return nil }

        switch arr.dataType {
        case .float32:
            return copyActiveDense(ptr: arr.dataPointer.bindMemory(to: Float32.self, capacity: capacity), rows: rows, cols: cols, s1: s1, s2: s2, zero: 0)
        case .float16:
            let ptr = arr.dataPointer.bindMemory(to: Float16.self, capacity: capacity)
            var out = Array(repeating: Float32(0), count: rows * cols)
            for t in 0..<rows {
                let srcRow = t * s1, dstRow = t * cols
                for c in 0..<cols { out[dstRow + c] = Float32(ptr[srcRow + c * s2]) }
            }
            return out
        default:
            return nil
        }
    }

    @inline(__always)
    private static func copyActiveDense<T>(
        ptr: UnsafePointer<T>,
        rows: Int,
        cols: Int,
        s1: Int,
        s2: Int,
        zero: T
    ) -> [T] {
        if s2 == 1 && s1 == cols {
            return Array(UnsafeBufferPointer(start: ptr, count: rows * cols))
        }
        var out = Array(repeating: zero, count: rows * cols)
        out.withUnsafeMutableBufferPointer { dst in
            guard let dstBase = dst.baseAddress else { return }
            if s2 == 1 {
                for t in 0..<rows {
                    dstBase.advanced(by: t * cols).update(from: ptr.advanced(by: t * s1), count: cols)
                }
            } else {
                for t in 0..<rows {
                    let srcRow = t * s1, dstRow = t * cols
                    for c in 0..<cols { dstBase[dstRow + c] = ptr[srcRow + c * s2] }
                }
            }
        }
        return out
    }

    /// Copy active `[0..<rows, 0..<cols]` slice from a 3D CoreML `[1, K, C]` Float16 MLMultiArray into a dense
    /// `[Float16]` buffer respecting `arr.strides` (handles ANE 64-byte row padding safely).
    static func copyActiveFloat16Tensor(
        _ arr: MLMultiArray,
        rows: Int,
        cols: Int
    ) -> [Float16]? {
        let strides = arr.strides
        guard arr.dataType == .float16, strides.count >= 3, rows >= 0, cols > 0 else { return nil }
        if rows == 0 { return [] }
        let s1 = strides[1].intValue
        let s2 = strides[2].intValue
        let capacity = (rows - 1) * s1 + (cols - 1) * s2 + 1
        guard capacity > 0 else { return nil }
        return copyActiveDense(ptr: arr.dataPointer.bindMemory(to: Float16.self, capacity: capacity), rows: rows, cols: cols, s1: s1, s2: s2, zero: 0)
    }

    /// Validated zero-copy strided view over a 3D CoreML `[1, K, C]` `cn_delta` `MLMultiArray`.
    ///
    /// Retains the CoreML output `MLFeatureProvider` (`owner`) so the backing `IOSurface` stays alive
    /// after `predictLock` is released, and reads active `(t, tid)` elements at `t * stride1 + tid * stride2`
    /// inside `array.withUnsafeBytes` without allocating or copying the full `L * vocabSize` tensor.
    struct StridedCnDeltaView: @unchecked Sendable {
        let array: MLMultiArray
        let owner: (any MLFeatureProvider)?
        let rows: Int
        let cols: Int
        let stride1: Int
        let stride2: Int
        let isFloat16: Bool
        let requiredElements: Int
        let requiredBytes: Int

        init?(
            array: MLMultiArray,
            owner: (any MLFeatureProvider)? = nil,
            rows: Int,
            cols: Int
        ) {
            let shape = array.shape
            let strides = array.strides
            guard shape.count == 3,
                  strides.count == 3,
                  rows > 0,
                  cols > 0,
                  shape[0].intValue >= 1,
                  shape[1].intValue >= rows,
                  shape[2].intValue >= cols else {
                return nil
            }

            let isFP16: Bool
            let elemSize: Int
            switch array.dataType {
            case .float16:
                isFP16 = true
                elemSize = MemoryLayout<Float16>.stride
            case .float32:
                isFP16 = false
                elemSize = MemoryLayout<Float32>.stride
            default:
                return nil
            }

            let s1 = strides[1].intValue
            let s2 = strides[2].intValue
            guard s1 >= 0, s2 > 0 else { return nil }

            let (rowSpan, rowOverflow) = (rows - 1).multipliedReportingOverflow(by: s1)
            let (colSpan, colOverflow) = (cols - 1).multipliedReportingOverflow(by: s2)
            let (maxIndex, sumOverflow) = rowSpan.addingReportingOverflow(colSpan)
            let (reqElems, incOverflow) = maxIndex.addingReportingOverflow(1)
            let (reqBytes, byteOverflow) = reqElems.multipliedReportingOverflow(by: elemSize)
            guard !rowOverflow,
                  !colOverflow,
                  !sumOverflow,
                  !incOverflow,
                  !byteOverflow,
                  reqElems > 0,
                  reqBytes > 0 else {
                return nil
            }

            self.array = array
            self.owner = owner
            self.rows = rows
            self.cols = cols
            self.stride1 = s1
            self.stride2 = s2
            self.isFloat16 = isFP16
            self.requiredElements = reqElems
            self.requiredBytes = reqBytes
        }

        /// Locks the backing `MLMultiArray` buffer for read access and invokes `body` with a
        /// zero-copy `(t, tid) -> Double` reader. Returns `nil` if the backing buffer is smaller
        /// than `requiredBytes`.
        func withUnsafeReader<R>(_ body: ((Int, Int) -> Double) throws -> R) rethrows -> R? {
            try withExtendedLifetime(owner) {
                try array.withUnsafeBytes { rawBuf -> R? in
                    guard let base = rawBuf.baseAddress, rawBuf.count >= requiredBytes else {
                        return nil
                    }
                    let s1 = stride1
                    let s2 = stride2
                    if isFloat16 {
                        let ptr = base.bindMemory(to: Float16.self, capacity: requiredElements)
                        return try body { t, tid in
                            Double(ptr[t * s1 + tid * s2])
                        }
                    } else {
                        let ptr = base.bindMemory(to: Float32.self, capacity: requiredElements)
                        return try body { t, tid in
                            Double(ptr[t * s1 + tid * s2])
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private static func insertDescendingTopK<Item>(
        _ item: Item,
        into list: inout [Item],
        limit: Int,
        score: (Item) -> Double
    ) {
        let sc = score(item)
        var idx: Int
        if list.count < limit {
            list.append(item)
            idx = list.count - 1
        } else if sc > score(list[limit - 1]) {
            list[limit - 1] = item
            idx = limit - 1
        } else {
            return
        }
        while idx > 0 && score(list[idx]) > score(list[idx - 1]) {
            list.swapAt(idx, idx - 1)
            idx -= 1
        }
    }

    func runDecoderAndFSAWithLattice(
        rawCode: String,
        context: String,
        beamSize: Int,
        timings: UnsafeMutablePointer<DecodeStageTimings>? = nil
    ) -> (candidates: [FsaCandidate], lattice: DecoderLattice?) {
        let tAne0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let rawChars = Array(rawCode.prefix(Self.maxKeys))
        let L = rawChars.count
        guard L > 0 else { return ([], nil) }
        let bucket = selectDecoderBucket(forKeyCount: L)
        let maxCtx = bucket.maxCtx
        let maxKeys = bucket.maxKeys
        let encLen = bucket.encLen
        let ctxChars = Array(context.suffix(maxCtx))
        let ctxPad = maxCtx - ctxChars.count

        predictLock.lock()

        let encPtr = bucket.encIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: encLen)
        let shPtr = bucket.shiftIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: encLen)
        let pbPtr = bucket.padBiasArray.dataPointer.bindMemory(to: Float32.self, capacity: encLen)

        for i in 0..<maxCtx {
            if i < ctxPad {
                encPtr[i] = Self.padID
                pbPtr[i] = -10000.0
            } else {
                let ch = ctxChars[i - ctxPad]
                encPtr[i] = tokToID[ch] ?? Self.unkID
                pbPtr[i] = 0.0
            }
            shPtr[i] = 0
        }
        encPtr[maxCtx] = Self.sepID
        shPtr[maxCtx] = 0
        pbPtr[maxCtx] = 0.0

        var lowerBytes = [UInt8]()
        lowerBytes.reserveCapacity(L)
        var shiftFlags = [Bool]()
        shiftFlags.reserveCapacity(L)
        for i in 0..<maxKeys {
            let slot = maxCtx + 1 + i
            if i < L {
                let ch = rawChars[i]
                let isUpper = ch.isASCII && ch.isUppercase
                let lowCh = isUpper ? Character(ch.lowercased()) : ch
                encPtr[slot] = tokToID[lowCh] ?? Self.unkID
                shPtr[slot] = isUpper ? 1 : 0
                pbPtr[slot] = 0.0
                lowerBytes.append(lowCh.asciiValue ?? UInt8(ascii: "?"))
                shiftFlags.append(isUpper)
            } else {
                encPtr[slot] = Self.padID
                shPtr[slot] = 0
                pbPtr[slot] = -10000.0
            }
        }

        let predicted: (modeBuf: [Float32], spaceBuf: [Float32], out: any MLFeatureProvider, cnArr: MLMultiArray)? = autoreleasepool {
            guard let out = try? bucket.model.prediction(from: bucket.inputProvider),
                  let modeArr = out.featureValue(for: "mode_logp")?.multiArrayValue,
                  let spaceArr = out.featureValue(for: "space_logp")?.multiArrayValue,
                  let cnArr = out.featureValue(for: "cn_delta")?.multiArrayValue,
                  let modeBuf = Self.copyActiveFloat32Tensor(modeArr, rows: L, cols: 6),
                  let spaceBuf = Self.copyActiveFloat32Tensor(spaceArr, rows: L, cols: 2) else {
                return nil
            }
            return (modeBuf, spaceBuf, out, cnArr)
        }
        predictLock.unlock()
        if let timings {
            timings.pointee.stage1AneNs = DispatchTime.now().uptimeNanoseconds &- tAne0
        }

        guard let predicted,
              let cnView = StridedCnDeltaView(array: predicted.cnArr, owner: predicted.out, rows: L, cols: vocabSize) else {
            return ([], nil)
        }
        let modeBuf = predicted.modeBuf
        let spaceBuf = predicted.spaceBuf

        let tBeam0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let decoded: [FsaCandidate]? = autoreleasepool {
            cnView.withUnsafeReader { cnDelta in
                fsaBeamDecode(
                    lowerBytes: lowerBytes,
                    shiftFlags: shiftFlags,
                    modeBuf: modeBuf,
                    spaceBuf: spaceBuf,
                    cnDelta: cnDelta,
                    beamSize: beamSize
                )
            }
        }
        if let timings {
            timings.pointee.stage1BeamNs = DispatchTime.now().uptimeNanoseconds &- tBeam0
            timings.pointee.dpNs = timings.pointee.stage1AneNs &+ timings.pointee.stage1BeamNs
        }
        guard let out = decoded else { return ([], nil) }
        let lattice = DecoderLattice(
            lowerBytes: lowerBytes,
            modeBuf: modeBuf,
            spaceBuf: spaceBuf,
            cnDeltaView: cnView,
            vocabSize: vocabSize,
            tokToID: tokToID,
            idToFirstScalar: idToFirstScalar,
            spToIDsByKey: spToIDsByKey,
            initToIDs: initToIDs,
            softNeighborsByKey: softNeighborsByKey,
            decoderLexicon: decoderLexicon,
            defaultBgLP: defaultBgLP,
            usesConditionalEnSpaceHead: usesConditionalEnSpaceHead
        )
        return (out, lattice)
    }

    private func fsaBeamDecode(
        lowerBytes: [UInt8],
        shiftFlags: [Bool],
        modeBuf: [Float32],
        spaceBuf: [Float32],
        cnDelta: (Int, Int) -> Double,
        beamSize: Int
    ) -> [FsaCandidate] {
        let L = lowerBytes.count
        let perSylTopK = (L <= 2) ? 16 : (L <= 4 ? 8 : 6)
        let lexBgWeight = 0.18
        let lexPhWeight = 0.45
        let tailJianpinPenalty = -0.45

        var beams: [BeamHyp] = [
            BeamHyp(
                score: 0.0, text: "", inCnCont: false, pendingInit: 0,
                lastCjkID: 0, tailCjk: TailScalars(), hasEn: false, nSwitches: 0,
                nSpaces: 0, lexScore: 0.0, lastScript: 0, nEdits: 0
            )
        ]
        var editBeams: [BeamHyp] = []
        let enableSubEditBeam = self.enableSubEditBeam && (L >= 4)
        let editBeamSize = 6

        // Reusable per-step cache of top-K CN candidates keyed by `(pendingInit << 8) | bCh`.
        // All ~20 beams at step `t` typically share 1-2 spKeys, avoiding 20x redundant sorting!
        var stepCnCache: [UInt16: [(Int, Double)]] = [:]
        stepCnCache.reserveCapacity(8)
        var stepSoftCache: [UInt16: [(tid: Int, deltaLP: Double, rank: Int, geoPenalty: Double, priorScore: Double)]] = [:]
        stepSoftCache.reserveCapacity(8)

        struct BeamKey: Hashable {
            let text: String
            let inCnCont: Bool
            let pendingInit: UInt8
        }
        var nextBeams: [BeamHyp] = []
        nextBeams.reserveCapacity(beamSize * 8)
        var nextEditBeams: [BeamHyp] = []
        nextEditBeams.reserveCapacity(editBeamSize * 8)
        var bestMap: [BeamKey: BeamHyp] = [:]
        bestMap.reserveCapacity(beamSize * 6)
        var bestEditMap: [BeamKey: BeamHyp] = [:]
        bestEditMap.reserveCapacity(editBeamSize * 6)
        var selected: [BeamHyp] = []
        selected.reserveCapacity(beamSize)
        var selectedEdits: [BeamHyp] = []
        selectedEdits.reserveCapacity(editBeamSize)

        for t in 0..<L {
            let bCh = lowerBytes[t]
            let isLast = (t == L - 1)
            let isAlpha = (bCh >= UInt8(ascii: "a") && bCh <= UInt8(ascii: "z"))
            let mBase = t * 6
            let sBase = t * 2

            let mCnCont = Double(modeBuf[mBase + Self.modeCnCont])
            let mCnEmit = Double(modeBuf[mBase + Self.modeCnEmit])
            let mEnLower = Double(modeBuf[mBase + Self.modeEnLower])
            let mEnUpper = Double(modeBuf[mBase + Self.modeEnUpper])
            let mCnPunct = Double(modeBuf[mBase + Self.modeCnPunct])
            let mSkip = Double(modeBuf[mBase + Self.modeSkip])

            let spOptions: [(Int, Double)]
            if t == 0 {
                spOptions = [(0, 0.0)]
            } else {
                let sp0 = Double(spaceBuf[sBase])
                let sp1 = Double(spaceBuf[sBase + 1])
                if abs(sp0 - sp1) < 2.5 {
                    spOptions = [(0, sp0), (1, sp1)]
                } else if sp0 >= sp1 {
                    spOptions = [(0, sp0)]
                } else {
                    spOptions = [(1, sp1)]
                }
            }

            stepCnCache.removeAll(keepingCapacity: true)
            stepSoftCache.removeAll(keepingCapacity: true)
            nextBeams.removeAll(keepingCapacity: true)
            nextEditBeams.removeAll(keepingCapacity: true)

            @inline(__always)
            func cachedExactCn(for key: UInt16) -> [(Int, Double)] {
                if let cached = stepCnCache[key] { return cached }
                var built: [(Int, Double)] = []
                built.reserveCapacity(perSylTopK + 3)
                if let exactIDs = spToIDsByKey[key], !exactIDs.isEmpty {
                    for tid in exactIDs {
                        Self.insertDescendingTopK((tid, cnDelta(t, tid)), into: &built, limit: perSylTopK, score: \.1)
                    }
                }
                if built.isEmpty {
                    var seen = Set(built.map(\.0))
                    var softTop: [(Int, Double)] = []
                    softTop.reserveCapacity(3)
                    if let nbs = softNeighborsByKey[key] {
                        for nb in nbs {
                            if let nbIDs = spToIDsByKey[nb.nbKey] {
                                for tid in nbIDs where seen.insert(tid).inserted {
                                    Self.insertDescendingTopK((tid, cnDelta(t, tid) + nb.geoPenalty), into: &softTop, limit: 3, score: \.1)
                                }
                            }
                        }
                    }
                    built.append(contentsOf: softTop)
                }
                stepCnCache[key] = built
                return built
            }

            @inline(__always)
            func cachedSoftNeighbors(for key: UInt16) -> [(tid: Int, deltaLP: Double, rank: Int, geoPenalty: Double, priorScore: Double)] {
                if let cached = stepSoftCache[key] { return cached }
                var top: [(tid: Int, deltaLP: Double, rank: Int, geoPenalty: Double, priorScore: Double)] = []
                let maxSoft = 6
                top.reserveCapacity(maxSoft)
                if let nbs = softNeighborsByKey[key] {
                    var seen = Set<Int>()
                    if let exactIDs = spToIDsByKey[key] {
                        for tid in exactIDs { seen.insert(tid) }
                    }
                    for nb in nbs {
                        guard let nbIDs = spToIDsByKey[nb.nbKey] else { continue }
                        let scanN = min(nbIDs.count, 20)
                        for rank in 0..<scanN {
                            let tid = nbIDs[rank]
                            guard seen.insert(tid).inserted else { continue }
                            let dLP = cnDelta(t, tid)
                            // Typo-trained decoder puts strong cn_delta near 0 on mistyped syllables;
                            // prune deeply negative non-typo neighbors immediately for near-zero clean overhead.
                            guard dLP > -6.5 else { continue }
                            let prior = 0.85 * dLP - 0.10 * log1p(Double(rank)) + 0.30 * nb.geoPenalty
                            Self.insertDescendingTopK((tid, dLP, rank, nb.geoPenalty, prior), into: &top, limit: maxSoft, score: \.priorScore)
                        }
                    }
                }
                stepSoftCache[key] = top
                return top
            }

            // Expand isolated `nEdits == 1` sub-beam using ONLY exact transitions (never a 2nd edit)
            if enableSubEditBeam && !editBeams.isEmpty {
                for eb in editBeams {
                    if eb.inCnCont {
                        let key: UInt16 = (UInt16(eb.pendingInit) << 8) | UInt16(bCh)
                        let candCjk = cachedExactCn(for: key)
                        let emitBase = eb.score + mCnEmit
                        for (tid, deltaLP) in candCjk {
                            let hanzi = idToTok[tid]
                            var newTail = eb.tailCjk
                            let sc = idToFirstScalar[tid]
                            if sc != 0 { newTail.append(sc) }
                            let bgS = eb.lastCjkID > 0 ? bigramLift(eb.lastCjkID, tid) : 0.0
                            let phS = decoderLexicon?.longestSuffixBonus(newTail) ?? 0.0
                            let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                            nextEditBeams.append(BeamHyp(
                                score: emitBase + deltaLP + stepLex,
                                text: eb.text + hanzi,
                                inCnCont: false,
                                pendingInit: 0,
                                lastCjkID: tid,
                                tailCjk: newTail,
                                hasEn: eb.hasEn,
                                nSwitches: eb.nSwitches,
                                nSpaces: eb.nSpaces,
                                lexScore: eb.lexScore + stepLex,
                                lastScript: 1,
                                nEdits: 1
                            ))
                        }
                        continue
                    }

                    let cnSpOptions: [(Int, Double)] = usesConditionalEnSpaceHead ? [(0, 0.0)] : spOptions
                    let enSpOptions: [(Int, Double)]
                    if usesConditionalEnSpaceHead {
                        let prevConnector = eb.text.utf8.last.map(Self.isSpaceConnector) ?? false
                        let allowEnSpace = (t > 0 && eb.lastScript == 2 && !Self.isSpaceConnector(bCh) && !prevConnector)
                        enSpOptions = allowEnSpace ? spOptions : [(0, 0.0)]
                    } else {
                        enSpOptions = spOptions
                    }

                    for (spFlag, spLP) in cnSpOptions {
                        let addSpace = (spFlag == 1 && !eb.text.isEmpty)
                        let prefixText = addSpace ? (eb.text + " ") : eb.text
                        let nextSpaces = eb.nSpaces + (addSpace ? 1 : 0)

                        if isAlpha, initToIDs[bCh] != nil, !(spFlag == 1 && eb.lastScript == 1) {
                            let sw = eb.nSwitches + (eb.lastScript == 2 ? 1 : 0)
                            nextEditBeams.append(BeamHyp(
                                score: eb.score + mCnCont + spLP,
                                text: prefixText,
                                inCnCont: true,
                                pendingInit: bCh,
                                lastCjkID: spFlag == 0 ? eb.lastCjkID : 0,
                                tailCjk: spFlag == 0 ? eb.tailCjk : TailScalars(),
                                hasEn: eb.hasEn,
                                nSwitches: sw,
                                nSpaces: nextSpaces,
                                lexScore: eb.lexScore,
                                lastScript: 1,
                                nEdits: 1
                            ))
                        }

                        if let cnP = Self.asciiToCnPunct[bCh], mCnPunct > -4.5 {
                            nextEditBeams.append(BeamHyp(
                                score: eb.score + mCnPunct + spLP,
                                text: prefixText + cnP,
                                inCnCont: false,
                                pendingInit: 0,
                                lastCjkID: 0,
                                tailCjk: TailScalars(),
                                hasEn: eb.hasEn,
                                nSwitches: eb.nSwitches,
                                nSpaces: nextSpaces,
                                lexScore: eb.lexScore,
                                lastScript: 1,
                                nEdits: 1
                            ))
                        }
                    }

                    // Unified EN mode (logaddexp of EN_LOWER + EN_UPPER); surface casing follows user Shift
                    // and single-pass `CanonicalCasingResolver`, eliminating case-permutation beam bloat.
                    let swEn = eb.nSwitches + (eb.lastScript == 1 ? 1 : 0)
                    let enLP = isAlpha ? Self.logAddExp(mEnLower, mEnUpper) : mEnLower
                    let enChar = (isAlpha && shiftFlags[t])
                        ? String(UnicodeScalar(bCh - 32))
                        : String(UnicodeScalar(bCh))
                    for (spFlag, spLP) in enSpOptions {
                        let addSpace = (spFlag == 1 && !eb.text.isEmpty)
                        let prefixText = addSpace ? (eb.text + " ") : eb.text
                        let nextSpaces = eb.nSpaces + (addSpace ? 1 : 0)
                        nextEditBeams.append(BeamHyp(
                            score: eb.score + enLP + spLP,
                            text: prefixText + enChar,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: 0,
                            tailCjk: TailScalars(),
                            hasEn: true,
                            nSwitches: swEn,
                            nSpaces: nextSpaces,
                            lexScore: eb.lexScore,
                            lastScript: 2,
                            nEdits: 1
                        ))
                    }
                }
            }

            var editBranchCount = 0
            for b in beams {
                if b.inCnCont {
                    let key: UInt16 = (UInt16(b.pendingInit) << 8) | UInt16(bCh)
                    let candCjk = cachedExactCn(for: key)

                    // Branch top clean beams into isolated `nEdits == 1` sub-beam via QWERTY soft neighbors
                    if enableSubEditBeam && editBranchCount < 2, let nbs = softNeighborsByKey[key], !nbs.isEmpty {
                        let softCands = cachedSoftNeighbors(for: key)
                        if !softCands.isEmpty {
                            editBranchCount += 1
                            let emitBase = b.score + mCnEmit
                            var emittedEditIDs = Set<Int>()
                            emittedEditIDs.reserveCapacity(10)

                            for item in softCands {
                                guard emittedEditIDs.insert(item.tid).inserted else { continue }
                                let hanzi = idToTok[item.tid]
                                var newTail = b.tailCjk
                                let sc = idToFirstScalar[item.tid]
                                if sc != 0 { newTail.append(sc) }
                                let bgS = b.lastCjkID > 0 ? bigramLift(b.lastCjkID, item.tid) : 0.0
                                let phS = decoderLexicon?.longestSuffixBonus(newTail) ?? 0.0
                                let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                                let editStep = 0.85 * item.deltaLP + 0.30 * item.geoPenalty + stepLex - 1.2
                                nextEditBeams.append(BeamHyp(
                                    score: emitBase + editStep,
                                    text: b.text + hanzi,
                                    inCnCont: false,
                                    pendingInit: 0,
                                    lastCjkID: item.tid,
                                    tailCjk: newTail,
                                    hasEn: b.hasEn,
                                    nSwitches: b.nSwitches,
                                    nSpaces: b.nSpaces,
                                    lexScore: b.lexScore + stepLex,
                                    lastScript: 1,
                                    nEdits: 1
                                ))
                            }
                        }
                    }

                    let emitBase = b.score + mCnEmit
                    for (tid, deltaLP) in candCjk {
                        let hanzi = idToTok[tid]
                        var newTail = b.tailCjk
                        let sc = idToFirstScalar[tid]
                        if sc != 0 {
                            newTail.append(sc)
                        }
                        let bgS = b.lastCjkID > 0 ? bigramLift(b.lastCjkID, tid) : 0.0
                        let phS = decoderLexicon?.longestSuffixBonus(newTail) ?? 0.0
                        let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                        nextBeams.append(BeamHyp(
                            score: emitBase + deltaLP + stepLex,
                            text: b.text + hanzi,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: tid,
                            tailCjk: newTail,
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: b.nSpaces,
                            lexScore: b.lexScore + stepLex,
                            lastScript: 1
                        ))
                    }
                    continue
                }

                let cnSpOptions: [(Int, Double)] = usesConditionalEnSpaceHead ? [(0, 0.0)] : spOptions
                let enSpOptions: [(Int, Double)]
                if usesConditionalEnSpaceHead {
                    let prevConnector = b.text.utf8.last.map(Self.isSpaceConnector) ?? false
                    let allowEnSpace = (t > 0 && b.lastScript == 2 && !Self.isSpaceConnector(bCh) && !prevConnector)
                    enSpOptions = allowEnSpace ? spOptions : [(0, 0.0)]
                } else {
                    enSpOptions = spOptions
                }

                for (spFlag, spLP) in cnSpOptions {
                    let addSpace = (spFlag == 1 && !b.text.isEmpty)
                    let prefixText = addSpace ? (b.text + " ") : b.text
                    let nextSpaces = b.nSpaces + (addSpace ? 1 : 0)

                    // 1. CN_CONT (never insert space between adjacent CN characters!)
                    if isAlpha, let initIDs = initToIDs[bCh], !(spFlag == 1 && b.lastScript == 1) {
                        let sw = b.nSwitches + (b.lastScript == 2 ? 1 : 0)
                        nextBeams.append(BeamHyp(
                            score: b.score + mCnCont + spLP,
                            text: prefixText,
                            inCnCont: true,
                            pendingInit: bCh,
                            lastCjkID: spFlag == 0 ? b.lastCjkID : 0,
                            tailCjk: spFlag == 0 ? b.tailCjk : TailScalars(),
                            hasEn: b.hasEn,
                            nSwitches: sw,
                            nSpaces: nextSpaces,
                            lexScore: b.lexScore,
                            lastScript: 1
                        ))

                        // 1b. Tail 1-key jianpin CN_EMIT (odd-length prefixes like dvl -> 对了, nihcw -> 你好我).
                        // Neural decoder's cn_delta is only supervised on even CN_EMIT steps, so score trailing 1-key
                        // completions using lexicon bigram/phrase continuity + corpus frequency rank instead of noisy cn_delta.
                        if isLast {
                            let jpBase = b.score + mCnCont + spLP + tailJianpinPenalty
                            if b.lastCjkID > 0 {
                                var scoredTail: [(tid: Int, rank: Int, stepLex: Double, sortScore: Double, newTail: TailScalars)] = []
                                scoredTail.reserveCapacity(16)
                                let maxScan = min(initIDs.count, 160)
                                for rank in 0..<maxScan {
                                    let tid = initIDs[rank]
                                    let sc = idToFirstScalar[tid]
                                    guard sc != 0 else { continue }
                                    var newTail = b.tailCjk
                                    newTail.append(sc)
                                    let bgS = bigramLift(b.lastCjkID, tid)
                                    let phS = decoderLexicon?.longestSuffixBonus(newTail) ?? 0.0
                                    let hasLexSupport = (phS > 0.0 || bgS >= 0.6)
                                    if !hasLexSupport && rank >= 2 { continue }
                                    let stepLex = lexBgWeight * bgS + lexPhWeight * phS
                                    let freqPrior = -0.28 * log1p(Double(rank))
                                    let supportPenalty = hasLexSupport ? 0.0 : -1.8
                                    let sortScore = stepLex + freqPrior + supportPenalty
                                    scoredTail.append((tid, rank, stepLex, sortScore, newTail))
                                }
                                // Tie-break by frequency rank so equal `sortScore` never depends on sort stability.
                                scoredTail.sort { $0.sortScore != $1.sortScore ? $0.sortScore > $1.sortScore : $0.rank < $1.rank }
                                for item in scoredTail.prefix(4) {
                                    let hanzi = idToTok[item.tid]
                                    nextBeams.append(BeamHyp(
                                        score: jpBase + item.sortScore,
                                        text: prefixText + hanzi,
                                        inCnCont: false,
                                        pendingInit: 0,
                                        lastCjkID: item.tid,
                                        tailCjk: item.newTail,
                                        hasEn: b.hasEn,
                                        nSwitches: sw,
                                        nSpaces: nextSpaces,
                                        lexScore: b.lexScore + item.stepLex,
                                        lastScript: 1
                                    ))
                                }
                            } else if !Self.endsWithIsolatedSingleAsciiLetter(b.text) {
                                // Leading single-key or first Chinese initial right after a valid English/punct span (e.g. "PyTorch x"):
                                // forbid after an isolated 1-letter ASCII fragment (`y`, `L`, `B`) to eliminate `y成`/`L 下`/`B个` junk.
                                let maxChars = (L == 1) ? 8 : 3
                                let initChar = Character(UnicodeScalar(bCh))
                                let lexInitials = fallback.mmapLexicon?.lookupChineseInitial(initial: initChar, limit: maxChars) ?? []
                                if !lexInitials.isEmpty {
                                    for (rank, entry) in lexInitials.enumerated() {
                                        guard let ch = entry.text.first, let sc = entry.text.unicodeScalars.first?.value else { continue }
                                        let tid = Int(tokToID[ch] ?? 0)
                                        let freqPrior = -0.25 * log1p(Double(rank))
                                        var ts = TailScalars()
                                        ts.append(sc)
                                        nextBeams.append(BeamHyp(
                                            score: (L == 1 ? (b.score + mCnCont + spLP - 0.10) : jpBase) + freqPrior,
                                            text: prefixText + entry.text,
                                            inCnCont: false,
                                            pendingInit: 0,
                                            lastCjkID: tid,
                                            tailCjk: ts,
                                            hasEn: b.hasEn,
                                            nSwitches: sw,
                                            nSpaces: nextSpaces,
                                            lexScore: b.lexScore,
                                            lastScript: 1
                                        ))
                                    }
                                } else {
                                    for rank in 0..<min(initIDs.count, maxChars) {
                                        let tid = initIDs[rank]
                                        let hanzi = idToTok[tid]
                                        let sc = idToFirstScalar[tid]
                                        guard sc != 0 else { continue }
                                        let freqPrior = -0.25 * log1p(Double(rank))
                                        var ts = TailScalars()
                                        ts.append(sc)
                                        nextBeams.append(BeamHyp(
                                            score: (L == 1 ? (b.score + mCnCont + spLP - 0.10) : jpBase) + freqPrior,
                                            text: prefixText + hanzi,
                                            inCnCont: false,
                                            pendingInit: 0,
                                            lastCjkID: tid,
                                            tailCjk: ts,
                                            hasEn: b.hasEn,
                                            nSwitches: sw,
                                            nSpaces: nextSpaces,
                                            lexScore: b.lexScore,
                                            lastScript: 1
                                        ))
                                    }
                                }
                            }
                        }
                    }

                    // 4. CN_PUNCT
                    if let cnP = Self.asciiToCnPunct[bCh], mCnPunct > -4.5 {
                        nextBeams.append(BeamHyp(
                            score: b.score + mCnPunct + spLP,
                            text: prefixText + cnP,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: 0,
                            tailCjk: TailScalars(),
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: nextSpaces,
                            lexScore: b.lexScore,
                            lastScript: 1
                        ))
                    }
                }

                // 2. Unified EN (logaddexp of EN_LOWER + EN_UPPER; preserves explicit Shift verbatim)
                let swEn = b.nSwitches + (b.lastScript == 1 ? 1 : 0)
                let enLP = isAlpha ? Self.logAddExp(mEnLower, mEnUpper) : mEnLower
                let enChar = (isAlpha && shiftFlags[t])
                    ? String(UnicodeScalar(bCh - 32))
                    : String(UnicodeScalar(bCh))
                for (spFlag, spLP) in enSpOptions {
                    let addSpace = (spFlag == 1 && !b.text.isEmpty)
                    let prefixText = addSpace ? (b.text + " ") : b.text
                    let nextSpaces = b.nSpaces + (addSpace ? 1 : 0)
                    nextBeams.append(BeamHyp(
                        score: b.score + enLP + spLP,
                        text: prefixText + enChar,
                        inCnCont: false,
                        pendingInit: 0,
                        lastCjkID: 0,
                        tailCjk: TailScalars(),
                        hasEn: true,
                        nSwitches: swEn,
                        nSpaces: nextSpaces,
                        lexScore: b.lexScore,
                        lastScript: 2
                    ))
                }

                // 5. SKIP (isolated to `nEdits == 1` sub-beam on v3+ models where MODE_SKIP is untrained)
                if mSkip > -2.5 {
                    if usesConditionalEnSpaceHead {
                        if enableSubEditBeam {
                            nextEditBeams.append(BeamHyp(
                                score: b.score + mSkip,
                                text: b.text,
                                inCnCont: false,
                                pendingInit: 0,
                                lastCjkID: b.lastCjkID,
                                tailCjk: b.tailCjk,
                                hasEn: b.hasEn,
                                nSwitches: b.nSwitches,
                                nSpaces: b.nSpaces,
                                lexScore: b.lexScore,
                                lastScript: b.lastScript,
                                nEdits: 1
                            ))
                        }
                    } else {
                        nextBeams.append(BeamHyp(
                            score: b.score + mSkip,
                            text: b.text,
                            inCnCont: false,
                            pendingInit: 0,
                            lastCjkID: b.lastCjkID,
                            tailCjk: b.tailCjk,
                            hasEn: b.hasEn,
                            nSwitches: b.nSwitches,
                            nSpaces: b.nSpaces,
                            lexScore: b.lexScore,
                            lastScript: b.lastScript
                        ))
                    }
                }
            }

            if nextBeams.isEmpty { break }

            // Deduplicate by (text, inCnCont, pendingInit) reusing pre-allocated map
            bestMap.removeAll(keepingCapacity: true)
            for h in nextBeams {
                let k = BeamKey(text: h.text, inCnCont: h.inCnCont, pendingInit: h.pendingInit)
                if let prev = bestMap[k] {
                    if h.score > prev.score { bestMap[k] = h }
                } else {
                    bestMap[k] = h
                }
            }

            // `sortedAll` already has unique `BeamKey`s; track selection via O(1) index array instead of a 2nd hash set.
            // `Dictionary.values` order follows the per-process random hash seed; `BeamHyp.ranksBefore`
            // gives a total order so equal-score hypotheses are pruned identically across runs.
            let sortedAll = bestMap.values.sorted(by: BeamHyp.ranksBefore)
            selected.removeAll(keepingCapacity: true)
            var taken = Array(repeating: false, count: sortedAll.count)

            // Mode-stratified beam reservation (at least 8 pure-CN + 4 EN/Mixed)
            var cnQ = 0
            for i in 0..<sortedAll.count where !sortedAll[i].hasEn {
                taken[i] = true
                selected.append(sortedAll[i])
                cnQ += 1
                if cnQ >= 8 { break }
            }
            var enQ = 0
            for i in 0..<sortedAll.count where sortedAll[i].hasEn {
                taken[i] = true
                selected.append(sortedAll[i])
                enQ += 1
                if enQ >= 4 { break }
            }
            for i in 0..<sortedAll.count where !taken[i] {
                if selected.count >= beamSize { break }
                selected.append(sortedAll[i])
            }
            swap(&beams, &selected)

            // Deduplicate and prune isolated `nEdits == 1` sub-beam independently
            if enableSubEditBeam && !nextEditBeams.isEmpty {
                bestEditMap.removeAll(keepingCapacity: true)
                for h in nextEditBeams {
                    let k = BeamKey(text: h.text, inCnCont: h.inCnCont, pendingInit: h.pendingInit)
                    if let prev = bestEditMap[k] {
                        if h.score > prev.score { bestEditMap[k] = h }
                    } else {
                        bestEditMap[k] = h
                    }
                }
                let sortedEdits = bestEditMap.values.sorted(by: BeamHyp.ranksBefore)
                selectedEdits.removeAll(keepingCapacity: true)
                var editTaken = Array(repeating: false, count: sortedEdits.count)
                var eCnQ = 0
                for i in 0..<sortedEdits.count where !sortedEdits[i].hasEn {
                    editTaken[i] = true
                    selectedEdits.append(sortedEdits[i])
                    eCnQ += 1
                    if eCnQ >= 4 { break }
                }
                for i in 0..<sortedEdits.count where !editTaken[i] {
                    if selectedEdits.count >= editBeamSize { break }
                    selectedEdits.append(sortedEdits[i])
                }
                swap(&editBeams, &selectedEdits)
            } else {
                editBeams.removeAll(keepingCapacity: true)
            }
        }

        @inline(__always)
        func trimSpaces(_ s: String) -> String {
            var start = s.startIndex
            var end = s.endIndex
            while start < end && s[start] == " " {
                start = s.index(after: start)
            }
            while end > start {
                let prev = s.index(before: end)
                if s[prev] == " " {
                    end = prev
                } else {
                    break
                }
            }
            return (start == s.startIndex && end == s.endIndex) ? s : String(s[start..<end])
        }

        // Final text merge
        var finalMap: [String: (text: String, hyp: BeamHyp)] = [:]
        finalMap.reserveCapacity(beams.count)
        for b in beams {
            let txt = trimSpaces(b.text)
            guard !txt.isEmpty else { continue }
            if let prev = finalMap[txt] {
                if b.score > prev.hyp.score { finalMap[txt] = (txt, b) }
            } else {
                finalMap[txt] = (txt, b)
            }
        }

        var results: [FsaCandidate] = finalMap.values.sorted { BeamHyp.ranksBefore($0.hyp, $1.hyp) }.prefix(beamSize).map { entry in
            let txt = entry.text
            let b = entry.hyp
            var cjkCount = 0
            var totalCount = 0
            for ch in txt {
                totalCount += 1
                if MixedTextFormatter.isCJK(ch) { cjkCount += 1 }
            }
            let cnRatio = Double(cjkCount) / Double(max(1, totalCount))
            // A beam ending in `inCnCont` has an uncommitted trailing initial key, so it consumes `L - 1` keys.
            let consumed = (b.inCnCont && L > 1) ? (L - 1) : L
            return FsaCandidate(
                text: txt,
                decoderScore: b.score,
                lexScore: b.lexScore,
                hasEn: b.hasEn,
                nSwitches: b.nSwitches,
                nSpaces: b.nSpaces,
                cnRatio: cnRatio,
                consumedCodeLength: consumed,
                nEdits: 0
            )
        }

        if enableSubEditBeam && !editBeams.isEmpty {
            let cleanTexts = Set(results.map(\.text))
            var editFinalMap: [String: (text: String, hyp: BeamHyp)] = [:]
            editFinalMap.reserveCapacity(editBeams.count)
            for b in editBeams {
                let txt = trimSpaces(b.text)
                guard !txt.isEmpty, !cleanTexts.contains(txt) else { continue }
                if let prev = editFinalMap[txt] {
                    if b.score > prev.hyp.score { editFinalMap[txt] = (txt, b) }
                } else {
                    editFinalMap[txt] = (txt, b)
                }
            }
            let editResults = editFinalMap.values.sorted { BeamHyp.ranksBefore($0.hyp, $1.hyp) }.prefix(3).map { entry -> FsaCandidate in
                let txt = entry.text
                let b = entry.hyp
                var cjkCount = 0
                var totalCount = 0
                for ch in txt {
                    totalCount += 1
                    if MixedTextFormatter.isCJK(ch) { cjkCount += 1 }
                }
                let cnRatio = Double(cjkCount) / Double(max(1, totalCount))
                let consumed = (b.inCnCont && L > 1) ? (L - 1) : L
                return FsaCandidate(
                    text: txt,
                    decoderScore: b.score,
                    lexScore: b.lexScore,
                    hasEn: b.hasEn,
                    nSwitches: b.nSwitches,
                    nSpaces: b.nSpaces,
                    cnRatio: cnRatio,
                    consumedCodeLength: consumed,
                    isTypoRescue: true,
                    bypassHijackGuard: true,
                    nEdits: 1
                )
            }
            results.append(contentsOf: editResults)
        }
        return results
    }

    @inline(__always)
    private func bigramLift(_ prevID: Int, _ currID: Int) -> Double {
        let key = (UInt32(prevID) << 16) | UInt32(currID)
        guard let lp = decoderLexicon?.bigramLogProb(for: key) else { return 0.0 }
        return max(0.0, Double(lp) - defaultBgLP)
    }

    func warmup() {
        // Warm primary short-key bucket + FSA path
        _ = runDecoderAndFSAWithLattice(rawCode: "nihc", context: "", beamSize: 4)
        guard loadedDecoderBuckets.count > 1 else { return }
        let warmedEncLen = selectDecoderBucket(forKeyCount: 4).encLen
        predictLock.lock()
        for bucket in loadedDecoderBuckets where bucket.encLen != warmedEncLen {
            let encPtr = bucket.encIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.encLen)
            let shPtr = bucket.shiftIDsArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.encLen)
            let pbPtr = bucket.padBiasArray.dataPointer.bindMemory(to: Float32.self, capacity: bucket.encLen)
            for i in 0..<bucket.encLen {
                encPtr[i] = Self.padID
                shPtr[i] = 0
                pbPtr[i] = -10000.0
            }
            encPtr[bucket.maxCtx] = Self.sepID
            pbPtr[bucket.maxCtx] = 0.0
            let warmKeys = min(4, bucket.maxKeys)
            for i in 0..<warmKeys {
                encPtr[bucket.maxCtx + 1 + i] = Self.unkID
                pbPtr[bucket.maxCtx + 1 + i] = 0.0
            }
            autoreleasepool {
                _ = try? bucket.model.prediction(from: bucket.inputProvider)
            }
        }
        predictLock.unlock()
    }
    #endif
}
