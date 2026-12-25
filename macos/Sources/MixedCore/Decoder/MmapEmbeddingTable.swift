import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Zero-copy mmap reader for external per-row symmetric INT8 + FP16-scale token embeddings (`rescorer_embed.bin`, `MXEMB01`).
final class MmapEmbeddingTable: @unchecked Sendable {
    private static let magic: [UInt8] = Array("MXEMB01\0".utf8)
    private static let supportedVersion: UInt32 = 1
    private static let supportedDType: UInt32 = 1 // symmetric per-row int8 + fp16 scale

    let vocabSize: Int
    let hiddenDim: Int
    private let data: Data
    private let scalesOffset: Int
    private let weightsOffset: Int

    init?(url: URL) {
        guard let mapped = try? Data(contentsOf: url, options: .mappedIfSafe),
              mapped.count >= 64 else {
            return nil
        }
        let parsed: (vocabSize: Int, hiddenDim: Int, scalesOffset: Int, weightsOffset: Int)? = mapped.withUnsafeBytes { raw in
            for i in 0..<8 {
                if raw[i] != Self.magic[i] { return nil }
            }
            let version = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
            guard let vocab = MmapBinaryBounds.exactInt(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self))),
                  let dim = MmapBinaryBounds.exactInt(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 16, as: UInt32.self))) else {
                return nil
            }
            let dtype = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 20, as: UInt32.self))
            guard let sOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 24, as: UInt64.self))),
                  let wOff = MmapBinaryBounds.exactOffset(UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 32, as: UInt64.self))) else {
                return nil
            }
            guard version == Self.supportedVersion,
                  dtype == Self.supportedDType,
                  vocab > 0, dim > 0,
                  sOff >= 64,
                  MmapBinaryBounds.checkedSectionEnd(offset: sOff, count: vocab, elementSize: 2, limit: wOff) != nil,
                  MmapBinaryBounds.checkedSectionEnd(offset: wOff, count: vocab, elementSize: dim, limit: mapped.count) != nil else {
                return nil
            }
            return (vocab, dim, sOff, wOff)
        }
        guard let parsed else { return nil }
        self.vocabSize = parsed.vocabSize
        self.hiddenDim = parsed.hiddenDim
        self.data = mapped
        self.scalesOffset = parsed.scalesOffset
        self.weightsOffset = parsed.weightsOffset
    }

    #if canImport(CoreML)
    @inline(__always)
    func fillInputEmbeddings(
        tokenIDs: UnsafePointer<Int32>,
        usedNodes: Int,
        clearUpTo: Int,
        into array: MLMultiArray
    ) {
        let strides = array.strides
        guard strides.count >= 3 else { return }
        let s1 = strides[1].intValue
        let s2 = strides[2].intValue
        let dim = hiddenDim
        let capacity = max(usedNodes, clearUpTo) * s1
        guard capacity > 0 else { return }

        let requiredBytes = capacity * MemoryLayout<Float16>.stride
        array.withUnsafeMutableBytes { dstRaw, _ in
            guard let dstBase = dstRaw.baseAddress, dstRaw.count >= requiredBytes else { return }
            let dstPtr = dstBase.bindMemory(to: Float16.self, capacity: capacity)
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                let scalesPtr = base.advanced(by: scalesOffset).assumingMemoryBound(to: Float16.self)
                let weightsPtr = base.advanced(by: weightsOffset).assumingMemoryBound(to: Int8.self)

                for slot in 0..<usedNodes {
                    let rawID = Int(tokenIDs[slot])
                    let tid = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                    let scale = Float(scalesPtr[tid])
                    let wRow = weightsPtr.advanced(by: tid * dim)
                    let dstRow = dstPtr.advanced(by: slot * s1)
                    if s2 == 1 {
                        var d = 0
                        let limit = dim & ~3
                        while d < limit {
                            dstRow[d] = Float16(Float(wRow[d]) * scale)
                            dstRow[d &+ 1] = Float16(Float(wRow[d &+ 1]) * scale)
                            dstRow[d &+ 2] = Float16(Float(wRow[d &+ 2]) * scale)
                            dstRow[d &+ 3] = Float16(Float(wRow[d &+ 3]) * scale)
                            d &+= 4
                        }
                        while d < dim {
                            dstRow[d] = Float16(Float(wRow[d]) * scale)
                            d &+= 1
                        }
                    } else {
                        for d in 0..<dim {
                            dstRow[d * s2] = Float16(Float(wRow[d]) * scale)
                        }
                    }
                }

                if usedNodes < clearUpTo {
                    let zero = Float16(0.0)
                    for slot in usedNodes..<clearUpTo {
                        let dstRow = dstPtr.advanced(by: slot * s1)
                        if s2 == 1 {
                            dstRow.initialize(repeating: zero, count: dim)
                        } else {
                            for d in 0..<dim {
                                dstRow[d * s2] = zero
                            }
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private static func dotFP16(
        _ hRow: UnsafePointer<Float16>,
        _ wRow: UnsafePointer<Int8>,
        dim: Int,
        stride: Int
    ) -> Float {
        var acc0: Float = 0, acc1: Float = 0, acc2: Float = 0, acc3: Float = 0
        if stride == 1 {
            var d = 0
            let limit = dim & ~3
            while d < limit {
                acc0 += Float(hRow[d]) * Float(wRow[d])
                acc1 += Float(hRow[d &+ 1]) * Float(wRow[d &+ 1])
                acc2 += Float(hRow[d &+ 2]) * Float(wRow[d &+ 2])
                acc3 += Float(hRow[d &+ 3]) * Float(wRow[d &+ 3])
                d &+= 4
            }
            while d < dim {
                acc0 += Float(hRow[d]) * Float(wRow[d])
                d &+= 1
            }
        } else {
            for d in 0..<dim {
                acc0 += Float(hRow[d * stride]) * Float(wRow[d])
            }
        }
        return acc0 + acc1 + acc2 + acc3
    }

    @inline(__always)
    private func computeLogitsInternal(
        array: MLMultiArray,
        firstRowOffset: Int,
        perTargetRowStride: Int,
        requiredRows: Int,
        targetIDs: UnsafePointer<Int32>,
        count: Int,
        outLogits: UnsafeMutablePointer<Double>
    ) -> Bool {
        let strides = array.strides
        guard strides.count >= 2 else { return false }
        let s0 = strides[0].intValue
        let s1 = strides[1].intValue
        let dim = hiddenDim
        let capacity = max(1, requiredRows) * s0
        guard capacity > 0 else { return false }

        return data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            let scalesPtr = base.advanced(by: scalesOffset).assumingMemoryBound(to: Float16.self)
            let weightsPtr = base.advanced(by: weightsOffset).assumingMemoryBound(to: Int8.self)

            if array.dataType == .float16 {
                let requiredBytes = capacity * MemoryLayout<Float16>.stride
                return array.withUnsafeBytes { hRaw -> Bool in
                    guard let hBase = hRaw.baseAddress, hRaw.count >= requiredBytes else { return false }
                    let hPtr = hBase.bindMemory(to: Float16.self, capacity: capacity)
                    for e in 0..<count {
                        let rawID = Int(targetIDs[e])
                        let tid = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                        let hRow = hPtr.advanced(by: (firstRowOffset + e * perTargetRowStride) * s0)
                        let val = Double(Self.dotFP16(hRow, weightsPtr.advanced(by: tid * dim), dim: dim, stride: s1) * Float(scalesPtr[tid]))
                        if !val.isFinite { return false }
                        outLogits[e] = val
                    }
                    return true
                }
            } else if array.dataType == .float32 {
                let requiredBytes = capacity * MemoryLayout<Float32>.stride
                return array.withUnsafeBytes { hRaw -> Bool in
                    guard let hBase = hRaw.baseAddress, hRaw.count >= requiredBytes else { return false }
                    let hPtr = hBase.bindMemory(to: Float32.self, capacity: capacity)
                    for e in 0..<count {
                        let rawID = Int(targetIDs[e])
                        let tid = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                        let wRow = weightsPtr.advanced(by: tid * dim)
                        let hRow = hPtr.advanced(by: (firstRowOffset + e * perTargetRowStride) * s0)
                        var acc: Float = 0
                        for d in 0..<dim { acc += hRow[d * s1] * Float(wRow[d]) }
                        let val = Double(acc * Float(scalesPtr[tid]))
                        if !val.isFinite { return false }
                        outLogits[e] = val
                    }
                    return true
                }
            }
            return false
        }
    }

    @inline(__always)
    func computeTargetLogits(
        hSelArray: MLMultiArray,
        targetIDs: UnsafePointer<Int32>,
        usedEdges: Int,
        outLogits: UnsafeMutablePointer<Double>
    ) -> Bool {
        computeLogitsInternal(
            array: hSelArray,
            firstRowOffset: 0,
            perTargetRowStride: 1,
            requiredRows: usedEdges,
            targetIDs: targetIDs,
            count: usedEdges,
            outLogits: outLogits
        )
    }

    /// Compute target logits for `count` target token IDs against a single row (`rowIndex`) of `prefixHArray [CAP, D]`.
    @inline(__always)
    func computeTargetLogitsFromRow(
        prefixHArray: MLMultiArray,
        rowIndex: Int,
        targetIDs: [Int32],
        outLogits: UnsafeMutablePointer<Double>
    ) -> Bool {
        let count = targetIDs.count
        guard count > 0 else { return true }
        guard rowIndex >= 0 else { return false }
        return targetIDs.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return false }
            return computeLogitsInternal(
                array: prefixHArray,
                firstRowOffset: rowIndex,
                perTargetRowStride: 0,
                requiredRows: rowIndex + 1,
                targetIDs: ptr,
                count: count,
                outLogits: outLogits
            )
        }
    }
    #endif
}
