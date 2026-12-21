import CoreML
import Foundation

extension NeuralEngine {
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

}
