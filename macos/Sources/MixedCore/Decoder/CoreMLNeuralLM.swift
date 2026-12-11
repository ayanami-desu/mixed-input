import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Synchronous Apple Neural Engine (`CPU_AND_NE`) neural language model scorer for Top-K reranking.
///
/// Loads an optional compiled CoreML model (`neural_lm.mlmodelc`) alongside its compact ByteLevel BPE
/// tokenizer (`neural_lm_tokenizer.json`), auto-detects its compiled `(batchSize, seqLen)` tensor shape,
/// and computes exact conditional joint log-probabilities (`sum_logp`) in ~2.4–3.2 ms on Apple Silicon
/// with zero GPU wake-up and reusable input buffers.
public final class CoreMLNeuralLM: @unchecked Sendable {
    public let batchSize: Int
    public let seqLen: Int
    public let tokenizer: ByteLevelBPETokenizer

    #if canImport(CoreML)
    private let model: MLModel
    private let idsArray: MLMultiArray
    private let maskArray: MLMultiArray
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

        // Auto-detect static (batchSize, seqLen) from the compiled model's input tensor constraint.
        let shape = loaded.modelDescription.inputDescriptionsByName["input_ids"]?.multiArrayConstraint?.shape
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
        self.idsArray = idsArr
        self.maskArray = maskArr
        self.inputProvider = provider
        warmup()
        #else
        return nil
        #endif
    }

    /// Score up to `batchSize` candidates given preceding text context.
    /// Returns raw joint `log P("\n" + trimmedContext + candidate)` for each candidate (whose pairwise
    /// differences equal exact `log P(candidate | context)` by the chain rule, invariant to BPE merges).
    public func scoreCandidates(context: String, candidates: [String]) -> [Double]? {
        #if canImport(CoreML)
        guard !candidates.isEmpty else { return [] }
        let count = min(candidates.count, batchSize)

        // Cap preceding context conservatively so candidates are never truncated inside `seqLen`.
        // When exported with L>=60 (e.g. G1.5 v2.1 Pass 2 L=64), allow up to 32 chars of left context.
        let maxCandChars = candidates.prefix(count).map(\.count).max() ?? 1
        let ctxCap = seqLen >= 60 ? 32 : 16
        let maxCtxChars = max(0, min(ctxCap, seqLen - maxCandChars - 4))
        let trimmedCtx = (maxCtxChars > 0 && !context.isEmpty) ? String(context.suffix(maxCtxChars)) : ""
        let prefixText = trimmedCtx.isEmpty ? "\n" : ("\n" + trimmedCtx)

        // Encode each `prefixText + candidate` once (piece-cached in ByteLevelBPETokenizer).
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
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private func warmup() {
        _ = scoreCandidates(context: "", candidates: ["测试", "测是"])
    }
    #endif
}
