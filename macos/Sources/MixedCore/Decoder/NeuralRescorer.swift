import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// Per-call Packed-Trie execution telemetry from `NeuralRescorer`.
public struct RescorerCallStats: Sendable, Equatable {
    public let generation: UInt64
    public let bucketName: String
    public let bucketSeqLen: Int
    public let bucketMaxEdges: Int
    public let prefixTokens: Int
    public let usedNodes: Int
    public let usedEdges: Int
    public let chunkCount: Int
    public let candidateCount: Int
    public let truncatedCandidateCount: Int

    public init(
        generation: UInt64 = 0,
        bucketName: String,
        bucketSeqLen: Int,
        bucketMaxEdges: Int,
        prefixTokens: Int,
        usedNodes: Int,
        usedEdges: Int,
        chunkCount: Int,
        candidateCount: Int,
        truncatedCandidateCount: Int = 0
    ) {
        self.generation = generation
        self.bucketName = bucketName
        self.bucketSeqLen = bucketSeqLen
        self.bucketMaxEdges = bucketMaxEdges
        self.prefixTokens = prefixTokens
        self.usedNodes = usedNodes
        self.usedEdges = usedEdges
        self.chunkCount = chunkCount
        self.candidateCount = candidateCount
        self.truncatedCandidateCount = truncatedCandidateCount
    }
}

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
            let version = raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self)
            let vocab = Int(raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
            let dim = Int(raw.loadUnaligned(fromByteOffset: 16, as: UInt32.self))
            let dtype = raw.loadUnaligned(fromByteOffset: 20, as: UInt32.self)
            let sOff = Int(raw.loadUnaligned(fromByteOffset: 24, as: UInt64.self))
            let wOff = Int(raw.loadUnaligned(fromByteOffset: 32, as: UInt64.self))
            guard version == Self.supportedVersion,
                  dtype == Self.supportedDType,
                  vocab > 0, dim > 0,
                  sOff >= 64,
                  sOff + vocab * 2 <= mapped.count,
                  wOff >= sOff + vocab * 2,
                  wOff + vocab * dim <= mapped.count else {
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

        let dstPtr = array.dataPointer.bindMemory(to: Float16.self, capacity: capacity)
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

    @inline(__always)
    func computeTargetLogits(
        hSelArray: MLMultiArray,
        targetIDs: UnsafePointer<Int32>,
        usedEdges: Int,
        outLogits: UnsafeMutablePointer<Double>
    ) -> Bool {
        let strides = hSelArray.strides
        guard strides.count >= 2 else { return false }
        let s0 = strides[0].intValue
        let s1 = strides[1].intValue
        let dim = hiddenDim
        let capacity = max(1, usedEdges) * s0
        guard capacity > 0 else { return false }

        return data.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            let scalesPtr = base.advanced(by: scalesOffset).assumingMemoryBound(to: Float16.self)
            let weightsPtr = base.advanced(by: weightsOffset).assumingMemoryBound(to: Int8.self)

            if hSelArray.dataType == .float16 {
                let hPtr = hSelArray.dataPointer.bindMemory(to: Float16.self, capacity: capacity)
                for e in 0..<usedEdges {
                    let rawID = Int(targetIDs[e])
                    let tid = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                    let scale = Float(scalesPtr[tid])
                    let wRow = weightsPtr.advanced(by: tid * dim)
                    let hRow = hPtr.advanced(by: e * s0)
                    var acc0: Float = 0
                    var acc1: Float = 0
                    var acc2: Float = 0
                    var acc3: Float = 0
                    if s1 == 1 {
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
                            acc0 += Float(hRow[d * s1]) * Float(wRow[d])
                        }
                    }
                    let val = Double((acc0 + acc1 + acc2 + acc3) * scale)
                    if !val.isFinite { return false }
                    outLogits[e] = val
                }
                return true
            } else if hSelArray.dataType == .float32 {
                let hPtr = hSelArray.dataPointer.bindMemory(to: Float32.self, capacity: capacity)
                for e in 0..<usedEdges {
                    let rawID = Int(targetIDs[e])
                    let tid = (rawID >= 0 && rawID < vocabSize) ? rawID : 0
                    let scale = Float(scalesPtr[tid])
                    let wRow = weightsPtr.advanced(by: tid * dim)
                    let hRow = hPtr.advanced(by: e * s0)
                    var acc: Float = 0
                    for d in 0..<dim {
                        acc += hRow[d * s1] * Float(wRow[d])
                    }
                    let val = Double(acc * scale)
                    if !val.isFinite { return false }
                    outLogits[e] = val
                }
                return true
            }
            return false
        }
    }
}

/// Synchronous pure Apple Neural Engine (`CPU_AND_NE`) Packed-Trie language model rescorer for Top-K rescoring.
///
/// Uses a single pure-ANE Packed-Trie model (`rescorer.mlmodelc`, e.g. `f_64_48`) paired with a zero-copy
/// mmap embedding table (`rescorer_embed.bin`):
/// `inputs_embeds [1, L, D]`, `position_ids [L]`, `attn_mask [1, 1, L, L]`, `score_pos [K]`
/// -> `h_sel [K, D]`, `total_lse [K]`.
/// Keeping token embeddings outside CoreML eliminates CPU BNNS graph splits and 236 MB × 2 per-bucket
/// E5 cache duplication while preserving exact single-pass Packed-Trie scoring + automatic chunking for rare long inputs.
public final class NeuralRescorer: @unchecked Sendable {
    public let batchSize: Int
    public let seqLen: Int
    public let loadedBucketNames: [String]
    public let tokenizer: ByteLevelBPETokenizer

    public var lastCallStats: RescorerCallStats? {
        #if canImport(CoreML)
        statsLock.withLock { _lastCallStats }
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private final class PackedTrieBucket {
        var name: String
        let model: MLModel
        let seqLen: Int
        let maxEdges: Int
        let hiddenDim: Int
        let embedsArray: MLMultiArray
        let posArray: MLMultiArray
        let attnMaskArray: MLMultiArray
        let scorePosArray: MLMultiArray
        let inputProvider: MLDictionaryFeatureProvider
        var nodeTokenIDs: [Int32]
        var targetTokenIDs: [Int32]
        var edgeLogitsScratch: [Double]
        var prevUsedNodes: Int

        init?(name: String, model: MLModel, expectedDim: Int) {
            let inputsDesc = model.modelDescription.inputDescriptionsByName
            let outputsDesc = model.modelDescription.outputDescriptionsByName
            guard let embShape = inputsDesc["inputs_embeds"]?.multiArrayConstraint?.shape,
                  embShape.count >= 3,
                  let kShape = inputsDesc["score_pos"]?.multiArrayConstraint?.shape,
                  kShape.count >= 1,
                  outputsDesc["h_sel"] != nil,
                  outputsDesc["total_lse"] != nil else {
                return nil
            }
            let detectedL = embShape[1].intValue
            let detectedD = embShape[2].intValue
            let detectedK = kShape[0].intValue
            guard detectedL >= 16, detectedK >= 8, detectedD == expectedDim else { return nil }

            guard let embArr = try? MLMultiArray(shape: [1, NSNumber(value: detectedL), NSNumber(value: detectedD)], dataType: .float16),
                  let posArr = try? MLMultiArray(shape: [NSNumber(value: detectedL)], dataType: .int32),
                  let attnArr = try? MLMultiArray(shape: [1, 1, NSNumber(value: detectedL), NSNumber(value: detectedL)], dataType: .float16),
                  let sPosArr = try? MLMultiArray(shape: [NSNumber(value: detectedK)], dataType: .int32),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "inputs_embeds": MLFeatureValue(multiArray: embArr),
                      "position_ids": MLFeatureValue(multiArray: posArr),
                      "attn_mask": MLFeatureValue(multiArray: attnArr),
                      "score_pos": MLFeatureValue(multiArray: sPosArr),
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
            self.hiddenDim = detectedD
            self.embedsArray = embArr
            self.posArray = posArr
            self.attnMaskArray = attnArr
            self.scorePosArray = sPosArr
            self.inputProvider = provider
            self.nodeTokenIDs = Array(repeating: 0, count: detectedL)
            self.targetTokenIDs = Array(repeating: 0, count: detectedK)
            self.edgeLogitsScratch = Array(repeating: 0.0, count: detectedK)
            self.prevUsedNodes = 0
        }
    }

    private let embedTable: MmapEmbeddingTable
    /// Loaded Packed-Trie bucket(s) sorted ascending by `(seqLen, maxEdges)` (single bucket by default).
    private let trieBuckets: [PackedTrieBucket]
    private let predictLock = NSLock()
    private let statsLock = NSLock()
    private var _callGeneration: UInt64 = 0
    private var _lastCallStats: RescorerCallStats?
    /// Pre-built `[BOS]` prefix for empty context (zero lock, zero allocation).
    private let emptyPrefixIDs: [Int32]
    /// Small MRU cache of tokenized & truncated `[BOS] + encode(context).suffix(maxCtxToks)` prefixes.
    private let prefixCacheLock = NSLock()
    private var prefixCache: [(context: String, prefixIDs: [Int32])] = []
    private static let maxPrefixCacheEntries = 16
    #endif

    // MARK: - Single-Pass Packed-Trie Plan (Internal for Unit Testing)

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

    struct PackedTrieChunkPlan: Equatable {
        let usedNodes: Int
        let usedEdges: Int
        let addedNodes: [PackedTrieNodeSpec]
        let edges: [PackedTrieEdgeSpec]
        let candEdges: [PackedTrieCandEdges]
    }

    /// Build exact Packed-Trie chunk plan(s) in a single pass over `candTokLists` with zero dry-run
    /// Set allocations on the fast path. Output is bit-exact with the previous multi-pass builder.
    static func buildPackedTriePlans(
        prefixLength P: Int,
        candTokLists: [[Int32]],
        maxSeqLen: Int,
        maxEdges: Int
    ) -> [PackedTrieChunkPlan] {
        let count = candTokLists.count
        guard count > 0, P >= 1, maxSeqLen >= P, maxEdges >= 1 else { return [] }

        var plans: [PackedTrieChunkPlan] = []
        var edgeMap: [UInt64: Int] = [:]
        var childNodeMap: [UInt64: Int] = [:]
        edgeMap.reserveCapacity(maxEdges)
        childNodeMap.reserveCapacity(maxEdges)

        var addedNodes: [PackedTrieNodeSpec] = []
        var edges: [PackedTrieEdgeSpec] = []
        var nodeDepths: [Int32] = []
        var chunkCandEdges: [PackedTrieCandEdges] = []
        addedNodes.reserveCapacity(max(0, maxSeqLen - P))
        edges.reserveCapacity(maxEdges)
        nodeDepths.reserveCapacity(maxSeqLen)
        chunkCandEdges.reserveCapacity(count)

        var insertedEdgeKeys: [UInt64] = []
        var insertedChildKeys: [UInt64] = []

        var startIdx = 0
        while startIdx < count {
            var usedNodes = P
            var usedEdges = 0
            edgeMap.removeAll(keepingCapacity: true)
            childNodeMap.removeAll(keepingCapacity: true)
            addedNodes.removeAll(keepingCapacity: true)
            edges.removeAll(keepingCapacity: true)
            chunkCandEdges.removeAll(keepingCapacity: true)
            nodeDepths.removeAll(keepingCapacity: true)
            for i in 0..<P {
                nodeDepths.append(Int32(i))
            }

            var endIdx = startIdx
            while endIdx < count {
                let cids = candTokLists[endIdx]
                if cids.isEmpty {
                    endIdx += 1
                    continue
                }

                let cLen = cids.count
                let worstAddNodes = max(0, cLen - 1)
                let mayOverflow = (usedNodes + worstAddNodes > maxSeqLen) || (usedEdges + cLen > maxEdges)

                if !mayOverflow {
                    // Fast path (99.9% of queries): guaranteed to fit within (maxSeqLen, maxEdges).
                    var curNode = P - 1
                    var cEdges: [Int] = []
                    cEdges.reserveCapacity(cLen)
                    for j in 0..<cLen {
                        let tid = cids[j]
                        let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                        let eIdx: Int
                        if let existingE = edgeMap[key] {
                            eIdx = existingE
                        } else {
                            eIdx = usedEdges
                            edgeMap[key] = eIdx
                            edges.append(PackedTrieEdgeSpec(scorePos: Int32(curNode), targetID: tid))
                            usedEdges += 1
                        }
                        cEdges.append(eIdx)

                        if j < cLen - 1 {
                            if let existingSlot = childNodeMap[key] {
                                curNode = existingSlot
                            } else {
                                let newSlot = usedNodes
                                let depth = nodeDepths[curNode] + 1
                                usedNodes += 1
                                addedNodes.append(PackedTrieNodeSpec(tokenID: tid, parentSlot: curNode, depth: depth))
                                nodeDepths.append(depth)
                                childNodeMap[key] = newSlot
                                curNode = newSlot
                            }
                        }
                    }
                    chunkCandEdges.append(PackedTrieCandEdges(candIdx: endIdx, edges: cEdges))
                    endIdx += 1
                } else {
                    // Tight-capacity path: insert speculatively and roll back only if limits are actually exceeded.
                    let savedNodes = usedNodes
                    let savedEdges = usedEdges
                    let savedAddedCount = addedNodes.count
                    let savedEdgesCount = edges.count
                    let savedDepthsCount = nodeDepths.count
                    insertedEdgeKeys.removeAll(keepingCapacity: true)
                    insertedChildKeys.removeAll(keepingCapacity: true)

                    var curNode = P - 1
                    var cEdges: [Int] = []
                    cEdges.reserveCapacity(cLen)
                    var overflowed = false

                    for j in 0..<cLen {
                        let tid = cids[j]
                        let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                        let eIdx: Int
                        if let existingE = edgeMap[key] {
                            eIdx = existingE
                        } else {
                            if usedEdges >= maxEdges {
                                overflowed = true
                                break
                            }
                            eIdx = usedEdges
                            edgeMap[key] = eIdx
                            insertedEdgeKeys.append(key)
                            edges.append(PackedTrieEdgeSpec(scorePos: Int32(curNode), targetID: tid))
                            usedEdges += 1
                        }
                        cEdges.append(eIdx)

                        if j < cLen - 1 {
                            if let existingSlot = childNodeMap[key] {
                                curNode = existingSlot
                            } else {
                                if usedNodes >= maxSeqLen {
                                    overflowed = true
                                    break
                                }
                                let newSlot = usedNodes
                                let depth = nodeDepths[curNode] + 1
                                usedNodes += 1
                                addedNodes.append(PackedTrieNodeSpec(tokenID: tid, parentSlot: curNode, depth: depth))
                                nodeDepths.append(depth)
                                childNodeMap[key] = newSlot
                                insertedChildKeys.append(key)
                                curNode = newSlot
                            }
                        }
                    }

                    if overflowed && !chunkCandEdges.isEmpty {
                        for k in insertedEdgeKeys { edgeMap.removeValue(forKey: k) }
                        for k in insertedChildKeys { childNodeMap.removeValue(forKey: k) }
                        usedNodes = savedNodes
                        usedEdges = savedEdges
                        addedNodes.removeSubrange(savedAddedCount..<addedNodes.count)
                        edges.removeSubrange(savedEdgesCount..<edges.count)
                        nodeDepths.removeSubrange(savedDepthsCount..<nodeDepths.count)
                        break
                    }

                    chunkCandEdges.append(PackedTrieCandEdges(candIdx: endIdx, edges: cEdges))
                    endIdx += 1
                }
            }

            if !chunkCandEdges.isEmpty {
                plans.append(
                    PackedTrieChunkPlan(
                        usedNodes: usedNodes,
                        usedEdges: usedEdges,
                        addedNodes: addedNodes,
                        edges: edges,
                        candEdges: chunkCandEdges
                    )
                )
            }
            startIdx = endIdx
        }

        return plans
    }

    public init?(modelURL: URL, tokenizerURL: URL, embedURL: URL? = nil) {
        #if canImport(CoreML)
        let resolvedEmbedURL = embedURL ?? modelURL.deletingLastPathComponent().appendingPathComponent("rescorer_embed.bin")
        guard FileManager.default.fileExists(atPath: modelURL.path),
              FileManager.default.fileExists(atPath: tokenizerURL.path),
              FileManager.default.fileExists(atPath: resolvedEmbedURL.path),
              let tok = ByteLevelBPETokenizer(url: tokenizerURL),
              let embTable = MmapEmbeddingTable(url: resolvedEmbedURL) else {
            return nil
        }

        // Load default pure-ANE rescorer bucket plus any additional Multi-Function shape buckets present.
        let defaultConfig = MLModelConfiguration()
        defaultConfig.computeUnits = .cpuAndNeuralEngine
        guard let defaultModel = try? MLModel(contentsOf: modelURL, configuration: defaultConfig),
              let defaultBucket = PackedTrieBucket(name: "default", model: defaultModel, expectedDim: embTable.hiddenDim) else {
            return nil
        }
        defaultBucket.name = "f_\(defaultBucket.seqLen)_\(defaultBucket.maxEdges)"

        var loadedBuckets: [PackedTrieBucket] = [defaultBucket]
        var seenShapes: Set<Int> = [(defaultBucket.seqLen << 16) | defaultBucket.maxEdges]
        let candidateBuckets: [(name: String, l: Int, k: Int)] = [
            ("f_48_32", 48, 32),
            ("f_64_40", 64, 40),
            ("f_64_48", 64, 48),
            ("f_80_48", 80, 48),
            ("f_96_64", 96, 64),
        ]
        for item in candidateBuckets {
            let shapeKey = (item.l << 16) | item.k
            if seenShapes.contains(shapeKey) { continue }
            let fnCfg = MLModelConfiguration()
            fnCfg.computeUnits = .cpuAndNeuralEngine
            fnCfg.functionName = item.name
            if let fnModel = try? MLModel(contentsOf: modelURL, configuration: fnCfg),
               let bucket = PackedTrieBucket(name: item.name, model: fnModel, expectedDim: embTable.hiddenDim) {
                let actualKey = (bucket.seqLen << 16) | bucket.maxEdges
                if seenShapes.insert(actualKey).inserted {
                    loadedBuckets.append(bucket)
                }
            }
        }
        loadedBuckets.sort {
            if $0.seqLen != $1.seqLen { return $0.seqLen < $1.seqLen }
            return $0.maxEdges < $1.maxEdges
        }

        self.embedTable = embTable
        self.trieBuckets = loadedBuckets
        self.tokenizer = tok
        self.emptyPrefixIDs = [tok.bosTokenID]
        self.batchSize = 8
        self.seqLen = loadedBuckets.last?.seqLen ?? defaultBucket.seqLen
        self.loadedBucketNames = loadedBuckets.map { "\($0.name)(\($0.seqLen):\($0.maxEdges))" }
        warmup()
        #else
        return nil
        #endif
    }

    /// Score up to `batchSize` candidates given preceding text context.
    /// Returns unnormalized conditional `sum_t log P(tok_t | context, tok_<t)`.
    public func scoreCandidates(context: String, candidates: [String]) -> [Double]? {
        var unused: RescorerCallStats? = nil
        return scoreCandidates(context: context, candidates: candidates, stats: &unused)
    }

    public func scoreCandidates(
        context: String,
        candidates: [String],
        stats: inout RescorerCallStats?
    ) -> [Double]? {
        #if canImport(CoreML)
        guard !candidates.isEmpty else {
            stats = nil
            return []
        }
        return scoreCandidatesPackedTrie(context: context, candidates: candidates, stats: &stats)
        #else
        stats = nil
        return nil
        #endif
    }

    /// Finalize per-candidate scores by subtracting `ctxTailScore` for EVERY genuinely scored candidate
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

    #if canImport(CoreML)
    private func recordCallStats(
        bucketName: String,
        bucketSeqLen: Int,
        bucketMaxEdges: Int,
        prefixTokens: Int,
        usedNodes: Int,
        usedEdges: Int,
        chunkCount: Int,
        candidateCount: Int,
        truncatedCandidateCount: Int = 0
    ) -> RescorerCallStats {
        statsLock.withLock {
            _callGeneration &+= 1
            let s = RescorerCallStats(
                generation: _callGeneration,
                bucketName: bucketName,
                bucketSeqLen: bucketSeqLen,
                bucketMaxEdges: bucketMaxEdges,
                prefixTokens: prefixTokens,
                usedNodes: usedNodes,
                usedEdges: usedEdges,
                chunkCount: chunkCount,
                candidateCount: candidateCount,
                truncatedCandidateCount: truncatedCandidateCount
            )
            _lastCallStats = s
            return s
        }
    }
    private func cachedContextTokenIDs(for contextSlice: String) -> [Int32] {
        guard !contextSlice.isEmpty else { return [] }
        prefixCacheLock.lock()
        // Fast path: check MRU tail first (almost always hits during sequential typing/backspacing).
        if let last = prefixCache.last, last.context == contextSlice {
            let hit = last.prefixIDs
            prefixCacheLock.unlock()
            return hit
        }
        if let idx = prefixCache.firstIndex(where: { $0.context == contextSlice }) {
            let entry = prefixCache.remove(at: idx)
            prefixCache.append(entry)
            prefixCacheLock.unlock()
            return entry.prefixIDs
        }
        prefixCacheLock.unlock()

        let ctxIDs = tokenizer.encode(contextSlice)

        prefixCacheLock.lock()
        if let idx = prefixCache.firstIndex(where: { $0.context == contextSlice }) {
            prefixCache.remove(at: idx)
        } else if prefixCache.count >= Self.maxPrefixCacheEntries {
            prefixCache.removeFirst()
        }
        prefixCache.append((context: contextSlice, prefixIDs: ctxIDs))
        prefixCacheLock.unlock()
        return ctxIDs
    }

    private func scoreCandidatesPackedTrie(
        context: String,
        candidates: [String],
        stats: inout RescorerCallStats?
    ) -> [Double]? {
        guard let maxBucket = trieBuckets.last else {
            return nil
        }
        let count = min(candidates.count, batchSize)

        // Exact Packed-Trie BPE Boundary Healing:
        // When `context + candidate` merges across the boundary (e.g. "到"+"了" -> "到了", "一定"+"会" -> "一定会"),
        // naive `encode(context) + encode(candidate)` produces an unnatural split with near-zero LLM probability.
        // Instead, tokenize `ctxSlice + candidate` jointly, back up the trie root to the longest common prefix (LCP)
        // of `ctxSlice` and all candidates, and compute exact conditional log-prob in ONE single ANE pass:
        //   log P(cand | ctx) = [log P(ctx + cand | LCP)] - [log P(ctx | LCP)].
        // When no boundary merge occurs, `ctxTail` is empty and execution is bit-identical to naive prefix sharing.
        let maxCtxToks = min(32, maxBucket.seqLen / 2)
        let prefixIDs: [Int32]
        var candTokLists: [[Int32]] = []
        let hasCtxTail: Bool

        var truncatedCandidateCount = 0

        if context.isEmpty {
            prefixIDs = emptyPrefixIDs
            let maxCandToks = max(1, min(maxBucket.maxEdges, maxBucket.seqLen - prefixIDs.count))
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
            let ctxSlice = context.count > 48 ? String(context.suffix(48)) : context
            let rawCtxIDs = cachedContextTokenIDs(for: ctxSlice)
            let dropCount = max(0, rawCtxIDs.count - maxCtxToks)
            let keptCtxIDs = dropCount > 0 ? Array(rawCtxIDs.dropFirst(dropCount)) : rawCtxIDs

            var keptFullLists: [[Int32]] = []
            keptFullLists.reserveCapacity(count)
            var lcpLen = keptCtxIDs.count

            for i in 0..<count {
                let fullRaw = tokenizer.encode(ctxSlice + candidates[i])
                let keptFull: [Int32]
                if dropCount == 0 {
                    keptFull = fullRaw
                } else if fullRaw.count >= dropCount && fullRaw.prefix(dropCount).elementsEqual(rawCtxIDs.prefix(dropCount)) {
                    keptFull = Array(fullRaw.dropFirst(dropCount))
                } else {
                    var fallback = keptCtxIDs
                    fallback.append(contentsOf: tokenizer.encode(candidates[i]))
                    keptFull = fallback
                }
                var k = 0
                let lim = min(lcpLen, keptFull.count)
                while k < lim && keptCtxIDs[k] == keptFull[k] {
                    k += 1
                }
                lcpLen = k
                keptFullLists.append(keptFull)
            }

            var pref: [Int32] = [tokenizer.bosTokenID]
            pref.reserveCapacity(lcpLen + 1)
            if lcpLen > 0 {
                pref.append(contentsOf: keptCtxIDs[0..<lcpLen])
            }
            prefixIDs = pref

            let ctxTail = lcpLen < keptCtxIDs.count ? Array(keptCtxIDs[lcpLen...]) : []
            hasCtxTail = !ctxTail.isEmpty
            let maxCandToks = max(1, min(maxBucket.maxEdges, maxBucket.seqLen - prefixIDs.count))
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

        let P = prefixIDs.count
        let totalItems = candTokLists.count

        // Single-pass Packed-Trie construction outside predictLock:
        // gives exact (usedNodes, usedEdges) for optimal bucket selection AND linear MLMultiArray write plan.
        let plans = Self.buildPackedTriePlans(
            prefixLength: P,
            candTokLists: candTokLists,
            maxSeqLen: maxBucket.seqLen,
            maxEdges: maxBucket.maxEdges
        )
        var rawScores: [Double?] = Array(repeating: nil, count: totalItems)
        guard !plans.isEmpty else {
            stats = nil
            return Array(repeating: -100.0, count: count)
        }

        // Choose smallest bucket that fits all candidates in 1 pass; otherwise fall back to largest bucket (chunked).
        let bucket: PackedTrieBucket
        if plans.count > 1 {
            bucket = maxBucket
        } else {
            let plan = plans[0]
            bucket = trieBuckets.first(where: { plan.usedNodes <= $0.seqLen && plan.usedEdges <= $0.maxEdges }) ?? maxBucket
        }

        let bSeqLen = bucket.seqLen
        let bMaxEdges = bucket.maxEdges

        predictLock.lock()
        defer { predictLock.unlock() }

        let posPtr = bucket.posArray.dataPointer.bindMemory(to: Int32.self, capacity: bSeqLen)
        let maskPtr = bucket.attnMaskArray.dataPointer.bindMemory(to: Float16.self, capacity: bSeqLen * bSeqLen)
        let sPosPtr = bucket.scorePosArray.dataPointer.bindMemory(to: Int32.self, capacity: bMaxEdges)
        let negInf = Float16(-10000.0)
        let zero16 = Float16(0.0)

        for plan in plans {
            let usedNodes = plan.usedNodes
            let usedEdges = plan.usedEdges
            let dirtyLimit = max(P, bucket.prevUsedNodes)

            // Reset prefix slots 0..<P (only clear columns up to dirtyLimit; cols >= dirtyLimit are already negInf)
            for i in 0..<P {
                bucket.nodeTokenIDs[i] = prefixIDs[i]
                posPtr[i] = Int32(i)
                let rowOff = i * bSeqLen
                for j in 0...i { maskPtr[rowOff + j] = zero16 }
                if i + 1 < dirtyLimit {
                    for j in (i + 1)..<dirtyLimit { maskPtr[rowOff + j] = negInf }
                }
            }

            // Linearly materialize Trie nodes and copy each parent's attention mask row in bulk.
            for idx in 0..<plan.addedNodes.count {
                let node = plan.addedNodes[idx]
                let newSlot = P + idx
                bucket.nodeTokenIDs[newSlot] = node.tokenID
                posPtr[newSlot] = node.depth
                let srcOff = node.parentSlot * bSeqLen
                let dstOff = newSlot * bSeqLen
                maskPtr.advanced(by: dstOff).update(from: maskPtr.advanced(by: srcOff), count: newSlot)
                maskPtr[dstOff + newSlot] = zero16
                if newSlot + 1 < dirtyLimit {
                    for col in (newSlot + 1)..<dirtyLimit {
                        maskPtr[dstOff + col] = negInf
                    }
                }
            }

            // Materialize scored edges
            for e in 0..<usedEdges {
                let edge = plan.edges[e]
                sPosPtr[e] = edge.scorePos
                bucket.targetTokenIDs[e] = edge.targetID
            }

            // Clean only previously-dirty padding rows `usedNodes..<prevUsedNodes`
            let prevUsed = bucket.prevUsedNodes
            if usedNodes < prevUsed {
                for slot in usedNodes..<prevUsed {
                    posPtr[slot] = 0
                    let rowOff = slot * bSeqLen
                    maskPtr[rowOff] = zero16
                    for col in 1..<prevUsed { maskPtr[rowOff + col] = negInf }
                }
            }
            for slot in max(usedNodes, prevUsed)..<bSeqLen {
                posPtr[slot] = 0
            }

            // Zero-copy mmap embedding lookup directly into inputs_embeds [1, L, D]
            bucket.nodeTokenIDs.withUnsafeBufferPointer { idsBuf in
                if let base = idsBuf.baseAddress {
                    embedTable.fillInputEmbeddings(
                        tokenIDs: base,
                        usedNodes: usedNodes,
                        clearUpTo: prevUsed,
                        into: bucket.embedsArray
                    )
                }
            }
            bucket.prevUsedNodes = usedNodes

            // Pad remaining edge slots
            for e in usedEdges..<bMaxEdges {
                sPosPtr[e] = 0
                bucket.targetTokenIDs[e] = 0
            }

            let ok: Bool = autoreleasepool {
                guard let outProvider = try? bucket.model.prediction(from: bucket.inputProvider),
                      let hSelArray = outProvider.featureValue(for: "h_sel")?.multiArrayValue,
                      let lseArray = outProvider.featureValue(for: "total_lse")?.multiArrayValue else {
                    return false
                }
                let logitsOK = bucket.targetTokenIDs.withUnsafeBufferPointer { tgtBuf -> Bool in
                    guard let tgtBase = tgtBuf.baseAddress else { return false }
                    return bucket.edgeLogitsScratch.withUnsafeMutableBufferPointer { outBuf -> Bool in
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

                let lseStride = lseArray.strides.first?.intValue ?? 1
                var edgeLPs = Array(repeating: 0.0, count: usedEdges)
                if lseArray.dataType == .float16 {
                    let ptr = lseArray.dataPointer.bindMemory(to: Float16.self, capacity: max(1, usedEdges * lseStride))
                    for e in 0..<usedEdges {
                        let lse = Double(ptr[e * lseStride])
                        if !lse.isFinite { return false }
                        edgeLPs[e] = bucket.edgeLogitsScratch[e] - lse
                    }
                } else if lseArray.dataType == .float32 {
                    let ptr = lseArray.dataPointer.bindMemory(to: Float32.self, capacity: max(1, usedEdges * lseStride))
                    for e in 0..<usedEdges {
                        let lse = Double(ptr[e * lseStride])
                        if !lse.isFinite { return false }
                        edgeLPs[e] = bucket.edgeLogitsScratch[e] - lse
                    }
                } else {
                    for e in 0..<usedEdges {
                        let lse = lseArray[e].doubleValue
                        if !lse.isFinite { return false }
                        edgeLPs[e] = bucket.edgeLogitsScratch[e] - lse
                    }
                }
                for item in plan.candEdges {
                    var sum = 0.0
                    for e in item.edges {
                        sum += edgeLPs[e]
                    }
                    rawScores[item.candIdx] = sum
                }
                return true
            }
            if !ok { return nil }
        }

        let scores = Self.finalizeContextAdjustedScores(
            rawScores: rawScores,
            candidateCount: count,
            hasCtxTail: hasCtxTail
        )

        stats = recordCallStats(
            bucketName: bucket.name,
            bucketSeqLen: bSeqLen,
            bucketMaxEdges: bMaxEdges,
            prefixTokens: P,
            usedNodes: plans.map(\.usedNodes).max() ?? P,
            usedEdges: plans.reduce(0) { $0 + $1.usedEdges },
            chunkCount: plans.count,
            candidateCount: count,
            truncatedCandidateCount: truncatedCandidateCount
        )
        return scores
    }

    private func warmup() {
        // Warm up the ANE plan once at startup and zero-initialize all padding rows of `embedsArray`
        // so uninitialized IOSurface/malloc bytes can never introduce NaN/Inf into FP16 attention.
        for bucket in trieBuckets {
            let posPtr = bucket.posArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.seqLen)
            let sPosPtr = bucket.scorePosArray.dataPointer.bindMemory(to: Int32.self, capacity: bucket.maxEdges)
            for i in 0..<bucket.seqLen { posPtr[i] = 0 }
            for e in 0..<bucket.maxEdges { sPosPtr[e] = 0 }
            bucket.nodeTokenIDs[0] = tokenizer.bosTokenID
            bucket.nodeTokenIDs.withUnsafeBufferPointer { idsBuf in
                if let base = idsBuf.baseAddress {
                    embedTable.fillInputEmbeddings(
                        tokenIDs: base,
                        usedNodes: 1,
                        clearUpTo: bucket.seqLen,
                        into: bucket.embedsArray
                    )
                }
            }
            bucket.prevUsedNodes = 1
            autoreleasepool {
                _ = try? bucket.model.prediction(from: bucket.inputProvider)
            }
        }
    }
    #endif
}
