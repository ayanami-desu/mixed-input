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

/// Synchronous pure Apple Neural Engine (`CPU_AND_NE`) Prefix KV-Cache Packed-Trie rescorer.
///
/// Uses a 2-function weight-sharing `rescorer.mlmodelc` (`kv_prefill_<CAP>` + `kv_score_<T>_<CAP>_<K>`)
/// paired with a zero-copy mmap embedding table (`rescorer_embed.bin`).
/// Prefixed context lives in pre-allocated `MLMultiArray` KV slots (`bosSlot` + double-buffered
/// `activeSlot`/`stagingSlot`), 1-token candidates resolve via lock-free CPU dot-product against
/// cached `prefix_h` (Zero-ANE), and multi-token candidate Tries attend to cached prefix KV with
/// LCP boundary-healing mask truncation.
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

    var hasForegroundPrefillWaiter: Bool {
        #if canImport(CoreML)
        kvPair.slotCoordinator.hasForegroundPrefillWaiter
        #else
        false
        #endif
    }

    #if canImport(CoreML)
    let embedTable: MmapEmbeddingTable
    /// Prefix KV-Cache Multi-Function pair (`kv_prefill_<CAP>` + `kv_score_<T>_<CAP>_<K>`).
    let kvPair: KVRescorerPair
    let prefillLock: NSLock
    let scoreLock: NSLock
    let slotStateLock: NSCondition
    let statsLock = NSLock()
    /// Test-only hook invoked inside `prefillSlotLocked` (holding `prefillLock`, never `slotStateLock`)
    /// to inject deterministic prefill latency in concurrency regression tests.
    var testPrefillDelayHook: (@Sendable () -> Void)? = nil
    private var _callGeneration: UInt64 = 0
    private var _lastCallStats: RescorerCallStats?
    /// Pre-built `[BOS]` prefix for empty context (zero lock, zero allocation).
    let emptyPrefixIDs: [Int32]
    /// Small MRU cache of pre-tokenized context slices.
    private let prefixCacheLock = NSLock()
    private var prefixCache: [(context: String, prepared: ByteLevelBPETokenizer.PreparedContext)] = []
    private static let maxPrefixCacheEntries = 16
    #endif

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

        // Load Prefix KV-Cache Multi-Function pair (`kv_prefill_<CAP>` + `kv_score_<T>_<CAP>_<K>`).
        var loadedKVPair: KVRescorerPair? = nil
        let candidateKVCaps = [64, 128]
        let candidateKVScoreShapes: [(t: Int, k: Int)] = [(40, 48), (32, 48), (24, 48), (24, 32), (32, 32)]
        for cap in candidateKVCaps {
            let preName = "kv_prefill_\(cap)"
            let preCfg = MLModelConfiguration()
            preCfg.computeUnits = .cpuAndNeuralEngine
            preCfg.functionName = preName
            guard let preModel = try? MLModel(contentsOf: modelURL, configuration: preCfg),
                  let preBucket = KVPrefillBucket(name: preName, model: preModel, expectedDim: embTable.hiddenDim) else {
                continue
            }
            for scShape in candidateKVScoreShapes {
                let scName = "kv_score_\(scShape.t)_\(cap)_\(scShape.k)"
                let scCfg = MLModelConfiguration()
                scCfg.computeUnits = .cpuAndNeuralEngine
                scCfg.functionName = scName
                if let scModel = try? MLModel(contentsOf: modelURL, configuration: scCfg),
                   let scBucket = KVScoreBucket(
                       name: scName,
                       model: scModel,
                       expectedDim: embTable.hiddenDim,
                       expectedCap: preBucket.cap,
                       expectedNL: preBucket.nLayers,
                       expectedNKV: preBucket.nKVHeads,
                       expectedHD: preBucket.headDim
                   ),
                   let pair = KVRescorerPair(prefill: preBucket, score: scBucket) {
                    loadedKVPair = pair
                    break
                }
            }
            if loadedKVPair != nil { break }
        }

        guard let kv = loadedKVPair else {
            return nil
        }

        self.embedTable = embTable
        self.kvPair = kv
        self.prefillLock = kv.slotCoordinator.prefillLock
        self.scoreLock = kv.slotCoordinator.scoreLock
        self.slotStateLock = kv.slotCoordinator.slotStateLock
        self.tokenizer = tok
        self.emptyPrefixIDs = [tok.bosTokenID]
        self.batchSize = 8
        self.seqLen = kv.prefill.cap
        self.loadedBucketNames = [
            "\(kv.prefill.name)(cap:\(kv.prefill.cap))",
            "\(kv.score.name)(T:\(kv.score.trieLen),K:\(kv.score.maxEdges))",
        ]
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
        stats: inout RescorerCallStats?,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> [Double]? {
        #if canImport(CoreML)
        guard !candidates.isEmpty else {
            stats = nil
            return []
        }
        if isCancelled?() == true { return nil }
        return scoreCandidatesWithKV(context: context, candidates: candidates, stats: &stats, isCancelled: isCancelled)
        #else
        stats = nil
        return nil
        #endif
    }

    #if canImport(CoreML)
    func recordCallStats(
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

    func cachedPreparedContext(for contextSlice: String) -> ByteLevelBPETokenizer.PreparedContext {
        guard !contextSlice.isEmpty else {
            return ByteLevelBPETokenizer.PreparedContext(fullTokenIDs: [], stablePrefixIDs: [], boundaryTail: "")
        }
        prefixCacheLock.lock()
        // Fast path: check MRU tail first (almost always hits during sequential typing/backspacing).
        if let last = prefixCache.last, last.context == contextSlice {
            let hit = last.prepared
            prefixCacheLock.unlock()
            return hit
        }
        if let idx = prefixCache.firstIndex(where: { $0.context == contextSlice }) {
            let entry = prefixCache.remove(at: idx)
            prefixCache.append(entry)
            prefixCacheLock.unlock()
            return entry.prepared
        }
        prefixCacheLock.unlock()

        let prepared = tokenizer.prepareContext(for: contextSlice)

        prefixCacheLock.lock()
        if let idx = prefixCache.firstIndex(where: { $0.context == contextSlice }) {
            prefixCache.remove(at: idx)
        } else if prefixCache.count >= Self.maxPrefixCacheEntries {
            prefixCache.removeFirst()
        }
        prefixCache.append((context: contextSlice, prepared: prepared))
        prefixCacheLock.unlock()
        return prepared
    }

    func cachedContextTokenIDs(for contextSlice: String) -> [Int32] {
        cachedPreparedContext(for: contextSlice).fullTokenIDs
    }

    private func warmup() {
        // Prefill permanent [BOS] KV slot and warm up the kv_score ANE plan once at startup.
        let bosOK: Bool = prefillLock.withLock {
            prefillSlotLocked(prefixIDs: emptyPrefixIDs, into: kvPair.bosSlot, prefill: kvPair.prefill)
        }
        if bosOK {
            slotStateLock.lock()
            kvPair.bosSlot.cachedPrefixIDs = emptyPrefixIDs
            kvPair.bosSlot.isValid = true
            slotStateLock.unlock()

            scoreLock.withLock {
                let sc = kvPair.score
                let posOK: Bool = sc.posArray.withUnsafeMutableBytes { rawBuf, _ in
                    guard let base = rawBuf.baseAddress,
                          rawBuf.count >= sc.trieLen * MemoryLayout<Int32>.stride else {
                        return false
                    }
                    let posPtr = base.bindMemory(to: Int32.self, capacity: sc.trieLen)
                    for i in 0..<sc.trieLen { posPtr[i] = 0 }
                    posPtr[0] = 1
                    return true
                }
                let sPosOK: Bool = sc.scorePosArray.withUnsafeMutableBytes { rawBuf, _ in
                    guard let base = rawBuf.baseAddress,
                          rawBuf.count >= sc.maxEdges * MemoryLayout<Int32>.stride else {
                        return false
                    }
                    let sPosPtr = base.bindMemory(to: Int32.self, capacity: sc.maxEdges)
                    for e in 0..<sc.maxEdges { sPosPtr[e] = 0 }
                    return true
                }
                guard posOK, sPosOK else { return }
                sc.nodeTokenIDs[0] = tokenizer.bosTokenID
                sc.nodeTokenIDs.withUnsafeBufferPointer { idsBuf in
                    if let base = idsBuf.baseAddress {
                        embedTable.fillInputEmbeddings(
                            tokenIDs: base,
                            usedNodes: 1,
                            clearUpTo: sc.trieLen,
                            into: sc.embedsArray
                        )
                    }
                }
                sc.prevUsedNodes = 1
                autoreleasepool {
                    _ = try? sc.model.prediction(from: kvPair.bosSlot.scoreProvider)
                }
            }
        }
    }
    #endif
}
