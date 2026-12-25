import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// End-to-end Streaming Neural IME Engine (Neural Decoder ANE + Bigram-Coupled 4-State FSA + Neural Rescorer ANE).
///
/// Conforms to `InputEngine` as a drop-in neural decoder, reusing `NeuralRescorer`
/// for Packed-Trie rescoring and `UserMemory` / `LexiconEngine` for 1-shot user adaptation and >64-char fallback.
public final class NeuralEngine: InputEngine, @unchecked Sendable {
    static let maxKeys = 64
    static let padID: Int32 = 0
    static let sepID: Int32 = 3
    static let unkID: Int32 = 4

    static let modeCnCont = 0
    static let modeCnEmit = 1
    static let modeEnLower = 2
    static let modeEnUpper = 3
    static let modeCnPunct = 4
    static let modeSkip = 5

    static let asciiToCnPunct: [UInt8: String] = [
        UInt8(ascii: ","): "，",
        UInt8(ascii: "."): "。",
        UInt8(ascii: "!"): "！",
        UInt8(ascii: "?"): "？",
        UInt8(ascii: ";"): "；",
        UInt8(ascii: ":"): "：",
        UInt8(ascii: "("): "（",
        UInt8(ascii: ")"): "）",
        UInt8(ascii: "\\"): "、",
    ]

    public let fallback: LexiconEngine
    public let userMemory: UserMemory
    public let rescorer: NeuralRescorer?
    public let enableSubEditBeam: Bool
    public let loadedLexiconBinary: Bool
    public let assetManifestStatus: ModelAssetManifestStatus
    /// True when the loaded neural decoder (`v3+`) trained `space_head` strictly on `EN -> EN`
    /// transitions outside ASCII connectors (`-`, `_`, `.`, `:`).
    public let usesConditionalEnSpaceHead: Bool

    public var rescorerBuckets: [String] {
        rescorer?.loadedBucketNames ?? []
    }

    public var decoderBuckets: [String] {
        #if canImport(CoreML)
        loadedDecoderBuckets.map { "\($0.name)(\($0.maxCtx)+1+\($0.maxKeys))" }
        #else
        return []
        #endif
    }

    public var cacheVersion: EngineCacheVersion? {
        EngineCacheVersion(
            engineIdentity: UInt(bitPattern: ObjectIdentifier(self)),
            memoryVersion: userMemory.snapshot().version,
            lexiconVersion: fallback.lexicon?.mutationVersion ?? 0
        )
    }

    let idToTok: [String]
    let idToFirstScalar: [UInt32]
    let tokToID: [Character: Int32]
    let spToIDsByKey: [UInt16: [Int]]
    let spToIDSetByKey: [UInt16: Set<Int>]
    let initToIDs: [UInt8: [Int]]
    let initToRankByByte: [UInt8: [Int: Int]]
    let softNeighborsByKey: [UInt16: [SoftNeighborEntry]]
    let vocabSize: Int

    let defaultBgLP: Double
    let decoderLexicon: MmapDecoderLexicon?
    let vocabScalarMap: WordLatticeDecoder.VocabScalarMap

    let parallelFallbackQueue = DispatchQueue(label: "io.mixedinput.neural.fallback", qos: .userInteractive)
    private let prewarmQueue = DispatchQueue(label: "io.mixedinput.neural.rescorer.prewarm", qos: .utility)
    private let prewarmStateLock = NSLock()
    private var pendingPrewarmContext: String? = nil
    private var prewarmScheduled: Bool = false
    private var activeForegroundDecodeCount: Int = 0

    #if canImport(CoreML)
    final class DecoderBucket {
        var name: String
        let model: MLModel
        let encLen: Int
        let maxCtx: Int
        let maxKeys: Int
        let encIDsArray: MLMultiArray
        let shiftIDsArray: MLMultiArray
        let padBiasArray: MLMultiArray
        let inputProvider: MLDictionaryFeatureProvider

        init?(name: String, model: MLModel) {
            let inDesc = model.modelDescription.inputDescriptionsByName
            let outDesc = model.modelDescription.outputDescriptionsByName
            guard let encShape = inDesc["enc_ids"]?.multiArrayConstraint?.shape,
                  encShape.count >= 2,
                  let modeShape = outDesc["mode_logp"]?.multiArrayConstraint?.shape,
                  modeShape.count >= 2 else {
                return nil
            }
            let detectedEncLen = encShape[1].intValue
            let detectedMaxKeys = modeShape[1].intValue
            let detectedMaxCtx = detectedEncLen - 1 - detectedMaxKeys
            guard detectedEncLen >= 8, detectedMaxKeys >= 1, detectedMaxCtx >= 0 else {
                return nil
            }
            guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: detectedEncLen)], dataType: .int32),
                  let shArr = try? MLMultiArray(shape: [1, NSNumber(value: detectedEncLen)], dataType: .int32),
                  let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: detectedEncLen)], dataType: .float32),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "enc_ids": MLFeatureValue(multiArray: encArr),
                      "shift_ids": MLFeatureValue(multiArray: shArr),
                      "pad_bias": MLFeatureValue(multiArray: pbArr),
                  ]) else {
                return nil
            }
            self.name = name
            self.model = model
            self.encLen = detectedEncLen
            self.maxCtx = detectedMaxCtx
            self.maxKeys = detectedMaxKeys
            self.encIDsArray = encArr
            self.shiftIDsArray = shArr
            self.padBiasArray = pbArr
            self.inputProvider = provider
        }

        init?(sharing base: DecoderBucket) {
            guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: base.encLen)], dataType: .int32),
                  let shArr = try? MLMultiArray(shape: [1, NSNumber(value: base.encLen)], dataType: .int32),
                  let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: base.encLen)], dataType: .float32),
                  let provider = try? MLDictionaryFeatureProvider(dictionary: [
                      "enc_ids": MLFeatureValue(multiArray: encArr),
                      "shift_ids": MLFeatureValue(multiArray: shArr),
                      "pad_bias": MLFeatureValue(multiArray: pbArr),
                  ]) else {
                return nil
            }
            self.name = base.name
            self.model = base.model
            self.encLen = base.encLen
            self.maxCtx = base.maxCtx
            self.maxKeys = base.maxKeys
            self.encIDsArray = encArr
            self.shiftIDsArray = shArr
            self.padBiasArray = pbArr
            self.inputProvider = provider
        }
    }

    /// Loaded power-of-2 aligned decoder shape buckets (`f_32`, `f_64`, `f_128`) sorted ascending by `(maxKeys, encLen)`.
    let loadedDecoderBuckets: [DecoderBucket]
    let predictLock = NSLock()
    #endif

    public init?(
        modelDirectory: URL,
        fallback: LexiconEngine,
        userMemory: UserMemory,
        enableSubEditBeam: Bool = true,
        strictAssets: Bool = false,
        loadRescorer: Bool = true
    ) {
        #if canImport(CoreML)
        let decoderURL = modelDirectory.appendingPathComponent("decoder.mlmodelc")
        let vocabURL = modelDirectory.appendingPathComponent("decoder_vocab.json")
        let lexURL = modelDirectory.appendingPathComponent("decoder_lexicon.bin")

        let manifestStatus = ModelAssetManifest.loadAndVerify(in: modelDirectory, verifyChecksums: strictAssets)
        ModelAssetManifest.logIfDegraded(manifestStatus, directory: modelDirectory)
        if strictAssets && !manifestStatus.isHealthyForStrictMode {
            return nil
        }

        let rescorerModelURL = modelDirectory.appendingPathComponent("rescorer.mlmodelc")
        let rescorerEmbedURL = modelDirectory.appendingPathComponent("rescorer_embed.bin")
        let rescorerTokenizerURL = modelDirectory.appendingPathComponent("rescorer_tokenizer.json")
        if strictAssets {
            // Fast pre-flight asset validation BEFORE loading CoreML models so incomplete directories fail
            // immediately without compiling `.mlmodelc` buckets or polluting CoreML E5 bundle caches.
            guard FileManager.default.fileExists(atPath: lexURL.path),
                  (!loadRescorer || (
                      FileManager.default.fileExists(atPath: rescorerModelURL.path)
                      && FileManager.default.fileExists(atPath: rescorerEmbedURL.path)
                      && FileManager.default.fileExists(atPath: rescorerTokenizerURL.path)
                  )) else {
                return nil
            }
        }

        guard FileManager.default.fileExists(atPath: decoderURL.path),
              let vocabData = try? Data(contentsOf: vocabURL),
              let vocabFile = try? JSONDecoder().decode(VocabFile.self, from: vocabData) else {
            return nil
        }

        // Load default bucket plus `f_64` (covers <=32 keys, ~99% of typing) when present in Multi-Function decoder.
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        guard let defaultDecoder = try? MLModel(contentsOf: decoderURL, configuration: cfg),
              let defaultBucket = DecoderBucket(name: "default", model: defaultDecoder) else {
            return nil
        }
        defaultBucket.name = "f_\(defaultBucket.encLen)"

        var buckets: [DecoderBucket] = [defaultBucket]
        var seenEncLens: Set<Int> = [defaultBucket.encLen]
        let candidateBuckets: [(name: String, encLen: Int)] = [
            ("f_64", 64),
            ("f_128", 128),
        ]
        for item in candidateBuckets where !seenEncLens.contains(item.encLen) {
            let fnCfg = MLModelConfiguration()
            fnCfg.computeUnits = .cpuAndNeuralEngine
            fnCfg.functionName = item.name
            if let fnModel = try? MLModel(contentsOf: decoderURL, configuration: fnCfg),
               let bucket = DecoderBucket(name: item.name, model: fnModel),
               seenEncLens.insert(bucket.encLen).inserted {
                buckets.append(bucket)
            }
        }
        buckets.sort {
            if $0.maxKeys != $1.maxKeys { return $0.maxKeys < $1.maxKeys }
            return $0.encLen < $1.encLen
        }

        var charMap: [Character: Int32] = [:]
        charMap.reserveCapacity(vocabFile.id_to_tok.count)
        var firstScalars = Array(repeating: UInt32(0), count: vocabFile.id_to_tok.count)
        for (idx, tok) in vocabFile.id_to_tok.enumerated() {
            if let sc = tok.unicodeScalars.first {
                firstScalars[idx] = sc.value
            }
            if tok.count == 1, let ch = tok.first {
                charMap[ch] = Int32(idx)
            }
        }
        var initMap: [UInt8: [Int]] = [:]
        var initRankMap: [UInt8: [Int: Int]] = [:]
        for (k, v) in vocabFile.init_to_ids {
            if let b = k.utf8.first {
                initMap[b] = v
                var rankTable: [Int: Int] = [:]
                rankTable.reserveCapacity(v.count)
                for (rank, tid) in v.enumerated() where rankTable[tid] == nil {
                    rankTable[tid] = rank
                }
                initRankMap[b] = rankTable
            }
        }
        @inline(__always)
        func spKey(_ s: String) -> UInt16? {
            let u = Array(s.utf8)
            guard u.count == 2 else { return nil }
            return (UInt16(u[0]) << 8) | UInt16(u[1])
        }
        var spByKey: [UInt16: [Int]] = [:]
        var spSetByKey: [UInt16: Set<Int>] = [:]
        spByKey.reserveCapacity(vocabFile.sp_to_ids.count)
        spSetByKey.reserveCapacity(vocabFile.sp_to_ids.count)
        for (k, v) in vocabFile.sp_to_ids {
            if let key = spKey(k) {
                spByKey[key] = v
                spSetByKey[key] = Set(v)
            }
        }
        var softByKey: [UInt16: [SoftNeighborEntry]] = [:]
        softByKey.reserveCapacity(vocabFile.soft_neighbors.count)
        for (k, nbs) in vocabFile.soft_neighbors {
            guard let key = spKey(k) else { continue }
            let spChars = Array(k)
            var entries: [SoftNeighborEntry] = []
            entries.reserveCapacity(nbs.count)
            for nb in nbs {
                guard let nbK = spKey(nb) else { continue }
                let nbChars = Array(nb)
                var geoPenalty = -3.2
                if spChars.count == 2 && nbChars.count == 2 {
                    geoPenalty = KeyboardGeometry.substitutionPenalty(typed: spChars[0], intended: nbChars[0])
                        + KeyboardGeometry.substitutionPenalty(typed: spChars[1], intended: nbChars[1])
                }
                entries.append(SoftNeighborEntry(nbKey: nbK, geoPenalty: geoPenalty))
            }
            softByKey[key] = entries
        }

        let mappedLex = MmapDecoderLexicon.load(from: lexURL)
        let lexLoaded = (mappedLex != nil)
        let defBg = mappedLex?.defaultBgLP ?? -8.5
        let loadedRescorer: NeuralRescorer? = loadRescorer
            ? NeuralRescorer(modelURL: rescorerModelURL, tokenizerURL: rescorerTokenizerURL, embedURL: rescorerEmbedURL)
            : nil

        if strictAssets {
            guard lexLoaded, (!loadRescorer || loadedRescorer != nil) else {
                return nil
            }
        }

        self.fallback = fallback
        self.userMemory = userMemory
        self.enableSubEditBeam = enableSubEditBeam
        self.loadedLexiconBinary = lexLoaded
        self.assetManifestStatus = manifestStatus
        self.usesConditionalEnSpaceHead = {
            switch manifestStatus {
            case .verified(let manifest), .mismatch(let manifest, _):
                return manifest.decoderVersion.lowercased().contains("v3")
            case .missing, .invalidFormat:
                return false
            }
        }()
        self.loadedDecoderBuckets = buckets

        self.idToTok = vocabFile.id_to_tok
        self.idToFirstScalar = firstScalars
        self.tokToID = charMap
        self.spToIDsByKey = spByKey
        self.spToIDSetByKey = spSetByKey
        self.initToIDs = initMap
        self.initToRankByByte = initRankMap
        self.softNeighborsByKey = softByKey
        self.vocabSize = vocabFile.id_to_tok.count

        self.defaultBgLP = defBg
        self.decoderLexicon = mappedLex
        self.vocabScalarMap = WordLatticeDecoder.VocabScalarMap(idToTok: vocabFile.id_to_tok)
        self.rescorer = loadedRescorer
        fallback.decoder.attachDecoderLexicon(mappedLex, vocabMap: self.vocabScalarMap)

        warmup()
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private init?(sharing base: NeuralEngine, fallback: LexiconEngine, userMemory: UserMemory, enableSubEditBeam: Bool, rescorerOverride: NeuralRescorer?) {
        var sharedBuckets: [DecoderBucket] = []
        sharedBuckets.reserveCapacity(base.loadedDecoderBuckets.count)
        for baseBucket in base.loadedDecoderBuckets {
            guard let cloned = DecoderBucket(sharing: baseBucket) else {
                return nil
            }
            sharedBuckets.append(cloned)
        }
        guard !sharedBuckets.isEmpty else { return nil }
        self.fallback = fallback
        self.userMemory = userMemory
        self.rescorer = rescorerOverride
        self.enableSubEditBeam = enableSubEditBeam
        self.loadedLexiconBinary = base.loadedLexiconBinary
        self.assetManifestStatus = base.assetManifestStatus
        self.usesConditionalEnSpaceHead = base.usesConditionalEnSpaceHead
        self.idToTok = base.idToTok
        self.idToFirstScalar = base.idToFirstScalar
        self.tokToID = base.tokToID
        self.spToIDsByKey = base.spToIDsByKey
        self.spToIDSetByKey = base.spToIDSetByKey
        self.initToIDs = base.initToIDs
        self.initToRankByByte = base.initToRankByByte
        self.softNeighborsByKey = base.softNeighborsByKey
        self.vocabSize = base.vocabSize
        self.defaultBgLP = base.defaultBgLP
        self.decoderLexicon = base.decoderLexicon
        self.vocabScalarMap = base.vocabScalarMap
        self.loadedDecoderBuckets = sharedBuckets
        fallback.decoder.attachDecoderLexicon(base.decoderLexicon, vocabMap: base.vocabScalarMap)
    }
    #endif

    /// Lightweight thread-safe rebind sharing loaded CoreML weights/vocab/lexicon with a fresh fallback and UserMemory.
    public func rebinding(fallback: LexiconEngine, userMemory: UserMemory, enableSubEditBeam: Bool? = nil) -> NeuralEngine {
        #if canImport(CoreML)
        return NeuralEngine(
            sharing: self,
            fallback: fallback,
            userMemory: userMemory,
            enableSubEditBeam: enableSubEditBeam ?? self.enableSubEditBeam,
            rescorerOverride: self.rescorer
        ) ?? self
        #else
        return self
        #endif
    }

    /// Atomically attach a newly compiled `NeuralRescorer` onto an already-live `NeuralEngine`.
    public func attaching(rescorer: NeuralRescorer?) -> NeuralEngine {
        #if canImport(CoreML)
        return NeuralEngine(
            sharing: self,
            fallback: self.fallback,
            userMemory: self.userMemory,
            enableSubEditBeam: self.enableSubEditBeam,
            rescorerOverride: rescorer
        ) ?? self
        #else
        return self
        #endif
    }

    // MARK: - InputEngine Feedback Forwarding

    public func recordSelection(rawCode: String, selectedText: String) {
        fallback.recordSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        fallback.revertSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        fallback.forgetSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        fallback.recordSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        fallback.revertSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func recordSelectionsWithFeedback(_ selections: [SelectionFeedbackItem]) {
        fallback.recordSelectionsWithFeedback(selections)
    }

    public func revertSelectionsWithFeedback(_ selections: [SelectionFeedbackItem]) {
        fallback.revertSelectionsWithFeedback(selections)
    }

    public func observeTopicText(_ text: String) {
        fallback.observeTopicText(text)
    }

    func beginForegroundDecode() {
        prewarmStateLock.lock()
        activeForegroundDecodeCount += 1
        prewarmStateLock.unlock()
    }

    func endForegroundDecode() {
        var shouldDispatch = false
        prewarmStateLock.lock()
        if activeForegroundDecodeCount > 0 {
            activeForegroundDecodeCount -= 1
        }
        if activeForegroundDecodeCount == 0,
           pendingPrewarmContext != nil,
           !prewarmScheduled,
           rescorer != nil {
            prewarmScheduled = true
            shouldDispatch = true
        }
        prewarmStateLock.unlock()

        if shouldDispatch, let rescorer {
            dispatchPrewarmLoop(rescorer: rescorer)
        }
    }

    /// Asynchronously pre-compute rescorer Prefix KV-Cache for `precedingText` off the keystroke critical path.
    /// Rapid consecutive commits coalesce so only the latest preceding text is prefilled, and background prefill
    /// yields while a foreground decode is active so it never contends with interactive keystroke scoring.
    public func prewarmContext(_ precedingText: String) {
        guard let rescorer, !precedingText.isEmpty else { return }
        var shouldDispatch = false
        prewarmStateLock.lock()
        pendingPrewarmContext = precedingText
        if !prewarmScheduled && activeForegroundDecodeCount == 0 {
            prewarmScheduled = true
            shouldDispatch = true
        }
        prewarmStateLock.unlock()

        if shouldDispatch {
            dispatchPrewarmLoop(rescorer: rescorer)
        }
    }

    private var isForegroundDecodeActive: Bool {
        prewarmStateLock.lock()
        let active = activeForegroundDecodeCount > 0
        prewarmStateLock.unlock()
        return active
    }

    private func dispatchPrewarmLoop(rescorer: NeuralRescorer) {
        prewarmQueue.async { [weak self, rescorer] in
            while true {
                guard let self else { return }
                let hasPrefillWaiter = rescorer.hasForegroundPrefillWaiter
                self.prewarmStateLock.lock()
                if hasPrefillWaiter || self.activeForegroundDecodeCount > 0 {
                    self.prewarmScheduled = false
                    self.prewarmStateLock.unlock()
                    return
                }
                let nextCtx = self.pendingPrewarmContext
                self.pendingPrewarmContext = nil
                if nextCtx == nil {
                    self.prewarmScheduled = false
                    self.prewarmStateLock.unlock()
                    return
                }
                self.prewarmStateLock.unlock()
                if let ctx = nextCtx {
                    rescorer.prewarmContext(ctx) { [weak self] in
                        guard let self else { return true }
                        return self.isForegroundDecodeActive
                    }
                }
            }
        }
    }
}
