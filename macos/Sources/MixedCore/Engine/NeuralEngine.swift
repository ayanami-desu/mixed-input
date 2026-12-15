import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// End-to-end Streaming Neural IME Engine (Neural Decoder ANE + Bigram-Coupled 4-State FSA + Neural Rescorer ANE).
///
/// Conforms to `InputEngine` as a drop-in neural decoder, reusing `NeuralRescorer`
/// for Stage 2 rescoring and `UserMemory` / `LexiconEngine` for 1-shot user adaptation and >64-char fallback.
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
    public let loadedCalibratorFromFile: Bool
    public let loadedLexiconBinary: Bool
    public let assetManifestStatus: ModelAssetManifestStatus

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
    let initToIDs: [UInt8: [Int]]
    let softNeighborsByKey: [UInt16: [SoftNeighborEntry]]
    let vocabSize: Int

    let defaultBgLP: Double
    let bigramLP: [UInt32: Float]
    let phraseTrie: ReversedPhraseTrie

    let calibrator: CalibratorConfig
    let parallelFallbackQueue = DispatchQueue(label: "io.mixedinput.neural.fallback", qos: .userInteractive)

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
        calibratorOverrideURL: URL? = nil
    ) {
        #if canImport(CoreML)
        let decoderURL = modelDirectory.appendingPathComponent("decoder.mlmodelc")
        let vocabURL = modelDirectory.appendingPathComponent("decoder_vocab.json")
        let lexURL = modelDirectory.appendingPathComponent("decoder_lexicon.bin")
        let calURL = calibratorOverrideURL ?? modelDirectory.appendingPathComponent("calibrator.json")

        let manifestStatus = ModelAssetManifest.loadAndVerify(in: modelDirectory)
        ModelAssetManifest.logIfDegraded(manifestStatus, directory: modelDirectory)
        if strictAssets && !manifestStatus.isHealthyForStrictMode {
            return nil
        }

        guard FileManager.default.fileExists(atPath: decoderURL.path),
              let vocabData = try? Data(contentsOf: vocabURL),
              let vocabFile = try? JSONDecoder().decode(VocabFile.self, from: vocabData) else {
            return nil
        }

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        guard let defaultDecoder = try? MLModel(contentsOf: decoderURL, configuration: cfg),
              let defaultBucket = DecoderBucket(name: "default", model: defaultDecoder) else {
            return nil
        }

        var buckets: [DecoderBucket] = []
        let requiredBuckets: [(name: String, encLen: Int)] = [
            ("f_32", 32),
            ("f_64", 64),
            ("f_128", 128),
        ]
        var seenEncLens = Set<Int>()
        for item in requiredBuckets {
            if item.encLen == defaultBucket.encLen {
                if seenEncLens.insert(defaultBucket.encLen).inserted {
                    defaultBucket.name = item.name
                    buckets.append(defaultBucket)
                }
                continue
            }
            let fnCfg = MLModelConfiguration()
            fnCfg.computeUnits = .cpuAndNeuralEngine
            fnCfg.functionName = item.name
            guard let fnModel = try? MLModel(contentsOf: decoderURL, configuration: fnCfg),
                  let bucket = DecoderBucket(name: item.name, model: fnModel),
                  seenEncLens.insert(bucket.encLen).inserted else {
                return nil
            }
            buckets.append(bucket)
        }
        guard buckets.count == requiredBuckets.count else {
            return nil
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
        for (k, v) in vocabFile.init_to_ids {
            if let b = k.utf8.first {
                initMap[b] = v
            }
        }
        @inline(__always)
        func spKey(_ s: String) -> UInt16? {
            let u = Array(s.utf8)
            guard u.count == 2 else { return nil }
            return (UInt16(u[0]) << 8) | UInt16(u[1])
        }
        var spByKey: [UInt16: [Int]] = [:]
        spByKey.reserveCapacity(vocabFile.sp_to_ids.count)
        for (k, v) in vocabFile.sp_to_ids {
            if let key = spKey(k) { spByKey[key] = v }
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

        let (lexLoaded, defBg, bgDict, phDict) = Self.loadLexiconBinary(url: lexURL)
        let calConfig = (try? Data(contentsOf: calURL)).flatMap { try? JSONDecoder().decode(CalibratorConfig.self, from: $0) }
        let calLoaded = (calConfig != nil)
        let rescorerModelURL = modelDirectory.appendingPathComponent("rescorer.mlmodelc")
        let rescorerTokenizerURL = modelDirectory.appendingPathComponent("rescorer_tokenizer.json")
        let loadedRescorer = NeuralRescorer(modelURL: rescorerModelURL, tokenizerURL: rescorerTokenizerURL)

        if strictAssets {
            guard lexLoaded, calLoaded, loadedRescorer != nil else {
                return nil
            }
        }

        self.fallback = fallback
        self.userMemory = userMemory
        self.enableSubEditBeam = enableSubEditBeam
        self.loadedCalibratorFromFile = calLoaded
        self.loadedLexiconBinary = lexLoaded
        self.assetManifestStatus = manifestStatus
        self.loadedDecoderBuckets = buckets

        self.idToTok = vocabFile.id_to_tok
        self.idToFirstScalar = firstScalars
        self.tokToID = charMap
        self.spToIDsByKey = spByKey
        self.initToIDs = initMap
        self.softNeighborsByKey = softByKey
        self.vocabSize = vocabFile.id_to_tok.count

        self.defaultBgLP = defBg
        self.bigramLP = bgDict
        self.phraseTrie = ReversedPhraseTrie(phrases: phDict)

        if let calConfig {
            self.calibrator = calConfig
        } else {
            self.calibrator = CalibratorConfig()
        }

        self.rescorer = loadedRescorer

        warmup()
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private init?(sharing base: NeuralEngine, fallback: LexiconEngine, userMemory: UserMemory, enableSubEditBeam: Bool) {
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
        self.rescorer = base.rescorer
        self.enableSubEditBeam = enableSubEditBeam
        self.loadedCalibratorFromFile = base.loadedCalibratorFromFile
        self.loadedLexiconBinary = base.loadedLexiconBinary
        self.assetManifestStatus = base.assetManifestStatus
        self.idToTok = base.idToTok
        self.idToFirstScalar = base.idToFirstScalar
        self.tokToID = base.tokToID
        self.spToIDsByKey = base.spToIDsByKey
        self.initToIDs = base.initToIDs
        self.softNeighborsByKey = base.softNeighborsByKey
        self.vocabSize = base.vocabSize
        self.defaultBgLP = base.defaultBgLP
        self.bigramLP = base.bigramLP
        self.phraseTrie = base.phraseTrie
        self.calibrator = base.calibrator
        self.loadedDecoderBuckets = sharedBuckets
    }
    #endif

    /// Lightweight thread-safe rebind sharing loaded CoreML weights/vocab/lexicon with a fresh fallback and UserMemory.
    public func rebinding(fallback: LexiconEngine, userMemory: UserMemory, enableSubEditBeam: Bool? = nil) -> NeuralEngine {
        #if canImport(CoreML)
        return NeuralEngine(
            sharing: self,
            fallback: fallback,
            userMemory: userMemory,
            enableSubEditBeam: enableSubEditBeam ?? self.enableSubEditBeam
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

    public func observeTopicText(_ text: String) {
        fallback.observeTopicText(text)
    }

    // MARK: - Binary Lexicon Loader

    static func loadLexiconBinary(url: URL) -> (Bool, Double, [UInt32: Float], [String: Float]) {
        guard let data = try? Data(contentsOf: url), data.count >= 12 else {
            return (false, -8.5, [:], [:])
        }
        return data.withUnsafeBytes { raw -> (Bool, Double, [UInt32: Float], [String: Float]) in
            // Prebuilt decoder_lexicon.bin on disk uses the "G15L" binary format magic header.
            guard let base = raw.baseAddress,
                  raw[0] == UInt8(ascii: "G"), raw[1] == UInt8(ascii: "1"),
                  raw[2] == UInt8(ascii: "5"), raw[3] == UInt8(ascii: "L") else {
                return (false, -8.5, [:], [:])
            }
            var off = 4
            let defBg = Double(raw.loadUnaligned(fromByteOffset: off, as: Float32.self))
            off += 4
            let nBg = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
            off += 4

            var bgMap: [UInt32: Float] = [:]
            bgMap.reserveCapacity(nBg)
            for _ in 0..<nBg {
                guard off + 8 <= raw.count else { break }
                let k = raw.loadUnaligned(fromByteOffset: off, as: UInt32.self)
                let v = raw.loadUnaligned(fromByteOffset: off + 4, as: Float32.self)
                bgMap[k] = v
                off += 8
            }

            var phMap: [String: Float] = [:]
            if off + 4 <= raw.count {
                let nPh = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                off += 4
                phMap.reserveCapacity(nPh)
                for _ in 0..<nPh {
                    guard off + 2 <= raw.count else { break }
                    let blen = Int(raw.loadUnaligned(fromByteOffset: off, as: UInt16.self))
                    off += 2
                    guard off + blen + 4 <= raw.count else { break }
                    let slice = UnsafeBufferPointer(start: base.advanced(by: off).assumingMemoryBound(to: UInt8.self), count: blen)
                    let word = String(decoding: slice, as: UTF8.self)
                    off += blen
                    let val = raw.loadUnaligned(fromByteOffset: off, as: Float32.self)
                    off += 4
                    phMap[word] = val
                }
            }
            return (true, defBg, bgMap, phMap)
        }
    }
}
