import Foundation
#if canImport(CoreML)
import CoreML
#endif

/// End-to-end Streaming Neural IME Engine (Neural Decoder ANE + Bigram-Coupled 4-State FSA + Neural Rescorer ANE).
///
/// Conforms to `InputEngine` as a drop-in neural decoder, reusing `NeuralRescorer`
/// for Stage 2 rescoring and `UserMemory` / `LexiconEngine` for 1-shot user adaptation and >64-char fallback.
public final class NeuralEngine: InputEngine, @unchecked Sendable {
    static let maxCtx = 40
    static let maxKeys = 64
    static let encLen = 105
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

    let calWeights: [Double]
    let cnHijackMargin: Double
    let parallelFallbackQueue = DispatchQueue(label: "io.mixedinput.neural.fallback", qos: .userInteractive)

    #if canImport(CoreML)
    let decoderModel: MLModel
    let encIDsArray: MLMultiArray
    let shiftIDsArray: MLMultiArray
    let padBiasArray: MLMultiArray
    let inputProvider: MLDictionaryFeatureProvider
    let predictLock = NSLock()
    #endif

    public init?(
        modelDirectory: URL,
        fallback: LexiconEngine,
        userMemory: UserMemory,
        enableSubEditBeam: Bool = true,
        strictAssets: Bool = false
    ) {
        #if canImport(CoreML)
        let decoderURL = modelDirectory.appendingPathComponent("decoder.mlmodelc")
        let vocabURL = modelDirectory.appendingPathComponent("decoder_vocab.json")
        let lexURL = modelDirectory.appendingPathComponent("decoder_lexicon.bin")
        let calURL = modelDirectory.appendingPathComponent("calibrator.json")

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
        guard let loadedDecoder = try? MLModel(contentsOf: decoderURL, configuration: cfg) else {
            return nil
        }

        guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let shArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.encLen)], dataType: .float32),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [
                  "enc_ids": MLFeatureValue(multiArray: encArr),
                  "shift_ids": MLFeatureValue(multiArray: shArr),
                  "pad_bias": MLFeatureValue(multiArray: pbArr),
              ]) else {
            return nil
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
        let calFile = (try? Data(contentsOf: calURL)).flatMap { try? JSONDecoder().decode(CalibratorFile.self, from: $0) }
        let calLoaded = (calFile?.weights.count == 8)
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
        self.decoderModel = loadedDecoder
        self.encIDsArray = encArr
        self.shiftIDsArray = shArr
        self.padBiasArray = pbArr
        self.inputProvider = provider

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

        if let calFile, calLoaded {
            self.calWeights = calFile.weights
            self.cnHijackMargin = calFile.cn_hijack_margin
        } else {
            self.calWeights = [0.767, 0.223, 0.035, 1.098, 0.111, 0.080, 0.030, -0.775]
            self.cnHijackMargin = -2.0
        }

        self.rescorer = loadedRescorer

        warmup()
        #else
        return nil
        #endif
    }

    #if canImport(CoreML)
    private init?(sharing base: NeuralEngine, fallback: LexiconEngine, userMemory: UserMemory, enableSubEditBeam: Bool) {
        guard let encArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let shArr = try? MLMultiArray(shape: [1, NSNumber(value: Self.encLen)], dataType: .int32),
              let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: Self.encLen)], dataType: .float32),
              let provider = try? MLDictionaryFeatureProvider(dictionary: [
                  "enc_ids": MLFeatureValue(multiArray: encArr),
                  "shift_ids": MLFeatureValue(multiArray: shArr),
                  "pad_bias": MLFeatureValue(multiArray: pbArr),
              ]) else {
            return nil
        }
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
        self.calWeights = base.calWeights
        self.cnHijackMargin = base.cnHijackMargin
        self.decoderModel = base.decoderModel
        self.encIDsArray = encArr
        self.shiftIDsArray = shArr
        self.padBiasArray = pbArr
        self.inputProvider = provider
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
