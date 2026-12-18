import Foundation

/// Immutable state fingerprint for safe short-lived prefix/backspace decode caching.
/// Any mutation to `UserMemory`, `LexiconStore` (hotwords/workspace overlay), or engine reload
/// changes the version so stale cached candidates are never served.
public struct EngineCacheVersion: Hashable, Sendable {
    public let engineIdentity: UInt
    public let memoryVersion: UInt64
    public let lexiconVersion: UInt64

    public init(engineIdentity: UInt, memoryVersion: UInt64, lexiconVersion: UInt64) {
        self.engineIdentity = engineIdentity
        self.memoryVersion = memoryVersion
        self.lexiconVersion = lexiconVersion
    }
}

/// Minimal boundary protocol isolating the macOS IMK shell (`MixedInputApp`) from the decoding engine (`MixedCore`).
public protocol InputEngine: Sendable {
    var cacheVersion: EngineCacheVersion? { get }
    func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate]
    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate]
    func recordSelection(rawCode: String, selectedText: String)
    func revertSelection(rawCode: String, selectedText: String)
    func forgetSelection(rawCode: String, selectedText: String)
    func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    )
    func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    )
    func observeTopicText(_ text: String)
    func prewarmContext(_ precedingText: String)
}

public extension InputEngine {
    var cacheVersion: EngineCacheVersion? { nil }
    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit)
    }
    func revertSelection(rawCode: String, selectedText: String) {}
    func forgetSelection(rawCode: String, selectedText: String) {}
    func recordSelectionWithFeedback(rawCode: String, chosenText: String, skippedTopTexts: [String], precedingText: String, appPrior: AppLanguagePrior) {
        recordSelection(rawCode: rawCode, selectedText: chosenText)
    }
    func revertSelectionWithFeedback(rawCode: String, chosenText: String, skippedTopTexts: [String], precedingText: String, appPrior: AppLanguagePrior) {
        revertSelection(rawCode: rawCode, selectedText: chosenText)
    }
    func observeTopicText(_ text: String) {}
    func prewarmContext(_ precedingText: String) {}
}

public struct DecodeStageTimings: Sendable {
    public var dpNs: UInt64 = 0
    public var prefixNs: UInt64 = 0
    public var stage1AneNs: UInt64 = 0
    public var stage1BeamNs: UInt64 = 0
    public var fallbackWaitNs: UInt64 = 0
    public var sanitizeMergeNs: UInt64 = 0
    public var rescorerNs: UInt64 = 0
    public var postRankNs: UInt64 = 0
    public var rescorerStats: RescorerCallStats? = nil

    public var isNeural: Bool {
        stage1AneNs > 0 || stage1BeamNs > 0 || rescorerNs > 0 || postRankNs > 0
    }

    public var totalNs: UInt64 {
        if isNeural {
            return stage1AneNs &+ stage1BeamNs &+ fallbackWaitNs &+ sanitizeMergeNs &+ rescorerNs &+ postRankNs &+ prefixNs
        }
        return dpNs &+ prefixNs
    }

    public init() {}
}

/// Lightweight dictionary + fuzzy-typo fallback engine backed by `LexiconFallbackDecoder`,
/// zero-copy `MmapLexicon`, `LexiconStore` overlay, and unified `UserMemory`.
/// Primary decoding in production is handled by `NeuralEngine`, which uses `LexiconEngine`
/// solely for sub-millisecond single-key, typo rescue, dictionary paging, and prefix interleaving.
public final class LexiconEngine: InputEngine, @unchecked Sendable {
    public let lexicon: LexiconStore?
    public let mmapLexicon: MmapLexicon?
    public let userMemory: UserMemory
    public let decoder: LexiconFallbackDecoder

    public var cacheVersion: EngineCacheVersion? {
        EngineCacheVersion(
            engineIdentity: UInt(bitPattern: ObjectIdentifier(self)),
            memoryVersion: userMemory.snapshot().version,
            lexiconVersion: lexicon?.mutationVersion ?? 0
        )
    }

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        enableFuzzyTyping: Bool = true
    ) {
        let mem = userMemory ?? UserMemory(sqliteURL: nil, hanziToCodes: lexicon?.phoneticMap() ?? [:])
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = mem
        self.decoder = LexiconFallbackDecoder(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: mem,
            formatter: formatter,
            enableFuzzyTyping: enableFuzzyTyping
        )
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15, includePrefixes: Bool) -> [Candidate] {
        decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: nil)
    }

    public func decodeWithTimings(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool = false
    ) -> (candidates: [Candidate], timings: DecodeStageTimings) {
        var timings = DecodeStageTimings()
        let cands = decodeCore(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes, timings: &timings)
        return (cands, timings)
    }

    private func decodeCore(
        rawCode: String,
        context: TypingContext,
        limit: Int,
        includePrefixes: Bool,
        timings: UnsafeMutablePointer<DecodeStageTimings>?
    ) -> [Candidate] {
        let t0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let fullSpan = decoder.decode(rawCode: rawCode, context: context, topK: limit)
        if let timings { timings.pointee.dpNs = DispatchTime.now().uptimeNanoseconds &- t0 }

        guard includePrefixes else { return fullSpan }
        let tp0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let out = decoder.interleavePrefixCandidates(rawCode: rawCode, context: context, fullSpanCandidates: fullSpan, limit: limit)
        if let timings { timings.pointee.prefixNs = DispatchTime.now().uptimeNanoseconds &- tp0 }
        return out
    }

    public func recordSelection(rawCode: String, selectedText: String) {
        userMemory.recordSelection(rawCode: rawCode, selectedText: selectedText)
        decoder.invalidateCache()
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        userMemory.revertSelection(rawCode: rawCode, selectedText: selectedText)
        decoder.invalidateCache()
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        userMemory.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        decoder.invalidateCache()
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        userMemory.recordSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
        decoder.invalidateCache()
    }

    public func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        userMemory.revertSelectionWithFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
        decoder.invalidateCache()
    }

    public func observeTopicText(_ text: String) {
        userMemory.observeTopicText(text)
        decoder.invalidateCache()
    }
}
