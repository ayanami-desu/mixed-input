import Foundation

/// Minimal boundary protocol isolating the macOS IMK shell (`MixedInputApp`) from the decoding engine (`MixedCore`).
/// Keeps keystroke decoding synchronous (<3ms) with zero async race conditions or XPC/IPC overhead.
public protocol InputEngine: Sendable {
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
}

public extension InputEngine {
    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit)
    }

    func revertSelection(rawCode: String, selectedText: String) {}
    func forgetSelection(rawCode: String, selectedText: String) {}

    func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        recordSelection(rawCode: rawCode, selectedText: chosenText)
    }

    func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        revertSelection(rawCode: rawCode, selectedText: chosenText)
    }

    func observeTopicText(_ text: String) {}
}

public struct DecodeStageTimings: Sendable {
    public var dpNs: UInt64 = 0
    public var rerankNs: UInt64 = 0
    public var prefixNs: UInt64 = 0
    public var totalNs: UInt64 { dpNs &+ rerankNs &+ prefixNs }
    public init() {}
}

/// Default single-process mixed Chinese/English input engine backed by `MixedLatticeDecoder`,
/// zero-copy `MmapLexicon` / `RimeGramLM`, unified `UserMemory`, `CandidateReranker`,
/// `CrossLingualClassLM`, and optional `LexiconStore` fallback/overlay.
public final class MixedEngine: InputEngine, @unchecked Sendable {
    public let lexicon: LexiconStore?
    public let mmapLexicon: MmapLexicon?
    public let userMemory: UserMemory?
    public let gramLM: RimeGramLM?
    public let decoder: MixedLatticeDecoder
    public let reranker: CandidateReranker?
    public let classLM: CrossLingualClassLM?
    public let adaptiveMemory: AdaptiveUserMemory?
    public let neuralLM: CoreMLNeuralLM?
    public let neuralLMWeight: Double
    private let needsFallbackAdaptiveSignals: Bool
    private let resolvedUserMemory: UserMemory?

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        gramLM: RimeGramLM? = nil,
        gramWeight: Double = 0.8,
        charGramLM: RimeGramLM? = nil,
        charGramWeight: Double = 0.0,
        beamWidthOverride: Int? = nil,
        enableBeamDeduplication: Bool = true,
        disambiguatorWeights: DisambiguatorWeights? = .default,
        latticeWeights: LogLinearLatticeWeights = .default,
        classLM: CrossLingualClassLM? = .default,
        rerankerModel: RerankerModel? = .default,
        adaptiveMemory: AdaptiveUserMemory? = nil,
        neuralLM: CoreMLNeuralLM? = nil,
        neuralLMWeight: Double = 1.00,
        enableFuzzyTyping: Bool = true
    ) {
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = userMemory
        self.gramLM = gramLM
        self.classLM = classLM
        self.adaptiveMemory = adaptiveMemory
        let resolvedMem = userMemory ?? adaptiveMemory?.backing
        self.resolvedUserMemory = resolvedMem
        self.neuralLM = neuralLM
        self.neuralLMWeight = neuralLMWeight
        self.needsFallbackAdaptiveSignals = resolvedMem != nil
            && (latticeWeights.cacheLMWeight == 0.0 || latticeWeights.userMarginWeight == 0.0)
        self.decoder = MixedLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            mmapLexicon: mmapLexicon,
            userMemory: resolvedMem,
            formatter: formatter,
            gramLM: gramLM,
            gramWeight: gramWeight,
            charGramLM: charGramLM,
            charGramWeight: charGramWeight,
            beamWidthOverride: beamWidthOverride,
            enableBeamDeduplication: enableBeamDeduplication,
            latticeWeights: latticeWeights,
            classLM: classLM,
            adaptiveMemory: adaptiveMemory,
            enableFuzzyTyping: enableFuzzyTyping
        )
        if let rerankerModel, disambiguatorWeights != nil {
            self.reranker = CandidateReranker(
                model: rerankerModel,
                gramLM: gramLM,
                classLM: classLM ?? .default
            )
        } else if let weights = disambiguatorWeights {
            self.reranker = CandidateReranker(
                disambiguatorWeights: weights,
                gramLM: gramLM,
                classLM: classLM ?? .default
            )
        } else {
            self.reranker = nil
        }
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(
        rawCode: String,
        context: TypingContext,
        limit: Int = 15,
        includePrefixes: Bool
    ) -> [Candidate] {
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
        let fullSpan: [Candidate]
        if let reranker {
            let latticeTopK = (includePrefixes && rawCode.count >= 3)
                ? min(max(limit, 10), 12)
                : max(limit, 10)
            let t0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
            let latticeCands = decoder.decode(rawCode: rawCode, context: context, topK: latticeTopK)
            let t1 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
            if let timings { timings.pointee.dpNs = t1 &- t0 }

            let rerankCount = min(latticeCands.count, 10)
            let headSlice = Array(latticeCands.prefix(rerankCount))
            var rerankedHead: [Candidate]
            if needsFallbackAdaptiveSignals, let memSnap = resolvedUserMemory?.snapshot() {
                let hasTopics = memSnap.hasActiveTopics
                let hasMargins = memSnap.hasUserMargins
                rerankedHead = reranker.rerank(
                    candidates: headSlice,
                    context: context,
                    signalsProvider: { cand in
                        let cacheScore = cand.latticeStats?.cacheBonus ?? (
                            hasTopics
                                ? memSnap.cacheBonus(forCandidateText: cand.text, segments: cand.segments)
                                : 0.0
                        )
                        let marginScore = cand.latticeStats?.userContextMargin ?? (
                            hasMargins
                                ? self.userContextMargin(rawCode: rawCode, candidate: cand, context: context, snapshot: memSnap)
                                : 0.0
                        )
                        return RerankerSignals(
                            cacheLMScore: cacheScore,
                            userContextMargin: marginScore,
                            fuzzyPenalty: cand.fuzzyPenalty
                        )
                    },
                    limit: rerankCount
                )
            } else {
                rerankedHead = reranker.rerank(
                    candidates: headSlice,
                    context: context,
                    limit: rerankCount
                )
            }

            if let neuralLM, neuralLMWeight > 0, rawCode.count >= 4, rerankedHead.count >= 2 {
                let topScore = rerankedHead[0].score
                let secondScore = rerankedHead[1].score
                let l1Margin = topScore - secondScore
                // Purely deterministic neural reranking gate (no wall-clock branch):
                // triggers on multi-word/long inputs (`>= 6` keys) or context-conditioned 4-5 key inputs
                // when L1/L2A top candidates remain competitive.
                let hasContext = !context.precedingText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let shouldRunNeural: Bool
                if includePrefixes {
                    shouldRunNeural = (
                        rawCode.count >= 6
                            && l1Margin < 8.0
                            && (rawCode.count % 2 == 0 || l1Margin < 3.5)
                    ) || (hasContext && rawCode.count >= 4 && l1Margin < 4.5)
                } else {
                    shouldRunNeural = (rawCode.count >= 6 && l1Margin < 10.0)
                        || (hasContext && rawCode.count >= 4 && l1Margin < 5.5)
                }
                if shouldRunNeural {
                    let scoreCount = min(rerankedHead.count, neuralLM.batchSize)
                    let texts = rerankedHead.prefix(scoreCount).map(\.text)
                    if let lmScores = neuralLM.scoreCandidates(context: context.precedingText, candidates: texts),
                       lmScores.count == scoreCount,
                       let maxLM = lmScores.max() {
                        var fused: [(cand: Candidate, combined: Double, origIdx: Int)] = []
                        fused.reserveCapacity(scoreCount)
                        for i in 0..<scoreCount {
                            let c = rerankedHead[i]
                            let combined = c.score + neuralLMWeight * (lmScores[i] - maxLM)
                            fused.append((
                                Candidate(
                                    text: c.text,
                                    rawCode: c.rawCode,
                                    score: combined,
                                    source: .disambiguator,
                                    segments: c.segments,
                                    consumedCodeLength: c.consumedCodeLength,
                                    fuzzyPenalty: c.fuzzyPenalty
                                ),
                                combined,
                                i
                            ))
                        }
                        fused.sort {
                            if $0.combined != $1.combined { return $0.combined > $1.combined }
                            return $0.origIdx < $1.origIdx
                        }
                        var updatedHead = fused.map(\.cand)
                        if rerankedHead.count > scoreCount {
                            updatedHead.append(contentsOf: rerankedHead.dropFirst(scoreCount))
                        }
                        rerankedHead = updatedHead
                    }
                }
            }

            if limit <= rerankedHead.count || latticeCands.count <= rerankCount {
                fullSpan = Array(rerankedHead.prefix(limit))
            } else {
                var seen = Set(rerankedHead.map(\.text))
                var combined = rerankedHead
                combined.reserveCapacity(min(limit, latticeCands.count))
                for cand in latticeCands.dropFirst(rerankCount) {
                    if seen.insert(cand.text).inserted {
                        combined.append(cand)
                        if combined.count >= limit { break }
                    }
                }
                fullSpan = combined
            }
            if let timings {
                let t2 = DispatchTime.now().uptimeNanoseconds
                timings.pointee.rerankNs = t2 &- t1
            }
        } else {
            let t0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
            fullSpan = decoder.decode(rawCode: rawCode, context: context, topK: limit)
            if let timings {
                let t1 = DispatchTime.now().uptimeNanoseconds
                timings.pointee.dpNs = t1 &- t0
            }
        }

        guard includePrefixes else { return fullSpan }
        let tp0 = timings != nil ? DispatchTime.now().uptimeNanoseconds : 0
        let out = decoder.interleavePrefixCandidates(
            rawCode: rawCode,
            context: context,
            fullSpanCandidates: fullSpan,
            limit: limit
        )
        if let timings {
            let tp1 = DispatchTime.now().uptimeNanoseconds
            timings.pointee.prefixNs = tp1 &- tp0
        }
        return out
    }

    public func recordSelection(rawCode: String, selectedText: String) {
        if let userMemory {
            userMemory.recordSelection(rawCode: rawCode, selectedText: selectedText)
        } else {
            lexicon?.recordSelection(rawCode: rawCode, selectedText: selectedText)
        }
        decoder.invalidateCache()
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        if let userMemory {
            userMemory.revertSelection(rawCode: rawCode, selectedText: selectedText)
        } else {
            lexicon?.revertSelection(rawCode: rawCode, selectedText: selectedText)
        }
        decoder.invalidateCache()
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        if let userMemory {
            userMemory.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        } else {
            lexicon?.forgetSelection(rawCode: rawCode, selectedText: selectedText)
            adaptiveMemory?.forget(rawCode: rawCode, text: selectedText)
        }
        decoder.invalidateCache()
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        if let userMemory {
            userMemory.recordSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
            decoder.invalidateCache()
            return
        }
        let isScopedShortEnAcronym = adaptiveMemory != nil
            && appPrior != .balanced
            && CandidateReranker.highConflictShortAcronyms.contains(rawCode.lowercased())
            && !chosenText.contains(where: MixedTextFormatter.isCJK)
        if !isScopedShortEnAcronym {
            lexicon?.recordSelection(rawCode: rawCode, selectedText: chosenText)
        }
        adaptiveMemory?.recordSelectionWithFeedback(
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
        if let userMemory {
            userMemory.revertSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
            decoder.invalidateCache()
            return
        }
        let isScopedShortEnAcronym = adaptiveMemory != nil
            && appPrior != .balanced
            && CandidateReranker.highConflictShortAcronyms.contains(rawCode.lowercased())
            && !chosenText.contains(where: MixedTextFormatter.isCJK)
        if !isScopedShortEnAcronym {
            lexicon?.revertSelection(rawCode: rawCode, selectedText: chosenText)
        }
        adaptiveMemory?.revertSelectionFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
        decoder.invalidateCache()
    }

    public func observeTopicText(_ text: String) {
        if let userMemory {
            userMemory.observeTopicText(text)
        } else {
            adaptiveMemory?.observeTopicText(text)
        }
        decoder.invalidateCache()
    }

    private func userContextMargin(
        rawCode: String,
        candidate: Candidate,
        context: TypingContext,
        snapshot: UserMemorySnapshot
    ) -> Double {
        let fullMargin = snapshot.contextMarginBonus(
            rawCode: rawCode,
            text: candidate.text,
            precedingText: context.precedingText,
            appPrior: context.appPrior
        )
        if fullMargin != 0.0 || candidate.segments.count <= 1 {
            return fullMargin
        }
        var segMargin = 0.0
        var prefix = context.precedingText
        let isMultiSyllable = rawCode.count > 2
        for seg in candidate.segments {
            let requireBigramOnly = isMultiSyllable && !seg.isEnglish && seg.rawSlice.count <= 2
            segMargin += snapshot.contextMarginBonus(
                rawCode: seg.rawSlice,
                text: seg.text,
                precedingText: prefix,
                appPrior: context.appPrior,
                bigramOnly: requireBigramOnly
            )
            prefix = String((prefix + seg.text).suffix(64))
        }
        return segMargin
    }
}
