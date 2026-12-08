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

/// Default single-process mixed Chinese/English input engine backed by `MixedLatticeDecoder`,
/// optional zero-copy `RimeGramLM`, `NeuralPairwiseReranker`, `CrossLingualClassLM`,
/// `AdaptiveUserMemory`, and `LexiconStore`.
public final class MixedEngine: InputEngine, @unchecked Sendable {
    public let lexicon: LexiconStore
    public let gramLM: RimeGramLM?
    public let decoder: MixedLatticeDecoder
    public let disambiguator: PostLatticeDisambiguator?
    public let reranker: NeuralPairwiseReranker?
    public let classLM: CrossLingualClassLM?
    public let adaptiveMemory: AdaptiveUserMemory?
    public let neuralLM: CoreMLNeuralLM?
    public let neuralLMWeight: Double

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore,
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
        self.gramLM = gramLM
        self.classLM = classLM
        self.adaptiveMemory = adaptiveMemory
        self.neuralLM = neuralLM
        self.neuralLMWeight = neuralLMWeight
        self.decoder = MixedLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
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
        if let weights = disambiguatorWeights {
            let base = PostLatticeDisambiguator(weights: weights, gramLM: gramLM)
            self.disambiguator = base
            if let rerankerModel {
                self.reranker = NeuralPairwiseReranker(
                    model: rerankerModel,
                    baseDisambiguator: base,
                    classLM: classLM ?? .default
                )
            } else {
                self.reranker = nil
            }
        } else {
            self.disambiguator = nil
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
        let fullSpan: [Candidate]
        if reranker != nil || disambiguator != nil {
            // When interleaving prefixes for multi-key streams (n >= 3), `interleavePrefixCandidates` keeps
            // at most Top-8 full-span phrases (n == 3..4) or Top-2 sentences (n >= 5), so cap latticeTopK at 12
            // (keeping beamWidth <= 16 instead of 50) while leaving n <= 2 at full limit for single-syllable pages.
            let latticeTopK = (includePrefixes && rawCode.count >= 3)
                ? min(max(limit, 10), 12)
                : max(limit, 10)
            let l1Start = CFAbsoluteTimeGetCurrent()
            let latticeCands = decoder.decode(rawCode: rawCode, context: context, topK: latticeTopK)
            // Rerank the top 10 lattice candidates for sub-millisecond latency & calibrated precision,
            // while preserving all remaining candidates (`11...limit`) for rich multi-page pagination.
            let rerankCount = min(latticeCands.count, 10)
            let headSlice = Array(latticeCands.prefix(rerankCount))
            var rerankedHead: [Candidate]
            if let reranker {
                let hasTopics = (self.adaptiveMemory?.topicTokenCount() ?? 0) > 0
                let hasMargins = self.adaptiveMemory?.hasUserMargins ?? false
                rerankedHead = reranker.rerank(
                    candidates: headSlice,
                    context: context,
                    signalsProvider: { cand in
                        let cacheScore = hasTopics
                            ? (self.adaptiveMemory?.cacheBonus(
                                forCandidateText: cand.text,
                                segments: cand.segments
                            ) ?? 0.0)
                            : 0.0
                        let marginScore = hasMargins
                            ? self.userContextMargin(
                                rawCode: rawCode,
                                candidate: cand,
                                context: context
                            )
                            : 0.0
                        return RerankerSignals(
                            cacheLMScore: cacheScore,
                            userContextMargin: marginScore,
                            fuzzyPenalty: cand.fuzzyPenalty
                        )
                    },
                    limit: rerankCount
                )
            } else if let disambiguator {
                rerankedHead = disambiguator.rerank(
                    candidates: headSlice,
                    context: context,
                    limit: rerankCount
                )
            } else {
                rerankedHead = headSlice
            }

            if let neuralLM, neuralLMWeight > 0, rawCode.count >= 4, rerankedHead.count >= 2 {
                let topScore = rerankedHead[0].score
                let secondScore = rerankedHead[1].score
                let l1Margin = topScore - secondScore
                // Run synchronous CoreML neural reranking on multi-word/long inputs (`>= 6` keys)
                // or context-conditioned 4-5 key inputs when L1 isn't already overwhelmingly decisive.
                // Contextless 4-5 key 2-char words stay on L1 + user memory so dictionary/forget
                // ordering is never overridden without sentence context.
                let hasContext = !context.precedingText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let l1ElapsedMs = (CFAbsoluteTimeGetCurrent() - l1Start) * 1000.0
                let shouldRunNeural: Bool
                if includePrefixes {
                    // Real-time keystroke budget guard: run synchronous CoreML ANE reranking whenever L1
                    // finished within budget (`<= 3.8 ms`), keeping total streaming P95 strictly <= 8 ms
                    // with zero async ghost-swap flicker.
                    let withinBudget = l1ElapsedMs <= 3.8
                    shouldRunNeural = withinBudget && (
                        (rawCode.count >= 6 && l1Margin < 8.0 && (rawCode.count % 2 == 0 || l1Margin < 3.5))
                            || (hasContext && rawCode.count >= 4 && l1Margin < 4.5)
                    )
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
        } else {
            fullSpan = decoder.decode(rawCode: rawCode, context: context, topK: limit)
        }

        guard includePrefixes else { return fullSpan }
        return decoder.interleavePrefixCandidates(
            rawCode: rawCode,
            context: context,
            fullSpanCandidates: fullSpan,
            limit: limit
        )
    }

    public func recordSelection(rawCode: String, selectedText: String) {
        lexicon.recordSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        lexicon.revertSelection(rawCode: rawCode, selectedText: selectedText)
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        lexicon.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        adaptiveMemory?.forget(rawCode: rawCode, text: selectedText)
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        let isScopedShortEnAcronym = adaptiveMemory != nil
            && appPrior != .balanced
            && PostLatticeDisambiguator.highConflictShortAcronyms.contains(rawCode.lowercased())
            && !chosenText.contains(where: MixedTextFormatter.isCJK)
        if !isScopedShortEnAcronym {
            lexicon.recordSelection(rawCode: rawCode, selectedText: chosenText)
        }
        adaptiveMemory?.recordSelectionWithFeedback(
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
        skippedTopTexts: [String] = [],
        precedingText: String = "",
        appPrior: AppLanguagePrior = .balanced
    ) {
        let isScopedShortEnAcronym = adaptiveMemory != nil
            && appPrior != .balanced
            && PostLatticeDisambiguator.highConflictShortAcronyms.contains(rawCode.lowercased())
            && !chosenText.contains(where: MixedTextFormatter.isCJK)
        if !isScopedShortEnAcronym {
            lexicon.revertSelection(rawCode: rawCode, selectedText: chosenText)
        }
        adaptiveMemory?.revertSelectionFeedback(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
    }

    public func observeTopicText(_ text: String) {
        adaptiveMemory?.observeTopicText(text)
    }

    private func userContextMargin(
        rawCode: String,
        candidate: Candidate,
        context: TypingContext
    ) -> Double {
        guard let adaptiveMemory else { return 0.0 }
        let fullMargin = adaptiveMemory.contextMarginBonus(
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
            segMargin += adaptiveMemory.contextMarginBonus(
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
