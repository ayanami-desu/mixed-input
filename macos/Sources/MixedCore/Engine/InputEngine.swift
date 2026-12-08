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
        enableFuzzyTyping: Bool = true
    ) {
        self.lexicon = lexicon
        self.gramLM = gramLM
        self.classLM = classLM
        self.adaptiveMemory = adaptiveMemory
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
            let latticeCands = decoder.decode(rawCode: rawCode, context: context, topK: latticeTopK)
            // Rerank the top 10 lattice candidates for sub-millisecond latency & calibrated precision,
            // while preserving all remaining candidates (`11...limit`) for rich multi-page pagination.
            let rerankCount = min(latticeCands.count, 10)
            let headSlice = Array(latticeCands.prefix(rerankCount))
            let rerankedHead: [Candidate]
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
