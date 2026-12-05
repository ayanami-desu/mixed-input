import Foundation

/// Minimal boundary protocol isolating the macOS IMK shell (`MixedInputApp`) from the decoding engine (`MixedCore`).
/// Keeps keystroke decoding synchronous (<3ms) with zero async race conditions or XPC/IPC overhead.
public protocol InputEngine: Sendable {
    func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate]
    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate]
    func recordSelection(rawCode: String, selectedText: String)
}

public extension InputEngine {
    func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit)
    }
}

/// Default single-process mixed Chinese/English input engine backed by `MixedLatticeDecoder`,
/// optional zero-copy `RimeGramLM`, `PostLatticeDisambiguator`, and `LexiconStore`.
public final class MixedEngine: InputEngine, @unchecked Sendable {
    public let lexicon: LexiconStore
    public let gramLM: RimeGramLM?
    public let decoder: MixedLatticeDecoder
    public let disambiguator: PostLatticeDisambiguator?

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        gramLM: RimeGramLM? = nil,
        gramWeight: Double = 0.8,
        disambiguatorWeights: DisambiguatorWeights? = .default
    ) {
        self.lexicon = lexicon
        self.gramLM = gramLM
        self.decoder = MixedLatticeDecoder(
            scheme: scheme,
            lexicon: lexicon,
            formatter: formatter,
            gramLM: gramLM,
            gramWeight: gramWeight
        )
        if let weights = disambiguatorWeights {
            self.disambiguator = PostLatticeDisambiguator(weights: weights, gramLM: gramLM)
        } else {
            self.disambiguator = nil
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
        if let disambiguator {
            let latticeTopK = max(limit, 10)
            let latticeCands = decoder.decode(rawCode: rawCode, context: context, topK: latticeTopK)
            // Rerank the top 10 lattice candidates for sub-millisecond latency & calibrated precision,
            // while preserving all remaining candidates (`11...limit`) for rich multi-page pagination.
            let rerankCount = min(latticeCands.count, 10)
            let rerankedHead = disambiguator.rerank(
                candidates: Array(latticeCands.prefix(rerankCount)),
                context: context,
                limit: rerankCount
            )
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
}
