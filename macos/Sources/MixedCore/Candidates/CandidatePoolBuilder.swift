import Foundation

/// Bitmask recording which upstream generators produced a semantic `PooledCandidate`.
struct CandidateOrigin: OptionSet, Sendable, Equatable {
    let rawValue: UInt8

    static let beam = CandidateOrigin(rawValue: 1 << 0)
    static let lexicon = CandidateOrigin(rawValue: 1 << 1)
    static let hotword = CandidateOrigin(rawValue: 1 << 2)
    static let workspace = CandidateOrigin(rawValue: 1 << 3)
    static let memory = CandidateOrigin(rawValue: 1 << 4)
    static let fuzzy = CandidateOrigin(rawValue: 1 << 5)
}

/// Per-proposal user memory and hotword signals computed once during collection.
struct CandidateUserSignals: Sendable, Equatable {
    let margin: Double
    let topicCache: Double
    let freqCount: Int
    let forgotten: Bool
    let isUserHotword: Bool
    let isExactUserHotword: Bool
    let isWorkspaceSafe: Bool

    static let empty = CandidateUserSignals(
        margin: 0.0,
        topicCache: 0.0,
        freqCount: 0,
        forgotten: false,
        isUserHotword: false,
        isExactUserHotword: false,
        isWorkspaceSafe: false
    )
}

/// Single truthful candidate representation flowing through Collect -> Select -> Rescore -> Score.
///
/// Every score field holds an honest observation (`nil` means unmeasured — never a fabricated anchor
/// or `-1e9` sentinel).
struct PooledCandidate: Sendable, Equatable {
    /// Final surface text after single-pass Pangu spacing and `CanonicalCasingResolver`.
    var text: String
    /// Lowercased semantic deduplication key (`text.lowercased()`).
    let key: String
    let segments: [DecodedSegment]
    let consumed: Int

    /// Honest Stage-1 log-probability from beam search or `DecoderLattice` forced alignment.
    var s1: Double?
    /// Rescorer conditional log-probability (`nil` if not rescored).
    var s2: Double?
    /// Decoder beam lexicon transition score.
    var beamLexScore: Double
    /// Exact full-span dictionary unigram prior (`nil` if not a single-entry verified lexicon match).
    var lexLogP: Double?
    /// Edit distance (`0` = clean exact keystrokes; `>= 1` = 1-edit sub-beam or fuzzy typo rescue).
    var edits: Int
    var origin: CandidateOrigin
    var user: CandidateUserSignals

    // Structural properties derived strictly from `text`.
    let hasEn: Bool
    let hasUnknownEn: Bool
    let cnRatio: Double
    let nSwitches: Int
    let nSpaces: Int
    /// Zero-based rank in `WordLatticeDecoder`'s full-span output (`nil` if not produced by the lattice).
    var latticeRank: Int? = nil

    var isVerifiedLex: Bool { lexLogP != nil }
    var isPureCn: Bool { !hasEn && cnRatio == 1.0 }
    var isClean: Bool { edits == 0 }

    static func structuralStats(of text: String) -> (hasEn: Bool, cnRatio: Double, nSwitches: Int, nSpaces: Int) {
        var cjk = 0
        var total = 0
        var hasEn = false
        var switches = 0
        var spaces = 0
        var lastScript = 0 // 1=CJK, 2=ASCII letter
        for ch in text {
            total += 1
            if ch == " " {
                spaces += 1
            } else if MixedTextFormatter.isCJK(ch) {
                cjk += 1
                if lastScript == 2 { switches += 1 }
                lastScript = 1
            } else if ch.isASCII && ch.isLetter {
                hasEn = true
                if lastScript == 1 { switches += 1 }
                lastScript = 2
            }
        }
        let cnRatio = Double(cjk) / Double(max(1, total))
        return (hasEn, cnRatio, switches, spaces)
    }
}

/// Stage 1 of the clean pipeline: merge Stage-1 beam outputs, LexiconFallback full-span entries,
/// and UserMemory phrases into semantically deduplicated `PooledCandidate`s with single-pass casing and
/// honest `DecoderLattice` forced-alignment scores.
enum CandidatePoolBuilder {
    static func collect(
        rawBeamCands: [NeuralEngine.FsaCandidate],
        fallbackFullSpan: [Candidate],
        rawCode: String,
        rawLower: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        formatter: MixedTextFormatter,
        resolveCasing: (_ text: String, _ segments: [DecodedSegment]?) -> String,
        isMalformedEn: (_ text: String) -> Bool,
        hasUnknownEn: (_ text: String) -> Bool,
        alignWithLattice: (_ text: String) -> (score: Double, lexScore: Double)?
    ) -> [PooledCandidate] {
        let rawHasUpper = rawCode.contains(where: \.isUppercase)
        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasUserMargins = memSnap.hasUserMargins
        let hasActiveTopics = memSnap.hasActiveTopics

        var proposals: [PooledCandidate] = []
        proposals.reserveCapacity(rawBeamCands.count + fallbackFullSpan.count + userBoosts.count)
        var indexByKey: [String: Int] = [:]
        indexByKey.reserveCapacity(rawBeamCands.count + fallbackFullSpan.count)

        @inline(__always)
        func normalizeSurface(_ rawText: String, segments: [DecodedSegment]?) -> String {
            let pangu = formatter.applyPanguSpacing(rawText)
            if pangu.contains(where: { $0.isASCII && $0.isLetter }) {
                let cased = resolveCasing(pangu, segments)
                return cased == pangu ? pangu : formatter.applyPanguSpacing(cased)
            }
            return pangu
        }

        func upsert(
            rawText: String,
            segmentsHint: [DecodedSegment]?,
            consumed: Int,
            s1: Double?,
            beamLexScore: Double,
            lexLogP: Double?,
            edits: Int,
            origin: CandidateOrigin,
            isUserHotword: Bool,
            isExactUserHotword: Bool,
            isWorkspaceSafe: Bool,
            latticeRank: Int? = nil
        ) {
            guard !rawText.isEmpty else { return }
            let surface = normalizeSurface(rawText, segments: segmentsHint)
            guard !surface.isEmpty else { return }
            let key = surface.lowercased()

            if let idx = indexByKey[key] {
                var existing = proposals[idx]
                existing.origin.formUnion(origin)
                if let newRank = latticeRank {
                    existing.latticeRank = existing.latticeRank.map { min($0, newRank) } ?? newRank
                }
                // Prefer the surface form with the higher honest Stage-1 score when deduplicating
                // case-equivalent proposals (preserves `PDF`/`RAM`/`DOM`/`App Store` over low-score lowercase).
                if let newS1 = s1 {
                    if let curS1 = existing.s1 {
                        if edits < existing.edits || (edits == existing.edits && newS1 > curS1) {
                            existing.text = surface
                            existing.s1 = newS1
                            existing.beamLexScore = max(existing.beamLexScore, beamLexScore)
                        }
                    } else {
                        existing.text = surface
                        existing.s1 = newS1
                        existing.beamLexScore = max(existing.beamLexScore, beamLexScore)
                    }
                }
                if edits < existing.edits {
                    existing.edits = edits
                }
                if let newLex = lexLogP {
                    existing.lexLogP = max(existing.lexLogP ?? -1e9, newLex)
                }
                if isUserHotword || isExactUserHotword || isWorkspaceSafe {
                    existing.user = CandidateUserSignals(
                        margin: existing.user.margin,
                        topicCache: existing.user.topicCache,
                        freqCount: existing.user.freqCount,
                        forgotten: existing.user.forgotten,
                        isUserHotword: existing.user.isUserHotword || isUserHotword,
                        isExactUserHotword: existing.user.isExactUserHotword || isExactUserHotword,
                        isWorkspaceSafe: existing.user.isWorkspaceSafe || isWorkspaceSafe
                    )
                }
                proposals[idx] = existing
                return
            }

            let segs = segmentsHint ?? NeuralEngine.buildSegments(text: surface, rawCode: rawCode)
            let stats = PooledCandidate.structuralStats(of: surface)
            let unknownEn = stats.hasEn ? hasUnknownEn(surface) : false

            let forgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: surface)
            // Exact full-span `rawCode` margin only (no sub-segment inheritance that could let
            // high-frequency 2-char tails hijack longer whole words).
            let margin = (!forgotten && edits == 0 && hasUserMargins)
                ? memSnap.contextMarginBonus(
                    rawCode: rawLower,
                    text: surface,
                    precedingText: context.precedingText,
                    appPrior: context.appPrior
                )
                : 0.0
            let topic = (!forgotten && edits == 0 && hasActiveTopics) ? memSnap.cacheBonus(forCandidateText: surface, segments: segs) : 0.0
            let freq = (!forgotten && edits == 0 ? userBoosts[surface]?.count : nil) ?? 0

            let userSignals = CandidateUserSignals(
                margin: margin,
                topicCache: topic,
                freqCount: max(0, freq),
                forgotten: forgotten,
                isUserHotword: isUserHotword,
                isExactUserHotword: isExactUserHotword,
                isWorkspaceSafe: isWorkspaceSafe
            )

            let proposal = PooledCandidate(
                text: surface,
                key: key,
                segments: segs,
                consumed: consumed,
                s1: s1,
                s2: nil,
                beamLexScore: beamLexScore,
                lexLogP: lexLogP,
                edits: edits,
                origin: origin,
                user: userSignals,
                hasEn: stats.hasEn,
                hasUnknownEn: unknownEn,
                cnRatio: stats.cnRatio,
                nSwitches: stats.nSwitches,
                nSpaces: stats.nSpaces,
                latticeRank: latticeRank
            )
            indexByKey[key] = proposals.count
            proposals.append(proposal)
        }

        // 1. Stage-1 neural beam candidates (clean first, then 1-edit sub-beam).
        for fc in rawBeamCands where fc.nEdits == 0 {
            if fc.hasEn && isMalformedEn(fc.text) { continue }
            if fc.hasEn && !rawHasUpper && fc.text.contains(where: MixedTextFormatter.isCJK) {
                if NeuralEngine.endsWithIsolatedSingleAsciiLetter(fc.text) { continue }
                if let tailAscii = NeuralEngine.trailingAsciiAlphaRun(fc.text),
                   tailAscii.count == 2,
                   hasUnknownEn(tailAscii) {
                    continue
                }
            }
            upsert(
                rawText: fc.text,
                segmentsHint: nil,
                consumed: fc.consumedCodeLength,
                s1: fc.decoderScore,
                beamLexScore: fc.lexScore,
                lexLogP: nil,
                edits: 0,
                origin: .beam,
                isUserHotword: fc.isUserHotword,
                isExactUserHotword: fc.isExactUserHotword,
                isWorkspaceSafe: fc.isWorkspaceSafe
            )
        }
        for fc in rawBeamCands where fc.nEdits > 0 {
            if fc.hasEn && isMalformedEn(fc.text) { continue }
            if fc.hasEn && !rawHasUpper && fc.text.contains(where: MixedTextFormatter.isCJK) {
                if NeuralEngine.endsWithIsolatedSingleAsciiLetter(fc.text) { continue }
                if let tailAscii = NeuralEngine.trailingAsciiAlphaRun(fc.text),
                   tailAscii.count == 2,
                   hasUnknownEn(tailAscii) {
                    continue
                }
            }
            upsert(
                rawText: fc.text,
                segmentsHint: nil,
                consumed: fc.consumedCodeLength,
                s1: fc.decoderScore,
                beamLexScore: fc.lexScore,
                lexLogP: nil,
                edits: Int(fc.nEdits),
                origin: [.beam, .fuzzy],
                isUserHotword: fc.isUserHotword,
                isExactUserHotword: fc.isExactUserHotword,
                isWorkspaceSafe: fc.isWorkspaceSafe
            )
        }

        // 2. WordLatticeDecoder full-span entries (verified lexicon, hotwords, safe workspace, fuzzy rescues).
        var fallbackRank = 0
        for fb in fallbackFullSpan where !fb.isPartial && !fb.text.isEmpty && fb.score > -500.0 {
            let isRawPassthroughOov = (fb.text == rawCode && fb.segments.first?.isEnglish == true && hasUnknownEn(fb.text))
            if isRawPassthroughOov { continue }
            let currentLatticeRank = fallbackRank
            fallbackRank += 1
            let isFuzzy = fb.fuzzyPenalty < -0.01
            let isExactSingleLex = fb.consumedCodeLength >= rawCode.count
                && fb.segments.count == 1
                && !isFuzzy
            let isExactHW = fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count

            var origin: CandidateOrigin = .lexicon
            if fb.hasUserHotword { origin.insert(.hotword) }
            if fb.hasWorkspaceSafe { origin.insert(.workspace) }
            if isFuzzy { origin.insert(.fuzzy) }

            upsert(
                rawText: fb.text,
                segmentsHint: fb.segments.isEmpty ? nil : fb.segments,
                consumed: fb.consumedCodeLength,
                s1: nil,
                beamLexScore: 0.0,
                lexLogP: isExactSingleLex ? fb.score : nil,
                edits: isFuzzy ? 1 : 0,
                origin: origin,
                isUserHotword: fb.hasUserHotword,
                isExactUserHotword: isExactHW,
                isWorkspaceSafe: fb.hasWorkspaceSafe,
                latticeRank: currentLatticeRank
            )
        }

        // 3. Explicit 1-shot user-memorized phrases for this `rawCode`.
        for (uText, uRec) in userBoosts where uRec.count > 0 {
            upsert(
                rawText: uText,
                segmentsHint: nil,
                consumed: rawCode.count,
                s1: nil,
                beamLexScore: 0.0,
                lexLogP: nil,
                edits: 0,
                origin: .memory,
                isUserHotword: false,
                isExactUserHotword: false,
                isWorkspaceSafe: false
            )
        }

        // 4. Fill honest Stage-1 scores via lattice forced alignment for every proposal missing `s1`.
        for i in proposals.indices where proposals[i].s1 == nil {
            if let aligned = alignWithLattice(proposals[i].text) {
                proposals[i].s1 = aligned.score
                proposals[i].beamLexScore = aligned.lexScore
            }
        }

        return proposals
    }
}
