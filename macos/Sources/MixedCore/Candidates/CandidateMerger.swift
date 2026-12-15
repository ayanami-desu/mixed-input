import Foundation

public struct CandidateHotwordFlags: Sendable, Equatable {
    public let isUserHotword: Bool
    public let isExactUserHotword: Bool
    public let isWorkspaceSafe: Bool

    public init(isUserHotword: Bool, isExactUserHotword: Bool, isWorkspaceSafe: Bool) {
        self.isUserHotword = isUserHotword
        self.isExactUserHotword = isExactUserHotword
        self.isWorkspaceSafe = isWorkspaceSafe
    }
}

struct CandidateMergeResult {
    let mergedFsa: [NeuralEngine.FsaCandidate]
    let verifiedLexiconFullSpan: Set<String>
    let lexiconPriorByText: [String: Double]
    let fallbackHotwordByText: [String: CandidateHotwordFlags]
    let enableTypoRescue: Bool
    let topNonForgotten: NeuralEngine.FsaCandidate
    let topWasForgotten: Bool
    let bestCnDecoder: Double
    let bestEnDecoder: Double
    let decoderEnMargin: Double
    let top1IsPureCn: Bool
    let hasFullSpanCandidate: Bool
    let stage1DecoderScoreByText: [String: Double]
    let languageIntent: LanguageIntentEstimate
}

/// Pure, unit-testable candidate pool merger combining Stage-1 FSA beams, `LexiconFallbackDecoder`
/// full-span lookups, user hotwords, user memory / topic cache hits, 1-edit sub-beams, and
/// full-span ordering guarantees within the Stage-2 rescorer batch budget.
enum CandidateMerger {
    private enum ScriptMix: Equatable {
        case pureCn
        case pureEn
        case mixed
    }

    private static func scriptMix(of text: String, hasEn: Bool) -> ScriptMix {
        let hasCjk = text.contains(where: MixedTextFormatter.isCJK)
        if hasEn && hasCjk { return .mixed }
        if hasEn { return .pureEn }
        return .pureCn
    }

    private static func hasMultiCharAsciiToken(_ text: String) -> Bool {
        var run = 0
        for ch in text {
            if ch.isASCII && ch.isLetter {
                run += 1
                if run >= 2 { return true }
            } else {
                run = 0
            }
        }
        return false
    }

    /// Build 1-CJK-character wildcard templates for strings with `>= 3` characters
    /// so candidates differing by only a single CJK character at the same position
    /// (e.g. `书/树/数/述系统类型系统`) share a common template key.
    private static func singleCjkDiffTemplates(of text: String) -> [String] {
        let chars = Array(text)
        guard chars.count >= 3 else { return [] }
        var templates: [String] = []
        templates.reserveCapacity(chars.count)
        for i in 0..<chars.count where MixedTextFormatter.isCJK(chars[i]) {
            var copy = chars
            copy[i] = "\u{0000}"
            templates.append(String(copy))
        }
        return templates
    }

    /// Limit candidates differing by only 1 CJK character at the same position to at most
    /// `maxVariantsPerTemplate` within the Stage-2 rescorer head (`headLimit`), deferring excess
    /// homophones behind clean full-span diverse hypotheses while never deleting candidates.
    static func applyHomophoneDiversityCap(
        _ candidates: [NeuralEngine.FsaCandidate],
        headLimit: Int,
        rawCodeLength: Int,
        topScore: Double,
        maxVariantsPerTemplate: Int = 2,
        hasUnknownEn: (String) -> Bool
    ) -> [NeuralEngine.FsaCandidate] {
        guard rawCodeLength >= 5,
              candidates.count > maxVariantsPerTemplate,
              headLimit > maxVariantsPerTemplate else {
            return candidates
        }
        var selected: [NeuralEngine.FsaCandidate] = []
        selected.reserveCapacity(headLimit)
        var deferred: [NeuralEngine.FsaCandidate] = []
        var tailOverflow: [NeuralEngine.FsaCandidate] = []
        var templateCounts: [String: Int] = [:]
        templateCounts.reserveCapacity(headLimit * 8)

        var scanIdx = 0
        while scanIdx < candidates.count && selected.count < headLimit {
            let fc = candidates[scanIdx]
            scanIdx += 1
            let templates = singleCjkDiffTemplates(of: fc.text)
            let hitsCap = !templates.isEmpty && templates.contains(where: { templateCounts[$0, default: 0] >= maxVariantsPerTemplate })
            if hitsCap {
                deferred.append(fc)
                continue
            }
            if !deferred.isEmpty {
                let isCleanDiversePull = fc.consumedCodeLength >= rawCodeLength
                    && (!fc.hasEn || !hasUnknownEn(fc.text))
                    && fc.decoderScore >= topScore - 5.5
                if !isCleanDiversePull {
                    tailOverflow.append(fc)
                    continue
                }
            }
            selected.append(fc)
            for tmpl in templates {
                templateCounts[tmpl, default: 0] += 1
            }
        }

        // Backfill remaining head slots from deferred homophones if diverse hypotheses did not fill `headLimit`.
        var deferredIdx = 0
        while selected.count < headLimit && deferredIdx < deferred.count {
            selected.append(deferred[deferredIdx])
            deferredIdx += 1
        }

        var result: [NeuralEngine.FsaCandidate] = []
        result.reserveCapacity(candidates.count)
        result.append(contentsOf: selected)
        if deferredIdx < deferred.count {
            result.append(contentsOf: deferred[deferredIdx...])
        }
        if !tailOverflow.isEmpty {
            result.append(contentsOf: tailOverflow)
        }
        if scanIdx < candidates.count {
            result.append(contentsOf: candidates[scanIdx...])
        }
        return result
    }

    static func merge(
        fsaCands: [NeuralEngine.FsaCandidate],
        subEditFsa: [NeuralEngine.FsaCandidate],
        fallbackFullSpan: [Candidate],
        rawCode: String,
        rawLower: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        rescorerBudget: Int,
        hasUnknownEn: (String) -> Bool,
        userContextMargin: (_ rawCode: String, _ text: String, _ segments: [DecodedSegment]) -> Double
    ) -> CandidateMergeResult {
        precondition(!fsaCands.isEmpty, "CandidateMerger.merge requires non-empty fsaCands")

        // Build exact single-entry verified lexicon set & corpus unigram prior map.
        // Exclude synthetic `-999.0` raw-passthrough sentinels while keeping genuine dictionary
        // English words whose surface text equals `rawCode` (e.g. `name`, `code`, `key`).
        var verifiedLexiconFullSpan = Set<String>()
        verifiedLexiconFullSpan.reserveCapacity(fallbackFullSpan.count)
        var lexiconPriorByText: [String: Double] = [:]
        lexiconPriorByText.reserveCapacity(fallbackFullSpan.count)
        for fb in fallbackFullSpan where !fb.isPartial
            && fb.consumedCodeLength >= rawCode.count
            && fb.segments.count == 1
            && fb.fuzzyPenalty >= -0.01
            && !fb.text.isEmpty
            && fb.score > -500.0
        {
            if fb.text == rawCode && fb.segments.first?.isEnglish == true && hasUnknownEn(fb.text) {
                continue
            }
            verifiedLexiconFullSpan.insert(fb.text)
            if let prev = lexiconPriorByText[fb.text] {
                if fb.score > prev { lexiconPriorByText[fb.text] = fb.score }
            } else {
                lexiconPriorByText[fb.text] = fb.score
            }
        }

        let userBoosts = memSnap.userFreqBoosts(for: rawLower)
        let hasForgotten = memSnap.hasForgotten
        let hasActiveTopics = memSnap.hasActiveTopics
        let hasUserMargins = memSnap.hasUserMargins
        let isOddLong = (rawCode.count >= 3 && rawCode.count % 2 == 1)
        let precedingEndsWithCJK = context.precedingText.last.map(MixedTextFormatter.isCJK) ?? false

        let isNotForgotten: (NeuralEngine.FsaCandidate) -> Bool = { fc in
            !(hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fc.text))
        }
        let bestCnDecoder = fsaCands.first(where: { !$0.hasEn && isNotForgotten($0) })?.decoderScore ?? -1e9
        let bestEnDecoder = fsaCands.first(where: { $0.hasEn && isNotForgotten($0) })?.decoderScore ?? -1e9
        let decoderEnMargin = bestEnDecoder - bestCnDecoder
        let topNonForgotten = fsaCands.first(where: isNotForgotten) ?? fsaCands[0]
        let topWasForgotten = hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fsaCands[0].text)
        let top1IsPureCn = !topNonForgotten.hasEn && isNotForgotten(topNonForgotten)
        let top1HasOovEn = topNonForgotten.hasEn && hasUnknownEn(topNonForgotten.text)
        let top1LowConfidence = (topNonForgotten.decoderScore / Double(max(1, rawCode.count))) < -2.2
        let hasConfidentShiftEnTop1 = SafetyPolicy.hasExplicitMultiUpperRun(rawCode)
            && topNonForgotten.hasEn
            && !top1HasOovEn
            && !top1LowConfidence
            && (bestCnDecoder < bestEnDecoder - 3.0)

        let fallbackTopIsFuzzy = (fallbackFullSpan.first?.fuzzyPenalty ?? 0.0) < -0.01
        let hasFallbackFuzzy = fallbackTopIsFuzzy || fallbackFullSpan.prefix(4).contains(where: { $0.fuzzyPenalty < -0.01 })
        let hasCleanFallbackForOov = top1HasOovEn && fallbackFullSpan.prefix(4).contains(where: {
            !$0.isPartial && !hasUnknownEn($0.text)
        })
        let enableTypoRescue = !hasConfidentShiftEnTop1 && (
            fallbackTopIsFuzzy
                || (hasFallbackFuzzy && (top1HasOovEn || top1LowConfidence))
                || hasCleanFallbackForOov
        )

        var existingFsaByText: [String: NeuralEngine.FsaCandidate] = [:]
        var stage1DecoderScoreByText: [String: Double] = [:]
        existingFsaByText.reserveCapacity(fsaCands.count)
        stage1DecoderScoreByText.reserveCapacity(fsaCands.count)
        for fc in fsaCands {
            if existingFsaByText[fc.text] == nil {
                existingFsaByText[fc.text] = fc
                stage1DecoderScoreByText[fc.text] = fc.decoderScore
            }
        }

        let isDenseFourKey = (rawCode.count == 4 && verifiedLexiconFullSpan.count >= 3 && !enableTypoRescue)
        let rawNonForgottenFsa = hasForgotten ? fsaCands.filter(isNotForgotten) : fsaCands
        let nonForgottenFsa = applyHomophoneDiversityCap(
            rawNonForgottenFsa,
            headLimit: min(rescorerBudget, rawNonForgottenFsa.count),
            rawCodeLength: rawCode.count,
            topScore: topNonForgotten.decoderScore,
            maxVariantsPerTemplate: 2,
            hasUnknownEn: hasUnknownEn
        )
        let forgottenFsa = hasForgotten ? fsaCands.filter { !isNotForgotten($0) } : []

        let hasExactLexEn = fallbackFullSpan.contains(where: {
            !$0.isPartial
                && verifiedLexiconFullSpan.contains($0.text)
                && $0.text.contains(where: { $0.isASCII && $0.isLetter })
                && !hasUnknownEn($0.text)
        })
        let hasExactLexCn = fallbackFullSpan.contains(where: {
            !$0.isPartial
                && verifiedLexiconFullSpan.contains($0.text)
                && $0.text.allSatisfy(MixedTextFormatter.isCJK)
        })
        let hasUserEnMemory = userBoosts.keys.contains(where: { $0.contains(where: { $0.isASCII && $0.isLetter }) })
        let hasActiveEnTopic = hasActiveTopics && fallbackFullSpan.prefix(6).contains(where: { fb in
            fb.text.contains(where: { $0.isASCII && $0.isLetter })
                && memSnap.cacheBonus(forCandidateText: fb.text, segments: fb.segments) > 0.25
        })
        let hasWorkspaceEnMatch = fallbackFullSpan.prefix(8).contains(where: {
            $0.hasWorkspaceSafe && $0.text.contains(where: { $0.isASCII && $0.isLetter })
        })
        let languageIntent = LanguageIntentClassifier.estimate(LanguageIntentInputs(
            rawCode: rawCode,
            precedingText: context.precedingText,
            appPrior: context.appPrior,
            hasExactLexiconEn: hasExactLexEn,
            hasExactLexiconCn: hasExactLexCn,
            hasUserEnMemory: hasUserEnMemory,
            hasActiveEnTopic: hasActiveEnTopic,
            hasWorkspaceEnMatch: hasWorkspaceEnMatch,
            stage1EnMargin: (bestEnDecoder > -1e8 && bestCnDecoder > -1e8) ? decoderEnMargin : nil
        ))

        let headKeep = isDenseFourKey
            ? min(3, nonForgottenFsa.count)
            : (enableTypoRescue ? min(3, nonForgottenFsa.count) : min(5, nonForgottenFsa.count))

        // Preserve `bypassHijackGuard` on any verified exact head candidate if Stage-1's top hypothesis was forgotten.
        var mergedFsa = nonForgottenFsa.enumerated().map { idx, fc -> NeuralEngine.FsaCandidate in
            if idx < headKeep && topWasForgotten && verifiedLexiconFullSpan.contains(fc.text) && !fc.bypassHijackGuard {
                return NeuralEngine.FsaCandidate(
                    text: fc.text,
                    decoderScore: fc.decoderScore,
                    lexScore: fc.lexScore,
                    hasEn: fc.hasEn,
                    nSwitches: fc.nSwitches,
                    nSpaces: fc.nSpaces,
                    cnRatio: fc.cnRatio,
                    consumedCodeLength: fc.consumedCodeLength,
                    isTypoRescue: fc.isTypoRescue,
                    bypassHijackGuard: true,
                    isUserHotword: fc.isUserHotword,
                    isExactUserHotword: fc.isExactUserHotword,
                    isWorkspaceSafe: fc.isWorkspaceSafe,
                    nEdits: fc.nEdits
                )
            }
            return fc
        }
        var headSeen = Set(mergedFsa.prefix(headKeep).map(\.text))
        var injected: [NeuralEngine.FsaCandidate] = []
        let maxInject = (isDenseFourKey || enableTypoRescue)
            ? min(5, max(2, rescorerBudget - headKeep))
            : min(4, max(2, rescorerBudget - headKeep))

        func safeAnchor(forHasEn fbHasEn: Bool, fallbackOffset: Double) -> Double {
            let matching = fbHasEn ? bestEnDecoder : bestCnDecoder
            if matching > -1e8 { return matching - fallbackOffset }
            return topNonForgotten.decoderScore - fallbackOffset
        }

        func makeInjectedFsa(
            from fb: Candidate,
            decoderScore: Double,
            lexScore: Double,
            isTypoRescue: Bool = false,
            bypassHijackGuard: Bool = false,
            isUserHotword: Bool = false,
            isExactUserHotword: Bool = false,
            isWorkspaceSafe: Bool = false
        ) -> NeuralEngine.FsaCandidate {
            if let existing = existingFsaByText[fb.text] {
                return NeuralEngine.FsaCandidate(
                    text: existing.text,
                    decoderScore: max(existing.decoderScore, decoderScore),
                    lexScore: existing.lexScore,
                    hasEn: existing.hasEn,
                    nSwitches: existing.nSwitches,
                    nSpaces: existing.nSpaces,
                    cnRatio: existing.cnRatio,
                    consumedCodeLength: existing.consumedCodeLength,
                    isTypoRescue: isTypoRescue || existing.isTypoRescue,
                    bypassHijackGuard: bypassHijackGuard || existing.bypassHijackGuard,
                    isUserHotword: isUserHotword || existing.isUserHotword,
                    isExactUserHotword: isExactUserHotword || existing.isExactUserHotword,
                    isWorkspaceSafe: isWorkspaceSafe || existing.isWorkspaceSafe
                )
            }
            let cjkCount = fb.text.filter(MixedTextFormatter.isCJK).count
            let cnRatio = Double(cjkCount) / Double(max(1, fb.text.count))
            let hasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
            var switches = 0
            var lastScr = 0
            for ch in fb.text {
                if MixedTextFormatter.isCJK(ch) {
                    if lastScr == 2 { switches += 1 }
                    lastScr = 1
                } else if ch.isASCII && ch.isLetter {
                    if lastScr == 1 { switches += 1 }
                    lastScr = 2
                }
            }
            let nSpaces = fb.text.filter { $0 == " " }.count
            return NeuralEngine.FsaCandidate(
                text: fb.text,
                decoderScore: decoderScore,
                lexScore: lexScore,
                hasEn: hasEn,
                nSwitches: switches,
                nSpaces: nSpaces,
                cnRatio: cnRatio,
                consumedCodeLength: fb.consumedCodeLength,
                isTypoRescue: isTypoRescue,
                bypassHijackGuard: bypassHijackGuard,
                isUserHotword: isUserHotword,
                isExactUserHotword: isExactUserHotword,
                isWorkspaceSafe: isWorkspaceSafe
            )
        }

        // Priority 1: Typo / transpose / English SymSpell rescues
        if enableTypoRescue {
            var typoCount = 0
            for fb in fallbackFullSpan.prefix(8) where !fb.isPartial {
                guard !hasUnknownEn(fb.text) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let fuzzyAdj = fb.fuzzyPenalty < -0.01 ? (0.10 * max(fb.fuzzyPenalty, -6.0)) : 0.0
                let fbIsActualTypoRescue = (fb.fuzzyPenalty < -0.01) || top1HasOovEn
                let baseDecoderScore = topNonForgotten.decoderScore - (top1HasOovEn ? 0.25 : 0.55) + fuzzyAdj - Double(typoCount) * 0.20
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: baseDecoderScore,
                    lexScore: 0.6,
                    isTypoRescue: fbIsActualTypoRescue,
                    bypassHijackGuard: fbIsActualTypoRescue,
                    isUserHotword: fb.hasUserHotword,
                    isExactUserHotword: fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count,
                    isWorkspaceSafe: fb.hasWorkspaceSafe
                ))
                typoCount += 1
                if typoCount >= 4 || injected.count >= maxInject { break }
            }
        }

        // Priority 1.5: First-class user hotwords & safe workspace identifiers
        let fallbackHotwordByText: [String: CandidateHotwordFlags] = {
            var map: [String: CandidateHotwordFlags] = [:]
            for fb in fallbackFullSpan where !fb.isPartial && (fb.hasUserHotword || fb.hasWorkspaceSafe) {
                let exactHW = fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
                if let prev = map[fb.text] {
                    map[fb.text] = CandidateHotwordFlags(
                        isUserHotword: prev.isUserHotword || fb.hasUserHotword,
                        isExactUserHotword: prev.isExactUserHotword || exactHW,
                        isWorkspaceSafe: prev.isWorkspaceSafe || fb.hasWorkspaceSafe
                    )
                } else {
                    map[fb.text] = CandidateHotwordFlags(
                        isUserHotword: fb.hasUserHotword,
                        isExactUserHotword: exactHW,
                        isWorkspaceSafe: fb.hasWorkspaceSafe
                    )
                }
            }
            return map
        }()
        if injected.count < maxInject {
            var hwInjected = 0
            for fb in fallbackFullSpan.prefix(12) where !fb.isPartial && (fb.hasUserHotword || fb.hasWorkspaceSafe) {
                guard injected.count < maxInject else { break }
                guard headSeen.insert(fb.text).inserted else { continue }
                let isExactHW = fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count
                let anchor = fb.hasUserHotword
                    ? (topNonForgotten.decoderScore - 0.15 - Double(hwInjected) * 0.12)
                    : (topNonForgotten.decoderScore - 0.45 - Double(hwInjected) * 0.12)
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: anchor,
                    lexScore: 0.8,
                    isTypoRescue: false,
                    bypassHijackGuard: true,
                    isUserHotword: fb.hasUserHotword,
                    isExactUserHotword: isExactHW,
                    isWorkspaceSafe: fb.hasWorkspaceSafe
                ))
                hwInjected += 1
                if hwInjected >= 3 { break }
            }
        }

        // Priority 2: User-memory / TopicCache / englishHeavy short-EN hits missing from decoder head
        // Reserve 1 injection slot when fallback's top full-span candidate is pure CJK missing from head,
        // unless Stage-1 already produced a confident English/mixed Top-1 honoring explicit Shift-uppercase runs.
        let topFallbackPureCnText: String? = hasConfidentShiftEnTop1 ? nil : fallbackFullSpan.first(where: {
            !$0.isPartial
                && $0.consumedCodeLength >= rawCode.count
                && !(hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: $0.text))
                && $0.text.allSatisfy(MixedTextFormatter.isCJK)
        }).flatMap { headSeen.contains($0.text) ? nil : $0.text }
        let priority2Limit = (topFallbackPureCnText != nil && maxInject > 1) ? (maxInject - 1) : maxInject
        if injected.count < priority2Limit {
            let headMaxCache: Double = hasActiveTopics
                ? (mergedFsa.prefix(headKeep).map {
                    memSnap.cacheBonus(forCandidateText: $0.text, segments: NeuralEngine.buildSegments(text: $0.text, rawCode: rawCode))
                }.max() ?? 0.0)
                : 0.0
            for (fbRank, fb) in fallbackFullSpan.prefix(14).enumerated() where !fb.isPartial {
                guard injected.count < priority2Limit else { break }
                let fbSegs = fb.segments.isEmpty ? NeuralEngine.buildSegments(text: fb.text, rawCode: rawCode) : fb.segments
                let uMargin = hasUserMargins ? userContextMargin(rawLower, fb.text, fbSegs) : 0.0
                let tCache = hasActiveTopics ? memSnap.cacheBonus(forCandidateText: fb.text, segments: fbSegs) : 0.0
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                let isEnHeavyMatch = context.appPrior == .englishHeavy
                    && rawCode.count <= 6
                    && fbHasEn
                    && fb.segments.count == 1
                    && !hasUnknownEn(fb.text)
                let hasUserFreq = userBoosts[fb.text] != nil
                let isBetterTopicHit = tCache > 0.25 && (tCache > headMaxCache + 0.05 || fbRank < 4)

                if uMargin > 0.25 || isBetterTopicHit || isEnHeavyMatch || hasUserFreq {
                    guard headSeen.insert(fb.text).inserted else { continue }
                    let isStrongMemoryHit = (uMargin > 0.25 || hasUserFreq)
                    let allowTopicHijackBypass = isBetterTopicHit && (!fbHasEn || fb.segments.count == 1)
                    let refDecoderScore = isStrongMemoryHit
                        ? (topNonForgotten.decoderScore - 0.35)
                        : safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.55)
                    injected.append(makeInjectedFsa(
                        from: fb,
                        decoderScore: refDecoderScore - Double(injected.count) * 0.15,
                        lexScore: 0.5,
                        isTypoRescue: false,
                        bypassHijackGuard: isStrongMemoryHit || (isEnHeavyMatch && !precedingEndsWithCJK) || allowTopicHijackBypass || fb.hasUserHotword || fb.hasWorkspaceSafe,
                        isUserHotword: fb.hasUserHotword,
                        isExactUserHotword: fb.segments.count == 1 && fb.hasUserHotword && fb.consumedCodeLength >= rawCode.count,
                        isWorkspaceSafe: fb.hasWorkspaceSafe
                    ))
                }
            }
        }

        // Priority 3: Odd-length full-span CJK prefix words
        if isOddLong && rawCode.count <= 9 && injected.count < maxInject {
            let cnAnchor = safeAnchor(forHasEn: false, fallbackOffset: 0.25)
            var oddCount = 0
            for fb in fallbackFullSpan.prefix(8) where !fb.isPartial && fb.consumedCodeLength == rawCode.count {
                guard fb.text.contains(where: MixedTextFormatter.isCJK) else { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: cnAnchor - Double(oddCount) * 0.18,
                    lexScore: 0.7,
                    isTypoRescue: false,
                    bypassHijackGuard: false
                ))
                oddCount += 1
                if oddCount >= 2 || injected.count >= maxInject { break }
            }
        }

        // Priority 4: Verified dictionary full-span backup + 1-slot distinct-script EN protection.
        // Ensure at most 1 clean full-span candidate containing an exact dictionary English token
        // (with script mix differing from top-1) enters the Stage-2 rescorer budget strictly AFTER
        // `topFallbackPureCnText` and survives `subEditFsa` insertion.
        var protectedEnText: String? = nil
        if injected.count < maxInject && rawCode.count >= 2 {
            let maxBackup = isDenseFourKey ? (maxInject - injected.count) : 2
            var backupCount = 0
            if rawCode.count <= 4 {
                let hasVerifiedEnInHead = mergedFsa.prefix(headKeep).contains(where: {
                    $0.hasEn && verifiedLexiconFullSpan.contains($0.text) && !hasUnknownEn($0.text)
                }) || injected.contains(where: {
                    $0.hasEn && verifiedLexiconFullSpan.contains($0.text) && !hasUnknownEn($0.text)
                })
                if !hasVerifiedEnInHead,
                   let exactEnFb = fallbackFullSpan.first(where: {
                       !$0.isPartial
                           && verifiedLexiconFullSpan.contains($0.text)
                           && $0.text.contains(where: { $0.isASCII && $0.isLetter })
                           && !hasUnknownEn($0.text)
                   }),
                   !(hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: exactEnFb.text)),
                   headSeen.insert(exactEnFb.text).inserted
                {
                    let matchingScores = fsaCands.prefix(6).filter { $0.hasEn && isNotForgotten($0) }.map(\.decoderScore)
                    let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: true, fallbackOffset: 0.0)) - 0.75
                    injected.append(makeInjectedFsa(
                        from: exactEnFb,
                        decoderScore: decoderFloor,
                        lexScore: 0.5,
                        isTypoRescue: false,
                        bypassHijackGuard: topWasForgotten
                    ))
                    protectedEnText = exactEnFb.text
                    backupCount += 1
                }
            }

            if let topCnText = topFallbackPureCnText,
               backupCount < maxBackup,
               injected.count < maxInject,
               let cnFb = fallbackFullSpan.first(where: { !$0.isPartial && $0.text == topCnText }),
               headSeen.insert(cnFb.text).inserted
            {
                let matchingScores = fsaCands.prefix(6).filter { !$0.hasEn && isNotForgotten($0) }.map(\.decoderScore)
                let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: false, fallbackOffset: 0.0)) - 0.75
                injected.append(makeInjectedFsa(
                    from: cnFb,
                    decoderScore: decoderFloor - Double(backupCount) * 0.25,
                    lexScore: 0.5,
                    isTypoRescue: false,
                    bypassHijackGuard: false
                ))
                backupCount += 1
            }

            if rawCode.count > 4 {
                let top1ScriptMix = scriptMix(of: topNonForgotten.text, hasEn: topNonForgotten.hasEn)
                let rawHasSpace = rawCode.contains(" ")
                func isCleanDistinctScriptEn(text: String, hasEn: Bool, cnRatio: Double, nSpaces: Int, consumed: Int) -> Bool {
                    hasEn
                        && consumed >= rawCode.count
                        && scriptMix(of: text, hasEn: hasEn) != top1ScriptMix
                        && hasMultiCharAsciiToken(text)
                        && !hasUnknownEn(text)
                        && !(cnRatio == 0.0 && nSpaces > 0 && !rawHasSpace)
                }

                let hasDistinctEnInHead = mergedFsa.prefix(headKeep).contains(where: {
                    isCleanDistinctScriptEn(text: $0.text, hasEn: $0.hasEn, cnRatio: $0.cnRatio, nSpaces: $0.nSpaces, consumed: $0.consumedCodeLength)
                })
                if !hasDistinctEnInHead {
                    if let existingInjectedEn = injected.first(where: {
                        isCleanDistinctScriptEn(text: $0.text, hasEn: $0.hasEn, cnRatio: $0.cnRatio, nSpaces: $0.nSpaces, consumed: $0.consumedCodeLength)
                    }) {
                        protectedEnText = existingInjectedEn.text
                    } else if backupCount < maxBackup && injected.count < maxInject {
                        let enMarginDelta = 4.5
                        if let stage1En = mergedFsa.dropFirst(headKeep).first(where: {
                            isCleanDistinctScriptEn(text: $0.text, hasEn: $0.hasEn, cnRatio: $0.cnRatio, nSpaces: $0.nSpaces, consumed: $0.consumedCodeLength)
                                && ($0.decoderScore >= topNonForgotten.decoderScore - enMarginDelta)
                        }), headSeen.insert(stage1En.text).inserted {
                            injected.append(stage1En)
                            protectedEnText = stage1En.text
                            backupCount += 1
                        } else if let fbEn = fallbackFullSpan.prefix(6).first(where: { fb in
                            guard !fb.isPartial,
                                  fb.fuzzyPenalty >= -0.01,
                                  fb.consumedCodeLength >= rawCode.count,
                                  !(hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text)) else {
                                return false
                            }
                            let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                            let fbHasCjk = fb.text.contains(where: MixedTextFormatter.isCJK)
                            let fbCnRatio = fbHasCjk ? 0.5 : 0.0
                            let fbSpaces = fb.text.filter { $0 == " " }.count
                            if !fbHasCjk && !verifiedLexiconFullSpan.contains(fb.text) {
                                return false
                            }
                            return isCleanDistinctScriptEn(text: fb.text, hasEn: fbHasEn, cnRatio: fbCnRatio, nSpaces: fbSpaces, consumed: fb.consumedCodeLength)
                        }), headSeen.insert(fbEn.text).inserted {
                            let matchingScores = fsaCands.prefix(8).filter { $0.hasEn && isNotForgotten($0) }.map(\.decoderScore)
                            let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: true, fallbackOffset: 0.0)) - 0.75
                            injected.append(makeInjectedFsa(
                                from: fbEn,
                                decoderScore: decoderFloor,
                                lexScore: 0.5,
                                isTypoRescue: false,
                                bypassHijackGuard: false
                            ))
                            protectedEnText = fbEn.text
                            backupCount += 1
                        }
                    }
                }
            }

            for fb in fallbackFullSpan where !fb.isPartial {
                if backupCount >= maxBackup || injected.count >= maxInject { break }
                if hasForgotten && memSnap.isForgotten(rawCode: rawLower, text: fb.text) { continue }
                let hasCJK = fb.text.contains(where: MixedTextFormatter.isCJK)
                let fbHasEn = fb.text.contains(where: { $0.isASCII && $0.isLetter })
                if hasConfidentShiftEnTop1 && !fbHasEn { continue }
                let isVerifiedExact = verifiedLexiconFullSpan.contains(fb.text)
                guard hasCJK || isVerifiedExact else { continue }
                if isDenseFourKey && !isVerifiedExact { continue }
                guard headSeen.insert(fb.text).inserted else { continue }
                let matchingScores = fsaCands.prefix(6).filter { $0.hasEn == fbHasEn && isNotForgotten($0) }.map(\.decoderScore)
                let decoderFloor = (matchingScores.min() ?? safeAnchor(forHasEn: fbHasEn, fallbackOffset: 0.0)) - 0.75
                injected.append(makeInjectedFsa(
                    from: fb,
                    decoderScore: decoderFloor - Double(backupCount) * 0.25,
                    lexScore: 0.5,
                    isTypoRescue: false,
                    bypassHijackGuard: topWasForgotten && isVerifiedExact
                ))
                backupCount += 1
            }
        }

        if !injected.isEmpty {
            let injectedSet = Set(injected.map(\.text))
            mergedFsa.removeAll { injectedSet.contains($0.text) }
            let insertPos = min(headKeep, mergedFsa.count)
            mergedFsa.insert(contentsOf: injected, at: insertPos)
        }

        // Guarantee neither `topFallbackPureCnText` nor `protectedEnText` is pushed past `rescorerBudget`
        // by `subEditFsa` insertion.
        var protectedAnchorEnd = min(headKeep, mergedFsa.count)
        if let cnText = topFallbackPureCnText,
           let idx = mergedFsa.prefix(rescorerBudget).firstIndex(where: { $0.text == cnText }) {
            protectedAnchorEnd = max(protectedAnchorEnd, idx + 1)
        }
        if let enText = protectedEnText,
           let idx = mergedFsa.prefix(rescorerBudget).firstIndex(where: { $0.text == enText }) {
            protectedAnchorEnd = max(protectedAnchorEnd, idx + 1)
        }

        // Reserve up to 2 Stage-2 batch slots (strictly after clean head/hotword/memory/protected anchors) for 1-edit sub-beams.
        if !subEditFsa.isEmpty && rawCode.count >= 4 {
            let existingHeadSet = Set(mergedFsa.prefix(rescorerBudget).map(\.text))
            let maxEditSlotsForBudget = max(0, rescorerBudget - protectedAnchorEnd)
            let editSlots = min((rawCode.count >= 6) ? 2 : 1, maxEditSlotsForBudget)
            if editSlots > 0 {
                let minEditDecoderScore = topNonForgotten.decoderScore - 6.5
                let freshEdits = subEditFsa.filter {
                    !existingHeadSet.contains($0.text)
                        && $0.consumedCodeLength >= rawCode.count
                        && $0.decoderScore >= minEditDecoderScore
                }.prefix(editSlots)
                if !freshEdits.isEmpty {
                    let insertPos = min(max(protectedAnchorEnd, rescorerBudget - freshEdits.count), mergedFsa.count)
                    mergedFsa.insert(contentsOf: freshEdits, at: insertPos)
                }
            }
        }

        // Keep full-span candidates ahead of suspended `L-1` tail candidates,
        // and append forgotten FSA items strictly at the tail so Stage-2 slots are never wasted on them.
        let hasFullSpanCandidate = mergedFsa.contains(where: { $0.consumedCodeLength >= rawCode.count })
            || fallbackFullSpan.contains(where: { !$0.isPartial && $0.consumedCodeLength >= rawCode.count })
        if hasFullSpanCandidate {
            let fullCands = mergedFsa.filter { $0.consumedCodeLength >= rawCode.count }
            let partialCands = mergedFsa.filter { $0.consumedCodeLength < rawCode.count }
            if !fullCands.isEmpty && !partialCands.isEmpty {
                mergedFsa = fullCands + partialCands
            }
        }
        if !forgottenFsa.isEmpty {
            mergedFsa.append(contentsOf: forgottenFsa)
        }

        return CandidateMergeResult(
            mergedFsa: mergedFsa,
            verifiedLexiconFullSpan: verifiedLexiconFullSpan,
            lexiconPriorByText: lexiconPriorByText,
            fallbackHotwordByText: fallbackHotwordByText,
            enableTypoRescue: enableTypoRescue,
            topNonForgotten: topNonForgotten,
            topWasForgotten: topWasForgotten,
            bestCnDecoder: bestCnDecoder,
            bestEnDecoder: bestEnDecoder,
            decoderEnMargin: decoderEnMargin,
            top1IsPureCn: top1IsPureCn,
            hasFullSpanCandidate: hasFullSpanCandidate,
            stage1DecoderScoreByText: stage1DecoderScoreByText,
            languageIntent: languageIntent
        )
    }
}
