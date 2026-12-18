import Foundation

/// Stage 2 of the clean pipeline: select up to `budget` proposals for Stage-2 Hunyuan-0.5B
/// rescoring and decide whether Stage-1 is confident enough for zero-risk Early-Exit.
enum RescorerBatchSelector {
    struct Selection: Sendable {
        /// Ordered indices into the caller's `proposals` array selected for Stage-2 rescoring.
        let selectedIndices: [Int]
        /// Whether Stage-2 ANE can be safely skipped (high-confidence Stage-1 top-1).
        let shouldSkipRescorer: Bool
        /// Whether Stage-1 top-1 looks low-confidence / OOV or fallback indicates a typo.
        let enableTypoRescue: Bool
    }

    /// Build 1-CJK-character wildcard templates for strings with `>= 3` characters so near-identical
    /// homophone floods (e.g. `书/树/数/述系统类型系统`) share a cap of `maxPerTemplate`.
    static func singleCjkTemplates(of text: String) -> [String] {
        let chars = Array(text)
        guard chars.count >= 3 else { return [] }
        var out: [String] = []
        out.reserveCapacity(chars.count)
        for i in 0..<chars.count where MixedTextFormatter.isCJK(chars[i]) {
            var copy = chars
            copy[i] = "\u{0000}"
            out.append(String(copy))
        }
        return out
    }

    static func select(
        proposals: [PooledCandidate],
        budget: Int,
        rawCode: String,
        rawLower: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        fallbackTopIsFuzzy: Bool,
        allowRescorer: Bool
    ) -> Selection {
        guard !proposals.isEmpty, budget > 0 else {
            return Selection(selectedIndices: [], shouldSkipRescorer: false, enableTypoRescue: false)
        }

        // Cap rescorer candidate count on long clauses to avoid unnecessary multi-chunk Trie splits.
        let effectiveBudget = (rawCode.count >= 16) ? min(budget, 6) : budget

        let hasFullSpan = proposals.contains(where: { !$0.user.forgotten && $0.consumed >= rawCode.count })
        let eligibleIndices = proposals.indices.filter { idx in
            let p = proposals[idx]
            return !p.user.forgotten && (!hasFullSpan || p.consumed >= rawCode.count)
        }
        guard !eligibleIndices.isEmpty else {
            return Selection(selectedIndices: [], shouldSkipRescorer: false, enableTypoRescue: false)
        }

        // Order clean candidates strictly by decoder score (beam/lattice), then verified lexicon prior.
        let cleanSorted = eligibleIndices
            .filter { proposals[$0].edits == 0 }
            .sorted { a, b in
                let pa = proposals[a], pb = proposals[b]
                let sa = pa.s1 ?? -1e9, sb = pb.s1 ?? -1e9
                if sa != sb { return sa > sb }
                let la = pa.lexLogP ?? -1e9, lb = pb.lexLogP ?? -1e9
                if la != lb { return la > lb }
                return a < b
            }
        let fallbackFuzzyOrdered = eligibleIndices.filter {
            let p = proposals[$0]
            return p.edits > 0 && p.origin.contains(.fuzzy) && !p.origin.contains(.beam) && !p.hasUnknownEn
        }
        let neuralEditSorted = eligibleIndices
            .filter { proposals[$0].edits > 0 && proposals[$0].origin.contains(.beam) && !proposals[$0].hasUnknownEn }
            .sorted { a, b in
                let sa = proposals[a].s1 ?? -1e9, sb = proposals[b].s1 ?? -1e9
                if sa != sb { return sa > sb }
                return a < b
            }

        let topCleanIdx = cleanSorted.first
        let topClean = topCleanIdx.map { proposals[$0] }
        let topS1 = topClean?.s1 ?? -1e9
        let bestCnS1 = cleanSorted.first(where: { !proposals[$0].hasEn }).flatMap { proposals[$0].s1 } ?? -1e9
        let top1HasOovEn = topClean.map { $0.hasEn && $0.hasUnknownEn } ?? false
        let top1LowConf = (topClean?.s1).map { ($0 / Double(max(1, rawCode.count))) < -2.2 } ?? false
        let hasConfidentShiftEn = InputTokenRules.hasExplicitMultiUpperRun(rawCode)
            && (topClean?.hasEn == true)
            && !top1HasOovEn
            && !top1LowConf
            && (bestCnS1 < topS1 - 3.0)
        let enableTypoRescue = !hasConfidentShiftEn && (fallbackTopIsFuzzy || !fallbackFuzzyOrdered.isEmpty && (top1HasOovEn || top1LowConf) || top1HasOovEn)

        var selected: [Int] = []
        selected.reserveCapacity(effectiveBudget)
        var picked = Set<Int>()
        picked.reserveCapacity(effectiveBudget)

        @inline(__always)
        func tryAdd(_ idx: Int) -> Bool {
            guard selected.count < effectiveBudget, picked.insert(idx).inserted else { return false }
            selected.append(idx)
            return true
        }

        // 1. Personal overrides (<= 2 slots): user hotwords, safe workspace identifiers, strong user memory/topic.
        var personalAdded = 0
        for idx in eligibleIndices {
            if personalAdded >= 2 || selected.count >= effectiveBudget { break }
            let p = proposals[idx]
            let isSingleCharCn = (rawCode.count <= 2 && p.isPureCn && p.text.count == 1)
            let isPersonal = p.user.isUserHotword
                || p.user.isWorkspaceSafe
                || p.user.margin > 0.25
                || (!isSingleCharCn && p.user.freqCount > 0)
                || p.user.topicCache > 0.25
            if isPersonal && tryAdd(idx) {
                personalAdded += 1
            }
        }

        // 1b. When typo rescue is active (fuzzy fallback top or OOV Stage-1 top-1), reserve up to 3 clean
        //     fallback rescues: prioritize genuine fallback fuzzy rescues first (transpose/EN typo),
        //     then non-beam multi-word lexicon splits (e.g. `make build` / `Fail2ban`).
        if enableTypoRescue {
            var rescueAdded = 0
            for idx in fallbackFuzzyOrdered {
                if rescueAdded >= 3 || selected.count >= effectiveBudget { break }
                if tryAdd(idx) { rescueAdded += 1 }
            }
            for idx in eligibleIndices where proposals[idx].origin.contains(.lexicon) && !proposals[idx].origin.contains(.beam) && !proposals[idx].hasUnknownEn {
                if rescueAdded >= 3 || selected.count >= effectiveBudget { break }
                if tryAdd(idx) { rescueAdded += 1 }
            }
        }

        // Identify complement anchors so Stage-1 head filling never starves verified lexicon words
        // or missing CN/EN/edit rescues.
        // Only reserve slots for exact single-entry verified lexicon matches (`isVerifiedLex`, typically <= 12 keys)
        // so long-clause multi-word fallback splices never displace valid long-sentence decoder beams inside the 6-slot cap.
        let verifiedLexSorted = eligibleIndices
            .filter {
                let p = proposals[$0]
                return p.edits == 0 && p.isVerifiedLex && !p.hasUnknownEn && !picked.contains($0)
            }
            .sorted { a, b in
                let la = proposals[a].lexLogP ?? -1e9, lb = proposals[b].lexLogP ?? -1e9
                if la != lb { return la > lb }
                return a < b
            }
        let lexAnchors: [Int] = Array(verifiedLexSorted.prefix(2))

        let bestPureCnIdx: Int? = hasConfidentShiftEn ? nil : cleanSorted.first(where: {
            proposals[$0].isPureCn && !picked.contains($0)
        })
        let topIsPureCn = (topClean?.isPureCn == true)
        let bestDistinctEnIdx: Int? = cleanSorted.first(where: { idx in
            let p = proposals[idx]
            guard p.hasEn, !p.hasUnknownEn, !picked.contains(idx) else { return false }
            if !topIsPureCn && p.isPureCn { return false }
            let isDistinct = topIsPureCn ? p.hasEn : ((p.cnRatio == 0.0) != (topClean?.cnRatio == 0.0))
            guard isDistinct else { return false }
            if p.cnRatio == 0.0 && p.nSpaces > 0 && !rawCode.contains(" ") { return false }
            return p.isVerifiedLex || (p.s1 ?? -1e9) >= topS1 - 5.5
        })
        let bestEditIdx: Int? = {
            if let firstNeural = neuralEditSorted.first(where: { !picked.contains($0) }) {
                if enableTypoRescue { return firstNeural }
                if rawCode.count >= 6, let es1 = proposals[firstNeural].s1, es1 >= topS1 - 4.5 {
                    return firstNeural
                }
            }
            return nil
        }()

        // 2. Clean Stage-1 head with concise single-CJK homophone cap (max 2 per template for L >= 5),
        //    dynamically reserving only slots still needed for unpicked CN/EN/edit complements.
        let capHomophones = rawCode.count >= 5
        var templateCounts: [String: Int] = [:]
        var deferred: [Int] = []
        for idx in cleanSorted {
            if picked.contains(idx) { continue }
            let needLex = lexAnchors.filter { !picked.contains($0) && $0 != idx }.count
            let needCn = bestPureCnIdx.map { !picked.contains($0) && $0 != idx } ?? false
            let needEn = bestDistinctEnIdx.map { !picked.contains($0) && $0 != idx } ?? false
            let needEdit = bestEditIdx.map { !picked.contains($0) } ?? false
            let reserved = min(needLex + (needCn ? 1 : 0) + (needEn ? 1 : 0) + (needEdit ? 1 : 0), max(0, effectiveBudget - 3))
            if selected.count >= effectiveBudget - reserved { break }

            let p = proposals[idx]
            if capHomophones {
                let tmpls = singleCjkTemplates(of: p.text)
                if !tmpls.isEmpty && tmpls.contains(where: { templateCounts[$0, default: 0] >= 2 }) {
                    deferred.append(idx)
                    continue
                }
                if tryAdd(idx) {
                    for t in tmpls { templateCounts[t, default: 0] += 1 }
                }
            } else {
                _ = tryAdd(idx)
            }
        }

        // 3. Complement anchors (strictly ordered: verified lexicon -> pure CN -> distinct clean EN -> neural 1-edit rescue).
        for lexIdx in lexAnchors { _ = tryAdd(lexIdx) }
        if let cn = bestPureCnIdx { _ = tryAdd(cn) }
        if let en = bestDistinctEnIdx { _ = tryAdd(en) }
        if let ed = bestEditIdx { _ = tryAdd(ed) }

        // 4. Backfill any remaining slots up to `effectiveBudget`: non-deferred clean candidates first, then deferred homophones.
        let deferredSet = Set(deferred)
        for idx in cleanSorted where selected.count < effectiveBudget && !deferredSet.contains(idx) { _ = tryAdd(idx) }
        for idx in deferred where selected.count < effectiveBudget { _ = tryAdd(idx) }

        // Ensure highest-s1 clean candidate sits at index 0 for early-exit evaluation.
        let skip = allowRescorer && shouldSkipRescorerHighConfidence(
            proposals: proposals,
            selectedIndices: selected,
            rawCode: rawCode,
            rawLower: rawLower,
            context: context,
            memSnap: memSnap,
            enableTypoRescue: enableTypoRescue
        )

        return Selection(
            selectedIndices: selected,
            shouldSkipRescorer: skip,
            enableTypoRescue: enableTypoRescue
        )
    }

    /// High-confidence Early-Exit gate: skip Stage-2 ANE only when Stage-1's best proposal has a
    /// decisive margin with zero cross-script, personalization, hotword, or fuzzy ambiguity.
    static func shouldSkipRescorerHighConfidence(
        proposals: [PooledCandidate],
        selectedIndices: [Int],
        rawCode: String,
        rawLower: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        enableTypoRescue: Bool
    ) -> Bool {
        guard selectedIndices.count >= 2, !enableTypoRescue else { return false }
        if memSnap.hasUserMargins && memSnap.marginRawCodes.contains(rawLower) { return false }
        if memSnap.hasActiveTopics && rawCode.count <= 6 { return false }

        let top0 = proposals[selectedIndices[0]]
        guard let top0S1 = top0.s1,
              top0.edits == 0,
              !top0.user.forgotten,
              !(top0.hasEn && top0.hasUnknownEn) else {
            return false
        }
        let top0IsVerifiedShort = rawCode.count <= 8 && top0.isVerifiedLex

        var runnerUpS1 = -1e9
        for idx in selectedIndices.dropFirst() {
            let p = proposals[idx]
            if p.user.forgotten { continue }
            if p.edits > 0 {
                if rawCode.count >= 6 && !top0IsVerifiedShort, let ps1 = p.s1, ps1 >= top0S1 - 4.5 {
                    return false
                }
                continue
            }
            let isSingleCharCn = (rawCode.count <= 2 && p.isPureCn && p.text.count == 1)
            if p.user.isUserHotword || p.user.isWorkspaceSafe || (!isSingleCharCn && p.user.freqCount > 0) {
                return false
            }
            if p.isVerifiedLex && !p.hasUnknownEn && !top0.isVerifiedLex {
                return false
            }
            if p.hasEn != top0.hasEn {
                return false
            }
            if let ps1 = p.s1, ps1 > runnerUpS1 {
                runnerUpS1 = ps1
            } else if p.s1 == nil {
                return false
            }
        }

        guard runnerUpS1 > -1e8 else { return true }
        var requiredMargin = 3.5
        if !context.precedingText.isEmpty {
            requiredMargin += 1.2
            if rawCode.count == 2 {
                requiredMargin += 1.0
            }
        }
        return (top0S1 - runnerUpS1) >= requiredMargin
    }
}
