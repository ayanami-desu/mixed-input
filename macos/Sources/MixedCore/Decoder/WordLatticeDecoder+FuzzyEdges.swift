import Foundation

extension WordLatticeDecoder {
    func addFuzzyShuangpinEdges(at pos: Int, hasExact2: Bool, hasExact4: Bool, state: inout GraphBuildState) {
        let alphaRun = state.alphaRunLength[pos]

        if alphaRun >= 4 && !hasExact4 && !state.exactLongEnCovered[pos + 2] {
            let sp4 = asciiSlice(state.lowerBytes, pos: pos, len: 4)
            let bothHalvesValid = scheme.isValidExactLowerPair(state.lowerBytes[pos], state.lowerBytes[pos + 1])
                && scheme.isValidExactLowerPair(state.lowerBytes[pos + 2], state.lowerBytes[pos + 3])
            let validExtraPen = bothHalvesValid ? config.validSyllableFuzzyPenalty : 0.0

            for tr in KeyboardGeometry.fuzzyShuangpinTranspositions(for: sp4, scheme: scheme, hasExactPhraseMatch: false) {
                for entry in lookupChineseMerged(code: tr.code, memSnap: state.memSnap, cnSnap: state.cnSnap, limit: 3) where entry.text.count == 2 {
                    addChineseWordEdge(entry: entry, pos: pos, len: 4, rawSlice: sp4, extraScore: config.multiCharWordBonus + config.cnSegmentPenalty + tr.penalty, isFuzzy: true, fuzzyPenalty: abs(tr.penalty), includeInternal: true, state: &state)
                }
            }

            let left2 = String(sp4.prefix(2))
            let right2 = String(sp4.suffix(2))
            var adj4Seen = Set<String>()
            let halfSubs: [(replaceLeft: Bool, target: String, fixed: String)] = [
                (true, left2, right2),
                (false, right2, left2),
            ]
            for half in halfSubs {
                for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: half.target, scheme: scheme, maxNeighborsPerPosition: 3, maxResults: 5) {
                    let cand4 = half.replaceLeft ? (sub.code + half.fixed) : (half.fixed + sub.code)
                    guard adj4Seen.insert(cand4).inserted else { continue }
                    for entry in lookupChineseMerged(code: cand4, memSnap: state.memSnap, cnSnap: state.cnSnap, limit: 2) where entry.text.count == 2 {
                        addChineseWordEdge(entry: entry, pos: pos, len: 4, rawSlice: sp4, extraScore: config.multiCharWordBonus + config.cnSegmentPenalty + sub.penalty + validExtraPen, isFuzzy: true, fuzzyPenalty: abs(sub.penalty), includeInternal: true, state: &state)
                    }
                }
            }
        }

        if alphaRun >= 2 && !hasExact2 {
            let sp2 = asciiSlice(state.lowerBytes, pos: pos, len: 2)
            let isValidXiaohePair = scheme.isValidExactLowerPair(state.lowerBytes[pos], state.lowerBytes[pos + 1])
            let suppressForExactEn2 = !isValidXiaohePair && hasExactTwoKeyEnglish(
                lowerBytes: state.lowerBytes,
                start: pos,
                sp2: sp2,
                overlaySnap: state.overlaySnap
            )
            if !suppressForExactEn2 {
                let twoKeyEdits: [(code: String, penalty: Double)] =
                    KeyboardGeometry.fuzzyShuangpinTranspositions(for: sp2, scheme: scheme, allowExactTwoCharCode: false).map { ($0.code, $0.penalty) }
                    + KeyboardGeometry.fuzzyShuangpinSubstitutions(for: sp2, scheme: scheme, maxNeighborsPerPosition: 3, maxResults: 4).map { ($0.code, $0.penalty) }
                for edit in twoKeyEdits {
                    for entry in lookupChineseMerged(code: edit.code, memSnap: state.memSnap, cnSnap: state.cnSnap, limit: 2) {
                        addChineseWordEdge(entry: entry, pos: pos, len: 2, rawSlice: sp2, extraScore: config.cnSegmentPenalty + edit.penalty, isFuzzy: true, fuzzyPenalty: abs(edit.penalty), includeInternal: false, state: &state)
                    }
                }
            }
        }
    }


    func addFuzzyEnglishEdges(
        at pos: Int,
        exactEnLengths: Set<Int>,
        exactBaseCnMask: UInt32,
        state: inout GraphBuildState
    ) {
        let L = state.length
        let minLen = KeyboardGeometry.minEnglishFuzzyLength
        let maxFuzzyEn = min(state.alphaRunLength[pos], 16)
        guard maxFuzzyEn >= minLen else { return }

        var allUpper = true
        for k in 0..<(minLen - 1) {
            let b = state.rawBytes[pos + k]
            if b < 65 || b > 90 { allUpper = false }
        }

        var eligibleMask: UInt32 = 0
        var maxEligibleLen = 0
        for elen in minLen...maxFuzzyEn {
            let b = state.rawBytes[pos + elen - 1]
            if b < 65 || b > 90 { allUpper = false }
            if allUpper { continue }
            if exactEnLengths.contains(elen) { continue }

            if elen % 2 == 0 {
                if elen <= 12 {
                    if (exactBaseCnMask & (UInt32(1) << UInt32(elen))) != 0 { continue }
                } else {
                    var hasBaseCn = false
                    if let mmap = mmapLexicon {
                        state.lowerBytes.withUnsafeBufferPointer { lBuf in
                            mmap.forEachChinese(lowerBytes: lBuf, start: pos, end: pos + elen, limit: 1) { _ in
                                hasBaseCn = true
                            }
                        }
                    }
                    if !hasBaseCn, let cnSnap = state.cnSnap, cnSnap.hasChineseEntries {
                        let cnSlice = asciiSlice(state.lowerBytes, pos: pos, len: elen)
                        hasBaseCn = !cnSnap.lookupChinese(lowerCode: cnSlice, limit: 1).isEmpty
                    }
                    if hasBaseCn { continue }
                }
            }

            eligibleMask |= (UInt32(1) << UInt32(elen))
            maxEligibleLen = elen
        }
        guard eligibleMask != 0 else { return }

        @inline(__always)
        func emitFuzzyHits(_ fuzzyHits: [(entry: LexiconEntry, penalty: Double)], elen: Int, state: inout GraphBuildState) {
            guard !fuzzyHits.isEmpty else { return }
            let rawSlice = String(state.rawChars[pos..<(pos + elen)])
            var seenFuzzy = Set<String>()
            for hit in fuzzyHits.prefix(3) where seenFuzzy.insert(hit.entry.text).inserted {
                if hit.entry.text.count <= 4 && !hit.entry.isProperNoun { continue }
                let hitUTF8 = hit.entry.text.utf8
                let hitByteCount = hitUTF8.count
                if hitByteCount > elen, pos + hitByteCount <= L {
                    var matches = true
                    var idx = pos
                    for b in hitUTF8 {
                        let lb: UInt8 = (b >= 65 && b <= 90) ? (b + 32) : b
                        if state.lowerBytes[idx] != lb {
                            matches = false
                            break
                        }
                        idx += 1
                    }
                    if matches { continue }
                }
                state.addEdge(LatticeEdge(
                    start: pos,
                    end: pos + elen,
                    text: hit.entry.text,
                    rawSlice: rawSlice,
                    edgeScore: hit.entry.score + Double(elen) * 1.05 - 2.6 + hit.penalty,
                    endState: Self.stateEnglish,
                    isEnglish: true,
                    isProperNoun: hit.entry.isProperNoun,
                    isFuzzy: true,
                    fuzzyPenalty: abs(hit.penalty)
                ))
            }
        }

        if let overlaySnap = state.overlaySnap, overlaySnap.hasFuzzyEntries {
            var mmapHitsByLen = Array(repeating: [(entry: LexiconEntry, penalty: Double)](), count: maxEligibleLen + 1)
            if let mmap = mmapLexicon {
                state.rawBytes.withUnsafeBufferPointer { rBuf in
                    state.lowerBytes.withUnsafeBufferPointer { lBuf in
                        mmap.stepEnglishFuzzyMatches(
                            rawBytes: rBuf,
                            lowerBytes: lBuf,
                            startingAt: pos,
                            maxLength: maxEligibleLen,
                            minLength: minLen,
                            eligibleLengthMask: eligibleMask,
                            limit: 2
                        ) { elen, hits in
                            mmapHitsByLen[elen] = hits
                        }
                    }
                }
            }
            for elen in minLen...maxEligibleLen {
                guard (eligibleMask & (UInt32(1) << UInt32(elen))) != 0 else { continue }
                var fuzzyHits = mmapHitsByLen[elen]
                state.rawBytes.withUnsafeBufferPointer { rBuf in
                    state.lowerBytes.withUnsafeBufferPointer { lBuf in
                        fuzzyHits.append(contentsOf: overlaySnap.lookupFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: pos, end: pos + elen, limit: 2))
                    }
                }
                emitFuzzyHits(fuzzyHits, elen: elen, state: &state)
            }
        } else if let mmap = mmapLexicon {
            let rawBytes = state.rawBytes
            let lowerBytes = state.lowerBytes
            rawBytes.withUnsafeBufferPointer { rBuf in
                lowerBytes.withUnsafeBufferPointer { lBuf in
                    mmap.stepEnglishFuzzyMatches(
                        rawBytes: rBuf,
                        lowerBytes: lBuf,
                        startingAt: pos,
                        maxLength: maxEligibleLen,
                        minLength: minLen,
                        eligibleLengthMask: eligibleMask,
                        limit: 2
                    ) { elen, hits in
                        emitFuzzyHits(hits, elen: elen, state: &state)
                    }
                }
            }
        }
    }

}
