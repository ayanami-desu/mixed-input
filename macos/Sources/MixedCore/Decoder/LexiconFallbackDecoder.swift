import Foundation

/// Ultra-lightweight dictionary, fuzzy-typo, and prefix fallback decoder for `NeuralEngine`.
///
/// Replaces the legacy statistical decoder stack
/// with a focused ~0.2 ms `MmapLexicon` + `KeyboardGeometry` + `UserMemory` lookup & compact Beam DP:
/// 1. Frequency-ranked single-key Chinese initial lookup (`L == 1`)
/// 2. Full-span dictionary word/phrase recall & odd-length prefix lookup (`lookupChineseOddPrefix`)
/// 3. Keyboard-geometry typo rescue (Shuangpin adjacent substitution, 2/4-char transposition, English SymSpell)
/// 4. Multi-clause prefix interleaving (`interleavePrefixCandidates`) for long IMKit compositions
public final class LexiconFallbackDecoder: @unchecked Sendable {
    public let scheme: ShuangpinScheme
    public let lexicon: LexiconStore?
    public let mmapLexicon: MmapLexicon?
    public let userMemory: UserMemory
    public let formatter: MixedTextFormatter
    public let enableFuzzyTyping: Bool

    private struct PathState {
        var score: Double
        var segments: [DecodedSegment]
        var fuzzyPenalty: Double
        var fuzzyCount: Int
        var lastIsEnglish: Bool
        var consumed: Int
    }

    public init(
        scheme: ShuangpinScheme,
        lexicon: LexiconStore? = nil,
        mmapLexicon: MmapLexicon? = nil,
        userMemory: UserMemory? = nil,
        formatter: MixedTextFormatter = MixedTextFormatter(),
        enableFuzzyTyping: Bool = true
    ) {
        self.scheme = scheme
        self.lexicon = lexicon
        self.mmapLexicon = mmapLexicon
        self.userMemory = userMemory ?? UserMemory(sqliteURL: nil, hanziToCodes: lexicon?.phoneticMap() ?? [:])
        self.formatter = formatter
        self.enableFuzzyTyping = enableFuzzyTyping
    }

    /// Lightweight hook kept for API compatibility with user-memory/hotword mutations.
    public func invalidateCache() {}

    public func decode(rawCode: String, context: TypingContext, topK: Int = 15) -> [Candidate] {
        guard !rawCode.isEmpty, topK > 0 else { return [] }
        // Preserve explicit all-uppercase ASCII input (e.g. `A`, `JG`, `JIUI`, `P1`, `FOO_BAR`) verbatim as Top-1.
        if InputTokenRules.isExplicitAllUppercaseAscii(rawCode) {
            return [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )]
        }
        let memSnap = userMemory.snapshot()

        if rawCode.count == 1 {
            return decodeSingleKey(rawCode: rawCode, memSnap: memSnap, topK: topK)
        }

        let rawChars = Array(rawCode)
        let lowerStr = rawCode.lowercased()
        let lowerBytes = Array(lowerStr.utf8)
        let rawBytes = Array(rawCode.utf8)
        let L = lowerBytes.count
        let beamWidth = 10
        let overlaySnap = lexicon?.englishOverlaySnapshot()

        var states: [[PathState]] = Array(repeating: [], count: L + 1)
        states[0] = [
            PathState(score: 0.0, segments: [], fuzzyPenalty: 0.0, fuzzyCount: 0, lastIsEnglish: false, consumed: 0)
        ]

        // Precompute exact/fuzzy lookup caches per position to keep decode strictly sub-millisecond.
        for pos in 0..<L {
            let currentBeam = states[pos]
            guard !currentBeam.isEmpty else { continue }
            let trimmedBeam = currentBeam.count > beamWidth
                ? Array(currentBeam.sorted { $0.score > $1.score }.prefix(beamWidth))
                : currentBeam

            let b0 = lowerBytes[pos]
            let isAlpha0 = (b0 >= UInt8(ascii: "a") && b0 <= UInt8(ascii: "z"))
            let remaining = L - pos

            // Collect candidate edges starting at `pos`: (len, seg, edgeScore, fuzzyPen, isFuzzy)
            var edges: [(len: Int, seg: DecodedSegment, score: Double, fuzzyPen: Double, isFuzzy: Bool)] = []
            edges.reserveCapacity(24)

            // 1. Exact Chinese multi-char & single-char syllables (even lengths 2..min(12, remaining))
            if isAlpha0 {
                let maxCnLen = min(remaining, 12)
                var hasExact2 = false
                var hasExact4 = false
                var len = 2
                while len <= maxCnLen {
                    let slice = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.index(lowerStr.startIndex, offsetBy: pos + len)])
                    let lim = (pos == 0 && len == L) ? max(topK, 16) : ((len == 2) ? 6 : 5)
                    let entries = lookupChineseMerged(code: slice, memSnap: memSnap, limit: lim)
                    if !entries.isEmpty {
                        if len == 2 { hasExact2 = true }
                        if len == 4 { hasExact4 = true }
                        let charCount = len / 2
                        let multiBonus = Double(charCount - 1) * 1.45
                        for entry in entries {
                            let s = entry.score + multiBonus - 0.55
                            edges.append((
                                len,
                                DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false, isProperNoun: entry.isProperNoun),
                                s, 0.0, false
                            ))
                        }
                    }
                    len += 2
                }

                // 2. Odd-length trailing Chinese prefix words (e.g. dvl -> 对了, soy -> 所有/所以, vegegsn -> 这个功能)
                if remaining >= 3 && remaining <= 9 && remaining % 2 == 1 {
                    let slice = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.endIndex])
                    let oddEntries = lookupChineseOddMerged(prefix: slice, memSnap: memSnap, limit: 4)
                    let charCount = (remaining + 1) / 2
                    let multiBonus = Double(charCount - 1) * 1.45
                    for entry in oddEntries {
                        let s = entry.score + multiBonus - 0.65
                        edges.append((
                            remaining,
                            DecodedSegment(rawSlice: slice, text: entry.text, isEnglish: false, isProperNoun: entry.isProperNoun),
                            s, 0.0, false
                        ))
                    }
                }

                // 3. Trailing 1-key Chinese initial completion at end of string
                if remaining == 1 {
                    let ch = Character(UnicodeScalar(b0))
                    let initEntries = lookupChineseInitialMerged(initial: ch, memSnap: memSnap, limit: 3)
                    let rawSlice = String(rawChars[pos])
                    for entry in initEntries {
                        edges.append((
                            1,
                            DecodedSegment(rawSlice: rawSlice, text: entry.text, isEnglish: false),
                            entry.score - 2.4, 0.0, false
                        ))
                    }
                }

                // 4. Fuzzy Shuangpin: adjacent-key substitution (2-char & 4-char phrase recovery) + 2/4-char transposition
                if enableFuzzyTyping {
                    if remaining >= 4 && !hasExact4 {
                        let sp4 = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.index(lowerStr.startIndex, offsetBy: pos + 4)])
                        // 4a. Transposition on 4-char span (e.g. keiy -> keyi 可以, wofm -> womf 我们, vgee -> vege 这个)
                        let trans4 = KeyboardGeometry.fuzzyShuangpinTranspositions(for: sp4, scheme: scheme, hasExactPhraseMatch: false)
                        for tr in trans4 {
                            let hits = lookupChineseMerged(code: tr.code, memSnap: memSnap, limit: 2)
                            for entry in hits where entry.text.count == 2 {
                                let pen = abs(tr.penalty)
                                edges.append((
                                    4,
                                    DecodedSegment(rawSlice: sp4, text: entry.text, isEnglish: false),
                                    entry.score + 1.45 - 0.55 + tr.penalty,
                                    pen, true
                                ))
                            }
                        }

                        // 4b. Single-key adjacent substitution inside a 4-char Chinese word (e.g. zvwl -> zvql 最强, jeyi -> keyi 可以)
                        let left2 = String(sp4.prefix(2))
                        let right2 = String(sp4.suffix(2))
                        var adj4Seen = Set<String>()
                        for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: left2, scheme: scheme, maxNeighborsPerPosition: 3, maxResults: 5) {
                            let cand4 = sub.code + right2
                            guard adj4Seen.insert(cand4).inserted else { continue }
                            let hits = lookupChineseMerged(code: cand4, memSnap: memSnap, limit: 2)
                            for entry in hits where entry.text.count == 2 {
                                let pen = abs(sub.penalty)
                                edges.append((
                                    4,
                                    DecodedSegment(rawSlice: sp4, text: entry.text, isEnglish: false),
                                    entry.score + 1.45 - 0.55 + sub.penalty,
                                    pen, true
                                ))
                            }
                        }
                        for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: right2, scheme: scheme, maxNeighborsPerPosition: 3, maxResults: 5) {
                            let cand4 = left2 + sub.code
                            guard adj4Seen.insert(cand4).inserted else { continue }
                            let hits = lookupChineseMerged(code: cand4, memSnap: memSnap, limit: 2)
                            for entry in hits where entry.text.count == 2 {
                                let pen = abs(sub.penalty)
                                edges.append((
                                    4,
                                    DecodedSegment(rawSlice: sp4, text: entry.text, isEnglish: false),
                                    entry.score + 1.45 - 0.55 + sub.penalty,
                                    pen, true
                                ))
                            }
                        }
                    }

                    // 4c. 2-char single-syllable fuzzy fallback when exact 2-char Xiaohe code is invalid/empty.
                    // Suppress fuzzy Chinese substitution/transposition when the 2-key span is NOT a valid Xiaohe
                    // Shuangpin syllable and has an exact known English dictionary entry (e.g. `db`, `ml`, `pr`, `qa`, `os`),
                    // so exact short English acronyms are not hijacked by fuzzy single-character Chinese guesses.
                    if remaining >= 2 && !hasExact2 {
                        let sp2 = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.index(lowerStr.startIndex, offsetBy: pos + 2)])
                        let isValidXiaohePair = scheme.isValidExactLowerPair(lowerBytes[pos], lowerBytes[pos + 1])
                        let suppressForExactEn2 = !isValidXiaohePair && hasExactTwoKeyEnglish(
                            lowerBytes: lowerBytes,
                            start: pos,
                            sp2: sp2,
                            overlaySnap: overlaySnap
                        )
                        if !suppressForExactEn2 {
                            for tr in KeyboardGeometry.fuzzyShuangpinTranspositions(for: sp2, scheme: scheme, allowExactTwoCharCode: false) {
                                for entry in lookupChineseMerged(code: tr.code, memSnap: memSnap, limit: 2) {
                                    edges.append((
                                        2,
                                        DecodedSegment(rawSlice: sp2, text: entry.text, isEnglish: false),
                                        entry.score - 0.55 + tr.penalty,
                                        abs(tr.penalty), true
                                    ))
                                }
                            }
                            for sub in KeyboardGeometry.fuzzyShuangpinSubstitutions(for: sp2, scheme: scheme, maxNeighborsPerPosition: 3, maxResults: 4) {
                                for entry in lookupChineseMerged(code: sub.code, memSnap: memSnap, limit: 2) {
                                    edges.append((
                                        2,
                                        DecodedSegment(rawSlice: sp2, text: entry.text, isEnglish: false),
                                        entry.score - 0.55 + sub.penalty,
                                        abs(sub.penalty), true
                                    ))
                                }
                            }
                        }
                    }
                }
            }

            // 5. Mixed CN-EN compound entries (e.g. kv-cache, b站, c++, 3d, U盘)
            if let mmap = mmapLexicon {
                let mixedMatches = lowerBytes.withUnsafeBufferPointer { buf in
                    mmap.lookupMixedCnEnMatches(in: buf, startingAt: pos, maxLength: min(remaining, 14), limitPerLength: 2)
                }
                for (mlen, entries) in mixedMatches {
                    let rawSlice = String(rawChars[pos..<(pos + mlen)])
                    for entry in entries {
                        let s = entry.score + Double(mlen) * 0.65
                        edges.append((
                            mlen,
                            DecodedSegment(rawSlice: rawSlice, text: entry.text, isEnglish: entry.isEnglish, isProperNoun: entry.isProperNoun),
                            s, 0.0, false
                        ))
                    }
                }
            }
            if let lex = lexicon, isAlpha0, remaining >= 3 {
                let slice3 = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.index(lowerStr.startIndex, offsetBy: pos + 3)])
                for entry in lex.lookupChinese(spCode: slice3, limit: 2) where entry.text.contains(where: \.isASCII) {
                    let rawSlice = String(rawChars[pos..<(pos + 3)])
                    edges.append((
                        3,
                        DecodedSegment(rawSlice: rawSlice, text: entry.text, isEnglish: false, isProperNoun: entry.isProperNoun),
                        entry.score + 2.0, 0.0, false
                    ))
                }
            }

            // 6. Exact English words & hotwords (MmapLexicon trie + LexiconStore overlay)
            var exactEnLengths = Set<Int>()
            let maxEnLen = min(remaining, 24)
            let followedByDigit: (Int) -> Bool = { elen in
                let nextIdx = pos + elen
                return nextIdx < L && lowerBytes[nextIdx] >= UInt8(ascii: "0") && lowerBytes[nextIdx] <= UInt8(ascii: "9")
            }
            if let mmap = mmapLexicon {
                lowerBytes.withUnsafeBufferPointer { buf in
                    mmap.stepEnglishTrie(bytes: buf, startingAt: pos, maxLength: maxEnLen, minLength: 2) { elen, hit in
                        exactEnLengths.insert(elen)
                        let entry = mmap.entry(from: hit)
                        if followedByDigit(elen), let lastC = entry.text.last, lastC.isNumber { return }
                        let rawSlice = String(rawChars[pos..<(pos + elen)])
                        let text = preserveExplicitUppercase(rawSlice: rawSlice, canonical: entry.text)
                        let hasUpper = rawSlice.contains(where: \.isUppercase)
                        let lenBonus = Double(elen) * (elen >= 4 ? 1.15 : 0.72)
                        let priorAdj = (context.appPrior == .englishHeavy && elen <= 6) ? 3.5 : 0.0
                        let upperBonus = hasUpper ? 3.5 : 0.0
                        edges.append((
                            elen,
                            DecodedSegment(rawSlice: rawSlice, text: text, isEnglish: true, isProperNoun: entry.isProperNoun),
                            entry.score + lenBonus + priorAdj + upperBonus - 1.4,
                            0.0, false
                        ))
                    }
                }
            }
            if let overlaySnap, overlaySnap.hasEntries {
                let maxOverlayLen = min(remaining, 32)
                lowerBytes.withUnsafeBufferPointer { buf in
                    overlaySnap.stepTrie(bytes: buf, startingAt: pos, maxLength: maxOverlayLen, minLength: 2) { elen, hits in
                        exactEnLengths.insert(elen)
                        let rawSlice = String(rawChars[pos..<(pos + elen)])
                        let hasUpper = rawSlice.contains(where: \.isUppercase)
                        let nextIsDigit = followedByDigit(elen)
                        for entry in hits.prefix(3) {
                            if entry.isEnglish, nextIsDigit, let lastC = entry.text.last, lastC.isNumber { continue }
                            let isXiaoheCollidingTwoLetterEn = entry.isEnglish
                                && elen == 2
                                && scheme.decodeCode(rawSlice.lowercased()) != nil
                            let isHotword = (entry.origin == .userHotword) && !isXiaoheCollidingTwoLetterEn
                            let isWorkspace = (entry.origin == .workspaceSafe)
                            let text = entry.isEnglish
                                ? preserveExplicitUppercase(rawSlice: rawSlice, canonical: entry.text)
                                : entry.text
                            let lenBonus = Double(elen) * (elen >= 4 ? 1.25 : 0.85)
                            let priorAdj = (entry.isEnglish && context.appPrior == .englishHeavy && elen <= 6) ? 4.5 : 0.0
                            let upperBonus = (entry.isEnglish && hasUpper) ? 4.5 : 0.0
                            let originBonus = isHotword ? 4.0 : (isWorkspace ? 1.2 : 0.0)
                            let s = entry.score + lenBonus + priorAdj + upperBonus + originBonus + (entry.isProperNoun ? 1.5 : 0.0) - 0.8
                            edges.append((
                                elen,
                                DecodedSegment(
                                    rawSlice: rawSlice,
                                    text: text,
                                    isEnglish: entry.isEnglish,
                                    isProperNoun: entry.isProperNoun,
                                    isUserHotword: isHotword,
                                    isWorkspaceSafe: isWorkspace
                                ),
                                s, 0.0, false
                            ))
                        }
                    }
                }
            }
            // Explicit single uppercase ASCII letter immediately followed by a digit (e.g. `xmzoP1` -> `先做 P1`)
            if rawChars[pos].isASCII && rawChars[pos].isUppercase && followedByDigit(1) {
                let rawSlice = String(rawChars[pos])
                edges.append((
                    1,
                    DecodedSegment(rawSlice: rawSlice, text: rawSlice, isEnglish: true, isProperNoun: true),
                    6.0, 0.0, false
                ))
            }

            // 7. Fuzzy English SymSpell correction (length >= 4, e.g. pytohn -> Python, dockre -> Docker, swfit -> Swift)
            if enableFuzzyTyping && isAlpha0 && remaining >= KeyboardGeometry.minEnglishFuzzyLength {
                let maxFuzzyEn = min(remaining, 16)
                for elen in KeyboardGeometry.minEnglishFuzzyLength...maxFuzzyEn {
                    if exactEnLengths.contains(elen) { continue }
                    // Only consider contiguous lowercase alpha spans for English fuzzy correction
                    var allAlpha = true
                    for i in pos..<(pos + elen) {
                        let b = lowerBytes[i]
                        if !(b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z")) { allAlpha = false; break }
                    }
                    if !allAlpha { break }
                    // Guard: never run English typo fuzzy-matching on a valid even-length Chinese phrase
                    if elen % 2 == 0 {
                        let cnSlice = String(lowerStr[lowerStr.index(lowerStr.startIndex, offsetBy: pos)..<lowerStr.index(lowerStr.startIndex, offsetBy: pos + elen)])
                        if let mmap = mmapLexicon, !mmap.lookupChinese(spCode: cnSlice, limit: 1).isEmpty { continue }
                        if let lex = lexicon, !lex.lookupChinese(spCode: cnSlice, limit: 1).isEmpty { continue }
                    }

                    var fuzzyHits: [(entry: LexiconEntry, penalty: Double)] = []
                    if let mmap = mmapLexicon {
                        rawBytes.withUnsafeBufferPointer { rBuf in
                            lowerBytes.withUnsafeBufferPointer { lBuf in
                                fuzzyHits.append(contentsOf: mmap.lookupEnglishFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: pos, end: pos + elen, limit: 2))
                            }
                        }
                    }
                    if let overlaySnap, overlaySnap.hasFuzzyEntries {
                        rawBytes.withUnsafeBufferPointer { rBuf in
                            lowerBytes.withUnsafeBufferPointer { lBuf in
                                fuzzyHits.append(contentsOf: overlaySnap.lookupFuzzy(rawBytes: rBuf, lowerBytes: lBuf, start: pos, end: pos + elen, limit: 2))
                            }
                        }
                    }
                    if !fuzzyHits.isEmpty {
                        let rawSlice = String(rawChars[pos..<(pos + elen)])
                        var seenFuzzy = Set<String>()
                        for hit in fuzzyHits.prefix(3) where seenFuzzy.insert(hit.entry.text).inserted {
                            // Guard: short (<=4-char) non-proper-noun English fuzzy matches (e.g. `bagit` -> `bait`)
                            // must not swallow valid CN+EN splits like `ba + git`.
                            if hit.entry.text.count <= 4 && !hit.entry.isProperNoun { continue }
                            // Guard: never accept a shorter-span fuzzy deletion match whose target already appears
                            // verbatim starting at `pos` (e.g. `oracl` -> `oracle` inside `oracle-`, which would
                            // leave a stray `e` and produce garbage like `oracle e-` or `mixed d-input`).
                            let hitLower = hit.entry.text.lowercased()
                            if hitLower.count > elen, pos + hitLower.count <= L {
                                let startIdx = lowerStr.index(lowerStr.startIndex, offsetBy: pos)
                                let endIdx = lowerStr.index(startIdx, offsetBy: hitLower.count)
                                if lowerStr[startIdx..<endIdx] == hitLower {
                                    continue
                                }
                            }
                            let lenBonus = Double(elen) * 1.05
                            edges.append((
                                elen,
                                DecodedSegment(rawSlice: rawSlice, text: hit.entry.text, isEnglish: true, isProperNoun: hit.entry.isProperNoun),
                                hit.entry.score + lenBonus - 2.6 + hit.penalty,
                                abs(hit.penalty), true
                            ))
                        }
                    }
                }
            }

            // 8. Non-alpha literal run (digits / hyphens / punctuation) or raw character fallback so DP never dead-ends
            if !isAlpha0 {
                var runEnd = pos + 1
                while runEnd < L {
                    let b = lowerBytes[runEnd]
                    if b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z") { break }
                    runEnd += 1
                }
                let runLen = runEnd - pos
                let rawSlice = String(rawChars[pos..<runEnd])
                edges.append((
                    runLen,
                    DecodedSegment(rawSlice: rawSlice, text: rawSlice, isEnglish: true),
                    Double(runLen) * 1.5, 0.0, false
                ))
            } else if edges.isEmpty {
                let rawSlice = String(rawChars[pos])
                edges.append((
                    1,
                    DecodedSegment(rawSlice: rawSlice, text: rawSlice, isEnglish: true),
                    -6.0, 0.0, false
                ))
            }

            // Expand beam
            for st in trimmedBeam {
                for e in edges {
                    if e.isFuzzy && st.fuzzyCount >= 1 { continue }
                    let nextPos = pos + e.len
                    var nextSegs = st.segments
                    nextSegs.append(e.seg)
                    let switchPen = (!st.segments.isEmpty && st.lastIsEnglish != e.seg.isEnglish) ? -0.35 : 0.0
                    let nextState = PathState(
                        score: st.score + e.score + switchPen,
                        segments: nextSegs,
                        fuzzyPenalty: st.fuzzyPenalty + e.fuzzyPen,
                        fuzzyCount: st.fuzzyCount + (e.isFuzzy ? 1 : 0),
                        lastIsEnglish: e.seg.isEnglish,
                        consumed: nextPos
                    )
                    states[nextPos].append(nextState)
                }
            }
        }

        // Collect & score final full-span paths
        let finalStates = states[L]
        var bestByText: [String: Candidate] = [:]
        bestByText.reserveCapacity(finalStates.count + 4)

        let hasTopics = memSnap.hasActiveTopics
        let hasMargins = memSnap.hasUserMargins
        let hasForgotten = memSnap.hasForgotten

        for st in finalStates {
            let text = joinSegments(st.segments)
            guard !text.isEmpty else { continue }
            var totalScore = st.score
            if hasTopics {
                totalScore += memSnap.cacheBonus(forCandidateText: text, segments: st.segments) * 2.5
            }
            if hasMargins {
                totalScore += memSnap.contextMarginBonus(
                    rawCode: lowerStr,
                    text: text,
                    precedingText: context.precedingText,
                    appPrior: context.appPrior
                ) * 2.5
            }
            if hasForgotten && memSnap.isForgotten(rawCode: lowerStr, text: text) {
                totalScore += UserMemorySnapshot.forgottenScorePenalty
            }
            // Note: Candidate.fuzzyPenalty is conventionally stored as negative;
            // NeuralEngine checks `fb.fuzzyPenalty < -0.01`, so store negative penalty `-st.fuzzyPenalty`.
            let cand = Candidate(
                text: text,
                rawCode: rawCode,
                score: totalScore,
                source: .lexicon,
                segments: st.segments,
                consumedCodeLength: L,
                fuzzyPenalty: -st.fuzzyPenalty
            )
            if let prev = bestByText[text], prev.score >= cand.score { continue }
            bestByText[text] = cand
        }

        if bestByText[rawCode] == nil {
            bestByText[rawCode] = Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -999.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: L
            )
        }

        return bestByText.values
            .sorted { $0.score != $1.score ? $0.score > $1.score : $0.text < $1.text }
            .prefix(topK)
            .map { $0 }
    }

    /// Maximum number of leading atomic chunks (1 CJK char or 1 English token) surfaced in the Top-1 spine.
    public static let maxSpineChunks: Int = 4

    private struct AlignedSpineChunk {
        let text: String
        let rawSlice: String
        let isEnglish: Bool
        let isProperNoun: Bool
    }

    /// Strictly align `top1` segments back to `rawCode` into atomic chunks (1 CJK char = 2 keys,
    /// 1 English token = exact matching rawSlice). Returns `nil` on any alignment mismatch so
    /// partial locking can never misalign `remainingRawCode`.
    private static func extractAlignedTop1Chunks(from top1: Candidate, rawCode: String) -> [AlignedSpineChunk]? {
        guard !top1.isPartial,
              top1.consumedCodeLength >= rawCode.count,
              !top1.segments.isEmpty
        else { return nil }

        let joinedRaw = top1.segments.map(\.rawSlice).joined()
        guard joinedRaw.count == rawCode.count,
              joinedRaw.lowercased() == rawCode.lowercased()
        else { return nil }

        var chunks: [AlignedSpineChunk] = []
        chunks.reserveCapacity(rawCode.count / 2 + 2)
        for seg in top1.segments {
            guard !seg.text.isEmpty, !seg.rawSlice.isEmpty else { return nil }
            if seg.isEnglish {
                // Require exact case-insensitive match to guarantee no punctuation/fuzzy length drift (e.g. `Node.js`).
                guard seg.text.lowercased() == seg.rawSlice.lowercased() else { return nil }
                chunks.append(AlignedSpineChunk(
                    text: seg.text,
                    rawSlice: seg.rawSlice,
                    isEnglish: true,
                    isProperNoun: seg.isProperNoun
                ))
            } else {
                let chars = Array(seg.text)
                let rawChars = Array(seg.rawSlice)
                guard chars.allSatisfy(MixedTextFormatter.isCJK),
                      chars.count * 2 == rawChars.count
                else { return nil }
                for i in 0..<chars.count {
                    chunks.append(AlignedSpineChunk(
                        text: String(chars[i]),
                        rawSlice: String(rawChars[(i * 2)..<(i * 2 + 2)]),
                        isEnglish: false,
                        isProperNoun: false
                    ))
                }
            }
        }
        return chunks.count >= 2 ? chunks : nil
    }

    /// Synthesize strictly decreasing Top-1 spine prefixes (up to `maxSpineChunks` atomic chunks)
    /// in one linear build, preserving Top-1 canonical casing, Pangu spacing, and fuzzy penalty.
    private func buildTop1SpinePrefixes(from top1: Candidate, rawCode: String) -> [Candidate] {
        guard let chunks = Self.extractAlignedTop1Chunks(from: top1, rawCode: rawCode) else {
            return []
        }
        let spineCount = min(Self.maxSpineChunks, chunks.count - 1)
        guard spineCount >= 1 else { return [] }

        var ascending: [Candidate] = []
        ascending.reserveCapacity(spineCount)
        var rawJoinedText = ""
        var consumed = 0
        var segs: [DecodedSegment] = []

        for k in 0..<spineCount {
            let chunk = chunks[k]
            rawJoinedText += chunk.text
            consumed += chunk.rawSlice.count
            if !chunk.isEnglish, let last = segs.last, !last.isEnglish {
                segs[segs.count - 1] = DecodedSegment(
                    rawSlice: last.rawSlice + chunk.rawSlice,
                    text: last.text + chunk.text,
                    isEnglish: false
                )
            } else {
                segs.append(DecodedSegment(
                    rawSlice: chunk.rawSlice,
                    text: chunk.text,
                    isEnglish: chunk.isEnglish,
                    isProperNoun: chunk.isProperNoun
                ))
            }
            guard consumed > 0, consumed < rawCode.count else { continue }
            ascending.append(Candidate(
                text: formatter.applyPanguSpacing(rawJoinedText),
                rawCode: rawCode,
                score: top1.score - 2.0 - Double(spineCount - 1 - k) * 0.5,
                source: top1.source,
                segments: segs,
                consumedCodeLength: consumed,
                fuzzyPenalty: top1.fuzzyPenalty
            ))
        }
        return ascending.reversed()
    }

    /// Interleave shorter prefix candidates into clause candidate lists for IMKit partial selection.
    ///
    /// Layout invariants (layered by linguistic unit):
    /// - 3-key odd codes: retain up to 6 full-span completions, then leading `plen == 2` single characters.
    /// - 4-key 2-char words: retain all verified dictionary words (up to 48) + at most 3 synthetic splices,
    ///   then leading `plen == 2` single characters (strictly non-increasing `consumedCodeLength`).
    /// - 5-8-key 3-4-char words/short phrases (word-level homophone ambiguity):
    ///   (a) Up to 3 full-span word alternatives at front (so e.g. `不要制服`/`乐福鞋`/`大改动` remain 1-key reachable);
    ///   (b) Top-1 spine prefix block (strictly decreasing `consumedCodeLength`);
    ///   (c) Alternative partial prefix tail ordered by score descending.
    /// - >=9-key clauses (5+ chars, Apple-style sentence-level layout):
    ///   (a) Strictly Top-1 full-span sentence at slot 1;
    ///   (b) Top-1 spine prefix block (up to 4 atomic chunks, strictly decreasing `consumedCodeLength`);
    ///   (c) Alternative partial prefix tail (dictionary multi-char, leading English, and all leading
    ///       single-char homophones) ordered by score descending with `consumedCodeLength` descending as tiebreak.
    public func interleavePrefixCandidates(
        rawCode: String,
        context: TypingContext,
        fullSpanCandidates: [Candidate],
        limit: Int
    ) -> [Candidate] {
        guard rawCode.count >= 3, limit > 0 else {
            return Array(fullSpanCandidates.prefix(limit))
        }
        let memSnap = userMemory.snapshot()
        let lower = rawCode.lowercased()
        let lowerBytes = Array(lower.utf8)
        let usesSpineLayout = rawCode.count >= 5
        let isLongSentence = rawCode.count >= 9

        var out: [Candidate] = []
        if rawCode.count == 4 {
            let verified4 = Set(lookupChineseMerged(code: lower, memSnap: memSnap, limit: max(limit, 64)).map(\.text))
            var synthCount = 0
            let maxSynth = verified4.isEmpty ? 6 : 3
            for cand in fullSpanCandidates {
                if out.count >= 48 { break }
                let isVerified = verified4.contains(cand.text)
                    || (cand.segments.count == 1 && cand.segments[0].isEnglish)
                if isVerified {
                    out.append(cand)
                } else if synthCount < maxSynth {
                    out.append(cand)
                    synthCount += 1
                }
            }
            if out.isEmpty {
                out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
            }
        } else if rawCode.count == 3 {
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 6)))
        } else if !isLongSentence {
            // 5-8 keys (3-4 char words): keep up to 3 full-span word alternatives before spine/prefix fallback.
            out = Array(fullSpanCandidates.prefix(min(fullSpanCandidates.count, 3)))
        } else if let top1 = fullSpanCandidates.first {
            // >=9 keys (5+ char sentences): strictly Top-1 full sentence, pure Apple style.
            out = [top1]
        }
        var seen = Set(out.map(\.text))

        // Zone 2 (for >=5-key inputs): Top-1 spine prefixes in strictly decreasing length order.
        if usesSpineLayout, let top1 = fullSpanCandidates.first {
            for item in buildTop1SpinePrefixes(from: top1, rawCode: rawCode) where seen.insert(item.text).inserted {
                out.append(item)
                if out.count >= limit { return Array(out.prefix(limit)) }
            }
        }

        // Zone 3: Alternative dictionary & leading English prefixes.
        var altPrefixes: [Candidate] = []
        @inline(__always)
        func appendAlt(text: String, score: Double, slice: String, consumed: Int, isEnglish: Bool, isProperNoun: Bool = false) {
            guard seen.insert(text).inserted else { return }
            altPrefixes.append(Candidate(
                text: text,
                rawCode: rawCode,
                score: score,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: slice, text: text, isEnglish: isEnglish, isProperNoun: isProperNoun)],
                consumedCodeLength: consumed
            ))
        }

        let maxPrefLen = min(rawCode.count - 1, usesSpineLayout ? 8 : 4)
        var plen = maxPrefLen - (maxPrefLen % 2)
        if plen >= rawCode.count { plen -= 2 }
        while plen >= 2 {
            let slice = String(lower.prefix(plen))
            let perLenLimit = (plen == 2) ? max(24, limit) : (plen == 4 ? 6 : 3)
            for entry in lookupChineseMerged(code: slice, memSnap: memSnap, limit: perLenLimit) {
                appendAlt(text: entry.text, score: entry.score, slice: slice, consumed: plen, isEnglish: false)
            }
            plen -= 2
        }

        // Surface leading English word prefix if long mixed code starts with an English word (e.g. `pytorchmofa` -> `PyTorch`).
        let maxEnLen = min(rawCode.count - 1, 16)
        if let mmap = mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.stepEnglishTrie(bytes: buf, startingAt: 0, maxLength: maxEnLen, minLength: 2) { elen, hit in
                    let entry = mmap.entry(from: hit)
                    appendAlt(text: entry.text, score: entry.score, slice: String(rawCode.prefix(elen)), consumed: elen, isEnglish: true, isProperNoun: entry.isProperNoun)
                }
            }
        }
        if let overlay = lexicon?.englishOverlaySnapshot(), overlay.hasEntries {
            lowerBytes.withUnsafeBufferPointer { buf in
                for elen in stride(from: maxEnLen, through: 2, by: -1) {
                    for entry in overlay.lookupExact(lowerBytes: buf, start: 0, end: elen).prefix(1) {
                        appendAlt(text: entry.text, score: entry.score, slice: String(rawCode.prefix(elen)), consumed: elen, isEnglish: entry.isEnglish, isProperNoun: entry.isProperNoun)
                    }
                }
            }
        }

        if usesSpineLayout {
            altPrefixes.sort {
                if $0.score != $1.score { return $0.score > $1.score }
                return $0.consumedCodeLength > $1.consumedCodeLength
            }
        } else {
            altPrefixes.sort {
                if $0.consumedCodeLength != $1.consumedCodeLength { return $0.consumedCodeLength > $1.consumedCodeLength }
                return $0.score > $1.score
            }
        }

        let remaining = limit - out.count
        if remaining > 0 {
            out.append(contentsOf: altPrefixes.prefix(remaining))
        }
        return out
    }

    // MARK: - Private Helpers

    private func decodeSingleKey(rawCode: String, memSnap: UserMemorySnapshot, topK: Int) -> [Candidate] {
        guard let firstChar = rawCode.first else { return [] }
        // Preserve explicit single uppercase ASCII letter (e.g. "A", "O") as Top-1
        if firstChar.isASCII && firstChar.isUppercase {
            return [Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: 1
            )]
        }
        let lower = rawCode.lowercased()
        guard let ch = lower.first else { return [] }
        let entries = lookupChineseInitialMerged(initial: ch, memSnap: memSnap, limit: max(topK, 10))
        var out: [Candidate] = []
        out.reserveCapacity(entries.count + 1)
        var seen = Set<String>()
        for entry in entries where seen.insert(entry.text).inserted {
            out.append(Candidate(
                text: entry.text,
                rawCode: rawCode,
                score: entry.score,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: entry.text, isEnglish: false)],
                consumedCodeLength: 1
            ))
        }
        if seen.insert(rawCode).inserted {
            out.append(Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: -10.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: 1
            ))
        }
        return Array(out.prefix(topK))
    }

    private func lookupChineseMerged(code: String, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChinese(spCode: code, limit: limit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChinese(spCode: code, limit: limit))
        }
        return memSnap.applyUserFreqBoosts(combined, rawCode: code, limit: limit, isSingleInitialKey: false, includeUserChinesePhrases: true)
    }

    private func lookupChineseOddMerged(prefix: String, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        let exactLen = prefix.count + 1
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChineseOddPrefix(spPrefix: prefix, exactCodeLength: exactLen, limit: limit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChinesePrefix(spPrefix: prefix, exactCodeLength: exactLen, limit: limit))
        }
        combined.append(contentsOf: memSnap.userPhrases(matchingPrefix: prefix, exactCodeLength: exactLen))
        return UserMemorySnapshot.deduplicateOverlayEntries(combined, limit: limit)
    }

    private func lookupChineseInitialMerged(initial: Character, memSnap: UserMemorySnapshot, limit: Int) -> [LexiconEntry] {
        var combined: [LexiconEntry] = []
        if let mmap = mmapLexicon {
            combined.append(contentsOf: mmap.lookupChineseInitial(initial: initial, limit: limit))
        }
        if let lex = lexicon {
            combined.append(contentsOf: lex.lookupChineseInitial(initial: initial, limit: limit))
        }
        return memSnap.applyUserFreqBoosts(combined, rawCode: String(initial), limit: limit, isSingleInitialKey: true, includeUserChinesePhrases: false)
    }

    private func hasExactTwoKeyEnglish(
        lowerBytes: [UInt8],
        start: Int,
        sp2: String,
        overlaySnap: EnglishOverlaySnapshot?
    ) -> Bool {
        if let mmap = mmapLexicon {
            var found = false
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.forEachEnglishExact(lowerBytes: buf, start: start, end: start + 2, limit: 1) { _ in
                    found = true
                }
            }
            if found { return true }
        }
        if let overlaySnap, overlaySnap.hasEntries {
            let hasOverlayEn = lowerBytes.withUnsafeBufferPointer { buf in
                overlaySnap.lookupExact(lowerBytes: buf, start: start, end: start + 2).contains(where: \.isEnglish)
            }
            if hasOverlayEn { return true }
        }
        if let lex = lexicon, !lex.lookupEnglish(key: sp2, limit: 1).isEmpty {
            return true
        }
        return false
    }

    private func preserveExplicitUppercase(rawSlice: String, canonical: String) -> String {
        if rawSlice.contains(where: \.isUppercase) && canonical.lowercased() == rawSlice.lowercased() {
            return rawSlice
        }
        return canonical
    }

    private func joinSegments(_ segments: [DecodedSegment]) -> String {
        var out = ""
        for (i, seg) in segments.enumerated() {
            if i > 0, let last = out.last, let first = seg.text.first {
                // Insert space before an ASCII word preceded by an ASCII letter or standalone digit
                // (`error` + `code` -> `error code`, `5` + `percent` -> `5 percent`),
                // while keeping English word + trailing version/digit glued tightly (`Python` + `3` -> `Python3`).
                let lastIsAsciiAlnum = MixedTextFormatter.isASCIIAlphaNum(last)
                let firstIsAsciiLetter = first.isASCII && first.isLetter
                if lastIsAsciiAlnum && firstIsAsciiLetter {
                    out.append(" ")
                }
            }
            out.append(seg.text)
        }
        return formatter.applyPanguSpacing(out)
    }
}
