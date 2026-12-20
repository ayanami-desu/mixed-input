import Foundation

extension WordLatticeDecoder {
    static let knownDotExtensions: Set<String> = [
        "ts", "js", "py", "rs", "go", "md", "sh", "rb", "kt", "cc", "hh",
        "tsx", "jsx", "css", "scss", "html", "htm", "vue", "xml", "yml", "yaml",
        "json", "jsonl", "toml", "ini", "cfg", "env", "sql", "csv", "tsv", "txt",
        "log", "bin", "dat", "pdf", "png", "jpg", "jpeg", "gif", "svg", "webp",
        "zip", "tar", "gz", "dmg", "pkg", "app", "exe", "dll", "so", "dylib",
        "swift", "java", "cpp", "hpp", "php", "lua", "zig", "lock", "plist",
        "io", "ai", "dev", "com", "org", "net", "cn", "co", "me", "gg", "xyz",
    ]

    struct SpanEdgeKey: Hashable {
        let end: Int
        let flags: UInt8
        let text: String
    }

    struct LatticeEdge {
        let start: Int
        let end: Int
        let text: String
        let rawSlice: String
        let edgeScore: Double
        let endState: Int32
        var isEnglish: Bool = false
        var isProperNoun: Bool = false
        var isUserHotword: Bool = false
        var isWorkspaceSafe: Bool = false
        var isFuzzy: Bool = false
        var fuzzyPenalty: Double = 0.0
        var isLiteralSymbol: Bool = false
        var firstCjkID: UInt16 = 0
        var endStateIdx: Int32 = 0
    }

    struct LatticeGraph {
        let length: Int
        var allEdges: [LatticeEdge]
        var outgoingStart: [Int]
        var outgoingCount: [Int]
        var incomingStateLists: [[Int32]]
    }

    private struct GraphBuildState {
        let rawChars: [Character]
        let lowerStr: String
        let lowerBytes: [UInt8]
        let rawBytes: [UInt8]
        let length: Int
        let context: TypingContext
        let memSnap: UserMemorySnapshot
        let overlaySnap: EnglishOverlaySnapshot?
        let topK: Int
        let exactLongEnCovered: [Bool]
        let alphaRunLength: [Int]

        var allEdges: [LatticeEdge]
        var outgoingStart: [Int]
        var outgoingCount: [Int]
        var reachable: [Bool]
        var incomingStateMaps: [[Int32: Int32]]
        var incomingStateLists: [[Int32]]
        var spanDedup: [SpanEdgeKey: Int]

        @inline(__always)
        mutating func registerIncomingState(_ state: Int32, at pos: Int) -> Int32 {
            if let existing = incomingStateMaps[pos][state] {
                return existing
            }
            let newIdx = Int32(incomingStateLists[pos].count)
            incomingStateMaps[pos][state] = newIdx
            incomingStateLists[pos].append(state)
            return newIdx
        }

        @inline(__always)
        mutating func addEdge(_ candidate: LatticeEdge) {
            let flags: UInt8 = (candidate.isEnglish ? 1 : 0) | (candidate.isFuzzy ? 2 : 0)
            let dedupKey = SpanEdgeKey(end: candidate.end, flags: flags, text: candidate.text)
            if let existingIdx = spanDedup[dedupKey] {
                if candidate.edgeScore > allEdges[existingIdx].edgeScore {
                    var updated = candidate
                    updated.endStateIdx = allEdges[existingIdx].endStateIdx
                    allEdges[existingIdx] = updated
                }
                return
            }
            var edge = candidate
            edge.endStateIdx = registerIncomingState(edge.endState, at: edge.end)
            reachable[edge.end] = true
            spanDedup[dedupKey] = allEdges.count
            allEdges.append(edge)
        }
    }

    func buildLatticeGraph(
        rawCode: String,
        lowerStr: String,
        context: TypingContext,
        memSnap: UserMemorySnapshot,
        topK: Int
    ) -> LatticeGraph {
        let rawChars = Array(rawCode)
        let lowerBytes = Array(lowerStr.utf8)
        let rawBytes = Array(rawCode.utf8)
        let L = lowerBytes.count
        let overlaySnap = lexicon?.englishOverlaySnapshot()
        let exactLongEnCovered = computeExactLongEnglishMask(lowerBytes: lowerBytes)
        var alphaRunLength = Array(repeating: 0, count: L)
        var alphaRun = 0
        for i in stride(from: L - 1, through: 0, by: -1) {
            let b = lowerBytes[i]
            if b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z") {
                alphaRun += 1
                alphaRunLength[i] = alphaRun
            } else {
                alphaRun = 0
            }
        }

        let precedingCjkID: UInt16 = {
            guard let lastCh = context.precedingText.last, MixedTextFormatter.isCJK(lastCh) else { return 0 }
            return vocabMap.vocabID(for: lastCh)
        }()
        let initialState: Int32 = precedingCjkID > 0 ? Int32(precedingCjkID) : Self.stateBOS

        var allEdges: [LatticeEdge] = []
        allEdges.reserveCapacity(L * 20)
        var reachable = Array(repeating: false, count: L + 1)
        reachable[0] = true
        var incomingStateMaps: [[Int32: Int32]] = Array(repeating: [:], count: L + 1)
        var incomingStateLists: [[Int32]] = Array(repeating: [], count: L + 1)
        incomingStateMaps[0][initialState] = 0
        incomingStateLists[0] = [initialState]
        var spanDedup: [SpanEdgeKey: Int] = [:]
        spanDedup.reserveCapacity(64)

        var state = GraphBuildState(
            rawChars: rawChars,
            lowerStr: lowerStr,
            lowerBytes: lowerBytes,
            rawBytes: rawBytes,
            length: L,
            context: context,
            memSnap: memSnap,
            overlaySnap: overlaySnap,
            topK: topK,
            exactLongEnCovered: exactLongEnCovered,
            alphaRunLength: alphaRunLength,
            allEdges: allEdges,
            outgoingStart: Array(repeating: 0, count: L + 1),
            outgoingCount: Array(repeating: 0, count: L + 1),
            reachable: reachable,
            incomingStateMaps: incomingStateMaps,
            incomingStateLists: incomingStateLists,
            spanDedup: spanDedup
        )

        for pos in 0..<L {
            state.outgoingStart[pos] = state.allEdges.count
            guard state.reachable[pos] else { continue }

            state.spanDedup.removeAll(keepingCapacity: true)
            let edgeBase = state.allEdges.count
            let b0 = state.lowerBytes[pos]
            let isAlpha0 = (b0 >= UInt8(ascii: "a") && b0 <= UInt8(ascii: "z"))

            var exactBaseCnMask: UInt32 = 0
            if isAlpha0 {
                let (hasExact2, hasExact4, baseCnMask) = addChineseEdges(at: pos, state: &state)
                exactBaseCnMask = baseCnMask
                if enableFuzzyTyping && !state.exactLongEnCovered[pos] {
                    addFuzzyShuangpinEdges(at: pos, hasExact2: hasExact2, hasExact4: hasExact4, state: &state)
                }
            }
            addMixedCompoundEdges(at: pos, isAlpha0: isAlpha0, state: &state)
            let exactEnLengths = addEnglishEdges(at: pos, isAlpha0: isAlpha0, state: &state)
            if enableFuzzyTyping && state.alphaRunLength[pos] >= KeyboardGeometry.minEnglishFuzzyLength {
                addFuzzyEnglishEdges(at: pos, exactEnLengths: exactEnLengths, exactBaseCnMask: exactBaseCnMask, state: &state)
            }
            addLiteralFallbackEdge(at: pos, isAlpha0: isAlpha0, edgeBase: edgeBase, state: &state)

            state.outgoingCount[pos] = state.allEdges.count - edgeBase
        }
        state.outgoingStart[L] = state.allEdges.count

        return LatticeGraph(
            length: L,
            allEdges: state.allEdges,
            outgoingStart: state.outgoingStart,
            outgoingCount: state.outgoingCount,
            incomingStateLists: state.incomingStateLists
        )
    }

    // MARK: - Position Edge Builders

    /// Protect exact >=4-char non-Xiaohe English spans (e.g. `lint`, `loki`, `google`)
    /// from being hijacked by fuzzy Shuangpin guessing.
    private func computeExactLongEnglishMask(lowerBytes: [UInt8]) -> [Bool] {
        let L = lowerBytes.count
        var covered = Array(repeating: false, count: L)
        guard let mmap = mmapLexicon else { return covered }
        lowerBytes.withUnsafeBufferPointer { buf in
            for p in 0..<L {
                let b = buf[p]
                guard b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z") else { continue }
                let maxLen = min(L - p, 24)
                guard maxLen >= 4 else { continue }
                mmap.stepEnglishTrie(bytes: buf, startingAt: p, maxLength: maxLen, minLength: 4) { elen, hit in
                    guard !hit.flags.contains(.isMixedCnEn) else { return }
                    var allValidSp = (elen % 2 == 0)
                    if allValidSp {
                        var k = 0
                        while k < elen {
                            if !scheme.isValidExactLowerPair(buf[p + k], buf[p + k + 1]) {
                                allValidSp = false
                                break
                            }
                            k += 2
                        }
                    }
                    if !allValidSp {
                        for i in p..<(p + elen) { covered[i] = true }
                    }
                }
            }
        }
        return covered
    }

    private func addChineseEdges(at pos: Int, state: inout GraphBuildState) -> (hasExact2: Bool, hasExact4: Bool, exactBaseCnMask: UInt32) {
        let remaining = state.length - pos
        let maxCnLen = min(remaining, 12)
        var hasExact2 = false
        var hasExact4 = false
        var exactBaseCnMask: UInt32 = 0

        // 1. Exact Chinese multi-char & single-char syllables (even lengths 2..min(12, remaining)).
        var len = 2
        while len <= maxCnLen {
            let slice = asciiSlice(state.lowerBytes, pos: pos, len: len)
            let lim: Int
            if pos == 0 && len == state.length {
                lim = max(state.topK, 24)
            } else if len == 2 {
                lim = config.cnSingleCharLimit
            } else if len == 4 {
                lim = config.cnTwoCharLimit
            } else if len == 6 {
                lim = config.cnThreeCharLimit
            } else {
                lim = config.cnLongWordLimit
            }
            let (entries, hasBaseHit) = lookupChineseMergedWithBaseHit(
                lowerBytes: state.lowerBytes,
                start: pos,
                len: len,
                code: slice,
                memSnap: state.memSnap,
                limit: lim
            )
            if hasBaseHit {
                exactBaseCnMask |= (UInt32(1) << UInt32(len))
            }
            if !entries.isEmpty {
                if len == 2 { hasExact2 = true }
                if len == 4 { hasExact4 = true }
                let multiBonus = Double(len / 2 - 1) * config.multiCharWordBonus
                for entry in entries {
                    addChineseWordEdge(entry: entry, pos: pos, len: len, rawSlice: slice, extraScore: multiBonus + config.cnSegmentPenalty, includeInternal: true, state: &state)
                }
            }
            len += 2
        }

        // 2. Odd-length trailing Chinese prefix words (e.g. `dvl` -> `对了`, `vegegsn` -> `这个功能`).
        if remaining >= 3 && remaining <= 9 && remaining % 2 == 1 {
            let slice = asciiSlice(state.lowerBytes, pos: pos, len: remaining)
            let multiBonus = Double((remaining + 1) / 2 - 1) * config.multiCharWordBonus
            for entry in lookupChineseOddMerged(prefix: slice, memSnap: state.memSnap, limit: 6) {
                addChineseWordEdge(entry: entry, pos: pos, len: remaining, rawSlice: slice, extraScore: multiBonus + config.cnSegmentPenalty - 0.10, includeInternal: true, state: &state)
            }
        }

        // 3. Trailing 1-key Chinese initial completion at end of string.
        if remaining == 1 {
            let ch = Character(UnicodeScalar(state.lowerBytes[pos]))
            let rawSlice = String(state.rawChars[pos])
            for entry in lookupChineseInitialMerged(initial: ch, memSnap: state.memSnap, limit: 6) {
                addChineseWordEdge(entry: entry, pos: pos, len: 1, rawSlice: rawSlice, extraScore: -2.4, includeInternal: false, state: &state)
            }
        }

        return (hasExact2, hasExact4, exactBaseCnMask)
    }

    @inline(__always)
    private func addChineseWordEdge(
        entry: LexiconEntry,
        pos: Int,
        len: Int,
        rawSlice: String,
        extraScore: Double,
        isFuzzy: Bool = false,
        fuzzyPenalty: Double = 0.0,
        includeInternal: Bool,
        state: inout GraphBuildState
    ) {
        let (firstID, lastID, internalBg, suffixBonus) = analyzeChineseWord(entry.text)
        state.addEdge(LatticeEdge(
            start: pos,
            end: pos + len,
            text: entry.text,
            rawSlice: rawSlice,
            edgeScore: entry.score + extraScore + (includeInternal ? (internalBg + suffixBonus) : 0.0),
            endState: lastID > 0 ? Int32(lastID) : Self.stateUnknownCjk,
            isProperNoun: isFuzzy ? false : entry.isProperNoun,
            isFuzzy: isFuzzy,
            fuzzyPenalty: fuzzyPenalty,
            firstCjkID: firstID
        ))
    }

    private func addFuzzyShuangpinEdges(at pos: Int, hasExact2: Bool, hasExact4: Bool, state: inout GraphBuildState) {
        let alphaRun = state.alphaRunLength[pos]

        if alphaRun >= 4 && !hasExact4 && !state.exactLongEnCovered[pos + 2] {
            let sp4 = asciiSlice(state.lowerBytes, pos: pos, len: 4)
            let bothHalvesValid = scheme.isValidExactLowerPair(state.lowerBytes[pos], state.lowerBytes[pos + 1])
                && scheme.isValidExactLowerPair(state.lowerBytes[pos + 2], state.lowerBytes[pos + 3])
            let validExtraPen = bothHalvesValid ? config.validSyllableFuzzyPenalty : 0.0

            for tr in KeyboardGeometry.fuzzyShuangpinTranspositions(for: sp4, scheme: scheme, hasExactPhraseMatch: false) {
                for entry in lookupChineseMerged(code: tr.code, memSnap: state.memSnap, limit: 3) where entry.text.count == 2 {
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
                    for entry in lookupChineseMerged(code: cand4, memSnap: state.memSnap, limit: 2) where entry.text.count == 2 {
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
                    for entry in lookupChineseMerged(code: edit.code, memSnap: state.memSnap, limit: 2) {
                        addChineseWordEdge(entry: entry, pos: pos, len: 2, rawSlice: sp2, extraScore: config.cnSegmentPenalty + edit.penalty, isFuzzy: true, fuzzyPenalty: abs(edit.penalty), includeInternal: false, state: &state)
                    }
                }
            }
        }
    }

    private func addMixedCompoundEdges(at pos: Int, isAlpha0: Bool, state: inout GraphBuildState) {
        let remaining = state.length - pos
        if let mmap = mmapLexicon {
            let mixedMatches = state.lowerBytes.withUnsafeBufferPointer { buf in
                mmap.lookupMixedCnEnMatches(in: buf, startingAt: pos, maxLength: min(remaining, 14), limitPerLength: 2)
            }
            for (mlen, entries) in mixedMatches {
                let rawSlice = String(state.rawChars[pos..<(pos + mlen)])
                for entry in entries {
                    let (firstID, lastID) = analyzeBoundaryChars(entry.text)
                    let endState: Int32 = lastID > 0 ? Int32(lastID) : (entry.isEnglish ? Self.stateEnglish : Self.stateUnknownCjk)
                    state.addEdge(LatticeEdge(
                        start: pos,
                        end: pos + mlen,
                        text: entry.text,
                        rawSlice: rawSlice,
                        edgeScore: entry.score + Double(mlen) * 0.65,
                        endState: endState,
                        isEnglish: entry.isEnglish,
                        isProperNoun: entry.isProperNoun,
                        firstCjkID: firstID
                    ))
                }
            }
        }
        if let lex = lexicon, isAlpha0, remaining >= 3 {
            let slice3 = asciiSlice(state.lowerBytes, pos: pos, len: 3)
            for entry in lex.lookupChinese(spCode: slice3, limit: 2) where entry.text.contains(where: \.isASCII) {
                let rawSlice = String(state.rawChars[pos..<(pos + 3)])
                let (firstID, lastID) = analyzeBoundaryChars(entry.text)
                state.addEdge(LatticeEdge(
                    start: pos,
                    end: pos + 3,
                    text: entry.text,
                    rawSlice: rawSlice,
                    edgeScore: entry.score + 2.0,
                    endState: lastID > 0 ? Int32(lastID) : Self.stateUnknownCjk,
                    isProperNoun: entry.isProperNoun,
                    firstCjkID: firstID
                ))
            }
        }
    }

    private func addEnglishEdges(at pos: Int, isAlpha0: Bool, state: inout GraphBuildState) -> Set<Int> {
        let L = state.length
        let remaining = L - pos
        var exactEnLengths = Set<Int>()
        let maxEnLen = min(remaining, 24)
        let precededByCodeSep = pos > 0 && (
            state.lowerBytes[pos - 1] == UInt8(ascii: ".")
            || state.lowerBytes[pos - 1] == UInt8(ascii: "-")
            || state.lowerBytes[pos - 1] == UInt8(ascii: "_")
            || state.lowerBytes[pos - 1] == UInt8(ascii: "/")
        )
        let lowerBytes = state.lowerBytes
        let followedByDigit: (Int) -> Bool = { elen in
            let nextIdx = pos + elen
            return nextIdx < L && lowerBytes[nextIdx] >= UInt8(ascii: "0") && lowerBytes[nextIdx] <= UInt8(ascii: "9")
        }
        let followedByDot: (Int) -> Bool = { elen in
            let nextIdx = pos + elen
            return nextIdx < L && lowerBytes[nextIdx] == UInt8(ascii: ".")
        }

        if let mmap = mmapLexicon {
            lowerBytes.withUnsafeBufferPointer { buf in
                mmap.stepEnglishTrie(bytes: buf, startingAt: pos, maxLength: maxEnLen, minLength: 2) { elen, hit in
                    guard !hit.flags.contains(.isMixedCnEn) else { return }
                    exactEnLengths.insert(elen)
                    let entry = mmap.entry(from: hit)
                    if followedByDigit(elen), let lastC = entry.text.last, lastC.isNumber { return }
                    let rawSlice = String(state.rawChars[pos..<(pos + elen)])
                    let hasUpper = rawSlice.contains(where: \.isUppercase)
                    let text = (precededByCodeSep || followedByDot(elen)) && !hasUpper
                        ? rawSlice.lowercased()
                        : preserveExplicitUppercase(rawSlice: rawSlice, canonical: entry.text)
                    let lenBonus = Double(elen) * (elen >= 4 ? 1.15 : 0.72)
                    let priorAdj = (state.context.appPrior == .englishHeavy && elen <= 6) ? 3.5 : 0.0
                    let upperBonus = hasUpper ? 3.5 : 0.0
                    let codeCtxBonus = (precededByCodeSep || followedByDot(elen)) ? 2.5 : 0.0
                    state.addEdge(LatticeEdge(
                        start: pos,
                        end: pos + elen,
                        text: text,
                        rawSlice: rawSlice,
                        edgeScore: entry.score + lenBonus + priorAdj + upperBonus + codeCtxBonus - 1.4,
                        endState: precededByCodeSep ? Self.stateLiteral : Self.stateEnglish,
                        isEnglish: true,
                        isProperNoun: entry.isProperNoun,
                        isLiteralSymbol: precededByCodeSep
                    ))
                }
            }
        }

        if let overlaySnap = state.overlaySnap, overlaySnap.hasEntries {
            let maxOverlayLen = min(remaining, 32)
            lowerBytes.withUnsafeBufferPointer { buf in
                overlaySnap.stepTrie(bytes: buf, startingAt: pos, maxLength: maxOverlayLen, minLength: 2) { elen, hits in
                    exactEnLengths.insert(elen)
                    let rawSlice = String(state.rawChars[pos..<(pos + elen)])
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
                        let priorAdj = (entry.isEnglish && state.context.appPrior == .englishHeavy && elen <= 6) ? 4.5 : 0.0
                        let upperBonus = (entry.isEnglish && hasUpper) ? 4.5 : 0.0
                        let originBonus = isHotword ? 4.0 : (isWorkspace ? 1.2 : 0.0)
                        let s = entry.score + lenBonus + priorAdj + upperBonus + originBonus + (entry.isProperNoun ? 1.5 : 0.0) - 0.8
                        let (firstID, lastID) = entry.isEnglish ? (UInt16(0), UInt16(0)) : analyzeBoundaryChars(text)
                        let endState: Int32 = entry.isEnglish ? Self.stateEnglish : (lastID > 0 ? Int32(lastID) : Self.stateUnknownCjk)
                        state.addEdge(LatticeEdge(
                            start: pos,
                            end: pos + elen,
                            text: text,
                            rawSlice: rawSlice,
                            edgeScore: s,
                            endState: endState,
                            isEnglish: entry.isEnglish,
                            isProperNoun: entry.isProperNoun,
                            isUserHotword: isHotword,
                            isWorkspaceSafe: isWorkspace,
                            firstCjkID: firstID
                        ))
                    }
                }
            }
        }

        // Post-dot file extension / TLD literal (e.g. `google.ts`, `main.rs`, `foo.py`).
        if pos > 0 && lowerBytes[pos - 1] == UInt8(ascii: ".") && isAlpha0 {
            for elen in 1...min(remaining, 5) {
                let b = lowerBytes[pos + elen - 1]
                if !(b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z")) { break }
                let slice = asciiSlice(state.lowerBytes, pos: pos, len: elen)
                if Self.knownDotExtensions.contains(slice) {
                    let rawSlice = String(state.rawChars[pos..<(pos + elen)])
                    state.addEdge(LatticeEdge(
                        start: pos,
                        end: pos + elen,
                        text: rawSlice.contains(where: \.isUppercase) ? rawSlice : slice,
                        rawSlice: rawSlice,
                        edgeScore: Double(elen) * 1.4,
                        endState: Self.stateLiteral,
                        isEnglish: true,
                        isLiteralSymbol: true
                    ))
                }
            }
        }

        // Glued short ASCII alpha + digit code/version token (e.g. `fn2`, `.b3`, `v3`) ONLY when neither
        // the full token nor its alpha prefix is already covered by the English dictionary and never
        // crossing a lowercase->uppercase boundary (`zoP1` stays `做` + `P1`).
        if isAlpha0 && remaining >= 2 {
            let firstIsLower = state.rawChars[pos].isLowercase
            var alphaLen = 0
            while alphaLen < min(remaining, 4) {
                let b = lowerBytes[pos + alphaLen]
                guard b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z") else { break }
                if firstIsLower && alphaLen > 0 && state.rawChars[pos + alphaLen].isUppercase { break }
                alphaLen += 1
            }
            if alphaLen >= 1 && pos + alphaLen < L {
                let d0 = lowerBytes[pos + alphaLen]
                if d0 >= UInt8(ascii: "0") && d0 <= UInt8(ascii: "9") {
                    var digitLen = 0
                    while pos + alphaLen + digitLen < L && digitLen < 4 {
                        let d = lowerBytes[pos + alphaLen + digitLen]
                        guard d >= UInt8(ascii: "0") && d <= UInt8(ascii: "9") else { break }
                        digitLen += 1
                    }
                    let tokLen = alphaLen + digitLen
                    if !exactEnLengths.contains(tokLen) && !exactEnLengths.contains(alphaLen) {
                        let rawSlice = String(state.rawChars[pos..<(pos + tokLen)])
                        let hasUpper = rawSlice.contains(where: \.isUppercase)
                        let alphaIsValidCn = (alphaLen == 2 && scheme.isValidExactLowerPair(lowerBytes[pos], lowerBytes[pos + 1]))
                            || (alphaLen == 4
                                && scheme.isValidExactLowerPair(lowerBytes[pos], lowerBytes[pos + 1])
                                && scheme.isValidExactLowerPair(lowerBytes[pos + 2], lowerBytes[pos + 3]))
                        if precededByCodeSep || hasUpper || !alphaIsValidCn {
                            state.addEdge(LatticeEdge(
                                start: pos,
                                end: pos + tokLen,
                                text: rawSlice,
                                rawSlice: rawSlice,
                                edgeScore: Double(tokLen) * 1.15 + (hasUpper ? 2.5 : -0.8),
                                endState: Self.stateLiteral,
                                isEnglish: true,
                                isProperNoun: hasUpper,
                                isLiteralSymbol: true
                            ))
                        }
                    }
                }
            }
        }

        if state.rawChars[pos].isASCII && state.rawChars[pos].isUppercase && followedByDigit(1) {
            let rawSlice = String(state.rawChars[pos])
            state.addEdge(LatticeEdge(
                start: pos,
                end: pos + 1,
                text: rawSlice,
                rawSlice: rawSlice,
                edgeScore: 6.0,
                endState: Self.stateEnglish,
                isEnglish: true,
                isProperNoun: true
            ))
        }

        return exactEnLengths
    }

    private func addFuzzyEnglishEdges(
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
                    if !hasBaseCn, let lex = lexicon {
                        let cnSlice = asciiSlice(state.lowerBytes, pos: pos, len: elen)
                        hasBaseCn = !lex.lookupChinese(spCode: cnSlice, limit: 1).isEmpty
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

    private func addLiteralFallbackEdge(at pos: Int, isAlpha0: Bool, edgeBase: Int, state: inout GraphBuildState) {
        if !isAlpha0 {
            var runEnd = pos + 1
            while runEnd < state.length {
                let b = state.lowerBytes[runEnd]
                if b >= UInt8(ascii: "a") && b <= UInt8(ascii: "z") { break }
                runEnd += 1
            }
            let rawSlice = String(state.rawChars[pos..<runEnd])
            state.addEdge(LatticeEdge(
                start: pos,
                end: runEnd,
                text: rawSlice,
                rawSlice: rawSlice,
                edgeScore: Double(runEnd - pos) * 1.5,
                endState: Self.stateLiteral,
                isEnglish: true,
                isLiteralSymbol: true
            ))
        } else if state.allEdges.count == edgeBase {
            let rawSlice = String(state.rawChars[pos])
            state.addEdge(LatticeEdge(
                start: pos,
                end: pos + 1,
                text: rawSlice,
                rawSlice: rawSlice,
                edgeScore: -6.0,
                endState: Self.stateLiteral,
                isEnglish: true,
                isLiteralSymbol: true
            ))
        }
    }
}
