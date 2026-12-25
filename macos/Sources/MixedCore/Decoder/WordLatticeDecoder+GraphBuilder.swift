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

    struct MmapEnglishTrieScan {
        let exactLongEnCovered: [Bool]
        let enHits: [(elen: Int, hit: PackedLexiconHit)]
        let enStart: [Int]
        let enCount: [Int]
        let mixedHits: [(elen: Int, hit: PackedLexiconHit)]
        let mixedStart: [Int]
        let mixedCount: [Int]
    }

    struct GraphBuildState {
        let rawChars: [Character]
        let lowerStr: String
        let lowerBytes: [UInt8]
        let rawBytes: [UInt8]
        let length: Int
        let context: TypingContext
        let memSnap: UserMemorySnapshot
        let overlaySnap: EnglishOverlaySnapshot?
        let cnSnap: ChineseOverlaySnapshot?
        let enTrieScan: MmapEnglishTrieScan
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
        topK: Int,
        isCancelled: (@Sendable () -> Bool)? = nil
    ) -> LatticeGraph {
        let rawChars = Array(rawCode)
        let lowerBytes = Array(lowerStr.utf8)
        let rawBytes = Array(rawCode.utf8)
        let L = lowerBytes.count
        let overlaySnap = lexicon?.englishOverlaySnapshot()
        let cnSnap = lexicon?.chineseOverlaySnapshot()
        let enTrieScan = scanMmapEnglishTrie(lowerBytes: lowerBytes)
        let exactLongEnCovered = enTrieScan.exactLongEnCovered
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
            cnSnap: cnSnap,
            enTrieScan: enTrieScan,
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
            if isCancelled?() == true {
                state.outgoingStart[L] = state.allEdges.count
                return LatticeGraph(
                    length: L,
                    allEdges: state.allEdges,
                    outgoingStart: state.outgoingStart,
                    outgoingCount: state.outgoingCount,
                    incomingStateLists: state.incomingStateLists
                )
            }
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

    /// Single-pass `MmapLexicon` English DAT trie scan replacing 3 redundant walks
    /// (`computeExactLongEnglishMask`, `addMixedCompoundEdges`, and `addEnglishEdges`).
    private func scanMmapEnglishTrie(lowerBytes: [UInt8]) -> MmapEnglishTrieScan {
        let L = lowerBytes.count
        var covered = Array(repeating: false, count: L)
        var enStart = Array(repeating: 0, count: L)
        var enCount = Array(repeating: 0, count: L)
        var mixedStart = Array(repeating: 0, count: L)
        var mixedCount = Array(repeating: 0, count: L)
        guard let mmap = mmapLexicon else {
            return MmapEnglishTrieScan(
                exactLongEnCovered: covered,
                enHits: [],
                enStart: enStart,
                enCount: enCount,
                mixedHits: [],
                mixedStart: mixedStart,
                mixedCount: mixedCount
            )
        }

        var enHits: [(elen: Int, hit: PackedLexiconHit)] = []
        enHits.reserveCapacity(L * 4)
        var mixedHits: [(elen: Int, hit: PackedLexiconHit)] = []
        mixedHits.reserveCapacity(L)

        lowerBytes.withUnsafeBufferPointer { buf in
            for p in 0..<L {
                let enBase = enHits.count
                let mixedBase = mixedHits.count
                enStart[p] = enBase
                mixedStart[p] = mixedBase
                let maxLen = min(L - p, 24)
                guard maxLen >= 2 else { continue }
                let b0 = buf[p]
                let isAlpha0 = (b0 >= UInt8(ascii: "a") && b0 <= UInt8(ascii: "z"))
                var lastMixedLen = -1
                var lastMixedLenCount = 0

                mmap.stepEnglishTrie(bytes: buf, startingAt: p, maxLength: maxLen, minLength: 2) { elen, hit in
                    if hit.flags.contains(.isMixedCnEn) {
                        guard elen <= 14 else { return }
                        if elen == lastMixedLen {
                            guard lastMixedLenCount < 2 else { return }
                            lastMixedLenCount += 1
                        } else {
                            lastMixedLen = elen
                            lastMixedLenCount = 1
                        }
                        mixedHits.append((elen, hit))
                    } else {
                        enHits.append((elen, hit))
                        if isAlpha0 && elen >= 4 {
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
                enCount[p] = enHits.count - enBase
                mixedCount[p] = mixedHits.count - mixedBase
            }
        }

        return MmapEnglishTrieScan(
            exactLongEnCovered: covered,
            enHits: enHits,
            enStart: enStart,
            enCount: enCount,
            mixedHits: mixedHits,
            mixedStart: mixedStart,
            mixedCount: mixedCount
        )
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
                cnSnap: state.cnSnap,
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
            for entry in lookupChineseOddMerged(prefix: slice, memSnap: state.memSnap, cnSnap: state.cnSnap, limit: 6) {
                addChineseWordEdge(entry: entry, pos: pos, len: remaining, rawSlice: slice, extraScore: multiBonus + config.cnSegmentPenalty - 0.10, includeInternal: true, state: &state)
            }
        }

        // 3. Trailing 1-key Chinese initial completion at end of string.
        if remaining == 1 {
            let ch = Character(UnicodeScalar(state.lowerBytes[pos]))
            let rawSlice = String(state.rawChars[pos])
            for entry in lookupChineseInitialMerged(initial: ch, memSnap: state.memSnap, cnSnap: state.cnSnap, limit: 6) {
                addChineseWordEdge(entry: entry, pos: pos, len: 1, rawSlice: rawSlice, extraScore: -2.4, includeInternal: false, state: &state)
            }
        }

        return (hasExact2, hasExact4, exactBaseCnMask)
    }

    @inline(__always)
    func addChineseWordEdge(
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

    private func addMixedCompoundEdges(at pos: Int, isAlpha0: Bool, state: inout GraphBuildState) {
        let remaining = state.length - pos
        let mixedCount = state.enTrieScan.mixedCount[pos]
        if let mmap = mmapLexicon, mixedCount > 0 {
            let startIdx = state.enTrieScan.mixedStart[pos]
            var cachedLen = -1
            var cachedRawSlice = ""
            for i in startIdx..<(startIdx + mixedCount) {
                let item = state.enTrieScan.mixedHits[i]
                let mlen = item.elen
                if mlen != cachedLen {
                    cachedLen = mlen
                    cachedRawSlice = String(state.rawChars[pos..<(pos + mlen)])
                }
                let entry = mmap.entry(from: item.hit)
                let (firstID, lastID) = analyzeBoundaryChars(entry.text)
                let endState: Int32 = lastID > 0 ? Int32(lastID) : (entry.isEnglish ? Self.stateEnglish : Self.stateUnknownCjk)
                state.addEdge(LatticeEdge(
                    start: pos,
                    end: pos + mlen,
                    text: entry.text,
                    rawSlice: cachedRawSlice,
                    edgeScore: entry.score + Double(mlen) * 0.65,
                    endState: endState,
                    isEnglish: entry.isEnglish,
                    isProperNoun: entry.isProperNoun,
                    firstCjkID: firstID
                ))
            }
        }
        if let cnSnap = state.cnSnap, cnSnap.hasChineseEntries, isAlpha0, remaining >= 3 {
            let slice3 = asciiSlice(state.lowerBytes, pos: pos, len: 3)
            for entry in cnSnap.lookupChinese(lowerCode: slice3, limit: 2) where entry.text.contains(where: \.isASCII) {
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

        let enCount = state.enTrieScan.enCount[pos]
        if let mmap = mmapLexicon, enCount > 0 {
            let startIdx = state.enTrieScan.enStart[pos]
            for i in startIdx..<(startIdx + enCount) {
                let item = state.enTrieScan.enHits[i]
                let elen = item.elen
                exactEnLengths.insert(elen)
                let entry = mmap.entry(from: item.hit)
                if followedByDigit(elen), let lastC = entry.text.last, lastC.isNumber { continue }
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
                        let text = entry.isEnglish
                            ? preserveExplicitUppercase(rawSlice: rawSlice, canonical: entry.text)
                            : entry.text
                        let lenBonus = Double(elen) * (elen >= 4 ? 1.25 : 0.85)
                        let priorAdj = (entry.isEnglish && state.context.appPrior == .englishHeavy && elen <= 6) ? 4.5 : 0.0
                        let upperBonus = (entry.isEnglish && hasUpper) ? 4.5 : 0.0
                        let originBonus = isHotword ? 4.0 : 0.0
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
