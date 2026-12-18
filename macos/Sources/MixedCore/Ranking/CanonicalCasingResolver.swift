import Foundation

/// Decouples English surface-form casing from semantic candidate ranking.
///
/// Resolution hierarchy (highest to lowest priority):
/// 1. Explicit user Shift input (`rawCode` contains uppercase letters for the token span)
/// 2. Explicit user memory selection (`userMemory` has an active boosted casing for `rawCode`)
/// 3. User hotwords & safe workspace identifiers (`EnglishOverlaySnapshot`)
/// 4. Dotted URLs / domains / file extensions (exact branded match like `Next.js` else lowercase TLD/extension)
/// 5. `MmapLexicon` canonical brand/tech casing & standalone pure-English lowercase normalization
public struct CanonicalCasingResolver: Sendable {
    private static let domainTLDs: Set<String> = [
        "com", "org", "net", "io", "dev", "cn", "ai", "app", "me",
        "edu", "gov", "co", "uk", "jp", "gg", "xyz", "top", "info", "tv",
    ]

    private static let lowercaseExtensions: Set<String> = [
        "sqlite", "db", "json", "jsonl", "yaml", "yml", "toml", "xml", "csv", "tsv",
        "md", "txt", "log", "py", "js", "ts", "tsx", "jsx", "rs", "go", "c", "h",
        "cpp", "hpp", "java", "kt", "rb", "php", "sh", "zsh", "bash", "css", "scss",
        "html", "sql", "lock", "cfg", "ini", "env", "plist", "bin", "pt",
        "safetensors", "gguf", "onnx", "tar", "gz", "zip", "png", "jpg", "svg", "pdf",
    ]

    private struct TokenPiece {
        let text: String
        let isAsciiToken: Bool
    }

    public init() {}

    /// Resolve canonical English casing for `text` without altering non-ASCII characters or token boundaries.
    public static func resolve(
        text: String,
        rawCode: String,
        lexicon: LexiconStore?,
        mmapLexicon: MmapLexicon?,
        userMemory: UserMemorySnapshot? = nil,
        segments: [DecodedSegment]? = nil
    ) -> String {
        guard text.contains(where: { $0.isASCII && $0.isLetter }) else {
            return text
        }

        let rawHasUpper = rawCode.contains(where: { $0.isASCII && $0.isUppercase })
        let rawLower = rawCode.lowercased()

        // Priority 2 (whole-candidate user memory override): if the user explicitly selected a specific casing
        // for this exact `rawCode`, preserve their memorized surface form verbatim — UNLESS the user holds Shift
        // (Priority 1), in which case we still apply per-token explicit Shift slices on top of `bestMemText`.
        var workingText = text
        var hasWholeMemoryOverride = false
        if let userMemory {
            let boosts = userMemory.userFreqBoosts(for: rawLower)
            if !boosts.isEmpty {
                let textLower = text.lowercased()
                var bestMemText: String? = nil
                var bestCount = 0
                for (memText, rec) in boosts where rec.count > 0 && memText.lowercased() == textLower {
                    if rec.count > bestCount {
                        bestCount = rec.count
                        bestMemText = memText
                    }
                }
                if let bestMemText {
                    if !rawHasUpper {
                        return bestMemText
                    }
                    workingText = bestMemText
                    hasWholeMemoryOverride = true
                }
            }
        }

        let overlaySnap = lexicon?.englishOverlaySnapshot()
        let hasCJK = workingText.contains(where: MixedTextFormatter.isCJK)
        let pieces = tokenize(workingText)
        let asciiTokenCount = pieces.reduce(0) { $0 + ($1.isAsciiToken ? 1 : 0) }
        let isStandaloneSingleEn = !hasCJK && asciiTokenCount == 1

        var out = ""
        out.reserveCapacity(workingText.utf8.count)
        var changed = (workingText != text)
        var rawSearchCursor = rawLower.startIndex

        // Precompute CJK/ASCII budgets across pieces so CJK Shuangpin spans (e.g. `和` = `he` in `heHE`)
        // advance `rawSearchCursor` past Chinese keystrokes instead of colliding with trailing English tokens.
        let totalCjkCount = pieces.reduce(0) { acc, p in
            acc + (p.isAsciiToken ? 0 : p.text.reduce(0) { $0 + (MixedTextFormatter.isCJK($1) ? 1 : 0) })
        }
        let totalAsciiLen = pieces.reduce(0) { $0 + ($1.isAsciiToken ? $1.text.count : 0) }
        let exactTwoKeyPerCjk = (totalCjkCount > 0 && (2 * totalCjkCount + totalAsciiLen) == rawCode.count)

        // When explicit decoding segments are available and align with `rawCode`, collect English raw slices in order.
        var segmentEnglishSlices: [String]? = nil
        var segmentEnglishIndex = 0
        if let segments, !segments.isEmpty {
            let joinedRaw = segments.map(\.rawSlice).joined()
            if joinedRaw.count == rawCode.count && joinedRaw.lowercased() == rawLower {
                var slices: [String] = []
                var offset = rawCode.startIndex
                for seg in segments {
                    let next = rawCode.index(offset, offsetBy: seg.rawSlice.count)
                    if seg.isEnglish {
                        slices.append(String(rawCode[offset..<next]))
                    }
                    offset = next
                }
                segmentEnglishSlices = slices
            }
        }

        // Compute suffix ASCII/CJK counts for safe cursor advancement when not exact 2-key-per-CJK.
        var remainingAsciiAfter = Array(repeating: 0, count: pieces.count)
        var remainingCjkAfter = Array(repeating: 0, count: pieces.count)
        if !pieces.isEmpty {
            var accAscii = 0
            var accCjk = 0
            for i in stride(from: pieces.count - 1, through: 0, by: -1) {
                remainingAsciiAfter[i] = accAscii
                remainingCjkAfter[i] = accCjk
                if pieces[i].isAsciiToken {
                    accAscii += pieces[i].text.count
                } else {
                    accCjk += pieces[i].text.reduce(0) { $0 + (MixedTextFormatter.isCJK($1) ? 1 : 0) }
                }
            }
        }

        for (idx, piece) in pieces.enumerated() {
            guard piece.isAsciiToken else {
                if rawHasUpper {
                    let cjkInPiece = piece.text.reduce(0) { $0 + (MixedTextFormatter.isCJK($1) ? 1 : 0) }
                    if cjkInPiece > 0 && rawSearchCursor < rawLower.endIndex {
                        let available = rawLower.distance(from: rawSearchCursor, to: rawLower.endIndex)
                        let minNeededAfter = remainingAsciiAfter[idx] + remainingCjkAfter[idx]
                        let maxSafeAdvance = max(0, available - minNeededAfter)
                        let desiredAdvance = exactTwoKeyPerCjk ? (2 * cjkInPiece) : cjkInPiece
                        let step = min(desiredAdvance, maxSafeAdvance)
                        if step > 0 {
                            rawSearchCursor = rawLower.index(rawSearchCursor, offsetBy: step)
                        }
                    }
                }
                out.append(piece.text)
                continue
            }

            let tok = piece.text
            let low = tok.lowercased()

            // Priority 1: Explicit user Shift input on this occurrence's raw span (advances cursor for repeated words).
            if rawHasUpper {
                var explicitFromSegment: String? = nil
                var matchedSegmentSpan = false
                if let slices = segmentEnglishSlices, segmentEnglishIndex < slices.count {
                    let segSlice = slices[segmentEnglishIndex]
                    if segSlice.lowercased() == low {
                        matchedSegmentSpan = true
                        segmentEnglishIndex += 1
                        if segSlice.contains(where: { $0.isASCII && $0.isUppercase }) {
                            explicitFromSegment = segSlice
                        }
                    }
                }
                if matchedSegmentSpan {
                    if let explicitSlice = explicitFromSegment {
                        if explicitSlice != tok { changed = true }
                        out.append(explicitSlice)
                        continue
                    }
                    if hasWholeMemoryOverride {
                        out.append(tok)
                        continue
                    }
                } else if let explicitSlice = consumeExplicitUppercaseSlice(
                    tokenLower: low,
                    rawCode: rawCode,
                    rawLower: rawLower,
                    searchCursor: &rawSearchCursor
                ) {
                    if explicitSlice != tok { changed = true }
                    out.append(explicitSlice)
                    continue
                } else if hasWholeMemoryOverride {
                    out.append(tok)
                    continue
                }
            }

            let resolved = resolveToken(
                tok: tok,
                lower: low,
                pieceIndex: idx,
                pieces: pieces,
                isStandaloneSingleEn: isStandaloneSingleEn,
                overlaySnap: overlaySnap,
                lexicon: lexicon,
                mmapLexicon: mmapLexicon
            )
            if resolved != tok { changed = true }
            out.append(resolved)
        }

        return changed ? out : text
    }

    private static func resolveToken(
        tok: String,
        lower: String,
        pieceIndex: Int,
        pieces: [TokenPiece],
        isStandaloneSingleEn: Bool,
        overlaySnap: EnglishOverlaySnapshot?,
        lexicon: LexiconStore?,
        mmapLexicon: MmapLexicon?
    ) -> String {
        // Priority 3: User hotwords & safe workspace identifiers (exact case-insensitive match)
        if let overlaySnap, overlaySnap.hasEntries {
            let lowerBytes = Array(lower.utf8)
            var bestOverlay: LexiconEntry? = nil
            lowerBytes.withUnsafeBufferPointer { buf in
                overlaySnap.stepTrie(bytes: buf, startingAt: 0, maxLength: lowerBytes.count, minLength: lowerBytes.count) { len, entries in
                    guard len == lowerBytes.count else { return }
                    for e in entries where (e.origin == .userHotword || e.origin == .workspaceSafe) && e.text.lowercased() == lower {
                        if let cur = bestOverlay {
                            if e.origin == .userHotword && cur.origin != .userHotword {
                                bestOverlay = e
                            } else if e.origin == cur.origin && e.score > cur.score {
                                bestOverlay = e
                            }
                        } else {
                            bestOverlay = e
                        }
                    }
                }
            }
            if let hit = bestOverlay {
                return hit.text
            }
        }

        // Priority 4: Dotted URLs / domains / filenames
        if tok.contains(".") {
            if let exactDotted = lookupExactMmapEntry(lower: lower, mmapLexicon: mmapLexicon) {
                return exactDotted.text
            }
            if let lex = lexicon {
                for e in lex.lookupEnglish(key: lower, limit: 4) where e.text.lowercased() == lower {
                    return e.text
                }
            }
            let parts = lower.split(separator: ".", omittingEmptySubsequences: false)
            if parts.count >= 2, let suffix = parts.last.map(String.init) {
                if domainTLDs.contains(suffix) || lowercaseExtensions.contains(suffix) {
                    return lower
                }
            }
            return tok
        }

        // Priority 5: MmapLexicon canonical brand/tech casing & standalone lowercase normalization
        guard let mmapLexicon else {
            return tok
        }
        var topText: String? = nil
        var topFlags = EntryFlags()
        var hasProper = false
        let lowerBytes = Array(lower.utf8)
        lowerBytes.withUnsafeBufferPointer { buf in
            mmapLexicon.forEachEnglishExact(lowerBytes: buf, start: 0, end: buf.count, limit: 6) { hit in
                let hitText = mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                guard hitText.lowercased() == lower else { return }
                if hit.flags.contains(.isProper) { hasProper = true }
                if topText == nil {
                    topText = hitText
                    topFlags = hit.flags
                }
            }
        }

        guard let canonical = topText else {
            return tok
        }

        let topIsProper = topFlags.contains(.isProper)
        let topIsTech = topFlags.contains(.isTech)

        // 5a: Internal mixed-case canonical brand (e.g. `vLLM`, `GitLab`, `NumPy`, `PowerShell`, `PyTorch`, `macOS`, `iOS`, `SQLite`)
        if topIsProper && isInternalMixedCase(canonical) {
            return canonical
        }

        // 5b: Strictly non-proper lowercase entry (e.g. `payload`, `middleware`, `pgvector`, `wrk`, `git`, `tmp`, `cron`, `app`)
        if !hasProper {
            if isStandaloneSingleEn {
                return lower
            }
            // Repair mangled mixed-case (`PgVector`) or ALL-CAPS (`WRK`, `TMP`) on lowercase tech entries
            // without clobbering context-aware TitleCase (`Java`, `Claude Code`, `Prompt`, `App Store`).
            if topIsTech && (isInternalMixedCase(tok) || isAllUpperAlpha(tok)) {
                return lower
            }
            return tok
        }

        // 5c: Tech proper noun / acronym (`Bun`, `Memcached`, `Slack`, `Webpack`, `Vite`, `Caddy`, `Locust`, `Nginx`, `YAML`, `JS`, `SHA256`, `UTF8`, `CLI`, `Go`, `Pro`)
        if topIsProper && topIsTech {
            // Preserve lowercase CLI / multi-word English phrases (e.g. `docker logs`, `json schema`, `let us go`)
            // when the token itself is already lowercase and sits adjacent to a non-proper lowercase English word,
            // while still capitalizing adjacent proper tech pairs (`debian linux` -> `Debian Linux`).
            if isAllLowerAlpha(tok)
                && isAdjacentToLowercaseNonProperEnglishWord(pieceIndex: pieceIndex, pieces: pieces, mmapLexicon: mmapLexicon)
            {
                return tok
            }
            return canonical
        }

        // 5d: Non-tech ALL-CAPS proper acronyms (`PDF`, `DNA`, `NBA`, `JSON`) and TitleCase proper nouns
        // (`Windows`, `Mac`, `Google`, `Microsoft`, `Android`, `Adobe`, `Debian`, `Sarah`, `Chanel`)
        // when not inside a lowercase multi-word English phrase (e.g. `json schema`).
        if topIsProper && canonical.count >= 2 {
            let inLowerPhrase = isAllLowerAlpha(tok)
                && isAdjacentToLowercaseNonProperEnglishWord(pieceIndex: pieceIndex, pieces: pieces, mmapLexicon: mmapLexicon)
            if !inLowerPhrase && (isAllUpperAlpha(canonical) || (canonical.count >= 3 && isTitleCaseAlpha(canonical))) {
                return canonical
            }
        }

        return tok
    }

    private static func lookupExactMmapEntry(lower: String, mmapLexicon: MmapLexicon?) -> (text: String, flags: EntryFlags)? {
        guard let mmapLexicon else { return nil }
        var found: (String, EntryFlags)? = nil
        let bytes = Array(lower.utf8)
        bytes.withUnsafeBufferPointer { buf in
            mmapLexicon.forEachEnglishExact(lowerBytes: buf, start: 0, end: buf.count, limit: 4) { hit in
                guard found == nil else { return }
                let text = mmapLexicon.decodeString(offset: hit.textOffset, length: hit.textLen)
                if text.lowercased() == lower {
                    found = (text, hit.flags)
                }
            }
        }
        return found
    }

    private static func consumeExplicitUppercaseSlice(
        tokenLower: String,
        rawCode: String,
        rawLower: String,
        searchCursor: inout String.Index
    ) -> String? {
        guard !tokenLower.isEmpty, searchCursor < rawLower.endIndex,
              let range = rawLower.range(of: tokenLower, range: searchCursor..<rawLower.endIndex) else {
            return nil
        }
        searchCursor = range.upperBound
        let startOffset = rawLower.distance(from: rawLower.startIndex, to: range.lowerBound)
        let len = tokenLower.count
        guard startOffset + len <= rawCode.count else { return nil }
        let sIdx = rawCode.index(rawCode.startIndex, offsetBy: startOffset)
        let eIdx = rawCode.index(sIdx, offsetBy: len)
        let slice = String(rawCode[sIdx..<eIdx])
        return slice.contains(where: { $0.isASCII && $0.isUppercase }) ? slice : nil
    }

    private static func isAdjacentToLowercaseNonProperEnglishWord(
        pieceIndex: Int,
        pieces: [TokenPiece],
        mmapLexicon: MmapLexicon?
    ) -> Bool {
        func isLowerNonProper(_ token: String) -> Bool {
            guard isAllLowerAlpha(token) else { return false }
            if let entry = lookupExactMmapEntry(lower: token, mmapLexicon: mmapLexicon),
               entry.flags.contains(.isProper) {
                return false
            }
            return true
        }
        if pieceIndex + 2 < pieces.count,
           !pieces[pieceIndex + 1].isAsciiToken,
           pieces[pieceIndex + 1].text.allSatisfy({ $0 == " " }),
           pieces[pieceIndex + 2].isAsciiToken,
           isLowerNonProper(pieces[pieceIndex + 2].text) {
            return true
        }
        if pieceIndex >= 2,
           !pieces[pieceIndex - 1].isAsciiToken,
           pieces[pieceIndex - 1].text.allSatisfy({ $0 == " " }),
           pieces[pieceIndex - 2].isAsciiToken,
           isLowerNonProper(pieces[pieceIndex - 2].text) {
            return true
        }
        return false
    }

    private static func tokenize(_ text: String) -> [TokenPiece] {
        var out: [TokenPiece] = []
        var cur = ""
        var curIsTok = false

        func isTokStart(_ ch: Character) -> Bool {
            ch.isASCII && ch.isLetter
        }
        func isTokBody(_ ch: Character) -> Bool {
            ch.isASCII && (ch.isLetter || ch.isNumber || ch == "." || ch == "-" || ch == "_")
        }

        let chars = Array(text)
        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if curIsTok {
                if isTokBody(ch) {
                    // Do not swallow trailing punctuation dot at end of sentence (e.g. `foo.`)
                    if (ch == "." || ch == "-" || ch == "_") && (i + 1 >= chars.count || !chars[i + 1].isASCII || !(chars[i + 1].isLetter || chars[i + 1].isNumber)) {
                        out.append(TokenPiece(text: cur, isAsciiToken: true))
                        cur = String(ch)
                        curIsTok = false
                    } else {
                        cur.append(ch)
                    }
                } else {
                    out.append(TokenPiece(text: cur, isAsciiToken: true))
                    cur = String(ch)
                    curIsTok = false
                }
            } else {
                if isTokStart(ch) {
                    if !cur.isEmpty {
                        out.append(TokenPiece(text: cur, isAsciiToken: false))
                    }
                    cur = String(ch)
                    curIsTok = true
                } else {
                    cur.append(ch)
                }
            }
            i += 1
        }
        if !cur.isEmpty {
            out.append(TokenPiece(text: cur, isAsciiToken: curIsTok))
        }
        return out
    }

    @inline(__always)
    static func isInternalMixedCase(_ s: String) -> Bool {
        var hasUpper = false
        var hasLower = false
        var upperAfterFirst = false
        var firstIsLower = false
        for (idx, ch) in s.enumerated() where ch.isASCII && ch.isLetter {
            if ch.isUppercase {
                hasUpper = true
                if idx > 0 { upperAfterFirst = true }
            } else if ch.isLowercase {
                hasLower = true
                if idx == 0 { firstIsLower = true }
            }
        }
        return hasUpper && hasLower && (upperAfterFirst || firstIsLower)
    }

    @inline(__always)
    private static func isAllUpperAlpha(_ s: String) -> Bool {
        var sawAlpha = false
        for ch in s where ch.isASCII && ch.isLetter {
            sawAlpha = true
            if !ch.isUppercase { return false }
        }
        return sawAlpha
    }

    @inline(__always)
    private static func isTitleCaseAlpha(_ s: String) -> Bool {
        var idx = 0
        for ch in s {
            guard ch.isASCII && ch.isLetter else { return false }
            if idx == 0 {
                if !ch.isUppercase { return false }
            } else {
                if !ch.isLowercase { return false }
            }
            idx += 1
        }
        return idx >= 2
    }

    @inline(__always)
    private static func isAllLowerAlpha(_ s: String) -> Bool {
        var sawAlpha = false
        for ch in s where ch.isASCII && ch.isLetter {
            sawAlpha = true
            if !ch.isLowercase { return false }
        }
        return sawAlpha
    }
}
