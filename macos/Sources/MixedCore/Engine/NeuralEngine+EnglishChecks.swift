import Foundation

extension NeuralEngine {
    #if canImport(CoreML)
    private static func splitCamelCase(_ word: String) -> [String] {
        var parts: [String] = []
        var cur = ""
        var prevWasLower = false
        for ch in word {
            if ch.isUppercase && prevWasLower && !cur.isEmpty {
                parts.append(cur)
                cur = String(ch)
            } else {
                cur.append(ch)
            }
            prevWasLower = ch.isLowercase
        }
        if !cur.isEmpty { parts.append(cur) }
        return parts
    }

    private static func anyAsciiAlphaToken(in text: String, fails predicate: (String) -> Bool) -> Bool {
        var token = ""
        for ch in text {
            if ch.isASCII && ch.isLetter {
                token.append(ch)
            } else if !token.isEmpty {
                if !predicate(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        return !token.isEmpty && !predicate(token)
    }

    /// Lock-free exact English lookup against a pre-captured `EnglishOverlaySnapshot`.
    @inline(__always)
    private static func overlayHasEnglish(
        _ overlaySnap: EnglishOverlaySnapshot?,
        lower: String,
        matchingExactText: String? = nil
    ) -> Bool {
        guard let overlaySnap, overlaySnap.hasEntries else { return false }
        var key = lower
        return key.withUTF8 { buf in
            let hits = overlaySnap.lookupExact(lowerBytes: buf, start: 0, end: buf.count)
            if let exact = matchingExactText {
                return hits.contains(where: { $0.isEnglish && $0.text == exact })
            }
            return hits.contains(where: \.isEnglish)
        }
    }

    /// Reject malformed mixed-case English permutations (e.g. `JsON`, `jSON`, `HTtP`, `ShADCN`)
    /// while preserving all-lower, TitleCase, ALL-CAPS, explicit user Shift typing, and exact canonical lexicon spellings
    /// (e.g. `PyTorch`, `SwiftUI`, `JavaScript`, `macOS`, `iOS`, `ShadCN`).
    func hasMalformedEnglishCasing(
        _ text: String,
        rawCode: String,
        overlaySnap providedOverlay: EnglishOverlaySnapshot? = nil
    ) -> Bool {
        let overlaySnap = providedOverlay ?? fallback.lexicon?.englishOverlaySnapshot()
        let mmap = fallback.mmapLexicon

        func isValidTokenCasing(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            var allLower = true, allUpper = true, isTitle = true
            for (idx, b) in w.utf8.enumerated() {
                if b >= 65 && b <= 90 {
                    allLower = false
                    if idx > 0 { isTitle = false }
                } else if b >= 97 && b <= 122 {
                    allUpper = false
                    if idx == 0 { isTitle = false }
                } else {
                    allLower = false; allUpper = false; isTitle = false
                }
            }
            if allLower || allUpper || isTitle || rawCode.contains(w) { return true }
            if overlaySnap?.canonicalHotwords.contains(w) == true {
                return true
            }
            let lower = w.lowercased()
            if mmap?.lookupEnglish(key: lower, limit: 6).contains(where: { $0.text == w }) == true {
                return true
            }
            if Self.overlayHasEnglish(overlaySnap, lower: lower, matchingExactText: w) {
                return true
            }
            // Allow valid PascalCase/camelCase compounds of 2+ known words (e.g. SwiftUI -> Swift + UI, CoreML -> Core + ML).
            let parts = Self.splitCamelCase(w)
            return parts.count >= 2 && parts[0].count >= 3 && parts.enumerated().allSatisfy { idx, p in
                let pAllLower = p.allSatisfy(\.isLowercase)
                let pAllUpper = p.allSatisfy(\.isUppercase)
                let pTitle = p.first?.isUppercase == true && p.dropFirst().allSatisfy(\.isLowercase)
                guard pAllLower || pAllUpper || pTitle else { return false }
                let pl = p.lowercased()
                let isKnownEn = (mmap?.containsEnglish(key: pl) == true)
                    || Self.overlayHasEnglish(overlaySnap, lower: pl)
                return (idx > 0 && p.count == 2 && pAllUpper && isKnownEn) || (p.count >= 3 && isKnownEn)
            }
        }

        return Self.anyAsciiAlphaToken(in: text, fails: isValidTokenCasing)
    }

    /// Returns true if `text` ends with a single isolated ASCII letter (e.g. `"y"`, `"L"`, `"B "`).
    static func endsWithIsolatedSingleAsciiLetter(_ text: String) -> Bool {
        trailingAsciiAlphaRun(text)?.count == 1
    }

    static func trailingAsciiAlphaRun(_ text: String) -> String? {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        var chars: [Character] = []
        for ch in trimmed.reversed() {
            if ch.isASCII && ch.isLetter {
                chars.append(ch)
            } else {
                break
            }
        }
        return chars.isEmpty ? nil : String(chars.reversed())
    }

    /// Check whether `text` contains any multi-character ASCII alphabetic token unknown to English lexicons/hotwords
    /// and not explicitly Shift-typed by the user in `rawCode`.
    func hasUnknownEnglishToken(
        _ text: String,
        rawCode: String = "",
        overlaySnap providedOverlay: EnglishOverlaySnapshot? = nil
    ) -> Bool {
        let overlaySnap = providedOverlay ?? fallback.lexicon?.englishOverlaySnapshot()
        let mmap = fallback.mmapLexicon

        @inline(__always)
        func isKnownLower(_ lower: String) -> Bool {
            if overlaySnap?.knownEnglishTokens.contains(lower) == true { return true }
            if mmap?.containsEnglish(key: lower) == true { return true }
            if Self.overlayHasEnglish(overlaySnap, lower: lower) { return true }
            return false
        }

        func isKnownWord(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            if InputTokenRules.isExplicitShiftEnglishToken(w, in: rawCode) { return true }
            let lower = w.lowercased()
            if isKnownLower(lower) { return true }
            if w.contains(where: \.isUppercase) && w.contains(where: \.isLowercase) {
                let parts = Self.splitCamelCase(w).map { $0.lowercased() }
                if parts.count >= 2 && parts.allSatisfy({ p in
                    p.count <= 2 || isKnownLower(p)
                }) {
                    return true
                }
            }
            return false
        }

        return Self.anyAsciiAlphaToken(in: text, fails: isKnownWord)
    }
    #endif

    /// Split `text` into CJK/English `DecodedSegment`s and align each segment's `rawSlice` back to `rawCode`
    /// (2 Xiaohe keystrokes per CJK char, 1 keystroke per ASCII char).
    static func buildSegments(text: String, rawCode: String) -> [DecodedSegment] {
        var rawPieces: [(text: String, isEnglish: Bool)] = []
        var cur = ""
        var curIsEn: Bool? = nil
        for ch in text {
            if ch == " " {
                if !cur.isEmpty, let isEn = curIsEn {
                    rawPieces.append((cur, isEn))
                    cur = ""
                    curIsEn = nil
                }
                continue
            }
            let isEn = ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "." || ch == "_" || ch == ":")
            if let prev = curIsEn, prev != isEn {
                rawPieces.append((cur, prev))
                cur = String(ch)
                curIsEn = isEn
            } else {
                cur.append(ch)
                curIsEn = isEn
            }
        }
        if !cur.isEmpty, let isEn = curIsEn {
            rawPieces.append((cur, isEn))
        }
        guard !rawPieces.isEmpty else {
            return [DecodedSegment(rawSlice: rawCode, text: text, isEnglish: false)]
        }

        let rawChars = Array(rawCode)
        let expectedLen = rawPieces.reduce(0) { acc, piece in
            acc + (piece.isEnglish ? piece.text.count : piece.text.count * 2)
        }
        if expectedLen == rawChars.count {
            var segs: [DecodedSegment] = []
            segs.reserveCapacity(rawPieces.count)
            var offset = 0
            for piece in rawPieces {
                let sliceLen = piece.isEnglish ? piece.text.count : piece.text.count * 2
                let slice = String(rawChars[offset..<(offset + sliceLen)])
                offset += sliceLen
                segs.append(DecodedSegment(rawSlice: slice, text: piece.text, isEnglish: piece.isEnglish))
            }
            return segs
        }

        if rawPieces.count == 1 {
            return [DecodedSegment(rawSlice: rawCode, text: rawPieces[0].text, isEnglish: rawPieces[0].isEnglish)]
        }

        var segs: [DecodedSegment] = []
        segs.reserveCapacity(rawPieces.count)
        var offset = 0
        for (idx, piece) in rawPieces.enumerated() {
            let remaining = max(0, rawChars.count - offset)
            let desired = piece.isEnglish ? piece.text.count : piece.text.count * 2
            let sliceLen = (idx == rawPieces.count - 1) ? remaining : min(desired, remaining)
            let slice = sliceLen > 0 ? String(rawChars[offset..<(offset + sliceLen)]) : piece.text
            offset += sliceLen
            segs.append(DecodedSegment(rawSlice: slice, text: piece.text, isEnglish: piece.isEnglish))
        }
        return segs
    }
}
