import Foundation

extension NeuralEngine {
    #if canImport(CoreML)
    /// Layer 1 helper: reject malformed mixed-case English permutations (e.g. `JsON`, `jSON`, `HTtP`, `ShADCN`)
    /// while preserving all-lower, TitleCase, ALL-CAPS, explicit user Shift typing, and exact canonical lexicon spellings
    /// (e.g. `PyTorch`, `SwiftUI`, `JavaScript`, `macOS`, `iOS`, `ShadCN`).
    private func hasMalformedEnglishCasing(_ text: String, rawCode: String) -> Bool {
        func isValidTokenCasing(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            var allLower = true
            var allUpper = true
            var isTitle = true
            for (idx, ch) in w.enumerated() {
                if ch.isUppercase {
                    allLower = false
                    if idx > 0 { isTitle = false }
                } else if ch.isLowercase {
                    allUpper = false
                    if idx == 0 { isTitle = false }
                } else {
                    allLower = false
                    allUpper = false
                    isTitle = false
                }
            }
            if allLower || allUpper || isTitle { return true }
            if rawCode.contains(w) { return true }
            let lower = w.lowercased()
            if let mmap = fallback.mmapLexicon {
                for e in mmap.lookupEnglish(key: lower, limit: 6) where e.text == w {
                    return true
                }
            }
            if let lex = fallback.lexicon {
                for e in lex.lookupEnglish(key: lower, limit: 6) where e.text == w {
                    return true
                }
            }
            // Allow valid PascalCase/camelCase compounds of 2+ known words (e.g. SwiftUI -> Swift + UI, CoreML -> Core + ML)
            // while rejecting malformed 1-2 char splits like `jSON`, `HtTP`, `ShAdCN`.
            var parts: [String] = []
            var cur = ""
            var prevWasLower = false
            for ch in w {
                if ch.isUppercase && prevWasLower && !cur.isEmpty {
                    parts.append(cur)
                    cur = String(ch)
                } else {
                    cur.append(ch)
                }
                prevWasLower = ch.isLowercase
            }
            if !cur.isEmpty { parts.append(cur) }
            if parts.count >= 2 && parts[0].count >= 3 && parts.enumerated().allSatisfy({ idx, p in
                let pAllLower = p.allSatisfy(\.isLowercase)
                let pAllUpper = p.allSatisfy(\.isUppercase)
                let pTitle = p.first?.isUppercase == true && p.dropFirst().allSatisfy(\.isLowercase)
                guard pAllLower || pAllUpper || pTitle else { return false }
                let pl = p.lowercased()
                let isKnownEn = !(fallback.mmapLexicon?.lookupEnglish(key: pl, limit: 1).isEmpty ?? true)
                    || !(fallback.lexicon?.lookupEnglish(key: pl, limit: 1).isEmpty ?? true)
                if idx > 0 && p.count == 2 && pAllUpper && isKnownEn {
                    return true
                }
                return p.count >= 3 && isKnownEn
            }) {
                return true
            }
            return false
        }

        var token = ""
        for ch in text {
            if ch.isASCII && ch.isLetter {
                token.append(ch)
            } else if !token.isEmpty {
                if !isValidTokenCasing(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        if !token.isEmpty && !isValidTokenCasing(token) { return true }
        return false
    }

    /// Filter malformed mixed-case English beams and cap case-variants of the same lowercased hypothesis
    /// at 2 forms so Stage 2 rescorer slots & display slots evaluate distinct semantic hypotheses.
    func sanitizeAndDeduplicateFsaCandidates(_ cands: [FsaCandidate], rawCode: String) -> [FsaCandidate] {
        var cleaned: [FsaCandidate] = []
        cleaned.reserveCapacity(cands.count)
        var caseGroupCounts: [String: Int] = [:]
        for fc in cands {
            if fc.hasEn && hasMalformedEnglishCasing(fc.text, rawCode: rawCode) {
                continue
            }
            // Reject dangling `CJK + single isolated ASCII letter` tails (e.g. `对L`, `按N`, `按n` on all-lowercase odd codes)
            // unless the user explicitly typed uppercase in `rawCode`.
            if fc.hasEn && !rawCode.contains(where: \.isUppercase)
                && fc.text.contains(where: MixedTextFormatter.isCJK)
                && Self.endsWithIsolatedSingleAsciiLetter(fc.text)
            {
                continue
            }
            let key = fc.hasEn ? fc.text.lowercased() : fc.text
            let count = caseGroupCounts[key, default: 0]
            if fc.hasEn && count >= 2 {
                continue
            }
            caseGroupCounts[key] = count + 1
            cleaned.append(fc)
        }
        return cleaned.isEmpty ? cands : cleaned
    }

    /// Returns true if `text` ends with a single isolated ASCII letter (e.g. `"y"`, `"L"`, `"B "`),
    /// preventing FSA tail 1-key jianpin from creating garbage hybrid fragments like `y成`, `L 下`, `B个`.
    static func endsWithIsolatedSingleAsciiLetter(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        var asciiRun = 0
        for ch in trimmed.reversed() {
            if ch.isASCII && ch.isLetter {
                asciiRun += 1
            } else {
                break
            }
        }
        return asciiRun == 1
    }

    /// Check whether `text` contains any multi-character ASCII alphabetic token unknown to English lexicons/hotwords.
    func hasUnknownEnglishToken(_ text: String) -> Bool {
        var token = ""
        func isKnownWord(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            let lower = w.lowercased()
            if let mmap = fallback.mmapLexicon, !mmap.lookupEnglish(key: lower, limit: 1).isEmpty {
                return true
            }
            if let lex = fallback.lexicon, !lex.lookupEnglish(key: lower, limit: 1).isEmpty {
                return true
            }
            // Allow common camelCase / PascalCase compounds when split parts are known (e.g. SwiftUI -> swift + ui)
            if w.contains(where: \.isUppercase) && w.contains(where: \.isLowercase) {
                var parts: [String] = []
                var cur = ""
                var prevWasLower = false
                for ch in w {
                    if ch.isUppercase && prevWasLower && !cur.isEmpty {
                        parts.append(cur.lowercased())
                        cur = String(ch)
                    } else {
                        cur.append(ch)
                    }
                    prevWasLower = ch.isLowercase
                }
                if !cur.isEmpty { parts.append(cur.lowercased()) }
                if parts.count >= 2 && parts.allSatisfy({ p in
                    p.count <= 2
                        || !(fallback.mmapLexicon?.lookupEnglish(key: p, limit: 1).isEmpty ?? true)
                        || !(fallback.lexicon?.lookupEnglish(key: p, limit: 1).isEmpty ?? true)
                }) {
                    return true
                }
            }
            return false
        }

        for ch in text {
            if ch.isASCII && ch.isLetter {
                token.append(ch)
            } else if !token.isEmpty {
                if !isKnownWord(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        if !token.isEmpty && !isKnownWord(token) { return true }
        return false
    }

    func userContextMargin(
        rawCode: String,
        candidateText: String,
        segments: [DecodedSegment],
        context: TypingContext,
        snapshot: UserMemorySnapshot
    ) -> Double {
        let fullMargin = snapshot.contextMarginBonus(
            rawCode: rawCode,
            text: candidateText,
            precedingText: context.precedingText,
            appPrior: context.appPrior
        )
        if fullMargin != 0.0 || segments.count <= 1 { return fullMargin }
        var segMargin = 0.0
        var prefix = context.precedingText
        let isMultiSyllable = rawCode.count > 2
        for seg in segments {
            let requireBigramOnly = isMultiSyllable && !seg.isEnglish && seg.rawSlice.count <= 2
            segMargin += snapshot.contextMarginBonus(
                rawCode: seg.rawSlice,
                text: seg.text,
                precedingText: prefix,
                appPrior: context.appPrior,
                bigramOnly: requireBigramOnly
            )
            prefix = String((prefix + seg.text).suffix(64))
        }
        return segMargin
    }
    #endif

    static func buildSegments(text: String, rawCode: String) -> [DecodedSegment] {
        var segs: [DecodedSegment] = []
        var cur = ""
        var curIsEn: Bool? = nil
        for ch in text {
            if ch == " " {
                if !cur.isEmpty, let isEn = curIsEn {
                    segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: isEn))
                    cur = ""
                    curIsEn = nil
                }
                continue
            }
            let isEn = ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "." || ch == "_" || ch == ":")
            if let prev = curIsEn, prev != isEn {
                segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: prev))
                cur = String(ch)
                curIsEn = isEn
            } else {
                cur.append(ch)
                curIsEn = isEn
            }
        }
        if !cur.isEmpty, let isEn = curIsEn {
            segs.append(DecodedSegment(rawSlice: cur, text: cur, isEnglish: isEn))
        }
        return segs.isEmpty ? [DecodedSegment(rawSlice: rawCode, text: text, isEnglish: false)] : segs
    }
}
