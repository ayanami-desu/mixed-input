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
            if let overlay = fallback.lexicon?.englishOverlaySnapshot(), overlay.canonicalHotwords.contains(w) {
                return true
            }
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

    /// Filter malformed mixed-case English beams, resolve canonical English casing, apply Pangu spacing
    /// normalization and deduplicate Pangu-equivalent hypotheses (merging highest scores and OR-merging
    /// safety/hotword flags before Stage 2), and cap remaining context-dependent case variants at 2 so
    /// Stage-2 rescorer can still arbitrate common words (`Metal`/`metal`, `reject`/`Reject`).
    func sanitizeAndDeduplicateFsaCandidates(
        _ cands: [FsaCandidate],
        rawCode: String,
        userMemory: UserMemorySnapshot? = nil
    ) -> [FsaCandidate] {
        var preNormalized: [FsaCandidate] = []
        preNormalized.reserveCapacity(cands.count)
        for fc in cands {
            if fc.hasEn && hasMalformedEnglishCasing(fc.text, rawCode: rawCode) {
                continue
            }
            // Reject dangling `CJK + single isolated ASCII letter` tails (e.g. `对L`, `按N`, `按n` on all-lowercase odd codes)
            // or dangling `CJK + unknown 2-letter ASCII` OOV tails (e.g. `会Cw`, `会CW` on fuzzy typos like `hvcw`)
            // unless the user explicitly typed uppercase in `rawCode`.
            if fc.hasEn && !rawCode.contains(where: \.isUppercase)
                && fc.text.contains(where: MixedTextFormatter.isCJK)
            {
                if Self.endsWithIsolatedSingleAsciiLetter(fc.text) {
                    continue
                }
                if let tailAscii = Self.trailingAsciiAlphaRun(fc.text),
                   tailAscii.count == 2,
                   hasUnknownEnglishToken(tailAscii) {
                    continue
                }
            }
            let casingResolved: String
            if fc.hasEn {
                casingResolved = CanonicalCasingResolver.resolve(
                    text: fc.text,
                    rawCode: rawCode,
                    lexicon: fallback.lexicon,
                    mmapLexicon: fallback.mmapLexicon,
                    userMemory: userMemory
                )
            } else {
                casingResolved = fc.text
            }
            if casingResolved == fc.text {
                preNormalized.append(fc)
            } else {
                preNormalized.append(FsaCandidate(
                    text: casingResolved,
                    decoderScore: fc.decoderScore,
                    lexScore: fc.lexScore,
                    hasEn: fc.hasEn,
                    nSwitches: fc.nSwitches,
                    nSpaces: fc.nSpaces,
                    cnRatio: fc.cnRatio,
                    consumedCodeLength: fc.consumedCodeLength,
                    isTypoRescue: fc.isTypoRescue,
                    bypassHijackGuard: fc.bypassHijackGuard,
                    isUserHotword: fc.isUserHotword,
                    isExactUserHotword: fc.isExactUserHotword,
                    isWorkspaceSafe: fc.isWorkspaceSafe,
                    nEdits: fc.nEdits
                ))
            }
        }
        let cleaned = Self.normalizePanguAndDeduplicateFsaCandidates(
            preNormalized,
            formatter: fallback.decoder.formatter
        )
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
    func hasUnknownEnglishToken(_ text: String, rawCode: String = "") -> Bool {
        let overlaySnap = fallback.lexicon?.englishOverlaySnapshot()
        var token = ""
        func isKnownWord(_ w: String) -> Bool {
            guard w.count >= 2 else { return true }
            if SafetyPolicy.isExplicitShiftEnglishToken(w, in: rawCode) {
                return true
            }
            let lower = w.lowercased()
            if let overlaySnap, overlaySnap.knownEnglishTokens.contains(lower) {
                return true
            }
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

    /// Normalize candidate text via Pangu spacing (`MixedTextFormatter` rules, preserving single-letter
    /// compounds such as `U盘`, `B站`, `C语言`, `C++`, `macOS`, and preserving existing spaces) and deduplicate
    /// Pangu-equivalent candidates (e.g. `UI设计稿更新了` vs `UI 设计稿更新了`, `DB索引` vs `DB 索引`).
    /// When merging duplicates, retains the Pangu-normalized surface text, highest `decoderScore`/`lexScore`,
    /// highest `consumedCodeLength`, and OR-merges boolean safety/hotword flags, while capping remaining
    /// context-dependent case variants at 2.
    static func normalizePanguAndDeduplicateFsaCandidates(
        _ cands: [FsaCandidate],
        formatter: MixedTextFormatter = MixedTextFormatter()
    ) -> [FsaCandidate] {
        var cleaned: [FsaCandidate] = []
        cleaned.reserveCapacity(cands.count)
        var exactIndexByKey: [String: Int] = [:]
        exactIndexByKey.reserveCapacity(cands.count)
        var caseGroupCounts: [String: Int] = [:]
        caseGroupCounts.reserveCapacity(cands.count)

        for fc in cands {
            let normalizedText = formatter.applyPanguSpacing(fc.text)
            let textChanged = (normalizedText != fc.text)
            let normalizedSpaces = textChanged ? normalizedText.filter { $0 == " " }.count : fc.nSpaces
            let normalizedCnRatio: Double
            if textChanged {
                var cjkCount = 0
                var totalCount = 0
                for ch in normalizedText {
                    totalCount += 1
                    if MixedTextFormatter.isCJK(ch) { cjkCount += 1 }
                }
                normalizedCnRatio = Double(cjkCount) / Double(max(1, totalCount))
            } else {
                normalizedCnRatio = fc.cnRatio
            }

            // Keep clean and 1-edit sub-beam hypotheses in separate dedup namespaces.
            let exactKey = fc.nEdits > 0 ? "e:\(normalizedText)" : normalizedText
            if let existingIdx = exactIndexByKey[exactKey] {
                let existing = cleaned[existingIdx]
                let winner = fc.decoderScore > existing.decoderScore ? fc : existing
                cleaned[existingIdx] = FsaCandidate(
                    text: existing.text,
                    decoderScore: max(existing.decoderScore, fc.decoderScore),
                    lexScore: max(existing.lexScore, fc.lexScore),
                    hasEn: existing.hasEn || fc.hasEn,
                    nSwitches: winner.nSwitches,
                    nSpaces: normalizedSpaces,
                    cnRatio: normalizedCnRatio,
                    consumedCodeLength: max(existing.consumedCodeLength, fc.consumedCodeLength),
                    isTypoRescue: existing.isTypoRescue || fc.isTypoRescue,
                    bypassHijackGuard: existing.bypassHijackGuard || fc.bypassHijackGuard,
                    isUserHotword: existing.isUserHotword || fc.isUserHotword,
                    isExactUserHotword: existing.isExactUserHotword || fc.isExactUserHotword,
                    isWorkspaceSafe: existing.isWorkspaceSafe || fc.isWorkspaceSafe,
                    nEdits: existing.nEdits
                )
                continue
            }

            if fc.hasEn {
                let ciKey = fc.nEdits > 0 ? "e:\(normalizedText.lowercased())" : normalizedText.lowercased()
                let count = caseGroupCounts[ciKey, default: 0]
                if count >= 2 {
                    continue
                }
                caseGroupCounts[ciKey] = count + 1
            }

            exactIndexByKey[exactKey] = cleaned.count
            if !textChanged {
                cleaned.append(fc)
            } else {
                cleaned.append(FsaCandidate(
                    text: normalizedText,
                    decoderScore: fc.decoderScore,
                    lexScore: fc.lexScore,
                    hasEn: fc.hasEn,
                    nSwitches: fc.nSwitches,
                    nSpaces: normalizedSpaces,
                    cnRatio: normalizedCnRatio,
                    consumedCodeLength: fc.consumedCodeLength,
                    isTypoRescue: fc.isTypoRescue,
                    bypassHijackGuard: fc.bypassHijackGuard,
                    isUserHotword: fc.isUserHotword,
                    isExactUserHotword: fc.isExactUserHotword,
                    isWorkspaceSafe: fc.isWorkspaceSafe,
                    nEdits: fc.nEdits
                ))
            }
        }
        return cleaned
    }

    /// Split `text` into CJK/English `DecodedSegment`s and align each segment's `rawSlice` back to `rawCode`
    /// (2 Xiaohe keystrokes per CJK char, 1 keystroke per ASCII char) so per-segment `userContextMargin`
    /// lookups receive true Shuangpin codes instead of Hanzi strings.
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

        // Best-effort proportional alignment for odd-length / fuzzy / alias spans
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
