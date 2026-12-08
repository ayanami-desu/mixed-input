import Foundation

/// Pure lexical morphology recognizer for OOV English/tech tokens:
/// domains/filenames (`README.md`, `foo.io`), `host:port`, versions (`v2.3.1`),
/// attached alphanumeric tokens (`Qwen2.5`, `GPT-4o`), CamelCase/acronyms, and compact OOV codes (`M4`).
enum LexicalTokenRecognizer {
    private static let knownTLDs: Set<String> = [
        "com", "org", "io", "dev", "net", "cn", "ai", "co",
        "md", "py", "js", "ts", "json", "yaml", "yml", "swift", "cpp", "sqlite", "txt",
    ]

    @inline(__always)
    static func isASCIIUpper(_ b: UInt8) -> Bool { b >= 65 && b <= 90 }

    static func attachedEnglishNumericCandidate(
        bytes: [UInt8],
        start: Int,
        end: Int,
        isAllValidShuangpinPairs: (Int, Int) -> Bool,
        lookupEnglish: (Int, Int, Int) -> [LexiconEntry]
    ) -> (text: String, score: Double, isProperNoun: Bool)? {
        let len = end - start
        guard len >= 3, len <= 20 else { return nil }
        let b0 = bytes[start]
        guard (b0 >= 65 && b0 <= 90) || (b0 >= 97 && b0 <= 122) else { return nil }

        var split = start
        while split < end {
            let b = bytes[split]
            if (b >= 65 && b <= 90) || (b >= 97 && b <= 122) {
                split += 1
            } else {
                break
            }
        }
        let alphaLen = split - start
        guard alphaLen >= 2 && split < end else { return nil }

        let suffixStart = (bytes[split] == 45) ? (split + 1) : split // '-'
        guard suffixStart < end else { return nil }
        var dotCount = 0
        var prevWasDot = true
        for k in suffixStart..<end {
            let b = bytes[k]
            if b == 46 { // '.'
                if prevWasDot || dotCount >= 2 { return nil }
                dotCount += 1
                prevWasDot = true
            } else if b >= 48 && b <= 57 {
                prevWasDot = false
            } else {
                return nil
            }
        }
        if prevWasDot { return nil }

        let alphaPrefix = String(decoding: bytes[start..<split], as: UTF8.self)
        let suffix = String(decoding: bytes[split..<end], as: UTF8.self)
        let entries = lookupEnglish(start, split, 6)
        guard let topEntry = entries.first else { return nil }

        let alphaLower = alphaPrefix.lowercased()
        let entry: LexiconEntry
        let baseCanonical: String
        if let exact = entries.first(where: { $0.text.lowercased() == alphaLower }) {
            entry = exact
            baseCanonical = exact.text
        } else if let cleanAlias = entries.first(where: { !$0.text.contains(where: \.isNumber) && !$0.text.contains(" ") }) {
            entry = cleanAlias
            baseCanonical = cleanAlias.text
        } else if let numberedAlias = entries.first(where: { $0.text.lowercased().hasPrefix(alphaLower) }) {
            entry = numberedAlias
            baseCanonical = String(numberedAlias.text.prefix(alphaPrefix.count))
        } else {
            return nil
        }

        var prefixHasUpper = false
        var prefixAllUpper = true
        for k in start..<split {
            if bytes[k] >= 65 && bytes[k] <= 90 { prefixHasUpper = true } else { prefixAllUpper = false }
        }
        if !prefixHasUpper && (alphaLen & 1) == 0 && isAllValidShuangpinPairs(start, split) {
            let isClearTechBrandOrVersion = entry.isProperNoun && (alphaLen >= 4 || dotCount >= 1)
            if !isClearTechBrandOrVersion {
                return nil
            }
        }

        let formattedPrefix: String
        if (prefixAllUpper && alphaLen >= 2) || prefixHasUpper {
            formattedPrefix = alphaPrefix
        } else {
            formattedPrefix = baseCanonical
        }
        let baseScore = max(entry.score, topEntry.score)
        return (formattedPrefix + suffix, baseScore - 0.35, entry.isProperNoun || prefixHasUpper)
    }

    static func isCompactOOVTechToken(
        bytes: [UInt8],
        start: Int,
        end: Int,
        isAllValidShuangpinPairs: (Int, Int) -> Bool
    ) -> Bool {
        let len = end - start
        guard len > 0 else { return false }
        let first = bytes[start]
        if first >= 65 && first <= 90 {
            for k in start..<end {
                let b = bytes[k]
                let ok = (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95
                if !ok { return false }
            }
            return true
        }
        if len <= 6, (first >= 97 && first <= 122) {
            var hasDigit = false
            for k in start..<end {
                let b = bytes[k]
                if b == 46 || b == 45 { return false }
                if b >= 48 && b <= 57 {
                    hasDigit = true
                } else if !((b >= 65 && b <= 90) || (b >= 97 && b <= 122)) {
                    return false
                }
            }
            guard hasDigit else { return false }
            var runStart = -1
            for k in start..<end {
                let b = bytes[k]
                let isLetter = (b >= 65 && b <= 90) || (b >= 97 && b <= 122)
                if isLetter {
                    if runStart < 0 { runStart = k }
                } else if runStart >= 0 {
                    if (k - runStart) >= 2 && isAllValidShuangpinPairs(runStart, k) {
                        return false
                    }
                    runStart = -1
                }
            }
            if runStart >= 0 && (end - runStart) >= 2 && isAllValidShuangpinPairs(runStart, end) {
                return false
            }
            return true
        }
        return false
    }

    static func isExplicitCamelOrAcronymRun(
        bytes: [UInt8],
        start: Int,
        end: Int,
        hasEnglish: (Int, Int) -> Bool
    ) -> Bool {
        let len = end - start
        guard len >= 3, len <= 22, isASCIIUpper(bytes[start]) else { return false }
        if start > 0 && isASCIIUpper(bytes[start - 1]) { return false }
        var upperCount = 0
        var digitCount = 0
        var lastUpperIdx = start
        for k in start..<end {
            let b = bytes[k]
            if b >= 65 && b <= 90 {
                upperCount += 1
                lastUpperIdx = k
            } else if b >= 48 && b <= 57 {
                digitCount += 1
            } else if !(b >= 97 && b <= 122) {
                return false
            }
        }
        guard upperCount >= 2 || (upperCount >= 1 && digitCount >= 1) else { return false }
        let tailLowerCount = (end - lastUpperIdx) - 1
        if tailLowerCount > 0 && !hasEnglish(lastUpperIdx, end) {
            return false
        }
        return true
    }

    static func atomicDomainOrVersionScore(_ slice: String, hasEnglish: (String) -> Bool) -> Double? {
        if slice.contains(":") {
            let parts = slice.split(separator: ":", omittingEmptySubsequences: false)
            if parts.count == 2,
               !parts[0].isEmpty,
               parts[1].allSatisfy({ $0.isASCII && $0.isNumber }),
               (2...5).contains(parts[1].count),
               hasEnglish(String(parts[0])) {
                return -8.5
            }
            return nil
        }

        let parts = slice.split(separator: ".", omittingEmptySubsequences: false)
        guard (2...3).contains(parts.count), parts.allSatisfy({ !$0.isEmpty }) else { return nil }

        if parts.count == 2 && parts[1].allSatisfy({ $0.isASCII && $0.isNumber }) {
            let p0 = parts[0]
            if p0.allSatisfy({ $0.isASCII && $0.isNumber }) { return -8.5 }
            if (p0.first == "v" || p0.first == "V"), p0.dropFirst().allSatisfy({ $0.isASCII && $0.isNumber }), p0.count >= 2 {
                return -8.5
            }
        }

        guard let last = parts.last, knownTLDs.contains(last.lowercased()) else { return nil }
        let stemParts = parts.dropLast()
        guard stemParts.allSatisfy({ part in
            part.count >= 2 && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        }) else { return nil }

        if stemParts.allSatisfy({ hasEnglish(String($0)) }) {
            return -8.0
        }
        if stemParts.count == 1, let first = stemParts.first, first.count <= 6 {
            return -9.2 - Double(max(0, 5 - first.count)) * 0.4
        }
        return nil
    }

    /// Detect English proper nouns / tech acronyms in preceding text (e.g. `Claude`, `Python`, `LLM`, `GPT-4o`).
    static func hasPrecedingTechEnglishToken(_ text: String) -> Bool {
        var token = ""
        func isTechToken(_ tok: String) -> Bool {
            guard tok.count >= 2 else { return false }
            let hasDigitOrSep = tok.contains(where: { $0.isNumber || $0 == "-" || $0 == "_" || $0 == "." })
            if hasDigitOrSep && tok.contains(where: \.isLetter) { return true }
            if tok.count >= 2 && tok.allSatisfy({ $0.isASCII && $0.isUppercase }) { return true }
            if tok.count >= 3, let first = tok.first, first.isUppercase, tok.contains(where: \.isLowercase) {
                return true
            }
            return false
        }
        for ch in text {
            if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".") {
                token.append(ch)
            } else if !token.isEmpty {
                if isTechToken(token) { return true }
                token.removeAll(keepingCapacity: true)
            }
        }
        return !token.isEmpty && isTechToken(token)
    }
}
