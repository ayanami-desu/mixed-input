import Foundation

extension MixedLatticeDecoder {
    // MARK: - Byte-Level Validation & Heuristics (Zero String Allocation)

    @inline(__always)
    internal func isAllValidShuangpinPairs(bytes: [UInt8], start: Int, end: Int) -> Bool {
        let len = end - start
        guard len > 0 && (len & 1) == 0 else { return false }
        var idx = start
        while idx < end {
            if !scheme.isValidPairASCII(bytes[idx], bytes[idx + 1]) {
                return false
            }
            idx += 2
        }
        return true
    }

    internal func isInsideValidShuangpinRun(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool) -> Bool {
        let sliceLen = end - start
        if sliceLen >= 6 {
            let evenLen = sliceLen - (sliceLen & 1)
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: start + evenLen) {
                return true
            }
        } else if sliceLen == 5 && end + 1 <= bytes.count {
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: end + 1) {
                if hasChinese(start, start + 4) {
                    return true
                }
            }
        }
        return false
    }

    internal func canSplitIntoChinesePrefixAndExactEnglish(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool, hasEnglish: (Int, Int) -> Bool) -> Bool {
        let len = end - start
        guard len >= 5 else { return false }
        var cnLen = 2
        while cnLen <= len - 2 {
            if isAllValidShuangpinPairs(bytes: bytes, start: start, end: start + cnLen) {
                if hasChinese(start, start + cnLen) && hasEnglish(start + cnLen, end) {
                    return true
                }
            }
            cnLen += 2
        }
        return false
    }

    internal func canSplitIntoExactEnglishPrefixAndChinese(bytes: [UInt8], start: Int, end: Int, hasChinese: (Int, Int) -> Bool, hasEnglish: (Int, Int) -> Bool) -> Bool {
        let len = end - start
        guard len >= 5 else { return false }
        var suffixCnLen = 2
        while suffixCnLen <= len - 2 {
            let split = end - suffixCnLen
            if isAllValidShuangpinPairs(bytes: bytes, start: split, end: end) {
                if hasChinese(split, end) && hasEnglish(start, split) {
                    return true
                }
            }
            suffixCnLen += 2
        }
        return false
    }

    internal func shortTokenContextBias(
        context: TypingContext,
        isKnownTechAcronym: Bool = true,
        tokenLower: String = ""
    ) -> Double {
        if !isKnownTechAcronym {
            return (context.appPrior == .englishHeavy) ? -1.5 : -4.5
        }

        let appBias: Double
        switch context.appPrior {
        case .englishHeavy: appBias = 2.0
        case .chineseHeavy: appBias = -2.2
        case .balanced: appBias = -0.2
        }

        let workspaceBoost: Double = (!tokenLower.isEmpty && context.workspaceTier2Tokens.contains(tokenLower)) ? 1.8 : 0.0
        guard !context.precedingText.isEmpty else { return appBias + workspaceBoost }
        let enTechBoost: Double = LexicalTokenRecognizer.hasPrecedingTechEnglishToken(String(context.precedingText.suffix(36))) ? 2.0 : 0.0
        return appBias + workspaceBoost + enTechBoost
    }

    static func hasPrecedingTechEnglishToken(_ text: String) -> Bool {
        LexicalTokenRecognizer.hasPrecedingTechEnglishToken(text)
    }

    internal static func trailingCJK(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if MixedTextFormatter.isCJK(ch) {
                chars.append(ch)
                if chars.count >= maxCount { break }
            } else if !chars.isEmpty {
                break
            } else if clauseBreakers.contains(ch) {
                break
            } else if ch.isASCII && (ch.isLetter || ch.isNumber) {
                break
            }
        }
        return String(chars.reversed())
    }

    /// Extract trailing CJK characters immediately preceding trailing English/numeric token(s) in the same clause
    /// (for `Bridged-EN` cross-commit context continuity, e.g. `"把接口改造成 GraphQL "` -> `"接口改造"`).
    internal static func trailingCJKBeforeEnglish(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var seenEnglish = false
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if chars.isEmpty {
                if ch.isWhitespace { continue }
                if ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == "." || ch == "+") {
                    seenEnglish = true
                    continue
                }
                if MixedTextFormatter.isCJK(ch) {
                    guard seenEnglish else { return "" }
                    chars.append(ch)
                    if chars.count >= maxCount { break }
                    continue
                }
                return ""
            } else {
                if MixedTextFormatter.isCJK(ch) {
                    chars.append(ch)
                    if chars.count >= maxCount { break }
                } else {
                    break
                }
            }
        }
        return seenEnglish ? String(chars.reversed()) : ""
    }
}
