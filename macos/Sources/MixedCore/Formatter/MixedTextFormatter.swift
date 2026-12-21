import Foundation

public struct FormattingSettings: Sendable, Equatable {
    public var enablePanguSpacing: Bool
    public var enableSmartAutoSpace: Bool
    public var enableContextPunctuation: Bool

    public init(
        enablePanguSpacing: Bool = true,
        enableSmartAutoSpace: Bool = true,
        enableContextPunctuation: Bool = true
    ) {
        self.enablePanguSpacing = enablePanguSpacing
        self.enableSmartAutoSpace = enableSmartAutoSpace
        self.enableContextPunctuation = enableContextPunctuation
    }
}

/// Stateful helper tracking alternating Chinese paired quotes (`“`/`”`, `‘`/`’`).
public struct PairedQuoteState: Sendable, Equatable {
    public var doubleQuoteOpen: Bool = false
    public var singleQuoteOpen: Bool = false

    public init() {}

    public mutating func reset() {
        doubleQuoteOpen = false
        singleQuoteOpen = false
    }

    public mutating func nextDoubleQuote() -> String {
        defer { doubleQuoteOpen.toggle() }
        return doubleQuoteOpen ? "”" : "“"
    }

    public mutating func nextSingleQuote() -> String {
        defer { singleQuoteOpen.toggle() }
        return singleQuoteOpen ? "’" : "‘"
    }

    /// Synchronize quote open/close parity from authoritative preceding text in the current paragraph
    /// (since the last newline) so backspacing an opening quote, clicking elsewhere, or spanning `。`
    /// inside a quote stays aligned with the actual buffer.
    public mutating func sync(fromPrecedingText precedingText: String) {
        let paragraph: Substring
        if let newlineIdx = precedingText.lastIndex(where: { $0 == "\n" || $0 == "\r" }) {
            paragraph = precedingText[precedingText.index(after: newlineIdx)...]
        } else {
            paragraph = precedingText[...]
        }
        var doubleDepth = 0
        var singleDepth = 0
        for ch in paragraph {
            switch ch {
            case "“":
                doubleDepth += 1
            case "”":
                if doubleDepth > 0 { doubleDepth -= 1 }
            case "‘":
                singleDepth += 1
            case "’":
                if singleDepth > 0 { singleDepth -= 1 }
            default:
                break
            }
        }
        doubleQuoteOpen = doubleDepth > 0
        singleQuoteOpen = singleDepth > 0
    }
}

/// Handles Pangu spacing (中英文间自动空格), smart auto-space after English commits,
/// and full context-aware Chinese/English punctuation adaptation (including paired quotes,
/// guillemets `《》`, enumeration comma `、`, em-dash `——`, ellipsis `……`, and URL/decimal protection).
public struct MixedTextFormatter: Sendable {
    public let settings: FormattingSettings

    public static let handledPunctuationKeys: Set<Character> = [
        ",", ".", "?", "!", ":", ";", "(", ")", "[", "]", "<", ">", "\\", "^", "$", "\"", "'",
    ]

    private static let fullWidthPunctuation: [Character: String] = [
        ",": "，",
        ".": "。",
        "?": "？",
        "!": "！",
        ":": "：",
        ";": "；",
        "(": "（",
        ")": "）",
        "[": "【",
        "]": "】",
        "<": "《",
        ">": "》",
        "\\": "、",
        "^": "……",
        "$": "￥",
    ]

    public init(settings: FormattingSettings = FormattingSettings()) {
        self.settings = settings
    }

    private static let singleLetterRightPunctExempt: Set<Character> = [
        "。", "，", "！", "？", "、", "；", "：", "）", "】", "》", "”", "’",
    ]
    private static let singleLetterLeftTokenConnectors: Set<Character> = [
        "-", "/", "_", ".", "+", "&",
    ]

    /// Insert Pangu spaces between adjacent CJK and ASCII alphanumeric boundaries inside a string.
    /// Preserves single-letter Chinese-English compounds (`U盘`, `B站`, `T恤`, `X光`, `A股`, `大V`) without splitting them,
    /// while keeping connector tokens (`USB-C 接口`, `Type-C 数据线`, `A/B 测试`) symmetric.
    public func applyPanguSpacing(_ text: String) -> String {
        guard settings.enablePanguSpacing, text.utf8.count >= 2 else { return text }
        // Fast zero-alloc bypass for pure-Chinese or pure-ASCII strings (Pangu only acts on CJK <-> ASCII boundaries).
        var hasASCII = false, hasNonASCII = false
        for b in text.utf8 {
            if b < 0x80 { hasASCII = true } else { hasNonASCII = true }
            if hasASCII && hasNonASCII { break }
        }
        guard hasASCII && hasNonASCII else { return text }
        let chars = Array(text)
        var out = ""
        out.reserveCapacity(chars.count + 4)

        for idx in 0..<chars.count {
            let ch = chars[idx]
            if idx > 0 {
                let prev = chars[idx - 1]
                let prev2: Character? = (idx >= 2) ? chars[idx - 2] : nil
                let next2: Character? = (idx + 1 < chars.count) ? chars[idx + 1] : nil
                let isLeadingListMarkerBeforeCJK: Bool
                if Self.isCJK(ch) {
                    if idx == 1 && prev == "-" {
                        isLeadingListMarkerBeforeCJK = true
                    } else if idx >= 2 && prev == "." {
                        isLeadingListMarkerBeforeCJK = chars[0..<(idx - 1)].allSatisfy { $0.isASCII && $0.isNumber }
                    } else {
                        isLeadingListMarkerBeforeCJK = false
                    }
                } else {
                    isLeadingListMarkerBeforeCJK = false
                }
                if isLeadingListMarkerBeforeCJK || needsPanguSpace(prev2: prev2, left: prev, right: ch, next2: next2) {
                    out.append(" ")
                }
            }
            out.append(ch)
        }
        return out
    }

    /// Prepare final text to commit given preceding context and whether a smart English auto-space is pending.
    public func formatForCommit(
        candidateText: String,
        precedingText: String,
        pendingEnglishAutoSpace: Bool
    ) -> String {
        let spaced = applyPanguSpacing(candidateText)
        guard let first = spaced.first else { return spaced }

        // If previous commit was a standalone English word and user immediately commits another English word
        // without intervening punctuation/symbols (such as `/`, `-`, `_`, `@`, `` ` ``), insert a single half-width space.
        if settings.enableSmartAutoSpace,
           pendingEnglishAutoSpace,
           Self.isASCIIAlphaNum(first),
           let lastPrev = precedingText.last,
           Self.isASCIIAlphaNum(lastPrev) {
            return " " + spaced
        }

        // Cross-commit Pangu spacing with preceding context (sharing the exact same compound rules as `applyPanguSpacing`)
        if settings.enablePanguSpacing,
           let lastPrev = precedingText.last {
            let prev2: Character? = precedingText.count >= 2
                ? precedingText[precedingText.index(precedingText.endIndex, offsetBy: -2)]
                : nil
            let next2: Character? = spaced.count >= 2
                ? spaced[spaced.index(after: spaced.startIndex)]
                : nil
            if needsPanguSpace(prev2: prev2, left: lastPrev, right: first, next2: next2) {
                return " " + spaced
            }
        }

        return spaced
    }

    /// Stateless punctuation helper (for callers without paired quote tracking).
    public func formatPunctuation(
        _ key: Character,
        precedingText: String,
        activeRawCode: String = "",
        appPrior: AppLanguagePrior = .balanced,
        invertWidth: Bool = false
    ) -> String {
        var dummy = PairedQuoteState()
        return formatPunctuation(
            key,
            precedingText: precedingText,
            activeRawCode: activeRawCode,
            quoteState: &dummy,
            appPrior: appPrior,
            invertWidth: invertWidth
        )
    }

    /// Decide whether a typed punctuation key should output half-width or full-width Chinese punctuation.
    /// When `invertWidth` is true (triggered by `Option + punctuation`), explicitly emits the opposite width
    /// relative to the base clause context (ignoring any trailing run of the same punctuation so repeated
    /// `Option + .` / `Option + "` stays consistently in the chosen width).
    public func formatPunctuation(
        _ key: Character,
        precedingText: String,
        activeRawCode: String = "",
        quoteState: inout PairedQuoteState,
        appPrior: AppLanguagePrior = .balanced,
        invertWidth: Bool = false
    ) -> String {
        if !invertWidth,
           settings.enableContextPunctuation,
           activeRawCode.trimmingCharacters(in: .whitespaces).isEmpty,
           let closingOverride = ClauseLanguageAnalyzer.matchedClosingOverride(for: key, in: precedingText) {
            switch closingOverride {
            case .halfWidth:
                return String(key)
            case .fullWidth(let emitted):
                if emitted == "”" { quoteState.doubleQuoteOpen = false }
                if emitted == "’" { quoteState.singleQuoteOpen = false }
                return emitted
            }
        }

        let effectivePreceding = invertWidth
            ? Self.strippingTrailingSamePunctuation(from: precedingText, key: key)
            : precedingText

        let normalUseHalfWidth: Bool
        if !settings.enableContextPunctuation {
            normalUseHalfWidth = false
        } else {
            let state = ClauseLanguageAnalyzer.inferState(
                precedingText: effectivePreceding,
                activeRawCode: activeRawCode,
                appPrior: appPrior
            )
            normalUseHalfWidth = ClauseLanguageAnalyzer.shouldUseHalfWidthPunctuation(
                for: key,
                state: state,
                precedingText: effectivePreceding,
                activeRawCode: activeRawCode
            )
        }

        let useHalfWidth = invertWidth ? !normalUseHalfWidth : normalUseHalfWidth

        if useHalfWidth {
            return String(key)
        }

        if key == "\"" {
            return quoteState.nextDoubleQuote()
        }
        if key == "'" {
            return quoteState.nextSingleQuote()
        }
        return Self.fullWidthPunctuation[key] ?? String(key)
    }

    private static func strippingTrailingSamePunctuation(from text: String, key: Character) -> String {
        var charsToStrip: Set<Character> = [key]
        if key == "\"" {
            charsToStrip.insert("“")
            charsToStrip.insert("”")
        } else if key == "'" {
            charsToStrip.insert("‘")
            charsToStrip.insert("’")
        } else if let full = Self.fullWidthPunctuation[key] {
            for ch in full { charsToStrip.insert(ch) }
        }
        var end = text.endIndex
        while end > text.startIndex {
            let prev = text.index(before: end)
            if charsToStrip.contains(text[prev]) {
                end = prev
            } else {
                break
            }
        }
        return end == text.endIndex ? text : String(text[..<end])
    }

    /// Returns true if a committed candidate is a standalone English word that should arm `pendingEnglishAutoSpace`.
    /// Requires at least one ASCII letter and an alphanumeric ending so partial connectors (`self.`, `foo_`, `foo-`) never arm auto-space.
    public static func isStandaloneEnglishToken(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty,
              let last = trimmed.last,
              Self.isASCIIAlphaNum(last),
              trimmed.contains(where: { $0.isASCII && $0.isLetter }) else { return false }
        return trimmed.allSatisfy { ch in
            ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".")
        }
    }

    /// Returns true if a committed output (standalone English, multi-word English, or mixed Chinese-English)
    /// ends with an English token that should arm `pendingEnglishAutoSpace` for a subsequent English commit.
    public static func shouldArmEnglishAutoSpace(afterCommittedText text: String) -> Bool {
        guard let last = text.last, Self.isASCIIAlphaNum(last) else { return false }
        var start = text.index(before: text.endIndex)
        while start > text.startIndex {
            let prev = text.index(before: start)
            let ch = text[prev]
            if ch.isWhitespace || !ch.isASCII {
                break
            }
            start = prev
        }
        return isStandaloneEnglishToken(String(text[start...]))
    }

    private func needsPanguSpace(prev2: Character?, left: Character, right: Character, next2: Character?) -> Bool {
        let isCJKToASCII = Self.isCJK(left) && Self.isASCIIAlphaNum(right)
        let isASCIIToCJK = Self.isASCIIAlphaNum(left) && Self.isCJK(right)
        guard isCJKToASCII || isASCIIToCJK else { return false }

        // Exempt single uppercase letter before CJK (`U盘`, `B站`, `C语言`, `N次`) unless preceded by an ASCII token/connector (`USB-C 接口`, `A/B 测试`).
        if isASCIIToCJK, left.isASCII && left.isUppercase {
            let precededByTokenOrConnector = prev2.map {
                Self.isASCIIAlphaNum($0) || Self.singleLetterLeftTokenConnectors.contains($0)
            } ?? false
            if !precededByTokenOrConnector {
                return false
            }
        }

        // Exempt CJK before a standalone single uppercase letter (`用U盘`, `在B站`, `大V`, `他是大V。`) when not followed by more ASCII/connector chars.
        if isCJKToASCII, right.isASCII && right.isUppercase {
            let isStandaloneRight = next2 == nil
                || Self.isCJK(next2!)
                || Self.singleLetterRightPunctExempt.contains(next2!)
            if isStandaloneRight {
                return false
            }
        }

        return true
    }

    public static func isCJK(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first else { return false }
        switch scalar.value {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0xF900...0xFAFF:
            return true
        default:
            return false
        }
    }

    public static func isASCIIAlphaNum(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber)
    }
}

/// Formats raw composition buffers into apostrophe-separated Shuangpin syllables
/// while keeping English/tech tokens intact (e.g. `woyspytorchxpddma` -> `wo'ys'pytorch'xp'dd'ma`).
public enum PreeditFormatter {
    public static func format(lockedPrefix: String, remainingRawCode: String, candidate: Candidate?) -> String {
        let suffix = format(rawCode: remainingRawCode, candidate: candidate)
        if lockedPrefix.isEmpty { return suffix }
        if suffix.isEmpty { return lockedPrefix }
        return lockedPrefix + suffix
    }

    /// Format preedit text and map a character offset inside `remainingRawCode` (`0...remainingRawCode.count`)
    /// to its exact UTF-16 caret location in the formatted marked text (accounting for inserted `'` separators).
    public static func formatWithCursor(
        lockedPrefix: String,
        remainingRawCode: String,
        cursorOffset: Int,
        candidate: Candidate?
    ) -> (text: String, utf16CursorLocation: Int) {
        let suffix = format(rawCode: remainingRawCode, candidate: candidate)
        let fullText: String
        if lockedPrefix.isEmpty {
            fullText = suffix
        } else if suffix.isEmpty {
            fullText = lockedPrefix
        } else {
            fullText = lockedPrefix + suffix
        }

        let clampedOffset = min(max(0, cursorOffset), remainingRawCode.count)
        let baseUtf16 = lockedPrefix.utf16.count
        if clampedOffset == 0 {
            return (fullText, baseUtf16)
        }
        if clampedOffset >= remainingRawCode.count {
            return (fullText, fullText.utf16.count)
        }

        // Walk formatted suffix in lockstep with `remainingRawCode`, skipping inserted `'` delimiters.
        let rawChars = Array(remainingRawCode)
        var rawIdx = 0
        var suffixUtf16 = 0
        for ch in suffix {
            if rawIdx < rawChars.count && ch == rawChars[rawIdx] {
                rawIdx += 1
                suffixUtf16 += ch.utf16.count
                if rawIdx == clampedOffset {
                    return (fullText, baseUtf16 + suffixUtf16)
                }
            } else {
                suffixUtf16 += ch.utf16.count
            }
        }
        return (fullText, fullText.utf16.count)
    }

    public static func format(rawCode: String, candidate: Candidate?) -> String {
        guard !rawCode.isEmpty else { return "" }
        if InputTokenRules.isExplicitAllUppercaseAscii(rawCode) {
            return rawCode
        }
        guard let candidate, !candidate.segments.isEmpty else {
            return splitShuangpinPairs(rawCode)
        }

        let segRaw = candidate.segments.map(\.rawSlice).joined()
        let isFullMatch = (segRaw == rawCode)
        let isEnglishPrefixMatch = !isFullMatch
            && !segRaw.isEmpty
            && rawCode.hasPrefix(segRaw)
            && candidate.segments.contains(where: \.isEnglish)
        guard isFullMatch || isEnglishPrefixMatch else {
            return splitShuangpinPairs(rawCode)
        }

        var parts: [String] = []
        parts.reserveCapacity(candidate.segments.count * 2 + 4)
        for seg in candidate.segments where !seg.rawSlice.isEmpty {
            if seg.isEnglish {
                parts.append(seg.rawSlice)
            } else {
                appendShuangpinPairs(seg.rawSlice, into: &parts)
            }
        }
        if isEnglishPrefixMatch {
            let tail = String(rawCode.dropFirst(segRaw.count))
            if !tail.isEmpty {
                appendShuangpinPairs(tail, into: &parts)
            }
        }
        guard !parts.isEmpty else { return rawCode }
        var joined = ""
        for (idx, part) in parts.enumerated() {
            if idx > 0 {
                let prev = parts[idx - 1]
                let isSep = (part == "-" || part == "." || part == "_" || part == ":")
                let prevIsSep = (prev == "-" || prev == "." || prev == "_" || prev == ":")
                if !isSep && !prevIsSep {
                    joined.append("'")
                }
            }
            joined.append(part)
        }
        return joined
    }

    private static func splitShuangpinPairs(_ slice: String) -> String {
        var parts: [String] = []
        appendShuangpinPairs(slice, into: &parts)
        return parts.joined(separator: "'")
    }

    private static func appendShuangpinPairs(_ slice: String, into parts: inout [String]) {
        let chars = Array(slice)
        var i = 0
        while i < chars.count {
            // Keep explicit contiguous uppercase runs (len >= 2, e.g. `JG`, `JIUI`) unbroken during provisional echo.
            if chars[i].isASCII && chars[i].isUppercase {
                var j = i + 1
                while j < chars.count && chars[j].isASCII && chars[j].isUppercase {
                    j += 1
                }
                if j - i >= 2 {
                    parts.append(String(chars[i..<j]))
                    i = j
                    continue
                }
            }
            let end = min(i + 2, chars.count)
            parts.append(String(chars[i..<end]))
            i = end
        }
    }
}
