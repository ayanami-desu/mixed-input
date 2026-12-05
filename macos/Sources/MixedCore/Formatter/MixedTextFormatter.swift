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

    /// Insert Pangu spaces between adjacent CJK and ASCII alphanumeric boundaries inside a string.
    public func applyPanguSpacing(_ text: String) -> String {
        guard settings.enablePanguSpacing, text.count >= 2 else { return text }
        var out = ""
        out.reserveCapacity(text.count + 4)

        var prev: Character?
        for ch in text {
            if let p = prev, needsPanguSpace(left: p, right: ch) {
                out.append(" ")
            }
            out.append(ch)
            prev = ch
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

        // If previous commit was a standalone English word and user immediately commits another English word,
        // insert a single half-width space so continuous English typing ("git status") needs no mode switch.
        if settings.enableSmartAutoSpace,
           pendingEnglishAutoSpace,
           Self.isASCIIAlphaNum(first),
           precedingText.last != " " {
            return " " + spaced
        }

        // Cross-commit Pangu spacing with preceding context
        if settings.enablePanguSpacing,
           let lastPrev = precedingText.last,
           needsPanguSpace(left: lastPrev, right: first) {
            return " " + spaced
        }

        return spaced
    }

    /// Stateless punctuation helper (for callers without paired quote tracking).
    public func formatPunctuation(
        _ key: Character,
        precedingText: String,
        activeRawCode: String = ""
    ) -> String {
        var dummy = PairedQuoteState()
        return formatPunctuation(key, precedingText: precedingText, activeRawCode: activeRawCode, quoteState: &dummy)
    }

    /// Decide whether a typed punctuation key should output half-width or full-width Chinese punctuation.
    public func formatPunctuation(
        _ key: Character,
        precedingText: String,
        activeRawCode: String = "",
        quoteState: inout PairedQuoteState
    ) -> String {
        let reference = activeRawCode.isEmpty ? precedingText : activeRawCode
        let lastNonSpace = reference.last(where: { !$0.isWhitespace })

        let useHalfWidth: Bool
        if !settings.enableContextPunctuation {
            useHalfWidth = false
        } else if let last = lastNonSpace {
            // Protect numeric decimals/times (`3.14`, `12:30`), URLs (`github.com`), and ASCII/code streams
            if key == "." && last.isASCII && (last.isNumber || last.isLetter) {
                useHalfWidth = true
            } else if key == ":" && last.isASCII && last.isNumber {
                useHalfWidth = true
            } else if Self.isASCIIAlphaNum(last) {
                useHalfWidth = true
            } else {
                useHalfWidth = false
            }
        } else {
            useHalfWidth = false
        }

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

    /// Returns true if a committed candidate is a standalone English word that should arm `pendingEnglishAutoSpace`.
    public static func isStandaloneEnglishToken(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return false }
        return trimmed.allSatisfy { ch in
            ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == ".")
        }
    }

    private func needsPanguSpace(left: Character, right: Character) -> Bool {
        (Self.isCJK(left) && Self.isASCIIAlphaNum(right))
            || (Self.isASCIIAlphaNum(left) && Self.isCJK(right))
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

    public static func format(rawCode: String, candidate: Candidate?) -> String {
        guard !rawCode.isEmpty else { return "" }
        guard let candidate,
              !candidate.segments.isEmpty,
              candidate.segments.map(\.rawSlice).joined() == rawCode else {
            return splitShuangpinPairs(rawCode)
        }

        var parts: [String] = []
        parts.reserveCapacity(candidate.segments.count * 2)
        for seg in candidate.segments where !seg.rawSlice.isEmpty {
            if seg.isEnglish {
                parts.append(seg.rawSlice)
            } else {
                appendShuangpinPairs(seg.rawSlice, into: &parts)
            }
        }
        return parts.isEmpty ? rawCode : parts.joined(separator: "'")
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
            let end = min(i + 2, chars.count)
            parts.append(String(chars[i..<end]))
            i = end
        }
    }
}
