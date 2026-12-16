import Foundation

/// Alias matching the app language prior used in `ContextProvider`.
public typealias AppPrior = AppLanguagePrior

/// Explicit language state of the current clause at the cursor, used for context-aware
/// punctuation, auto-spacing, and visual/UX hints without hidden mode switches.
public enum ClauseLanguageState: String, Sendable, Equatable, CaseIterable, Codable {
    case chinesePrimary
    case englishPrimary
    case codeOrURL
}

/// Pure, zero-allocation-friendly classifier that infers `ClauseLanguageState` from
/// preceding text (since the last sentence breaker), active composition buffer, and app prior.
public struct ClauseLanguageAnalyzer: Sendable {
    private static let clauseBreakers: Set<Character> = ["。", "！", "？", "\n", "\r"]
    private static let codeSyntaxChars: Set<Character> = [
        ".", "/", "\\", ":", "_", "@", "=", "+", "*", "&", "|", "#", "$", "%", "~", "<", ">", "(", ")", "[", "]", "{", "}"
    ]
    private static let clauseLevelPunctuation: Set<Character> = [",", "?", "!", ";", "^"]
    private static let closedNonContinuationSuffixChars: Set<Character> = ["%", "*", ")", "+", "#", "]", "}"]

    public enum ClosingDelimiterOverride: Sendable, Equatable {
        case halfWidth
        case fullWidth(String)
    }

    public init() {}

    /// Instance convenience wrapper delegating to `Self.inferState(...)`.
    public func inferState(
        precedingText: String,
        activeRawCode: String = "",
        appPrior: AppPrior = .balanced
    ) -> ClauseLanguageState {
        Self.inferState(precedingText: precedingText, activeRawCode: activeRawCode, appPrior: appPrior)
    }

    /// Classify the active clause into `.codeOrURL`, `.chinesePrimary`, or `.englishPrimary`.
    public static func inferState(
        precedingText: String,
        activeRawCode: String = "",
        appPrior: AppPrior = .balanced
    ) -> ClauseLanguageState {
        let trimmedRaw = activeRawCode.trimmingCharacters(in: .whitespaces)
        if !trimmedRaw.isEmpty, isCodeOrURLToken(trimmedRaw, isActive: true) {
            return .codeOrURL
        }

        let clause = extractCurrentClause(from: precedingText)
        if hasActiveNumericOrCodeContinuation(in: clause) {
            return .codeOrURL
        }

        // If the cursor sits immediately at the end of a code/URL token (e.g. `访问 github.com`, `调用 foo_bar`),
        // classify as `.codeOrURL` even when earlier words in the clause are Chinese.
        if let lastCh = clause.last,
           !lastCh.isWhitespace,
           let trailingToken = trailingNonWhitespaceToken(in: clause),
           isCodeOrURLToken(trailingToken, isActive: false) {
            return .codeOrURL
        }

        if clauseContainsCJK(clause) {
            return .chinesePrimary
        }

        if let trailingToken = trailingNonWhitespaceToken(in: clause),
           isCodeOrURLToken(trailingToken, isActive: false) {
            return .codeOrURL
        }

        if clause.contains(where: { $0.isASCII && $0.isLetter })
            || trimmedRaw.contains(where: { $0.isASCII && $0.isLetter }) {
            return .englishPrimary
        }

        if appPrior == .englishHeavy {
            // Preserve Chinese prose flow right after a CJK sentence ender (`你好。`) even in an IDE.
            if precedingText.contains(where: MixedTextFormatter.isCJK) {
                return .chinesePrimary
            }
            return .englishPrimary
        }

        return .chinesePrimary
    }

    /// Extract the current clause after the last sentence-ending punctuation (`。`, `！`, `？`, `\n`, `\r`).
    public static func extractCurrentClause(from precedingText: String) -> String {
        guard !precedingText.isEmpty else { return "" }
        if let breakerIndex = precedingText.lastIndex(where: { clauseBreakers.contains($0) }) {
            let start = precedingText.index(after: breakerIndex)
            return String(precedingText[start...])
        }
        return precedingText
    }

    /// When `key` is a closing bracket/guillemet/quote, match the nearest unclosed opener in the current clause
    /// so wrappers like `“Python”`, `（macOS 15）`, `【v2.3.1】`, `《GPT-4o》`, and `(hello world)` always close symmetrically.
    public static func matchedClosingOverride(for key: Character, in precedingText: String) -> ClosingDelimiterOverride? {
        let clause = extractCurrentClause(from: precedingText)
        guard !clause.isEmpty else { return nil }

        switch key {
        case ")":
            return nearestUnclosedBracket(in: clause, fullOpen: "（", fullClose: "）", asciiOpen: "(", asciiClose: ")")
        case "]":
            return nearestUnclosedBracket(in: clause, fullOpen: "【", fullClose: "】", asciiOpen: "[", asciiClose: "]")
        case ">":
            return nearestUnclosedBracket(in: clause, fullOpen: "《", fullClose: "》", asciiOpen: "<", asciiClose: ">")
        case "\"":
            return nearestUnclosedQuote(in: clause, fullOpen: "“", fullClose: "”", asciiQuote: "\"")
        case "'":
            return nearestUnclosedQuote(in: clause, fullOpen: "‘", fullClose: "’", asciiQuote: "'")
        default:
            return nil
        }
    }

    private static func nearestUnclosedBracket(
        in clause: String,
        fullOpen: Character,
        fullClose: Character,
        asciiOpen: Character,
        asciiClose: Character
    ) -> ClosingDelimiterOverride? {
        var fullDepth = 0
        var asciiDepth = 0
        for ch in clause.reversed() {
            if ch == fullClose {
                fullDepth += 1
            } else if ch == fullOpen {
                if fullDepth == 0 { return .fullWidth(String(fullClose)) }
                fullDepth -= 1
            } else if ch == asciiClose {
                asciiDepth += 1
            } else if ch == asciiOpen {
                if asciiDepth == 0 { return .halfWidth }
                asciiDepth -= 1
            }
        }
        return nil
    }

    private static func nearestUnclosedQuote(
        in clause: String,
        fullOpen: Character,
        fullClose: Character,
        asciiQuote: Character
    ) -> ClosingDelimiterOverride? {
        let chars = Array(clause)
        var fullOpenPositions: [Int] = []
        var asciiOpenPositions: [Int] = []
        for (i, ch) in chars.enumerated() {
            if ch == fullOpen {
                fullOpenPositions.append(i)
            } else if ch == fullClose {
                if !fullOpenPositions.isEmpty { fullOpenPositions.removeLast() }
            } else if ch == asciiQuote {
                // Skip apostrophes embedded in English contractions like `don't` / `it's`.
                if asciiQuote == "'",
                   i > 0, i + 1 < chars.count,
                   chars[i - 1].isASCII && chars[i - 1].isLetter,
                   chars[i + 1].isASCII && chars[i + 1].isLetter {
                    continue
                }
                if asciiOpenPositions.isEmpty {
                    asciiOpenPositions.append(i)
                } else {
                    asciiOpenPositions.removeLast()
                }
            }
        }
        switch (fullOpenPositions.last, asciiOpenPositions.last) {
        case let (f?, a?):
            return f > a ? .fullWidth(String(fullClose)) : .halfWidth
        case (.some, nil):
            return .fullWidth(String(fullClose))
        case (nil, .some):
            return .halfWidth
        case (nil, nil):
            return nil
        }
    }

    /// Recommend whether a punctuation key should emit half-width ASCII punctuation in the inferred state.
    /// Inside a Chinese clause (`clauseContainsCJK(clause)`) with empty `activeRawCode`, clause-level punctuation
    /// (`,`, `?`, `!`, `;`, `^`) stays full-width, while continuation punctuation (`.`, `:`, `\`, etc.) stays half-width
    /// only when the trailing token genuinely admits continuation (paths, URLs, decimals, times, identifiers).
    public static func shouldUseHalfWidthPunctuation(
        for key: Character,
        state: ClauseLanguageState,
        precedingText: String = "",
        activeRawCode: String = ""
    ) -> Bool {
        switch state {
        case .englishPrimary:
            return true
        case .chinesePrimary:
            return false
        case .codeOrURL:
            let trimmedRaw = activeRawCode.trimmingCharacters(in: .whitespaces)
            if !trimmedRaw.isEmpty {
                return true
            }
            let clause = extractCurrentClause(from: precedingText)
            if clauseContainsCJK(clause) {
                if clauseLevelPunctuation.contains(key) {
                    return false
                }
                let trailingToken = trailingNonWhitespaceToken(in: clause)
                if key == "\\" {
                    guard let token = trailingToken else { return false }
                    return token.contains("\\") || (token.count >= 2 && token.contains(":") && token.first?.isASCII == true && token.first?.isLetter == true)
                }
                if key == "." || key == ":" {
                    if let token = trailingToken, let lastCh = token.last, closedNonContinuationSuffixChars.contains(lastCh) {
                        return false
                    }
                    if key == ".",
                       let token = trailingToken,
                       let lastCh = token.last,
                       token.contains("-"),
                       !lastCh.isNumber,
                       !token.contains("."),
                       !token.contains("/"),
                       !token.contains("\\"),
                       !token.contains("_"),
                       !token.contains(":") {
                        return false
                    }
                }
                return true
            }
            return true
        }
    }

    private static func clauseContainsCJK(_ clause: String) -> Bool {
        clause.contains(where: MixedTextFormatter.isCJK)
    }

    private static func trailingNonWhitespaceToken(in text: String) -> String? {
        guard let lastNonSpace = text.lastIndex(where: { !$0.isWhitespace }) else {
            return nil
        }
        // If the clause ends with a CJK character (e.g. `中/英`, `50%的`, `花了100元`, `打开/usr/bin了`),
        // do not merge it backward into the preceding ASCII/symbol token.
        if MixedTextFormatter.isCJK(text[lastNonSpace]) {
            return nil
        }
        var start = lastNonSpace
        while start > text.startIndex {
            let prev = text.index(before: start)
            let ch = text[prev]
            if ch.isWhitespace || MixedTextFormatter.isCJK(ch) {
                break
            }
            start = prev
        }
        let token = String(text[start...lastNonSpace])
        return token.isEmpty ? nil : token
    }

    private static func hasActiveNumericOrCodeContinuation(in clause: String) -> Bool {
        guard let last = clause.last else { return false }
        // Numeric decimal/time prefix or continuation (`3`, `12`, `3.14`, `12:30`)
        if last.isASCII && last.isNumber {
            return true
        }
        // Immediate decimal/time separator after digit (`3.`, `12:`)
        if (last == "." || last == ":"), clause.count >= 2 {
            let prev = clause[clause.index(clause.endIndex, offsetBy: -2)]
            if prev.isASCII && prev.isNumber {
                return true
            }
        }
        // Incomplete path/member/protocol tail (`github.com/`, `self.`, `foo_`, `http://`, `std::`, `a->`)
        if last == "/" || last == "\\" || last == "_" {
            return true
        }
        if clause.hasSuffix("://") || clause.hasSuffix("::") || clause.hasSuffix("->") {
            return true
        }
        if last == ".", let token = trailingNonWhitespaceToken(in: clause), token.count >= 2 {
            let stem = token.dropLast()
            if stem.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_" || $0 == "-") }) {
                return true
            }
        }
        return false
    }

    private static func isCodeOrURLToken(_ token: String, isActive: Bool) -> Bool {
        guard !token.isEmpty else { return false }
        if token.contains(where: { $0.isASCII && $0.isNumber }) {
            return true
        }
        if token.contains(where: { codeSyntaxChars.contains($0) }) {
            // Avoid classifying a single trailing punctuation mark (e.g. `"("` or `"."`) as a code token.
            if !isActive && token.count == 1 {
                return false
            }
            return true
        }
        if token.contains("-") {
            // Hyphenated identifier/flag (e.g. `--verbose`, `foo-bar`)
            return token.hasPrefix("-") || token.contains(where: { $0.isASCII && ($0.isLetter || $0.isNumber) })
        }
        return false
    }
}

/// Tracks the most recently committed punctuation key so tapping the same punctuation key
/// immediately within `windowSeconds` flips half-width <-> full-width in-place without backspacing.
///
/// Toggle semantics: flips at most once per pair (`hasFlipped` guards against ping-ponging);
/// a third tap resets the flip state and resumes normal punctuation insertion so `...` / `。。`
/// typing is never stuck in an alternating loop.
public struct PunctuationFlipState: Sendable, Equatable {
    public static let flippablePairs: [Character: (half: String, full: String)] = [
        ",": (",", "，"),
        ".": (".", "。"),
        "?": ("?", "？"),
        "!": ("!", "！"),
        ":": (":", "："),
        ";": (";", "；"),
    ]

    public private(set) var key: Character?
    public private(set) var emitted: String?
    public private(set) var alternate: String?
    public private(set) var timestamp: TimeInterval = 0
    public private(set) var expectedSelectionLocation: Int?
    public private(set) var hasFlipped: Bool = false

    public var isArmed: Bool {
        key != nil && emitted != nil && alternate != nil && !hasFlipped
    }

    public init() {}

    /// Look up the opposite-width counterpart for a flippable key + emitted string.
    public static func alternatePunctuation(for key: Character, emitted: String) -> String? {
        guard let pair = flippablePairs[key] else { return nil }
        if emitted == pair.full { return pair.half }
        if emitted == pair.half { return pair.full }
        return nil
    }

    /// Record a freshly committed punctuation key so an immediate repeat tap can flip it.
    public mutating func record(
        key: Character,
        emitted: String,
        timestamp: TimeInterval,
        expectedSelectionLocation: Int? = nil
    ) {
        guard let alt = Self.alternatePunctuation(for: key, emitted: emitted) else {
            reset()
            return
        }
        self.key = key
        self.emitted = emitted
        self.alternate = alt
        self.timestamp = timestamp
        self.expectedSelectionLocation = expectedSelectionLocation
        self.hasFlipped = false
    }

    /// Attempt to flip the just-committed punctuation in-place if `key` matches within `windowSeconds`,
    /// the caret has not moved away from `expectedSelectionLocation` (when known), and `precedingText`
    /// (when supplied) still ends with the originally emitted punctuation.
    /// Returns `(deleteCount, replacement)` on the second tap, and `nil` (resetting state) on timeout,
    /// mismatched key/cursor/context, or a third tap.
    public mutating func tryFlip(
        key: Character,
        now: TimeInterval,
        windowSeconds: TimeInterval = 1.5,
        currentSelectionLocation: Int? = nil,
        precedingText: String? = nil
    ) -> (deleteCount: Int, replacement: String)? {
        guard let armedKey = self.key,
              let emitted = self.emitted,
              let alternate = self.alternate,
              !hasFlipped,
              armedKey == key,
              now >= timestamp,
              (now - timestamp) <= windowSeconds else {
            reset()
            return nil
        }

        if let expectedLoc = self.expectedSelectionLocation {
            guard let curLoc = currentSelectionLocation, curLoc == expectedLoc else {
                reset()
                return nil
            }
        }
        if let precedingText, !precedingText.hasSuffix(emitted) {
            reset()
            return nil
        }

        hasFlipped = true
        return (deleteCount: emitted.utf16.count, replacement: alternate)
    }

    public mutating func reset() {
        key = nil
        emitted = nil
        alternate = nil
        timestamp = 0
        expectedSelectionLocation = nil
        hasFlipped = false
    }
}
