import Foundation

// MARK: - Shared Classification & Token Helpers

extension UserMemory {
    public static func scopeKey(for appPrior: AppLanguagePrior) -> String {
        switch appPrior {
        case .englishHeavy: return "englishHeavy"
        case .chineseHeavy: return "chineseHeavy"
        case .balanced: return "balanced"
        }
    }

    static func normalizedPair(_ rawCode: String, _ text: String) -> (String, String)? {
        let key = rawCode.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let target = text.trimmingCharacters(in: .whitespacesAndNewlines)
        return (key.isEmpty || target.isEmpty) ? nil : (key, target)
    }

    static func deduplicatedSkipped(_ rawList: [String], excluding chosen: String) -> [String] {
        var seen: Set<String> = [chosen]
        return rawList.compactMap { raw in
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            return (!trimmed.isEmpty && seen.insert(trimmed).inserted) ? trimmed : nil
        }
    }

    static func isAppScopedSelection(
        rawCode: String,
        text: String,
        skippedTexts: [String],
        appPrior: AppLanguagePrior
    ) -> Bool {
        guard appPrior != .balanced else { return false }
        let chosenHasCJK = text.contains(where: MixedTextFormatter.isCJK)
        // Any 2-letter pure-ASCII code occupies a single Xiaohe syllable slot and must stay app-scoped.
        if !chosenHasCJK && rawCode.count == 2 && rawCode.allSatisfy({ $0.isASCII && $0.isLetter }) {
            return true
        }
        guard rawCode.count == 4 else { return false }
        return skippedTexts.contains { skipped in
            skipped.contains(where: MixedTextFormatter.isCJK) != chosenHasCJK
        }
    }

    static func isSingleCharChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count <= 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isTwoCharSingleChineseCode(rawCode: String, text: String) -> Bool {
        rawCode.count == 2 && text.count == 1 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isLearnableChineseEntry(rawCode: String, text: String) -> Bool {
        !rawCode.isEmpty && rawCode.count <= 16 && rawCode.count % 2 == 0
            && rawCode.allSatisfy { $0.isASCII && $0.isLowercase }
            && text.count == rawCode.count / 2 && text.allSatisfy(MixedTextFormatter.isCJK)
    }

    static func isLearnableUserChinesePhrase(rawCode: String, text: String) -> Bool {
        rawCode.count >= 4 && isLearnableChineseEntry(rawCode: rawCode, text: text)
    }

    static func calibratedUserPhraseWeight(count: Int, charCount: Int) -> Double {
        guard charCount >= 2 else { return 50_000.0 }
        return min(450_000.0 * (1.0 + 0.5 * Double(max(1, min(count, 20)) - 1)), 80_000_000.0)
    }

    private static let englishStopwords: Set<String> = [
        "in", "on", "at", "to", "of", "is", "it", "as", "or", "by", "be", "we", "he",
        "an", "am", "are", "was", "were", "the", "and", "for", "but", "not", "you",
        "all", "can", "had", "her", "his", "how", "its", "may", "new", "now", "old",
        "see", "way", "who", "did", "get", "let", "put", "say", "too", "use", "our",
        "out", "has", "she", "one", "from", "this", "that", "have", "will", "your",
        "they", "been", "more", "when", "some", "them", "than", "then", "into", "just",
        "like", "only", "over", "such", "make", "also", "very", "with", "what", "here",
    ]

    private static let chineseStopChars: Set<Character> = [
        "的", "了", "着", "过", "地", "得", "吗", "呢", "吧", "啊", "呀", "哦", "么",
        "在", "是", "有", "没", "不", "也", "都", "就", "还", "很", "太", "更", "最",
        "和", "与", "或", "但", "而", "并", "把", "被", "让", "给", "向", "从", "到",
        "对", "为", "以", "我", "你", "他", "她", "它", "们", "这", "那", "哪", "谁",
        "什", "怎", "几", "多", "少", "个", "只", "条", "件", "次", "种", "些",
    ]

    private static let clauseBreakers: Set<Character> = [
        "。", "！", "？", "，", "；", "：", "、", "（", "）", "“", "”", "‘", "’",
        ".", "!", "?", ",", ";", ":", "(", ")", "[", "]", "{", "}", "\"", "'",
        "/", "\\", "<", ">", "\n", "\r", "\t",
    ]

    private static func isEnglishTokenChar(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "-")
    }

    public static func extractPrevToken(from precedingText: String) -> String {
        guard !precedingText.isEmpty else { return "" }
        let trimmed = precedingText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let last = trimmed.last, !clauseBreakers.contains(last) else { return "" }

        if MixedTextFormatter.isCJK(last) {
            var rev: [Character] = []
            for ch in trimmed.reversed() {
                guard MixedTextFormatter.isCJK(ch) else { break }
                rev.append(ch)
                if rev.count == 2 { break }
            }
            return String(rev.reversed())
        }
        if isEnglishTokenChar(last) {
            var rev: [Character] = []
            for ch in trimmed.reversed() {
                guard isEnglishTokenChar(ch) else { break }
                rev.append(ch)
                if rev.count == 32 { break }
            }
            let word = String(rev.reversed()).lowercased()
            return word.contains(where: { $0.isLetter }) ? word : ""
        }
        return ""
    }

    struct ExtractedToken { let key: String; let weight: Double }

    static func extractTopicTokens(from text: String) -> [ExtractedToken] {
        guard !text.isEmpty else { return [] }
        let chars = Array(text), n = chars.count
        var out: [ExtractedToken] = [], i = 0

        while i < n {
            let ch = chars[i]
            if ch.isASCII && ch.isLetter && (i + 1 < n) && MixedTextFormatter.isCJK(chars[i + 1]) {
                var end = i + 2
                while end < n && MixedTextFormatter.isCJK(chars[end]) && (end - i) < 4 { end += 1 }
                out.append(ExtractedToken(key: String(chars[i..<end]).lowercased(), weight: 1.0))
                i = end; continue
            }
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                var end = i + 1
                while end < n && (isEnglishTokenChar(chars[end]) || (chars[end] == "." && end + 1 < n && (chars[end + 1].isLetter || chars[end + 1].isNumber))) {
                    end += 1
                }
                let raw = String(chars[i..<end]).trimmingCharacters(in: CharacterSet(charactersIn: ".-_"))
                if raw.count >= 2 && raw.contains(where: { $0.isLetter }) {
                    let lower = raw.lowercased()
                    if !englishStopwords.contains(lower) {
                        out.append(ExtractedToken(key: lower, weight: 1.0))
                        for sub in extractEnglishSubtokens(from: raw) where sub != lower && !englishStopwords.contains(sub) {
                            out.append(ExtractedToken(key: sub, weight: 0.6))
                        }
                    }
                }
                i = end; continue
            }
            if MixedTextFormatter.isCJK(ch) && !chineseStopChars.contains(ch) {
                var end = i + 1
                while end < n && MixedTextFormatter.isCJK(chars[end]) && !chineseStopChars.contains(chars[end]) { end += 1 }
                let len = end - i
                if len >= 2 && len <= 4 {
                    out.append(ExtractedToken(key: String(chars[i..<end]), weight: 1.0))
                    if len >= 3 {
                        for start in i..<(end - 1) {
                            out.append(ExtractedToken(key: String(chars[start..<(start + 2)]), weight: 0.40))
                        }
                    }
                } else if len > 4 {
                    for start in i..<(end - 1) {
                        out.append(ExtractedToken(key: String(chars[start..<(start + 2)]), weight: 0.35))
                        if start + 2 < end { out.append(ExtractedToken(key: String(chars[start..<(start + 3)]), weight: 0.45)) }
                    }
                }
                i = end; continue
            }
            i += 1
        }
        return out
    }

    private static func extractEnglishSubtokens(from raw: String) -> [String] {
        var subtokens: [String] = []
        for part in raw.split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == "." || $0 == ":" }) {
            let chars = Array(part)
            guard chars.count >= 2 else { continue }
            var start = 0
            for idx in 1..<chars.count {
                let prev = chars[idx - 1], cur = chars[idx]
                if (prev.isLowercase && cur.isUppercase) || (prev.isUppercase && cur.isUppercase && idx + 1 < chars.count && chars[idx + 1].isLowercase) {
                    let slice = String(chars[start..<idx]).lowercased()
                    if slice.count >= 2 && slice.contains(where: { $0.isLetter }) { subtokens.append(slice) }
                    start = idx
                }
            }
            let tail = String(chars[start..<chars.count]).lowercased()
            if tail.count >= 2 && tail.contains(where: { $0.isLetter }) { subtokens.append(tail) }
        }
        return Array(Set(subtokens))
    }

    static func extractCandidateQueryKeys(text: String, segments: [DecodedSegment]) -> [String] {
        var seen: Set<String> = [], keys: [String] = []
        func addKey(_ raw: String) {
            let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if normalized.count >= 2 && seen.insert(normalized).inserted { keys.append(normalized) }
        }
        if segments.isEmpty {
            for token in extractTopicTokens(from: text) { addKey(token.key) }
            return keys
        }
        for seg in segments where seg.isEnglish || seg.text.count >= 2 {
            addKey(seg.text)
            if seg.isEnglish {
                for sub in extractEnglishSubtokens(from: seg.text) {
                    addKey(sub)
                }
            } else if seg.text.count > 2 {
                for token in extractTopicTokens(from: seg.text) {
                    addKey(token.key)
                }
            }
        }
        for idx in 0..<segments.count where !segments[idx].isEnglish {
            var merged = segments[idx].text
            var next = idx + 1
            while next < segments.count && !segments[next].isEnglish && merged.count < 4 {
                merged += segments[next].text
                if merged.count >= 2 && merged.count <= 4 { addKey(merged) }
                next += 1
            }
        }
        return keys
    }
}
