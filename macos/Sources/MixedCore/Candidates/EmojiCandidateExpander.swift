import Foundation

/// Immutable, thread-safe Chinese + English pure-emoji lookup table loaded from `emoji_map.tsv`.
///
/// Format: one entry per line as `<key>\t<emoji1> <emoji2> ...` (UTF-8).
/// ASCII keys are normalized to lowercase for case-insensitive matching (e.g. `Fire`, `FIRE`, `fire` -> `🔥`).
public final class EmojiLexicon: @unchecked Sendable {
    public static let empty = EmojiLexicon(entries: [:])

    private let entries: [String: [String]]

    public init(entries: [String: [String]]) {
        var normalized: [String: [String]] = [:]
        normalized.reserveCapacity(entries.count)
        for (rawKey, emojis) in entries {
            let trimmedKey = rawKey.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedKey.isEmpty, !emojis.isEmpty else { continue }
            let key = Self.isPureASCII(trimmedKey) ? trimmedKey.lowercased() : trimmedKey
            normalized[key] = emojis
        }
        self.entries = normalized
    }

    public var isEmpty: Bool {
        entries.isEmpty
    }

    public var count: Int {
        entries.count
    }

    /// Load an `EmojiLexicon` from a UTF-8 TSV file (`key\temoji1 emoji2 ...`).
    public static func load(from url: URL) throws -> EmojiLexicon {
        let content = try String(contentsOf: url, encoding: .utf8)
        return parse(tsv: content)
    }

    /// Parse TSV content directly (useful for unit tests and bundled string assets).
    public static func parse(tsv content: String) -> EmojiLexicon {
        var map: [String: [String]] = [:]
        map.reserveCapacity(8192)
        content.enumerateLines { line, _ in
            guard !line.isEmpty, !line.hasPrefix("#"),
                  let tabIdx = line.firstIndex(of: "\t") else {
                return
            }
            let keySub = line[..<tabIdx]
            let valSub = line[line.index(after: tabIdx)...]
            guard !keySub.isEmpty, !valSub.isEmpty else { return }
            let keyStr = String(keySub)
            let emojis = valSub.split(separator: " ", omittingEmptySubsequences: true).map(String.init)
            guard !emojis.isEmpty else { return }
            let normalizedKey = Self.isPureASCII(keyStr) ? keyStr.lowercased() : keyStr
            map[normalizedKey] = emojis
        }
        return EmojiLexicon(entries: map)
    }

    /// Look up pure emojis matching a decoded candidate word/phrase.
    public func emojis(for candidateText: String) -> [String] {
        guard !entries.isEmpty, !candidateText.isEmpty else { return [] }
        if let direct = entries[candidateText] {
            return direct
        }
        if Self.isPureASCII(candidateText) {
            return entries[candidateText.lowercased()] ?? []
        }
        return []
    }

    private static func isPureASCII(_ text: String) -> Bool {
        text.utf8.allSatisfy { $0 < 0x80 }
    }
}

/// Pure, post-rank candidate expander that appends pure-emoji candidates derived from top full-span
/// text candidates into rear first-page slots (never displacing Top-1..4 normal text candidates).
public enum EmojiCandidateExpander {
    public struct Config: Sendable, Equatable {
        /// Number of top decoded candidates to inspect for emoji mappings.
        public var scanTopLimit: Int
        /// Maximum number of deduplicated emoji candidates to insert per decode.
        public var maxEmojiCount: Int
        /// Minimum number of leading normal full-span candidates to protect before inserting emojis.
        public var minProtectedLeadingSlots: Int
        /// First-page size used to place emojis near the rear of page 1.
        public var pageSize: Int
        /// Maximum CJK character count eligible for emoji lookup (avoids triggering on long sentences).
        public var maxChinesePhraseLength: Int
        /// Maximum ASCII word length eligible for emoji lookup.
        public var maxEnglishWordLength: Int

        public init(
            scanTopLimit: Int = 3,
            maxEmojiCount: Int = 3,
            minProtectedLeadingSlots: Int = 4,
            pageSize: Int = 7,
            maxChinesePhraseLength: Int = 4,
            maxEnglishWordLength: Int = 20
        ) {
            self.scanTopLimit = scanTopLimit
            self.maxEmojiCount = maxEmojiCount
            self.minProtectedLeadingSlots = minProtectedLeadingSlots
            self.pageSize = pageSize
            self.maxChinesePhraseLength = maxChinesePhraseLength
            self.maxEnglishWordLength = maxEnglishWordLength
        }
    }

    /// Expand a ranked candidate list with rear-positioned pure-emoji candidates.
    /// Never removes or alters existing candidates; only inserts deduplicated `.emoji` candidates
    /// at `min(fullSpanCount, max(minProtectedLeadingSlots, pageSize - insertedCount))`.
    public static func expand(
        candidates: [Candidate],
        rawCode: String,
        lexicon: EmojiLexicon?,
        config: Config = Config()
    ) -> [Candidate] {
        guard let lexicon,
              !lexicon.isEmpty,
              !candidates.isEmpty,
              !rawCode.isEmpty,
              config.maxEmojiCount > 0 else {
            return candidates
        }

        let rawCount = rawCode.count
        var emojiCandidates: [Candidate] = []
        emojiCandidates.reserveCapacity(config.maxEmojiCount)
        var seenEmojis: Set<String> = []
        seenEmojis.reserveCapacity(config.maxEmojiCount)

        // Pre-seed seen set with existing candidate texts to avoid duplicates.
        for cand in candidates {
            if cand.isEmoji {
                seenEmojis.insert(normalizeEmojiForDedup(cand.text))
            }
        }

        var inspected = 0
        for cand in candidates {
            if inspected >= config.scanTopLimit || emojiCandidates.count >= config.maxEmojiCount {
                break
            }
            guard !cand.isEmoji else { continue }
            guard !cand.isPartial && cand.consumedCodeLength >= rawCount else { continue }
            inspected += 1

            guard isEligibleForEmojiLookup(cand.text, config: config) else { continue }
            let matched = lexicon.emojis(for: cand.text)
            guard !matched.isEmpty else { continue }

            for emoji in matched {
                if emojiCandidates.count >= config.maxEmojiCount { break }
                let dedupKey = normalizeEmojiForDedup(emoji)
                guard seenEmojis.insert(dedupKey).inserted else { continue }
                let rankOffset = Double(emojiCandidates.count) * 0.01
                emojiCandidates.append(
                    Candidate(
                        text: emoji,
                        rawCode: cand.rawCode,
                        score: cand.score - 100.0 - rankOffset,
                        source: .emoji,
                        segments: [
                            DecodedSegment(
                                rawSlice: cand.rawCode,
                                text: emoji,
                                isEnglish: false
                            )
                        ],
                        consumedCodeLength: cand.consumedCodeLength,
                        fuzzyPenalty: cand.fuzzyPenalty
                    )
                )
            }
        }

        guard !emojiCandidates.isEmpty else { return candidates }

        // Count contiguous full-span candidates at the front so emojis sit behind full-span text
        // candidates (never displacing top slots) while staying ahead of shorter prefix candidates.
        var fullSpanCount = 0
        for cand in candidates {
            if !cand.isPartial && cand.consumedCodeLength >= rawCount {
                fullSpanCount += 1
            } else {
                break
            }
        }
        guard fullSpanCount > 0 else { return candidates }

        let targetRearStart = max(config.minProtectedLeadingSlots, config.pageSize - emojiCandidates.count)
        let insertIndex = min(fullSpanCount, targetRearStart)

        var out: [Candidate] = []
        out.reserveCapacity(candidates.count + emojiCandidates.count)
        out.append(contentsOf: candidates[..<insertIndex])
        out.append(contentsOf: emojiCandidates)
        out.append(contentsOf: candidates[insertIndex...])
        return out
    }

    private static func isEligibleForEmojiLookup(_ text: String, config: Config) -> Bool {
        guard !text.isEmpty else { return false }
        let isPureASCII = text.utf8.allSatisfy { $0 < 0x80 }
        if isPureASCII {
            guard text.count >= 2 && text.count <= config.maxEnglishWordLength else { return false }
            return text.allSatisfy { $0.isASCII && $0.isLetter }
        }
        // Chinese / non-ASCII phrase: require short length and no ASCII spaces/punctuation.
        guard text.count >= 1 && text.count <= config.maxChinesePhraseLength else { return false }
        return !text.contains(where: { $0.isWhitespace })
    }

    private static func normalizeEmojiForDedup(_ emoji: String) -> String {
        emoji.replacingOccurrences(of: "\u{FE0F}", with: "")
    }
}
