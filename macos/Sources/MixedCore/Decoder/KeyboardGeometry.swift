import Foundation

/// 2D physical coordinate of a key on a standard staggered US QWERTY keyboard
/// (1.0 = horizontal key pitch, 1.0 = row height).
public struct KeyPosition: Sendable, Equatable {
    public let x: Double
    public let y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public func distance(to other: KeyPosition) -> Double {
        let dx = x - other.x
        let dy = y - other.y
        return (dx * dx + dy * dy).squareRoot()
    }
}

/// Classification of a single-edit fuzzy match.
public enum FuzzyEditKind: String, Sendable, Codable, Equatable {
    case exact
    case substitution
    case transposition
    case deletion
    case insertion
}

/// Result of an English fuzzy dictionary/hotword lookup.
public struct FuzzyEnglishMatch: Sendable, Equatable {
    public let canonical: String
    public let editDistance: Int
    public let editKind: FuzzyEditKind
    public let penalty: Double
    public let weight: Double
    public let isProperNoun: Bool

    public init(
        canonical: String,
        editDistance: Int,
        editKind: FuzzyEditKind,
        penalty: Double,
        weight: Double,
        isProperNoun: Bool
    ) {
        self.canonical = canonical
        self.editDistance = editDistance
        self.editKind = editKind
        self.penalty = penalty
        self.weight = weight
        self.isProperNoun = isProperNoun
    }
}

/// Fast, prefix-and-deletion-bucketed index for sub-millisecond English fuzzy matching
/// (Damerau-Levenshtein edit distance <= 1, strict length >= 4).
public struct EnglishFuzzyIndex: Sendable {
    public struct Entry: Sendable, Equatable {
        public let canonical: String
        public let lower: String
        public let lowerBytes: [UInt8]
        public let weight: Double
        public let isProperNoun: Bool

        public init(canonical: String, lower: String, weight: Double, isProperNoun: Bool) {
            self.canonical = canonical
            self.lower = lower
            self.lowerBytes = Array(lower.utf8)
            self.weight = weight
            self.isProperNoun = isProperNoun
        }
    }

    public let entries: [Entry]
    private let exactMap: [String: Int]
    private let delete1Buckets: [String: [Int]]
    private let maxBucketSize: Int

    public init(words: [String], maxBucketSize: Int = 16) {
        let items = words.map { ($0, 5_000.0, $0.contains(where: \.isUppercase)) }
        self.init(items: items, maxBucketSize: maxBucketSize)
    }

    public init(
        items: [(canonical: String, weight: Double, isProperNoun: Bool)],
        maxBucketSize: Int = 16
    ) {
        self.maxBucketSize = max(4, maxBucketSize)

        // Deduplicate by lowercase key, keeping highest weight (and proper-noun casing on ties).
        var dedup: [String: Entry] = [:]
        dedup.reserveCapacity(items.count)
        for item in items {
            let trimmed = item.canonical.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count >= KeyboardGeometry.minEnglishFuzzyLength,
                  trimmed.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) else {
                continue
            }
            let lower = trimmed.lowercased()
            let candidate = Entry(
                canonical: trimmed,
                lower: lower,
                weight: max(item.weight, 1.0),
                isProperNoun: item.isProperNoun || trimmed.contains(where: \.isUppercase)
            )
            if let existing = dedup[lower] {
                if candidate.weight > existing.weight ||
                    (candidate.weight == existing.weight && candidate.isProperNoun && !existing.isProperNoun) {
                    dedup[lower] = candidate
                }
            } else {
                dedup[lower] = candidate
            }
        }

        let sortedEntries = dedup.values.sorted {
            if $0.weight != $1.weight { return $0.weight > $1.weight }
            return $0.lower < $1.lower
        }
        self.entries = sortedEntries

        var exact: [String: Int] = [:]
        exact.reserveCapacity(sortedEntries.count)
        var buckets: [String: [Int]] = [:]
        buckets.reserveCapacity(sortedEntries.count * 4)

        for (idx, entry) in sortedEntries.enumerated() {
            exact[entry.lower] = idx
            let utf8 = Array(entry.lower.utf8)
            var seenDeletes: Set<String> = []
            seenDeletes.reserveCapacity(utf8.count)
            for delPos in 0..<utf8.count {
                var sub = utf8
                sub.remove(at: delPos)
                if let delKey = String(bytes: sub, encoding: .utf8),
                   seenDeletes.insert(delKey).inserted {
                    if (buckets[delKey]?.count ?? 0) < self.maxBucketSize {
                        buckets[delKey, default: []].append(idx)
                    }
                }
            }
        }

        self.exactMap = exact
        self.delete1Buckets = buckets
    }

    /// Collect candidate entry indices reachable within Damerau-Levenshtein distance <= 1.
    func candidateIndices(forLowerQuery lower: String) -> [Int] {
        var ordered: [Int] = []
        ordered.reserveCapacity(32)
        var seen: Set<Int> = []

        @inline(__always)
        func addIndex(_ idx: Int) {
            if seen.insert(idx).inserted {
                ordered.append(idx)
            }
        }

        if let exactIdx = exactMap[lower] {
            addIndex(exactIdx)
        }
        if let directDelTargets = delete1Buckets[lower] {
            for idx in directDelTargets { addIndex(idx) }
        }

        let utf8 = Array(lower.utf8)
        var sub = [UInt8](repeating: 0, count: max(0, utf8.count - 1))
        for delPos in 0..<utf8.count {
            var outIdx = 0
            for k in 0..<utf8.count where k != delPos {
                sub[outIdx] = utf8[k]
                outIdx += 1
            }
            guard let delKey = String(bytes: sub, encoding: .utf8) else { continue }
            if let exactFromDel = exactMap[delKey] {
                addIndex(exactFromDel)
            }
            if let sharedDelTargets = delete1Buckets[delKey] {
                for idx in sharedDelTargets { addIndex(idx) }
            }
        }
        return ordered
    }
}

/// QWERTY keyboard spatial geometry & fuzzy typo error model for Xiaohe Shuangpin and English tokens.
public enum KeyboardGeometry {
    /// Minimum token length for fuzzy English correction (protects short 2-3 char Chinese syllables).
    public static let minEnglishFuzzyLength = 4
    /// Default physical Euclidean radius defining immediate QWERTY neighbor keys.
    public static let defaultAdjacentRadius = 1.32

    /// Staggered ANSI US QWERTY coordinates (`a`..`z`).
    public static let coordinates: [Character: KeyPosition] = [
        // Top row (y = 0.0)
        "q": KeyPosition(x: 0.00, y: 0.0),
        "w": KeyPosition(x: 1.00, y: 0.0),
        "e": KeyPosition(x: 2.00, y: 0.0),
        "r": KeyPosition(x: 3.00, y: 0.0),
        "t": KeyPosition(x: 4.00, y: 0.0),
        "y": KeyPosition(x: 5.00, y: 0.0),
        "u": KeyPosition(x: 6.00, y: 0.0),
        "i": KeyPosition(x: 7.00, y: 0.0),
        "o": KeyPosition(x: 8.00, y: 0.0),
        "p": KeyPosition(x: 9.00, y: 0.0),
        // Home row (y = 1.0, +0.25u stagger)
        "a": KeyPosition(x: 0.25, y: 1.0),
        "s": KeyPosition(x: 1.25, y: 1.0),
        "d": KeyPosition(x: 2.25, y: 1.0),
        "f": KeyPosition(x: 3.25, y: 1.0),
        "g": KeyPosition(x: 4.25, y: 1.0),
        "h": KeyPosition(x: 5.25, y: 1.0),
        "j": KeyPosition(x: 6.25, y: 1.0),
        "k": KeyPosition(x: 7.25, y: 1.0),
        "l": KeyPosition(x: 8.25, y: 1.0),
        // Bottom row (y = 2.0, +0.75u stagger)
        "z": KeyPosition(x: 0.75, y: 2.0),
        "x": KeyPosition(x: 1.75, y: 2.0),
        "c": KeyPosition(x: 2.75, y: 2.0),
        "v": KeyPosition(x: 3.75, y: 2.0),
        "b": KeyPosition(x: 4.75, y: 2.0),
        "n": KeyPosition(x: 5.75, y: 2.0),
        "m": KeyPosition(x: 6.75, y: 2.0),
    ]

    /// Precomputed O(1) adjacent-key table sorted by ascending Euclidean distance.
    private static let precomputedAdjacentTable: [Character: [(key: Character, distance: Double)]] = {
        var table: [Character: [(key: Character, distance: Double)]] = [:]
        table.reserveCapacity(coordinates.count)
        for (k1, p1) in coordinates {
            var neighbors: [(key: Character, distance: Double)] = []
            for (k2, p2) in coordinates where k1 != k2 {
                let d = p1.distance(to: p2)
                if d <= defaultAdjacentRadius {
                    neighbors.append((k2, d))
                }
            }
            neighbors.sort {
                if abs($0.distance - $1.distance) > 1e-9 {
                    return $0.distance < $1.distance
                }
                return $0.key < $1.key
            }
            table[k1] = neighbors
        }
        return table
    }()

    /// Return lowercase character if `ch` is an ASCII letter `a`..`z`, otherwise `nil`.
    private static func normalizedLetter(_ ch: Character) -> Character? {
        guard ch.isASCII, ch.isLetter else { return nil }
        return Character(ch.lowercased())
    }

    /// Euclidean distance between two QWERTY keys (case-insensitive), or `nil` if non-letter.
    public static func distance(from a: Character, to b: Character) -> Double? {
        guard let la = normalizedLetter(a),
              let lb = normalizedLetter(b),
              let pa = coordinates[la],
              let pb = coordinates[lb] else {
            return nil
        }
        return pa.distance(to: pb)
    }

    /// Immediate QWERTY neighbors of `key`, sorted by ascending physical distance.
    public static func adjacentKeys(
        of key: Character,
        maxDistance: Double = defaultAdjacentRadius
    ) -> [(key: Character, distance: Double)] {
        guard let lower = normalizedLetter(key) else { return [] }
        if abs(maxDistance - defaultAdjacentRadius) < 1e-9 {
            return precomputedAdjacentTable[lower] ?? []
        }
        guard let origin = coordinates[lower] else { return [] }
        return coordinates
            .compactMap { candidate, pos -> (key: Character, distance: Double)? in
                guard candidate != lower else { return nil }
                let d = origin.distance(to: pos)
                return d <= maxDistance ? (candidate, d) : nil
            }
            .sorted {
                if abs($0.distance - $1.distance) > 1e-9 {
                    return $0.distance < $1.distance
                }
                return $0.key < $1.key
            }
    }

    /// Whether two keys lie within `maxDistance` on the QWERTY layout.
    public static func isAdjacent(
        _ a: Character,
        _ b: Character,
        maxDistance: Double = defaultAdjacentRadius
    ) -> Bool {
        guard let d = distance(from: a, to: b) else { return false }
        return d > 0 && d <= maxDistance
    }

    /// Gaussian spatial substitution log-cost (`<= 0.0`).
    /// Returns `0.0` when keys match; for mismatches combines a constant slip prior with `-d^2 / (2 * sigma^2)`.
    public static func substitutionPenalty(
        typed: Character,
        intended: Character,
        sigma: Double = 0.72,
        baseSlipCost: Double = -2.2,
        maxPenalty: Double = -12.0
    ) -> Double {
        guard let lt = normalizedLetter(typed), let li = normalizedLetter(intended) else {
            return typed == intended ? 0.0 : maxPenalty
        }
        if lt == li { return 0.0 }
        guard let d = distance(from: lt, to: li), sigma > 0 else {
            return maxPenalty
        }
        let gaussianTerm = -(d * d) / (2.0 * sigma * sigma)
        return max(maxPenalty, baseSlipCost + gaussianTerm)
    }

    /// Generate bounded single-key adjacent substitutions for a 2-character Shuangpin code.
    /// Only returns valid syllables accepted by `scheme`, sorted from least negative penalty first.
    public static func fuzzyShuangpinSubstitutions(
        for code: String,
        scheme: ShuangpinScheme,
        maxNeighborsPerPosition: Int = 4,
        maxResults: Int = 8
    ) -> [(code: String, penalty: Double)] {
        let lower = code.lowercased()
        let chars = Array(lower)
        guard chars.count == 2,
              chars.allSatisfy({ $0.isASCII && $0.isLowercase }),
              maxNeighborsPerPosition > 0,
              maxResults > 0 else {
            return []
        }

        var results: [(code: String, penalty: Double)] = []
        var seen: Set<String> = [lower]

        // Mutate initial (index 0) and final (index 1) independently with 1 adjacent slip.
        for pos in 0..<2 {
            let typedChar = chars[pos]
            let neighbors = adjacentKeys(of: typedChar).prefix(maxNeighborsPerPosition)
            for neighbor in neighbors {
                var mutated = chars
                mutated[pos] = neighbor.key
                let candidateCode = String(mutated)
                guard scheme.decodeCode(candidateCode) != nil,
                      seen.insert(candidateCode).inserted else {
                    continue
                }
                let penalty = substitutionPenalty(typed: typedChar, intended: neighbor.key)
                results.append((code: candidateCode, penalty: penalty))
            }
        }

        results.sort {
            if abs($0.penalty - $1.penalty) > 1e-9 {
                return $0.penalty > $1.penalty
            }
            return $0.code < $1.code
        }
        if results.count > maxResults {
            results.removeLast(results.count - maxResults)
        }
        return results
    }

    /// Detect adjacent character transpositions on 2-char or 4-char Xiaohe Shuangpin spans
    /// (e.g., `keiy` -> `keyi` `可以`, `eh` -> `he`).
    /// - Parameters:
    ///   - span: Lowercase 2-char or 4-char ASCII Shuangpin slice.
    ///   - scheme: Active Shuangpin scheme used to validate resulting syllable pairs.
    ///   - hasExactPhraseMatch: Caller guardrail indicating `span` already matches an exact multi-char lexicon phrase;
    ///     when `true` on a 4-char span, no transpositions are emitted so valid exact words are never hijacked.
    ///   - allowExactTwoCharCode: If `false` (default), 2-char spans that are already valid Xiaohe codes are not transposed.
    public static func fuzzyShuangpinTranspositions(
        for span: String,
        scheme: ShuangpinScheme,
        hasExactPhraseMatch: Bool = false,
        allowExactTwoCharCode: Bool = false
    ) -> [(code: String, penalty: Double)] {
        let chars = Array(span)
        guard chars.count == 2 || chars.count == 4,
              chars.allSatisfy({ $0.isASCII && $0.isLowercase }) else {
            return []
        }

        if chars.count == 2 {
            if !allowExactTwoCharCode && scheme.decodeCode(span) != nil {
                return []
            }
            guard chars[0] != chars[1] else { return [] }
            let swapped = String([chars[1], chars[0]])
            guard scheme.decodeCode(swapped) != nil else { return [] }
            return [(code: swapped, penalty: -4.2)]
        }

        // 4-char Xiaohe span guardrail: never hijack an exact valid 4-char Chinese phrase.
        if hasExactPhraseMatch {
            return []
        }

        var results: [(code: String, penalty: Double)] = []
        var seen: Set<String> = [span]
        for swapIdx in 0..<(chars.count - 1) {
            if chars[swapIdx] == chars[swapIdx + 1] { continue }
            var swapped = chars
            swapped.swapAt(swapIdx, swapIdx + 1)
            let p1 = String(swapped[0..<2])
            let p2 = String(swapped[2..<4])
            guard scheme.decodeCode(p1) != nil, scheme.decodeCode(p2) != nil else {
                continue
            }
            let candidate = String(swapped)
            guard seen.insert(candidate).inserted else { continue }
            // Cross-syllable swap (index 1<->2) is slightly less likely than intra-syllable swap (0<->1 or 2<->3).
            let penalty = (swapIdx == 1) ? -5.1 : -4.6
            results.append((code: candidate, penalty: penalty))
        }
        return results
    }

    /// Generate all unique single adjacent character transpositions of an ASCII token.
    public static func adjacentTranspositions(
        of token: String,
        penalty: Double = -3.4
    ) -> [(text: String, swappedIndex: Int, penalty: Double)] {
        let chars = Array(token)
        guard chars.count >= 2 else { return [] }
        var out: [(text: String, swappedIndex: Int, penalty: Double)] = []
        var seen: Set<String> = [token]
        for idx in 0..<(chars.count - 1) {
            if chars[idx] == chars[idx + 1] { continue }
            var mutated = chars
            mutated.swapAt(idx, idx + 1)
            let s = String(mutated)
            if seen.insert(s).inserted {
                out.append((text: s, swappedIndex: idx, penalty: penalty))
            }
        }
        return out
    }

    /// Classify a pair `(typed, intended)` if it has Damerau-Levenshtein distance <= 1, else `nil`.
    public static func classifySingleEdit(
        typed: String,
        intended: String
    ) -> (kind: FuzzyEditKind, penalty: Double)? {
        let a = Array(typed.lowercased())
        let b = Array(intended.lowercased())
        let n = a.count
        let m = b.count
        if abs(n - m) > 1 { return nil }

        if n == m {
            var i = 0
            while i < n && a[i] == b[i] { i += 1 }
            if i == n { return (.exact, 0.0) }

            // Adjacent transposition: a[i] == b[i+1], a[i+1] == b[i], rest identical
            if i + 1 < n && a[i] == b[i + 1] && a[i + 1] == b[i] {
                var k = i + 2
                while k < n && a[k] == b[k] { k += 1 }
                if k == n {
                    return (.transposition, -3.4)
                }
            }

            // Single substitution: rest identical after i
            var k = i + 1
            while k < n && a[k] == b[k] { k += 1 }
            if k == n {
                let spatial = substitutionPenalty(typed: a[i], intended: b[i])
                return (.substitution, spatial)
            }
            return nil
        }

        if n + 1 == m {
            // 1 deletion in `typed` relative to `intended` (e.g. `claud` -> `claude`)
            var i = 0
            while i < n && a[i] == b[i] { i += 1 }
            var k = i
            while k < n && a[k] == b[k + 1] { k += 1 }
            if k == n {
                // Omitting the trailing character is slightly more common than an interior omission.
                let penalty = (i == n) ? -3.6 : -4.1
                return (.deletion, penalty)
            }
            return nil
        }

        // n == m + 1: 1 insertion in `typed` relative to `intended` (e.g. `claudee` -> `claude`)
        var i = 0
        while i < m && a[i] == b[i] { i += 1 }
        var k = i
        while k < m && a[k + 1] == b[k] { k += 1 }
        if k == m {
            let extra = a[i]
            let prevMatchesOrAdjacent = i > 0 && (a[i - 1] == extra || isAdjacent(a[i - 1], extra))
            let nextMatchesOrAdjacent = (i + 1 < n) && (a[i + 1] == extra || isAdjacent(a[i + 1], extra))
            let penalty = (prevMatchesOrAdjacent || nextMatchesOrAdjacent) ? -3.2 : -4.2
            return (.insertion, penalty)
        }
        return nil
    }

    /// Optimal String Alignment (restricted Damerau-Levenshtein) edit distance.
    /// If `maxDistance` is provided, exits early returning `maxDistance + 1` when exceeded.
    public static func damerauLevenshteinDistance(
        _ lhs: String,
        _ rhs: String,
        maxDistance: Int? = nil
    ) -> Int {
        let a = Array(lhs.lowercased())
        let b = Array(rhs.lowercased())
        let n = a.count
        let m = b.count
        if let maxD = maxDistance, abs(n - m) > maxD {
            return maxD + 1
        }
        if n == 0 { return m }
        if m == 0 { return n }

        if maxDistance == 1 {
            if let hit = classifySingleEdit(typed: lhs, intended: rhs) {
                return hit.kind == .exact ? 0 : 1
            }
            return 2
        }

        var prevPrev = Array(repeating: 0, count: m + 1)
        var prev = Array(0...m)
        var curr = Array(repeating: 0, count: m + 1)

        for i in 1...n {
            curr[0] = i
            var rowMin = curr[0]
            for j in 1...m {
                let cost = (a[i - 1] == b[j - 1]) ? 0 : 1
                var best = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    best = min(best, prevPrev[j - 2] + 1)
                }
                curr[j] = best
                if best < rowMin { rowMin = best }
            }
            if let maxD = maxDistance, rowMin > maxD {
                return maxD + 1
            }
            swap(&prevPrev, &prev)
            swap(&prev, &curr)
        }
        return prev[m]
    }

    /// Sub-millisecond English fuzzy matcher using a pre-built `EnglishFuzzyIndex`
    /// (Damerau-Levenshtein edit distance <= 1, strict length >= 4).
    public static func fuzzyEnglishMatches(
        for query: String,
        in index: EnglishFuzzyIndex,
        maxEditDistance: Int = 1,
        includeExact: Bool = false,
        limit: Int = 5
    ) -> [FuzzyEnglishMatch] {
        guard maxEditDistance >= 1,
              limit > 0,
              query.count >= minEnglishFuzzyLength,
              query.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) else {
            return []
        }

        let lower = query.lowercased()
        let queryBytes = Array(lower.utf8)
        let candidateIndices = index.candidateIndices(forLowerQuery: lower)
        var matches: [FuzzyEnglishMatch] = []
        matches.reserveCapacity(min(candidateIndices.count, limit * 2))

        for idx in candidateIndices {
            let entry = index.entries[idx]
            guard let edit = classifySingleEditASCII(typed: queryBytes, intended: entry.lowerBytes) else {
                continue
            }
            let dist = (edit.kind == .exact) ? 0 : 1
            if dist == 0 && !includeExact { continue }
            matches.append(
                FuzzyEnglishMatch(
                    canonical: entry.canonical,
                    editDistance: dist,
                    editKind: edit.kind,
                    penalty: edit.penalty,
                    weight: entry.weight,
                    isProperNoun: entry.isProperNoun
                )
            )
        }

        return rankFuzzyEnglishMatches(matches, limit: limit)
    }

    /// Zero-Character-decoding ASCII fast path for `fuzzyEnglishMatches` over pre-lowercased UTF-8 bytes.
    private static func classifySingleEditASCII(
        typed a: [UInt8],
        intended b: [UInt8]
    ) -> (kind: FuzzyEditKind, penalty: Double)? {
        let n = a.count
        let m = b.count
        if abs(n - m) > 1 { return nil }

        if n == m {
            var i = 0
            while i < n && a[i] == b[i] { i += 1 }
            if i == n { return (.exact, 0.0) }

            if i + 1 < n && a[i] == b[i + 1] && a[i + 1] == b[i] {
                var k = i + 2
                while k < n && a[k] == b[k] { k += 1 }
                if k == n {
                    return (.transposition, -3.4)
                }
            }

            var k = i + 1
            while k < n && a[k] == b[k] { k += 1 }
            if k == n {
                let spatial = substitutionPenalty(
                    typed: Character(UnicodeScalar(a[i])),
                    intended: Character(UnicodeScalar(b[i]))
                )
                return (.substitution, spatial)
            }
            return nil
        }

        if n + 1 == m {
            var i = 0
            while i < n && a[i] == b[i] { i += 1 }
            var k = i
            while k < n && a[k] == b[k + 1] { k += 1 }
            if k == n {
                let penalty = (i == n) ? -3.6 : -4.1
                return (.deletion, penalty)
            }
            return nil
        }

        var i = 0
        while i < m && a[i] == b[i] { i += 1 }
        var k = i
        while k < m && a[k + 1] == b[k] { k += 1 }
        if k == m {
            let extra = Character(UnicodeScalar(a[i]))
            let prevMatchesOrAdjacent = i > 0 && {
                let prev = Character(UnicodeScalar(a[i - 1]))
                return prev == extra || isAdjacent(prev, extra)
            }()
            let nextMatchesOrAdjacent = (i + 1 < n) && {
                let next = Character(UnicodeScalar(a[i + 1]))
                return next == extra || isAdjacent(next, extra)
            }()
            let penalty = (prevMatchesOrAdjacent || nextMatchesOrAdjacent) ? -3.2 : -4.2
            return (.insertion, penalty)
        }
        return nil
    }

    /// English fuzzy matcher over a plain word list using length + boundary-character bucketing
    /// (Damerau-Levenshtein edit distance <= 1, strict length >= 4).
    public static func fuzzyEnglishMatches(
        for query: String,
        in words: [String],
        maxEditDistance: Int = 1,
        includeExact: Bool = false,
        limit: Int = 5
    ) -> [FuzzyEnglishMatch] {
        guard maxEditDistance >= 0,
              limit > 0,
              query.count >= minEnglishFuzzyLength,
              query.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_" || $0 == ".") }) else {
            return []
        }

        let lower = query.lowercased()
        let qFirst = lower.first
        let qLast = lower.last
        let qLen = lower.count
        let clampedMaxDist = min(maxEditDistance, 2)

        var seenLower: Set<String> = []
        var matches: [FuzzyEnglishMatch] = []

        for word in words {
            let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count >= minEnglishFuzzyLength,
                  abs(trimmed.count - qLen) <= clampedMaxDist else {
                continue
            }
            let candLower = trimmed.lowercased()
            // Prefix/suffix bucketing filter for distance == 1: at least one boundary char must match.
            if clampedMaxDist == 1 && candLower.first != qFirst && candLower.last != qLast {
                continue
            }
            guard seenLower.insert(candLower).inserted else { continue }

            if let edit = classifySingleEdit(typed: lower, intended: candLower) {
                let dist = (edit.kind == .exact) ? 0 : 1
                if dist == 0 && !includeExact { continue }
                matches.append(
                    FuzzyEnglishMatch(
                        canonical: trimmed,
                        editDistance: dist,
                        editKind: edit.kind,
                        penalty: edit.penalty,
                        weight: 5_000.0,
                        isProperNoun: trimmed.contains(where: \.isUppercase)
                    )
                )
            } else if clampedMaxDist >= 2 && qLen >= 6 {
                let dist = damerauLevenshteinDistance(lower, candLower, maxDistance: clampedMaxDist)
                if dist <= clampedMaxDist && (dist > 0 || includeExact) {
                    matches.append(
                        FuzzyEnglishMatch(
                            canonical: trimmed,
                            editDistance: dist,
                            editKind: .substitution,
                            penalty: -4.2 * Double(dist),
                            weight: 5_000.0,
                            isProperNoun: trimmed.contains(where: \.isUppercase)
                        )
                    )
                }
            }
        }

        return rankFuzzyEnglishMatches(matches, limit: limit)
    }

    private static func rankFuzzyEnglishMatches(
        _ matches: [FuzzyEnglishMatch],
        limit: Int
    ) -> [FuzzyEnglishMatch] {
        let sorted = matches.sorted { lhs, rhs in
            if lhs.editDistance != rhs.editDistance {
                return lhs.editDistance < rhs.editDistance
            }
            let lhsScore = (log(max(lhs.weight, 1.0) + 1.0) - LexiconEntry.logNorm) + lhs.penalty
            let rhsScore = (log(max(rhs.weight, 1.0) + 1.0) - LexiconEntry.logNorm) + rhs.penalty
            if abs(lhsScore - rhsScore) > 1e-9 {
                return lhsScore > rhsScore
            }
            return lhs.canonical < rhs.canonical
        }
        return Array(sorted.prefix(limit))
    }
}
