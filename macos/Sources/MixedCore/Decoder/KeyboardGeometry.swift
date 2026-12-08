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
}
