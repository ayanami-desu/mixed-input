import Foundation

/// Configurable Shuangpin scheme loaded from `config/shuangpin/xiaohe.json`.
public struct ShuangpinScheme: Sendable, Codable {
    public let name: String
    public let displayName: String
    public let version: Int
    public let initials: [String: String]
    public let finals: [String: [String]]
    public let zeroInitials: [String: String]
    public let validSyllables: Set<String>

    public let codeToSyllable: [String: String]
    public let syllableToCode: [String: String]

    private enum CodingKeys: String, CodingKey {
        case name
        case displayName = "display_name"
        case version
        case initials
        case finals
        case zeroInitials = "zero_initials"
        case validSyllables = "valid_syllables"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.name = try container.decode(String.self, forKey: .name)
        self.displayName = try container.decode(String.self, forKey: .displayName)
        self.version = try container.decode(Int.self, forKey: .version)
        self.initials = try container.decode([String: String].self, forKey: .initials)
        self.finals = try container.decode([String: [String]].self, forKey: .finals)
        self.zeroInitials = try container.decode([String: String].self, forKey: .zeroInitials)
        let sylList = try container.decode([String].self, forKey: .validSyllables)
        self.validSyllables = Set(sylList)

        var c2s: [String: String] = [:]
        var s2c: [String: String] = [:]

        for (code, syl) in zeroInitials where validSyllables.contains(syl) {
            c2s[code] = syl
            s2c[syl] = code
        }

        for (initKey, initVal) in initials {
            for (finKey, finCandidates) in finals {
                let code = initKey + finKey
                if c2s[code] != nil { continue }
                for finVal in finCandidates {
                    let candidate = initVal + finVal
                    if validSyllables.contains(candidate) {
                        c2s[code] = candidate
                        if s2c[candidate] == nil {
                            s2c[candidate] = code
                        }
                        break
                    }
                }
            }
        }

        self.codeToSyllable = c2s
        self.syllableToCode = s2c
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(name, forKey: .name)
        try container.encode(displayName, forKey: .displayName)
        try container.encode(version, forKey: .version)
        try container.encode(initials, forKey: .initials)
        try container.encode(finals, forKey: .finals)
        try container.encode(zeroInitials, forKey: .zeroInitials)
        try container.encode(Array(validSyllables).sorted(), forKey: .validSyllables)
    }

    public static func load(from url: URL) throws -> ShuangpinScheme {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ShuangpinScheme.self, from: data)
    }

    /// Decode a 2-character Shuangpin key pair into a Full Pinyin syllable.
    public func decodeCode(_ code: String) -> String? {
        codeToSyllable[code.lowercased()]
    }

    /// Encode a Full Pinyin syllable into a 2-character Shuangpin key pair.
    public func encodeSyllable(_ syllable: String) -> String? {
        let normalized = syllable.lowercased()
            .replacingOccurrences(of: "ü", with: "v")
            .replacingOccurrences(of: "u:", with: "v")
        return syllableToCode[normalized]
    }

    /// Check whether a single trailing character can start a valid syllable (for live typing prefixes).
    public func isValidInitialPrefix(_ char: Character) -> Bool {
        let k = String(char).lowercased()
        return initials[k] != nil || k == "a" || k == "e" || k == "o"
    }
}
