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

    /// 88-byte (`11 x UInt64` = 704 bits, covering `26 * 26 = 676` pairs) L1-resident bitmap
    /// for O(1) zero-allocation ASCII Shuangpin byte-pair validation.
    public let validPairBitmap: (UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64)
    /// 26-bit bitmask of valid ASCII lowercase initial prefixes (`'a'...'z'`).
    public let validInitialMask: UInt32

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

        var w0: UInt64 = 0, w1: UInt64 = 0, w2: UInt64 = 0, w3: UInt64 = 0
        var w4: UInt64 = 0, w5: UInt64 = 0, w6: UInt64 = 0, w7: UInt64 = 0
        var w8: UInt64 = 0, w9: UInt64 = 0, w10: UInt64 = 0
        for code in c2s.keys {
            let utf8 = Array(code.lowercased().utf8)
            guard utf8.count == 2,
                  utf8[0] >= 97, utf8[0] <= 122,
                  utf8[1] >= 97, utf8[1] <= 122 else { continue }
            let bitIdx = Int(utf8[0] - 97) * 26 + Int(utf8[1] - 97)
            let wordIdx = bitIdx >> 6
            let mask: UInt64 = 1 &<< UInt64(bitIdx & 63)
            switch wordIdx {
            case 0: w0 |= mask
            case 1: w1 |= mask
            case 2: w2 |= mask
            case 3: w3 |= mask
            case 4: w4 |= mask
            case 5: w5 |= mask
            case 6: w6 |= mask
            case 7: w7 |= mask
            case 8: w8 |= mask
            case 9: w9 |= mask
            default: w10 |= mask
            }
        }
        self.validPairBitmap = (w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10)

        var initMask: UInt32 = (1 << UInt32(97 - 97)) | (1 << UInt32(101 - 97)) | (1 << UInt32(111 - 97)) // a, e, o
        for key in initials.keys {
            let utf8 = Array(key.lowercased().utf8)
            if utf8.count == 1, utf8[0] >= 97, utf8[0] <= 122 {
                initMask |= (1 << UInt32(utf8[0] - 97))
            }
        }
        self.validInitialMask = initMask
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

    /// O(1) zero-allocation check for an exact lowercase ASCII pair `'a'...'z'`.
    @inline(__always)
    public func isValidExactLowerPair(_ b0: UInt8, _ b1: UInt8) -> Bool {
        let c0 = Int(b0) &- 97
        let c1 = Int(b1) &- 97
        guard c0 >= 0 && c0 < 26 && c1 >= 0 && c1 < 26 else { return false }
        return testPairBit(c0 * 26 + c1)
    }

    /// O(1) zero-allocation case-insensitive ASCII pair check (`'A'...'Z'` or `'a'...'z'`).
    @inline(__always)
    public func isValidPairASCII(_ b0: UInt8, _ b1: UInt8) -> Bool {
        let c0 = Int(b0 | 0x20) &- 97
        let c1 = Int(b1 | 0x20) &- 97
        guard c0 >= 0 && c0 < 26 && c1 >= 0 && c1 < 26 else { return false }
        return testPairBit(c0 * 26 + c1)
    }

    /// O(1) zero-allocation check whether an ASCII lowercase byte can start a valid syllable.
    @inline(__always)
    public func isValidInitialByte(_ b: UInt8) -> Bool {
        let idx = Int(b) &- 97
        guard idx >= 0 && idx < 26 else { return false }
        return (validInitialMask & (1 &<< UInt32(idx))) != 0
    }

    @inline(__always)
    private func testPairBit(_ bitIdx: Int) -> Bool {
        let mask: UInt64 = 1 &<< UInt64(bitIdx & 63)
        switch bitIdx >> 6 {
        case 0: return (validPairBitmap.0 & mask) != 0
        case 1: return (validPairBitmap.1 & mask) != 0
        case 2: return (validPairBitmap.2 & mask) != 0
        case 3: return (validPairBitmap.3 & mask) != 0
        case 4: return (validPairBitmap.4 & mask) != 0
        case 5: return (validPairBitmap.5 & mask) != 0
        case 6: return (validPairBitmap.6 & mask) != 0
        case 7: return (validPairBitmap.7 & mask) != 0
        case 8: return (validPairBitmap.8 & mask) != 0
        case 9: return (validPairBitmap.9 & mask) != 0
        default: return (validPairBitmap.10 & mask) != 0
        }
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
