import Foundation

/// Collision-safety tier for dynamic workspace identifiers (clipboard, session history, project symbols).
/// Prevents short Xiaohe-colliding code tokens (e.g. `ui`, `ts`, `go`, `code`, `data`, `make`, `push`)
/// from hijacking everyday Chinese typing.
public enum WorkspaceTokenTier: String, Sendable, Equatable {
    /// Safe to boost directly in the lattice lexicon:
    /// - length >= 5, OR
    /// - contains explicit non-lowercase signals (uppercase, digit, `_`, `-`, `.`), OR
    /// - cannot be fully segmented into valid Xiaohe Shuangpin syllable pairs.
    case tier1Safe

    /// Short (2–4 lowercase ASCII letters, e.g. `ui`, `ts`, `go`, `db`, `api`, `log`, `code`, `http`).
    /// Prone to Xiaohe syllable/boundary collisions or overwriting canonical acronym casing (`API`/`HTTP`).
    /// Must NEVER unconditionally boost the lattice lexicon; reserved as a weak context feature
    /// for the post-lattice disambiguator.
    case tier2Colliding

    /// Too short (<2), too long (>48), contains non-identifier characters, or looks like a secret/token.
    case ignored
}

public enum WorkspaceIdentifierClassifier {
    public static func classify(_ rawToken: String, scheme: ShuangpinScheme) -> WorkspaceTokenTier {
        let token = rawToken.trimmingCharacters(in: .whitespacesAndNewlines)
        guard token.count >= 2, token.count <= 48 else { return .ignored }
        guard token.allSatisfy({ ch in
            ch.isASCII && (ch.isLetter || ch.isNumber || ch == "_" || ch == "-" || ch == ".")
        }) else {
            return .ignored
        }
        guard token.contains(where: \.isLetter) else { return .ignored }
        if looksLikeSecretOrHash(token) { return .ignored }

        // Any 2-letter pure-letter token (even uppercase like `UI`, `TS`, `Go`, `ID`, `OK`) is
        // looked up case-insensitively during Xiaohe Shuangpin typing, so it must stay in Tier-2
        // and never unconditionally boost the lattice lexicon.
        if token.count == 2 && token.allSatisfy(\.isLetter) {
            return .tier2Colliding
        }

        let hasExplicitTechSignal = token.contains(where: {
            $0.isUppercase || $0.isNumber || $0 == "_" || $0 == "-" || $0 == "."
        })
        if hasExplicitTechSignal || token.count >= 5 {
            return .tier1Safe
        }

        // All 2..4 lowercase ASCII tokens are collision-prone in Xiaohe Shuangpin
        // (direct syllables like `ui`/`ts`/`code`, cross-syllable boundaries like `db`/`pr`/`log`,
        // or lowercase duplicates of uppercase acronyms like `api`/`http`/`json`).
        if token.count <= 4 {
            return .tier2Colliding
        }
        return .tier1Safe
    }

    public static func isFullValidShuangpin(_ token: String, scheme: ShuangpinScheme) -> Bool {
        let chars = Array(token.lowercased())
        guard chars.count >= 2, chars.count % 2 == 0 else { return false }
        var idx = 0
        while idx < chars.count {
            let pair = String(chars[idx..<(idx + 2)])
            if scheme.decodeCode(pair) == nil {
                return false
            }
            idx += 2
        }
        return true
    }

    /// Reject common high-entropy secrets/hashes (hex hashes >= 16 chars, JWT-like or `sk-`/`ghp_` tokens).
    public static func looksLikeSecretOrHash(_ token: String) -> Bool {
        let lower = token.lowercased()
        if lower.hasPrefix("sk-") || lower.hasPrefix("ghp_") || lower.hasPrefix("gho_")
            || lower.hasPrefix("ghs_") || lower.hasPrefix("ghu_")
            || lower.hasPrefix("glpat-") || lower.hasPrefix("xoxb-") || lower.hasPrefix("xoxp-")
            || lower.hasPrefix("akia") || lower.hasPrefix("aiza")
            || (token.hasPrefix("eyJ") && token.count >= 20) {
            return true
        }
        if token.count >= 16 && token.allSatisfy({ ch in
            ch.isASCII && (ch.isNumber || ("a"..."f").contains(ch.lowercased()))
        }) {
            return true
        }
        return false
    }
}
