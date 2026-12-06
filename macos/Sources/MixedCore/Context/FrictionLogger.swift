import Foundation

/// Friction event types recorded ONLY when the user explicitly opts in (`SettingsStore.enableFrictionLogging`)
/// and only at genuine correction / disfluency moments (never a full keylogger).
public enum FrictionEventType: String, Sendable, Codable {
    case nonTop1Select = "non_top1_select"
    case backspaceRetype = "backspace_retype"
    case forgetCandidate = "forget_candidate"
    case punctuationFlip = "punctuation_flip"
    case multiStepCompose = "multi_step_compose"
}

public struct FrictionEvent: Sendable, Codable {
    public let timestamp: Int64
    public let type: FrictionEventType
    public let appPrior: String
    public let rawCode: String
    public let topCandidates: [String]
    public let chosenText: String
    public let chosenRank: Int?
    public let wrongRawCode: String?
    public let wrongText: String?
    public let precedingTail: String

    enum CodingKeys: String, CodingKey {
        case timestamp
        case type
        case appPrior = "app_prior"
        case rawCode = "raw_code"
        case topCandidates = "top_candidates"
        case chosenText = "chosen_text"
        case chosenRank = "chosen_rank"
        case wrongRawCode = "wrong_raw_code"
        case wrongText = "wrong_text"
        case precedingTail = "preceding_tail"
    }
}

/// Privacy-first, opt-in local friction recorder writing JSONL asynchronously off the main input thread.
/// Automatically skips secure fields, sensitive apps (password managers / banking), secrets, emails,
/// and long numeric sequences (phone/card/ID numbers).
public final class FrictionLogger: @unchecked Sendable {
    private let logURL: URL
    private let queue = DispatchQueue(label: "io.mixedinput.friction-logger", qos: .background)

    private static let blockedBundlePrefixes: [String] = [
        "com.1password",
        "com.agilebits",
        "com.bitwarden",
        "com.apple.keychainaccess",
        "com.apple.Passwords",
        "com.keepassxc",
    ]

    public init(logURL: URL = SettingsStore.frictionLogURL) {
        self.logURL = logURL
    }

    public func log(
        type: FrictionEventType,
        context: TypingContext,
        rawCode: String,
        topCandidates: [String] = [],
        chosenText: String,
        chosenRank: Int? = nil,
        wrongRawCode: String? = nil,
        wrongText: String? = nil
    ) {
        guard !context.isSecureField else { return }
        if let bid = context.frontmostBundleID?.lowercased(),
           Self.blockedBundlePrefixes.contains(where: { bid.hasPrefix($0.lowercased()) }) {
            return
        }
        guard !Self.looksSensitive(rawCode),
              !Self.looksSensitive(chosenText),
              !(wrongText.map(Self.looksSensitive) ?? false) else {
            return
        }

        let safeTail = Self.sanitizeContextTail(context.precedingText, maxChars: 12)
        let event = FrictionEvent(
            timestamp: Int64(Date().timeIntervalSince1970),
            type: type,
            appPrior: AdaptiveUserMemory.scopeKey(for: context.appPrior),
            rawCode: rawCode,
            topCandidates: Array(topCandidates.prefix(5)),
            chosenText: chosenText,
            chosenRank: chosenRank,
            wrongRawCode: wrongRawCode,
            wrongText: wrongText,
            precedingTail: safeTail
        )

        let url = logURL
        queue.async {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.withoutEscapingSlashes]
            guard var data = try? encoder.encode(event) else { return }
            data.append(0x0A) // newline
            let dir = url.deletingLastPathComponent()
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            if FileManager.default.fileExists(atPath: url.path),
               let handle = try? FileHandle(forWritingTo: url) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: data)
            } else {
                try? data.write(to: url, options: .atomic)
            }
        }
    }

    private static func sanitizeContextTail(_ text: String, maxChars: Int) -> String {
        guard !text.isEmpty else { return "" }
        let tail = String(text.suffix(maxChars))
        if looksSensitive(tail) { return "" }
        return tail
    }

    private static func looksSensitive(_ text: String) -> Bool {
        guard !text.isEmpty else { return false }
        if text.contains("@") && text.contains(".") { return true }
        // Reject long digit runs (6+ consecutive digits: phone, OTP, card, ID)
        var consecutiveDigits = 0
        for ch in text {
            if ch.isASCII && ch.isNumber {
                consecutiveDigits += 1
                if consecutiveDigits >= 6 { return true }
            } else {
                consecutiveDigits = 0
            }
        }
        // Reject secret prefixes / hex hashes via WorkspaceIdentifierClassifier
        for part in text.split(whereSeparator: { $0.isWhitespace }) {
            if WorkspaceIdentifierClassifier.looksLikeSecretOrHash(String(part)) {
                return true
            }
        }
        return false
    }
}
