import Foundation

/// User-configurable preferences persisted via `UserDefaults` (shared across IMK menu & runtime).
public final class SettingsStore: @unchecked Sendable {
    public static let shared = SettingsStore()

    private let defaults: UserDefaults
    private let lock = NSLock()

    private enum Keys {
        static let enablePanguSpacing = "mixedinput.enablePanguSpacing"
        static let enableSmartAutoSpace = "mixedinput.enableSmartAutoSpace"
        static let enableContextPunctuation = "mixedinput.enableContextPunctuation"
        static let enableShiftToggleEnglish = "mixedinput.enableShiftToggleEnglish"
        static let enableFuzzyTyping = "mixedinput.enableFuzzyTyping"
        static let enablePunctuationTapFlip = "mixedinput.enablePunctuationTapFlip"
        static let enableGhostPreview = "mixedinput.enableGhostPreview"
        static let enableFrictionLogging = "mixedinput.enableFrictionLogging"
    }

    public init(suiteName: String? = "io.mixedinput.preferences") {
        self.defaults = suiteName.flatMap { UserDefaults(suiteName: $0) } ?? .standard
        defaults.register(defaults: [
            Keys.enablePanguSpacing: true,
            Keys.enableSmartAutoSpace: true,
            Keys.enableContextPunctuation: true,
            Keys.enableShiftToggleEnglish: true,
            Keys.enableFuzzyTyping: true,
            Keys.enablePunctuationTapFlip: true,
            Keys.enableGhostPreview: true,
            Keys.enableFrictionLogging: false,
        ])
    }

    public var enablePanguSpacing: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enablePanguSpacing) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enablePanguSpacing) } }
    }

    public var enableSmartAutoSpace: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableSmartAutoSpace) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableSmartAutoSpace) } }
    }

    public var enableContextPunctuation: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableContextPunctuation) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableContextPunctuation) } }
    }

    public var enableShiftToggleEnglish: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableShiftToggleEnglish) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableShiftToggleEnglish) } }
    }

    public var enableFuzzyTyping: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableFuzzyTyping) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableFuzzyTyping) } }
    }

    public var enablePunctuationTapFlip: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enablePunctuationTapFlip) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enablePunctuationTapFlip) } }
    }

    /// Subtle inline ghost preview appended to preedit for English prefixes, fuzzy typos, and short completions.
    public var enableGhostPreview: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableGhostPreview) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableGhostPreview) } }
    }

    /// Opt-in local friction logging (default OFF) for collecting real disfluency/correction samples.
    public var enableFrictionLogging: Bool {
        get { lock.withLock { defaults.bool(forKey: Keys.enableFrictionLogging) } }
        set { lock.withLock { defaults.set(newValue, forKey: Keys.enableFrictionLogging) } }
    }

    public var formattingSettings: FormattingSettings {
        FormattingSettings(
            enablePanguSpacing: enablePanguSpacing,
            enableSmartAutoSpace: enableSmartAutoSpace,
            enableContextPunctuation: enableContextPunctuation
        )
    }

    public static var appSupportDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("MixedInput", isDirectory: true)
    }

    public static var lexiconDatabaseURL: URL {
        appSupportDirectory.appendingPathComponent("lexicon.sqlite")
    }

    /// Preferred compact Rime `.gram` binary language model path (word-level preferred, char-level fallback).
    public static var gramModelURL: URL? {
        let candidates = [
            "zh-hans-t-essay-bgw-compact.gram",
            "zh-hans-t-essay-bgc-compact.gram",
            "zh-hans-t-essay-bgw.gram",
        ]
        for name in candidates {
            let url = appSupportDirectory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: url.path) {
                return url
            }
        }
        return nil
    }

    /// Secondary character-level Rime `.gram` model used strictly as an intra-composition fallback
    /// when the primary word-level `.gram` misses. Returns `nil` if the primary model is already char-level.
    public static var charGramModelURL: URL? {
        guard let primary = gramModelURL,
              !primary.lastPathComponent.lowercased().contains("bgc") else {
            return nil
        }
        let url = appSupportDirectory.appendingPathComponent("zh-hans-t-essay-bgc-compact.gram")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    public static var userHotwordsURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/mixed-input/hotwords.yaml")
    }

    public static var workspaceSymbolsURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/mixed-input/workspace_symbols.txt")
    }

    public static var frictionLogURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".config/mixed-input/friction_log.jsonl")
    }

    public static var neuralLMModelURL: URL? {
        let url = appSupportDirectory.appendingPathComponent("models/neural_lm.mlmodelc")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    public static var neuralLMTokenizerURL: URL? {
        let url = appSupportDirectory.appendingPathComponent("models/neural_lm_tokenizer.json")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }
}
