import Foundation
#if canImport(os)
import os
#endif

/// Immutable value snapshot of all runtime user preferences so hot paths never touch `UserDefaults`.
public struct AppSettingsSnapshot: Sendable, Equatable {
    public var enablePanguSpacing: Bool
    public var enableSmartAutoSpace: Bool
    public var enableContextPunctuation: Bool
    public var enableShiftToggleEnglish: Bool
    public var enableFuzzyTyping: Bool
    public var enablePunctuationTapFlip: Bool
    public var enableGhostPreview: Bool
    public var enableFrictionLogging: Bool

    public init(
        enablePanguSpacing: Bool = true,
        enableSmartAutoSpace: Bool = true,
        enableContextPunctuation: Bool = true,
        enableShiftToggleEnglish: Bool = true,
        enableFuzzyTyping: Bool = true,
        enablePunctuationTapFlip: Bool = true,
        enableGhostPreview: Bool = true,
        enableFrictionLogging: Bool = false
    ) {
        self.enablePanguSpacing = enablePanguSpacing
        self.enableSmartAutoSpace = enableSmartAutoSpace
        self.enableContextPunctuation = enableContextPunctuation
        self.enableShiftToggleEnglish = enableShiftToggleEnglish
        self.enableFuzzyTyping = enableFuzzyTyping
        self.enablePunctuationTapFlip = enablePunctuationTapFlip
        self.enableGhostPreview = enableGhostPreview
        self.enableFrictionLogging = enableFrictionLogging
    }

    public var formattingSettings: FormattingSettings {
        FormattingSettings(
            enablePanguSpacing: enablePanguSpacing,
            enableSmartAutoSpace: enableSmartAutoSpace,
            enableContextPunctuation: enableContextPunctuation
        )
    }
}

/// User-configurable preferences persisted via `UserDefaults` and served from an atomic in-memory snapshot.
public final class SettingsStore: @unchecked Sendable {
    public static let shared = SettingsStore()

    private let defaults: UserDefaults
    #if canImport(os)
    private let stateLock: OSAllocatedUnfairLock<AppSettingsSnapshot>
    #else
    private let lock = NSLock()
    private var _snapshot: AppSettingsSnapshot
    #endif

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
        let resolvedDefaults = suiteName.flatMap { UserDefaults(suiteName: $0) } ?? .standard
        resolvedDefaults.register(defaults: [
            Keys.enablePanguSpacing: true,
            Keys.enableSmartAutoSpace: true,
            Keys.enableContextPunctuation: true,
            Keys.enableShiftToggleEnglish: true,
            Keys.enableFuzzyTyping: true,
            Keys.enablePunctuationTapFlip: true,
            Keys.enableGhostPreview: true,
            Keys.enableFrictionLogging: false,
        ])
        self.defaults = resolvedDefaults
        let initial = AppSettingsSnapshot(
            enablePanguSpacing: resolvedDefaults.bool(forKey: Keys.enablePanguSpacing),
            enableSmartAutoSpace: resolvedDefaults.bool(forKey: Keys.enableSmartAutoSpace),
            enableContextPunctuation: resolvedDefaults.bool(forKey: Keys.enableContextPunctuation),
            enableShiftToggleEnglish: resolvedDefaults.bool(forKey: Keys.enableShiftToggleEnglish),
            enableFuzzyTyping: resolvedDefaults.bool(forKey: Keys.enableFuzzyTyping),
            enablePunctuationTapFlip: resolvedDefaults.bool(forKey: Keys.enablePunctuationTapFlip),
            enableGhostPreview: resolvedDefaults.bool(forKey: Keys.enableGhostPreview),
            enableFrictionLogging: resolvedDefaults.bool(forKey: Keys.enableFrictionLogging)
        )
        #if canImport(os)
        self.stateLock = OSAllocatedUnfairLock(initialState: initial)
        #else
        self._snapshot = initial
        #endif
    }

    /// Lock-free-fast atomic copy of all settings (0 `UserDefaults` hits).
    public var snapshot: AppSettingsSnapshot {
        #if canImport(os)
        stateLock.withLock { $0 }
        #else
        lock.withLock { _snapshot }
        #endif
    }

    private func update(_ key: String, value: Bool, mutate: (inout AppSettingsSnapshot) -> Void) {
        defaults.set(value, forKey: key)
        #if canImport(os)
        stateLock.withLock { mutate(&$0) }
        #else
        lock.withLock { mutate(&_snapshot) }
        #endif
    }

    public var enablePanguSpacing: Bool {
        get { snapshot.enablePanguSpacing }
        set { update(Keys.enablePanguSpacing, value: newValue) { $0.enablePanguSpacing = newValue } }
    }

    public var enableSmartAutoSpace: Bool {
        get { snapshot.enableSmartAutoSpace }
        set { update(Keys.enableSmartAutoSpace, value: newValue) { $0.enableSmartAutoSpace = newValue } }
    }

    public var enableContextPunctuation: Bool {
        get { snapshot.enableContextPunctuation }
        set { update(Keys.enableContextPunctuation, value: newValue) { $0.enableContextPunctuation = newValue } }
    }

    public var enableShiftToggleEnglish: Bool {
        get { snapshot.enableShiftToggleEnglish }
        set { update(Keys.enableShiftToggleEnglish, value: newValue) { $0.enableShiftToggleEnglish = newValue } }
    }

    public var enableFuzzyTyping: Bool {
        get { snapshot.enableFuzzyTyping }
        set { update(Keys.enableFuzzyTyping, value: newValue) { $0.enableFuzzyTyping = newValue } }
    }

    public var enablePunctuationTapFlip: Bool {
        get { snapshot.enablePunctuationTapFlip }
        set { update(Keys.enablePunctuationTapFlip, value: newValue) { $0.enablePunctuationTapFlip = newValue } }
    }

    /// Subtle inline ghost preview appended to preedit for English prefixes, fuzzy typos, and short completions.
    public var enableGhostPreview: Bool {
        get { snapshot.enableGhostPreview }
        set { update(Keys.enableGhostPreview, value: newValue) { $0.enableGhostPreview = newValue } }
    }

    /// Opt-in local friction logging (default OFF) for collecting real disfluency/correction samples.
    public var enableFrictionLogging: Bool {
        get { snapshot.enableFrictionLogging }
        set { update(Keys.enableFrictionLogging, value: newValue) { $0.enableFrictionLogging = newValue } }
    }

    public var formattingSettings: FormattingSettings {
        snapshot.formattingSettings
    }

    public static var appSupportDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
            .appendingPathComponent("MixedInput", isDirectory: true)
    }

    public static var lexiconDatabaseURL: URL {
        appSupportDirectory.appendingPathComponent("lexicon.sqlite")
    }

    public static var lexiconBinaryURL: URL {
        appSupportDirectory.appendingPathComponent("lexicon.bin")
    }

    public static var userDatabaseURL: URL {
        appSupportDirectory.appendingPathComponent("user.sqlite")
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
