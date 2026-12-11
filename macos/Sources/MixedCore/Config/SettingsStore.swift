import Foundation
#if canImport(os)
import os
#endif

/// Immutable value snapshot of all runtime user preferences so hot paths never touch `UserDefaults`.
public struct AppSettingsSnapshot: Sendable, Equatable, Codable {
    public var enablePanguSpacing: Bool
    public var enableSmartAutoSpace: Bool
    public var enableContextPunctuation: Bool
    public var enableShiftToggleEnglish: Bool
    public var enableFuzzyTyping: Bool
    public var enablePunctuationTapFlip: Bool
    public var enableFrictionLogging: Bool

    public init(
        enablePanguSpacing: Bool = true,
        enableSmartAutoSpace: Bool = true,
        enableContextPunctuation: Bool = true,
        enableShiftToggleEnglish: Bool = true,
        enableFuzzyTyping: Bool = true,
        enablePunctuationTapFlip: Bool = true,
        enableFrictionLogging: Bool = false
    ) {
        self.enablePanguSpacing = enablePanguSpacing
        self.enableSmartAutoSpace = enableSmartAutoSpace
        self.enableContextPunctuation = enableContextPunctuation
        self.enableShiftToggleEnglish = enableShiftToggleEnglish
        self.enableFuzzyTyping = enableFuzzyTyping
        self.enablePunctuationTapFlip = enablePunctuationTapFlip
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

/// Minimal backing store abstraction for `SettingsStore` (`UserDefaults` in production, in-memory in tests).
public protocol SettingsBackingStore: AnyObject {
    func register(defaults registrationDictionary: [String: Any])
    func bool(forKey defaultName: String) -> Bool
    func set(_ value: Bool, forKey defaultName: String)
}

extension UserDefaults: SettingsBackingStore {}

/// Pure in-memory backing store for unit tests so tests never write plists into `~/Library/Preferences/`.
public final class InMemorySettingsBackingStore: SettingsBackingStore {
    private var defaults: [String: Bool] = [:]
    private var values: [String: Bool] = [:]

    public init() {}

    public func register(defaults registrationDictionary: [String: Any]) {
        for (key, value) in registrationDictionary {
            if let boolValue = value as? Bool {
                defaults[key] = boolValue
            }
        }
    }

    public func bool(forKey defaultName: String) -> Bool {
        values[defaultName] ?? defaults[defaultName] ?? false
    }

    public func set(_ value: Bool, forKey defaultName: String) {
        values[defaultName] = value
    }
}

/// User-configurable preferences persisted via `UserDefaults` and served from an atomic in-memory snapshot.
public final class SettingsStore: @unchecked Sendable {
    public static let shared = SettingsStore()

    private let defaults: any SettingsBackingStore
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
        static let enableFrictionLogging = "mixedinput.enableFrictionLogging"
    }

    public convenience init(suiteName: String? = "io.mixedinput.preferences") {
        let resolvedDefaults = suiteName.flatMap { UserDefaults(suiteName: $0) } ?? .standard
        self.init(backingStore: resolvedDefaults)
    }

    public init(backingStore: any SettingsBackingStore) {
        backingStore.register(defaults: [
            Keys.enablePanguSpacing: true,
            Keys.enableSmartAutoSpace: true,
            Keys.enableContextPunctuation: true,
            Keys.enableShiftToggleEnglish: true,
            Keys.enableFuzzyTyping: true,
            Keys.enablePunctuationTapFlip: true,
            Keys.enableFrictionLogging: false,
        ])
        self.defaults = backingStore
        let initial = AppSettingsSnapshot(
            enablePanguSpacing: backingStore.bool(forKey: Keys.enablePanguSpacing),
            enableSmartAutoSpace: backingStore.bool(forKey: Keys.enableSmartAutoSpace),
            enableContextPunctuation: backingStore.bool(forKey: Keys.enableContextPunctuation),
            enableShiftToggleEnglish: backingStore.bool(forKey: Keys.enableShiftToggleEnglish),
            enableFuzzyTyping: backingStore.bool(forKey: Keys.enableFuzzyTyping),
            enablePunctuationTapFlip: backingStore.bool(forKey: Keys.enablePunctuationTapFlip),
            enableFrictionLogging: backingStore.bool(forKey: Keys.enableFrictionLogging)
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

    /// Primary neural streaming IME model directory (`models/neural`).
    public static var neuralModelsDirectoryURL: URL {
        appSupportDirectory.appendingPathComponent("models/neural", isDirectory: true)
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
}
