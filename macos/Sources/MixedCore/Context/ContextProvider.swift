import Foundation
#if canImport(AppKit)
import AppKit
#endif
#if canImport(Carbon)
import Carbon
#endif

public enum AppLanguagePrior: String, Sendable, Equatable, Codable {
    case balanced
    case englishHeavy   // Terminals, IDEs, code editors
    case chineseHeavy   // IM / social chat apps
}

public struct TypingContext: Sendable, Equatable, Codable {
    public let precedingText: String
    public let frontmostBundleID: String?
    public let appPrior: AppLanguagePrior
    public let isSecureField: Bool

    public init(
        precedingText: String = "",
        frontmostBundleID: String? = nil,
        appPrior: AppLanguagePrior = .balanced,
        isSecureField: Bool = false
    ) {
        self.precedingText = precedingText
        self.frontmostBundleID = frontmostBundleID
        self.appPrior = appPrior
        self.isSecureField = isSecureField
    }

    public func appendingPrecedingText(_ suffix: String) -> TypingContext {
        guard !suffix.isEmpty else { return self }
        return TypingContext(
            precedingText: String((precedingText + suffix).suffix(ContextProvider.defaultMaxPrecedingLength)),
            frontmostBundleID: frontmostBundleID,
            appPrior: appPrior,
            isSecureField: isSecureField
        )
    }
}

/// Zero-permission ContextProvider:
/// 1. Guards against password/secure fields via Carbon `IsSecureEventInputEnabled()`.
/// 2. Tries IMK client `attributedSubstring` (supplied via closure; empty string means cursor is explicitly at start of field).
/// 3. Falls back to local session committed-text ring buffer (default `defaultMaxPrecedingLength` chars) with backspace tracking,
///    app-switch invalidation, newline reset, and idle expiration so deleted/stale text never pollutes new sentences.
public final class ContextProvider: @unchecked Sendable {
    /// Default rolling preceding-text window (chars) matching rescorer Prefix KV-Cache capacity (`CAP=64` tokens ≈ 100–120 CJK chars).
    public static let defaultMaxPrecedingLength = 192

    private let maxLength: Int
    private let sessionTimeoutSeconds: TimeInterval
    private let nowProvider: @Sendable () -> TimeInterval
    private let lock = NSLock()
    private var sessionBuffer: String = ""
    private var lastUpdateTime: TimeInterval = 0
    private var lastBundleID: String?
    private var cachedFrontmostBundleID: String?
    private var hasCachedFrontmostBundleID: Bool = false

    private static let englishHeavyBundles: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "dev.zed.Zed",
        "org.alacritty",
        "io.alacritty",
        "net.kovidgoyal.kitty",
        "com.github.wez.wezterm",
        "com.microsoft.VSCode",
        "com.todesktop.230313mzl4w4u92", // Cursor
        "com.exafunction.windsurf",
        "com.sublimetext.4",
        "com.neovide.neovide",
        "com.apple.dt.Xcode",
        "com.jetbrains.intellij",
        "com.jetbrains.pycharm",
        "com.jetbrains.goland",
        "com.jetbrains.WebStorm",
        "com.jetbrains.CLion",
        "com.jetbrains.rider",
    ]

    private static let chineseHeavyBundles: Set<String> = [
        "com.tencent.xinWeChat",
        "com.tencent.qq",
        "com.alibaba.DingTalkMac",
        "com.electron.lark",
    ]

    public init(
        maxLength: Int = ContextProvider.defaultMaxPrecedingLength,
        sessionTimeoutSeconds: TimeInterval = 15.0,
        nowProvider: @escaping @Sendable () -> TimeInterval = { Date().timeIntervalSinceReferenceDate }
    ) {
        self.maxLength = maxLength
        self.sessionTimeoutSeconds = max(1.0, sessionTimeoutSeconds)
        self.nowProvider = nowProvider
    }

    private func expireSessionBufferIfNeededLocked(now: TimeInterval) {
        if lastUpdateTime > 0 && (now - lastUpdateTime) > sessionTimeoutSeconds {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
    }

    public func appendCommittedText(_ text: String, bundleID: String? = nil) {
        #if canImport(Carbon)
        if IsSecureEventInputEnabled() {
            return
        }
        #endif
        let now = nowProvider()
        let activeBundle = bundleID ?? frontmostBundleIdentifier()
        lock.lock()
        defer { lock.unlock() }
        expireSessionBufferIfNeededLocked(now: now)
        if let activeBundle, let prev = lastBundleID, activeBundle != prev {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
        lastBundleID = activeBundle ?? lastBundleID
        if text.contains("\n") || text.contains("\r") {
            let tail = Self.normalizePrecedingLine(text, maxLength: maxLength)
            sessionBuffer = tail
        } else {
            sessionBuffer.append(text)
            if sessionBuffer.count > maxLength {
                sessionBuffer = String(sessionBuffer.suffix(maxLength))
            }
        }
        lastUpdateTime = sessionBuffer.isEmpty ? 0 : now
    }

    /// Synchronize local fallback buffer when the user presses Backspace outside an active composition.
    public func deleteLastCharacters(_ count: Int = 1) {
        guard count > 0 else { return }
        let now = nowProvider()
        lock.lock()
        defer { lock.unlock() }
        expireSessionBufferIfNeededLocked(now: now)
        guard !sessionBuffer.isEmpty else {
            lastUpdateTime = 0
            return
        }
        if count >= sessionBuffer.count {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        } else {
            sessionBuffer.removeLast(count)
            lastUpdateTime = now
        }
    }

    public func clearSessionBuffer() {
        lock.lock()
        defer { lock.unlock() }
        sessionBuffer.removeAll(keepingCapacity: true)
        lastUpdateTime = 0
    }

    public func captureContext(
        bundleIDOverride: String? = nil,
        imkPrecedingReader: (() -> String?)? = nil
    ) -> TypingContext {
        #if canImport(Carbon)
        if IsSecureEventInputEnabled() {
            clearSessionBuffer()
            return TypingContext(precedingText: "", frontmostBundleID: bundleIDOverride ?? frontmostBundleIdentifier(), appPrior: .englishHeavy, isSecureField: true)
        }
        #endif

        let bundleID = bundleIDOverride ?? frontmostBundleIdentifier()
        let prior = Self.classifyAppPrior(bundleID: bundleID)

        // Level 1: IMK attributedSubstring (zero-permission read when the host app cooperates).
        // Distinguish `nil` (host does not expose range) from `""` (cursor explicitly at position 0 of empty field).
        // Always synchronize the fallback buffer with authoritative IMK text so a later transient read failure
        // never resurrects stale pre-move text.
        if let imkText = imkPrecedingReader?() {
            let normalized = Self.normalizePrecedingLine(imkText, maxLength: maxLength)
            let now = nowProvider()
            lock.lock()
            sessionBuffer = normalized
            lastUpdateTime = normalized.isEmpty ? 0 : now
            lastBundleID = bundleID ?? lastBundleID
            lock.unlock()
            return TypingContext(
                precedingText: normalized,
                frontmostBundleID: bundleID,
                appPrior: prior,
                isSecureField: false
            )
        }

        // Level 2: Local session ring buffer fallback (auto-expires on app switch or idle timeout)
        let now = nowProvider()
        lock.lock()
        if let bundleID, let prev = lastBundleID, bundleID != prev {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
        expireSessionBufferIfNeededLocked(now: now)
        lastBundleID = bundleID ?? lastBundleID
        let fallback = sessionBuffer
        lock.unlock()
        return TypingContext(
            precedingText: fallback,
            frontmostBundleID: bundleID,
            appPrior: prior,
            isSecureField: false
        )
    }

    /// Keep only the active trailing line (after the last newline) bounded to `maxLength` characters.
    public static func normalizePrecedingLine(_ text: String, maxLength: Int = ContextProvider.defaultMaxPrecedingLength) -> String {
        guard !text.isEmpty else { return "" }
        if let lastNL = text.lastIndex(where: { $0 == "\n" || $0 == "\r" }) {
            let after = text.index(after: lastNL)
            return String(text[after...].suffix(maxLength))
        }
        return String(text.suffix(maxLength))
    }

    public static func classifyAppPrior(bundleID: String?) -> AppLanguagePrior {
        guard let bundleID else { return .balanced }
        if englishHeavyBundles.contains(bundleID) { return .englishHeavy }
        if chineseHeavyBundles.contains(bundleID) { return .chineseHeavy }
        return .balanced
    }

    public func setCachedFrontmostBundleID(_ bundleID: String?) {
        lock.lock()
        cachedFrontmostBundleID = bundleID
        hasCachedFrontmostBundleID = true
        if let bundleID, let prev = lastBundleID, bundleID != prev {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
        lock.unlock()
    }

    public func refreshFrontmostBundleID() {
        #if canImport(AppKit)
        let current = NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        setCachedFrontmostBundleID(current)
        #endif
    }

    private func frontmostBundleIdentifier() -> String? {
        lock.lock()
        if hasCachedFrontmostBundleID {
            let cached = cachedFrontmostBundleID
            lock.unlock()
            return cached
        }
        lock.unlock()
        #if canImport(AppKit)
        return NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        #else
        return nil
        #endif
    }
}
