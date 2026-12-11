import Foundation
#if canImport(AppKit)
import AppKit
#endif
#if canImport(ApplicationServices)
import ApplicationServices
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
    /// Collision-prone 2–4 char lowercase tokens recently seen in workspace (clipboard/session/window title).
    /// Withheld from unconditional dictionary injection so short code tokens never hijack Chinese.
    public let workspaceCollidingTokens: Set<String>

    public init(
        precedingText: String = "",
        frontmostBundleID: String? = nil,
        appPrior: AppLanguagePrior = .balanced,
        isSecureField: Bool = false,
        workspaceCollidingTokens: Set<String> = []
    ) {
        self.precedingText = precedingText
        self.frontmostBundleID = frontmostBundleID
        self.appPrior = appPrior
        self.isSecureField = isSecureField
        self.workspaceCollidingTokens = workspaceCollidingTokens
    }

    public func withWorkspaceColliding(_ tokens: Set<String>) -> TypingContext {
        TypingContext(
            precedingText: precedingText,
            frontmostBundleID: frontmostBundleID,
            appPrior: appPrior,
            isSecureField: isSecureField,
            workspaceCollidingTokens: tokens
        )
    }

    public func appendingPrecedingText(_ suffix: String) -> TypingContext {
        guard !suffix.isEmpty else { return self }
        return TypingContext(
            precedingText: String((precedingText + suffix).suffix(64)),
            frontmostBundleID: frontmostBundleID,
            appPrior: appPrior,
            isSecureField: isSecureField,
            workspaceCollidingTokens: workspaceCollidingTokens
        )
    }
}

/// Deep ContextProvider:
/// 1. Guards against password/secure fields.
/// 2. Tries IMK client `attributedSubstring` (supplied via closure; empty string means cursor is explicitly at start of field).
/// 3. Falls back to macOS Accessibility API (`AXUIElement`) when permitted.
/// 4. Falls back to local session committed-text ring buffer (max 64 chars) with backspace tracking,
///    app-switch invalidation, newline reset, and idle expiration so deleted/stale text never pollutes new sentences.
public final class ContextProvider: @unchecked Sendable {
    private let maxLength: Int
    private let sessionTimeoutSeconds: TimeInterval
    private let nowProvider: @Sendable () -> TimeInterval
    private let lock = NSLock()
    private var sessionBuffer: String = ""
    private var lastUpdateTime: TimeInterval = 0
    private var lastBundleID: String?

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
        maxLength: Int = 64,
        sessionTimeoutSeconds: TimeInterval = 15.0,
        nowProvider: @escaping @Sendable () -> TimeInterval = { Date().timeIntervalSinceReferenceDate }
    ) {
        self.maxLength = maxLength
        self.sessionTimeoutSeconds = max(1.0, sessionTimeoutSeconds)
        self.nowProvider = nowProvider
    }

    public func appendCommittedText(_ text: String, bundleID: String? = nil) {
        let now = nowProvider()
        let activeBundle = bundleID ?? frontmostBundleIdentifier()
        lock.lock()
        defer { lock.unlock() }
        if let activeBundle, let prev = lastBundleID, activeBundle != prev {
            sessionBuffer.removeAll(keepingCapacity: true)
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
        lastUpdateTime = now
    }

    /// Synchronize local fallback buffer when the user presses Backspace outside an active composition.
    public func deleteLastCharacters(_ count: Int = 1) {
        guard count > 0 else { return }
        let now = nowProvider()
        lock.lock()
        defer { lock.unlock() }
        if count >= sessionBuffer.count {
            sessionBuffer.removeAll(keepingCapacity: true)
        } else {
            sessionBuffer.removeLast(count)
        }
        lastUpdateTime = now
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

        // Level 1: IMK attributedSubstring (avoids cross-process Accessibility IPC when the host app cooperates).
        // Distinguish `nil` (host does not expose range) from `""` (cursor explicitly at position 0 of empty field).
        if let imkText = imkPrecedingReader?() {
            let normalized = Self.normalizePrecedingLine(imkText, maxLength: maxLength)
            if normalized.isEmpty {
                clearSessionBuffer()
            }
            return TypingContext(
                precedingText: normalized,
                frontmostBundleID: bundleID,
                appPrior: prior,
                isSecureField: false
            )
        }

        // Level 2: Accessibility API — single focused-element IPC for both secure-field guard and bounded range read.
        let axProbe = probeAccessibilityContext()
        if axProbe.isSecureField {
            clearSessionBuffer()
            return TypingContext(precedingText: "", frontmostBundleID: bundleID, appPrior: .englishHeavy, isSecureField: true)
        }
        if let axText = axProbe.precedingText {
            let normalized = Self.normalizePrecedingLine(axText, maxLength: maxLength)
            if normalized.isEmpty {
                clearSessionBuffer()
            }
            return TypingContext(
                precedingText: normalized,
                frontmostBundleID: bundleID,
                appPrior: prior,
                isSecureField: false
            )
        }

        // Level 3: Local session ring buffer fallback (auto-expires on app switch or idle timeout)
        let now = nowProvider()
        lock.lock()
        if let bundleID, let prev = lastBundleID, bundleID != prev {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
        if lastUpdateTime > 0 && (now - lastUpdateTime) > sessionTimeoutSeconds {
            sessionBuffer.removeAll(keepingCapacity: true)
            lastUpdateTime = 0
        }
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
    public static func normalizePrecedingLine(_ text: String, maxLength: Int = 64) -> String {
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

    private func frontmostBundleIdentifier() -> String? {
        #if canImport(AppKit)
        return NSWorkspace.shared.frontmostApplication?.bundleIdentifier
        #else
        return nil
        #endif
    }

    private func probeAccessibilityContext() -> (isSecureField: Bool, precedingText: String?) {
        #if canImport(ApplicationServices)
        guard AXIsProcessTrusted() else { return (false, nil) }
        let systemWide = AXUIElementCreateSystemWide()
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let focused = focusedRef else {
            return (false, nil)
        }
        let element = focused as! AXUIElement

        var roleRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXRoleAttribute as CFString, &roleRef) == .success,
           let role = roleRef as? String,
           role == "AXSecureTextField" {
            return (true, nil)
        }

        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let rangeVal = rangeRef else {
            return (false, nil)
        }

        var cfRange = CFRange(location: 0, length: 0)
        guard AXValueGetValue(rangeVal as! AXValue, .cfRange, &cfRange) else {
            return (false, nil)
        }
        if cfRange.location == 0 {
            return (false, "")
        }

        // Fast bounded read: request ONLY the trailing `maxLength` characters via parameterized AX range
        // instead of copying an entire editor/browser document over Mach IPC via `kAXValueAttribute`.
        let startLoc = max(0, cfRange.location - maxLength)
        var sliceRange = CFRange(location: startLoc, length: cfRange.location - startLoc)
        if let axRangeParam = AXValueCreate(.cfRange, &sliceRange) {
            var sliceRef: CFTypeRef?
            if AXUIElementCopyParameterizedAttributeValue(
                element,
                kAXStringForRangeParameterizedAttribute as CFString,
                axRangeParam,
                &sliceRef
            ) == .success, let sliceStr = sliceRef as? String, !sliceStr.isEmpty {
                return (false, sliceStr)
            }
        }

        // Safe fallback: only read `kAXValueAttribute` for compact fields (<= 4096 chars) so huge docs never stall typing.
        var numCharsRef: CFTypeRef?
        if AXUIElementCopyAttributeValue(element, kAXNumberOfCharactersAttribute as CFString, &numCharsRef) == .success,
           let numChars = numCharsRef as? Int,
           numChars > 4096 {
            return (false, nil)
        }

        var valueRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let fullText = valueRef as? String else {
            return (false, nil)
        }
        let utf16 = fullText.utf16
        let endOffset = min(max(0, cfRange.location), utf16.count)
        let startOffset = max(0, endOffset - maxLength)
        guard let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset, limitedBy: utf16.endIndex),
              let endIdx = utf16.index(utf16.startIndex, offsetBy: endOffset, limitedBy: utf16.endIndex) else {
            return (false, nil)
        }
        return (false, String(utf16[startIdx..<endIdx]))
        #else
        return (false, nil)
        #endif
    }
}
