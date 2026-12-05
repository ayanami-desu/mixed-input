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

public enum AppLanguagePrior: Sendable, Equatable {
    case balanced
    case englishHeavy   // Terminals, IDEs, code editors
    case chineseHeavy   // IM / social chat apps
}

public struct TypingContext: Sendable, Equatable {
    public let precedingText: String
    public let frontmostBundleID: String?
    public let appPrior: AppLanguagePrior
    public let isSecureField: Bool
    /// Collision-prone 2–4 char lowercase tokens recently seen in workspace (clipboard/session/window title).
    /// Used ONLY as a weak disambiguation feature in `PostLatticeDisambiguator`, never as an unconditional lexicon boost.
    public let workspaceTier2Tokens: Set<String>

    public init(
        precedingText: String = "",
        frontmostBundleID: String? = nil,
        appPrior: AppLanguagePrior = .balanced,
        isSecureField: Bool = false,
        workspaceTier2Tokens: Set<String> = []
    ) {
        self.precedingText = precedingText
        self.frontmostBundleID = frontmostBundleID
        self.appPrior = appPrior
        self.isSecureField = isSecureField
        self.workspaceTier2Tokens = workspaceTier2Tokens
    }

    public func withWorkspaceTier2(_ tokens: Set<String>) -> TypingContext {
        TypingContext(
            precedingText: precedingText,
            frontmostBundleID: frontmostBundleID,
            appPrior: appPrior,
            isSecureField: isSecureField,
            workspaceTier2Tokens: tokens
        )
    }

    public func appendingPrecedingText(_ suffix: String) -> TypingContext {
        guard !suffix.isEmpty else { return self }
        return TypingContext(
            precedingText: String((precedingText + suffix).suffix(64)),
            frontmostBundleID: frontmostBundleID,
            appPrior: appPrior,
            isSecureField: isSecureField,
            workspaceTier2Tokens: workspaceTier2Tokens
        )
    }
}

/// Deep ContextProvider:
/// 1. Guards against password/secure fields.
/// 2. Tries IMK client `attributedSubstring` (supplied via closure).
/// 3. Falls back to macOS Accessibility API (`AXUIElement`) when permitted.
/// 4. Falls back to local session committed-text ring buffer (max 64 chars).
public final class ContextProvider: @unchecked Sendable {
    private let maxLength: Int
    private let lock = NSLock()
    private var sessionBuffer: String = ""

    private static let englishHeavyBundles: Set<String> = [
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "com.microsoft.VSCode",
        "com.todesktop.230313mzl4w4u92", // Cursor
        "com.apple.dt.Xcode",
        "com.jetbrains.intellij",
        "com.jetbrains.pycharm",
    ]

    private static let chineseHeavyBundles: Set<String> = [
        "com.tencent.xinWeChat",
        "com.tencent.qq",
        "com.alibaba.DingTalkMac",
        "com.electron.lark",
    ]

    public init(maxLength: Int = 64) {
        self.maxLength = maxLength
    }

    public func appendCommittedText(_ text: String) {
        lock.lock()
        defer { lock.unlock() }
        sessionBuffer.append(text)
        if sessionBuffer.count > maxLength {
            sessionBuffer = String(sessionBuffer.suffix(maxLength))
        }
    }

    public func clearSessionBuffer() {
        lock.lock()
        defer { lock.unlock() }
        sessionBuffer.removeAll(keepingCapacity: true)
    }

    public func captureContext(imkPrecedingReader: (() -> String?)? = nil) -> TypingContext {
        if isSecureInputActive() {
            return TypingContext(precedingText: "", frontmostBundleID: frontmostBundleIdentifier(), appPrior: .englishHeavy, isSecureField: true)
        }

        let bundleID = frontmostBundleIdentifier()
        let prior = Self.classifyAppPrior(bundleID: bundleID)

        // Level 1: IMK attributedSubstring
        if let imkText = imkPrecedingReader?(), !imkText.isEmpty {
            return TypingContext(
                precedingText: String(imkText.suffix(maxLength)),
                frontmostBundleID: bundleID,
                appPrior: prior,
                isSecureField: false
            )
        }

        // Level 2: Accessibility API (requires user-granted Accessibility permission)
        if let axText = readPrecedingTextViaAccessibility(), !axText.isEmpty {
            return TypingContext(
                precedingText: String(axText.suffix(maxLength)),
                frontmostBundleID: bundleID,
                appPrior: prior,
                isSecureField: false
            )
        }

        // Level 3: Local session ring buffer fallback
        lock.lock()
        let fallback = sessionBuffer
        lock.unlock()
        return TypingContext(
            precedingText: fallback,
            frontmostBundleID: bundleID,
            appPrior: prior,
            isSecureField: false
        )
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

    private func isSecureInputActive() -> Bool {
        #if canImport(Carbon)
        if IsSecureEventInputEnabled() {
            return true
        }
        #endif
        #if canImport(ApplicationServices)
        guard AXIsProcessTrusted() else { return false }
        let systemWide = AXUIElementCreateSystemWide()
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let focused = focusedRef else {
            return false
        }
        var roleRef: CFTypeRef?
        let axElement = focused as! AXUIElement
        if AXUIElementCopyAttributeValue(axElement, kAXRoleAttribute as CFString, &roleRef) == .success,
           let role = roleRef as? String,
           role == "AXSecureTextField" {
            return true
        }
        #endif
        return false
    }

    private func readPrecedingTextViaAccessibility() -> String? {
        #if canImport(ApplicationServices)
        guard AXIsProcessTrusted() else { return nil }
        let systemWide = AXUIElementCreateSystemWide()
        var focusedRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(systemWide, kAXFocusedUIElementAttribute as CFString, &focusedRef) == .success,
              let focused = focusedRef else {
            return nil
        }
        let element = focused as! AXUIElement

        var valueRef: CFTypeRef?
        var rangeRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, kAXValueAttribute as CFString, &valueRef) == .success,
              let fullText = valueRef as? String,
              AXUIElementCopyAttributeValue(element, kAXSelectedTextRangeAttribute as CFString, &rangeRef) == .success,
              let rangeVal = rangeRef else {
            return nil
        }

        var cfRange = CFRange(location: 0, length: 0)
        guard AXValueGetValue(rangeVal as! AXValue, .cfRange, &cfRange) else {
            return nil
        }
        let utf16 = fullText.utf16
        let endOffset = min(max(0, cfRange.location), utf16.count)
        let startOffset = max(0, endOffset - maxLength)
        guard let startIdx = utf16.index(utf16.startIndex, offsetBy: startOffset, limitedBy: utf16.endIndex),
              let endIdx = utf16.index(utf16.startIndex, offsetBy: endOffset, limitedBy: utf16.endIndex) else {
            return nil
        }
        return String(utf16[startIdx..<endIdx])
        #else
        return nil
        #endif
    }
}
