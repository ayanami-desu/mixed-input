import Foundation
import Carbon

// Registers an InputMethodKit bundle with Text Input Sources without requiring a logout.
// Usage: swift scripts/register_input_method.swift "/path/to/MixedInput.app"

func stringProperty(_ source: TISInputSource, _ key: CFString) -> String? {
    guard let pointer = TISGetInputSourceProperty(source, key) else { return nil }
    let value = Unmanaged<CFTypeRef>.fromOpaque(pointer).takeUnretainedValue()
    guard CFGetTypeID(value) == CFStringGetTypeID() else { return nil }
    return value as? String
}

func boolProperty(_ source: TISInputSource, _ key: CFString) -> Bool? {
    guard let pointer = TISGetInputSourceProperty(source, key) else { return nil }
    let value = Unmanaged<CFTypeRef>.fromOpaque(pointer).takeUnretainedValue()
    guard CFGetTypeID(value) == CFBooleanGetTypeID() else { return nil }
    return CFBooleanGetValue((value as! CFBoolean))
}

/// Prevents a macOS 26/27 HIToolbox bug where having the same third-party input method in BOTH
/// `com.apple.inputsources.AppleEnabledThirdPartyInputSources` AND `com.apple.HIToolbox.AppleEnabledInputSources`
/// causes `TISCreateInputSourceList` to append a duplicate mode entry on every filtered query
/// (resulting in 10+ duplicate rows in System Settings).
func pruneDuplicateHIToolboxEntries(bundleID: String) {
    let thirdPartyDomain = "com.apple.inputsources" as CFString
    let hitoolboxDomain = "com.apple.HIToolbox" as CFString
    let thirdPartyKey = "AppleEnabledThirdPartyInputSources" as CFString
    let enabledKey = "AppleEnabledInputSources" as CFString

    guard let thirdParty = CFPreferencesCopyAppValue(thirdPartyKey, thirdPartyDomain) as? [[String: Any]] else {
        return
    }
    let hasThirdPartyEntry = thirdParty.contains { ($0["Bundle ID"] as? String) == bundleID }
    guard hasThirdPartyEntry else { return }

    guard let hitoolboxEnabled = CFPreferencesCopyAppValue(enabledKey, hitoolboxDomain) as? [[String: Any]] else {
        return
    }
    let filtered = hitoolboxEnabled.filter { ($0["Bundle ID"] as? String) != bundleID }
    if filtered.count < hitoolboxEnabled.count {
        CFPreferencesSetAppValue(enabledKey, filtered as CFArray, hitoolboxDomain)
        CFPreferencesAppSynchronize(hitoolboxDomain)
        print("已清理 com.apple.HIToolbox 中与 AppleEnabledThirdPartyInputSources 重复的条目 (\(hitoolboxEnabled.count - filtered.count) 条)")
    }
}

func allInputSources() -> [TISInputSource] {
    guard let list = TISCreateInputSourceList(nil, true)?.takeRetainedValue() else { return [] }
    return (list as NSArray).map { $0 as! TISInputSource }
}

let defaultPath = NSString(string: "~/Library/Input Methods/MixedInput.app").expandingTildeInPath
let args = CommandLine.arguments.dropFirst()
let forceRegister = args.contains("--force")
let bundlePath = args.first(where: { !$0.hasPrefix("--") }) ?? defaultPath
let expandedPath = NSString(string: bundlePath).expandingTildeInPath

guard FileManager.default.fileExists(atPath: expandedPath) else {
    fputs("未找到输入法应用: \(expandedPath)\n", stderr)
    exit(2)
}

guard let bundle = Bundle(path: expandedPath), let bundleID = bundle.bundleIdentifier else {
    fputs("无法读取应用 Bundle ID: \(expandedPath)\n", stderr)
    exit(2)
}

pruneDuplicateHIToolboxEntries(bundleID: bundleID)

let existing = allInputSources().filter { stringProperty($0, kTISPropertyBundleID) == bundleID }
let alreadyEnabled = existing.contains { source in
    stringProperty(source, kTISPropertyInputSourceType) == (kTISTypeKeyboardInputMode as String)
        && boolProperty(source, kTISPropertyInputSourceIsEnabled) == true
}
if !forceRegister && alreadyEnabled {
    print("输入法已注册并启用，跳过重复注册: \(bundleID)")
    exit(0)
}

let status = TISRegisterInputSource(URL(fileURLWithPath: expandedPath) as CFURL)
guard status == noErr else {
    fputs("TISRegisterInputSource 失败 (OSStatus \(status))\n", stderr)
    exit(1)
}

var modeIDs: [String] = []
for _ in 0..<10 {
    let matching = allInputSources().filter { stringProperty($0, kTISPropertyBundleID) == bundleID }
    if !matching.isEmpty {
        // Enable parent keyboard input method first, then all child input modes.
        let sorted = matching.sorted { lhs, rhs in
            let lType = stringProperty(lhs, kTISPropertyInputSourceType) ?? ""
            let rType = stringProperty(rhs, kTISPropertyInputSourceType) ?? ""
            return lType < rType
        }
        for source in sorted {
            if boolProperty(source, kTISPropertyInputSourceIsEnableCapable) == true {
                _ = TISEnableInputSource(source)
            }
            if let id = stringProperty(source, kTISPropertyInputSourceID) {
                modeIDs.append(id)
            }
        }
        // Select the single Chinese/Mixed mode (`xiaohe`) so it activates immediately.
        if let primaryMode = sorted.first(where: {
            stringProperty($0, kTISPropertyInputSourceType) == (kTISTypeKeyboardInputMode as String)
                && boolProperty($0, kTISPropertyInputSourceIsSelectCapable) == true
        }) {
            _ = TISSelectInputSource(primaryMode)
        }
        break
    }
    Thread.sleep(forTimeInterval: 0.2)
}

guard !modeIDs.isEmpty else {
    fputs("系统尚未列出 \(bundleID) 的输入模式，请重试或注销后重新登录。\n", stderr)
    exit(1)
}

print("已注册输入法: \(bundleID)")
for id in modeIDs.sorted() {
    print("  - \(id)")
}
