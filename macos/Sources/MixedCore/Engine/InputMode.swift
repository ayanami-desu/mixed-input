import Foundation

/// Semantic color role for the transient `中`/`英` mode indicator badge.
public enum ModeBadgeColorRole: String, Sendable, Equatable {
    case primaryLabel
}

/// Active input mode of MixedInput.
/// - `chineseMixed`: Default Xiaohe Shuangpin + English no-switch mixed mode.
/// - `english`: Direct pure-English pass-through mode (bypasses composition & full-width punctuation).
public enum InputMode: String, Sendable, Equatable, Codable, CaseIterable {
    case chineseMixed
    case english

    public var toggled: InputMode {
        self == .chineseMixed ? .english : .chineseMixed
    }

    public var shortBadgeText: String {
        self == .chineseMixed ? "中" : "英"
    }

    /// Both `中` and `英` share the exact same primary label color for visual consistency.
    public var badgeColorRole: ModeBadgeColorRole {
        .primaryLabel
    }
}

/// Pure, UI-independent state machine detecting clean Shift-key taps (Left Shift 56 / Right Shift 60)
/// for toggling Chinese/Mixed <-> English mode without false triggers on Shift+Key, Shift+Click,
/// or multi-modifier shortcuts (`Cmd+Shift`, `Ctrl+Shift`, `Opt+Shift`, `Fn+Shift`).
public struct ShiftTapDetector: Sendable, Equatable {
    public static let leftShiftKeyCode: UInt16 = 56
    public static let rightShiftKeyCode: UInt16 = 60

    public let maxTapDuration: TimeInterval

    private var isShiftDown: Bool = false
    private var isDirty: Bool = false
    private var shiftDownTimestamp: TimeInterval = 0

    public init(maxTapDuration: TimeInterval = 0.8) {
        self.maxTapDuration = maxTapDuration
    }

    public mutating func reset() {
        isShiftDown = false
        isDirty = false
        shiftDownTimestamp = 0
    }

    /// Call on every `.keyDown` event so `Shift+Letter`, `Shift+Digit`, `Shift+Space`, etc.
    /// never trigger a mode switch when Shift is later released.
    public mutating func recordKeyDown() {
        if isShiftDown {
            isDirty = true
        }
    }

    /// Call on `.flagsChanged` events. Returns `true` iff a clean Shift tap completed.
    public mutating func handleFlagsChanged(
        keyCode: UInt16,
        hasShift: Bool,
        hasOtherModifiers: Bool,
        timestamp: TimeInterval = 0
    ) -> Bool {
        let isShiftKey = (keyCode == Self.leftShiftKeyCode || keyCode == Self.rightShiftKeyCode)

        if hasShift {
            if hasOtherModifiers || !isShiftKey {
                isDirty = true
                return false
            }
            if !isShiftDown {
                isShiftDown = true
                isDirty = false
                shiftDownTimestamp = timestamp
            }
            return false
        }

        guard isShiftDown else { return false }
        let wasDirty = isDirty || hasOtherModifiers || !isShiftKey
        let downTime = shiftDownTimestamp
        reset()

        guard !wasDirty else { return false }
        if downTime > 0 && timestamp > 0 && (timestamp - downTime) > maxTapDuration {
            return false
        }
        return true
    }
}
