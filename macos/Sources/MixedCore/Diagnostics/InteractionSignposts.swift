import Foundation
import os

/// Zero-overhead `os_signpost` instrumentation correlating a single keystroke across
/// `MixedInputApp` (IMK shell) and `MixedInputEngine.xpc` (out-of-process engine).
///
/// Attach Xcode Instruments ("Logging" / "os_signpost") to subsystem `io.mixedinput.ime`
/// category `interaction` to inspect real per-frame latency breakdowns in Chrome, VS Code, WeChat, etc.
public enum InteractionSignposts {
    public static let subsystem = "io.mixedinput.ime"
    public static let category = "interaction"

    public static let signposter = OSSignposter(subsystem: subsystem, category: category)

    public enum Name {
        public static let echoLatency: StaticString = "EchoLatency"
        public static let candidatePaintLatency: StaticString = "CandidatePaintLatency"
        public static let barrierWait: StaticString = "BarrierWait"
    }

    public static func begin(
        _ name: StaticString,
        generation: UInt64,
        sequence: UInt64
    ) -> OSSignpostIntervalState {
        let id = signposter.makeSignpostID()
        return signposter.beginInterval(name, id: id, "gen=\(generation, privacy: .public) seq=\(sequence, privacy: .public)")
    }

    public static func end(
        _ name: StaticString,
        _ state: OSSignpostIntervalState,
        detail: String = ""
    ) {
        if detail.isEmpty {
            signposter.endInterval(name, state)
        } else {
            signposter.endInterval(name, state, "\(detail, privacy: .public)")
        }
    }

    public static func emitEvent(_ name: StaticString, detail: String) {
        signposter.emitEvent(name, "\(detail, privacy: .public)")
    }
}
