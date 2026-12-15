import Darwin
import Foundation
import MixedCore

/// Elevate the XPC service out of launchd/xpc_main's PRI=4T background E-core throttle
/// (`PRIO_DARWIN_BG` / adaptive background role) to `TASK_FOREGROUND_APPLICATION` (PRI=47T)
/// so real-time CoreML ANE + CPU decoding runs at full interactive speed (~7–9 ms vs ~27–41 ms).
///
/// Must also be called *after* `NSXPCListener.service().resume()` (`xpc_main()`), because
/// `xpc_main()` resets the process policy back to background on startup.
func ensureInteractiveProcessPriority() {
    if getpriority(PRIO_DARWIN_PROCESS, 0) != 0 {
        _ = setpriority(PRIO_DARWIN_PROCESS, 0, 0)
    }
    var currentRole = task_category_policy_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout<task_category_policy_data_t>.size / MemoryLayout<integer_t>.size
    )
    var getDefault: boolean_t = 0
    let getKR = withUnsafeMutablePointer(to: &currentRole) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { iptr in
            task_policy_get(mach_task_self_, task_policy_flavor_t(TASK_CATEGORY_POLICY), iptr, &count, &getDefault)
        }
    }
    if getKR != KERN_SUCCESS || currentRole.role != TASK_FOREGROUND_APPLICATION {
        var fg = task_category_policy_data_t(role: TASK_FOREGROUND_APPLICATION)
        _ = withUnsafeMutablePointer(to: &fg) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: 1) { iptr in
                task_policy_set(mach_task_self_, task_policy_flavor_t(TASK_CATEGORY_POLICY), iptr, 1)
            }
        }
    }
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
}

private let latencyCriticalActivity: NSObjectProtocol = {
    ensureInteractiveProcessPriority()
    return ProcessInfo.processInfo.beginActivity(
        options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
        reason: "Real-time IME neural decoding"
    )
}()

final class EngineXPCServiceHandler: NSObject, MixedInputEngineXPCProtocol, @unchecked Sendable {
    private let runtime = EngineRuntime.shared

    func ping(reply: @escaping @Sendable (Data) -> Void) {
        ensureInteractiveProcessPriority()
        let status = runtime.status()
        let data = (try? JSONEncoder().encode(status)) ?? Data()
        reply(data)
    }

    func handleKeyEvent(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        // Re-assert foreground task policy after xpc_main() initialization and run inline on the
        // NSXPCConnection delivery thread to preserve the client's Mach IPC importance voucher.
        ensureInteractiveProcessPriority()
        guard let req = try? JSONDecoder().decode(ShellKeyEvent.self, from: requestData) else {
            reply(Data())
            return
        }
        let resp = runtime.handleKeyEvent(req)
        let data = (try? JSONEncoder().encode(resp)) ?? Data()
        reply(data)
    }

    func awaitCandidates(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        ensureInteractiveProcessPriority()
        guard let req = try? JSONDecoder().decode(AwaitCandidatesRequest.self, from: requestData) else {
            reply(Data())
            return
        }
        runtime.awaitCandidatesAsync(req) { resp in
            let data = (try? JSONEncoder().encode(resp)) ?? Data()
            reply(data)
        }
    }

    func handleSessionCommand(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        ensureInteractiveProcessPriority()
        guard let req = try? JSONDecoder().decode(SessionCommandRequest.self, from: requestData) else {
            reply(Data())
            return
        }
        let resp = runtime.handleSessionCommand(req)
        let data = (try? JSONEncoder().encode(resp)) ?? Data()
        reply(data)
    }

    func notifySessionLifecycle(requestData: Data) {
        ensureInteractiveProcessPriority()
        guard let notif = try? JSONDecoder().decode(SessionLifecycleNotification.self, from: requestData) else { return }
        runtime.notifySessionLifecycle(notif)
    }

    func updateSettings(settingsData: Data) {
        guard let settings = try? JSONDecoder().decode(AppSettingsSnapshot.self, from: settingsData) else { return }
        runtime.updateSettings(settings)
    }

    func reloadEngine(reply: @escaping @Sendable (Data) -> Void) {
        let runtime = self.runtime
        DispatchQueue.global(qos: .userInitiated).async {
            let status = runtime.reloadEngineSync()
            let data = (try? JSONEncoder().encode(status)) ?? Data()
            reply(data)
        }
    }
}

final class EngineServiceDelegate: NSObject, NSXPCListenerDelegate {
    private let exportedHandler = EngineXPCServiceHandler()

    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
        newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
        newConnection.exportedObject = exportedHandler
        newConnection.resume()
        return true
    }
}

// Acquire latency-critical activity before spawning engine warmup so CoreML compilation and inference run unthrottled.
_ = latencyCriticalActivity

// Kick off asynchronous engine warmup immediately as soon as launchd spawns the XPC service.
_ = EngineRuntime.shared

let delegate = EngineServiceDelegate()
let listener = NSXPCListener.service()
listener.delegate = delegate
listener.resume()
