import Foundation

public enum MixedInputEngineXPC {
    public static let serviceName = "io.mixedinput.inputmethod.MixedInputEngine"
    public static let reloadNotificationName = "io.mixedinput.reloadEngine"
    public static let protocolVersion = 2
}

public struct EngineStatusResponse: Sendable, Codable, Equatable {
    public let pid: Int32
    public let protocolVersion: Int
    public let engineKind: String
    public let isReady: Bool

    public init(pid: Int32, protocolVersion: Int, engineKind: String, isReady: Bool) {
        self.pid = pid
        self.protocolVersion = protocolVersion
        self.engineKind = engineKind
        self.isReady = isReady
    }
}

/// XPC wire protocol between the ultra-thin `IMKServer` shell (`MixedInputApp`) and the isolated
/// out-of-process engine (`MixedInputEngine.xpc`).
/// Payloads are JSON-encoded `Data` so Swift value types stay strictly typed without ObjC
/// `NSSecureCoding` boilerplate while adding <0.05 ms serialization overhead.
@objc public protocol MixedInputEngineXPCProtocol {
    func ping(reply: @escaping (Data) -> Void)
    func handleKeyEvent(requestData: Data, reply: @escaping (Data) -> Void)
    func handleSessionCommand(requestData: Data, reply: @escaping (Data) -> Void)
    func notifySessionLifecycle(requestData: Data)
    func updateSettings(settingsData: Data)
    func reloadEngine(reply: @escaping (Data) -> Void)
}

#if os(macOS)
/// Fault-tolerant XPC client proxy for the ultra-thin `MixedInputApp` IMK shell.
///
/// Guarantees:
/// - Never crashes `MixedInputApp` if `MixedInputEngine.xpc` crashes or is hot-swapped.
/// - Automatically reconnects on `interruptionHandler` and re-syncs latest settings and input mode.
/// - Enforces strict reply timeouts so keystrokes never stall the foreground application.
public final class EngineXPCClient: @unchecked Sendable {
    private let serviceName: String
    private let requestTimeoutSeconds: TimeInterval
    private let coldStartTimeoutSeconds: TimeInterval

    private let lock = NSLock()
    private var connection: NSXPCConnection?
    private var hasCompletedHandshake: Bool = false
    private var latestSettings: AppSettingsSnapshot?
    private var latestInputMode: InputMode = .chineseMixed
    private var interruptionCallback: (@Sendable () -> Void)?

    private let backgroundQueue = DispatchQueue(label: "io.mixedinput.xpc.client", qos: .userInitiated)

    public init(
        serviceName: String = MixedInputEngineXPC.serviceName,
        requestTimeoutSeconds: TimeInterval = 0.25,
        coldStartTimeoutSeconds: TimeInterval = 2.5
    ) {
        self.serviceName = serviceName
        self.requestTimeoutSeconds = requestTimeoutSeconds
        self.coldStartTimeoutSeconds = coldStartTimeoutSeconds
    }

    deinit {
        lock.lock()
        let conn = connection
        connection = nil
        lock.unlock()
        conn?.invalidate()
    }

    /// Non-blocking warmup invoked from `applicationDidFinishLaunching` so `IMKServer` binds
    /// immediately while `launchd` spawns `MixedInputEngine.xpc` and loads CoreML models in parallel.
    public func warmUpAsync(settings: AppSettingsSnapshot) {
        lock.lock()
        latestSettings = settings
        lock.unlock()

        backgroundQueue.async { [weak self] in
            guard let self else { return }
            self.pushSettings(settings)
            _ = self.fetchStatus(timeout: 5.0)
        }
    }

    public func setInterruptionHandler(_ handler: @escaping @Sendable () -> Void) {
        lock.withLock {
            interruptionCallback = handler
        }
    }

    public func fetchStatus(timeout: TimeInterval = 1.0) -> EngineStatusResponse? {
        let conn = activeConnection()
        let box = ReplyBox<EngineStatusResponse>()
        let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
            self?.handleConnectionError()
            box.complete(nil)
        } as? MixedInputEngineXPCProtocol

        guard let proxy else { return nil }
        proxy.ping { [weak self] data in
            let parsed = try? JSONDecoder().decode(EngineStatusResponse.self, from: data)
            if parsed != nil {
                self?.markHandshakeComplete()
            }
            box.complete(parsed)
        }
        return box.wait(timeout: timeout)
    }

    public func reloadEngineAsync(completion: ((EngineStatusResponse?) -> Void)? = nil) {
        backgroundQueue.async { [weak self] in
            guard let self else {
                completion?(nil)
                return
            }
            let conn = self.activeConnection()
            let box = ReplyBox<EngineStatusResponse>()
            let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                self?.handleConnectionError()
                box.complete(nil)
            } as? MixedInputEngineXPCProtocol

            guard let proxy else {
                completion?(nil)
                return
            }
            proxy.reloadEngine { data in
                let parsed = try? JSONDecoder().decode(EngineStatusResponse.self, from: data)
                box.complete(parsed)
            }
            let status = box.wait(timeout: 15.0)
            completion?(status)
        }
    }

    public func updateSettings(_ settings: AppSettingsSnapshot) {
        lock.lock()
        latestSettings = settings
        lock.unlock()
        backgroundQueue.async { [weak self] in
            self?.pushSettings(settings)
        }
    }

    public func handleKeyEvent(_ event: ShellKeyEvent) -> ShellActionResponse? {
        guard let reqData = try? JSONEncoder().encode(event) else { return nil }
        let conn = activeConnection()
        let timeout: TimeInterval = lock.withLock {
            if event.kind == .flagsChanged {
                return hasCompletedHandshake ? 0.08 : 0.15
            }
            return hasCompletedHandshake ? requestTimeoutSeconds : coldStartTimeoutSeconds
        }

        let box = ReplyBox<ShellActionResponse>()
        let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
            self?.handleConnectionError()
            box.complete(nil)
        } as? MixedInputEngineXPCProtocol

        guard let proxy else { return nil }
        proxy.handleKeyEvent(requestData: reqData) { [weak self] data in
            if let resp = try? JSONDecoder().decode(ShellActionResponse.self, from: data) {
                self?.recordResponseHandshake(inputMode: resp.inputMode)
                box.complete(resp)
            } else {
                box.complete(nil)
            }
        }
        return box.wait(timeout: timeout)
    }

    public func handleSessionCommand(_ request: SessionCommandRequest) -> ShellActionResponse? {
        guard let reqData = try? JSONEncoder().encode(request) else { return nil }
        let conn = activeConnection()
        let timeout: TimeInterval = lock.withLock {
            hasCompletedHandshake ? requestTimeoutSeconds : coldStartTimeoutSeconds
        }

        let box = ReplyBox<ShellActionResponse>()
        let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
            self?.handleConnectionError()
            box.complete(nil)
        } as? MixedInputEngineXPCProtocol

        guard let proxy else { return nil }
        proxy.handleSessionCommand(requestData: reqData) { [weak self] data in
            if let resp = try? JSONDecoder().decode(ShellActionResponse.self, from: data) {
                self?.recordResponseHandshake(inputMode: resp.inputMode)
                box.complete(resp)
            } else {
                box.complete(nil)
            }
        }
        return box.wait(timeout: timeout)
    }

    public func notifySessionLifecycle(_ notification: SessionLifecycleNotification) {
        if case .syncInputMode(let mode) = notification.kind {
            lock.withLock { latestInputMode = mode }
        }
        sendEncodable(notification) { proxy, data in
            proxy.notifySessionLifecycle(requestData: data)
        }
    }

    // MARK: - Connection Lifecycle

    private func activeConnection() -> NSXPCConnection {
        lock.lock()
        if let existing = connection {
            lock.unlock()
            return existing
        }

        let conn = NSXPCConnection(serviceName: serviceName)
        conn.remoteObjectInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
        conn.interruptionHandler = { [weak self] in
            self?.handleConnectionInterrupted()
        }
        conn.invalidationHandler = { [weak self] in
            self?.handleConnectionInvalidated(conn)
        }
        conn.resume()
        connection = conn
        let settingsToSync = latestSettings
        lock.unlock()

        if let settingsToSync {
            backgroundQueue.async { [weak self] in
                self?.pushSettings(settingsToSync)
            }
        }
        return conn
    }

    private func handleConnectionInterrupted() {
        // The XPC service crashed or exited for hot-update. NSXPCConnection stays valid and launchd
        // will automatically respawn the (potentially newly replaced) XPC binary on the next message.
        let (settingsToSync, modeToSync, callback): (AppSettingsSnapshot?, InputMode, (@Sendable () -> Void)?) = lock.withLock {
            hasCompletedHandshake = false
            return (latestSettings, latestInputMode, interruptionCallback)
        }
        callback?()
        backgroundQueue.async { [weak self] in
            guard let self else { return }
            if let settingsToSync {
                self.pushSettings(settingsToSync)
            }
            if modeToSync != .chineseMixed {
                let sync = SessionLifecycleNotification(sessionID: "_global", kind: .syncInputMode(modeToSync))
                if let data = try? JSONEncoder().encode(sync) {
                    let conn = self.activeConnection()
                    let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                        self?.handleConnectionError()
                    } as? MixedInputEngineXPCProtocol
                    proxy?.notifySessionLifecycle(requestData: data)
                }
            }
        }
    }

    private func handleConnectionInvalidated(_ invalidated: NSXPCConnection) {
        lock.lock()
        if connection === invalidated {
            connection = nil
            hasCompletedHandshake = false
        }
        lock.unlock()
    }

    private func handleConnectionError() {
        lock.lock()
        hasCompletedHandshake = false
        lock.unlock()
    }

    private func markHandshakeComplete() {
        lock.lock()
        hasCompletedHandshake = true
        lock.unlock()
    }

    private func recordResponseHandshake(inputMode: InputMode) {
        lock.lock()
        hasCompletedHandshake = true
        latestInputMode = inputMode
        lock.unlock()
    }

    private func pushSettings(_ settings: AppSettingsSnapshot) {
        guard let data = try? JSONEncoder().encode(settings) else { return }
        let conn = activeConnection()
        let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
            self?.handleConnectionError()
        } as? MixedInputEngineXPCProtocol
        proxy?.updateSettings(settingsData: data)
    }

    private func sendEncodable<T: Encodable>(
        _ payload: T,
        send: @escaping (MixedInputEngineXPCProtocol, Data) -> Void
    ) {
        guard let data = try? JSONEncoder().encode(payload) else { return }
        backgroundQueue.async { [weak self] in
            guard let self else { return }
            let conn = self.activeConnection()
            let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                self?.handleConnectionError()
            } as? MixedInputEngineXPCProtocol
            if let proxy {
                send(proxy, data)
            }
        }
    }
}

/// Thread-safe single-fire completion box preventing semaphore over-signal or data races on XPC timeout.
private final class ReplyBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private let sem = DispatchSemaphore(value: 0)
    private var completed = false
    private var value: Value?

    func complete(_ val: Value?) {
        lock.lock()
        if completed {
            lock.unlock()
            return
        }
        completed = true
        value = val
        lock.unlock()
        sem.signal()
    }

    func wait(timeout: TimeInterval) -> Value? {
        let result = sem.wait(timeout: .now() + timeout)
        lock.lock()
        let out = (result == .success) ? value : nil
        completed = true
        lock.unlock()
        return out
    }
}
#endif
