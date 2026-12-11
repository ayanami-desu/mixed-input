import Foundation
#if canImport(os)
import os
#endif

public enum MixedInputEngineXPC {
    public static let serviceName = "io.mixedinput.inputmethod.MixedInputEngine"
    public static let reloadNotificationName = "io.mixedinput.reloadEngine"
    public static let protocolVersion = 1
}

public struct EngineDecodeRequest: Sendable, Codable, Equatable {
    public let rawCode: String
    public let context: TypingContext
    public let limit: Int
    public let includePrefixes: Bool

    public init(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) {
        self.rawCode = rawCode
        self.context = context
        self.limit = limit
        self.includePrefixes = includePrefixes
    }
}

public struct EngineDecodeResponse: Sendable, Codable, Equatable {
    public let candidates: [Candidate]

    public init(candidates: [Candidate]) {
        self.candidates = candidates
    }
}

public struct EngineSelectionRequest: Sendable, Codable, Equatable {
    public let rawCode: String
    public let selectedText: String

    public init(rawCode: String, selectedText: String) {
        self.rawCode = rawCode
        self.selectedText = selectedText
    }
}

public struct EngineFeedbackRequest: Sendable, Codable, Equatable {
    public let rawCode: String
    public let chosenText: String
    public let skippedTopTexts: [String]
    public let precedingText: String
    public let appPrior: AppLanguagePrior

    public init(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        self.rawCode = rawCode
        self.chosenText = chosenText
        self.skippedTopTexts = skippedTopTexts
        self.precedingText = precedingText
        self.appPrior = appPrior
    }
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

/// XPC wire protocol between the thin `IMKServer` shell (`MixedInputApp`) and the isolated
/// out-of-process engine (`MixedInputEngine.xpc`).
/// Payloads are JSON-encoded `Data` so Swift value types stay strictly typed without ObjC
/// `NSSecureCoding` boilerplate while adding <0.05 ms serialization overhead.
@objc public protocol MixedInputEngineXPCProtocol {
    func ping(reply: @escaping (Data) -> Void)
    func decode(requestData: Data, reply: @escaping (Data) -> Void)
    func recordSelection(requestData: Data)
    func revertSelection(requestData: Data)
    func forgetSelection(requestData: Data)
    func recordSelectionWithFeedback(requestData: Data)
    func revertSelectionWithFeedback(requestData: Data)
    func observeTopicText(_ text: String)
    func recordCommittedWorkspaceText(_ text: String)
    func refreshWorkspace()
    func updateSettings(settingsData: Data)
    func reloadEngine(reply: @escaping (Data) -> Void)
    func shutdownForHotUpdate(reply: @escaping () -> Void)
}

#if os(macOS)
/// Fault-tolerant XPC client proxy implementing `InputEngine` for the thin `MixedInputApp` IMK shell.
///
/// Guarantees:
/// - Never crashes `MixedInputApp` if `MixedInputEngine.xpc` crashes or is hot-swapped.
/// - Automatically reconnects on `interruptionHandler` and re-syncs latest `AppSettingsSnapshot`.
/// - Enforces a strict reply timeout on `decode(...)` with raw-code passthrough fallback so
///   keystrokes never stall the foreground application.
public final class EngineXPCClient: InputEngine, @unchecked Sendable {
    private let serviceName: String
    private let decodeTimeoutSeconds: TimeInterval
    private let coldStartTimeoutSeconds: TimeInterval

    private let lock = NSLock()
    private var connection: NSXPCConnection?
    private var hasCompletedHandshake: Bool = false
    private var latestSettings: AppSettingsSnapshot?

    private let backgroundQueue = DispatchQueue(label: "io.mixedinput.xpc.client", qos: .userInitiated)

    public init(
        serviceName: String = MixedInputEngineXPC.serviceName,
        decodeTimeoutSeconds: TimeInterval = 0.25,
        coldStartTimeoutSeconds: TimeInterval = 2.5
    ) {
        self.serviceName = serviceName
        self.decodeTimeoutSeconds = decodeTimeoutSeconds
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

    public func refreshWorkspaceAsync() {
        backgroundQueue.async { [weak self] in
            guard let self else { return }
            let conn = self.activeConnection()
            let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                self?.handleConnectionError()
            } as? MixedInputEngineXPCProtocol
            proxy?.refreshWorkspace()
        }
    }

    public func recordCommittedWorkspaceTextAsync(_ text: String) {
        guard !text.isEmpty else { return }
        backgroundQueue.async { [weak self] in
            guard let self else { return }
            let conn = self.activeConnection()
            let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                self?.handleConnectionError()
            } as? MixedInputEngineXPCProtocol
            proxy?.recordCommittedWorkspaceText(text)
        }
    }

    // MARK: - InputEngine

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15) -> [Candidate] {
        decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
    }

    public func decode(rawCode: String, context: TypingContext, limit: Int = 15, includePrefixes: Bool) -> [Candidate] {
        guard !rawCode.isEmpty else { return [] }

        let request = EngineDecodeRequest(
            rawCode: rawCode,
            context: context,
            limit: limit,
            includePrefixes: includePrefixes
        )
        guard let reqData = try? JSONEncoder().encode(request) else {
            return Self.emergencyFallback(rawCode: rawCode)
        }

        let conn = activeConnection()
        let timeout: TimeInterval = lock.withLock {
            hasCompletedHandshake ? decodeTimeoutSeconds : coldStartTimeoutSeconds
        }

        let box = ReplyBox<[Candidate]>()
        let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
            self?.handleConnectionError()
            box.complete(nil)
        } as? MixedInputEngineXPCProtocol

        guard let proxy else {
            return Self.emergencyFallback(rawCode: rawCode)
        }

        proxy.decode(requestData: reqData) { [weak self] data in
            if let resp = try? JSONDecoder().decode(EngineDecodeResponse.self, from: data) {
                self?.markHandshakeComplete()
                box.complete(resp.candidates)
            } else {
                box.complete(nil)
            }
        }

        if let candidates = box.wait(timeout: timeout), !candidates.isEmpty {
            return candidates
        }
        return Self.emergencyFallback(rawCode: rawCode)
    }

    public func recordSelection(rawCode: String, selectedText: String) {
        sendEncodable(EngineSelectionRequest(rawCode: rawCode, selectedText: selectedText)) { proxy, data in
            proxy.recordSelection(requestData: data)
        }
    }

    public func revertSelection(rawCode: String, selectedText: String) {
        sendEncodable(EngineSelectionRequest(rawCode: rawCode, selectedText: selectedText)) { proxy, data in
            proxy.revertSelection(requestData: data)
        }
    }

    public func forgetSelection(rawCode: String, selectedText: String) {
        sendEncodable(EngineSelectionRequest(rawCode: rawCode, selectedText: selectedText)) { proxy, data in
            proxy.forgetSelection(requestData: data)
        }
    }

    public func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        let req = EngineFeedbackRequest(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
        sendEncodable(req) { proxy, data in
            proxy.recordSelectionWithFeedback(requestData: data)
        }
    }

    public func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        let req = EngineFeedbackRequest(
            rawCode: rawCode,
            chosenText: chosenText,
            skippedTopTexts: skippedTopTexts,
            precedingText: precedingText,
            appPrior: appPrior
        )
        sendEncodable(req) { proxy, data in
            proxy.revertSelectionWithFeedback(requestData: data)
        }
    }

    public func observeTopicText(_ text: String) {
        guard !text.isEmpty else { return }
        backgroundQueue.async { [weak self] in
            guard let self else { return }
            let conn = self.activeConnection()
            let proxy = conn.remoteObjectProxyWithErrorHandler { [weak self] _ in
                self?.handleConnectionError()
            } as? MixedInputEngineXPCProtocol
            proxy?.observeTopicText(text)
        }
    }

    // MARK: - Emergency Fallback

    public static func emergencyFallback(rawCode: String) -> [Candidate] {
        guard !rawCode.isEmpty else { return [] }
        return [
            Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 0.0,
                source: .l1Lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )
        ]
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
        let settingsToSync: AppSettingsSnapshot? = lock.withLock {
            hasCompletedHandshake = false
            return latestSettings
        }
        if let settingsToSync {
            backgroundQueue.async { [weak self] in
                self?.pushSettings(settingsToSync)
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
