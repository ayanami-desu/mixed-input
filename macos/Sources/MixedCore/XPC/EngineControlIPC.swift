import Foundation
#if os(macOS)
import CryptoKit
import Darwin
import Security
import os
#endif

// MARK: - Authenticated Control-Plane Wire Types

public enum EngineControlOperation: String, Sendable, Codable, Equatable {
    case status
    case reloadEngine
    case userMemoryDidChange
}

public struct EngineControlRequest: Sendable, Codable, Equatable {
    public let protocolVersion: Int
    public let operation: EngineControlOperation
    public let runProbe: Bool
    public let requestID: String

    public init(
        protocolVersion: Int = MixedInputEngineXPC.protocolVersion,
        operation: EngineControlOperation,
        runProbe: Bool = false,
        requestID: String = UUID().uuidString
    ) {
        self.protocolVersion = protocolVersion
        self.operation = operation
        self.runProbe = runProbe
        self.requestID = requestID
    }
}

public struct EngineControlResponse: Sendable, Codable, Equatable {
    public let requestID: String
    public let ok: Bool
    public let status: EngineStatusResponse?
    public let error: String?

    public init(
        requestID: String,
        ok: Bool,
        status: EngineStatusResponse? = nil,
        error: String? = nil
    ) {
        self.requestID = requestID
        self.ok = ok
        self.status = status
        self.error = error
    }
}

// MARK: - Peer Identity & Authorization Policy

public struct EngineControlPeerIdentity: Sendable, Equatable {
    public let uid: UInt32
    public let pid: Int32
    public let codeSignatureValid: Bool
    public let isAdHocSigned: Bool
    public let signingIdentifier: String?
    public let teamIdentifier: String?
    public let leafCertificateSHA256: String?
    public let executablePath: String?

    public init(
        uid: UInt32,
        pid: Int32,
        codeSignatureValid: Bool,
        isAdHocSigned: Bool,
        signingIdentifier: String?,
        teamIdentifier: String?,
        leafCertificateSHA256: String?,
        executablePath: String? = nil
    ) {
        self.uid = uid
        self.pid = pid
        self.codeSignatureValid = codeSignatureValid
        self.isAdHocSigned = isAdHocSigned
        self.signingIdentifier = signingIdentifier
        self.teamIdentifier = teamIdentifier
        self.leafCertificateSHA256 = leafCertificateSHA256
        self.executablePath = executablePath
    }
}

public enum EngineControlPeerDecision: Sendable, Equatable {
    case allowed
    case rejected(reason: String)

    public var isAllowed: Bool {
        if case .allowed = self { return true }
        return false
    }
}

/// Code-signing and UID authorization policy for peers connecting to the engine control socket.
public struct EngineControlPeerPolicy: Sendable, Equatable {
    public static let defaultAllowedSigningIdentifiers: Set<String> = [
        "io.mixedinput.inputmethod.MixedInput",
        "io.mixedinput.inputmethod.MixedInputManager",
        "io.mixedinput.inputmethod.MixedInputEngine",
        "io.mixedinput.mixed-engine-control",
        "mixed-engine-control",
    ]

    public let expectedUID: UInt32
    public let allowedSigningIdentifiers: Set<String>
    public let requiredTeamIdentifier: String?
    public let requiredLeafCertificateSHA256: String?
    public let allowAdHocMatchingIdentifier: Bool

    public init(
        expectedUID: UInt32,
        allowedSigningIdentifiers: Set<String> = EngineControlPeerPolicy.defaultAllowedSigningIdentifiers,
        requiredTeamIdentifier: String? = nil,
        requiredLeafCertificateSHA256: String? = nil,
        allowAdHocMatchingIdentifier: Bool = false
    ) {
        self.expectedUID = expectedUID
        self.allowedSigningIdentifiers = allowedSigningIdentifiers
        self.requiredTeamIdentifier = requiredTeamIdentifier
        self.requiredLeafCertificateSHA256 = requiredLeafCertificateSHA256
        self.allowAdHocMatchingIdentifier = allowAdHocMatchingIdentifier
    }

    /// Derive a strict peer policy from the server process's own signing identity:
    /// - Developer ID / Apple-signed builds require an exact matching Team ID and non-ad-hoc signature.
    /// - Self-signed local dev certificate builds (e.g. "MixedInput Dev") require an exact matching leaf cert SHA-256.
    /// - Ad-hoc local builds allow ad-hoc peers only if their signing identifier is in `allowedSigningIdentifiers`.
    public static func forServerIdentity(
        _ serverIdentity: EngineControlPeerIdentity?,
        expectedUID: UInt32,
        allowedSigningIdentifiers: Set<String> = EngineControlPeerPolicy.defaultAllowedSigningIdentifiers
    ) -> EngineControlPeerPolicy {
        if let team = serverIdentity?.teamIdentifier, !team.isEmpty {
            return EngineControlPeerPolicy(
                expectedUID: expectedUID,
                allowedSigningIdentifiers: allowedSigningIdentifiers,
                requiredTeamIdentifier: team,
                requiredLeafCertificateSHA256: nil,
                allowAdHocMatchingIdentifier: false
            )
        }
        if let leafCert = serverIdentity?.leafCertificateSHA256, !leafCert.isEmpty {
            return EngineControlPeerPolicy(
                expectedUID: expectedUID,
                allowedSigningIdentifiers: allowedSigningIdentifiers,
                requiredTeamIdentifier: nil,
                requiredLeafCertificateSHA256: leafCert,
                allowAdHocMatchingIdentifier: false
            )
        }
        let serverIsValidAdHoc = (serverIdentity?.codeSignatureValid == true) && (serverIdentity?.isAdHocSigned == true)
        return EngineControlPeerPolicy(
            expectedUID: expectedUID,
            allowedSigningIdentifiers: allowedSigningIdentifiers,
            requiredTeamIdentifier: nil,
            requiredLeafCertificateSHA256: nil,
            allowAdHocMatchingIdentifier: serverIsValidAdHoc
        )
    }

    public func authorize(_ peer: EngineControlPeerIdentity) -> EngineControlPeerDecision {
        guard peer.uid == expectedUID else {
            return .rejected(reason: "uid_mismatch(\(peer.uid)!=\(expectedUID))")
        }
        guard peer.codeSignatureValid else {
            return .rejected(reason: "invalid_or_missing_code_signature")
        }
        guard let signingID = peer.signingIdentifier, !signingID.isEmpty else {
            return .rejected(reason: "missing_signing_identifier")
        }
        guard allowedSigningIdentifiers.contains(signingID) else {
            return .rejected(reason: "disallowed_signing_identifier(\(signingID))")
        }

        if let requiredTeam = requiredTeamIdentifier, !requiredTeam.isEmpty {
            guard !peer.isAdHocSigned else {
                return .rejected(reason: "adhoc_rejected_team_required")
            }
            guard peer.teamIdentifier == requiredTeam else {
                return .rejected(reason: "team_identifier_mismatch")
            }
            return .allowed
        }

        if let requiredCert = requiredLeafCertificateSHA256, !requiredCert.isEmpty {
            guard !peer.isAdHocSigned else {
                return .rejected(reason: "adhoc_rejected_certificate_required")
            }
            guard peer.leafCertificateSHA256 == requiredCert else {
                return .rejected(reason: "certificate_mismatch")
            }
            return .allowed
        }

        if peer.isAdHocSigned {
            return allowAdHocMatchingIdentifier
                ? .allowed
                : .rejected(reason: "adhoc_not_permitted")
        }

        // Neither team nor leaf cert was required, and peer has a valid non-ad-hoc signature with an allowed ID.
        return allowAdHocMatchingIdentifier ? .allowed : .rejected(reason: "missing_trust_anchor")
    }
}

// MARK: - Reload Coalescing & Cooldown Coordinator

/// Coalesces concurrent engine reload requests and enforces a minimum cooldown interval
/// between completed full reloads so back-to-back requests cannot starve typing latency.
public final class EngineReloadCoordinator: @unchecked Sendable {
    private let minimumCooldownInterval: TimeInterval
    private let nowProvider: @Sendable () -> TimeInterval

    private let lock = NSLock()
    private var inFlightGroup: DispatchGroup?
    private var lastReloadCompletedAt: TimeInterval?
    private var lastReloadStatus: EngineStatusResponse?

    public init(
        minimumCooldownInterval: TimeInterval = 2.0,
        nowProvider: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    ) {
        self.minimumCooldownInterval = max(0.0, minimumCooldownInterval)
        self.nowProvider = nowProvider
    }

    public func performCoalescedReload(
        execute: () -> EngineStatusResponse,
        currentStatus: () -> EngineStatusResponse
    ) -> (status: EngineStatusResponse, didExecuteReload: Bool) {
        while true {
            lock.lock()
            if let existingGroup = inFlightGroup {
                lock.unlock()
                existingGroup.wait()
                let cached = lock.withLock { lastReloadStatus }
                return (cached ?? currentStatus(), false)
            }

            let now = nowProvider()
            if minimumCooldownInterval > 0,
               let lastCompleted = lastReloadCompletedAt,
               (now - lastCompleted) < minimumCooldownInterval {
                let cached = lastReloadStatus
                lock.unlock()
                return (cached ?? currentStatus(), false)
            }

            let group = DispatchGroup()
            group.enter()
            inFlightGroup = group
            lock.unlock()

            let result = execute()

            lock.lock()
            lastReloadCompletedAt = nowProvider()
            lastReloadStatus = result
            inFlightGroup = nil
            lock.unlock()
            group.leave()

            return (result, true)
        }
    }
}

// MARK: - macOS Authenticated UNIX Domain Socket Server & Client

#if os(macOS)
private let kControlSolLocal: Int32 = 0
private let kControlLocalPeerPID: Int32 = 0x002
private let kControlLocalPeerToken: Int32 = 0x006
private let kControlMaxFrameBytes: Int = 64 * 1024

public enum EngineControlPeerAuthenticator {
    /// Inspect the current process's own code-signing identity via `SecCodeCopySelf`.
    public static func currentProcessIdentity() -> EngineControlPeerIdentity? {
        var selfCode: SecCode?
        guard SecCodeCopySelf(SecCSFlags(), &selfCode) == errSecSuccess, let selfCode else {
            return nil
        }
        return extractIdentity(from: selfCode, uid: geteuid(), pid: getpid())
    }

    /// Inspect an accepted UNIX domain socket peer using kernel `getpeereid`, `LOCAL_PEERPID`,
    /// and `LOCAL_PEERTOKEN` (`audit_token_t`) + Security framework `SecCodeCopyGuestWithAttributes`.
    public static func inspectPeer(fileDescriptor fd: Int32) -> EngineControlPeerIdentity? {
        var peerUID: uid_t = 0
        var peerGID: gid_t = 0
        guard Darwin.getpeereid(fd, &peerUID, &peerGID) == 0 else {
            return nil
        }

        var peerPID: pid_t = -1
        var pidLen = socklen_t(MemoryLayout<pid_t>.size)
        _ = Darwin.getsockopt(fd, kControlSolLocal, kControlLocalPeerPID, &peerPID, &pidLen)

        var auditToken = audit_token_t()
        var tokenLen = socklen_t(MemoryLayout<audit_token_t>.size)
        guard Darwin.getsockopt(fd, kControlSolLocal, kControlLocalPeerToken, &auditToken, &tokenLen) == 0,
              tokenLen == socklen_t(MemoryLayout<audit_token_t>.size) else {
            return nil
        }

        let tokenData = withUnsafeBytes(of: &auditToken) { Data($0) }
        let attributes: [String: Any] = [
            kSecGuestAttributeAudit as String: tokenData
        ]
        var guestCode: SecCode?
        let copyStatus = SecCodeCopyGuestWithAttributes(nil, attributes as CFDictionary, SecCSFlags(), &guestCode)
        guard copyStatus == errSecSuccess, let guestCode else {
            return EngineControlPeerIdentity(
                uid: peerUID,
                pid: peerPID,
                codeSignatureValid: false,
                isAdHocSigned: false,
                signingIdentifier: nil,
                teamIdentifier: nil,
                leafCertificateSHA256: nil,
                executablePath: nil
            )
        }

        return extractIdentity(from: guestCode, uid: peerUID, pid: peerPID)
    }

    private static func extractIdentity(from code: SecCode, uid: UInt32, pid: Int32) -> EngineControlPeerIdentity {
        let validStatus = SecCodeCheckValidity(code, SecCSFlags(), nil)
        let isValid = (validStatus == errSecSuccess)

        var staticCode: SecStaticCode?
        guard SecCodeCopyStaticCode(code, SecCSFlags(), &staticCode) == errSecSuccess,
              let staticCode else {
            return EngineControlPeerIdentity(
                uid: uid,
                pid: pid,
                codeSignatureValid: false,
                isAdHocSigned: false,
                signingIdentifier: nil,
                teamIdentifier: nil,
                leafCertificateSHA256: nil,
                executablePath: nil
            )
        }

        var infoCF: CFDictionary?
        let infoFlags = SecCSFlags(rawValue: UInt32(kSecCSSigningInformation))
        guard SecCodeCopySigningInformation(staticCode, infoFlags, &infoCF) == errSecSuccess,
              let info = infoCF as? [String: Any] else {
            return EngineControlPeerIdentity(
                uid: uid,
                pid: pid,
                codeSignatureValid: false,
                isAdHocSigned: false,
                signingIdentifier: nil,
                teamIdentifier: nil,
                leafCertificateSHA256: nil,
                executablePath: nil
            )
        }

        let signingIdentifier = info[kSecCodeInfoIdentifier as String] as? String
        let teamIdentifier = info[kSecCodeInfoTeamIdentifier as String] as? String
        let rawFlags = (info[kSecCodeInfoFlags as String] as? NSNumber)?.uint32Value ?? 0
        let isAdHoc = SecCodeSignatureFlags(rawValue: rawFlags).contains(.adhoc)
        let executablePath = (info[kSecCodeInfoMainExecutable as String] as? URL)?.path

        var leafCertSHA256: String? = nil
        if let certs = info[kSecCodeInfoCertificates as String] as? [SecCertificate],
           let leaf = certs.first {
            let derData = SecCertificateCopyData(leaf) as Data
            let digest = SHA256.hash(data: derData)
            leafCertSHA256 = digest.map { String(format: "%02x", $0) }.joined()
        }

        return EngineControlPeerIdentity(
            uid: uid,
            pid: pid,
            codeSignatureValid: isValid,
            isAdHocSigned: isAdHoc,
            signingIdentifier: signingIdentifier,
            teamIdentifier: teamIdentifier,
            leafCertificateSHA256: leafCertSHA256,
            executablePath: executablePath
        )
    }
}

/// Private `0700` UNIX domain socket server for authenticated engine control-plane RPCs.
public final class EngineControlServer: @unchecked Sendable {
    public typealias RequestHandler = @Sendable (EngineControlRequest) -> EngineControlResponse

    private let socketURL: URL
    private let policy: EngineControlPeerPolicy
    private let handler: RequestHandler
    private let logger = Logger(subsystem: "io.mixedinput.inputmethod.MixedInputEngine", category: "control-ipc")

    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var isStopped: Bool = false

    private let acceptQueue = DispatchQueue(label: "io.mixedinput.engine.control.accept", qos: .userInitiated)
    private let connectionQueue = DispatchQueue(
        label: "io.mixedinput.engine.control.conn",
        qos: .userInitiated,
        attributes: .concurrent
    )

    public init(
        socketURL: URL = SettingsStore.controlSocketURL,
        policy: EngineControlPeerPolicy? = nil,
        handler: @escaping RequestHandler
    ) {
        self.socketURL = socketURL
        self.policy = policy ?? EngineControlPeerPolicy.forServerIdentity(
            EngineControlPeerAuthenticator.currentProcessIdentity(),
            expectedUID: geteuid()
        )
        self.handler = handler
    }

    deinit {
        stop()
    }

    @discardableResult
    public func start() -> Bool {
        let dirURL = socketURL.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(
                at: dirURL,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch {
            logger.error("Failed to create control socket directory: \(error.localizedDescription, privacy: .public)")
            return false
        }

        var dirStat = stat()
        guard Darwin.lstat(dirURL.path, &dirStat) == 0,
              (dirStat.st_mode & S_IFMT) == S_IFDIR,
              dirStat.st_uid == geteuid() else {
            logger.error("Control socket directory failed ownership or symlink check: \(dirURL.path, privacy: .public)")
            return false
        }
        _ = Darwin.chmod(dirURL.path, 0o700)

        var existingStat = stat()
        if Darwin.lstat(socketURL.path, &existingStat) == 0 {
            guard (existingStat.st_mode & S_IFMT) == S_IFSOCK else {
                logger.error("Refusing to unlink non-socket path at \(self.socketURL.path, privacy: .public)")
                return false
            }
            _ = Darwin.unlink(socketURL.path)
        }

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            logger.error("Failed to create UNIX domain socket (errno=\(errno))")
            return false
        }
        Self.configureNoSigPipe(fd)

        guard Self.bindUnixSocket(fd: fd, path: socketURL.path) else {
            let errNo = errno
            Darwin.close(fd)
            logger.error("Failed to bind control socket at \(self.socketURL.path, privacy: .public) (errno=\(errNo))")
            return false
        }
        _ = Darwin.chmod(socketURL.path, 0o600)

        guard Darwin.listen(fd, 16) == 0 else {
            let errNo = errno
            Darwin.close(fd)
            _ = Darwin.unlink(socketURL.path)
            logger.error("Failed to listen on control socket (errno=\(errNo))")
            return false
        }

        lock.withLock {
            listenFD = fd
            isStopped = false
        }

        acceptQueue.async { [weak self] in
            self?.acceptLoop(listenFD: fd)
        }
        return true
    }

    public func stop() {
        let fdToClose: Int32 = lock.withLock {
            isStopped = true
            let fd = listenFD
            listenFD = -1
            return fd
        }
        if fdToClose >= 0 {
            Darwin.shutdown(fdToClose, SHUT_RDWR)
            Darwin.close(fdToClose)
            _ = Darwin.unlink(socketURL.path)
        }
    }

    private func acceptLoop(listenFD: Int32) {
        while true {
            var clientAddr = sockaddr_un()
            var clientAddrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
            let clientFD = withUnsafeMutablePointer(to: &clientAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                    Darwin.accept(listenFD, saPtr, &clientAddrLen)
                }
            }
            if clientFD < 0 {
                let errNo = errno
                if errNo == EINTR { continue }
                if lock.withLock({ isStopped }) { break }
                if errNo == EBADF || errNo == EINVAL { break }
                Thread.sleep(forTimeInterval: 0.01)
                continue
            }

            connectionQueue.async { [weak self] in
                self?.handleClient(fd: clientFD)
            }
        }
    }

    private func handleClient(fd: Int32) {
        defer { Darwin.close(fd) }
        Self.configureNoSigPipe(fd)
        Self.configureTimeouts(fd: fd, timeoutSeconds: 5.0)

        // Authenticate peer credentials via kernel audit token BEFORE reading any bytes.
        guard let identity = EngineControlPeerAuthenticator.inspectPeer(fileDescriptor: fd) else {
            logger.warning("Rejected control socket peer: unable to inspect peer audit token")
            return
        }
        let decision = policy.authorize(identity)
        guard case .allowed = decision else {
            if case .rejected(let reason) = decision {
                logger.warning(
                    "Rejected unauthorized control socket peer (pid=\(identity.pid), uid=\(identity.uid), id=\(identity.signingIdentifier ?? "nil", privacy: .public), reason=\(reason, privacy: .public))"
                )
            }
            return
        }

        guard let requestData = EngineControlFraming.readFrame(fd: fd, maxBytes: kControlMaxFrameBytes),
              let request = try? JSONDecoder().decode(EngineControlRequest.self, from: requestData) else {
            return
        }

        let response = handler(request)
        guard let responseData = try? JSONEncoder().encode(response) else {
            return
        }
        _ = EngineControlFraming.writeFrame(fd: fd, payload: responseData)
    }

    fileprivate static func configureNoSigPipe(_ fd: Int32) {
        var one: Int32 = 1
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
    }

    fileprivate static func configureTimeouts(fd: Int32, timeoutSeconds: TimeInterval) {
        let clamped = max(0.05, timeoutSeconds)
        let wholeSeconds = Int(clamped)
        let micros = Int32((clamped - Double(wholeSeconds)) * 1_000_000.0)
        var tv = timeval(tv_sec: wholeSeconds, tv_usec: micros)
        let size = socklen_t(MemoryLayout<timeval>.size)
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, size)
        _ = Darwin.setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, size)
    }

    fileprivate static func makeUnixAddress(path: String) -> sockaddr_un? {
        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(path.utf8)
        let maxPathLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard !pathBytes.isEmpty, pathBytes.count < maxPathLen else {
            return nil
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { buf in
            buf.initializeMemory(as: UInt8.self, repeating: 0)
            for (idx, byte) in pathBytes.enumerated() {
                buf[idx] = byte
            }
        }
        addr.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        return addr
    }

    private static func bindUnixSocket(fd: Int32, path: String) -> Bool {
        guard var addr = makeUnixAddress(path: path) else { return false }
        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                Darwin.bind(fd, saPtr, addrLen)
            }
        }
        return rc == 0
    }
}

/// Client for the authenticated `MixedInputEngine.xpc` UNIX domain control socket.
public enum EngineControlClient {
    public static func send(
        operation: EngineControlOperation,
        runProbe: Bool = false,
        timeoutSeconds: TimeInterval = 20.0,
        socketURL: URL = SettingsStore.controlSocketURL
    ) -> EngineControlResponse? {
        var sockStat = stat()
        guard Darwin.lstat(socketURL.path, &sockStat) == 0,
              (sockStat.st_mode & S_IFMT) == S_IFSOCK,
              sockStat.st_uid == geteuid() else {
            return nil
        }

        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }

        EngineControlServer.configureNoSigPipe(fd)
        EngineControlServer.configureTimeouts(fd: fd, timeoutSeconds: timeoutSeconds)

        guard var addr = EngineControlServer.makeUnixAddress(path: socketURL.path) else {
            return nil
        }
        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let connectRC = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { saPtr in
                Darwin.connect(fd, saPtr, addrLen)
            }
        }
        guard connectRC == 0 else { return nil }

        let request = EngineControlRequest(
            protocolVersion: MixedInputEngineXPC.protocolVersion,
            operation: operation,
            runProbe: runProbe
        )
        guard let requestData = try? JSONEncoder().encode(request),
              EngineControlFraming.writeFrame(fd: fd, payload: requestData),
              let responseData = EngineControlFraming.readFrame(fd: fd, maxBytes: kControlMaxFrameBytes),
              let response = try? JSONDecoder().decode(EngineControlResponse.self, from: responseData),
              response.requestID == request.requestID else {
            return nil
        }
        return response
    }

    public static func fetchStatus(
        runProbe: Bool = false,
        timeoutSeconds: TimeInterval = 10.0,
        socketURL: URL = SettingsStore.controlSocketURL
    ) -> EngineStatusResponse? {
        guard let resp = send(
            operation: .status,
            runProbe: runProbe,
            timeoutSeconds: timeoutSeconds,
            socketURL: socketURL
        ), resp.ok else {
            return nil
        }
        return resp.status
    }

    public static func reloadEngine(
        timeoutSeconds: TimeInterval = 20.0,
        socketURL: URL = SettingsStore.controlSocketURL
    ) -> EngineStatusResponse? {
        guard let resp = send(
            operation: .reloadEngine,
            runProbe: false,
            timeoutSeconds: timeoutSeconds,
            socketURL: socketURL
        ), resp.ok else {
            return nil
        }
        return resp.status
    }

    @discardableResult
    public static func notifyUserMemoryDidChange(
        timeoutSeconds: TimeInterval = 5.0,
        socketURL: URL = SettingsStore.controlSocketURL
    ) -> Bool {
        send(
            operation: .userMemoryDidChange,
            runProbe: false,
            timeoutSeconds: timeoutSeconds,
            socketURL: socketURL
        )?.ok == true
    }
}

private enum EngineControlFraming {
    static func writeFrame(fd: Int32, payload: Data) -> Bool {
        guard payload.count <= kControlMaxFrameBytes else { return false }
        var lengthBE = UInt32(payload.count).bigEndian
        let header = withUnsafeBytes(of: &lengthBE) { Data($0) }
        return writeAll(fd: fd, data: header) && writeAll(fd: fd, data: payload)
    }

    static func readFrame(fd: Int32, maxBytes: Int) -> Data? {
        guard let header = readExact(fd: fd, count: 4) else { return nil }
        let length = header.withUnsafeBytes { raw -> UInt32 in
            var val: UInt32 = 0
            withUnsafeMutableBytes(of: &val) { dst in
                dst.copyMemory(from: raw)
            }
            return UInt32(bigEndian: val)
        }
        guard length > 0, Int(length) <= maxBytes else { return nil }
        return readExact(fd: fd, count: Int(length))
    }

    private static func writeAll(fd: Int32, data: Data) -> Bool {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return true }
            var offset = 0
            while offset < data.count {
                let written = Darwin.write(fd, base.advanced(by: offset), data.count - offset)
                if written < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if written == 0 { return false }
                offset += written
            }
            return true
        }
    }

    private static func readExact(fd: Int32, count: Int) -> Data? {
        var buffer = Data(count: count)
        let ok = buffer.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            var offset = 0
            while offset < count {
                let n = Darwin.read(fd, base.advanced(by: offset), count - offset)
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                offset += n
            }
            return true
        }
        return ok ? buffer : nil
    }
}
#endif
