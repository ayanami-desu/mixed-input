import Foundation
import XCTest
@testable import MixedCore
#if os(macOS)
import Darwin
#endif

final class EngineControlSecurityTests: XCTestCase {
    func testPeerPolicyAuthorizationMatrix() {
        let uid: UInt32 = 501
        let teamID = "ABCDE12345"
        let certHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

        // 1. Release / Developer ID server identity requires matching team ID + allowed identifier + non-ad-hoc.
        let releaseServer = EngineControlPeerIdentity(
            uid: uid,
            pid: 100,
            codeSignatureValid: true,
            isAdHocSigned: false,
            signingIdentifier: "io.mixedinput.inputmethod.MixedInputEngine",
            teamIdentifier: teamID,
            leafCertificateSHA256: certHash
        )
        let releasePolicy = EngineControlPeerPolicy.forServerIdentity(releaseServer, expectedUID: uid)
        XCTAssertEqual(releasePolicy.requiredTeamIdentifier, teamID)
        XCTAssertFalse(releasePolicy.allowAdHocMatchingIdentifier)

        // Matching Manager app with same team ID -> allowed.
        XCTAssertEqual(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 200,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: teamID,
                leafCertificateSHA256: certHash
            )),
            .allowed
        )

        // Matching CLI with same team ID -> allowed.
        XCTAssertEqual(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 201,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.mixed-engine-control",
                teamIdentifier: teamID,
                leafCertificateSHA256: certHash
            )),
            .allowed
        )

        // Different UID -> rejected.
        XCTAssertFalse(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid + 1,
                pid: 202,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: teamID,
                leafCertificateSHA256: certHash
            )).isAllowed
        )

        // Unsigned / invalid signature -> rejected.
        XCTAssertFalse(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 203,
                codeSignatureValid: false,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: teamID,
                leafCertificateSHA256: certHash
            )).isAllowed
        )

        // Ad-hoc peer spoofing bundle ID against Release server -> rejected.
        XCTAssertFalse(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 204,
                codeSignatureValid: true,
                isAdHocSigned: true,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: nil,
                leafCertificateSHA256: nil
            )).isAllowed
        )

        // Wrong team ID even with matching bundle ID -> rejected.
        XCTAssertFalse(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 205,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: "ZZZZZ99999",
                leafCertificateSHA256: certHash
            )).isAllowed
        )

        // Same team ID but disallowed bundle ID -> rejected.
        XCTAssertFalse(
            releasePolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 206,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "com.untrusted.helper",
                teamIdentifier: teamID,
                leafCertificateSHA256: certHash
            )).isAllowed
        )

        // 2. Local dev certificate server (no team ID, has leaf cert SHA-256) requires matching cert.
        let devCertServer = EngineControlPeerIdentity(
            uid: uid,
            pid: 101,
            codeSignatureValid: true,
            isAdHocSigned: false,
            signingIdentifier: "io.mixedinput.inputmethod.MixedInputEngine",
            teamIdentifier: nil,
            leafCertificateSHA256: certHash
        )
        let devCertPolicy = EngineControlPeerPolicy.forServerIdentity(devCertServer, expectedUID: uid)
        XCTAssertEqual(devCertPolicy.requiredLeafCertificateSHA256, certHash)
        XCTAssertEqual(
            devCertPolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 207,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: nil,
                leafCertificateSHA256: certHash
            )),
            .allowed
        )
        XCTAssertFalse(
            devCertPolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 208,
                codeSignatureValid: true,
                isAdHocSigned: false,
                signingIdentifier: "io.mixedinput.inputmethod.MixedInputManager",
                teamIdentifier: nil,
                leafCertificateSHA256: "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
            )).isAllowed
        )

        // 3. Ad-hoc local server allows only valid ad-hoc peers with allowed identifiers.
        let adHocServer = EngineControlPeerIdentity(
            uid: uid,
            pid: 102,
            codeSignatureValid: true,
            isAdHocSigned: true,
            signingIdentifier: "io.mixedinput.inputmethod.MixedInputEngine",
            teamIdentifier: nil,
            leafCertificateSHA256: nil
        )
        let adHocPolicy = EngineControlPeerPolicy.forServerIdentity(adHocServer, expectedUID: uid)
        XCTAssertEqual(
            adHocPolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 209,
                codeSignatureValid: true,
                isAdHocSigned: true,
                signingIdentifier: "mixed-engine-control",
                teamIdentifier: nil,
                leafCertificateSHA256: nil
            )),
            .allowed
        )
        XCTAssertFalse(
            adHocPolicy.authorize(EngineControlPeerIdentity(
                uid: uid,
                pid: 210,
                codeSignatureValid: true,
                isAdHocSigned: true,
                signingIdentifier: "com.random.attacker",
                teamIdentifier: nil,
                leafCertificateSHA256: nil
            )).isAllowed
        )
    }

    func testReloadCoordinatorCoalescesConcurrentRequestsAndEnforcesCooldown() {
        final class FakeClock: @unchecked Sendable {
            private let lock = NSLock()
            private var value: TimeInterval = 1_000.0
            var now: TimeInterval { lock.withLock { value } }
            func advance(by delta: TimeInterval) { lock.withLock { value += delta } }
        }

        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var count: Int = 0
            var value: Int { lock.withLock { count } }
            func increment() -> Int { lock.withLock { count += 1; return count } }
        }

        let clock = FakeClock()
        let reloads = Counter()
        let coordinator = EngineReloadCoordinator(
            minimumCooldownInterval: 2.0,
            nowProvider: { clock.now }
        )

        let makeStatus: @Sendable (Int) -> EngineStatusResponse = { version in
            EngineStatusResponse(
                pid: Int32(1000 + version),
                protocolVersion: MixedInputEngineXPC.protocolVersion,
                engineKind: "neural",
                isReady: true
            )
        }

        // 1. Concurrent callers coalesce into a single reload execution.
        final class LockedResults: @unchecked Sendable {
            private let lock = NSLock()
            private var items: [(EngineStatusResponse, Bool)] = []
            func append(_ item: (EngineStatusResponse, Bool)) { lock.withLock { items.append(item) } }
            var snapshot: [(EngineStatusResponse, Bool)] { lock.withLock { items } }
        }
        let group = DispatchGroup()
        let resultsBox = LockedResults()

        for _ in 0..<8 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                let outcome = coordinator.performCoalescedReload(
                    execute: {
                        Thread.sleep(forTimeInterval: 0.05)
                        let v = reloads.increment()
                        return makeStatus(v)
                    },
                    currentStatus: { makeStatus(reloads.value) }
                )
                resultsBox.append(outcome)
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 5.0), .success)
        let results = resultsBox.snapshot
        XCTAssertEqual(reloads.value, 1, "Concurrent reload requests must coalesce into a single reload")
        XCTAssertEqual(results.count, 8)
        XCTAssertEqual(results.filter { $0.1 }.count, 1, "Exactly one caller should execute the reload")
        for (status, _) in results {
            XCTAssertEqual(status.pid, 1001)
        }

        // 2. Immediate follow-up within cooldown window is rate-limited without re-running reload.
        clock.advance(by: 0.5)
        let cooldownOutcome = coordinator.performCoalescedReload(
            execute: {
                let v = reloads.increment()
                return makeStatus(v)
            },
            currentStatus: { makeStatus(reloads.value) }
        )
        XCTAssertFalse(cooldownOutcome.didExecuteReload, "Reload within cooldown window must be skipped")
        XCTAssertEqual(reloads.value, 1)
        XCTAssertEqual(cooldownOutcome.status.pid, 1001)

        // 3. Once cooldown elapses, the next reload executes normally.
        clock.advance(by: 2.0)
        let nextOutcome = coordinator.performCoalescedReload(
            execute: {
                let v = reloads.increment()
                return makeStatus(v)
            },
            currentStatus: { makeStatus(reloads.value) }
        )
        XCTAssertTrue(nextOutcome.didExecuteReload, "Reload after cooldown interval must execute")
        XCTAssertEqual(reloads.value, 2)
        XCTAssertEqual(nextOutcome.status.pid, 1002)
    }

    #if os(macOS)
    func testControlSocketEnforcesPermissionsAndAuthenticatesPeers() throws {
        guard let selfIdentity = EngineControlPeerAuthenticator.currentProcessIdentity(),
              selfIdentity.codeSignatureValid,
              let selfSigningID = selfIdentity.signingIdentifier else {
            throw XCTSkip("Test host process lacks a valid code signature")
        }

        let tempDir = URL(fileURLWithPath: "/tmp", isDirectory: true)
            .appendingPathComponent("mi-ctrl-\(getpid())-\(UUID().uuidString.prefix(6))", isDirectory: true)
        let socketURL = tempDir.appendingPathComponent("c.sock")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        final class CallLog: @unchecked Sendable {
            private let lock = NSLock()
            private var ops: [EngineControlOperation] = []
            func append(_ op: EngineControlOperation) { lock.withLock { ops.append(op) } }
            var operations: [EngineControlOperation] { lock.withLock { ops } }
        }

        // 1. Authorized peer policy matching the current test runner process.
        let allowedPolicy = EngineControlPeerPolicy.forServerIdentity(
            selfIdentity,
            expectedUID: geteuid(),
            allowedSigningIdentifiers: [selfSigningID]
        )
        let allowedLog = CallLog()
        let allowedServer = EngineControlServer(socketURL: socketURL, policy: allowedPolicy) { req in
            allowedLog.append(req.operation)
            let status = EngineStatusResponse(
                pid: getpid(),
                protocolVersion: MixedInputEngineXPC.protocolVersion,
                engineKind: "neural",
                isReady: true,
                probeOK: req.runProbe ? true : nil
            )
            return EngineControlResponse(
                requestID: req.requestID,
                ok: true,
                status: req.operation == .userMemoryDidChange ? nil : status
            )
        }
        XCTAssertTrue(allowedServer.start(), "Control server must start on temporary 0700 socket directory")

        // Verify directory 0700 and socket 0600 permissions.
        var dirStat = stat()
        XCTAssertEqual(Darwin.lstat(tempDir.path, &dirStat), 0)
        XCTAssertEqual(dirStat.st_mode & 0o777, 0o700, "Control socket directory must have 0700 permissions")

        var sockStat = stat()
        XCTAssertEqual(Darwin.lstat(socketURL.path, &sockStat), 0)
        XCTAssertEqual(sockStat.st_mode & 0o777, 0o600, "Control socket file must have 0600 permissions")

        let statusResp = EngineControlClient.fetchStatus(runProbe: true, timeoutSeconds: 3.0, socketURL: socketURL)
        XCTAssertEqual(statusResp?.engineKind, "neural")
        XCTAssertEqual(statusResp?.probeOK, true)

        let reloadResp = EngineControlClient.reloadEngine(timeoutSeconds: 3.0, socketURL: socketURL)
        XCTAssertEqual(reloadResp?.isReady, true)

        XCTAssertTrue(EngineControlClient.notifyUserMemoryDidChange(timeoutSeconds: 3.0, socketURL: socketURL))
        XCTAssertEqual(allowedLog.operations, [.status, .reloadEngine, .userMemoryDidChange])
        allowedServer.stop()

        // 2. Non-matching peer (test runner against strict production policy allowing only MixedInput identifiers)
        // must be rejected before the handler is ever invoked.
        let strictLog = CallLog()
        let strictPolicy = EngineControlPeerPolicy(
            expectedUID: geteuid(),
            allowedSigningIdentifiers: EngineControlPeerPolicy.defaultAllowedSigningIdentifiers,
            requiredTeamIdentifier: "NONMATCHINGTEAM",
            requiredLeafCertificateSHA256: nil,
            allowAdHocMatchingIdentifier: false
        )
        let strictServer = EngineControlServer(socketURL: socketURL, policy: strictPolicy) { req in
            strictLog.append(req.operation)
            return EngineControlResponse(requestID: req.requestID, ok: true)
        }
        XCTAssertTrue(strictServer.start())
        defer { strictServer.stop() }

        XCTAssertNil(EngineControlClient.fetchStatus(runProbe: false, timeoutSeconds: 1.0, socketURL: socketURL))
        XCTAssertNil(EngineControlClient.reloadEngine(timeoutSeconds: 1.0, socketURL: socketURL))
        XCTAssertFalse(EngineControlClient.notifyUserMemoryDidChange(timeoutSeconds: 1.0, socketURL: socketURL))
        XCTAssertTrue(strictLog.operations.isEmpty, "Unauthorized peers must be rejected before invoking control handlers")
    }

    func testLegacyDistributedNotificationsDoNotTriggerControlServerOrBroadcastStatus() {
        let tempDir = URL(fileURLWithPath: "/tmp", isDirectory: true)
            .appendingPathComponent("mi-dnc-\(getpid())-\(UUID().uuidString.prefix(6))", isDirectory: true)
        let socketURL = tempDir.appendingPathComponent("c.sock")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var n = 0
            func inc() { lock.withLock { n += 1 } }
            var value: Int { lock.withLock { n } }
        }

        let handlerCalls = Counter()
        let server = EngineControlServer(socketURL: socketURL) { req in
            handlerCalls.inc()
            return EngineControlResponse(requestID: req.requestID, ok: true)
        }
        XCTAssertTrue(server.start())
        defer { server.stop() }

        // Post isolated test-scoped notifications (avoiding live host MixedInput processes during unit tests)
        // to confirm EngineControlServer only dispatches requests arriving over its authenticated UNIX socket.
        let center = DistributedNotificationCenter.default()
        let reqID = UUID().uuidString
        center.postNotificationName(
            Notification.Name("io.mixedinput.test.unauthenticatedControlProbe"),
            object: reqID,
            userInfo: ["tab": "models", "autoDownload": true],
            deliverImmediately: true
        )

        RunLoop.current.run(until: Date().addingTimeInterval(0.1))
        XCTAssertEqual(handlerCalls.value, 0, "DistributedNotificationCenter must never trigger EngineControlServer")
    }
    #endif

    func testSourceCodeGuardsAgainstUnauthenticatedControlNotificationsAndAutoDownload() throws {
        let root = PropertyTestHelpers.repoRootURL()

        let engineRuntimeSrc = try String(
            contentsOf: root.appendingPathComponent("macos/Sources/MixedInputEngine/EngineRuntime.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(
            engineRuntimeSrc.contains("DistributedNotificationCenter"),
            "EngineRuntime must not register DistributedNotificationCenter observers or broadcast status replies"
        )
        XCTAssertFalse(engineRuntimeSrc.contains("io.mixedinput.reloadEngine"))
        XCTAssertFalse(engineRuntimeSrc.contains("io.mixedinput.engineStatus"))
        XCTAssertFalse(engineRuntimeSrc.contains("io.mixedinput.userMemoryDidChange"))
        XCTAssertTrue(engineRuntimeSrc.contains("EngineControlServer"))
        XCTAssertTrue(engineRuntimeSrc.contains("EngineReloadCoordinator"))

        let managerAppSrc = try String(
            contentsOf: root.appendingPathComponent("macos/Sources/MixedInputManager/ManagerApp.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(
            managerAppSrc.contains("autoDownload"),
            "ManagerApp must not read autoDownload from io.mixedinput.openManagerTab"
        )
        XCTAssertFalse(
            managerAppSrc.contains("--auto-download"),
            "ManagerApp must not trigger automatic downloads from launch arguments"
        )
        XCTAssertFalse(
            managerAppSrc.contains("startDownload("),
            "ManagerApp must leave model download initiation to explicit user clicks in ModelManagerView"
        )

        let appDelegateSrc = try String(
            contentsOf: root.appendingPathComponent("macos/Sources/MixedInputApp/AppDelegate.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(appDelegateSrc.contains("autoDownload"))
        XCTAssertFalse(appDelegateSrc.contains("--auto-download"))

        let personalLexiconSrc = try String(
            contentsOf: root.appendingPathComponent("macos/Sources/MixedInputManager/PersonalLexiconStore.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(personalLexiconSrc.contains("DistributedNotificationCenter"))
        XCTAssertTrue(personalLexiconSrc.contains("EngineControlClient.notifyUserMemoryDidChange"))
    }
}
