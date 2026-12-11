import XCTest
@testable import MixedCore

final class EngineXPCTests: XCTestCase {
    func testDecodeRequestAndResponseCodableRoundTrip() throws {
        let ctx = TypingContext(
            precedingText: "外面正在下",
            frontmostBundleID: "com.microsoft.VSCode",
            appPrior: .englishHeavy,
            isSecureField: false,
            workspaceCollidingTokens: ["api", "xpc"]
        )
        let req = EngineDecodeRequest(
            rawCode: "yu",
            context: ctx,
            limit: 63,
            includePrefixes: true
        )
        let reqData = try JSONEncoder().encode(req)
        let decodedReq = try JSONDecoder().decode(EngineDecodeRequest.self, from: reqData)
        XCTAssertEqual(decodedReq, req)

        let cand = Candidate(
            text: "雨",
            rawCode: "yu",
            score: -1.25,
            source: .neuralRescorer,
            segments: [DecodedSegment(rawSlice: "yu", text: "雨", isEnglish: false)],
            consumedCodeLength: 2
        )
        let resp = EngineDecodeResponse(candidates: [cand])
        let respData = try JSONEncoder().encode(resp)
        let decodedResp = try JSONDecoder().decode(EngineDecodeResponse.self, from: respData)
        XCTAssertEqual(decodedResp, resp)
    }

    func testSettingsAndStatusCodableRoundTrip() throws {
        let settings = AppSettingsSnapshot(
            enablePanguSpacing: false,
            enableSmartAutoSpace: true,
            enableContextPunctuation: true,
            enableShiftToggleEnglish: false,
            enableFuzzyTyping: true,
            enablePunctuationTapFlip: false,
            enableFrictionLogging: true
        )
        let sData = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(AppSettingsSnapshot.self, from: sData), settings)

        let status = EngineStatusResponse(
            pid: 4242,
            protocolVersion: MixedInputEngineXPC.protocolVersion,
            engineKind: "neural",
            isReady: true
        )
        let stData = try JSONEncoder().encode(status)
        XCTAssertEqual(try JSONDecoder().decode(EngineStatusResponse.self, from: stData), status)
    }

    #if os(macOS)
    func testEmergencyFallbackProducesRawCandidate() {
        let fallback = EngineXPCClient.emergencyFallback(rawCode: "nihk")
        XCTAssertEqual(fallback.count, 1)
        XCTAssertEqual(fallback[0].text, "nihk")
        XCTAssertEqual(fallback[0].consumedCodeLength, 4)
        XCTAssertTrue(EngineXPCClient.emergencyFallback(rawCode: "").isEmpty)
    }
    #endif

    func testContextProviderClearsGhostBufferOnBackspaceAppSwitchTimeoutAndEmptyIMK() {
        final class FakeClock: @unchecked Sendable {
            var now: TimeInterval = 1_000.0
        }
        let clock = FakeClock()
        let provider = ContextProvider(maxLength: 64, sessionTimeoutSeconds: 15.0, nowProvider: { clock.now })

        // 1. Backspace synchronizes local fallback buffer so deleted classical poetry never leaks into new words
        provider.appendCommittedText("此恨绵绵无绝期", bundleID: "com.test.AppA")
        provider.deleteLastCharacters(7)
        let afterDelete = provider.captureContext(bundleIDOverride: "com.test.AppA", imkPrecedingReader: { nil })
        XCTAssertEqual(afterDelete.precedingText, "")

        // 2. Partial backspace keeps only surviving prefix
        provider.appendCommittedText("外面正在下", bundleID: "com.test.AppA")
        provider.deleteLastCharacters(2)
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppA", imkPrecedingReader: { nil }).precedingText, "外面正")

        // 3. Switching frontmost application immediately invalidates session buffer
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 4. Idle timeout (>15s) expires stale session context
        provider.appendCommittedText("陈旧句子", bundleID: "com.test.AppB")
        clock.now += 20.0
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 5. Explicit empty IMK substring (cursor at position 0) clears stale sessionBuffer
        provider.appendCommittedText("残留文本", bundleID: "com.test.AppB")
        let emptyIMK = provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { "" })
        XCTAssertEqual(emptyIMK.precedingText, "")
        XCTAssertEqual(provider.captureContext(bundleIDOverride: "com.test.AppB", imkPrecedingReader: { nil }).precedingText, "")

        // 6. Multiline preceding text keeps only the active trailing line
        XCTAssertEqual(ContextProvider.normalizePrecedingLine("第一行古诗\n第二行实际"), "第二行实际")
    }
}
