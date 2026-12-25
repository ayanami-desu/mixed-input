import Foundation
#if os(Linux)
import CSQLite3
#else
import SQLite3
#endif
#if os(macOS)
import Darwin
#endif
import XCTest
@testable import MixedCore

enum PropertyTestHelpers {
    static func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
    }

    static func loadXiaoheScheme() throws -> ShuangpinScheme {
        try ShuangpinScheme.load(from: repoRootURL().appendingPathComponent("config/shuangpin/xiaohe.json"))
    }

    static func loadSwiftSources(inRelativeDir relativeDir: String) throws -> String {
        let dirURL = repoRootURL().appendingPathComponent(relativeDir)
        let swiftFiles = try FileManager.default
            .contentsOfDirectory(at: dirURL, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        return try swiftFiles
            .map { try String(contentsOf: $0, encoding: .utf8) }
            .joined(separator: "\n")
    }
}

final class LockedBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: Value

    init(_ value: Value) {
        self.storage = value
    }

    var value: Value {
        get { lock.withLock { storage } }
        set { lock.withLock { storage = newValue } }
    }

    func withLock<R>(_ body: (inout Value) -> R) -> R {
        lock.withLock { body(&storage) }
    }
}

final class SessionDriver {
    let host: InputSessionHost
    let sessionID: String
    var generation: UInt64
    var sequence: UInt64 = 0
    var pageSize: Int
    var collectTimings: Bool

    init(
        host: InputSessionHost,
        sessionID: String = "test-session",
        generation: UInt64 = 1,
        pageSize: Int = 7,
        collectTimings: Bool = false
    ) {
        self.host = host
        self.sessionID = sessionID
        self.generation = generation
        self.pageSize = pageSize
        self.collectTimings = collectTimings
    }

    @discardableResult
    func sendKey(
        keyCode: UInt16 = 0,
        chars: String = "",
        charsIgnoringModifiers: String? = nil,
        modifiers: KeyEventModifiers = [],
        context: TypingContext? = nil,
        pageSize: Int? = nil,
        firstRowSize: Int? = nil,
        generation: UInt64? = nil,
        sequence explicitSeq: UInt64? = nil,
        collectTimings: Bool? = nil
    ) -> ShellActionResponse {
        let seq = explicitSeq ?? { self.sequence += 1; return self.sequence }()
        return host.handleKeyEvent(
            ShellKeyEvent(
                sessionID: sessionID,
                generation: generation ?? self.generation,
                sequence: seq,
                kind: .keyDown,
                keyCode: keyCode,
                characters: chars,
                charactersIgnoringModifiers: charsIgnoringModifiers ?? chars.lowercased(),
                modifiers: modifiers,
                pageSize: pageSize ?? self.pageSize,
                firstRowSize: firstRowSize,
                context: context,
                collectTimings: collectTimings ?? self.collectTimings
            )
        )
    }
}

extension XCTestCase {
    func repoRootURL() -> URL { PropertyTestHelpers.repoRootURL() }

    func loadXiaoheScheme() throws -> ShuangpinScheme { try PropertyTestHelpers.loadXiaoheScheme() }

    func makeTempDir(_ prefix: String = "mixed-test") throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func makeCandidate(
        _ text: String,
        rawCode: String,
        score: Double = 0.0,
        source: CandidateSource = .lexicon,
        isEnglish: Bool = false,
        isProperNoun: Bool = false,
        isUserHotword: Bool = false,
        fuzzyPenalty: Double = 0.0,
        consumedCodeLength: Int? = nil,
        rawSlice: String? = nil
    ) -> Candidate {
        let consumed = consumedCodeLength ?? rawCode.count
        return Candidate(
            text: text,
            rawCode: rawCode,
            score: score,
            source: source,
            segments: [DecodedSegment(
                rawSlice: rawSlice ?? rawCode,
                text: text,
                isEnglish: isEnglish,
                isProperNoun: isProperNoun,
                isUserHotword: isUserHotword
            )],
            consumedCodeLength: consumed,
            fuzzyPenalty: fuzzyPenalty
        )
    }

    func makeFsaCandidate(
        text: String,
        score: Double,
        lexScore: Double = 0.0,
        hasEn: Bool = false,
        consumed: Int,
        nEdits: UInt8 = 0,
        isUserHotword: Bool = false,
        isExactUserHotword: Bool = false
    ) -> NeuralEngine.FsaCandidate {
        let stats = PooledCandidate.structuralStats(of: text)
        return NeuralEngine.FsaCandidate(
            text: text,
            decoderScore: score,
            lexScore: lexScore,
            hasEn: hasEn || stats.hasEn,
            nSwitches: stats.nSwitches,
            nSpaces: stats.nSpaces,
            cnRatio: stats.cnRatio,
            consumedCodeLength: consumed,
            isUserHotword: isUserHotword,
            isExactUserHotword: isExactUserHotword,
            nEdits: nEdits
        )
    }

    func makePooledCandidate(
        _ text: String,
        consumed: Int,
        s1: Double? = nil,
        s2: Double? = nil,
        beamLexScore: Double = 0.0,
        lexLogP: Double? = nil,
        edits: Int = 0,
        origin: CandidateOrigin = .beam,
        user: CandidateUserSignals = .empty,
        segments: [DecodedSegment] = [],
        hasEn: Bool? = nil,
        hasUnknownEn: Bool = false,
        latticeRank: Int? = nil
    ) -> PooledCandidate {
        let stats = PooledCandidate.structuralStats(of: text)
        return PooledCandidate(
            text: text,
            key: text.lowercased(),
            segments: segments,
            consumed: consumed,
            s1: s1,
            s2: s2,
            beamLexScore: beamLexScore,
            lexLogP: lexLogP,
            edits: edits,
            origin: origin,
            user: user,
            hasEn: hasEn ?? stats.hasEn,
            hasUnknownEn: hasUnknownEn,
            cnRatio: stats.cnRatio,
            nSwitches: stats.nSwitches,
            nSpaces: stats.nSpaces,
            latticeRank: latticeRank
        )
    }

    func collectTestProposals(
        rawBeamCands: [NeuralEngine.FsaCandidate],
        fallbackFullSpan: [Candidate] = [],
        rawCode: String,
        context: TypingContext = TypingContext(),
        memSnap: UserMemorySnapshot = UserMemory().snapshot(),
        hasUnknownEn: (String) -> Bool = { _ in false },
        alignWithLattice: (String) -> (score: Double, lexScore: Double)? = { _ in nil }
    ) -> [PooledCandidate] {
        CandidatePoolBuilder.collect(
            rawBeamCands: rawBeamCands,
            fallbackFullSpan: fallbackFullSpan,
            rawCode: rawCode,
            rawLower: rawCode.lowercased(),
            context: context,
            memSnap: memSnap,
            formatter: MixedTextFormatter(),
            resolveCasing: { text, _ in text },
            isMalformedEn: { _ in false },
            hasUnknownEn: hasUnknownEn,
            alignWithLattice: alignWithLattice
        )
    }

    func selectTestRescorerBatch(
        proposals: [PooledCandidate],
        budget: Int = 8,
        rawCode: String,
        context: TypingContext = TypingContext(),
        memSnap: UserMemorySnapshot = UserMemory().snapshot(),
        fallbackTopIsFuzzy: Bool = false,
        allowRescorer: Bool = true
    ) -> RescorerBatchSelector.Selection {
        RescorerBatchSelector.select(
            proposals: proposals,
            budget: budget,
            rawCode: rawCode,
            rawLower: rawCode.lowercased(),
            context: context,
            memSnap: memSnap,
            fallbackTopIsFuzzy: fallbackTopIsFuzzy,
            allowRescorer: allowRescorer
        )
    }

    func routeKey(
        keyCode: UInt16,
        characters: String = "",
        hasCommandControlOption: Bool = false,
        isComposing: Bool = true,
        rawBufferLastChar: Character? = "u",
        candidateCount: Int = 23,
        selectedIndex: Int = 0,
        pageSize: Int = 5,
        firstRowSize: Int? = nil,
        isCapsLockOn: Bool = false,
        isExpanded: Bool = false,
        hasShift: Bool = false,
        hasControl: Bool = false,
        hasOption: Bool = false,
        charactersIgnoringModifiers: String = "",
        allowHyphenInToken: Bool = false,
        isCursorAtEnd: Bool = true
    ) -> CompositionKeyAction {
        CompositionKeyRouter.route(
            keyCode: keyCode,
            characters: characters,
            hasCommandControlOption: hasCommandControlOption,
            isComposing: isComposing,
            rawBufferLastChar: rawBufferLastChar,
            candidateCount: candidateCount,
            selectedIndex: selectedIndex,
            pageSize: pageSize,
            firstRowSize: firstRowSize,
            isCapsLockOn: isCapsLockOn,
            isExpanded: isExpanded,
            hasShift: hasShift,
            hasControl: hasControl,
            hasOption: hasOption,
            charactersIgnoringModifiers: charactersIgnoringModifiers,
            allowHyphenInToken: allowHyphenInToken,
            isCursorAtEnd: isCursorAtEnd
        )
    }

    func seedUserFreqRecords(_ records: [UserWordRecord], into db: OpaquePointer?) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        var stmt: OpaquePointer?
        XCTAssertEqual(
            sqlite3_prepare_v2(db, "INSERT INTO user_freq (raw_code, selected_text, count, last_used_ts, category) VALUES (?, ?, ?, ?, ?);", -1, &stmt, nil),
            SQLITE_OK
        )
        defer { sqlite3_finalize(stmt) }
        for rec in records {
            sqlite3_reset(stmt)
            sqlite3_clear_bindings(stmt)
            _ = rec.rawCode.withCString { sqlite3_bind_text(stmt, 1, $0, -1, transient) }
            _ = rec.text.withCString { sqlite3_bind_text(stmt, 2, $0, -1, transient) }
            sqlite3_bind_int64(stmt, 3, Int64(rec.count))
            sqlite3_bind_int64(stmt, 4, rec.lastUsedTs)
            sqlite3_bind_int(stmt, 5, UserMemoryCategory.classify(rec.text).rawValue)
            XCTAssertEqual(sqlite3_step(stmt), SQLITE_DONE)
        }
    }
}

final class StubInputEngine: InputEngine, @unchecked Sendable {
    struct FeedbackCall: Equatable {
        let rawCode: String
        let chosenText: String
        let skippedTopTexts: [String]
    }

    let lock = NSLock()
    private let cacheIdentity: UInt?
    private var defaultDelayMs: Int
    private var delayByBucket: [InputSessionHost.DecodeLengthBucket: Int]
    private let delayByCode: [String: Int]
    private let map: [String: [Candidate]]
    private let customHandler: (@Sendable (String) -> [Candidate])?
    var decodeGate: DispatchSemaphore?
    var decodeEntered = DispatchSemaphore(value: 0)
    var decodedCodes: [String] = []
    var observedQoSRaw: [UInt32] = []
    private var _recordedFeedbacks: [FeedbackCall] = []
    private var _revertedFeedbacks: [FeedbackCall] = []
    private var _forgotten: [(String, String)] = []
    private var _prewarmedContexts: [String] = []
    private var _observedTopicTexts: [String] = []

    init(
        identity: UInt? = nil,
        delayMs: Int = 0,
        delayByBucket: [InputSessionHost.DecodeLengthBucket: Int] = [:],
        delayByCode: [String: Int] = [:],
        map: [String: [Candidate]] = [:],
        handler: (@Sendable (String) -> [Candidate])? = nil
    ) {
        self.cacheIdentity = identity
        self.defaultDelayMs = delayMs
        self.delayByBucket = delayByBucket
        self.delayByCode = delayByCode
        self.map = map
        self.customHandler = handler
    }

    var cacheVersion: EngineCacheVersion? {
        cacheIdentity.map { EngineCacheVersion(engineIdentity: $0, memoryVersion: 1, lexiconVersion: 1) }
    }

    var recordedFeedbacks: [FeedbackCall] { lock.withLock { _recordedFeedbacks } }
    var revertedFeedbacks: [FeedbackCall] { lock.withLock { _revertedFeedbacks } }
    var forgotten: [(String, String)] { lock.withLock { _forgotten } }
    var prewarmedContexts: [String] { lock.withLock { _prewarmedContexts } }
    var observedTopicTexts: [String] { lock.withLock { _observedTopicTexts } }

    func setDelay(ms: Int, for bucket: InputSessionHost.DecodeLengthBucket) {
        lock.withLock { delayByBucket[bucket] = ms }
    }

    func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
        let bucket = InputSessionHost.DecodeLengthBucket.bucket(forLength: rawCode.count)
        let delayMs: Int = lock.withLock {
            decodedCodes.append(rawCode)
            #if os(macOS)
            observedQoSRaw.append(qos_class_self().rawValue)
            #endif
            return delayByCode[rawCode] ?? delayByBucket[bucket] ?? defaultDelayMs
        }
        decodeEntered.signal()
        if let gate = decodeGate {
            _ = gate.wait(timeout: .now() + 2.0)
        }
        if delayMs > 0 {
            Thread.sleep(forTimeInterval: Double(delayMs) / 1000.0)
        }
        if let customHandler {
            return Array(customHandler(rawCode).prefix(limit))
        }
        if let cands = map[rawCode] {
            return Array(cands.prefix(limit))
        }
        return [
            Candidate(
                text: rawCode,
                rawCode: rawCode,
                score: 0.0,
                source: .lexicon,
                segments: [DecodedSegment(rawSlice: rawCode, text: rawCode, isEnglish: true)],
                consumedCodeLength: rawCode.count
            )
        ]
    }

    func recordSelection(rawCode: String, selectedText: String) {
        lock.withLock { _recordedFeedbacks.append(FeedbackCall(rawCode: rawCode, chosenText: selectedText, skippedTopTexts: [])) }
    }

    func recordSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        lock.withLock { _recordedFeedbacks.append(FeedbackCall(rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts)) }
    }

    func revertSelectionWithFeedback(
        rawCode: String,
        chosenText: String,
        skippedTopTexts: [String],
        precedingText: String,
        appPrior: AppLanguagePrior
    ) {
        lock.withLock { _revertedFeedbacks.append(FeedbackCall(rawCode: rawCode, chosenText: chosenText, skippedTopTexts: skippedTopTexts)) }
    }

    func forgetSelection(rawCode: String, selectedText: String) {
        lock.withLock { _forgotten.append((rawCode, selectedText)) }
    }

    func prewarmContext(_ precedingText: String) {
        lock.withLock { _prewarmedContexts.append(precedingText) }
    }

    func observeTopicText(_ text: String) {
        lock.withLock { _observedTopicTexts.append(text) }
    }
}

#if os(macOS)
class HostBackedXPCHandler: NSObject, MixedInputEngineXPCProtocol, @unchecked Sendable {
    var host: InputSessionHost!
    let pidValue: Int32
    let engineKind: String

    init(host: InputSessionHost? = nil, pidValue: Int32 = getpid(), engineKind: String = "mock") {
        self.host = host
        self.pidValue = pidValue
        self.engineKind = engineKind
        super.init()
    }

    func statusResponse() -> EngineStatusResponse {
        EngineStatusResponse(pid: pidValue, protocolVersion: MixedInputEngineXPC.protocolVersion, engineKind: engineKind, isReady: true)
    }

    func ping(reply: @escaping @Sendable (Data) -> Void) {
        reply((try? JSONEncoder().encode(statusResponse())) ?? Data())
    }

    func handleKeyEvent(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(ShellKeyEvent.self, from: requestData) else { reply(Data()); return }
        reply((try? JSONEncoder().encode(host.handleKeyEvent(req))) ?? Data())
    }

    func awaitCandidates(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(AwaitCandidatesRequest.self, from: requestData) else { reply(Data()); return }
        host.awaitCandidatesAsync(req) { resp in
            reply((try? JSONEncoder().encode(resp)) ?? Data())
        }
    }

    func handleSessionCommand(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(SessionCommandRequest.self, from: requestData) else { reply(Data()); return }
        reply((try? JSONEncoder().encode(host.handleSessionCommand(req))) ?? Data())
    }

    func notifySessionLifecycle(requestData: Data) {
        guard let notif = try? JSONDecoder().decode(SessionLifecycleNotification.self, from: requestData) else { return }
        host.notifyLifecycle(notif)
    }

    func updateSettings(settingsData: Data) {
        guard let settings = try? JSONDecoder().decode(AppSettingsSnapshot.self, from: settingsData) else { return }
        host.updateSettings(settings)
    }

    func reloadEngine(reply: @escaping @Sendable (Data) -> Void) {
        ping(reply: reply)
    }
}

final class SingleHandlerXPCDelegate: NSObject, NSXPCListenerDelegate {
    let handler: MixedInputEngineXPCProtocol
    init(handler: MixedInputEngineXPCProtocol) { self.handler = handler }
    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
        newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
        newConnection.exportedObject = handler
        newConnection.resume()
        return true
    }
}

func makeAnonymousXPCListener(handler: MixedInputEngineXPCProtocol) -> (listener: NSXPCListener, delegate: SingleHandlerXPCDelegate) {
    let delegate = SingleHandlerXPCDelegate(handler: handler)
    let listener = NSXPCListener.anonymous()
    listener.delegate = delegate
    listener.resume()
    return (listener, delegate)
}
#endif

/// Process-wide shared fixture for live CoreML `NeuralEngine` / `NeuralRescorer` tests.
/// Loads the canonical production models ONCE per test run and exposes cheap `.rebinding(...)`
/// instances with isolated `LexiconStore` and `UserMemory`, eliminating repeated CoreML cold loads
/// and preventing random-UUID temporary paths from leaking gigabytes of E5 bundle caches.
final class LiveNeuralTestFixtures: @unchecked Sendable {
    static let shared = LiveNeuralTestFixtures()

    let mmapLexicon: MmapLexicon?
    let scheme: ShuangpinScheme?
    let baseEngine: NeuralEngine?
    let phoneticMap: [Character: Set<String>]

    var rescorer: NeuralRescorer? {
        baseEngine?.rescorer
    }

    private init() {
        let appSupport = SettingsStore.appSupportDirectory
        let lexURL = appSupport.appendingPathComponent("lexicon.bin")
        let modelsDir = appSupport.appendingPathComponent("models/neural", isDirectory: true)
        guard FileManager.default.fileExists(atPath: lexURL.path),
              FileManager.default.fileExists(atPath: modelsDir.appendingPathComponent("decoder.mlmodelc").path),
              let mmap = MmapLexicon(url: lexURL),
              let scheme = try? PropertyTestHelpers.loadXiaoheScheme() else {
            self.mmapLexicon = nil
            self.scheme = nil
            self.baseEngine = nil
            self.phoneticMap = [:]
            return
        }
        let pMap = mmap.buildSingleCharPhoneticMap()
        let lex = LexiconStore()
        lex.setPhoneticMap(pMap)
        let mem = UserMemory()
        let fallback = LexiconEngine(scheme: scheme, lexicon: lex, mmapLexicon: mmap, userMemory: mem)
        self.mmapLexicon = mmap
        self.scheme = scheme
        self.phoneticMap = pMap
        self.baseEngine = NeuralEngine(
            modelDirectory: modelsDir,
            fallback: fallback,
            userMemory: mem,
            enableSubEditBeam: true,
            strictAssets: true
        )
    }

    func makeEngine(
        hotwords: [UserHotword] = [],
        enableFuzzyTyping: Bool = true,
        enableSubEditBeam: Bool = true
    ) -> NeuralEngine? {
        guard let base = baseEngine, let mmap = mmapLexicon, let scheme = scheme else {
            return nil
        }
        let lex = LexiconStore()
        lex.setPhoneticMap(phoneticMap)
        if !hotwords.isEmpty {
            lex.loadHotwords(hotwords)
        }
        let mem = UserMemory()
        let fallback = LexiconEngine(
            scheme: scheme,
            lexicon: lex,
            mmapLexicon: mmap,
            userMemory: mem,
            enableFuzzyTyping: enableFuzzyTyping
        )
        return base.rebinding(
            fallback: fallback,
            userMemory: mem,
            enableSubEditBeam: enableSubEditBeam
        )
    }
}
