import Foundation
import MixedCore
import os
#if canImport(CoreML)
@preconcurrency import CoreML
#endif

// MARK: - Mode 6: Interaction (Real Mach XPC + InputSessionHost + Live NeuralEngine)

private struct InteractionLengthBucket: Codable {
    let bucket: String
    let count: Int
    let p50_ms: Double
    let p95_ms: Double
    let max_ms: Double
    let over_1_frame: Int
}

private struct InteractionSummary: Codable {
    let mode: String
    let total_cases: Int
    let total_keystrokes: Int
    let candidate_limit: Int
    let gap_ms: Int
    let stress_enabled: Bool
    let stress_threads: Int
    let stress_ane_enabled: Bool
    let cold_handshake_ms: Double
    let first_keystroke_ms: Double
    let echo_p50_ms: Double
    let echo_p95_ms: Double
    let echo_max_ms: Double
    let candidate_paint_p50_ms: Double
    let candidate_paint_p95_ms: Double
    let candidate_paint_max_ms: Double
    let candidates_pending_pct: Double
    let barrier_wait_count: Int
    let barrier_wait_p95_ms: Double
    let e2e_xpc_p50_ms: Double
    let e2e_xpc_p95_ms: Double
    let e2e_xpc_p99_ms: Double
    let e2e_xpc_max_ms: Double
    let xpc_ipc_codec_p50_us: Double
    let xpc_ipc_codec_p95_us: Double
    let xpc_ipc_codec_max_us: Double
    let host_overhead_p50_us: Double
    let host_overhead_p95_us: Double
    let engine_decode_p50_ms: Double
    let engine_decode_p95_ms: Double
    let engine_decode_p99_ms: Double
    let stage1_ane_p50_us: Double
    let stage1_ane_p95_us: Double
    let active_stage1_ane_p50_us: Double
    let active_stage1_ane_p95_us: Double
    let stage1_beam_p50_us: Double
    let rescorer_p50_us: Double
    let rescorer_p95_us: Double
    let active_rescorer_p50_us: Double
    let active_rescorer_p95_us: Double
    let rescorer_skipped_pct: Double
    let rescorer_bucket_hits: [String: Int]
    let rescorer_bucket_hits_with_ctx: [String: Int]
    let rescorer_bucket_hits_empty_ctx: [String: Int]
    let post_rank_p50_us: Double
    let prefix_p50_us: Double
    let over_1_frame_count: Int
    let over_1_frame_pct: Double
    let over_2_frames_count: Int
    let over_2_frames_pct: Double
    let avg_response_candidates: Double
    let max_response_candidates: Int
    let avg_response_json_bytes: Double
    let max_response_json_bytes: Int
    let burst_p50_ms: Double
    let burst_p95_ms: Double
    let burst_max_ms: Double
    let burst_lock_wait_p95_us: Double
    let backspace_keystrokes: Int
    let backspace_e2e_p50_ms: Double
    let backspace_e2e_p95_ms: Double
    let backspace_e2e_max_ms: Double
    let backspace_decode_p50_us: Double
    let backspace_cache_hit_pct: Double
    let length_buckets: [InteractionLengthBucket]
    let engine_diagnostics: EngineDiagnostics
}

#if os(macOS)
private final class BenchXPCServiceHandler: NSObject, MixedInputEngineXPCProtocol, @unchecked Sendable {
    let host: InputSessionHost
    let engineKind: String
    private let statsLock = NSLock()
    var responseByteSizes: [Int] = []

    init(host: InputSessionHost, engineKind: String) {
        self.host = host
        self.engineKind = engineKind
    }

    func ping(reply: @escaping @Sendable (Data) -> Void) {
        let status = EngineStatusResponse(
            pid: getpid(),
            protocolVersion: MixedInputEngineXPC.protocolVersion,
            engineKind: engineKind,
            isReady: true
        )
        reply((try? JSONEncoder().encode(status)) ?? Data())
    }

    func handleKeyEvent(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(ShellKeyEvent.self, from: requestData) else {
            reply(Data())
            return
        }
        let resp = host.handleKeyEvent(req)
        let data = (try? JSONEncoder().encode(resp)) ?? Data()
        statsLock.withLock {
            responseByteSizes.append(data.count)
        }
        reply(data)
    }

    func awaitCandidates(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(AwaitCandidatesRequest.self, from: requestData) else {
            reply(Data())
            return
        }
        host.awaitCandidatesAsync(req) { [weak self] resp in
            let data = (try? JSONEncoder().encode(resp)) ?? Data()
            self?.statsLock.withLock {
                self?.responseByteSizes.append(data.count)
            }
            reply(data)
        }
    }

    func handleSessionCommand(requestData: Data, reply: @escaping @Sendable (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(SessionCommandRequest.self, from: requestData) else {
            reply(Data())
            return
        }
        let resp = host.handleSessionCommand(req)
        reply((try? JSONEncoder().encode(resp)) ?? Data())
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

private final class BenchXPCListenerDelegate: NSObject, NSXPCListenerDelegate {
    let handler: BenchXPCServiceHandler

    init(handler: BenchXPCServiceHandler) {
        self.handler = handler
    }

    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
        newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
        newConnection.exportedObject = handler
        newConnection.resume()
        return true
    }
}

private final class InteractionStressHarness: @unchecked Sendable {
    private let stateLock = NSLock()
    private var _shouldStop = false
    private var _stopped = false
    private var _cpuSink: UInt64 = 0
    private var _aneIterations: UInt64 = 0
    private let group = DispatchGroup()

    let cpuThreadCount: Int
    let aneEnabled: Bool

    var aneIterations: UInt64 {
        stateLock.withLock { _aneIterations }
    }

    private var shouldStop: Bool {
        stateLock.withLock { _shouldStop }
    }

    private init(cpuThreadCount: Int, aneEnabled: Bool) {
        self.cpuThreadCount = cpuThreadCount
        self.aneEnabled = aneEnabled
    }

    static func start(cpuThreads: Int, modelsDirPath: String?) -> InteractionStressHarness {
        #if canImport(CoreML)
        var aneModel: MLModel?
        var aneProvider: MLDictionaryFeatureProvider?
        if let modelsDirPath {
            let decoderURL = URL(fileURLWithPath: modelsDirPath, isDirectory: true)
                .appendingPathComponent("decoder.mlmodelc")
            if FileManager.default.fileExists(atPath: decoderURL.path) {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .cpuAndNeuralEngine
                if let loaded = try? MLModel(contentsOf: decoderURL, configuration: cfg) {
                    let inDesc = loaded.modelDescription.inputDescriptionsByName
                    let outDesc = loaded.modelDescription.outputDescriptionsByName
                    let encShape = inDesc["enc_ids"]?.multiArrayConstraint?.shape
                    let modeShape = outDesc["mode_logp"]?.multiArrayConstraint?.shape
                    let encLen = (encShape?.count ?? 0) >= 2 ? encShape![1].intValue : 128
                    let maxKeys = (modeShape?.count ?? 0) >= 2 ? modeShape![1].intValue : 64
                    let maxCtx = max(0, encLen - 1 - maxKeys)
                    if let encArr = try? MLMultiArray(shape: [1, NSNumber(value: encLen)], dataType: .int32),
                       let shArr = try? MLMultiArray(shape: [1, NSNumber(value: encLen)], dataType: .int32),
                       let pbArr = try? MLMultiArray(shape: [1, 1, 1, NSNumber(value: encLen)], dataType: .float32),
                       let provider = try? MLDictionaryFeatureProvider(dictionary: [
                           "enc_ids": MLFeatureValue(multiArray: encArr),
                           "shift_ids": MLFeatureValue(multiArray: shArr),
                           "pad_bias": MLFeatureValue(multiArray: pbArr),
                       ]) {
                        let encPtr = encArr.dataPointer.bindMemory(to: Int32.self, capacity: encLen)
                        let shPtr = shArr.dataPointer.bindMemory(to: Int32.self, capacity: encLen)
                        let pbPtr = pbArr.dataPointer.bindMemory(to: Float32.self, capacity: encLen)
                        for i in 0..<encLen {
                            encPtr[i] = 0
                            shPtr[i] = 0
                            pbPtr[i] = -10000.0
                        }
                        // Active separator + up to 16 token slots with valid UNK token ID (4)
                        encPtr[maxCtx] = 3
                        pbPtr[maxCtx] = 0.0
                        let activeN = min(16, maxKeys)
                        for i in 0..<activeN {
                            encPtr[maxCtx + 1 + i] = 4
                            pbPtr[maxCtx + 1 + i] = 0.0
                        }
                        let warmupOK: Bool = autoreleasepool {
                            (try? loaded.prediction(from: provider)) != nil
                        }
                        if warmupOK {
                            aneModel = loaded
                            aneProvider = provider
                        }
                    }
                }
            }
        }
        let hasANE = (aneModel != nil && aneProvider != nil)
        #else
        let hasANE = false
        #endif

        let harness = InteractionStressHarness(cpuThreadCount: cpuThreads, aneEnabled: hasANE)

        for idx in 0..<cpuThreads {
            harness.group.enter()
            let thread = Thread { [weak harness] in
                guard let harness else { return }
                defer { harness.group.leave() }
                var acc: UInt64 = 0x9E37_79B9_7F4A_7C15 &+ UInt64(idx &+ 1)
                var fp: Double = 1.000_000_1 + Double(idx) * 0.000_1
                while !harness.shouldStop {
                    for _ in 0..<8192 {
                        acc = acc &* 6364136223846793005 &+ 1442695040888963407
                        fp = fp * 1.000_000_01 + Double(acc & 0xFF) * 1e-6
                        if fp > 1e12 { fp *= 1e-12 }
                    }
                }
                harness.stateLock.withLock {
                    harness._cpuSink ^= acc ^ fp.bitPattern
                }
            }
            thread.name = "mixed-bench.stress.cpu.\(idx)"
            thread.qualityOfService = .default
            thread.start()
        }

        #if canImport(CoreML)
        if let model = aneModel, let provider = aneProvider {
            nonisolated(unsafe) let threadModel = model
            nonisolated(unsafe) let threadProvider = provider
            harness.group.enter()
            let aneThread = Thread { [weak harness] in
                guard let harness else { return }
                defer { harness.group.leave() }
                var localIters: UInt64 = 0
                while !harness.shouldStop {
                    autoreleasepool {
                        if (try? threadModel.prediction(from: threadProvider)) != nil {
                            localIters &+= 1
                        }
                    }
                }
                harness.stateLock.withLock {
                    harness._aneIterations &+= localIters
                }
            }
            aneThread.name = "mixed-bench.stress.ane"
            aneThread.qualityOfService = .default
            aneThread.start()
        }
        #endif

        return harness
    }

    func stop() {
        let shouldWait: Bool = stateLock.withLock {
            if _stopped { return false }
            _shouldStop = true
            _stopped = true
            return true
        }
        if shouldWait {
            group.wait()
        }
    }
}
#endif

private func lengthBucketLabel(for keyLen: Int) -> String {
    switch keyLen {
    case ...2: return "1-2"
    case 3...4: return "3-4"
    case 5...8: return "5-8"
    case 9...16: return "9-16"
    default: return "17+"
    }
}

func runInteractionMode(opts: BenchCLIOptions, lexiconBinPath: String, schemePath: String) throws {
    #if !os(macOS)
    fputs("Error: interaction mode requires macOS NSXPCConnection\n", stderr)
    exit(1)
    #else
    let config = try BenchEngineConfig.load(from: opts, schemePath: schemePath)
    let mmapLexicon = config.loadMmapLexicon(from: lexiconBinPath)
    let lexicon = config.makeLexicon(logNoiseStats: true)
    let userMemory = UserMemory(sqliteURL: nil, hanziToCodes: mmapLexicon.buildSingleCharPhoneticMap())
    let built = config.makeInputEngine(lexicon: lexicon, mmapLexicon: mmapLexicon, userMemory: userMemory)
    let activeEngine = built.engine
    let engineKind = built.neural != nil ? "neural" : "lexicon"

    let host = InputSessionHost(
        settings: AppSettingsSnapshot(enableFuzzyTyping: config.enableFuzzyTyping),
        engineProvider: { activeEngine },
        workspaceCollidingProvider: { config.workspaceCollidingTokens }
    )
    let handler = BenchXPCServiceHandler(host: host, engineKind: engineKind)
    let delegate = BenchXPCListenerDelegate(handler: handler)
    let listener = NSXPCListener.anonymous()
    listener.delegate = delegate
    listener.resume()
    defer { listener.invalidate() }

    let client = EngineXPCClient(
        endpoint: listener.endpoint,
        requestTimeoutSeconds: 0.25,
        coldStartTimeoutSeconds: 2.5
    )

    let stressHarness: InteractionStressHarness? = opts.stress
        ? InteractionStressHarness.start(cpuThreads: opts.stressThreads, modelsDirPath: opts.modelsDirPath)
        : nil
    defer { stressHarness?.stop() }
    let stressEnabled = (stressHarness != nil)
    let stressThreads = stressHarness?.cpuThreadCount ?? 0
    let stressAneEnabled = stressHarness?.aneEnabled ?? false
    if stressEnabled {
        fputs(
            "[MixedBenchCLI] Stress contention active: stress_enabled=true stress_threads=\(stressThreads) stress_ane_enabled=\(stressAneEnabled)\n",
            stderr
        )
    }

    let tHandshake0 = DispatchTime.now().uptimeNanoseconds
    guard let status = client.fetchStatus(timeout: 2.5), status.isReady else {
        fputs("Error: anonymous XPC loopback handshake failed\n", stderr)
        exit(1)
    }
    let coldHandshakeMs = Double(DispatchTime.now().uptimeNanoseconds &- tHandshake0) / 1_000_000.0

    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()

    var totalCases = 0
    var totalKeystrokes = 0
    var firstKeystrokeMs = 0.0
    var e2eMsSamples: [Double] = []
    var paintMsSamples: [Double] = []
    var pendingCount = 0
    var barrierWaitMsSamples: [Double] = []
    var ipcCodecUsSamples: [Double] = []
    var hostOverheadUsSamples: [Double] = []
    var decodeMsSamples: [Double] = []
    var s1AneUsSamples: [Double] = []
    var activeS1AneUsSamples: [Double] = []
    var s1BeamUsSamples: [Double] = []
    var rescorerUsSamples: [Double] = []
    var activeRescorerUsSamples: [Double] = []
    var stage1FiredCount = 0
    var rescorerSkippedCount = 0
    var bucketHitsAll: [String: Int] = [:]
    var bucketHitsWithCtx: [String: Int] = [:]
    var bucketHitsEmptyCtx: [String: Int] = [:]
    var postRankUsSamples: [Double] = []
    var prefixUsSamples: [Double] = []
    var candCounts: [Int] = []
    var bucketSamples: [String: [Double]] = [:]
    var bsE2EMsSamples: [Double] = []
    var bsDecodeUsSamples: [Double] = []
    var bsCacheHits = 0

    let sessionID = "interaction-bench-session"
    var generation: UInt64 = 1
    var memoryDirty = false

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let testCase = try jsonDecoder.decode(BenchInputCase.self, from: data)
        let appPrior = parseAppPrior(testCase.app_prior)
        let preceding = testCase.context ?? ""
        let hasContext = !preceding.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

        applyCaseMemorySetup(
            testCase: testCase,
            preceding: preceding,
            appPrior: appPrior,
            userMemory: userMemory,
            decoder: built.base.decoder,
            memoryDirty: &memoryDirty
        )

        let ctx = TypingContext(
            precedingText: preceding,
            appPrior: appPrior,
            workspaceCollidingTokens: config.workspaceCollidingTokens
        )

        totalCases += 1
        generation += 1
        client.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: generation)
        )

        var seq: UInt64 = 0
        for (idx, ch) in testCase.raw_code.enumerated() {
            seq += 1
            let s = String(ch)
            let event = ShellKeyEvent(
                sessionID: sessionID,
                generation: generation,
                sequence: seq,
                kind: .keyDown,
                keyCode: 0,
                characters: s,
                charactersIgnoringModifiers: s.lowercased(),
                modifiers: ch.isUppercase ? [.shift] : [],
                timestamp: Double(totalKeystrokes) * 0.08,
                pageSize: 7,
                context: idx == 0 ? ctx : nil,
                collectTimings: true
            )

            if opts.gapMs > 0 && totalKeystrokes > 0 {
                Thread.sleep(forTimeInterval: Double(opts.gapMs) / 1000.0)
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            guard let resp = client.handleKeyEvent(event) else {
                fputs("Error: XPC timeout during interaction bench at case=\(testCase.id) k=\(idx + 1)\n", stderr)
                exit(1)
            }
            let t1 = DispatchTime.now().uptimeNanoseconds
            let e2eUs = Double(t1 &- t0) / 1_000.0
            let e2eMs = e2eUs / 1_000.0

            var timingSource = resp.engineTimings
            var paintMs = e2eMs
            if resp.candidatesPending {
                pendingCount += 1
                let awaitReq = AwaitCandidatesRequest(
                    sessionID: sessionID,
                    generation: generation,
                    sequence: seq,
                    collectTimings: true
                )
                guard let awaitResp = client.awaitCandidates(awaitReq) else {
                    fputs("Error: XPC timeout during awaitCandidates at case=\(testCase.id) k=\(idx + 1)\n", stderr)
                    exit(1)
                }
                let t2 = DispatchTime.now().uptimeNanoseconds
                paintMs = Double(t2 &- t0) / 1_000_000.0
                if let asyncTimings = awaitResp.engineTimings {
                    timingSource = asyncTimings
                }
            }

            if totalKeystrokes == 0 {
                firstKeystrokeMs = e2eMs
            }
            totalKeystrokes += 1
            e2eMsSamples.append(e2eMs)
            paintMsSamples.append(paintMs)
            bucketSamples[lengthBucketLabel(for: idx + 1), default: []].append(e2eMs)

            if let echoEt = resp.engineTimings {
                ipcCodecUsSamples.append(max(0.0, e2eUs - echoEt.totalUs))
                hostOverheadUsSamples.append(max(0.0, echoEt.totalUs - echoEt.decodeUs))
            }
            if let et = timingSource {
                decodeMsSamples.append(et.decodeUs / 1_000.0)
                s1AneUsSamples.append(et.stage1AneUs)
                if et.stage1AneUs > 0 {
                    activeS1AneUsSamples.append(et.stage1AneUs)
                }
                s1BeamUsSamples.append(et.stage1BeamUs)
                rescorerUsSamples.append(et.rescorerUs)
                if let bucket = et.rescorerBucket {
                    activeRescorerUsSamples.append(et.rescorerUs)
                    bucketHitsAll[bucket, default: 0] += 1
                    if hasContext {
                        bucketHitsWithCtx[bucket, default: 0] += 1
                    } else {
                        bucketHitsEmptyCtx[bucket, default: 0] += 1
                    }
                }
                if et.stage1AneUs > 0 {
                    stage1FiredCount += 1
                    if et.rescorerBucket == nil && et.rescorerUs < 50.0 {
                        rescorerSkippedCount += 1
                    }
                }
                postRankUsSamples.append(et.postRankUs)
                prefixUsSamples.append(et.prefixUs)
                candCounts.append(et.candidateCount)
            }
        }

        // Probe real Backspace latency (up to 3 backspaces per case with len >= 4) before resetting session.
        let bsSteps = min(3, max(0, testCase.raw_code.count - 1))
        if testCase.raw_code.count >= 4 {
            for _ in 0..<bsSteps {
                seq += 1
                let bsEvent = ShellKeyEvent(
                    sessionID: sessionID,
                    generation: generation,
                    sequence: seq,
                    kind: .keyDown,
                    keyCode: 51,
                    characters: "",
                    charactersIgnoringModifiers: "",
                    modifiers: [],
                    timestamp: Double(totalKeystrokes + bsE2EMsSamples.count) * 0.08,
                    pageSize: 7,
                    context: nil,
                    collectTimings: true
                )
                let bt0 = DispatchTime.now().uptimeNanoseconds
                guard let bsResp = client.handleKeyEvent(bsEvent) else {
                    fputs("Error: XPC timeout during backspace probe at case=\(testCase.id)\n", stderr)
                    exit(1)
                }
                let bt1 = DispatchTime.now().uptimeNanoseconds
                bsE2EMsSamples.append(Double(bt1 &- bt0) / 1_000_000.0)
                if let et = bsResp.engineTimings {
                    bsDecodeUsSamples.append(et.decodeUs)
                    if et.cacheHit { bsCacheHits += 1 }
                }
            }
        }

        // Reset session cleanly via Escape-equivalent lifecycle reset.
        generation += 1
        client.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: generation)
        )
    }

    // Rollover Space Barrier probe (5 phrases without awaitCandidates before Space, honoring opts.gapMs)
    let barrierPhrases = ["woys", "nihc", "python", "keyi", "dazi"]
    for (pIdx, phrase) in barrierPhrases.enumerated() {
        generation += 1
        client.notifySessionLifecycle(
            SessionLifecycleNotification(sessionID: sessionID, kind: .activate, generation: generation)
        )
        var bSeq: UInt64 = 0
        for (cIdx, ch) in phrase.enumerated() {
            bSeq += 1
            let s = String(ch)
            _ = client.handleKeyEvent(ShellKeyEvent(
                sessionID: sessionID,
                generation: generation,
                sequence: bSeq,
                kind: .keyDown,
                keyCode: 0,
                characters: s,
                charactersIgnoringModifiers: s,
                pageSize: 7,
                context: cIdx == 0 ? TypingContext(precedingText: "测试") : nil
            ))
        }
        if opts.gapMs > 0 {
            Thread.sleep(forTimeInterval: Double(opts.gapMs) / 1000.0)
        }
        bSeq += 1
        let spaceResp = client.handleKeyEvent(ShellKeyEvent(
            sessionID: sessionID,
            generation: generation,
            sequence: bSeq,
            kind: .keyDown,
            keyCode: 49,
            characters: " ",
            charactersIgnoringModifiers: " ",
            pageSize: 7,
            collectTimings: true
        ))
        if let et = spaceResp?.engineTimings, et.barrierWaited {
            barrierWaitMsSamples.append(et.barrierWaitUs / 1_000.0)
        }
        if pIdx + 1 < barrierPhrases.count {
            generation += 1
            client.notifySessionLifecycle(
                SessionLifecycleNotification(sessionID: sessionID, kind: .reset, generation: generation)
            )
        }
    }

    // Burst contention probe: 2 concurrent XPC clients firing 8 keystrokes each without inter-key delay
    let burstGroup = DispatchGroup()
    let burstStats = OSAllocatedUnfairLock<(ms: [Double], lockWaitUs: [Double])>(initialState: ([], []))
    let burstPhrase = Array("woyspythonxpddma")
    let burstEndpoint = listener.endpoint
    let burstGapMs = opts.gapMs
    let burstHasPriorKeystrokes = totalKeystrokes > 0
    for worker in 0..<2 {
        burstGroup.enter()
        DispatchQueue.global(qos: .userInteractive).async {
            let burstClient = EngineXPCClient(endpoint: burstEndpoint, requestTimeoutSeconds: 0.5, coldStartTimeoutSeconds: 2.5)
            let bSid = "burst-\(worker)"
            let bGen: UInt64 = 1
            for (i, ch) in burstPhrase.prefix(8).enumerated() {
                let s = String(ch)
                let ev = ShellKeyEvent(
                    sessionID: bSid,
                    generation: bGen,
                    sequence: UInt64(i + 1),
                    kind: .keyDown,
                    keyCode: 0,
                    characters: s,
                    charactersIgnoringModifiers: s,
                    pageSize: 7,
                    context: i == 0 ? TypingContext() : nil,
                    collectTimings: true
                )
                if burstGapMs > 0 && burstHasPriorKeystrokes {
                    Thread.sleep(forTimeInterval: Double(burstGapMs) / 1000.0)
                }

                let t0 = DispatchTime.now().uptimeNanoseconds
                let resp = burstClient.handleKeyEvent(ev)
                let ms = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0
                burstStats.withLock { stats in
                    stats.ms.append(ms)
                    if let lw = resp?.engineTimings?.lockWaitUs {
                        stats.lockWaitUs.append(lw)
                    }
                }
            }
            burstGroup.leave()
        }
    }
    burstGroup.wait()
    let (burstMsSamples, burstLockWaitUsSamples) = burstStats.withLock { $0 }
    stressHarness?.stop()

    let sortedE2E = e2eMsSamples.sorted()
    let e2eP50 = percentile(sortedE2E, 0.50)
    let e2eP95 = percentile(sortedE2E, 0.95)
    let e2eP99 = percentile(sortedE2E, 0.99)
    let e2eMax = sortedE2E.last ?? 0.0

    let sortedPaint = paintMsSamples.sorted()
    let paintP50 = percentile(sortedPaint, 0.50)
    let paintP95 = percentile(sortedPaint, 0.95)
    let paintMax = sortedPaint.last ?? 0.0
    let pendingPct = totalKeystrokes > 0 ? Double(pendingCount) * 100.0 / Double(totalKeystrokes) : 0.0
    let sortedBarrier = barrierWaitMsSamples.sorted()
    let barrierWaitCount = barrierWaitMsSamples.count
    let barrierWaitP95 = sortedBarrier.isEmpty ? 0.0 : percentile(sortedBarrier, 0.95)

    let sortedIPC = ipcCodecUsSamples.sorted()
    let ipcP50 = percentile(sortedIPC, 0.50)
    let ipcP95 = percentile(sortedIPC, 0.95)
    let ipcMax = sortedIPC.last ?? 0.0

    let sortedHost = hostOverheadUsSamples.sorted()
    let hostP50 = percentile(sortedHost, 0.50)
    let hostP95 = percentile(sortedHost, 0.95)

    let sortedDec = decodeMsSamples.sorted()
    let decP50 = percentile(sortedDec, 0.50)
    let decP95 = percentile(sortedDec, 0.95)
    let decP99 = percentile(sortedDec, 0.99)

    let over1Frame = e2eMsSamples.filter { $0 > 16.667 }.count
    let over2Frames = e2eMsSamples.filter { $0 > 33.333 }.count
    let over1Pct = totalKeystrokes > 0 ? Double(over1Frame) * 100.0 / Double(totalKeystrokes) : 0.0
    let over2Pct = totalKeystrokes > 0 ? Double(over2Frames) * 100.0 / Double(totalKeystrokes) : 0.0

    let avgCands = candCounts.isEmpty ? 0.0 : Double(candCounts.reduce(0, +)) / Double(candCounts.count)
    let maxCands = candCounts.max() ?? 0
    let byteSamples = handler.responseByteSizes
    let avgBytes = byteSamples.isEmpty ? 0.0 : Double(byteSamples.reduce(0, +)) / Double(byteSamples.count)
    let maxBytes = byteSamples.max() ?? 0

    let sortedBurst = burstMsSamples.sorted()
    let burstP50 = percentile(sortedBurst, 0.50)
    let burstP95 = percentile(sortedBurst, 0.95)
    let burstMax = sortedBurst.last ?? 0.0
    let burstLockP95 = percentile(burstLockWaitUsSamples.sorted(), 0.95)

    let sortedBsE2E = bsE2EMsSamples.sorted()
    let bsP50 = percentile(sortedBsE2E, 0.50)
    let bsP95 = percentile(sortedBsE2E, 0.95)
    let bsMax = sortedBsE2E.last ?? 0.0
    let bsDecP50 = percentile(bsDecodeUsSamples.sorted(), 0.50)
    let bsHitPct = bsE2EMsSamples.isEmpty ? 0.0 : Double(bsCacheHits) * 100.0 / Double(bsE2EMsSamples.count)

    let orderedBuckets = ["1-2", "3-4", "5-8", "9-16", "17+"].compactMap { label -> InteractionLengthBucket? in
        guard let arr = bucketSamples[label], !arr.isEmpty else { return nil }
        let s = arr.sorted()
        return InteractionLengthBucket(
            bucket: label,
            count: arr.count,
            p50_ms: roundTo(percentile(s, 0.50), decimals: 3),
            p95_ms: roundTo(percentile(s, 0.95), decimals: 3),
            max_ms: roundTo(s.last ?? 0.0, decimals: 3),
            over_1_frame: arr.filter { $0 > 16.667 }.count
        )
    }

    let sortedS1Ane = s1AneUsSamples.sorted()
    let sortedActiveS1Ane = activeS1AneUsSamples.sorted()
    let sortedResc = rescorerUsSamples.sorted()
    let sortedActiveResc = activeRescorerUsSamples.sorted()
    let s1AneP50 = percentile(sortedS1Ane, 0.50)
    let s1AneP95 = percentile(sortedS1Ane, 0.95)
    let activeS1AneP50 = percentile(sortedActiveS1Ane, 0.50)
    let activeS1AneP95 = percentile(sortedActiveS1Ane, 0.95)
    let rescP50 = percentile(sortedResc, 0.50)
    let rescP95 = percentile(sortedResc, 0.95)
    let activeRescP50 = percentile(sortedActiveResc, 0.50)
    let activeRescP95 = percentile(sortedActiveResc, 0.95)

    let diagnostics = config.makeDiagnostics(neural: built.neural)
    fputs(
        String(
            format: "[MixedBenchCLI] Interaction (Real Mach XPC, limit=210, gapMs=%d, stress_enabled=%@, stress_threads=%d, stress_ane_enabled=%@): cases=%d keystrokes=%d | Handshake=%.2f ms FirstKey=%.2f ms | Echo P50=%.3f ms P95=%.3f ms P99=%.3f ms Max=%.3f ms | CandPaint P50=%.3f ms P95=%.3f ms Max=%.3f ms (Pending=%.1f%%) | BarrierWait count=%d P95=%.3f ms | >16.7ms: %d (%.2f%%) >33.3ms: %d (%.2f%%)\n",
            opts.gapMs, stressEnabled ? "true" : "false", stressThreads, stressAneEnabled ? "true" : "false",
            totalCases, totalKeystrokes, coldHandshakeMs, firstKeystrokeMs,
            e2eP50, e2eP95, e2eP99, e2eMax,
            paintP50, paintP95, paintMax, pendingPct,
            barrierWaitCount, barrierWaitP95,
            over1Frame, over1Pct, over2Frames, over2Pct
        ),
        stderr
    )
    if let stressHarness {
        fputs(
            "[MixedBenchCLI] Stress Summary: stress_enabled=true stress_threads=\(stressThreads) stress_ane_enabled=\(stressAneEnabled) ane_contention_iters=\(stressHarness.aneIterations)\n",
            stderr
        )
    }
    let rescorerSkippedPct = stage1FiredCount > 0 ? Double(rescorerSkippedCount) * 100.0 / Double(stage1FiredCount) : 0.0
    fputs(
        String(
            format: "[MixedBenchCLI] Breakdown P50/P95: XPC+JSON=%.1f/%.1f us (max=%.1f us) | HostOverhead=%.1f/%.1f us | EngineDecode=%.3f/%.3f ms | S1_ANE(act)=%.1f/%.1f us | Resc(act)=%.1f/%.1f us (all=%.1f/%.1f us) | RescorerSkipped=%.1f%% (%d/%d) | WirePayload avg=%.0f B max=%d B (avg %.1f cands)\n",
            ipcP50, ipcP95, ipcMax, hostP50, hostP95, decP50, decP95,
            activeS1AneP50, activeS1AneP95, activeRescP50, activeRescP95, rescP50, rescP95,
            rescorerSkippedPct, rescorerSkippedCount, stage1FiredCount, avgBytes, maxBytes, avgCands
        ),
        stderr
    )
    let fmtBucketMap: ([String: Int]) -> String = { map in
        guard !map.isEmpty else { return "none" }
        return map.keys.sorted().map { "\($0)=\(map[$0]!)" }.joined(separator: ", ")
    }
    fputs(
        "[MixedBenchCLI] Stage-2 Bucket Hits: all={\(fmtBucketMap(bucketHitsAll))} | with-ctx={\(fmtBucketMap(bucketHitsWithCtx))} | empty-ctx={\(fmtBucketMap(bucketHitsEmptyCtx))}\n",
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] Burst (2x8 concurrent): P50=%.3f ms P95=%.3f ms Max=%.3f ms | LockWait P95=%.1f us\n",
            burstP50, burstP95, burstMax, burstLockP95
        ),
        stderr
    )
    fputs(
        String(
            format: "[MixedBenchCLI] Backspace Probe (n=%d): E2E P50=%.3f ms P95=%.3f ms Max=%.3f ms | Decode P50=%.1f us | CacheHit=%.1f%%\n",
            bsE2EMsSamples.count, bsP50, bsP95, bsMax, bsDecP50, bsHitPct
        ),
        stderr
    )
    for b in orderedBuckets {
        fputs(
            String(
                format: "  - len %@: n=%d | P50=%.3f ms | P95=%.3f ms | Max=%.3f ms | >16.7ms=%d\n",
                b.bucket, b.count, b.p50_ms, b.p95_ms, b.max_ms, b.over_1_frame
            ),
            stderr
        )
    }

    if let summaryPath = opts.summaryJSONPath {
        let summary = InteractionSummary(
            mode: "interaction",
            total_cases: totalCases,
            total_keystrokes: totalKeystrokes,
            candidate_limit: 210,
            gap_ms: opts.gapMs,
            stress_enabled: stressEnabled,
            stress_threads: stressThreads,
            stress_ane_enabled: stressAneEnabled,
            cold_handshake_ms: roundTo(coldHandshakeMs, decimals: 3),
            first_keystroke_ms: roundTo(firstKeystrokeMs, decimals: 3),
            echo_p50_ms: roundTo(e2eP50, decimals: 4),
            echo_p95_ms: roundTo(e2eP95, decimals: 4),
            echo_max_ms: roundTo(e2eMax, decimals: 4),
            candidate_paint_p50_ms: roundTo(paintP50, decimals: 4),
            candidate_paint_p95_ms: roundTo(paintP95, decimals: 4),
            candidate_paint_max_ms: roundTo(paintMax, decimals: 4),
            candidates_pending_pct: roundTo(pendingPct, decimals: 2),
            barrier_wait_count: barrierWaitCount,
            barrier_wait_p95_ms: roundTo(barrierWaitP95, decimals: 4),
            e2e_xpc_p50_ms: roundTo(e2eP50, decimals: 4),
            e2e_xpc_p95_ms: roundTo(e2eP95, decimals: 4),
            e2e_xpc_p99_ms: roundTo(e2eP99, decimals: 4),
            e2e_xpc_max_ms: roundTo(e2eMax, decimals: 4),
            xpc_ipc_codec_p50_us: roundTo(ipcP50, decimals: 2),
            xpc_ipc_codec_p95_us: roundTo(ipcP95, decimals: 2),
            xpc_ipc_codec_max_us: roundTo(ipcMax, decimals: 2),
            host_overhead_p50_us: roundTo(hostP50, decimals: 2),
            host_overhead_p95_us: roundTo(hostP95, decimals: 2),
            engine_decode_p50_ms: roundTo(decP50, decimals: 4),
            engine_decode_p95_ms: roundTo(decP95, decimals: 4),
            engine_decode_p99_ms: roundTo(decP99, decimals: 4),
            stage1_ane_p50_us: roundTo(s1AneP50, decimals: 2),
            stage1_ane_p95_us: roundTo(s1AneP95, decimals: 2),
            active_stage1_ane_p50_us: roundTo(activeS1AneP50, decimals: 2),
            active_stage1_ane_p95_us: roundTo(activeS1AneP95, decimals: 2),
            stage1_beam_p50_us: roundTo(percentile(s1BeamUsSamples.sorted(), 0.50), decimals: 2),
            rescorer_p50_us: roundTo(rescP50, decimals: 2),
            rescorer_p95_us: roundTo(rescP95, decimals: 2),
            active_rescorer_p50_us: roundTo(activeRescP50, decimals: 2),
            active_rescorer_p95_us: roundTo(activeRescP95, decimals: 2),
            rescorer_skipped_pct: roundTo(rescorerSkippedPct, decimals: 2),
            rescorer_bucket_hits: bucketHitsAll,
            rescorer_bucket_hits_with_ctx: bucketHitsWithCtx,
            rescorer_bucket_hits_empty_ctx: bucketHitsEmptyCtx,
            post_rank_p50_us: roundTo(percentile(postRankUsSamples.sorted(), 0.50), decimals: 2),
            prefix_p50_us: roundTo(percentile(prefixUsSamples.sorted(), 0.50), decimals: 2),
            over_1_frame_count: over1Frame,
            over_1_frame_pct: roundTo(over1Pct, decimals: 4),
            over_2_frames_count: over2Frames,
            over_2_frames_pct: roundTo(over2Pct, decimals: 4),
            avg_response_candidates: roundTo(avgCands, decimals: 2),
            max_response_candidates: maxCands,
            avg_response_json_bytes: roundTo(avgBytes, decimals: 1),
            max_response_json_bytes: maxBytes,
            burst_p50_ms: roundTo(burstP50, decimals: 4),
            burst_p95_ms: roundTo(burstP95, decimals: 4),
            burst_max_ms: roundTo(burstMax, decimals: 4),
            burst_lock_wait_p95_us: roundTo(burstLockP95, decimals: 2),
            backspace_keystrokes: bsE2EMsSamples.count,
            backspace_e2e_p50_ms: roundTo(bsP50, decimals: 4),
            backspace_e2e_p95_ms: roundTo(bsP95, decimals: 4),
            backspace_e2e_max_ms: roundTo(bsMax, decimals: 4),
            backspace_decode_p50_us: roundTo(bsDecP50, decimals: 2),
            backspace_cache_hit_pct: roundTo(bsHitPct, decimals: 2),
            length_buckets: orderedBuckets,
            engine_diagnostics: diagnostics
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
    #endif
}
