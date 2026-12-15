import Foundation
import MixedCore
import os

private func stderrPrint(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

private func printUsage() {
    stderrPrint("""
    Usage:
      mixed-engine-control reload [--timeout <seconds>] [--require-engine <kind>] [--json]
      mixed-engine-control verify-bundle --models-dir <dir> --scheme <xiaohe.json> [--require-manifest] [--json]
    """)
}

private func encodeStatusJSON(_ status: EngineStatusResponse) -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    guard let data = try? encoder.encode(status),
          let str = String(data: data, encoding: .utf8) else {
        return "{}"
    }
    return str
}

private func runReloadCommand(args: [String]) -> Int32 {
    var timeoutSeconds: TimeInterval = 20.0
    var requiredEngineKind: String? = "neural"
    var emitJSON = false

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--timeout":
            i += 1
            guard i < args.count, let v = Double(args[i]), v > 0 else {
                stderrPrint("ERROR: --timeout requires a positive number")
                return 64
            }
            timeoutSeconds = v
        case "--require-engine":
            i += 1
            guard i < args.count else {
                stderrPrint("ERROR: --require-engine requires a value (e.g. neural, any)")
                return 64
            }
            let val = args[i].trimmingCharacters(in: .whitespacesAndNewlines)
            requiredEngineKind = (val.isEmpty || val == "any") ? nil : val
        case "--json":
            emitJSON = true
        case "-h", "--help":
            printUsage()
            return 0
        default:
            stderrPrint("ERROR: unknown option '\(args[i])'")
            return 64
        }
        i += 1
    }

    #if os(macOS)
    let requestID = UUID().uuidString
    let receivedStatusLock = OSAllocatedUnfairLock<EngineStatusResponse?>(initialState: nil)
    let semaphore = DispatchSemaphore(value: 0)

    let center = DistributedNotificationCenter.default()
    let observer = center.addObserver(
        forName: Notification.Name(MixedInputEngineXPC.reloadResultNotificationName),
        object: nil,
        queue: nil
    ) { note in
        guard let payload = note.object as? String,
              let data = payload.data(using: .utf8),
              let reply = try? JSONDecoder().decode(EngineReloadNotificationReply.self, from: data),
              reply.requestID == requestID else {
            return
        }
        let shouldSignal = receivedStatusLock.withLock { current -> Bool in
            guard current == nil else { return false }
            current = reply.status
            return true
        }
        if shouldSignal {
            semaphore.signal()
        }
    }
    defer {
        center.removeObserver(observer)
    }

    center.postNotificationName(
        Notification.Name(MixedInputEngineXPC.reloadNotificationName),
        object: requestID,
        userInfo: nil,
        deliverImmediately: true
    )

    let deadline = Date().addingTimeInterval(timeoutSeconds)
    while semaphore.wait(timeout: .now()) != .success {
        if Date() >= deadline {
            break
        }
        RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.02))
    }

    let status = receivedStatusLock.withLock { $0 }
    guard let status else {
        stderrPrint("ERROR: timed out after \(String(format: "%.1f", timeoutSeconds))s waiting for MixedInputEngine reload confirmation (requestID=\(requestID)).")
        stderrPrint("HINT: Ensure the running MixedInputEngine.xpc supports synchronous reload replies (run `bash scripts/hot_update_engine.sh` once to update the XPC binary).")
        return 2
    }

    if emitJSON {
        print(encodeStatusJSON(status))
    } else {
        print("engineKind=\(status.engineKind) isReady=\(status.isReady) pid=\(status.pid) protocolVersion=\(status.protocolVersion)")
    }

    if !status.isReady {
        stderrPrint("ERROR: MixedInputEngine reload completed but isReady=false (engineKind=\(status.engineKind), pid=\(status.pid)).")
        return 3
    }
    if let requiredEngineKind, status.engineKind != requiredEngineKind {
        stderrPrint("ERROR: MixedInputEngine reload fell back to engineKind='\(status.engineKind)' (expected '\(requiredEngineKind)', pid=\(status.pid)).")
        return 3
    }
    return 0
    #else
    stderrPrint("ERROR: reload command is only supported on macOS.")
    return 1
    #endif
}

private func runVerifyBundleCommand(args: [String]) -> Int32 {
    var modelsDirPath: String?
    var schemePath: String?
    var requireManifest = false
    var emitJSON = false

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--models-dir":
            i += 1
            guard i < args.count else {
                stderrPrint("ERROR: --models-dir requires a path")
                return 64
            }
            modelsDirPath = args[i]
        case "--scheme":
            i += 1
            guard i < args.count else {
                stderrPrint("ERROR: --scheme requires a path")
                return 64
            }
            schemePath = args[i]
        case "--require-manifest":
            requireManifest = true
        case "--json":
            emitJSON = true
        case "-h", "--help":
            printUsage()
            return 0
        default:
            stderrPrint("ERROR: unknown option '\(args[i])'")
            return 64
        }
        i += 1
    }

    guard let modelsDirPath, !modelsDirPath.isEmpty else {
        stderrPrint("ERROR: --models-dir is required")
        return 64
    }
    guard let schemePath, !schemePath.isEmpty else {
        stderrPrint("ERROR: --scheme is required")
        return 64
    }

    let modelsURL = URL(fileURLWithPath: modelsDirPath, isDirectory: true).resolvingSymlinksInPath()
    let schemeURL = URL(fileURLWithPath: schemePath)

    let manifestStatus = ModelAssetManifest.loadAndVerify(in: modelsURL)
    switch manifestStatus {
    case .verified:
        break
    case .missing:
        if requireManifest {
            stderrPrint("ERROR: manifest.json is missing in \(modelsURL.path)")
            return 4
        }
    case .mismatch(_, let issues):
        stderrPrint("ERROR: manifest.json verification failed in \(modelsURL.path): \(issues.joined(separator: "; "))")
        return 4
    case .invalidFormat(let reason):
        stderrPrint("ERROR: manifest.json invalid in \(modelsURL.path): \(reason)")
        return 4
    }

    guard let scheme = try? ShuangpinScheme.load(from: schemeURL) else {
        stderrPrint("ERROR: failed to load Shuangpin scheme from \(schemeURL.path)")
        return 4
    }

    let fallback = LexiconEngine(scheme: scheme, lexicon: LexiconStore())
    let memory = UserMemory()
    guard let engine = NeuralEngine(
        modelDirectory: modelsURL,
        fallback: fallback,
        userMemory: memory,
        enableSubEditBeam: true,
        strictAssets: true
    ) else {
        stderrPrint("ERROR: NeuralEngine failed to initialize from \(modelsURL.path) (would fall back to lexicon).")
        return 5
    }

    let status = EngineStatusResponse(
        pid: getpid(),
        protocolVersion: MixedInputEngineXPC.protocolVersion,
        engineKind: "neural",
        isReady: true
    )
    if emitJSON {
        print(encodeStatusJSON(status))
    } else {
        print("verified engineKind=neural isReady=true decoderBuckets=\(engine.decoderBuckets.joined(separator: ",")) rescorerBuckets=\(engine.rescorerBuckets.joined(separator: ",")) calibratorFromFile=\(engine.loadedCalibratorFromFile)")
    }
    return 0
}

let cliArgs = Array(CommandLine.arguments.dropFirst())
guard let subcommand = cliArgs.first else {
    printUsage()
    exit(64)
}

let rest = Array(cliArgs.dropFirst())
switch subcommand {
case "reload":
    exit(runReloadCommand(args: rest))
case "verify-bundle":
    exit(runVerifyBundleCommand(args: rest))
case "-h", "--help":
    printUsage()
    exit(0)
default:
    stderrPrint("ERROR: unknown subcommand '\(subcommand)'")
    printUsage()
    exit(64)
}
