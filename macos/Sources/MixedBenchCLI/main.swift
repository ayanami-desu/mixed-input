import Foundation
import MixedCore

private func printUsage() {
    fputs(
        "Usage: mixed-bench [--mode <static|streaming|session|formatting|paragraph|interaction>] --lexicon-bin <lexicon.bin> --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
            + "[--models-dir <models/neural>] [--no-rescorer] [--decode-profile <production|raw>] [--candidate-limit <int>] [--emoji-lexicon <emoji_map.tsv>] "
            + "[--top-k <int>] [--stream-limit <int>] [--no-fuzzy] [--no-lexicon-fuzzy] [--no-neural-fuzzy] [--strict-assets] "
            + "[--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] [--noise-mode <filtered|naive>] "
            + "[--gap-ms <int>] [--stress] [--stress-threads <int>] [--verbose-fp] [--sealed] [--output <predictions.jsonl>] [--summary-json <summary.json>] [--trace-json <trace.json>]\n",
        stderr
    )
}

func run() throws {
    let args = CommandLine.arguments
    if args.contains("--help") || args.contains("-h") {
        printUsage()
        exit(0)
    }

    func argValue(_ flag: String) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    let modeStr = (argValue("--mode") ?? "static").lowercased()
    guard let mode = BenchMode(rawValue: modeStr) else {
        fputs("Error: --mode must be one of 'static', 'streaming', 'session', 'formatting', 'paragraph', 'interaction'\n", stderr)
        exit(2)
    }

    guard let datasetPath = argValue("--dataset") else {
        printUsage()
        exit(2)
    }

    let lexiconBinPath = argValue("--lexicon-bin")
    let schemePath = argValue("--scheme")
    if mode != .formatting && (lexiconBinPath == nil || schemePath == nil) {
        printUsage()
        exit(2)
    }

    let decodeProfileStr = (argValue("--decode-profile") ?? "production").lowercased()
    guard let decodeProfile = BenchDecodeProfileKind(rawValue: decodeProfileStr) else {
        fputs("Error: --decode-profile must be 'production' or 'raw'\n", stderr)
        exit(2)
    }

    let candidateLimitOverride: Int?
    if let rawLimit = argValue("--candidate-limit") {
        guard let parsed = Int(rawLimit), parsed > 0 else {
            fputs("Error: --candidate-limit must be a positive integer\n", stderr)
            exit(2)
        }
        candidateLimitOverride = parsed
    } else {
        candidateLimitOverride = nil
    }

    let streamLimitOverride: Int?
    if let rawStreamLimit = argValue("--stream-limit") {
        guard let parsed = Int(rawStreamLimit), parsed > 0 else {
            fputs("Error: --stream-limit must be a positive integer\n", stderr)
            exit(2)
        }
        streamLimitOverride = parsed
    } else {
        streamLimitOverride = nil
    }

    let noAllFuzzy = args.contains("--no-fuzzy")
    let enableLexiconFuzzy = !noAllFuzzy && !args.contains("--no-lexicon-fuzzy")
    let enableNeuralFuzzy = !noAllFuzzy && !args.contains("--no-neural-fuzzy")

    let opts = BenchCLIOptions(
        lexiconBinPath: lexiconBinPath,
        schemePath: schemePath,
        datasetPath: datasetPath,
        modelsDirPath: argValue("--models-dir"),
        disableRescorer: args.contains("--no-rescorer"),
        decodeProfile: decodeProfile,
        candidateLimitOverride: candidateLimitOverride,
        emojiLexiconPath: argValue("--emoji-lexicon"),
        topK: argValue("--top-k").flatMap(Int.init) ?? 5,
        streamLimitOverride: streamLimitOverride,
        gapMs: max(0, argValue("--gap-ms").flatMap(Int.init) ?? 0),
        stress: args.contains("--stress"),
        stressThreads: max(0, argValue("--stress-threads").flatMap(Int.init) ?? 4),
        hotwordsPath: argValue("--hotwords"),
        workspaceNoisePath: argValue("--workspace-noise"),
        noiseMode: (argValue("--noise-mode") ?? "filtered").lowercased(),
        enableFuzzyTyping: enableLexiconFuzzy,
        enableNeuralFuzzy: enableNeuralFuzzy,
        strictAssets: args.contains("--strict-assets"),
        verboseFP: args.contains("--verbose-fp"),
        sealed: args.contains("--sealed"),
        outputPath: argValue("--output"),
        summaryJSONPath: argValue("--summary-json"),
        traceJSONPath: argValue("--trace-json")
    )

    switch mode {
    case .static:
        try runStaticMode(opts: opts, lexiconBinPath: lexiconBinPath!, schemePath: schemePath!)
    case .streaming:
        try runStreamingMode(opts: opts, lexiconBinPath: lexiconBinPath!, schemePath: schemePath!)
    case .session:
        try runSessionMode(opts: opts, lexiconBinPath: lexiconBinPath!, schemePath: schemePath!)
    case .formatting:
        try runFormattingMode(opts: opts)
    case .paragraph:
        try runParagraphMode(opts: opts, lexiconBinPath: lexiconBinPath!, schemePath: schemePath!)
    case .interaction:
        try runInteractionMode(opts: opts, lexiconBinPath: lexiconBinPath!, schemePath: schemePath!)
    }
}

do {
    try run()
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
