import Foundation
import MixedCore

private func printUsage() {
    fputs(
        "Usage: mixed-bench [--mode <static|streaming|session|formatting|paragraph|interaction>] --lexicon-bin <lexicon.bin> --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
            + "[--models-dir <models/neural>] [--no-rescorer] [--calibrator <calibrator.json>] [--top-k <int>] [--stream-limit <int>] [--no-fuzzy] [--no-lexicon-fuzzy] [--no-neural-fuzzy] [--strict-assets] "
            + "[--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] [--noise-mode <filtered|naive>] "
            + "[--gap-ms <int>] [--stress] [--stress-threads <int>] [--verbose-fp] [--sealed] [--output <predictions.jsonl>] [--summary-json <summary.json>] [--trace-json <trace.json>] [--dump-features <features.jsonl>]\n",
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

    let noAllFuzzy = args.contains("--no-fuzzy")
    let enableLexiconFuzzy = !noAllFuzzy && !args.contains("--no-lexicon-fuzzy")
    let enableNeuralFuzzy = !noAllFuzzy && !args.contains("--no-neural-fuzzy")

    let opts = BenchCLIOptions(
        mode: mode,
        lexiconBinPath: lexiconBinPath,
        schemePath: schemePath,
        datasetPath: datasetPath,
        modelsDirPath: argValue("--models-dir"),
        disableRescorer: args.contains("--no-rescorer"),
        calibratorPath: argValue("--calibrator"),
        topK: argValue("--top-k").flatMap(Int.init) ?? 5,
        streamLimit: argValue("--stream-limit").flatMap(Int.init) ?? 210,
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
        traceJSONPath: argValue("--trace-json"),
        dumpFeaturesPath: argValue("--dump-features")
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
