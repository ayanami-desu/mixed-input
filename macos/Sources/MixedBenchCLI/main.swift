import Foundation
import MixedCore

private func printUsage() {
    fputs(
        "Usage: mixed-bench [--mode <replay|streaming|interaction>] --lexicon-bin <lexicon.bin> --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
            + "[--models-dir <models/neural>] [--no-rescorer] [--stream-limit <int>] [--no-fuzzy] [--no-lexicon-fuzzy] [--no-neural-fuzzy] [--strict-assets] "
            + "[--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] [--noise-mode <filtered|naive>] "
            + "[--gap-ms <int>] [--stress] [--stress-threads <int>] [--sealed] [--output <predictions.jsonl>] [--summary-json <summary.json>]\n",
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

    let modeStr = (argValue("--mode") ?? "replay").lowercased()
    guard let mode = BenchMode(rawValue: modeStr) else {
        fputs("Error: --mode must be one of 'replay', 'streaming', 'interaction'\n", stderr)
        exit(2)
    }

    guard let datasetPath = argValue("--dataset"),
          let lexiconBinPath = argValue("--lexicon-bin"),
          let schemePath = argValue("--scheme") else {
        printUsage()
        exit(2)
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
        sealed: args.contains("--sealed"),
        outputPath: argValue("--output"),
        summaryJSONPath: argValue("--summary-json")
    )

    switch mode {
    case .streaming:
        try runStreamingMode(opts: opts, lexiconBinPath: lexiconBinPath, schemePath: schemePath)
    case .interaction:
        try runInteractionMode(opts: opts, lexiconBinPath: lexiconBinPath, schemePath: schemePath)
    case .replay:
        try runReplayMode(opts: opts, lexiconBinPath: lexiconBinPath, schemePath: schemePath)
    }
}

do {
    try run()
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
