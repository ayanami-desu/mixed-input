import Foundation
import MixedCore

private func printUsage() {
    fputs(
        "Usage: mixed-bench [--mode <static|streaming|session|formatting>] (--db <lexicon.sqlite> | --lexicon-bin <lexicon.bin>) --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
            + "[--gram <model.gram>] [--gram-weight <double>] [--char-gram <bgc.gram>] [--char-gram-weight <double>] "
            + "[--neural-lm <neural_lm.mlmodelc>] [--neural-lm-tokenizer <tokenizer.json>] [--neural-lm-weight <double>] "
            + "[--beam-width <int>] [--no-beam-dedup] [--top-k <int>] [--weights <weights.json>] [--no-disambiguator] "
            + "[--class-lm <class_lm.json>] [--reranker <reranker_weights.json>] [--lattice-weights <lattice_weights.json>] "
            + "[--no-fuzzy] [--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] "
            + "[--noise-mode <tiered|naive>] [--dump-features <features.jsonl>] [--dump-v2-features <features.jsonl>] [--dump-lattice-features <features.jsonl>] "
            + "[--verbose-fp] [--output <predictions.jsonl>] [--summary-json <summary.json>]\n",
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
        fputs("Error: --mode must be one of 'static', 'streaming', 'session', 'formatting'\n", stderr)
        exit(2)
    }

    guard let datasetPath = argValue("--dataset") else {
        printUsage()
        exit(2)
    }

    let dbPath = argValue("--db")
    let lexiconBinPath = argValue("--lexicon-bin")
    let schemePath = argValue("--scheme")
    if mode != .formatting && ((dbPath == nil && lexiconBinPath == nil) || schemePath == nil) {
        printUsage()
        exit(2)
    }

    let opts = BenchCLIOptions(
        mode: mode,
        dbPath: dbPath,
        lexiconBinPath: lexiconBinPath,
        schemePath: schemePath,
        datasetPath: datasetPath,
        gramPath: argValue("--gram"),
        gramWeight: argValue("--gram-weight").flatMap(Double.init) ?? 0.8,
        charGramPath: argValue("--char-gram"),
        charGramWeight: argValue("--char-gram-weight").flatMap(Double.init) ?? 0.30,
        neuralLMPath: argValue("--neural-lm"),
        neuralLMTokenizerPath: argValue("--neural-lm-tokenizer"),
        neuralLMWeight: argValue("--neural-lm-weight").flatMap(Double.init) ?? 1.00,
        beamWidthOverride: argValue("--beam-width").flatMap(Int.init),
        enableBeamDeduplication: !args.contains("--no-beam-dedup"),
        topK: argValue("--top-k").flatMap(Int.init) ?? 5,
        weightsPath: argValue("--weights"),
        classLMPath: argValue("--class-lm"),
        latticeWeightsPath: argValue("--lattice-weights"),
        rerankerPath: argValue("--reranker"),
        hotwordsPath: argValue("--hotwords"),
        workspaceNoisePath: argValue("--workspace-noise"),
        noiseMode: (argValue("--noise-mode") ?? "tiered").lowercased(),
        disableDisambiguator: args.contains("--no-disambiguator"),
        enableFuzzyTyping: !args.contains("--no-fuzzy"),
        dumpFeaturesPath: argValue("--dump-features"),
        dumpV2FeaturesPath: argValue("--dump-v2-features"),
        dumpLatticeFeaturesPath: argValue("--dump-lattice-features"),
        verboseFP: args.contains("--verbose-fp"),
        outputPath: argValue("--output"),
        summaryJSONPath: argValue("--summary-json")
    )

    switch mode {
    case .static:
        try runStaticMode(opts: opts, dbPath: dbPath, lexiconBinPath: lexiconBinPath, schemePath: schemePath!)
    case .streaming:
        try runStreamingMode(opts: opts, dbPath: dbPath, lexiconBinPath: lexiconBinPath, schemePath: schemePath!)
    case .session:
        try runSessionMode(opts: opts, dbPath: dbPath, lexiconBinPath: lexiconBinPath, schemePath: schemePath!)
    case .formatting:
        try runFormattingMode(opts: opts)
    }
}

do {
    try run()
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
