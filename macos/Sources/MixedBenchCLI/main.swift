import Foundation
import MixedCore

private func printUsage() {
    fputs(
        "Usage: mixed-bench [--mode <static|streaming|session|formatting|paragraph>] --lexicon-bin <lexicon.bin> --scheme <xiaohe.json> --dataset <benchmark.jsonl> "
            + "[--gram <model.gram>] [--gram-weight <double>] [--en-lm <en_lm.bin>] "
            + "[--neural-lm <neural_lm.mlmodelc>] [--neural-lm-tokenizer <tokenizer.json>] [--neural-lm-weight <double>] "
            + "[--beam-width <int>] [--no-beam-dedup] [--top-k <int>] [--no-disambiguator] "
            + "[--class-lm <class_lm.json>] [--reranker <reranker_weights.json>] [--lattice-weights <lattice_weights.json>] "
            + "[--no-fuzzy] [--hotwords <hotwords.yaml>] [--workspace-noise <identifiers.txt>] "
            + "[--noise-mode <tiered|naive>] [--dump-v2-features <features.jsonl>] [--dump-lattice-features <features.jsonl>] "
            + "[--verbose-fp] [--sealed] [--output <predictions.jsonl>] [--summary-json <summary.json>]\n",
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
        fputs("Error: --mode must be one of 'static', 'streaming', 'session', 'formatting', 'paragraph'\n", stderr)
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

    let opts = BenchCLIOptions(
        mode: mode,
        lexiconBinPath: lexiconBinPath,
        schemePath: schemePath,
        datasetPath: datasetPath,
        gramPath: argValue("--gram"),
        gramWeight: argValue("--gram-weight").flatMap(Double.init) ?? 0.8,
        enLMPath: argValue("--en-lm"),
        neuralLMPath: argValue("--neural-lm"),
        neuralLMTokenizerPath: argValue("--neural-lm-tokenizer"),
        neuralLMWeight: argValue("--neural-lm-weight").flatMap(Double.init) ?? 1.00,
        beamWidthOverride: argValue("--beam-width").flatMap(Int.init),
        enableBeamDeduplication: !args.contains("--no-beam-dedup"),
        topK: argValue("--top-k").flatMap(Int.init) ?? 5,
        classLMPath: argValue("--class-lm"),
        latticeWeightsPath: argValue("--lattice-weights"),
        rerankerPath: argValue("--reranker"),
        hotwordsPath: argValue("--hotwords"),
        workspaceNoisePath: argValue("--workspace-noise"),
        noiseMode: (argValue("--noise-mode") ?? "tiered").lowercased(),
        disableDisambiguator: args.contains("--no-disambiguator"),
        enableFuzzyTyping: !args.contains("--no-fuzzy"),
        dumpV2FeaturesPath: argValue("--dump-v2-features"),
        dumpLatticeFeaturesPath: argValue("--dump-lattice-features"),
        verboseFP: args.contains("--verbose-fp"),
        sealed: args.contains("--sealed"),
        outputPath: argValue("--output"),
        summaryJSONPath: argValue("--summary-json")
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
    }
}

do {
    try run()
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
