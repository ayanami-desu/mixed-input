import Foundation
import MixedCore

// MARK: - Mode 4: Formatting

private struct FormattingCase: Codable {
    let id: String
    let category: String?
    let kind: String
    let key: String?
    let keys: [String]?
    let delays: [Double]?
    let preceding: String?
    let active_raw: String?
    let app_prior: String?
    let text: String?
    let candidate: String?
    let pending_auto_space: Bool?
    let expected: String?
    let expected_final: String?
}

private struct FormattingFailure: Codable {
    let id: String
    let category: String
    let kind: String
    let expected: String
    let actual: String
}

private struct FormattingCategorySummary: Codable {
    let total: Int
    let passed: Int
    let pass_rate: Double
}

private struct FormattingSummary: Codable {
    let mode: String
    let total: Int
    let passed: Int
    let pass_rate: Double
    let categories: [String: FormattingCategorySummary]
    let failures: [FormattingFailure]
}

private func removeTrailingUTF16(_ str: String, count: Int) -> String {
    guard count > 0 else { return str }
    var utf16 = Array(str.utf16)
    let drop = min(count, utf16.count)
    utf16.removeLast(drop)
    return String(decoding: utf16, as: UTF16.self)
}

func runFormattingMode(opts: BenchCLIOptions) throws {
    let rawText = try String(contentsOfFile: opts.datasetPath, encoding: .utf8)
    let jsonDecoder = JSONDecoder()
    let jsonEncoder = JSONEncoder()
    let formatter = MixedTextFormatter()

    var total = 0
    var passed = 0
    var byCategory: [String: (total: Int, passed: Int)] = [:]
    var failures: [FormattingFailure] = []
    var outputRows: [String] = []

    for line in rawText.components(separatedBy: .newlines) {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
        let item = try jsonDecoder.decode(FormattingCase.self, from: data)
        let category = item.category ?? item.kind
        let appPrior = parseAppPrior(item.app_prior)

        var expectedStr = item.expected ?? ""
        var actualStr = ""

        switch item.kind {
        case "punctuation":
            expectedStr = item.expected ?? ""
            if let keyStr = item.key, let ch = keyStr.first, keyStr.count == 1 {
                actualStr = formatter.formatPunctuation(
                    ch,
                    precedingText: item.preceding ?? "",
                    activeRawCode: item.active_raw ?? "",
                    appPrior: appPrior
                )
            } else {
                actualStr = "<invalid-key>"
            }

        case "tap_flip":
            expectedStr = item.expected_final ?? item.expected ?? ""
            let keys = item.keys ?? []
            let delays = item.delays ?? []
            let initialPreceding = item.preceding ?? ""
            var flipState = PunctuationFlipState()
            var quoteState = PairedQuoteState()
            var committedSuffix = ""

            for (idx, keyStr) in keys.enumerated() {
                guard let ch = keyStr.first, keyStr.count == 1 else { continue }
                let now = (idx < delays.count) ? delays[idx] : (delays.last ?? 0.0)
                if let flip = flipState.tryFlip(key: ch, now: now) {
                    committedSuffix = removeTrailingUTF16(committedSuffix, count: flip.deleteCount) + flip.replacement
                } else {
                    let punct = formatter.formatPunctuation(
                        ch,
                        precedingText: initialPreceding + committedSuffix,
                        activeRawCode: item.active_raw ?? "",
                        quoteState: &quoteState,
                        appPrior: appPrior
                    )
                    committedSuffix += punct
                    flipState.record(key: ch, emitted: punct, timestamp: now)
                }
            }
            actualStr = committedSuffix

        case "pangu":
            expectedStr = item.expected ?? ""
            actualStr = formatter.applyPanguSpacing(item.text ?? "")

        case "commit":
            expectedStr = item.expected ?? ""
            actualStr = formatter.formatForCommit(
                candidateText: item.candidate ?? "",
                precedingText: item.preceding ?? "",
                pendingEnglishAutoSpace: item.pending_auto_space ?? false
            )

        case "clause_state":
            expectedStr = item.expected ?? ""
            actualStr = ClauseLanguageAnalyzer.inferState(
                precedingText: item.preceding ?? "",
                activeRawCode: item.active_raw ?? "",
                appPrior: appPrior
            ).rawValue

        default:
            actualStr = "<unknown-kind:\(item.kind)>"
        }

        let ok = (actualStr == expectedStr)
        total += 1
        var catStat = byCategory[category, default: (0, 0)]
        catStat.total += 1
        if ok {
            passed += 1
            catStat.passed += 1
        } else {
            failures.append(
                FormattingFailure(
                    id: item.id,
                    category: category,
                    kind: item.kind,
                    expected: expectedStr,
                    actual: actualStr
                )
            )
        }
        byCategory[category] = catStat

        if !opts.sealed && opts.outputPath != nil {
            let row: [String: String] = [
                "id": item.id,
                "category": category,
                "kind": item.kind,
                "expected": expectedStr,
                "actual": actualStr,
                "passed": ok ? "true" : "false",
            ]
            if let encoded = try? jsonEncoder.encode(row), let str = String(data: encoded, encoding: .utf8) {
                outputRows.append(str)
            }
        }
    }

    if !opts.sealed, let outPath = opts.outputPath {
        let content = outputRows.isEmpty ? "" : (outputRows.joined(separator: "\n") + "\n")
        try content.write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    let passRate = total > 0 ? Double(passed) / Double(total) : 1.0
    fputs(
        String(format: "[MixedBenchCLI] Formatting: %d/%d (%.1f%%)\n", passed, total, passRate * 100.0),
        stderr
    )
    for key in byCategory.keys.sorted() {
        let s = byCategory[key]!
        let pct = s.total > 0 ? Double(s.passed) * 100.0 / Double(s.total) : 100.0
        fputs("  - \(key): \(s.passed)/\(s.total) (\(String(format: "%.1f", pct))%)\n", stderr)
    }
    if !opts.sealed && !failures.isEmpty {
        fputs("[MixedBenchCLI] Formatting failures (\(failures.count)):\n", stderr)
        for f in failures.prefix(20) {
            fputs("  * \(f.id) [\(f.category)/\(f.kind)]: expected=\(f.expected.debugDescription) got=\(f.actual.debugDescription)\n", stderr)
        }
    }

    if let summaryPath = opts.summaryJSONPath {
        let catSummaries = byCategory.mapValues { s in
            FormattingCategorySummary(
                total: s.total,
                passed: s.passed,
                pass_rate: roundTo(s.total > 0 ? Double(s.passed) / Double(s.total) : 1.0, decimals: 6)
            )
        }
        let summary = FormattingSummary(
            mode: "formatting",
            total: total,
            passed: passed,
            pass_rate: roundTo(passRate, decimals: 6),
            categories: catSummaries,
            failures: opts.sealed ? [] : failures
        )
        try writeJSONSummary(summary, to: summaryPath)
    }
}
