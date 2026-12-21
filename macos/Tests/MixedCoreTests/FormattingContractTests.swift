import Foundation
import XCTest
@testable import MixedCore

/// Deterministic formatting & punctuation contract tests migrated from
/// legacy `FormattingMode` and `ml/data/benchmark_formatting.jsonl`
/// (`docs/EVALUATION_DESIGN.md` §4.1 & §8 P2).
final class FormattingContractTests: XCTestCase {
    private struct FormattingCase: Decodable {
        let id: String
        let category: String?
        let kind: String
        let key: String?
        let preceding: String?
        let active_raw: String?
        let app_prior: String?
        let text: String?
        let candidate: String?
        let pending_auto_space: Bool?
        let expected: String?
    }

    private static let supportedKinds: Set<String> = [
        "punctuation",
        "pangu",
        "commit",
        "clause_state",
    ]

    private func parseAppPrior(_ raw: String?) -> AppLanguagePrior {
        switch raw {
        case "englishHeavy": return .englishHeavy
        case "chineseHeavy": return .chineseHeavy
        default: return .balanced
        }
    }

    private func loadFormattingCases() throws -> [FormattingCase] {
        let datasetURL = PropertyTestHelpers.repoRootURL()
            .appendingPathComponent("ml/data/benchmark_formatting.jsonl")
        let rawText = try String(contentsOf: datasetURL, encoding: .utf8)
        let decoder = JSONDecoder()

        var cases: [FormattingCase] = []
        for (lineIndex, line) in rawText.components(separatedBy: .newlines).enumerated() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            guard let data = trimmed.data(using: .utf8) else {
                XCTFail("Failed to UTF-8 encode line \(lineIndex + 1) in benchmark_formatting.jsonl")
                continue
            }
            cases.append(try decoder.decode(FormattingCase.self, from: data))
        }
        return cases
    }

    private func evaluateCase(_ item: FormattingCase, formatter: MixedTextFormatter) -> (expected: String, actual: String) {
        let appPrior = parseAppPrior(item.app_prior)
        let expectedStr = item.expected ?? ""

        switch item.kind {
        case "punctuation":
            let actualStr: String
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
            return (expectedStr, actualStr)

        case "pangu":
            let actualStr = formatter.applyPanguSpacing(item.text ?? "")
            return (expectedStr, actualStr)

        case "commit":
            let actualStr = formatter.formatForCommit(
                candidateText: item.candidate ?? "",
                precedingText: item.preceding ?? "",
                pendingEnglishAutoSpace: item.pending_auto_space ?? false
            )
            return (expectedStr, actualStr)

        case "clause_state":
            let actualStr = ClauseLanguageAnalyzer.inferState(
                precedingText: item.preceding ?? "",
                activeRawCode: item.active_raw ?? "",
                appPrior: appPrior
            ).rawValue
            return (expectedStr, actualStr)

        default:
            return (expectedStr, "<unknown-kind:\(item.kind)>")
        }
    }

    private func assertCases(kind: String, expectedMinimum: Int = 1, file: StaticString = #filePath, line: UInt = #line) throws {
        let formatter = MixedTextFormatter()
        let filtered = try loadFormattingCases().filter { $0.kind == kind }
        XCTAssertGreaterThanOrEqual(
            filtered.count,
            expectedMinimum,
            "Expected at least \(expectedMinimum) '\(kind)' cases in benchmark_formatting.jsonl",
            file: file,
            line: line
        )

        for item in filtered {
            let category = item.category ?? item.kind
            let (expected, actual) = evaluateCase(item, formatter: formatter)
            XCTAssertEqual(
                actual,
                expected,
                "[\(item.id)] category=\(category) kind=\(item.kind): expected=\(expected.debugDescription) actual=\(actual.debugDescription)",
                file: file,
                line: line
            )
        }
    }

    func testDatasetIntegrityAndNoUnknownKinds() throws {
        let allCases = try loadFormattingCases()
        XCTAssertEqual(allCases.count, 250, "benchmark_formatting.jsonl case count changed; update contract test if intentional")

        var seenIDs = Set<String>()
        for item in allCases {
            XCTAssertTrue(seenIDs.insert(item.id).inserted, "Duplicate formatting case id '\(item.id)'")
            XCTAssertTrue(
                Self.supportedKinds.contains(item.kind),
                "[\(item.id)] Unsupported formatting kind '\(item.kind)'"
            )
            XCTAssertNotNil(item.expected, "[\(item.id)] Missing expected value")
            if item.kind == "punctuation" {
                XCTAssertEqual(item.key?.count, 1, "[\(item.id)] Punctuation case must specify a single-character key")
            }
        }
    }

    func testPunctuationContracts() throws {
        try assertCases(kind: "punctuation", expectedMinimum: 138)
    }

    func testPanguSpacingContracts() throws {
        try assertCases(kind: "pangu", expectedMinimum: 48)
    }

    func testCommitFormattingContracts() throws {
        try assertCases(kind: "commit", expectedMinimum: 38)
    }

    func testClauseStateContracts() throws {
        try assertCases(kind: "clause_state", expectedMinimum: 26)
    }
}
