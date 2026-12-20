import Foundation
import XCTest
@testable import MixedCore

final class BenchDecodeProfileTests: XCTestCase {
    func testFiveKeyFullSpanRank7NotFirstPageHitUnderProductionProfile() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        let homophones: [(String, Int)] = [
            ("我", 7000),
            ("握", 6000),
            ("窝", 5000),
            ("卧", 4000),
            ("沃", 3000),
            ("蜗", 2000),
            ("喔", 1000),
        ]
        for (text, weight) in homophones {
            lexicon.addChineseEntry(spCode: "wo", text: text, weight: weight)
        }
        lexicon.addEnglishEntry(key: "api", canonical: "api", weight: 10_000)

        let engine = LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            enableFuzzyTyping: false
        )
        let rawCode = "woapi"
        let context = TypingContext()
        let formatter = MixedTextFormatter()

        // Raw decode (includePrefixes: false) retains all 7 full-span candidates, placing the 7th on page 1 (index 6 < 7).
        let rawCands = engine.decode(rawCode: rawCode, context: context, limit: 210, includePrefixes: false)
        let rawFullSpan = rawCands.filter { !$0.isPartial }
        XCTAssertGreaterThanOrEqual(rawFullSpan.count, 7, "Expected at least 7 full-span candidates for 5-key input '\(rawCode)'")

        let rank7Target = rawFullSpan[6].text
        let rawExactRank = rawCands.firstIndex(where: { !$0.isPartial && $0.text == rank7Target })
        let rawFirstPageHit = rawExactRank.map { $0 < 7 } ?? false
        XCTAssertEqual(rawExactRank, 6)
        XCTAssertTrue(rawFirstPageHit, "Under raw profile (includePrefixes=false), full-span rank 7 is on page 1")

        // Production decode (limit: 210, includePrefixes: true) interleaves prefix candidates and caps full-span candidates,
        // so full-span rank 7 is dropped and must NOT be counted as firstPageHit or a single-selection hit.
        let prodCands = engine.decode(rawCode: rawCode, context: context, limit: 210, includePrefixes: true)
        let prodExactRank = prodCands.firstIndex(where: { !$0.isPartial && $0.text == rank7Target })
        let prodFirstPageHit = prodExactRank.map { $0 < 7 } ?? false
        XCTAssertNil(prodExactRank, "Under production profile (includePrefixes=true), 5-key full-span rank 7 should be dropped")
        XCTAssertFalse(prodFirstPageHit, "Dropped rank 7 full-span candidate must not be counted as firstPageHit")

        for cand in prodCands.prefix(7) {
            var trial = CompositionSession()
            for ch in rawCode { trial.append(ch) }
            if case .committed(let result) = trial.select(candidate: cand, formatter: formatter) {
                XCTAssertNotEqual(
                    result.text,
                    rank7Target,
                    "Dropped rank 7 full-span candidate must not be a single-selection hit under production profile"
                )
            }
        }
    }

    func testOptionalEmojiExpansionMatchesProductionPath() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "xc", text: "笑哭", weight: 5000)

        let engine = LexiconEngine(
            scheme: scheme,
            lexicon: lexicon,
            enableFuzzyTyping: false
        )
        let rawCode = "xc"
        let baseCands = engine.decode(rawCode: rawCode, context: TypingContext(), limit: 210, includePrefixes: true)
        XCTAssertEqual(baseCands.first?.text, "笑哭")
        XCTAssertFalse(baseCands.contains(where: { $0.isEmoji }))

        let emojiLexicon = EmojiLexicon(entries: ["笑哭": ["🤣", "😂"]])
        let expanded = EmojiCandidateExpander.expand(
            candidates: baseCands,
            rawCode: rawCode,
            lexicon: emojiLexicon
        )
        XCTAssertEqual(expanded.first?.text, "笑哭")
        XCTAssertEqual(expanded.filter(\.isEmoji).map(\.text), ["🤣", "😂"])
    }
}
