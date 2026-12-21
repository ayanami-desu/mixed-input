import Foundation
#if canImport(SQLite3)
import SQLite3
#elseif canImport(CSQLite3)
import CSQLite3
#endif
import XCTest
@testable import MixedCore

final class UserMemoryOddPrefixTests: XCTestCase {
    func testOddPrefixIndexCorrectnessAndLifecycleParity() throws {
        let dir = try makeTempDir("odd-prefix-index")
        defer { try? FileManager.default.removeItem(at: dir) }
        let dbURL = dir.appendingPathComponent("user.sqlite")

        let mem = UserMemory(sqliteURL: dbURL)

        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).isEmpty)

        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 100)
        mem.recordSelection(rawCode: "dvle", selectedText: "对乐", timestamp: 101)
        mem.recordSelection(rawCode: "dvla", selectedText: "对拉", timestamp: 102)
        mem.recordSelection(rawCode: "dvlz", selectedText: "对组", timestamp: 103)
        mem.recordSelection(rawCode: "dvza", selectedText: "对杂", timestamp: 104)
        mem.recordSelection(rawCode: "dvzz", selectedText: "对资", timestamp: 105)
        mem.recordSelection(rawCode: "vegegsng", selectedText: "这个功能", timestamp: 106)

        // Repeated update must not duplicate code in prefix bucket.
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 107)
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 108)

        var snap = mem.snapshot()
        let expectedDvl = Set(["对了", "对乐", "对拉", "对组"])
        for variant in ["dvl", "DVL", "dVl"] {
            let res = snap.userPhrases(matchingPrefix: variant, exactCodeLength: 4)
            XCTAssertEqual(res.count, 4, "No duplicate entries expected for prefix \(variant)")
            XCTAssertEqual(Set(res.map(\.text)), expectedDvl)
        }

        let dvlEntries = snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4)
        let wDuiLe = try XCTUnwrap(dvlEntries.first(where: { $0.text == "对了" })?.weight)
        let wDuiYue = try XCTUnwrap(dvlEntries.first(where: { $0.text == "对乐" })?.weight)
        XCTAssertGreaterThan(wDuiLe, wDuiYue)

        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvz", exactCodeLength: 4).map(\.text)), Set(["对杂", "对资"]))
        XCTAssertEqual(snap.userPhrases(matchingPrefix: "vegegsn", exactCodeLength: 8).map(\.text), ["这个功能"])

        // Invalid guards & length bitmask pruning.
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "", exactCodeLength: 1).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "d", exactCodeLength: 2).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 3).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 5).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dv1", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "dv-", exactCodeLength: 4).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "d中", exactCodeLength: 3).isEmpty)
        XCTAssertTrue(snap.userPhrases(matchingPrefix: "vegeg", exactCodeLength: 6).isEmpty)

        // Compact into base layer and verify delta tombstones over base-layer prefix buckets.
        mem.compactDeltaNow()
        snap = mem.snapshot()
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), expectedDvl)

        // Forgetting one sibling keeps the rest; forgetting last removes the code from the bucket.
        mem.forgetSelection(rawCode: "dvle", selectedText: "对了", timestamp: 200)
        XCTAssertEqual(Set(mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对乐", "对拉", "对组"]))
        mem.forgetSelection(rawCode: "dvle", selectedText: "对乐", timestamp: 201)
        XCTAssertEqual(Set(mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对拉", "对组"]))

        // Revert newly added code & clean up empty bucket.
        mem.recordSelection(rawCode: "kdui", selectedText: "开始", timestamp: 202)
        XCTAssertEqual(mem.snapshot().userPhrases(matchingPrefix: "kdu", exactCodeLength: 4).map(\.text), ["开始"])
        mem.revertSelection(rawCode: "kdui", selectedText: "开始")
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "kdu", exactCodeLength: 4).isEmpty)

        // Re-adding a previously tombstoned code restores it cleanly without duplication.
        mem.recordSelection(rawCode: "dvle", selectedText: "对了", timestamp: 203)
        let restored = mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4)
        XCTAssertEqual(restored.count, 3)
        XCTAssertEqual(Set(restored.map(\.text)), Set(["对了", "对拉", "对组"]))

        // Phonetic validator rebuild purges invalid phrases and rebuilds prefix index.
        mem.recordSelection(rawCode: "keiy", selectedText: "可以", timestamp: 204)
        XCTAssertEqual(mem.snapshot().userPhrases(matchingPrefix: "kei", exactCodeLength: 4).map(\.text), ["可以"])
        mem.setPhoneticMap(["可": ["ke"], "以": ["yi"]])
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "kei", exactCodeLength: 4).isEmpty)

        // Persistence reload preserves prefix index parity.
        mem.flushSync()
        mem.reloadFromDB()
        snap = mem.snapshot()
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对了", "对拉", "对组"]))
        XCTAssertEqual(Set(snap.userPhrases(matchingPrefix: "dvz", exactCodeLength: 4).map(\.text)), Set(["对杂", "对资"]))
        XCTAssertEqual(snap.userPhrases(matchingPrefix: "vegegsn", exactCodeLength: 8).map(\.text), ["这个功能"])

        // clearAll empties prefix index.
        mem.clearAll()
        XCTAssertTrue(mem.snapshot().userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).isEmpty)

        // Direct UserMemoryBaseLayer init with nil userPhraseCodesByPrefix builds index automatically.
        let base = UserMemoryBaseLayer(
            userPhrasesByCode: [
                "dvle": [LexiconEntry(text: "对了", weight: 500_000, isEnglish: false)],
                "dvlz": [LexiconEntry(text: "对组", weight: 450_000, isEnglish: false)],
            ]
        )
        let fallbackSnap = UserMemorySnapshot(
            version: 1,
            config: UserMemory.Config(),
            base: base,
            delta: UserMemoryDeltaLayer(),
            hasUserMargins: false,
            hasForgotten: false,
            hasUserFreqOrPhrases: true,
            userCodeLengthMask: 1 << 4,
            marginCodeLengthMask: 0,
            topicIndex: [:],
            activeTopicCount: 0,
            phoneticValidator: UserMemory.PhoneticValidator(hanziToCodes: [:], lookup: nil),
            nowProvider: { Date() }
        )
        XCTAssertEqual(Set(fallbackSnap.userPhrases(matchingPrefix: "dvl", exactCodeLength: 4).map(\.text)), Set(["对了", "对组"]))
    }

    func testOddPrefixLookupAndLatticeDecodeScalability() throws {
        let dir = try makeTempDir("odd-prefix-scale")
        defer { try? FileManager.default.removeItem(at: dir) }
        let letters = Array("abcdefghijklmnopqrstuvwxyz")

        func seedMemory(name: String, count: Int) -> UserMemory {
            let dbURL = dir.appendingPathComponent("\(name).sqlite")
            do {
                let initMem = UserMemory(sqliteURL: dbURL)
                initMem.flushSync()
            }
            var records: [UserWordRecord] = [
                UserWordRecord(rawCode: "dvle", text: "对了", count: 2, lastUsedTs: 1),
                UserWordRecord(rawCode: "womfqu", text: "我们去", count: 2, lastUsedTs: 2),
                UserWordRecord(rawCode: "vegegsng", text: "这个功能", count: 2, lastUsedTs: 3),
                UserWordRecord(rawCode: "womfqukjte", text: "我们去看他", count: 2, lastUsedTs: 4),
            ]
            records.reserveCapacity(count + 4)
            for i in 0..<count {
                let c0 = letters[i % 26]
                let c1 = letters[(i / 26) % 26]
                let c2 = letters[(i / 676) % 26]
                let c3 = letters[(i / 17576 + i) % 26]
                let code = String([c0, c1, c2, c3, c1, c2])
                if code != "womfqu" {
                    records.append(UserWordRecord(rawCode: code, text: "词组三", count: 1, lastUsedTs: Int64(10 + i)))
                }
            }
            var db: OpaquePointer?
            XCTAssertEqual(sqlite3_open(dbURL.path, &db), SQLITE_OK)
            XCTAssertEqual(sqlite3_exec(db, "BEGIN TRANSACTION;", nil, nil, nil), SQLITE_OK)
            seedUserFreqRecords(records, into: db)
            XCTAssertEqual(sqlite3_exec(db, "COMMIT;", nil, nil, nil), SQLITE_OK)
            sqlite3_close(db)
            return UserMemory(sqliteURL: dbURL)
        }

        let smallMem = seedMemory(name: "small", count: 100)
        let largeMem = seedMemory(name: "large", count: 10_000)
        let smallSnap = smallMem.snapshot()
        let largeSnap = largeMem.snapshot()

        let queries: [(String, Int, String?)] = [
            ("dvl", 4, "对了"),
            ("womfq", 6, "我们去"),
            ("vegegsn", 8, "这个功能"),
            ("womfqukjt", 10, "我们去看他"),
            ("zzzzzzz", 8, nil),
        ]

        let t0 = DispatchTime.now().uptimeNanoseconds
        var smallHits = 0
        for _ in 0..<1_000 {
            for (prefix, len, _) in queries {
                smallHits &+= smallSnap.userPhrases(matchingPrefix: prefix, exactCodeLength: len).count
            }
        }
        let smallMs = Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1_000_000.0

        let t1 = DispatchTime.now().uptimeNanoseconds
        var largeHits = 0
        for _ in 0..<1_000 {
            for (prefix, len, _) in queries {
                largeHits &+= largeSnap.userPhrases(matchingPrefix: prefix, exactCodeLength: len).count
            }
        }
        let largeMs = Double(DispatchTime.now().uptimeNanoseconds &- t1) / 1_000_000.0

        XCTAssertGreaterThan(smallHits, 0)
        XCTAssertEqual(largeHits, smallHits)
        XCTAssertLessThan(largeMs, max(smallMs * 5.0, 50.0))
        print(String(format: "[UserMemoryOddPrefixTests] 5000 lookups: 100=%.3f ms, 10000=%.3f ms", smallMs, largeMs))

        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "mf", text: "们", weight: 4_000_000)
        lexicon.addChineseEntry(spCode: "qu", text: "去", weight: 3_500_000)
        lexicon.addChineseEntry(spCode: "kj", text: "看", weight: 3_200_000)
        lexicon.addChineseEntry(spCode: "womf", text: "我们", weight: 3_000_000)

        let smallDec = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: smallMem, enableFuzzyTyping: false)
        let largeDec = WordLatticeDecoder(scheme: scheme, lexicon: lexicon, userMemory: largeMem, enableFuzzyTyping: false)
        let smallCands = smallDec.decode(rawCode: "womfqukjt", context: TypingContext(), topK: 8)
        let largeCands = largeDec.decode(rawCode: "womfqukjt", context: TypingContext(), topK: 8)
        XCTAssertTrue(smallCands.contains(where: { $0.text == "我们去看他" }))
        XCTAssertEqual(smallCands.map(\.text), largeCands.map(\.text))
    }
}
