import CryptoKit
import Foundation
import XCTest
@testable import MixedCore

final class UsageDailyLoggerTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixedinput-usage-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tempDir)
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    private final class FakeClock: @unchecked Sendable {
        private let lock = NSLock()
        private var currentDate: Date

        init(_ date: Date) {
            self.currentDate = date
        }

        func now() -> Date {
            lock.withLock { currentDate }
        }

        func nowInterval() -> TimeInterval {
            now().timeIntervalSinceReferenceDate
        }

        func advance(by seconds: TimeInterval) {
            lock.withLock {
                currentDate = currentDate.addingTimeInterval(seconds)
            }
        }
    }

    private final class StubEngine: InputEngine, @unchecked Sendable {
        private let lock = NSLock()
        private let candidatesByCode: [String: [Candidate]]
        private let delaySeconds: TimeInterval

        init(candidatesByCode: [String: [Candidate]], delaySeconds: TimeInterval = 0) {
            self.candidatesByCode = candidatesByCode
            self.delaySeconds = delaySeconds
        }

        var cacheVersion: EngineCacheVersion? { nil }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: true)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            if delaySeconds > 0 {
                Thread.sleep(forTimeInterval: delaySeconds)
            }
            return lock.withLock {
                let items = candidatesByCode[rawCode.lowercased()] ?? []
                return Array(items.prefix(limit))
            }
        }

        func recordSelection(rawCode: String, selectedText: String) {}
        func revertSelection(rawCode: String, selectedText: String) {}
        func forgetSelection(rawCode: String, selectedText: String) {}
        func recordSelectionWithFeedback(rawCode: String, chosenText: String, skippedTopTexts: [String], precedingText: String, appPrior: AppLanguagePrior) {}
        func revertSelectionWithFeedback(rawCode: String, chosenText: String, skippedTopTexts: [String], precedingText: String, appPrior: AppLanguagePrior) {}
        func observeTopicText(_ text: String) {}
        func prewarmContext(_ precedingText: String) {}
    }

    private func makeDate(year: Int, month: Int, day: Int) -> Date {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0)!
        return cal.date(from: DateComponents(year: year, month: month, day: day, hour: 12, minute: 0, second: 0))!
    }

    private func readJSONObjects(at url: URL) throws -> [[String: Any]] {
        let data = try Data(contentsOf: url)
        let lines = String(decoding: data, as: UTF8.self)
            .split(whereSeparator: \.isNewline)
        return try lines.map { line in
            let obj = try JSONSerialization.jsonObject(with: Data(line.utf8))
            return try XCTUnwrap(obj as? [String: Any])
        }
    }

    private func readRecords(at url: URL) throws -> [UsageDailyRecord] {
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        return try String(decoding: data, as: UTF8.self)
            .split(whereSeparator: \.isNewline)
            .map { try decoder.decode(UsageDailyRecord.self, from: Data($0.utf8)) }
    }

    private func makeCandidate(_ text: String, rawCode: String, consumedLength: Int? = nil) -> Candidate {
        let consumed = consumedLength ?? rawCode.count
        let slice = String(rawCode.prefix(consumed))
        return Candidate(
            text: text,
            rawCode: rawCode,
            score: 1.0,
            source: .lexicon,
            segments: [DecodedSegment(rawSlice: slice, text: text, isEnglish: false)],
            consumedCodeLength: consumed
        )
    }

    private func typeLetters(_ letters: String, sessionID: String, seq: inout UInt64, host: InputSessionHost, context: TypingContext) {
        for ch in letters {
            seq += 1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sessionID,
                generation: 1,
                sequence: seq,
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch),
                pageSize: 7,
                firstRowSize: 7,
                context: context
            ))
            if resp.candidatesPending {
                _ = host.awaitCandidates(AwaitCandidatesRequest(sessionID: sessionID, generation: 1, sequence: seq))
            }
        }
    }

    // MARK: - FrictionEventType Schema Drift

    func testFrictionEventDecodesLegacyPunctuationFlipAndRoundTrips() throws {
        let legacyJSON = """
        {"timestamp":1765000000,"type":"punctuation_flip","app_prior":"balanced","raw_code":"ni","top_candidates":["你"],"chosen_text":"，","chosen_rank":0,"preceding_tail":"你好"}
        """
        let event = try JSONDecoder().decode(FrictionEvent.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(event.type, .unknown("punctuation_flip"))
        XCTAssertEqual(event.type.rawValue, "punctuation_flip")
        XCTAssertEqual(event.chosenText, "，")

        let reencoded = try JSONEncoder().encode(event)
        let dict = try XCTUnwrap(JSONSerialization.jsonObject(with: reencoded) as? [String: Any])
        XCTAssertEqual(dict["type"] as? String, "punctuation_flip")

        let knownTypes: [FrictionEventType] = [
            .nonTop1Select, .backspaceRetype, .forgetCandidate, .multiStepCompose
        ]
        for t in knownTypes {
            XCTAssertEqual(FrictionEventType(rawValue: t.rawValue), t)
            let data = try JSONEncoder().encode(t)
            let decoded = try JSONDecoder().decode(FrictionEventType.self, from: data)
            XCTAssertEqual(decoded, t)
        }
    }

    // MARK: - UsageDailyLogger Direct Unit Tests

    func testUsageDailyLoggerSchemaHistogramBucketingAndAppendOnlyFlush() throws {
        let logURL = tempDir.appendingPathComponent("usage_daily.jsonl")
        let clock = FakeClock(makeDate(year: 2026, month: 12, day: 20))
        let utc = TimeZone(secondsFromGMT: 0)!
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+1",
            modelManifestHash: "abc123def456",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { clock.now() },
            timeZone: utc
        )

        let codeCtx = TypingContext(precedingText: "secret_password_value", frontmostBundleID: "com.apple.Terminal", appPrior: .englishHeavy)
        let cnCtx = TypingContext(precedingText: "机密文本", frontmostBundleID: "com.tencent.xinWeChat", appPrior: .chineseHeavy)

        logger.recordCommit(context: codeCtx, committedChars: 2, selectedRank1Based: 1)
        logger.recordCommit(context: codeCtx, committedChars: 3, selectedRank1Based: 2)
        logger.recordCommit(context: codeCtx, committedChars: 4, selectedRank1Based: 7)
        logger.recordCommit(context: codeCtx, committedChars: 5, selectedRank1Based: 8)
        logger.recordCommit(context: codeCtx, committedChars: 9, selectedRank1Based: 1, isFallbackOnly: true) // skipped
        logger.recordPrefixCommit(context: codeCtx)
        logger.recordPostCommitBackspace(context: codeCtx)
        logger.recordPageFlip(context: codeCtx)
        logger.recordForget(context: codeCtx)
        logger.recordCommit(context: cnCtx, committedChars: 1, selectedRank1Based: 1)

        // Flush batch 1
        logger.flush()

        // Advance day and record another delta row
        clock.advance(by: 86_400)
        logger.updateModelManifestHash("999888777666")
        logger.recordCommit(context: codeCtx, committedChars: 2, selectedRank1Based: 3)
        logger.flush()

        let expectedKeys: Set<String> = [
            "schema_version",
            "date",
            "engine_build_hash",
            "model_manifest_hash",
            "app_prior",
            "commits",
            "committed_chars",
            "rank_1_commits",
            "rank_2_to_7_commits",
            "rank_paged_commits",
            "prefix_commits",
            "prefix_rank_1_commits",
            "prefix_rank_2_to_7_commits",
            "prefix_rank_paged_commits",
            "post_commit_backspace_5s",
            "post_commit_deleted_chars_5s",
            "post_commit_deleted_commits_5s",
            "page_flips",
            "forgets",
        ]

        let rawRows = try readJSONObjects(at: logURL)
        XCTAssertEqual(rawRows.count, 3)
        for row in rawRows {
            XCTAssertEqual(Set(row.keys), expectedKeys)
            XCTAssertEqual(row["schema_version"] as? Int, 1)
        }

        let rawText = try String(contentsOf: logURL, encoding: .utf8)
        XCTAssertFalse(rawText.contains("secret_password_value"))
        XCTAssertFalse(rawText.contains("机密文本"))
        XCTAssertFalse(rawText.contains("com.apple.Terminal"))
        XCTAssertFalse(rawText.contains("com.tencent.xinWeChat"))

        let records = try readRecords(at: logURL)
        let day1Cn = try XCTUnwrap(records.first { $0.date == "2026-12-20" && $0.appPrior == UserMemory.scopeKey(for: .chineseHeavy) })
        XCTAssertEqual(day1Cn.commits, 1)
        XCTAssertEqual(day1Cn.committedChars, 1)
        XCTAssertEqual(day1Cn.rank1Commits, 1)

        let day1Code = try XCTUnwrap(records.first { $0.date == "2026-12-20" && $0.appPrior == UserMemory.scopeKey(for: .englishHeavy) })
        XCTAssertEqual(day1Code.engineBuildHash, "0.2.0+1")
        XCTAssertEqual(day1Code.modelManifestHash, "abc123def456")
        XCTAssertEqual(day1Code.commits, 4)
        XCTAssertEqual(day1Code.committedChars, 14)
        XCTAssertEqual(day1Code.rank1Commits, 1)
        XCTAssertEqual(day1Code.rank2To7Commits, 2)
        XCTAssertEqual(day1Code.rankPagedCommits, 1)
        XCTAssertEqual(day1Code.prefixCommits, 1)
        XCTAssertEqual(day1Code.prefixRank1Commits, 1)
        XCTAssertEqual(day1Code.prefixRank2To7Commits, 0)
        XCTAssertEqual(day1Code.prefixRankPagedCommits, 0)
        XCTAssertEqual(day1Code.postCommitBackspace5s, 1)
        XCTAssertEqual(day1Code.postCommitDeletedChars5s, 0)
        XCTAssertEqual(day1Code.postCommitDeletedCommits5s, 0)
        XCTAssertEqual(day1Code.pageFlips, 1)
        XCTAssertEqual(day1Code.forgets, 1)

        let day2Code = try XCTUnwrap(records.first { $0.date == "2026-12-21" && $0.appPrior == UserMemory.scopeKey(for: .englishHeavy) })
        XCTAssertEqual(day2Code.modelManifestHash, "999888777666")
        XCTAssertEqual(day2Code.commits, 1)
        XCTAssertEqual(day2Code.rank2To7Commits, 1)
    }

    func testUsageDailyLoggerSkipsSecureFieldsAndBlockedBundles() throws {
        let logURL = tempDir.appendingPathComponent("blocked.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "test",
            modelManifestHash: "none",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { fixedDate },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )

        let secureCtx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced, isSecureField: true)
        logger.recordCommit(context: secureCtx, committedChars: 4, selectedRank1Based: 1)
        logger.recordPrefixCommit(context: secureCtx)
        logger.recordPostCommitBackspace(context: secureCtx)
        logger.recordPostCommitDeletedChar(context: secureCtx, commitFullyDeleted: true)
        logger.recordPageFlip(context: secureCtx)
        logger.recordForget(context: secureCtx)

        for bundle in [
            "com.1password.1password",
            "com.agilebits.onepassword7",
            "com.bitwarden.desktop",
            "com.apple.keychainaccess",
            "com.apple.Passwords",
            "com.keepassxc.keepassxc",
        ] {
            let ctx = TypingContext(frontmostBundleID: bundle, appPrior: .balanced)
            logger.recordCommit(context: ctx, committedChars: 3, selectedRank1Based: 1)
            logger.recordForget(context: ctx)
        }

        logger.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: logURL.path))
    }

    func testUsageDailyLoggerFlushesOnDeinitAndHashesManifest() throws {
        let modelDir = tempDir.appendingPathComponent("models", isDirectory: true)
        XCTAssertEqual(UsageDailyLogger.modelManifestHash(in: modelDir), "none")

        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        let manifestData = Data(#"{"schemaVersion":1,"decoderVersion":"d1","rescorerVersion":"r1","checksums":{}}"#.utf8)
        let manifestURL = modelDir.appendingPathComponent("manifest.json")
        try manifestData.write(to: manifestURL)
        let expectedPrefix = String(SHA256.hash(data: manifestData).map { String(format: "%02x", $0) }.joined().prefix(12))
        XCTAssertEqual(UsageDailyLogger.modelManifestHash(in: modelDir), expectedPrefix)

        let logURL = tempDir.appendingPathComponent("deinit.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        do {
            let scopedLogger = UsageDailyLogger(
                logURL: logURL,
                engineBuildHash: "build-x",
                modelManifestHash: expectedPrefix,
                flushEventThreshold: 100,
                flushIntervalSeconds: 0,
                clock: { fixedDate },
                timeZone: TimeZone(secondsFromGMT: 0)!
            )
            scopedLogger.recordCommit(context: TypingContext(), committedChars: 2, selectedRank1Based: 1)
        }
        let records = try readRecords(at: logURL)
        XCTAssertEqual(records.count, 1)
        XCTAssertEqual(records[0].commits, 1)
        XCTAssertEqual(records[0].modelManifestHash, expectedPrefix)
    }

    // MARK: - InputSessionHost Integration

    func testCoordinatorRecordsUsageCountersAndEnforces5sBackspaceWindow() throws {
        let logURL = tempDir.appendingPathComponent("coordinator_usage.jsonl")
        let clock = FakeClock(makeDate(year: 2026, month: 12, day: 20))
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+test",
            modelManifestHash: "112233445566",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { clock.now() },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )

        let niCandidates = (1...10).map { i in makeCandidate("字\(i)", rawCode: "ni") }
        let comboCandidates = [
            makeCandidate("你", rawCode: "nihc", consumedLength: 2),
            makeCandidate("你好", rawCode: "nihc"),
        ]
        let engine = StubEngine(candidatesByCode: [
            "ni": niCandidates,
            "nihc": comboCandidates,
            "hc": [makeCandidate("好", rawCode: "hc")],
        ])

        // enableFrictionLogging is intentionally FALSE: usage_daily must still record integer counters.
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableFrictionLogging: false),
            engineProvider: { engine },
            usageDailyLogger: logger,
            nowProvider: { clock.nowInterval() }
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        let sid = "usage-session"
        var seq: UInt64 = 0

        // 1) Rank 1 commit + two backspaces within <= 5s (must count post_commit_backspace_5s ONCE)
        typeLetters("ni", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", pageSize: 7, firstRowSize: 7, context: ctx))
        clock.advance(by: 4.5)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: ctx))
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: ctx))

        // 2) Rank 2 commit + backspace after 5.1s (must NOT count post_commit_backspace_5s)
        typeLetters("ni", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 19, characters: "2", charactersIgnoringModifiers: "2", pageSize: 7, firstRowSize: 7, context: ctx))
        clock.advance(by: 5.1)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: ctx))

        // 3) Page flip ('=') + select paged candidate (rank 8)
        typeLetters("ni", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 24, characters: "=", charactersIgnoringModifiers: "=", pageSize: 7, firstRowSize: 7, context: ctx))
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 18, characters: "1", charactersIgnoringModifiers: "1", pageSize: 7, firstRowSize: 7, context: ctx))

        // 4) Prefix commit ('你' from 'nihc'), remaining code becomes 'hc' -> candidate '好'
        typeLetters("nihc", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 18, characters: "1", charactersIgnoringModifiers: "1", pageSize: 7, firstRowSize: 7, context: ctx))
        // 5) Forget highlighted candidate (Shift+Delete) then commit remaining ('好') via Space
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", modifiers: [.shift], pageSize: 7, firstRowSize: 7, context: ctx))
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", pageSize: 7, firstRowSize: 7, context: ctx))

        logger.flush()
        let records = try readRecords(at: logURL)
        XCTAssertEqual(records.count, 1)
        let r = records[0]
        XCTAssertEqual(r.commits, 4)
        XCTAssertEqual(r.rank1Commits, 2)
        XCTAssertEqual(r.rank2To7Commits, 1)
        XCTAssertEqual(r.rankPagedCommits, 1)
        XCTAssertEqual(r.prefixCommits, 1)
        XCTAssertEqual(r.prefixRank1Commits, 1)
        XCTAssertEqual(r.prefixRank2To7Commits, 0)
        XCTAssertEqual(r.prefixRankPagedCommits, 0)
        XCTAssertEqual(r.postCommitBackspace5s, 1)
        XCTAssertEqual(r.postCommitDeletedChars5s, 2)
        XCTAssertEqual(r.postCommitDeletedCommits5s, 0)
        XCTAssertEqual(r.pageFlips, 1)
        XCTAssertEqual(r.forgets, 1)
        XCTAssertEqual(r.committedChars, 3 + 3 + 3 + 2) // Pangu-spaced "字 1" + "字 2" + "字 8" + "你好"
    }

    func testCoordinatorSkipsBarrierTimeoutFallbackCommitInUsageLogger() throws {
        let logURL = tempDir.appendingPathComponent("fallback_usage.jsonl")
        let clock = FakeClock(makeDate(year: 2026, month: 12, day: 20))
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+test",
            modelManifestHash: "none",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { clock.now() },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )
        let slowEngine = StubEngine(candidatesByCode: ["ni": [makeCandidate("你", rawCode: "ni")]], delaySeconds: 0.25)
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableFrictionLogging: false),
            engineProvider: { slowEngine },
            usageDailyLogger: logger,
            nowProvider: { clock.nowInterval() },
            panelBarrierTimeoutSeconds: 0.01
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        let sid = "fallback-session"

        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 1, kind: .keyDown, keyCode: 0, characters: "n", charactersIgnoringModifiers: "n", context: ctx))
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: 2, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", context: ctx))

        logger.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: logURL.path))
    }

    // MARK: - Build Hash, Prefix Rank & Deleted Char Telemetry

    private func makeTestBundle(name: String, info: [String: Any]) throws -> Bundle {
        let bundleURL = tempDir.appendingPathComponent("\(name).bundle", isDirectory: true)
        let contentsURL = bundleURL.appendingPathComponent("Contents", isDirectory: true)
        try FileManager.default.createDirectory(at: contentsURL, withIntermediateDirectories: true)
        let plistData = try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
        try plistData.write(to: contentsURL.appendingPathComponent("Info.plist"))
        return try XCTUnwrap(Bundle(url: bundleURL))
    }

    func testDefaultEngineBuildHashFormatsGitCommitAndFallbacks() throws {
        let withCommit = try makeTestBundle(name: "WithCommit", info: [
            "CFBundleShortVersionString": "0.2.0",
            "CFBundleVersion": "1",
            "MixedInputGitCommit": "a1b2c3d",
        ])
        XCTAssertEqual(UsageDailyLogger.defaultEngineBuildHash(bundle: withCommit), "0.2.0+1-a1b2c3d")

        let withDirtyCommit = try makeTestBundle(name: "WithDirtyCommit", info: [
            "CFBundleShortVersionString": "0.2.0",
            "CFBundleVersion": "1",
            "MixedInputGitCommit": "a1b2c3d-dirty",
        ])
        XCTAssertEqual(UsageDailyLogger.defaultEngineBuildHash(bundle: withDirtyCommit), "0.2.0+1-a1b2c3d-dirty")

        let commitOnly = try makeTestBundle(name: "CommitOnly", info: [
            "MixedInputGitCommit": "202612201830",
        ])
        XCTAssertEqual(UsageDailyLogger.defaultEngineBuildHash(bundle: commitOnly), "202612201830")

        let versionOnly = try makeTestBundle(name: "VersionOnly", info: [
            "CFBundleShortVersionString": "0.2.0",
            "CFBundleVersion": "1",
            "MixedInputGitCommit": "   ",
        ])
        XCTAssertEqual(UsageDailyLogger.defaultEngineBuildHash(bundle: versionOnly), "0.2.0+1")

        let emptyBundle = try makeTestBundle(name: "EmptyInfo", info: [:])
        XCTAssertEqual(UsageDailyLogger.defaultEngineBuildHash(bundle: emptyBundle), "unknown")
    }

    func testLegacyUsageDailyRecordDecodesMissingNewFieldsAsZero() throws {
        let legacyJSON = """
        {"schema_version":1,"date":"2026-12-20","engine_build_hash":"0.2.0+1","model_manifest_hash":"abc123def456","app_prior":"balanced","commits":10,"committed_chars":30,"rank_1_commits":8,"rank_2_to_7_commits":2,"rank_paged_commits":0,"prefix_commits":1,"post_commit_backspace_5s":1,"page_flips":0,"forgets":0}
        """
        let record = try JSONDecoder().decode(UsageDailyRecord.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(record.commits, 10)
        XCTAssertEqual(record.prefixRank1Commits, 0)
        XCTAssertEqual(record.prefixRank2To7Commits, 0)
        XCTAssertEqual(record.prefixRankPagedCommits, 0)
        XCTAssertEqual(record.postCommitDeletedChars5s, 0)
        XCTAssertEqual(record.postCommitDeletedCommits5s, 0)
    }

    func testCoordinatorRecordsPrefixCommitRanksForNonTop1AndPagedSelections() throws {
        let logURL = tempDir.appendingPathComponent("prefix_ranks.jsonl")
        let clock = FakeClock(makeDate(year: 2026, month: 12, day: 20))
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+1-deadbee",
            modelManifestHash: "112233445566",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { clock.now() },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )

        let step1Candidates = [
            makeCandidate("你好世界", rawCode: "nihcujjp"),
            makeCandidate("你", rawCode: "nihcujjp", consumedLength: 2),
        ]
        var step2Candidates = (1...7).map { i in makeCandidate("项\(i)", rawCode: "hcujjp") }
        step2Candidates.append(makeCandidate("好", rawCode: "hcujjp", consumedLength: 2))
        let engine = StubEngine(candidatesByCode: [
            "nihcujjp": step1Candidates,
            "hcujjp": step2Candidates,
            "ujjp": [makeCandidate("世界", rawCode: "ujjp")],
        ])

        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableFrictionLogging: false),
            engineProvider: { engine },
            usageDailyLogger: logger,
            nowProvider: { clock.nowInterval() }
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        let sid = "prefix-rank-session"
        var seq: UInt64 = 0

        typeLetters("nihcujjp", sessionID: sid, seq: &seq, host: host, context: ctx)
        // Pick rank 2 prefix ('你')
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 19, characters: "2", charactersIgnoringModifiers: "2", pageSize: 7, firstRowSize: 7, context: ctx))
        // Page flip ('=') then pick rank 8 prefix ('好')
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 24, characters: "=", charactersIgnoringModifiers: "=", pageSize: 7, firstRowSize: 7, context: ctx))
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 18, characters: "1", charactersIgnoringModifiers: "1", pageSize: 7, firstRowSize: 7, context: ctx))
        // Commit remaining ('世界') at rank 1 via Space
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", pageSize: 7, firstRowSize: 7, context: ctx))

        logger.flush()
        let records = try readRecords(at: logURL)
        XCTAssertEqual(records.count, 1)
        let r = records[0]
        XCTAssertEqual(r.commits, 1)
        XCTAssertEqual(r.rank1Commits, 1)
        XCTAssertEqual(r.prefixCommits, 2)
        XCTAssertEqual(r.prefixRank1Commits, 0)
        XCTAssertEqual(r.prefixRank2To7Commits, 1)
        XCTAssertEqual(r.prefixRankPagedCommits, 1)
        XCTAssertEqual(r.pageFlips, 1)
    }

    func testCoordinatorTracksPartialFullAndClampedExcessPostCommitBackspaces() throws {
        let logURL = tempDir.appendingPathComponent("backspace_chars.jsonl")
        let clock = FakeClock(makeDate(year: 2026, month: 12, day: 20))
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+1-deadbee",
            modelManifestHash: "112233445566",
            flushEventThreshold: 100,
            flushIntervalSeconds: 0,
            clock: { clock.now() },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )
        let engine = StubEngine(candidatesByCode: [
            "nihc": [makeCandidate("你好", rawCode: "nihc")],
            "ujjp": [makeCandidate("世界", rawCode: "ujjp")],
        ])
        let host = InputSessionHost(
            settings: AppSettingsSnapshot(enableFrictionLogging: false),
            engineProvider: { engine },
            usageDailyLogger: logger,
            nowProvider: { clock.nowInterval() }
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        let sid = "backspace-chars-session"
        var seq: UInt64 = 0

        // 1) Commit 2-char "你好" and delete only 1 char within 5s (partial delete)
        typeLetters("nihc", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", pageSize: 7, firstRowSize: 7, context: ctx))
        clock.advance(by: 1.0)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: ctx))

        // 2) Commit 2-char "世界" and press Backspace 4 times within 5s (full delete + 2 excess backspaces clamped)
        typeLetters("ujjp", sessionID: sid, seq: &seq, host: host, context: ctx)
        seq += 1
        _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 49, characters: " ", charactersIgnoringModifiers: " ", pageSize: 7, firstRowSize: 7, context: ctx))
        clock.advance(by: 1.0)
        for _ in 0..<4 {
            seq += 1
            _ = host.handleKeyEvent(ShellKeyEvent(sessionID: sid, generation: 1, sequence: seq, kind: .keyDown, keyCode: 51, characters: "\u{7F}", charactersIgnoringModifiers: "\u{7F}", context: ctx))
        }

        logger.flush()
        let records = try readRecords(at: logURL)
        XCTAssertEqual(records.count, 1)
        let r = records[0]
        XCTAssertEqual(r.commits, 2)
        XCTAssertEqual(r.committedChars, 4)
        XCTAssertEqual(r.postCommitBackspace5s, 2)
        XCTAssertEqual(r.postCommitDeletedChars5s, 3)
        XCTAssertEqual(r.postCommitDeletedCommits5s, 1)
    }

    // MARK: - On-Demand Flush Timer & Concurrency

    private func waitUntil(
        timeout: TimeInterval,
        pollInterval: TimeInterval = 0.01,
        condition: () -> Bool
    ) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() {
                return true
            }
            Thread.sleep(forTimeInterval: pollInterval)
        }
        return condition()
    }

    func testOnDemandFlushTimerIdleArmsOnEventAndDisarmsAfterAutoFlush() throws {
        let logURL = tempDir.appendingPathComponent("timer_auto_flush.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+timer",
            modelManifestHash: "abc123def456",
            flushEventThreshold: 20,
            flushIntervalSeconds: 0.15,
            clock: { fixedDate },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )

        // Idle right after initialization: no timer armed.
        XCTAssertFalse(logger.isFlushTimerArmed)

        // Blocked contexts and fallback-only commits must not arm the timer.
        let secureCtx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced, isSecureField: true)
        logger.recordCommit(context: secureCtx, committedChars: 2, selectedRank1Based: 1)
        logger.recordCommit(context: TypingContext(), committedChars: 2, selectedRank1Based: 1, isFallbackOnly: true)
        XCTAssertFalse(logger.isFlushTimerArmed)

        // Recording below threshold arms the one-shot timer.
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        logger.recordCommit(context: ctx, committedChars: 3, selectedRank1Based: 1)
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 2)
        XCTAssertTrue(logger.isFlushTimerArmed)

        // Wait for the one-shot timer to fire, flush, and disarm itself.
        let flushed = waitUntil(timeout: 2.0) {
            !logger.isFlushTimerArmed && FileManager.default.fileExists(atPath: logURL.path)
        }
        XCTAssertTrue(flushed, "Expected on-demand timer to flush and disarm within timeout")
        XCTAssertFalse(logger.isFlushTimerArmed)

        // Ensure any in-flight write on ioQueue is complete and check content.
        logger.flush(sync: true)
        let records = try readRecords(at: logURL)
        XCTAssertEqual(records.count, 1)
        XCTAssertEqual(records[0].commits, 2)
        XCTAssertEqual(records[0].committedChars, 5)
        XCTAssertEqual(records[0].rank1Commits, 1)
        XCTAssertEqual(records[0].rank2To7Commits, 1)
        XCTAssertFalse(logger.isFlushTimerArmed)
    }

    func testOnDemandFlushTimerCancelledImmediatelyByThresholdAndManualFlush() throws {
        let logURL = tempDir.appendingPathComponent("timer_cancel.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+cancel",
            modelManifestHash: "none",
            flushEventThreshold: 3,
            flushIntervalSeconds: 60.0,
            clock: { fixedDate },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)

        XCTAssertFalse(logger.isFlushTimerArmed)

        // Below threshold -> timer armed.
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
        XCTAssertTrue(logger.isFlushTimerArmed)

        // Reaching threshold -> drains and disarms immediately.
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
        XCTAssertFalse(logger.isFlushTimerArmed)

        // Subsequent event below threshold re-arms timer; manual flush(sync: true) disarms it immediately.
        logger.recordCommit(context: ctx, committedChars: 4, selectedRank1Based: 2)
        XCTAssertTrue(logger.isFlushTimerArmed)
        logger.flush(sync: true)
        XCTAssertFalse(logger.isFlushTimerArmed)

        let records = try readRecords(at: logURL)
        let totalCommits = records.reduce(0) { $0 + $1.commits }
        let totalChars = records.reduce(0) { $0 + $1.committedChars }
        XCTAssertEqual(totalCommits, 4)
        XCTAssertEqual(totalChars, 10)
    }

    func testFlushIntervalNonPositiveNeverArmsTimer() throws {
        let logURL = tempDir.appendingPathComponent("timer_disabled.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+disabled",
            modelManifestHash: "none",
            flushEventThreshold: 20,
            flushIntervalSeconds: 0,
            clock: { fixedDate },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
        XCTAssertFalse(logger.isFlushTimerArmed)
        logger.flush(sync: true)
        XCTAssertFalse(logger.isFlushTimerArmed)
    }

    func testSteadyStateAppendRecoversWhenLogDirectoryIsRemovedAtRuntime() throws {
        let nestedDir = tempDir.appendingPathComponent("nested/logs", isDirectory: true)
        let logURL = nestedDir.appendingPathComponent("usage_daily.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let logger = UsageDailyLogger(
            logURL: logURL,
            engineBuildHash: "0.2.0+recover",
            modelManifestHash: "none",
            flushEventThreshold: 20,
            flushIntervalSeconds: 0,
            clock: { fixedDate },
            timeZone: TimeZone(secondsFromGMT: 0)!
        )
        let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)

        // Initial write creates directory & file.
        logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
        logger.flush(sync: true)
        XCTAssertEqual(try readRecords(at: logURL).count, 1)

        // Steady-state append writes via FileHandle.
        logger.recordCommit(context: ctx, committedChars: 3, selectedRank1Based: 1)
        logger.flush(sync: true)
        XCTAssertEqual(try readRecords(at: logURL).count, 2)

        // Remove directory at runtime; next flush must fall back to recreating directory + atomic write.
        try FileManager.default.removeItem(at: nestedDir)
        logger.recordCommit(context: ctx, committedChars: 4, selectedRank1Based: 2)
        logger.flush(sync: true)

        let recovered = try readRecords(at: logURL)
        XCTAssertEqual(recovered.count, 1)
        XCTAssertEqual(recovered[0].commits, 1)
        XCTAssertEqual(recovered[0].committedChars, 4)
        XCTAssertEqual(recovered[0].rank2To7Commits, 1)
    }

    func testConcurrentRecordFlushTimerAndDeinitPreservesExactCounts() throws {
        let logURL = tempDir.appendingPathComponent("concurrent_usage.jsonl")
        let fixedDate = makeDate(year: 2026, month: 12, day: 20)
        let workerCount = 6
        let commitsPerWorker = 100
        let expectedTotalCommits = workerCount * commitsPerWorker

        do {
            let logger = UsageDailyLogger(
                logURL: logURL,
                engineBuildHash: "0.2.0+concurrent",
                modelManifestHash: "deadbeef1234",
                flushEventThreshold: 7,
                flushIntervalSeconds: 0.1,
                clock: { fixedDate },
                timeZone: TimeZone(secondsFromGMT: 0)!
            )
            let ctx = TypingContext(frontmostBundleID: "com.apple.TextEdit", appPrior: .balanced)
            DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
                for i in 0..<commitsPerWorker {
                    logger.recordCommit(context: ctx, committedChars: 2, selectedRank1Based: 1)
                    if (i + worker) % 13 == 0 {
                        logger.flush(sync: false)
                    } else if (i + worker) % 29 == 0 {
                        logger.flush(sync: true)
                    }
                    if i % 25 == 0 {
                        Thread.sleep(forTimeInterval: 0.005)
                    }
                }
            }
            // Leave any trailing buffered events to be flushed by deinit.
        }

        let records = try readRecords(at: logURL)
        let totalCommits = records.reduce(0) { $0 + $1.commits }
        let totalChars = records.reduce(0) { $0 + $1.committedChars }
        let totalRank1 = records.reduce(0) { $0 + $1.rank1Commits }
        XCTAssertEqual(totalCommits, expectedTotalCommits)
        XCTAssertEqual(totalChars, expectedTotalCommits * 2)
        XCTAssertEqual(totalRank1, expectedTotalCommits)
    }
}
