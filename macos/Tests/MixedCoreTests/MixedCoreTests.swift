import Foundation
import XCTest
@testable import MixedCore

final class MixedCoreTests: XCTestCase {
    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        let thisFile = URL(fileURLWithPath: #filePath)
        let repoRoot = thisFile
            .deletingLastPathComponent() // MixedCoreTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // macos
            .deletingLastPathComponent() // repo root
        let jsonURL = repoRoot.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: jsonURL)
    }

    func testXiaoheCodecRoundTrip() throws {
        let scheme = try loadXiaoheScheme()
        XCTAssertEqual(scheme.decodeCode("wo"), "wo")
        XCTAssertEqual(scheme.decodeCode("ys"), "yong")
        XCTAssertEqual(scheme.decodeCode("hr"), "huan")
        XCTAssertEqual(scheme.decodeCode("xp"), "xie")
        XCTAssertEqual(scheme.decodeCode("dd"), "dai")
        XCTAssertEqual(scheme.decodeCode("lo"), "luo")
        XCTAssertEqual(scheme.decodeCode("ui"), "shi")
        XCTAssertEqual(scheme.decodeCode("ts"), "tong")
        XCTAssertEqual(scheme.encodeSyllable("huan"), "hr")
        XCTAssertEqual(scheme.encodeSyllable("ang"), "ah")
    }

    func testLexiconDecoderDecodesXiaoheAndEnglish() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 4000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 3000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 4500)
        lexicon.loadHotwords([UserHotword(canonical: "PyTorch", aliases: ["pytorch"], weight: 200)])

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)
        let candidates = decoder.decode(rawCode: "woyspytorchxpddma", context: TypingContext())

        XCTAssertEqual(candidates.first?.text, "我用 PyTorch 写代码")
    }

    func testPanguSpacingAndSmartAutoSpace() {
        let formatter = MixedTextFormatter()
        XCTAssertEqual(formatter.applyPanguSpacing("我用PyTorch写代码"), "我用 PyTorch 写代码")

        // Continuous English typing: `git` + Space + `status` -> `git status`
        let next = formatter.formatForCommit(
            candidateText: "status",
            precedingText: "git",
            pendingEnglishAutoSpace: true
        )
        XCTAssertEqual(next, " status")

        // Context-aware punctuation & paired Chinese quotes
        var quotes = PairedQuoteState()
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "3", quoteState: &quotes), ".")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "hello", quoteState: &quotes), ",")
        XCTAssertEqual(formatter.formatPunctuation(",", precedingText: "你好", quoteState: &quotes), "，")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "你好", quoteState: &quotes), "“")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "你好", quoteState: &quotes), "”")
        XCTAssertEqual(formatter.formatPunctuation("<", precedingText: "看", quoteState: &quotes), "《")
        XCTAssertEqual(formatter.formatPunctuation(">", precedingText: "看", quoteState: &quotes), "》")
        XCTAssertEqual(formatter.formatPunctuation("\\", precedingText: "苹果", quoteState: &quotes), "、")
        XCTAssertEqual(formatter.formatPunctuation("\"", precedingText: "hello", quoteState: &quotes), "\"")
    }

    func testLexiconEngineProtocolDecode() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "wo", text: "我", weight: 5000)
        lexicon.addChineseEntry(spCode: "ys", text: "用", weight: 4000)
        lexicon.addChineseEntry(spCode: "xp", text: "写", weight: 3000)
        lexicon.addChineseEntry(spCode: "ddma", text: "代码", weight: 4500)
        lexicon.loadHotwords([UserHotword(canonical: "PyTorch", aliases: ["pytorch"], weight: 200)])

        let engine: any InputEngine = LexiconEngine(scheme: scheme, lexicon: lexicon)
        let candidates = engine.decode(rawCode: "woyspytorchxpddma", context: TypingContext(), limit: 5)
        XCTAssertEqual(candidates.first?.text, "我用 PyTorch 写代码")
    }

    func testWorkspaceIdentifierCollisionFiltering() throws {
        let scheme = try loadXiaoheScheme()
        // High-collision 2–4 char lowercase tokens (direct syllables, boundary hazards, lowercase acronyms)
        for colliding in ["ui", "ts", "go", "ai", "db", "api", "log", "http", "json", "code", "data", "make", "push", "sync", "time"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(colliding, scheme: scheme),
                .colliding,
                "Expected \(colliding) to be classified as colliding"
            )
        }
        // Safe OOV/long/CamelCase/digit/symbol tokens are safe
        for safe in ["MixedInputDecoder", "AXUIElement", "k8s", "vLLM", "HTTP", "API", "sha256", "user_id", "traefik", "flyway", "vitest"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(safe, scheme: scheme),
                .safe,
                "Expected \(safe) to be classified as safe"
            )
        }
        // Lowercase safe workspace token must preserve existing canonical proper-noun casing
        let lexicon = LexiconStore()
        lexicon.addEnglishEntry(key: "pytorch", canonical: "PyTorch", weight: 12_000, isProperNoun: true)
        lexicon.loadWorkspaceIdentifiers(["pytorch"], scheme: scheme, enforceCollisionFilter: true, weight: 60_000)
        XCTAssertEqual(lexicon.lookupEnglish(key: "pytorch", limit: 1).first?.text, "PyTorch")
        // Secrets and single-char tokens must be ignored
        for ignored in ["a", "sk-1234567890abcdef", "ghp_secretTokenValue12345", "deadbeef0123456789abcdef"] {
            XCTAssertEqual(
                WorkspaceIdentifierClassifier.classify(ignored, scheme: scheme),
                .ignored,
                "Expected \(ignored) to be ignored"
            )
        }
    }

    func testPhoneticRoundTripVerifierBlocksHallucinations() {
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "bf", text: "本", weight: 1000)
        lexicon.addChineseEntry(spCode: "di", text: "地", weight: 1000)
        lexicon.addChineseEntry(spCode: "yy", text: "运", weight: 1000)
        lexicon.addChineseEntry(spCode: "xk", text: "行", weight: 1000)
        lexicon.addChineseEntry(spCode: "mo", text: "模", weight: 1000)
        lexicon.addChineseEntry(spCode: "xk", text: "型", weight: 1000)
        lexicon.addChineseEntry(spCode: "ai", text: "爱", weight: 1000)

        let rawCode = "bfdiyyxkaimoxk" // 本地运行 AI 模型
        // Valid mixed-language correction passes
        XCTAssertTrue(lexicon.verifyPhoneticMatch(candidate: "本地运行 AI 模型", rawCode: rawCode))
        // English translation hallucination blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "Run AI model locally", rawCode: rawCode))
        // Context echo / added word blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "现在本地运行 AI 模型", rawCode: rawCode))
        // Hallucinated comma blocked
        XCTAssertFalse(lexicon.verifyPhoneticMatch(candidate: "本地运行，AI 模型", rawCode: rawCode))
    }

    func testStandaloneDigitInMixedSentence() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "vi", text: "只", weight: 5000)
        lexicon.addChineseEntry(spCode: "fh", text: "放", weight: 5000)
        lexicon.addChineseEntry(spCode: "lqll", text: "流量", weight: 5000)
        lexicon.addEnglishEntry(key: "percent", canonical: "percent", weight: 10_000)

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)
        let candidates = decoder.decode(rawCode: "vifh5percentlqll", context: TypingContext())
        XCTAssertEqual(candidates.first?.text, "只放 5 percent 流量")
    }

    func testWorkspaceHotwordServiceFilteringAndTTL() throws {
        let scheme = try loadXiaoheScheme()
        let service = WorkspaceHotwordService(
            scheme: scheme,
            config: .init(ttlSeconds: 60, externalSymbolsURL: nil)
        )
        let t0 = Date(timeIntervalSince1970: 1_000)
        let snap = service.ingestText(
            "Fixing MixedInputDecoder.swift with UI and ts plus sk-1234567890abcdef",
            now: t0
        )
        XCTAssertEqual(snap.safeTokens["mixedinputdecoder"], "MixedInputDecoder")
        // High-collision short codes must stay in collidingTokens, never safeTokens
        XCTAssertNil(snap.safeTokens["ui"])
        XCTAssertNil(snap.safeTokens["ts"])
        XCTAssertTrue(snap.collidingTokens.contains("ui"))
        XCTAssertTrue(snap.collidingTokens.contains("ts"))
        // Secrets must be completely dropped
        XCTAssertNil(snap.safeTokens["sk-1234567890abcdef"])

        // After TTL expiry, snapshot must cleanly prune transient tokens
        let expiredSnap = service.currentSnapshot(now: t0.addingTimeInterval(61))
        XCTAssertTrue(expiredSnap.safeTokens.isEmpty)
        XCTAssertTrue(expiredSnap.collidingTokens.isEmpty)
    }

    func testTrailingIncompleteXiaohePrefixCompletion() throws {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ufmeyh", text: "什么样", weight: 65_020)
        lexicon.addChineseEntry(spCode: "ufmeyhzi", text: "什么样子", weight: 100)
        lexicon.addChineseEntry(spCode: "zi", text: "子", weight: 8_641_973)
        lexicon.addChineseEntry(spCode: "zd", text: "在", weight: 19_195_987)
        lexicon.addChineseEntry(spCode: "keyi", text: "可以", weight: 505_814)
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "一", weight: 35_000_000)
        lexicon.addEnglishEntry(key: "key", canonical: "key", weight: 5_000)

        let decoder = LexiconFallbackDecoder(scheme: scheme, lexicon: lexicon)

        // Trailing incomplete initial `z` in `ufmeyhz` should complete to `什么样子`, never `什么样 z`
        let incompletePhrase = decoder.decode(rawCode: "ufmeyhz", context: TypingContext(), topK: 5)
        XCTAssertEqual(incompletePhrase.first?.text, "什么样子")
        XCTAssertFalse(incompletePhrase.prefix(3).contains(where: { $0.text == "什么样 z" }))

        // Single lowercase letter `z` yields top `z`-initial Chinese characters
        let singleInitial = decoder.decode(rawCode: "z", context: TypingContext(), topK: 5)
        XCTAssertEqual(singleInitial.first?.text, "在")

        // Single uppercase letter `Z` stays English
        let singleUpper = decoder.decode(rawCode: "Z", context: TypingContext(), topK: 5)
        XCTAssertEqual(singleUpper.first?.text, "Z")

        // Both `key` and `可以` appear in top candidates
        let completeEnglish = decoder.decode(rawCode: "key", context: TypingContext(), topK: 5)
        XCTAssertTrue(completeEnglish.contains(where: { $0.text == "key" }))
        XCTAssertTrue(completeEnglish.contains(where: { $0.text == "可以" }))
    }

    func testPreeditFormatterSeparatesShuangpinSyllablesAndKeepsEnglishIntact() {
        // Pure Chinese multi-word sentence: every 2-letter Shuangpin syllable is spaced
        let cnCand = Candidate(
            text: "逗号分开很不习惯",
            rawCode: "dzhcffkdhfbuxigr",
            score: -10,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "dzhc", text: "逗号", isEnglish: false),
                DecodedSegment(rawSlice: "ffkd", text: "分开", isEnglish: false),
                DecodedSegment(rawSlice: "hf", text: "很", isEnglish: false),
                DecodedSegment(rawSlice: "bu", text: "不", isEnglish: false),
                DecodedSegment(rawSlice: "xigr", text: "习惯", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "dzhcffkdhfbuxigr", candidate: cnCand),
            "dz'hc'ff'kd'hf'bu'xi'gr"
        )

        // Mixed CN + EN sentence: Chinese splits into 2-letter syllables, English token stays unbroken
        let mixedCand = Candidate(
            text: "我用 PyTorch 写代码",
            rawCode: "woyspytorchxpddma",
            score: -10,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "wo", text: "我", isEnglish: false),
                DecodedSegment(rawSlice: "ys", text: "用", isEnglish: false),
                DecodedSegment(rawSlice: "pytorch", text: "PyTorch", isEnglish: true, isProperNoun: true),
                DecodedSegment(rawSlice: "xp", text: "写", isEnglish: false),
                DecodedSegment(rawSlice: "ddma", text: "代码", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "woyspytorchxpddma", candidate: mixedCand),
            "wo'ys'pytorch'xp'dd'ma"
        )

        // Trailing incomplete Shuangpin initial
        let incompleteCand = Candidate(
            text: "什么样子",
            rawCode: "ufmeyhz",
            score: -10,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "ufmeyh", text: "什么样", isEnglish: false),
                DecodedSegment(rawSlice: "z", text: "子", isEnglish: false),
            ]
        )
        XCTAssertEqual(
            PreeditFormatter.format(rawCode: "ufmeyhz", candidate: incompleteCand),
            "uf'me'yh'z"
        )

        // Caret UTF-16 location maps accurately across inserted `'` delimiters without injecting duplicate glyphs.
        let atEnd = PreeditFormatter.formatWithCursor(lockedPrefix: "", remainingRawCode: "mwuaxbybli", cursorOffset: 10, candidate: nil)
        XCTAssertEqual(atEnd.text, "mw'ua'xb'yb'li")
        XCTAssertEqual(atEnd.utf16CursorLocation, atEnd.text.utf16.count)

        let atBoundary = PreeditFormatter.formatWithCursor(lockedPrefix: "", remainingRawCode: "mwuaxbybli", cursorOffset: 6, candidate: nil)
        XCTAssertEqual(atBoundary.text, "mw'ua'xb'yb'li")
        XCTAssertEqual(atBoundary.utf16CursorLocation, 8)

        let midSyllable = PreeditFormatter.formatWithCursor(lockedPrefix: "", remainingRawCode: "mwuaxbybli", cursorOffset: 5, candidate: nil)
        XCTAssertEqual(midSyllable.text, "mw'ua'xb'yb'li")
        XCTAssertEqual(midSyllable.utf16CursorLocation, 7)

        let atStartWithLocked = PreeditFormatter.formatWithCursor(lockedPrefix: "比如像", remainingRawCode: "veyh", cursorOffset: 0, candidate: nil)
        XCTAssertEqual(atStartWithLocked.text, "比如像ve'yh")
        XCTAssertEqual(atStartWithLocked.utf16CursorLocation, "比如像".utf16.count)

        // When active candidate covers a mixed English prefix before the caret, keep the English token unbroken.
        let enPrefixCand = Candidate(
            text: "我用 PyTorch",
            rawCode: "woyspytorch",
            score: -10,
            source: .lexicon,
            segments: [
                DecodedSegment(rawSlice: "wo", text: "我", isEnglish: false),
                DecodedSegment(rawSlice: "ys", text: "用", isEnglish: false),
                DecodedSegment(rawSlice: "pytorch", text: "PyTorch", isEnglish: true, isProperNoun: true),
            ],
            consumedCodeLength: 11
        )
        let enMid = PreeditFormatter.formatWithCursor(
            lockedPrefix: "",
            remainingRawCode: "woyspytorchxpddma",
            cursorOffset: 11,
            candidate: enPrefixCand
        )
        XCTAssertEqual(enMid.text, "wo'ys'pytorch'xp'dd'ma")
        XCTAssertEqual(enMid.utf16CursorLocation, "wo'ys'pytorch".utf16.count)
    }

    func testHotwordsReloadAtomicallyReplacesOldEntriesWhilePreservingBaseLexicon() {
        let lexicon = LexiconStore()
        lexicon.addEnglishEntry(key: "fastapi", canonical: "fastapi", weight: 1_000, isProperNoun: false)

        lexicon.loadHotwords([
            UserHotword(canonical: "FastAPI", aliases: ["fastapi", "fapi"], weight: 220),
            UserHotword(canonical: "OldTool", aliases: ["oldtool"], weight: 200),
        ])
        XCTAssertEqual(lexicon.lookupEnglish(key: "fastapi", limit: 1).first?.text, "FastAPI")
        XCTAssertEqual(lexicon.lookupEnglish(key: "fapi", limit: 1).first?.text, "FastAPI")
        XCTAssertEqual(lexicon.lookupEnglish(key: "oldtool", limit: 1).first?.text, "OldTool")

        // Reloading without OldTool and with NewTool must remove OldTool immediately
        lexicon.loadHotwords([
            UserHotword(canonical: "NewTool", aliases: ["newtool"], weight: 210),
        ])
        XCTAssertTrue(lexicon.lookupEnglish(key: "oldtool", limit: 3).isEmpty)
        XCTAssertTrue(lexicon.lookupEnglish(key: "fapi", limit: 3).isEmpty)
        XCTAssertEqual(lexicon.lookupEnglish(key: "newtool", limit: 1).first?.text, "NewTool")
        // Base lexicon entry must remain intact after hotword removal
        XCTAssertEqual(lexicon.lookupEnglish(key: "fastapi", limit: 1).first?.text, "fastapi")

        // Safe workspace lowercase overlay must preserve canonical proper-noun casing from hotwordMemory
        lexicon.setWorkspaceSafeOverlay(["newtool": "newtool"])
        XCTAssertEqual(lexicon.lookupEnglish(key: "newtool", limit: 1).first?.text, "NewTool")
    }

    func testHotwordsFileWatcherDetectsDirectEditAndAtomicRename() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixedinput-hotwords-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let hotwordsURL = tempDir.appendingPathComponent("hotwords.yaml")
        let lexicon = LexiconStore()

        let createdExp = expectation(description: "Watcher detects initial hotwords.yaml creation")
        let replacedExp = expectation(description: "Watcher detects atomic-rename update of hotwords.yaml")
        final class StageBox: @unchecked Sendable {
            private let lock = NSLock()
            private var stage = 0
            func advanceIf(expected: Int, next: Int) -> Bool {
                lock.lock()
                defer { lock.unlock() }
                guard stage == expected else { return false }
                stage = next
                return true
            }
        }
        let stageBox = StageBox()

        let watcher = HotwordsFileWatcher(url: hotwordsURL, debounceInterval: 0.05) {
            let hotwords = (try? UserHotwordsLoader.load(from: hotwordsURL)) ?? []
            lexicon.loadHotwords(hotwords)
            if !lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty,
               stageBox.advanceIf(expected: 0, next: 1) {
                createdExp.fulfill()
            } else if lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty,
                      !lexicon.lookupEnglish(key: "betatool", limit: 1).isEmpty,
                      stageBox.advanceIf(expected: 1, next: 2) {
                replacedExp.fulfill()
            }
        }
        defer { watcher.stop() }

        // 1. Create file directly
        let yamlV1 = """
        hotwords:
          - text: AlphaTool
            aliases: ["alphatool"]
            weight: 220
        """
        try yamlV1.write(to: hotwordsURL, atomically: false, encoding: .utf8)
        wait(for: [createdExp], timeout: 3.0)
        XCTAssertEqual(lexicon.lookupEnglish(key: "alphatool", limit: 1).first?.text, "AlphaTool")

        // 2. Replace via atomic rename (mimicking VS Code / vim / TextEdit save)
        let yamlV2 = """
        hotwords:
          - text: BetaTool
            aliases: ["betatool"]
            weight: 220
        """
        try yamlV2.write(to: hotwordsURL, atomically: true, encoding: .utf8)
        wait(for: [replacedExp], timeout: 3.0)
        XCTAssertTrue(lexicon.lookupEnglish(key: "alphatool", limit: 1).isEmpty)
        XCTAssertEqual(lexicon.lookupEnglish(key: "betatool", limit: 1).first?.text, "BetaTool")
    }

    func testPhoneticGuardBlocksTypoContaminationInUserPhrases() {
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ke", text: "可", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "yi", text: "以", weight: 5_000_000)
        lexicon.addChineseEntry(spCode: "rj", text: "软", weight: 1_000_000)
        lexicon.addChineseEntry(spCode: "jm", text: "件", weight: 1_000_000)
        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())

        // Exact phonetic user phrase must be learned cleanly
        memory.recordSelection(rawCode: "rjjm", selectedText: "软件")
        XCTAssertTrue(memory.snapshot().applyUserFreqBoosts([], rawCode: "rjjm", limit: 3).contains(where: { $0.text == "软件" }))

        // Transposed typo (`keiy` -> `可以`) must NOT pollute exact lookup for `keiy`
        memory.recordSelection(rawCode: "keiy", selectedText: "可以")
        XCTAssertFalse(memory.snapshot().applyUserFreqBoosts([], rawCode: "keiy", limit: 3).contains(where: { $0.text == "可以" }))
    }

    func testSettingsSnapshotAtomicity() {
        let backing = InMemorySettingsBackingStore()
        let settings = SettingsStore(backingStore: backing)

        let initialSnap = settings.snapshot
        XCTAssertEqual(initialSnap.enablePanguSpacing, settings.enablePanguSpacing)
        XCTAssertEqual(initialSnap.enableFuzzyTyping, settings.enableFuzzyTyping)

        settings.enablePanguSpacing = false
        settings.enableFuzzyTyping = false
        let updatedSnap = settings.snapshot
        XCTAssertFalse(updatedSnap.enablePanguSpacing)
        XCTAssertFalse(updatedSnap.enableFuzzyTyping)
        XCTAssertEqual(updatedSnap.formattingSettings.enablePanguSpacing, false)
        XCTAssertEqual(updatedSnap.enableSmartAutoSpace, settings.enableSmartAutoSpace)
    }

    func testShuangpinSchemeBitmapAndInitialMaskParity() throws {
        let scheme = try loadXiaoheScheme()
        XCTAssertEqual(MemoryLayout.size(ofValue: scheme.validPairBitmap), 88)
        let lowers: [UInt8] = Array("abcdefghijklmnopqrstuvwxyz".utf8)
        for a in lowers {
            let expectedInitial = scheme.decodeCode(String(decoding: [a], as: UTF8.self)) != nil
                || lowers.contains(where: { b in scheme.decodeCode(String(decoding: [a, b], as: UTF8.self)) != nil })
            if expectedInitial {
                XCTAssertTrue(scheme.isValidInitialByte(a), "Expected initial mask bit for \(UnicodeScalar(a))")
            }
            for b in lowers {
                let code = String(decoding: [a, b], as: UTF8.self)
                let expected = scheme.decodeCode(code) != nil
                XCTAssertEqual(
                    scheme.isValidExactLowerPair(a, b),
                    expected,
                    "Mismatch for lowercase pair \(code)"
                )
                XCTAssertEqual(
                    scheme.isValidPairASCII(a, b),
                    expected,
                    "Mismatch for ASCII lower pair \(code)"
                )
                let upperA = a - 32
                XCTAssertEqual(
                    scheme.isValidPairASCII(upperA, b),
                    expected,
                    "Mismatch for uppercase ASCII pair"
                )
                XCTAssertFalse(scheme.isValidExactLowerPair(upperA, b))
            }
        }
        XCTAssertFalse(scheme.isValidInitialByte(UInt8(ascii: "0")))
        XCTAssertFalse(scheme.isValidPairASCII(UInt8(ascii: "a"), UInt8(ascii: "0")))
    }
}
