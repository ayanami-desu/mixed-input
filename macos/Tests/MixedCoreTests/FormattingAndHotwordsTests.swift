import Foundation
import XCTest
@testable import MixedCore

final class FormattingAndHotwordsTests: XCTestCase {
    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: url)
    }

    // MARK: - 1. Pass-through symbols, slash paths & sessionBuffer synchronization

    func testPassThroughPrintableSymbolsClearAutoSpaceAndUpdateSessionBuffer() {
        let formatter = MixedTextFormatter()
        let contextProvider = ContextProvider()
        var pendingAutoSpace = false

        func commit(_ candidate: String) -> String {
            let ctx = contextProvider.captureContext(imkPrecedingReader: { nil })
            let out = formatter.formatForCommit(
                candidateText: candidate,
                precedingText: ctx.precedingText,
                pendingEnglishAutoSpace: pendingAutoSpace
            )
            contextProvider.appendCommittedText(out)
            pendingAutoSpace = MixedTextFormatter.isStandaloneEnglishToken(candidate)
            return out
        }

        func passThrough(_ ch: String, keyCode: UInt16 = 44, hasControl: Bool = false) -> String {
            let effect = CompositionKeyRouter.passThroughEffect(
                keyCode: keyCode,
                characters: ch,
                hasCommand: false,
                hasControl: hasControl,
                hasOption: false
            )
            if effect.clearsPendingEnglishAutoSpace { pendingAutoSpace = false }
            switch effect.sessionBufferUpdate {
            case .none: break
            case .clear: contextProvider.clearSessionBuffer()
            case .deleteLast(let n): contextProvider.deleteLastCharacters(n)
            case .append(let s): contextProvider.appendCommittedText(s)
            }
            return ch
        }

        // Case A: English + `/` + English (`src/main`) must NEVER insert a space after `/`
        var output = ""
        output += commit("src")
        output += passThrough("/")
        output += commit("main")
        XCTAssertEqual(output, "src/main")

        // Case B: Chinese + `/` + English (`查看/usr`) under Level-3 sessionBuffer fallback
        contextProvider.clearSessionBuffer()
        pendingAutoSpace = false
        output = ""
        output += commit("查看")
        output += passThrough("/")
        output += commit("usr")
        XCTAssertEqual(output, "查看/usr")

        // Case C: Inline backticks around English in Chinese sentence (`用`git`命令`)
        contextProvider.clearSessionBuffer()
        pendingAutoSpace = false
        output = ""
        output += commit("用")
        output += passThrough("`", keyCode: 50)
        output += commit("git")
        output += passThrough("`", keyCode: 50)
        output += commit("命令")
        XCTAssertEqual(output, "用`git`命令")

        // Case D: `-`, `_`, `@`, `=` after English commit
        for (left, sym, right) in [("git", "-", "m"), ("foo", "_", "bar"), ("user", "@", "host"), ("foo", "=", "bar")] {
            contextProvider.clearSessionBuffer()
            pendingAutoSpace = false
            let joined = commit(left) + passThrough(sym) + commit(right)
            XCTAssertEqual(joined, "\(left)\(sym)\(right)")
        }

        // Case E: Digits passed through before `.` and `:` keep decimal/time half-width under sessionBuffer fallback
        contextProvider.clearSessionBuffer()
        pendingAutoSpace = false
        _ = commit("圆周率是")
        _ = passThrough("3", keyCode: 20)
        let dotCtx = contextProvider.captureContext(imkPrecedingReader: { nil })
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: dotCtx.precedingText), ".")

        contextProvider.clearSessionBuffer()
        _ = commit("时间")
        _ = passThrough("1", keyCode: 18)
        _ = passThrough("2", keyCode: 19)
        let colonCtx = contextProvider.captureContext(imkPrecedingReader: { nil })
        XCTAssertEqual(formatter.formatPunctuation(":", precedingText: colonCtx.precedingText), ":")

        // Case F: Control-key terminal shortcut (Ctrl+U) clears pendingAutoSpace and sessionBuffer
        pendingAutoSpace = true
        let ctrlEffect = CompositionKeyRouter.passThroughEffect(
            keyCode: 32,
            characters: "\u{15}",
            hasCommand: false,
            hasControl: true,
            hasOption: false
        )
        XCTAssertTrue(ctrlEffect.clearsPendingEnglishAutoSpace)
        XCTAssertEqual(ctrlEffect.sessionBufferUpdate, .clear)
    }

    func testStandaloneEnglishTokenRejectsTrailingConnectorsAndEmptyFieldNeverGetsLeadingSpace() {
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("self."))
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("foo_"))
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("foo-"))
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("."))
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("--"))
        XCTAssertFalse(MixedTextFormatter.isStandaloneEnglishToken("123"))

        XCTAssertTrue(MixedTextFormatter.isStandaloneEnglishToken("git"))
        XCTAssertTrue(MixedTextFormatter.isStandaloneEnglishToken("github.com"))
        XCTAssertTrue(MixedTextFormatter.isStandaloneEnglishToken("foo_bar"))
        XCTAssertTrue(MixedTextFormatter.isStandaloneEnglishToken("v2.3"))

        let formatter = MixedTextFormatter()
        XCTAssertEqual(
            formatter.formatForCommit(candidateText: "hello", precedingText: "", pendingEnglishAutoSpace: true),
            "hello"
        )
        XCTAssertEqual(
            formatter.formatForCommit(candidateText: "main", precedingText: "src/", pendingEnglishAutoSpace: true),
            "main"
        )
    }

    // MARK: - 2. Single-letter compounds, paired quotes/brackets, CJK-tail punctuation

    func testSingleLetterCompoundsParityBetweenApplyPanguAndFormatForCommit() {
        let formatter = MixedTextFormatter()
        XCTAssertEqual(formatter.applyPanguSpacing("大V"), "大V")
        XCTAssertEqual(formatter.applyPanguSpacing("微博大V"), "微博大V")
        XCTAssertEqual(formatter.applyPanguSpacing("他是大V。"), "他是大V。")
        XCTAssertEqual(formatter.applyPanguSpacing("使用USB-C接口"), "使用 USB-C 接口")
        XCTAssertEqual(formatter.applyPanguSpacing("插上Type-C数据线"), "插上 Type-C 数据线")
        XCTAssertEqual(formatter.applyPanguSpacing("做A/B测试"), "做 A/B 测试")
        XCTAssertEqual(formatter.applyPanguSpacing("A/B测试"), "A/B 测试")
        XCTAssertEqual(formatter.applyPanguSpacing("按Ctrl-C复制"), "按 Ctrl-C 复制")

        XCTAssertEqual(formatter.formatForCommit(candidateText: "U盘", precedingText: "用", pendingEnglishAutoSpace: false), "U盘")
        XCTAssertEqual(formatter.formatForCommit(candidateText: "B站", precedingText: "在", pendingEnglishAutoSpace: false), "B站")
        XCTAssertEqual(formatter.formatForCommit(candidateText: "T恤", precedingText: "买一件", pendingEnglishAutoSpace: false), "T恤")
        XCTAssertEqual(formatter.formatForCommit(candidateText: "语言", precedingText: "C", pendingEnglishAutoSpace: false), "语言")
        XCTAssertEqual(formatter.formatForCommit(candidateText: "V", precedingText: "大", pendingEnglishAutoSpace: false), "V")
        XCTAssertEqual(formatter.formatForCommit(candidateText: "接口", precedingText: "USB-C", pendingEnglishAutoSpace: false), " 接口")
    }

    func testLeadingMarkdownListMarkersBeforeCJKSpacing() {
        let formatter = MixedTextFormatter()
        XCTAssertEqual(formatter.applyPanguSpacing("-预览有有效期"), "- 预览有有效期")
        XCTAssertEqual(formatter.applyPanguSpacing("- 预览有有效期"), "- 预览有有效期")
        XCTAssertEqual(formatter.applyPanguSpacing("5.现代模式"), "5. 现代模式")
        XCTAssertEqual(formatter.applyPanguSpacing("12.配置项"), "12. 配置项")
        XCTAssertEqual(formatter.applyPanguSpacing("5. 现代模式"), "5. 现代模式")
        // Non-list compounds and connectors must stay untouched
        XCTAssertEqual(formatter.applyPanguSpacing("oracle-"), "oracle-")
        XCTAssertEqual(formatter.applyPanguSpacing("oracle-cloud"), "oracle-cloud")
        XCTAssertEqual(formatter.applyPanguSpacing("foo.中文"), "foo.中文")
        XCTAssertEqual(formatter.applyPanguSpacing("v2.0版本"), "v2.0 版本")
    }

    func testPairedQuotesAndBracketsCloseSymmetricallyWithoutDesync() {
        let formatter = MixedTextFormatter()
        var quoteState = PairedQuoteState()

        let openQ = formatter.formatPunctuation("\"", precedingText: "你好。", quoteState: &quoteState)
        XCTAssertEqual(openQ, "“")
        XCTAssertTrue(quoteState.doubleQuoteOpen)

        let closeQ = formatter.formatPunctuation("\"", precedingText: "你好。“Python", quoteState: &quoteState)
        XCTAssertEqual(closeQ, "”")
        XCTAssertFalse(quoteState.doubleQuoteOpen, "Closing full-width quote must sync quoteState so the next quote opens forward")

        let nextOpen = formatter.formatPunctuation("\"", precedingText: "你好。“Python”和", quoteState: &quoteState)
        XCTAssertEqual(nextOpen, "“")

        XCTAssertEqual(formatter.formatPunctuation(")", precedingText: "（macOS"), "）")
        XCTAssertEqual(formatter.formatPunctuation(")", precedingText: "支持（macOS 15"), "）")
        XCTAssertEqual(formatter.formatPunctuation("]", precedingText: "版本【v2.3.1"), "】")
        XCTAssertEqual(formatter.formatPunctuation(">", precedingText: "看《GPT-4o"), "》")
        XCTAssertEqual(formatter.formatPunctuation(")", precedingText: "使用(hello world"), ")")
    }

    func testTrailingCJKAfterSymbolsIsChinesePrimary() {
        let formatter = MixedTextFormatter()
        for text in ["中/英", "50%的", "花了100元", "用(Python)写", "写C++的", "打开/usr/bin了"] {
            XCTAssertEqual(ClauseLanguageAnalyzer.inferState(precedingText: text), .chinesePrimary, "Failed for \(text)")
            XCTAssertEqual(formatter.formatPunctuation(".", precedingText: text), "。", "Failed period for \(text)")
        }
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "准确率达到 99.5%"), "。")
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "底层用 C++"), "。")
        XCTAssertEqual(formatter.formatPunctuation("\\", precedingText: "支持 C++"), "、")
        XCTAssertEqual(formatter.formatPunctuation("\\", precedingText: "支持 GPT-4o"), "、")
    }

    func testDefaultConsecutivePunctuationDoesNotFlipAndOptionPunctuationEmitsOppositeWidth() throws {
        // 1. Consecutive periods/exclamation/question marks never flip or drop chars.
        let defaultSettings = AppSettingsSnapshot()

        let root = PropertyTestHelpers.repoRootURL()
        let scheme = try ShuangpinScheme.load(from: root.appendingPathComponent("config/shuangpin/xiaohe.json"))
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "nihc", text: "你好", weight: 800_000)
        let engine = LexiconEngine(scheme: scheme, lexicon: lexicon)

        final class FakeClock: @unchecked Sendable { var now: TimeInterval = 100.0 }
        let clock = FakeClock()
        let host = InputSessionHost(
            settings: defaultSettings,
            engineProvider: { engine },
            nowProvider: { clock.now }
        )
        let sid = "consecutive-punct"

        // Consecutive `!` after Chinese -> `！！！` (no flip, no dropped char)
        var text = "你好"
        for i in 1...3 {
            clock.now += 0.1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(i),
                kind: .keyDown,
                keyCode: 18,
                characters: "!",
                charactersIgnoringModifiers: "!",
                modifiers: [.shift],
                timestamp: clock.now,
                context: TypingContext(precedingText: text)
            ))
            XCTAssertEqual(resp.commits, [CommitTextAction(text: "！")])
            text += "！"
        }
        XCTAssertEqual(text, "你好！！！")

        // Consecutive `.` after Chinese -> `。。。`
        text = "你好"
        for i in 10...12 {
            clock.now += 0.1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(i),
                kind: .keyDown,
                keyCode: 47,
                characters: ".",
                charactersIgnoringModifiers: ".",
                timestamp: clock.now,
                context: TypingContext(precedingText: text)
            ))
            XCTAssertEqual(resp.commits, [CommitTextAction(text: "。")])
            text += "。"
        }
        XCTAssertEqual(text, "你好。。。")

        // 2. Option + punctuation repeatedly emits opposite width without alternating back.
        text = "你好"
        for i in 20...22 {
            clock.now += 0.1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(i),
                kind: .keyDown,
                keyCode: 47,
                characters: "≥",
                charactersIgnoringModifiers: ".",
                modifiers: [.option],
                timestamp: clock.now,
                context: TypingContext(precedingText: text)
            ))
            XCTAssertTrue(resp.consumed)
            XCTAssertEqual(resp.commits, [CommitTextAction(text: ".")])
            text += "."
        }
        XCTAssertEqual(text, "你好...")

        // Option + Shift + ' (`"`) repeated 3x after Chinese -> `"""`
        text = "你好"
        for i in 30...32 {
            clock.now += 0.1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(i),
                kind: .keyDown,
                keyCode: 39,
                characters: "Æ",
                charactersIgnoringModifiers: "\"",
                modifiers: [.option, .shift],
                timestamp: clock.now,
                context: TypingContext(precedingText: text)
            ))
            XCTAssertTrue(resp.consumed)
            XCTAssertEqual(resp.commits, [CommitTextAction(text: "\"")])
            text += "\""
        }
        XCTAssertEqual(text, "你好\"\"\"")

        // Option + . repeated 3x after English -> `。。。`, and Option + " 2x -> `“”`
        text = "hello"
        for i in 40...42 {
            clock.now += 0.1
            let resp = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(i),
                kind: .keyDown,
                keyCode: 47,
                characters: "≥",
                charactersIgnoringModifiers: ".",
                modifiers: [.option],
                timestamp: clock.now,
                context: TypingContext(precedingText: text)
            ))
            XCTAssertEqual(resp.commits, [CommitTextAction(text: "。")])
            text += "。"
        }
        XCTAssertEqual(text, "hello。。。")

        var enQuoteState = PairedQuoteState()
        let formatter = MixedTextFormatter()
        let q1 = formatter.formatPunctuation("\"", precedingText: "hello ", quoteState: &enQuoteState, invertWidth: true)
        let q2 = formatter.formatPunctuation("\"", precedingText: "hello " + q1, quoteState: &enQuoteState, invertWidth: true)
        XCTAssertEqual(q1 + q2, "“”")
        XCTAssertEqual(formatter.formatPunctuation(".", precedingText: "3", invertWidth: true), "。")

        // 3. Option + punctuation while composing commits composition + opposite-width punctuation (`nihc` + Option+. -> `你好` + `.`).
        for (idx, ch) in "nihc".enumerated() {
            _ = host.handleKeyEvent(ShellKeyEvent(
                sessionID: sid,
                generation: 1,
                sequence: UInt64(50 + idx),
                kind: .keyDown,
                keyCode: 0,
                characters: String(ch),
                charactersIgnoringModifiers: String(ch),
                timestamp: clock.now
            ))
        }
        let optCommitResp = host.handleKeyEvent(ShellKeyEvent(
            sessionID: sid,
            generation: 1,
            sequence: 60,
            kind: .keyDown,
            keyCode: 47,
            characters: "≥",
            charactersIgnoringModifiers: ".",
            modifiers: [.option],
            timestamp: clock.now
        ))
        XCTAssertTrue(optCommitResp.consumed)
        XCTAssertFalse(optCommitResp.isComposing)
        XCTAssertEqual(optCommitResp.commits, [CommitTextAction(text: "你好"), CommitTextAction(text: ".")])

        // 4. Option + 0..9 (unshifted) while composing still inserts literal digit, no conflict with Option + Shift + 1 (`!`).
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 18,
                characters: "¡",
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "n",
                candidateCount: 3,
                selectedIndex: 0,
                hasShift: false,
                hasControl: false,
                hasOption: true,
                charactersIgnoringModifiers: "1"
            ),
            .appendRawChar("1")
        )
        XCTAssertEqual(
            CompositionKeyRouter.route(
                keyCode: 18,
                characters: "⁄",
                hasCommandControlOption: false,
                isComposing: true,
                rawBufferLastChar: "n",
                candidateCount: 3,
                selectedIndex: 0,
                hasShift: true,
                hasControl: false,
                hasOption: true,
                charactersIgnoringModifiers: "!"
            ),
            .handleOppositePunctuation("!")
        )
    }

    // MARK: - 3. Chinese & Mixed CN-EN Hotwords + NeuralEngine Segment Alignment & TopicCache

    func testChineseAndMixedHotwordsDeriveXiaoheCodesAndDecodeTop1() throws {
        let scheme = try loadXiaoheScheme()
        let lex = LexiconStore()
        let phoneticMap: [Character: Set<String>] = [
            "小": ["xn"],
            "鹤": ["he"],
            "双": ["ul"],
            "拼": ["pb"],
            "模": ["mo"],
            "型": ["xk"],
            "工": ["gs"],
            "具": ["ju"],
            "我": ["wo"],
            "用": ["ys"],
        ]
        lex.setPhoneticMap(phoneticMap)
        lex.addChineseEntry(spCode: "wo", text: "我", weight: 100_000)
        lex.addChineseEntry(spCode: "ys", text: "用", weight: 100_000)
        lex.addChineseEntry(spCode: "xn", text: "小", weight: 50_000)
        lex.addChineseEntry(spCode: "he", text: "鹤", weight: 20_000)
        lex.addChineseEntry(spCode: "ul", text: "双", weight: 20_000)
        lex.addChineseEntry(spCode: "pb", text: "拼", weight: 20_000)

        let derivedCn = LexiconStore.deriveXiaoheTriggerCodes(for: "小鹤双拼", phoneticMap: phoneticMap)
        XCTAssertEqual(derivedCn, ["xnheulpb"])
        let derivedMixed = LexiconStore.deriveXiaoheTriggerCodes(for: "Claude模型", phoneticMap: phoneticMap)
        XCTAssertEqual(derivedMixed, ["claudemoxk"])

        lex.loadHotwords([
            UserHotword(canonical: "小鹤双拼", aliases: ["xhsp"], weight: 220),
            UserHotword(canonical: "Claude模型", aliases: [], weight: 220),
            UserHotword(canonical: "Antigravity工具", aliases: ["aggj"], weight: 220),
            UserHotword(canonical: "KV-Cache", aliases: ["kvcache"], weight: 220),
        ])

        // Overlay metadata must recognize English tokens extracted from mixed hotwords & canonical casings
        let snap = lex.englishOverlaySnapshot()
        XCTAssertTrue(snap.knownEnglishTokens.contains("claude"))
        XCTAssertTrue(snap.knownEnglishTokens.contains("antigravity"))
        XCTAssertTrue(snap.canonicalHotwords.contains("KV-Cache"))
        // lookupEnglish must NOT leak Chinese/mixed hotwords into pure-English lookup
        XCTAssertTrue(lex.lookupEnglish(key: "xnheulpb").isEmpty)
        XCTAssertEqual(lex.lookupEnglish(key: "kvcache").first?.text, "KV-Cache")

        let engine = LexiconEngine(scheme: scheme, lexicon: lex, userMemory: UserMemory())
        // 1. Auto-derived Xiaohe code for pure-Chinese hotword
        let cnAuto = engine.decode(rawCode: "xnheulpb", context: TypingContext(), limit: 5)
        XCTAssertEqual(cnAuto.first?.text, "小鹤双拼")
        XCTAssertTrue(cnAuto.first?.hasUserHotword == true)

        // 2. Explicit custom short alias for pure-Chinese hotword
        let cnAlias = engine.decode(rawCode: "xhsp", context: TypingContext(), limit: 5)
        XCTAssertEqual(cnAlias.first?.text, "小鹤双拼")
        XCTAssertTrue(cnAlias.first?.hasUserHotword == true)

        // 3. Auto-derived mixed CN-EN hotword (Pangu spacing formats `Claude模型` -> `Claude 模型`)
        let mixedAuto = engine.decode(rawCode: "claudemoxk", context: TypingContext(), limit: 5)
        XCTAssertEqual(mixedAuto.first?.text, "Claude 模型")
        XCTAssertTrue(mixedAuto.first?.hasUserHotword == true)

        // 4. Hotword embedded inside a longer sentence (`我用 Claude模型`)
        let embedded = engine.decode(rawCode: "woysclaudemoxk", context: TypingContext(), limit: 5)
        XCTAssertTrue(embedded.prefix(3).contains(where: { $0.text == "我用 Claude模型" || $0.text == "我用 Claude 模型" }))
    }

    func testBuildSegmentsAlignsRawShuangpinCodesAndTopicCacheMatchesChineseSubtokens() {
        let segs1 = NeuralEngine.buildSegments(text: "知道", rawCode: "vidc")
        XCTAssertEqual(segs1.count, 1)
        XCTAssertEqual(segs1[0].rawSlice, "vidc")
        XCTAssertEqual(segs1[0].text, "知道")

        let segs2 = NeuralEngine.buildSegments(text: "我用 Python 写代码", rawCode: "woyspythonxpddma")
        XCTAssertEqual(segs2.map(\.rawSlice), ["woys", "python", "xpddma"])
        XCTAssertEqual(segs2.map(\.text), ["我用", "Python", "写代码"])

        // TopicCache must score a 2-char Chinese topic word inside a contiguous multi-char Chinese segment
        let mem = UserMemory()
        mem.observeTopicText("把历史遗留的问题先整理一下")
        let snap = mem.snapshot()
        let longSegs = NeuralEngine.buildSegments(text: "先把遗留清了", rawCode: "xmbayilqqkle")
        let bonus = snap.cacheBonus(forCandidateText: "先把遗留清了", segments: longSegs)
        XCTAssertGreaterThan(bonus, 0.25, "TopicCache must extract 2-4 char subtokens from contiguous Chinese NeuralEngine segments")
    }

    func testLiveNeuralEnginePromotesEnglishChineseAndMixedHotwords() throws {
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine(hotwords: [
            UserHotword(canonical: "KV-Cache", aliases: ["kvcache"], weight: 220),
            UserHotword(canonical: "Antigravity", aliases: ["antigravity", "agy"], weight: 220),
            UserHotword(canonical: "小鹤双拼", aliases: ["xhsp"], weight: 220),
            UserHotword(canonical: "Claude模型", aliases: [], weight: 220),
        ]) else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        // Pure English alias hotword
        let kv = neural.decode(rawCode: "kvcache", context: TypingContext(), limit: 5)
        XCTAssertEqual(kv.first?.text, "KV-Cache", "Pure-EN alias hotword must rank #1 in NeuralEngine, got \(kv.map(\.text))")

        // Pure English custom alias hotword
        let agy = neural.decode(rawCode: "agy", context: TypingContext(), limit: 5)
        XCTAssertEqual(agy.first?.text, "Antigravity", "Short alias hotword must rank #1 in NeuralEngine, got \(agy.map(\.text))")

        // Pure Chinese custom alias & auto Xiaohe code
        let cnAlias = neural.decode(rawCode: "xhsp", context: TypingContext(), limit: 5)
        XCTAssertEqual(cnAlias.first?.text, "小鹤双拼", "Chinese alias hotword must rank #1 in NeuralEngine, got \(cnAlias.map(\.text))")

        // Mixed CN-EN auto-derived Xiaohe code (with Pangu spacing `Claude 模型`)
        let mixed = neural.decode(rawCode: "claudemoxk", context: TypingContext(), limit: 5)
        XCTAssertEqual(mixed.first?.text, "Claude 模型", "Mixed CN-EN hotword must rank #1 in NeuralEngine, got \(mixed.map(\.text))")
    }

    func testTwoLetterHotwordCollisionUsesXiaoheStructureWithoutHardcodedWordlist() throws {
        let scheme = try loadXiaoheScheme()
        XCTAssertNotNil(scheme.decodeCode("ai"), "`ai` is a valid Xiaohe syllable")
        XCTAssertNil(scheme.decodeCode("ml"), "`ml` is NOT a valid Xiaohe syllable")

        let lex = LexiconStore()
        lex.addChineseEntry(spCode: "ai", text: "爱", weight: 500_000)
        lex.addChineseEntry(spCode: "le", text: "了", weight: 500_000)
        lex.addChineseEntry(spCode: "aile", text: "爱了", weight: 500_000)
        lex.loadHotwords([
            UserHotword(canonical: "AI", aliases: ["ai"], weight: 220),
            UserHotword(canonical: "ML", aliases: ["ml"], weight: 220),
        ])

        let engine = LexiconEngine(scheme: scheme, lexicon: lex, userMemory: UserMemory())
        // Non-colliding 2-letter hotword (`ml`) gets full hotword promotion
        let ml = engine.decode(rawCode: "ml", context: TypingContext(), limit: 5)
        XCTAssertEqual(ml.first?.text, "ML")
        XCTAssertTrue(ml.first?.hasUserHotword == true)

        // Xiaohe-colliding 2-letter hotword (`ai`) must NOT hijack Chinese `爱了`
        let aile = engine.decode(rawCode: "aile", context: TypingContext(), limit: 5)
        XCTAssertEqual(aile.first?.text, "爱了")

        // Structural 2-letter app-scope isolation applies to arbitrary 2-letter tokens (e.g. `ux`) without any hardcoded list
        let mem = UserMemory()
        mem.recordSelectionWithFeedback(rawCode: "ux", chosenText: "UX", skippedTopTexts: ["是"], appPrior: .englishHeavy)
        XCTAssertTrue(mem.snapshot().userFreqBoosts(for: "ux").isEmpty, "2-letter English selection under englishHeavy must stay app-scoped")
    }

    func testLiveNeuralEngineAdjacentKeyTypoRecoveryAndCleanGuard() throws {
        guard let neural = LiveNeuralTestFixtures.shared.makeEngine() else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        // 1. Valid-syllable QWERTY adjacent-key mistype (`tm` -> `tn` in `今天天气真好` = `jbtmtmqivfhc`, `tn` is valid Xiaohe `tan`)
        //    must recover cleanly to `今天天气真好` at Top-1 via isolated 1-edit sub-beam + Stage-2 rescorer arbitration.
        let validTypo = neural.decode(rawCode: "jbtntmqivfhc", context: TypingContext(), limit: 5)
        XCTAssertEqual(validTypo.first?.text, "今天天气真好", "Valid-syllable adjacent-key mistype should recover at #1, got \(validTypo.map(\.text))")

        // 2. Invalid-syllable QWERTY adjacent-key mistype (`qi` -> `qo` in `今天天气真好`, `qo` is invalid Xiaohe)
        //    must recover cleanly at Top-1.
        let invalidTypo = neural.decode(rawCode: "jbtmtmqovfhc", context: TypingContext(), limit: 5)
        XCTAssertEqual(invalidTypo.first?.text, "今天天气真好", "Invalid-syllable adjacent-key mistype should recover at #1, got \(invalidTypo.map(\.text))")

        // 3. Mixed CN-EN sentence with Chinese adjacent-key mistype (`wo` -> `wi`, invalid) must preserve English token.
        let mixedTypo = neural.decode(rawCode: "wiyspythonxpddma", context: TypingContext(), limit: 5)
        XCTAssertTrue(
            mixedTypo.prefix(3).contains(where: { $0.text == "我用 Python 写代码" }),
            "Mixed CN-EN adjacent-key mistype should surface in Top-3, got \(mixedTypo.map(\.text))"
        )

        // 4. Clean exact short & long inputs must remain untouched at #1.
        let cleanShort = neural.decode(rawCode: "nihc", context: TypingContext(), limit: 5)
        XCTAssertEqual(cleanShort.first?.text, "你好")
        let cleanMixed = neural.decode(rawCode: "woyspythonxpddma", context: TypingContext(), limit: 5)
        XCTAssertEqual(cleanMixed.first?.text, "我用 Python 写代码")
    }

    func testLiveNeuralEngineFuzzyAblationSwitchStrictAssetsAndStageTimings() throws {
        guard let neuralNoFuzzy = LiveNeuralTestFixtures.shared.makeEngine(
            enableFuzzyTyping: false,
            enableSubEditBeam: false
        ),
        let mmap = LiveNeuralTestFixtures.shared.mmapLexicon,
        let scheme = LiveNeuralTestFixtures.shared.scheme else {
            throw XCTSkip("Live production lexicon/neural models not installed")
        }

        // 1. Strict asset loading succeeded on complete production directory and reports diagnostics
        XCTAssertTrue(neuralNoFuzzy.loadedLexiconBinary)
        XCTAssertFalse(neuralNoFuzzy.rescorerBuckets.isEmpty)
        XCTAssertFalse(neuralNoFuzzy.enableSubEditBeam)

        // 2. With enableSubEditBeam=false (and lexicon fuzzy off), valid-syllable mistype `jbtntmqivfhc`
        //    must NOT be recovered by the sub-edit beam, whereas rebinding with enableSubEditBeam=true recovers it.
        let (noFuzzyCands, noFuzzyTimings) = neuralNoFuzzy.decodeWithTimings(
            rawCode: "jbtntmqivfhc",
            context: TypingContext(),
            limit: 5,
            includePrefixes: false
        )
        XCTAssertNotEqual(
            noFuzzyCands.first?.text,
            "今天天气真好",
            "Disabling sub-edit beam must suppress neural adjacent-key recovery on valid-syllable mistype"
        )
        XCTAssertGreaterThan(noFuzzyTimings.stage1AneNs, 0)
        XCTAssertGreaterThan(noFuzzyTimings.stage1BeamNs, 0)
        XCTAssertGreaterThan(noFuzzyTimings.rescorerNs, 0)
        XCTAssertGreaterThan(noFuzzyTimings.postRankNs, 0)

        let neuralWithSubEdit = neuralNoFuzzy.rebinding(
            fallback: neuralNoFuzzy.fallback,
            userMemory: neuralNoFuzzy.userMemory,
            enableSubEditBeam: true
        )
        let recovered = neuralWithSubEdit.decode(rawCode: "jbtntmqivfhc", context: TypingContext(), limit: 5)
        XCTAssertEqual(recovered.first?.text, "今天天气真好")

        // 3. strictAssets=true must reject a directory missing lexicon / rescorer immediately
        //    BEFORE loading CoreML (zero E5 cache pollution).
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixed-strict-assets-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(
            at: tmpDir.appendingPathComponent("decoder.mlmodelc", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("{}".utf8).write(to: tmpDir.appendingPathComponent("decoder_vocab.json"))
        let emptyFallback = LexiconEngine(scheme: scheme, lexicon: LexiconStore(), mmapLexicon: mmap, userMemory: UserMemory())
        let strictFail = NeuralEngine(
            modelDirectory: tmpDir,
            fallback: emptyFallback,
            userMemory: emptyFallback.userMemory,
            enableSubEditBeam: true,
            strictAssets: true
        )
        XCTAssertNil(strictFail, "strictAssets=true must fail when lexicon/rescorer are missing")
    }
}
