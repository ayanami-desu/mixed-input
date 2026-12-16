import XCTest
@testable import MixedCore

final class CacheAndPackedTrieTests: XCTestCase {
    private final class CountingInputEngine: InputEngine, @unchecked Sendable {
        let wrapped: LexiconEngine
        private let lock = NSLock()
        private var _decodeCalls: Int = 0
        private var _decodedCodes: [String] = []

        init(wrapped: LexiconEngine) {
            self.wrapped = wrapped
        }

        var decodeCalls: Int { lock.withLock { _decodeCalls } }
        var decodedCodes: [String] { lock.withLock { _decodedCodes } }

        var cacheVersion: EngineCacheVersion? {
            wrapped.cacheVersion
        }

        func decode(rawCode: String, context: TypingContext, limit: Int) -> [Candidate] {
            decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: false)
        }

        func decode(rawCode: String, context: TypingContext, limit: Int, includePrefixes: Bool) -> [Candidate] {
            lock.withLock {
                _decodeCalls += 1
                _decodedCodes.append(rawCode)
            }
            return wrapped.decode(rawCode: rawCode, context: context, limit: limit, includePrefixes: includePrefixes)
        }

        func recordSelection(rawCode: String, selectedText: String) {
            wrapped.recordSelection(rawCode: rawCode, selectedText: selectedText)
        }

        func revertSelection(rawCode: String, selectedText: String) {
            wrapped.revertSelection(rawCode: rawCode, selectedText: selectedText)
        }

        func forgetSelection(rawCode: String, selectedText: String) {
            wrapped.forgetSelection(rawCode: rawCode, selectedText: selectedText)
        }

        func recordSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            wrapped.recordSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
        }

        func revertSelectionWithFeedback(
            rawCode: String,
            chosenText: String,
            skippedTopTexts: [String],
            precedingText: String,
            appPrior: AppLanguagePrior
        ) {
            wrapped.revertSelectionWithFeedback(
                rawCode: rawCode,
                chosenText: chosenText,
                skippedTopTexts: skippedTopTexts,
                precedingText: precedingText,
                appPrior: appPrior
            )
        }

        func observeTopicText(_ text: String) {
            wrapped.observeTopicText(text)
        }
    }

    private func loadXiaoheScheme() throws -> ShuangpinScheme {
        let testFile = URL(fileURLWithPath: #filePath)
        let repoRoot = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let schemeURL = repoRoot.appendingPathComponent("config/shuangpin/xiaohe.json")
        return try ShuangpinScheme.load(from: schemeURL)
    }

    private func makeTestHost() throws -> (InputSessionHost, CountingInputEngine, LexiconStore, UserMemory) {
        let scheme = try loadXiaoheScheme()
        let lexicon = LexiconStore()
        lexicon.addChineseEntry(spCode: "ni", text: "你", weight: 900_000)
        lexicon.addChineseEntry(spCode: "ni", text: "拟", weight: 100_000)
        lexicon.addChineseEntry(spCode: "hc", text: "好", weight: 900_000)
        lexicon.addChineseEntry(spCode: "nihc", text: "你好", weight: 1_000_000)
        lexicon.addChineseEntry(spCode: "nihc", text: "拟好", weight: 200_000)
        let memory = UserMemory(sqliteURL: nil, hanziToCodes: lexicon.phoneticMap())
        let baseEngine = LexiconEngine(scheme: scheme, lexicon: lexicon, userMemory: memory)
        let counting = CountingInputEngine(wrapped: baseEngine)
        let host = InputSessionHost(engineProvider: { counting })
        return (host, counting, lexicon, memory)
    }

    func testBackspaceAndCursorMoveHitPrefixDecodeCache() throws {
        let (host, counting, _, _) = try makeTestHost()
        let sid = "cache-backspace"
        var seq: UInt64 = 0
        func send(keyCode: UInt16 = 0, chars: String = "", ctx: TypingContext? = nil) -> ShellActionResponse {
            seq += 1
            return host.handleKeyEvent(
                ShellKeyEvent(
                    sessionID: sid,
                    generation: 1,
                    sequence: seq,
                    kind: .keyDown,
                    keyCode: keyCode,
                    characters: chars,
                    charactersIgnoringModifiers: chars.lowercased(),
                    pageSize: 7,
                    context: ctx,
                    collectTimings: true
                )
            )
        }

        let r1 = send(chars: "n", ctx: TypingContext(precedingText: "刚才"))
        let r2 = send(chars: "i")
        let r3 = send(chars: "h")
        let r4 = send(chars: "c")

        XCTAssertEqual(counting.decodeCalls, 4)
        XCTAssertEqual(r1.engineTimings?.cacheHit, false)
        XCTAssertEqual(r4.engineTimings?.cacheHit, false)
        XCTAssertEqual(r4.candidatePanel?.candidates.first, "你好")

        // Backspace 3 times: c -> nih, h -> ni, i -> n. All 3 must hit cache with zero engine decode calls.
        let b1 = send(keyCode: 51)
        let b2 = send(keyCode: 51)
        let b3 = send(keyCode: 51)

        XCTAssertEqual(counting.decodeCalls, 4, "Backspacing through previously decoded prefixes should hit cache")
        XCTAssertEqual(b1.engineTimings?.cacheHit, true)
        XCTAssertEqual(b2.engineTimings?.cacheHit, true)
        XCTAssertEqual(b3.engineTimings?.cacheHit, true)
        XCTAssertEqual(b1.candidatePanel?.candidates, r3.candidatePanel?.candidates)
        XCTAssertEqual(b2.candidatePanel?.candidates, r2.candidatePanel?.candidates)
        XCTAssertEqual(b3.candidatePanel?.candidates, r1.candidatePanel?.candidates)

        // Retyping i -> h -> c within the same composition also hits cached prefixes.
        let re2 = send(chars: "i")
        let re3 = send(chars: "h")
        let re4 = send(chars: "c")
        XCTAssertEqual(counting.decodeCalls, 4)
        XCTAssertEqual(re2.engineTimings?.cacheHit, true)
        XCTAssertEqual(re3.engineTimings?.cacheHit, true)
        XCTAssertEqual(re4.engineTimings?.cacheHit, true)

        // Moving caret left to `nih` and `ni`, then back right to `nihc` must also hit cache.
        let left1 = send(keyCode: 123)
        let left2 = send(keyCode: 123)
        let right1 = send(keyCode: 124)
        let right2 = send(keyCode: 124)
        XCTAssertEqual(counting.decodeCalls, 4)
        XCTAssertEqual(left1.engineTimings?.cacheHit, true)
        XCTAssertEqual(left2.engineTimings?.cacheHit, true)
        XCTAssertEqual(right1.engineTimings?.cacheHit, true)
        XCTAssertEqual(right2.engineTimings?.cacheHit, true)
        XCTAssertEqual(right2.candidatePanel?.candidates, r4.candidatePanel?.candidates)
    }

    func testPrefixDecodeCacheInvalidatesOnLexiconAndMemoryMutations() throws {
        let (host, counting, lexicon, memory) = try makeTestHost()
        let sid = "cache-invalidation"
        var seq: UInt64 = 0
        func send(keyCode: UInt16 = 0, chars: String = "", modifiers: KeyEventModifiers = []) -> ShellActionResponse {
            seq += 1
            return host.handleKeyEvent(
                ShellKeyEvent(
                    sessionID: sid,
                    generation: 1,
                    sequence: seq,
                    kind: .keyDown,
                    keyCode: keyCode,
                    characters: chars,
                    charactersIgnoringModifiers: chars.lowercased(),
                    modifiers: modifiers,
                    pageSize: 7,
                    context: seq == 1 ? TypingContext() : nil,
                    collectTimings: true
                )
            )
        }

        _ = send(chars: "n")
        _ = send(chars: "i")
        _ = send(chars: "h")
        _ = send(chars: "c")
        XCTAssertEqual(counting.decodeCalls, 4)

        // Mutate LexiconStore (e.g. hotword / workspace reload) -> backspace to `nih` must NOT serve stale cache.
        lexicon.loadHotwords([UserHotword(canonical: "vLLM", aliases: ["vllm"], weight: 200)])
        let afterHotword = send(keyCode: 51) // -> "nih"
        XCTAssertEqual(counting.decodeCalls, 5)
        XCTAssertEqual(afterHotword.engineTimings?.cacheHit, false)

        // Mutate UserMemory (e.g. cross-process sync or topic update) -> backspace to `ni` must miss cache.
        memory.observeTopicText("拟好测试")
        let afterMemory = send(keyCode: 51) // -> "ni"
        XCTAssertEqual(counting.decodeCalls, 6)
        XCTAssertEqual(afterMemory.engineTimings?.cacheHit, false)

        // Retype `h`, `c` -> then Shift+Backspace (forget highlighted `你好`) must invalidate and re-decode.
        _ = send(chars: "h")
        let beforeForget = send(chars: "c")
        XCTAssertEqual(beforeForget.candidatePanel?.candidates.first, "你好")
        let callsBeforeForget = counting.decodeCalls

        let afterForget = send(keyCode: 51, modifiers: [.shift])
        XCTAssertEqual(counting.decodeCalls, callsBeforeForget + 1)
        XCTAssertEqual(afterForget.engineTimings?.cacheHit, false)
        XCTAssertNotEqual(afterForget.candidatePanel?.candidates.first, "你好")
    }

    // MARK: - Single-Pass Packed-Trie Equivalence & Edge-Case Tests

    /// Independent reference implementation mirroring the original multi-pass dry-run algorithm.
    private func referenceBuildPackedTriePlans(
        prefixLength P: Int,
        candTokLists: [[Int32]],
        maxSeqLen: Int,
        maxEdges: Int
    ) -> [NeuralRescorer.PackedTrieChunkPlan] {
        let count = candTokLists.count
        var plans: [NeuralRescorer.PackedTrieChunkPlan] = []
        var startIdx = 0

        while startIdx < count {
            var usedNodes = P
            var usedEdges = 0
            var edgeMap: [UInt64: Int] = [:]
            var childNodeMap: [UInt64: Int] = [:]
            var addedNodes: [NeuralRescorer.PackedTrieNodeSpec] = []
            var edges: [NeuralRescorer.PackedTrieEdgeSpec] = []
            var nodeDepths = (0..<P).map { Int32($0) }
            var chunkCandEdges: [NeuralRescorer.PackedTrieCandEdges] = []
            var endIdx = startIdx

            while endIdx < count {
                let cids = candTokLists[endIdx]
                if cids.isEmpty {
                    endIdx += 1
                    continue
                }

                var needNodes = 0
                var needEdges = 0
                var simNode = P - 1
                var simEdgeKeys = Set<UInt64>()
                var simChildKeys = Set<UInt64>()
                var simChildSlot = usedNodes
                for (j, tid) in cids.enumerated() {
                    let key = (UInt64(UInt32(simNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                    if edgeMap[key] == nil && simEdgeKeys.insert(key).inserted {
                        needEdges += 1
                    }
                    if j < cids.count - 1 {
                        if let existing = childNodeMap[key] {
                            simNode = existing
                        } else if simChildKeys.insert(key).inserted {
                            needNodes += 1
                            simNode = simChildSlot
                            simChildSlot += 1
                        }
                    }
                }

                if !chunkCandEdges.isEmpty && (usedNodes + needNodes > maxSeqLen || usedEdges + needEdges > maxEdges) {
                    break
                }

                var curNode = P - 1
                var cEdges: [Int] = []
                for (j, tid) in cids.enumerated() {
                    let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                    let eIdx: Int
                    if let existingE = edgeMap[key] {
                        eIdx = existingE
                    } else {
                        guard usedEdges < maxEdges else { break }
                        eIdx = usedEdges
                        edgeMap[key] = eIdx
                        edges.append(.init(scorePos: Int32(curNode), targetID: tid))
                        usedEdges += 1
                    }
                    cEdges.append(eIdx)
                    if j < cids.count - 1 {
                        if let existingSlot = childNodeMap[key] {
                            curNode = existingSlot
                        } else {
                            guard usedNodes < maxSeqLen else { break }
                            let newSlot = usedNodes
                            let depth = nodeDepths[curNode] + 1
                            usedNodes += 1
                            addedNodes.append(.init(tokenID: tid, parentSlot: curNode, depth: depth))
                            nodeDepths.append(depth)
                            childNodeMap[key] = newSlot
                            curNode = newSlot
                        }
                    }
                }
                chunkCandEdges.append(.init(candIdx: endIdx, edges: cEdges))
                endIdx += 1
            }

            if !chunkCandEdges.isEmpty {
                plans.append(
                    .init(
                        usedNodes: usedNodes,
                        usedEdges: usedEdges,
                        addedNodes: addedNodes,
                        edges: edges,
                        candEdges: chunkCandEdges
                    )
                )
            }
            startIdx = endIdx
        }
        return plans
    }

    func testSinglePassPackedTrieSharedPrefixesAndEmptyCandidates() {
        let cands: [[Int32]] = [
            [],
            [10, 20, 30],
            [10, 20, 40],
            [10, 50],
            [],
            [60],
        ]
        let plans = NeuralRescorer.buildPackedTriePlans(
            prefixLength: 3,
            candTokLists: cands,
            maxSeqLen: 32,
            maxEdges: 24
        )
        XCTAssertEqual(plans.count, 1)
        let plan = plans[0]
        // Prefix slots: 0, 1, 2 (root=2).
        // Shared internal nodes: 10 (slot 3, parent 2, depth 3), 20 (slot 4, parent 3, depth 4).
        // Leaf tokens (30, 40, 50, 60) do not allocate child slots!
        XCTAssertEqual(plan.usedNodes, 5)
        XCTAssertEqual(plan.addedNodes, [
            .init(tokenID: 10, parentSlot: 2, depth: 3),
            .init(tokenID: 20, parentSlot: 3, depth: 4),
        ])
        // Unique edges: (2->10), (3->20), (4->30), (4->40), (3->50), (2->60) = 6 edges.
        XCTAssertEqual(plan.usedEdges, 6)
        XCTAssertEqual(plan.candEdges.map(\.candIdx), [1, 2, 3, 5])
        XCTAssertEqual(plan.candEdges[0].edges, [0, 1, 2])
        XCTAssertEqual(plan.candEdges[1].edges, [0, 1, 3])
        XCTAssertEqual(plan.candEdges[2].edges, [0, 4])
        XCTAssertEqual(plan.candEdges[3].edges, [5])
    }

    func testSinglePassPackedTrieMatchesReferenceAcrossTightChunkingFuzz() {
        var rng = UInt64(0x9E37_79B9_7F4A_7C15)
        func nextInt(_ bound: Int) -> Int {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Int((rng >> 33) % UInt64(bound))
        }

        // Test 120 randomized batches spanning small tight buckets (forcing rollbacks & multi-chunk splits)
        // as well as normal buckets and repeated-token sequences.
        for trial in 0..<120 {
            let P = 1 + nextInt(8)
            let maxSeqLen = P + 4 + nextInt(20)
            let maxEdges = 4 + nextInt(24)
            let numCands = 1 + nextInt(8)
            var cands: [[Int32]] = []
            for _ in 0..<numCands {
                let len = nextInt(9) // includes 0 (empty) and up to 8 tokens
                var seq: [Int32] = []
                for _ in 0..<len {
                    // Small token alphabet (1...6) intentionally creates heavy prefix & branch sharing
                    seq.append(Int32(1 + nextInt(6)))
                }
                cands.append(seq)
            }

            let actual = NeuralRescorer.buildPackedTriePlans(
                prefixLength: P,
                candTokLists: cands,
                maxSeqLen: maxSeqLen,
                maxEdges: maxEdges
            )
            let expected = referenceBuildPackedTriePlans(
                prefixLength: P,
                candTokLists: cands,
                maxSeqLen: maxSeqLen,
                maxEdges: maxEdges
            )
            XCTAssertEqual(actual, expected, "Mismatch on fuzz trial \(trial) (P=\(P), maxL=\(maxSeqLen), maxE=\(maxEdges))")
        }
    }

    // MARK: - Stage-2 High-Confidence Early-Exit Gate Tests

    private func makeFsa(
        text: String,
        score: Double,
        hasEn: Bool = false,
        consumed: Int,
        nEdits: UInt8 = 0,
        isTypoRescue: Bool = false,
        isUserHotword: Bool = false
    ) -> NeuralEngine.FsaCandidate {
        NeuralEngine.FsaCandidate(
            text: text,
            decoderScore: score,
            lexScore: 0.0,
            hasEn: hasEn,
            nSwitches: 0,
            nSpaces: 0,
            cnRatio: hasEn ? 0.0 : 1.0,
            consumedCodeLength: consumed,
            isTypoRescue: isTypoRescue,
            bypassHijackGuard: false,
            isUserHotword: isUserHotword,
            isExactUserHotword: false,
            isWorkspaceSafe: false,
            nEdits: nEdits
        )
    }

    func testStage2EarlyExitSkipsDecisiveMarginButGuardsOddAmbiguityAndCrossScript() {
        let mem = UserMemory()
        let snap = mem.snapshot()

        // 1. Decisive margin (>= 3.5) without context or cross-script competition -> skip Stage-2.
        let decisivePool = [
            makeFsa(text: "你好", score: -1.0, consumed: 4),
            makeFsa(text: "拟好", score: -5.0, consumed: 4),
        ]
        XCTAssertTrue(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: decisivePool[...],
                rawCode: "nihc",
                context: TypingContext(),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "nihc",
                verifiedLexiconFullSpan: ["你好"],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )

        // 2. Close homophone margin (1.0 < 3.5) -> must run Stage-2.
        let closePool = [
            makeFsa(text: "意义", score: -2.0, consumed: 4),
            makeFsa(text: "异议", score: -3.0, consumed: 4),
        ]
        XCTAssertFalse(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: closePool[...],
                rawCode: "yiyi",
                context: TypingContext(),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "yiyi",
                verifiedLexiconFullSpan: ["意义", "异议"],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )

        // 3. Odd-length ambiguous pure-CN pool (`wox` / `yzhcyix`) must NOT skip Stage-2 when margin < 3.5.
        let oddPool = [
            makeFsa(text: "我", score: -2.0, consumed: 2),
            makeFsa(text: "握", score: -2.5, consumed: 2),
        ]
        XCTAssertFalse(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: oddPool[...],
                rawCode: "wox",
                context: TypingContext(),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "wox",
                verifiedLexiconFullSpan: [],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )

        // 4. Any cross-script competition in pool (even with huge Stage-1 margin) -> must run Stage-2.
        let crossScriptPool = [
            makeFsa(text: "多呢", score: -0.1, consumed: 4),
            makeFsa(text: "done", score: -8.0, hasEn: true, consumed: 4),
        ]
        XCTAssertFalse(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: crossScriptPool[...],
                rawCode: "done",
                context: TypingContext(precedingText: "这里的问题可", appPrior: .chineseHeavy),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "done",
                verifiedLexiconFullSpan: ["done"],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )

        // 4. Case-variant tie on top0 -> must run Stage-2.
        let caseTiePool = [
            makeFsa(text: "Windows", score: -1.0, hasEn: true, consumed: 7),
            makeFsa(text: "windows", score: -6.0, hasEn: true, consumed: 7),
        ]
        XCTAssertFalse(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: caseTiePool[...],
                rawCode: "windows",
                context: TypingContext(),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "windows",
                verifiedLexiconFullSpan: ["Windows"],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )

        // 5. Competing user hotword in pool -> must run Stage-2.
        let hotwordPool = [
            makeFsa(text: "普通", score: -1.0, consumed: 4),
            makeFsa(text: "热词", score: -6.0, consumed: 4, isUserHotword: true),
        ]
        XCTAssertFalse(
            NeuralEngine.shouldSkipRescorerHighConfidence(
                pool: hotwordPool[...],
                rawCode: "putk",
                context: TypingContext(),
                enableTypoRescue: false,
                hasForgotten: false,
                hasUserMargins: false,
                hasActiveTopics: false,
                memSnap: snap,
                rawLower: "putk",
                verifiedLexiconFullSpan: [],
                fallbackHotwordByText: [:],
                hasUnknownEn: { _ in false }
            )
        )
    }
}
