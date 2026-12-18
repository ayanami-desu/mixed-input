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

    /// Independent reference implementation for `buildKVPackedTriePlans` using explicit dry-run counting.
    private func referenceBuildKVPackedTriePlans(
        prefixLength P: Int,
        candTokLists: [[Int32]],
        maxTrieLen: Int,
        maxEdges: Int
    ) -> [NeuralRescorer.KVPackedTrieChunkPlan] {
        let count = candTokLists.count
        var plans: [NeuralRescorer.KVPackedTrieChunkPlan] = []
        var startIdx = 0

        while startIdx < count {
            var usedNodes = 0
            var usedEdges = 0
            var rootEdgeMap: [Int32: Int] = [:]
            var trieEdgeMap: [UInt64: Int] = [:]
            var childNodeMap: [UInt64: Int] = [:]
            var rootTargetIDs: [Int32] = []
            var addedNodes: [NeuralRescorer.PackedTrieNodeSpec] = []
            var trieEdges: [NeuralRescorer.PackedTrieEdgeSpec] = []
            var nodeDepths: [Int32] = []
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
                var simNode = -1
                var simEdgeKeys = Set<UInt64>()
                var simChildKeys = Set<UInt64>()
                var simChildSlot = usedNodes
                for (j, tid) in cids.enumerated() {
                    if simNode >= 0 {
                        let key = (UInt64(UInt32(simNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                        if trieEdgeMap[key] == nil && simEdgeKeys.insert(key).inserted {
                            needEdges += 1
                        }
                    }
                    if j < cids.count - 1 {
                        let childKey = (UInt64(UInt32(bitPattern: Int32(simNode))) << 32) | UInt64(UInt32(bitPattern: tid))
                        if let existing = childNodeMap[childKey] {
                            simNode = existing
                        } else if simChildKeys.insert(childKey).inserted {
                            needNodes += 1
                            simNode = simChildSlot
                            simChildSlot += 1
                        }
                    }
                }

                if !chunkCandEdges.isEmpty && (usedNodes + needNodes > maxTrieLen || usedEdges + needEdges > maxEdges) {
                    break
                }

                var curNode = -1
                var cEdges: [Int] = []
                for (j, tid) in cids.enumerated() {
                    if curNode == -1 {
                        let rIdx: Int
                        if let existingR = rootEdgeMap[tid] {
                            rIdx = existingR
                        } else {
                            rIdx = rootTargetIDs.count
                            rootEdgeMap[tid] = rIdx
                            rootTargetIDs.append(tid)
                        }
                        cEdges.append(-(rIdx + 1))
                    } else {
                        let key = (UInt64(UInt32(curNode)) << 32) | UInt64(UInt32(bitPattern: tid))
                        let eIdx: Int
                        if let existingE = trieEdgeMap[key] {
                            eIdx = existingE
                        } else {
                            guard usedEdges < maxEdges else { break }
                            eIdx = usedEdges
                            trieEdgeMap[key] = eIdx
                            trieEdges.append(.init(scorePos: Int32(curNode), targetID: tid))
                            usedEdges += 1
                        }
                        cEdges.append(eIdx)
                    }
                    if j < cids.count - 1 {
                        let childKey = (UInt64(UInt32(bitPattern: Int32(curNode))) << 32) | UInt64(UInt32(bitPattern: tid))
                        if let existingSlot = childNodeMap[childKey] {
                            curNode = existingSlot
                        } else {
                            guard usedNodes < maxTrieLen else { break }
                            let newSlot = usedNodes
                            let depth: Int32 = (curNode == -1) ? Int32(P) : (nodeDepths[curNode] + 1)
                            usedNodes += 1
                            addedNodes.append(.init(tokenID: tid, parentSlot: curNode, depth: depth))
                            nodeDepths.append(depth)
                            childNodeMap[childKey] = newSlot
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
                        rootTargetIDs: rootTargetIDs,
                        addedNodes: addedNodes,
                        trieEdges: trieEdges,
                        candEdges: chunkCandEdges
                    )
                )
            }
            startIdx = endIdx
        }
        return plans
    }

    func testKVPackedTrieMatchesReferenceAcrossTightChunkingFuzz() {
        var rng = UInt64(0x9E37_79B9_7F4A_7C15)
        func nextInt(_ bound: Int) -> Int {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return Int((rng >> 33) % UInt64(bound))
        }

        // Test 120 randomized batches spanning tight trie/edge limits (forcing rollbacks & multi-chunk splits)
        // as well as normal batches, 1-token zero-ANE candidates, and repeated-token sequences.
        for trial in 0..<120 {
            let P = 1 + nextInt(16)
            let maxTrieLen = 3 + nextInt(16)
            let maxEdges = 3 + nextInt(20)
            let numCands = 1 + nextInt(8)
            var cands: [[Int32]] = []
            for _ in 0..<numCands {
                let len = nextInt(9)
                var seq: [Int32] = []
                for _ in 0..<len {
                    seq.append(Int32(1 + nextInt(6)))
                }
                cands.append(seq)
            }

            let actual = NeuralRescorer.buildKVPackedTriePlans(
                prefixLength: P,
                candTokLists: cands,
                maxTrieLen: maxTrieLen,
                maxEdges: maxEdges
            )
            let expected = referenceBuildKVPackedTriePlans(
                prefixLength: P,
                candTokLists: cands,
                maxTrieLen: maxTrieLen,
                maxEdges: maxEdges
            )
            XCTAssertEqual(actual, expected, "Mismatch on KV fuzz trial \(trial) (P=\(P), maxT=\(maxTrieLen), maxE=\(maxEdges))")
        }
    }

    // MARK: - Stage-2 High-Confidence Early-Exit Gate Tests

    private func makeProposal(
        text: String,
        s1: Double,
        hasEn: Bool = false,
        consumed: Int,
        edits: Int = 0,
        lexLogP: Double? = nil,
        isUserHotword: Bool = false
    ) -> PooledCandidate {
        let stats = PooledCandidate.structuralStats(of: text)
        return PooledCandidate(
            text: text,
            key: text.lowercased(),
            segments: [],
            consumed: consumed,
            s1: s1,
            s2: nil,
            beamLexScore: 0.0,
            lexLogP: lexLogP,
            edits: edits,
            origin: .beam,
            user: CandidateUserSignals(
                margin: 0.0,
                topicCache: 0.0,
                freqCount: 0,
                forgotten: false,
                isUserHotword: isUserHotword,
                isExactUserHotword: false,
                isWorkspaceSafe: false
            ),
            hasEn: hasEn || stats.hasEn,
            hasUnknownEn: false,
            cnRatio: stats.cnRatio,
            nSwitches: stats.nSwitches,
            nSpaces: stats.nSpaces
        )
    }

    func testStage2EarlyExitSkipsDecisiveMarginButGuardsOddAmbiguityAndCrossScript() {
        let mem = UserMemory()
        let snap = mem.snapshot()

        // 1. Decisive margin (>= 3.5) without context or cross-script competition -> skip Stage-2.
        let decisivePool = [
            makeProposal(text: "你好", s1: -1.0, consumed: 4, lexLogP: -8.0),
            makeProposal(text: "拟好", s1: -5.0, consumed: 4),
        ]
        XCTAssertTrue(
            RescorerBatchSelector.shouldSkipRescorerHighConfidence(
                proposals: decisivePool,
                selectedIndices: [0, 1],
                rawCode: "nihc",
                rawLower: "nihc",
                context: TypingContext(),
                memSnap: snap,
                enableTypoRescue: false
            )
        )

        // 2. Close homophone margin (1.0 < 3.5) -> must run Stage-2.
        let closePool = [
            makeProposal(text: "意义", s1: -2.0, consumed: 4, lexLogP: -8.0),
            makeProposal(text: "异议", s1: -3.0, consumed: 4, lexLogP: -9.0),
        ]
        XCTAssertFalse(
            RescorerBatchSelector.shouldSkipRescorerHighConfidence(
                proposals: closePool,
                selectedIndices: [0, 1],
                rawCode: "yiyi",
                rawLower: "yiyi",
                context: TypingContext(),
                memSnap: snap,
                enableTypoRescue: false
            )
        )

        // 3. Odd-length ambiguous pure-CN pool -> must NOT skip Stage-2 when margin < 3.5.
        let oddPool = [
            makeProposal(text: "我", s1: -2.0, consumed: 2),
            makeProposal(text: "握", s1: -2.5, consumed: 2),
        ]
        XCTAssertFalse(
            RescorerBatchSelector.shouldSkipRescorerHighConfidence(
                proposals: oddPool,
                selectedIndices: [0, 1],
                rawCode: "wox",
                rawLower: "wox",
                context: TypingContext(),
                memSnap: snap,
                enableTypoRescue: false
            )
        )

        // 4. Cross-script competition in pool -> must run Stage-2.
        let crossScriptPool = [
            makeProposal(text: "多呢", s1: -0.1, consumed: 4),
            makeProposal(text: "done", s1: -8.0, hasEn: true, consumed: 4, lexLogP: -8.0),
        ]
        XCTAssertFalse(
            RescorerBatchSelector.shouldSkipRescorerHighConfidence(
                proposals: crossScriptPool,
                selectedIndices: [0, 1],
                rawCode: "done",
                rawLower: "done",
                context: TypingContext(precedingText: "这里的问题可", appPrior: .chineseHeavy),
                memSnap: snap,
                enableTypoRescue: false
            )
        )

        // 5. Competing user hotword in pool -> must run Stage-2.
        let hotwordPool = [
            makeProposal(text: "普通", s1: -1.0, consumed: 4),
            makeProposal(text: "热词", s1: -6.0, consumed: 4, isUserHotword: true),
        ]
        XCTAssertFalse(
            RescorerBatchSelector.shouldSkipRescorerHighConfidence(
                proposals: hotwordPool,
                selectedIndices: [0, 1],
                rawCode: "putk",
                rawLower: "putk",
                context: TypingContext(),
                memSnap: snap,
                enableTypoRescue: false
            )
        )
    }

    // MARK: - Prefix KV-Cache Packed-Trie Plan Tests

    func testKVPackedTrieSingleTokenZeroANEFastPath() {
        let plans = NeuralRescorer.buildKVPackedTriePlans(
            prefixLength: 10,
            candTokLists: [[101], [202], [101], [303]],
            maxTrieLen: 40,
            maxEdges: 48
        )
        XCTAssertEqual(plans.count, 1)
        let p = plans[0]
        XCTAssertEqual(p.usedNodes, 0, "Single-token candidates need 0 ANE trie nodes (Zero-ANE fast path)")
        XCTAssertEqual(p.usedEdges, 0, "Single-token candidates need 0 ANE trie edges")
        XCTAssertEqual(p.rootTargetIDs, [101, 202, 303])
        XCTAssertEqual(p.candEdges.count, 4)
        XCTAssertEqual(p.candEdges[0].edges, [-1])
        XCTAssertEqual(p.candEdges[1].edges, [-2])
        XCTAssertEqual(p.candEdges[2].edges, [-1])
        XCTAssertEqual(p.candEdges[3].edges, [-3])
    }

    func testKVPackedTrieSharedPrefixesDepthAndChunking() {
        // Shared prefixes under virtual root (P = 12):
        //   [10, 20, 30] -> root(10), node0(tok=10, parent=-1, depth=12), edge(0->20), node1(tok=20, parent=0, depth=13), edge(1->30)
        //   [10, 20, 40] -> reuses root(10), node0, edge(0->20), node1; adds edge(1->40)
        //   [10, 50]     -> reuses root(10), node0; adds edge(0->50)
        //   [60]         -> root(60) only
        let cands: [[Int32]] = [[10, 20, 30], [10, 20, 40], [10, 50], [60]]
        let plans = NeuralRescorer.buildKVPackedTriePlans(
            prefixLength: 12,
            candTokLists: cands,
            maxTrieLen: 40,
            maxEdges: 48
        )
        XCTAssertEqual(plans.count, 1)
        let p = plans[0]
        XCTAssertEqual(p.rootTargetIDs, [10, 60])
        XCTAssertEqual(p.usedNodes, 2)
        XCTAssertEqual(p.usedEdges, 4)
        XCTAssertEqual(p.addedNodes[0], .init(tokenID: 10, parentSlot: -1, depth: 12))
        XCTAssertEqual(p.addedNodes[1], .init(tokenID: 20, parentSlot: 0, depth: 13))
        XCTAssertEqual(p.trieEdges, [
            .init(scorePos: 0, targetID: 20),
            .init(scorePos: 1, targetID: 30),
            .init(scorePos: 1, targetID: 40),
            .init(scorePos: 0, targetID: 50),
        ])
        XCTAssertEqual(p.candEdges[0].edges, [-1, 0, 1])
        XCTAssertEqual(p.candEdges[1].edges, [-1, 0, 2])
        XCTAssertEqual(p.candEdges[2].edges, [-1, 3])
        XCTAssertEqual(p.candEdges[3].edges, [-2])

        // Tight chunking: maxTrieLen=2 forces distinct multi-token candidates into separate chunks cleanly without leaking rolled-back state.
        let tight = NeuralRescorer.buildKVPackedTriePlans(
            prefixLength: 5,
            candTokLists: [[1, 2, 3], [4, 5, 6], [7, 8]],
            maxTrieLen: 2,
            maxEdges: 4
        )
        XCTAssertEqual(tight.count, 3)
        XCTAssertEqual(tight[0].candEdges.map(\.candIdx), [0])
        XCTAssertEqual(tight[1].candEdges.map(\.candIdx), [1])
        XCTAssertEqual(tight[2].candEdges.map(\.candIdx), [2])
        XCTAssertEqual(tight[0].usedNodes, 2)
        XCTAssertEqual(tight[1].usedNodes, 2)
        XCTAssertEqual(tight[2].usedNodes, 1)
    }

    func testContextProviderExpandedDefaultWindow() {
        let longLine = String(repeating: "中", count: 220)
        let normalized = ContextProvider.normalizePrecedingLine("上一行\n" + longLine)
        XCTAssertEqual(normalized.count, ContextProvider.defaultMaxPrecedingLength)
        XCTAssertEqual(ContextProvider.defaultMaxPrecedingLength, 192)
        let ctx = TypingContext(precedingText: String(repeating: "a", count: 150))
            .appendingPrecedingText(String(repeating: "b", count: 60))
        XCTAssertEqual(ctx.precedingText.count, 192)
        XCTAssertTrue(ctx.precedingText.hasSuffix(String(repeating: "b", count: 60)))
    }
}
