import Foundation
#if canImport(os)
import os
#endif

/// 14-dimensional v1 linear disambiguator weights (retained for config/test compatibility;
/// folded directly into `CandidateReranker` as a 20-dimensional model with zeroed v2 tail).
public struct DisambiguatorWeights: Sendable, Codable, Equatable {
    public static let featureCount = 14

    public let weights: [Double]
    public let version: Int

    public init(weights: [Double], version: Int = 1) {
        self.weights = weights
        self.version = version
    }

    public static let `default` = DisambiguatorWeights(
        weights: [
            1.00,  // f0: latticeMargin (<= 0.0, primary anchor)
            -1.40, // f1: cnUnmatchedRatio (penalizes broken Chinese collocations)
            0.35,  // f2: cnAvgBonus (rewards strong Chinese collocations)
            -2.40, // f3: hasShortTechEn (conservative base penalty preventing pure-CN hijack)
            2.80,  // f4: shortEn_x_sentTech (bidirectional in-sentence engineering context)
            2.20,  // f5: shortEn_x_prevTech (preceding engineering context)
            -2.20, // f6: shortEn_x_sentProse (in-sentence everyday prose suppresses short EN)
            -1.60, // f7: shortEn_x_prevProse (preceding everyday prose suppresses short EN)
            1.20,  // f8: shortEn_x_otherEn (co-occurring unambiguous English token)
            1.60,  // f9: shortEn_x_workspaceTier2 (Route 1 Tier-2 workspace presence)
            0.90,  // f10: shortEn_x_appEnHeavy
            -1.00, // f11: shortEn_x_appCnHeavy
            0.95,  // f12: techCnInTechCtx (engineering CN terms inside tech sentences)
            -0.55, // f13: singleCharCnRatio (discourages fragmented single-char Chinese paths)
        ],
        version: 1
    )

    public static func load(from url: URL) throws -> DisambiguatorWeights {
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode(DisambiguatorWeights.self, from: data)
        guard decoded.weights.count == featureCount else {
            throw NSError(
                domain: "DisambiguatorWeights",
                code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Expected \(featureCount) weights, got \(decoded.weights.count)"]
            )
        }
        return decoded
    }
}

/// Optional explicit candidate-level signal overrides supplied to `CandidateReranker`
/// (e.g. offline feature dumping or synthetic unit-test candidates without `latticeStats`).
public struct RerankerSignals: Sendable, Equatable {
    public var classLMScore: Double?
    public var cacheLMScore: Double?
    public var userContextMargin: Double?
    public var fuzzyPenalty: Double?
    public var prevEnglishProperNoun: Double?
    public var clauseConsistency: Double?

    public init(
        classLMScore: Double? = nil,
        cacheLMScore: Double? = nil,
        userContextMargin: Double? = nil,
        fuzzyPenalty: Double? = nil,
        prevEnglishProperNoun: Double? = nil,
        clauseConsistency: Double? = nil
    ) {
        self.classLMScore = classLMScore
        self.cacheLMScore = cacheLMScore
        self.userContextMargin = userContextMargin
        self.fuzzyPenalty = fuzzyPenalty
        self.prevEnglishProperNoun = prevEnglishProperNoun
        self.clauseConsistency = clauseConsistency
    }
}

/// Lightweight (<4 KB JSON) linear reranker model with optional MLP layers retained for JSON compatibility:
/// `score(x) = wLinear · x + (hiddenDim > 0 ? w2 · ReLU(W1 · x + b1) : 0) + b2`.
public struct RerankerModel: Sendable, Codable, Equatable {
    public static let featureCount = 20

    public static let defaultFeatureNames: [String] = CandidateReranker.baseFeatureNames + [
        "class_lm_score",
        "cache_lm_score",
        "user_context_margin",
        "fuzzy_penalty",
        "prev_english_proper_noun",
        "clause_consistency",
    ]

    public let version: Int
    public let inputDim: Int
    public let hiddenDim: Int
    public let wLinear: [Double]
    public let w1: [[Double]]
    public let b1: [Double]
    public let w2: [Double]
    public let b2: Double
    public let featureNames: [String]?

    public init(
        version: Int = 2,
        inputDim: Int = RerankerModel.featureCount,
        hiddenDim: Int = 0,
        wLinear: [Double],
        w1: [[Double]] = [],
        b1: [Double] = [],
        w2: [Double] = [],
        b2: Double = 0.0,
        featureNames: [String]? = RerankerModel.defaultFeatureNames
    ) {
        self.version = version
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.wLinear = wLinear
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2
        self.featureNames = featureNames
    }

    public init(disambiguatorWeights: DisambiguatorWeights) {
        var padded = disambiguatorWeights.weights
        if padded.count < Self.featureCount {
            padded.append(contentsOf: repeatElement(0.0, count: Self.featureCount - padded.count))
        } else if padded.count > Self.featureCount {
            padded = Array(padded.prefix(Self.featureCount))
        }
        self.init(
            version: disambiguatorWeights.version,
            inputDim: Self.featureCount,
            hiddenDim: 0,
            wLinear: padded,
            w1: [],
            b1: [],
            w2: [],
            b2: 0.0,
            featureNames: Self.defaultFeatureNames
        )
    }

    public static let `default`: RerankerModel = {
        let linear: [Double] = [
            1.0,     // f0: lattice_margin
            -1.3434, // f1: cn_unmatched_ratio
            0.3717,  // f2: cn_avg_bonus
            -2.457,  // f3: has_short_tech_en
            2.7359,  // f4: short_en_x_sent_tech
            2.0875,  // f5: short_en_x_prev_tech
            -2.2,    // f6: short_en_x_sent_prose
            -1.6,    // f7: short_en_x_prev_prose
            1.1715,  // f8: short_en_x_other_en
            1.6,     // f9: short_en_x_workspace_tier2
            0.9,     // f10: short_en_x_app_en_heavy
            -1.0,    // f11: short_en_x_app_cn_heavy
            1.2797,  // f12: tech_cn_in_tech_ctx
            -0.4786, // f13: single_char_cn_ratio
            0.65,    // f14: class_lm_score
            3.50,    // f15: cache_lm_score
            1.35,    // f16: user_context_margin
            -1.00,   // f17: fuzzy_penalty
            0.55,    // f18: prev_english_proper_noun
            0.70,    // f19: clause_consistency
        ]
        return RerankerModel(
            version: 2,
            inputDim: featureCount,
            hiddenDim: 0,
            wLinear: linear,
            w1: [],
            b1: [],
            w2: [],
            b2: 0.0,
            featureNames: defaultFeatureNames
        )
    }()

    public static func load(from url: URL) throws -> RerankerModel {
        let data = try Data(contentsOf: url)
        let model = try JSONDecoder().decode(RerankerModel.self, from: data)
        guard model.inputDim > 0,
              model.hiddenDim >= 0,
              model.wLinear.count == model.inputDim,
              model.w1.count == model.hiddenDim,
              model.b1.count == model.hiddenDim,
              model.w2.count == model.hiddenDim,
              model.w1.allSatisfy({ $0.count == model.inputDim }) else {
            throw NSError(
                domain: "RerankerModel",
                code: -1,
                userInfo: [
                    NSLocalizedDescriptionKey: "Invalid RerankerModel dimensions (inputDim=\(model.inputDim), hiddenDim=\(model.hiddenDim))",
                ]
            )
        }
        return model
    }

    public func save(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }

    /// Evaluate `wLinear · x + (w2 · ReLU(W1 · x + b1) + b2)` in pure Swift.
    public func score(features: [Double]) -> Double {
        features.withUnsafeBufferPointer { buf in
            scoreBuffer(buf)
        }
    }

    @inline(__always)
    func scoreBuffer(_ features: UnsafeBufferPointer<Double>) -> Double {
        let n = min(features.count, min(inputDim, wLinear.count))
        var linear = 0.0
        for i in 0..<n {
            linear += wLinear[i] * features[i]
        }

        let hCount = min(hiddenDim, min(w1.count, min(b1.count, w2.count)))
        if hCount == 0 {
            return linear + b2
        }
        var mlp = b2
        for h in 0..<hCount {
            let weight = w2[h]
            if weight == 0.0 { continue }
            var act = b1[h]
            let row = w1[h]
            let rowN = min(n, row.count)
            for i in 0..<rowN {
                act += row[i] * features[i]
            }
            if act > 0.0 {
                mlp += weight * act
            }
        }
        return linear + mlp
    }

    /// Rerank an existing candidate list using an arbitrary feature extractor (never invents or mutates text).
    public func rerank(
        candidates: [Candidate],
        featureExtractor: (Candidate) -> [Double],
        limit: Int
    ) -> [Candidate] {
        guard limit > 0, !candidates.isEmpty else { return [] }
        guard candidates.count > 1 else { return Array(candidates.prefix(limit)) }

        var scored: [(candidate: Candidate, score: Double)] = []
        scored.reserveCapacity(candidates.count)

        for cand in candidates {
            let feats = featureExtractor(cand)
            let s = score(features: feats)
            let updated = Candidate(
                text: cand.text,
                rawCode: cand.rawCode,
                score: s,
                source: .disambiguator,
                segments: cand.segments,
                consumedCodeLength: cand.consumedCodeLength,
                fuzzyPenalty: cand.fuzzyPenalty,
                latticeStats: cand.latticeStats
            )
            scored.append((updated, s))
        }

        scored.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.candidate.text < $1.candidate.text
        }
        return scored.prefix(limit).map(\.candidate)
    }
}

/// Zero-allocation scalar trie for O(n) 2..4 CJK term counting across `techContextSet`,
/// `proseContextSet`, and `techDomainChineseSet` using 256-bit stack bitsets.
private struct CJKTermWindowMatcher: Sendable {
    private struct Node: Sendable {
        var edgeStart: Int32 = 0
        var edgeCount: Int16 = 0
        var techID: Int16 = -1
        var proseID: Int16 = -1
        var domainID: Int16 = -1
    }

    private struct Edge: Sendable {
        let scalar: UInt32
        let child: Int32
    }

    private struct BitSet256 {
        var w0: UInt64 = 0
        var w1: UInt64 = 0
        var w2: UInt64 = 0
        var w3: UInt64 = 0

        @inline(__always)
        mutating func insert(_ id: Int16) {
            let idx = Int(id)
            let bit: UInt64 = 1 &<< UInt64(idx & 63)
            switch idx >> 6 {
            case 0: w0 |= bit
            case 1: w1 |= bit
            case 2: w2 |= bit
            default: w3 |= bit
            }
        }

        @inline(__always)
        var count: Int {
            w0.nonzeroBitCount + w1.nonzeroBitCount + w2.nonzeroBitCount + w3.nonzeroBitCount
        }
    }

    private let rootChildren: [UInt32: Int32]
    private let nodes: [Node]
    private let edges: [Edge]

    init(techTerms: [String], proseTerms: [String], domainTerms: [String]) {
        precondition(techTerms.count <= 256 && proseTerms.count <= 256 && domainTerms.count <= 256)

        final class BuilderNode {
            var children: [UInt32: Int] = [:]
            var techID: Int16 = -1
            var proseID: Int16 = -1
            var domainID: Int16 = -1
        }

        var builderNodes: [BuilderNode] = [BuilderNode()]

        func insert(_ term: String, setTag: (BuilderNode) -> Void) {
            var cur = 0
            for scalar in term.unicodeScalars {
                let sv = scalar.value
                if let next = builderNodes[cur].children[sv] {
                    cur = next
                } else {
                    let next = builderNodes.count
                    builderNodes.append(BuilderNode())
                    builderNodes[cur].children[sv] = next
                    cur = next
                }
            }
            setTag(builderNodes[cur])
        }

        for (i, term) in techTerms.enumerated() {
            let id = Int16(i)
            insert(term) { $0.techID = id }
        }
        for (i, term) in proseTerms.enumerated() {
            let id = Int16(i)
            insert(term) { $0.proseID = id }
        }
        for (i, term) in domainTerms.enumerated() {
            let id = Int16(i)
            insert(term) { $0.domainID = id }
        }

        var flatRoot: [UInt32: Int32] = [:]
        flatRoot.reserveCapacity(builderNodes[0].children.count)
        for (sv, child) in builderNodes[0].children {
            flatRoot[sv] = Int32(child)
        }

        var flatNodes: [Node] = []
        flatNodes.reserveCapacity(builderNodes.count)
        var flatEdges: [Edge] = []

        for (idx, bNode) in builderNodes.enumerated() {
            var node = Node(
                edgeStart: Int32(flatEdges.count),
                edgeCount: 0,
                techID: bNode.techID,
                proseID: bNode.proseID,
                domainID: bNode.domainID
            )
            if idx > 0 && !bNode.children.isEmpty {
                let sorted = bNode.children.sorted { $0.key < $1.key }
                node.edgeCount = Int16(sorted.count)
                for (sv, child) in sorted {
                    flatEdges.append(Edge(scalar: sv, child: Int32(child)))
                }
            }
            flatNodes.append(node)
        }

        self.rootChildren = flatRoot
        self.nodes = flatNodes
        self.edges = flatEdges
    }

    @inline(__always)
    private func findChild(of nodeIndex: Int32, scalar: UInt32) -> Int32 {
        let node = nodes[Int(nodeIndex)]
        let count = Int(node.edgeCount)
        guard count > 0 else { return -1 }
        let start = Int(node.edgeStart)
        let end = start + count
        for i in start..<end {
            let edge = edges[i]
            if edge.scalar == scalar {
                return edge.child
            }
            if edge.scalar > scalar {
                return -1
            }
        }
        return -1
    }

    func countMatches(in text: String) -> (tech: Int, prose: Int, techDomain: Int) {
        let scalars = text.unicodeScalars
        guard !scalars.isEmpty else { return (0, 0, 0) }

        var seenTech = BitSet256()
        var seenProse = BitSet256()
        var seenDomain = BitSet256()

        var idx = scalars.startIndex
        while idx < scalars.endIndex {
            let s0 = scalars[idx].value
            if let firstNode = rootChildren[s0] {
                var cur = firstNode
                var inner = scalars.index(after: idx)
                var depth = 1
                while inner < scalars.endIndex && depth < 4 {
                    let next = findChild(of: cur, scalar: scalars[inner].value)
                    if next < 0 { break }
                    cur = next
                    depth += 1
                    let node = nodes[Int(cur)]
                    if node.techID >= 0 { seenTech.insert(node.techID) }
                    if node.proseID >= 0 { seenProse.insert(node.proseID) }
                    if node.domainID >= 0 { seenDomain.insert(node.domainID) }
                    inner = scalars.index(after: inner)
                }
            }
            idx = scalars.index(after: idx)
        }

        return (seenTech.count, seenProse.count, seenDomain.count)
    }
}

/// Unified single-pass L2A candidate reranker replacing the legacy two-layer
/// `PostLatticeDisambiguator` + `NeuralPairwiseReranker` stack.
///
/// Key properties:
/// - Precomputes all preceding-context features (`prevTech`, `prevProse`, `ClassLM` summary) ONCE per `rerank()` call.
/// - Reads intra-sentence `.gram` collocation stats, `classBonus`, `cacheBonus`, and `userContextMargin`
///   directly from `Candidate.latticeStats` (0 redundant `.gram` or `ClassLM`/`AdaptiveMemory` lookups on live paths).
/// - Uses a zero-allocation scalar trie (`CJKTermWindowMatcher`) and stack-buffer linear scoring.
public final class CandidateReranker: Sendable {
    public let model: RerankerModel
    private let gramLM: RimeGramLM?
    public let classLM: CrossLingualClassLM

    #if canImport(os)
    private let contextCacheLock = OSAllocatedUnfairLock<(precedingText: String, cache: ContextCache)?>(initialState: nil)
    #else
    private let contextCacheLock = NSLock()
    private var _lastContextCache: (precedingText: String, cache: ContextCache)?
    #endif

    public static let highConflictShortAcronyms: Set<String> = [
        "ui", "ts", "go", "ai", "js", "os", "pr",
        "db", "ml", "pm", "ux", "ci", "cd", "qa",
        "kv", "vm", "io", "ip", "id", "api", "sdk",
    ]

    public static let baseFeatureNames: [String] = [
        "lattice_margin",
        "cn_unmatched_ratio",
        "cn_avg_bonus",
        "has_short_tech_en",
        "short_en_x_sent_tech",
        "short_en_x_prev_tech",
        "short_en_x_sent_prose",
        "short_en_x_prev_prose",
        "short_en_x_other_en",
        "short_en_x_workspace_tier2",
        "short_en_x_app_en_heavy",
        "short_en_x_app_cn_heavy",
        "tech_cn_in_tech_ctx",
        "single_char_cn_ratio",
    ]

    private static let techContextTerms: [String] = [
        "前端", "后端", "全栈", "服务端", "客户端", "端侧", "移动端",
        "接口", "组件", "框架", "编译", "部署", "测试", "单元测试", "压测",
        "代码", "函数", "变量", "类型", "仓库", "流水线", "流程", "视觉",
        "视觉稿", "设计稿", "交互", "体验", "走查", "重构", "上线", "版本",
        "内存", "显存", "进程", "线程", "协程", "并发", "网关", "缓存",
        "数据库", "持久化", "索引", "查询", "耗时", "算法", "模型", "推理",
        "加速", "训练", "微调", "语料", "语义", "纠错", "输入法", "候选窗",
        "参数", "权重", "脚本", "日志", "报错", "调试", "迁移", "构建",
        "合并", "分支", "提交", "需求", "评审", "排期", "范围", "对齐",
        "产品", "运营", "页面", "渲染", "逻辑", "冗余", "微服务", "服务",
        "架构", "延迟", "限流", "灰度", "放量", "权限", "语法", "路径",
        "规则", "抽象", "文档", "更新", "响应", "召回", "集群", "容器",
        "镜像", "堆栈", "超时", "路由", "表结构", "变更", "定时任务",
        "依赖", "安装", "配置", "接入", "复用", "低延迟", "传输",
        "移除", "入站", "出站", "对端", "流控", "运维", "延时", "重试",
        "私钥", "合入", "带宽", "触发", "重载", "子代理", "灰测", "隧道池",
        "选字", "阈值", "包络", "版本号", "示例", "网卡", "不计费", "归零",
        "协议", "丢包", "流量", "监控", "候选框", "告警", "重跑", "重算",
    ]

    private static let proseContextTerms: [String] = [
        "你觉得", "我觉得", "我们对", "他说", "她说", "老师", "同学", "朋友", "家人",
        "吃饭", "睡觉", "天气", "周末", "电影", "科幻", "旅游", "出国", "生病",
        "医院", "孩子", "放学", "决定", "约定", "会议", "同意", "商量", "打算",
        "心情", "感觉", "出发", "同时", "同事", "共识", "热水", "甜食", "受不了",
        "交通", "顺畅", "真的吗", "一整天", "图书馆", "下雨", "大雨", "地铁", "上班",
        "下班", "回家", "买菜", "做饭", "散步", "锻炼", "唱歌", "跳舞", "开心",
        "难过", "高兴", "漂亮", "好吃", "好玩", "好看", "听懂", "说话", "故事",
    ]

    private static let techDomainChineseTerms: [String] = [
        "编译", "依赖", "复用", "响应", "对齐", "网关", "接入", "语义",
        "协程", "冗余", "语料", "语法", "组件", "索引", "推理", "限流",
        "召回", "迁到", "堆栈", "排期", "微调", "灰度", "放量", "压测",
        "微服务", "授予", "视觉稿", "耗时", "路由", "表结构", "持久化",
        "移除", "入站", "出站", "对端", "流控", "运维", "延时", "重试",
        "私钥", "合入", "带宽", "并发", "触发", "重载", "子代理", "灰测",
        "隧道池", "选字", "阈值", "包络", "版本号", "超时", "示例", "网卡", "不计费",
        "告警", "设计稿", "走查", "重跑", "重算",
    ]

    private static let windowMatcher = CJKTermWindowMatcher(
        techTerms: techContextTerms,
        proseTerms: proseContextTerms,
        domainTerms: techDomainChineseTerms
    )

    /// Context-level features precomputed once per `rerank()` call across all candidates.
    public struct ContextCache: Sendable {
        let prevTech: Int
        let prevProse: Int
        let hasPrevEnglishProperNoun: Bool
        let prevClassSummary: CrossLingualClassLM.PrecedingContextSummary
        let hasPrevClasses: Bool
    }

    public init(
        model: RerankerModel = .default,
        gramLM: RimeGramLM? = nil,
        classLM: CrossLingualClassLM = .default
    ) {
        self.model = model
        self.gramLM = gramLM
        self.classLM = classLM
    }

    public convenience init(
        disambiguatorWeights: DisambiguatorWeights,
        gramLM: RimeGramLM? = nil,
        classLM: CrossLingualClassLM = .default
    ) {
        self.init(
            model: RerankerModel(disambiguatorWeights: disambiguatorWeights),
            gramLM: gramLM,
            classLM: classLM
        )
    }

    public func makeContextCache(for context: TypingContext) -> ContextCache {
        guard !context.precedingText.isEmpty else {
            return ContextCache(
                prevTech: 0,
                prevProse: 0,
                hasPrevEnglishProperNoun: false,
                prevClassSummary: .empty,
                hasPrevClasses: false
            )
        }
        #if canImport(os)
        if let cached = contextCacheLock.withLock({ $0 }), cached.precedingText == context.precedingText {
            return cached.cache
        }
        #else
        contextCacheLock.lock()
        let cached = _lastContextCache
        contextCacheLock.unlock()
        if let cached, cached.precedingText == context.precedingText {
            return cached.cache
        }
        #endif

        let prevWindow = context.precedingText.count <= 36
            ? context.precedingText
            : String(context.precedingText.suffix(36))
        let prevCounts = Self.windowMatcher.countMatches(in: prevWindow)
        let prevEnTech = MixedLatticeDecoder.hasPrecedingTechEnglishToken(prevWindow)
        let prevClassSummary = classLM.summarizePrecedingContext(context.precedingText)
        let hasPrevClasses = prevClassSummary.hasClasses
        let built = ContextCache(
            prevTech: prevCounts.tech + (prevEnTech ? 1 : 0),
            prevProse: prevCounts.prose,
            hasPrevEnglishProperNoun: hasPrevClasses || prevEnTech,
            prevClassSummary: prevClassSummary,
            hasPrevClasses: hasPrevClasses
        )
        #if canImport(os)
        contextCacheLock.withLock { $0 = (context.precedingText, built) }
        #else
        contextCacheLock.lock()
        _lastContextCache = (context.precedingText, built)
        contextCacheLock.unlock()
        #endif
        return built
    }

    /// Rerank candidates in a single zero-redundant-lookup pass (never alters candidate text).
    public func rerank(
        candidates: [Candidate],
        context: TypingContext,
        signalsProvider: ((Candidate) -> RerankerSignals)? = nil,
        limit: Int
    ) -> [Candidate] {
        guard limit > 0, !candidates.isEmpty else { return [] }
        guard candidates.count > 1 else { return Array(candidates.prefix(limit)) }

        let bestLattice = candidates[0].score
        let ctxCache = makeContextCache(for: context)

        var scored: [(candidate: Candidate, score: Double)] = []
        scored.reserveCapacity(candidates.count)

        var featureBuf = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

        for cand in candidates {
            let sig = signalsProvider?(cand)
            let score: Double = withUnsafeMutableBytes(of: &featureBuf) { rawBuf in
                let typed = rawBuf.bindMemory(to: Double.self)
                fillFeatures(
                    into: typed,
                    candidate: cand,
                    bestLatticeScore: bestLattice,
                    context: context,
                    contextCache: ctxCache,
                    signals: sig
                )
                return model.scoreBuffer(UnsafeBufferPointer(typed))
            }
            let updated = Candidate(
                text: cand.text,
                rawCode: cand.rawCode,
                score: score,
                source: .disambiguator,
                segments: cand.segments,
                consumedCodeLength: cand.consumedCodeLength,
                fuzzyPenalty: cand.fuzzyPenalty,
                latticeStats: cand.latticeStats
            )
            scored.append((updated, score))
        }

        scored.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.candidate.text < $1.candidate.text
        }
        return scored.prefix(limit).map(\.candidate)
    }

    /// Extract the full 20-dimensional feature vector (used by `mixed-bench --dump-v2-features` and tests).
    public func extractFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        signals: RerankerSignals? = nil,
        contextCache: ContextCache? = nil
    ) -> [Double] {
        let cache = contextCache ?? makeContextCache(for: context)
        var out = Array(repeating: 0.0, count: RerankerModel.featureCount)
        out.withUnsafeMutableBufferPointer { buf in
            fillFeatures(
                into: buf,
                candidate: candidate,
                bestLatticeScore: bestLatticeScore,
                context: context,
                contextCache: cache,
                signals: signals
            )
        }
        return out
    }

    /// Extract the 14-dimensional base feature vector (used by `mixed-bench --dump-features` and v1 tests).
    public func extractBaseFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        contextCache: ContextCache? = nil
    ) -> [Double] {
        let cache = contextCache ?? makeContextCache(for: context)
        var out = Array(repeating: 0.0, count: DisambiguatorWeights.featureCount)
        out.withUnsafeMutableBufferPointer { buf in
            _ = fillBaseFeatures(
                into: buf,
                candidate: candidate,
                bestLatticeScore: bestLatticeScore,
                context: context,
                contextCache: cache
            )
        }
        return out
    }

    private struct SegmentScanSummary {
        let hasEnglish: Bool
        let cnSegCount: Int
        let shortLowerEnCount: Int
        let switches: Int
    }

    @inline(__always)
    private func fillFeatures(
        into out: UnsafeMutableBufferPointer<Double>,
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        contextCache: ContextCache,
        signals: RerankerSignals?
    ) {
        let scan = fillBaseFeatures(
            into: out,
            candidate: candidate,
            bestLatticeScore: bestLatticeScore,
            context: context,
            contextCache: contextCache
        )

        let stats = candidate.latticeStats
        let classScore: Double
        if let override = signals?.classLMScore {
            classScore = override
        } else if let precomputed = stats?.classBonus {
            classScore = precomputed
        } else {
            classScore = classLM.crossBoundaryBonus(
                precedingSummary: contextCache.prevClassSummary,
                segments: candidate.segments
            )
        }

        let cacheScore = signals?.cacheLMScore ?? stats?.cacheBonus ?? 0.0
        let userMargin = signals?.userContextMargin ?? stats?.userContextMargin ?? 0.0
        let fuzzyPen = signals?.fuzzyPenalty ?? candidate.fuzzyPenalty
        let prevProper = signals?.prevEnglishProperNoun ?? ((contextCache.hasPrevEnglishProperNoun && scan.hasEnglish) ? 1.0 : 0.0)
        let clauseScore: Double
        if let override = signals?.clauseConsistency {
            clauseScore = override
        } else if candidate.segments.isEmpty {
            clauseScore = 0.0
        } else if scan.switches == 0 {
            clauseScore = (!scan.hasEnglish && context.appPrior == .chineseHeavy) ? 0.5 : 0.25
        } else if scan.switches >= 3 {
            clauseScore = -0.5 * Double(scan.switches - 2)
        } else if scan.cnSegCount > 0 && scan.shortLowerEnCount > 0 && context.appPrior != .englishHeavy && !contextCache.hasPrevClasses {
            clauseScore = -0.4
        } else {
            clauseScore = 0.2
        }

        out[14] = classScore
        out[15] = cacheScore
        out[16] = userMargin
        out[17] = fuzzyPen
        out[18] = prevProper
        out[19] = clauseScore
    }

    @inline(__always)
    private func fillBaseFeatures(
        into out: UnsafeMutableBufferPointer<Double>,
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        contextCache: ContextCache
    ) -> SegmentScanSummary {
        let latticeMargin = candidate.score - bestLatticeScore
        let segs = candidate.segments
        let stats = candidate.latticeStats
        let usePrecomputedGram = (stats?.hasGramStats == true)

        var cnTransitions = stats?.cnTransitions ?? 0
        var cnUnmatched = stats?.cnUnmatched ?? 0
        var cnBonusSum = stats?.cnBonusSum ?? 0.0

        var cnSegCount = 0
        var singleCharCnCount = 0
        var hasShortTechEn = false
        var shortEnInWorkspaceTier2 = false
        var otherEnCount = 0
        var hasEnglish = false
        var shortLowerEnCount = 0
        var switches = 0
        var trailingCN = ""

        let segCount = segs.count
        for idx in 0..<segCount {
            let seg = segs[idx]
            if idx > 0 && segs[idx - 1].isEnglish != seg.isEnglish {
                switches += 1
            }
            if seg.isEnglish {
                hasEnglish = true
                let rawWasLower = !seg.rawSlice.contains(where: \.isUppercase)
                if rawWasLower && seg.rawSlice.count <= 3 {
                    shortLowerEnCount += 1
                    let lower = seg.text.lowercased()
                    if Self.highConflictShortAcronyms.contains(lower) {
                        hasShortTechEn = true
                        if context.workspaceTier2Tokens.contains(lower) {
                            shortEnInWorkspaceTier2 = true
                        }
                    } else if seg.text.count >= 2 {
                        otherEnCount += 1
                    }
                } else if seg.text.count >= 2 {
                    otherEnCount += 1
                }
                if !usePrecomputedGram {
                    trailingCN = ""
                }
            } else {
                cnSegCount += 1
                if seg.text.count == 1 {
                    singleCharCnCount += 1
                }
                if !usePrecomputedGram, let gramLM {
                    if !trailingCN.isEmpty {
                        cnTransitions += 1
                        let isRear = (idx == segCount - 1)
                        let allowRear = isRear && (
                            seg.text.count >= 2
                                || seg.text == "了" || seg.text == "吧"
                                || seg.text == "吗" || seg.text == "呢" || seg.text == "啊"
                        )
                        let bonus = gramLM.collocationBonus(context: trailingCN, word: seg.text, isRear: allowRear)
                        if bonus <= 0.0 {
                            cnUnmatched += 1
                        } else {
                            cnBonusSum += bonus
                        }
                    }
                    if seg.text.allSatisfy(MixedTextFormatter.isCJK) {
                        let combined = trailingCN + seg.text
                        trailingCN = combined.count <= 4 ? combined : String(combined.suffix(4))
                    } else {
                        var tail: [Character] = []
                        for ch in seg.text.reversed() {
                            if MixedTextFormatter.isCJK(ch) {
                                tail.append(ch)
                                if tail.count >= 4 { break }
                            } else {
                                break
                            }
                        }
                        trailingCN = String(tail.reversed())
                    }
                }
            }
        }

        let cnUnmatchedRatio = cnTransitions > 0 ? Double(cnUnmatched) / Double(cnTransitions) : 0.0
        let cnAvgBonus = cnTransitions > 0 ? (cnBonusSum / Double(cnTransitions)) / 10.0 : 0.0
        let singleCharCnRatio = cnSegCount > 0 ? Double(singleCharCnCount) / Double(cnSegCount) : 0.0

        let sentCounts = Self.windowMatcher.countMatches(in: candidate.text)
        let shortFlag = hasShortTechEn ? 1.0 : 0.0
        let isTechCtx = (
            otherEnCount > 0
                || hasShortTechEn
                || (sentCounts.tech + contextCache.prevTech) >= 2
                || context.appPrior == .englishHeavy
        )
        let techCnTerms = isTechCtx ? Double(min(sentCounts.techDomain, 4)) : 0.0

        out[0] = latticeMargin
        out[1] = cnUnmatchedRatio
        out[2] = cnAvgBonus
        out[3] = shortFlag
        out[4] = shortFlag * Double(min(sentCounts.tech, 2))
        out[5] = shortFlag * Double(min(contextCache.prevTech, 2))
        out[6] = shortFlag * Double(min(sentCounts.prose, 3))
        out[7] = shortFlag * Double(min(contextCache.prevProse, 3))
        out[8] = shortFlag * (otherEnCount > 0 ? 1.0 : 0.0)
        out[9] = shortFlag * (shortEnInWorkspaceTier2 ? 1.0 : 0.0)
        out[10] = shortFlag * (context.appPrior == .englishHeavy ? 1.0 : 0.0)
        out[11] = shortFlag * (context.appPrior == .chineseHeavy ? 1.0 : 0.0)
        out[12] = techCnTerms
        out[13] = singleCharCnRatio

        return SegmentScanSummary(
            hasEnglish: hasEnglish,
            cnSegCount: cnSegCount,
            shortLowerEnCount: shortLowerEnCount,
            switches: switches
        )
    }
}

/// Backward-compatible 14-feature facade delegating directly to `CandidateReranker`.
public final class PostLatticeDisambiguator: Sendable {
    public let weights: DisambiguatorWeights
    private let reranker: CandidateReranker

    public static let highConflictShortAcronyms = CandidateReranker.highConflictShortAcronyms
    public static let featureNames = CandidateReranker.baseFeatureNames

    public init(weights: DisambiguatorWeights = .default, gramLM: RimeGramLM? = nil) {
        self.weights = weights
        self.reranker = CandidateReranker(disambiguatorWeights: weights, gramLM: gramLM)
    }

    public func rerank(
        candidates: [Candidate],
        context: TypingContext,
        limit: Int
    ) -> [Candidate] {
        reranker.rerank(candidates: candidates, context: context, limit: limit)
    }

    public func extractFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext
    ) -> [Double] {
        reranker.extractBaseFeatures(candidate: candidate, bestLatticeScore: bestLatticeScore, context: context)
    }
}
