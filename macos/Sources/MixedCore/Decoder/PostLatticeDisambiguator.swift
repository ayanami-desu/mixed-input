import Foundation

/// Lightweight (<2 KB weights, <0.05 ms inference) post-lattice candidate reranker (Route 2).
///
/// Unlike left-to-right Viterbi decoding (which cannot see right-hand sentence context when scoring
/// an early short token like `TS` in `TS 类型报错了` or `UI` in `这个 UI 组件太卡了`), this scorer
/// inspects each decoded candidate as a whole using 14 interpretable bidirectional features:
/// - Lattice score margin
/// - `RimeGramLM` Chinese collocation quality across the full candidate
/// - Full-sentence & preceding-context tech/prose cues
/// - Route 1 Tier-2 workspace signal (`context.workspaceTier2Tokens`)
/// - App prior (`englishHeavy` / `chineseHeavy`)
/// - Tech-domain Chinese terminology consistency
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

public final class PostLatticeDisambiguator: Sendable {
    public let weights: DisambiguatorWeights
    private let gramLM: RimeGramLM?

    public static let highConflictShortAcronyms: Set<String> = [
        "ui", "ts", "go", "ai", "js", "os", "pr",
        "db", "ml", "pm", "ux", "ci", "cd", "qa",
        "kv", "vm", "io", "ip", "id", "api", "sdk",
    ]

    /// Software-engineering / product-development terms (2–4 chars) indexed in a Set for O(1) window lookup.
    private static let techContextSet: Set<String> = [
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

    /// Everyday conversational / non-tech terms (2–3 chars) that suppress short-code English readings.
    private static let proseContextSet: Set<String> = [
        "你觉得", "我觉得", "我们对", "他说", "她说", "老师", "同学", "朋友", "家人",
        "吃饭", "睡觉", "天气", "周末", "电影", "科幻", "旅游", "出国", "生病",
        "医院", "孩子", "放学", "决定", "约定", "会议", "同意", "商量", "打算",
        "心情", "感觉", "出发", "同时", "同事", "共识", "热水", "甜食", "受不了",
        "交通", "顺畅", "真的吗", "一整天", "图书馆", "下雨", "大雨", "地铁", "上班",
        "下班", "回家", "买菜", "做饭", "散步", "锻炼", "唱歌", "跳舞", "开心",
        "难过", "高兴", "漂亮", "好吃", "好玩", "好看", "听懂", "说话", "故事",
    ]

    /// Engineering-domain Chinese terms that often lose unigram ties to everyday homophones.
    private static let techDomainChineseSet: Set<String> = [
        "编译", "依赖", "复用", "响应", "对齐", "网关", "接入", "语义",
        "协程", "冗余", "语料", "语法", "组件", "索引", "推理", "限流",
        "召回", "迁到", "堆栈", "排期", "微调", "灰度", "放量", "压测",
        "微服务", "授予", "视觉稿", "耗时", "路由", "表结构", "持久化",
        "移除", "入站", "出站", "对端", "流控", "运维", "延时", "重试",
        "私钥", "合入", "带宽", "并发", "触发", "重载", "子代理", "灰测",
        "隧道池", "选字", "阈值", "包络", "版本号", "超时", "示例", "网卡", "不计费",
        "告警", "设计稿", "走查", "重跑", "重算",
    ]

    public static let featureNames: [String] = [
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

    public init(weights: DisambiguatorWeights = .default, gramLM: RimeGramLM? = nil) {
        self.weights = weights
        self.gramLM = gramLM
    }

    /// Rerank lattice candidates using full-sentence bidirectional features (<0.15ms per query).
    public func rerank(
        candidates: [Candidate],
        context: TypingContext,
        limit: Int
    ) -> [Candidate] {
        guard candidates.count > 1 else { return Array(candidates.prefix(limit)) }
        let bestLattice = candidates.first?.score ?? 0.0
        let w = weights.weights

        // Precompute preceding-context counts ONCE per rerank call (not once per candidate)
        let prevWindow = String(context.precedingText.suffix(36))
        let prevCounts = Self.countWindowMatches(in: prevWindow)
        let prevEnTech = MixedLatticeDecoder.hasPrecedingTechEnglishToken(prevWindow) ? 1 : 0
        let totalPrevTech = prevCounts.tech + prevEnTech

        var scored: [(candidate: Candidate, score: Double)] = []
        scored.reserveCapacity(candidates.count)

        for cand in candidates {
            let feats = extractFeatures(
                candidate: cand,
                bestLatticeScore: bestLattice,
                context: context,
                precomputedPrevTech: totalPrevTech,
                precomputedPrevProse: prevCounts.prose
            )
            var total = 0.0
            for i in 0..<min(feats.count, w.count) {
                total += feats[i] * w[i]
            }
            let updated = Candidate(
                text: cand.text,
                rawCode: cand.rawCode,
                score: total,
                source: .disambiguator,
                segments: cand.segments,
                consumedCodeLength: cand.consumedCodeLength,
                fuzzyPenalty: cand.fuzzyPenalty
            )
            scored.append((updated, total))
        }

        scored.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.candidate.text < $1.candidate.text
        }
        return scored.prefix(limit).map(\.candidate)
    }

    /// Extract the 14-dimensional feature vector for a single candidate (also exported by `mixed-bench --dump-features`).
    public func extractFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext
    ) -> [Double] {
        let prevWindow = String(context.precedingText.suffix(36))
        let prevCounts = Self.countWindowMatches(in: prevWindow)
        let prevEnTech = MixedLatticeDecoder.hasPrecedingTechEnglishToken(prevWindow) ? 1 : 0
        return extractFeatures(
            candidate: candidate,
            bestLatticeScore: bestLatticeScore,
            context: context,
            precomputedPrevTech: prevCounts.tech + prevEnTech,
            precomputedPrevProse: prevCounts.prose
        )
    }

    private func extractFeatures(
        candidate: Candidate,
        bestLatticeScore: Double,
        context: TypingContext,
        precomputedPrevTech: Int,
        precomputedPrevProse: Int
    ) -> [Double] {
        let latticeMargin = candidate.score - bestLatticeScore

        // 1. Chinese transition quality via `RimeGramLM`
        var cnTransitions = 0
        var cnUnmatched = 0
        var cnBonusSum = 0.0
        var cnSegCount = 0
        var singleCharCnCount = 0
        var trailingCN = ""

        var hasShortTechEn = false
        var shortEnInWorkspaceTier2 = false
        var otherEnCount = 0

        for (idx, seg) in candidate.segments.enumerated() {
            if seg.isEnglish {
                let lower = seg.text.lowercased()
                let rawWasLower = !seg.rawSlice.contains(where: \.isUppercase)
                if rawWasLower && seg.rawSlice.count <= 3 && Self.highConflictShortAcronyms.contains(lower) {
                    hasShortTechEn = true
                    if context.workspaceTier2Tokens.contains(lower) {
                        shortEnInWorkspaceTier2 = true
                    }
                } else if seg.text.count >= 2 {
                    otherEnCount += 1
                }
                trailingCN = ""
            } else {
                cnSegCount += 1
                if seg.text.count == 1 {
                    singleCharCnCount += 1
                }
                if let gramLM, !trailingCN.isEmpty {
                    cnTransitions += 1
                    let isRear = (idx == candidate.segments.count - 1)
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

        let cnUnmatchedRatio = cnTransitions > 0 ? Double(cnUnmatched) / Double(cnTransitions) : 0.0
        let cnAvgBonus = cnTransitions > 0 ? (cnBonusSum / Double(cnTransitions)) / 10.0 : 0.0
        let singleCharCnRatio = cnSegCount > 0 ? Double(singleCharCnCount) / Double(cnSegCount) : 0.0

        // 2. Fast O(len) bidirectional full-sentence & preceding context cues (2..4 char window Set lookups)
        let sentCounts = Self.countWindowMatches(in: candidate.text)
        let sentTech = sentCounts.tech
        let prevTech = precomputedPrevTech
        let sentProse = sentCounts.prose
        let prevProse = precomputedPrevProse

        let shortFlag = hasShortTechEn ? 1.0 : 0.0
        let isTechCtx = (otherEnCount > 0 || hasShortTechEn || (sentTech + prevTech) >= 2 || context.appPrior == .englishHeavy)
        let techCnTerms = isTechCtx ? Double(min(sentCounts.techDomain, 4)) : 0.0

        return [
            latticeMargin,                                          // f0
            cnUnmatchedRatio,                                       // f1
            cnAvgBonus,                                             // f2
            shortFlag,                                              // f3
            shortFlag * Double(min(sentTech, 2)),                   // f4 (bounded to prevent hijacking 3-char CN words like `提示词`)
            shortFlag * Double(min(prevTech, 2)),                   // f5
            shortFlag * Double(min(sentProse, 3)),                  // f6
            shortFlag * Double(min(prevProse, 3)),                  // f7
            shortFlag * (otherEnCount > 0 ? 1.0 : 0.0),             // f8
            shortFlag * (shortEnInWorkspaceTier2 ? 1.0 : 0.0),      // f9
            shortFlag * (context.appPrior == .englishHeavy ? 1.0 : 0.0), // f10
            shortFlag * (context.appPrior == .chineseHeavy ? 1.0 : 0.0), // f11
            techCnTerms,                                            // f12
            singleCharCnRatio,                                      // f13
        ]
    }

    /// O(n) single-pass 2..4 character substring lookup against pre-hashed term Sets (replaces O(196 * n) scans).
    private static func countWindowMatches(in text: String) -> (tech: Int, prose: Int, techDomain: Int) {
        guard text.count >= 2 else { return (0, 0, 0) }
        let chars = Array(text)
        let n = chars.count
        var seenTech: Set<String> = []
        var seenProse: Set<String> = []
        var seenDomain: Set<String> = []

        for i in 0..<(n - 1) {
            guard MixedTextFormatter.isCJK(chars[i]) else { continue }
            let maxLen = min(4, n - i)
            var sub = String(chars[i])
            for len in 2...maxLen {
                let nextCh = chars[i + len - 1]
                guard MixedTextFormatter.isCJK(nextCh) else { break }
                sub.append(nextCh)
                if techContextSet.contains(sub) { seenTech.insert(sub) }
                if proseContextSet.contains(sub) { seenProse.insert(sub) }
                if techDomainChineseSet.contains(sub) { seenDomain.insert(sub) }
            }
        }
        return (seenTech.count, seenProse.count, seenDomain.count)
    }
}
