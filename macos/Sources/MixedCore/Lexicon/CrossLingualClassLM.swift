import Foundation

/// Semantic categories for English/tech tokens in mixed Chinese-English input.
/// Used by `CrossLingualClassLM` so context and collocation modeling generalize across
/// unseen or newly added proper nouns (e.g. `Claude`/`Qwen3` -> `.llm`, `SQLite`/`Milvus` -> `.databaseStorage`)
/// without resetting language model state to zero across English tokens.
public enum CrossLingualClass: String, Sendable, Codable, CaseIterable {
    case llm
    case aiConcept
    case programmingLang
    case frameworkUI
    case devOpsInfra
    case databaseStorage
    case genericTechEn
    case genericProseEn
}

/// Serializable configuration backing `CrossLingualClassLM` (maps cleanly to `config/class_lm.json`).
public struct ClassLMConfig: Sendable, Codable, Equatable {
    public let version: Int
    public let tokens: [String: [String]]
    public let genericTechTokens: [String]
    public let cnBeforeClass: [String: [String: Double]]
    public let classBeforeCn: [String: [String: Double]]
    public let classPairWeights: [String: [String: Double]]

    public init(
        version: Int = 1,
        tokens: [String: [String]],
        genericTechTokens: [String],
        cnBeforeClass: [String: [String: Double]],
        classBeforeCn: [String: [String: Double]],
        classPairWeights: [String: [String: Double]]
    ) {
        self.version = version
        self.tokens = tokens
        self.genericTechTokens = genericTechTokens
        self.cnBeforeClass = cnBeforeClass
        self.classBeforeCn = classBeforeCn
        self.classPairWeights = classPairWeights
    }

    public static func load(from url: URL) throws -> ClassLMConfig {
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ClassLMConfig.self, from: data)
    }

    /// Merge external overrides on top of this config (additive for token lists and tables, overriding colliding entries).
    public func merging(overrides: ClassLMConfig) -> ClassLMConfig {
        var mergedTokens = tokens
        for (clsKey, list) in overrides.tokens {
            var existing = mergedTokens[clsKey] ?? []
            let existingLower = Set(existing.map { $0.lowercased() })
            for item in list where !existingLower.contains(item.lowercased()) {
                existing.append(item)
            }
            mergedTokens[clsKey] = existing
        }

        var mergedGeneric = genericTechTokens
        let genericLower = Set(mergedGeneric.map { $0.lowercased() })
        for item in overrides.genericTechTokens where !genericLower.contains(item.lowercased()) {
            mergedGeneric.append(item)
        }

        return ClassLMConfig(
            version: max(version, overrides.version),
            tokens: mergedTokens,
            genericTechTokens: mergedGeneric,
            cnBeforeClass: Self.mergeNestedWeights(cnBeforeClass, overrides.cnBeforeClass),
            classBeforeCn: Self.mergeNestedWeights(classBeforeCn, overrides.classBeforeCn),
            classPairWeights: Self.mergeNestedWeights(classPairWeights, overrides.classPairWeights)
        )
    }

    private static func mergeNestedWeights(
        _ base: [String: [String: Double]],
        _ overrides: [String: [String: Double]]
    ) -> [String: [String: Double]] {
        var out = base
        for (outerKey, innerMap) in overrides {
            var mergedInner = out[outerKey] ?? [:]
            for (innerKey, val) in innerMap {
                mergedInner[innerKey] = val
            }
            out[outerKey] = mergedInner
        }
        return out
    }

    public static let `default` = ClassLMConfig(
        version: 1,
        tokens: [
            CrossLingualClass.llm.rawValue: [
                "Claude", "GPT", "GPT-4o", "GPT-4", "GPT4", "GPT4o", "Gemini",
                "Qwen", "Qwen3", "DeepSeek", "Llama", "OpenAI", "Anthropic",
                "ChatGPT", "Sonnet", "Opus", "Haiku", "Grok", "Mistral", "Copilot", "Cursor",
            ],
            CrossLingualClass.aiConcept.rawValue: [
                "AI", "ML", "LLM", "LoRA", "QLoRA", "RAG", "Agent", "Prompt",
                "Token", "Transformer", "MLX", "PyTorch", "TensorFlow", "vLLM",
                "GGUF", "ONNX", "Ollama", "HuggingFace", "CoreML", "TensorRT",
                "Embedding", "NLP", "JAX",
            ],
            CrossLingualClass.programmingLang.rawValue: [
                "Python", "Swift", "Rust", "Go", "TS", "JS", "TypeScript",
                "JavaScript", "C++", "Java", "SQL", "Bash", "Kotlin", "Shell",
                "Zsh", "Ruby", "PHP", "Objective-C",
            ],
            CrossLingualClass.frameworkUI.rawValue: [
                "UI", "UX", "SwiftUI", "React", "Vue", "Next.js", "Tailwind",
                "FastAPI", "Redux", "Zustand", "Vite", "Bun", "Node.js", "Electron",
                "UIKit", "AppKit", "Django", "Flask", "Svelte", "Vitest", "Jest",
            ],
            CrossLingualClass.devOpsInfra.rawValue: [
                "Docker", "k8s", "Kubernetes", "Git", "GitHub", "CI", "CD",
                "Nginx", "Caddy", "Cloudflare", "Linux", "macOS", "iOS", "SSH",
                "PR", "API", "SDK", "RPC", "gRPC", "HTTP", "HTTPS", "URL",
                "DNS", "TCP", "TLS", "JSON", "YAML", "YML", "TOML", "CLI",
                "IDE", "OS", "VM", "IP", "IO", "JWT", "OAuth", "Grafana",
                "Prometheus", "Terraform", "Ansible", "Traefik", "Colima", "AWS", "GCP",
            ],
            CrossLingualClass.databaseStorage.rawValue: [
                "SQLite", "PostgreSQL", "Redis", "MySQL", "DB", "Kafka",
                "Milvus", "S3", "Cache", "ClickHouse", "DuckDB", "Elasticsearch",
                "Memcached", "RabbitMQ", "pgvector", "Neo4j", "KV",
            ],
        ],
        genericTechTokens: [
            "async", "await", "idempotent", "warmup", "latency", "throughput",
            "middleware", "payload", "throttle", "retry", "backoff", "rollback",
            "refactor", "dependency", "deployment", "mutation", "server", "client",
            "debug", "error", "bug", "fix", "code", "config", "schema", "endpoint",
            "query", "build", "test", "pytest", "conda", "pip", "uv", "pnpm", "npm",
            "deno", "webpack", "eslint", "prettier", "qa", "pm",
        ],
        cnBeforeClass: [
            "最强的": ["llm": 1.1, "aiConcept": 1.2],
            "最强": ["llm": 0.9, "aiConcept": 1.0],
            "大模型": ["llm": 1.1, "aiConcept": 1.0],
            "模型": ["llm": 0.9, "aiConcept": 1.0],
            "微调": ["llm": 0.9, "aiConcept": 1.1],
            "推理": ["llm": 0.9, "aiConcept": 1.1],
            "训练": ["aiConcept": 1.1, "programmingLang": 0.6],
            "量化": ["aiConcept": 1.0, "llm": 0.8],
            "用": ["programmingLang": 0.95, "frameworkUI": 0.8, "devOpsInfra": 0.7, "databaseStorage": 0.7, "llm": 0.6],
            "写": ["programmingLang": 0.9, "frameworkUI": 0.6],
            "使用": ["programmingLang": 0.75, "frameworkUI": 0.75, "devOpsInfra": 0.7, "databaseStorage": 0.7, "llm": 0.7],
            "基于": ["frameworkUI": 0.95, "programmingLang": 0.85, "aiConcept": 0.85, "llm": 0.8],
            "部署到": ["devOpsInfra": 1.25],
            "部署": ["devOpsInfra": 1.0, "aiConcept": 0.7],
            "发布到": ["devOpsInfra": 1.1],
            "迁移到": ["databaseStorage": 1.05, "devOpsInfra": 1.05, "frameworkUI": 0.85],
            "迁到": ["databaseStorage": 1.0, "devOpsInfra": 1.0],
            "接入": ["databaseStorage": 1.1, "llm": 1.0, "devOpsInfra": 0.95],
            "连接": ["databaseStorage": 1.05, "devOpsInfra": 0.8],
            "连到": ["databaseStorage": 1.0, "devOpsInfra": 0.8],
            "写入": ["databaseStorage": 1.05, "devOpsInfra": 0.6],
            "读取": ["databaseStorage": 0.95, "devOpsInfra": 0.6],
            "查询": ["databaseStorage": 1.05],
            "在": ["databaseStorage": 0.65, "devOpsInfra": 0.65, "frameworkUI": 0.55],
            "这个": ["frameworkUI": 0.85, "devOpsInfra": 0.65, "databaseStorage": 0.6, "llm": 0.55],
            "那个": ["frameworkUI": 0.7, "devOpsInfra": 0.55],
            "前端": ["frameworkUI": 1.15, "programmingLang": 0.95],
            "后端": ["programmingLang": 1.05, "databaseStorage": 0.9, "frameworkUI": 0.8],
            "服务端": ["programmingLang": 0.95, "devOpsInfra": 0.9, "databaseStorage": 0.85],
            "客户端": ["frameworkUI": 0.9, "programmingLang": 0.85, "devOpsInfra": 0.75],
            "交互": ["frameworkUI": 1.1],
            "视觉": ["frameworkUI": 1.1],
            "组件": ["frameworkUI": 1.05],
            "接口": ["devOpsInfra": 1.0, "frameworkUI": 0.75],
            "调用": ["devOpsInfra": 0.95, "llm": 0.9, "programmingLang": 0.7],
            "配置": ["devOpsInfra": 0.95, "databaseStorage": 0.85],
            "提交": ["devOpsInfra": 1.05],
            "合并": ["devOpsInfra": 1.0],
            "拉个": ["devOpsInfra": 1.0],
            "提个": ["devOpsInfra": 1.05],
            "排查": ["devOpsInfra": 0.85, "databaseStorage": 0.85, "programmingLang": 0.75],
            "调试": ["programmingLang": 0.85, "devOpsInfra": 0.8, "frameworkUI": 0.75],
            "学": ["programmingLang": 0.95, "frameworkUI": 0.8, "aiConcept": 0.75],
            "在学": ["programmingLang": 1.05, "frameworkUI": 0.85, "aiConcept": 0.8],
            "保住": ["databaseStorage": 0.9],
            "刷新": ["databaseStorage": 0.85, "frameworkUI": 0.8],
        ],
        classBeforeCn: [
            "llm": [
                "模型": 1.0, "能力": 0.95, "提示词": 0.95, "微调": 0.9, "推理": 0.9,
                "对话": 0.75, "代码": 0.7, "已经": 0.55, "最强": 0.85, "生成": 0.8,
            ],
            "aiConcept": [
                "模型": 0.95, "训练": 0.95, "推理": 0.95, "微调": 0.95, "量化": 0.9,
                "显存": 0.85, "算力": 0.85, "能力": 0.8, "加速": 0.8, "效果": 0.7,
                "语料": 0.8, "权重": 0.85,
            ],
            "programmingLang": [
                "代码": 1.05, "脚本": 1.05, "类型": 1.05, "编译": 0.95, "语法": 0.95,
                "报错": 0.85, "并发": 0.9, "高并发": 1.0, "协程": 0.95, "写": 1.1,
                "服务": 0.8, "后端": 0.85, "生态": 0.75, "框架": 0.8, "层": 0.9,
            ],
            "frameworkUI": [
                "组件": 1.15, "页面": 0.95, "渲染": 0.95, "卡顿": 0.95, "样式": 0.9,
                "状态": 0.85, "路由": 0.85, "交互": 0.95, "视觉": 0.85, "前端": 0.9,
                "重构": 0.8, "接口": 0.8, "写": 1.2, "层": 0.9, "设计稿": 1.1, "走查": 1.0,
            ],
            "devOpsInfra": [
                "集群": 1.15, "容器": 1.05, "部署": 1.05, "镜像": 1.05, "流水线": 1.05,
                "配置": 0.85, "端口": 0.85, "域名": 0.85, "证书": 0.85, "网关": 0.9,
                "节点": 0.85, "日志": 0.8, "报错": 0.8, "超时": 0.8, "限流": 0.85,
                "接口": 0.9, "合并": 0.9, "分支": 0.9, "层": 1.2, "跑": 1.1,
                "路由": 1.0, "告警": 1.0, "压测": 1.1, "重跑": 1.0, "堆栈": 1.0,
            ],
            "databaseStorage": [
                "索引": 1.15, "建索引": 1.2, "查询": 1.05, "缓存": 1.05, "连接": 0.85,
                "表结构": 1.05, "持久化": 1.05, "事务": 0.95, "分片": 0.95, "集群": 0.85,
                "迁移": 0.85, "延迟": 0.85, "淘汰": 0.85, "里": 0.9, "层": 1.0, "释放": 1.0,
            ],
            "genericTechEn": [
                "报错": 0.75, "日志": 0.65, "接口": 0.7, "配置": 0.65, "参数": 0.65,
                "性能": 0.65, "延迟": 0.65,
            ],
        ],
        classPairWeights: [
            "llm": ["llm": 1.05, "aiConcept": 1.35, "programmingLang": 0.7, "devOpsInfra": 0.7, "frameworkUI": 0.5, "databaseStorage": 0.55, "genericTechEn": 0.45],
            "aiConcept": ["llm": 1.35, "aiConcept": 1.1, "programmingLang": 0.85, "devOpsInfra": 0.75, "databaseStorage": 0.65, "frameworkUI": 0.45, "genericTechEn": 0.45],
            "programmingLang": ["llm": 0.7, "aiConcept": 0.85, "programmingLang": 1.05, "frameworkUI": 1.2, "devOpsInfra": 0.95, "databaseStorage": 0.95, "genericTechEn": 0.5],
            "frameworkUI": ["llm": 0.5, "aiConcept": 0.45, "programmingLang": 1.2, "frameworkUI": 1.15, "devOpsInfra": 0.8, "databaseStorage": 1.0, "genericTechEn": 0.45],
            "devOpsInfra": ["llm": 0.7, "aiConcept": 0.75, "programmingLang": 0.95, "frameworkUI": 0.8, "devOpsInfra": 1.25, "databaseStorage": 0.95, "genericTechEn": 0.5],
            "databaseStorage": ["llm": 0.55, "aiConcept": 0.65, "programmingLang": 0.95, "frameworkUI": 1.0, "devOpsInfra": 0.95, "databaseStorage": 1.05, "genericTechEn": 0.45],
            "genericTechEn": ["llm": 0.45, "aiConcept": 0.45, "programmingLang": 0.5, "frameworkUI": 0.45, "devOpsInfra": 0.5, "databaseStorage": 0.45, "genericTechEn": 0.35],
        ]
    )
}

/// Zero-latency (<0.05 ms, O(1) dictionary/window lookup) bidirectional cross-lingual
/// class-based language model scoring CN->Class, Class->CN, and Class<->Class coherence.
public final class CrossLingualClassLM: Sendable {
    public static let `default` = CrossLingualClassLM(config: .default)

    public let config: ClassLMConfig
    private let tokenToClass: [String: CrossLingualClass]
    private let genericTechSet: Set<String>
    private let cnBeforeClass: [String: [CrossLingualClass: Double]]
    private let classBeforeCn: [CrossLingualClass: [String: Double]]
    private let classPairWeights: [CrossLingualClass: [CrossLingualClass: Double]]

    private static let trimChars = CharacterSet(charactersIn: " \t\n\r,;:\"'()[]{}?!<>")
    private static let clauseResetPunctuation: Set<Character> = ["。", "！", "？", ".", "!", "?", "\n", ";", "；"]

    public init(config: ClassLMConfig = .default) {
        self.config = config

        var tokMap: [String: CrossLingualClass] = [:]
        for cls in CrossLingualClass.allCases {
            guard let list = config.tokens[cls.rawValue] else { continue }
            for raw in list {
                let key = raw.trimmingCharacters(in: Self.trimChars).lowercased()
                if !key.isEmpty {
                    tokMap[key] = cls
                }
            }
        }
        self.tokenToClass = tokMap
        self.genericTechSet = Set(config.genericTechTokens.map { $0.lowercased() })

        var cnBefore: [String: [CrossLingualClass: Double]] = [:]
        for (cue, map) in config.cnBeforeClass {
            var typed: [CrossLingualClass: Double] = [:]
            for (clsRaw, weight) in map {
                if let cls = CrossLingualClass(rawValue: clsRaw) {
                    typed[cls] = weight
                }
            }
            if !typed.isEmpty {
                cnBefore[cue] = typed
            }
        }
        self.cnBeforeClass = cnBefore

        var classBefore: [CrossLingualClass: [String: Double]] = [:]
        for (clsRaw, map) in config.classBeforeCn {
            if let cls = CrossLingualClass(rawValue: clsRaw) {
                classBefore[cls] = map
            }
        }
        self.classBeforeCn = classBefore

        var pairs: [CrossLingualClass: [CrossLingualClass: Double]] = [:]
        for (lhsRaw, inner) in config.classPairWeights {
            guard let lhs = CrossLingualClass(rawValue: lhsRaw) else { continue }
            var typed: [CrossLingualClass: Double] = [:]
            for (rhsRaw, weight) in inner {
                if let rhs = CrossLingualClass(rawValue: rhsRaw) {
                    typed[rhs] = weight
                }
            }
            if !typed.isEmpty {
                pairs[lhs] = typed
            }
        }
        self.classPairWeights = pairs
    }

    public static func load(from url: URL, mergeWithDefault: Bool = true) throws -> CrossLingualClassLM {
        let loaded = try ClassLMConfig.load(from: url)
        let finalConfig = mergeWithDefault ? ClassLMConfig.default.merging(overrides: loaded) : loaded
        return CrossLingualClassLM(config: finalConfig)
    }

    /// O(1) dictionary + single-pass lexical shape classifier for an English/tech token.
    public func classifyEnglishToken(_ token: String) -> CrossLingualClass {
        guard !token.isEmpty else { return .genericProseEn }
        let utf8 = token.utf8
        @inline(__always) func isFastCleanByte(_ b: UInt8) -> Bool {
            (b >= 65 && b <= 90) || (b >= 97 && b <= 122) || (b >= 48 && b <= 57) || b == 45 || b == 95 || b == 46 || b == 43
        }
        let cleaned: String
        if let first = utf8.first, let last = utf8.last, isFastCleanByte(first) && isFastCleanByte(last) {
            cleaned = token
        } else {
            cleaned = token.trimmingCharacters(in: Self.trimChars)
            guard !cleaned.isEmpty else { return .genericProseEn }
        }
        let lower = cleaned.lowercased()

        if let mapped = tokenToClass[lower] {
            return mapped
        }
        if genericTechSet.contains(lower) {
            return .genericTechEn
        }

        // Fast lexical heuristics for unseen tech identifiers (versions, CamelCase, acronyms, dotted symbols).
        var hasLetter = false
        var hasDigit = false
        var hasTechSep = false
        var hasLower = false
        var hasInternalUpper = false
        var allUpperASCII = true
        var idx = 0

        for scalar in cleaned.unicodeScalars {
            let isUpper = (scalar.value >= 65 && scalar.value <= 90)
            let isLower = (scalar.value >= 97 && scalar.value <= 122)
            let isDigit = (scalar.value >= 48 && scalar.value <= 57)

            if isUpper || isLower {
                hasLetter = true
                if isLower {
                    hasLower = true
                    allUpperASCII = false
                } else if idx > 0 && hasLower {
                    hasInternalUpper = true
                }
            } else if isDigit {
                hasDigit = true
                allUpperASCII = false
            } else if scalar == "." || scalar == "_" || scalar == "-" || scalar == "/" || scalar == "+" {
                hasTechSep = true
                allUpperASCII = false
            } else {
                allUpperASCII = false
            }
            idx += 1
        }

        guard hasLetter else { return .genericProseEn }
        if (hasDigit || hasTechSep) || (cleaned.count >= 2 && allUpperASCII) || (cleaned.count >= 3 && hasInternalUpper) {
            return .genericTechEn
        }
        return .genericProseEn
    }

    /// Semantic coherence weight between two English classes (`0.0` for prose or unrelated pairs).
    public func classCoherence(_ lhs: CrossLingualClass, _ rhs: CrossLingualClass) -> Double {
        guard lhs != .genericProseEn, rhs != .genericProseEn else { return 0.0 }
        return classPairWeights[lhs]?[rhs] ?? 0.0
    }

    /// Extract semantic classes for English/tech tokens found in a short preceding text window.
    public func precedingClasses(in text: String) -> [CrossLingualClass] {
        guard !text.isEmpty else { return [] }
        let window = text.count <= 48 ? text : String(text.suffix(48))
        var result: [CrossLingualClass] = []
        var token = ""

        func flushToken() {
            guard !token.isEmpty else { return }
            let cls = classifyEnglishToken(token)
            if cls != .genericProseEn {
                result.append(cls)
            }
            token.removeAll(keepingCapacity: true)
        }

        for ch in window {
            if Self.isTokenChar(ch) {
                token.append(ch)
            } else {
                flushToken()
            }
        }
        flushToken()
        return result
    }

    /// Compute bidirectional cross-lingual transition and collocation bonus across a candidate's segments:
    /// - CN -> Class (e.g. `最强的 <AI/LLM>`, `用 <LANG> 写`, `部署到 <DEVOPS>`, `接入 <DB>`, `这个 <UI> 组件`)
    /// - Class -> CN (e.g. `<LLM> ... 模型/AI`, `<DEVOPS> 集群/容器/部署`, `<LANG> 代码/脚本/类型`)
    /// - Class <-> Class coherence (`Claude` + `AI`, `Docker` + `k8s`, `FastAPI` + `SQLite`, `React` + `TS`)
    public func crossBoundaryBonus(precedingText: String, segments: [DecodedSegment]) -> Double {
        guard !segments.isEmpty else { return 0.0 }

        let contextSummary = summarizePrecedingContext(precedingText)
        return crossBoundaryBonus(precedingSummary: contextSummary, segments: segments)
    }

    /// Pre-parsed preceding-context summary reusable across all candidates in a single decode/rerank call.
    public struct PrecedingContextSummary: Sendable, Equatable {
        public let trailingCN: String
        public let lastClass: CrossLingualClass?
        public let recentClasses: [CrossLingualClass]
        public var hasTrailingCN: Bool { !trailingCN.isEmpty }
        public var hasClasses: Bool { !recentClasses.isEmpty }

        public static let empty = PrecedingContextSummary(trailingCN: "", lastClass: nil, recentClasses: [])
    }

    /// Parse trailing CJK + English semantic classes from `precedingText` once per decode/rerank pass.
    public func summarizePrecedingContext(_ precedingText: String) -> PrecedingContextSummary {
        guard !precedingText.isEmpty else {
            return .empty
        }
        let window = precedingText.count <= 48 ? precedingText : String(precedingText.suffix(48))

        // Only scan the active clause since the last sentence/clause delimiter.
        let clauseChars: ArraySlice<Character>
        let allChars = Array(window)
        if let resetIdx = allChars.lastIndex(where: { Self.clauseResetPunctuation.contains($0) }) {
            clauseChars = allChars[(resetIdx + 1)...]
        } else {
            clauseChars = allChars[...]
        }

        var classes: [CrossLingualClass] = []
        var cnTail: [Character] = []
        var token = ""

        func flushToken() {
            guard !token.isEmpty else { return }
            let cls = classifyEnglishToken(token)
            if cls != .genericProseEn {
                classes.append(cls)
                if classes.count > 3 {
                    classes.removeFirst(classes.count - 3)
                }
            }
            token.removeAll(keepingCapacity: true)
        }

        for ch in clauseChars {
            if Self.isTokenChar(ch) {
                token.append(ch)
                cnTail.removeAll(keepingCapacity: true)
            } else {
                flushToken()
                if MixedTextFormatter.isCJK(ch) {
                    cnTail.append(ch)
                    if cnTail.count > 4 {
                        cnTail.removeFirst(cnTail.count - 4)
                    }
                }
            }
        }
        flushToken()

        return PrecedingContextSummary(
            trailingCN: String(cnTail),
            lastClass: classes.last,
            recentClasses: classes
        )
    }

    /// Fast-path `crossBoundaryBonus` reusing a precomputed `PrecedingContextSummary`.
    public func crossBoundaryBonus(
        precedingSummary contextSummary: PrecedingContextSummary,
        segments: [DecodedSegment]
    ) -> Double {
        guard !segments.isEmpty else { return 0.0 }
        var trailingCN = contextSummary.trailingCN
        var activePrevClass = contextSummary.lastClass
        var recentClasses = contextSummary.recentClasses
        var cnSegmentsSinceLastClass = contextSummary.hasTrailingCN ? 1 : 0

        var totalBonus = 0.0

        for seg in segments {
            if seg.isEnglish {
                let cls = classifyEnglishToken(seg.text)
                let rawWasLower = !seg.rawSlice.contains(where: \.isUppercase)
                let isHighConflictShort = rawWasLower
                    && seg.rawSlice.count <= 3
                    && CandidateReranker.highConflictShortAcronyms.contains(seg.text.lowercased())

                var segBonus = 0.0

                // 2a. CN -> Class collocation
                if !trailingCN.isEmpty && cls != .genericProseEn {
                    segBonus += bestCNBeforeClassWeight(trailingCN: trailingCN, targetClass: cls)
                }

                // 2b. Class <-> Class coherence (bridges across intervening Chinese words so LM never resets to 0)
                if cls != .genericProseEn && !recentClasses.isEmpty {
                    var bestPair = 0.0
                    for prevCls in recentClasses {
                        let w = classCoherence(prevCls, cls)
                        if w > bestPair {
                            bestPair = w
                        }
                    }
                    if bestPair > 0.0 {
                        let decay: Double = cnSegmentsSinceLastClass <= 1 ? 1.0 : (cnSegmentsSinceLastClass == 2 ? 0.8 : 0.55)
                        segBonus += bestPair * decay
                    }
                }

                // Guardrail: never grant an unmotivated bonus to high-conflict 2-3 char lowercase acronyms.
                if isHighConflictShort && segBonus <= 0.0 {
                    segBonus = 0.0
                }

                totalBonus += segBonus

                if cls != .genericProseEn {
                    activePrevClass = cls
                    recentClasses.append(cls)
                    if recentClasses.count > 3 {
                        recentClasses.removeFirst(recentClasses.count - 3)
                    }
                    cnSegmentsSinceLastClass = 0
                }
                trailingCN.removeAll(keepingCapacity: true)
            } else {
                // 2c. Class -> CN collocation
                if let prevCls = activePrevClass,
                   cnSegmentsSinceLastClass < 3,
                   let cnTable = classBeforeCn[prevCls] {
                    let combined = trailingCN + seg.text
                    let matchWeight = bestClassBeforeCnWeight(in: combined, minCheckStart: trailingCN.count, table: cnTable)
                    if matchWeight > 0.0 {
                        let decay: Double = cnSegmentsSinceLastClass == 0 ? 1.0 : 0.7
                        totalBonus += matchWeight * decay
                    }
                }

                if let lastCh = seg.text.last, Self.clauseResetPunctuation.contains(lastCh) {
                    trailingCN.removeAll(keepingCapacity: true)
                    activePrevClass = nil
                    recentClasses.removeAll(keepingCapacity: true)
                    cnSegmentsSinceLastClass = 0
                } else {
                    let appended = trailingCN + Self.trailingCJK(of: seg.text, maxCount: 4)
                    trailingCN = appended.count <= 4 ? appended : String(appended.suffix(4))
                    cnSegmentsSinceLastClass += 1
                }
            }
        }

        return min(4.5, max(-1.0, totalBonus))
    }

    // MARK: - Fast Window Helpers

    private func bestCNBeforeClassWeight(trailingCN: String, targetClass: CrossLingualClass) -> Double {
        let chars = Array(trailingCN)
        let n = chars.count
        guard n > 0 else { return 0.0 }

        var best = 0.0
        let maxLen = min(4, n)
        for len in stride(from: maxLen, through: 1, by: -1) {
            let cue = String(chars[(n - len)..<n])
            if let classMap = cnBeforeClass[cue] {
                if let w = classMap[targetClass], w > best {
                    best = w
                    break // Longest suffix match wins
                }
                if targetClass == .genericTechEn, let fallback = classMap.values.max() {
                    best = max(best, fallback * 0.4)
                }
            }
        }
        return best
    }

    private func bestClassBeforeCnWeight(
        in text: String,
        minCheckStart: Int,
        table: [String: Double]
    ) -> Double {
        let chars = Array(text)
        let n = chars.count
        guard n > 0 else { return 0.0 }

        var best = 0.0
        for i in 0..<n {
            guard MixedTextFormatter.isCJK(chars[i]) else { continue }
            let maxLen = min(4, n - i)
            var sub = ""
            for len in 1...maxLen {
                let ch = chars[i + len - 1]
                guard MixedTextFormatter.isCJK(ch) else { break }
                sub.append(ch)
                if i + len > minCheckStart, let w = table[sub], w > best {
                    best = w
                }
            }
        }
        return best
    }

    private static func trailingCJK(of text: String, maxCount: Int) -> String {
        guard !text.isEmpty else { return "" }
        var chars: [Character] = []
        chars.reserveCapacity(maxCount)
        for ch in text.reversed() {
            if MixedTextFormatter.isCJK(ch) {
                chars.append(ch)
                if chars.count >= maxCount { break }
            } else {
                break
            }
        }
        return String(chars.reversed())
    }

    @inline(__always)
    private static func isTokenChar(_ ch: Character) -> Bool {
        ch.isASCII && (ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == "." || ch == "+")
    }
}
