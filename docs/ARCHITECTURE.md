# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的**纯 Swift、零第三方运行时依赖、单进程全同步**无切换中英混输输入法（默认小鹤双拼）。

核心工程原则：
- **单进程全同步与确定性**：所有按键解码、统计语言模型与可选 Apple Neural Engine（ANE）神经重排都在单进程内同步完成，避免跨进程 IPC 与异步候选跳变，保证纯统计路径微秒级响应、全栈流式击键 `P95 <= 8 ms` 与 `Candidate Monotonicity == 100%`。
- **离线重算、在线极简**：词库清洗与二进制索引编译、`.gram` 词频校准、英文统计模型（`en_lm.bin`）训练、小模型知识蒸馏、CoreML 导出与 8 维/外部双语自动化评测全部在 Python 离线管线完成；输入法日常运行完全不依赖 Python。
- **4 层可插拔、逐级优雅降级**：删除任意可选模型文件（`.gram`、`en_lm.bin` 或 `.mlmodelc`），引擎自动无损回退到下一层；静态词库统一采用零拷贝只读 `lexicon.bin`，个人记忆统一落盘 `user.sqlite`。

---

## 一、一次击键的端到端流水线

单次击键从拦截到候选窗渲染的完整同步数据流：

```text
键盘按键 (rawCode -> ASCII [UInt8])
  │
  ▼ [1. 系统输入法壳层 · MixedInputApp (InputMethodKit + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件，统一普通输入与句内修订（InlineRevisionSession）的候选交互
  │  ├─ CompositionKeyRouter：统一路由选词、翻页、展开网格、Option+数字、Shift 中英切换、标点连按翻转
  │  ├─ SettingsStore：通过不可变快照读取偏好设置，热路径无 UserDefaults 锁开销
  │  └─ ContextProvider：三级降级读取光标前文与前台 App BundleID（IMK → AXUIElement → 会话缓冲）
  │
  ▼ [2. L1 增量混合晶格解码 · MixedLatticeDecoder]
  │  在解码入口获取一次只读 UserMemorySnapshot（整个 decode/rerank 零锁），按 ASCII 字节
  │  在扁平 LatticeNode / LatticeEdge Arena 上增量扩展 DAG（复用前序 dp 状态）：
  │   ├─ ShuangpinScheme：紧凑合法双拼位图与声母掩码，O(1) 判断双拼编码
  │   ├─ MmapLexicon (lexicon.bin) + LexiconStore：零拷贝只读静态词库，配合纯内存用户热词与工作区标识符叠加层
  │   ├─ RimeGramLM：零拷贝 mmap 双数组 Trie 中文统计语言模型（`wanxiang-lts-zh-hans.gram`）
  │   ├─ EnglishStatisticalLM：零拷贝 mmap 开放定址哈希英文统计语言模型（`en_lm.bin` / `MXENLM01`），提供中英双侧 5-gram 字符 MKN OOV 似然比与英文词级 Bigram 转移
  │   ├─ Bridged-EN + CrossLingualClassLM：跨英文段保留衰减中文上下文，并与英文技术类别联合转移
  │   ├─ UserMemory (UserMemorySnapshot)：统一提供个人词频、语境边际、遗忘降权与滑动话题缓存
  │   └─ 惰性 Fuzzy 与无递归前缀交错：高置信精确路径跳过无效模糊扩展（超低频通用英文长尾词放行 SymSpell 1-edit 竞争），前缀候选直接复用已算好的 dp 状态
  │
  ▼ [3. L2A 统一特征精排 · CandidateReranker]
  │  单一 20 维线性精排模型（config/reranker_weights.json），直接消费晶格阶段回传的
  │  语言模型、类别、话题与个人记忆特征，避免重复查表，并缓存前文语境特征。
  │
  ▼ [4. L2B 端侧神经语义重排 · CoreMLNeuralLM (~2 ms on ANE，可选插件)]
  │  按输入长度、L1 置信边际、用户显式 1-shot 保护与上下文条件确定性触发：
  │   ├─ ByteLevelBPETokenizer：基于 ID 表的原地 BPE 分词
  │   └─ CoreML (CPU_AND_NE)：INT8 蒸馏小模型按概率链式法则计算句级对数概率，与 L2A 分数加权融合（保留 `latticeStats` 并硬保护用户遗忘降权）
  │
  ▼ [5. 候选渲染 / 排版输出 / 异步记忆回写]
     ├─ CandidateWindowController：持久化自绘候选窗与滚动网格，直接坐标命中测试
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后智能补空、中英标点语境自适应
     └─ UserMemory 异步写盘：内存立即可见（发布新不可变快照）+ 后台串行 WAL 批量提交至 user.sqlite
                             （主线程 0 磁盘 I/O）+ 可选本地 FrictionLogger
```

---

## 二、核心设计与模块全景

### 1. 离线词库清洗、通用英文扩容与只读二进制资产（`lexicon.bin` & `en_lm.bin`）

- **规则 + `.gram` 驱动的离线清洗与安全英文扩容**（[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)）：
  - 中文侧：丢弃超长不可达编码（`len(sp_code) > 16`）、非 BMP 生僻字、纯数字中文串及结构截断词；保留常用单字、2 字词与万象多字词表，并完整保留技术中英文补充词表与用户热词；
  - 通用英文侧（`--general-en-dict`）：结合 `wordfreq` Top 15 万词频与英文维基句中专名大小写分布（自动恢复约 1.23 万专名/缩写/驼峰拼写，严格排在 `rime-ice` 与 `tech_supplement.txt` 权威大小写之后），仅放行 `len >= 5` 且不与中文双拼码表碰撞的词条（标记 `is_tech = False`，低频长尾 `w < 20` 施加 `-3.0` 先验偏移）；
  - 最终收敛为约 **152 万中文词条与 13.3 万英文/混排词条**（`lexicon.bin` 约 **72 MB**）。
- **只读零拷贝二进制词库**（[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py) & [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)）：
  - 8 字节对齐 Little-Endian 文件（带 CRC32 校验），包含：文件头、双拼合法性位图、中文双数组 Trie 与降序预排词条池、离线预计算的声母 Top 表与奇数长度前缀补全表、英文/混排双数组 Trie 与词条池、离线序列化的 `SymSpell` 1-edit 模糊索引表（通过 `--max-symspell-words 35000` 上限控制索引体量并优先保留全部技术词，避免扩容污染模糊桶或抬升流式延迟），以及去重 UTF-8 字符串池；
  - 每条紧凑词条在编译期固化预校准量化分与词性/领域/易混标志位；运行时通过 `mmap` 零拷贝映射加载，全程无锁、冷启动亚毫秒级。
- **L1 英文统计语言模型 `en_lm.bin`（`MXENLM01`）**（[ml/src/mixed_ml/en_lm/](../ml/src/mixed_ml/en_lm/__init__.py) & [EnglishStatisticalLM.swift](../macos/Sources/MixedCore/Lexicon/EnglishStatisticalLM.swift)）：
  - 64 字节文件头 + 3 张 8 字节对齐开放定址 12B 槽哈希表（SplitMix64 探测，Q8 `Int16` 量化对数概率与回退权重，总计约 **36 MB**，0 哈希冲突）：
    1. `enCharTable`（约 33.8 万项）：15 万词频词表与 60 MB 英文维基/训练语料融合训练的 5-gram 字符 Modified Kneser-Ney 模型；
    2. `spCharTable`（25 万项）：151 万中文词库双拼码训练的 5-gram 字符 MKN 对照模型，与 `enCharTable` 共同输出 `log P_en(w) - log P_sp(w)` 统计似然比；
    3. `wordBigramTable`（20 万 unigram + 66.3 万 bigram）：基于 949 万 token 开源英文维基/WikiText 与 `real_multisource_train.jsonl` 训练的 Kneser-Ney 词级 Bigram 相对增益表（训练流内置逐句 SHA-256 归一化哈希守卫，自动拦截与所有 L0/L1/L2 评测集重叠的文本）。
  - Swift 侧全寄存器零堆分配 5-gram 回退查表，单次 OOV 评分 `< 1 us`，无额外内存复制。

### 2. Swift 运行时与客户端（`macos/`）

- **语言与最低系统**：Swift 5.10 / macOS 14+（Apple Silicon 优化），**零外部 SwiftPM 依赖**（仅链接系统 `sqlite3`、`CoreML`、`AppKit`、`InputMethodKit`、`Carbon`、`SwiftUI`）。
- **构建与部署**：`SwiftPM` 负责 `MixedCore` 库、`MixedCoreTests` 单元测试与 `mixed-bench` 评测 CLI；`XcodeGen` + `xcodebuild` + ad-hoc `codesign` 打包并热部署 `MixedInput.app`（见 [scripts/deploy_app.sh](../scripts/deploy_app.sh)）。

| 目标 / 目录 | 核心文件 | 职责 |
|---|---|---|
| **解码核心** `MixedCore/Decoder` | [MixedLatticeDecoder.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift)、[MixedLatticeDecoder+ArenaExtend.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder+ArenaExtend.swift)、[LatticeArenaCache.swift](../macos/Sources/MixedCore/Decoder/LatticeArenaCache.swift)、[LatticeDecodePass.swift](../macos/Sources/MixedCore/Decoder/LatticeDecodePass.swift)、[LatticeDecodePass+EdgeExpansion.swift](../macos/Sources/MixedCore/Decoder/LatticeDecodePass+EdgeExpansion.swift)、[LatticeDecodePass+FuzzyAndTail.swift](../macos/Sources/MixedCore/Decoder/LatticeDecodePass+FuzzyAndTail.swift)、[LatticeDecodePass+Finalization.swift](../macos/Sources/MixedCore/Decoder/LatticeDecodePass+Finalization.swift)、[LexicalTokenRecognizer.swift](../macos/Sources/MixedCore/Decoder/LexicalTokenRecognizer.swift)、[KeyboardGeometry.swift](../macos/Sources/MixedCore/Decoder/KeyboardGeometry.swift)、[LogLinearLatticeWeights.swift](../macos/Sources/MixedCore/Decoder/LogLinearLatticeWeights.swift) | ASCII 字节增量晶格解码、扁平 Arena 内存布局、滚动哈希去重、29 维统一对数线性特征权重（含 `en_lm.bin` OOV 与 Bigram 特征）、QWERTY 键盘容错、无递归前缀交错、`Bridged-EN` |
| **精排与神经模型** `MixedCore/Decoder` | [CandidateReranker.swift](../macos/Sources/MixedCore/Decoder/CandidateReranker.swift)、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、[CoreMLNeuralLM.swift](../macos/Sources/MixedCore/Decoder/CoreMLNeuralLM.swift) | 统一 20 维线性精排、ByteLevel BPE 分词、CoreML ANE 同步语义打分 |
| **词库与记忆** `MixedCore/Lexicon` | [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)、[RimeGramLM.swift](../macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)、[EnglishStatisticalLM.swift](../macos/Sources/MixedCore/Lexicon/EnglishStatisticalLM.swift)、[UserMemory.swift](../macos/Sources/MixedCore/Lexicon/UserMemory.swift)、[UserMemory+Query.swift](../macos/Sources/MixedCore/Lexicon/UserMemory+Query.swift)、[UserMemory+Persistence.swift](../macos/Sources/MixedCore/Lexicon/UserMemory+Persistence.swift)、[PersonalLexiconSupport.swift](../macos/Sources/MixedCore/Lexicon/PersonalLexiconSupport.swift)、[CrossLingualClassLM.swift](../macos/Sources/MixedCore/Lexicon/CrossLingualClassLM.swift)、[WorkspaceIdentifierClassifier.swift](../macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift)、[LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift) | 零拷贝只读静态词库、中文 `.gram` 语言模型、英文 `en_lm.bin` 统计语言模型、统一 `UserMemory`（`user.sqlite` + 不可变读快照 + 类别索引查询 + 遗忘降权 + 旧库一次性迁移）、跨语种类别表、工作区标识符隔离、纯内存动态热词/工作区叠加层 |
| **配置与引擎状态** `MixedCore/Config` & `Engine` & `Formatter` & `Context` | [SettingsStore.swift](../macos/Sources/MixedCore/Config/SettingsStore.swift)、[ShuangpinScheme.swift](../macos/Sources/MixedCore/Config/ShuangpinScheme.swift)、[HotwordsFileWatcher.swift](../macos/Sources/MixedCore/Config/HotwordsFileWatcher.swift)、[InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift)、[InputMode.swift](../macos/Sources/MixedCore/Engine/InputMode.swift)、[CompositionSession.swift](../macos/Sources/MixedCore/Engine/CompositionSession.swift)、[InlineRevisionSession.swift](../macos/Sources/MixedCore/Engine/InlineRevisionSession.swift)、[CompositionKeyRouter.swift](../macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift)、[MixedTextFormatter.swift](../macos/Sources/MixedCore/Formatter/MixedTextFormatter.swift)、[ClauseLanguageStateMachine.swift](../macos/Sources/MixedCore/Formatter/ClauseLanguageStateMachine.swift)、[ContextProvider.swift](../macos/Sources/MixedCore/Context/ContextProvider.swift)、[WorkspaceHotwordService.swift](../macos/Sources/MixedCore/Context/WorkspaceHotwordService.swift)、[FrictionLogger.swift](../macos/Sources/MixedCore/Context/FrictionLogger.swift) | 偏好快照、双拼方案与热词监控、引擎编排与确定性神经门控（含 1-shot 显式选词保护与遗忘降权保护）、渐进上屏与句内修订、盘古空格与标点状态机、系统上下文与工作区感知、本地翻车日志 |
| **IMK 输入法宿主** `MixedInputApp` | [AppDelegate.swift](../macos/Sources/MixedInputApp/AppDelegate.swift)、[MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift)、[MixedInputController+KeyHandling.swift](../macos/Sources/MixedInputApp/MixedInputController+KeyHandling.swift)、[MixedInputController+InlineRevision.swift](../macos/Sources/MixedInputApp/MixedInputController+InlineRevision.swift)、[CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift)、[ModeIndicatorWindowController.swift](../macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift) | macOS 输入法服务主进程、词库/模型（含 `en_lm.bin`）加载与热重载、IMK 交互状态管理、自绘候选窗、中英切换 HUD |
| **个人词库管理端** `MixedInputManager` | [ManagerApp.swift](../macos/Sources/MixedInputManager/ManagerApp.swift)、[ManagerRootView.swift](../macos/Sources/MixedInputManager/ManagerRootView.swift)、[ManagerRootView+Tabs.swift](../macos/Sources/MixedInputManager/ManagerRootView+Tabs.swift)、[ManagerRootView+Overlays.swift](../macos/Sources/MixedInputManager/ManagerRootView+Overlays.swift)、[PersonalLexiconStore.swift](../macos/Sources/MixedInputManager/PersonalLexiconStore.swift) | 内嵌独立 SwiftUI Helper App：提供个人词频统计、分页检索/删改与自定义热词管理，并通过分布式通知触发输入法热重载 |
| **离线评测 CLI** `MixedBenchCLI` | [main.swift](../macos/Sources/MixedBenchCLI/main.swift)、[BenchShared.swift](../macos/Sources/MixedBenchCLI/BenchShared.swift)、[StaticMode.swift](../macos/Sources/MixedBenchCLI/StaticMode.swift)、[StreamingMode.swift](../macos/Sources/MixedBenchCLI/StreamingMode.swift)、[SessionAndFormattingModes.swift](../macos/Sources/MixedBenchCLI/SessionAndFormattingModes.swift)、[ParagraphMode.swift](../macos/Sources/MixedBenchCLI/ParagraphMode.swift) | 基于 `lexicon.bin` / `.gram` / `en_lm.bin` / `.mlmodelc` 的静态、流式、多轮会话、排版与整段连续 5 模式评测，支持 `--sealed` 静默封箱、KSPC/CER 统计与 29 维晶格特征导出 |

### 3. 配置与词表资源（`config/`，打包进 `.app` Resources）

- [config/shuangpin/xiaohe.json](../config/shuangpin/xiaohe.json)：小鹤双拼声母/韵母/零声母键位映射表。
- [config/lattice_weights.json](../config/lattice_weights.json)、[config/reranker_weights.json](../config/reranker_weights.json)、[config/class_lm.json](../config/class_lm.json)：29 维晶格权重、20 维线性精排权重与跨语种技术类别表。
- [config/en_dicts/tech_supplement.txt](../config/en_dicts/tech_supplement.txt) 与 [config/cn_dicts/tech_cn_supplement.txt](../config/cn_dicts/tech_cn_supplement.txt)：中英技术专名大小写与工程词补丁。
- [config/user_hotwords.example.yaml](../config/user_hotwords.example.yaml)：用户自定义热词模板。

### 4. Python 离线编译、蒸馏与评测工具链（`ml/` + `scripts/`）

常驻工具（词库清洗/编译、评测、日志清洗）均采用**纯 Python 标准库**（零外部依赖）；仅神经模型蒸馏与 CoreML 导出通过 `uv` 临时环境调用 `PyTorch / Transformers / MLX / CoreMLTools`。

| 类别 | 关键脚本 | 作用 |
|---|---|---|
| **词库清洗与二进制编译** | [ml/src/mixed_ml/lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[ml/src/mixed_ml/lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[ml/src/mixed_ml/rime_gram.py](../ml/src/mixed_ml/rime_gram.py)、[scripts/install_macos.sh](../scripts/install_macos.sh) | 合并 `rime-wanxiang` 中文词库、`rime-ice` 单字/英文词表、技术补丁词表与安全过滤后的通用英文词表，编译只读 `lexicon.bin` |
| **英文统计 LM 与词表扩容** | [ml/src/mixed_ml/en_lm/](../ml/src/mixed_ml/en_lm/__init__.py)、[ml/src/mixed_ml/en_lm_trainer.py](../ml/src/mixed_ml/en_lm_trainer.py) | 导出 `wordfreq` + 维基句中真大小写通用英文词表，融合开源英文语料训练中英双侧 5-gram 字符 MKN + 英文词级 Bigram 并打包零拷贝 `en_lm.bin`（带逐句哈希零重叠守卫） |
| **端侧神经模型导出** | [ml/src/mixed_ml/export_coreml_reranker.py](../ml/src/mixed_ml/export_coreml_reranker.py) | 将蒸馏后的小模型导出为静态形状、FP16 防溢出、可选 INT8 量化的 `.mlmodelc` 与配套 BPE 词表 |
| **参数训练与语料采集** | [ml/src/mixed_ml/train_lattice_weights.py](../ml/src/mixed_ml/train_lattice_weights.py)、[ml/src/mixed_ml/train_reranker.py](../ml/src/mixed_ml/train_reranker.py)、[ml/src/mixed_ml/collect_community_corpus.py](../ml/src/mixed_ml/collect_community_corpus.py)、[ml/src/mixed_ml/build_sealed_ood.py](../ml/src/mixed_ml/build_sealed_ood.py)、[ml/src/mixed_ml/build_paragraphs.py](../ml/src/mixed_ml/build_paragraphs.py) | 29 维晶格权重与线性精排权重训练、多源社区混输语料及 L2 封箱盲测集构建 |
| **8 维硬指标与外部双语评测** | [scripts/eval_suite.py](../scripts/eval_suite.py)、[ml/src/mixed_ml/eval_suite/](../ml/src/mixed_ml/eval_suite/__init__.py)、[ml/src/mixed_ml/wild_noisy.py](../ml/src/mixed_ml/wild_noisy.py)、[scripts/eval_external_cs.py](../scripts/eval_external_cs.py)、[ml/src/mixed_ml/external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py) | 统一评测 8 维内部硬标准套件（静态/流式/容错/会话/排版/封箱 OOD/随机种子 Wild-Noisy/整段连续，详见 [EVALUATION_UPGRADE_PLAN.md](EVALUATION_UPGRADE_PLAN.md)）与外部学术混输集（`ChiEngMixBench` + `lfang1`，详见 [EXTERNAL_BENCHMARKS.md](EXTERNAL_BENCHMARKS.md)） |
| **本地纠错日志闭环** | [scripts/export_local_replay.py](../scripts/export_local_replay.py)、[scripts/curate_friction.py](../scripts/curate_friction.py)、[scripts/add_pain_case.py](../scripts/add_pain_case.py) | 清洗本地 `friction_log.jsonl` 生成个人冷启动回放集，或人工脱敏晋升至回归评测集 |

---

## 三、本机运行时数据目录（不入 Git）

安装完成后，所有大体积二进制资产与个人数据均位于系统用户目录：

| 本机路径 | 典型体积 | 说明 |
|---|---:|---|
| `~/Library/Application Support/MixedInput/lexicon.bin` | ~72 MB | 只读零拷贝二进制词库（约 152 万中文词条 + 13.3 万英文/混排词条，SymSpell 限额 3.5 万词） |
| `~/Library/Application Support/MixedInput/user.sqlite` | ~1 MB | 统一动态个人记忆库（词频、语境边际与遗忘表），WAL 后台批量写盘 |
| `~/Library/Application Support/MixedInput/lexicon.sqlite` | ~130 MB | 旧版升级迁移源（不再作为运行期词库；若存在，首次启动时自动一次性迁移历史个人数据至 `user.sqlite`） |
| `~/Library/Application Support/MixedInput/wanxiang-lts-zh-hans.gram` | ~366 MiB | 万象词级 Octagram 中文统计语言模型（可选） |
| `~/Library/Application Support/MixedInput/en_lm.bin` | ~36 MB | 英文统计语言模型（`MXENLM01`：中英 5-gram 字符 MKN + 英文词级 Bigram，可选） |
| `~/Library/Application Support/MixedInput/models/neural_lm.mlmodelc` | ~25 MB | 蒸馏 INT8 CoreML 语义重排模型（可选） |
| `~/Library/Application Support/MixedInput/models/neural_lm_tokenizer.json` | ~430 KB | 配套 ByteLevel BPE 词表（可选） |
| `~/.cache/mixed-input/{en_lm_corpus,external_benchmarks}` | 按需缓存 | 离线训练语料与外部学术评测集本地缓存目录（始终在 Git 之外） |
| `~/.config/mixed-input/hotwords.yaml` | ~4 KB | 用户自定义热词配置（支持热重载） |
| `~/.config/mixed-input/friction_log.jsonl` | 按使用增长 | 可选本地纠错日志（菜单栏开关，默认关闭） |
| `~/.config/mixed-input/personal_replay.jsonl` | 按日志生成 | 纯本地个人冷启动回放评测集 |

---

## 四、可插拔分层与降级边界

整个解码栈分为 4 层，每一层向上叠加能力、向下无损兼容：

1. **L1 词图底座（必需）**：`xiaohe.json` + `lexicon.bin` + `MixedLatticeDecoder` — 无任何外部模型也能完成基本中英混输。
2. **统计 LM 层（可选）**：放置 `wanxiang-lts-zh-hans.gram` 与 `en_lm.bin` — 分别启用零拷贝 `mmap` 中文句法搭配与中英字符/英文词级统计打分，任意文件缺失时自动降级跳过。
3. **跨语种精排与个人记忆层（内置）**：`Bridged-EN` + `CrossLingualClassLM` + `CandidateReranker` + `UserMemory` — 负责短英文消歧、跨英文语境桥接、App 场景倾向与单次纠错即时学习/遗忘。
4. **CoreML ANE 语义层（可选）**：放置 `models/neural_lm.mlmodelc` + `neural_lm_tokenizer.json` — 按确定性门控触发 Apple Neural Engine 同步整句语义重排；移除或传入 `--no-neural-lm` 后自动退回前 3 层。

---

## 五、常用开发与验证命令

```bash
# 1. 运行 Swift + Python 全部单元测试
cd macos && swift test && cd ..
PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v

# 2. 运行 8 维硬指标评测与红线门禁（自动检测 lexicon.bin 与 en_lm.bin）
cd macos && swift build -c release --product mixed-bench && cd ..
PYTHONPATH=ml/src python3 scripts/eval_suite.py --v2-only --no-neural-lm \
  --include-multisource --include-sealed --wild-noisy-seed 42 --include-paragraphs --strict

# 3. 运行外部学术中英混输基准（Stat + CoreML ANE）
PYTHONPATH=ml/src python3 scripts/eval_external_cs.py --engine both

# 4. 导出维基大小写通用英文词表并训练/校验 en_lm.bin
PYTHONPATH=ml/src uv run --with wordfreq python3 -m mixed_ml.en_lm_trainer \
  --export-vocab ml/build/en_expanded_vocab.tsv --vocab-top-n 150000 \
  --rime-en-dict ml/build/rime-ice/en_dicts/en.dict.yaml \
  --rime-en-dict ml/build/rime-ice/en_dicts/en_ext.dict.yaml \
  --en-dict config/en_dicts/tech_supplement.txt \
  --casing-corpus "$HOME/.cache/mixed-input/en_lm_corpus"
PYTHONPATH=ml/src python3 -m mixed_ml.en_lm_trainer \
  --train-en-lm --lexicon-bin "$HOME/Library/Application Support/MixedInput/lexicon.bin" \
  --en-vocab ml/build/en_expanded_vocab.tsv \
  --en-corpus "$HOME/.cache/mixed-input/en_lm_corpus" \
  --train-jsonl ml/data/real_multisource_train.jsonl \
  --output "$HOME/Library/Application Support/MixedInput/en_lm.bin" --verify "$HOME/Library/Application Support/MixedInput/en_lm.bin"

# 5. 刷新本地纠错日志回放集并执行 lexicon.bin 冷启动评测
python3 scripts/export_local_replay.py --eval

# 6. 一键安装/升级（编译 lexicon.bin + XcodeGen + Release 构建 + 安装注册）
bash scripts/install_macos.sh

# 7. 重新编译签名并热部署到 ~/Library/Input Methods/MixedInput.app
bash scripts/deploy_app.sh
```
