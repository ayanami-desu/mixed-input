# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的**纯 Swift、零第三方运行时依赖、单进程全同步**无切换中英混输输入法（默认小鹤双拼）。

核心工程原则：
- **单进程全同步与确定性**：所有按键解码、统计语言模型与可选 Apple Neural Engine（ANE）神经重排都在单进程内同步完成，避免跨进程 IPC 与异步候选跳变，保证纯统计路径微秒级响应、全栈流式击键 `P95 <= 8 ms` 与 `Candidate Monotonicity == 100%`。
- **离线重算、在线极简**：词库清洗与二进制索引编译、`.gram` 词频校准、小模型知识蒸馏、CoreML 导出与 5 维自动化评测全部在 Python 离线管线完成；输入法日常运行完全不依赖 Python。
- **4 层可插拔、逐级优雅降级**：删除任意可选模型文件（`.gram` 或 `.mlmodelc`），引擎自动无损回退到下一层；静态词库统一采用零拷贝只读 `lexicon.bin`，个人记忆统一落盘 `user.sqlite`。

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
  │   ├─ RimeGramLM (bgw / bgc)：零拷贝 mmap 双数组 Trie 统计语言模型，支持词级主模型与字级兜底模型
  │   ├─ Bridged-EN + CrossLingualClassLM：跨英文段保留衰减中文上下文，并与英文技术类别联合转移
  │   ├─ UserMemory (UserMemorySnapshot)：统一提供个人词频、语境边际、遗忘降权与滑动话题缓存
  │   └─ 惰性 Fuzzy 与无递归前缀交错：高置信精确路径跳过无效模糊扩展，前缀候选直接复用已算好的 dp 状态
  │
  ▼ [3. L2A 统一特征精排 · CandidateReranker]
  │  单一 20 维线性精排模型（config/reranker_weights.json），直接消费晶格阶段回传的
  │  语言模型、类别、话题与个人记忆特征，避免重复查表，并缓存前文语境特征。
  │
  ▼ [4. L2B 端侧神经语义重排 · CoreMLNeuralLM (~2 ms on ANE，可选插件)]
  │  按输入长度、L1 置信边际与上下文条件确定性触发：
  │   ├─ ByteLevelBPETokenizer：基于 ID 表的原地 BPE 分词
  │   └─ CoreML (CPU_AND_NE)：INT8 蒸馏小模型按概率链式法则计算句级对数概率，与 L2A 分数加权融合
  │
  ▼ [5. 候选渲染 / 排版输出 / 异步记忆回写]
     ├─ CandidateWindowController：持久化自绘候选窗与滚动网格，直接坐标命中测试
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后智能补空、中英标点语境自适应
     └─ UserMemory 异步写盘：内存立即可见（发布新不可变快照）+ 后台串行 WAL 批量提交至 user.sqlite
                             （主线程 0 磁盘 I/O）+ 可选本地 FrictionLogger
```

---

## 二、核心设计与模块全景

### 1. 离线词库清洗与只读二进制词库 `lexicon.bin`（`ml/` + `MmapLexicon`）

- **规则 + `.gram` 驱动的离线清洗**（[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)）：
  - 丢弃超长不可达编码（`len(sp_code) > 16`）、非 BMP 生僻字、纯数字中文串及结构截断词；
  - 保留常用单字、2 字词与人工维护的现代词表，借助分源阈值与 `bgw` `.gram` 统计支撑过滤百科/长尾噪声，并完整保留技术中英文补充词表与用户热词；
  - 最终收敛为约 152 万中文词条与 2.4 万英文/混排词条（`lexicon.bin` 约 67 MB）。
- **只读零拷贝二进制格式**（[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py) & [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)）：
  - 8 字节对齐 Little-Endian 文件（带 CRC32 校验），包含：文件头、双拼合法性位图、中文双数组 Trie 与降序预排词条池、离线预计算的声母 Top 表与奇数长度前缀补全表、英文/混排双数组 Trie 与词条池、离线序列化的 SymSpell 1-edit 模糊索引表，以及去重 UTF-8 字符串池；
  - 每条紧凑词条在编译期固化预校准量化分与词性/领域/易混标志位；运行时通过 `mmap` 零拷贝映射加载，全程无锁、冷启动亚毫秒级。

### 2. Swift 运行时与客户端（`macos/`）

- **语言与最低系统**：Swift 5.10 / macOS 14+（Apple Silicon 优化），**零外部 SwiftPM 依赖**（仅链接系统 `sqlite3`、`CoreML`、`AppKit`、`InputMethodKit`、`Carbon`、`SwiftUI`）。
- **构建与部署**：`SwiftPM` 负责 `MixedCore` 库、`MixedCoreTests` 单元测试与 `mixed-bench` 评测 CLI；`XcodeGen` + `xcodebuild` + ad-hoc `codesign` 打包并热部署 `MixedInput.app`（见 [scripts/deploy_app.sh](../scripts/deploy_app.sh)）。

| 目标 / 目录 | 核心文件 | 职责 |
|---|---|---|
| **解码核心** `MixedCore/Decoder` | [MixedLatticeDecoder.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift)、[LexicalTokenRecognizer.swift](../macos/Sources/MixedCore/Decoder/LexicalTokenRecognizer.swift)、[KeyboardGeometry.swift](../macos/Sources/MixedCore/Decoder/KeyboardGeometry.swift)、[LogLinearLatticeWeights.swift](../macos/Sources/MixedCore/Decoder/LogLinearLatticeWeights.swift) | ASCII 字节增量晶格解码、扁平 Arena 内存布局、滚动哈希去重、OOV 词法形态识别、QWERTY 键盘容错、无递归前缀交错、`Bridged-EN` |
| **精排与神经模型** `MixedCore/Decoder` | [CandidateReranker.swift](../macos/Sources/MixedCore/Decoder/CandidateReranker.swift)、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、[CoreMLNeuralLM.swift](../macos/Sources/MixedCore/Decoder/CoreMLNeuralLM.swift) | 统一 20 维线性精排、ByteLevel BPE 分词、CoreML ANE 同步语义打分 |
| **词库与记忆** `MixedCore/Lexicon` | [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)、[UserMemory.swift](../macos/Sources/MixedCore/Lexicon/UserMemory.swift)、[PersonalLexiconSupport.swift](../macos/Sources/MixedCore/Lexicon/PersonalLexiconSupport.swift)、[RimeGramLM.swift](../macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)、[CrossLingualClassLM.swift](../macos/Sources/MixedCore/Lexicon/CrossLingualClassLM.swift)、[WorkspaceIdentifierClassifier.swift](../macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift)、[LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift) | 零拷贝只读静态词库、统一 `UserMemory`（`user.sqlite` + 不可变读快照 + 类别索引查询 + 遗忘降权 + 旧库一次性迁移）、`.gram` 语言模型、跨语种类别表、工作区标识符隔离、纯内存动态热词/工作区叠加层 |
| **配置与引擎状态** `MixedCore/Config` & `Engine` & `Formatter` & `Context` | [SettingsStore.swift](../macos/Sources/MixedCore/Config/SettingsStore.swift)、[ShuangpinScheme.swift](../macos/Sources/MixedCore/Config/ShuangpinScheme.swift)、[HotwordsFileWatcher.swift](../macos/Sources/MixedCore/Config/HotwordsFileWatcher.swift)、[InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift)、[InputMode.swift](../macos/Sources/MixedCore/Engine/InputMode.swift)、[CompositionSession.swift](../macos/Sources/MixedCore/Engine/CompositionSession.swift)、[InlineRevisionSession.swift](../macos/Sources/MixedCore/Engine/InlineRevisionSession.swift)、[CompositionKeyRouter.swift](../macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift)、[MixedTextFormatter.swift](../macos/Sources/MixedCore/Formatter/MixedTextFormatter.swift)、[ClauseLanguageStateMachine.swift](../macos/Sources/MixedCore/Formatter/ClauseLanguageStateMachine.swift)、[ContextProvider.swift](../macos/Sources/MixedCore/Context/ContextProvider.swift)、[WorkspaceHotwordService.swift](../macos/Sources/MixedCore/Context/WorkspaceHotwordService.swift)、[FrictionLogger.swift](../macos/Sources/MixedCore/Context/FrictionLogger.swift) | 偏好快照、双拼方案与热词监控、引擎编排与确定性神经门控、渐进上屏与句内修订、盘古空格与标点状态机、系统上下文与工作区感知、本地翻车日志 |
| **IMK 输入法宿主** `MixedInputApp` | [AppDelegate.swift](../macos/Sources/MixedInputApp/AppDelegate.swift)、[MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift)、[CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift)、[ModeIndicatorWindowController.swift](../macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift) | macOS 输入法服务主进程、词库/模型加载与热重载、IMK 交互状态管理、自绘候选窗、中英切换 HUD |
| **个人词库管理端** `MixedInputManager` | [ManagerApp.swift](../macos/Sources/MixedInputManager/ManagerApp.swift)、[ManagerRootView.swift](../macos/Sources/MixedInputManager/ManagerRootView.swift)、[PersonalLexiconStore.swift](../macos/Sources/MixedInputManager/PersonalLexiconStore.swift) | 内嵌独立 SwiftUI Helper App：提供个人词频统计、分页检索/删改与自定义热词管理，并通过分布式通知触发输入法热重载 |
| **离线评测 CLI** `MixedBenchCLI` | [main.swift](../macos/Sources/MixedBenchCLI/main.swift)、[EvaluationModes.swift](../macos/Sources/MixedBenchCLI/EvaluationModes.swift) | 基于 `lexicon.bin` 的静态、流式、多轮会话与排版 4 模式评测，支持 KSPC 模拟与晶格/精排特征导出 |

### 3. 配置与词表资源（`config/`，打包进 `.app` Resources）

- [config/shuangpin/xiaohe.json](../config/shuangpin/xiaohe.json)：小鹤双拼声母/韵母/零声母键位映射表。
- [config/lattice_weights.json](../config/lattice_weights.json)、[config/reranker_weights.json](../config/reranker_weights.json)、[config/class_lm.json](../config/class_lm.json)：晶格权重、20 维线性精排权重与跨语种技术类别表。
- [config/en_dicts/tech_supplement.txt](../config/en_dicts/tech_supplement.txt) 与 [config/cn_dicts/tech_cn_supplement.txt](../config/cn_dicts/tech_cn_supplement.txt)：中英技术专名大小写与工程词补丁。
- [config/user_hotwords.example.yaml](../config/user_hotwords.example.yaml)：用户自定义热词模板。

### 4. Python 离线编译、蒸馏与评测工具链（`ml/` + `scripts/`）

常驻工具（词库清洗/编译、评测、日志清洗）均采用**纯 Python 标准库**（零外部依赖）；仅神经模型蒸馏与 CoreML 导出通过 `uv` 临时环境调用 `PyTorch / Transformers / MLX / CoreMLTools`。

| 类别 | 关键脚本 | 作用 |
|---|---|---|
| **词库清洗与二进制编译** | [ml/src/mixed_ml/lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[ml/src/mixed_ml/lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[ml/src/mixed_ml/rime_gram.py](../ml/src/mixed_ml/rime_gram.py)、[scripts/install_macos.sh](../scripts/install_macos.sh) | 合并 `rime-wanxiang` 中文词库、`rime-ice` 单字/英文词表与技术补丁词表，去调清洗并编译只读 `lexicon.bin` |
| **端侧神经模型导出** | [ml/src/mixed_ml/export_coreml_reranker.py](../ml/src/mixed_ml/export_coreml_reranker.py) | 将蒸馏后的小模型导出为静态形状、FP16 防溢出、可选 INT8 量化的 `.mlmodelc` 与配套 BPE 词表 |
| **参数训练与语料采集** | [ml/src/mixed_ml/train_lattice_weights.py](../ml/src/mixed_ml/train_lattice_weights.py)、[ml/src/mixed_ml/train_reranker.py](../ml/src/mixed_ml/train_reranker.py)、[ml/src/mixed_ml/collect_community_corpus.py](../ml/src/mixed_ml/collect_community_corpus.py) | 晶格权重与线性精排权重训练、多源社区混输语料构建（严格划分 train / heldout） |
| **5 维硬指标评测** | [scripts/eval_suite.py](../scripts/eval_suite.py) | 统一评测静态解码、流式延迟/稳定性、模糊纠错误伤、多轮记忆/遗忘与排版标点，并强制红线门禁 |
| **本地纠错日志闭环** | [scripts/export_local_replay.py](../scripts/export_local_replay.py)、[scripts/curate_friction.py](../scripts/curate_friction.py)、[scripts/add_pain_case.py](../scripts/add_pain_case.py) | 清洗本地 `friction_log.jsonl` 生成个人冷启动回放集，或人工脱敏晋升至回归评测集 |

---

## 三、本机运行时数据目录（不入 Git）

安装完成后，所有大体积二进制资产与个人数据均位于系统用户目录：

| 本机路径 | 典型体积 | 说明 |
|---|---:|---|
| `~/Library/Application Support/MixedInput/lexicon.bin` | ~67 MB | 只读零拷贝二进制词库（约 152 万中文词条 + 2.4 万英文/混排词条） |
| `~/Library/Application Support/MixedInput/user.sqlite` | ~1 MB | 统一动态个人记忆库（词频、语境边际与遗忘表），WAL 后台批量写盘 |
| `~/Library/Application Support/MixedInput/lexicon.sqlite` | ~130 MB | 旧版升级迁移源（不再作为运行期词库；若存在，首次启动时自动一次性迁移历史个人数据至 `user.sqlite`） |
| `~/Library/Application Support/MixedInput/wanxiang-lts-zh-hans.gram` | ~366 MiB | 万象词级 Octagram 语言模型（主统计 LM） |
| `~/Library/Application Support/MixedInput/zh-hans-t-essay-bgc-compact.gram` | ~10 MB | 字级双字语言模型（可选，句内兜底 LM） |
| `~/Library/Application Support/MixedInput/models/neural_lm.mlmodelc` | ~25 MB | 蒸馏 INT8 CoreML 语义重排模型（可选） |
| `~/Library/Application Support/MixedInput/models/neural_lm_tokenizer.json` | ~430 KB | 配套 ByteLevel BPE 词表（可选） |
| `~/.config/mixed-input/hotwords.yaml` | ~4 KB | 用户自定义热词配置（支持热重载） |
| `~/.config/mixed-input/friction_log.jsonl` | 按使用增长 | 可选本地纠错日志（菜单栏开关，默认关闭） |
| `~/.config/mixed-input/personal_replay.jsonl` | 按日志生成 | 纯本地个人冷启动回放评测集 |

---

## 四、可插拔分层与降级边界

整个解码栈分为 4 层，每一层向上叠加能力、向下无损兼容：

1. **L1 词图底座（必需）**：`xiaohe.json` + `lexicon.bin` + `MixedLatticeDecoder` — 无任何外部模型也能完成基本中英混输。
2. **统计 LM 层（可选）**：放置 `bgw` / `bgc` `.gram` 文件 — 自动启用零拷贝 `mmap` 句法搭配与字级兜底。
3. **跨语种精排与个人记忆层（内置）**：`Bridged-EN` + `CrossLingualClassLM` + `CandidateReranker` + `UserMemory` — 负责短英文消歧、跨英文语境桥接、App 场景倾向与单次纠错即时学习/遗忘。
4. **CoreML ANE 语义层（可选）**：放置 `models/neural_lm.mlmodelc` + `neural_lm_tokenizer.json` — 按确定性门控触发 Apple Neural Engine 同步整句语义重排；移除或传入 `--no-neural-lm` 后自动退回前 3 层。

---

## 五、常用开发与验证命令

```bash
# 1. 运行 Swift + Python 全部单元测试
cd macos && swift test && cd ..
PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v

# 2. 运行 5 维硬指标评测与红线门禁（自动检测 lexicon.bin）
cd macos && swift build -c release --product mixed-bench && cd ..
python3 scripts/eval_suite.py --v2-only --strict \
  --local-replay "$HOME/.config/mixed-input/personal_replay.jsonl"

# 3. 单独验证纯统计 lexicon.bin 延迟门禁（P50 <= 0.10 ms, P95 <= 0.25 ms）
python3 scripts/eval_suite.py --v2-only --no-neural-lm --strict \
  --lexicon-bin "$HOME/Library/Application Support/MixedInput/lexicon.bin"

# 4. 刷新本地纠错日志回放集并执行 lexicon.bin 冷启动评测
python3 scripts/export_local_replay.py --eval

# 5. 一键安装/升级（编译 lexicon.bin + XcodeGen + Release 构建 + 安装注册）
bash scripts/install_macos.sh

# 6. 重新编译签名并热部署到 ~/Library/Input Methods/MixedInput.app
bash scripts/deploy_app.sh
```
