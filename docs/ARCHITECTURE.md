# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的**纯 Swift、零第三方运行时依赖、单进程全同步**无切换中英混输输入法（默认小鹤双拼）。

核心工程原则：
- **运行时零外部进程 / 零异步幽灵跳变**：所有按键解码、统计语言模型与 Apple Neural Engine（ANE）神经重排都在单进程内同步完成，保证流式击键 `P95 <= 8 ms`、`Candidate Monotonicity == 100%`。
- **离线重算、在线极简**：词库编译、`.gram` 词频校准、小模型知识蒸馏、CoreML 量化导出与 5 维自动化评测全部在 Python 离线管线完成；输入法日常运行完全不依赖 Python。
- **4 层可插拔、逐级优雅降级**：删掉任意可选模型文件（`.gram` 或 `.mlmodelc`），引擎自动无损回退到下一层，不会启动失败。

---

## 一、一次击键的端到端流水线

单次击键从拦截到候选窗渲染的完整数据流（Apple M1 Pro 实测流式 `P50 ≈ 3.2 ms / P95 ≈ 5.7 ms`）：

```text
键盘按键 (rawCode)
  │
  ▼ [1. 系统输入法壳层 · MixedInputApp (InputMethodKit + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件、管理 preedit/上屏/回改
  │  ├─ CompositionKeyRouter：统一路由选词、翻页、展开网格、Shift 中英切换、标点连按翻转
  │  └─ ContextProvider：三级降级读取光标前文与前台 App BundleID（IMK → AXUIElement → 会话缓冲）
  │
  ▼ [2. L1 混合晶格解码 · MixedLatticeDecoder (<1~3 ms)]
  │  同一串按键同时按「小鹤双拼 + 英文/热词/驼峰/域名/版本号 + 空间模糊容错」构建 DAG 词图，
  │  执行带表面文本去重的 Beam Search（beamWidth = 16）：
  │   ├─ LexiconStore：SQLite3 + 内存热表（约 188 万中文 + 2.4 万英文 + 用户熟词 + 分层工作区热词）
  │   ├─ KeyboardGeometry：QWERTY 邻近键替换、相邻换位与 1-edit 英文纠错
  │   ├─ RimeGramLM (bgw)：纯 Swift mmap 读取 39 MB 词级 Octagram 双数组 Trie
  │   ├─ RimeGramLM (bgc)：纯 Swift mmap 读取 10 MB 字级双字 Trie（仅句内且 bgw 未命中时兜底）
  │   ├─ CrossLingualClassLM：英文技术类别 ↔ 中文动词/介词跨语种搭配
  │   └─ AdaptiveUserMemory：上下文条件边际 + 话题缓存（单次改选即生效，支持遗忘降权）
  │
  ▼ [3. L2A 轻量特征精排 · PostLatticeDisambiguator + NeuralPairwiseReranker (<0.1 ms)]
  │  提取 L1 Top-10 的 20 维结构与上下文特征（晶格分差、中英冲突、App 语言倾向、话题缓存、
  │  用户纠错边际、模糊代价等），经 2 层 MLP + 线性残差网络（config/reranker_weights.json）打分。
  │
  ▼ [4. L2B 端侧神经语义重排 · CoreMLNeuralLM (~2.4 ms on ANE，可选插件)]
  │  触发条件：多词/长句（>=6 键）或带上下文的歧义短句（>=4 键）；流式逐键阶段附带实时帧预算守卫
  │  （L1 耗时 <= 3.8 ms 才执行），避免长串模糊输入拉高 P95。
  │   ├─ ByteLevelBPETokenizer：纯 Swift 零依赖 6,400 词表 BPE 分词（带双层缓存）
  │   └─ CoreML (CPU_AND_NE，零 GPU 唤醒)：25 MB INT8 蒸馏 MiniMind2-Small (B=5, L=32)，
  │      按概率链式法则计算精确条件联合对数概率 sum_logp，与 L2A 分数加权融合重排。
  │
  ▼ [5. 候选渲染 / 排版输出 / 记忆与日志回写]
     ├─ CandidateWindowController：默认 7 候选横排 + ↓/Tab 展开等宽网格，ModeIndicatorWindowController 轻量 HUD
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后智能补空、中英标点语境自适应
     └─ 上屏回写：LexiconStore (user_freq) + AdaptiveUserMemory (user_context_margin) + FrictionLogger（仅本地）
```

---

## 二、仓库模块与技术栈全景

### 1. Swift 运行时与客户端（`macos/`）

- **语言与最低系统**：Swift 5.10 / macOS 14+（Apple Silicon 优化），**零外部 SwiftPM 依赖**（仅链接系统 `sqlite3`、`CoreML`、`AppKit`、`InputMethodKit`、`Carbon`、`SwiftUI`）。
- **构建与部署**：`SwiftPM` 负责 `MixedCore` 库、`MixedCoreTests` 单元测试与 `mixed-bench` 评测 CLI；`XcodeGen` + `xcodebuild` + ad-hoc `codesign` 打包并热部署 `MixedInput.app`（见 [scripts/deploy_app.sh](../scripts/deploy_app.sh)）。

| 目标 / 目录 | 核心文件 | 职责 |
|---|---|---|
| **解码核心** `MixedCore/Decoder` | [MixedLatticeDecoder.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift)、[KeyboardGeometry.swift](../macos/Sources/MixedCore/Decoder/KeyboardGeometry.swift)、[LogLinearLatticeWeights.swift](../macos/Sources/MixedCore/Decoder/LogLinearLatticeWeights.swift) | 联合词图 DAG、小鹤双拼与英文混合切分、模糊容错、Beam 去重与前缀交错 |
| **重排与神经模型** `MixedCore/Decoder` | [PostLatticeDisambiguator.swift](../macos/Sources/MixedCore/Decoder/PostLatticeDisambiguator.swift)、[NeuralPairwiseReranker.swift](../macos/Sources/MixedCore/Decoder/NeuralPairwiseReranker.swift)、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、[CoreMLNeuralLM.swift](../macos/Sources/MixedCore/Decoder/CoreMLNeuralLM.swift) | 20 维特征提取与轻量 MLP 精排、纯 Swift ByteLevel BPE 分词、CoreML ANE 同步语义打分 |
| **词库与语言模型** `MixedCore/Lexicon` | [LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift)、[RimeGramLM.swift](../macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)、[CrossLingualClassLM.swift](../macos/Sources/MixedCore/Lexicon/CrossLingualClassLM.swift)、[AdaptiveUserMemory.swift](../macos/Sources/MixedCore/Lexicon/AdaptiveUserMemory.swift)、[WorkspaceIdentifierClassifier.swift](../macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift) | SQLite3 词库与内存热表、Darts-clone `.gram` 零拷贝 `mmap`、跨语种类别表、自适应记忆、Tier-1/Tier-2 工作区标识符碰撞隔离 |
| **引擎与交互状态** `MixedCore/Engine` & `Formatter` & `Context` | [InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift)、[CompositionSession.swift](../macos/Sources/MixedCore/Engine/CompositionSession.swift)、[CompositionKeyRouter.swift](../macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift)、[MixedTextFormatter.swift](../macos/Sources/MixedCore/Formatter/MixedTextFormatter.swift)、[ContextProvider.swift](../macos/Sources/MixedCore/Context/ContextProvider.swift)、[FrictionLogger.swift](../macos/Sources/MixedCore/Context/FrictionLogger.swift) | 引擎边界协议、渐进式前缀上屏、按键路由、盘古空格与标点状态机、系统上下文读取、本地翻车日志 |
| **IMK 输入法宿主** `MixedInputApp` | [AppDelegate.swift](../macos/Sources/MixedInputApp/AppDelegate.swift)、[MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift)、[CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift)、[ModeIndicatorWindowController.swift](../macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift) | macOS 输入法服务主进程、模型自动探测与热重载、横排/展开网格候选窗、中英切换 HUD |
| **个人词库管理端** `MixedInputManager` | [ManagerApp.swift](../macos/Sources/MixedInputManager/ManagerApp.swift)、[ManagerRootView.swift](../macos/Sources/MixedInputManager/ManagerRootView.swift)、[PersonalLexiconStore.swift](../macos/Sources/MixedInputManager/PersonalLexiconStore.swift) | 内嵌 SwiftUI Helper App：熟词/自定义热词管理、词频清理、通过分布式通知触发输入法热重载 |
| **离线评测 CLI** `MixedBenchCLI` | [main.swift](../macos/Sources/MixedBenchCLI/main.swift)、[EvaluationModes.swift](../macos/Sources/MixedBenchCLI/EvaluationModes.swift) | `static / streaming / session / formatting` 4 模式评测、KSPC 模拟与 20 维特征导出 |

### 2. 配置与词表资源（`config/`，打包进 `.app` Resources）

- [config/shuangpin/xiaohe.json](../config/shuangpin/xiaohe.json)：小鹤双拼声母/韵母/零声母键位映射表。
- [config/lattice_weights.json](../config/lattice_weights.json)、[config/disambiguator_weights.json](../config/disambiguator_weights.json)、[config/reranker_weights.json](../config/reranker_weights.json)、[config/class_lm.json](../config/class_lm.json)：晶格权重、20 维精排参数与跨语种技术类别表。
- [config/en_dicts/tech_supplement.txt](../config/en_dicts/tech_supplement.txt) 与 [config/cn_dicts/tech_cn_supplement.txt](../config/cn_dicts/tech_cn_supplement.txt)：中英技术专名大小写与缺失工程词补丁。
- [config/user_hotwords.example.yaml](../config/user_hotwords.example.yaml)：用户自定义热词模板。

### 3. Python 离线编译、蒸馏与评测工具链（`ml/` + `scripts/`）

常驻工具（词库编译、评测、日志清洗）均采用**纯 Python 标准库**（零外部依赖）；仅神经模型蒸馏与 CoreML 导出通过 `uv` 临时环境调用 `PyTorch / Transformers / MLX / CoreMLTools`。

| 类别 | 关键脚本 | 作用 |
|---|---|---|
| **词库编译与 `.gram` 校准** | [ml/src/mixed_ml/lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[ml/src/mixed_ml/rime_gram.py](../ml/src/mixed_ml/rime_gram.py)、[scripts/install_macos.sh](../scripts/install_macos.sh) | 合并 `rime-ice`（8105 / base / ext / tencent / en）与技术补丁词表，离线读取 `bgw` 校准约 133 万条平权词频，原子替换 `lexicon.sqlite` |
| **端侧神经模型导出** | [ml/src/mixed_ml/export_coreml_reranker.py](../ml/src/mixed_ml/export_coreml_reranker.py) | 将蒸馏后的 25.8M `MiniMind2-Small` 转为静态形状、FP16 防溢出、可选 INT8 权重量化的 `.mlmodelc` 与 `neural_lm_tokenizer.json` |
| **参数训练与语料采集** | [ml/src/mixed_ml/train_lattice_weights.py](../ml/src/mixed_ml/train_lattice_weights.py)、[ml/src/mixed_ml/train_reranker.py](../ml/src/mixed_ml/train_reranker.py)、[ml/src/mixed_ml/collect_community_corpus.py](../ml/src/mixed_ml/collect_community_corpus.py) | 晶格/精排权重训练、多源社区真实混输语料构建（严格划分 train / heldout） |
| **5 维硬指标评测** | [scripts/eval_suite.py](../scripts/eval_suite.py) | 一键跑静态解码、流式按键延迟/稳定性、模糊纠错误伤审计、多轮记忆/遗忘、格式标点确定性 + 6 条红线门禁 |
| **本地纠错日志闭环** | [scripts/export_local_replay.py](../scripts/export_local_replay.py)、[scripts/curate_friction.py](../scripts/curate_friction.py)、[scripts/add_pain_case.py](../scripts/add_pain_case.py) | 清洗本地 `friction_log.jsonl` 生成冷启动回放评测集（剥离 `user_freq` 防虚高），或人工脱敏晋升至 `ml/data/benchmark_real_pain.jsonl` |

---

## 三、本机运行时数据目录（不入 Git）

安装完成后，所有大体积二进制资产与个人数据均位于系统用户目录：

| 本机路径 | 典型体积 | 说明 |
|---|---:|---|
| `~/Library/Application Support/MixedInput/lexicon.sqlite` | ~144 MB | 编译后的词库与个人熟词/上下文边际库 |
| `~/Library/Application Support/MixedInput/zh-hans-t-essay-bgw-compact.gram` | ~39 MB | 词级 Octagram 语言模型（主统计 LM） |
| `~/Library/Application Support/MixedInput/zh-hans-t-essay-bgc-compact.gram` | ~10 MB | 字级双字语言模型（句内兜底 LM） |
| `~/Library/Application Support/MixedInput/models/neural_lm.mlmodelc` | ~25 MB | 蒸馏 INT8 CoreML 语义重排模型（可选） |
| `~/Library/Application Support/MixedInput/models/neural_lm_tokenizer.json` | ~430 KB | 配套 6,400 词表 ByteLevel BPE 词表（可选） |
| `~/.config/mixed-input/hotwords.yaml` | ~4 KB | 用户热词配置（支持热重载） |
| `~/.config/mixed-input/friction_log.jsonl` | 按使用增长 | 可选本地纠错日志（菜单栏开关，默认关闭） |
| `~/.config/mixed-input/personal_replay.jsonl` | 按日志生成 | 纯本地个人冷启动回放评测集 |

---

## 四、可插拔分层与降级边界

整个解码栈分为 4 层，每一层向上叠加能力、向下无损兼容：

1. **L1 词图底座（必需）**：`xiaohe.json` + `lexicon.sqlite` + `MixedLatticeDecoder` — 无任何外部模型也能完成基本中英混输。
2. **统计 LM 层（可选）**：放置 `bgw` / `bgc` `.gram` 文件 — 自动启用零拷贝 `mmap` 句法搭配与字级兜底。
3. **特征精排与个人记忆层（内置）**：`CrossLingualClassLM` + `NeuralPairwiseReranker` + `AdaptiveUserMemory` — 负责短英文消歧、App 场景倾向与单次纠错即时学习。
4. **CoreML ANE 语义层（可选）**：放置 `models/neural_lm.mlmodelc` + `neural_lm_tokenizer.json` — 自动启用 Apple Neural Engine `~2.4 ms` 同步整句语义重排；移除后自动退回前 3 层。

---

## 五、常用开发与验证命令

```bash
# 1. 运行 Swift + Python 全部单元测试
cd macos && swift test && cd ..
PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v

# 2. 运行 5 维硬指标评测与 6 条红线门禁（可选附加本地回放集）
cd macos && swift build -c release --product mixed-bench && cd ..
python3 scripts/eval_suite.py --v2-only --strict \
  --local-replay "$HOME/.config/mixed-input/personal_replay.jsonl"

# 3. 刷新本地纠错日志回放集并对比冷启动 vs 带记忆表现
python3 scripts/export_local_replay.py --eval

# 4. 重新编译签名并热部署到 ~/Library/Input Methods/MixedInput.app
bash scripts/deploy_app.sh
```
