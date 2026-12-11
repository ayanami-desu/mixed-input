# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的原生无切换中英混输输入法（默认小鹤双拼），采用 **薄外壳 + XPC 独立引擎进程隔离 + 端侧两阶段神经流式引擎（`NeuralEngine`）+ 轻量词典兜底（`LexiconEngine`）** 架构。

> 历史归档：旧版单进程词图架构（Legacy Lattice，含原词图解码器、万象 `.gram`、`en_lm.bin` 与 20 维 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

核心工程原则：
- **进程隔离与零断联热更新**：`MixedInputApp`（IMK 薄外壳）只负责键盘事件路由、候选窗渲染与上下文采集，不含任何重型模型；所有 CoreML 模型、词库与记忆库全部隔离在独立进程 `MixedInputEngine.xpc` 中（通过 `UserDefaults` `"DisableNeuralEngine"` 开关控制是否禁用神经引擎，XPC `engineKind` 报告 `"neural"` 或 `"lexicon"`）。引擎崩溃自动秒级重连，日常更新引擎/模型通过 [hot_update_engine.sh](../scripts/hot_update_engine.sh) 零断联热替换，不重启外壳、不断联浏览器与 IDE。
- **第一性原理端侧神经解码**：由 Apple Neural Engine（ANE）上的一阶段流式解码器（模型 `decoder.mlmodelc`，~2.5 ms）+ 二阶段语境重打分器（`NeuralRescorer`，模型 `rescorer.mlmodelc`，底模为 `MiniMind2-26M` INT8，`L=64`，~5.7 ms）承担核心中英混输与语境消歧，配合 ~660 行 `LexiconEngine`（内部使用 [LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift)）处理单键声母、拼写纠错、奇数前缀与翻页词库兜底。
- **确定性低延迟**：`O(N log N)` Int64 最小堆 BPE 分词（~0.17 ms）+ 倒序整数 Trie 词组匹配 + 一阶段流式解码器与词典兜底并发执行，全场景 CPU 侧总耗时压至 **~1 ms**，带 32 字前文连续段落打字 P50 **9.8 ms** / P95 **12.1 ms**（单帧 60 Hz 内），流式单调性 **100%**。

---

## 一、一次击键的端到端流水线

```text
键盘按键 (NSEvent / IMKTextInput)
  │
  ▼ [1. 薄外壳进程 · MixedInputApp (IMKServer + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件、维护 CompositionSession、标点连按翻转与上屏回写
  │  ├─ CompositionKeyRouter：统一路由选词、翻页、展开网格、Option+数字、Shift 中英切换
  │  └─ ContextProvider：三级上下文采集（IMK → AXUIElement → 会话缓冲），支持空框识别、
  │                      退格同步、切 App 清空与 15s 空闲过期，杜绝幽灵前文污染
  │
  │  ── NSXPCConnection (EngineXPCClient，崩溃自动重连 + 250 ms 超时直出兜底) ──▶
  │
  ▼ [2. 独立引擎进程 · MixedInputEngine.xpc (EngineRuntime: engineKind "neural" / "lexicon")]
  │  ├─ 一阶段流式解码器 ANE (decoder.mlmodelc, 1×105, ~2.5 ms) ──┐
  │  │    └─ 4-State FSA Beam Decode（按步缓存双拼 Top-K + 倒序整数 Trie 词组加分，.neuralDecoder）
  │  │                                                                        ├─▶ 并发执行，隐藏词典耗时
  │  ├─ LexiconEngine / LexiconFallbackDecoder (~0.2–0.5 ms, .lexicon) ───────┘
  │  │    ├─ MmapLexicon (lexicon.bin, 72 MB Lexicon Binary v1 / MXLEX01 零拷贝只读双拼/英文/SymSpell)
  │  │    ├─ LexiconStore (热词 + 工作区安全词 safe / 易碰撞短词 colliding 不可变快照)
  │  │    └─ UserMemory (user.sqlite WAL 异步落盘 + 不可变内存快照)
  │  │
  │  ├─ 候选融合与全长键耗优先（保证 100% 消费全部输入键，不吞尾键）
  │  │    ├─ 拼写纠错注入（双拼邻键/换位 + 英文 SymSpell）
  │  │    ├─ 个人记忆 / 话题缓存 / englishHeavy 提权注入
  │  │    └─ 奇数前缀与高频全长词典补位
  │  │
  │  └─ 二阶段语境重打分器 NeuralRescorer ANE (rescorer.mlmodelc, 底模 MiniMind2-26M INT8, B=8, L=64, ~5.7 ms)
  │       ├─ ByteLevelBPETokenizer（Int64 双向链表 + 最小堆 O(N log N)，~0.17 ms）
  │       └─ 句级条件对数概率重打分（.neuralRescorer）+ 8 维线性校准 + 硬 CN 防劫持护栏 + 1-shot 记忆护栏
  │
  ▼ [3. 候选渲染 / 排版输出 / 异步记忆回写]
     ├─ CandidateWindowController：7 键单行条 + 可展开等宽滚动网格
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后补空、标点语境自适应
     └─ UserMemory 异步写盘：内存立即可见 + 后台串行 WAL 提交至 user.sqlite
```

---

## 二、运行期本地资产（总计 ~147 MB）

位于 `~/Library/Application Support/MixedInput/`：

| 路径 | 体积 | 用途 |
|---|---:|---|
| `models/neural/decoder.mlmodelc` | ~38 MB | 一阶段流式解码器双拼/混输 ANE 模型 |
| `models/neural/rescorer.mlmodelc` | ~25 MB | 二阶段语境重打分器（`NeuralRescorer`，底模 `MiniMind2-26M` L=64 INT8）ANE 模型 |
| `models/neural/decoder_lexicon.bin` + `decoder_vocab.json` + `calibrator.json` + `rescorer_tokenizer.json` | ~8 MB | 一阶段流式解码器词表/二元词典/校准器与二阶段语境重打分器 BPE 分词器 |
| `lexicon.bin` | ~72 MB | 词库二进制格式 v1（`Lexicon Binary v1`，魔数 `MXLEX01`）零拷贝只读词库（万象中文 + 雾凇单字/英文 + SymSpell 1-edit 索引） |
| `user.sqlite` | ~4 MB | 个人词频、上下文边际、遗忘表与自定义词（WAL 模式） |

用户热词配置位于 `~/.config/mixed-input/hotwords.yaml`，支持文件变更热重载，亦可通过独立管理端 `MixedInputManager` 图形化管理。

---

## 三、工程模块一览

- **macOS Swift 工程**（[macos/Package.swift](../macos/Package.swift) & [macos/project.yml](../macos/project.yml)）：
  - `MixedCore`：核心解码引擎（`NeuralEngine`、`NeuralRescorer`、`ByteLevelBPETokenizer`、`LexiconEngine`、`LexiconFallbackDecoder`；候选来源 `CandidateSource` 为 `.lexicon` / `.neuralDecoder` / `.neuralRescorer`）、零拷贝词库与记忆（`MmapLexicon`、`LexiconStore`、`UserMemory`）、上下文与排版（`ContextProvider`、`WorkspaceHotwordService`、`MixedTextFormatter`、`ClauseLanguageStateMachine`）、XPC 协议与客户端（`EngineXPCProtocol`、`EngineXPCClient`）。
  - `MixedInputApp`：极简 IMK 外壳、候选窗与 HUD。
  - `MixedInputEngine`：独立 XPC 解码服务进程（`EngineRuntime`）。
  - `MixedInputManager`：个人词频统计与热词管理辅助 App。
  - `MixedBenchCLI`（`mixed-bench`）：离线评测 CLI（`static` / `streaming` / `session` / `paragraph` / `formatting` 五模式）。
- **Python 离线管线**（[ml/](../ml/)）：
  - 词库编译与清洗：[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[shuangpin.py](../ml/src/mixed_ml/shuangpin.py)。
  - 自动化评测套件：[eval_suite/](../ml/src/mixed_ml/eval_suite/)、[external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py)、[wild_noisy.py](../ml/src/mixed_ml/wild_noisy.py) 与基准数据集 [ml/data/](../ml/data/)。
- **部署与运维脚本**（[scripts/](../scripts/)）：
  - [install_macos.sh](../scripts/install_macos.sh)：首次环境准备、编译 `lexicon.bin` 与全量安装。
  - [hot_update_engine.sh](../scripts/hot_update_engine.sh)：仅编译并原子热替换 `MixedInputEngine.xpc`（外壳零重启、应用不断联）；加 `--models-only` 可原地重载模型。
  - [deploy_app.sh](../scripts/deploy_app.sh)：仅在改动外壳 UI / XPC 协议时全量重签重装并刷新 IMK 注册。
