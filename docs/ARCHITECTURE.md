# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的原生无切换中英混输输入法（默认小鹤双拼），采用 **薄外壳 + XPC 独立引擎进程隔离 + 端侧两阶段神经流式引擎（`NeuralEngine`）+ 轻量词典兜底（`LexiconEngine`）** 架构。

> 历史归档：旧版单进程词图架构（Legacy Lattice，含原词图解码器、万象 `.gram`、`en_lm.bin` 与 20 维 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

核心工程原则：
- **进程隔离与零断联热更新**：`MixedInputApp`（IMK 薄外壳）只负责键盘事件路由、候选窗渲染与上下文采集，不含任何重型模型；所有 CoreML 模型、词库与记忆库全部隔离在独立进程 `MixedInputEngine.xpc` 中（通过 `UserDefaults` `"DisableNeuralEngine"` 开关控制是否禁用神经引擎，XPC `engineKind` 报告 `"neural"` 或 `"lexicon"`）。引擎崩溃自动秒级重连，日常更新引擎/模型通过 [hot_update_engine.sh](../scripts/hot_update_engine.sh) 零断联热替换，不重启外壳、不断联浏览器与 IDE。
- **第一性原理端侧神经解码**：由 Apple Neural Engine（ANE）上的一阶段流式解码器（`decoder.mlmodelc`，~2.4 ms，经 Clean-Teacher → Noisy-Student KL 邻键抗噪微调，配隔离式 `nEdits ≤ 1` 物理邻键子束）+ 二阶段语境重打分器（`NeuralRescorer`，`rescorer.mlmodelc`，底模为词表裁剪至 81,920 的 `Gemma-3-270M` INT8 + FP16 `LogZHead` CoreML Multi-Function Packed-Trie，按实际 Trie 大小自动路由 `f_48_32` `~3.9 ms` / `f_96_64` `~4.9 ms`）承担核心中英混输、物理邻键纠错仲裁（`7.5 nat` 自动上 1 号位 / `1.5 nat` 放 2–3 号位提示）与语境消歧，配合 `LexiconEngine`（内部使用 [LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift)）处理单键声母、英文拼写纠错、奇数前缀与深度翻页词库兜底。
- **确定性低延迟**：SentencePiece-BPE / Byte-Level BPE 自适应 `O(N log N)` 最小堆分词（~0.02–0.17 ms）+ 倒序整数 Trie 词组匹配 + 一阶段流式解码器与词典兜底并发执行 + 共享前缀 Packed-Trie 单次 ANE 批打分；无启发式早退、全链路 100% 确定性，实测端到端流式延迟 P50 **6.6–7.4 ms** / P95 **9.4–10.7 ms**，连续段落打字 P50 **8.3 ms** / P95 **11.0 ms**（单帧 60 Hz 内），流式单调性与 Preedit 保真度均为 **100%**。

---

## 一、一次击键的端到端流水线

```text
键盘按键 (NSEvent / IMKTextInput)
  │
  ▼ [1. 薄外壳进程 · MixedInputApp (IMKServer + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件、维护 CompositionSession、标点连按翻转与上屏回写
  │  ├─ CompositionKeyRouter：统一路由选词、翻页、展开网格、Option+数字、标点与 Caps Lock 透传
  │  └─ ContextProvider：三级上下文采集（IMK → AXUIElement → 会话缓冲），支持空框识别、
  │                      退格同步、切 App 清空与 15s 空闲过期，杜绝幽灵前文污染
  │
  │  ── NSXPCConnection (EngineXPCClient，崩溃自动重连 + 250 ms 超时直出兜底) ──▶
  │
  ▼ [2. 独立引擎进程 · MixedInputEngine.xpc (EngineRuntime: engineKind "neural" / "lexicon")]
  │  ├─ 一阶段流式解码器 ANE (decoder.mlmodelc, 1×105 INT8, ~2.4 ms) ──┐
  │  │    └─ Beam Search 状态机（按步缓存双拼 Top-K + 倒序整数 Trie 词组加分，.neuralDecoder）
  │  │                                                                        ├─▶ 并发执行，隐藏词典耗时
  │  ├─ LexiconEngine / LexiconFallbackDecoder (~0.2–0.6 ms, .lexicon) ───────┘
  │  │    ├─ MmapLexicon (lexicon.bin, 72 MB Lexicon Binary v1 / MXLEX01 零拷贝只读双拼/英文/SymSpell)
  │  │    ├─ LexiconStore (热词 + 工作区安全词 safe / 易碰撞短词 colliding 不可变快照)
  │  │    └─ UserMemory (user.sqlite WAL 异步落盘 + 不可变内存快照)
  │  │
  │  ├─ 候选清洗、注入与四层排序管线
  │  │    ├─ Layer 1 候选清洗：过滤畸形英文混写、拦截末尾孤立单字母杂交碎词、同类大小写去重
  │  │    ├─ 候选补位注入：拼写纠错（双拼邻键/换位 + 英文 SymSpell）、个人记忆/话题缓存、奇数前缀与高频词典补位
  │  │    ├─ 二阶段语境重打分器 NeuralRescorer ANE (rescorer.mlmodelc, Gemma-3-270M 80K INT8 + FP16 LogZHead)
  │  │    │    ├─ CoreML Multi-Function 共享权重两档分桶：f_48_32 (~3.9 ms) / f_96_64 (~4.9 ms)
  │  │    │    ├─ ByteLevelBPETokenizer（自动识别 SentencePiece-BPE / Byte-Level BPE，O(N log N) 最小堆）
  │  │    │    └─ Packed-Trie 共享前缀单次前向（.neuralRescorer）+ 8 维线性校准 + 硬 CN 防劫持护栏 + 1-shot 记忆护栏
  │  │    ├─ Layer 2 五档确定性分层（用户记忆 > 神经重排 > 精确词典全长词 > 合成长尾 > 残缺/遗忘）
  │  │    └─ Layer 3/4 前缀穿插（3+ 键保留全长与逐段前缀）+ 深度翻页（limit=210，30 页 × 7）
  │
  ▼ [3. 候选渲染 / 排版输出 / 异步记忆回写]
     ├─ CandidateWindowController：7 键单行条 + 可展开等宽滚动网格
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后补空、标点语境自适应
     └─ UserMemory 异步写盘：内存立即可见 + 后台串行 WAL 提交至 user.sqlite
```

---

## 二、运行期本地资产（总计 ~277 MB）

位于 `~/Library/Application Support/MixedInput/`：

| 路径 | 体积 | 用途 |
|---|---:|---|
| `models/neural/decoder.mlmodelc` | ~33 MB | 一阶段流式解码器双拼/混输 INT8 ANE 模型 |
| `models/neural/rescorer.mlmodelc` | ~150 MB | 二阶段语境重打分器（`NeuralRescorer`，`Gemma-3-270M` 80K 裁剪版 INT8 + FP16 `LogZHead` Multi-Function `48:32 / 96:64`）ANE 模型 |
| `models/neural/decoder_lexicon.bin` + `decoder_vocab.json` + `calibrator.json` + `rescorer_tokenizer.json` | ~18 MB | 一阶段解码器词表/二元词典/校准器与二阶段 Gemma-3 80K SentencePiece-BPE 分词器 |
| `lexicon.bin` | ~72 MB | 词库二进制格式 v1（`Lexicon Binary v1`，魔数 `MXLEX01`）零拷贝只读词库（万象中文 + 雾凇单字/英文 + SymSpell 1-edit 索引） |
| `user.sqlite` | ~4 MB | 个人词频、上下文边际、遗忘表与自定义词（WAL 模式） |
| `hotwords.yaml` / `friction_log.jsonl` / `workspace_symbols.txt` | <1 MB | 用户自定义热词（支持热重载与 `MixedInputManager` 图形化管理）、本地摩擦日志与可选外部工作区符号表 |

---

## 三、工程模块一览

- **macOS Swift 工程**（[macos/Package.swift](../macos/Package.swift) & [macos/project.yml](../macos/project.yml)）：
  - `MixedCore`：
    - 核心神经解码引擎（按职责拆分为 5 个文件，单文件均 < 600 行）：
      - [NeuralEngine.swift](../macos/Sources/MixedCore/Engine/NeuralEngine.swift)：模型加载、共享权重 `rebinding`、反馈转发与二进制词典加载
      - [NeuralEngine+Types.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Types.swift)：内部数据结构（`TailScalars`、`ReversedPhraseTrie`、`BeamHyp`、`FsaCandidate`）
      - [NeuralEngine+BeamDecoder.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+BeamDecoder.swift)：一阶段 `decoder.mlmodelc` ANE 前向与 Bigram/词组耦合 Beam Search
      - [NeuralEngine+Ranking.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Ranking.swift)：并发兜底编排、补位注入、二阶段重排融合、五档分层排序与单键重排
      - [NeuralEngine+Sanitization.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Sanitization.swift)：畸形英文大小写/孤立单字母清洗、未知词检测、用户上下文边际与分段辅助
    - 重排器与兜底解码器：[NeuralRescorer.swift](../macos/Sources/MixedCore/Decoder/NeuralRescorer.swift)（Packed-Trie Multi-Function 路由）、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、`LexiconEngine`、[LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift)；候选来源 `CandidateSource` 为 `.lexicon` / `.neuralDecoder` / `.neuralRescorer`。
    - 零拷贝词库与记忆（`MmapLexicon`、`LexiconStore`、`UserMemory`）、上下文与排版（`ContextProvider`、`WorkspaceHotwordService`、`MixedTextFormatter`、`ClauseLanguageStateMachine`）、XPC 协议与客户端（`EngineXPCProtocol`、`EngineXPCClient`）。
  - `MixedInputApp`：极简 IMK 外壳、候选窗与 HUD。
  - `MixedInputEngine`：独立 XPC 解码服务进程（`EngineRuntime`）。
  - `MixedInputManager`：个人词频统计与热词管理辅助 App。
  - `MixedBenchCLI`（`mixed-bench`）：离线评测 CLI（`static` / `streaming` / `session` / `paragraph` / `formatting` 五模式）。
- **Python 离线管线**（[ml/](../ml/)）：
  - 词库编译与清洗：[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[shuangpin.py](../ml/src/mixed_ml/shuangpin.py)。
  - 模型导出工具：[export_decoder_coreml.py](../ml/tools/export_decoder_coreml.py)（一阶段流式解码器 INT8 ANE 导出器）、[export_gemma3_rescorer_coreml.py](../ml/tools/export_gemma3_rescorer_coreml.py)（Gemma-3 Packed-Trie CoreML Multi-Function + `LogZHead` INT8/FP16 导出器）。
  - 自动化评测套件：[eval_suite/](../ml/src/mixed_ml/eval_suite/)、[external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py)、[wild_noisy.py](../ml/src/mixed_ml/wild_noisy.py) 与基准数据集 [ml/data/](../ml/data/)。
- **部署与运维脚本**（[scripts/](../scripts/)）：
  - [install_macos.sh](../scripts/install_macos.sh)：首次环境准备、编译 `lexicon.bin` 与全量安装。
  - [hot_update_engine.sh](../scripts/hot_update_engine.sh)：仅编译并原子热替换 `MixedInputEngine.xpc`（外壳零重启、应用不断联）；加 `--models-only` 可原地重载模型。
  - [deploy_app.sh](../scripts/deploy_app.sh)：仅在改动外壳 UI / XPC 协议时全量重签重装并刷新 IMK 注册。
