# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的原生无切换中英混输输入法（默认小鹤双拼），采用 **薄外壳 + Echo-First 异步 XPC 独立引擎隔离 + 端侧两阶段神经流式引擎（`NeuralEngine`）+ 轻量词典兜底（`LexiconEngine`）** 架构。

> 历史归档：旧版单进程词图架构（Legacy Lattice，含原词图解码器、万象 `.gram`、`en_lm.bin` 与 20 维 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

核心工程原则：
- **进程隔离、版本化恢复与零断联热更新**：`MixedInputApp`（IMK 薄外壳）只负责键盘事件路由、7 槽位复用候选条渲染与上下文采集，不含任何重型模型；所有 CoreML 模型、词库、状态机与记忆库全部隔离在独立进程 `MixedInputEngine.xpc` 中（`_ProcessType=Interactive` + `TASK_FOREGROUND_APPLICATION` 交互优先级，通过 `UserDefaults` `"DisableNeuralEngine"` 开关控制是否禁用神经引擎，XPC `engineKind` 报告 `"neural"` 或 `"lexicon"`）。XPC 协议采用 `RequestIdentity`（`sessionID / generation / sequence`）防乱序与超时自动递增代数重置；日常更新引擎/模型通过 [hot_update_engine.sh](../scripts/hot_update_engine.sh) 零断联热替换，支持 `--models-only` 同步重载校验（通过 `mixed-engine-control` 断言 `engineKind == "neural" && isReady`）与 `--models-staging` 版本化目录原子 symlink 切换及失败自动回滚。
- **自适应 Echo-First 异步候选管线**：普通按键结合按长度桶统计的 EWMA 自适应同步等待预算（快桶保留 4 ms 同步命中，慢桶热身后 0 ms 立即回显预编辑文本并保留当前候选窗），重型神经候选计算在协作式可取消后台队列异步完成并通过 `awaitCandidates` 回传渲染；选词、上屏、翻页等命令通过有序同步屏障严格保证一致性（I1–I9 不变量），配合版本化回删前缀缓存（`EngineCacheVersion`）与 BPE 前文缓存大幅降低连续编辑开销。
- **第一性原理端侧神经解码**：由 Apple Neural Engine（ANE）上的一阶段流式解码器（`decoder.mlmodelc`，~2.4 ms，经 Clean-Teacher → Noisy-Student KL 邻键抗噪微调，配可开关 `enableSubEditBeam` 的 `nEdits ≤ 1` 物理邻键子束）+ 二阶段语境重打分器（`NeuralRescorer`，`rescorer.mlmodelc`，底模为词表裁剪至 81,920 的 `Gemma-3-270M` INT8 + FP16 `LogZHead` CoreML Multi-Function 单遍 Packed-Trie，支持 4 档分桶 `f_48_32 / f_64_40 / f_80_48 / default(96:64)`，并带保守高置信早退闸门）承担核心中英混输、物理邻键纠错仲裁与语境消歧，配合 `LexiconEngine`（[LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift)）处理单键声母、英文拼写纠错、奇数前缀与深度翻页词库兜底。
- **模块化排序与独立大小写恢复**：候选融合、语言意图估计、特征提取、安全护栏与英文大小写恢复全部解耦为独立纯函数模块（`CandidateMerger`、`LanguageIntentClassifier`、`CandidateFeatures`、`SafetyPolicy`、`CanonicalCasingResolver`），并配 `ModelAssetManifest` 资产校验、`DecodeTrace` 8 阶段追踪与 `InteractionSignposts` 端到端埋点。

---

## 一、一次击键的端到端流水线

```text
键盘按键 (NSEvent / IMKTextInput)
  │
  ▼ [1. 薄外壳进程 · MixedInputApp (IMKServer + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件、维护 RequestIdentity (generation/sequence)、
  │  │                        超时递增代数重置、弱引用 client 异步刷新候选窗
  │  ├─ ContextProvider：三级上下文采集（IMK → AXUIElement → 会话缓冲），支持空框识别、
  │  │                   退格同步、切 App 清空与 15s 空闲过期，杜绝幽灵前文污染
  │  └─ CandidateWindowController：预热常驻 7 键单行视图池 + 缓存测宽 + 可展开等宽网格
  │
  │  ── NSXPCConnection v4 (EngineXPCClient，Echo-First + awaitCandidates + 故障自动恢复) ──▶
  │
  ▼ [2. 独立引擎进程 · MixedInputEngine.xpc (EngineRuntime + InputSessionHost)]
  │  ├─ InputSessionHost：版本化会话状态机、Echo-First 快速白名单、协作式取消异步解码、
  │  │                    版本化回删前缀缓存 (EngineCacheVersion)、选词/上屏同步屏障
  │  ├─ 一阶段流式解码器 ANE (decoder.mlmodelc, 1×105 INT8, ~2.4 ms) ──┐
  │  │    └─ Beam Search 状态机（按步缓存双拼 Top-K + 倒序整数 Trie 词组加分）  ├─▶ 并发执行，隐藏词典耗时
  │  ├─ LexiconEngine / LexiconFallbackDecoder (~0.2–0.6 ms, .lexicon) ───────┘
  │  │    ├─ MmapLexicon (lexicon.bin, 72 MB MXLEX01 零拷贝只读双拼/英文/SymSpell)
  │  │    ├─ LexiconStore (热词 + 工作区安全词 safe / 易碰撞短词 colliding 不可变快照)
  │  │    └─ UserMemory (user.sqlite WAL 异步落盘 + 不可变内存快照)
  │  │
  │  ├─ 模块化候选融合与排序管线 (Candidates/ + Ranking/)
  │  │    ├─ Sanitization + CanonicalCasingResolver：畸形混写清洗、5 级英文标准大小写恢复与 Pangu 空格归一去重
  │  │    ├─ CandidateMerger + LanguageIntentClassifier：多源融合、单字同音多样性上限 (<=2)、1 槽异脚本英文保护、
  │  │    │                                              基于 P(EN|context,app,history) 的预算保护与 1-edit 槽位编排
  │  │    ├─ 二阶段语境重打分器 NeuralRescorer ANE (rescorer.mlmodelc, Gemma-3-270M 80K INT8)
  │  │    │    ├─ 4 档共享权重分桶：f_48_32 / f_64_40 / f_80_48 / default(96:64) + 高置信早退闸门
  │  │    │    ├─ ByteLevelBPETokenizer（前文 BPE 16-entry MRU 缓存 + 4096 词表缓存）
  │  │    │    └─ 单遍 Packed-Trie 构图与共享前缀单次前向
  │  │    ├─ CandidateFeatures + CandidateRanker：显式特征提取、严格 v2 CalibratorConfig (8 基础 + 8 扩展权重)、
  │  │    │                                       上下文感知 englishHeavy 门控与运行时特征导出 (decodeWithFeatures)
  │  │    ├─ SafetyPolicy：硬 CN 防劫持护栏（含偶数对齐非法双拼英文词豁免）、未验证混拼降档、五档分层与 1-edit 仲裁
  │  │    └─ 前缀穿插（3+ 键保留全长与逐段前缀）+ 深度翻页（limit=210，30 页 × 7）
  │  │
  ▼ [3. 候选渲染 / 排版输出 / 异步记忆回写 / 诊断埋点]
     ├─ CandidateWindowController：7 键单行复用条 + 可展开等宽滚动网格
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后补空、标点语境自适应
     ├─ UserMemory 异步写盘：内存立即可见 + 后台串行 WAL 提交至 user.sqlite
     └─ Diagnostics：DecodeTrace（8 阶段流失追踪）+ InteractionSignposts（os_signpost 全链路串联）
```

---

## 二、运行期本地资产（总计 ~278 MB）

位于 `~/Library/Application Support/MixedInput/`：

| 路径 | 体积 | 用途 |
|---|---:|---|
| `models/neural/decoder.mlmodelc` | ~33 MB | 一阶段流式解码器双拼/混输 INT8 ANE 模型 |
| `models/neural/rescorer.mlmodelc` | ~151 MB | 二阶段语境重打分器（`NeuralRescorer`，`Gemma-3-270M` 80K 裁剪版 INT8 + FP16 `LogZHead` Multi-Function 4 档分桶 `48:32 / 64:40 / 80:48 / 96:64`）ANE 模型 |
| `models/neural/manifest.json` | <1 KB | 统一模型资产契约（版本号、feature schema 版本与文件/目录 SHA-256 校验） |
| `models/neural/decoder_lexicon.bin` + `decoder_vocab.json` + `calibrator.json` + `rescorer_tokenizer.json` | ~18 MB | 一阶段解码器词表/二元词典/校准器与二阶段 Gemma-3 80K SentencePiece-BPE 分词器 |
| `lexicon.bin` | ~72 MB | 词库二进制格式 v1（`Lexicon Binary v1`，魔数 `MXLEX01`）零拷贝只读词库（万象中文 + 雾凇单字/英文 + SymSpell 1-edit 索引） |
| `user.sqlite` | ~4 MB | 个人词频、上下文边际、遗忘表与自定义词（WAL 模式） |
| `hotwords.yaml` / `friction_log.jsonl` / `workspace_symbols.txt` | <1 MB | 用户自定义热词（支持热重载与 `MixedInputManager` 图形化管理）、本地摩擦日志与可选外部工作区符号表 |

---

## 三、工程模块一览

- **macOS Swift 工程**（[macos/Package.swift](../macos/Package.swift) & [macos/project.yml](../macos/project.yml)）：
  - `MixedCore`：
    - **Engine（会话与核心引擎）**：
      - [InputSessionWireTypes.swift](../macos/Sources/MixedCore/Engine/InputSessionWireTypes.swift)、[InputSessionCoordinator.swift](../macos/Sources/MixedCore/Engine/InputSessionCoordinator.swift)、[InputSessionCoordinator+EchoFirst.swift](../macos/Sources/MixedCore/Engine/InputSessionCoordinator+EchoFirst.swift)、[InputSessionCoordinator+Helpers.swift](../macos/Sources/MixedCore/Engine/InputSessionCoordinator+Helpers.swift)：XPC 声明式线协议、版本化会话宿主、Echo-First 异步解码与同步屏障。
      - [NeuralEngine.swift](../macos/Sources/MixedCore/Engine/NeuralEngine.swift)、[NeuralEngine+Types.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Types.swift)、[NeuralEngine+BeamDecoder.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+BeamDecoder.swift)、[NeuralEngine+Ranking.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Ranking.swift)、[NeuralEngine+Sanitization.swift](../macos/Sources/MixedCore/Engine/NeuralEngine+Sanitization.swift)：两阶段神经解码编排与清洗。
      - [ModelAssetManifest.swift](../macos/Sources/MixedCore/Engine/ModelAssetManifest.swift)：支持文件与 `.mlmodelc` 目录递归 SHA-256 校验的资产契约。
    - **Candidates & Ranking（融合与排序）**：
      - [CandidateMerger.swift](../macos/Sources/MixedCore/Candidates/CandidateMerger.swift)：多源候选融合、单字同音多样性裁剪、1 槽异脚本英文保护与 1-edit 槽位编排。
      - [LanguageIntentClassifier.swift](../macos/Sources/MixedCore/Ranking/LanguageIntentClassifier.swift)：轻量 `P(EN | keys, context, app, history, lexicon)` 意图估计器。
      - [CandidateFeatures.swift](../macos/Sources/MixedCore/Ranking/CandidateFeatures.swift)：显式候选特征向量、严格 v2 `CalibratorConfig`、`CandidateFeatureRecord` 导出与 `CandidateRanker`。
      - [SafetyPolicy.swift](../macos/Sources/MixedCore/Ranking/SafetyPolicy.swift)：CN 防劫持护栏（含 676 键位小鹤非法双拼表）、五档确定性分层、Stage-2 高置信早退闸门与 1-edit 仲裁。
      - [CanonicalCasingResolver.swift](../macos/Sources/MixedCore/Ranking/CanonicalCasingResolver.swift)：5 级优先级英文标准大小写恢复器。
    - **Decoder & Lexicon（重排器、词典与记忆）**：
      - [NeuralRescorer.swift](../macos/Sources/MixedCore/Decoder/NeuralRescorer.swift)（单遍 Packed-Trie + 4 档分桶 + 分桶遥测）、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、`LexiconEngine`、[LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift)（含非法 2 键双拼压低模糊中文边）、`MmapLexicon`、`LexiconStore`、`UserMemory`。
    - **Diagnostics & XPC（可观测性与通信）**：
      - [DecodeTrace.swift](../macos/Sources/MixedCore/Diagnostics/DecodeTrace.swift)（8 阶段候选生命周期追踪）、[InteractionSignposts.swift](../macos/Sources/MixedCore/Diagnostics/InteractionSignposts.swift)（`os_signpost` 端到端埋点）、[EngineXPCProtocol.swift](../macos/Sources/MixedCore/XPC/EngineXPCProtocol.swift)（含关联同步热重载回包）。
  - `MixedInputApp`：极简 IMK 外壳、复用视图池候选窗与 HUD。
  - `MixedInputEngine`：独立 XPC 解码服务进程（`EngineRuntime`）。
  - `MixedEngineControl`（`mixed-engine-control`）：同步热重载校验（`reload`）与离线严格资产包校验（`verify-bundle`）CLI。
  - `MixedInputManager`：个人词频统计与热词管理辅助 App。
  - `MixedBenchCLI`（`mixed-bench`）：离线与真 XPC 评测 CLI（`static` / `streaming` / `interaction` / `session` / `paragraph` / `formatting` 六模式，支持 `--trace-json`、`--dump-features`、`--calibrator`、`--gap-ms`、`--stress`、`--strict-assets` 与 4 路模糊消融）。
- **Python 离线管线**（[ml/](../ml/)）：
  - 词库编译与清洗：[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[shuangpin.py](../ml/src/mixed_ml/shuangpin.py)。
  - 模型导出与排序校准：[export_decoder_coreml.py](../ml/tools/export_decoder_coreml.py)、[export_gemma3_rescorer_coreml.py](../ml/tools/export_gemma3_rescorer_coreml.py)（4 档 Multi-Function 分桶导出）、[train_ranking_calibrator.py](../ml/tools/train_ranking_calibrator.py)（零依赖严格 v2 排序校准训练器）。
  - 自动化评测套件：[eval_suite/](../ml/src/mixed_ml/eval_suite/)（3 层门禁含 Tier-3 RSS 内存与冷启动回归、资产指纹、真实操作成本、4 类前缀稳定性、8 阶段流失归因、320 题 CN 防劫持集、真实 Mach XPC 交互基准 `--with-interaction`）、[external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py)、[wild_noisy.py](../ml/src/mixed_ml/wild_noisy.py) 与基准数据集 [ml/data/](../ml/data/)。
- **部署与运维脚本**（[scripts/](../scripts/)）：
  - [install_macos.sh](../scripts/install_macos.sh)：首次环境准备、编译 `lexicon.bin` 与全量安装。
  - [hot_update_engine.sh](../scripts/hot_update_engine.sh)：仅编译并原子热替换 `MixedInputEngine.xpc`（外壳零重启、应用不断联）；`--models-only` 预检 `manifest.json` 并同步校验 `engineKind == "neural" && isReady`；`--models-staging <dir>` 支持版本化目录原子 symlink 切换与失败自动回滚。
  - [deploy_app.sh](../scripts/deploy_app.sh)：仅在改动外壳 UI / XPC 协议时全量重签重装并刷新 IMK 注册。
