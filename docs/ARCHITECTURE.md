# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的原生无切换中英混输输入法（默认小鹤双拼），采用 **薄外壳 + XPC 独立引擎进程隔离 + 两阶段端侧 ANE 神经流式解码（G1.5）+ 轻量词典兜底** 架构。

> 历史归档：旧版单进程 V2 联合词图架构（`MixedLatticeDecoder` + 万象 `.gram` + `en_lm.bin` + 20 维 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

核心工程原则：
- **进程隔离与零断联热更新**：`MixedInputApp`（IMK 薄外壳）只负责键盘事件路由、候选窗渲染与上下文采集，不含任何重型模型；所有 CoreML 模型、词库与记忆库全部隔离在独立进程 `MixedInputEngine.xpc` 中。引擎崩溃自动秒级重连，日常更新引擎/模型通过 [hot_update_engine.sh](../scripts/hot_update_engine.sh) 零断联热替换，不重启外壳、不断联浏览器与 IDE。
- **第一性原理端侧神经解码**：由 Apple Neural Engine（ANE）上的 Pass 1 字符/双拼联合解码模型（`g15_pass1.mlmodelc`，~2.5 ms）+ Pass 2 句级语义重排模型（`MiniMind2-26M` INT8，`L=64`，~5.7 ms）承担核心中英混输与语境消歧，配合 ~660 行 [LexiconFallbackDecoder.swift](../macos/Sources/MixedCore/Decoder/LexiconFallbackDecoder.swift) 处理单键声母、拼写纠错、奇数前缀与翻页词库兜底。
- **确定性低延迟**：`O(N log N)` Int64 最小堆 BPE 分词（~0.17 ms）+ 倒序整数 Trie 词组匹配 + Pass 1 与词典兜底并发执行，全场景 CPU 侧总耗时压至 **~1 ms**，带 32 字前文连续段落打字 P50 **9.8 ms** / P95 **12.1 ms**（单帧 60 Hz 内），流式单调性 **100%**。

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
  ▼ [2. 独立引擎进程 · MixedInputEngine.xpc (EngineRuntime)]
  │  ├─ Pass 1 ANE (g15_pass1.mlmodelc, 1×105, ~2.5 ms) ──┐
  │  │    └─ 4-State FSA Beam Decode（按步缓存双拼 Top-K + 倒序整数 Trie 词组加分）
  │  │                                                     ├─▶ 并发执行，隐藏词典耗时
  │  ├─ LexiconFallbackDecoder (~0.2–0.5 ms) ─────────────┘
  │  │    ├─ MmapLexicon (lexicon.bin, 72 MB 零拷贝只读双拼/英文/SymSpell)
  │  │    ├─ LexiconStore (热词 + Tier-1 工作区标识符不可变快照)
  │  │    └─ UserMemory (user.sqlite WAL 异步落盘 + 不可变内存快照)
  │  │
  │  ├─ 候选融合与全长键耗优先（保证 100% 消费全部输入键，不吞尾键）
  │  │    ├─ 拼写纠错注入（双拼邻键/换位 + 英文 SymSpell）
  │  │    ├─ 个人记忆 / 话题缓存 / englishHeavy 提权注入
  │  │    └─ 奇数前缀与高频全长词典补位
  │  │
  │  └─ Pass 2 ANE (MiniMind2-26M INT8, B=8, L=64, ~5.7 ms)
  │       ├─ ByteLevelBPETokenizer（Int64 双向链表 + 最小堆 O(N log N)，~0.17 ms）
  │       └─ 句级条件对数概率重排 + 8 维线性校准 + 硬 CN 防劫持护栏 + 1-shot 记忆护栏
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
| `models/g15/g15_pass1.mlmodelc` | ~38 MB | G1.5 Pass 1 流式双拼/混输 ANE 模型 |
| `models/g15/neural_lm.mlmodelc` | ~25 MB | G1.5 Pass 2 (`MiniMind2-26M` L=64 INT8) 重排 ANE 模型 |
| `models/g15/g15_lexicon.bin` + `g15_vocab.json` + `g15_calibrator.json` + `neural_lm_tokenizer.json` | ~8 MB | Pass 1 词表/二元词典/校准器与 Pass 2 BPE 分词器 |
| `lexicon.bin` | ~72 MB | 零拷贝只读二进制词库（万象中文 + 雾凇单字/英文 + SymSpell 1-edit 索引） |
| `user.sqlite` | ~4 MB | 个人词频、上下文边际、遗忘表与自定义词（WAL 模式） |

用户热词配置位于 `~/.config/mixed-input/hotwords.yaml`，支持文件变更热重载，亦可通过独立管理端 `MixedInputManager` 图形化管理。

---

## 三、工程模块一览

- **macOS Swift 工程**（[macos/Package.swift](../macos/Package.swift) & [macos/project.yml](../macos/project.yml)）：
  - `MixedCore`：核心解码引擎（`G15NeuralEngine`、`CoreMLNeuralLM`、`ByteLevelBPETokenizer`、`LexiconFallbackDecoder`）、零拷贝词库与记忆（`MmapLexicon`、`LexiconStore`、`UserMemory`）、上下文与排版（`ContextProvider`、`WorkspaceHotwordService`、`MixedTextFormatter`、`ClauseLanguageStateMachine`）、XPC 协议与客户端（`EngineXPCProtocol`、`EngineXPCClient`）。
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
