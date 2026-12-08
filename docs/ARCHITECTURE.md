# MixedInput 技术栈与系统架构

MixedInput 是一款面向 macOS（Apple Silicon）的**纯 Swift、零第三方运行时依赖、单进程全同步**无切换中英混输输入法（默认小鹤双拼）。

核心工程原则：
- **运行时零外部进程 / 零异步幽灵跳变**：所有按键解码、统计语言模型与可选 Apple Neural Engine（ANE）神经重排都在单进程内同步完成，保证流式击键全链路 `P95 <= 8 ms`、`Candidate Monotonicity == 100%`；纯统计 `lexicon.bin` 路径进入微秒级响应（目标 `P50 <= 0.10 ms` / `P95 <= 0.25 ms`）。
- **离线重算、在线极简**：词库清洗与 Spec A 二进制编译、`.gram` 词频校准、小模型知识蒸馏、CoreML 导出与 5 维自动化评测全部在 Python 离线管线完成；输入法日常运行完全不依赖 Python。
- **4 层可插拔、逐级优雅降级**：删掉任意可选模型文件（`.gram` 或 `.mlmodelc`），引擎自动无损回退到下一层；静态词库统一采用零拷贝 `lexicon.bin`，个人记忆统一落盘 `user.sqlite`（首次启动自动从旧版 `lexicon.sqlite` 一次性迁移历史个人数据）。

---

## 一、一次击键的端到端流水线

单次击键从拦截到候选窗渲染的完整同步数据流：

```text
键盘按键 (rawCode -> [UInt8])
  │
  ▼ [1. 系统输入法壳层 · MixedInputApp (InputMethodKit + AppKit)]
  │  ├─ MixedInputController：接收 IMK 事件、统一普通输入与 InlineRevisionSession 的候选交互，
  │  │                        并渲染 GhostPreviewGenerator 行内鬼影预览
  │  ├─ CompositionKeyRouter：统一路由选词、翻页、展开网格、Option+数字、Shift 中英切换、标点连按翻转
  │  ├─ SettingsStore (AppSettingsSnapshot)：单次原子快照读取偏好，热路径零 UserDefaults 锁开销
  │  └─ ContextProvider：三级降级读取光标前文与前台 App BundleID（IMK → AXUIElement → 会话缓冲）
  │
  ▼ [2. L1 增量混合晶格解码 · MixedLatticeDecoder]
  │  在解码入口抓取一次只读 UserMemorySnapshot（整个 decode/rerank 零锁），按 ASCII [UInt8]
  │  在扁平 LatticeNode / LatticeEdge Arena 上增量扩展 DAG（IncrementalLatticeCache 复用 dp[0..<k]）：
  │   ├─ ShuangpinScheme：88B validPairBitmap + 26-bit validInitialMask，O(1) 合法双拼字节判断
  │   ├─ MmapLexicon (lexicon.bin, Spec A)：零拷贝 mmap 只读词库（1,402,604 清洗后中文 + 24,045 英文/混排），
  │   │   使用预校准 scoreQ / EntryFlags、CnInitialTopTable、CnOddPrefixTopTable、
  │   │   O(L) stepEnglishTrie 剪枝步进与序列化 SymSpellDelete1Table，配合无锁 EnglishOverlaySnapshot 热词叠加
  │   ├─ RimeGramLM (bgw / bgc)：零拷贝 mmap（固定 NSData 指针）Octagram 双数组 Trie，UInt64 EncodedContext + 24B EncodedWord，
  │   │   via forEachMatch / firstMatchValue 零 [Match] 堆分配查表与 4 槽寄存器上下文缓存
  │   ├─ Bridged-EN + CrossLingualClassLM：跨英文段保留衰减中文上下文（bridgedCnCtx）并与英文 classID 联合转移
  │   ├─ UserMemory (UserMemorySnapshot)：统一 user_freq / user_context_margin / user_forgotten / 话题缓存
  │   └─ 惰性 Fuzzy 与无递归前缀交错：强精确路径跳过无效 1-edit 扩展，interleavePrefixCandidates 直读 dp[len]
  │
  ▼ [3. L2A 统一特征精排 · CandidateReranker]
  │  合并原双层精排为单一 20 维线性精排（config/reranker_weights.json），直接消费 LatticeNode
  │  回传的 latticeStats（gramTransitions / gramUnmatched / classBonus / cacheBonus / userMargin），
  │  零重复查 .gram；ContextCache 按 precedingText 缓存语境特征。
  │
  ▼ [4. L2B 端侧神经语义重排 · CoreMLNeuralLM (~2 ms on ANE，可选插件)]
  │  确定性门控触发（按输入长度、L1 置信边际与上下文条件触发，彻底移除墙钟非确定性阈值）：
  │   ├─ ByteLevelBPETokenizer：ID-based UInt32/UInt64 查表 + 原地 [Int32] 合并分词（~10 us/call）
  │   └─ CoreML (CPU_AND_NE，零 GPU 唤醒)：INT8 蒸馏 MiniMind2-Small (B=5, L=32)，
  │      按概率链式法则计算 sum_logp，与 L2A 分数加权融合重排。
  │
  ▼ [5. 候选绘制 / 排版输出 / 异步记忆回写]
     ├─ CandidateWindowController：持久化自绘 CandidateCanvasView + NSScrollView（CoreText / NSAttributedString
     │                             直接命中测试，零 removeFromSuperview() 与 AutoLayout 重建抖动）
     ├─ MixedTextFormatter & ClauseLanguageStateMachine：盘古之白、英词后智能补空、中英标点语境自适应
     └─ UserMemory 异步写盘：内存立即可见（发布新不可变 UserMemorySnapshot）+ 后台串行队列预编译 sqlite3_stmt
                             WAL 批量事务提交至 user.sqlite（主线程 0 磁盘 I/O）+ FrictionLogger（仅本地）
```

---

## 二、核心设计与模块全景

### 1. 离线词库清洗与 Spec A `lexicon.bin`（`ml/` + `MmapLexicon`）

- **规则 + `.gram` 驱动的离线清洗管线**（[lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)）：
  - 丢弃 `len(sp_code) > 16` 的不可达长串、非 BMP 罕见生僻字、纯数字中文串及结构悬空截断词；
  - 保留 `8105` 单字与干净 2 字词，利用分源阈值与 `bgw` `.gram` 统计支撑过滤 `base` 低频百科/游戏/医药噪声，保留人工维护的 `ext` 现代 3–6 字词及干净的 `tencent` 4 字现代复合词（权重校准为 80，8 码碰撞率极低），按 `.gram` 门控 `tencent` 3 字及 5–8 字长尾词；
  - 实测从 `rime-ice` 原始 `1,885,124` 条中文词条中清洗掉 `482,520` 条噪声词条（`-25.6%`），收敛至 `1,402,604` 条高净值中文词条 + `24,045` 条英文/混排词条，在 5 个独立评测集上相对干净 SQLite 几乎零精度回退（`benchmark_all` `212/296` vs `213/296`，`benchmark_heldout` CN-Hijack FPR `0.0%`），并 100% 保留 `tech_cn_supplement.txt`、`en_dicts` 与用户热词。
- **Spec A 只读二进制格式**（[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py) & [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)）：
  - 8 字节对齐 Little-Endian（Magic `MXLEX01\0`，带 CRC32 校验，实测 `69.67 MB`）：`Header (64B)` + `ShuangpinBitmap (88B)` + 全局唯一 `base` 防碰撞 `CnDAT` + 降序预排 `CnEntryPool` + `CnInitialTopTable`（26 声母 × Top-20）+ `CnOddPrefixTopTable`（927,767 条 3/5/7 码 Top-3）+ `EnDAT` + `EnEntryPool`（含混排词）+ `SymSpellDelete1Table` + 去重 `Utf8StringBlob`。
  - 每条 `12B` `PackedEntry` 内联 `scoreQ: Int16`（Q10 定点对数分）与 `EntryFlags: UInt16`（`isProper` / `isTech` / `isHighConflict2` / `isAmbiguousTech3` / `isParticle` / `isMixedCnEn` / `isLowFreqTitleCase4` / `isKnownTech3` / `isFuzzyEligible` / `isEnglish` / 4-bit `classID`），把运行期症状补丁前移至离线编译期。
  - `MmapLexicon.swift`（444 行）通过 `NSData(contentsOf:options:.mappedIfSafe)` 零拷贝固定基址加载，实测 Release 冷加载 `~0.41–0.58 ms`，零分配中文查词 `~0.87 μs`（Debug 单测均值；含 140 万词条完整 DAT）。

### 2. Swift 运行时与客户端（`macos/`）

- **语言与最低系统**：Swift 5.10 / macOS 14+（Apple Silicon 优化），**零外部 SwiftPM 依赖**（仅链接系统 `sqlite3`、`CoreML`、`AppKit`、`InputMethodKit`、`Carbon`、`SwiftUI`）。
- **构建与部署**：`SwiftPM` 负责 `MixedCore` 库、`MixedCoreTests` 单元测试与 `mixed-bench` 评测 CLI；`XcodeGen` + `xcodebuild` + ad-hoc `codesign` 打包并热部署 `MixedInput.app`（见 [scripts/deploy_app.sh](../scripts/deploy_app.sh)）。

| 目标 / 目录 | 核心文件 | 职责 |
|---|---|---|
| **解码核心** `MixedCore/Decoder` | [MixedLatticeDecoder.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift)、[KeyboardGeometry.swift](../macos/Sources/MixedCore/Decoder/KeyboardGeometry.swift)、[LogLinearLatticeWeights.swift](../macos/Sources/MixedCore/Decoder/LogLinearLatticeWeights.swift) | `[UInt8]` 热路径、扁平 `LatticeNode`/`LatticeEdge` Arena、`IncrementalLatticeCache`、滚动哈希去重、惰性 Fuzzy、无递归 `interleavePrefixCandidates`、`Bridged-EN` |
| **精排与神经模型** `MixedCore/Decoder` | [CandidateReranker.swift](../macos/Sources/MixedCore/Decoder/CandidateReranker.swift)、[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift)、[CoreMLNeuralLM.swift](../macos/Sources/MixedCore/Decoder/CoreMLNeuralLM.swift) | 统一 20 维线性精排（零重查 `.gram`）+ `ContextCache`、ID-based `UInt32`/`UInt64` ByteLevel BPE、CoreML ANE 同步语义打分 |
| **词库与记忆** `MixedCore/Lexicon` | [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)、[UserMemory.swift](../macos/Sources/MixedCore/Lexicon/UserMemory.swift)、[RimeGramLM.swift](../macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)、[CrossLingualClassLM.swift](../macos/Sources/MixedCore/Lexicon/CrossLingualClassLM.swift)、[WorkspaceIdentifierClassifier.swift](../macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift)、[LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift) | Spec A 零拷贝只读词库、统一 `UserMemory`（`user.sqlite` + 不可变 `UserMemorySnapshot` + `category` 列 + 遗忘表 `user_forgotten` + 旧库一次性迁移）、`UInt64` 上下文 `.gram` 读取、跨语种类别表、工作区标识符隔离、纯内存动态热词/工作区叠加层 `LexiconStore` |
| **配置与引擎状态** `MixedCore/Config` & `Engine` & `Formatter` & `Context` | [SettingsStore.swift](../macos/Sources/MixedCore/Config/SettingsStore.swift)、[ShuangpinScheme.swift](../macos/Sources/MixedCore/Config/ShuangpinScheme.swift)、[InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift)、[CompositionSession.swift](../macos/Sources/MixedCore/Engine/CompositionSession.swift)、[InlineRevisionSession.swift](../macos/Sources/MixedCore/Engine/InlineRevisionSession.swift)、[CompositionKeyRouter.swift](../macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift)、[MixedTextFormatter.swift](../macos/Sources/MixedCore/Formatter/MixedTextFormatter.swift)、[ContextProvider.swift](../macos/Sources/MixedCore/Context/ContextProvider.swift)、[FrictionLogger.swift](../macos/Sources/MixedCore/Context/FrictionLogger.swift) | 原子 `AppSettingsSnapshot`、88B 双拼位图、确定性神经门控 `MixedEngine`、渐进上屏与鬼影预览、盘古空格与标点状态机、系统上下文读取、本地翻车日志 |
| **IMK 输入法宿主** `MixedInputApp` | [AppDelegate.swift](../macos/Sources/MixedInputApp/AppDelegate.swift)、[MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift)、[CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift)、[ModeIndicatorWindowController.swift](../macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift) | macOS 输入法服务主进程、模型/词库探测与热重载、统一候选交互状态、持久化 `CandidateCanvasView` 自绘候选窗、中英切换 HUD |
| **个人词库管理端** `MixedInputManager` | [ManagerApp.swift](../macos/Sources/MixedInputManager/ManagerApp.swift)、[ManagerRootView.swift](../macos/Sources/MixedInputManager/ManagerRootView.swift)、[PersonalLexiconStore.swift](../macos/Sources/MixedInputManager/PersonalLexiconStore.swift) | 内嵌 SwiftUI Helper App：按 `category` 列直接分页查询/管理熟词与自定义热词，通过分布式通知触发输入法热重载 |
| **离线评测 CLI** `MixedBenchCLI` | [main.swift](../macos/Sources/MixedBenchCLI/main.swift)、[EvaluationModes.swift](../macos/Sources/MixedBenchCLI/EvaluationModes.swift) | 基于 `--lexicon-bin` 的 `static / streaming / session / formatting` 4 模式评测、KSPC 模拟与 25 维晶格/20 维精排特征导出 |

### 3. 配置与词表资源（`config/`，打包进 `.app` Resources）

- [config/shuangpin/xiaohe.json](../config/shuangpin/xiaohe.json)：小鹤双拼声母/韵母/零声母键位映射表。
- [config/lattice_weights.json](../config/lattice_weights.json)、[config/reranker_weights.json](../config/reranker_weights.json)、[config/class_lm.json](../config/class_lm.json)：晶格权重、20 维线性精排参数与跨语种技术类别表（含 `classID` 编码）。
- [config/en_dicts/tech_supplement.txt](../config/en_dicts/tech_supplement.txt) 与 [config/cn_dicts/tech_cn_supplement.txt](../config/cn_dicts/tech_cn_supplement.txt)：中英技术专名大小写与缺失工程词补丁。
- [config/user_hotwords.example.yaml](../config/user_hotwords.example.yaml)：用户自定义热词模板。

### 4. Python 离线编译、蒸馏与评测工具链（`ml/` + `scripts/`）

常驻工具（词库清洗/编译、评测、日志清洗）均采用**纯 Python 标准库**（零外部依赖）；仅神经模型蒸馏与 CoreML 导出通过 `uv` 临时环境调用 `PyTorch / Transformers / MLX / CoreMLTools`。

| 类别 | 关键脚本 | 作用 |
|---|---|---|
| **词库清洗与二进制编译** | [ml/src/mixed_ml/lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py)、[ml/src/mixed_ml/lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py)、[ml/src/mixed_ml/rime_gram.py](../ml/src/mixed_ml/rime_gram.py)、[scripts/install_macos.sh](../scripts/install_macos.sh) | 合并 `rime-ice` 与技术补丁词表，规则 + `.gram` 清洗并输出 Spec A `lexicon.bin`（同时保留旧版 `lexicon.sqlite` 供首次启动迁移至 `user.sqlite`） |
| **端侧神经模型导出** | [ml/src/mixed_ml/export_coreml_reranker.py](../ml/src/mixed_ml/export_coreml_reranker.py) | 将蒸馏后的 25.8M `MiniMind2-Small` 转为静态形状、FP16 防溢出、可选 INT8 权重量化的 `.mlmodelc` 与 `neural_lm_tokenizer.json` |
| **参数训练与语料采集** | [ml/src/mixed_ml/train_lattice_weights.py](../ml/src/mixed_ml/train_lattice_weights.py)、[ml/src/mixed_ml/train_reranker.py](../ml/src/mixed_ml/train_reranker.py)、[ml/src/mixed_ml/collect_community_corpus.py](../ml/src/mixed_ml/collect_community_corpus.py) | 25 维晶格权重（含验证集早停）与精排权重训练、多源社区真实混输语料构建（严格划分 train / heldout） |
| **5 维硬指标与微秒门禁评测** | [scripts/eval_suite.py](../scripts/eval_suite.py) | 一键跑静态解码、流式按键延迟/稳定性、模糊纠错误伤审计、多轮记忆/遗忘、格式标点确定性 + 6 条通用红线（使用 `--lexicon-bin` 且 `--no-neural-lm` 时额外强制 `P50 <= 0.10 ms / P95 <= 0.25 ms` 统计流式门禁） |
| **本地纠错日志闭环** | [scripts/export_local_replay.py](../scripts/export_local_replay.py)、[scripts/curate_friction.py](../scripts/curate_friction.py)、[scripts/add_pain_case.py](../scripts/add_pain_case.py) | 清洗本地 `friction_log.jsonl` 生成冷启动回放评测集，或人工脱敏晋升至 `ml/data/benchmark_real_pain.jsonl` |

---

## 三、本机运行时数据目录（不入 Git）

安装完成后，所有大体积二进制资产与个人数据均位于系统用户目录：

| 本机路径 | 典型体积 | 说明 |
|---|---:|---|
| `~/Library/Application Support/MixedInput/lexicon.bin` | ~69.7 MB | Spec A 零拷贝只读二进制词库（主词库，含 140 万清洗后中文词条 + 2.4 万英文/混排词条） |
| `~/Library/Application Support/MixedInput/user.sqlite` | ~1 MB | 统一动态个人记忆库（`user_freq` 含 `category` 列、`user_context_margin`、`user_forgotten`），WAL + 后台批量写盘 |
| `~/Library/Application Support/MixedInput/lexicon.sqlite` | ~144 MB | 旧版升级迁移源（不再作为运行期词库读取；若存在，首次启动时由 `UserMemory.migrateFromLegacySQLite` 一次性迁移历史 `user_freq` / `user_context_margin` 至 `user.sqlite`） |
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

# 2. 运行 5 维硬指标评测与红线门禁（自动检测 lexicon.bin；可加 --no-neural-lm 验证统计流式门禁）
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
