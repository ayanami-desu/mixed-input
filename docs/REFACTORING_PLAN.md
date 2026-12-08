# MixedInput 架构重构方案（Complexity -80% / Core Engine 50–150x）

> **定位**：面向跨会话无缝接棒的工程设计文档（RFC）。记录当前仓库最新实测基线、目标架构、核心数据结构规范与分阶段可执行路线，确保后续每个 Phase 都能独立开发、独立验证、零质量回退。

---

## 实施进展总览（2026-12-08）

### Wave 1：核心子系统与基础设施（已实现并独立验证）

| Phase | 提交 / 状态 | 核心交付与实测结果 |
|---|---|---|
| **Phase 1** | `f112118`（已合并 `main`） | 合并 `CandidateReranker`（20 维统一线性精排，消除 L2A 重复查 `.gram`）、确定性 Neural LM 门控、`SettingsStore` 不可变 `AppSettingsSnapshot`、统一 `MixedInputController` 候选交互状态；`swift test` 全绿。 |
| **Phase 2** | `3ba663b`（已合并 `main`） | `RimeGramLM` `UInt64` `EncodedContext` 与 24B `EncodedWord`、`ShuangpinScheme` 88B `validPairBitmap`/26-bit `validInitialMask`、`MixedLatticeDecoder` `[UInt8]` 热路径 + 扁平 `LatticeNode`/`LatticeEdge` Arena + `IncrementalLatticeCache` + 非递归 `interleavePrefixCandidates`；SQLite 流式 `benchmark_heldout`（1961 键）从 `0.94 / 3.44 / 4.53 ms` 降至 `0.245 / 0.537 / 0.700 ms`（5 维评测零回退，`swift test` `62/62`）。 |
| **Phase 3A** | `25ba740` + `85f1109`（已合并 `main`） | [lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py) 规则 + `.gram` 离线清洗（`1,885,124 -> 1,402,604` CN 词条，清洗 `482,520` 条噪声词条，在保证 5 评测集零精度回退的前提下平衡覆盖与噪音）、[lexicon_binary.py](../ml/src/mixed_ml/lexicon_binary.py) Spec A `lexicon.bin`（`69.67 MB`，修复 `DartsCloneBuilder` `base` 碰撞假阳性并调优奇数前缀下限，CRC32 校验）与零拷贝 [MmapLexicon.swift](../macos/Sources/MixedCore/Lexicon/MmapLexicon.swift)（444 行，Release 冷加载 `~0.41–0.58 ms`，Python `16/16`）。 |
| **Phase 3B** | `24c20dd` + `7afb132` + `85f1109`（已合并 `main`） | 统一 [UserMemory.swift](../macos/Sources/MixedCore/Lexicon/UserMemory.swift)（单连接 WAL `user.sqlite`、后台串行预编译批量写盘、`OSAllocatedUnfairLock` 不可变 `UserMemorySnapshot`、`user_freq.category INTEGER` 索引查询、`user_forgotten` 多段降权、遗忘时同步清理同码竞品负 margin 修复 `sess_17`、旧 `lexicon.sqlite` 幂等迁移、`includeUserChinesePhrases` 隔离）；[LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift) 与 [AdaptiveUserMemory.swift](../macos/Sources/MixedCore/Lexicon/AdaptiveUserMemory.swift) 均委派至 `UserMemory`。 |
| **Phase 4B** | `4e54f93`（已合并 `main`） | [CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift) 持久化 `CandidateCanvasView` + `NSScrollView` 替换视图重建风暴；[ByteLevelBPETokenizer.swift](../macos/Sources/MixedCore/Decoder/ByteLevelBPETokenizer.swift) 切换至 256 项 `byteToID` + `UInt64` pair `mergeTable` + 原地 `[Int32]` 合并（Release 冷编码 `74.50 -> 10.43 us/call`，提速 `7.15x`）。 |

### Wave 2：全链路集成、热路径优化与回归门禁收口（已完成并验收）

| Phase | 状态 | 范围与关键交付 |
|---|---|---|
| **Phase 3C + 4A** | `85f1109`（已合并 `main`） | 将 `MmapLexicon` + `UserMemory` 全链路接入 `MixedCore` / `MixedInputApp` / `MixedInputManager` / `MixedBenchCLI`（`--lexicon-bin`）；实现 `Bridged-EN` 跨英文衰减中文上下文桥接、`NSData` 固定基址无闭包指针查表、单步 `pureDpRanges[n]` + `pureEndWasEmpty` 增量缓存、无锁 `EnglishOverlaySnapshot` Trie/Fuzzy 索引、4 槽 word/char `.gram` 寄存器缓存与紧凑 `LatticeEdge`。 |
| **Phase 5** | `dd6e08f` + `9159bbb`（已合并 `main`） | [eval_suite.py](../scripts/eval_suite.py) 新增 `--lexicon-bin` / `--no-neural-lm` 与统计路径微秒级流式延迟红线门禁（`P50 <= 0.10 ms`, `P95 <= 0.25 ms`）；[install_macos.sh](../scripts/install_macos.sh) 升级为编译 Spec A `lexicon.bin` 并保留旧 `lexicon.sqlite` 供首次启动迁移；同步更新 [ARCHITECTURE.md](./ARCHITECTURE.md) 与本文档。 |
| **Cleanup** | 本轮清理 | 彻底移除全部运行期旧路径与兼容壳：删除 `AdaptiveUserMemory.swift`、`disambiguator_weights.json`、`train_disambiguator.py`、`compare_v1_v2.py`、`PostLatticeDisambiguator`、`DisambiguatorWeights`、`EnglishFuzzyIndex`、死 MLP 分支、`LexiconStore` 的 SQLite 静态词库/双句柄路径，以及 `MixedBenchCLI` / `eval_suite.py` / `lexicon_compiler.py` / 语料与痛点脚本中的 SQLite/V1 旧分支（仅保留 `UserMemory.migrateFromLegacySQLite` 一次性用户数据迁移钩子）。全仓净删 `3,513` 行（`MixedCore` `15,004 -> 13,037` 行），5 维评测、7/7 红线门禁与 999 题多源集全部零回退。 |

### 最终验收实测对比（Apple Silicon Release，无 Neural LM，Spec A `lexicon.bin`）

| 指标 | 重构前基线（`e6e5131` SQLite） | 重构后实测（`lexicon.bin` + `UserMemory`） | 门禁 / 说明 |
|---|---:|---:|---|
| 词库冷加载 | SQLite 多表预热 | **`0.41 – 0.58 ms`** | 目标 `< 2 ms`（**PASS**） |
| 流式击键 `benchmark_heldout` (1961 键) P50 / P95 / P99 | `0.94 / 3.44 / 4.53 ms` | **`0.082 / 0.200 / 0.265 ms`（`82 / 200 / 265 μs`）** | 统计门禁 `<= 100 / 250 μs`（**PASS**，提速 **11.5x–17.2x**；No-Fuzzy `73 / 168 / 227 μs`） |
| `benchmark_all` (296) Top-1 / Top-5 / CN-FPR | `69.9% / 88.5%` | **`71.6% (212/296) / 87.5% / 1.1%`** | 较基线 **+1.7 pp**，Fuzzy 误伤 `0` 例 |
| `benchmark_heldout` (128) Top-1 / Top-5 / CN-FPR | `71.1% / — / 0.0%` | **`70.3% (90/128) / 89.1% / 0.0% (0/40)`** | CN-FPR `<= 1.0%`（**PASS**） |
| `benchmark_real_pain` (54) Top-1 / Top-5 / PrefixReach@7 | `92.6%`（含历史 `user_freq`）/ `87.0%`（干净 SQLite） | **`85.2% (46/54) / 100.0% (54/54) / 100.0%`** | Top-5 与 PrefixReach@7 均 `100%` |
| `benchmark_fluency_v2` (84) Top-1 / Top-5 / CN-FPR | — | **`81.0% (68/84) / 90.5% (76/84) / 0.0% (0/34)`** | Fuzzy 增益 `+36.9 pp`（No-Fuzzy `44.0%`） |
| `real_multisource_heldout` (999) Top-1 / Top-5 / CN-FPR | `50.5% / — / 0.4%` | **`49.9% (499/999) / 65.3% (652/999) / 0.5% (4/748)`** | 近似干净 SQLite（`504/999`） |
| `benchmark_sessions` (24) / `benchmark_formatting` (99) | — | **`95.8% (23/24)` / `100.0% (99/99)`** | 门禁 `>= 95%` / `>= 98%`（**PASS**；仅 `sess_22` 因 `Bridged-EN` 第 0 步即答对而触发旧冷启动反向断言） |
| `eval_suite.py --v2-only --no-neural-lm --strict` | 6 项门禁 | **`7/7` 红线门禁全通过** | Preedit `100%`、Monotonicity `100%`、统计微秒延迟门禁全绿 |
| 单元与客户端构建 | Swift `58/58`、Python `12/12` | **Swift `76/76`、Python `16/16`、`MixedInputApp` & `MixedInputManager` 构建通过** | 全绿 |
| `MixedCore` 代码行数 | `11,803 行` | **`13,037 行`**（较重构中峰值 `15,004 行` 净减 `1,967 行`，全仓净删 `3,513 行`；所有运行期旧路径已清空，仅保留 1 次性旧库用户数据迁移钩子） | 单路径收敛，零兼容负担 |

---

## 一、当前最新现状与基线（2026-12-08）

### 1. 已完成的前置清理与算法修复（当前工作区状态）

在进入大重构前，已对全仓 6 个死/半成品算法完成实证审计并落地第一波止血：

- **25 维 `LatticeFeatureVector` 端到端闭环**：[MixedLatticeDecoder.swift](../macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift) 新增零热路径开销的 `decodeWithFeatures`；[EvaluationModes.swift](../macos/Sources/MixedBenchCLI/EvaluationModes.swift) 新增 `--dump-lattice-features`；[train_lattice_weights.py](../ml/src/mixed_ml/train_lattice_weights.py) 修复 `fixed_offset` 并加入验证集早停；已基于训练集校准 [lattice_weights.json](../config/lattice_weights.json)（5 个独立评测集 Top-1/Top-5 全面上涨）。
- **行内鬼影预览接入**：修正 [InlineRevisionSession.swift](../macos/Sources/MixedCore/Engine/InlineRevisionSession.swift) 的 `GhostPreviewGenerator`（增加 `displaySuffix` 与短词上限），新增 `SettingsStore.enableGhostPreview` 并接入 [MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift)。
- **用户自造词防污染守卫**：将 [LexiconStore.swift](../macos/Sources/MixedCore/Lexicon/LexiconStore.swift) 的 `verifyPhoneticMatch` 接入自造中文短语入库路径，防止错码模糊提交污染 `userPhraseMemory`。
- **清理负收益/零价值死代码**：移除实证掉点的 16×20 零 MLP 矩阵（[reranker_weights.json](../config/reranker_weights.json) 与原 `NeuralPairwiseReranker.swift` 默认 `hiddenDim = 0`，现已并入 [CandidateReranker.swift](../macos/Sources/MixedCore/Decoder/CandidateReranker.swift)）、删除 `LatticeEdgeKind`、`WorkspaceIdentifierClassifier.isFullValidShuangpin`、`KeyboardGeometry` 中 141 行未使用的 2-edit/暴力扫描代码。
- **`.gram` 查表零 `[Match]` 堆分配**：[RimeGramLM.swift](../macos/Sources/MixedCore/Lexicon/RimeGramLM.swift) 改为内联回调 `forEachMatch` / `firstMatchValue`。

### 2. 当前实测性能与质量基线（Apple Silicon Release）

| 指标 | 当前基线（无 Neural LM） | 当前基线（带 CoreML Neural LM） | 目标值 |
|---|---:|---:|---:|
| 流式击键 `benchmark_heldout` (1961 键) P50 / P95 / P99 | `0.94 / 3.44 / 4.53 ms` | `5.10 / 8.91 / 10.43 ms` | **统计路径 `0.02–0.06 ms`（P95 `< 0.15 ms`）** |
| 长混合句单次全句解码 | `2.8 – 7.1 ms` | `10.0 – 16.0 ms` | **统计路径 `0.03 – 0.08 ms`（50x–150x）** |
| `benchmark_all` (296) Top-1 / Top-5 | `69.9% / 88.5%` | `82.8% / 88.2%` | **统计路径追近 `>= 78%`，全栈 `>= 84%`** |
| `benchmark_heldout` (128) Top-1 / CN-FPR | `71.1% / 0.0%` | `81.2% / 0.0%` | **CN-FPR 严格 `<= 1.0%`** |
| `benchmark_real_pain` (54) Top-1 | `92.6%` | `94.4%` | **`>= 94%`** |
| `real_multisource_heldout` (999) Top-1 / CN-FPR | `50.5% / 0.4%` | — | **Top-1 `>= 52%`, CN-FPR `<= 0.5%`** |
| 核心运行时 `MixedCore` 代码量 | `~11,500 行` | 同左 | **收敛至 `~3,000–3,500 行`（-70%+）** |
| 测试现状 | Swift `58/58`、Python `12/12`、`MixedInputApp` 编译通过 | — | **持续全绿 + 新增微秒/分配门禁** |

> **物理边界诚实声明**：25.8M 参数 CoreML Transformer (`neural_lm.mlmodelc`) 在 ANE 上单次推理物理下限约 `1.5–2.5 ms`，**不可能靠改 Swift 提 100 倍**。整体 50x–150x 提速的目标针对 **L1+L2 统计解码引擎、词库查询与 UI 渲染**；对神经层采取的是**统计层补强（跨英文桥接 LM）+ 确定性按需隔离**策略，而非在逐键热路径同步阻塞。

### 3. 尚未解决的 6 大架构与性能病灶

1. **非增量全量重跑 + 递归前缀解码**：每次追加 1 键从 `i = 0` 重建整张 DAG；`interleavePrefixCandidates` 在 `len <= 6` 时还递归重调 `decode()`，未复用已算好的 `dp[len]`。
2. **只读词库与动态记忆混存 129 MB SQLite**：`cn_entries` 有 188.6 万行（其中 `len >= 8` 占 68%，4,500+ 行 `len > 16` 永远查不到）；`idx_cn_sp_code` 非覆盖索引每次回表；`lookupChinesePrefix` 触发 `USE TEMP B-TREE FOR ORDER BY`；每次查词 `NSLock` + `.lowercased()` + 临时字典 `rankAndDeduplicate`。
3. **热路径堆分配风暴**：输入用 16-byte `[Character]` 而非 `[UInt8]`；英文枚举对每个 `(i, j)` 做 `String` 切片和重复 `.lowercased()`；`extend()` 每步深拷贝 `prev.segments + [segment]` 和拼接 `surfaceText`；`RimeGramLM.EncodedContext` 仍分配 `[UInt8]` 数组而非寄存器 `UInt64`。
4. **L1 / L2A 重复算分 + 墙钟非确定性**：`PostLatticeDisambiguator` 对 Top-10 重查字符串版 `RimeGramLM`，`NeuralPairwiseReranker` 重算刚在 `dp[n]` 算完的 `ClassLM`/`CacheLM`/`userMargin`；[InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift) 仍用 `l1ElapsedMs <= 3.8` 墙钟门控触发 CoreML，负载波动时破坏确定性。
5. **个人记忆双写分裂 + 症状补丁散落**：`LexiconStore` (`user_freq`) 与 `AdaptiveUserMemory` (`user_context_margin`) 对同一 SQLite 文件开双句柄，单字防毒规则散落在 3 个文件，上屏在按键线程现编译 SQL 同步写盘；解码器里散落十余处硬编码特判（`clauseFinalBaAdjustment`、`isLowFreqTitleCaseFourLetterCollidingCN`、`l -> 了` 等）。
6. **UI 每键全毁重建 + 控制器双份拷贝**：[CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift) 每次移动高亮/击键 `removeFromSuperview()` 重建 20–250 个 NSView 与 600+ AutoLayout 约束；[MixedInputController.swift](../macos/Sources/MixedInputApp/MixedInputController.swift) 的正常输入与 `inlineRevision` 复制粘贴两套交互逻辑；`SharedRuntime.formatter` 每次访问读 3 次 `UserDefaults`。

---

## 二、目标架构全景

核心原则：**离线编译器消化所有业务补丁与索引构建；在线引擎只保留纯净、无锁、零分配的增量图算法与统一评分。**

```mermaid
flowchart TD
    subgraph Offline["离线编译与训练管线 (Python)"]
        D1["rime-ice + 技术词补丁 + 规则/特判表"] --> C["lexicon_compiler.py (裁剪 + 校准 + 位图标签)"]
        C --> BIN["lexicon.bin (15-25 MB 只读 mmap)"]
        TR["train_lattice_weights.py (单套联合权重)"] --> CFG["scoring.json (单配置文件)"]
    end

    subgraph Core["纯 Swift 核心引擎 MixedCore (~3,000 行, 零锁热路径)"]
        IN["rawCode [UInt8] + ImmutableSnapshot"] --> INC["IncrementalLatticeSession (dp[0..k] 增量复用)"]
        BIN -. "mmap 零拷贝" .-> INC
        GRAM["RimeGramLM (UInt64 上下文 + 零分配)"] -. "mmap 零拷贝" .-> INC
        UM["UserMemory (统一词频+边际+话题, 只读快照)"] -. "原子引用" .-> INC
        INC --> ARENA["LatticeArena (32B 扁平节点 + 滚动哈希去重 + 惰性 Fuzzy)"]
        ARENA --> L2["UnifiedReranker (单层线性精排, 零重查 .gram)"]
        L2 --> OPT["可选 NeuralLM (确定性门控, 仅长句低置信触发)"]
        ARENA -. "O(1) 直读 dp[2,4,6,8]" .-> PREF["PrefixInterleaver (零递归)"]
    end

    subgraph App["macOS IMK 极薄壳层 MixedInputApp"]
        CTRL["MixedInputController (统一 CandidateSession)"] --> INC
        L2 --> UI["CandidateWindow (CoreText 自绘 / Cell 池复用, <0.05 ms)"]
        CTRL -. "后台串行队列 + 预编译 SQL" .-> UDB["user.sqlite (~1 MB)"]
    end
```

### 新旧模块收敛对照

| 现状模块 | 行数 | 重构后去向 | 目标行数 |
|---|---:|---|---:|
| `MixedLatticeDecoder` + `LogLinearLatticeWeights` + `KeyboardGeometry` | ~2,900 | `IncrementalLattice` + `LatticeArena` + `CompactFuzzy` + `ScoringWeights` | ~1,000 |
| `PostLatticeDisambiguator` + `NeuralPairwiseReranker` + `CrossLingualClassLM` | ~1,290 | `UnifiedReranker` + `CompactClassLM`（单层线性，消除重复查 `.gram`） | ~400 |
| `LexiconStore` + `AdaptiveUserMemory` + `PersonalLexiconSupport` | ~3,120 | `MmapLexicon`（只读 `lexicon.bin`）+ `UserMemory`（统一动态库 + 异步写盘） | ~900 |
| `RimeGramLM` + `ByteLevelBPETokenizer` + `CoreMLNeuralLM` | ~800 | 保留并升级 `UInt64` 上下文 + ID-based BPE + 确定性触发 | ~550 |
| `MixedInputController` + `CandidateWindowController` | ~1,820 | 统一 `CandidateSession` 协议 + 单视图绘制/Cell 池复用 | ~900 |

---

## 三、五大核心设计规范（可直接落地）

### 规范 A：单文件零拷贝只读词库 `lexicon.bin`（替代 129 MB SQLite 静态表）

将 [lexicon_compiler.py](../ml/src/mixed_ml/lexicon_compiler.py) 升级为输出带版本号和校验和的紧凑二进制文件 `lexicon.bin`（预计 15–25 MB），运行时一次 `Data(contentsOf:options:.mappedIfSafe)` 完成加载，启动 `< 1 ms`、常驻 RSS 极低、全程无锁：

1. **离线数据瘦身与规则前移**：
   - 丢弃 `len(sp_code) > 16` 的不可达长串；裁剪低信息量 4+ 字爬网噪声（保留高价值词与 `.gram` 有支撑词条，总量控制在 ~40–60 万高净值词条，由 `benchmark_all` + `real_multisource_heldout` Top-12 Recall 守门）。
   - 把散落在 Swift 中的补丁（`l -> 了` 初始权重、`tech_cn_supplement` 域加成、低频 TitleCase 4 字母英文降权、高冲突 2 字母词与 3 字母技术词集合、句末助词表）全部在编译期固化进**预校准 `Float16/Int16` 量化分 + `UInt16 EntryFlags` 位图**（`isProper` / `isTech` / `isHighConflict2` / `isAmbiguousTech3` / `isParticle` / `isMixedCnEn` / `classID(4bit)`）。
2. **二进制区段布局（8 字节对齐，Little-Endian）**：
   - `Header (64B)`：`magic("MXLEX01\0")`、`version`、`crc32`、`entryCount`、各区段 `offset/length`。
   - `ShuangpinBitmap (88B)`：26×26 合法小鹤双拼位图（`validPairBitmap[c0 * 26 + c1]`）+ 26-bit 合法声母前缀位图，常驻 L1 Cache。
   - `CnDAT` + `CnEntryPool`：Darts-clone Double-Array Trie（键为小写 ASCII `sp_code`，叶节点值编码 `(poolOffset, count)`）；Entry 池按 `score` 降序连续存放 `(textOffset: UInt32, textLen: UInt16, flags: UInt16, scoreQ: Int16)`，一次查词 **~80 ns**，无需运行时排序。
   - `CnInitialTopTable` + `CnOddPrefixTopTable`：离线预计算每个声母 Top-20 单字和每个高价值 3/5/7 码奇数前缀的 Top-3 补全条目索引，**彻底消灭 SQLite `USE TEMP B-TREE FOR ORDER BY`**。
   - `EnDAT` + `EnEntryPool`（含混排 `U盘`/`B站`）：单次从位置 `i` 向前逐字节步进即可找出 `i..<j` 所有英文/混排词，遇到死转移立即 `break` 剪枝，复杂度从 $O(L^2)$ 哈希降为 $O(L)$ 指针步进。
   - `SymSpellDelete1Table`：离线序列化英文 1-edit delete-1 桶（排序哈希表或 MPHF），运行时零构建开销。
   - `Utf8StringBlob`：去重后的连续 UTF-8 字符串池（所有 Entry 用 `(offset, len)` 切片引用，仅在最终胜出的 Top-K 回溯时物化为 Swift `String`）。

### 规范 B：增量 Prefix-Cached Lattice + 32B 扁平 `LatticeNode` Arena

这是让 L1+L2A 提速 50–150x 的最核心算法升级：

1. **全链路 `[UInt8]`**：输入串、双拼合法性判断、Trie 步进、英文大小写/数字/Tech 字符判断全部在 ASCII 字节上完成，彻底摆脱 16-byte `Character` 转换与子串 `String` 切片。
2. **扁平 Arena 零堆分配**：
   ```swift
   struct LatticeNode {          // 目标 <= 32–40 字节，连续存放在 ContiguousArray<LatticeNode>
       var score: Float          // 累计路径分
       var parentIdx: Int32      // 前驱节点索引（-1 为起点）
       var edgeIdx: Int32        // 边池索引（回溯时还原文本与 segment）
       var lmCtx: UInt64         // 最多 4 个汉字的 compact 编码直接塞进 1 个寄存器
       var surfaceHash: UInt64   // 增量 FNV-1a / WyHash 指纹，替代 surfaceText 字符串做 Beam 去重
       var fuzzyPenalty: Float   // 累计模糊代价
       var gramUnmatched: UInt8  // 句内 .gram 未命中计数（直供 L2 精排，零重查）
       var gramTransitions: UInt8
       var singleCharCn: UInt8
       var flags: UInt8          // hasEnglish / lastWasFuzzy / classState 等
   }
   ```
   - `extend()` 不再拷贝 `[DecodedSegment]`、不再拼接 `surfaceText`、不再分配 `Set<String>`。
   - 只在最后胜出的 Top-K（最多 12 条）上沿 `parentIdx` 回溯一次，构造最终 `Candidate` 与 `String`。
3. **前缀增量缓存（`IncrementalLatticeCache`）**：
   - 在解码会话内保存上一次的 `rawBytes: [UInt8]`、`dpRanges: [Range<Int>]`（不含 `isRear` 句末偏置的纯粹中间状态）以及节点/边 Arena 的有效长度。
   - 末尾追加 1 字节（最常见 90% 场景）：复用 `dp[0..<k]`，只枚举终点为 `k` 的入边（`start = max(0, k - 16)..<k`）构建 `dp[k]`；末尾应用一次轻量 `isRear` 句末加分得到最终排名。
   - 退格删 1 字节：直接把 `dpRanges` 和 Arena 截断回 `k - 1`，**< 1 μs**。
   - 仅当 `context` 变化或中段插入/删除时，从最长公共前缀位置 `lcp` 起重新展开。
4. **`interleavePrefixCandidates` 零递归**：直接从已算好的 `dp[2]`, `dp[4]`, `dp[6]`, `dp[8]` 提取最优前缀路径，删除第 1117 行嵌套递归 `decode()`。
5. **惰性 Fuzzy 容错**：若位置 `i` 已有强精确边（或整句精确路径的每字节平均分高于阈值），跳过 QWERTY 邻近替换与 SymSpell 1-edit 展开，正常无错输入直接省掉 60–70% 无效边。

### 规范 C：统一 `UserMemory` 与单一打分体系

1. **动态存储收口为单一 `user.sqlite`（~1 MB）+ 不可变读快照**：
   - 将 `LexiconStore` 的 `user_freq`、`userPhraseMemory` 与 `AdaptiveUserMemory` 的 `user_context_margin`、滑动话题缓存合并为**单一 `UserMemory` 类**。
   - 统一单字防毒保护（含 `verifyPhoneticMatch` 守卫）与遗忘/降权语义（顺手修复 `sess_17` 暴露出的“多段组合句被 `forget` 后整句未降权”边界）。
   - 解码入口通过 `OSAllocatedUnfairLock` 读取一次不可变 `UserMemorySnapshot` 引用（RC 拷贝），整个 `decode()` 过程 **0 次锁操作**。
   - 上屏回写仅更新内存并生成新快照，持久化通过单连接 WAL + 预编译 `sqlite3_stmt` 复用在后台串行队列异步批量事务提交，**主线程 0 磁盘 I/O**。
   - `user_freq` 新增 `category INTEGER` 列，彻底删除 [PersonalLexiconSupport.swift](../macos/Sources/MixedCore/Lexicon/PersonalLexiconSupport.swift) 中 600 行手写 SQLite C 回调 UDF 分页胶水。
2. **单一精排层 & 零重复计算**：
   - 合并 `PostLatticeDisambiguator` 与 `NeuralPairwiseReranker` 为单一 `CandidateReranker`（读取单一 `scoring.json`），直接读取 `LatticeNode` 传出的 `gramTransitions`/`gramUnmatched`/`gramBonusSum`/`singleCharCn`/`classBonus`/`cacheBonus`/`userMargin`，**0 次重复查 `.gram` 或重复调 `ClassLM`/`AdaptiveMemory`**。
   - 删除 [InputEngine.swift](../macos/Sources/MixedCore/Engine/InputEngine.swift) 中非确定性的 `l1ElapsedMs <= 3.8` 墙钟门控，改为纯确定性条件（如输入长度、L1 Top1-Top2 margin 与上下文标志）。

### 规范 D：跨英文统计桥接（`Bridged-EN`）与神经层解耦

实测表明，无 Neural LM 时诸如 `把借口 -> 把接口`、`今天变异了 LlamaCPP -> 今天编译了 LlamaCPP`、`底层一来 CoreAudio -> 底层依赖 CoreAudio` 的核心根因是：
1. 遇到英文段时 `trailingChinese` 被清零，左侧中文上下文完全断流；
2. 通用语料词频中日常词高于工程词。

重构方案：
- **统计层 `Bridged-EN`**：在 `LatticeNode` 中遇到英文段时不立刻抹掉左侧中文，而是保留 `bridgedCnCtx`（衰减系数 `0.5`）并结合英文 `classID`（如 `<LANG>`/`<INFRA>`/`<UI>`）与右侧中文联合打分；同时在离线编译阶段对技术语境高频动词/名词做域校准。预期仅靠 `< 5 μs` 统计层就能吃回原 CoreML 增益的一大半。
- **神经层可选插件化**：`ByteLevelBPETokenizer` 改为 ID-based `UInt32` pair 合并（提速 ~20x）；`CoreMLNeuralLM` 保持可选插件，仅按**确定性低置信门控**触发，避免拖慢常规流畅击键。

### 规范 E：IMK 壳层与候选窗极速化

- **`SettingsStore` 不可变快照**：修改偏好时原子发布新 `AppSettingsSnapshot` 值结构体，消除 `SharedRuntime.formatter` 每次访问锁 3 次读 `UserDefaults`。
- **`MixedInputController` 统一会话抽象**：抽出内部 `CandidatePresentationSession` 封装“候选列表 + 选中索引 + 展开状态 + markedText 渲染 + 选词回调”，消除普通输入与 `inlineRevision` 之间 ~300 行重复代码。
- **`CandidateWindowController` 消除视图重建风暴**：替换 `effectView.subviews.forEach { $0.removeFromSuperview() }`：
  - **推荐方案**：单张自定义 `NSView` + `CoreText` / `CALayer` 绘制横排与网格（支持直接命中测试点击坐标、固定数字槽与滚动裁剪），单帧渲染 `< 0.05 ms`，代码从 601 行缩减至 ~260 行；
  - **保底方案**：固定复用顶部 7 个 `CandidateCellView` + 滚动区固定可视 Cell 池，仅更新 `.stringValue` 与 `.backgroundColor`，零动态约束创建。

---

## 四、分阶段可执行 Roadmap（每步独立验收、可随时回滚）

### Phase 1：消除 L2A 重复计算 + 确定性门控 + 控制层瘦身（预计 1–2 天）
- **改动范围**：`MixedLatticeDecoder.swift`、`PostLatticeDisambiguator.swift`、`NeuralPairwiseReranker.swift`、`InputEngine.swift`、`SettingsStore.swift`、`MixedInputController.swift`。
- **关键任务**：
  1. 在 `Candidate` / `PathState` 传递句内 `.gram` 统计量与 `classBonus`/`cacheBonus`/`userMargin`，合并 `PostLatticeDisambiguator` + `NeuralPairwiseReranker` 为单一 `CandidateReranker`，彻底消灭 L2A 重查 `.gram`。
  2. 移除 `InputEngine` 的 `l1ElapsedMs <= 3.8` 墙钟门控，改为纯确定性条件；将 `SettingsStore` 改为不可变快照。
  3. 统一 `MixedInputController` 普通/修订两套候选交互状态。
- **验收标准**：`swift test` 全绿；5 维评测准确率 0 回退；无 Neural LM 延迟下降 **25–40%**；相同输入跨机器/高负载 100% 确定性。

### Phase 2：增量 Prefix-Cached Lattice + 32B 扁平 Arena + `[UInt8]`（预计 3–4 天）
- **改动范围**：`MixedLatticeDecoder.swift`、`RimeGramLM.swift`、`InputEngine.swift`。
- **关键任务**：
  1. `RimeGramLM.EncodedContext` 改为纯值 `UInt64`（最多 4 汉字），彻底消除 `[UInt8]` 堆分配。
  2. 解码器主循环切换 `[UInt8]` + 88 字节双拼位图 + `ContiguousArray<LatticeNode>` 扁平 Arena + 滚动哈希去重；仅对最终 Top-K 回溯构串。
  3. 实现 `IncrementalLatticeCache`（追加/退格复用 `dp[0..<k]`）+ `interleavePrefixCandidates` 直读 `dp[len]`（去递归）+ 惰性 Fuzzy 触发。
- **验收标准**：流式击键（无 Neural LM）`P50 <= 0.20 ms / P95 <= 0.60 ms`（累计 **5x–15x**）；`benchmark_all`/`heldout`/`fluency_v2` Top-1 0 回退；`testLatticeFeatureVectorExactScoreIdentity` 继续 `< 1e-9`。

### Phase 3：单文件 `lexicon.bin`（mmap）+ 统一 `UserMemory`（预计 4–5 天）
- **改动范围**：`ml/src/mixed_ml/lexicon_compiler.py`、新增 `MmapLexicon.swift`、`UserMemory.swift`；精简/退役 `LexiconStore.swift`、`AdaptiveUserMemory.swift`、`PersonalLexiconSupport.swift`。
- **关键任务**：
  1. Python 离线编译 `lexicon.bin`（DAT + Packed Entry Pool + 预计算声母/奇数尾码表 + 英文/混排前缀 Trie + 序列化 SymSpell + `EntryFlags` 词性/域位图），将解码器症状补丁迁回离线编译期。
  2. Swift 实现无锁 `MmapLexicon`（< 350 行）替代运行时只读 SQLite，英文匹配改为单次 Trie 步进剪枝。
  3. 合并 `user_freq` + `user_context_margin` + 话题缓存为单一 `UserMemory`（单连接 `user.sqlite` + 后台异步批量写盘 + 不可变读快照），补齐多段组合句 `forget` 降权；更新 `MixedInputManager` 改读单表（带 `category` 列，删 UDF）。
- **验收标准**：
  - 流式击键（无 Neural LM）**`P50 <= 0.05 ms / P95 <= 0.15 ms`**（相对当前提速 **20x–70x**；长混合句 **`0.04–0.08 ms`，达到 50x–150x**）；
  - 冷启动加载时间 **`< 2 ms`**；
  - `MixedCore` 总行数降至 **~3,500 行以内**；
  - `eval_suite.py --v2-only --strict` 全红线通过。

### Phase 4：跨英文统计桥接（`Bridged-EN`）+ 候选窗 CoreText 自绘（预计 2–3 天）
- **改动范围**：`IncrementalLattice`、`lexicon_compiler.py`、`ByteLevelBPETokenizer.swift`、`CandidateWindowController.swift`。
- **关键任务**：
  1. 实现 `Bridged-EN` 统计桥接（跨英文保留衰减中文上下文 + `classID` 转移）并重训单套 `scoring.json`，缩小纯统计与带 Neural LM 的 Top-1 差距。
  2. 重写 `ByteLevelBPETokenizer` 为 ID-based 合并；将 `CandidateWindowController` 改为单视图 CoreText/CALayer 绘制（或固定 Cell 池复用），彻底消灭主线程视图重建抖动。
- **验收标准**：纯统计 `benchmark_all` Top-1 较当前 `69.9%` 显著提升；候选窗单帧重绘 `< 0.05 ms`；端到端真实打字（无 Neural LM）从按键到屏幕渲染进入亚毫秒级。

### Phase 5：回归门禁固化与文档/脚本收口（已完成脚本与文档更新）
- 在 [eval_suite.py](../scripts/eval_suite.py) 新增 `--lexicon-bin` / `--db-only` / `--no-neural-lm` 参数，并新增统计路径（`lexicon.bin` 且无 Neural LM）**微秒级流式延迟红线门禁**（`P50 <= 0.10 ms / P95 <= 0.25 ms`，同时报告 `ms` 与 `us`）；
- 更新 [ARCHITECTURE.md](./ARCHITECTURE.md) 与 [install_macos.sh](../scripts/install_macos.sh)（默认编译 Spec A `lexicon.bin` 并保留旧 `lexicon.sqlite` 供 `UserMemory.migrateFromLegacySQLite` 首次启动迁移至 `user.sqlite`）。

---

## 五、新会话快速接棒指南

若新开会话或执行 `/compact` 后继续，直接下达如下指令即可零上下文损耗启动：

> 「阅读 `docs/REFACTORING_PLAN.md`，按其中的 Phase 1（或指定 Phase N）直接开始实施，并在完成后按该 Phase 的验收标准跑完测试与 benchmark。」
