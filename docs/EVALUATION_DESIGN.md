# MixedInput 评测体系设计

> 状态：已实现（P0–P5，2026-12-20）。已整体替代旧 `eval_suite`（Dim 1–9 + Tier-1/2/3 门限），核心实现位于 [ml/src/mixed_ml/eval/](../ml/src/mixed_ml/eval/)、统一入口 [scripts/eval.py](../scripts/eval.py) 与数据集目录 [ml/data/eval/](../ml/data/eval/)。

## 1. 为什么重写

旧体系的结构性问题（不是调参能修的）：

| 问题 | 证据 |
|---|---|
| 指标过多、无主次 | 9 个维度、数十个数字，无法回答"这次到底变好没有" |
| 对比门限无统计依据 | `Dev Top-1` 门限 −0.5pp，在 128 条集合上单条翻转即触发；`fluency_v2` 280 条中 2 条翻转即报 REVIEW |
| 封箱集被反复使用 | 10 天内 9 次 milestone 运行，并按其结果挑选模型版本，Dim 6–9 已不再是一次性测试 |
| 公开语料存在预训练泄漏 | ChiEngMixBench / lfang1 / 维基可能在 Hunyuan 预训练语料内 |
| 延迟测量不稳 | 同一引擎 Dim 1 P50≈19ms、Dim 2 流式≈10ms；无电源/温度控制，P95 门频繁误报 |
| "heldout" 不独立 | `benchmark_heldout` 是 `benchmark_all` 的子集，且每天在 quick 中被查看 |
| 单一标准答案 | `简洁/简捷`、`zd→在/再` 等无上下文歧义被记为错误 |
| 测试与评测混杂 | Formatting 100%、Monotonicity 100% 本质是契约测试，却以百分比形式占用评测报告 |
| 真实使用日志不可算率 | `friction_log.jsonl` 只记录"失败事件"（分子），无总上屏数（分母），无引擎/模型版本 |

## 2. 设计原则

1. **一个主指标**：用户为打出目标文本付出的额外操作。其余数字只作诊断，不放行/阻断。
2. **测试归测试，评测归评测**：确定性行为写成 XCTest 契约，失败即红，不出百分比。
3. **统计先行**：所有对比是逐句配对、文档级 bootstrap 置信区间；样本量按可检出效应设计。
4. **一次性测试集**：里程碑测试集每次新生成，用完即并入开发池，结构上杜绝"看多了"。
5. **真实使用是最终裁判**：离线指标的提升若长期不能在真实使用统计中体现，说明代理指标失效。
6. **走真实路径**：离线评测驱动 `InputSessionHost`（与输入法同一会话路径），而不是裸解码调用。

## 3. 主指标：保守用户模拟

### 3.1 保守用户规则（确定性）

输入：一篇文档 = 有序子句序列；每个子句含目标文本 `expected`、金标准分词 `segments`（中文词 / 英文 token）及完整双拼码。

对每个子句：

1. **整句输入**：按金标准完整双拼码输入（不用简拼、不打错字）。
2. **只看首屏**：扫描首屏前 `K=7` 个候选（与 UI 首行及旧指标 `FirstPage@7` 对齐，作为参数可调）。
   - 规范化后命中目标 → 选择（rank 1 = 空格，rank 2–7 = 数字键）。
3. **前缀上屏**：首屏无完整目标，但存在"目标的正确前缀"候选 → 选最长的正确前缀上屏，剩余码回到第 2 步。
4. **逐词回退**：仍无可用候选 → 删除剩余码，按金标准分词逐词重新输入，每个词按第 2 步处理；单词首屏未命中时最多翻 2 页。
5. **不可达**：单词翻页后仍未命中 → 记为不可达，按固定罚分（该词码长）计入，跳过。

保守用户**从不上屏错误文本**（逐项核对首屏），因此旧指标中的"灾难性错误"在此对应"不可达"。

### 3.2 指标定义

- 理想操作数 `ideal` = 完整码键数 + 每子句 1 次上屏。
- 实际操作数 `actual` = 全部按键 + 选择 + 翻页 + 删除 + 重打。
- **主指标 EA/100c**（Extra Actions per 100 chars）= `100 × Σ(actual − ideal) / Σ 目标字符数`，越低越好。
- 辅助（诊断，不门控）：子句一次成功率（≈旧 Top-1）、首屏命中率、前缀上屏率、逐词回退率、不可达率。

### 3.3 上下文与记忆

- 上下文 = 本文档中模拟已上屏的真实文本（real chain），App 先验取文档元数据。
- **`UserMemory` 每篇文档重置**：文档内学习效果计入主指标；跨文档无状态，保证逐文档独立、可 bootstrap。
- 遗忘、撤销、App 隔离等记忆语义改为契约测试（见 §4 Test 层）。

### 3.4 标注规范化

比较前统一经过同一规范化函数：大小写策略、全/半角、中英间空格、标点宽度。仍存在合法歧义的位置在数据中标注 `accept: [...]` 可接受集合，命中任一即算命中。

### 3.5 护栏（硬门，不作优化目标）

- **纯中文误劫持**：目标不含拉丁字母的子句，首屏 rank 1 出现拉丁字母的比例。门限：95% 上置信界 ≤ 1.0%，且相对基线单侧配对检验不显著变差。
- **不可达率**：相对基线单侧配对检验不显著变差。

## 4. 三级评测

| 层级 | 命令 | 时长预算 | 内容 | 判定 |
|---|---|---|---|---|
| Test | `python3 scripts/eval.py --profile test --strict` | ≤ 1 min | 契约测试（`swift test`）+ 300 句冒烟 + A/A 确定性（需已存在基线） | 任一契约失败、缺少基线或冒烟崩溃即红 |
| Dev | `python3 scripts/eval.py --profile dev --strict` | ≈ 1–1.5 min | 2,000 句开发集主指标 + 诊断切片（可选 `--with-diagnostics`，需已存在基线） | 缺少基线报错；主指标置信区间三态判定 |
| Milestone | `python3 scripts/eval.py --profile milestone --holdout <path> --baseline-report <base.json> --run-rime --strict` | ≈ 20–30 min | 新鲜测试集（新旧版本配对）+ 性能台 + 真实使用报告 + Rime 对照 | 发版决策（必须提供独立基线，禁止静默自比） |

### 4.1 Test 层

- **契约测试（XCTest，进 `swift test`）**：预编辑串保真、候选单调、格式化与标点（迁移现 `benchmark_formatting.jsonl` 为参数化用例）、记忆语义（迁移现 `benchmark_sessions.jsonl` 中遗忘/撤销/App 隔离/单次纠正场景）、XPC 协议往返。全部为确定性断言。
- **冒烟**：从开发集分层抽取固定 300 句跑保守用户，只检查"能跑完 + 主指标未崩坏（> 基线 +50%）"。在 `--strict` 模式下，若 `ml/artifacts/eval/dev_baseline.json` 不存在且未传 `--compare` / `--no-compare`，会在回放前快速报错退出（退出码 `2`）；若传入的 `--compare` 无法匹配冒烟子集，则 `Baseline Required` 门禁记为 `FAIL`（退出码 `1`）。
- **A/A 确定性**：同一构建对冒烟集跑两次，首屏 `K` 个候选必须逐字一致；不一致说明引擎存在非确定性，后续所有配对比较失去前提（现状与修复见 §8.1）。

### 4.2 Dev 层

- **规模**：约 2,000 子句 / 约 250 篇文档。依据见 §6。
- **耗时（基于 2026-12-18 实测）**：旧 static 模式 2,000 句单进程 67.5s，其中正式解码仅 28.8s（均值 14.4ms/句），其余主要花在 `simulateKSPCAndActionCost` 对每句的重复解码上。保守用户复用首次整码解码结果，仅首屏未命中的子句（约 25%）追加解码，平均约 1.3 次解码/子句 ≈ 19ms，2,000 句约 40s；流式子集 200 句约 40s；加载约 10s。
- **并行**：同一数据 2 进程 52.6s（1.28×）、4 进程 48.0s（1.41×），ANE 是共享瓶颈（Stage-2 重打分约 7.6ms/次）。Dev 质量评测默认 2 进程分片；**延迟测量一律单进程**，避免测到资源争用。不采用 CPU 跑重打分模型：数值路径与线上 ANE 不同，且单次更慢。
- **基线**：固定一份已接受版本的逐句结果 JSON（`ml/artifacts/eval/dev_baseline.json`，位于 `.gitignore` 忽略目录），对比时不重跑基线。开发集版本（内容哈希）变化时必须重建基线。
  - **新环境首次建立基线**：`python3 scripts/eval.py --profile dev --pin-baseline --no-compare`（亦可在基线尚不存在时执行 `--profile dev --strict --pin-baseline`）。
  - **严格回归门禁**：`--strict` 模式下未传 `--no-compare` 时强制要求基线存在（默认 `ml/artifacts/eval/dev_baseline.json` 或 `--compare <baseline.json>`），缺失时在回放前直接报错退出（退出码 `2`），防止静默跳过配对门禁。日常探索性无基线调试可不加 `--strict` 或显式传 `--no-compare`。
- **报告**：主指标 Δ 及 95% CI、护栏、变化最大的若干条（变好/变坏）、诊断切片表（不门控）。
- **流式子集**：200 句逐键输入，报告 rank-1 抖动率与逐键延迟分布，仅诊断。保守用户只看整码后的首屏，抖动不进入主指标。

### 4.3 Milestone 层

1. **新鲜测试集与强制基线校验**（§5）：约 3,000 子句。**新旧两个版本在同一份新数据上配对运行**，因此必须提供 `--baseline-report <precomputed.json>`，或至少指定 `--baseline-bench-bin`、`--baseline-lexicon-bin`、`--baseline-models-dir` 中与候选规范化路径不同的资产（保留可复现的上一版本 Git tag + 模型 `manifest.json` 归档）。若未提供基线或基线资产路径与候选完全一致，CLI 会在记录封箱访问日志与运行回放前直接拒绝并退出（退出码 `2`），防止无效自比消耗一次性封箱集；仅在本地流水线演练时可通过 `--allow-self-baseline` 显式豁免（报告 JSON 与 Markdown 顶栏将显著标出 `self_baseline` 警示）。
2. **性能台**：真实 XPC 路径（`--mode interaction`），指标为候选绘制延迟 P50/P95、超一帧（16.7ms）比例、冷启动首键、引擎 RSS。前置条件自动检查：接电源（`pmset -g batt`）、无热降频（`pmset -g therm`）、低负载；不满足则拒绝运行。重复 5 次取中位数，并与基线的 5 次分布比较。预算按实测分解制定（Stage-2 重打分 P50 ≈ 7.6ms 已占主要部分），不设不可达目标。
3. **真实使用报告**（§7）：两次发版之间的真实使用率指标，按引擎/模型版本分组。
4. **外部对照**：通过 `--run-rime` 直接驱动 `rime_anchor.py` 与 `ml/tools/rime_eval.c`（可选 `--rime-bin`、`--rime-schema`、`--rime-shared-dir`、`--rime-user-dir`，或传入预生成的 `--rime-results <json>`），在同一保守用户与同一测试集上跑 Rime 小鹤双拼并输出 `MixedInput − Rime` 相对成本。当本机未编译 `ml/build/rime_eval` 或缺少 librime 词库时优雅降级为 `available: false` 并记录原因，不阻断发版门禁。
5. 运行结束后，测试集并入开发池归档，下次里程碑重新生成。

## 5. 数据

### 5.1 统一数据格式

```json
{"doc_id": "d0001", "domain": "tech", "source": "github_issue", "date": "2026-11-30",
 "app_prior": "balanced",
 "clauses": [
   {"expected": "用 SwiftUI 写一个悬浮候选窗",
    "segments": ["用", "SwiftUI", "写", "一个", "悬浮", "候选窗"],
    "raw_code": "ysswiftuixpyigexrfuhzxril",
    "accept": []}
 ]}
```

单句数据视为单子句文档。

### 5.2 Milestone 新鲜测试集生成

- **时间窗口**：只取"上一次里程碑之后"且"晚于模型训练数据截止日"的文本。
- **来源**（复用 `collect_github_corpus.py`、`collect_community_corpus.py`、`corpus_fetch.py`）：技术（GitHub issue/discussion）、社区口语、新闻/新条目百科、非 IT 领域，按固定配额分层。
- **去重**：与训练集、开发池、词库热词做规范化文本 + `raw_code` 的 n-gram 近似重复检测，命中即丢弃。
- **击键生成审计**：多音字使用带上下文的转换；每次抽样 100 句人工核对 `raw_code` 与 `segments`。
- **封箱纪律**：生成脚本只输出汇总统计和内容哈希，不打印句子；运行访问计数写入日志。

### 5.3 现有数据迁移

| 现有数据 | 去向 |
|---|---|
| `benchmark_all` / `heldout` / `real_pain` / `wild_blind` / `real_multisource_heldout` / `benchmark_sealed_ood` / `benchmark_paragraphs` / `benchmark_cn_hijack_guard` | 合并 → 去重（含与 `real_multisource_train` 去重）→ 开发池；按领域 × 类别分层抽 2,000 句作为 Dev 集，其余归档 |
| `benchmark_paragraphs` | 天然文档结构，优先进入 Dev |
| `benchmark_cn_hijack_guard` 类别体系 | 保留为护栏诊断切片 |
| `benchmark_fluency_v2`（容错） | 保守用户不打错字；保留 200 句作为 Dev 诊断切片"容错"，不进主指标 |
| `benchmark_formatting` / `benchmark_sessions` | 迁移为 XCTest 契约 |
| `wild_noisy`（Dim 7） | 降为容错诊断切片的数据增强来源 |
| ChiEngMixBench / lfang1（Dim 9） | 预训练泄漏风险，仅在 Milestone 作为诊断附录 |
| `personal_replay.jsonl` | 见 §7.3，仅作诊断 |

## 6. 统计与判定

- **配对单位**：子句；**重采样单位**：文档（cluster bootstrap，2,000 次）。
- **三态判定**：Δ 的 95% CI 整体低于 0 → 改进；整体高于 0 → 回归；跨 0 → 无显著变化。实用显著阈值 δ 在首轮 A/A 与历史数据上标定后写入配置。
- **样本量依据**：以今天两次 milestone 的逐句结果估计，两版本间不一致的比例约 5%（`wild_blind` 2,000 条中 97 条）。80% 功效、α=0.05 下：
  - Dev 2,000 句：二值一次成功率可检出约 **1.4pp**；连续型 EA/100c 方差更小，检出能力更强。
  - Milestone 3,000 句：约 **1.1pp**。
  - 这是 Dev 规模受时长约束的已知代价：更小的效应交给 Milestone 判断。
- **诊断切片不门控**，因此无需多重比较校正。

## 7. 真实使用统计

### 7.1 现状

`FrictionLogger`（`macos/Sources/MixedCore/Context/FrictionLogger.swift`）在用户主动开启后记录 `non_top1_select`、`backspace_retype`、`forget_candidate`、`multi_step_compose` 事件，本机已累积 1,763 条（2026-12-06 起）。存在的缺陷：

1. **只有分子**：没有总上屏次数和字数，算不出任何比率。
2. **没有版本标记**：无法把变化归因到某个引擎/模型版本。
3. **Schema 漂移**：日志中有 `punctuation_flip` 类型，当前枚举已删除该类型，旧日志解码有风险。

### 7.2 补充：按日聚合计数（不含文本）

新增 `usage_daily.jsonl`，按 `(日期, 引擎构建哈希, 模型 manifest 哈希, app_prior)` 聚合：

- 上屏次数、上屏字数、上屏候选位置直方图（1 / 2–7 / 翻页后）、前缀上屏次数
- 上屏后 5 秒内退格改字次数、翻页次数、遗忘次数
- `schema_version`

派生指标：真实非首选率、真实上屏后修正率、真实 EA/100c 近似。按版本分组并附置信区间；跨版本比较受内容分布漂移影响，作为趋势参考。

### 7.3 `personal_replay.jsonl` 的定位

它只来源于失败事件，存在选择偏差和均值回归（过去的失败点，下一版"自然"变好的概率偏高），且可能已在调参中被看过。因此只作 Dev 诊断切片"历史痛点修复率"，并只纳入晚于当前模型构建时间的事件。

## 8. 实现分期（P0–P5 均已完成）

| 阶段 | 状态 | 内容 |
|---|---|---|
| P0 | 已完成 | **修引擎非确定性（§8.1）**；`mixed-bench --mode replay`：驱动 `InputSessionHost` 实现保守用户，逐句输出 JSONL；文档数据格式与 `ml/data/eval/` 迁移脚本；A/A 确定性检查 |
| P1 | 已完成 | 聚合器 `ml/src/mixed_ml/eval/`（纯标准库）：EA/100c、护栏、cluster bootstrap、Markdown/JSON 报告；`test` / `dev` profile 与基线固定 |
| P2 | 已完成 | Formatting / Sessions 迁移为 XCTest 契约（`FormattingContractTests`、`SessionContractTests`） |
| P3 | 已完成 | 引擎内 `usage_daily.jsonl` 计数与 `--usage-only` 报告；修复 `FrictionEventType` schema 漂移 |
| P4 | 已完成 | Milestone：新鲜测试集生成流水线（`holdout_builder.py`）、上一版本复现运行、性能台（`perf_bench.py`）、Rime 对照（`rime_anchor.py`） |
| P5 | 已完成 | 删除旧 `eval_suite`、退休的 `MixedBenchCLI` 模式与 `v2` 版本化命名，更新 `AGENTS.md` 中的评测命令与纪律 |

### 8.1 引擎非确定性（P0 前置）

**现象（2026-12-18 实测）**：同一构建、同一 2,000 句 `benchmark_wild_blind`，单进程连跑两次，6 句的候选列表不一致；2 进程、4 进程分片相对单进程分别有 9 句、4 句不一致。三组对比 Top-1 均完全一致，差异只出现在列表靠后位置。

**影响**：旧指标只看 Top-1，因此未暴露；保守用户扫描首屏 `K=7`，尾部抖动会直接进入逐句配对比较，制造假的"变好/变坏"。

**排查方向**：

1. 依赖墙钟时间的逻辑：重打分批次预算、fallback 等待、异步结果截止时间等，在负载波动下改变进入候选池或重打分的集合。
2. 同分候选排序不稳定：排序未带确定性的次级键（如原始 rank、文本字典序）；`Dictionary` / `Set` 遍历顺序在进程间随机化。
3. ANE 数值：同输入多次推理是否逐位一致（可单独对重打分模型做重复推理比对）。

**根因（已修复）**：Stage-1 解码器模型输出逐位一致（同文本的解码器得分与重打分得分在多次运行间差值为 0）。不确定性来自束搜索剪枝：`NeuralEngine+BeamDecoder.swift` 对 `Dictionary.values` 只按分数排序，而同音字候选（如 `妙时` / `妙视`）分数完全相同，平局顺序取决于 Swift 每个进程随机的哈希种子；平局跨越束宽截断线时，连候选集合都会改变。修复方式：`BeamHyp.ranksBefore` 提供全序（分数降序 → 文本 → `inCnCont` → `pendingInit`），尾部补全排序按频率序号打破平局；新增 `DecoderPropertyTests.testBeamHypRanksBeforeIsTotalOrderUnderShuffle`。

**修复后验证**：2,000 句单进程连跑 3 次、2 进程分片，完整候选列表 0/2,000 不一致；相对修复前 Top-1 无变化，仅 8 句尾部顺序变化。

**完成标准**：

- 评测模式下（可由 bench 显式关闭墙钟预算，或改为按计数的确定性预算），同一构建对 2,000 句连跑 3 次，首屏候选逐字一致率 100%；
- 2 进程分片结果与单进程逐字一致；
- 若根因是线上需要保留的时间预算，评测模式与线上模式的差异须在报告指纹中显式记录。

## 9. 已确认项与后续参数标定

- **`K=7`（已确认）**：已从 [CandidateWindowController.swift](../macos/Sources/MixedInputApp/CandidateWindowController.swift) 确认 `CandidateWindowController.pageSize = 7`（首行可见数 `firstRowSize` 在长候选宽度受限时自适应收缩，上限为 `pageSize = 7`）；`ConservativeUserPolicy` 与 `ReplayMode` 默认固定 `pageSize = 7`、`maxPages = 3`。
- 实用显著阈值 δ 的取值，在历史数据与持续版本对比中标定。
- 每次运行 Milestone 时按实际节点传入新鲜测试集的来源配额与模型训练数据截止日。
