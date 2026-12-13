# 评测体系反记忆化升级方案

> 背景：现有手写评测集（`benchmark_all`、`benchmark_heldout`、`benchmark_fluency_v2`、`benchmark_real_pain`、`benchmark_sessions`）已在多轮调参和消融中被反复审阅，逐渐退化为“回归护栏”；即便是 2,000 题的 `benchmark_wild_blind.jsonl`，在单句 Exact Match 口径下也存在大小写标注噪声、同源分布偏窄、缺少野生带噪与整段连续上下文等盲区。本方案旨在建立一套**不可背诵、零泄漏、贴近真实打字形态**的下一代评测体系。

---

## 一、评测集分层与隔离规则

将所有数据集明确划分为三层，避免“对着测试集修特例”：

| 层级 | 数据集 | 定位与使用规则 |
| :--- | :--- | :--- |
| **Core · 回归护栏（Regression Guards）** | `benchmark_all` (296)、`benchmark_heldout` (128)、`benchmark_fluency_v2` (280)、`benchmark_real_pain` (170)、`benchmark_sessions` (60)、`benchmark_formatting` (282)、`benchmark_cn_hijack_guard` (320) | 对应 `scripts/eval_suite.py --profile quick`；日常开发与 CI 必跑，防止低级功能回退与中文误抢；**不再用来证明泛化能力提升** |
| **Dev · 公开开发集（Dev / Error Analysis）** | `real_multisource_train` (15,914)、`real_multisource_heldout` (999)、`benchmark_wild_blind` (2,000) | 对应 `scripts/eval_suite.py --profile dev`（默认）；允许抽样做错因分析、特征权重训练与消融实验，工具层严格隔离不碰封箱集 |
| **Blind · 封箱盲测集（Sealed Lockbox）** | `benchmark_sealed_ood.jsonl` (~3,000 题)、`benchmark_paragraphs.jsonl` (149 段)、随机种子 `Wild-Noisy` 动态考卷、外部学术双语（Dim 9 `ChiEngMixBench` + `lfang1`）、纯本地私有 `personal_replay.jsonl` | 对应 `scripts/eval_suite.py --profile milestone`（或 `--profile external` 单独复核外部集）；**严禁打印单题错例、严禁参与任何训练/调参**；仅在里程碑验收时跑一次聚合得分 |

---

## 二、评分指标升级

在 [scripts/eval_suite.py](../scripts/eval_suite.py) 与 `macos/Sources/MixedBenchCLI/` 评测模式文件（[StaticMode.swift](../macos/Sources/MixedBenchCLI/StaticMode.swift)、[StreamingMode.swift](../macos/Sources/MixedBenchCLI/StreamingMode.swift)、[SessionMode.swift](../macos/Sources/MixedBenchCLI/SessionMode.swift)、[ParagraphMode.swift](../macos/Sources/MixedBenchCLI/ParagraphMode.swift)、[FormattingMode.swift](../macos/Sources/MixedBenchCLI/FormattingMode.swift)）中补充两项关键指标，与原有 `Strict Top-1` 并列报告：

1. **`Case-Insensitive Top-1`（语义精确匹配）**
   - 对比 `expected` 与 `predicted` 时忽略英文部分大小写差异（保留中文精确匹配与盘古空格校验），剥离原帖作者随手大写（如 `Bug` vs `bug`、`Alt` vs `alt`）带来的标注噪声（在 `benchmark_wild_blind` 未进 Top-5 错题中此类差异占比达 37%）。
2. **`CER`（Character Error Rate，字符错误率）**
   - 基于编辑距离计算整句字符级错误率：$\text{CER} = \frac{S + D + I}{N}$，区分“20 字错 1 字（5%）”与“20 字错 8 字（40%）”，比二值 0/1 Exact Match 更灵敏，且极难通过针对短句打补丁刷高。
3. **封箱模式保护（`--sealed`）**
   - 对封箱集强制关闭单题预测日志、错例抽样与 `--verbose-fp` 明细输出，仅输出按领域/类别汇总的聚合统计表。

---

## 三、新增评测维度与数据来源

### 1. 跨领域、时间切分封箱盲测集（`ml/data/benchmark_sealed_ood.jsonl`，目标 ~3,000 题）

构建独立采集脚本 `ml/src/mixed_ml/build_sealed_ood.py`，强制与现有全部 9 份数据集做 **归一化文本 + `raw_code` 双重零重叠校验**，且**全部零热词（`hotwords: []`）**，覆盖以下全新语料源：

| 领域子集 | 目标题量 | 数据来源（已验证本机可免费直连） | 重点检验能力 |
| :--- | :---: | :--- | :--- |
| **2025–2026 新鲜技术混输** | ~750 | `gh api` 按 `created:>2025-06-01` 抓取近期新建中文活跃仓库 Issue / PR 评论 | 时间切分零泄漏、新工具/新模型词、真实程序员中英混输 |
| **日常口语 / 多轮短句** | ~750 | HuggingFace Datasets Server API：`LCCC`（清华多轮对话）、`COIG-CQIA` 未用子集（`tieba`） | 短句高频词、自然口语省略与上下文承接 |
| **百科与专名混排** | ~600 | 中文维基百科随机摘要 API / `pleisto/wikipedia-cn-20230720-filtered` | 人名、地名、外文专名中英混排与长句切分 |
| **非 IT 专业领域（医疗/财经/法律/新闻）** | ~600 | HuggingFace Datasets Server API：`COIG-CQIA`（`medical` / `finance`）、`Huatuo26M-Lite`、`THUCNews` | 检测是否过度偏向程序员语境、反噬通用中文 |
| **现代科技长文与数码生活** | ~300 | 阮一峰《科技爱好者周刊》GitHub 浅拷贝（按新期号筛选）、少数派公开 RSS | Apple / 软件工具 / 数码日常中英混输 |

### 2. 随机种子野生带噪压力测试（`Wild-Noisy`，动态生成）

- **原理**：不写死固定错别字题库，而是在评测运行时从干净野生语料按指定 `--noise-seed` 实时注入真实键盘扰动（QWERTY 物理邻键误触、双拼相邻键换位、低概率漏键，约 5%–8% 扰动率）。
- **价值**：更换 `--noise-seed` 即得到一套全新考卷，彻底消除模糊纠错规则对 `benchmark_fluency_v2` 的过拟合风险；同时统计 **带噪纠错恢复率（Recovery Rate）** 与 **干净原句误纠率（False-Correction Rate）**。

### 3. 整段连续多句评测（`ml/data/benchmark_paragraphs.jsonl`，100–200 段）

- **数据形态**：从阮一峰周刊、维基百科段落、以及 `LCCC` / GitHub 多楼层回复中抽取 100–200 段连续 5–10 句的完整段落（不拆成孤立单句）。
- **评测模式**：在 `mixed-bench` 新增 `--mode paragraph`：
  - 按段落顺序逐句解码；
  - 将前文实际输出（同时对照金标准前文，量化错误传播）实时喂入 `context.precedingText` 并调用 `observeTopicText` 更新 `TopicCache`；
  - 汇总段落级 Top-1、CER、首句 vs 后续句准确率变化（验证上下文与 `TopicCache` 的真实正向贡献）。

### 4. 私有个人真实摩擦回放（`~/Library/Application Support/MixedInput/personal_replay.jsonl`，纯本地不进 git）

- 维持菜单栏摩擦日志（`friction_log.jsonl`）→ [scripts/export_local_replay.py](../scripts/export_local_replay.py) 闭环；
- 可选提供纯本地脚本，从个人笔记/Markdown 或自有仓库提交记录中在 `~/Library/Application Support/MixedInput/` 下现场生成私有盲测集，全程不触碰 git 工作区。
- 另提供外部学术中英混输评测适配器（`ChiEngMixBench` + `lfang1/CodeSwitchingResearch`，原始数据不入库），详见 [EXTERNAL_BENCHMARKS.md](EXTERNAL_BENCHMARKS.md)。

---

## 四、分步实施计划

1. **Step 1 · 指标与评测引擎升级（无数据依赖，立即可做）**
   - 在 `MixedBenchCLI` 各模式文件（[StaticMode.swift](../macos/Sources/MixedBenchCLI/StaticMode.swift)、[StreamingMode.swift](../macos/Sources/MixedBenchCLI/StreamingMode.swift)、[SessionMode.swift](../macos/Sources/MixedBenchCLI/SessionMode.swift)、[ParagraphMode.swift](../macos/Sources/MixedBenchCLI/ParagraphMode.swift)）与 [eval_suite.py](../scripts/eval_suite.py) 中接入 `Case-Insensitive Top-1`、`CER`、`--sealed` 静默模式，以及 `Wild-Noisy` 动态加噪（支持 `--noise-seed`）。
2. **Step 2 · 多源封箱盲测集采集（`build_sealed_ood.py`）**
   - 实现 HuggingFace Datasets Server API、2025–2026 GitHub 时间切分、维基百科 API、阮一峰周刊浅拷贝采集器，产出 `benchmark_sealed_ood.jsonl`（~3,000 题）并通过自动化零重叠校验单测。
3. **Step 3 · 整段连续多句评测（`--mode paragraph`）**
   - 产出 `benchmark_paragraphs.jsonl`（100–200 段）并在 `mixed-bench` / `eval_suite.py` 接入段落级连续上下文与 `TopicCache` 评测。
4. **Step 4 · 首次封箱基准存档（历史归档 · Legacy Lattice 时期）**
   - 在当时基线（词库二进制格式 v1 `Lexicon Binary v1` + 万象 `.gram` + 旧版 CoreML ANE 语境重打分）上跑一次完整新体系基线，作为后续架构演进的参照线。

---

## 五、首次 8 维度反记忆化基线存档（2026-12-08，历史归档基线 · Legacy Lattice 时期）

> **历史归档配置（Legacy Lattice 时期）**：词库二进制格式 v1（`Lexicon Binary v1`，魔数 `MXLEX01`）`lexicon.bin`（`67 MB`）+ `wanxiang-lts-zh-hans.gram`（`366 MiB`）+ 当时旧版 `25 MB` INT8 CoreML ANE 语境重打分模型；执行 `eval_suite.py`（对应现行 `--bench-only --include-sealed --include-paragraphs --wild-noisy-seed 20261209 --wild-noisy-limit 500`）；当时单测 `Swift 75/75`、`Python 25/25`（含全部 11 份数据集零重叠校验）全绿。以下封箱数据（Dim 6 / Dim 8）仅记录聚合指标。

### 5.1 跨层级总览（历史归档 `Legacy Lattice` 全量模式）

| 层级 / 维度 | 数据集（题量） | Stat (Full) Top-1 / CI-Top1 / CER | CoreML ANE Top-1 / CI-Top1 / CER | ANE 增益（Top-1 / CER） |
| :--- | :--- | :---: | :---: | :---: |
| **Core · 回归护栏** | `benchmark_all` (296) | 77.0% / 80.4% / 3.71% | 83.4% / 87.2% / 2.72% | `+6.4 pp` / `-0.99 pp` |
| **Core · 回归护栏** | `benchmark_heldout` (128) | 78.1% / 82.0% / 4.00% | 85.2% / 89.1% / 2.71% | `+7.1 pp` / `-1.29 pp` |
| **Core · 回归护栏** | `benchmark_real_pain` (170) | 81.2% / 81.2% / 10.25% | 85.3% / 85.3% / 7.60% | `+4.1 pp` / `-2.65 pp` |
| **Core · 容错护栏** | `benchmark_fluency_v2` (280) | 81.1% (CN-FPR 0.0%) | 87.9% (CN-FPR 0.0%) | `+6.8 pp` |
| **Core · 会话/格式** | `sessions` (60) / `formatting` (240) | **60/60 (100%)** / **240/240 (100%)** | 53/60 (88.3%) / **240/240 (100%)** | Stat 模式 `7/7` 红线门禁 **PASS** |
| **Dev · 公开开发集** | `benchmark_wild_blind` (2,000) | 60.8% / 67.6% / 8.89% | 64.5% / 71.6% / 7.71% | `+3.7 pp` / `-1.18 pp` |
| **Blind · Dim 6 封箱 OOD** | `benchmark_sealed_ood` (3,000) | **58.7% / 63.2% / 9.70%** (CN-FPR 1.0%) | **64.0% / 68.8% / 8.01%** (CN-FPR 0.5%) | **`+5.3 pp` / `-1.69 pp`** |
| **Blind · Dim 7 动态带噪** | `wild_noisy` (`seed=20261209`, 500) | Noisy **11.5%** (CER 33.27%) · Guard误纠 **0/125** | Noisy **13.6%** (CER 31.22%) · Guard误纠 **0/125** | **`+2.1 pp` / `-2.05 pp`** |
| **Blind · Dim 8 连续段落** | `benchmark_paragraphs` (149段 / 1,082句) | Real **68.9%** / CI **70.1%** / CER **6.76%** | Real **75.6%** / CI **77.3%** / CER **4.69%** | **`+6.7 pp` / `-2.07 pp`** |

- **流式延迟红线（`benchmark_heldout` 1,961 键）**：Stat 模式 P50 `85.0 us` / P95 `196.3 us` / P99 `253.5 us`（`100%` Preedit Fidelity、`100%` Monotonicity）；CoreML ANE P50 `2.80 ms` / P95 `4.07 ms` / P99 `5.00 ms`。

### 5.2 Dimension 6 — 封箱跨领域 OOD 分领域明细（3,000 题，零重叠，零热词）

| 领域 | 题量 | 统计 Top-1 / CI-Top1 / CER | ANE Top-1 / CI-Top1 / CER | Top-5 天花板 | ANE CN-FP |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `colloquial` | 750 | 67.2% / 70.1% / 7.58% | 69.5% / 72.3% / 7.15% | 80.8% | 4/613 (0.7%) |
| `non_it_domain` | 600 | 70.7% / 73.0% / 6.79% | 72.8% / 75.0% / 6.25% | 85.5% | 0/513 (0.0%) |
| `tech_2025_2026` | 750 | 49.5% / 55.9% / 10.18% | **59.1% / 66.4% / 7.31%** | 67.3% | 1/165 (0.6%) |
| `tech_editorial` | 300 | 62.3% / 71.3% / 8.01% | **70.3% / 80.3% / 6.03%** | 81.3% | 0/66 (0.0%) |
| `wiki_encyclopedia` | 600 | 45.7% / 50.0% / 14.95% | **51.2% / 55.7% / 12.71%** | 60.3% | 3/416 (0.7%) |

### 5.3 Dimension 7 — 动态随机种子野生带噪（`seed=20261209`，`benchmark_wild_blind` 抽样 500 题）

| 切片 | 题量 | 统计 No-Fuzzy → Full (Top-1 / CER) | ANE No-Fuzzy → Full (Top-1 / CER) |
| :--- | ---: | :---: | :---: |
| Perturbed (Noisy) | 375 | 0.3% → **11.5%** (`+11.2 pp`) · CER 51.43% → **33.27%** | 0.3% → **13.6%** (`+13.3 pp`) · CER 50.18% → **31.22%** |
| Clean Control (Guard) | 125 | 64.8% → 64.8% (`+0.0 pp`) · 误纠 **0/125 (0.00%)** | 66.4% → 66.4% (`+0.0 pp`) · 误纠 **0/125 (0.00%)** |
| Overall | 500 | 16.4% → **24.8%** (`+8.4 pp`) · CER 40.69% → **27.12%** | 16.8% → **26.8%** (`+10.0 pp`) · CER 39.45% → **25.29%** |

### 5.4 Dimension 8 — 整段连续多句上下文（149 段 / 1,082 句）

| 领域 | 段数 / 句数 | 统计 Real Top-1 / CER | ANE Real Top-1 / CI-Top1 / CER | ANE Oracle Top-1 / CER |
| :--- | :---: | :---: | :---: | :---: |
| `tech_discussion` | 50 / 393 | 72.5% / 6.43% | 77.9% / 81.4% / 4.44% | 78.9% / 3.94% |
| `tech_editorial` | 49 / 344 | 73.8% / 5.35% | 80.2% / 81.1% / 3.66% | 79.7% / 3.83% |
| `wiki_encyclopedia` | 50 / 345 | 59.7% / 8.11% | 68.4% / 68.7% / 5.68% | 69.6% / 5.27% |
| **总计（149 段 / 1,082 句）** | **149 / 1,082** | **68.9% / 6.76%** (Oracle 69.1%) | **75.6% / 77.3% / 4.69%** | **76.2% / 4.40%** |

- **首句 vs 后续句（ANE）**：首句 Top-1 **73.8%** (`110/149`) → 后续句 Real **75.9%** (`708/933`, `+2.1 pp`) / Oracle **76.5%** (`714/933`)，错误传播损耗仅 `-0.6 pp`，说明真实滚动上下文与 `TopicCache` 在多句连打中产生稳定正向增益。

### 5.5 新基准揭示的真实短板

1. **野生整句模糊纠错远难于手写短句**：Core `benchmark_fluency_v2` 纠错率 70–80%，但 Blind `Wild-Noisy` 真实长句整句恢复率仅 11.5–13.6%（不过 CER 仍实打实下降了 18–19 个百分点，且 Clean Guard 误纠率为 0.00%）。
2. **新领域与百科召回（Top-5）天花板**：`wiki_encyclopedia`（Top-5 60.3%）与 `tech_2025_2026`（Top-5 67.3%）的瓶颈主要在上游解码器词库与切分召回，而非重打分器（ANE 在 `tech_2025_2026` 上已几乎吃满 Top-5 召回：CI-Top1 66.4% vs Top-5 67.3%）。
3. **现有 CoreML ANE 在未见 OOD 分布上具备扎实泛化**：全 5 个 OOD 领域与 3 个段落领域均实现全线正向提升（`+2.1` 至 `+9.6 pp`），CN-FPR 减半（1.0% → 0.5%）。

---

## 六、现行 9 维度两阶段神经引擎里程碑基线（2026-12-13）

> **现行配置**：`NeuralEngine`（Stage-1 INT8 ANE + 物理邻键子束）+ `NeuralRescorer`（`Gemma-3-270M` 80K 裁剪版 4 档 Multi-Function 分桶 `48:32 / 64:40 / 80:48 / 96:64`）+ 严格 v2 `CalibratorConfig` + 自适应 Echo-First XPC；执行 `python3 scripts/eval_suite.py --profile milestone --strict --strict-assets --with-interaction`。所有封箱维度（Dim 6 / Dim 8 / Dim 9）仅记录聚合统计，单测 `Swift 140/140`、`Python 45/45` 全绿。

| 维度 / 评测集 | 题量 | Top-1 | CI-Top1 | Top-5 | CER | CN-Hijack FPR | P50 / P95 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dim 1 · `benchmark_all`** | 296 | 78.4% | 81.8% | 87.8% | 4.13% | 0/95 (0.00%) | 7.66 / 9.59 ms |
| **Dim 1 · `benchmark_heldout`** | 128 | 75.8% | 79.7% | 85.2% | 5.49% | 0/40 (0.00%) | 7.07 / 8.57 ms |
| **Dim 1 · `benchmark_real_pain`** | 170 | 88.8% | 89.4% | 98.8% | 4.30% | 1/120 (0.83%) | 6.57 / 7.73 ms |
| **Dim 1 · `benchmark_wild_blind`** | 2,000 | 68.1% | 75.7% | 82.5% | 7.20% | 3/1000 (0.30%) | 8.23 / 11.70 ms |
| **Dim 1 · `real_multisource_heldout`** | 999 | 74.1% | 77.7% | 86.1% | 5.02% | 1/748 (0.13%) | 8.30 / 13.14 ms |
| **Dim 1 · `benchmark_cn_hijack_guard`** | 320 | 92.8% | 92.8% | 99.4% | 3.12% | **3/320 (0.94%)** | 6.45 / 8.09 ms |
| **Dim 3 · `benchmark_fluency_v2`** | 280 | 86.8% | 86.8% | 90.7% | 3.85% | 0/135 (0.00%) | 6.91 / 12.33 ms |
| **Dim 6 · 封箱 OOD（`benchmark_sealed_ood`）** | 3,000 | **71.0%** | **75.5%** | 83.8% | **6.33%** | **3/1773 (0.17%)** | 7.81 / 14.61 ms |
| **Dim 7 · 动态带噪（`seed=20261209`）** | 500 | 37.6%（Noisy 26.9%） | - | - | 19.31% | Guard 误纠 2/125 (1.60%) | - |
| **Dim 8 · 连续段落（`benchmark_paragraphs`）** | 1,082 句 | Real **82.5%** / Oracle 84.8% | 84.8% | 93.1% | 2.74% | - | 8.15 / 13.89 ms |
| **Dim 9 · `chieng_mix_all`** | 1,575 | 46.9% | **86.7%** | 88.6% | 4.52% | - | 10.6 / 18.6 ms |
| **Dim 9 · `chieng_cn_control`** | 1,645 | **96.7%** | 96.7% | 98.9% | **0.39%** | **0/1645 (0.00%)** | 5.0 / 15.3 ms |
| **Dim 9 · `lfang1_cs`** | 805 | 55.0% | **78.0%** | 82.2% | 7.01% | - | 8.3 / 13.5 ms |
| **Dim 9 · `lfang1_non_cs`** | 1,375 | 80.9% | 80.9% | 90.5% | 3.98% | **3/1375 (0.22%)** | 7.1 / 11.4 ms |

- **Dim 2 流式与真 Mach XPC 交互**：Heldout Streaming 稳定性 `76.66%`（P50/P95 `6.85 / 8.87 ms`），Wild Streaming `77.60%`（P50/P95 `7.56 / 11.98 ms`）；自适应 Echo-First 回显 P50/P95 **`0.195 / 0.485 ms`**、`>16.7 ms` 帧预算违例 **`0 (0.00%)`**、退格缓存命中率 **`100.0%`**（P50 `0.179 ms`）、First-Keystroke `5.26 ms`、引擎 RSS `129.88 MB`（4 线程 CPU + 并发 ANE `--stress` 压测下 Echo P50/P95 仍为 `0.176 / 0.295 ms`、`0%` 掉帧违例）。
- **Dim 4 & Dim 5**：Sessions Effective Learning **`96.3% (52/54)`**，Formatting **`282/282 (100.0%)`**，5/5 硬红线门禁全部 **PASS**。
