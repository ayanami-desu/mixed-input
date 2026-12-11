# 外部中英混输公开评测集使用说明（原始数据不入库）

本文档记录如何按需拉取并评测两份外部学术中英混输语料，**所有原始数据均存放在已纳入 `.gitignore` 的本地缓存目录（`ml/cache/external_benchmarks/`），严禁提交进本仓库**。

---

## 一、评测集来源与版权边界

| 评测集 | 上游仓库 / 论文 | 原始规模 | 领域特征 | 协议与不入库原因 |
| :--- | :--- | :---: | :--- | :--- |
| **ChiEngMixBench** | `LingLing0117/ChiEngMixBench`（arXiv:2601.16217） | 1,706 条对照句对（含 1,167 条严格单替换子集） | AI / CS 专业英文术语 + 纯中对照句（注：句式偏模板化，适合测术语覆盖与大小写敏感度） | `CC BY-NC 4.0`（非商用研究许可，不适合直接随代码仓库二次分发） |
| **lfang1 / CodeSwitchingResearch** | `lfang1/CodeSwitchingResearch`（EMNLP 2020） | 1,476 条真实中英混输 + 1,476 条配对纯中文 | CMU / PSU / Pitt 三校 CSSA 论坛日常发帖（租房、二手、校园生活），补足“非程序员日常混输”盲区 | 仓库未附显式开源协议文件（仅含学术引用说明），不适合二次分发 |

---

## 二、快速使用方法

### 1. 构建 Release 版评测器（如尚未构建）

```bash
(cd macos && swift build -c release --product mixed-bench)
```

### 2. 一键拉取缓存并跑分（统一入口 `scripts/eval_suite.py`）

```bash
# 首次运行加 --fetch-external，会自动浅拷贝到 ml/cache/external_benchmarks/
# 仅跑 Dim 9 外部学术双语（默认使用当前生产 NeuralEngine Full 模式）
python3 scripts/eval_suite.py --profile external --fetch-external

# 或在里程碑验收中连同内部 8 维一次性出完整 9 维总表
python3 scripts/eval_suite.py --profile milestone --fetch-external
```

### 3. 常用可选参数

```bash
# 已有本地副本时直接指定路径，并对比历史基线 JSON
python3 scripts/eval_suite.py \
  --profile external \
  --chieng-dir ml/cache/external_benchmarks/ChiEngMixBench \
  --lfang-dir ml/cache/external_benchmarks/CodeSwitchingResearch \
  --compare ml/artifacts/eval/<baseline>.json

# 仅跑 lfang1（真实日常混输 + 纯中对照），跳过模板化的 ChiEngMixBench
python3 scripts/eval_suite.py --profile external --external-datasets lfang

# 仅跑 ChiEngMixBench 的 1,167 条严格单替换子集，并附加 No-Fuzzy 消融对比
python3 scripts/eval_suite.py --profile external --external-datasets chieng --chieng-split strict --with-no-fuzzy

# 仅跑纯词典引擎 LexiconEngine（更快）
python3 scripts/eval_suite.py --profile external --no-neural
```

> 适配器实现见 [ml/src/mixed_ml/external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py)，统一入口见 [scripts/eval_suite.py](../scripts/eval_suite.py)，单测见 [ml/tests/test_external_cs_eval.py](../ml/tests/test_external_cs_eval.py)。

---

## 三、转换与评测口径

- **零热词、零词库作弊过滤**：所有条目强制 `hotwords: []`，**不会**剔除 `lexicon.bin` 未收录的 OOV 英文词，确保 OOV 断层如实暴露。
- **单次打字子句还原**：
  - `lfang1` 原句为 Stanford 分词格式，工具先执行去分词空格 + 盘古空格归一化，再按标点切分并保留前序子句作为 `preceding_text`；
  - `ChiEngMixBench` 提取包含 `target_term` 的子句，以 `prefix` + 前序子句作为 `preceding_text`；
  - 含相邻多英文词（如 `queen size`、`deep learning`）的子句会单独统计并跳过（因单段无空格双拼输入流无法表达词间空格），跳过的条目数在报告的 `Conversion Yield Summary` 中完整公示。
- **纯中文对照切片**：同时转换 `ChiEngMixBench` 的 `sentence_B` 与 `lfang1` 的 `non-code-switch` 对照句，用于同领域测量中文劫持误报率（CN-Hijack FPR）。
- **静默封箱模式**：调用 `mixed-bench --sealed`，仅输出聚合指标与分类统计，不落盘或打印单句预测明细。

---

## 四、首次基准存档（2026-12-09，历史归档基线 · Legacy Lattice 时期，聚合指标）

> **历史归档配置（Legacy Lattice 时期）**：词库二进制格式 v1（`Lexicon Binary v1`，魔数 `MXLEX01`）`lexicon.bin`（`67 MB`）+ `wanxiang-lts-zh-hans.gram`（`366 MiB`）+ 旧版 INT8 CoreML ANE 语境重打分模型（`25 MB`）。表中 `Stat (Full)` 与 `CoreML ANE (Full)` 为该归档时期的引擎标签（现行架构已统一为 `Lexicon (Full)` 与 `Neural (Full)`，由 `NeuralRescorer` 负责二阶段语境重打分）。

### 4.1 转换覆盖率

| 切片 | 原始行数 | 可转子句数 | 含 OOV 英文 | 跳过相邻多英文词 | 跳过其他/重复 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `chieng_mix_all` | 1,706 | 1,575 | 549 (34.9%) | 91 | 40 |
| `chieng_cn_control` | 1,706 | 1,645 | 0 | 0 | 61 |
| `lfang1_cs` | 1,476 | 805 | 32 (4.0%) | 385 | 286 |
| `lfang1_non_cs` | 1,476 | 1,375 | 0 | 0 | 101 |

### 4.2 聚合得分与延迟

| 切片 | 引擎 | N | Top-1 | CI-Top1 | Top-5 | CER | CN-Hijack FPR | P50 / P95 |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chieng_mix_all` | `Stat (Full)` | 1,575 | 20.6% | 53.3% | 24.5% | 11.50% | - | 1.03 / 3.60 ms |
| `chieng_mix_all` | `CoreML ANE (Full)` | 1,575 | **23.7%** | **60.4%** | 24.5% | **10.39%** | - | 4.56 / 6.98 ms |
| `chieng_cn_control` | `Stat (Full)` | 1,645 | 48.0% | 48.0% | 86.0% | 5.37% | 0.2% (4/1645) | 0.40 / 1.29 ms |
| `chieng_cn_control` | `CoreML ANE (Full)` | 1,645 | **81.6%** | **81.6%** | 86.0% | **1.84%** | **0.0% (0/1645)** | 3.64 / 7.13 ms |
| `lfang1_cs` | `Stat (Full)` | 805 | 71.3% | 74.4% | 83.1% | 5.56% | - | 0.55 / 1.49 ms |
| `lfang1_cs` | `CoreML ANE (Full)` | 805 | **72.5%** | **75.7%** | 83.1% | **5.02%** | - | 3.30 / 5.39 ms |
| `lfang1_non_cs` | `Stat (Full)` | 1,375 | 76.9% | 76.9% | 90.6% | 5.39% | 0.3% (4/1375) | 0.30 / 0.88 ms |
| `lfang1_non_cs` | `CoreML ANE (Full)` | 1,375 | **78.6%** | **78.6%** | 90.6% | **4.69%** | **0.0% (0/1375)** | 3.24 / 5.93 ms |

### 4.3 词表内外与短码拆解（`CoreML ANE (Full)`）

| 切片 | 子类 | N | Top-1 | CI-Top1 | Top-5 | CER |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| `chieng_mix_all` | `strict_in_vocab` | 822 | 36.4% | **92.8%** | 37.5% | 3.74% |
| `chieng_mix_all` | `extended_in_vocab` | 204 | 36.3% | **89.2%** | 38.2% | 6.23% |
| `chieng_mix_all` | `strict_oov` | 279 | 0.0% | 0.4% | 0.0% | 20.30% |
| `chieng_mix_all` | `extended_oov` | 270 | 0.0% | 2.2% | 0.0% | 25.87% |
| `lfang1_cs` | `cs_regular_en_in_vocab` | 586 | **78.7%** | **80.2%** | 88.9% | **2.56%** |
| `lfang1_cs` | `cs_short_en_in_vocab`（<=4 字母） | 187 | 65.8% | 74.3% | 79.1% | 8.36% |
| `lfang1_cs` | `cs_oov` | 32 | 0.0% | 0.0% | 0.0% | 32.80% |

### 4.4 核心发现

1. **真实日常双语泛化扎实**：在完全未见的留美生活论坛语料 `lfang1_cs` 上，ANE 词表内常规英文句达到 **78.7% Top-1 / 80.2% CI-Top1 / 2.56% CER**，且两份纯中文对照合计 3,020 句的 **CN-Hijack FPR = 0.00% (0/3020)**。
2. **OOV 英文词“断崖式雪崩”**：一旦目标英文词未收录在 `lexicon.bin`（`chieng` 549 条、`lfang1` 32 条），解码器几乎完全无法保底输出英文原词（CI-Top1 `0.0%–2.2%`），被迫硬拆成双拼乱码导致 CER 飙升至 **20%–33%**。
3. **术语大小写悬崖**：`chieng_mix_all` 的词表内子集 `strict_in_vocab` 语义匹配（CI-Top1）高达 **92.8%**，但严格大小写 Top-1 仅 **36.4%**（差 **56.4 pp**），说明大写/首字母大写变体几乎没有进入 Top-5 候选。

---

## 五、英文统计 LM（`en_lm.bin`）+ 安全通用英文词库扩容复测存档（2026-12-09，历史归档基线 · Legacy Lattice 时期）

> **历史归档配置（Legacy Lattice 时期）**：安全扩容 `lexicon.bin`（`72.2 MB`，133,152 英文词条，含 12,301 维基句中真大小写恢复与 35,000 词 SymSpell 上限）+ `wanxiang-lts-zh-hans.gram`（`366 MiB`）+ `en_lm.bin`（`36.0 MB`，337,642 英文 5-gram + 250,000 双拼 5-gram + 863,191 英文词级 Unigram/Bigram）+ 旧版 INT8 CoreML ANE 语境重打分模型（`25 MB`）。

| 切片 | 引擎 | N | Top-1（vs 首次） | CI-Top1（vs 首次） | Top-5 | CER（vs 首次） | CN-Hijack FPR |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `chieng_mix_all` | `Stat (Full)` | 1,575 | **23.6%** (`+3.0 pp`) | **61.5%** (`+8.2 pp`) | **28.6%** | **9.86%** (`-1.64 pp`) | - |
| `chieng_mix_all` | `CoreML ANE (Full)` | 1,575 | **27.1%** (`+3.4 pp`) | **70.2%** (`+9.8 pp`) | **28.6%** | **8.68%** (`-1.71 pp`) | - |
| `chieng_cn_control` | `Stat / ANE` | 1,645 | 48.0% / **81.6%** | 48.0% / **81.6%** | 86.0% | 5.37% / **1.84%** | 0.2% / **0.0%** |
| `lfang1_cs` | `Stat (Full)` | 805 | **72.4%** (`+1.1 pp`) | **75.7%** (`+1.3 pp`) | **84.3%** | **5.06%** (`-0.50 pp`) | - |
| `lfang1_cs` | `CoreML ANE (Full)` | 805 | **73.7%** (`+1.2 pp`) | **76.9%** (`+1.2 pp`) | **84.3%** | **4.63%** (`-0.39 pp`) | - |
| `lfang1_non_cs` | `Stat / ANE` | 1,375 | 76.9% / **78.6%** | 76.9% / **78.6%** | 90.6% | 5.39% / **4.69%** | 0.3% / **0.0%** |

- 含 OOV 英文句数：`chieng_mix_all` 由 `549 → 375`（`-174` 句），`lfang1_cs` 由 `32 → 19`（`-13` 句）；两份纯中文对照合计 3,020 句的 CN-Hijack FPR 保持零抬升（ANE `0/3,020`）。
