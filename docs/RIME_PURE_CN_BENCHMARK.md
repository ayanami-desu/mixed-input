# 纯中文输入精度横向评测报告：MixedInput vs. Rime 开源生态（雾凇 / 万象）

> **评测日期**：2026-12-12  
> **评测基线版本**：MixedInput `899ce69`（本地 ANE 神经解码 + Gemma-3-270M Multi-Function INT8/FP16 重打分，150 MB）  
> **测试环境**：Apple M1 Pro / macOS 27.3 / `librime 1.18.0`（含 `librime-octagram`、`librime-lua`）

---

## 一、评测目的与核心结论

本次评测旨在抛开中英混输主场优势，在**纯中文小鹤双拼**这一开源输入法最强赛道上，将 `MixedInput` 与当前中文开源社区最具代表性的三套 Rime 方案做严格同口径横向对比：

1. **Rime 雾凇拼音（`rime-ice` 原版）**：开源社区使用最广的纯静态词库方案；
2. **Rime 雾凇 + 万象语法模型**：按雾凇官方语法配方挂载 `wanxiang-lts-zh-hans.gram`（366 MiB）；
3. **Rime 万象拼音（`rime-wanxiang v18.2.4`）+ 万象语法模型**：当前开源 Rime 社区公认的纯中文整句准确率天花板。

### 核心发现

- **纯中文整句精度显著领先**：在剔除偏模板化的 `chieng_cn` 后，于 3 份共 **4,148 句**真实多源纯中文语料上（**完全无上下文、逐字节相同输入**的公平口径）：
  - `MixedInput (无上下文)` 整句 Top-1 达到 **77.3%**，领先「Rime 万象 + 万象语法模型」（**71.4%**）**+5.9 pp**，领先「雾凇原版」（**60.6%**）**+16.7 pp**；
  - 字符错误率（CER）由万象+语法的 **7.29%** 降至 **5.26%**（**相对错误率下降 27.8%**，字准确率由 92.71% 提升至 94.74%）；
  - 整句 Top-5 召回率达到 **88.0%**（万象+语法为 **71.5%**，**+16.5 pp**）。
- **跨领域全面领跑**：在零重叠封箱盲测集 `sealed_ood_cn` 的全部 5 个领域（微博口语、非 IT 领域、新科技、长社论、维基百科）上，`MixedInput` 无上下文版对「万象 + 语法模型」实现 **5/5 全胜**（领先 +1.9 pp 至 +13.4 pp），启用前文上下文后优势进一步扩大。
- **速度与精度是清晰的架构权衡**：Rime 纯 CPU 查表 + Octagram 语法模型的 P50 延迟仅 **0.24–1.07 ms**，在纯计算延迟上具有数量级优势；`MixedInput` 借助 Apple Neural Engine 运行本地 270M 语言模型重排，P50 为 **7.3–8.1 ms**（仍远低于人眼感知阈值 ~16 ms / 60 Hz 单帧），属于**用约 7 ms 的本地算力换取约 6–15 pp 整句首选率与近三成字错率下降**。

---

## 二、评测方法与公平性控制

为避免“苹果比橘子”或无意削弱开源对手，本次评测遵循以下 5 条严格约定：

1. **统一键码与零作弊**：所有引擎接收完全相同的小鹤双拼原始键码串（`raw_code`），**关闭全部热词（`hotwords: []`）**、**禁用用户词频/记忆积累**（`rime_eval` 仅调用 `set_input` + `clear_composition` 不上屏，不写入 `userdb`）。
2. **对手使用官方最强配置**：
   - `Rime 雾凇 (原版)`：使用 [ml/build/rime-ice](../ml/build/rime-ice) 中的 `double_pinyin_flypy` 方案；
   - `Rime 雾凇 + 万象语法`：严格采用雾凇官方 `others/recipes/grammar` 配方（`wanxiang-lts-zh-hans.gram`，`collocation_max_length: 6`、`collocation_min_length: 2`、`collocation_penalty: -14`、`non_collocation_penalty: -6`、`weak_collocation_penalty: -100`、`rear_penalty: -18`、`max_homophones: 8`）；
   - `Rime 万象 + 万象语法`：使用官方 `rime-wanxiang-base v18.2.4`，启用 `wanxiang_algebra:/base/小鹤双拼` 与官方内置 `wanxiang-lts-zh-hans.gram` 参数（实测验证 `contextual_suggestions: true/false` 在单句评测下得分一致，均为 68.2% on `wild_blind_cn`）。
3. **无上下文公平对照**：Rime 单句模式无法接收跨句前文，因此对含 `context` 字段的数据集，`MixedInput` 同时评测**清空 `context` 的「无上下文」版**（与 Rime 信息量 100% 一致）以及保留前文的「含上下文」版。
4. **模板语料单独拆出**：外部学术语料 `chieng_cn` 包含较多固定句式，因此汇报时既展示全 4 集（5,793 句）结果，也单独给出**剔除 `chieng_cn` 后的 3 份真实语料汇总（4,148 句）**，确保核心结论不受模板偏差影响。
5. **统一评测驱动**：Rime 侧使用 [ml/tools/rime_eval.c](../ml/tools/rime_eval.c) 直接调用 `librime` C API；`MixedInput` 侧使用 Release 版 `mixed-bench`（详见 [EVALUATION_UPGRADE_PLAN.md](EVALUATION_UPGRADE_PLAN.md) 与 [EXTERNAL_BENCHMARKS.md](EXTERNAL_BENCHMARKS.md)）。

---

## 三、测试数据集概览（共 5,793 句纯中文）

| 数据集切片 | 来源 | 句数 | 总参考字数 | 含前文上下文句数 | 语料特征 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `sealed_ood_cn` | `benchmark_sealed_ood.jsonl` 纯中切片 | 1,773 | 15,237 | 1,193 | 零重叠封箱盲测，覆盖口语、非 IT、新科技、社论、维基百科 5 领域 |
| `wild_blind_cn` | `benchmark_wild_blind.jsonl` 纯中切片 | 1,000 | 7,899 | 765 | 公开多源盲测（含 600 常规纯中 + 400 短码消歧纯中） |
| `lfang1_cn` | EMNLP 2020 `CodeSwitchingResearch`（`lfang1_non_cs`） | 1,375 | 11,076 | 0 | 外部真实留美生活论坛日常发帖（租房、二手、生活） |
| `chieng_cn` | arXiv 2026 `ChiEngMixBench`（`chieng_cn_control`） | 1,645 | 20,371 | 0 | 外部 AI/CS 正式中文对照句（句式偏模板化，单独标注） |
| **合计（3 真实集 / 全 4 集）** | — | **4,148 / 5,793** | **34,212 / 54,583** | 1,958 | 零英文字符、零热词 |

---

## 四、核心评测结果

### 4.1 真实 3 集汇总（剔除 `chieng_cn`，N = 4,148，完全无上下文公平对位）

| 系统 | 整句 Top-1 | Top-1 差值（vs 万象+语法） | 整句 Top-5 | 字准确率 (`1-CER`) | CER |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Rime 雾凇 (原版) | 60.6% (2,512/4,148) | -10.8 pp | 60.7% | 89.29% | 10.71% |
| Rime 雾凇 + 万象语法 | 69.2% (2,870/4,148) | -2.2 pp | 69.3% | 92.08% | 7.92% |
| Rime 万象 v18.2.4 + 万象语法 | 71.4% (2,960/4,148) | 基线 | 71.5% | 92.71% | 7.29% |
| **MixedInput (无上下文)** | **77.3% (3,207/4,148)** | **+5.9 pp** | **88.0%** | **94.74%** | **5.26%** |

> 全 4 集汇总（含 `chieng_cn`，N = 5,793，无上下文）：雾凇原版 **55.3%**（CER 9.87%） / 雾凇+语法 **64.7%**（CER 6.62%） / 万象+语法 **66.4%**（CER 6.17%） / **MixedInput (无上下文) 82.8%**（Top-5 **91.1%**，CER **3.45%**，字准确率 **96.55%**）。

### 4.2 分数据集明细

| 数据集 | 系统 | 整句 Top-1 | 整句 Top-5 | 字准确率 | CER | CN-Hijack FPR | P50 / P95 延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sealed_ood_cn`**<br>(N = 1,773) | Rime 雾凇 (原版) | 59.2% (1,050) | 59.3% | 88.23% | 11.77% | 0.0% (0) | 0.24 / 0.40 ms |
| | Rime 雾凇 + 万象语法 | 66.7% (1,182) | 66.8% | 91.01% | 8.99% | 0.0% (0) | 0.56 / 3.07 ms |
| | Rime 万象 + 万象语法 | 69.9% (1,239) | 69.9% | 91.95% | 8.05% | 0.0% (0) | 1.07 / 4.04 ms |
| | **MixedInput (无上下文)** | **76.6% (1,358)** | **86.5%** | **94.44%** | **5.56%** | 0.1% (2) | 8.09 / 13.12 ms |
| | MixedInput (含上下文) | **78.3% (1,388)** | **87.9%** | **94.95%** | **5.05%** | 0.2% (3) | 7.55 / 11.76 ms |
| **`wild_blind_cn`**<br>(N = 1,000) | Rime 雾凇 (原版) | 56.2% (562) | 56.2% | 88.35% | 11.65% | 0.0% (0) | 0.25 / 0.39 ms |
| | Rime 雾凇 + 万象语法 | 65.7% (657) | 65.7% | 91.26% | 8.74% | 0.0% (0) | 0.42 / 0.86 ms |
| | Rime 万象 + 万象语法 | 68.2% (682) | 68.3% | 91.72% | 8.28% | 0.0% (0) | 0.88 / 2.36 ms |
| | **MixedInput (无上下文)** | **74.7% (747)** | **86.6%** | **93.81%** | **6.19%** | 0.3% (3) | 7.37 / 10.21 ms |
| | MixedInput (含上下文) | **78.7% (787)** | **88.8%** | **94.73%** | **5.27%** | 0.3% (3) | 7.25 / 10.07 ms |
| **`lfang1_cn`**<br>(N = 1,375) | Rime 雾凇 (原版) | 65.5% (900) | 65.7% | 91.43% | 8.57% | 0.0% (0) | 0.24 / 0.39 ms |
| | Rime 雾凇 + 万象语法 | 75.0% (1,031) | 75.2% | 94.13% | 5.87% | 0.0% (0) | 0.40 / 0.78 ms |
| | Rime 万象 + 万象语法 | 75.6% (1,039) | 75.9% | 94.46% | 5.54% | 0.0% (0) | 0.86 / 2.44 ms |
| | **MixedInput (无上下文)** | **80.1% (1,102)** | **90.9%** | **95.80%** | **4.20%** | 0.4% (6) | 7.35 / 10.68 ms |
| **`chieng_cn`**<br>(N = 1,645) | Rime 雾凇 (原版) | 41.9% (689) | 41.9% | 91.54% | 8.46% | 0.0% (0) | 0.26 / 0.42 ms |
| | Rime 雾凇 + 万象语法 | 53.3% (876) | 53.3% | 95.57% | 4.43% | 0.0% (0) | 0.46 / 0.95 ms |
| | Rime 万象 + 万象语法 | 53.9% (887) | 53.9% | 95.71% | 4.29% | 0.0% (0) | 0.96 / 2.58 ms |
| | **MixedInput (无上下文)** | **96.6% (1,589)** | **99.0%** | **99.60%** | **0.40%** | 0.0% (0) | 7.70 / 13.52 ms |

### 4.3 `sealed_ood_cn` 五大领域细粒度表现

| 领域（句数） | Rime 雾凇 | Rime 雾凇+语法 | Rime 万象+语法 | MixedInput (无上下文) | MixedInput (含上下文) | 无上下文领先（vs 万象+语法） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **微博口语** `colloquial` (613) | 65.9% | 74.2% | 76.0% | **80.6%** (CER 4.44%) | **80.8%** (CER 4.42%) | **+4.6 pp** |
| **非 IT 领域** `non_it_domain` (513) | 67.8% | 74.1% | 78.6% | **80.5%** (CER 3.88%) | **84.0%** (CER 3.27%) | **+1.9 pp**（含上下文 +5.4 pp） |
| **新科技** `tech_2025_2026` (165) | 45.5% | 56.4% | 59.4% | **71.5%** (CER 6.77%) | **73.3%** (CER 5.99%) | **+12.1 pp** |
| **长社论** `tech_editorial` (66) | 66.7% | 81.8% | 86.4% | **93.9%** (CER 1.60%) | 92.4% (CER 1.95%) | **+7.5 pp** |
| **维基百科** `wiki_encyclopedia` (416) | 43.0% | 48.1% | 51.7% | **65.1%** (CER 9.31%) | **67.3%** (CER 8.25%) | **+13.4 pp** |

---

## 五、头对头误差拆解：各自的优势与短板

在严格无上下文条件下，统计 `MixedInput (无上下文)` 与 `Rime 万象 + 万象语法` 的逐句胜负（双方都对 / 仅 MixedInput 对 / 仅万象对 / 双方都错）：

| 数据集 | 双方都对 | MixedInput 独胜 | 万象+语法 独胜 | 双方都错 | 独胜比 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `sealed_ood_cn` (1,773) | 1,119 | **239** | 120 | 295 | **1.99 : 1** |
| `wild_blind_cn` (1,000) | 615 | **132** | 67 | 186 | **1.97 : 1** |
| `lfang1_cn` (1,375) | 952 | **150** | 87 | 186 | **1.72 : 1** |
| `chieng_cn` (1,645) | 871 | **718** | 16 | 40 | **44.9 : 1** |

### 5.1 MixedInput 的核心优势

1. **长距离语义与句法消歧（神经语言模型相对 N-gram 的代差）**：
   - Octagram 语法模型的最大搭配窗口为 6 字，超过窗口即退化为局部高频词；本地 `Gemma-3-270M` 能够看见完整句法框架与跨子句语义。
   - 典型独胜案例：
     - `元末明初政治和军事人物`（万象 → `元末明初政治和军事任务`）
     - `开阔自己的视野`（万象 → `开阔自己的事业`）
     - `这个过程要一遍又一遍地进行`（万象 → `这个过程要以便有意贬低进行`）
     - `周围邻居极其友好`（万象 → `周围邻居及其油耗`）
     - `免费赠送厨具以及卧室内的家具`（万象 → `免费赠送出具以及我市内的家具`）
     - `我们在训练模型时`（万象 → `我们在训练模型是`，这也是 `chieng_cn` 拉开 +42.7 pp 的主因）
2. **多整句候选带来极高的 Top-5 兜底率（88.0% vs. 71.5%）**：
   - Rime 单句解码默认仅在候选 #1 给出完整整句，候选 #2–#5 为前缀短词（如 `"最后做"`、`"最后"`），一旦整句错一字往往需要分段选词；
   - `MixedInput` 经由 Stage-1 神经解码 + Stage-2 重打分输出多条完整备选整句，Top-5 命中率比 Top-1 高出 10–12 pp，单次数字键选词即可挽回。
3. **跨句上下文增益**：
   - 在有前文上下文的 `sealed_ood_cn`（+1.7 pp）与 `wild_blind_cn`（+4.0 pp）上，前文语义进一步压低 CER（如 `non_it_domain` Top-1 从 80.5% 提升至 84.0%），这是纯单句无状态 Rime 难以具备的能力。

### 5.2 Rime（万象 / 雾凇）比 MixedInput 强的方面

1. **极致低延迟与轻资源占用**：
   - Rime 纯 CPU 推理 P50 仅 **0.24–1.07 ms**（P95 **0.39–4.04 ms**），且不依赖专用神经网络加速器；
   - `MixedInput` 需运行本地 CoreML ANE 模型，P50 为 **7.3–8.1 ms**（P95 **10.1–13.5 ms**）。在单纯速度维度上，神经语言模型不可能与静态 Trie + N-gram 查表比拼亚毫秒延迟。
2. **冷门专名与精细词典覆盖**：
   - 万象独胜案例中，有相当一部分来自词库收录更细的百科专名与固定专业词，例如：
     - `粗三氯丙烷`（MixedInput → `醋三氯丙烷`）
     - `银色锡安山`（MixedInput → `银色西安山`）
     - `西宁童梦乐园`（MixedInput → `西宁同盟乐园`）
     - `自助法` / `集体通信库`（MixedInput → `自主法` / `机体通信库`）
   - 另有少量日常近音词偏好差异（如 `一整晚 / 一整碗`、`家具 / 家居`、`诚心 / 诚信`、`他 / 它`、`嗯 / 恩`）。
3. **纯中文场景绝对零英文误报**：
   - Rime 在纯中文下 CN-Hijack FPR 恒为 **0.0%**；`MixedInput` 因常驻无切换中英混输，在 `sealed_ood_cn / wild_blind_cn / lfang1_cn` 上仍有 **0.1%–0.4%**（每千句约 1–4 句）的极低误报。

---

## 六、复现步骤

如需在后续版本复现本次纯中文横向评测，可按以下流程在 `/tmp` 中隔离运行（不污染仓库与本机 Rime 配置）：

```bash
# 1. 准备万象 v18.2.4 与 LTS 语法模型（仅存于 /tmp）
mkdir -p /tmp/rime-bench/wanxiang /tmp/rime-bench/datasets /tmp/rime-bench/out
gh release download v18.2.4 --repo amzxyz/rime_wanxiang -p "rime-wanxiang-base.zip" -D /tmp/rime-bench --clobber
gh release download LTS --repo amzxyz/RIME-LMDG -p "wanxiang-lts-zh-hans.gram" -D /tmp/rime-bench --clobber
unzip -q -o /tmp/rime-bench/rime-wanxiang-base.zip -d /tmp/rime-bench/wanxiang
cp /tmp/rime-bench/wanxiang-lts-zh-hans.gram /tmp/rime-bench/wanxiang/
sed -i '' 's#wanxiang_algebra:/base/全拼#wanxiang_algebra:/base/小鹤双拼#' /tmp/rime-bench/wanxiang/wanxiang.schema.yaml

# 2. 使用 ml/build/rime_eval 运行 Rime 万象 + 语法模型（先将目标数据过滤为纯中文并清空 context）
ml/build/rime_eval \
  --shared /tmp/rime-bench/wanxiang \
  --user /tmp/rime-bench/wanxiang-user \
  --schema wanxiang \
  --dataset /tmp/rime-bench/datasets/sealed_ood_cn_noctx.jsonl \
  --mode single \
  --output /tmp/rime-bench/out/rime_wanxiang_sealed_ood_cn.jsonl \
  --summary-json /tmp/rime-bench/out/rime_wanxiang_sealed_ood_cn_sum.json

# 3. 使用 Release 版 mixed-bench 运行同数据集
macos/.build/release/mixed-bench \
  --lexicon-bin "$HOME/Library/Application Support/MixedInput/lexicon.bin" \
  --models-dir "$HOME/Library/Application Support/MixedInput/models/neural" \
  --scheme config/shuangpin/xiaohe.json \
  --dataset /tmp/rime-bench/datasets/sealed_ood_cn_noctx.jsonl \
  --output /tmp/rime-bench/out/mixed_noctx_sealed_ood_cn.jsonl \
  --summary-json /tmp/rime-bench/out/mixed_noctx_sealed_ood_cn_sum.json
```

> 相关文档：[ARCHITECTURE.md](ARCHITECTURE.md) · [EVALUATION_UPGRADE_PLAN.md](EVALUATION_UPGRADE_PLAN.md) · [EXTERNAL_BENCHMARKS.md](EXTERNAL_BENCHMARKS.md) · 统一评测入口 [scripts/eval_suite.py](../scripts/eval_suite.py)
