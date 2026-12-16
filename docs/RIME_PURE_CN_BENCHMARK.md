# 纯中文输入精度横向评测报告：MixedInput（Hunyuan-0.5B）vs. Rime 开源生态（雾凇 / 万象 v18.4.1）

> **评测日期**：2026-12-16  
> **评测版本**：MixedInput `eb1856d`（裁剪版 Hunyuan-0.5B + 外置 `rescorer_embed.bin` + 34M Stage-1 流式解码，本地 ANE）  
> **对手版本**：`rime-ice`（最新 `main`）、`rime-wanxiang-base v18.4.1`、`wanxiang-lts-zh-hans.gram`（366 MiB）  
> **测试环境**：Apple M1 Pro / macOS 27.3 / `librime 1.18.0`（含 `librime-octagram`、`librime-lua`）

---

## 一、评测目的与核心结论

本次评测抛开中英混输主场优势，在**纯中文小鹤双拼**这一开源输入法最强赛道上，将 `MixedInput` 与当前中文开源社区最具代表性的三套 Rime 方案做严格同口径横向对比：

1. **Rime 雾凇拼音（`rime-ice` 原版）**：开源社区使用最广的纯静态词库方案；
2. **Rime 雾凇 + 万象语法模型**：按雾凇官方 `others/recipes/grammar.recipe.yaml` 配方挂载 `wanxiang-lts-zh-hans.gram`（366 MiB）；
3. **Rime 万象拼音（`rime-wanxiang v18.4.1`）+ 万象语法模型**：当前开源 Rime 社区公认的纯中文整句准确率天花板。

### 核心发现

- **纯中文整句精度显著领先**：在剔除偏模板化的 `chieng_cn` 后，于 3 份共 **4,148 句**真实多源纯中文语料上（**完全无上下文、零热词、零用户词频、逐字节相同输入**的公平口径）：
  - `MixedInput (无上下文)` 整句 Top-1 达到 **79.5%**（3,297/4,148），领先「Rime 万象 v18.4.1 + 万象语法模型」（**71.3%**）**+8.2 pp**，领先「雾凇原版」（**60.6%**）**+18.9 pp**；
  - 字符错误率（CER）由万象+语法的 **7.30%** 降至 **4.72%**（**相对错误率下降 35.3%**，字准确率由 92.70% 提升至 **95.28%**）；
  - 整句 Top-5 召回率达到 **87.9%**（万象+语法为 **71.5%**，**+16.4 pp**）；
  - 相较 2026-12-12 上一代 Gemma-3-270M 版本（77.3% / CER 5.26%），整句 Top-1 再提升 **+2.2 pp**，相对错字率进一步下降 **10.3%**。
- **跨领域 5/5 全胜，启用前文上下文突破 80%**：
  - 在零重叠封箱盲测集 `sealed_ood_cn` 的全部 5 个领域（微博口语、非 IT 领域、新科技、长社论、维基百科）上，`MixedInput (无上下文)` 对「万象 v18.4.1 + 语法模型」实现 **5/5 全胜**（领先 +3.9 pp 至 +14.9 pp）；
  - 启用前文上下文后，`sealed_ood_cn` 整句 Top-1 升至 **80.8%**（CER 4.41%），`wild_blind_cn` 升至 **80.0%**（CER 4.75%）。
- **速度与精度的架构权衡**：
  - Rime 纯 CPU 查表 + Octagram 语法模型的 P50 延迟仅 **0.22–0.96 ms**（P95 0.34–2.86 ms），在纯计算延迟上具有数量级优势；
  - `MixedInput` 借助 Apple Neural Engine 运行本地 Hunyuan-0.5B 重打分，P50 为 **8.4–8.6 ms**（P95 17.4–19.6 ms，实机由 Echo-First 架构保障键击无阻塞回显），属于**用本地 ANE 算力换取 +8.2 pp 整句首选率与超过三分之一的错字率下降**。

---

## 二、评测方法与公平性控制

为避免“苹果比橘子”或无意削弱开源对手，本次评测遵循以下 5 条严格约定：

1. **统一键码与零作弊**：所有引擎接收完全相同的小鹤双拼原始键码串（`raw_code`），**关闭全部热词（`hotwords: []`）**、**禁用用户词频/记忆积累**（Rime 显式设置 `translator/enable_user_dict: false`，且 `rime_eval` 仅调用 `set_input` + `clear_composition` 不上屏）。
2. **对手使用官方最强配置**：
   - `Rime 雾凇 (原版)`：使用 `iDvel/rime-ice` 的 `double_pinyin_flypy` 方案；
   - `Rime 雾凇 + 万象语法`：严格采用雾凇官方 `others/recipes/grammar.recipe.yaml` 配方（`wanxiang-lts-zh-hans.gram`，`collocation_max_length: 6`、`collocation_min_length: 2`、`collocation_penalty: -14`、`non_collocation_penalty: -6`、`weak_collocation_penalty: -100`、`rear_penalty: -18`、`contextual_suggestions: false`、`max_homophones: 8`）；
   - `Rime 万象 v18.4.1 + 万象语法`：使用官方 `rime-wanxiang-base.zip`（`v18.4.1`），将 `wanxiang_algebra:/base/全拼` 切换为 `wanxiang_algebra:/base/小鹤双拼` 并挂载官方 `wanxiang-lts-zh-hans.gram`。
3. **无上下文公平对照**：Rime 单句模式无法接收跨句前文，因此对含 `context` 字段的数据集，`MixedInput` 同时评测**清空 `context` 的「无上下文」版**（与 Rime 信息量 100% 一致）以及保留前文的「含上下文」版。
4. **模板语料单独拆出**：外部学术语料 `chieng_cn` 包含较多固定句式，因此汇报时既展示全 4 集（5,793 句）结果，也单独给出**剔除 `chieng_cn` 后的 3 份真实语料汇总（4,148 句）**，确保核心结论不受模板偏差影响。
5. **统一评测驱动**：Rime 侧使用 [ml/tools/rime_eval.c](../ml/tools/rime_eval.c) 直接调用 `librime` C API；`MixedInput` 侧使用 Release 版 `mixed-bench --strict-assets`。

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

| 系统 | 整句 Top-1 | Top-1 差值（vs 万象+语法） | 整句 Top-5 | 字准确率 (`1 - CER`) | CER | CN-Hijack 误报 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rime 雾凇 (原版) | 60.6% (2,512/4,148) | -10.7 pp | 60.7% | 89.29% | 10.71% | 0 (0.00%) |
| Rime 雾凇 + 万象语法 | 69.1% (2,868/4,148) | -2.2 pp | 69.3% | 92.07% | 7.93% | 0 (0.00%) |
| Rime 万象 v18.4.1 + 万象语法 | 71.3% (2,959/4,148) | 基线 | 71.5% | 92.70% | 7.30% | 0 (0.00%) |
| *MixedInput 旧版 (Gemma-3-270M 无上下文)* | *77.3% (3,207/4,148)* | *+6.0 pp* | *88.0%* | *94.74%* | *5.26%* | *11 (0.27%)* |
| **MixedInput 当前 (Hunyuan-0.5B 无上下文)** | **79.5% (3,297/4,148)** | **+8.2 pp** | **87.9%** | **95.28%** | **4.72%** | **8 (0.19%)** |

> 全 4 集汇总（含 `chieng_cn`，N = 5,793，无上下文）：雾凇原版 **55.3%**（CER 9.87%） / 雾凇+语法 **64.6%**（CER 6.62%） / 万象 v18.4.1+语法 **66.4%**（CER 6.17%） / **MixedInput (无上下文) 84.6%**（4,902/5,793，Top-5 **91.0%**，CER **3.08%**，字准确率 **96.92%**）。

### 4.2 分数据集明细

| 数据集 | 系统 | 整句 Top-1 | 整句 Top-5 | 字准确率 | CER | CN-Hijack FPR | P50 / P95 延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sealed_ood_cn`**<br>(N = 1,773) | Rime 雾凇 (原版) | 59.2% (1,050) | 59.3% | 88.23% | 11.77% | 0.00% (0) | 0.22 / 0.34 ms |
| | Rime 雾凇 + 万象语法 | 66.6% (1,180) | 66.7% | 91.00% | 9.00% | 0.00% (0) | 0.45 / 1.44 ms |
| | Rime 万象 v18.4.1 + 万象语法 | 69.8% (1,238) | 69.8% | 91.94% | 8.06% | 0.00% (0) | 0.96 / 2.86 ms |
| | **MixedInput (无上下文)** | **78.2% (1,387)** | **86.0%** | **94.82%** | **5.18%** | 0.23% (4) | 8.41 / 18.76 ms |
| | **MixedInput (含上下文)** | **80.8% (1,432)** | **87.3%** | **95.59%** | **4.41%** | 0.23% (4) | 8.64 / 19.60 ms |
| **`wild_blind_cn`**<br>(N = 1,000) | Rime 雾凇 (原版) | 56.2% (562) | 56.2% | 88.35% | 11.65% | 0.00% (0) | 0.25 / 0.58 ms |
| | Rime 雾凇 + 万象语法 | 65.7% (657) | 65.7% | 91.26% | 8.74% | 0.00% (0) | 0.44 / 0.92 ms |
| | Rime 万象 v18.4.1 + 万象语法 | 68.2% (682) | 68.3% | 91.72% | 8.28% | 0.00% (0) | 0.84 / 2.16 ms |
| | **MixedInput (无上下文)** | **77.3% (773)** | **87.3%** | **94.52%** | **5.48%** | 0.30% (3) | 8.47 / 17.53 ms |
| | **MixedInput (含上下文)** | **80.0% (800)** | **88.2%** | **95.25%** | **4.75%** | 0.40% (4) | 8.64 / 17.44 ms |
| **`lfang1_cn`**<br>(N = 1,375) | Rime 雾凇 (原版) | 65.5% (900) | 65.7% | 91.43% | 8.57% | 0.00% (0) | 0.24 / 0.44 ms |
| | Rime 雾凇 + 万象语法 | 75.0% (1,031) | 75.2% | 94.13% | 5.87% | 0.00% (0) | 0.41 / 0.82 ms |
| | Rime 万象 v18.4.1 + 万象语法 | 75.6% (1,039) | 75.9% | 94.46% | 5.54% | 0.00% (0) | 0.83 / 2.11 ms |
| | **MixedInput (无上下文)** | **82.7% (1,137)** | **90.8%** | **96.45%** | **3.55%** | 0.07% (1) | 8.62 / 18.14 ms |
| **`chieng_cn`**<br>(N = 1,645) | Rime 雾凇 (原版) | 41.9% (689) | 41.9% | 91.54% | 8.46% | 0.00% (0) | 0.25 / 0.40 ms |
| | Rime 雾凇 + 万象语法 | 53.3% (876) | 53.3% | 95.57% | 4.43% | 0.00% (0) | 0.42 / 0.87 ms |
| | Rime 万象 v18.4.1 + 万象语法 | 53.9% (887) | 53.9% | 95.71% | 4.29% | 0.00% (0) | 0.88 / 2.40 ms |
| | **MixedInput (无上下文)** | **97.6% (1,605)** | **98.9%** | **99.69%** | **0.31%** | 0.00% (0) | 4.21 / 23.52 ms |

### 4.3 `sealed_ood_cn` 五大领域细粒度表现

| 领域（句数） | Rime 雾凇 | 雾凇+语法 | 万象 v18.4.1+语法 | MixedInput (无上下文) | MixedInput (含上下文) | 无上下文领先（vs 万象+语法） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **微博口语** `colloquial` (613) | 65.9% | 73.9% | 75.9% | **79.8%** (CER 4.30%) | **80.8%** (CER 4.04%) | **+3.9 pp** |
| **非 IT 领域** `non_it_domain` (513) | 67.8% | 74.1% | 78.6% | **86.0%** (CER 3.03%) | **88.9%** (CER 2.32%) | **+7.4 pp**（含上下文 +10.3 pp） |
| **新科技** `tech_2025_2026` (165) | 45.5% | 56.4% | 59.4% | **71.5%** (CER 6.99%) | **75.2%** (CER 5.99%) | **+12.1 pp**（含上下文 +15.8 pp） |
| **长社论** `tech_editorial` (66) | 66.7% | 81.8% | 86.4% | **93.9%** (CER 0.89%) | **95.5%** (CER 1.07%) | **+7.5 pp** |
| **维基百科** `wiki_encyclopedia` (416) | 43.0% | 48.1% | 51.7% | **66.6%** (CER 9.01%) | **70.7%** (CER 7.44%) | **+14.9 pp**（含上下文 +19.0 pp） |

---

## 五、头对头误差拆解：各自的优势与短板

在严格无上下文条件下，统计 `MixedInput (无上下文)` 与 `Rime 万象 v18.4.1 + 万象语法` 的逐句胜负（双方都对 / 仅 MixedInput 对 / 仅万象对 / 双方都错）：

| 数据集 | 双方都对 | MixedInput 独胜 | 万象+语法 独胜 | 双方都错 | 独胜比（vs 旧版 Gemma-3） |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `sealed_ood_cn` (1,773) | 1,142 | **245** | 96 | 290 | **2.55 : 1**（旧版 1.99 : 1） |
| `wild_blind_cn` (1,000) | 632 | **141** | 50 | 177 | **2.82 : 1**（旧版 1.97 : 1） |
| `lfang1_cn` (1,375) | 973 | **164** | 66 | 172 | **2.48 : 1**（旧版 1.72 : 1） |
| `chieng_cn` (1,645) | 880 | **725** | 7 | 33 | **103.6 : 1**（旧版 44.9 : 1） |

### 5.1 MixedInput 的核心优势

1. **长距离语义与句法消歧（神经语言模型相对 N-gram 的代差）**：
   - Octagram 语法模型的最大搭配窗口为 6 字，超过窗口即退化为局部高频词；本地裁剪版 `Hunyuan-0.5B` 能够看见完整句法框架与跨子句语义，在非 IT 领域（+7.4 pp）、新科技（+12.1 pp）和维基百科（+14.9 pp）上拉开显著代差。
2. **多整句候选带来极高的 Top-5 兜底率（87.9% vs. 71.5%）**：
   - Rime 单句解码默认仅在候选 #1 给出完整整句，候选 #2–#5 多为前缀短词，一旦整句错一字往往需要分段选词；
   - `MixedInput` 经由 Stage-1 神经解码 + Stage-2 重打分输出多条完整备选整句，Top-5 命中率比 Top-1 高出 8–10 pp，单次数字键选词即可挽回。
3. **跨句上下文增益**：
   - 在有前文上下文的 `sealed_ood_cn`（+2.6 pp，至 80.8%）与 `wild_blind_cn`（+2.7 pp，至 80.0%）上，前文语义进一步压低 CER（如 `non_it_domain` Top-1 达 88.9%，`wiki_encyclopedia` 达 70.7%），这是纯单句无状态 Rime 难以具备的能力。

### 5.2 Rime（万象 / 雾凇）比 MixedInput 强的方面

1. **极致低延迟与轻资源占用**：
   - Rime 纯 CPU 推理 P50 仅 **0.22–0.96 ms**（P95 **0.34–2.86 ms**），不依赖专用神经网络加速器；
   - `MixedInput` 需运行本地 CoreML ANE 模型，P50 为 **8.4–8.6 ms**（P95 **17.4–19.6 ms**）。在单纯计算延迟维度上，神经语言模型不可能与静态 Trie + N-gram 查表比拼亚毫秒速度。
2. **冷门专名与精细词典覆盖**：
   - 万象独胜案例中，有相当一部分来自词库收录更细的百科专名、专业术语以及部分近音常用词偏好差异。
3. **纯中文场景绝对零英文误报**：
   - Rime 纯中文下 CN-Hijack FPR 恒为 **0.00%**；`MixedInput` 因常驻无切换中英混输，在真实 3 集 4,148 句上仍有 **8 句（0.19%）** 英文误报。

---

## 六、复现步骤

如需在后续版本复现本次纯中文横向评测，可按以下流程在 `/tmp` 中隔离运行（不污染仓库与本机 Rime 配置）：

```bash
# 0. 编译 librime 评测驱动与 Release 版 mixed-bench
mkdir -p ml/build /tmp/rime-bench/wanxiang /tmp/rime-bench/datasets /tmp/rime-bench/out
clang -O2 -Wall -Wextra -o ml/build/rime_eval ml/tools/rime_eval.c \
  -I/opt/homebrew/opt/librime/include -L/opt/homebrew/opt/librime/lib \
  -lrime -Wl,-rpath,/opt/homebrew/opt/librime/lib
(cd macos && swift build -c release --product mixed-bench)

# 1. 准备雾凇、万象 v18.4.1 与 LTS 语法模型（仅存于 /tmp）
git clone --depth 1 https://github.com/iDvel/rime-ice.git /tmp/rime-bench/rime-ice
gh release download v18.4.1 --repo amzxyz/rime_wanxiang -p "rime-wanxiang-base.zip" -D /tmp/rime-bench --clobber
gh release download LTS --repo amzxyz/RIME-LMDG -p "wanxiang-lts-zh-hans.gram" -D /tmp/rime-bench --clobber
unzip -q -o /tmp/rime-bench/rime-wanxiang-base.zip -d /tmp/rime-bench/wanxiang
cp /tmp/rime-bench/wanxiang-lts-zh-hans.gram /tmp/rime-bench/wanxiang/
sed -i '' 's#wanxiang_algebra:/base/全拼#wanxiang_algebra:/base/小鹤双拼#' /tmp/rime-bench/wanxiang/wanxiang.schema.yaml
mkdir -p /tmp/rime-bench/wanxiang-user
printf 'patch:\n  translator/enable_user_dict: false\n' > /tmp/rime-bench/wanxiang-user/wanxiang.custom.yaml

# 2. 使用 ml/build/rime_eval 运行 Rime 万象 + 语法模型（先将目标数据过滤为纯中文并清空 context / hotwords）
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
  --mode static \
  --strict-assets \
  --lexicon-bin "$HOME/Library/Application Support/MixedInput/lexicon.bin" \
  --models-dir "$HOME/Library/Application Support/MixedInput/models/neural" \
  --scheme config/shuangpin/xiaohe.json \
  --dataset /tmp/rime-bench/datasets/sealed_ood_cn_noctx.jsonl \
  --output /tmp/rime-bench/out/mixed_noctx_sealed_ood_cn.jsonl \
  --summary-json /tmp/rime-bench/out/mixed_noctx_sealed_ood_cn_sum.json
```

> 相关入口：[ml/tools/rime_eval.c](../ml/tools/rime_eval.c) · [ml/src/mixed_ml/external_cs_eval.py](../ml/src/mixed_ml/external_cs_eval.py) · 统一评测套件 [scripts/eval_suite.py](../scripts/eval_suite.py)
