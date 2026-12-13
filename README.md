# MixedInput

面向 macOS（Apple Silicon）的原生无切换中英混输输入法，默认内置**小鹤双拼**，基于 **薄外壳 + XPC 独立引擎隔离 + CoreML ANE 端侧两阶段神经流式引擎（`NeuralEngine`）+ 轻量词典兜底（`LexiconEngine` / `LexiconFallbackDecoder`）** 架构。

> 历史归档：旧版单进程词图架构（Legacy Lattice，含原词图解码器、万象 `.gram`、`en_lm.bin` 与 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

## 核心特性

- **无切换中英混输**：小鹤双拼直接连打中英混合句子（如 `woyspythonxpddma` → `我用 Python 写代码`）；纯英文词空格上屏后智能自动补空，支持直接连打 `git status`；纯英文场景直接通过系统自带 `Caps Lock` / `Ctrl+Space` 切回 macOS `ABC` 键盘。
- **进程隔离与零断联热更新**：
  - `MixedInputApp`（薄外壳）仅负责 IMK 协议、7 槽位复用候选窗、快捷键与前台上下文采集，不承载任何重型词库或模型，崩溃率趋近于零；
  - `MixedInputEngine.xpc`（独立引擎进程）承载 `NeuralEngine`、零拷贝 `MmapLexicon`（`lexicon.bin`）、`UserMemory`（`user.sqlite`）与 Echo-First 异步会话状态机，支持 `bash scripts/hot_update_engine.sh` 零断联热更新、`--models-only` 同步重载校验及 `--models-staging <dir>` 版本化原子切换与失败自动回滚；
  - `NeuralEngine` 结合一阶段流式解码器（`decoder.mlmodelc`）与二阶段语境重打分器（`NeuralRescorer`，`rescorer.mlmodelc`，底模为 80K 裁剪版 `Gemma-3-270M` CoreML Multi-Function 4 档分桶 Packed-Trie INT8 + FP16 `LogZHead`，~150 MB；自适应 Echo-First 回显 P50 < 0.2 ms / P95 < 0.6 ms，引擎流式解码 P50 ~7 ms），配合轻量 `LexiconEngine`（内部使用 `LexiconFallbackDecoder`）处理单键声母、拼写纠错、奇数前缀与深度翻页补全。
- **熟词记忆与渐进式前缀选词**：
  - `UserMemory`（`user.sqlite`）持久化记录个人词频、上下文边际与遗忘列表，单次改选即刻生效，自动记忆 2–8 字用户自造词，后台串行异步写盘零阻塞；
  - 长串输入严格按消耗编码长度降序展示候选（完整句 → 长前缀 → 短前缀 → 单字），流式单调性 100%，支持逐段选词。
- **可展开网格候选窗**：默认每行 7 个候选（`1`–`7` 快选）并显示页码与展开按钮；按 `↓` / `Tab` 或点击 `⌄` 展开为等宽滚动网格，快选数字随当前焦点行滚动，回到首行自动收起。
- **防污染上下文与自动排版**：IMK `attributedSubstring` → Accessibility API → 会话缓冲三级降级，支持退格同步、切 App 清空、空输入框识别与 15 秒空闲过期，杜绝幽灵前文干扰；支持专有名词大小写还原、盘古之白、标点语境自适应与密码框安全直出。

## 目录结构

- [config/](config/)：小鹤双拼键位表（`shuangpin/xiaohe.json`）、补充技术词表（`en_dicts/tech_supplement.txt`、`cn_dicts/tech_cn_supplement.txt`）及用户热词示例（`user_hotwords.example.yaml`）。
- [macos/](macos/)：macOS 原生纯 Swift 工程，包含 `MixedCore` 核心库、`MixedBenchCLI`（`mixed-bench`）离线/真 XPC 评测 CLI、`MixedEngineControl`（`mixed-engine-control`）引擎重载校验工具、`MixedInputApp` IMK 薄外壳、`MixedInputEngine` XPC 独立解码服务、`MixedInputManager` 个人词库管理端与单元测试/属性测试（`MixedCoreTests`）。
- [ml/](ml/)：Python 离线管线，包含词典清洗与二进制编译（`lexicon_compiler.py`、`lexicon_binary.py`）、小鹤双拼编解码（`shuangpin.py`）、核心模型导出与严格 v2 排序校准训练（`tools/`）及多维/外部双语评测套件（`eval_suite/`、`external_cs_eval.py`、`wild_noisy.py`、`data/`）。
- [docs/](docs/)：系统架构指南（[ARCHITECTURE.md](docs/ARCHITECTURE.md)）、评测体系说明（[EVALUATION_UPGRADE_PLAN.md](docs/EVALUATION_UPGRADE_PLAN.md)）、外部双语盲测说明（[EXTERNAL_BENCHMARKS.md](docs/EXTERNAL_BENCHMARKS.md)）与 Rime 对比报告（[RIME_PURE_CN_BENCHMARK.md](docs/RIME_PURE_CN_BENCHMARK.md)）。
- [scripts/](scripts/)：一键编译安装脚本（`install_macos.sh`）、外壳全量部署脚本（`deploy_app.sh`）、引擎零断联热更新与模型原子切换脚本（`hot_update_engine.sh`）、统一 9 维评测套件（`eval_suite.py`）与输入源注册脚本（`register_input_method.swift`）。

## 快速开始

### 1. 运行测试与离线基准评测

```bash
# Python 离线工具链单元测试
PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v

# Swift 核心库单元与属性测试、构建 mixed-bench
cd macos
swift test
swift build -c release --product mixed-bench

# 统一评测套件（默认归档报告到 ml/artifacts/eval/）
# 1) 冒烟快检（Core 回归护栏 + Heldout 流式延迟）
python3 scripts/eval_suite.py --profile quick --strict

# 2) 日常开发/调参（Core + Dev 公开开发集 + 真 XPC 交互 + 4 路模糊消融，强隔离不触碰封箱集）
python3 scripts/eval_suite.py --profile dev --strict --strict-assets --with-4way-fuzzy --with-interaction

# 3) 里程碑全量验收（含 Dim 6 封箱 OOD + Dim 7 动态带噪 + Dim 8 连续段落 + Dim 9 外部双语）
python3 scripts/eval_suite.py --profile milestone --strict --strict-assets --with-interaction --fetch-external

# 4) 仅跑 Dim 9 外部学术双语盲测，或对比历史基线 JSON
python3 scripts/eval_suite.py --profile external
python3 scripts/eval_suite.py --profile dev --compare ml/artifacts/eval/<baseline>.json
```

### 2. 在 Apple Silicon Mac 上编译与热更新

前置依赖：macOS 14+ (Apple Silicon)、Xcode 16+、[XcodeGen](https://github.com/yonaskolb/XcodeGen)（`brew install xcodegen`）。

```bash
# 首次安装：编译零拷贝 lexicon.bin、构建并安装 MixedInput.app 至 ~/Library/Input Methods/
bash scripts/install_macos.sh

# 日常更新解码引擎 / 模型（不重启外壳，不断联任何前台应用）
bash scripts/hot_update_engine.sh
bash scripts/hot_update_engine.sh --models-only
bash scripts/hot_update_engine.sh --models-staging /path/to/new_neural_bundle

# 仅在修改 IMK 外壳 UI / XPC 协议时全量重装
bash scripts/deploy_app.sh
```

## 开源协议

本仓库规划以 **GPL-3.0** 协议开源，词库构建脚本集成 [rime-wanxiang（万象拼音，CC BY 4.0）](https://github.com/amzxyz/rime_wanxiang) 与 [rime-ice（雾凇拼音）](https://github.com/iDvel/rime-ice)。
