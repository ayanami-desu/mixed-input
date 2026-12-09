# MixedInput

面向 macOS（Apple Silicon）的纯 Swift 单进程无切换中英混输输入法，默认内置**小鹤双拼**，基于 **Joint Lattice 联合词图 + 万象 `.gram` 中文 LM + `en_lm.bin` 英文统计 LM + 碰撞安全工作区热词 + 20 维线性精排 + 可选 CoreML ANE 神经重排** 架构。

## 核心特性

- **无切换中英混输**：小鹤双拼直接连打中英混合句子（如 `woyspythonxpddma` → `我用 Python 写代码`）；纯英文词空格上屏后智能自动补空，支持直接连打 `git status`；点按 `Shift` 可在 `中`/`英` 模式间切换并弹出轻量 HUD。
- **纯 Swift 单进程极速引擎**：
  - `MixedCore` 通过 `InputEngine` 协议与 `MixedInputApp`（IMK 前端）解耦；
  - 联合词图（`MixedLatticeDecoder`）融合小鹤双拼、零拷贝 `MmapLexicon`（`lexicon.bin`）、英文/技术 Token（CamelCase、域名、版本号）、可选 `RimeGramLM` 中文语言模型、`EnglishStatisticalLM`（`en_lm.bin`）英文统计语言模型与 `CandidateReranker` 20 维线性精排；
  - 碰撞安全分层工作区热词（Tier-1 直通词图 / Tier-2 撞码短词隔离防护）与热词文件热重载。
- **熟词记忆与渐进式前缀选词**：
  - `UserMemory`（`user.sqlite`）持久化记录个人词频、上下文边际与遗忘列表，单次改选即刻生效，自动记忆 2–8 字用户自造词，后台串行异步写盘零阻塞；
  - 长串输入按消耗编码长度降序展示候选（完整句 → 长前缀 → 短前缀 → 单字），支持逐段选词并同时学习完整词组与子词组。
- **可展开网格候选窗**：默认每行 7 个候选（`1`–`7` 快选）并显示页码与展开按钮；按 `↓` / `Tab` 或点击 `⌄` 展开为等宽滚动网格，快选数字随当前焦点行滚动，回到首行自动收起。
- **深度上下文与自动排版**：IMK `attributedSubstring` → Accessibility API → 会话缓冲三级降级，结合前台 App 调整中英先验；支持专有名词大小写还原、可开关盘古之白、标点语境自适应与密码框自动安全直出。

## 目录结构

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：当前完整技术栈、四层可插拔解码架构、CoreML ANE 神经重排与离线工具链全景图。
- [config/](config/)：小鹤双拼键位表（`shuangpin/xiaohe.json`）、补充技术词表（`en_dicts/tech_supplement.txt`、`cn_dicts/tech_cn_supplement.txt`）、晶格与精排权重（`lattice_weights.json`、`reranker_weights.json`、`class_lm.json`）及用户热词示例（`user_hotwords.example.yaml`）。
- [macos/](macos/)：macOS 原生纯 Swift 工程，包含 `MixedCore` 核心库、`MixedBenchCLI`（`mixed-bench`）离线评测 CLI、`MixedInputApp` IMK 输入法、`MixedInputManager` 个人词库管理端与单元测试/属性测试（`MixedCoreTests`）。
- [ml/](ml/)：Python 离线管线，包含词典清洗与二进制编译（`lexicon_compiler.py`、`lexicon_binary.py`）、英文统计 LM 训练器（`en_lm/`、`en_lm_trainer.py`）、小鹤双拼编解码（`shuangpin.py`）、晶格/精排权重训练（`train_lattice_weights.py`、`train_reranker.py`）与 8 维/外部双语评测套件（`eval_suite/`、`external_cs_eval.py`、`wild_noisy.py`、`data/`）。
- [scripts/](scripts/)：一键编译安装脚本（`install_macos.sh`）、热部署脚本（`deploy_app.sh`）、8 维硬标准评测套件（`eval_suite.py`）、外部中英混输评测入口（`eval_external_cs.py`）与输入源注册/去重脚本（`register_input_method.swift`）。

## 快速开始

### 1. 运行测试与离线基准评测

```bash
# Python 离线工具链单元测试
cd ml
python3 -m unittest discover -s tests -v

# Swift 核心库单元与属性测试、构建 mixed-bench
cd ../macos
swift test
swift build -c release --product mixed-bench

# 运行 296 题基准 + 500 代码标识符噪声误触发回归
.build/release/mixed-bench \
  --lexicon-bin "$HOME/Library/Application Support/MixedInput/lexicon.bin" \
  --scheme ../config/shuangpin/xiaohe.json \
  --hotwords ../config/user_hotwords.example.yaml \
  --dataset ../ml/data/benchmark_all.jsonl \
  --workspace-noise ../ml/data/workspace_noise_500.txt \
  --noise-mode tiered --verbose-fp >/dev/null
```

如果本地已放置 Rime `.gram` 语言模型，可附加 `--gram <model.gram>` 一并评测。

### 2. 在 Apple Silicon Mac 上一键编译与安装

前置依赖：macOS 14+ (Apple Silicon)、Xcode 16+、[XcodeGen](https://github.com/yonaskolb/XcodeGen)（`brew install xcodegen`）。

```bash
# 一键拉取万象/雾凇词库与万象语法模型、编译零拷贝 lexicon.bin、构建 Release 版 MixedInput.app 并就地安装到 ~/Library/Input Methods/
bash scripts/install_macos.sh
```

安装脚本会自动完成词库编译、就地覆盖安装、`lsregister` 注册与输入源去重，通常**无需注销**，直接在 **系统设置 → 键盘 → 输入法** 中添加 `MixedInput` 即可。

## 开源协议

本仓库规划以 **GPL-3.0** 协议开源，词库与语法模型构建脚本集成 [rime-wanxiang（万象拼音，CC BY 4.0）](https://github.com/amzxyz/rime_wanxiang)、[RIME-LMDG（万象语言模型）](https://github.com/amzxyz/RIME-LMDG) 与 [rime-ice（雾凇拼音）](https://github.com/iDvel/rime-ice)。
