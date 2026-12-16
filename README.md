# MixedInput

面向 macOS（Apple Silicon）的原生无切换中英混输输入法，默认内置**小鹤双拼**，基于 **薄外壳 + XPC 独立引擎隔离 + CoreML ANE 端侧神经流式引擎（`NeuralEngine`）+ 轻量词典兜底（`LexiconEngine` / `LexiconFallbackDecoder`）** 架构。

> 历史归档：旧版单进程词图架构（Legacy Lattice，含原词图解码器、万象 `.gram`、`en_lm.bin` 与 `CandidateReranker`）完整快照已保留在 Git Tag `v2-lattice-archive`。

## 核心特性

- **无切换中英混输**：小鹤双拼直接连打中英混合句子（如 `woyspythonxpddma` → `我用 Python 写代码`）；纯英文词空格上屏后智能自动补空，支持直接连打 `git status`；纯英文场景直接通过系统自带 `Caps Lock` / `Ctrl+Space` 切回 macOS `ABC` 键盘。
- **进程隔离与零断联热更新**：
  - `MixedInputApp`（薄外壳）仅负责 IMK 协议、7 槽位复用候选窗、快捷键与前台上下文采集，不承载任何重型词库或模型，崩溃率趋近于零；
  - `MixedInputEngine.xpc`（独立引擎进程）承载 `NeuralEngine`、零拷贝 `MmapLexicon`（`lexicon.bin`）、`UserMemory`（`user.sqlite`）与 Echo-First 异步会话状态机，支持 `bash scripts/hot_update_engine.sh` 零断联热更新、`--models-only` 同步重载校验及 `--models-staging <dir>` 版本化原子切换与失败自动回滚；
  - `NeuralEngine` 采用端侧 CoreML ANE 架构：由双分桶（`f_64` / `f_128`）流式神经解码器（`decoder.mlmodelc` + 零拷贝 `MmapDecoderLexicon`）与裁剪版 **Hunyuan-0.5B** 纯 ANE Packed-Trie 语境重打分器（`rescorer.mlmodelc`，默认 `48:32` 单分桶，配合外置零拷贝 INT8 词向量表 `rescorer_embed.bin` 与 mmap BPE 分词器 `rescorer_tokenizer.json`）协同完成解码与重排，采用 Echo-First 即时回显与异步 ANE 推理；并由轻量 `LexiconEngine`（内部使用 `LexiconFallbackDecoder`）兜底单键声母、拼写纠错、奇数前缀、深度翻页补全与无模型环境下的独立运行。
- **熟词记忆与渐进式前缀选词**：
  - `UserMemory`（`user.sqlite`）持久化记录个人词频、上下文边际与遗忘列表，单次改选即刻生效，自动记忆 2–8 字用户自造词，后台串行异步写盘零阻塞；
  - 长串输入严格按消耗编码长度降序展示候选（完整句 → 长前缀 → 短前缀 → 单字），流式单调性 100%，支持逐段选词。
- **可展开网格候选窗**：默认每行 7 个候选（`1`–`7` 快选）并显示页码与展开按钮；按 `↓` / `Tab` 或点击 `⌄` 展开为等宽滚动网格，快选数字随当前焦点行滚动，回到首行自动收起。
- **防污染上下文与自动排版**：免权限 IMK `attributedSubstring` → 会话缓冲二级降级，支持退格同步、切 App 清空、空输入框识别与 15 秒空闲过期，杜绝幽灵前文干扰；支持专有名词大小写还原、盘古之白、标点语境自适应、Emoji 表情联想与密码框安全直出。

## 目录结构

- [config/](config/)：小鹤双拼键位表（`shuangpin/xiaohe.json`）、Emoji 映射表（`emoji_map.tsv`）、补充技术词表（`en_dicts/tech_supplement.txt`、`cn_dicts/tech_cn_supplement.txt`）及用户热词示例（`user_hotwords.example.yaml`）。
- [macos/](macos/)：macOS 原生纯 Swift 工程，包含 `MixedCore` 核心库、`MixedBenchCLI`（`mixed-bench`）离线/真 XPC 评测 CLI、`MixedEngineControl`（`mixed-engine-control`）引擎重载校验工具、`MixedInputApp` IMK 薄外壳、`MixedInputEngine` XPC 独立解码服务、`MixedInputManager` 个人词库管理端与单元测试/属性测试（`MixedCoreTests`）。
- [ml/](ml/)：Python 离线管线，包含词典清洗与二进制编译（`lexicon_compiler.py`、`lexicon_binary.py`）、小鹤双拼编解码（`shuangpin.py`）、核心模型导出与严格 v2 排序校准训练（`tools/`）及多维/外部双语评测套件（`eval_suite/`、`external_cs_eval.py`、`wild_noisy.py`、`data/`）。
- [scripts/](scripts/)：一键编译安装脚本（`install_macos.sh`）、外壳全量部署脚本（`deploy_app.sh`）、引擎零断联热更新与模型原子切换脚本（`hot_update_engine.sh`）、发行包构建脚本（`build_release_artifacts.sh`）、端侧模型发布脚本（`publish_models_release.sh`）、本地签名证书脚本（`setup_dev_cert.sh`）、统一 9 维评测套件（`eval_suite.py`）与输入源注册脚本（`register_input_method.swift`）。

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

### 2. 在 Apple Silicon Mac 上安装（仅支持 macOS 26.0+）

#### 方式 A：下载预编译安装包（推荐，免装 Xcode）

1. 前往 [GitHub Releases](https://github.com/ayanami-desu/mixed-input/releases/latest) 下载 `MixedInput-<version>-macos26-arm64.pkg` 并安装（装至 `~/Library/Input Methods/MixedInput.app`，内置预编译 `lexicon.bin`，升级时自动保留个人词库与热词）。
   - 如因 Ad-hoc 签名被 macOS Gatekeeper 拦截，在终端执行 `xattr -dr com.apple.quarantine ~/Downloads/MixedInput-*.pkg` 后再次打开。
2. 在 **系统设置 → 键盘 → 输入法** 中添加 **MixedInput**。
3. 切换到 MixedInput 后，点击顶部菜单栏 MixedInput 图标 → **「下载神经模型…」**，自动从 [`models-latest`](https://github.com/ayanami-desu/mixed-input/releases/tag/models-latest) 下载模型包、校验 SHA-256 与 `manifest.json`、原子安装并热重载引擎（无需重启输入法，也支持在管理窗口中填写自定义镜像直链）。未下载模型前输入法会自动以 `LexiconEngine` 词典模式正常运行。

#### 方式 B：从源码编译安装

前置依赖：**macOS 26.0+ (Apple Silicon)**、**Xcode 26.0+**、[XcodeGen](https://github.com/yonaskolb/XcodeGen)（`brew install xcodegen`）、`python3`（≥ 3.10）。

```bash
# （可选）创建本地代码签名证书 "MixedInput Dev"，跨构建保持稳定代码身份
bash scripts/setup_dev_cert.sh

# 首次安装：下载词库、编译 lexicon.bin、构建并安装 MixedInput.app 至 ~/Library/Input Methods/
bash scripts/install_macos.sh

# 日常更新解码引擎 / 本地模型目录（不重启外壳，不断联任何前台应用）
bash scripts/hot_update_engine.sh
bash scripts/hot_update_engine.sh --models-only
bash scripts/hot_update_engine.sh --models-staging /path/to/new_neural_bundle

# 仅在修改 IMK 外壳 UI / XPC 协议时全量重装
bash scripts/deploy_app.sh
```

> **维护者发版**：推送 `vX.Y.Z` Tag 将由 GitHub Actions（`.github/workflows/release.yml`）在 `macos-26` Runner 上自动跑全量单测并构建发布 `.pkg`、`.zip` 与 `SHA256SUMS.txt`；更新端侧神经模型时在本地运行 `bash scripts/publish_models_release.sh` 校验并更新固定 Tag `models-latest`（不抢占 App 的 Latest 标记）。

## 开源协议

本项目采用**代码与模型权重分层授权**：

- **源代码与配置**：以 **GPL-3.0** 协议开源，详见 [LICENSE](LICENSE)；第三方词库与 Emoji 数据署名见 [NOTICE](NOTICE)（集成 [rime-ice（雾凇拼音，GPL-3.0）](https://github.com/iDvel/rime-ice)、[rime-wanxiang（万象拼音，CC BY 4.0）](https://github.com/amzxyz/rime_wanxiang) 与 Emojibase / Emojilib）。
- **端侧神经模型权重（独立授权，不适用 GPL-3.0）**：详见 [MODEL_LICENSE.md](MODEL_LICENSE.md)。其中语境重排模型基于 `tencent/Hunyuan-0.5B` 裁剪微调（Built with Tencent Hunyuan），遵循 **Tencent Hunyuan Community License Agreement**；自研流式解码器采用 **Apache-2.0** 协议发布。
