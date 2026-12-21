# MixedInput 代码库指令规范

## 作用域与权威事实源

- 本文件适用于整个 `MixedInput` 仓库（macOS Apple Silicon 原生无切换中英混输输入法：`macos/` Swift 工程、`ml/` Python 离线管线与评测套件、`config/` 静态配置、`scripts/` 构建部署脚本）。
- 平台与模型事实以代码和清单为准，勿轻信滞后的文档描述：当前目标平台为 **macOS 26.0+ / arm64 / Swift 6.0（`swift-tools-version: 6.2`）**（见 `macos/Package.swift`、`macos/project.yml`），语境重打分模型为裁剪版 **Hunyuan-0.5B（`rescorer.mlmodelc` + `rescorer_embed.bin`）**（见 `ml/tools/export_hunyuan_rescorer_coreml.py`）。
- 修改 Xcode Target、资源打包或编译设置时，仅编辑 `macos/project.yml` 后执行 `xcodegen generate`；禁止手工修改 gitignored 的 `macos/MixedInput.xcodeproj/project.pbxproj`。
- 调整 SPM 库、CLI 或单测 Target 时，同步维护 `macos/Package.swift`。
- 更新 Emoji 映射表时，修改 `ml/tools/build_emoji_map.py` 并重新生成 `config/emoji_map.tsv`，遵循纯 Emoji、单键最多 3 项及英文停用词过滤策略。

## 运行环境与常用命令

- 前置工具：Apple Silicon macOS 26+、Xcode 26+、`xcodegen`、`python3`（>= 3.10）；CoreML/PyTorch 导出脚本需额外准备含 `torch` 与 `coremltools` 的环境。
- Python 核心工具链（`ml/src/mixed_ml`）仅依赖 Python 标准库，测试请使用 `unittest`（系统 Python 未安装 `pytest`）：
  - Python 全量单测：`PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v`
  - Python 定向单测：`PYTHONPATH=ml/src python3 -m unittest ml/tests/test_<module>.py -v`
- Swift 核心库测试与 CLI 构建（在 `macos/` 下执行）：
  - 定向单测：`cd macos && swift test --filter <TestClassOrMethod>`
  - 全量单测：`cd macos && swift test`（部分测试会读取 `~/Library/Application Support/MixedInput/` 下的实时 `lexicon.bin` 与 `models/neural`，缺失时自动 `XCTSkip`）
  - 构建离线/真 XPC 评测工具：`cd macos && swift build -c release --product mixed-bench`
  - 构建引擎热重载校验工具：`cd macos && swift build --product mixed-engine-control`
- 统一评测套件（需先构建 Release 版 `mixed-bench`；核心实现位于 `ml/src/mixed_ml/eval/`，数据集位于 `ml/data/eval/`，报告默认归档至 `ml/artifacts/eval/runs/`）：
  - 冒烟与 A/A 确定性快检：`python3 scripts/eval.py --profile test --strict`
  - 日常开发/调参：`python3 scripts/eval.py --profile dev --strict`（可选 `--with-diagnostics` 附带流式与容错诊断切片，不门控）
  - 里程碑全量验收：`python3 scripts/eval.py --profile milestone --holdout <path> --strict`（配对回放 + 可选 `--run-perf`、`--rime-results`、`--usage-daily`）
  - 真实使用日报汇总：`python3 scripts/eval.py --usage-only`
  - 基线固定与对比：`python3 scripts/eval.py --profile dev --no-compare --strict --pin-baseline` 或 `--compare ml/artifacts/eval/<baseline>.json`

## 架构设计与边界

- **薄外壳与 XPC 进程隔离**：
  - `macos/Sources/MixedInputApp/` 仅负责 IMK 协议桥接、候选窗 UI、快捷键与前台上下文探测；禁止在 `MixedInputApp` 中引入重型词库、CoreML 模型、解码状态机或 `UserMemory` 逻辑。
  - `macos/Sources/MixedInputEngine/` 托管 `EngineRuntime`，将 CoreML 神经解码/重打分、`MmapLexicon`、`UserMemory`（SQLite）、`InputSessionHost` 与 `WorkspaceHotwordService` 完全隔离在 `MixedInputEngine.xpc` 进程内。
  - `macos/Sources/MixedCore/` 承载全部可复用的跨目标核心逻辑，并通过 `MACH_O_TYPE: staticlib` 静态链接到 App、XPC 与 `MixedInputManager`。
- **XPC 通信协议**：`macos/Sources/MixedCore/XPC/EngineXPCProtocol.swift` 采用 JSON 编码的 `Data` 载荷与 `MixedInputEngineXPC.protocolVersion` 版本号；修改线协议结构时必须同步更新调用双方并全量重装外壳。
- **流式神经解码与兜底边界**：`NeuralEngine` 负责流式神经解码（`decoder.mlmodelc`）+ Packed-Trie 语境重打分（`NeuralRescorer` / `rescorer.mlmodelc`），`LexiconEngine` / `LexiconFallbackDecoder` 负责单键声母、奇数前缀、超长回退与深度翻页。
- **零污染记忆约束**：由超时降级产生的候选（`CandidatePresentationState.isFallbackOnly == true`）严禁写入或污染 `UserMemory`。
- **命名规范**：新增或修改的文件、类型、函数、变量、注释及文档均须使用明确表达职责的术语（如 `decoder`、`lattice`、`rescorer`、`ranker`、`prefixKV`、`fallback`、`formatter`）；既有历史协议或兼容字段不得沿用到新增代码中。

## 跨语言契约与实现约束

- **二进制词库契约（`MXLEX01`）**：修改 `lexicon.bin` 格式、8 字节对齐布局、`EntryFlags` 位定义或 Q10 `scoreQ` 量化比例（`1024.0`）时，必须同步更新 `ml/src/mixed_ml/lexicon_binary.py` 与 `macos/Sources/MixedCore/Lexicon/MmapLexicon.swift`，并同时运行两端测试。
- **外置词向量表契约（`MXEMB01`）**：修改 `rescorer_embed.bin`（逐行对称 INT8 + FP16 scale）布局时，必须同步更新 `ml/tools/export_hunyuan_rescorer_coreml.py` 与 `macos/Sources/MixedCore/Decoder/MmapEmbeddingTable.swift` 中的 `MmapEmbeddingTable`。
- **模型资产清单与原子切换**：`models/neural/manifest.json` 校验 `decoder_vocab.json`、`decoder_lexicon.bin`、`rescorer_embed.bin`、`rescorer_tokenizer.json` 及 `.mlmodelc` 目录递归 SHA-256（见 `macos/Sources/MixedCore/Engine/ModelAssetManifest.swift`）。使用 `scripts/hot_update_engine.sh --models-staging <dir>` 时，`~/Library/Application Support/MixedInput/models/neural` 必须是版本符号链接，脚本会先校验清单并通过 `mixed-engine-control verify-bundle` 预热 ANE 分桶，失败自动回滚。
- **评测封箱隔离纪律**：日常开发与调参严格限定使用 `scripts/eval.py --profile test` 或 `--profile dev`（数据集 `ml/data/eval/` 下的 `smoke.jsonl` / `dev.jsonl`）；严禁针对里程碑新鲜封箱集（`--profile milestone` 的 `--holdout`）或历史封箱集（`ml/data/benchmark_sealed_ood.jsonl`）调参或拟合权重，里程碑集仅在发版验收时一次性使用后归档至 `ml/data/eval/archive.jsonl`。
- **工作区与隐私卫生**：禁止提交任何本地构建与发行产物、模型权重、评测报告、数据库文件以及个人热词和摩擦日志，具体排除规则以 `.gitignore` 为准。

## 验证与部署流程

- 修改 `ml/src/`、`ml/tools/` 或 `config/` 后：运行 `PYTHONPATH=ml/src python3 -m unittest discover -s ml/tests -v`。
- 修改 `macos/Sources/MixedCore/` 或 `macos/Tests/` 后：先运行定向 `swift test --filter ...`，合并前运行全量 `cd macos && swift test`。
- 涉及解码、排序、格式化、上下文或模型权重变更时：先重新编译 Release 版 `mixed-bench`，再执行 `python3 scripts/eval.py --profile test --strict` 或 `python3 scripts/eval.py --profile dev --strict` 确认主指标与 Hard Guardrail 全绿。
- 本地安装与更新路径（默认优先使用本地证书 `"MixedInput Dev"`，可通过 `bash scripts/setup_dev_cert.sh` 创建或通过 `MIXEDINPUT_CODESIGN_IDENTITY` 覆盖，缺失时降级为 ad-hoc `-`）：
  - 仅更新引擎代码（零断联，不重启 `MixedInputApp`）：`bash scripts/hot_update_engine.sh`
  - 仅热重载/原子切换神经模型：`bash scripts/hot_update_engine.sh --models-only` 或 `bash scripts/hot_update_engine.sh --models-staging <dir>`
  - 修改 `MixedInputApp` 外壳、候选窗 UI、`MixedInputManager` 或 XPC 协议后全量重装：`bash scripts/deploy_app.sh`
  - 首次环境搭建与词库全量编译安装：`bash scripts/install_macos.sh`
- GitHub Release 分发采用**应用与模型解耦**机制：
  - **应用发版（`.github/workflows/release.yml` + `scripts/build_release_artifacts.sh`）**：推送 `v*.*.*` Tag（或手动 `workflow_dispatch`）在 `macos-26` Runner 上运行 Python + Swift 全量单测，动态向构建产物内的 3 个 `Info.plist` 注入版本号（不污染仓库源码），产出用户级 `.pkg`（内置预编译 `lexicon.bin` 与零 CLT 依赖的 `register-input-method`，`postinstall` 沿用就地 `ditto` 覆盖约束）与 `.zip` + `SHA256SUMS.txt`；默认 Ad-hoc 签名，配置 `APPLE_APP_CERT_P12` / `APPLE_NOTARY_*` Secrets 后自动启用 Developer ID 签名与公证；含 `-alpha`/`-beta`/`-rc` 的 Tag 自动标为 Pre-release。
  - **神经模型发版（`scripts/publish_models_release.sh`）**：模型包固定托管在 Tag `models-latest`（对应 `NeuralModelInstaller.defaultModelTag`），本地校验 `manifest.json` 与 `mixed-engine-control verify-bundle` 后打包上传并固定带 `--latest=false`，避免更新模型抢占 App 的 Latest 标记。

## 安全策略与审批

- 执行 `scripts/install_macos.sh`、`scripts/deploy_app.sh`、`scripts/hot_update_engine.sh` 或 `scripts/setup_dev_cert.sh` 前须征得用户确认：这些脚本会改动用户本机 `~/Library/Input Methods/MixedInput.app`、`~/Library/Application Support/MixedInput/` 或登录钥匙串证书，且 `deploy_app.sh` / `install_macos.sh` 会重启 `MixedInputApp` 及 macOS 输入法系统服务。
- 执行 `scripts/publish_models_release.sh`（非 `--dry-run`）或推送 `v*.*.*` Tag 前须征得用户确认：前者会更新远端 `models-latest` Tag 与公开模型资产，后者会触发 GitHub Actions 自动公开发布正式 Release。
- 严禁删除 `~/Library/Input Methods/MixedInput.app` 顶层目录后再拷贝安装；必须按脚本中的就地 `ditto` 流程覆盖内部子目录，避免 HIToolbox 将 MixedInput 从 `AppleEnabledInputSources` 移除。
