# MixedInput 架构与解码策略

> 定位：面向 macOS（Apple Silicon）的**纯 Swift 单进程同步**无切换中英混输输入法（默认内置**小鹤双拼**）。无本地大模型、无独立 XPC 推理进程、无异步候选跳变，单次按键同步解码在毫秒级完成。

---

## 1. 总体架构

`MixedInputApp`（macOS `InputMethodKit` 壳）通过极简同步协议 `InputEngine` 与核心引擎 `MixedCore` 解耦，单次按键从采集上下文到刷新候选窗在同一进程内同步完成：

```mermaid
flowchart TB
    Key["用户按键 / 光标上下文"] --> Ctrl["MixedInputController<br/>Shift 模式切换 / 智能空格 / 标点自适应"]
    Ctrl --> Ctx["ContextProvider<br/>IMK -> AXUIElement -> 会话缓冲 + 前台 App 先验"]
    Ctrl --> WS["WorkspaceHotwordService<br/>会话 / 安全剪贴板 / 窗口标题 / 外部符号"]
    Ctrl --> Sess["CompositionSession<br/>渐进式前缀锁定与逐段组装"]
    Sess --> Engine["MixedEngine (InputEngine 同步协议)"]

    subgraph Core["MixedCore 同步解码流水线 (<2 ms)"]
        Engine --> Lattice["Stage 1: MixedLatticeDecoder<br/>原始按键流中英混合 DAG + Beam Search Viterbi"]
        Lattice --> Lex["LexiconStore (SQLite + 内存索引)<br/>雾凇词库 + 英文/技术词表 + 用户热词 + user_freq 熟词记忆"]
        Lattice --> Gram["RimeGramLM (可选零拷贝 .gram)<br/>中文词间搭配语言模型"]
        WS -->|"Tier-1 安全直通"| Lex
        Lattice -->|"Top-10 整句候选"| Rerank["Stage 2: PostLatticeDisambiguator<br/>14 维双向语境线性重排 (<0.05 ms)"]
        WS -->|"Tier-2 撞码短词弱特征"| Rerank
        Rerank --> Prefix["interleavePrefixCandidates<br/>按消耗编码长度严格非递增排布"]
    end

    Prefix --> Fmt["MixedTextFormatter<br/>大小写还原 / 盘古之白 / 标点规则"]
    Fmt --> UI["CandidateWindowController<br/>7 候选/行 · 可展开等宽滚动网格 · 滚动数字快选"]
    Ctrl --> HUD["ModeIndicatorWindowController<br/>中 / 英 轻量切换 HUD"]
```

核心实现入口：
- 引擎边界：[InputEngine.swift](macos/Sources/MixedCore/Engine/InputEngine.swift)
- 词图解码：[MixedLatticeDecoder.swift](macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift)
- 后验消歧：[PostLatticeDisambiguator.swift](macos/Sources/MixedCore/Decoder/PostLatticeDisambiguator.swift)
- 词库与学习：[LexiconStore.swift](macos/Sources/MixedCore/Lexicon/LexiconStore.swift)、[RimeGramLM.swift](macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)
- 工作区热词：[WorkspaceHotwordService.swift](macos/Sources/MixedCore/Context/WorkspaceHotwordService.swift)、[WorkspaceIdentifierClassifier.swift](macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift)
- 组句会话：[CompositionSession.swift](macos/Sources/MixedCore/Engine/CompositionSession.swift)
- 候选窗与按键路由：[CandidateWindowController.swift](macos/Sources/MixedInputApp/CandidateWindowController.swift)、[CompositionKeyRouter.swift](macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift)

---

## 2. 两阶段解码流水线

### 2.1 第一阶段：Joint Lattice 联合词图

小鹤双拼与英文单词存在大量编码重叠（如 `ui` = `shi`/`UI`、`ts` = `tong`/`TS`、`go` = `guo`/`Go`、`ai` = `ai`/`AI`），因此绝不预先将整串按键强转全拼，而是直接在**原始按键流**上构建中英混合 DAG，采用负对数概率 + Beam Search Viterbi 求解 Top-K 路径：

- **中文双拼边**：按偶数长度（2–16 键，对应 1–8 字词）映射小鹤双拼并查词库；末尾存在未输完的奇数残码时，补齐声母简拼前缀边。
- **英文 / 技术 Token 边**：大小写不敏感查英文词典、技术词表与热词并还原规范大小写（如 `pytorch` → `PyTorch`）；对含大写字母、CamelCase、域名、版本号的片段构造原子强英文边；双拼串中的独立数字保留为数字边，避免被误吞为英文 OOV。
- **中文语言模型与切分平滑**：可选接入零拷贝 [RimeGramLM.swift](macos/Sources/MixedCore/Lexicon/RimeGramLM.swift)（`.gram` 语料）提供中文词间搭配加分，配合 `segmentBasePenalty` 抑制碎字切分，保证长词与完整英文词优先。

### 2.2 第二阶段：14 维双向语境轻量消歧

从左到右的 Viterbi 在解码开头短码时看不到**右侧语境**（例如输入 `tsleixgbcl`，需要看到后半句“类型报错了”才能把开头判成 `TS` 而非“同”）。

[PostLatticeDisambiguator.swift](macos/Sources/MixedCore/Decoder/PostLatticeDisambiguator.swift) 对词图 Top-10 整句候选提取 14 维可解释特征，结合 [disambiguator_weights.json](config/disambiguator_weights.json)（`<2 KB`、`<0.05 ms`）做线性重排，同时保留第 11–63 名候选供多页翻选：

| 维度分组 | 特征说明 |
| :--- | :--- |
| 词图与语言模型 | 词图分差（`lattice_margin`）、`.gram` 未命中比例、`.gram` 平均搭配分、单字中文碎片比例 |
| 双向语境（短码消歧） | 短码英文基础保守惩罚 × 句内工程词 / 前文工程词 / 句内日常口语 / 前文日常口语 / 同句其它英文词共现 |
| 工作区与 App 先验 | 命中工作区 Tier-2 短码特征、前台 App 英文优先（IDE/终端）或中文优先（聊天软件） |
| 领域一致性 | 技术语境下的工程中文词偏好（如“编译”“依赖”“复用”“协程”“微调”等） |

---

## 3. 词库、碰撞安全热词与个性化学习

### 3.1 静态词库与用户热词
- 基础词库由 [lexicon_compiler.py](ml/src/mixed_ml/lexicon_compiler.py) 离线编译为本地 SQLite，融合雾凇拼音（`8105` / `base` / `ext` / `tencent`）、英文词典与补充技术词表（[tech_supplement.txt](config/en_dicts/tech_supplement.txt)）。
- 用户热词表（默认 `~/.config/mixed-input/hotwords.yaml`，示例见 [user_hotwords.example.yaml](config/user_hotwords.example.yaml)）通过 [HotwordsFileWatcher.swift](macos/Sources/MixedCore/Config/HotwordsFileWatcher.swift) 监听文件直改与原子替换，运行时热重载。

### 3.2 碰撞安全动态工作区热词
[WorkspaceHotwordService.swift](macos/Sources/MixedCore/Context/WorkspaceHotwordService.swift) 在零权限前提下采集：近期上屏标识符、安全剪贴板（自动跳过密码管理器标记及疑似密钥/哈希，10 分钟 TTL）、可选外部符号文件（`~/.config/mixed-input/workspace_symbols.txt`），以及已授权辅助功能时的当前窗口标题；**严格禁止**从 IMK 进程扫描本地磁盘目录。

采集到的标识符经 [WorkspaceIdentifierClassifier.swift](macos/Sources/MixedCore/Lexicon/WorkspaceIdentifierClassifier.swift) 严格分两层处理：
- **Tier-1（安全直通）**：长度 ≥5 或包含大写/数字/`_`/`-`/`.`（且非 2 字母纯字母）的标识符，直接注入词图；
- **Tier-2（撞码隔离）**：2–4 字母高冲突短码（如 `ui`、`ts`、`go`、`db`、`api`、`code`），**绝不**直接加权进词库以防劫持日常中文，仅作为弱上下文特征送入后验消歧器。

### 3.3 熟词记忆与用户自造词
- 启动时从 SQLite `user_freq` 表全量加载用户的历史选词频次与最近使用时间戳（`last_used_ts`）。
- 排序公式结合频次倍率与近因因子，确保**单次改选即可压过基础高频词**（例如 `l` 改选 `了` 后立即排在 `来` 之前）。
- 2–8 字纯中文用户选词会自动物化进内存自造词表（`userPhraseMemory`），下次连打直接出词。

---

## 4. 渐进式前缀选词与逐段组装

连续输入较长编码时，纯整句候选往往无法一次命中目标。[MixedLatticeDecoder.swift](macos/Sources/MixedCore/Decoder/MixedLatticeDecoder.swift) 与 [CompositionSession.swift](macos/Sources/MixedCore/Engine/CompositionSession.swift) 配合提供渐进式选词：

1. **严格长度单调排布**：`interleavePrefixCandidates` 先展示少量完整句候选，再按**消耗编码长度严格非递增**依次展示较长前缀词、较短前缀词与首音节单字，杜绝向后翻页时再次冒出长句。
2. **逐段锁定与回退**：选中前缀候选后，会话仅锁定该段文本并消费对应前缀编码，剩余编码立即重新解码；按退格键先删剩余编码，删空后再逐段解锁已锁定片段。
3. **双粒度学习**：整句拼完上屏时，同时向 `user_freq` 学习「拼装出的完整词组」以及「用户显式挑选的子片段」。

---

## 5. 上下文、排版与交互策略

### 5.1 三级上下文降级与隐私保护
[ContextProvider.swift](macos/Sources/MixedCore/Context/ContextProvider.swift) 按以下顺序获取光标前文，并结合前台 App Bundle ID 判断中英先验：
1. **敏感框拦截**：检测到 `IsSecureEventInputEnabled()` 或 `AXSecureTextField` 时，立即关闭上下文读取并退回安全直出。
2. **Level 1**：IMK 原生 `selectedRange()` + `attributedSubstring(from:)`（零额外权限）。
3. **Level 2**：已授辅助功能权限时，通过 `AXUIElement` 读取焦点控件文本。
4. **Level 3**：本地会话已上屏环形缓冲（切换窗口或移动光标后清空）。

### 5.2 空格、排版与模式切换
- **延迟智能补空**（[MixedTextFormatter.swift](macos/Sources/MixedCore/Formatter/MixedTextFormatter.swift)）：纯英文词按空格上屏后仅置位待补空标记，紧接着继续输入英文词时自动补 1 个半角空格（如连打 `git status`）；若紧跟标点、回车或退格则自动取消，不产生多余尾空格。
- **排版自动化**：支持可开关的盘古之白（中英/数字边界自动补空）与中英标点语境自适应（小数点、域名/属性访问自动保持半角）。
- **模式切换**：点按 `Shift` 在**中英混输**与**纯英文直出**模式间切换，由 [ModeIndicatorWindowController.swift](macos/Sources/MixedInputApp/ModeIndicatorWindowController.swift) 弹出统一配色的 `中` / `英` 轻量 HUD；系统级 Caps Lock 行为遵循 macOS 系统设置。

### 5.3 可展开滚动网格候选窗
由 [CandidateWindowController.swift](macos/Sources/MixedInputApp/CandidateWindowController.swift) 与 [CompositionKeyRouter.swift](macos/Sources/MixedCore/Engine/CompositionKeyRouter.swift) 共同驱动：
- **默认单行**：每行展示 **7** 个候选（`1`–`7` 快选），右侧固定显示当前行/总行数（如 `1/5`）与展开按钮 `⌄`。
- **展开网格**：按 `↓` / `Tab` 或点击 `⌄` 展开为 7 列等宽垂直滚动网格（默认同时可见 4 行）；`1`–`7` 快选数字随当前焦点行同步滚动，方便盲选。
- **对称收起**：按 `↑` / `←` / `-` / `PageUp` 回到首行，或点击 `⌃`、继续输入、上屏、清空时自动收起为单行。

---

## 6. 质量与部署约束

- **属性测试护栏**（见 [AGENTS.md](AGENTS.md)）：修复过的每一个核心 Bug 都会沉淀为 [PropertyTests.swift](macos/Tests/MixedCoreTests/PropertyTests.swift) 中的属性测试不变量（覆盖碰撞分层、`.gram` 编码单射、残码补全、翻页/展开网格、熟词持久化、候选长度单调性、Bundle 元数据与 TIS 去重等）。
- **离线评测**：使用 `mixed-bench` 对 [benchmark_all.jsonl](ml/data/benchmark_all.jsonl)（296 例）与 [workspace_noise_500.txt](ml/data/workspace_noise_500.txt)（500 代码标识符噪声集）回归验证。
- **就地安装与 TIS 去重**：[install_macos.sh](scripts/install_macos.sh) 采用 `ditto` 就地覆盖 `~/Library/Input Methods/MixedInput.app`，清理 `DerivedData` 的 LaunchServices 注册，并由 [register_input_method.swift](scripts/register_input_method.swift) 清理 `AppleEnabledInputSources` 与 `AppleEnabledThirdPartyInputSources` 重复项，防止 macOS 系统设置中出现重复输入法条目。
