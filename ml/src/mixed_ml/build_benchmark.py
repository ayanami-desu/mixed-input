"""Build the expanded 160+ case Xiaohe Shuangpin + English mixed evaluation benchmark (benchmark_v1.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Sequence, Tuple

from mixed_ml.shuangpin import encode_mixed_text, load_xiaohe

# Tuple: (id, category, context, hotwords, expected_target, lowercase_en, strip_hyphen)
CaseSpec = Tuple[str, str, str, Sequence[str], str, bool, bool]

BENCHMARK_SPECS: List[CaseSpec] = [
    # --- 1. Proper noun casing (30 cases) ---
    ("pn_001", "proper_noun_casing", "我最近在学深度学习，", ["PyTorch"], "我用 PyTorch 写代码", True, False),
    ("pn_002", "proper_noun_casing", "实验环境：", ["macOS", "MLX", "Qwen3"], "在 macOS 上用 MLX 微调 Qwen3", True, False),
    ("pn_003", "proper_noun_casing", "后端接口准备", ["FastAPI", "SQLite"], "用 FastAPI 接入 SQLite 数据库", True, False),
    ("pn_004", "proper_noun_casing", "刚刚升级了", ["iOS", "macOS"], "升级完 macOS 和 iOS 都很流畅", True, False),
    ("pn_005", "proper_noun_casing", "大模型推理需要", ["KV-Cache", "LoRA"], "开启 KV-Cache 并加载 LoRA 权重", True, True),
    ("pn_006", "proper_noun_casing", "代码已经推到", ["GitHub", "Docker"], "代码推到 GitHub 自动构建 Docker 镜像", True, False),
    ("pn_007", "proper_noun_casing", "我平时经常问", ["ChatGPT", "GPT-4o"], "用 ChatGPT 和 GPT-4o 辅助写文档", True, True),
    ("pn_008", "proper_noun_casing", "前端项目全部改用", ["TypeScript"], "前端代码全面迁移到 TypeScript", True, False),
    ("pn_009", "proper_noun_casing", "老系统还是用", ["JavaScript"], "维护一段祖传 JavaScript 脚本", True, False),
    ("pn_010", "proper_noun_casing", "容器编排用的是", ["Kubernetes"], "把微服务部署到 Kubernetes 集群", True, False),
    ("pn_011", "proper_noun_casing", "界面准备用", ["SwiftUI"], "用 SwiftUI 写一个悬浮候选窗", True, False),
    ("pn_012", "proper_noun_casing", "工程管理用", ["XcodeGen"], "通过 XcodeGen 生成工程文件", True, False),
    ("pn_013", "proper_noun_casing", "底层框架是", ["InputMethodKit"], "接入 macOS 的 InputMethodKit 框架", True, False),
    ("pn_014", "proper_noun_casing", "关系型数据库选", ["PostgreSQL", "Redis"], "线上使用 PostgreSQL 搭配 Redis 缓存", True, False),
    ("pn_015", "proper_noun_casing", "反向代理用", ["Nginx"], "配置 Nginx 转发本地端口", True, False),
    ("pn_016", "proper_noun_casing", "平时写代码习惯用", ["VSCode", "Cursor"], "从 VSCode 切换到 Cursor 效率高很多", True, False),
    ("pn_017", "proper_noun_casing", "本地拉模型用", ["Ollama"], "先用 Ollama 跑一下小模型效果", True, False),
    ("pn_018", "proper_noun_casing", "端侧推理也可以看", ["CoreML", "Metal"], "对比一下 CoreML 和 Metal 的延迟", True, False),
    ("pn_019", "proper_noun_casing", "模型权重托管在", ["HuggingFace"], "从 HuggingFace 下载量化权重", True, False),
    ("pn_020", "proper_noun_casing", "最近开源模型里", ["DeepSeek", "Qwen3"], "对比了 DeepSeek 和 Qwen3 的中文能力", True, False),
    ("pn_021", "proper_noun_casing", "接口协议兼容", ["OpenAI"], "做成兼容 OpenAI 格式的本地服务", True, False),
    ("pn_022", "proper_noun_casing", "数据分析常用", ["NumPy", "Pandas"], "用 NumPy 和 Pandas 清洗语料", True, False),
    ("pn_023", "proper_noun_casing", "前端脚手架选", ["Next.js", "Tailwind"], "用 Next.js 搭配 Tailwind 搭建官网", True, False),
    ("pn_024", "proper_noun_casing", "监控面板接了", ["Grafana", "Prometheus"], "在 Grafana 上看 Prometheus 指标", True, False),
    ("pn_025", "proper_noun_casing", "域名解析和加速用", ["Cloudflare"], "通过 Cloudflare 配置静态站点", True, False),
    ("pn_026", "proper_noun_casing", "高性能底层打算用", ["Rust", "Swift"], "在 Rust 和 Swift 之间纠结了很久", True, False),
    ("pn_027", "proper_noun_casing", "服务器系统装了", ["Debian", "Linux"], "在这台 Debian Linux 上编译工具链", True, False),
    ("pn_028", "proper_noun_casing", "实时双向通信用", ["WebSocket", "gRPC"], "内部通信用 gRPC 前端用 WebSocket", True, False),
    ("pn_029", "proper_noun_casing", "模型格式转换", ["GGUF", "ONNX"], "把权重转成 GGUF 或 ONNX 格式", True, False),
    ("pn_030", "proper_noun_casing", "新工具名字叫", ["Antigravity"], "今天用 Antigravity 完成了架构设计", True, False),

    # --- 2. Multi-English mixed sentences (25 cases) ---
    ("mix_001", "mixed_multi_en", "线上服务挂了，", ["k8s"], "今天开始 debug k8s 集群", True, False),
    ("mix_002", "mixed_multi_en", "先在终端", [], "运行 git status 查看修改", True, False),
    ("mix_003", "mixed_multi_en", "排查一下", ["Docker"], "看看 docker logs 里的报错", True, False),
    ("mix_004", "mixed_multi_en", "代码写完后", [], "记得先跑 unit test 再提交", True, False),
    ("mix_005", "mixed_multi_en", "麻烦同事帮忙", [], "今天下午做一下 code review", True, False),
    ("mix_006", "mixed_multi_en", "这个分支没问题就", [], "把改动 merge 到 main 分支", True, False),
    ("mix_007", "mixed_multi_en", "在虚拟环境里", ["Python"], "执行 pip install 安装依赖", True, False),
    ("mix_008", "mixed_multi_en", "改完核心代码", ["Swift"], "跑一遍 swift test 验证回归", True, False),
    ("mix_009", "mixed_multi_en", "前端打包之前", ["Node.js"], "先运行 npm run build 看看报错", True, False),
    ("mix_010", "mixed_multi_en", "异步网络请求", ["Swift"], "全部改写成 async await 风格", True, False),
    ("mix_011", "mixed_multi_en", "前端界面需要", [], "同时适配 dark mode 和浅色主题", True, False),
    ("mix_012", "mixed_multi_en", "线上新功能先加", [], "通过 feature flag 逐步灰度放量", True, False),
    ("mix_013", "mixed_multi_en", "为了防止刷接口", [], "给网关加上 rate limit 限流保护", True, False),
    ("mix_014", "mixed_multi_en", "模型效果评估", [], "对比 zero shot 和 fine tune 的差异", True, False),
    ("mix_015", "mixed_multi_en", "控制推理耗时", [], "必须压缩 prompt 里的 token 数量", True, False),
    ("mix_016", "mixed_multi_en", "本地调试接口", [], "用 curl 发一个 post 请求试试", True, False),
    ("mix_017", "mixed_multi_en", "配置文件统一用", [], "校验一下 json schema 格式是否正确", True, False),
    ("mix_018", "mixed_multi_en", "热更新体验很好", [], "修改词库后支持 hot reload 立即生效", True, False),
    ("mix_019", "mixed_multi_en", "排查内存泄漏", [], "分析一下 memory leak 的调用栈", True, False),
    ("mix_020", "mixed_multi_en", "登录鉴权流程", [], "检查 access token 过期后的刷新逻辑", True, False),
    ("mix_021", "mixed_multi_en", "版本回滚操作", [], "先用 git revert 回退上次提交", True, False),
    ("mix_022", "mixed_multi_en", "构建产物太大", [], "开启 release mode 编译缩小体积", True, False),
    ("mix_023", "mixed_multi_en", "遇到冷启动慢", [], "加一个 background warmup 预热模型", True, False),
    ("mix_024", "mixed_multi_en", "并发安全检查", [], "用 actor 避免 data race 竞争问题", True, False),
    ("mix_025", "mixed_multi_en", "性能压测指标", [], "重点盯住 latency 和 throughput 变化", True, False),

    # --- 3. Ambiguous short codes -> English intended (20 cases) ---
    ("ae_001", "short_code_disambig_en", "帮我优化一下前端，", ["SwiftUI", "UI"], "这个 UI 组件太卡了", True, False),
    ("ae_002", "short_code_disambig_en", "设计师刚发来", ["UI"], "新版的 UI 视觉稿", True, False),
    ("ae_003", "short_code_disambig_en", "交互和视觉都要看", ["UI", "UX"], "提升整体 UI 和 UX 体验", True, False),
    ("ae_004", "short_code_disambig_en", "编译失败了，", ["TypeScript", "TS"], "TS 类型报错了", True, False),
    ("ae_005", "short_code_disambig_en", "代码规范要求", ["TS", "TypeScript"], "把所有文件改成 TS 写法", True, False),
    ("ae_006", "short_code_disambig_en", "后端准备重构，", ["Go"], "用 Go 写个微服务", True, False),
    ("ae_007", "short_code_disambig_en", "高并发网关", ["Go"], "选用 Go 协程开销很小", True, False),
    ("ae_008", "short_code_disambig_en", "Apple Silicon 很适合", ["AI", "MLX"], "本地运行 AI 模型", True, False),
    ("ae_009", "short_code_disambig_en", "这款输入法内置", ["AI"], "离线 AI 语义纠错", True, False),
    ("ae_010", "short_code_disambig_en", "浏览器脚本", ["JS", "TypeScript"], "把 JS 迁移到 TypeScript", True, False),
    ("ae_011", "short_code_disambig_en", "这个页面加载了太多", ["JS"], "冗余的 JS 逻辑代码", True, False),
    ("ae_012", "short_code_disambig_en", "麻烦帮我看一下", ["PR", "GitHub"], "这个 PR 可以合并了吗", True, False),
    ("ae_013", "short_code_disambig_en", "我刚在仓库提了", ["PR"], "一个修复崩溃的 PR 链接", True, False),
    ("ae_014", "short_code_disambig_en", "自动化流水线", ["CI"], "把单元测试接入 CI 流程", True, False),
    ("ae_015", "short_code_disambig_en", "跨平台兼容性", ["OS"], "需要区分不同 OS 的路径规则", True, False),
    ("ae_016", "short_code_disambig_en", "数据持久化层", ["DB", "SQLite"], "查询本地 DB 的索引耗时", True, False),
    ("ae_017", "short_code_disambig_en", "算法团队正在做", ["ML"], "端侧 ML 推理加速", True, False),
    ("ae_018", "short_code_disambig_en", "发版之前需要", ["QA"], "交给 QA 团队做回归测试", True, False),
    ("ae_019", "short_code_disambig_en", "需求评审会上", ["PM"], "跟 PM 对齐了第一版范围", True, False),
    ("ae_020", "short_code_disambig_en", "移动端接口返回", ["API"], "这个 API 响应太慢了", True, False),

    # --- 4. Ambiguous short codes -> Chinese intended (20 cases) ---
    ("ac_001", "short_code_disambig_cn", "你确定", ["UI"], "这个是真的吗", True, False),
    ("ac_002", "short_code_disambig_cn", "我觉得", ["UI"], "这个事情很重要", True, False),
    ("ac_003", "short_code_disambig_cn", "我们约定好", ["UI"], "明天准时见面", True, False),
    ("ac_004", "short_code_disambig_cn", "今天下午", ["UI"], "时间安排非常紧张", True, False),
    ("ac_005", "short_code_disambig_cn", "我们两个", ["TS"], "同时出发", True, False),
    ("ac_006", "short_code_disambig_cn", "麻烦你帮我", ["TS"], "通知一下所有同事", True, False),
    ("ac_007", "short_code_disambig_cn", "这条路修好后", ["TS"], "交通变得顺畅多了", True, False),
    ("ac_008", "short_code_disambig_cn", "大家意见", ["TS"], "基本达成统一共识", True, False),
    ("ac_009", "short_code_disambig_cn", "我打算去", ["Go"], "出国旅游一趟", True, False),
    ("ac_010", "short_code_disambig_cn", "转眼之间", ["Go"], "一年又快过去了", True, False),
    ("ac_011", "short_code_disambig_cn", "下班的时候", ["Go"], "路过楼下水果店", True, False),
    ("ac_012", "short_code_disambig_cn", "实验结果", ["Go"], "果然和预期完全一致", True, False),
    ("ac_013", "short_code_disambig_cn", "晚上去吃饭，", ["AI"], "我爱吃火锅", True, False),
    ("ac_014", "short_code_disambig_cn", "周末闲着没事", ["AI"], "她最爱看科幻电影", True, False),
    ("ac_015", "short_code_disambig_cn", "平时生活里", ["AI"], "养成爱运动的好习惯", True, False),
    ("ac_016", "short_code_disambig_cn", "这次更新", ["CI"], "比上次快了不少", True, False),
    ("ac_017", "short_code_disambig_cn", "打字的时候", ["CI"], "常用词语都在首位", True, False),
    ("ac_018", "short_code_disambig_cn", "今天天气", ["RE"], "感觉有点闷热", True, False),
    ("ac_019", "short_code_disambig_cn", "这个方案", ["DO"], "比想象中好得多", True, False),
    ("ac_020", "short_code_disambig_cn", "别着急，", ["HE"], "喝杯咖啡休息一下", True, False),

    # --- 5. Homophone & semantic disambiguation (20 cases) ---
    ("hom_001", "homophone_semantics", "我们明天", [], "上午十点开会讨论方案", True, False),
    ("hom_002", "homophone_semantics", "代码已经", ["GitHub"], "推到 GitHub 仓库里了", True, False),
    ("hom_003", "homophone_semantics", "新架构完全", ["InputMethodKit"], "基于原生框架开发", True, False),
    ("hom_004", "homophone_semantics", "本地芯片", ["macOS", "MLX"], "在 macOS 上用 MLX 推理", True, False),
    ("hom_005", "homophone_semantics", "后端服务需要", [], "重新部署一下生产环境", True, False),
    ("hom_006", "homophone_semantics", "辅助功能需要", ["macOS"], "授予系统权限才能读取", True, False),
    ("hom_007", "homophone_semantics", "前后端约定好", [], "统一接口返回的数据结构", True, False),
    ("hom_008", "homophone_semantics", "定位问题需要", [], "开启断点调试逐行排查", True, False),
    ("hom_009", "homophone_semantics", "本地环境已经", ["Swift"], "成功编译通过所有测试", True, False),
    ("hom_010", "homophone_semantics", "发布流程自动", ["Docker"], "构建最新的容器镜像", True, False),
    ("hom_011", "homophone_semantics", "刚才跑测试时", [], "突然出现了一个奇怪报错", True, False),
    ("hom_012", "homophone_semantics", "写完代码记得", ["Git"], "把修改提交到远程仓库", True, False),
    ("hom_013", "homophone_semantics", "独立进程可以", [], "隔离显存溢出导致的崩溃", True, False),
    ("hom_014", "homophone_semantics", "为了加速推理", [], "复用系统提示词的前缀缓存", True, False),
    ("hom_015", "homophone_semantics", "双拼映射表抽离成", [], "外部配置文件方便扩展", True, False),
    ("hom_016", "homophone_semantics", "整体双层解码", [], "系统架构设计得非常清晰", True, False),
    ("hom_017", "homophone_semantics", "实测下来首字", [], "推理延迟控制在预期以内", True, False),
    ("hom_018", "homophone_semantics", "需要同时做好", ["macOS"], "对旧版系统的向后兼容", True, False),
    ("hom_019", "homophone_semantics", "排查线上故障", [], "第一步总是先看错误日志", True, False),
    ("hom_020", "homophone_semantics", "模型效果不够好", ["LoRA"], "可以构造语料继续微调", True, False),

    # --- 6. Uppercase strong English signal (12 cases, including OOV CamelCase) ---
    ("up_001", "uppercase_signal", "客户端准备", ["SwiftUI"], "用 SwiftUI 写界面", False, False),
    ("up_002", "uppercase_signal", "底层基于", ["InputMethodKit"], "基于 InputMethodKit 开发输入法", False, False),
    ("up_003", "uppercase_signal", "构建工具用", ["XcodeGen"], "用 XcodeGen 生成工程文件", False, False),
    ("up_004", "uppercase_signal", "跨进程通信用", [], "通过 NSXPCConnection 连接服务", False, False),
    ("up_005", "uppercase_signal", "图形加速调用", [], "底层使用 MetalKit 渲染", False, False),
    ("up_006", "uppercase_signal", "接口查询打算用", [], "把接口改造成 GraphQL 风格", False, False),
    ("up_007", "uppercase_signal", "登录认证接入", [], "支持标准 OAuth2 授权流程", False, False),
    ("up_008", "uppercase_signal", "音视频通话用", [], "基于 WebRTC 实现低延迟传输", False, False),
    ("up_009", "uppercase_signal", "桌面布局约束用", [], "使用 AutoLayout 对齐候选窗", False, False),
    ("up_010", "uppercase_signal", "读取光标位置", [], "调用 AXUIElement 获取前文", False, False),
    ("up_011", "uppercase_signal", "开源推理框架", [], "今天编译了 LlamaCPP 服务端", False, False),
    ("up_012", "uppercase_signal", "音频处理模块", [], "底层依赖 CoreAudio 框架", False, False),

    # --- 7. URL / domain / file / version (15 cases) ---
    ("url_001", "punctuation_url", "请帮忙", ["GitHub", "PR"], "检查 github.com 的 PR", True, False),
    ("url_002", "punctuation_url", "版本号升级到", [], "发布 v2.0 正式版", True, False),
    ("url_003", "punctuation_url", "详细用法见", [], "打开 README.md 查看说明", True, False),
    ("url_004", "punctuation_url", "依赖配置写在", ["Swift"], "修改 Package.swift 添加目标", True, False),
    ("url_005", "punctuation_url", "键位表保存在", [], "编辑 xiaohe.json 即可自定义", True, False),
    ("url_006", "punctuation_url", "本地服务监听", [], "访问 localhost:8080 调试接口", True, False),
    ("url_007", "punctuation_url", "开源推理引擎", [], "用 llama.cpp 跑离线评测", True, False),
    ("url_008", "punctuation_url", "查论文一般去", [], "在 arxiv.org 上搜索最新论文", True, False),
    ("url_009", "punctuation_url", "查官方文档去", ["Python"], "打开 docs.python.org 查语法", True, False),
    ("url_010", "punctuation_url", "官网地址是", [], "直接访问 apple.com 查看参数", True, False),
    ("url_011", "punctuation_url", "启动入口文件", ["Python"], "运行 main.py 启动服务", True, False),
    ("url_012", "punctuation_url", "把配置存成", [], "检查 config.yaml 格式是否正确", True, False),
    ("url_013", "punctuation_url", "圆周率大约是", [], "保留两位小数就是 3.14", True, False),
    ("url_014", "punctuation_url", "这个补丁版本", [], "已经升级到 v1.15 修复漏洞", True, False),
    ("url_015", "punctuation_url", "词典文件是", ["SQLite"], "编译生成 lexicon.sqlite 数据库", True, False),

    # --- 8. Pure Chinese regression guard (15 cases) ---
    ("cn_001", "pure_chinese", "", [], "今天天气真不错", True, False),
    ("cn_002", "pure_chinese", "请问", [], "人工智能的发展速度非常快", True, False),
    ("cn_003", "pure_chinese", "", [], "输入法的响应速度一定要足够流畅", True, False),
    ("cn_004", "pure_chinese", "", [], "上海和北京的高铁非常方便", True, False),
    ("cn_005", "pure_chinese", "我觉得", [], "这个方案的整体架构非常清晰", True, False),
    ("cn_006", "pure_chinese", "刚才", [], "不小心把配置文件改错了", True, False),
    ("cn_007", "pure_chinese", "", [], "周末准备去公园散步放松一下", True, False),
    ("cn_008", "pure_chinese", "帮我", [], "确认一下明天的会议日程", True, False),
    ("cn_009", "pure_chinese", "", [], "本地运行小模型既保护隐私又省流量", True, False),
    ("cn_010", "pure_chinese", "谢谢", [], "你耐心帮我排查这个问题", True, False),
    ("cn_011", "pure_chinese", "", [], "双拼配合中英混输打字效率提升很大", True, False),
    ("cn_012", "pure_chinese", "现在", [], "内存占用控制得非常理想", True, False),
    ("cn_013", "pure_chinese", "", [], "千万不要在按下空格的瞬间让候选词跳变", True, False),
    ("cn_014", "pure_chinese", "最近", [], "工作节奏有点紧张要注意休息", True, False),
    ("cn_015", "pure_chinese", "", [], "只要思路清晰很多复杂问题都能迎刃而解", True, False),

    # --- 9. Pure English / Proper nouns (10 cases) ---
    ("en_001", "pure_english", "git ", [], "status", True, False),
    ("en_002", "pure_english", "", ["PyTorch"], "PyTorch", True, False),
    ("en_003", "pure_english", "", ["Docker"], "Docker", True, False),
    ("en_004", "pure_english", "hello ", [], "world", True, False),
    ("en_005", "pure_english", "", ["macOS"], "macOS", True, False),
    ("en_006", "pure_english", "", ["Kubernetes"], "Kubernetes", True, False),
    ("en_007", "pure_english", "npm ", [], "install", True, False),
    ("en_008", "pure_english", "", [], "benchmark", True, False),
    ("en_009", "pure_english", "", [], "refactor", True, False),
    ("en_010", "pure_english", "", ["FastAPI"], "FastAPI", True, False),
]


def build_benchmark_v1(output_path: Path) -> int:
    scheme = load_xiaohe()
    lines: List[str] = []
    seen_ids = set()

    for cid, cat, ctx, hws, target, low_en, strip_hyphen in BENCHMARK_SPECS:
        assert cid not in seen_ids, f"Duplicate case id: {cid}"
        seen_ids.add(cid)
        raw_code = encode_mixed_text(
            target,
            scheme=scheme,
            lowercase_english=low_en,
        )
        assert raw_code is not None, f"Failed to encode {cid}: {target}"
        raw = raw_code.replace("-", "") if strip_hyphen else raw_code
        lines.append(
            json.dumps(
                {
                    "id": cid,
                    "category": cat,
                    "context": ctx,
                    "hotwords": list(hws),
                    "raw_code": raw,
                    "expected": target,
                },
                ensure_ascii=False,
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[2] / "data" / "benchmark_v1.jsonl"
    n = build_benchmark_v1(out)
    print(f"Wrote {n} verified benchmark cases -> {out}")
