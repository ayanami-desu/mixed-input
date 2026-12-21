"""Deterministic clause segmentation (`segments`) and homophone ambiguity (`accept`) annotation.

Implements `docs/EVALUATION_DESIGN.md` §3.1, §3.4 & §5.1 using Python standard library only:
  - `segment_clause(expected, raw_code)` splits mixed Chinese/English clauses into natural
    word/token segments aligned 1-to-1 with contiguous slices of `raw_code`.
  - `align_segments_to_raw_code(segments, raw_code)` mirrors `ConservativeUserSimulator.swift`
    so offline dataset validation and Swift replay use identical code-slice alignment.
  - `generate_accept_variants(expected, raw_code, preceding_context)` populates high-precision
    context-free homophone alternatives from a maintainable equivalence table.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
TECH_CN_DICT_PATH = REPO_ROOT / "config" / "cn_dicts" / "tech_cn_supplement.txt"

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+|[^\s\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]+")

# Single-character Chinese function words / particles that stand alone when not part of a known multi-char word.
_SINGLE_CHAR_FUNCTION_WORDS: frozenset[str] = frozenset(
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严"
)

# Curated high-frequency modern Chinese + engineering multi-character vocabulary for deterministic FMM.
_BUILTIN_CN_WORDS: frozenset[str] = frozenset(
    {
        # Common pronouns / adverbs / conjunctions / modal words
        "一个", "这个", "那个", "什么", "怎么", "为什么", "可以", "可能", "需要", "应该",
        "已经", "因为", "所以", "但是", "如果", "虽然", "然后", "还是", "或者", "而且",
        "非常", "比较", "直接", "自动", "默认", "目前", "现在", "今天", "明天", "昨天",
        "时候", "时间", "地方", "一直", "一起", "一下", "一些", "一般", "一定", "一样",
        "所有", "全部", "每个", "其他", "其它", "另外", "同时", "首先", "其次", "最后",
        "基本", "主要", "具体", "实际", "确实", "真的", "应该", "必须", "必需", "不要",
        "不能", "不会", "没有", "不是", "不过", "只是", "只有", "只要", "无论", "不管",
        "关于", "对于", "通过", "根据", "按照", "基于", "由于", "为了", "以及", "并且",
        "但是", "然而", "否则", "于是", "因此", "从而", "进而", "甚至", "尤其", "特别",
        "大概", "大约", "几乎", "完全", "彻底", "明显", "显著", "稍微", "稍微", "尽量",
        "刚刚", "刚才", "马上", "立刻", "很快", "慢慢", "逐渐", "逐步", "重新", "再次",
        "继续", "开始", "结束", "完成", "成功", "失败", "正常", "异常", "正确", "错误",
        # High-frequency verbs
        "使用", "支持", "提供", "实现", "设计", "开发", "测试", "验证", "检查", "排查",
        "定位", "修复", "解决", "处理", "优化", "改进", "重构", "迁移", "升级", "更新",
        "安装", "部署", "发布", "构建", "编译", "运行", "执行", "启动", "关闭", "重启",
        "加载", "保存", "读取", "写入", "删除", "移除", "添加", "增加", "减少", "修改",
        "编辑", "调整", "设置", "配置", "开启", "启用", "禁用", "关闭", "切换", "选择",
        "输入", "输出", "返回", "发送", "接收", "请求", "响应", "调用", "触发", "监听",
        "记录", "纪录", "统计", "分析", "评估", "比较", "对比", "确认", "确定", "判断",
        "计算", "生成", "创建", "建立", "初始化", "清理", "清空", "重置", "回滚", "恢复",
        "同步", "异步", "缓存", "预热", "压缩", "解压", "解析", "渲染", "绘制", "显示",
        "隐藏", "展开", "收起", "滚动", "点击", "拖拽", "复制", "粘贴", "搜索", "查找",
        "过滤", "排序", "分组", "聚合", "拆分", "合并", "连接", "联接", "断开", "重试",
        "等待", "超时", "阻塞", "唤醒", "通知", "提醒", "反馈", "建议", "讨论", "沟通",
        "合作", "协同", "分享", "推荐", "关注", "收藏", "评论", "回复", "回覆", "转发",
        "登录", "登陆", "注册", "退出", "注销", "绑定", "解绑", "授权", "认证", "校验",
        "加密", "解密", "签名", "验签", "上传", "下载", "导入", "导出", "备份", "还原",
        "准备", "打算", "计划", "计画", "安排", "组织", "管理", "维护", "监控", "告警",
        "知道", "了解", "理解", "明白", "觉得", "认为", "希望", "想要", "喜欢", "习惯",
        "感觉", "发现", "遇到", "出现", "发生", "导致", "引起", "造成", "影响", "改变",
        "变成", "变得", "成为", "作为", "做为", "包含", "包括", "属于", "对应", "匹配",
        "兼容", "适配", "扩展", "定制", "订制", "制定", "制订", "约定", "保证", "确保",
        "避免", "防止", "忽略", "跳过", "保留", "维持", "保持", "坚持", "放弃", "取消",
        "帮助", "协助", "指导", "学习", "研究", "探索", "尝试", "体验", "感受", "观察",
        "吃饭", "上班", "下班", "加班", "出差", "旅游", "出国", "散步", "运动", "锻炼",
        "休息", "睡觉", "起床", "洗澡", "做饭", "买菜", "购物", "看书", "电影", "音乐",
        "聊天", "开会", "汇报", "总结", "复盘", "面试", "入职", "离职", "请假", "报销",
        "见面", "联系", "告别", "感谢", "抱歉", "麻烦", "打扰", "欢迎", "恭喜", "加油",
        # Engineering / CS / Product / IME nouns
        "代码", "文件", "目录", "路径", "规则", "配置", "参数", "选项", "字段", "属性",
        "变量", "常量", "函数", "方法", "接口", "协议", "类型", "结构", "对象", "实例",
        "模块", "组件", "插件", "框架", "工具", "脚本", "命令", "终端", "窗口", "界面",
        "页面", "按钮", "菜单", "图标", "列表", "表格", "卡片", "弹窗", "面板", "样式",
        "布局", "动画", "交互", "体验", "效果", "性能", "延迟", "吞吐", "耗时", "内存",
        "缓存", "磁盘", "网络", "带宽", "流量", "负载", "并发", "线程", "进程", "协程",
        "队列", "管道", "通道", "连接池", "数据库", "索引", "事务", "锁竞争", "死锁",
        "服务", "微服务", "后端", "前端", "全栈", "客户端", "服务端", "服务器", "集群",
        "节点", "容器", "镜像", "仓库", "分支", "提交", "合并", "冲突", "拉取", "推送",
        "版本", "发版", "发布", "回滚", "灰度", "环境", "本地", "线上", "生产", "预发",
        "开发", "测试", "用例", "单测", "集成", "回归", "基准", "评测", "评估", "指标",
        "基线", "护栏", "门限", "阈值", "报告", "日志", "追踪", "监控", "告警", "指标",
        "模型", "权重", "向量", "特征", "样本", "数据", "数据集", "语料", "词典", "辞典",
        "词库", "热词", "词频", "分词", "标注", "训练", "推理", "解码", "编码", "重排",
        "打分", "排序", "候选", "候选窗", "候选词", "首屏", "翻页", "上屏", "预编辑",
        "输入法", "双拼", "全拼", "拼音", "小鹤双拼", "中文", "英文", "中英", "混输",
        "标点", "空格", "大小写", "全角", "半角", "字符", "字符串", "字母", "数字",
        "符号", "括号", "引号", "逗号", "句号", "斜杠", "下划线", "表情", "联想",
        "上下文", "前文", "语境", "记忆", "遗忘", "撤销", "退格", "回退", "兜底", "降级",
        "确定性", "一致性", "稳定性", "可靠性", "安全性", "兼容性", "可扩展", "可维护",
        "架构", "方案", "设计", "文档", "说明", "注释", "规范", "标准", "原则", "约束",
        "需求", "场景", "问题", "缺陷", "故障", "报错", "异常", "崩溃", "泄漏", "卡顿",
        "抖动", "闪烁", "误判", "误触发", "劫持", "污染", "隔离", "权限", "账号", "帐号",
        "密码", "密钥", "证书", "签名", "令牌", "会话", "状态", "状态机", "生命周期",
        "逻辑", "算法", "策略", "机制", "流程", "管线", "流水线", "任务", "作业", "调度",
        "结果", "输出", "内容", "文本", "句子", "子句", "段落", "文章", "标题", "摘要",
        "历史", "记录", "趋势", "分布", "比例", "概率", "置信区间", "显著", "差异",
        # Daily life / general nouns & adjectives
        "天气", "温度", "湿度", "太阳", "下雨", "下雪", "刮风", "春天", "夏天", "秋天", "冬天",
        "早上", "上午", "中午", "下午", "晚上", "深夜", "周末", "平时", "日常", "最近",
        "今年", "明年", "去年", "本月", "下月", "上周", "下周", "分钟", "小时", "星期",
        "朋友", "同事", "同学", "家人", "老师", "学生", "医生", "老板", "客户", "用户",
        "团队", "部门", "公司", "企业", "行业", "市场", "社会", "国家", "城市", "社区",
        "公园", "海边", "山上", "家里", "办公室", "会议室", "餐厅", "咖啡", "奶茶", "火锅",
        "水果", "水果店", "面包", "蛋糕", "早餐", "午餐", "晚餐", "外卖", "快递", "订单", "定单",
        "预订", "预定", "酒店", "机票", "火车", "地铁", "公交", "交通", "道路", "楼下", "楼上",
        "手机", "电脑", "键盘", "鼠标", "屏幕", "耳机", "音响", "相机", "手表", "平板",
        "电影", "科幻", "小说", "故事", "新闻", "百科", "文章", "视频", "直播", "游戏",
        "简洁", "简捷", "简单", "复杂", "容易", "困难", "清晰", "清楚", "模糊", "准确",
        "精确", "快速", "缓慢", "顺畅", "流畅", "稳定", "安全", "方便", "实用", "高效",
        "重要", "关键", "核心", "基础", "高级", "专业", "普通", "常见", "特殊", "唯一", "惟一",
        "新鲜", "独立", "完整", "局部", "全局", "静态", "动态", "离线", "在线", "实时",
        "公开", "私有", "开源", "闭源", "免费", "付费", "正式", "临时", "永久", "短暂",
        "开心", "高兴", "放松", "紧张", "焦虑", "舒服", "闷热", "凉快", "温暖", "寒冷",
        "准时", "按时", "提前", "延迟", "截止", "截至", "长期", "短期", "频繁", "偶尔",
        "习惯", "生活", "工作", "学习", "健康", "营养", "卫生", "环保", "节能", "减排",
        "图像", "图象", "映像", "映象", "分量", "份量", "度假", "渡假", "功夫", "工夫",
        "反应", "反映", "交代", "交待", "冗余", "写法", "区别", "区分", "不同", "相同",
        "类似", "相反", "相关", "无关", "合理", "合法", "非法", "有效", "无效", "可用",
        "不可用", "可达", "不可达", "确定", "不确定", "有限", "无限", "最大", "最小",
        "平均", "总计", "合计", "累计", "剩余", "额外", "多余", "缺少", "缺失", "补齐",
        "对齐", "覆盖", "包含", "排除", "过滤", "筛选", "抽取", "采样", "分层", "随机",
        "顺序", "倒序", "升序", "降序", "优先", "次要", "辅助", "诊断", "核心", "边缘",
        "悬浮", "原生", "跨平台", "端侧", "云端", "边缘", "轻量", "重型", "独立", "解耦",
        "热更新", "冷启动", "零拷贝", "原子", "快照", "归档", "封箱", "泄漏", "去重",
    }
)

# Maintainable homophone equivalence groups (exact same Xiaohe Shuangpin code, interchangeable without context).
HOMOPHONE_WORD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("简洁", "简捷"),
    ("登录", "登陆"),
    ("必需", "必须"),
    ("帐号", "账号"),
    ("纪录", "记录"),
    ("制定", "制订"),
    ("截止", "截至"),
    ("其他", "其它"),
    ("唯一", "惟一"),
    ("作为", "做为"),
    ("图像", "图象"),
    ("映像", "映象"),
    ("定制", "订制"),
    ("预订", "预定"),
    ("订单", "定单"),
    ("需要", "须要"),
    ("词典", "辞典"),
    ("交待", "交代"),
    ("计划", "计画"),
    ("回复", "回覆"),
    ("启用", "起用"),
    ("连接", "联接"),
    ("反应", "反映"),
    ("分量", "份量"),
    ("度假", "渡假"),
    ("功夫", "工夫"),
)

# Standalone single-character context-free homophone groups (applied only when the entire clause is that char).
STANDALONE_HOMOPHONE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("在", "再"),
    ("他", "她", "它"),
    ("的", "地", "得"),
    ("做", "作"),
    ("那", "哪"),
)

_MAX_ACCEPT_VARIANTS = 8


def is_cjk_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0xF900 <= cp <= 0xFAFF)
    )


@lru_cache(maxsize=1)
def load_cn_vocab() -> tuple[frozenset[str], int]:
    """Load deterministic Chinese multi-character vocabulary from built-in list + repo tech supplement."""
    words = set(_BUILTIN_CN_WORDS)
    if TECH_CN_DICT_PATH.is_file():
        for line in TECH_CN_DICT_PATH.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            term = stripped.split("\t", 1)[0].strip()
            if len(term) >= 2 and all(is_cjk_char(ch) for ch in term):
                words.add(term)
    max_len = max((len(w) for w in words), default=2)
    return frozenset(words), max_len


def _segment_cjk_run(run: str) -> list[str]:
    """Deterministic forward-maximum-matching segmentation of a contiguous CJK run."""
    vocab, max_word_len = load_cn_vocab()
    n = len(run)
    if n <= 1:
        return [run] if run else []

    out: list[str] = []
    i = 0
    while i < n:
        matched: str | None = None
        upper = min(max_word_len, n - i)
        for length in range(upper, 1, -1):
            cand = run[i : i + length]
            if cand in vocab:
                matched = cand
                break
        if matched is not None:
            out.append(matched)
            i += len(matched)
            continue

        # No multi-char vocab match at `i`: keep standalone function chars as 1-char,
        # otherwise group two adjacent non-function chars into a 2-char chunk when the next
        # char also does not start a known vocab word.
        ch = run[i]
        if (
            ch not in _SINGLE_CHAR_FUNCTION_WORDS
            and i + 1 < n
            and run[i + 1] not in _SINGLE_CHAR_FUNCTION_WORDS
        ):
            next_starts_vocab = any(
                run[i + 1 : i + 1 + length] in vocab
                for length in range(min(max_word_len, n - (i + 1)), 1, -1)
            )
            if not next_starts_vocab:
                out.append(run[i : i + 2])
                i += 2
                continue
        out.append(ch)
        i += 1
    return out


def align_segments_to_raw_code(segments: Sequence[str], raw_code: str) -> list[tuple[str, str]]:
    """Deterministically align `segments` to contiguous slices of `raw_code`.

    Mirrors `ConservativeUserSimulator.alignSegmentsToRawCode` in Swift:
      - CJK character consumes 2 keys (or remaining keys if at end, handling odd-length prefixes).
      - ASCII character consumes 1 key when matching `raw_code[pos]` case-insensitively (handling
        omitted URL/symbol punctuation like `/`, `@`, `-`).
      - Final segment absorbs any trailing keys so total code is always conserved.
    """
    if not segments:
        return []
    n_code = len(raw_code)
    pos = 0
    aligned: list[tuple[str, str]] = []
    last_idx = len(segments) - 1

    for idx, seg in enumerate(segments):
        start = pos
        if idx == last_idx:
            pos = n_code
        else:
            for ch in seg:
                if ch.isspace():
                    continue
                if is_cjk_char(ch):
                    pos += min(2, n_code - pos)
                elif ch.isascii():
                    if pos < n_code and raw_code[pos].lower() == ch.lower():
                        pos += 1
        aligned.append((seg, raw_code[start:pos]))
    return aligned


def segment_clause(expected: str, raw_code: str) -> list[str]:
    """Deterministically segment `expected` into Chinese words and English/mixed tokens aligned with `raw_code`."""
    raw_tokens = _TOKEN_RE.findall(expected)
    segments: list[str] = []
    for tok in raw_tokens:
        if all(is_cjk_char(ch) for ch in tok):
            segments.extend(_segment_cjk_run(tok))
        else:
            segments.append(tok)

    if not segments:
        return [expected] if expected else []

    # Merge any zero-code punctuation-only token into an adjacent segment so every segment has a non-empty code slice.
    aligned = align_segments_to_raw_code(segments, raw_code)
    merged: list[str] = []
    pending_prefix = ""
    for seg, code_slice in aligned:
        if not code_slice:
            if merged:
                merged[-1] = merged[-1] + seg
            else:
                pending_prefix += seg
        else:
            merged.append(pending_prefix + seg)
            pending_prefix = ""
    if pending_prefix:
        if merged:
            merged[-1] = merged[-1] + pending_prefix
        else:
            merged.append(pending_prefix)
    return merged


def generate_accept_variants(
    expected: str,
    raw_code: str,
    *,
    preceding_context: str = "",
) -> list[str]:
    """Generate deterministic, high-precision homophone ambiguity variants for `expected`."""
    if not expected:
        return []
    variants: list[str] = []
    seen: set[str] = {expected}

    def add_variant(v: str) -> None:
        if v and v not in seen and len(variants) < _MAX_ACCEPT_VARIANTS:
            seen.add(v)
            variants.append(v)

    # 1. Standalone context-free single-character homophones (e.g. `zd` -> 在/再).
    for group in STANDALONE_HOMOPHONE_GROUPS:
        if expected in group:
            for alt in group:
                add_variant(alt)
            return variants

    # 2. Interchangeable exact-homophone multi-character words (e.g. 简洁/简捷, 登录/登陆).
    for group in HOMOPHONE_WORD_GROUPS:
        for src in group:
            if src in expected:
                for alt in group:
                    if alt != src:
                        add_variant(expected.replace(src, alt))

    # 3. Context-free clause-initial third-person pronoun ambiguity (他 <-> 她).
    if not preceding_context.strip():
        if expected.startswith("他") and "她" not in expected:
            add_variant("她" + expected[1:])
        elif expected.startswith("她") and "他" not in expected:
            add_variant("他" + expected[1:])

    return variants


def annotate_clause(
    expected: str,
    raw_code: str,
    *,
    preceding_context: str = "",
    existing_segments: Sequence[str] | None = None,
    existing_accept: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return `(segments, accept)` for a clause, preserving non-empty caller annotations."""
    if existing_segments and any(str(s).strip() for s in existing_segments):
        segments = [str(s) for s in existing_segments if str(s).strip()]
    else:
        segments = segment_clause(expected, raw_code)

    accept: list[str] = []
    seen: set[str] = {expected}
    for item in existing_accept or ():
        s = str(item)
        if s and s not in seen:
            seen.add(s)
            accept.append(s)
    for alt in generate_accept_variants(expected, raw_code, preceding_context=preceding_context):
        if alt not in seen:
            seen.add(alt)
            accept.append(alt)
    return segments, accept
