"""Synthetic registry. Pairs are canonical names and colloquial aliases."""

import json
from dataclasses import asdict, dataclass
from random import Random

OBJECTS = [
    "邮件:电子信件",
    "日程:日历安排",
    "订单:购物单",
    "发票:票据",
    "客户:顾客",
    "文件:文档",
    "任务:待办",
    "会议:例会",
    "商品:产品",
    "库存:存货",
    "合同:协议",
    "报销单:费用单",
    "工单:服务单",
    "员工:职员",
    "项目:工程",
    "课程:课堂",
    "学生:学员",
    "成绩:分数",
    "试卷:考卷",
    "论文:学术文章",
    "笔记:备忘录",
    "图书:书籍",
    "设备:机器",
    "仓库:库房",
    "物流单:运单",
    "退款单:退费单",
    "账单:对账单",
    "预算:经费计划",
    "简历:履历",
    "职位:岗位",
    "公告:通知",
    "账号:账户",
    "评论:留言",
    "视频:影片",
    "图片:照片",
    "音频:录音",
    "网页:页面",
    "代码:程序",
    "数据集:样本集",
    "实验:试验",
]
ACTIONS = [
    "查询:查找:搜一下",
    "创建:新增:建一个",
    "删除:移除:删掉",
    "修改:更新:改一下",
    "导出:下载:存到本地",
    "导入:上传:从本地载入",
    "统计:计数:有多少",
    "汇总:摘要:总结一下",
    "归档:存档:收起来",
    "恢复:还原:找回来",
    "分享:转发:发给同事",
    "复制:拷贝:再来一份",
    "打印:打出:打在纸上",
    "备份:留存:留个副本",
    "标记:打标:加个标签",
    "排序:排列:排个序",
    "筛选:过滤:挑出来",
    "对比:比较:看看差异",
    "校验:验证:检查一下",
    "翻译:互译:换成英文",
    "加密:上锁:加个密码",
    "解密:解锁:解除密码",
    "订阅:关注:接收变更提醒",
    "取消订阅:取关:停止提醒",
    "同步:刷新:保持一致",
]


@dataclass(frozen=True)
class Tool:
    id: str
    obj: str
    alias: str
    verb: str
    synonym: str
    phrase: str
    description: str

    @property
    def name(self):
        return self.verb + self.obj

    @property
    def prompt(self):
        return f"{self.id} {self.name} {self.description}"


def registry(n=500):
    if not 100 <= n <= 1000:
        raise ValueError("工具数量范围为 100–1000")
    rows = []
    # First add ten actions per object, then the next ten, then the final five.
    for start in (0, 10, 20):
        for i, pair in enumerate(OBJECTS):
            obj, alias = pair.split(":")
            for j in range(start, min(start + 10, len(ACTIONS))):
                verb, syn, phrase = ACTIONS[j].split(":")
                desc = f"对{obj}记录执行{verb}，也可按{alias}编号{syn}。"
                rows.append(Tool(f"T{i:02}{j:02}", obj, alias, verb, syn, phrase, desc))
    return rows[:n]


def export(rows):
    return json.dumps([asdict(t) for t in rows], ensure_ascii=False, indent=2)


def parse(raw):
    try:
        items = json.loads(raw)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("无法解析 JSON 文件") from exc
    if not isinstance(items, list) or not 100 <= len(items) <= 1000:
        raise ValueError("请提供包含 100–1000 条记录的 JSON 数组")
    try:
        rows = [Tool(**d) for d in items]
    except TypeError as exc:
        raise ValueError("字段与工具库模板不符，请下载样例后检查") from exc
    for t in rows:
        if any(
            not isinstance(v, str) or not v.strip() or len(v) > 500 or not v.isprintable()
            for v in asdict(t).values()
        ):
            raise ValueError("各字段必须是 1–500 个字符的文本")
        if any(v.lstrip().startswith(("=", "+", "-", "@")) for v in asdict(t).values()):
            raise ValueError("字段不能以电子表格公式符号开头")
    if len({t.id for t in rows}) != len(rows) or len({t.name for t in rows}) != len(rows):
        raise ValueError("编号和工具名称都必须唯一")
    return rows


def samples(rows, split, seed=42):
    """Disjoint target IDs. All descriptions remain searchable, as at inference."""
    rng = Random(seed)
    ids = list(range(len(rows)))
    rng.shuffle(ids)
    a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
    group = {"train": ids[:a], "valid": ids[a:b], "test": ids[b:]}[split]
    for i in group:
        t = rows[i]
        other = rng.choice([r for r in rows if r.verb != t.verb] or [t])
        distract = rng.choice([r for r in rows if r.obj != t.obj] or [t])
        yield f"帮我{t.verb}上周的{t.obj}", t.id, "直接"
        yield (
            rng.choice(
                [
                    f"请{t.synonym}这条{t.alias}",
                    f"把{t.obj}{t.phrase}",
                    f"不用{other.verb}，只需{t.verb}{t.obj}",
                    f"不要处理{distract.obj}，请{t.verb}{t.alias}",
                    f"关于{t.alias}，麻烦{t.phrase}",
                ]
            ),
            t.id,
            "改写",
        )
