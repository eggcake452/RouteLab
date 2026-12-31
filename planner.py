"""Conservative recommendation policy. No tool execution, side effects or network."""

import math
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

from catalog import Tool
from router import choose, tokens

MODE = "自适应门控"
READ = {"查询", "统计", "汇总", "排序", "筛选", "对比", "校验", "翻译"}
NEGATIVE = re.compile(
    r"不|别|勿|禁止|严禁|无需|拒绝|停止(?!提醒)|取消(?!订阅|关注)|免于|先缓|暂缓|避免"
)
SPLIT = re.compile(r"[，,。；;！!\n]+|然后|之后再|接着|而是|但是|只需|并且|再(?=把|请|帮|将|对)")
ALIASES = {
    "查一下": "查询",
    "查一查": "查询",
    "查看": "查询",
    "列出": "查询",
    "恢复一下": "恢复",
    "找回": "恢复",
    "删掉": "删除",
    "删": "删除",
    "更改": "修改",
    "取消关注": "取消订阅",
    "下载到本地": "导出",
}


@dataclass(frozen=True)
class Decision:
    text: str
    route: str
    reason: str
    tool: Tool | None = None
    tokens: int = 0
    cost: float = 0.0
    large: bool = False
    pool: tuple = ()

    @property
    def review(self):
        return self.tool is not None and self.tool.verb not in READ


@dataclass
class Session:
    """Local to a single catalog and browser session. Never caches arguments."""

    cache: OrderedDict = field(default_factory=OrderedDict)
    blocked: set = field(default_factory=set)
    requests: int = 0
    upgrades: int = 0

    def feedback(self, tool, accepted):
        if accepted:
            self.blocked.discard(tool.id)
            self.remember(tool)
        else:
            self.cache.pop((tool.obj, tool.verb), None)
            self.blocked.add(tool.id)

    def remember(self, tool):
        if tool.verb in READ and tool.id not in self.blocked:
            self.cache[tool.obj, tool.verb] = tool.id
            if len(self.cache) > 128:
                self.cache.popitem(last=False)


class Planner:
    def __init__(
        self,
        router,
        threshold,
        prices=(1.0, 20.0),
        value=0.01,
        session=None,
        neural=None,
        budget=0.25,
    ):
        if not 0 <= budget <= 1:
            raise ValueError("预算比例超出范围")
        self.budget = budget
        if len(prices) != 2 or any(p < 0 or not math.isfinite(p) for p in (*prices, value)):
            raise ValueError("无效单价或纠错价值")
        self.router, self.threshold, self.prices, self.value = router, threshold, prices, value
        self.session = session or Session()
        self.neural = neural
        self.by_id = {t.id: t for t in router.rows}
        self.words = defaultdict(set)
        self.objects = defaultdict(set)
        for t in router.rows:
            for word in (t.verb, t.synonym, t.phrase):
                self.words[word].add(t.verb)
            for word in (t.obj, t.alias):
                self.objects[word].add(t.obj)
        for term, verb in ALIASES.items():
            if verb in self.words and term not in self.words:
                self.words[term].add(verb)
        self.verbs = self.pattern(self.words)
        self.entities = self.pattern(self.objects)

    @staticmethod
    def pattern(words):
        return re.compile("|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)))

    def parse(self, q):
        """Return an ordered plan, or reject the whole plan on unresolved constraints."""
        tasks, denied, excluded = [], set(), set()
        context = set()
        if re.search(
            r"撤销|撤回|取消(?:刚才|刚刚|上一步|前面|请求|要求|指令)|算了|作废|说错了|打住|作罢|当我没说|先等等",
            q,
        ):
            return [], "检测到撤回或中止请求，请重新说明当前意图。"
        if re.search("不要再|不想再|别再|无需再|禁止再", q):
            return [], "请重新描述要执行的操作，不会将被否定的动作作为目标。"
        # A past state ("删除的文件") is not an instruction to repeat that action.
        q = re.sub(r"(?:已被|已经|已)?(?:删除|移除|归档|修改|取消订阅)(?:过|掉)?的", "", q)
        q = re.sub(r"(?:已被|已经|已)(?:删除|移除|归档|修改)(?:过|掉|了)?", "", q)
        q = re.sub(r"(?<!不要)(?<!别)(?<!不)再(?=" + self.verbs.pattern + r")", "，", q)
        for part in filter(None, (p.strip() for p in SPLIT.split(q))):
            objs = {o for term in self.entities.findall(part) for o in self.objects[term]}
            acts = {a for term in self.verbs.findall(part) for a in self.words[term]}
            if NEGATIVE.search(part):
                if len(objs) == 1 and acts:
                    context = objs
                if acts:
                    denied.update((obj, act) for act in acts for obj in objs or {None})
                elif objs:
                    excluded.update(objs)
                else:
                    return [], "否定范围不明，请重新描述需要的操作。"
                continue
            if len(acts) > 1 or len(objs) > 1 or re.search("或者|还是|是否|能否删除|要不要", part):
                return [], "有多个可能的对象或操作，请逐步说明。"
            if objs:
                context = objs
            if acts:
                if not objs and context:
                    # Do not apply an unknown target to a previous object's tool.
                    tail = self.verbs.sub("", part)
                    tail = re.sub(
                        "请|帮我|麻烦|再|把|它们|这个|它|一下|一次|然后|进行|吧|就好|这些|需要|能|吗|给我|将|只|做个|了|版|[？? ]",
                        "",
                        tail,
                    )
                    if tail or (
                        not (acts <= READ) and not re.search("它|这个|这些|找回|留个副本", part)
                    ):
                        return [], "请明确指出该操作的对象。"
                tasks.append((part, next(iter(acts)), next(iter(context), None)))
            elif objs and tasks and not tasks[-1][2]:
                text, act, _ = tasks[-1]
                tasks[-1] = (text + part, act, next(iter(objs)))
            elif objs and tasks and next(iter(objs)) != tasks[-1][2]:
                return [], "有未指定操作的对象，请拆分任务。"
        if not tasks:
            return (
                [],
                "已排除否定指令。"
                if denied or excluded
                else "没有识别到明确操作，请补充对象和动作。",
            )
        if len(tasks) > 6:
            return [], "请拆分为不超过六步的请求。"
        for _, act, obj in tasks:
            if not obj or obj in excluded or (obj, act) in denied or (None, act) in denied:
                return [], "操作存在冲突或缺少对象，暂不推荐。"
        return tasks, ""

    def plan(self, q, *, direct=True, allow_large=True):
        if not q.strip() or len(q) > 500:
            return [Decision(q, "澄清", "请输入 1–500 个字符。")]
        tasks, reason = self.parse(q)
        if not tasks:
            return [Decision(q, "澄清", reason)]
        return [self.route(text, act, obj, direct, allow_large) for text, act, obj in tasks]

    def route(self, text, act, obj, direct, allow_large):
        self.session.requests += 1
        key = (obj, act)
        cached = self.by_id.get(self.session.cache.get(key))
        if cached and cached.id not in self.session.blocked:
            return Decision(text, "缓存", "已复用同一对象和操作的只读工具标识。", cached)
        query = text
        if not any(self.objects[w] == {obj} for w in self.entities.findall(text)):
            query += obj
        if act not in query and act not in self.router.phrases.expand(query):
            query += " " + act
        ranked = self.router.retrieve(query, MODE)
        if self.neural:
            ranked = self.neural.rank(query, ranked)
        pool = tuple(self.router.shortlist(query, ranked, MODE))

        def valid(t):
            return (t.obj, t.verb) == key and t.id not in self.session.blocked

        if not any(valid(t) for t in pool):
            return Decision(text, "澄清", "没有符合约束的候选，或该推荐已被反馈禁用。", pool=pool)
        if direct and act in READ and len(pool) == 2 and valid(pool[0]):
            self.session.remember(pool[0])
            return Decision(
                text, "直接命中", "只读意图明确，前两名分差达到阈值。", pool[0], pool=pool
            )
        small = choose(query, pool)
        x = self.router.features(query, ranked, small)
        model, constant = self.router.gates[MODE]
        prob = float(model.predict_proba([x])[0, 1]) if model is not None else constant
        size = sum(self.router.sizes[t.id] for t in pool) + tokens(
            "选择一个工具，只返回编号。" + query
        )
        st = size + tokens(small.id)
        premium = (size + max(tokens(t.id) for t in pool)) * self.prices[1] / 1e6
        # The learned score is a proxy for correction, not a calibrated probability.
        # Never override a candidate that already satisfies the intent constraints.
        credit = math.floor(self.session.requests * self.budget + 1e-9) - self.session.upgrades
        upgrade = bool(
            allow_large
            and credit > 0
            and not valid(small)
            and prob >= self.threshold
            and prob * self.value > premium
        )
        self.session.upgrades += int(upgrade)
        pick = choose(query, pool, True) if upgrade else small
        lt = size + tokens(pick.id) if upgrade else 0
        charge = (st * self.prices[0] + lt * self.prices[1]) / 1e6
        route = "升级复核" if upgrade else "小模型"
        reason = "初选不匹配，预计纠错收益超过增量费用。" if upgrade else "初选符合对象和操作约束。"
        if not valid(pick):
            route, reason, pick = "澄清", "模拟选择与意图不一致或超过预算，需人工确认。", None
        elif pick.verb not in READ:
            reason += " 涉及写入或外部影响，仅供确认。"
        else:
            self.session.remember(pick)
        return Decision(text, route, reason, pick, st + lt, charge, upgrade, pool)
