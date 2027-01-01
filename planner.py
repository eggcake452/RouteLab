"""Conservative recommendation policy. No tool execution, side effects or network."""

import math
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field

from catalog import Tool
from language import can_inherit, focus_object, infer_actions, normalize_clause
from router import choose, tokens

MODE = "自适应门控"
READ = {"查询", "统计", "汇总", "排序", "筛选", "对比", "校验", "翻译"}
NEGATIVE = re.compile(
    r"不|(?<!类)别|勿|禁止|严禁|无需|拒绝|停止(?!提醒)|取消(?!订阅|关注)|免于|先缓|暂缓|避免"
    r"|(?:没(?:有)?|从未|未曾)(?:说|让|要求|叫|授权|同意|打算|准备|想|决定)"
)
SPLIT = re.compile(r"[，,。；;！!\n]+|然后|之后再|接着|而是|但是|只需|并且|再(?=把|请|帮|将|对)")
ALIASES = {
    "查一下": "查询",
    "查下": "查询",
    "查一查": "查询",
    "查看": "查询",
    "列出": "查询",
    "恢复一下": "恢复",
    "找回": "恢复",
    "删掉": "删除",
    "删": "删除",
    "更改": "修改",
    "改下": "修改",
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
        self.operations = {t.verb for t in router.rows}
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
        fresh_topic = False
        if re.search(
            r"撤销|撤回|取消(?:刚才|刚刚|上一步|前面|请求|要求|指令)|算了|作废|说错了|打住|作罢|当我没说|先等等",
            q,
        ):
            return [], "检测到撤回或中止请求，请重新说明当前意图。"
        # Keep 再 within the negative clause, but still process independent
        # positive requests such as 查询订单，不要再删除订单.
        q = re.sub(r"(不要|不想|别|无需|禁止|不必|不用|勿|不能|不准)再", r"\1", q)
        if "撤掉" in q:
            return [], "“撤掉”可能指撤回申请，也可能指删除记录。请明确要做的操作和对象。"
        if "文件夹" in q and "文件夹" not in self.objects:
            return [], "工具库中没有文件夹操作，请检查要处理的是文件还是文件夹。"
        q = re.sub(r"(?<!不要)(?<!别)(?<!不)再(?=" + self.verbs.pattern + r")", "，", q)
        for clause in filter(None, (p.strip() for p in SPLIT.split(q))):
            part = normalize_clause(clause, self.verbs)
            if re.search("取消订阅|取消关注", part) and "取消订阅" not in self.operations:
                return [], "目录中缺少取消订阅操作，不能用订阅替代。"
            explicit = {a for term in self.verbs.findall(part) for a in self.words[term]}
            acts = infer_actions(part, explicit)
            mentions = list(self.entities.finditer(part))
            negative = NEGATIVE.search(part)
            if not negative:
                part, mentions = focus_object(part, mentions, acts)
            objs = {o for match in mentions for o in self.objects[match[0]]}
            if negative:
                fresh_topic = False
                if len(objs) == 1 and acts:
                    context = objs
                    fresh_topic = acts == {"订阅"} and "不订阅" in part
                if acts:
                    denied.update((obj, act) for act in acts for obj in objs or {None})
                elif objs:
                    excluded.update(objs)
                else:
                    return [], "否定范围不明，请重新描述需要的操作。"
                continue
            if len(acts) > 1 or len(objs) > 1 or re.search("或者|还是|是否|能否删除|要不要", part):
                return [], "有多个可能的对象或操作，请逐步说明。"
            if acts == {"统计"} and re.search(r"和|以及|与|或(?!许)|、", part):
                return [], "统计范围不唯一，请分别说明要计数的对象。"
            if acts - self.operations:
                return [], "当前工具库没有所需操作，请选择其他工具或扩大目录。"
            if fresh_topic and objs and context != objs and not acts:
                return [], "前后提到了不同对象，请明确要处理哪一个。"
            if objs:
                context = objs
            if acts:
                if (
                    not objs
                    and context
                    and not can_inherit(part, acts, self.verbs, READ, fresh_topic=fresh_topic)
                ):
                    return [], f"请说明要{next(iter(acts))}的对象，避免误用前一个对象。"
                tasks.append((part, next(iter(acts)), next(iter(context), None)))
                fresh_topic = False
            elif objs and tasks and not tasks[-1][2]:
                text, act, _ = tasks[-1]
                tasks[-1] = (text + part, act, next(iter(objs)))
            elif objs and tasks and next(iter(objs)) != tasks[-1][2]:
                return [], "有未指定操作的对象，请拆分任务。"
            else:
                fresh_topic = bool(objs) and not tasks
        if not tasks:
            if context and not (denied or excluded):
                return [], f"希望对{next(iter(context))}做什么？请补充操作。"
            return (
                [],
                "已排除否定指令。"
                if denied or excluded
                else "没有识别到明确操作，请补充对象和动作。",
            )
        if len(tasks) > 6:
            return [], "请拆分为不超过六步的请求。"
        for _, act, obj in tasks:
            if not obj:
                return [], f"请说明要{act}的对象。"
            if obj in excluded or (obj, act) in denied or (None, act) in denied:
                return [], "同一个操作被要求执行又被排除，请确认当前意图。"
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
        inherited = not any(self.objects[w] == {obj} for w in self.entities.findall(text))
        note = f"沿用本次请求前文的对象“{obj}”。" if inherited else ""
        cached = self.by_id.get(self.session.cache.get(key))
        if cached and cached.id not in self.session.blocked:
            return Decision(text, "缓存", note + "已复用同一对象和操作的只读工具标识。", cached)
        query = text
        if inherited:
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
                text, "直接命中", note + "只读意图明确，前两名分差达到阈值。", pool[0], pool=pool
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
        return Decision(text, route, note + reason, pick, st + lt, charge, upgrade, pool)
