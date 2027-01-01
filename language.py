"""Local Chinese phrasing rules for the planner, separate from retrieval and tests."""

import re

# These phrases describe a state, not a prohibition. Leave all other negation intact.
_BAD_FIELD = re.compile(r"不(?:太|大)?(?:对劲|正确|准确|完整|对)(?=了?(?:$|[呀啊呢]))")
_ORDER = re.compile(
    r"(?:升序|降序|从(?:高到低|低到高|早到晚|晚到早|大到小|小到大|长到短|短到长|新到旧|旧到新))"
)
_COUNT = re.compile(
    r"(?:总数|总量|一共多少|共有多少|有多少|(?:总共|一共|共有|有)几[个份张条本台件笔项种封次名人单])"
    r"|(?:想知道|想看|需要|请查|查询|查看|看看|看下|查一下|查下).+数量(?:是多少|有多少|吗|呢)?[？?]?$"
)
_PAPER = re.compile(
    r"(?:想要|需要|请给|给我|来[一二两三四五六七八九十\d]+份).{0,60}纸质(?:版|件|副本)"
)
_PAPER_QUESTION = re.compile("询问|咨询|报价|价格|价钱|有没|支持|能否|是否|怎么|哪里|哪儿|吗|[？?]")
_EVENT = r"(?:有|发生)?(?:变动|更新|变更|变化|改动)"
_SUBSCRIBE = re.compile(
    r"(.+?)" + _EVENT + r"(?:的时候|时|了|后)?(?:记得|就|请|要|及时|麻烦)*"
    r"(?:通知我|告诉我|提醒我|给我发[个条]?(?:提醒|通知))(?:一下|吧)?$"
)
_NO_ALERT = re.compile(
    r"(.+?)(?:" + _EVENT + r")?(?:不用|无需|别|不要)再?(?:接收)?(?:通知|提醒)(?:我)?了?$"
)
_STOP_ALERT = re.compile(r"(?:请|麻烦|帮我)*停止(?:接收|推送)(.+?)的?(?:提醒|通知)$")
_CONTAINER = re.compile(r"(?:里(?:面)?|内|中|现有|包含)(?:目前|现在|现有|所有|全部|剩余)?的?")
_FIELD = re.compile(
    r"(?:的)?(?:金额|名称|姓名|描述|内容|日期|时间|地点|地址|电话|手机号|邮箱|标题|备注|单价|价格|数量|状态)"
)
_FILLER = re.compile(
    r"麻烦|帮我|请|给我|再|把|将|一下|一次|然后|进行|吧|就好|需要|能|吗|只|做个|了|版|[？? ]"
)
_PRONOUN = re.compile(r"它们|它|这个|这些|这条|这份")


def normalize_clause(part, verbs):
    """Disambiguate status and reminder phrases before matching catalog terms."""
    part = re.sub(
        r"(?:已被|已经|已)?(?:创建|新增|导入|导出|删除|移除|归档|修改|取消订阅)(?:过|掉)?的",
        "",
        part,
    )
    part = re.sub(r"(?:已被|已经|已)(?:删除|移除|归档|修改)(?:过|掉|了)?", "", part)
    part = re.sub(r"通知我(?=.+结果)", "", part)
    if not verbs.search(part):
        part = _BAD_FIELD.sub("有误", part)

    # 通知 may also be the object 公告. Bind the notification predicate only for
    # a complete event phrase with a single, action-free subject.
    for pattern, action in ((_NO_ALERT, "不订阅"), (_SUBSCRIBE, "订阅"), (_STOP_ALERT, "取消订阅")):
        match = pattern.fullmatch(part)
        if match and not verbs.search(match[1]):
            return match[1] + action
    return part


def infer_actions(part, verbs):
    """Prefer explicit commands over incidental keywords, e.g. 修改订单数量."""
    if verbs - {"查询"}:
        return verbs
    if _ORDER.search(part):
        return {"排序"}
    if _COUNT.search(part):
        return {"统计"}
    if not verbs and _PAPER.search(part) and not _PAPER_QUESTION.search(part):
        return {"打印"}
    return verbs


def focus_object(part, matches, acts):
    """For read-only 'A 中的 B' questions retain the target B, never a list."""
    if len(matches) == 2 and acts in ({"统计"}, {"查询"}):
        first, second = matches
        if _CONTAINER.fullmatch(part[first.end() : second.start()]):
            return part[: first.start()] + part[second.start() :], [second]
    return part, matches


def can_inherit(part, actions, verbs, read_only, *, fresh_topic):
    """Reject leftover nouns rather than applying an unknown target to a known one."""
    tail = _FILLER.sub("", verbs.sub("", part))
    has_reference = bool(_PRONOUN.search(tail))
    tail = _PRONOUN.sub("", tail)
    if actions == {"修改"} and fresh_topic and _FIELD.fullmatch(tail):
        return True
    if tail:
        return False
    if actions <= read_only or has_reference or re.search("找回|留个副本", part):
        return True
    # A single introductory topic can bind a requested action. Deletion still
    # needs an explicit object or pronoun, even when the topic looks obvious.
    return fresh_topic and actions <= {
        "修改",
        "创建",
        "加密",
        "打印",
        "备份",
        "取消订阅",
        "标记",
        "导出",
        "归档",
        "同步",
    }
