from time import perf_counter

import pandas as pd
import streamlit as st

from catalog import export, parse, registry
from experiment import benchmark, calibrate_all, error_breakdown
from planner import MODE, Planner, Session
from router import LEARNED, Router
from study import challenge_cases

st.set_page_config(page_title="RouteLab · 工具路由实验室", layout="wide")
st.markdown(
    """<style>
.block-container{max-width:1160px;padding-top:3rem}
[data-testid="stMetric"]{border:1px solid #81959b40;padding:13px;border-radius:12px}
[data-testid="stMetricValue"]{font-size:1.55rem}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(max_entries=4)
def train(raw, seed):
    return Router(parse(raw), seed).fit()


@st.cache_data(max_entries=6)
def calibrate(raw, seed, budget):
    return calibrate_all(train(raw, seed), budget)


@st.cache_resource(max_entries=1)
def load_index(raw):
    from neural import NeuralIndex

    return NeuralIndex(parse(raw))


with st.sidebar:
    st.title("RouteLab")
    st.caption("本地运行  ·  不调用云端模型")
    n = st.select_slider("合成工具数量", list(range(100, 1001, 100)), 500)
    upload = st.file_uploader("替换工具库 · JSON", type="json")
    seed = int(st.number_input("划分种子", 0, 99999, 42))
    budget = st.slider("验证集升级比例上限", 0, 100, 25, 5) / 100
    with st.expander("模拟单价 · 元 / 百万 Token"):
        low = st.number_input("小模型", 0.0, value=1.0)
        high = st.number_input("大模型", 0.0, value=20.0)
        st.caption("演示假设，输入与输出同价。")
        value = st.number_input(
            "一次纠错的假设价值（元）", 0.0, value=0.01, step=0.001, format="%.3f"
        )
    engine = st.selectbox("检索引擎", ["词法检索", "本地 BGE 混合精排"])
    st.caption("升级上限用于任务规划的会话配额，以及对照实验中的验证集。切换配置会重置规划会话。")

try:
    raw = upload.getvalue().decode("utf-8-sig") if upload else export(registry(n))
    router = train(raw, seed)
    thresholds, curve = calibrate(raw, seed, budget)
except (TypeError, ValueError, KeyError) as err:
    st.error(f"无法载入工具库，请检查 JSON 字段和数据格式。{err}")
    st.stop()

neural = None
if engine != "词法检索":
    try:
        with st.spinner("正在本地创建神经索引…"):
            neural = load_index(raw)
    except (ImportError, OSError, ValueError, RuntimeError) as err:
        st.error(
            f"未能加载可选模型。请安装 requirements-neural.txt 并运行 python neural.py --download，或切回词法检索。{err}"
        )
        st.stop()
rows = router.rows
prices = low, high
st.title("低成本 AI 工具路由")
st.caption(f"路由工作台    /    {len(rows)} 个工具    /    {engine}    /    本地模拟")
demo, lab, lib = st.tabs(["任务规划", "对照实验", "工具库"])
with demo:
    st.subheader("选择工具，先检查意图")
    st.caption("同一句里可以先说对象，再说操作。对象有歧义时会请求澄清。只推荐工具，不执行操作。")
    context = (raw, seed, budget, prices, engine, value)
    if st.session_state.get("scope") != context:
        st.session_state.scope = context
        st.session_state.memory = Session()
        st.session_state.pop("last", None)
    memory = st.session_state.memory
    planner = Planner(router, thresholds[MODE], prices, value, memory, neural, budget)
    with st.form("plan"):
        q = st.text_input(
            "描述需求，按回车分析",
            "先查询订单，再统计订单，不要删除订单" if not upload else rows[0].name,
            max_chars=500,
        )
        submit = st.form_submit_button("生成工具计划", type="primary")
    if submit or "last" not in st.session_state:
        started = perf_counter()
        steps = planner.plan(q)
        st.session_state.last = (q, steps, (perf_counter() - started) * 1000)
    request, steps, ms = st.session_state.last
    st.caption("本次输入 · " + request)
    a, b, c, d = st.columns(4)
    a.metric("推荐步骤", sum(s.tool is not None for s in steps))
    b.metric("估算 Token", sum(s.tokens for s in steps))
    c.metric("模拟费用", f"¥{sum(s.cost for s in steps):.6f}")
    d.metric("本机规划耗时", f"{ms:.2f} ms")
    for i, step in enumerate(steps, 1):
        if not step.tool:
            st.warning(step.reason)
            continue
        with st.container(border=True):
            left, right = st.columns([3, 1])
            left.markdown(f"**{i:02}　{step.tool.name}**")
            right.caption(step.route + "　·　" + step.tool.id)
            if step.review:
                st.warning("需要人工确认。请核对对象、权限与操作范围。")
            st.caption(step.reason)
            with st.expander("候选与反馈"):
                if step.pool:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"编号": t.id, "工具": t.name, "功能描述": t.description}
                                for t in step.pool
                            ]
                        ),
                        hide_index=True,
                        width="stretch",
                    )
                st.caption("反馈只影响本会话后续推荐。标为不合适后，会暂时屏蔽此工具。")
                yes, no = st.columns(2)
                if yes.button("推荐正确", key=f"yes-{i}"):
                    memory.feedback(step.tool, True)
                    st.success("已记录正反馈。")
                if no.button("不合适", key=f"no-{i}"):
                    memory.feedback(step.tool, False)
                    st.info("下一次规划将排除此工具。")
    st.caption(
        f"当前会话  ·  已评估 {memory.requests} 步  ·  升级 {memory.upgrades} 次  ·  只读意图缓存 {len(memory.cache)} 条  ·  禁用 {len(memory.blocked)} 个工具"
    )
    if st.button("重置会话"):
        st.session_state.pop("scope", None)
        st.rerun()
    st.caption(
        "试试「这张票据填错了，麻烦改一下金额」「上周工单有几条」「查询订单，不要再删除订单」。"
    )


with lab:
    st.caption("本页固定复现历史九种封闭集策略，强制选出工具，不套用规划页的约束、缓存和神经精排。")
    st.subheader("在同一批测试题上比较九种策略")
    st.write(
        "三种学习型策略各自按相同预算选择阈值。测试集升级率可能超过验证上限。合成题与短语索引共用词典。"
    )
    with st.expander("查看验证集阈值选择"):
        st.dataframe(
            curve.style.format(
                {"阈值": "{:.2f}", "验证准确率": "{:.1%}", "大模型调用率": "{:.1%}"}
            ),
            hide_index=True,
        )
        st.caption("阈值 1.01 表示关闭升级。验证准确率相同时优先选择更少的调用。")
    challenge = False
    if n == 1000 and not upload:
        challenge = st.checkbox("改用 30 道独立改写题")
        if challenge:
            st.caption(
                "题目固定，不参与训练和阈值选择。会强制选出工具，包括单次路由页提示暂不支持的说法。"
            )
    else:
        st.caption("切换到内置的 1000 个工具可测 30 道独立改写题。")
    key = (raw, seed, budget, prices, challenge)
    if st.button("运行对照实验", type="primary"):
        with st.spinner("正在逐条运行九种策略…"):
            cases = challenge_cases(rows) if challenge else None
            st.session_state.report = (key, *benchmark(router, thresholds, prices, cases=cases))
    if "report" in st.session_state and st.session_state.report[0] == key:
        _, table, detail = st.session_state.report
        base, new = table.loc["学习门控"], table.loc["自适应门控"]
        st.markdown("#### 自适应门控与原版学习门控对比")
        a, b, c, d = st.columns(4)
        a.metric(
            "选对工具", f"{new.准确率:.2%}", f"{100 * (new.准确率 - base.准确率):+.2f} 个百分点"
        )
        b.metric(
            "平均候选数",
            f"{new.候选数:.2f}",
            f"{new.候选数 - base.候选数:+.2f}",
            delta_color="inverse",
        )
        c.metric(
            "平均估算 Token",
            f"{new.估算Token:.1f}",
            f"{new.估算Token / base.估算Token - 1:+.1%}",
            delta_color="inverse",
        )
        d.metric(
            "平均模拟费用",
            f"¥{new.估算元:.6f}",
            f"{new.估算元 / base.估算元 - 1:+.1%}" if base.估算元 else None,
            delta_color="inverse",
        )
        st.caption(
            f"每种策略测试 {len(detail) // len(table)} 条。Token 与费用为每条估算均值，毫秒为本机实测，不含网络、模型推理或训练。"
        )
        st.caption("召回 5 衡量精排前五是否含正确工具。入选率衡量实际发送的候选是否含正确工具。")
        fmt = {c: "{:.2%}" for c in table.columns[:5]}
        fmt.update(
            {
                "候选数": "{:.2f}",
                "估算Token": "{:,.1f}",
                "估算元": "{:.6f}",
                "本机毫秒": "{:.3f}",
                "P95毫秒": "{:.3f}",
            }
        )
        st.dataframe(table.style.format(fmt, na_rep="—"), width="stretch")
        st.bar_chart(table[["准确率", "大模型调用率"]], stack=False, color=["#087E76", "#DF9540"])
        st.download_button(
            "下载逐条结果", detail.to_csv(index=False).encode("utf-8-sig"), "details.csv"
        )
        error_mode = st.selectbox("查看错误案例", LEARNED, index=2)
        errors = error_breakdown(detail, error_mode)
        if errors.empty:
            st.success("本次测试集没有选错工具。")
        else:
            st.write(
                " · ".join(
                    f"{stage} {count} 题" for stage, count in errors.出错阶段.value_counts().items()
                )
            )
            names = {t.id: t.name for t in rows}
            errors["目标"] = errors["目标"].map(names)
            errors["预测"] = errors["预测"].map(names)
            st.dataframe(
                errors[["输入", "出错阶段", "目标", "预测", "候选", "大模型调用率"]],
                hide_index=True,
            )
with lib:
    st.subheader(f"工具目录 · {len(rows)}")
    st.caption("下载 JSON 后可修改描述、别名和操作，再从左侧导入。上传数据仅用于当前实验。")
    term = st.text_input("搜索名称、编号或描述")
    st.dataframe(
        pd.DataFrame(
            [
                {"编号": t.id, "名称": t.name, "功能描述": t.description, "口语表达": t.phrase}
                for t in rows
                if term in t.prompt + t.phrase
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.download_button("下载工具库 JSON", raw.encode("utf-8"), "tools.json")
