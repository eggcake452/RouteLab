import pandas as pd
import streamlit as st

from catalog import export, parse, registry
from experiment import benchmark, calibrate_all, error_breakdown
from router import LEARNED, OPTIMIZED, Router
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


with st.sidebar:
    st.title("RouteLab")
    st.caption("离线模拟  ·  不调用真实模型")
    n = st.select_slider("合成工具数量", list(range(100, 1001, 100)), 500)
    upload = st.file_uploader("替换工具库 · JSON", type="json")
    seed = int(st.number_input("划分种子", 0, 99999, 42))
    budget = st.slider("验证集升级比例上限", 0, 100, 25, 5) / 100
    with st.expander("模拟单价 · 元 / 百万 Token"):
        low = st.number_input("小模型", 0.0, value=1.0)
        high = st.number_input("大模型", 0.0, value=20.0)
        st.caption("演示假设，输入与输出同价。")
    st.caption("训练逻辑回归预测升级是否能纠错。两种模型使用规则模拟，工具不会执行。")

try:
    raw = upload.getvalue().decode("utf-8-sig") if upload else export(registry(n))
    router = train(raw, seed)
    thresholds, curve = calibrate(raw, seed, budget)
except (TypeError, ValueError, KeyError) as err:
    st.error(f"无法载入工具库，请检查 JSON 字段和数据格式。{err}")
    st.stop()

rows = router.rows
prices = low, high
st.title("低成本 AI 工具路由")
st.caption(f"{len(rows)} 个工具  ·  TF-IDF + BM25  ·  召回 20 条  ·  按需选出 2 或 5 条")
demo, lab, lib = st.tabs(["单次路由", "对照实验", "工具库"])
with demo:
    mode = st.radio(
        "路由策略",
        LEARNED,
        index=2,
        horizontal=True,
        help="学习门控固定传 5 个候选。短语门控补充口语对应的操作。自适应门控再按分差和词语匹配决定是否减至 2 个。",
    )
    th = thresholds[mode]
    q = st.text_input(
        "输入一个任务，按回车更新",
        "把订单存到本地" if not upload else rows[0].name,
        max_chars=500,
    )
    if q.strip() and not router.supports(q):
        st.warning("未找到同时匹配对象和操作的工具。请补充任务，或到工具库查看支持的操作。")
    elif q.strip():
        r = router.run(q, mode, threshold=th, prices=prices)
        limit = len(r["pool"])
        a, b, c, d = st.columns(4)
        a.metric("小模型初选", r["small"].name)
        b.metric("升级纠错评分", f"{r['risk']:.1%}")
        c.metric("最终推荐", r["tool"].name)
        original = (
            router.run(q, "学习门控", thresholds["学习门控"], prices) if mode in OPTIMIZED else r
        )
        d.metric(
            "估算 Token",
            r["tokens"],
            f"{r['tokens'] - original['tokens']:+d} 对比原版" if mode in OPTIMIZED else None,
            delta_color="inverse",
        )
        decision = "升级到大模型" if r["large"] else "保留小模型选择"
        label = f"{th:.0%}" if th <= 1 else "禁用升级"
        st.info(
            f"{decision}　·　验证集所选阈值为 {label}　·　模拟费用 ¥{r['cost']:.6f}　·　本机 {r['ms']:.2f} ms"
        )
        if mode in OPTIMIZED:
            expanded = router.phrases.expand(q)
            if expanded != q:
                st.caption(
                    f"检索时补充操作词「{expanded[len(q) :].strip()}」。原版推荐「{original['tool'].name}」。"
                )
        st.markdown(f"#### 传给模型的 {limit} 个候选")
        if mode == "自适应门控":
            gap = r["ranked"][0][1] - r["ranked"][1][1]
            st.caption(
                f"前两名分差 {gap:.3f}。分差至少 0.35、首位对象和操作都命中、未检测到否定或转折词时，保留 2 个候选；否则保留 5 个。"
            )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "排名": i,
                        "编号": t.id,
                        "工具": t.name,
                        "功能描述": t.description,
                        "排序分": round(s, 4),
                        "选中": "✓" if t == r["tool"] else "",
                    }
                    for i, (t, s) in enumerate(r["ranked"][:limit], 1)
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "排序分用于比较候选。纠错评分来自训练集上“小模型错且大模型对”的标签，尚未做概率校准。"
        )
        st.caption("可试试「帮我查询订单」「把订单存到本地」。示例只覆盖合成库中的单工具任务。")

with lab:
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
