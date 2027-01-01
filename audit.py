"""Ablations for the conservative planner on fixed, non-production examples."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from catalog import registry
from experiment import tune
from planner import MODE, Planner
from router import Router

DOCS = Path(__file__).resolve().parent / "docs"
GROUPS = ("challenge", "context", "checks")


def interval(hits, n):
    if not n:
        return "—"
    p, z = hits / n, 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{max(0.0, center - margin):.1%}–{min(1.0, center + margin):.1%}"


def audit(router, th, cases):
    records = []
    config = {"去掉直达": (False, True), "去掉升级": (True, False), "完整规划": (True, True)}
    plans = {k: Planner(router, th) for k in config}
    for q, goal in cases:
        for name in ("原自适应", *config):
            if name == "原自适应":
                r = router.run(q, MODE, th)
                pred, usage, cost, large = r["tool"].name, r["tokens"], r["cost"], int(r["large"])
            else:
                direct, allow = config[name]
                p = plans[name]
                p.session.cache.clear()
                steps = p.plan(q, direct=direct, allow_large=allow)
                pred = "|".join(s.tool.name if s.tool else "澄清" for s in steps)
                usage = sum(s.tokens for s in steps)
                cost = sum(s.cost for s in steps)
                large = sum(s.large for s in steps)
            records.append(
                {
                    "输入": q,
                    "目标": goal,
                    "方案": name,
                    "结果": pred,
                    "正确": int(pred == goal),
                    "澄清": int("澄清" in pred),
                    "升级次数": large,
                    "估算Token": usage,
                    "估算元": cost,
                }
            )
    return pd.DataFrame(records)


def with_snapshot(df, name):
    """Join a frozen prior run only after inference. Reject changed cases or labels."""
    old = pd.read_csv(DOCS / "plan-0c6d95f.csv")
    old = old.loc[old.题组 == name].drop(columns="题组").reset_index(drop=True)
    current = df.loc[df.方案 == "完整规划", ["输入", "目标"]].reset_index(drop=True)
    if not current.equals(old[["输入", "目标"]]):
        raise ValueError("题目、标注或顺序与历史快照不一致，不能直接比较。")
    old["方案"] = "上版规划"
    old["正确"] = (old.结果 == old.目标).astype(int)
    old["澄清"] = old.结果.str.contains("澄清").astype(int)
    return pd.concat([old[df.columns], df], ignore_index=True)


def summarize(df):
    reference = "上版规划" if "上版规划" in df.方案.values else "原自适应"
    baseline = df[df.方案 == reference].正确.to_numpy()
    stats = []
    for name, group in df.groupby("方案", sort=False):
        y = group.正确.to_numpy()
        wins = int((y > baseline).sum())
        losses = int((y < baseline).sum())
        answered = group.结果 != "澄清"
        required = group.目标 == "澄清"
        p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
        stats.append(
            {
                "方案": name,
                "样本": len(y),
                "正确": int(y.sum()),
                "澄清": group.澄清.sum(),
                "应答却澄清": int((~required & ~answered).sum()),
                "必要澄清": int((required & ~answered).sum()),
                "错误建议": int((answered & (group.正确 == 0)).sum()),
                "升级": group.升级次数.sum(),
                "平均Token": group.估算Token.mean(),
                "平均费用": group.估算元.mean(),
                "Wilson95": interval(int(y.sum()), len(y)),
                "改善": wins,
                "退步": losses,
                "配对p": p,
            }
        )
    return pd.DataFrame(stats)


def replay_rows(frame):
    """Preserve input order for offline replay. Never show labels to the planner."""
    variants = []
    for name in ("上版规划", "完整规划", "原自适应"):
        subset = frame.loc[frame.方案 == name]
        variants.append(subset[["结果", "正确", "估算Token", "估算元", "升级次数"]].values.tolist())
    examples = frame.loc[frame.方案 == "上版规划", ["输入", "目标"]].values.tolist()
    return [[q, goal, *answers] for (q, goal), *answers in zip(examples, *variants, strict=True)]


def refresh_demo(groups):
    page = DOCS / "demo.html"
    text = page.read_text(encoding="utf-8")
    start = "<!-- replay-start -->"
    stop = "<!-- replay-end -->"
    before, tail = text.split(start)
    _, after = tail.split(stop)
    data = json.dumps(groups, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    block = f'{start}\n<script id="cases" type="application/json">{data}</script>\n{stop}'
    page.write_text(before + block + after, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--refresh-docs", action="store_true", help="同步本地离线演示与汇总表")
    args = cli.parse_args()
    router = Router(registry(1000), 42).fit()
    th, _ = tune(router, mode=MODE)
    out = Path("results/audit")
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for name in GROUPS:
        cases = pd.read_csv(DOCS / (name + ".csv")).itertuples(index=False, name=None)
        df = with_snapshot(audit(router, th, cases), name)
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
        table = summarize(df)
        table.to_csv(out / (name + "-summary.csv"), index=False, float_format="%.8g")
        if args.refresh_docs:
            groups[name] = replay_rows(df)
            table.to_csv(
                DOCS / (name + "-summary.csv"),
                index=False,
                float_format="%.8g",
                lineterminator="\n",
            )
        print(name, table.round(6).to_string(index=False), sep="\n")
    if args.refresh_docs:
        refresh_demo(groups)
