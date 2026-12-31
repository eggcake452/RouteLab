"""Ablations for the conservative planner on fixed, non-production examples."""

import math
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from catalog import registry
from experiment import tune
from planner import MODE, Planner
from router import Router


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


def summarize(df):
    baseline = df[df.方案 == "原自适应"].正确.to_numpy()
    stats = []
    for name, group in df.groupby("方案", sort=False):
        y = group.正确.to_numpy()
        wins = int((y > baseline).sum())
        losses = int((y < baseline).sum())
        p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
        stats.append(
            {
                "方案": name,
                "样本": len(y),
                "正确": int(y.sum()),
                "澄清": group.澄清.sum(),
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


if __name__ == "__main__":
    router = Router(registry(1000), 42).fit()
    th, _ = tune(router, mode=MODE)
    out = Path("results/audit")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("challenge", "checks"):
        cases = pd.read_csv(Path("docs") / (name + ".csv")).itertuples(index=False, name=None)
        df = audit(router, th, cases)
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")
        table = summarize(df)
        table.to_csv(out / (name + "-summary.csv"), index=False, float_format="%.8g")
        print(name, table.round(6).to_string(index=False), sep="\n")
