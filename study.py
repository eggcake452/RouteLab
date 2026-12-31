"""Paired 1,000-tool evaluation on synthetic splits and a fixed set of new queries."""

from pathlib import Path

import pandas as pd

from catalog import registry
from experiment import benchmark, calibrate_all
from router import LEARNED, Router

SEEDS = (7, 19, 42, 73, 101)
CHALLENGE = Path(__file__).parent / "docs" / "challenge.csv"


def challenge_cases(rows):
    names = {t.name: t.id for t in rows}
    cases = pd.read_csv(CHALLENGE)
    return [
        (q, names[target], "独立改写") for q, target in cases.itertuples(index=False, name=None)
    ]


def paired_study(seeds=SEEDS):
    rows = registry(1000)
    challenge = challenge_cases(rows)
    summaries = []
    details = []
    for seed in seeds:
        router = Router(rows, seed).fit()
        thresholds, _ = calibrate_all(router)
        for label, cases in [("合成", None), ("独立改写", challenge)]:
            table, detail = benchmark(router, thresholds, modes=LEARNED, cases=cases)
            table.insert(0, "阈值", [thresholds[m] for m in table.index])
            table.insert(0, "样本数", len(detail) // len(table))
            summaries.append(table.reset_index().assign(数据=label, 种子=seed))
            details.append(detail.assign(数据=label, 种子=seed))
    return pd.concat(summaries, ignore_index=True), pd.concat(details, ignore_index=True)


if __name__ == "__main__":
    summary, detail = paired_study()
    output = Path("results/study")
    output.mkdir(exist_ok=True, parents=True)
    summary.to_csv(output / "paired.csv", index=False, float_format="%.9g", lineterminator="\n")
    detail.to_csv(output / "details.csv", index=False, encoding="utf-8-sig")
    cols = ["准确率", "入选率", "候选数", "大模型调用率", "估算Token", "估算元", "本机毫秒"]
    print(summary.groupby(["数据", "方案"], sort=False)[cols].mean().round(7).to_string())
    print("Per-seed scores and paired decisions:", output)
