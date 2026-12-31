"""Run paired comparisons, tuning the threshold on validation examples only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import export, registry, samples
from router import LEARNED, MODES, Router


def tune(router, budget=0.25, mode="学习门控"):
    if mode not in LEARNED:
        raise ValueError("只能为学习型门控选择阈值")
    if not 0 <= budget <= 1:
        raise ValueError("预算必须在 0 和 1 之间")
    cases = []
    for q, gold, _ in samples(router.rows, "valid", router.seed):
        r = router.run(q, mode, threshold=0)
        cases.append((r["risk"], r["small"].id == gold, r["tool"].id == gold))
    curve = []
    for th in [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]:
        calls = np.mean([p >= th for p, _, _ in cases])
        acc = np.mean([b if p >= th else s for p, s, b in cases])
        curve.append((th, acc, calls))
    best = max((r for r in curve if r[2] <= budget), key=lambda r: (r[1], -r[2], -r[0]))
    return best[0], pd.DataFrame(curve, columns=["阈值", "验证准确率", "大模型调用率"])


def calibrate_all(router, budget=0.25):
    thresholds, curves = {}, []
    for mode in LEARNED:
        th, curve = tune(router, budget, mode)
        thresholds[mode] = th
        curves.append(curve.assign(方案=mode, 选中=curve.阈值 == th))
    return thresholds, pd.concat(curves, ignore_index=True)


def benchmark(router, th, prices=(1.0, 20.0), *, modes=MODES, cases=None):
    records = []
    thresholds = th if isinstance(th, dict) else dict.fromkeys(LEARNED, th)
    if cases is None:
        cases = samples(router.rows, "test", router.seed)
    for i, (q, gold, kind) in enumerate(cases):
        for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
            threshold = thresholds[mode] if mode in LEARNED else 0.25
            r = router.run(q, mode, threshold, prices)
            top = [t.id for t, _ in r["ranked"]]
            pool = [t.id for t in r["pool"]]
            records.append(
                {
                    "题号": i + 1,
                    "方案": mode,
                    "输入": q,
                    "类型": kind,
                    "目标": gold,
                    "预测": r["tool"].id,
                    "准确率": int(gold == r["tool"].id),
                    "召回20": int(gold in top) if top else np.nan,
                    "召回5": int(gold in top[:5]) if top else np.nan,
                    "入选率": int(gold in pool),
                    "候选数": len(pool),
                    "大模型调用率": int(r["large"]),
                    "估算Token": r["tokens"],
                    "估算元": r["cost"],
                    "本机毫秒": r["ms"],
                    "纠错评分": r["risk"],
                    "候选": " ".join(pool) if top else "全部",
                }
            )
    df = pd.DataFrame(records)
    g = df.groupby("方案")
    summary = g[
        [
            "准确率",
            "召回20",
            "召回5",
            "大模型调用率",
            "入选率",
            "候选数",
            "估算Token",
            "估算元",
            "本机毫秒",
        ]
    ].mean()
    summary["P95毫秒"] = g["本机毫秒"].quantile(0.95)
    return summary.loc[list(modes)], df


def error_breakdown(df, mode="学习门控"):
    """Classify each failed learned route by the first stage losing the target."""
    missed = df[(df.方案 == mode) & (df.准确率 == 0)].copy()
    missed["出错阶段"] = np.select(
        [missed.召回20 == 0, missed.召回5 == 0, missed.入选率 == 0],
        ["未进前 20", "前 20 缩减至 5 时落选", "前 5 缩减至 2 时落选"],
        default="候选中选错",
    )
    return missed


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--size", type=int, default=500)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--budget", type=float, default=0.25)
    args = cli.parse_args()
    if not 100 <= args.size <= 1000:
        cli.error("size must be in [100,1000]")
    if not 0 <= args.budget <= 1:
        cli.error("budget must be in [0,1]")
    router = Router(registry(args.size), args.seed).fit()
    th, curve = calibrate_all(router, args.budget)
    summary, df = benchmark(router, th)
    folder = Path("results") / f"{args.size}-{args.seed}-{args.budget}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tools.json").write_text(export(router.rows), encoding="utf8")
    for name, frame in [
        ("summary", summary.reset_index()),
        ("details", df),
        ("validation", curve),
        ("errors", pd.concat([error_breakdown(df, mode) for mode in LEARNED])),
    ]:
        frame.to_csv(folder / (name + ".csv"), index=False, encoding="utf-8-sig")
    print(f"threshold={th}  test={len(df) // len(MODES)}  path={folder}")
    print(summary.round(6).to_string())
