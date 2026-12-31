import unittest
from dataclasses import replace

import numpy as np

from catalog import export, parse, registry, samples
from experiment import benchmark, calibrate_all, error_breakdown, tune
from retrieval import PhraseIndex
from router import LEARNED, MODES, Router
from study import challenge_cases


class RouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Router(registry(100)).fit()

    def test_registry(self):
        for n in (100, 367, 500, 1000):
            rows = registry(n)
            self.assertEqual(len(rows), n)
            self.assertEqual(parse(export(rows)), rows)
        with self.assertRaises(ValueError):
            parse(export(self.r.rows + self.r.rows[:1]))

    def test_split(self):
        groups = [
            {gold for _, gold, _ in samples(self.r.rows, s)} for s in ("train", "valid", "test")
        ]
        self.assertEqual([len(g) for g in groups], [60, 20, 20])
        self.assertEqual(len(set.union(*groups)), 100)

    def test_bad_upload(self):
        for data in (
            "{",
            "{}",
            "[]",
            "[3," * 2000,
            "[{}" + ",{}" * 99 + "]",
            export(self.r.rows).replace("T0000", "=3+3"),
        ):
            with self.assertRaises(ValueError):
                parse(data)

    def test_missing_intent(self):
        self.assertFalse(self.r.supports("帮我查询火星天气"))
        self.assertFalse(self.r.supports("订单"))
        self.assertTrue(self.r.supports("把购物单存到本地"))

    def test_invalid_settings(self):
        with self.assertRaises(RuntimeError):
            Router(self.r.rows).run("查询订单")
        with self.assertRaises(ValueError):
            tune(self.r, 1.01)
        with self.assertRaises(ValueError):
            self.r.run("查询订单", prices=(-1, 2))

    def test_repeatable_validation(self):
        th, curve = tune(self.r)
        repeated, curve2 = tune(Router(self.r.rows).fit())
        self.assertEqual(th, repeated)
        self.assertTrue(curve.equals(curve2))

    def test_gate(self):
        self.assertIsNotNone(self.r.model)
        q = "帮我查询订单"
        full = self.r.run(q, threshold=0)
        single = self.r.run(q, threshold=1.01)
        self.assertEqual(single["tool"].name, "查询订单")
        self.assertTrue(full["large"])
        self.assertFalse(single["large"])
        self.assertEqual(full["tokens"], 2 * single["tokens"])
        self.assertAlmostEqual(full["cost"], 21 * single["cost"])
        with self.assertRaises(ValueError):
            self.r.run(" ")

    def test_budget(self):
        for budget in (0, 0.25, 1):
            th, curve = tune(self.r, budget)
            self.assertLessEqual(curve.loc[curve.阈值 == th, "大模型调用率"].item(), budget)

    def test_independent_thresholds(self):
        thresholds, curve = calibrate_all(self.r, 0.15)
        self.assertEqual(set(thresholds), set(LEARNED))
        selected = curve[curve.选中]
        self.assertEqual(len(selected), 3)
        self.assertTrue((selected.大模型调用率 <= 0.15).all())
        for row in selected.itertuples():
            self.assertEqual(thresholds[row.方案], row.阈值)

    def test_postings_match_sparse_dot(self):
        for q in ("查询订单", "abcABC", "订单订单订单", "不需要归档，导出购物单", "🙂", ""):
            for vec, matrix, index in (
                (self.r.vec, self.r.X, self.r.fast_vec),
                (self.r.bow, self.r.bm, self.r.fast_bm),
            ):
                expected = (matrix @ vec.transform([q]).T).toarray().ravel()
                np.testing.assert_allclose(index.score(q), expected, atol=1e-12)

    def test_phrase_ambiguity(self):
        t = self.r.rows[0]
        self.assertEqual(self.r.phrases.expand("把订单存到本地"), "把订单存到本地 导出")
        ambiguous = PhraseIndex([t, replace(t, verb="检查")])
        self.assertEqual(ambiguous.expand(t.phrase), t.phrase)
        self.assertEqual(self.r.phrases.expand("导出订单存到本地"), "导出订单存到本地")

    def test_adaptive_cost_and_context(self):
        q = "帮我查询订单"
        fixed = self.r.run(q, "短语门控", 0)
        slim = self.r.run(q, "自适应门控", 0)
        self.assertEqual(fixed["ranked"], slim["ranked"])
        self.assertEqual(fixed["tool"], slim["tool"])
        self.assertEqual(len(slim["pool"]), 2)
        self.assertEqual(len(fixed["pool"]), 5)
        self.assertLess(slim["tokens"], fixed["tokens"])
        self.assertLess(slim["cost"], fixed["cost"])
        self.assertIn(slim["tool"], slim["pool"])
        self.assertEqual(len(self.r.run("不要删除，请查询订单", "自适应门控")["pool"]), 5)

    def test_challenge(self):
        cases = challenge_cases(registry(1000))
        self.assertEqual(len({q for q, _, _ in cases}), 30)
        _, df = benchmark(self.r, 0.25, modes=LEARNED, cases=[("导出订单", "T0204", "独立改写")])
        self.assertEqual(len(df), len(LEARNED))
        self.assertTrue((df.准确率 <= df.入选率).all())

    def test_comparison(self):
        table, df = benchmark(self.r, 0.15)
        self.assertEqual(len(df), 40 * len(MODES))
        self.assertTrue((table.准确率.iloc[1:] <= table.召回5.iloc[1:]).all())
        self.assertEqual(table.loc["全量大模型", "大模型调用率"], 1)
        self.assertEqual(table.loc["精排小模型", "大模型调用率"], 0)
        self.assertTrue(table.loc["全量大模型", ["召回20", "召回5"]].isna().all())
        self.assertTrue((df.groupby("题号").目标.nunique() == 1).all())
        self.assertTrue((df.准确率 <= df.入选率).all())
        self.assertTrue((df.入选率 <= df.召回5.fillna(1)).all())
        misses = error_breakdown(df)
        self.assertEqual(len(misses), (df.query("方案 == '学习门控'").准确率 == 0).sum())
        self.assertTrue((misses.出错阶段.notna()).all())

    def test_ui(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("app.py", default_timeout=45).run()
        self.assertFalse(app.exception)

        def click(label):
            next(b for b in app.button if b.label == label).click().run()
            self.assertFalse(app.exception)

        app.select_slider[0].set_value(100).run()
        app.text_input[0].set_value("查询月球气压")
        click("生成工具计划")
        self.assertEqual(app.metric[0].value, "0")
        self.assertTrue(app.warning)
        app.text_input[0].set_value("导出订单，不要删除订单")
        click("生成工具计划")
        self.assertTrue(any("导出订单" in m.value for m in app.markdown))
        self.assertTrue(app.warning)
        click("运行对照实验")
        self.assertTrue(any(list(d.value.index) == list(MODES) for d in app.dataframe))
        app.select_slider[0].set_value(1000).run()
        app.checkbox[0].check().run()
        click("运行对照实验")
        errors = next(d.value for d in app.dataframe if "出错阶段" in d.value.columns)
        self.assertEqual(len(errors), 8)
